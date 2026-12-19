"""Encode signed block-Hadamard EXL3 mul1 matrices using native GPU trellises."""
from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np

from .vulkan_backend import (
    VulkanBackend, _EXL3_QUANT_RATES as QUANTIZE_RATES, _exl3_quant_rate_x2, _float_input, _mlx_for,
)

# Upstream's inverse tensor-core fragment permutation, row-major -> ring.
_r, _c = np.indices((16, 16))
_ROW_TO_RING = (((_c % 8) * 4 + (_r % 8) // 2) * 8
                + _r % 2 + (_r // 8) * 2 + (_c // 8) * 4).ravel()
_RING_TO_ROW = np.argsort(_ROW_TO_RING)


@lru_cache(maxsize=1)
def _mul1_table() -> np.ndarray:
    x = np.arange(65536, dtype=np.uint32) * np.uint32(0x83DCD12D)
    b = sum((x >> shift) & 255 for shift in (0, 8, 16, 24))
    # IEEE 0x1eee = 1774 * 2^-18, 0xc931 = -1329 * 2^-7. The
    # numerator is exact in float32; the cast rounds once, to binary16.
    return (((1024 + b).astype(np.int32) * 1774 - 1329 * 2048) / 262144).astype(np.float16)


def pack_trellis(states, K) -> np.ndarray:
    """Reference circular packer for uint16 states [..., 256] in ring order.

    Words are MSB-first in each logical uint32, stored low int16 then high
    int16. The GPU encoders pack directly; this also checks cyclic closure.
    """
    rate_x2 = _exl3_quant_rate_x2(K)
    states = np.asarray(states)
    if states.ndim < 1 or states.shape[-1] != 256 or states.dtype != np.uint16:
        raise ValueError("states must be uint16 [..., 256] in ring order")
    end = np.arange(1, 257) * rate_x2 // 2
    step = np.diff(end, prepend=0)
    prefix = (np.roll(states, 1, axis=-1).astype(np.int32) << step) & 65535
    mask = (1 << step) - 1
    if np.any((states & ~mask) != prefix):
        raise ValueError("states are not a closed EXL3 trellis path")
    position = np.arange(128 * rate_x2)
    i = np.searchsorted(end, position, side="right")
    bits = ((states[..., i] >> (end[i] - 1 - position)) & 1).astype(np.uint8)
    byte_stream = np.ascontiguousarray(np.packbits(bits, axis=-1, bitorder="big"))
    words = byte_stream.view(">u4").astype(np.uint32)
    # Use explicit low/high ordering rather than depending on host endianness.
    halves = np.empty((*words.shape[:-1], 2 * words.shape[-1]), dtype=np.uint16)
    halves[..., ::2], halves[..., 1::2] = words, words >> 16
    return halves.view(np.int16)


def _resolve_backend(preference):
    if isinstance(preference, VulkanBackend):
        return preference.exl3_quantize_tiles
    if not isinstance(preference, str) or preference not in ("auto", "vulkan", "metal"):
        raise ValueError("backend must be 'auto', 'vulkan', 'metal', or a VulkanBackend")
    if preference in ("auto", "metal"):
        from . import metal_kernels

        mx = metal_kernels.mx
        if mx is not None and mx.metal.is_available():
            return metal_kernels.exl3_quantize_tiles_metal
        if preference == "metal":
            raise RuntimeError("Metal EXL3 quantization requires MLX and an Apple Metal device")
    vk = VulkanBackend()
    if not vk.is_available():
        raise RuntimeError(vk.unavailable_reason or "Vulkan EXL3 quantization unavailable")
    return vk.exl3_quantize_tiles


def quantize_tiles(tiles, K, *, backend="auto"):
    """Quantize [tiles, 256] ring values; return int16 words and uint16 states."""
    _exl3_quant_rate_x2(K)
    return _resolve_backend(backend)(tiles, K)


def _wht_last(x: np.ndarray) -> np.ndarray:
    """Sylvester WHT, normalized independently on each last-axis block of 128."""
    blocks = np.array(x, order="C", copy=True).reshape(-1, 128)
    for stride in (1, 2, 4, 8, 16, 32, 64):
        pair = blocks.reshape(-1, 2, stride)
        a, b = pair[:, 0].copy(), pair[:, 1]
        pair[:, 0] = a + b
        pair[:, 1] = a - b
    blocks *= 128 ** -0.5
    return blocks.reshape(x.shape)


def _forward_basis(w, suh, svh):
    # Wrot = H128 diag(suh) W diag(svh) H128, with independent H128 blocks.
    return _wht_last(_wht_last((w * suh[:, None]).T).T * svh)


def _inverse_basis(rotated, suh, svh):
    return _wht_last(_wht_last(rotated).T).T * suh[:, None] * svh


def _encode_rows(target, K, quantize):
    rows, cols = target.shape
    values = target.reshape(rows // 16, 16, cols // 16, 16).transpose(0, 2, 1, 3)
    tiles = values.reshape(-1, 256)[:, _RING_TO_ROW]
    words, states = quantize(np.ascontiguousarray(tiles, dtype=np.float32), K)
    recon = _mul1_table()[states[:, _ROW_TO_RING]].reshape(rows // 16, cols // 16, 16, 16)
    return words.reshape(rows // 16, cols // 16, -1), recon.transpose(0, 2, 1, 3).reshape(rows, cols)


def _hessian(H, n):
    mx = _mlx_for(H)
    if mx is not None and H.dtype == mx.bfloat16:
        H = H.astype(mx.float32)
    raw = np.asarray(H)
    if raw.shape != (n, n) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError(f"H must be a finite real [{n}, {n}] input Hessian")
    h = np.asarray(raw, dtype=np.float64)
    peak = np.max(np.abs(h))
    if peak:
        h = h / peak  # Objective is invariant under a positive scalar multiple.
    if not np.allclose(h, h.T, rtol=1e-6, atol=1e-9):
        raise ValueError("H must be symmetric")
    return 0.5 * (h + h.T)


def _hessian_cholesky(h, suh):
    signed = h * suh[:, None] * suh
    rotated = _wht_last(_wht_last(signed).T).T
    rotated = (rotated + rotated.T) * 0.5
    # An empirical H can be singular. Use small diagonal damping only if
    # necessary; reject matrices with genuine negative curvature.
    try:
        return np.linalg.cholesky(rotated)
    except np.linalg.LinAlgError:
        try:
            rotated.flat[:: len(h) + 1] += 1e-7
            return np.linalg.cholesky(rotated)
        except np.linalg.LinAlgError as exc:
            raise ValueError("H must be positive semidefinite") from exc


def _energy(x):
    return float(np.sum(np.square(x, dtype=np.float64)))


def _sqnr(reference, reconstructed):
    signal = _energy(reference)
    error = _energy(np.asarray(reference, dtype=np.float64) - reconstructed)
    if error == 0:
        return float("inf")
    return 10 * np.log10(signal / error).item() if signal else float("-inf")


def quantize_matrix_exl3(W_in_out, K, *, H=None, seed=42, apply_out_scales=True, backend="auto") -> dict:
    """Quantize a real [In, Out] matrix (both axes positive multiples of 128).

    H is the optional [In, In] input Gram/Hessian, so its loss is
    tr((W-W_hat).T @ H @ (W-W_hat)). With no H, tiles are independent.
    Results use the input's NumPy or MLX array family, with separate FP16 signs
    and scales. The FP16 scales are included in the measured original-basis
    SQNR. Disable scaling to encode directly in the unit mul1 codebook range.
    """
    rate_x2 = _exl3_quant_rate_x2(K)
    mx = _mlx_for(W_in_out)
    if mx is not None and W_in_out.dtype == mx.bfloat16:
        reference = np.asarray(W_in_out.astype(mx.float32))
    else:
        reference = np.asarray(W_in_out)
    if reference.dtype.kind not in "fiu":
        raise ValueError("W_in_out must be a finite real [In, Out] matrix")
    with np.errstate(over="ignore"):
        w = _float_input(reference)
    if w.ndim != 2 or not all(n and n % 128 == 0 for n in w.shape) or not np.isfinite(w).all():
        raise ValueError("W_in_out must fit in float32, with In and Out positive multiples of 128")
    k, n = w.shape
    rng = np.random.default_rng(seed)
    suh = (2 * rng.integers(0, 2, size=k) - 1).astype(np.float16)
    svh = (2 * rng.integers(0, 2, size=n) - 1).astype(np.float16)
    h = None if H is None else _hessian(H, k)
    # H=c*I gives the same objective and no feedback. Treat a zero H as
    # uncalibrated (every possible result has zero calibration loss).
    if h is not None and np.array_equal(h, np.eye(k) * h[0, 0]) and h[0, 0] >= 0:
        h = None
    cholesky = None if h is None else _hessian_cholesky(h, suh)
    quantize = _resolve_backend(backend)

    if apply_out_scales:
        rms = np.sqrt(np.mean(np.square(reference, dtype=np.float64), axis=0))
        target = (reference / np.where(rms > 0, rms, 1)).astype(np.float32)
    else:
        target = w
    with np.errstate(over="ignore", invalid="ignore"):
        rotated = _forward_basis(target, suh, svh)
    if cholesky is None:
        trellis, decoded = _encode_rows(rotated, K, quantize)
    else:
        trellis = np.empty((k // 16, n // 16, 8 * rate_x2), np.int16)
        decoded = np.empty_like(rotated, dtype=np.float16)
        # If Hrot=C Cᵀ, then each block g contributes ||C[:,g]ᵀ E||².
        # Sweep from the last block and subtract the already known error in
        # that term by shifting the current target (E = rotated - decoded).
        error = np.zeros(rotated.shape, dtype=np.float64)
        for start in range(k - 16, -1, -16):
            sl = slice(start, start + 16)
            rest = slice(start + 16, None)
            rhs = cholesky[rest, sl].T @ error[rest]
            correction = np.linalg.solve(cholesky[sl, sl].T, rhs)
            trellis[start // 16:start // 16 + 1], decoded[sl] = _encode_rows(
                rotated[sl] + correction, K, quantize,
            )
            error[sl] = rotated[sl] - decoded[sl]

    base = _inverse_basis(decoded.astype(np.float32), suh, svh)
    scales = np.ones(n, dtype=np.float16)
    if apply_out_scales:
        base64 = base.astype(np.float64)
        weighted_base = base64 if h is None else h @ base64
        dot = np.sum(reference * weighted_base, axis=0)
        power = np.sum(base64 * weighted_base, axis=0)
        fitted = np.divide(dot, power, out=np.zeros_like(dot), where=power > 0)
        # A channel can lie in the calibration nullspace. Use the ordinary
        # refit there; the weighted loss does not constrain its scale.
        fallback = power <= 0
        if np.any(fallback):
            qb = base64[:, fallback]
            denom = np.sum(qb * qb, axis=0)
            fitted[fallback] = np.divide(np.sum(reference[:, fallback] * qb, axis=0), denom,
                                         out=np.zeros_like(denom), where=denom > 0)
        limit = np.finfo(np.float16).max
        scales = np.clip(fitted, -limit, limit).astype(np.float16)
    result = dict(trellis=trellis, suh=suh, svh=svh, out_scales=scales)
    if mx is not None:
        result = {key: mx.array(value) for key, value in result.items()}
    result["sqnr_db"] = _sqnr(reference, base * scales)
    return result


def _selftest(backend):
    rng = np.random.default_rng(42)
    w = rng.standard_normal((256, 256), dtype=np.float32)
    x = rng.standard_normal((16, 256), dtype=np.float32)
    reference = x @ w
    result = quantize_matrix_exl3(w, 2, backend=backend)
    decode = _resolve_backend(backend)
    # Independently validate the native packing and check every emitted code.
    t, u, v, s = (result[key] for key in ("trellis", "suh", "svh", "out_scales"))
    rms = np.sqrt(np.mean(np.square(w, dtype=np.float64), axis=0))
    rotated = _forward_basis((w / rms).astype(np.float32), u, v)
    words, states = decode(np.ascontiguousarray(rotated[:16, :16].ravel()[_RING_TO_ROW][None]), 2)
    np.testing.assert_array_equal(words, pack_trellis(states, 2))
    np.testing.assert_array_equal(words[0], t[0, 0])
    print(f"EXL3 mul1 2 bpw, {w.shape}: SQNR {result['sqnr_db']:.2f} dB")
    if result["sqnr_db"] < 8:
        raise AssertionError("Unexpectedly low SQNR for unit Gaussian 2 bpw")
    try:
        import mlx.core as mx
        from exl3_mlx.linear import EXL3Linear
        from exl3_mlx.trellis import reconstruct
    except (ImportError, OSError):
        mx = None
    if mx is None or not mx.metal.is_available():
        print("Upstream MLX round-trip skipped (exl3_mlx/Metal not available)")
        return
    mt, mu, mv, ms, mx_x = map(mx.array, (t, u, v, s, x))
    actual = np.asarray(EXL3Linear(mt, mu, mv, codebook="mul1")(mx_x) * ms)
    block = np.asarray(reconstruct(mt[:1, :1], codebook="mul1", dtype=mx.float16))
    np.testing.assert_array_equal(block.ravel(), _mul1_table()[states[0, _ROW_TO_RING]])
    cosine = np.vdot(actual, reference) / np.sqrt(_energy(actual) * _energy(reference))
    if cosine < 0.9:
        raise AssertionError(f"Unexpectedly low EXL3Linear cosine: {cosine:.6f}")
    print(f"Upstream EXL3Linear cosine {cosine:.6f}; first tile FP16 decode exact")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="run the synthetic EXL3 round-trip")
    parser.add_argument("--backend", default="auto", choices=("auto", "metal", "vulkan"))
    parser.add_argument("--input", help="Input FP32 .npy matrix [In, Out]")
    parser.add_argument("--output", help="Output .npz archive (trellis, signs, scales and SQNR)")
    parser.add_argument("--bpw", type=float, choices=QUANTIZE_RATES, default=2.5)
    parser.add_argument("--hessian", help="Optional [In, In] calibration Gram matrix (.npy)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.selftest:
        if args.input or args.output or args.hessian:
            parser.error("--selftest cannot be combined with matrix input/output")
        _selftest(args.backend)
        return
    if not args.input or not args.output:
        parser.error("provide --input and --output, or use --selftest")
    try:
        weights = np.load(args.input, allow_pickle=False)
        hessian = np.load(args.hessian, allow_pickle=False) if args.hessian else None
        result = quantize_matrix_exl3(weights, args.bpw, H=hessian, seed=args.seed, backend=args.backend)
        with open(args.output, "wb") as out:
            np.savez(out, **result)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"quantize: {exc}\n")


if __name__ == "__main__":
    main()
