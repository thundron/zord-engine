"""Synthetic EXL3 encoder proofs; no checkpoint or model downloads."""
from __future__ import annotations

from contextlib import ExitStack
import os
import unittest
from unittest.mock import patch

import numpy as np

from zord_engine import SERVER_VERSION, VulkanBackend, VulkanEXL3Linear, __version__, quantize_matrix_exl3
from zord_engine import exl3_quantizer as q


# Regression floors, not the unattainable over-Shannon requirements. Gaussian
# SQNR is bounded asymptotically by 6.02*bpw dB (before small metadata overhead).
QUALITY = {1: (4.4, .79), 1.5: (7.0, .89), 2: (9.5, .94),
           2.5: (11.8, .96), 3: (14.2, .975)}


def _reference_decode(t):
    """Independent ring-bit extraction via a doubled MSB-first Python bitstream."""
    tin, tout, length = t.shape
    rate_x2 = length // 8
    rings = np.empty((tin, tout, 256), dtype=np.uint16)
    cells = np.empty((tin * 16, tout * 16), dtype=np.float16)
    for i, j in np.ndindex(tin, tout):
        u16 = [int(x) for x in t[i, j].view(np.uint16)]
        bits = "".join(f"{a | b << 16:032b}" for a, b in zip(u16[::2], u16[1::2]))
        all_bits = bits + bits
        end = len(bits) + np.arange(1, 257) * rate_x2 // 2
        rings[i, j] = [int(all_bits[p - 16:p], 2) for p in end]
    for r, c in np.ndindex(16, 16):
        # Upstream fragment lane: 8 columns, four row pairs, eight sublanes.
        pos = 32 * (c & 7) + 8 * ((r & 7) >> 1) + (r & 1) + 2 * (r >> 3) + 4 * (c >> 3)
        hashed = rings[:, :, pos].astype(np.uint64) * 0x83DCD12D & 0xFFFFFFFF
        b = sum((hashed >> shift) & 255 for shift in range(0, 32, 8))
        a, b0 = np.array([0x1eee, 0xc931], dtype=np.uint16).view(np.float16).astype(np.float64)
        cells[r::16, c::16] = (a * (1024 + b) + b0).astype(np.float16)
    return rings, cells


def _base_weights(cells, u, v):
    # Reference via matrix multiplication, not the quantizer's WHT code.
    h = np.ones((1, 1), dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h /= np.sqrt(128)
    k, n = cells.shape
    base = (cells.astype(np.float32).reshape(k, n // 128, 128) @ h).reshape(k, n)
    base = (base.T.reshape(n, k // 128, 128) @ h).reshape(n, k).T
    return base * u[:, None] * v


def _cosine(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class TestEXL3QuantizerValidation(unittest.TestCase):
    def test_api_validation(self):
        self.assertEqual(__version__, "1.20.0")
        self.assertEqual(SERVER_VERSION, __version__)
        x = np.zeros((128, 128), np.float32)
        for w, rate in ((x, 7), (x, 1.25), (x, True), (x[:127], 1), (x + np.nan, 2),
                        (x.astype(complex), 3), (x.flatten(), 2)):
            with self.subTest(w=w.shape, rate=rate), self.assertRaises(ValueError):
                quantize_matrix_exl3(w, rate)
        for h in (np.eye(16), np.eye(128) + np.triu(np.ones((128, 128)), k=1), -np.eye(128)):
            with self.assertRaises(ValueError):
                quantize_matrix_exl3(x, 2, H=h)
        with self.assertRaises(ValueError):
            quantize_matrix_exl3(x, 2, backend="mlx")
        with self.assertRaises(ValueError):
            bad = np.zeros(256, dtype=np.uint16)
            bad[-1] = 100
            q.pack_trellis(bad, 1.5)


class TestNativeEXL3Quantizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vk = VulkanBackend()
        cls.vulkan = cls.vk.is_available()
        if not cls.vulkan and (os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1"
                               or os.environ.get("ZORD_VK_LIBRARY") or os.environ.get("ZORD_VK_SPV_DIR")):
            raise RuntimeError(cls.vk.unavailable_reason)
        cls.mx = cls.upstream = cls.upstream_decode = None
        try:
            import mlx.core as mx
            if mx.metal.is_available():
                cls.mx = mx
                from exl3_mlx.linear import EXL3Linear
                from exl3_mlx.trellis import reconstruct
                cls.upstream = EXL3Linear
                cls.upstream_decode = staticmethod(reconstruct)
        except (ImportError, OSError):
            if os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1":
                raise
        if os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1" and cls.upstream is None:
            raise RuntimeError("Live upstream MLX EXL3 tests were required")
        if cls.mx is None and not cls.vulkan:
            raise unittest.SkipTest(cls.vk.unavailable_reason or "No native quantization device")
        cls.backend = "metal" if cls.mx is not None else cls.vk

    def _infer_both(self, t, u, v, s, x, expected):
        if self.upstream is not None:
            mt, mu, mv, ms, mx_x = map(self.mx.array, (t, u, v, s, x))
            # This upstream revision has no out_scales constructor argument.
            upstream = np.asarray(self.upstream(mt, mu, mv, codebook="mul1")(mx_x) * ms)
            np.testing.assert_allclose(upstream, expected, rtol=0, atol=5e-3)
        else:
            upstream = None
        if self.vulkan:
            with ExitStack() as stack:
                layer = VulkanEXL3Linear(t, u, v, out_scales=s, backend=self.vk)
                stack.callback(layer.close)
                native = np.asarray(layer(x))
                np.testing.assert_allclose(native, expected, rtol=0, atol=5e-3)
                if upstream is not None:
                    np.testing.assert_allclose(upstream, native, rtol=0, atol=5e-3)
        else:
            native = None
        return upstream, native

    def test_matrix_roundtrip_all_rates(self):
        for k, n in ((256, 256), (512, 256)):
            rng = np.random.default_rng(k + n)
            w = rng.standard_normal((k, n), dtype=np.float32)
            x = rng.standard_normal((24, k), dtype=np.float32) / np.sqrt(k).astype(np.float32)
            expected = x @ w
            # Where both are available, exercise the complete Metal and
            # Vulkan encoders (not just one encoder and both decoders).
            backend = self.vk if k == 512 and self.vulkan else self.backend
            quantize = q._resolve_backend(backend)
            for rate, (sqnr_floor, cosine_floor) in QUALITY.items():
                with self.subTest(shape=w.shape, bpw=rate):
                    traces = []

                    def trace(tile_values, bpw):
                        packed, states = quantize(tile_values, bpw)
                        traces.append(states)
                        return packed, states

                    with patch.object(q, "_resolve_backend", return_value=trace):
                        result = quantize_matrix_exl3(w, rate, backend=backend)
                    t, u, v, s = (result[key] for key in ("trellis", "suh", "svh", "out_scales"))
                    self.assertEqual((t.shape, t.dtype), ((k // 16, n // 16, int(16 * rate)), np.int16))
                    for a, shape in ((u, (k,)), (v, (n,)), (s, (n,))):
                        self.assertEqual((a.shape, a.dtype), (shape, np.float16))
                    self.assertTrue(np.all(np.abs(u) == 1) and np.all(np.abs(v) == 1))
                    ring, cells = _reference_decode(t)
                    states = np.concatenate(traces, axis=0).reshape(ring.shape)
                    np.testing.assert_array_equal(ring, states)
                    np.testing.assert_array_equal(t, q.pack_trellis(states, rate))
                    if self.upstream_decode is not None:
                        got = np.asarray(self.upstream_decode(self.mx.array(t), codebook="mul1", dtype=self.mx.float16))
                        np.testing.assert_array_equal(got.view(np.uint16), cells.view(np.uint16))
                    w_hat = _base_weights(cells, u, v) * s
                    sqnr = 10 * np.log10(np.sum(w.astype(np.float64) ** 2) / np.sum((w.astype(np.float64) - w_hat) ** 2))
                    self.assertAlmostEqual(result["sqnr_db"], sqnr, places=5)
                    self.assertGreaterEqual(sqnr, sqnr_floor)
                    ref_output = x @ w_hat
                    upstream, native = self._infer_both(t, u, v, s, x, ref_output)
                    for actual in (upstream, native, ref_output):
                        if actual is not None:
                            self.assertGreaterEqual(_cosine(actual, expected), cosine_floor)
                    difference = (f", Metal/Vulkan max diff {np.max(np.abs(upstream - native)):.2g}"
                                  if upstream is not None and native is not None else "")
                    label = "vulkan" if isinstance(backend, VulkanBackend) else backend
                    print(f"\nEXL3 {k}x{n} @ {rate:g} bpw ({label}): {sqnr:.2f} dB, "
                          f"cosine {_cosine(ref_output, expected):.5f}{difference}")

    def test_tile_encoders_all_rates(self):
        rng = np.random.default_rng(71)
        tiles = rng.standard_normal((17, 256), dtype=np.float32)  # exercise a partial second chunk
        backends = (["metal"] if self.mx is not None else []) + ([self.vk] if self.vulkan else [])
        for backend in backends:
            with self.assertRaises((ValueError, RuntimeError)):
                q.quantize_tiles(tiles + np.nan, 2, backend=backend)
            if self.mx is not None:
                p, s = q.quantize_tiles(self.mx.array(tiles[:2]), 1.5, backend=backend)
                self.assertEqual((p.dtype, s.dtype), (self.mx.int16, self.mx.uint16))
                np.testing.assert_array_equal(np.asarray(p), q.pack_trellis(s, 1.5))
            for rate in q.QUANTIZE_RATES:
                with self.subTest(backend=backend, bpw=rate):
                    t, states = q.quantize_tiles(tiles, rate, backend=backend)
                    np.testing.assert_array_equal(t, q.pack_trellis(states, rate))
                    decoded, cells = _reference_decode(t[None])
                    np.testing.assert_array_equal(decoded[0], states)
                    if self.upstream_decode is not None:
                        got = self.upstream_decode(self.mx.array(t[None]), dtype=self.mx.float16)
                        np.testing.assert_array_equal(np.asarray(got).view(np.uint16), cells.view(np.uint16))
                    # Reject a trivially valid but input-independent ring.
                    self.assertLess(float(np.mean((tiles - q._mul1_table()[states]) ** 2)), .45)

    def test_channel_scale_refit_and_array_family(self):
        rng = np.random.default_rng(59)
        w = rng.standard_normal((256, 256), dtype=np.float32)
        w *= np.geomspace(.04, 8, 256, dtype=np.float32)
        w[:, 0] = 0
        if self.mx is not None:
            # Inputs and outputs should work directly as MLX arrays, including
            # bfloat16 weights, while EXL3 metadata stays float16.
            weights = self.mx.array(w).astype(self.mx.bfloat16)
            w = np.asarray(weights.astype(self.mx.float32))
        else:
            weights = w
        result = quantize_matrix_exl3(weights, 2.5, backend=self.backend)
        metadata = [result[key] for key in ("trellis", "suh", "svh", "out_scales")]
        if self.mx is not None:
            self.assertTrue(all(isinstance(a, self.mx.array) for a in metadata))
        t, u, v, s = map(np.asarray, metadata)
        self.assertEqual(s[0], 0)
        _, cells = _reference_decode(t)
        base = _base_weights(cells, u, v).astype(np.float64)
        ideal = np.sum(w * base, axis=0) / np.sum(base * base, axis=0)
        # The independently computed FWHT may differ slightly in FP32 before
        # FP16 refit. The emitted scale should be a nearest half-precision fit.
        np.testing.assert_allclose(s, ideal, rtol=5e-4, atol=1e-7)

    def test_ldlq_improves_calibration_loss(self):
        rng = np.random.default_rng(49)
        w = rng.standard_normal((256, 256), dtype=np.float32)
        x = rng.standard_normal((256, 40), dtype=np.float32) / np.sqrt(40)
        x = np.concatenate((x, np.eye(256, dtype=np.float32) * 0.25), axis=1)
        hessian = x @ x.T
        errors = []
        for h in (np.eye(256), hessian):
            result = quantize_matrix_exl3(w, 2, H=h, apply_out_scales=False, backend=self.backend)
            t, u, v, s = (result[key] for key in ("trellis", "suh", "svh", "out_scales"))
            np.testing.assert_array_equal(s, np.ones_like(s))
            _, cells = _reference_decode(t)
            w_hat = _base_weights(cells, u, v)
            errors.append(np.linalg.norm((w - w_hat).T @ x))
        self.assertLess(errors[1], 0.9 * errors[0])
        print(f"\nEXL3 weighted error: identity {errors[0]:.3f}, LDLQ {errors[1]:.3f}")


if __name__ == "__main__":
    unittest.main()
