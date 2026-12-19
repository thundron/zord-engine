"""Bounded live proofs for the v1.17 packed projection paths (no checkpoints)."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
import os
import resource
import subprocess
import sys

import numpy as np
import pytest


RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)


def _live(probe, *args):
    p = subprocess.run(
        [sys.executable, "-c", "import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])",
         str(Path(__file__)), probe, *map(str, args)], capture_output=True, text=True, timeout=60,
    )
    if p.returncode == 77:
        pytest.skip(p.stdout.strip())
    assert p.returncode == 0, p.stdout + p.stderr
    print(p.stdout.strip())


def _unavailable(reason, requirement):
    if os.environ.get(requirement) == "1":
        pytest.fail(reason)
    print(reason)
    raise SystemExit(77)


def _metal():
    try:
        import mlx.core as mx
        from exl3_mlx.linear import EXL3Linear
    except (ImportError, OSError):
        _unavailable("Metal EXL3 oracle unavailable", "ZORD_EXL3_REQUIRE_METAL")
    if not mx.metal.is_available():
        _unavailable("Metal device unavailable", "ZORD_EXL3_REQUIRE_METAL")
    mx.set_default_device(mx.gpu)
    mx.set_cache_limit(0)
    return mx, EXL3Linear


def _vk():
    from zord_engine.vulkan_backend import VulkanBackend

    vk = VulkanBackend()
    if not vk.is_available():
        _unavailable(vk.unavailable_reason, "ZORD_VK_REQUIRE_LIVE")
    return vk


def _peak(label):
    scale = 1024**2 if sys.platform == "darwin" else 1024
    mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    assert mib < 250, (label, mib)
    print(f"{label}: {mib:.1f} MiB peak RSS")


def _near(got, expected):
    assert got.shape == expected.shape
    diff = np.max(np.abs(got - expected))
    assert diff < 5e-4, float(diff)
    return diff


def _weights(rng, k, n, rate):
    trellis = rng.integers(0, 65536, (k // 16, n // 16, int(16 * rate)), dtype=np.uint16)
    suh, svh = [(rng.uniform(.8, 1.1, size) * rng.choice([-1, 1], size)).astype(np.float32)
                for size in (k, n)]
    scale = rng.uniform(.03, .07, n).astype(np.float32)
    return trellis, suh, svh, scale


def _exl3_parity(device):
    mx, upstream = _metal()
    from zord_engine import deepseek_loader as loader, metal_kernels as kernels

    vk = _vk() if device == "vulkan" else None
    rng = np.random.default_rng(117)
    worst = 0.0
    for rate in RATES:
        # Non-power-of-two K tests uneven splits and, for B=8, the SRAM chunk tail.
        k, n = 1280, 256
        w, suh, svh, scale = _weights(rng, k, n, rate)
        if device == "metal":
            # Contiguous, but the trellis starts at a non-16-byte buffer offset.
            padded = np.pad(w.reshape(-1), (2, 0)).view(np.int16)
            ring = mx.array(padded)[2:].reshape(w.shape) if rate == 3.5 else mx.array(w)
        else:
            ring = mx.array(w)
        signs = mx.array(suh), mx.array(svh)
        scale_mx = mx.array(scale)
        bias = rng.normal(0, .01, n).astype(np.float32)
        bias_mx = mx.array(bias)
        oracle = upstream(ring, *signs)
        for b in (1, 8, 9) if rate == 3.5 else (1, 8):
            x = rng.normal(0, .08, (1, b, k)).astype(np.float32)
            inp = mx.array(x)
            expected = np.asarray(oracle(inp) * scale_mx + bias_mx)
            if vk is not None:
                with ExitStack() as stack:
                    def upload(array):
                        h = vk.buf_create(array)
                        stack.callback(vk.buf_destroy, h)
                        return h

                    operands = [upload(a) for a in (x, w, suh, svh, scale, bias)]
                    actual = np.empty((1, b, n), dtype=np.float32)
                    out = vk.buf_create_empty(actual.nbytes)
                    stack.callback(vk.buf_destroy, out)
                    before = vk.stats()
                    with vk.batch() as recorder:
                        recorder.exl3_mul1_qmm_epilogue(*operands, out, b, k, n, int(2 * rate))
                    after = vk.stats()
                    assert after["total_submits"] - before["total_submits"] == 1
                    dispatches = after["total_batched_dispatches"] - before["total_batched_dispatches"]
                    if sys.platform == "darwin":
                        assert dispatches == (2 if b > 8 else 1)
                    else:
                        assert dispatches in ((2, 3) if b > 8 else (1, 2, 3))
                    vk.buf_read_into(out, actual)
                    if rate == 3.5 and b in (8, 9):
                        # Check post-cast bias against the FP32 Vulkan result in
                        # both the fused kernel and the larger-batch fallback.
                        from zord_engine._vulkan_common import round_precision

                        raw = np.empty_like(actual)
                        with vk.batch() as recorder:
                            recorder.exl3_mul1_qmm(*operands[:-1], out, b, k, n, int(2 * rate))
                        vk.buf_read_into(out, raw)
                        for dtype in ("float16", "bfloat16"):
                            with vk.batch() as recorder:
                                recorder.exl3_mul1_qmm_epilogue(*operands, out, b, k, n, int(2 * rate),
                                                               rounding=dtype)
                            typed = np.empty_like(actual)
                            vk.buf_read_into(out, typed)
                            rounded = round_precision(raw, dtype) + round_precision(bias, dtype)
                            np.testing.assert_array_equal(typed, round_precision(rounded, dtype))
            else:
                proj = loader.EXL3LinearAdapter(ring, *signs, out_scales=scale_mx, bias=bias_mx)
                orig = kernels._metal_kernel
                calls = []

                def observe(name, *args):
                    calls.append(name)
                    return orig(name, *args)

                def no_hadamard(*args, **kwargs):
                    pytest.fail("Small EXL3 batches must not launch a standalone Metal Had128")

                with pytest.MonkeyPatch.context() as patch:
                    if b <= 8:
                        patch.setattr(kernels, "_metal_kernel", observe)
                        patch.setattr(mx, "hadamard_transform", no_hadamard)
                    actual = np.asarray(proj(inp))
                if b <= 8:
                    assert calls == ["exl3_mul1_qmm_fused"]
            worst = max(worst, _near(actual, expected))
    print(f"{device} EXL3: max absolute error {worst:.3g} at 9 bitrates (B=1 and 8)")
    _peak(device)


def test_metal_fused_had128_live():
    _live("_exl3_parity", "metal")


def test_vulkan_fused_had128_live():
    _live("_exl3_parity", "vulkan")


# Frozen v1.15 single-row postpass, timed with its original split-K dot kernel
# (still shared by the larger-batch prefill path) and MLX input transform.
_V115_POST = r"""
    #pragma clang fp contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.x * 128u;
    float4 v = zord_exl3_load128(inner + c, lane);
    for (uint p = 1u; p < PARTS; ++p) v += zord_exl3_load128(inner + p * N + c, lane);
    v = zord_exl3_had128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = c + lane + j * 32u;
        out[col] = v[j] * float(svh[col]);
    }
"""


def _metal_time():
    mx, _ = _metal()
    from zord_engine import metal_kernels as mk

    n = k = 2048
    rate = 3
    rng = np.random.default_rng(170)
    w, suh, svh, _ = _weights(rng, k, n, rate)
    x, w, suh, svh = map(mx.array, (rng.normal(0, .05, (1, k)).astype(np.float32), w, suh, svh))
    mx.eval(x, w, suh, svh)

    def baseline():
        # Include the old wrapper's dimension/device checks and cache lookups.
        k, n = mk._exl3_matrix_dims(w, suh, svh)
        assert x.shape[-1] == k and x.dtype in mk._EXL3_FLOATS and mk._metal_ready()
        dot = mk._metal_kernel("exl3_mul1_qmm", ("x", "packed"), mk._EXL3_QMM_SRC,
                               mk._EXL3_MUL1_HEADER + mk._EXL3_TILE_HEADER)
        post = mk._metal_kernel("exl3_v115_post", ("inner", "svh"), _V115_POST, mk._EXL3_ROT_HEADER)
        y, = dot(inputs=[mk._exl3_had128(x * suh), w.view(mx.uint32)],
                 template=[("K", k), ("N", n), ("B", 1), ("M", 1), ("PARTS", 4), ("RATE", 2 * rate)],
                 grid=(n * 2, 1, 4), threadgroup=(128, 1, 1),
                 output_shapes=[(4, 1, n)], output_dtypes=[mx.float32])
        result, = post(inputs=[y, svh], template=[("PARTS", 4), ("N", n)], grid=(n // 4, 1, 1),
                       threadgroup=(32, 1, 1), output_shapes=[(1, n)], output_dtypes=[mx.float32])
        return result

    def fused():
        return mk.exl3_mul1_qmm_metal(x, w, suh, svh)

    _near(np.asarray(fused()), np.asarray(baseline()))  # Compile and warm both paths.
    samples = ([], [])
    for i in range(21):
        # Alternate order with a fixed, millisecond-scale workload on the shared GPU.
        for j in (i % 2, 1 - i % 2):
            start = perf_counter()
            mx.eval((baseline, fused)[j]())
            samples[j].append(perf_counter() - start)
    old, new = map(median, samples)
    # Packed weight bytes divided by synchronous latency, not measured DRAM traffic.
    gb = w.nbytes / 1e9
    print(f"Metal 2048x2048, {rate} bpw: v1.15 {old * 1e3:.3f} ms ({gb / old:.2f} effective GB/s), "
          f"v1.17 {new * 1e3:.3f} ms ({gb / new:.2f} effective GB/s), {old / new:.2f}x")
    _peak("Metal timing")


def test_metal_single_matrix_timing():
    _live("_metal_time")


def _vk_dense_parity():
    vk = _vk()
    rng = np.random.default_rng(172)
    n = 19
    worst = 0.0
    for k in (512, 513, 73, 1):
        x = rng.normal(0, .15, (3, k)).astype(np.float32)
        wf = rng.normal(0, .15, (n, k)).astype(np.float32)
        bits = (wf.view(np.uint32) >> 16).astype(np.uint16)
        expected = x @ (bits.astype(np.uint32) << 16).view(np.float32).T
        worst = max(worst, _near(vk.gemv_bf16(x, bits), expected))
        if k % 2:
            packed = bits[:, ::2].astype(np.uint32)
            packed[:, :k // 2] |= bits[:, 1::2].astype(np.uint32) << 16
            packed[:, -1] |= np.uint32(0x7FC00000)  # Padding is not a BF16 input.
            worst = max(worst, _near(vk.gemv_bf16(x, packed), expected))
    for gs in (32, 64):
        # 6-bit odd-group rows exercise the alignment head/tail as well as
        # 6-word groups spanning adjacent uvec4s; even rows test aligned packs.
        for groups in (9, 8):
            k = gs * groups
            x = rng.normal(0, .15, (3, k)).astype(np.float32)
            for bits in (4, 6, 8):
                q = rng.integers(0, 1 << bits, (n, k), dtype=np.uint8)
                lane_bits = np.unpackbits(q[..., None], axis=-1, bitorder="little")[..., :bits]
                packed = np.packbits(lane_bits.reshape(n, -1), axis=-1, bitorder="little").view(np.uint32)
                scale = rng.uniform(.05, .2, (n, groups)).astype(np.float32) / (1 << bits)
                bias = rng.uniform(-.1, .0, (n, groups)).astype(np.float32)
                for dtype in ("float32", "float16", "bfloat16"):
                    if dtype == "bfloat16":
                        from zord_engine._vulkan_common import bf16_bits

                        s, b = bf16_bits(scale), bf16_bits(bias)
                        sf, bf = ((a.astype(np.uint32) << 16).view(np.float32) for a in (s, b))
                    else:
                        s, b = scale.astype(dtype), bias.astype(dtype)
                        sf, bf = s.astype(np.float32), b.astype(np.float32)
                    dense = q * np.repeat(sf, gs, axis=1) + np.repeat(bf, gs, axis=1)
                    got = vk.qmm_dense_affine(x, packed, s, b, bits=bits, group_size=gs,
                                              metadata_dtype="bfloat16" if dtype == "bfloat16" else "float16")
                    worst = max(worst, _near(got, x @ dense.T))
    print(f"Vulkan dense kernels: max absolute error {worst:.3g}")
    _peak("Vulkan dense")


def test_vulkan_coalesced_dense_live():
    _live("_vk_dense_parity")


def _vk_submit(family, layers):
    from dataclasses import replace

    # The resident path must not import MLX or its training oracle at all.
    for name in ("mlx", "mlx_lm", "exl3_mlx"):
        sys.modules[name] = None
    from zord_engine._vulkan_common import EXL3Linear
    from zord_engine.vulkan_runtime import (
        VulkanDeepSeekRuntime, VulkanQwen4Runtime, build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4,
    )

    vk = _vk()
    layers = int(layers)
    before = vk.resident_buffer_count()
    kwargs = dict(backend=vk, hidden_size=128, vocab_size=128, num_experts=2, top_k=1)
    if family == "qwen4":
        with build_synthetic_vulkan_qwen4(**kwargs) as base:
            weights = base.weights
        # The Qwen builder normally uses dense weights. Replace the QSA
        # output projection so the production decoder hits the new op.
        gdn, qsa = weights.layers
        w, suh, svh, scale = _weights(np.random.default_rng(173), 256, 128, 3)
        attn = qsa.attention
        bias = np.linspace(-0.02, 0.02, 128, dtype=np.float32)
        qsa = replace(qsa, attention=replace(attn, w_o=replace(attn.w_o, kind="exl3", bias=bias,
                                                              value=EXL3Linear(w, suh, svh, scale))))
        templates = (gdn, qsa)
        cfg = replace(weights.config, num_hidden_layers=layers, layer_types=weights.config.layer_types * (layers // 2))
        blocks = tuple(replace(templates[i % 2], layer_idx=i, ple=qsa.ple if i == 1 else None)
                       for i in range(layers))
        cls = VulkanQwen4Runtime
    else:
        with build_synthetic_vulkan_deepseek(**kwargs, engram=False) as base:
            weights = base.weights
        cfg = replace(weights.config, num_hidden_layers=layers)
        blocks = tuple(replace(weights.layers[i % 2], layer_idx=i) for i in range(layers))
        cls = VulkanDeepSeekRuntime

    dispatches = []
    dispatch = vk._context_dispatch

    def observe(name, *args):
        dispatches.append(name)
        return dispatch(name, *args)

    vk._context_dispatch = observe
    with cls(replace(weights, config=cfg, layers=blocks), backend=vk) as rt:
        state = rt.new_state()
        try:
            rt.decode_token(2, state)
            submits = vk.stats()["total_submits"]
            dispatches.clear()
            logits = rt.decode_token(3, state)
            assert np.isfinite(logits).all() and state._device_active
            assert vk.stats()["total_submits"] - submits == 1
            op = "batch_exl3_mul1_qmm_epilogue" if family == "qwen4" else "batch_exl3_mul1_qmm"
            assert op in dispatches
        finally:
            state.close()
    assert vk.resident_buffer_count() == before
    _peak(f"Vulkan {family} {layers}L, 1 submit/token")


@pytest.mark.skipif(sys.platform != "darwin", reason="Exact submit budget is for MoltenVK")
@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
@pytest.mark.parametrize("layers", [2, 40])
def test_one_submit_per_token_without_mlx(family, layers):
    _live("_vk_submit", family, layers)


@pytest.mark.parametrize("model_flag", ["--megazord-dir", "--qwen4-exl3-dir"])
@pytest.mark.parametrize("extra,hayate,bits", [
    ([], None, None), (["--kv-bits", "8"], None, 8), (["--kv-bits", "4"], None, 4),
    (["--kv-hayate", "4,2"], (4.0, 2.0), None),
])
def test_bench_does_not_implicitly_enable_cpu_hayate(monkeypatch, model_flag, extra, hayate, bits):
    pytest.importorskip("mlx.core")
    from zord_engine import bench, qwen4_loader, server

    options = [model_flag, "unused-model", "--dense-bits", "6", *extra]
    seen = []

    class StubRuntime:
        def close(self):
            pass

    def loader(path, **kwargs):
        assert path == "unused-model"
        seen.append(kwargs)
        return StubRuntime()

    monkeypatch.setattr(qwen4_loader, "load_megazord_qwen4", loader)
    monkeypatch.setattr(bench, "load_qwen4_exl3_runtime", loader)
    monkeypatch.setattr(bench, "_build_bench_spec", lambda *a, **k: None)
    monkeypatch.setattr(bench, "run_benchmark", lambda *a, **k: {})
    bench.main([*options, "--format", "json"])
    assert len(seen) == 1 and seen[0]["quantize_dense_bits"] == 6
    assert seen[0]["kv_hayate"] == hayate and seen[0].get("kv_bits") == bits
    parser = server.build_arg_parser()
    qwen, deepseek = server._context_options(parser, parser.parse_args(options))
    assert qwen["kv_hayate"] == hayate and qwen.get("kv_bits") == bits
    assert deepseek.get("mla_quant", (None, None)) == (hayate or (None, None))
