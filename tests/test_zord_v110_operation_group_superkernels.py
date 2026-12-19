"""v1.10 operation groups: tiny live GPU paths and dense ownership regressions."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import gc
import os
import subprocess
import sys
import textwrap
import weakref

import numpy as np
import pytest

from zord_engine._vulkan_common import AffineLinear, bf16_bits, get_process_rss_mb
from zord_engine._vulkan_graph import Graph, GraphScratch
from zord_engine.vulkan_backend import VulkanBackend, VulkanBatch


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    unavailable = (None if backend.is_available() else backend.unavailable_reason)
    if unavailable is None and backend.supports_operation_groups() != (True, True):
        unavailable = "Device/library lacks the v1.10 operation groups"
    if unavailable is not None:
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(unavailable)
        pytest.skip(unavailable)
    return backend


def _affine(rng, n, k, bits, *, group=64, metadata=np.float16):
    """Independent little-endian fixture, deliberately covering straddling fields."""
    codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint32)
    packed = np.zeros((n, k * bits // 32), dtype=np.uint32)
    for i, col in enumerate(codes.T):
        word, shift = divmod(i * bits, 32)
        packed[:, word] |= col << shift
        if shift + bits > 32:
            packed[:, word + 1] |= col >> (32 - shift)
    scales = rng.uniform(.002, .008, (n, k // group)).astype(metadata) / (1 << max(bits - 4, 0))
    biases = (-scales * ((1 << bits) - 1) / 2).astype(metadata)
    return packed, scales.astype(metadata), biases


def _resident(vk, cleanup, array):
    handle = vk.buf_create(array)
    cleanup.callback(vk.buf_destroy, handle)
    return handle


@pytest.mark.parametrize("bits", [None, 4, 6, 8])
@pytest.mark.parametrize("rounding", ["float32", "bfloat16"])
def test_vulkan_rms_projection_standalone_and_recorded(vk, bits, rounding):
    rng = np.random.default_rng(42)
    k, n = (65 if bits is None else 128), 13
    x = rng.normal(0, .3, (1, k)).astype(np.float32)
    norm = rng.normal(.0, .1, k).astype(np.float32)
    eps, add_one = 3e-6, bits != 6
    explicit = vk.rmsnorm(x, norm, eps, add_one=add_one)
    if rounding == "bfloat16":
        explicit = (bf16_bits(explicit).astype(np.uint32) << 16).view(np.float32)
    if bits is None:
        raw = bf16_bits(rng.normal(0, .02, (n, k)).astype(np.float32))
        packed = raw[:, ::2].astype(np.uint32)
        packed[:, :k//2] |= raw[:, 1::2].astype(np.uint32) << 16
        want = vk.gemv_bf16(explicit, raw)
        args, kwargs, op = (packed,), {}, "rmsnorm_gemv_bf16"
    else:
        packed, scales, biases = _affine(rng, n, k, bits, group=32, metadata=np.float32)
        scales = bf16_bits(scales)  # exercise mixed metadata in the host ABI
        want = vk.qmm_dense_affine(explicit, packed, scales, biases, bits=bits, group_size=32, metadata_dtype="bfloat16")
        args, kwargs, op = (packed, scales, biases), {"bits": bits, "group_size": 32}, "rmsnorm_qmm_affine"
    got = getattr(vk, op)(x, norm, *args, eps, add_one=add_one, rounding=rounding,
                           **(kwargs | ({"metadata_dtype": "bfloat16"} if bits else {})))
    atol = 5e-4 if rounding == "bfloat16" else 1e-4
    np.testing.assert_allclose(got, want, atol=atol, rtol=0)

    with ExitStack() as cleanup:
        # Batch FP16/FP32 inference uses exact logical byte ranges. Both BF16
        # arrays must use 16-bit words when the explicit batch mode is selected.
        if bits:
            args = (args[0], args[1], bf16_bits(args[2]))
            kwargs["metadata_dtype"] = "bfloat16"
            want = vk.qmm_dense_affine(explicit, *args, **kwargs)
        hx, hn, *hw = [_resident(vk, cleanup, a) for a in (x, norm, *args)]
        hy = vk.buf_create_empty(n * 4)
        cleanup.callback(vk.buf_destroy, hy)
        before = vk.stats()
        with vk.batch() as rec:
            getattr(rec, op)(hx, hn, *hw, hy, 1, k, n, eps, add_one=add_one, rounding=rounding, **kwargs)
        assert vk.stats()["total_batched_dispatches"] - before["total_batched_dispatches"] == 1
        np.testing.assert_allclose(np.frombuffer(vk.buf_read(hy, n * 4), dtype=np.float32), want.ravel(), atol=atol, rtol=0)


@pytest.mark.parametrize("gb,db,mid,rotate", [(2, 3, 64, True), (3, 4, 128, True), (6, 8, 2048, False)])
def test_affine_expert_parity_and_no_activation_buffers(vk, monkeypatch, gb, db, mid, rotate):
    rng = np.random.default_rng(99)
    k, n = 64, 19
    x = rng.normal(0, .2, (1, k)).astype(np.float32)
    signs = rng.choice([-1, 1], 64).astype(np.float32) if rotate else None
    if rotate:
        x = vk.fwht64_signed(x, signs)
    gu = _affine(rng, 2 * mid, k, gb, group=32)
    dn = _affine(rng, n, mid, db, metadata=np.float32)
    terms = np.array([.31, .69], dtype=np.float32)
    projection = vk.qmm_dense_affine(x, *gu, bits=gb, group_size=32)
    hid = vk.fused_swiglu(projection)
    if rotate:
        hid = vk.fwht64_signed(hid, signs)
    want = vk.qmm_dense_affine(hid, *dn, bits=db)
    got = vk.fused_moe_in_sram(x, gu, dn, gu_bits=gb, dn_bits=db, gu_group=32,
                               down_signs=signs, router_weight=terms[0])
    np.testing.assert_allclose(got, terms[0] * want, atol=5e-4, rtol=0)

    # Fresh scratch, all inputs already resident: only the final output is
    # allocated, even across a weighted top-k accumulation and an SRAM FWHT.
    with ExitStack() as cleanup:
        hx, ht = (_resident(vk, cleanup, a) for a in (x, terms))
        hs = None if signs is None else _resident(vk, cleanup, signs)
        he = [tuple(_resident(vk, cleanup, a) for a in weights) for weights in (gu, dn)]
        scratch = GraphScratch(vk)
        cleanup.callback(scratch.close)
        allocations = []
        allocate = vk.buf_create_empty

        def observe(nbytes):
            allocations.append(nbytes)
            return allocate(nbytes)

        monkeypatch.setattr(vk, "buf_create_empty", observe)
        graph = Graph(SimpleNamespace(backend=vk, graph_scratch=scratch, fused_moe=True))
        entries = [("qmm_dense_affine", h, fmt, {}) for h, fmt in zip(he, [(gb, 32), (db, 64)], strict=True)]
        x_on_device, router = graph.device(hx, 1, k), graph.device(ht, 1, 2)
        acc = None
        for rank in range(len(terms)):
            acc = graph.affine_expert(x_on_device, *entries, mid, n, rounding=("float32",) * 5,
                                      down_signs=hs, router=router, rank=rank, acc=acc)
        before = vk.stats()
        (out,) = graph.run(acc)
        assert vk.stats()["total_batched_dispatches"] - before["total_batched_dispatches"] == 2
        assert allocations == [n * 4]
        np.testing.assert_allclose(out, (terms[0] * want) + (terms[1] * want), atol=5e-4, rtol=0)


def test_operation_group_recording_rejects_bad_dimensions_and_aliases(vk):
    with ExitStack() as cleanup:
        xf = _resident(vk, cleanup, np.ones(64, dtype=np.float32))
        wt = _resident(vk, cleanup, np.zeros((1, 32), dtype=np.uint32))
        stats = vk.stats()
        for width, out in ((4097, wt), (64, xf)):
            with pytest.raises(RuntimeError, match="width|alias"), vk.batch() as rec:
                rec.rmsnorm_gemv_bf16(xf, xf, wt, out, 1, width, 1)
        with pytest.raises(RuntimeError, match="intermediate"), vk.batch() as rec:
            rec.fused_moe_in_sram(xf, wt, wt, wt, wt, wt, wt, None, None, wt, 64, 2049, 64,
                                  gu_bits=4, dn_bits=4)
        assert vk.stats() == stats


def _child(name, *args, block_mlx=False):
    program = """
        import runpy, sys
        if sys.argv[3] == '1':
            sys.modules['mlx'] = sys.modules['mlx_lm'] = sys.modules['exl3_mlx'] = None
        runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[4:])
    """
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(program), str(Path(__file__)), name,
                        str(int(block_mlx)), *map(str, args)], capture_output=True, text=True, timeout=60)
    if p.returncode == 77:
        pytest.skip("Metal unavailable")
    assert p.returncode == 0, p.stdout + p.stderr


def _metal():
    try:
        import mlx.core as mx
    except ImportError:
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        raise SystemExit(77)
    mx.set_default_device(mx.gpu)
    return mx


def test_live_metal_operation_groups(vk):
    _child("_metal_kernels")


def _metal_kernels():
    mx = _metal()
    from zord_engine.hadamard_gptq_moe import QuantizedLinear
    from zord_engine.metal_kernels import (
        fused_moe_in_sram_affine_metal, fused_swiglu_metal, rmsnorm_gemv_bf16_metal, rmsnorm_qmm_affine_metal,
    )
    backend = VulkanBackend()
    rng = np.random.default_rng(65)
    k, n, mid = 64, 11, 64
    for dtype, atol in ((mx.float32, 1e-4), (mx.bfloat16, 5e-4)):
        x = mx.array(rng.normal(0, .3, (1, k)).astype(np.float32)).astype(dtype)
        norm = mx.array(rng.normal(0, .08, k).astype(np.float32))
        weights = mx.array(rng.normal(0, .009, (n, k)).astype(np.float32)).astype(mx.bfloat16)
        xf = x.astype(mx.float32)
        xr = (xf * mx.rsqrt(mx.mean(xf**2, axis=-1, keepdims=True) + 1e-6) * (1 + norm)).astype(dtype)
        w = weights.astype(dtype)
        ref = xr @ w.T
        metal = rmsnorm_gemv_bf16_metal(x, norm, w, add_one=True)
        vulkan = backend.rmsnorm_gemv_bf16(x, norm, weights, add_one=True, rounding=str(dtype).rsplit('.', 1)[-1])
        np.testing.assert_allclose(np.asarray(metal.astype(mx.float32)), np.asarray(ref.astype(mx.float32)), atol=atol, rtol=0)
        np.testing.assert_allclose(np.asarray(vulkan), np.asarray(ref.astype(mx.float32)), atol=atol, rtol=0)
        for bits in (4, 6, 8):
            q = QuantizedLinear.from_dense(w, bits=bits)
            ref = np.asarray(q(xr).astype(mx.float32))
            metal = rmsnorm_qmm_affine_metal(x, norm, q, add_one=True)
            vulkan = backend.rmsnorm_qmm_affine(x, norm, q.w_q, q.scales, q.biases, add_one=True,
                                                bits=bits, rounding=str(dtype).rsplit('.', 1)[-1])
            np.testing.assert_allclose(np.asarray(metal.astype(mx.float32)), ref, atol=atol, rtol=0)
            np.testing.assert_allclose(np.asarray(vulkan), ref, atol=atol, rtol=0)
        gu = QuantizedLinear.from_dense(mx.array(rng.normal(0, .03, (2 * mid, k))).astype(dtype), bits=6)
        dn = QuantizedLinear.from_dense(mx.array(rng.normal(0, .03, (n, mid))).astype(dtype), bits=8)
        want = dn(fused_swiglu_metal(gu(x), round_silu=True)).astype(mx.float32)
        got = fused_moe_in_sram_affine_metal(x, gu, dn, round_silu=True).astype(mx.float32)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=5e-4, rtol=0)
    signs = mx.array(np.resize([1., -1.], 64), dtype=mx.float32)
    from zord_engine.metal_kernels import fwht64_signed_metal
    xr = fwht64_signed_metal(xf, signs)
    gu = QuantizedLinear.from_dense(mx.array(rng.normal(0, .03, (2 * mid, k)), dtype=mx.float32), bits=2)
    dn = QuantizedLinear.from_dense(mx.array(rng.normal(0, .03, (n, mid)), dtype=mx.float32), bits=3)
    want = dn(fwht64_signed_metal(fused_swiglu_metal(gu(xr)), signs)) * .7
    got = fused_moe_in_sram_affine_metal(xr, gu, dn, down_signs=signs, router_weight=.7)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=5e-4, rtol=0)
    assert get_process_rss_mb() < 250


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_affine_models_greedy_metal_parity(vk, tmp_path, family, precision):
    _child("_model_parity", family, tmp_path, precision)


def _model_parity(family, path, precision):
    mx = _metal()
    from zord_engine.hadamard_gptq_moe import QuantizedLinear
    from zord_engine.vulkan_runtime import VulkanDeepSeekRuntime, VulkanQwen4Runtime

    dtype = getattr(mx, precision)
    if family == "qwen4":
        from zord_engine.qwen4_runtime import build_synthetic_qwen4
        model = build_synthetic_qwen4(path, backend="metal", dtype=dtype, use_hadamard_moe=True,
                                      use_hayate_ple=False, kv_hayate=None)
        convert = VulkanQwen4Runtime.from_qwen4_weights
    else:
        from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4
        model = build_synthetic_deepseek_v4(path, backend="metal", dtype=dtype, moe_backend="hadamard_gptq",
                                            mla_quant=(None, None))
        convert = VulkanDeepSeekRuntime.from_deepseek_weights
    with ExitStack() as cleanup, pytest.MonkeyPatch.context() as patch:
        cleanup.callback(model.close)
        for layer in model.weights.layers:
            for name in ("sh_g", "sh_u", "sh_d"):
                setattr(layer, name, QuantizedLinear.from_dense(getattr(layer, name), bits=6, group_size=32))
        backend = VulkanBackend(enable_indexed_moe=False)
        native = cleanup.enter_context(convert(model.weights, backend=backend))
        fused = []
        record = VulkanBatch.fused_moe_in_sram

        def observe(rec, *args, **kw):
            fused.append(kw["accumulate"])
            return record(rec, *args, **kw)

        patch.setattr(VulkanBatch, "fused_moe_in_sram", observe)
        metal_state, native_state = model.new_state(), native.new_state()
        cleanup.callback(native_state.close)
        want = model.prefill([4, 17, 0, 5], metal_state)
        got = native.prefill([4, 17, 0, 5], native_state)
        for i in range(5):
            token = int(np.argmax(want))
            assert int(np.argmax(got)) == token
            before = backend.stats()["total_submits"]
            want, got = model.decode_token(token, metal_state), native.decode_token(token, native_state)
            assert int(np.argmax(got)) == int(np.argmax(want))
            if i > 0 and sys.platform == "darwin":  # exclude initial promotion/cache growth
                assert backend.stats()["total_submits"] - before <= 3
        assert len(fused) == 5 * 2 * (native.cfg.num_experts_per_tok + 1)
        assert any(fused)
    assert get_process_rss_mb() < 250


def test_operation_groups_without_mlx(vk):
    _child("_mlx_free", block_mlx=True)


def _mlx_free():
    from dataclasses import replace
    from zord_engine._vulkan_deepseek import _Projection, _RoutedExperts
    from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4

    backend = VulkanBackend()
    kwargs = dict(backend=backend, hidden_size=64, vocab_size=64, num_experts=3, top_k=2)
    rng = np.random.default_rng(36)
    with ExitStack() as cleanup:
        qwen = cleanup.enter_context(build_synthetic_vulkan_qwen4(**kwargs, use_hadamard_moe=True))
        with build_synthetic_vulkan_deepseek(**kwargs, moe_backend="dense", engram=False) as base:
            cls, weights = type(base), base.weights
        pair = tuple(_Projection(AffineLinear(*_affine(rng, n, 64, bits), bits, 64))
                     for n, bits in ((128, 3), (64, 4)))
        deepseek = cleanup.enter_context(cls(replace(weights, layers=tuple(
            replace(layer, experts=_RoutedExperts((pair,) * 3)) for layer in weights.layers
        )), backend=backend))
        for rt in (qwen, deepseek):
            states = [rt.new_state(), rt.new_state()]
            for st in states:
                cleanup.callback(st.close)
                rt.prefill([2, 3, 5], st)
            for i, token in enumerate((7, 11, 13, 17)):
                rt._ops.fused_moe = rt._ops.rms_projection = False
                want = rt.decode_token(token, states[0])
                rt._ops.fused_moe = rt._ops.rms_projection = True
                before = backend.stats()["total_submits"]
                got = rt.decode_token(token, states[1])
                assert int(np.argmax(want)) == int(np.argmax(got))
                np.testing.assert_allclose(got, want, atol=1e-4, rtol=0)
                if i > 0 and sys.platform == "darwin":
                    assert backend.stats()["total_submits"] - before <= 3
        assert not any(name.startswith("mlx.") for name in sys.modules)
    assert get_process_rss_mb() < 250


def _tiny_qwen_checkpoint(root, **kwargs):
    import runpy
    make = runpy.run_path(str(Path(__file__).with_name("test_zord_v17_vulkan_resident_loaders.py")))["_qwen"]
    make(root, ple=False, **kwargs)


def test_exl3_loader_quantizes_only_native_fallbacks(vk, tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from zord_engine import qwen4_loader as loader
    from zord_engine.hadamard_gptq_moe import QuantizedLinear
    from zord_engine.vulkan_backend import VulkanEXL3Linear

    _tiny_qwen_checkpoint(tmp_path, indexed=True)
    source = []
    original = loader._maybe_quant_dense

    def observe(w, bits):
        source.append(weakref.ref(w))
        return original(w, bits)

    monkeypatch.setattr(loader, "_maybe_quant_dense", observe)
    before = vk.resident_buffer_count()
    with mx.stream(mx.cpu):
        rt = loader.load_qwen4_exl3_runtime(tmp_path, backend="vulkan", quantize_dense_bits=6, load_vision=False)
        try:
            assert isinstance(rt.weights.embed_tokens, QuantizedLinear)
            assert isinstance(rt.weights.layers[0].gdn.w_a, QuantizedLinear)
            assert isinstance(rt.weights.layers[0].gdn.w_qkv, VulkanEXL3Linear)
            assert isinstance(rt.weights.lm_head, VulkanEXL3Linear)
            assert source and all(ref() is None for ref in source)
        finally:
            rt.close()
    assert vk.resident_buffer_count() == before


@pytest.mark.parametrize("bits", [6, 8])
def test_dense_loader_releases_sources_and_fused_copies(tmp_path, monkeypatch, bits):
    mx = pytest.importorskip("mlx.core")
    from zord_engine import qwen4_loader as loader
    from zord_engine.hadamard_gptq_moe import QuantizedLinear

    # Reuse the exact tiny Megazord safetensors layout; never read real weights.
    _tiny_qwen_checkpoint(tmp_path, megazord=True)
    original = loader._maybe_quant_dense
    source, before, outputs = [], [], []

    def observe(w, bits, *args, **kw):
        result = original(w, bits, *args, **kw)
        if isinstance(result, QuantizedLinear):
            source.append(weakref.ref(w))
            before.append(w.nbytes)
            outputs.append(weakref.ref(result.w_q))
        return result

    monkeypatch.setattr(loader, "_maybe_quant_dense", observe)
    with mx.stream(mx.cpu):
        rt = loader.load_megazord_qwen4(tmp_path, quantize_dense_bits=bits, load_vision=False, verbose=False)
        try:
            state = rt.new_state()
            rt.step([1], state)
            rt.step([2], state)
            gc.collect()
            assert len(source) >= 12 and all(ref() is None for ref in source)
            # At least one pack replaced its original affine operands too.
            assert any(ref() is None for ref in outputs)
            live = [rt.weights.embed_tokens, rt.weights.lm_head]
            for layer in rt.weights.layers:
                live += [layer.sh_g, layer.sh_u, layer.sh_d]
                if layer.gdn:
                    live += [layer.gdn.w_qkv, layer.gdn.w_z, layer.gdn.w_out]
                else:
                    live += [layer.qsa.w_q, layer.qsa.w_k, layer.qsa.w_v, layer.qsa.w_o]
            assert len(live) == len(source) and all(isinstance(w, QuantizedLinear) for w in live)
            live += [w for _, groups in rt._projection_packs.values() for w, _ in groups if isinstance(w, QuantizedLinear)]
            spans = []
            for w in live:
                for a in (w.w_q, w.scales, w.biases):
                    a_np = np.asarray(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)
                    spans.append((a_np.ctypes.data, a_np.ctypes.data + a_np.nbytes))
            # Merge the packed allocation and its row views, without mistaking
            # an accidentally copied slice or a stale separate pack for a view.
            total, end = 0, 0
            for start, stop in sorted(spans):
                total += max(0, stop - max(start, end))
                end = max(end, stop)
            assert total <= .60 * sum(before)
        finally:
            rt.close()
