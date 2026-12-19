"""Tiny live Vulkan checks for device-resident top-k expert selection."""
from dataclasses import replace
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from zord_engine._vulkan_common import AffineLinear, EXL3Linear
from zord_engine.vulkan_backend import VulkanBackend
from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4


@pytest.fixture
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        pytest.skip(str(backend.unavailable_reason))
    if not all(backend.supports_indexed_moe()):
        pytest.skip("GPU-indexed affine and EXL3 shaders are unavailable")
    return backend


@pytest.mark.skipif(sys.platform != "darwin", reason="Exact queue-submit budget is for MoltenVK")
def test_indexed_dense_submit_budget_without_mlx(vk):
    program = """
        import sys
        sys.modules['mlx'] = sys.modules['mlx_lm'] = sys.modules['exl3_mlx'] = None
        import numpy as np
        from zord_engine._vulkan_common import get_process_rss_mb
        from zord_engine.vulkan_backend import VulkanBackend
        from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4
        vk, old = VulkanBackend(), VulkanBackend(enable_indexed_moe=False)
        peak_error = 0
        for build, extra in ((build_synthetic_vulkan_deepseek, {'moe_backend': 'dense', 'engram': False}),
                             (build_synthetic_vulkan_qwen4, {})):
            for layers in (2, 40):
                baseline = vk.resident_buffer_count()
                kw = dict(num_layers=layers, hidden_size=8, vocab_size=16, num_experts=3, top_k=2, **extra)
                with build(backend=vk, **kw) as rt, build(backend=old, **kw) as ref:
                    assert len(rt._decode_indexed_experts) == layers and not ref._decode_indexed_experts
                    state, oracle = rt.new_state(), ref.new_state()
                    for token in (1, 2):
                        before = vk.stats()['total_submits']
                        got = rt.decode_token(token, state)
                        assert vk.stats()['total_submits'] - before == 1
                        before = vk.stats()['total_submits']
                        want = ref.decode_token(token, oracle)
                        assert vk.stats()['total_submits'] - before == layers + 1
                        peak_error = max(peak_error, float(np.max(np.abs(got - want))))
                        np.testing.assert_allclose(got, want, atol=5e-4, rtol=0)
                        assert np.argmax(got) == np.argmax(want)
                    state.close()
                    oracle.close()
                assert vk.resident_buffer_count() == baseline
        assert not any(name.startswith('mlx.') for name in sys.modules)
        rss = get_process_rss_mb()
        assert rss < 250
        print(f'{peak_error=:.3g} {rss=:.1f} MiB')
    """
    child = subprocess.run([sys.executable, "-c", textwrap.dedent(program)], capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stdout + child.stderr
    print(child.stdout.strip())


def _affine(bits, rows, width, value):
    q = np.zeros((rows, width * bits // 32), dtype=np.uint32)
    for i in range(width):
        word, shift = divmod(i * bits, 32)
        q[:, word] |= np.uint32((value << shift) & 0xffffffff)
        if shift + bits > 32:
            q[:, word + 1] |= np.uint32(value >> (32 - shift))
    return AffineLinear(q, np.full((rows, 1), 0.02, np.float16), np.full((rows, 1), -0.02, np.float32), bits, 32)


def test_native_indexed_affine_lut_uses_device_rank_order(vk):
    from contextlib import ExitStack

    from zord_engine._vulkan_indexed_moe import prepare_indexed_moe
    from zord_engine._vulkan_common import RoutedMoE, _ResidentProjections

    live = vk.resident_buffer_count()
    # Affine group 32, mixed 3/6-bit, and mixed FP16/FP32 metadata buffers.
    pairs = [(_affine(3, 64, 32, 7), _affine(6, 32, 32, 46)),
             (_affine(6, 64, 32, 11), _affine(3, 32, 32, 3))]
    x = np.arange(32, dtype=np.float32)[None, :] / 1024
    logits = np.array([[-0.3, 1.15]], dtype=np.float32)
    with ExitStack() as cleanup:
        ops = _ResidentProjections(vk, cleanup, 32)
        ops.indexed_moe["affine"] = True
        bank = prepare_indexed_moe(ops, RoutedMoE(dict(enumerate(pairs))), (2, 2), 32, "float32", "qwen",
                                   vk.storage_buffer_limits())
        assert bank is not None

        def own(data):
            h = vk.buf_create_empty(data) if isinstance(data, int) else vk.buf_create(data)
            cleanup.callback(vk.buf_destroy, h)
            return h

        inp, router, ids, weights, out = map(own, (x, logits, 8, 8, 32*4))
        mark = vk.stats()["total_submits"]
        with vk.batch() as rec:
            rec.topk_router(router, None, ids, weights, 1, 2, 2)
            rec.fused_moe_indexed_affine(inp, *bank.slabs, bank.lut, ids, weights, None, out, 32, 32, 32, 2, 2)
        if sys.platform == "darwin":
            assert vk.stats()["total_submits"] == mark + 1
        got = np.frombuffer(vk.buf_read(out, 32*4), dtype=np.float32)
        prob = np.exp(logits[0] - logits[0].max())
        prob /= prob.sum()
        want = np.zeros(32, np.float32)
        for i in (1, 0):
            g, d = pairs[i]
            # Float32 shader dequantization uses FP16 metadata values but does
            # not round each reconstructed weight back to half.
            gate_value, down_value = (7, 46) if i == 0 else (11, 3)
            gu = x.sum() * (gate_value * np.float32(g.scales[0, 0]) + g.biases[0, 0])
            mid = gu * (1 / (1 + np.exp(-gu))) * gu
            want += prob[i] * (32 * mid * (down_value * np.float32(d.scales[0, 0]) + d.biases[0, 0]))
        np.testing.assert_allclose(got, want, atol=1e-5, rtol=0)
    assert vk.resident_buffer_count() == live


@pytest.mark.parametrize("family", ["qwen", "deepseek"])
def test_indexed_exl3_decode_and_no_route_download(vk, monkeypatch, family):
    from zord_engine._vulkan_qwen4 import _Projection, _RoutedProjections
    from zord_engine.vulkan_loader import _BiasedDeepSeekProjection

    legacy = VulkanBackend(enable_indexed_moe=False)
    opts = dict(num_layers=1, hidden_size=128, num_experts=3, top_k=2, vocab_size=16, dtype="bfloat16")
    snapshot = vk.resident_buffer_count()
    if family == "qwen":
        with build_synthetic_vulkan_qwen4(backend=legacy, **opts) as base:
            cls, weights = type(base), base.weights
        rng = np.random.default_rng(39)

        def packed(n, rate):
            t = rng.integers(0, 65536, (8, n // 16, 8*rate), dtype=np.uint16).view(np.int16)
            signs = np.array([-1, 1], np.float32)
            w = EXL3Linear(t, rng.choice(signs, 128), rng.choice(signs, n), np.full(n, 0.05, np.float32))
            return _Projection(w, "float32", "exl3", np.full(n, 1/512, np.float32))

        moe = _RoutedProjections(tuple(packed(256, n) for n in (3, 4, 5)), tuple(packed(128, n) for n in (5, 6, 3)))
        weights = replace(weights, config=replace(weights.config, moe_intermediate_size=128),
                          layers=(replace(weights.layers[0], moe=moe),))
    else:
        with build_synthetic_vulkan_deepseek(backend=legacy, engram=False, moe_backend="exl3", **opts) as base:
            cls, weights = type(base), base.weights
        layer = weights.layers[0]
        entries = layer.experts.projections
        biased = tuple(tuple(_BiasedDeepSeekProjection(p.weight, p.precision, p.metadata_precision, p.output_slice,
                                                        np.full(p.weight.out_features, 1/512, np.float32)) for p in row)
                       for row in entries)
        weights = replace(weights, layers=(replace(layer, experts=replace(layer.experts, projections=biased)),))
    with cls(weights, backend=vk) as rt, cls(weights, backend=legacy) as ref:
        assert rt._decode_indexed_experts[0].kind == "exl3"
        s, t = rt.new_state(), ref.new_state()
        for token in (1, 2):
            want = ref.decode_token(token, t)
            downloads = []
            read = vk.buf_read_into

            def observe(h, arr, **kw):
                downloads.append((arr.shape, arr.dtype))
                return read(h, arr, **kw)

            with monkeypatch.context() as patch:
                before = vk.stats()["total_submits"]
                patch.setattr(vk, "buf_read_into", observe)
                got = rt.decode_token(token, s)
                if sys.platform == "darwin":
                    assert vk.stats()["total_submits"] - before == 1
            assert all(dt == np.float32 for _, dt in downloads), downloads
            np.testing.assert_allclose(got, want, rtol=0, atol=5e-4)
            assert np.argmax(got) == np.argmax(want)
        s.close()
        t.close()
    assert vk.resident_buffer_count() == snapshot


def test_mixed_exl3_affine_family_keeps_legacy_router(vk):
    from zord_engine._vulkan_common import DenseLinear
    from zord_engine._vulkan_deepseek import _Projection

    legacy = VulkanBackend(enable_indexed_moe=False)
    opts = dict(num_layers=1, hidden_size=128, num_experts=2, top_k=2, vocab_size=16, engram=False)
    with build_synthetic_vulkan_deepseek(backend=legacy, moe_backend="exl3", **opts) as base:
        cls, weights = type(base), base.weights
    layer = weights.layers[0]
    first = layer.experts.projections[0]
    dense = _Projection(DenseLinear.from_array(np.eye(128, dtype=np.float32)))
    weights = replace(weights, layers=(replace(layer, experts=replace(layer.experts, projections=(first, (dense,) * 3))),))
    baseline = vk.resident_buffer_count()
    with cls(weights, backend=vk) as rt, cls(weights, backend=legacy) as ref:
        assert not rt._decode_indexed_experts
        state, oracle = rt.new_state(), ref.new_state()
        before = vk.stats()["total_submits"]
        got = rt.decode_token(3, state)
        if sys.platform == "darwin":
            assert vk.stats()["total_submits"] - before == 2
        np.testing.assert_array_equal(got, ref.decode_token(3, oracle))
        state.close()
        oracle.close()
    assert vk.resident_buffer_count() == baseline


@pytest.mark.skipif(sys.platform != "darwin", reason="Exact queue-submit budget is for MoltenVK")
def test_indexed_decode_grows_resident_kv_in_same_submit(vk):
    with build_synthetic_vulkan_deepseek(backend=vk, num_layers=1, hidden_size=8, vocab_size=16,
                                        num_experts=2, top_k=1, moe_backend="dense", engram=False) as rt:
        state = rt.new_state()
        rt.prefill([4, 5, 6] * 10 + [7], state)
        rt.decode_token(8, state)
        cache = state.mla_caches[0]
        assert cache.device[0].shape[0] == 32
        before = vk.stats()["total_submits"]
        rt.decode_token(9, state)
        assert vk.stats()["total_submits"] == before + 1
        assert cache.device[0].shape[0] == 64 and cache.seq_len == 33
        state.close()
