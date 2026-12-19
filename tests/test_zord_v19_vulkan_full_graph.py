"""Live v1.9 Vulkan ABI and decode regressions, using only tiny weights."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from zord_engine._vulkan_common import route, sigmoid
from zord_engine._vulkan_state import DeviceTensor
from zord_engine.vulkan_backend import VulkanBackend, VulkanBatch
from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4


@pytest.fixture(scope="module")
def vk():
    # This file preserves the historical routing-cut ABI/counts explicitly.
    # The v1.16 suite tests the default indexed graph independently.
    backend = VulkanBackend(enable_indexed_moe=False)
    if not backend.is_available() or not backend.supports_full_graph():
        reason = backend.unavailable_reason or "Rebuild the v1.9 Vulkan library and shaders"
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return backend


class Buffers:
    def __init__(self, backend, stack):
        self.vk, self.stack = backend, stack

    def upload(self, value):
        handle = self.vk.buf_create(value)
        self.stack.callback(self.vk.buf_destroy, handle)
        return handle

    def reserve(self, shape):
        handle = self.vk.buf_create_empty(4 * int(np.prod(shape)))
        self.stack.callback(self.vk.buf_destroy, handle)
        return handle

    def get(self, handle, shape, dtype=np.float32):
        result = np.empty(shape, dtype=dtype)
        self.vk.buf_read_into(handle, result)
        return result


def test_kv_append_sdpa_and_vec_ops_are_one_recorded_chain(vk):
    rng = np.random.default_rng(42)
    nh, nk, dk, dv, capacity, length = 4, 2, 8, 6, 9, 3
    k = rng.standard_normal((length, nk, dk), dtype=np.float32)
    v = rng.standard_normal((length, nk, dv), dtype=np.float32)
    q = rng.standard_normal((nh, dk), dtype=np.float32)
    gate = rng.standard_normal((nh, dv), dtype=np.float32)
    residual = rng.standard_normal((4, nh * dv), dtype=np.float32)
    inject = rng.standard_normal(4, dtype=np.float32)
    scale = dk ** -0.5
    want_attention = vk.sdpa_decode(q, k.swapaxes(0, 1), v.swapaxes(0, 1), scale=scale)
    want_gated = want_attention * sigmoid(gate)
    want = residual + inject[:, None] * want_gated.reshape(1, -1)
    count = vk.resident_buffer_count()
    with ExitStack() as cleanup:
        gpu = Buffers(vk, cleanup)
        keys = gpu.upload(np.full((capacity, nk, dk), 123, dtype=np.float32))
        values = gpu.upload(np.full((capacity, nk, dv), 456, dtype=np.float32))
        tokens = [(gpu.upload(kk), gpu.upload(vv)) for kk, vv in zip(k, v, strict=True)]
        q_id, gate_id, res_id, inj_id = map(gpu.upload, (q, gate, residual, inject))
        att = gpu.reserve((nh, dv))
        gated = gpu.reserve((nh, dv))
        out = gpu.reserve(residual.shape)
        before = vk.stats()
        with vk.batch() as rec:
            for i, (kk, vv) in enumerate(tokens):
                rec.kv_append(kk, vv, keys, values, nk, dk, dv, i)
                rec.barrier()
            rec.sdpa_decode(q_id, keys, values, att, 1, nh, nk, length, dk, dv, scale)
            rec.barrier()
            rec.silu_mul_or_add(att, gate_id, None, gated, 1, nh, dv)
            rec.barrier()
            rec.silu_mul_or_add(res_id, gated, inj_id, out, 2, 1, nh * dv, streams=4)
            rec.barrier()
            rec.silu_mul_or_add(out, res_id, None, out, 0, *residual.shape)
            assert vk.stats() == before
        assert vk.stats()["total_submits"] - before["total_submits"] == 1
        assert vk.stats()["total_batched_dispatches"] - before["total_batched_dispatches"] == length + 4
        np.testing.assert_array_equal(gpu.get(keys, (capacity, nk, dk))[:length], k)
        np.testing.assert_array_equal(gpu.get(values, (capacity, nk, dv))[:length], v)
        np.testing.assert_array_equal(gpu.get(keys, (capacity, nk, dk))[length:], np.float32(123))
        np.testing.assert_array_equal(gpu.get(values, (capacity, nk, dv))[length:], np.float32(456))
        np.testing.assert_allclose(gpu.get(out, residual.shape), want + residual, atol=1e-6, rtol=0)
        before = vk.stats()
        with pytest.raises(RuntimeError, match="too small"):
            with vk.batch() as rec:
                rec.kv_append(*tokens[0], keys, values, nk, dk, dv, capacity)
        assert vk.stats() == before
    assert vk.resident_buffer_count() == count


@pytest.mark.parametrize("mode,normalize", [(0, 0), (0, 1), (1, 0), (2, 2)])
def test_topk_stability_and_unbiased_weights(vk, mode, normalize):
    rng = np.random.default_rng(6)
    rows, experts, top_k = 3, 137, 5
    logits = rng.standard_normal((rows, experts), dtype=np.float32)
    logits[1] = -4
    logits[2, (2, 5, 65, 92, 130)] = 5
    bias = np.zeros(experts, dtype=np.float32)
    bias[[1, 33, 113]] = 0.9
    if mode == 0:
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
    else:
        probs = sigmoid(logits)
    want_ids, _ = route(probs + bias if mode == 2 else probs, top_k, False)
    want_weights = np.take_along_axis(probs, want_ids, axis=1)
    if normalize:
        want_weights /= want_weights.sum(axis=1, keepdims=True)
    count = vk.resident_buffer_count()
    with ExitStack() as cleanup:
        gpu = Buffers(vk, cleanup)
        x = gpu.upload(logits)
        correction = gpu.upload(bias) if mode == 2 else None
        shape = (rows, top_k)
        ids, weights = gpu.reserve(shape), gpu.reserve(shape)
        before = vk.stats()
        with vk.batch() as rec:
            rec.topk_router(x, correction, ids, weights, rows, experts, top_k, mode=mode, normalize=normalize)
            assert vk.stats() == before
        np.testing.assert_array_equal(gpu.get(ids, shape, np.int32), want_ids)
        np.testing.assert_allclose(gpu.get(weights, shape), want_weights, rtol=0, atol=1e-6)
    assert vk.resident_buffer_count() == count


def test_recorded_gdn_gated_norm_and_inplace_mrope(vk):
    rng = np.random.default_rng(23)
    hk, hv, dk, dv = 2, 4, 10, 12
    q = rng.standard_normal((1, 1, hk, dk), dtype=np.float32) * 0.2
    k = rng.standard_normal(q.shape, dtype=np.float32) * 0.2
    v = rng.standard_normal((1, 1, hv, dv), dtype=np.float32)
    a, b = rng.standard_normal((2, 1, 1, hv), dtype=np.float32)
    log, bias = rng.standard_normal((2, hv), dtype=np.float32) * 0.2
    state = rng.standard_normal((1, hv, dv, dk), dtype=np.float32) * 0.1
    gate = rng.standard_normal(v.shape, dtype=np.float32)
    w = rng.standard_normal(dv, dtype=np.float32)
    dtype = ("bfloat16", "float16", "bfloat16")
    y, recurrent = vk.gdn_decode_step(q, k, v, a, b, log, bias, state, rounding=dtype)
    norm = vk.rmsnorm_gated_sigmoid(y, gate, w)
    phase = rng.standard_normal((3, 1, 4), dtype=np.float32)
    axes = np.array([0, 1, 2, 1], dtype=np.uint32)
    want = norm.reshape(hv, 1, dv).copy()
    want[..., 2:10] = vk.rope_mrope(want[..., 2:10].copy(), phase, 8, axis_map=axes)
    count = vk.resident_buffer_count()
    with ExitStack() as cleanup:
        gpu = Buffers(vk, cleanup)
        results = list(map(gpu.upload, (q, k, v, a, b, np.concatenate((log, bias)), state)))
        rec_state = results[-1]
        gate_id, w_id, phase_id, axes_id = map(gpu.upload, (gate, w, phase, axes))
        out, norm_id = gpu.reserve(v.shape), gpu.reserve(v.shape)
        before = vk.stats()
        with vk.batch() as rec:
            rec.gdn_decode_step(*results, out, 1, hk, hv, dk, dv, rounding=dtype)
            rec.barrier()
            rec.fused_rmsnorm_gated_sigmoid(out, gate_id, w_id, norm_id, hv, dv)
            rec.barrier()
            rec.rope_mrope(norm_id, phase_id, axes_id, norm_id, hv, 1, dv, 8, offset=2)
            assert vk.stats() == before
        assert vk.stats()["total_submits"] - before["total_submits"] == 1
        np.testing.assert_allclose(gpu.get(rec_state, state.shape), recurrent, rtol=0, atol=1e-6)
        np.testing.assert_allclose(gpu.get(norm_id, want.shape), want, rtol=0, atol=1e-6)
    assert vk.resident_buffer_count() == count


def _build(family, backend, **kwargs):
    common = dict(backend=backend, num_layers=2, num_experts=3, top_k=2)
    if family == "qwen4":
        return build_synthetic_vulkan_qwen4(**(common | dict(hidden_size=32, vocab_size=64) | kwargs))
    return build_synthetic_vulkan_deepseek(**(common | dict(hidden_size=128, vocab_size=128, moe_backend="exl3", engram=False) | kwargs))


@pytest.mark.skipif(sys.platform != "darwin", reason="Exact queue-submit baseline is for MoltenVK")
@pytest.mark.parametrize("family,legacy_submits", [("qwen4", 73), ("deepseek", 86)])
def test_two_layer_full_graph_benchmark(vk, monkeypatch, family, legacy_submits):
    tokens = (7, 9, 11, 13, 17, 19)
    before = vk.resident_buffer_count()
    seen = []
    op = VulkanBatch.topk_router

    def observe(rec, *args, **kwargs):
        seen.append(args[-3:])
        return op(rec, *args, **kwargs)

    monkeypatch.setattr(VulkanBatch, "topk_router", observe)

    def run(runtime):
        state = runtime.new_state()
        try:
            runtime.prefill([1, 2, 3], state)
            runtime.decode_token(4, state)
            assert state._device_active == runtime.backend.enable_full_graph
            before = runtime.backend.stats()
            start = perf_counter()
            logits = np.stack([runtime.decode_token(i, state) for i in tokens])
            ms = 1000 * (perf_counter() - start) / len(tokens)
            submits = runtime.backend.stats()["total_submits"] - before["total_submits"]
            return logits, ms, submits / len(tokens)
        finally:
            state.close()

    with _build(family, VulkanBackend(enable_full_graph=False)) as old, _build(family, vk) as new:
        samples = [(run(old), run(new)) for _ in range(3)]
    for (want, _, serial), (got, _, batched) in samples:
        np.testing.assert_allclose(got, want, atol=1e-4, rtol=0)
        np.testing.assert_array_equal(got.argmax(axis=1), want.argmax(axis=1))
        assert serial == legacy_submits and batched <= 15 and serial / batched > 5
        assert batched == 3  # Two expert selections, then the head. No staging submits on MoltenVK.
    assert seen == [(1, 3, 2)] * (3 * (len(tokens) + 1) * 2)
    assert vk.resident_buffer_count() == before
    print(f"{family}: v1.8 {legacy_submits} -> v1.9 {samples[0][1][2]:g} submits/token; "
          f"{median(old[1] for old, _ in samples):.3f} -> {median(new[1] for _, new in samples):.3f} ms/token")


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
def test_resident_batched_verify_trim_uses_no_state_reads(vk, monkeypatch, family):
    before = vk.resident_buffer_count()
    with _build(family, vk) as rt:
        state = rt.new_state()
        rt.prefill([1, 2, 3], state)
        rt.decode_token(4, state)
        assert state._device_active
        oracle = state.fork()
        baseline = state.fork()
        aux_handles = lambda st: {i: x.handle for i, x in getattr(st, "gdn_recurrent_states", {}).items()}
        original_aux = aux_handles(state)
        if family == "qwen4":
            assert original_aux and all(isinstance(x, DeviceTensor) for x in state.gdn_recurrent_states.values())
        prefix = tuple(tuple(buf.handle for buf in c.device) for c in state._caches())
        read, write = vk.buf_read_into, vk.buf_write
        reads = []
        cache_handles = {h for p in prefix for h in p}

        def no_cache_upload(handle, *args, **kwargs):
            assert handle not in cache_handles, "re-uploaded committed KV"
            return write(handle, *args, **kwargs)

        def observe(handle, out, **kw):
            reads.append((handle, out.shape, out.dtype))
            return read(handle, out, **kw)

        tokens = [6, 9, 0, 11]
        expected = np.stack([rt.decode_token(t, oracle) for t in tokens[:2]])
        with monkeypatch.context() as patch:
            patch.setattr(vk, "buf_read_into", observe)
            patch.setattr(vk, "buf_write", no_cache_upload)
            # State tensors stay GPU-only, even for partial acceptance.
            counters = vk.stats()
            with rt.speculative_checkpoint(state) as trim:
                logits = rt.step(tokens, state)[0]
                submitted = vk.stats()
                if sys.platform == "darwin":
                    assert submitted["total_submits"] - counters["total_submits"] == 3
                n_reads = len(reads)
                trim(2)
                assert vk.stats() == submitted and n_reads == len(reads)
            assert state.position == 6 and all(c.seq_len == 6 for c in state._caches())
            assert tuple(tuple(buf.handle for buf in c.device) for c in state._caches()) == prefix
            assert all(h not in cache_handles | set(original_aux.values()) for h, _, _ in reads)
            assert [shape for _, shape, dtype in reads if dtype == np.int32] == [(4, 2), (4, 2)]
        np.testing.assert_allclose(logits[:2], expected, atol=1e-4, rtol=0)
        np.testing.assert_allclose(rt.decode_token(13, state), rt.decode_token(13, oracle), atol=1e-4, rtol=0)
        with pytest.raises(RuntimeError, match="aborted"):
            with rt.speculative_checkpoint(baseline) as trim:
                rt.step(tokens, baseline)
                trim(1)
                raise RuntimeError("aborted")
        assert baseline.position == 4
        assert aux_handles(baseline) == original_aux
        assert all(c.seq_len == 4 for c in baseline._caches())

        # A first layer may have submitted tentative state before the next
        # layer fails to record. The baseline must still be usable.
        original_router = VulkanBatch.topk_router
        rewound = baseline.fork()
        cuts = 0

        def fail_second(rec, *args, **kwargs):
            nonlocal cuts
            cuts += 1
            if cuts == 2:
                raise RuntimeError("failed during recording")
            return original_router(rec, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(VulkanBatch, "topk_router", fail_second)
            with pytest.raises(RuntimeError, match="failed during recording"):
                rt.decode_token(23, baseline)
        assert baseline.position == 4 and aux_handles(baseline) == original_aux
        np.testing.assert_allclose(rt.decode_token(19, baseline), rt.decode_token(19, rewound), atol=1e-6, rtol=0)
        for st in (state, oracle, baseline, rewound):
            st.close()
    assert vk.resident_buffer_count() == before


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_full_graph_converted_metal_greedy_parity(vk, tmp_path, family, precision):
    # Keep MLX's allocator/pipeline caches out of the parent pytest process.
    program = """
        import runpy, sys
        from pathlib import Path
        helpers = runpy.run_path(sys.argv[1])
        helpers['_assert_metal_parity'](Path(sys.argv[2]), *sys.argv[3:])
    """
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(program), str(Path(__file__)),
                             str(tmp_path), family, precision], capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip("Metal unavailable")
    assert result.returncode == 0, result.stdout + result.stderr


def _assert_metal_parity(tmp_path, family, precision):
    try:
        import mlx.core as mx
    except ImportError:
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        raise SystemExit(77)
    from zord_engine._vulkan_common import get_process_rss_mb
    from zord_engine.vulkan_runtime import VulkanDeepSeekRuntime, VulkanQwen4Runtime

    vk = VulkanBackend()
    dtype = getattr(mx, precision)
    if family == "qwen4":
        from zord_engine.qwen4_runtime import build_synthetic_qwen4
        metal = build_synthetic_qwen4(tmp_path, backend="metal", use_tiered_moe=False, use_hayate_ple=False,
                                      kv_hayate=None, dtype=dtype)
        convert = VulkanQwen4Runtime.from_qwen4_weights
    else:
        from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4
        metal = build_synthetic_deepseek_v4(tmp_path, backend="metal", dtype=dtype, moe_backend="dense",
                                            mla_quant=(None, None))
        convert = VulkanDeepSeekRuntime.from_deepseek_weights
    with ExitStack() as cleanup:
        cleanup.callback(metal.close)
        native = cleanup.enter_context(convert(metal.weights, backend=vk))
        m, n = metal.new_state(), native.new_state()
        prompt = [4, 17, 0, 5, 23, 33]
        want, got = metal.prefill(prompt, m), native.prefill(prompt, n)
        for _ in range(5):
            token = int(np.argmax(want))
            assert int(np.argmax(got)) == token
            want, got = metal.decode_token(token, m), native.decode_token(token, n)
            assert n._device_active
            np.testing.assert_allclose(np.asarray(got).reshape(-1), np.asarray(want).reshape(-1), rtol=0, atol=1e-4)
            assert int(np.argmax(got)) == int(np.argmax(want))
        n.close()
    assert get_process_rss_mb() < 250


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_mla_streams_across_tiles_and_grows_without_cpu_kv(vk, monkeypatch, precision):
    import zord_engine._vulkan_common as common
    import zord_engine._vulkan_deepseek as deepseek

    monkeypatch.setattr(common, "KV_TILE", 64)
    monkeypatch.setattr(deepseek, "KV_TILE", 64)
    params = dict(hidden_size=16, vocab_size=24, num_experts=2, top_k=1, moe_backend="dense", dtype=precision)
    before = vk.resident_buffer_count()
    with _build("deepseek", vk, **params) as rt, _build("deepseek", VulkanBackend(enable_full_graph=False), **params) as old:
        state, oracle = rt.new_state(), old.new_state()
        prompt = [1, 2, 3] * 21
        rt.prefill(prompt, state)
        old.prefill(prompt, oracle)
        rt.decode_token(4, state)
        old.decode_token(4, oracle)
        handles = [buf.handle for layer in state._caches() for buf in layer.device]
        write, read = vk.buf_write, vk.buf_read_into

        def observe_read(handle, out, **kw):
            assert handle not in handles and out.shape in {(1, 1), (1, 24)}
            return read(handle, out, **kw)

        def observe_write(handle, data, **kw):
            assert handle not in handles and data.shape[0] == 1
            return write(handle, data, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(vk, "buf_read_into", observe_read)
            patch.setattr(vk, "buf_write", observe_write)
            counters = vk.stats()
            got = rt.decode_token(5, state)
            if sys.platform == "darwin":
                assert vk.stats()["total_submits"] - counters["total_submits"] == 5  # two GPU growth copies
        want = old.decode_token(5, oracle)
        np.testing.assert_allclose(got, want, atol=1e-4, rtol=0)
        assert all(c.seq_len == 65 and c.device[0].shape[0] == 128 for c in state._caches())
        fork = state.fork()
        np.testing.assert_allclose(rt.decode_token(7, state), rt.decode_token(7, fork), atol=1e-6, rtol=0)
    # Runtime close releases retained branches as well as explicitly closed states.
    assert vk.resident_buffer_count() == before
    with pytest.raises(RuntimeError, match="closed"):
        fork.fork()
    state.close()
    fork.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="Exact queue-submit budget is for MoltenVK")
def test_40_layer_submit_count_scales_with_routing_cuts(vk):
    program = """
        from zord_engine._vulkan_common import get_process_rss_mb
        from zord_engine.vulkan_backend import VulkanBackend
        from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4
        vk = VulkanBackend(enable_indexed_moe=False)
        for build, extra in ((build_synthetic_vulkan_deepseek, {'moe_backend': 'dense', 'engram': False}),
                             (build_synthetic_vulkan_qwen4, {})):
            base = vk.resident_buffer_count()
            with build(backend=vk, num_layers=40, hidden_size=8, vocab_size=16, num_experts=1, top_k=1, **extra) as rt:
                state = rt.new_state()
                rt.decode_token(2, state)
                before = vk.stats()['total_submits']
                rt.decode_token(3, state)
                assert vk.stats()['total_submits'] - before == 41
                state.close()
            assert vk.resident_buffer_count() == base
        assert get_process_rss_mb() < 250
    """
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(program)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_promptlookup_resident_rollback_with_mlx_blocked(vk):
    program = """
        import sys
        sys.modules['mlx'] = sys.modules['mlx_lm'] = sys.modules['exl3_mlx'] = None
        from dataclasses import replace
        import numpy as np
        from zord_engine._vulkan_common import get_process_rss_mb
        from zord_engine.speculative import PromptLookupDrafter, SpeculativeDecoder
        from zord_engine.vulkan_backend import VulkanBackend
        from zord_engine.vulkan_loader import _BiasedDeepSeekProjection
        from zord_engine.vulkan_runtime import (VulkanDeepSeekRuntime, VulkanQwen4Runtime,
            build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4)

        class RejectMiddle(PromptLookupDrafter):
            def draft(self, *args, **kwargs):
                result = super().draft(*args, **kwargs)
                if len(result) > 1:
                    result[1] = 9
                return result

        for build, cls, kwargs in (
            (build_synthetic_vulkan_qwen4, VulkanQwen4Runtime, {}),
            (build_synthetic_vulkan_deepseek, VulkanDeepSeekRuntime, {'moe_backend': 'dense'}),
        ):
            with build(vocab_size=16, hidden_size=16, num_experts=1, top_k=1,
                       backend=VulkanBackend(enable_indexed_moe=False), **kwargs) as base:
                weights, backend = base.weights, base.backend
            bias = np.zeros(16, dtype=np.float32)
            bias[7] = 10.0
            head = weights.lm_head
            head = (replace(head, bias=bias) if cls is VulkanQwen4Runtime else
                    _BiasedDeepSeekProjection(head.weight, head.precision, head.metadata_precision, head.output_slice, bias))
            initial = backend.resident_buffer_count()
            with cls(replace(weights, lm_head=head), backend=backend) as rt:
                prompt = [7] * 8
                expected = list(rt.generate(prompt, max_new_tokens=8))
                batches = []
                original = rt.step
                def step(ids, state, **kwargs):
                    assert state._device_active
                    before = backend.stats()['total_submits']
                    out = original(ids, state, **kwargs)
                    if sys.platform == 'darwin':
                        assert backend.stats()['total_submits'] - before == 3
                    assert all(cache.device is not None for cache in state._caches())
                    batches.append(len(ids))
                    return out
                rt.step = step
                decoder = SpeculativeDecoder(rt, RejectMiddle(), num_speculative_tokens=4, adaptive_k=False)
                assert list(decoder.generate(prompt, max_new_tokens=8)) == expected == [7] * 8
                assert decoder.stats.accepted > 0 and decoder.stats.drafted > decoder.stats.accepted
                assert decoder.stats.target_tokens_processed > decoder.stats.target_tokens_committed
                assert any(size > 2 for size in batches)
            assert backend.resident_buffer_count() == initial
        assert not any(name.startswith('mlx.') for name in sys.modules)
        assert get_process_rss_mb() < 250
    """
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(program)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
