"""Live Zig/Vulkan graph correctness, lifecycle, and tiny decode measurements.

The MLX-blocked HTTP multimodal fixtures are in test_zord_v18_vulkan_vision.py.
"""
from contextlib import ExitStack
import os
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from zord_engine._vulkan_common import bf16_bits, get_process_rss_mb
from zord_engine.vulkan_backend import VulkanBackend


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


def test_live_single_submission_dependency_chain(vk):
    rng = np.random.default_rng(180)
    rows, k, n, rate = 3, 128, 128, 5
    x = rng.normal(size=(rows, k)).astype(np.float32)
    norm = rng.uniform(0.9, 1.1, size=k).astype(np.float32)
    g = bf16_bits(rng.normal(0, 0.1, size=(n, k)))
    u = bf16_bits(rng.normal(0, 0.1, size=(n, k)))
    w = rng.integers(0, 2**32, size=(n, k // 8), dtype=np.uint32)
    scales = rng.uniform(0.0, 0.02, size=(n, k // 32)).astype(np.float32)
    biases = rng.uniform(-0.2, 0.0, size=scales.shape).astype(np.float32)
    trellis = rng.integers(0, 65536, size=(k // 16, n // 16, 8 * rate), dtype=np.uint16)
    suh, svh = [rng.choice([-1.0, 1.0], k).astype(np.float32) for _ in range(2)]
    out_scales = rng.uniform(0.03, 0.07, n).astype(np.float32)

    before_ref = vk.stats()
    xn = vk.rmsnorm(x, norm)
    gg, uu = vk.gemv_bf16(xn, g), vk.gemv_bf16(xn, u)
    hidden = vk.fused_swiglu(np.concatenate((gg, uu), axis=-1))
    affine = vk.qmm_dense_affine(hidden, w, scales, biases, group_size=32, bits=4)
    expected = vk.exl3_mul1_qmm(affine, trellis, suh, svh, out_scales)
    assert vk.stats()["total_submits"] - before_ref["total_submits"] == 6

    def packed(words):
        return words[:, ::2].astype(np.uint32) | (words[:, 1::2].astype(np.uint32) << 16)

    baseline = vk.resident_buffer_count()
    with ExitStack() as cleanup:
        def upload(a):
            buf = vk.buf_create(a)
            cleanup.callback(vk.buf_destroy, buf)
            return buf

        def temporary():
            buf = vk.buf_create_empty(rows * n * 4)
            cleanup.callback(vk.buf_destroy, buf)
            return buf

        x_id, norm_id, g_id, u_id, w_id, sc_id, bi_id, t_id, su_id, sv_id, so_id = map(upload, (
            x, norm, packed(g), packed(u), w, scales, biases, trellis, suh, svh, out_scales,
        ))
        xn_id, gg_id, uu_id, h_id, a_id, y_id = [temporary() for _ in range(6)]
        before = vk.stats()
        with vk.batch() as rec:
            rec.rmsnorm(x_id, norm_id, xn_id, rows, k)
            rec.barrier()
            rec.gemv_bf16(xn_id, g_id, gg_id, rows, k, n)
            rec.gemv_bf16(xn_id, u_id, uu_id, rows, k, n)
            rec.barrier()
            rec.fused_swiglu(gg_id, uu_id, h_id, rows * n)
            rec.barrier()
            rec.qmm_dense_affine(h_id, w_id, sc_id, bi_id, a_id, rows, k, n, 4, 32)
            rec.barrier()
            rec.exl3_mul1_qmm(a_id, t_id, su_id, sv_id, so_id, y_id, rows, k, n, rate)
            assert vk.stats() == before  # Recording has not executed anything.
        after = vk.stats()
        submits = after["total_submits"] - before["total_submits"]
        dispatches = after["total_batched_dispatches"] - before["total_batched_dispatches"]
        assert submits == 1 and dispatches in (6, 7)  # One EXL3 dispatch, or two on the fallback.
        out = np.empty_like(expected)
        vk.buf_read_into(y_id, out)
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-5)
        with pytest.raises(RuntimeError, match="not active"):
            rec.barrier()
    assert vk.resident_buffer_count() == baseline


def test_buffers_offsets_and_batch_abort(vk):
    with ExitStack() as cleanup:
        baseline = vk.resident_buffer_count()
        x = vk.buf_create_empty(64)
        cleanup.callback(vk.buf_destroy, x)
        w, y = vk.buf_create(np.ones(16, np.float32)), vk.buf_create_empty(64)
        cleanup.callback(vk.buf_destroy, w)
        cleanup.callback(vk.buf_destroy, y)
        vk.buf_write(x, bytes(64))
        vk.buf_write(x, b"zig", offset=17)
        assert vk.buf_read(x, 6, offset=16) == b"\x00zig\x00\x00"
        with pytest.raises(RuntimeError):
            vk.buf_write(x, b"abcd", offset=63)
        with pytest.raises(RuntimeError):
            vk.buf_read(x, 4, offset=63)
        out = np.arange(16, dtype=np.float32)
        vk.buf_write(x, out)
        snapshot = vk.stats()
        with pytest.raises(RuntimeError):
            with vk.batch() as rec:
                rec.rmsnorm(x, w, y, 1, 16)
                rec.rmsnorm(x, w, 2**64 - 1, 1, 16)
        assert vk.stats() == snapshot
        with vk.batch() as rec:
            rec.rmsnorm(x, w, y, 1, 16)
            with pytest.raises(RuntimeError, match="batch recording"):
                vk.buf_read(y, 64)
            with pytest.raises(RuntimeError, match="batch recording"):
                vk.buf_destroy(x)
        assert vk.stats()["total_submits"] == snapshot["total_submits"] + 1
        np.testing.assert_array_equal(np.frombuffer(vk.buf_read(y, 64), np.float32), vk.rmsnorm(out, np.ones_like(out)))
    assert vk.resident_buffer_count() == baseline


@pytest.mark.parametrize("has_inj", [False, True])
def test_hc_batch_outputs(vk, has_inj):
    rng = np.random.default_rng(42)
    rows, hidden, rank = 2, 33, 8
    h = rng.normal(0, 0.1, size=(rows, 4 * hidden)).astype(np.float32)
    norm, down, up, inj = [rng.normal(0, 0.1, size=shape).astype(np.float32) for shape in (
        (hidden,), (rank, 4 * hidden), (4 * hidden, rank), (4, 4 * hidden),
    )]
    modes = ("bfloat16", "float32", "bfloat16")
    expected = vk.hc_gated_residual(h, norm, down, up, inj if has_inj else None, rounding=modes)
    with ExitStack() as cleanup:
        def upload(a):
            buf = vk.buf_create(a)
            cleanup.callback(vk.buf_destroy, buf)
            return buf

        def output(shape):
            out = np.empty(shape, dtype=np.float32)
            buf = vk.buf_create_empty(out.nbytes)
            cleanup.callback(vk.buf_destroy, buf)
            return buf, out

        x, collapsed = output((rows, hidden))
        prev, h_prev = output(h.shape)
        inj_out, gates = output((rows, 4)) if has_inj else (None, None)
        src = tuple(map(upload, (h, norm, down, up)))
        inj_id = upload(inj) if has_inj else None
        with vk.batch() as rec:
            rec.hc_gated_residual(*src, inj_id, x, prev, inj_out, rows, 4, hidden, rounding=modes)
        vk.buf_read_into(x, collapsed)
        vk.buf_read_into(prev, h_prev)
        np.testing.assert_array_equal(h_prev, h)
        if has_inj:
            vk.buf_read_into(inj_out, gates)
            np.testing.assert_allclose(gates, expected[2], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(collapsed, expected[0] if has_inj else expected)


@pytest.mark.parametrize("model", ["qwen4", "deepseek"])
def test_tiny_two_layer_decode_submit_reduction(vk, model):
    from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4

    build = build_synthetic_vulkan_qwen4 if model == "qwen4" else build_synthetic_vulkan_deepseek
    configs = {"hidden_size": 32, "vocab_size": 64} if model == "qwen4" else {
        "hidden_size": 128, "vocab_size": 128, "moe_backend": "exl3", "engram": False,
    }
    tokens = (7, 9, 11, 13, 17, 19)
    mem = vk.resident_buffer_count()

    def run(runtime):
        state = runtime.new_state()
        runtime.prefill([1, 2, 3], state)
        runtime.decode_token(4, state)  # Make all decode scratch allocations before timing.
        baseline = vk.stats()
        start = perf_counter()
        results = [runtime.decode_token(i, state) for i in tokens]
        ms = 1000 * (perf_counter() - start) / len(tokens)
        after = vk.stats()
        submits = after["total_submits"] - baseline["total_submits"]
        dispatches = after["total_batched_dispatches"] - baseline["total_batched_dispatches"]
        return results, ms, submits, dispatches

    with build(backend=VulkanBackend(enable_batch_graph=False), num_layers=2, num_experts=3, top_k=2,
               **configs) as serial, build(backend=vk, num_layers=2, num_experts=3, top_k=2, **configs) as batch:
        samples = [(run(serial), run(batch)) for _ in range(3)]
    for (want, _, serial_submits, serial_dispatches), (got, _, batch_submits, batch_dispatches) in samples:
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)
        np.testing.assert_array_equal(np.argmax(got, axis=-1), np.argmax(want, axis=-1))
        assert serial_dispatches == 0 < batch_dispatches
        assert batch_submits < serial_submits
    assert vk.resident_buffer_count() == mem
    print(f"{model} 2L decode: {median(a[1] for a, _ in samples):.3f} -> "
          f"{median(b[1] for _, b in samples):.3f} ms/token; "
          f"{serial_submits} -> {batch_submits} submits/{len(tokens)} tokens "
          f"({batch_dispatches} recorded dispatches, peak RSS {get_process_rss_mb():.1f} MiB)")