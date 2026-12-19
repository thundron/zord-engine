"""Live v1.7 resident kernels, using only small generated weights."""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import textwrap
from time import perf_counter

import numpy as np
import pytest

from zord_engine.vulkan_backend import VulkanBackend


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


def _upload(vk, cleanup, *arrays):
    handles = []
    for arr in arrays:
        handle = vk.buf_create(arr)
        assert handle > 0 and handle not in handles
        cleanup.callback(vk.buf_destroy, handle)
        handles.append(handle)
    return handles


def _assert_bits(actual, expected):
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_resident_bf16_odd_k_and_handle_lifetime(vk):
    rng = np.random.default_rng(2026)
    k, n = 65, 33
    x = rng.normal(size=(2, 3, k)).astype(np.float32)
    weight = (rng.normal(size=(n, k)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    packed = weight[:, ::2].astype(np.uint32)
    packed[:, :k // 2] |= weight[:, 1::2].astype(np.uint32) << 16
    expected = vk.gemv_bf16(x, weight)
    with ExitStack() as cleanup:
        w, short = _upload(vk, cleanup, packed, packed[:1])
        packed.fill(0)  # Upload owns its snapshot, not an alias of caller memory.
        for _ in range(2):
            _assert_bits(vk.gemv_bf16_resident(x, w, N=n), expected)
        with pytest.raises((RuntimeError, ValueError)):
            vk.gemv_bf16_resident(x, short, N=n)
    with pytest.raises((RuntimeError, ValueError)):
        vk.gemv_bf16_resident(x, w, N=n)


@pytest.mark.parametrize(("bits", "group_size"), [(4, 32), (6, 64), (8, 32)])
def test_resident_affine_bit_exact(vk, bits, group_size):
    rng = np.random.default_rng(bits)
    k, n = 128, 35
    x = rng.normal(size=(3, k)).astype(np.float32)
    w = rng.integers(0, 2**32, size=(n, k * bits // 32), dtype=np.uint32)
    s = rng.normal(size=(n, k // group_size)).astype(np.float32) * np.float32(0.1)
    b = rng.normal(size=s.shape).astype(np.float32)
    with ExitStack() as cleanup:
        handles = _upload(vk, cleanup, w, s, b)
        expected = vk.qmm_dense_affine(x, w, s, b, bits=bits, group_size=group_size)
        _assert_bits(vk.qmm_dense_affine_resident(x, *handles, N=n, bits=bits, group_size=group_size), expected)


def test_resident_exl3_bit_exact(vk):
    rng = np.random.default_rng(34)
    k = n = 128
    rate_x2 = 5
    x = rng.normal(size=(5, k)).astype(np.float32)
    trellis = rng.integers(0, 2**16, size=(k // 16, n // 16, 8 * rate_x2), dtype=np.uint16)
    suh = rng.choice([-1.0, 1.0], k).astype(np.float32)
    svh = rng.choice([-1.0, 1.0], n).astype(np.float32)
    scales = rng.uniform(0.7, 1.2, n).astype(np.float32)
    with ExitStack() as cleanup:
        handles = _upload(vk, cleanup, trellis, suh, svh, scales)
        expected = vk.exl3_mul1_qmm(x, trellis, suh, svh, scales)
        _assert_bits(vk.exl3_mul1_qmm_resident(x, *handles, N=n, rate_x2=rate_x2), expected)


def test_small_buffers_preserve_independent_contents_after_reuse(vk):
    rng = np.random.default_rng(42)
    payloads = [rng.integers(0, 256, size=i * 37 + 1, dtype=np.uint8) for i in range(48)]
    with ExitStack() as live, ExitStack() as retired:
        survivors = _upload(vk, live, *payloads[::2])
        released = _upload(vk, retired, *payloads[1::2])
        retired.close()
        replacements = [payload[::-1].copy() for payload in payloads[1::2]]
        new = _upload(vk, live, *replacements)
        assert set(new).isdisjoint(released)
        for handle, payload in zip(survivors + new, payloads[::2] + replacements, strict=True):
            assert vk.download_bytes(handle, payload.nbytes) == payload.tobytes()


def test_projection_shards_are_bit_exact(vk, monkeypatch):
    from zord_engine import _vulkan_weight_shards
    from zord_engine._vulkan_common import AffineLinear, DenseLinear, EXL3Linear, _ResidentProjections

    # Force each format across a descriptor boundary using tiny fixtures.
    limit = 16 * 1024
    monkeypatch.setattr(_vulkan_weight_shards, "MAX_PROJECTION_BUFFER_BYTES", limit)
    k, n = 128, 512
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, k)).astype(np.float32)
    from zord_engine._vulkan_common import bf16_bits

    dense = DenseLinear.from_array(bf16_bits(rng.normal(size=(n, k)).astype(np.float32)))
    w = rng.integers(0, 2**32, size=(n, k * 6 // 32), dtype=np.uint32)
    meta = rng.normal(size=(n, 2)).astype(np.float16)
    t = rng.integers(0, 2**16, size=(k // 16, n // 16, 40), dtype=np.uint16)
    projections = (
        dense,
        AffineLinear(w, meta, meta, 6, 64),
        EXL3Linear(t, np.ones(k, np.float32), np.ones(n, np.float32), rng.normal(size=n).astype(np.float32)),
    )

    class RangeLimitedBackend(VulkanBackend):
        def buf_create(self, data):
            assert data.nbytes <= limit
            return super().buf_create(data)

    with ExitStack() as cleanup:
        resident = _ResidentProjections(RangeLimitedBackend(), cleanup, k)
        resident.prepare(projections)
        for w in projections:
            _assert_bits(resident.project(w, x), w.project(vk, x))


def test_explicit_context_abi_lifetime(vk):
    # The C API's context is process-global. Exercise shutdown out of process
    # so it cannot change the legacy Python backend state for other tests.
    code = textwrap.dedent("""
        import ctypes as C
        import os
        import sys
        import numpy as np
        from zord_engine.vulkan_backend import _bind

        lib = C.CDLL(sys.argv[1])
        _bind(lib)
        spv = os.fsencode(sys.argv[2])
        ctx = lib.zord_vk_create(spv)
        assert ctx and lib.zord_vk_context_handle() == ctx
        w = np.array([0x3F803F80], dtype=np.uint32)  # BF16 [1, 1]
        x = np.array([2, 4], dtype=np.float32)
        y = np.array([-1], dtype=np.float32)
        buf = lib.zord_vk_buf_create(ctx, w.ctypes.data, w.nbytes)
        assert buf and not lib.zord_vk_buf_create(0, w.ctypes.data, w.nbytes)
        assert lib.zord_vk_buf_count(ctx) == 1
        run = lib.zord_vk_gemv_bf16_resident
        assert run(0, x.ctypes.data, buf, y.ctypes.data, 1, 2, 1) != 0 and y.item() == -1
        assert run(ctx, x.ctypes.data, buf, y.ctypes.data, 1, 2, 1) == 0 and y.item() == 6
        assert lib.zord_vk_buf_destroy(ctx, buf) == 0
        assert lib.zord_vk_buf_count(ctx) == 0 and lib.zord_vk_buf_destroy(ctx, buf) != 0
        pending = lib.zord_vk_buf_create(ctx, w.ctypes.data, w.nbytes)
        assert pending and lib.zord_vk_destroy(ctx) == 0
        assert lib.zord_vk_context_handle() == 0
        new_ctx = lib.zord_vk_create(spv)
        assert new_ctx and new_ctx != ctx and lib.zord_vk_buf_count(new_ctx) == 0
        assert run(new_ctx, x.ctypes.data, pending, y.ctypes.data, 1, 2, 1) != 0
        assert lib.zord_vk_destroy(ctx) != 0 and lib.zord_vk_destroy(new_ctx) == 0
    """)
    result = subprocess.run([sys.executable, "-c", code, *map(str, vk._paths())],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_resident_two_layer_decode_benchmark(vk):
    # Benchmark a fresh process, not the allocator and pipeline caches left
    # behind by all preceding tests. This also verifies peak RSS in isolation.
    code = textwrap.dedent("""
        import runpy
        import sys
        sys.modules['mlx'] = sys.modules['mlx_lm'] = None
        runpy.run_path(sys.argv[1])['_benchmark_two_layer_decode']()
    """)
    result = subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve())],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout.strip())


def _benchmark_two_layer_decode():
    from zord_engine._vulkan_common import get_process_rss_mb
    from zord_engine.vulkan_runtime import VulkanQwen4Runtime, build_synthetic_vulkan_qwen4

    class UploadEachCall(VulkanBackend):
        buf_create = buf_destroy = None

    created, destroyed = [], []

    class CountingBackend(VulkanBackend):
        def buf_create(self, data):
            handle = super().buf_create(data)
            created.append(handle)
            return handle

        def buf_destroy(self, handle):
            super().buf_destroy(handle)
            destroyed.append(handle)

    # This fixture isolates v1.7 weight residency; the v1.8 benchmark
    # compares command graphs against this same resident standalone path.
    resident_backend = CountingBackend(enable_batch_graph=False)
    initial_count = resident_backend.resident_buffer_count()
    with build_synthetic_vulkan_qwen4(
        backend=UploadEachCall(), dtype="bfloat16", hidden_size=128, num_layers=2,
        num_experts=2, top_k=1, vocab_size=16384,
    ) as host:
        with VulkanQwen4Runtime(host.weights, backend=resident_backend) as resident:
            assert created and len(created) == len(set(created))
            allocated = len(created)
            prompt = [17, 26, 19, 50]
            results = {rt: [] for rt in (host, resident)}
            for i in range(7):
                order = (host, resident) if i % 2 == 0 else (resident, host)
                logits = {}
                for rt in order:
                    state = rt.new_state()
                    row = rt.prefill(prompt, state)
                    start = perf_counter()
                    chain = []
                    for _ in range(5):
                        row = rt.decode_token(int(np.argmax(row)), state)
                        chain.append(row)
                    elapsed = (perf_counter() - start) / len(chain)
                    if i:
                        results[rt].append(elapsed)
                    logits[rt] = np.stack(chain)
                _assert_bits(logits[host], logits[resident])
            assert len(created) == allocated and not destroyed  # no reuploads during decode
            a, b = median(results[host]), median(results[resident])
            print(f"Two-layer Qwen4 decode: upload/call {a * 1000:.3f} ms/token; "
                  f"resident {b * 1000:.3f} ms/token ({a / b:.2f}x)")
            # Driver load varies (especially under a concurrent GPU benchmark),
            # so report timings but don't make wall-clock speed a correctness gate.
        assert sorted(created) == sorted(destroyed)
        assert resident_backend.resident_buffer_count() == initial_count
    rss = get_process_rss_mb()
    print(f"Two-layer benchmark peak RSS: {rss:.1f} MiB")
    assert 0 < rss < 250
