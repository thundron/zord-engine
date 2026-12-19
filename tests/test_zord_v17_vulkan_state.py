"""Tiny v1.7 runtime tests: standalone Vulkan, no checkpoints or MLX execution."""
from __future__ import annotations

import builtins
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from zord_engine._vulkan_common import AffineLinear, bf16_bits
from zord_engine.prefix_cache import PrefixStateCache
from zord_engine.speculative import PromptLookupDrafter, SpeculativeDecoder
from zord_engine.vulkan_backend import VulkanBackend
from zord_engine.vulkan_runtime import VulkanQwen4Runtime, build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available() or not backend.supports_resident_projections():
        reason = backend.unavailable_reason or "Rebuild the v1.7 native Vulkan library"
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return backend


@pytest.fixture(autouse=True)
def no_mlx_imports(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name.split(".")[0] not in {"mlx", "mlx_lm", "exl3_mlx"}, name
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def tiny(kind, vk, **kwargs):
    sizes = dict(vocab_size=32, hidden_size=16, num_experts=2, top_k=1, backend=vk)
    if kind == "qwen":
        return build_synthetic_vulkan_qwen4(**(sizes | kwargs))
    return build_synthetic_vulkan_deepseek(**(sizes | dict(num_layers=1, moe_backend="dense") | kwargs))


def assert_exact_state(actual, expected):
    assert actual.position == expected.position
    assert actual.token_history == expected.token_history
    assert actual.kv_nbytes == expected.kv_nbytes
    for a, b in zip(actual._caches(), expected._caches(), strict=True):
        assert a.seq_len == b.seq_len and a.bits == b.bits
        for x, y in zip(a.rows, b.rows, strict=True):
            for left, right in zip(x.arrays, y.arrays, strict=True):
                np.testing.assert_array_equal(left[:a.seq_len], right[:b.seq_len])
    for a, b in zip(actual._aux(), expected._aux(), strict=True):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for i in a:
                np.testing.assert_array_equal(a[i], b[i])
        else:
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["qwen", "deepseek"])
@pytest.mark.parametrize("bits", [None, 4, 8])
def test_rollback_exact_for_causal_state_and_keeps_allocations(vk, monkeypatch, kind, bits):
    # Exercise multiple KV tiles, including a block which crosses a tile edge,
    # without using a genuinely long GPU prompt.
    import zord_engine._vulkan_common as common
    import zord_engine._vulkan_deepseek as deepseek
    import zord_engine._vulkan_qwen4 as qwen

    for module in (common, deepseek, qwen):
        monkeypatch.setattr(module, "KV_TILE", 4)
    with tiny(kind, vk, kv_bits=bits, prefill_chunk_size=2) as rt:
        state = rt.new_state()
        rt.prefill([5, 0, 3], state)  # EOS resets PLE or Engram context.
        baseline, oracle = state.fork(), state.fork()
        before_failure = baseline.fork()
        tokens = [9, 0, 12, 4, 18]
        if kind == "qwen":
            positions = np.array([[8, 9, 7, 9, 12], [8, 10, 7, 9, 12], [8, 14, 7, 9, 12]])
            kw = dict(position_ids=positions)
            # The maximum MRoPE position at the middle checkpoint is not the
            # last token's max and is not the max of the rejected suffix.
            want = rt.step(tokens[:3], oracle, position_ids=positions[:, :3])[0]
        else:
            kw = {}
            want = np.stack([rt.decode_token(t, oracle) for t in tokens[:3]])

        def no_clone(*_):
            pytest.fail("verification cloned the cached context")

        monkeypatch.setattr(type(state), "fork", no_clone)
        for cache in state._caches():
            monkeypatch.setattr(type(cache), "fork", no_clone)
        with rt.speculative_checkpoint(state) as trim:
            got = rt.step(tokens, state, **kw)[0]
            np.testing.assert_array_equal(got[:3], want)
            allocations = [tuple(row.arrays for row in cache.rows) for cache in state._caches()]
            trim(3)
            for cache, storage in zip(state._caches(), allocations, strict=True):
                assert all(row.arrays is arrays for row, arrays in zip(cache.rows, storage, strict=True))
        assert_exact_state(state, oracle)
        np.testing.assert_array_equal(rt.decode_token(23, state), rt.decode_token(23, oracle))
        assert_exact_state(state, oracle)
        assert rt.get_metrics()["kv_cache"]["compressed_bytes"] == state.kv_nbytes

        rolled_back = baseline
        survivor = oracle.position
        with pytest.raises(RuntimeError, match="injected"):
            with rt.speculative_checkpoint(rolled_back) as trim:
                rt.step(tokens, rolled_back)
                trim(2)
                raise RuntimeError("injected")
        assert_exact_state(rolled_back, before_failure)
        assert state.position == survivor
        with rt.speculative_checkpoint(rolled_back):
            rt.step(tokens, rolled_back)
        assert_exact_state(rolled_back, before_failure)
        with pytest.raises(RuntimeError, match="completed"):
            trim(1)


@pytest.mark.parametrize("kind", ["qwen", "deepseek"])
def test_chunked_prefill_prefix_cache_isolation_and_kv_memory(vk, monkeypatch, kind):
    prompt = [4, 6, 8, 0, 11, 12, 19, 3]
    byte_counts = {}
    with tiny(kind, vk, prefill_chunk_size=3, kv_bits=4) as runtime:
        original = runtime._forward
        observed = []

        def record(ids, state, mode, **kwargs):
            observed.append((len(ids), mode))
            return original(ids, state, mode, **kwargs)

        monkeypatch.setattr(runtime, "_forward", record)
        cache = PrefixStateCache(min_prefix_tokens=2)
        state, logits, hit = runtime.prefill_with_prefix_cache(prompt, cache, cache_split_prefix_len=5)
        assert hit == 0 and observed == [(3, "none"), (2, "last"), (3, "last")]
        observed.clear()
        reused, exact, hit = runtime.prefill_with_prefix_cache(prompt, cache)
        assert hit == len(prompt) and not observed
        np.testing.assert_array_equal(exact, logits)
        exact[:] = np.nan
        runtime.decode_token(16, reused)
        suffix = [14, 17, 1, 21]
        observed.clear()
        reused, partial, hit = runtime.prefill_with_prefix_cache(prompt[:5] + suffix, cache)
        assert hit == 5 and observed == [(3, "none"), (1, "last")]
        reference = runtime.new_state()
        direct = runtime.prefill(prompt[:5] + suffix, reference)
        np.testing.assert_array_equal(partial, direct)
        assert_exact_state(reused, reference)
        assert state.token_history == prompt
        byte_counts[4] = state.kv_nbytes
        for bits in (8, None):
            with tiny(kind, vk, kv_bits=bits) as other:
                separate, _, hit = other.prefill_with_prefix_cache(prompt, cache)
                assert hit == 0  # Different runtime or KV codec isn't a valid hit.
                byte_counts[bits] = separate.kv_nbytes
    assert byte_counts[4] < byte_counts[8] < byte_counts[None]


def test_resident_uploads_once_batch_rows_and_release_only_owned(vk, monkeypatch):
    # Six-bit affine vocabulary head with BF16 metadata, over an input width
    # of 32; EXL3 synthetic DeepSeek exercises the other resident entrypoint.
    base = tiny("qwen", vk, hidden_size=32)
    q = np.tile(np.array([[0xffffffff, 0x25465581, 0x129638ab, 0x0, 0x9, 0x4321]], np.uint32), (32, 1))
    affine = AffineLinear(q, bf16_bits(np.full((32, 1), 0.01)), bf16_bits(np.full((32, 1), -0.02)), 6, 32, "bfloat16")
    native = replace(base.weights, lm_head=replace(base.weights.lm_head, value=affine))
    base.close()
    from zord_engine import _vulkan_weight_shards
    # Force output shards even with tiny tensors; an EXL3 shard still covers
    # a whole 128-wide transform block.
    monkeypatch.setattr(_vulkan_weight_shards, "MAX_PROJECTION_BUFFER_BYTES", 8 * 1024)
    prior = vk.resident_buffer_count()
    external = vk.buf_create(np.zeros((1, 16), dtype=np.uint32))
    upload, destroy = vk.buf_create, vk.buf_destroy
    acquired, released, calls = [], [], []

    def create(a):
        handle = upload(a)
        acquired.append(handle)
        return handle

    def free(handle):
        released.append(handle)
        destroy(handle)

    monkeypatch.setattr(vk, "buf_create", create)
    monkeypatch.setattr(vk, "buf_destroy", free)
    for name in ("gemv_bf16_resident", "qmm_dense_affine_resident", "exl3_mul1_qmm_resident"):
        fn = getattr(vk, name)

        def observe(x, *args, fn=fn, name=name, **kwargs):
            calls.append((name, np.asarray(x).reshape(-1, x.shape[-1]).shape[0]))
            return fn(x, *args, **kwargs)

        monkeypatch.setattr(vk, name, observe)
    for name in ("gemv_bf16", "qmm_dense_affine", "exl3_mul1_qmm"):
        monkeypatch.setattr(vk, name, lambda *_a, **_kw: pytest.fail("staged a persistent weight"))
    with ExitStack() as cleanup:
        cleanup.callback(destroy, external)
        for expected, build in (
            ("qmm_dense_affine_resident", lambda: VulkanQwen4Runtime(native, backend=vk, prefill_chunk_size=2)),
            ("exl3_mul1_qmm_resident", lambda: tiny("deepseek", vk, hidden_size=128, moe_backend="exl3")),
        ):
            with build() as runtime:
                init_uploads = len(acquired)
                state = runtime.new_state()
                runtime.prefill([2, 4, 5], state)
                assert len(acquired) == init_uploads
                calls.clear()
                with runtime.speculative_checkpoint(state) as trim:
                    logits = runtime.step([6, 8, 6, 8, 6], state)
                    trim(2)
                assert len(acquired) == init_uploads and np.isfinite(logits).all()
                assert ("gemv_bf16_resident", 5) in calls
                assert (expected, 5) in calls
            runtime.close()  # No double destroy.
        tracked = set(acquired)
        assert acquired and Counter(acquired) == Counter(h for h in released if h in tracked)
        assert len(set(released)) == len(released)  # slab views and buffers also close exactly once
        np.testing.assert_array_equal(vk.gemv_bf16_resident(np.ones(32), external, N=1), [0])
    assert vk.resident_buffer_count() == prior


def test_qwen_typed_hero_batches_mixed_resident_bitrates(vk, monkeypatch):
    seen = []
    qmm = vk.qmm_dense_affine_resident

    def record(x, *args, **kwargs):
        seen.append((x.shape[0], kwargs["bits"]))
        return qmm(x, *args, **kwargs)

    monkeypatch.setattr(vk, "qmm_dense_affine_resident", record)
    monkeypatch.setattr(vk, "qmm_affine", lambda *_a, **_kw: pytest.fail("staged a typed HERO weight"))
    with tiny("qwen", vk, hidden_size=64, num_experts=3, top_k=3,
              use_hadamard_moe=True, dtype="bfloat16") as runtime:
        state = runtime.new_state()
        assert np.isfinite(runtime.step([1, 2, 3], state)).all()
        assert set(seen) == {(3, 2), (3, 3), (3, 4)}


def test_upload_failure_releases_prior_handles(vk, monkeypatch):
    with tiny("qwen", vk) as existing:
        native = existing.weights
    upload, destroy = vk.buf_create, vk.buf_destroy
    acquired, released = [], []

    def fail_third(a):
        if len(acquired) == 2:
            raise RuntimeError("injected upload failure")
        handle = upload(a)
        acquired.append(handle)
        return handle

    def free(handle):
        released.append(handle)
        destroy(handle)

    monkeypatch.setattr(vk, "buf_create", fail_third)
    monkeypatch.setattr(vk, "buf_destroy", free)
    prior = vk.resident_buffer_count()
    with pytest.raises(RuntimeError, match="injected upload failure"):
        VulkanQwen4Runtime(native, backend=vk)
    assert [handle for handle in released if handle in acquired] == acquired[::-1]
    assert vk.resident_buffer_count() == prior


@pytest.mark.parametrize("kind", ["qwen", "deepseek"])
def test_matching_promptlookup_increases_batch_depth(vk, monkeypatch, kind):
    with tiny(kind, vk, kv_bits=8) as runtime:
        # Force repetition without bypassing the real resident head or any of
        # the transformer, GDN, QSA/MLA or n-gram transitions under test.
        head = runtime.weights.lm_head

        def repeating_head(*args):
            logits = head(*args)
            logits[..., 7] = logits.max(axis=-1) + 1
            return logits

        monkeypatch.setattr(runtime, "weights", replace(runtime.weights, lm_head=repeating_head))
        prompt = [7] * 8
        expected = list(runtime.generate(prompt, max_new_tokens=17))
        batches = []
        step = runtime.step

        def verify(ids, *args, **kwargs):
            batches.append(len(ids))
            return step(ids, *args, **kwargs)

        monkeypatch.setattr(runtime, "step", verify)
        decoder = SpeculativeDecoder(runtime, PromptLookupDrafter(), num_speculative_tokens=4,
                                     adaptive_k=True, batched_verify=True)
        actual = list(decoder.generate(prompt, max_new_tokens=17))
        assert actual == expected == [7] * 17
        assert batches == [5, 5, 6]
        assert decoder.stats.accepted == decoder.stats.drafted == 13
        assert decoder.stats.tokens_per_target_call == 16 / 3
        assert runtime.get_metrics()["speculative"]["target_tokens_committed"] == 16

        class RejectMiddle(PromptLookupDrafter):
            def draft(self, *args, **kwargs):
                draft = super().draft(*args, **kwargs)
                if len(draft) > 1:
                    draft[1] = 9
                return draft

        batches.clear()
        rejected = SpeculativeDecoder(runtime, RejectMiddle(), num_speculative_tokens=4, adaptive_k=False)
        assert list(rejected.generate(prompt, max_new_tokens=4)) == expected[:4]
        assert batches == [4, 2]
        assert rejected.stats.target_tokens_processed == 6
        assert rejected.stats.target_tokens_committed == 4
        assert rejected.stats.accepted == 2


def test_fresh_process_native_prompt_lookup_with_mlx_blocked(vk):
    program = """
        import sys
        sys.modules['mlx'] = sys.modules['mlx_lm'] = None
        from zord_engine.speculative import PromptLookupDrafter, SpeculativeDecoder
        from zord_engine.prefix_cache import PrefixStateCache
        from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4
        for build, extra in ((build_synthetic_vulkan_qwen4, {}),
                             (build_synthetic_vulkan_deepseek, {'moe_backend': 'dense'})):
            with build(hidden_size=16, vocab_size=16, num_experts=1, top_k=1,
                       prefill_chunk_size=2, kv_bits=4, **extra) as runtime:
                prompt = [2, 3, 5, 2, 3, 5]
                cache = PrefixStateCache(min_prefix_tokens=2)
                expected = list(runtime.generate(prompt, max_new_tokens=5, prefix_cache=cache))
                decoder = SpeculativeDecoder(runtime, PromptLookupDrafter())
                assert list(decoder.generate(prompt, max_new_tokens=5, prefix_cache=cache)) == expected
                assert cache.hits == 1
        assert not any(name.startswith('mlx.') for name in sys.modules)
    """
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(program)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
