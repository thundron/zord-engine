"""Tiny end-to-end proofs for v1.16; no checkpoint loading or heavy benchmarks."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
import pytest


def _peak_mib():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def _worker(name, *args):
    program = "import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])"
    result = subprocess.run([sys.executable, "-c", program, str(Path(__file__)), name, *map(str, args)],
                            capture_output=True, text=True, timeout=90)
    if result.returncode == 77:
        pytest.skip(result.stdout.strip() or "GPU backend unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout.strip())


def _metal():
    try:
        import mlx.core as mx
    except ImportError:
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        raise SystemExit(77)
    return mx


def _weights(path, family, layers, *, host_embedding=False):
    """Repeat tiny deterministic layers sharing storage, with unique state slots."""
    if family == "qwen4":
        from zord_engine.qwen4_runtime import Qwen4Runtime, build_synthetic_qwen4

        source = build_synthetic_qwen4(path, backend="metal", use_tiered_moe=False, use_hayate_ple=False,
                                       kv_hayate=None)
        blocks = [replace(source.weights.layers[i % 2], layer_idx=i,
                          ple=source.weights.layers[i % 2].ple if host_embedding else None)
                  for i in range(layers)]
        cfg = replace(source.cfg, num_hidden_layers=layers, layer_types=[layer.layer_type for layer in blocks])
        impl = Qwen4Runtime
    else:
        from zord_engine.deepseek_runtime import DeepSeekV4Runtime, build_synthetic_deepseek_v4

        source = build_synthetic_deepseek_v4(path, backend="metal", moe_backend="dense", mla_quant=(None, None))
        blocks = [replace(source.weights.layers[i % 2], layer_idx=i,
                          engram=source.weights.layers[i % 2].engram if host_embedding else None)
                  for i in range(layers)]
        cfg = replace(source.cfg, num_hidden_layers=layers,
                      engram_layer_indices=[layer.layer_idx for layer in blocks if layer.engram is not None])
        impl = DeepSeekV4Runtime
    weights = replace(source.weights, layers=blocks, config=cfg)
    return source, impl, weights


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_static_kv_grow_mask_clone_and_trim(dtype):
    mx = pytest.importorskip("mlx.core")
    from zord_engine.kv_cache import StaticKVCache, static_kv_attention

    def row(value, size=1):
        return mx.full((1, 1, size, 8), value, getattr(mx, dtype))

    c = StaticKVCache()
    c.append(row(1, 255), row(2, 255))
    assert c.capacity == 256
    snapshot = c.clone()
    c.append(row(9, 2), row(99, 2))
    assert c.seq_len == 257 and c.capacity == 512
    buffers = c.k_buf, c.v_buf
    c.truncate(255)
    assert (c.k_buf is buffers[0] and c.v_buf is buffers[1]) and c.capacity == 512
    c.append(row(3), row(4))
    assert c.capacity == 512 and c.seq_len == 256
    keys, values = c.get_kv()
    np.testing.assert_array_equal(np.asarray(keys.astype(mx.float32))[0, 0, -2:, 0], [1, 3])
    np.testing.assert_array_equal(np.asarray(snapshot.get_kv()[1].astype(mx.float32)), 2)
    actual = static_kv_attention(row(1), c.k_buf, c.v_buf, mx.array([255]), scale=8 ** -0.5)
    expected = mx.fast.scaled_dot_product_attention(row(1), keys, values, scale=8 ** -0.5)
    np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32)))


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
@pytest.mark.parametrize("layers", [2, 8])
def test_warmed_compiled_decode_parity_and_time(tmp_path, family, layers):
    _worker("_compiled_decode", tmp_path, family, layers)


def _compiled_decode(path, family, layers):
    mx = _metal()
    source, cls, weights = _weights(path, family, int(layers))
    traces = []
    compile_graph = mx.compile

    def count_traces(fun, *args, **kwargs):
        def trace(*inputs):
            # Count layer traces carrying recurrent state or KV, not nested
            # projection helpers (which take 2-D weights and scalar epsilon).
            if any(item.ndim >= 3 for item in inputs[1:]):
                traces.append(tuple(item.shape for item in inputs))
            return fun(*inputs)

        return compile_graph(trace, *args, **kwargs)

    mx.compile = count_traces
    with ExitStack() as stack:
        stack.callback(source.close)
        eager, compiled = (cls(weights, compile_decode=flag) for flag in (False, True))
        for rt in (eager, compiled):
            stack.callback(rt.close)
        prompt = [4, 17, 5, 23]

        def run(rt):
            state = rt.new_state()
            row = rt.prefill(prompt, state)
            row = rt.decode_token(int(row.argmax()), state)  # trace/initial pipeline warm-up
            logits, ids = [], []
            start = perf_counter()
            for _ in range(5):
                token = int(row.argmax())
                row = rt.decode_token(token, state)
                logits.append(row)
                ids.append(token)
            elapsed = (perf_counter() - start) / len(ids)
            # Existing speculative trim must continue to rewind these buffers.
            reference = state.clone()
            with rt.speculative_checkpoint(state) as trim:
                rt.step([17, 23, 31], state)
                trim(0)
            assert state.seq_len == reference.seq_len and state.token_history == reference.token_history
            restored = state.kv_caches if family == "qwen4" else state.mla_caches
            original = reference.kv_caches if family == "qwen4" else reference.mla_caches
            for i, cache in restored.items():
                assert cache.seq_len == original[i].seq_len
                for got, want in zip(cache.get_kv(mx.float32), original[i].get_kv(mx.float32), strict=True):
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
            assert state.last_hidden is reference.last_hidden
            want, got = rt.decode_token(13, reference), rt.decode_token(13, state)
            assert np.max(np.abs(got - want)) < 5e-4
            assert int(got.argmax()) == int(want.argmax())
            return np.stack(logits), ids, elapsed

        elapsed = ([], [])
        max_diff = 0.0
        for _ in range(2):
            want, want_ids, a = run(eager)
            got, got_ids, b = run(compiled)
            max_diff = max(max_diff, float(np.max(np.abs(got - want))))
            assert max_diff < 5e-4
            assert got_ids == want_ids
            elapsed[0].append(a)
            elapsed[1].append(b)
        assert len(traces) == int(layers), traces  # one trace per layer at fixed shapes, across sessions
        a, b = map(median, elapsed)
        print(f"{family} {layers}L: eager {a * 1000:.3f} ms/token, compile {b * 1000:.3f} ms/token, "
              f"{a / b:.2f}x; max logit diff {max_diff:.2g}")
    mx.clear_cache()
    assert _peak_mib() < 250


def test_tree_mask_uses_only_ancestors_and_depth():
    from zord_engine import CandidateTree

    tree = CandidateTree(tokens=[1, 2, 3, 4, 5], parents=[-1, 0, -1, 1, 0])
    assert tuple(tree.position_offsets) == (0, 1, 0, 2, 1)
    assert tree.parent_chain(3) == (0, 1, 3)
    np.testing.assert_array_equal(tree.attention_mask(2), [
        [1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0],
        [1, 1, 0, 0, 1, 0, 0],
        [1, 1, 1, 1, 0, 1, 0],
        [1, 1, 1, 0, 0, 0, 1],
    ])
    with pytest.raises(ValueError):
        CandidateTree(tokens=[1, 2], parents=[-1, 1])


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
def test_tree_sibling_recovers_full_path_in_one_forward(tmp_path, family):
    _worker("_tree", tmp_path, family)


def _tree(path, family):
    mx = _metal()
    from zord_engine.speculative import BaseDrafter, SpeculativeDecoder

    source, cls, weights = _weights(path, family, 2, host_embedding=True)
    with ExitStack() as stack:
        stack.callback(source.close)
        rt = cls(weights, compile_decode=False)
        stack.callback(rt.close)
        baseline = rt.new_state()
        prompt = [4, 17, 5, 23]
        head = rt.prefill(prompt, baseline)
        oracle, state = baseline.clone(), baseline.clone()
        greedy = []
        for _ in range(8):
            token = int(head.argmax())
            greedy.append(token)
            head = rt.decode_token(token, oracle)
        assert rt.eos_token_id not in greedy[:5]

        class Branches(BaseDrafter):
            def draft(self, *args, **kwargs):
                return [(greedy[1] + 1) % rt.vocab_size] * 4

            def draft_paths_from_state(self, *args, **kwargs):
                return [self.draft(), greedy[1:5]]

        forwards, commits = [], []
        last_logits = None
        forward_tree, commit_tree = rt.forward_tree, rt.commit_tree

        def forward(tree, target_state):
            nonlocal last_logits
            before = (target_state.seq_len, list(target_state.token_history))
            result = forward_tree(tree, target_state)
            assert before == (target_state.seq_len, target_state.token_history)
            forwards.append(tree)
            last_logits = result[0]
            return result

        def commit(target_state, branch_state, node):
            result = commit_tree(target_state, branch_state, node)
            commits.append((target_state.seq_len, list(target_state.token_history)))
            return result

        rt.forward_tree, rt.commit_tree = forward, commit
        decoder = SpeculativeDecoder(rt, Branches(), num_speculative_tokens=4, adaptive_k=False, tree_verify=True)
        emitted = list(decoder.generate(prompt, max_new_tokens=5))
        assert emitted == greedy[:5]
        assert len(forwards) == len(commits) == 1
        assert len(forwards[0]) == 9  # anchor + two disjoint four-token paths
        assert commits[0] == (len(prompt) + 5, prompt + greedy[:5])

        # Verify the committed state, rather than only the returned tokens.
        tree = forwards[0]
        chain, next_token = decoder.verify_tree(tree, state, anchor=greedy[0])
        rows = np.asarray(last_logits).reshape(len(tree), -1)
        assert tuple(tree.tokens[i] for i in chain) == tuple(greedy[:5])
        assert next_token == greedy[5] and len(forwards) == len(commits) == 2
        matching = baseline.clone()
        for token in greedy[:5]:
            next_row = rt.decode_token(token, matching)
        assert state.token_history == matching.token_history
        caches = state.kv_caches if family == "qwen4" else state.mla_caches
        ref_caches = matching.kv_caches if family == "qwen4" else matching.mla_caches
        for i, cache in caches.items():
            assert cache.seq_len == state.seq_len == matching.seq_len
            for got, want in zip(cache.get_kv(mx.float32), ref_caches[i].get_kv(mx.float32), strict=True):
                np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=5e-4, rtol=0)
        names = (("gdn_conv_states", "gdn_recurrent_states", "ple_conv_states") if family == "qwen4"
                 else ("engram_conv_states",))
        for name in names:
            got, want = getattr(state, name), getattr(matching, name)
            assert got.keys() == want.keys()
            for i in got:
                np.testing.assert_allclose(np.asarray(got[i].astype(mx.float32)),
                                           np.asarray(want[i].astype(mx.float32)), atol=5e-4, rtol=0)
        if family == "deepseek":
            np.testing.assert_allclose(np.asarray(state.dspark_features), np.asarray(matching.dspark_features),
                                       atol=5e-4, rtol=0)
        next_tree = rows[chain[-1]]
        for expected in greedy[5:]:
            assert int(next_tree.argmax()) == int(next_row.argmax()) == expected
            next_tree, next_row = rt.decode_token(expected, state), rt.decode_token(expected, matching)
            assert np.max(np.abs(next_tree - next_row)) < 5e-4
        print(f"{family}: rejected the primary branch and committed {len(chain)} tokens in 1 target pass")
    assert _peak_mib() < 250


@pytest.mark.skipif(sys.platform != "darwin", reason="Exact submit budget is for MoltenVK")
@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
@pytest.mark.parametrize("layers", [2, 40])
def test_moltenvk_one_submit_no_routing_readback_or_leaks(tmp_path, family, layers):
    _worker("_export_vulkan_reference", tmp_path, family, layers)
    _worker("_run_vulkan_without_mlx", tmp_path, family, layers)


def _vk():
    from zord_engine.vulkan_backend import VulkanBackend

    backend = VulkanBackend()
    if not backend.is_available() or not backend.supports_full_graph():
        reason = backend.unavailable_reason or "Vulkan full graph unavailable"
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            raise AssertionError(reason)
        print(reason)
        raise SystemExit(77)
    return backend


def _export_vulkan_reference(path, family, layers):
    _metal()
    import pickle
    from types import SimpleNamespace
    from zord_engine.vulkan_runtime import VulkanDeepSeekRuntime, VulkanQwen4Runtime

    path = Path(path)
    source, cls, weights = _weights(path, family, int(layers))
    # Keep >1 expert and route, while bounding 40-layer fixture upload/RSS.
    blocks = [replace(layer, g_w=layer.g_w[:3], dense_exp_gu=layer.dense_exp_gu[:3],
                      dense_exp_dn=layer.dense_exp_dn[:3],
                      **({"router_bias": layer.router_bias[:3]} if getattr(layer, "router_bias", None) is not None
                         else {})) for layer in weights.layers]
    weights = replace(weights, layers=blocks, config=replace(weights.config, num_experts=3, num_experts_per_tok=2))
    native_cls = VulkanQwen4Runtime if family == "qwen4" else VulkanDeepSeekRuntime

    class CaptureConvertedWeights(native_cls):
        def __init__(self, weights, **kwargs):
            # Run the production converter without creating a second GPU context.
            self.weights, self._cleanup = weights, ExitStack()

    with ExitStack() as stack:
        stack.callback(source.close)
        metal = cls(weights, compile_decode=False)
        stack.callback(metal.close)
        convert = (CaptureConvertedWeights.from_qwen4_weights if family == "qwen4" else
                   CaptureConvertedWeights.from_deepseek_weights)
        capture = convert(weights)
        stack.callback(capture._cleanup.close)
        native = capture.weights
        # DeepSeek conversion preserves the source config's structural API;
        # serialize it without an MLX-module class dependency in the test.
        if family == "deepseek":
            native = replace(native, config=SimpleNamespace(**vars(native.config)))
        with (path / "native.pkl").open("wb") as handle:
            pickle.dump(native, handle)
        state = metal.new_state()
        prompt = [4, 17, 5, 23]
        logits = metal.prefill(prompt, state)
        expected = [logits]
        for _ in range(2):
            logits = metal.decode_token(int(logits.argmax()), state)
            expected.append(logits)
        np.savez(path / "reference.npz", prompt=prompt, logits=np.stack(expected))
    assert _peak_mib() < 250


def _run_vulkan_without_mlx(path, family, layers):
    import pickle
    from importlib.abc import MetaPathFinder

    class BlockMLX(MetaPathFinder):
        def find_spec(self, fullname, *args):
            if fullname.split(".", 1)[0] in {"mlx", "mlx_lm", "exl3_mlx"}:
                raise ImportError(f"blocked {fullname}")

    sys.meta_path.insert(0, BlockMLX())
    from zord_engine.vulkan_runtime import VulkanDeepSeekRuntime, VulkanQwen4Runtime

    path = Path(path)
    backend = _vk()
    cls = VulkanQwen4Runtime if family == "qwen4" else VulkanDeepSeekRuntime
    base = backend.resident_buffer_count()
    with (path / "native.pkl").open("rb") as handle:
        weights = pickle.load(handle)
    with np.load(path / "reference.npz") as data:
        prompt, expected = data["prompt"], data["logits"]
    read_into = backend.buf_read_into
    reads = []

    def observe(handle, dest, **kw):
        reads.append((dest.dtype, dest.size))
        return read_into(handle, dest, **kw)

    backend.buf_read_into = observe
    with cls(weights, backend=backend) as rt:
        state = rt.new_state()
        try:
            logits = rt.prefill(prompt, state)
            assert int(logits.argmax()) == int(expected[0].argmax())
            reads.clear()
            submits = backend.stats()["total_submits"]
            logits = rt.decode_token(int(logits.argmax()), state)
            assert backend.stats()["total_submits"] - submits == 1
            assert all(dtype == np.float32 for dtype, _ in reads)
            max_diff = float(np.max(np.abs(logits - expected[1])))
            assert max_diff < 5e-4 and int(logits.argmax()) == int(expected[1].argmax())
            if int(layers) == 2:
                # A fork holds exactly the live rows, so the very next decode
                # must grow KV. The copies belong to its command buffer too.
                fork = state.fork()
                state.close()
                state = fork
                assert all(cache.device[0].shape[0] == state.position for cache in state._caches())
            reads.clear()
            submits = backend.stats()["total_submits"]
            logits = rt.decode_token(int(logits.argmax()), state)
            assert state._device_active
            assert backend.stats()["total_submits"] - submits == 1
            assert (np.dtype(np.float32), expected.shape[-1]) in reads
            assert all(dtype == np.float32 for dtype, _ in reads)  # no int32 expert IDs read back
            max_diff = max(max_diff, float(np.max(np.abs(logits - expected[2]))))
            assert max_diff < 5e-4 and int(logits.argmax()) == int(expected[2].argmax())
        finally:
            state.close()
    assert backend.resident_buffer_count() == base
    assert not any(name.split(".", 1)[0] == "mlx" for name in sys.modules)
    peak = _peak_mib()
    assert peak < 250
    print(f"{family} {layers}L: 1 submit/token, Metal logit diff {max_diff:.2g}, "
          f"no routing readbacks/leaks; {peak:.1f} MiB peak")
