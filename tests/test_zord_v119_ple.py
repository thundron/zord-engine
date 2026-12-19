"""PLE v1.19 contract: token-only lookup before layer 0, unchanged layer-1 use."""

import os
import shutil

import numpy as np
import pytest

from zord_engine.hayate import HayatePLETable
from zord_engine.zig_io_backend import get_zig_io_backend


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from zord_engine import qwen4_runtime as qwen

    with mx.stream(mx.cpu):
        rt = qwen.build_synthetic_qwen4(tmp_path, kv_hayate=None, use_tiered_moe=False,
                                        prefill_chunk_size=2)
        try:
            ple = rt.weights.layers[1].ple
            events = []
            decode = ple.table.decode_rows
            prefetch = rt._prefetch_layer
            gate = qwen._apply_ngram_gate

            def decode_rows(ids):
                events.append(("lookup", ids.copy()))
                return decode(ids)

            def enter_layer(layer, h):
                events.append(layer.layer_idx)
                return prefetch(layer, h)

            def apply_gate(h, emb, *args, **kwargs):
                events.append("gate")
                assert emb.shape == (1, h.shape[1], 128) and emb.dtype == mx.float32
                return gate(h, emb, *args, **kwargs)

            monkeypatch.setattr(ple.table, "decode_rows", decode_rows)
            monkeypatch.setattr(rt, "_prefetch_layer", enter_layer)
            monkeypatch.setattr(qwen, "_apply_ngram_gate", apply_gate)

            def hash_tokens(tokens):
                return qwen.compute_ple_ngram_ids(np.asarray(tokens, dtype=np.int64),
                                                  rt._cfg_dict, ple.multipliers)

            def assert_lookups(*expected):
                assert len(events) == 4 * len(expected)
                for i, ids in enumerate(expected):
                    lookup, *rest = events[4 * i:4 * (i + 1)]
                    assert lookup[0] == "lookup" and rest == [0, "gate", 1]
                    np.testing.assert_array_equal(lookup[1], ids)
                    assert lookup[1].dtype == np.int64
                events.clear()

            yield rt, mx, hash_tokens, assert_lookups
        finally:
            rt.close()


def test_prefill_eos_and_checkpoint_trim(runtime):
    rt, mx, hash_tokens, assert_lookups = runtime
    state = rt.new_state()
    prefix = [9, 8, rt.eos_token_id, 5, 6]
    rt.prefill(prefix, state)
    expected = hash_tokens(prefix)
    assert_lookups(expected[:2], expected[2:4], expected[4:])
    assert state.token_history == prefix

    baseline = state.clone()
    ids = [12, rt.eos_token_id, 14]
    with rt.speculative_checkpoint(state) as trim:
        rt.step(ids, state)
        assert_lookups(hash_tokens(prefix + ids)[-len(ids):])
        trim(1)
    rt.step(mx.array(12), baseline)
    assert_lookups(hash_tokens(prefix + [12])[-1:])
    assert state.token_history == baseline.token_history == prefix + [12]
    assert state.seq_len == baseline.seq_len == len(prefix) + 1
    np.testing.assert_allclose(state.ple_conv_states[1], baseline.ple_conv_states[1], atol=1e-5)


def test_batch_and_tree_do_not_mix_contexts(runtime):
    from zord_engine.speculative import CandidateTree

    rt, _, hash_tokens, assert_lookups = runtime
    first, second = rt.new_state(), rt.new_state()
    prefix = [9, 8]
    rt.prefill(prefix, first)
    assert_lookups(hash_tokens(prefix))
    refs = [first.clone(), second.clone()]
    logits = rt.decode_batch([5, 3], [first, second])
    assert_lookups(np.stack([hash_tokens(prefix + [5])[-1], hash_tokens([3])[-1]]))
    for i, (state, ref, token) in enumerate(zip((first, second), refs, (5, 3))):
        context = ref.token_history + [token]
        want = rt.decode_token(token, ref)
        assert_lookups(hash_tokens(context)[-1:])
        assert state.token_history == ref.token_history == context
        np.testing.assert_allclose(logits[i], want, atol=5e-4, rtol=0)

    tree = CandidateTree.from_paths([[1, 0, 7], [1, 4], [2, 7]])
    committed = first.token_history.copy()
    tails = first.ple_conv_states.copy()
    _, branch = rt.forward_tree(tree, first)
    chains = [[tree.tokens[j] for j in tree.parent_chain(i)] for i in range(len(tree))]
    assert_lookups(np.stack([hash_tokens(committed + chain)[-1] for chain in chains]))
    rt.commit_tree(first, branch, None)
    assert first.token_history == committed and first.ple_conv_states[1] is tails[1]
    accepted = 2
    rt.commit_tree(first, branch, accepted)
    assert first.token_history == committed + chains[accepted]


def test_token_hash_reuses_checkpoint_prime_moduli(monkeypatch):
    from zord_engine import qwen4_runtime as qwen

    cfg = dict(ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_019, eos_token_id=1)
    multipliers = np.array([3, 5, 7], dtype=np.int64)
    ids = np.array([4, 6, 12, 1, 5], dtype=np.int64)
    sizes, offsets = qwen._ple_head_layout(cfg["ngram_vocab_size_base"], 16)
    want = [qwen._find_nth_prime_after(cfg["ngram_vocab_size_base"] - 1, i) for i in range(1, 17)]
    np.testing.assert_array_equal(sizes, want)
    np.testing.assert_array_equal(offsets, np.cumsum([0, *want[:-1]]))
    before = qwen.compute_ple_ngram_ids(ids, cfg, multipliers)

    def no_prime_search(*_):
        pytest.fail("PLE must not enumerate primes in the token path")

    monkeypatch.setattr(qwen, '_find_nth_prime_after', no_prime_search)
    np.testing.assert_array_equal(qwen.compute_ple_ngram_ids(ids, cfg, multipliers), before)


def test_missing_zig_has_actionable_diagnostic_and_numpy_fallback(tmp_path, monkeypatch):
    absent = tmp_path / "no-zord-io"
    monkeypatch.setenv("ZORD_IO_LIBRARY", str(absent))
    with HayatePLETable.pack_array(tmp_path / "rows.hple", np.ones((3, 128), np.float32), backend="numpy") as table:
        np.testing.assert_array_equal(table.decode_rows([2, 0]), table.decode_rows([2, 0], backend="numpy"))
        with pytest.raises(RuntimeError, match="no-zord-io.*zig build") as exc:
            table.decode_rows([2], backend="zig")
        assert isinstance(exc.value.__cause__, OSError)


def test_live_zig_auto_decode_and_retry_after_missing_library(tmp_path, monkeypatch):
    monkeypatch.delenv("ZORD_IO_LIBRARY", raising=False)
    default = get_zig_io_backend(required=os.environ.get("ZORD_IO_REQUIRE_LIVE") == "1")
    if default is None:
        pytest.skip("build zord_engine/zig_io first")
    late = tmp_path / default.library_path.name
    monkeypatch.setenv("ZORD_IO_LIBRARY", str(late))
    assert get_zig_io_backend() is None
    shutil.copy2(default.library_path, late)
    live = get_zig_io_backend(required=True)
    native_decode = live.decode_rows
    calls = []

    def decode(table, ids):
        calls.append(ids)
        return native_decode(table, ids)

    monkeypatch.setattr(live, "decode_rows", decode)
    rows = np.random.default_rng(42).standard_normal((4, 128), dtype=np.float32)
    with HayatePLETable.pack_array(tmp_path / "rows.hple", rows, backend="numpy") as table:
        ids = np.array([[3, 0], [1, 3]])
        actual = table.lookup(ids)
        assert len(calls) == 1 and calls[0] is ids
        assert actual.shape == (2, 2, 128) and actual.dtype == np.float32
        np.testing.assert_allclose(actual, table.decode_rows(ids, backend="numpy"), atol=1e-5, rtol=0)
