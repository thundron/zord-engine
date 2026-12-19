"""Qwen4 branch state isolation and explicit compressed-cache fallback."""

import numpy as np
import pytest


def test_tree_forest_isolates_prefix_and_commits_one_chain(tmp_path, monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from zord_engine import qwen4_runtime as qwen
    from zord_engine.speculative import CandidateTree

    monkeypatch.setattr(qwen, "PAGE_SIZE", 4)  # exercise multiple prefix tiles with a tiny fixture
    with mx.stream(mx.cpu):
        rt = qwen.build_synthetic_qwen4(tmp_path, kv_hayate=None, use_tiered_moe=False, use_hayate_ple=False)
        try:
            state = rt.new_state()
            prefix = [9, 0, 5, 6, 8]
            rt.prefill(prefix, state)
            state.rope_delta = 3  # physical KV positions differ from rotary positions
            tree = CandidateTree.from_paths([[1, 0, 2], [1, 4], [3, 5]])
            cache = state.kv_caches[1]
            buffers = cache.k_buf, cache.v_buf
            last_hidden = state.last_hidden
            tails = state._prefix_aux()[:3]
            got, branch = rt.forward_tree(tree, state)
            rt.commit_tree(state, branch, None)
            assert (state.seq_len, state.token_history, state.rope_delta) == (len(prefix), prefix, 3)
            assert cache.k_buf is buffers[0] and cache.v_buf is buffers[1]
            assert state.last_hidden is last_hidden
            for before, after in zip(tails, state._prefix_aux()[:3], strict=True):
                assert before.keys() == after.keys()
                assert all(after[idx] is value for idx, value in before.items())

            rows = np.asarray(got)[0]
            refs = []
            for i in range(len(tree)):
                ref = state.clone()
                for node in tree.parent_chain(i):
                    want = rt.decode_token(tree.tokens[node], ref)
                np.testing.assert_allclose(rows[i], want, atol=5e-4, rtol=0)
                assert rows[i].argmax() == want.argmax()
                refs.append(ref)

            node = 2  # includes the EOS token, which resets branch-local PLE hashing
            rt.commit_tree(state, branch, node)
            ref = refs[node]
            assert state.seq_len == ref.seq_len and state.token_history == ref.token_history
            assert state.rope_delta == ref.rope_delta
            np.testing.assert_allclose(rt.decode_token(42, state), rt.decode_token(42, ref), atol=5e-4, rtol=0)
            with pytest.raises(ValueError, match="no longer matches"):
                rt.commit_tree(state, branch, node)
        finally:
            rt.close()


@pytest.mark.parametrize("cache_kwargs", [{"kv_hayate": (4.0, 2.0)}, {"kv_bits": 4}])
def test_tree_rejects_compressed_cache_before_processing(tmp_path, cache_kwargs):
    mx = pytest.importorskip("mlx.core")
    from zord_engine import qwen4_runtime as qwen
    from zord_engine.speculative import CandidateTree

    with mx.stream(mx.cpu):
        rt = qwen.build_synthetic_qwen4(tmp_path, use_tiered_moe=False, use_hayate_ple=False, **cache_kwargs)
        try:
            state = rt.new_state()
            with pytest.raises(NotImplementedError, match="uncompressed static KV"):
                rt.forward_tree(CandidateTree.from_paths([[1, 2], [1, 3]]), state)
            assert state.seq_len == 0 and state.token_history == [] and state.last_hidden is None
        finally:
            rt.close()
