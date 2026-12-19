"""CPU-only tree proposal, verification and CLI contract tests."""

from contextlib import closing
from dataclasses import dataclass

import numpy as np
import pytest

from zord_engine import CandidateTree, SpeculativeDecoder, TreeSpeculativeDecoder
from zord_engine.bench import build_bench_parser
from zord_engine.chat import build_arg_parser as build_chat_parser
from zord_engine.server import _context_options, _make_speculative_decoder, _validate_cli_backend, build_arg_parser
from zord_engine.speculative import BaseDrafter, PromptLookupDrafter, SAMDrafter, TreeDrafter


def test_tree_mask_depth_and_prefix_sharing():
    tree = CandidateTree.from_paths([[1, 2, 3], [1, 2, 4], [5, 6], [1, 2, 3]])
    assert tree.tokens == (1, 2, 3, 4, 5, 6)
    assert tree.parents == (-1, 0, 1, 1, -1, 4)
    assert tree.position_offsets == (0, 1, 2, 2, 0, 1)
    assert tree.parent_chain(3) == (0, 1, 3)
    assert tree.parent_chain(5) == (4, 5)
    mask = tree.attention_mask(2)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [
        [1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 1, 0, 0],
        [1, 1, 0, 0, 0, 0, 1, 0],
        [1, 1, 0, 0, 0, 0, 1, 1],
    ])
    assert tree.attention_mask(0).shape == (6, 6)
    assert CandidateTree([], []).attention_mask(3).shape == (0, 3)


@pytest.mark.parametrize("tokens,parents", [([1], []), ([1], [0]), ([1], [-2]), ([-1], [-1])])
def test_tree_rejects_malformed_topology(tokens, parents):
    with pytest.raises(ValueError):
        CandidateTree(tokens, parents)


def test_longest_matching_path_checks_later_matching_siblings_too():
    # Custom trees need not deduplicate sibling tokens. Both token-2 nodes
    # match the root's prediction, but only the second can be extended.
    tree = CandidateTree([1, 2, 2, 3, 4], [-1, 0, 0, 1, 2])
    assert tree.longest_matching_path(1, [2, 0, 4, 0, 5]) == (0, 2, 4)
    assert tree.longest_matching_path(9, [2, 0, 4, 0, 5]) == ()


@dataclass
class _LiveState:
    ids: tuple[int, ...]
    closed: bool = False

    @property
    def position(self):
        return len(self.ids)

    def close(self):
        self.closed = True


class _Target:
    eos_token_id = 9
    greedy = (1, 7, 3, 4, 5, 9)

    def __init__(self):
        self.verified = []
        self.committed = []
        self.advanced = []
        self.sample_options = None
        self.recorded = []

    def _logits(self, ids):
        emitted = ids[len(self.prompt):]
        scores = np.full(12, -1.0, dtype=np.float32)
        matches = len(emitted) < len(self.greedy) and self.greedy[:len(emitted)] == emitted
        scores[self.greedy[len(emitted)] if matches else 0] = 1.0
        return scores

    def prefill_with_prefix_cache(self, prompt, **kwargs):
        self.prefill_options = kwargs
        self.prompt = tuple(prompt)
        self.state = _LiveState(self.prompt)
        return self.state, self._logits(self.prompt), 0

    def decode_token(self, token, state):
        self.advanced.append(token)
        state.ids += (token,)
        return self._logits(state.ids)

    def forward_tree(self, tree, state):
        self.verified.append(tree)
        rows = [state.ids + tuple(tree.tokens[i] for i in tree.parent_chain(node)) for node in range(len(tree))]
        return np.stack([self._logits(ids) for ids in rows])[None, ...], (state.ids, rows)

    def commit_tree(self, state, branch_state, node):
        before, rows = branch_state
        assert state.ids == before  # A target forward is tentative until commit.
        state.ids = rows[node]
        self.committed.append(state.ids)

    def _record_decode(self, count, elapsed):
        assert elapsed >= 0
        self.recorded.append(count)

    def generate(self, prompt, **kwargs):
        self.sample_options = kwargs
        yield from [8, 6]


class _Drafter(BaseDrafter):
    def __init__(self, path):
        self.path = path
        self.calls = 0

    def draft(self, history, *, last_token, last_hidden, k):
        self.calls += 1
        return self.path[:k] if last_token == 1 else []


def test_later_sibling_recovers_in_one_target_call_and_commits_only_that_path():
    rt = _Target()
    decoder = TreeSpeculativeDecoder(rt, TreeDrafter(_Drafter([7, 8]), _Drafter([7, 3, 4])), adaptive_k=False)
    prefix_cache = object()
    assert list(decoder.generate([0], max_new_tokens=5, prefix_cache=prefix_cache,
                                 cache_split_prefix_len=1)) == [1, 7, 3, 4, 5]
    assert rt.prefill_options == {"prefix_cache": prefix_cache, "cache_split_prefix_len": 1}
    assert [tree.tokens for tree in rt.verified] == [(1, 7, 8, 3, 4)]
    assert rt.committed == [(0, 1, 7, 3, 4)]
    assert rt.advanced == []
    assert rt.recorded == [4]
    assert rt.state.closed
    stats = decoder.stats.to_dict()
    assert stats["target_forward_calls"] == stats["tree_forward_calls"] == 1
    assert stats["target_tokens_processed"] == stats["tree_nodes_verified"] == 5
    assert stats["target_tokens_committed"] == stats["tree_nodes_committed"] == 4
    assert stats["speculative_accepted"] == 3
    assert stats["speculative_drafted"] == 4
    assert stats["tree_fallbacks"] == 0


def test_rejected_drafts_still_commit_anchor_then_empty_drafts_fall_back():
    rt = _Target()
    decoder = TreeSpeculativeDecoder(rt, _Drafter([8, 6]), adaptive_k=False)
    assert list(decoder.generate([0], max_new_tokens=4)) == [1, 7, 3, 4]
    assert rt.committed == [(0, 1)]
    assert rt.advanced == [7, 3]
    assert decoder.stats.accepted == 0
    assert decoder.stats.target_forward_calls == 3
    assert decoder.stats.tree_forward_calls == 1
    assert decoder.stats.tree_fallback_reasons == {"no_draft": 2}


@pytest.mark.parametrize("mode", ["missing", "refused", "strict", "state_unsupported"])
def test_unavailable_tree_falls_back_to_canonical_steps(mode):
    rt = _Target()
    calls = []
    if mode == "missing":
        rt.commit_tree = None
    elif mode == "state_unsupported":
        rt.supports_tree = lambda state: False
    elif mode == "refused":
        def unavailable(tree, state):
            calls.append(state.ids)
            raise NotImplementedError

        rt.forward_tree = unavailable
    drafter = _Drafter([7, 3, 4])
    decoder = TreeSpeculativeDecoder(rt, drafter, batched_verify=mode != "strict")
    assert list(decoder.generate([0], max_new_tokens=4)) == [1, 7, 3, 4]
    assert rt.advanced == [1, 7, 3]
    assert rt.committed == rt.verified == []
    assert calls == ([(0,)] if mode == "refused" else [])
    assert drafter.calls == (1 if mode == "refused" else 0)
    assert decoder.stats.tree_fallback_reasons == {"strict_single_token" if mode == "strict" else "unsupported": 3}


def test_sampled_requests_keep_target_options_and_never_verify():
    rt = _Target()
    drafter = _Drafter([7, 3, 4])
    decoder = TreeSpeculativeDecoder(rt, drafter)
    kwargs = dict(max_new_tokens=4, temperature=0.8, top_p=0.7, seed=13,
                  prefix_cache=object(), cache_split_prefix_len=1)
    assert list(decoder.generate([0], **kwargs)) == [8, 6]
    assert rt.sample_options == kwargs
    assert drafter.calls == decoder.stats.tree_forward_calls == decoder.stats.target_forward_calls == 0


def test_context_budget_uses_depth_not_tree_width():
    rt = _Target()
    rt.max_seq_len = 3  # Prefill length 1; only anchor plus one child fits.
    draft = TreeDrafter(_Drafter([7, 3]), _Drafter([8, 6]))
    decoder = TreeSpeculativeDecoder(rt, draft)
    assert list(decoder.generate([0], max_new_tokens=3)) == [1, 7, 3]
    assert rt.verified[0].tokens == (1, 7, 8)
    assert rt.committed == [(0, 1, 7)]


def test_eos_is_committed_but_its_descendants_are_never_verified():
    rt = _Target()
    rt.greedy = (1, 9)
    decoder = TreeSpeculativeDecoder(rt, _Drafter([9, 3, 4]))
    assert list(decoder.generate([0], max_new_tokens=8)) == [1, 9]
    assert rt.verified[0].tokens == (1, 9)
    assert rt.committed == [(0, 1, 9)]


def test_malformed_tree_logits_do_not_commit_or_silently_fall_back():
    rt = _Target()
    rt.forward_tree = lambda tree, state: (np.zeros((1, 12)), None)
    decoder = TreeSpeculativeDecoder(rt, _Drafter([7, 3]))
    with pytest.raises(ValueError, match="one logits row"):
        list(decoder.generate([0], max_new_tokens=4))
    assert rt.committed == rt.advanced == []
    assert rt.state.ids == (0,)
    assert rt.state.closed


def test_sam_and_prompt_lookup_propose_distinct_history_branches(tmp_path):
    sam = SAMDrafter(max_tokens=32, library_path=tmp_path / "missing-library")
    try:
        draft = TreeDrafter(sam, PromptLookupDrafter())
        tree = draft.draft_tree_from_state([6, 1, 7, 11, 6, 1, 8, 11, 6, 1], last_token=1,
                                           state=None, k=2)
        assert tree.tokens[0] == 1
        assert {tok for tok, parent in zip(tree.tokens, tree.parents) if parent == 0} == {7, 8}
    finally:
        sam.close()


def test_prompt_lookup_allows_siblings_below_a_shared_continuation():
    lookup = PromptLookupDrafter()
    tree = lookup.draft_tree_from_state([6, 1, 7, 3, 11, 6, 1, 7, 4, 11, 6, 1], last_token=1,
                                        state=None, k=2)
    assert tree.tokens == (1, 7, 4, 3)
    assert tree.parents == (-1, 0, 1, 1)


def test_legacy_linear_mode_never_uses_available_tree_seam():
    rt = _Target()
    decoder = SpeculativeDecoder(rt, _Drafter([7, 3, 4]), batched_verify=False)
    assert list(decoder.generate([0], max_new_tokens=5)) == [1, 7, 3, 4, 5]
    assert rt.advanced == [1, 7, 3, 4]
    assert rt.verified == rt.committed == []
    assert decoder.stats.accepted == 3
    assert decoder.stats.tree_forward_calls == decoder.stats.tree_fallbacks == 0


@pytest.mark.parametrize("family", ["qwen4", "deepseek"])
def test_neural_draft_tree_adds_an_alternate_without_changing_primary(tmp_path, family):
    mx = pytest.importorskip("mlx.core")
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        pytest.importorskip("mlx_lm")
        if family == "qwen4":
            from zord_engine.qwen4_runtime import build_synthetic_qwen4
            from zord_engine.speculative import build_synthetic_qwen4_mtp

            runtime = build_synthetic_qwen4(tmp_path, use_tiered_moe=False, use_hayate_ple=False,
                                            kv_hayate=None, compile_decode=False)
            build_draft = build_synthetic_qwen4_mtp
        else:
            from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4
            from zord_engine.speculative import build_synthetic_deepseek_dspark

            runtime = build_synthetic_deepseek_v4(tmp_path, moe_backend="dense", mla_quant=(None, None),
                                                  compile_decode=False)
            build_draft = build_synthetic_deepseek_dspark

        with closing(runtime):
            drafter = build_draft(runtime)
            prompt = [4, 17, 5, 23]
            state, logits = runtime._prefill_generation(prompt)
            anchor = int(mx.argmax(logits).item())
            history = [*prompt, anchor]
            kwargs = {"last_token": anchor, "state": state, "k": 2}
            primary, alternate = drafter.draft_paths_from_state(history, **kwargs)
            assert primary == drafter.draft_from_state(history, **kwargs)
            assert len(alternate) == 1 and alternate[0] != primary[0]
            assert len(drafter.draft_tree_from_state(history, **kwargs)) == len(primary) + 2
    finally:
        mx.set_default_device(previous_device)


def test_tree_cli_factory_uses_sam_and_lookup_without_neural_weights():
    decoder = _make_speculative_decoder(_Target(), "tree")
    assert isinstance(decoder, TreeSpeculativeDecoder)
    sam, lookup = decoder.drafter.sources
    try:
        assert isinstance(sam, SAMDrafter)
        assert isinstance(lookup, PromptLookupDrafter)
    finally:
        sam.close()


@pytest.mark.parametrize("build_parser", [build_arg_parser, build_bench_parser, build_chat_parser])
@pytest.mark.parametrize("flags", [["--speculative", "tree"], ["--speculative-tree"]])
def test_cli_accepts_tree_alias_for_vulkan_native(build_parser, flags):
    parser = build_parser()
    common = ["--synthetic", "--backend", "vulkan-native"]
    assert parser.parse_args(common).speculative == "none"
    args = parser.parse_args([*common, *flags])
    _validate_cli_backend(parser, args)
    assert args.speculative == "tree"


def test_tree_cli_defaults_to_uncompressed_mlx_kv_but_honors_explicit_choice():
    parser = build_arg_parser()
    args = parser.parse_args(["--synthetic", "--speculative-tree"])
    assert _context_options(parser, args) == ({"kv_bits": 16, "kv_hayate": None}, {"kv_bits": 16})
    args = parser.parse_args(["--synthetic", "--speculative-tree", "--kv-bits", "4"])
    assert _context_options(parser, args) == ({"kv_bits": 4, "kv_hayate": None}, {"kv_bits": 4})
    args = parser.parse_args(["--synthetic", "--speculative-tree", "--speculative-strict-single-token"])
    assert _context_options(parser, args) == ({"kv_hayate": None}, {"mla_quant": (None, None)})
