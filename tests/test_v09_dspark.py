"""Tiny CPU-only DeepSeek DSpark integration tests; no checkpoint reads."""
from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4
from zord_engine.prefix_cache import PrefixStateCache
from zord_engine.speculative import (
    BaseDrafter,
    PromptLookupDrafter,
    SpeculativeDecoder,
    build_synthetic_deepseek_dspark,
)


class TestDeepSeekDSpark(unittest.TestCase):
    prompt = [10, 20, 30, 40, 10, 20, 30, 50, 10, 20]

    @classmethod
    def setUpClass(cls) -> None:
        previous = mx.default_device()
        mx.set_default_device(mx.cpu)
        cls.addClassCleanup(mx.set_default_device, previous)
        tmp = tempfile.TemporaryDirectory(prefix="zord_dspark_")
        cls.addClassCleanup(tmp.cleanup)
        cls.rt = build_synthetic_deepseek_v4(tmp.name, moe_backend="dense")
        cls.addClassCleanup(cls.rt.close)
        cls.rt.cfg.eos_token_id = -1

    def test_dspark_and_prompt_lookup_match_greedy_target(self) -> None:
        prompt = self.prompt
        rt = self.rt
        baseline = list(rt.generate(prompt, max_new_tokens=8))
        drafter = build_synthetic_deepseek_dspark(rt)
        spec = SpeculativeDecoder(rt, drafter, num_speculative_tokens=3)
        cache = PrefixStateCache()
        state, _, _ = rt.prefill_with_prefix_cache(prompt, prefix_cache=cache)
        self.assertEqual(state.dspark_features.shape, (1, 8, 2 * rt.cfg.hidden_size))
        kwargs = dict(last_token=baseline[0], k=99)
        first = drafter.draft_from_state(prompt + baseline[:1], state=state, **kwargs)
        self.assertEqual(len(first), drafter.block_size)
        self.assertEqual(first, drafter.draft_from_state(prompt + baseline[:1], state=state.clone(), **kwargs))
        self.assertEqual(state.token_history, prompt)
        self.assertEqual(list(spec.generate(prompt, max_new_tokens=8, prefix_cache=cache)), baseline)
        self.assertGreater(spec.stats.drafted, 0)
        self.assertEqual(spec.stats.tokens_emitted, 8)
        cached, _, matched = rt.prefill_with_prefix_cache(prompt, prefix_cache=cache)
        self.assertEqual(matched, len(prompt))
        self.assertEqual(cached.token_history, prompt)
        np.testing.assert_array_equal(np.asarray(cached.dspark_features), np.asarray(state.dspark_features))

        # Force argmax 0; a repeated zero suffix produces real accepted prompt drafts.
        with patch.object(rt.weights, "lm_head", mx.zeros_like(rt.weights.lm_head)):
            lookup = SpeculativeDecoder(rt, PromptLookupDrafter(min_ngram=1, max_ngram=1))
            echo_prompt = [*prompt, 0, 0, 0]
            self.assertEqual(list(lookup.generate(echo_prompt, max_new_tokens=4)),
                             list(rt.generate(echo_prompt, max_new_tokens=4)))
        self.assertGreater(lookup.stats.accepted, 0)

    def test_dspark_chains_markov_logits_and_stops_at_eos(self) -> None:
        rt = self.rt
        drafter = build_synthetic_deepseek_dspark(rt)
        state, _, _ = rt.prefill_with_prefix_cache(self.prompt)
        # With zero base logits, only the previous token's Markov embedding selects
        # the next ID: 10 -> 11 -> 12 -> 13. Both anchor and noise slots must be used.
        embed = np.zeros((rt.vocab_size, 3), dtype=np.float32)
        embed[10:13] = np.eye(3)
        head = np.zeros_like(embed)
        head[11:14] = np.eye(3)
        drafter.lm_head = mx.zeros_like(rt.weights.lm_head)
        drafter.weights.markov_embed = mx.array(embed)
        drafter.weights.markov_head = mx.array(head)
        with patch.object(rt.cfg, "eos_token_id", 13):
            result = drafter.draft_from_state(self.prompt + [10], last_token=10, state=state, k=5)
        self.assertEqual(result, [11, 12, 13])

    def test_checkpoint_rewinds_mla_engram_history_and_features(self) -> None:
        rt = self.rt
        for quant, decoded in [((4.0, 4.0), True), ((4.0, 4.0), False), ((None, None), True)]:
            with self.subTest(quant=quant, cache_decoded=decoded):
                state = rt.new_state(mla_quant=quant, cache_decoded=decoded)
                for cache in state.mla_caches.values():
                    cache.capacity_step = len(self.prompt)  # quantized verification forces buffer growth
                empty = state.snapshot()
                rt.prefill(self.prompt, state)
                state.rollback(empty)
                self.assertEqual(state.token_history, [])
                self.assertIsNone(state.dspark_features)
                self.assertIsNone(state.last_hidden)
                self.assertFalse(state.engram_conv_states)
                rt.prefill(self.prompt, state)
                expected = state.clone()
                snap = state.snapshot()
                rt.step(np.array([93, 5, 85]), state)
                state.rollback(snap)
                self.assertEqual(state.seq_len, len(self.prompt))
                self.assertEqual(state.token_history, self.prompt)
                self.assertIs(state.last_hidden, expected.last_hidden)
                self.assertIs(state.dspark_features, expected.dspark_features)
                self.assertTrue(state.engram_conv_states)
                for layer, conv in state.engram_conv_states.items():
                    self.assertIs(conv, expected.engram_conv_states[layer])
                for key, kv in state.mla_caches.items():
                    self.assertEqual(kv.seq_len, state.seq_len)
                    for actual, ref in zip(kv.get_kv(mx.float32), expected.mla_caches[key].get_kv(mx.float32)):
                        np.testing.assert_array_equal(np.asarray(actual), np.asarray(ref))
                np.testing.assert_array_equal(rt.decode_token(42, state), rt.decode_token(42, expected))

    def test_verify_partial_full_zero_and_eos(self) -> None:
        rt = self.rt
        p_len = len(self.prompt)
        truth = list(rt.generate(self.prompt, max_new_tokens=9))

        class ScriptedDrafter(BaseDrafter):
            def draft(self, history_ids, *, last_token, last_hidden, k):
                i = len(history_ids) - p_len
                self.assert_aligned(i, history_ids, last_token, last_hidden)
                if i == 1:
                    return [truth[i], (truth[i + 1] + 1) % rt.vocab_size]
                if i == 3:
                    return truth[i:i + 2]
                if i == 6:
                    return [(truth[i] + 1) % rt.vocab_size]
                return []

            @staticmethod
            def assert_aligned(i, history, token, hidden):
                assert list(history[p_len:]) == truth[:i] and token == truth[i - 1]
                assert hidden.shape == (1, 1, rt.cfg.hc_count * rt.cfg.hidden_size)

        spec = SpeculativeDecoder(rt, ScriptedDrafter(), num_speculative_tokens=2)
        self.assertEqual(list(spec.generate(self.prompt, max_new_tokens=9)), truth)
        self.assertEqual((spec.stats.drafted, spec.stats.accepted, spec.stats.tokens_emitted), (5, 3, 9))
        self.assertGreaterEqual(rt.get_metrics()["speculative"]["speculative_accepted"], 3)

        class EosDrafter(BaseDrafter):
            def draft(self, history_ids, *, last_token, last_hidden, k):
                return [truth[1], rt.vocab_size]  # invalid token after EOS must not reach verification

        with patch.object(rt.cfg, "eos_token_id", truth[1]):
            spec = SpeculativeDecoder(rt, EosDrafter())
            self.assertEqual(list(spec.generate(self.prompt, max_new_tokens=8)), truth[:2])
            self.assertEqual((spec.stats.drafted, spec.stats.accepted, spec.stats.tokens_emitted), (1, 1, 2))

    def test_sampled_requests_preserve_target_seed_and_top_p(self) -> None:
        class NoDraft(BaseDrafter):
            def draft(self, *args, **kwargs):
                raise AssertionError("ID-only drafts cannot be used for rejection sampling")

        kwargs = dict(max_new_tokens=4, temperature=0.8, top_p=0.4, seed=76)
        spec = SpeculativeDecoder(self.rt, NoDraft())
        self.assertEqual(list(spec.generate(self.prompt, **kwargs)), list(self.rt.generate(self.prompt, **kwargs)))
        self.assertEqual(spec.stats.drafted, 0)


if __name__ == "__main__":
    unittest.main()
