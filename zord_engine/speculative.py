"""Cascade and tree drafting with batched or canonical single-token greedy verification.

  1. `SAMDrafter` / `PromptLookupDrafter` (no draft weights):
       Incremental longest repeated suffix via Zig, or legacy n-gram lookup.
  2. `Qwen4MTPDrafter`:
       Implements Qwen4-35B-A3B's official 31-tensor `mtp.*` multi-token prediction draft head
       (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`, `fc_embedding`, `fc_hidden`,
       `mtp.layers.0` QSA+MoE, `mtp.hyper_connection_mixer`, shared `embed_tokens` + `lm_head`).
       Includes `from_safetensors(...)` for real `models/Qwen4-35B-A3B` weights and
       `build_synthetic_qwen4_mtp(...)` for fast unit tests.
  3. `DeepSeekDSparkDrafter`:
       DeepSeek-V4.1 anchor/noise block with sliding-window target feature injection,
       draft MLA + mHC + MoE stages and a chained Markov prediction head.
  4. `SpeculativeDecoder` / `TreeSpeculativeDecoder`:
       Greedy verification of a linear or branching draft. Sampled requests use
       ordinary target decoding because the drafter interface returns IDs, not probabilities.
"""
from __future__ import annotations

import abc
import json
import time
from dataclasses import dataclass, field, fields
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import numpy as np

if TYPE_CHECKING:
    import mlx.core as mx

    from .deepseek_runtime import DeepSeekV4Config, DeepSeekV4Runtime
    from .hayate import HayateKVCache
    from .qwen4_runtime import HyperConnectionWeights, QSAWeights, Qwen4Config, Qwen4Runtime


@dataclass(frozen=True, init=False)
class CandidateTree:
    """Immutable, topologically ordered candidate forest.

    ``parents[i] == -1`` marks a root. Otherwise ``parents[i] < i``. Node
    positions are relative to the live prefix; all roots occupy offset zero.
    Target logits row i predicts the token *after* node i on its branch.
    """

    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    position_offsets: tuple[int, ...]

    def __init__(self, tokens: Sequence[int], parents: Sequence[int]):
        ids, links = tuple(map(index, tokens)), tuple(map(index, parents))
        if len(ids) != len(links):
            raise ValueError("candidate tokens and parents must have the same length")
        offsets: list[int] = []
        for node, (token, parent) in enumerate(zip(ids, links)):
            if token < 0 or parent < -1 or parent >= node:
                raise ValueError(f"invalid token or parent at candidate node {node}")
            offsets.append(0 if parent == -1 else offsets[parent] + 1)
        object.__setattr__(self, "tokens", ids)
        object.__setattr__(self, "parents", links)
        object.__setattr__(self, "position_offsets", tuple(offsets))

    def __len__(self) -> int:
        return len(self.tokens)

    @classmethod
    def from_paths(cls, paths: Sequence[Sequence[int]]) -> CandidateTree:
        """Build a trie from complete paths, merging identical prefixes."""
        tokens, parents = [], []
        edges: dict[tuple[int, int], int] = {}
        for path in paths:
            parent = -1
            for token in path:
                key = (parent, index(token))
                if key not in edges:
                    edges[key] = len(tokens)
                    tokens.append(key[1])
                    parents.append(parent)
                parent = edges[key]
        return cls(tokens, parents)

    def parent_chain(self, node: int) -> tuple[int, ...]:
        """Root-to-node indices, inclusive of ``node`` (not token IDs)."""
        node = index(node)
        if not 0 <= node < len(self):
            raise IndexError("candidate node out of range")
        chain = []
        while node != -1:
            chain.append(node)
            node = self.parents[node]
        return tuple(reversed(chain))

    def attention_mask(self, seq_len: int) -> np.ndarray:
        """Exact boolean ``[N, seq_len + N]`` mask (True means visible)."""
        seq_len = index(seq_len)
        if seq_len < 0:
            raise ValueError("candidate prefix length must be non-negative")
        visible = np.zeros((len(self), seq_len + len(self)), dtype=np.bool_)
        visible[:, :seq_len] = True
        for node, parent in enumerate(self.parents):
            if parent != -1:
                visible[node, seq_len:] = visible[parent, seq_len:]
            visible[node, seq_len + node] = True
        return visible

    def _bounded(self, max_depth: int, eos: int) -> CandidateTree:
        # Also defend the context/output budget against custom tree drafters.
        indices = {}
        tokens, parents = [], []
        for i, (token, parent, depth) in enumerate(zip(self.tokens, self.parents, self.position_offsets)):
            if depth <= max_depth and (parent == -1 or (parent in indices and self.tokens[parent] != eos)):
                indices[i] = len(tokens)
                tokens.append(token)
                parents.append(-1 if parent == -1 else indices[parent])
        return self if len(tokens) == len(self) else CandidateTree(tokens, parents)

    def longest_matching_path(self, anchor: int, predictions: Sequence[int], *,
                              eos: int | None = None) -> tuple[int, ...]:
        """Find the deepest path matching greedy predictions; ties use node order."""
        if len(predictions) != len(self):
            raise ValueError("one greedy prediction is required per tree node")
        matching = [False] * len(self)
        best = -1
        for i, (token, parent) in enumerate(zip(self.tokens, self.parents)):
            matching[i] = (token == anchor if parent == -1 else
                           matching[parent] and self.tokens[parent] != eos and token == predictions[parent])
            if matching[i] and (best == -1 or self.position_offsets[i] > self.position_offsets[best]):
                best = i
        return self.parent_chain(best) if best != -1 else ()


class BaseDrafter(abc.ABC):
    """Abstract draft model interface for `SpeculativeDecoder`."""

    @abc.abstractmethod
    def draft(
        self,
        history_ids: Sequence[int],
        *,
        last_token: int,
        last_hidden: np.ndarray | mx.array | None,
        k: int,
    ) -> list[int]:
        """Return up to `k` candidate token IDs following `last_token`."""
        ...

    def draft_from_state(self, history_ids: Sequence[int], *, last_token: int, state, k: int) -> list[int]:
        """Draft following the anchor, which has not yet been consumed by the target."""
        return self.draft(history_ids, last_token=last_token, last_hidden=getattr(state, "last_hidden", None), k=k)

    def draft_paths_from_state(self, history_ids, *, last_token, state, k) -> list[list[int]]:
        """Propose continuation paths excluding the live anchor."""
        if k <= 0:
            return []
        return [self.draft_from_state(history_ids, last_token=last_token, state=state, k=k)[:k]]

    def draft_tree_from_state(self, history_ids, *, last_token, state, k) -> CandidateTree:
        """Build a tree rooted at the unconsumed anchor, with at most k tokens per continuation."""
        paths = self.draft_paths_from_state(history_ids, last_token=last_token, state=state, k=k) if k > 0 else []
        return CandidateTree.from_paths([[last_token, *p[:k]] for p in paths] or [[last_token]])

    def reset(self) -> None:
        pass

    def finish(self) -> None:
        """Release request-local references after generation ends."""


class PromptLookupDrafter(BaseDrafter):
    """Zero-parameter Prompt-Lookup N-gram Drafter (Saxena 2023).

    Matches a suffix n-gram earlier in `history_ids` and proposes up to `k`
    subsequent tokens. Prefers a full continuation to a short overlap, then
    longer n-grams and more recent matches.
    """

    def __init__(self, *, min_ngram: int = 2, max_ngram: int = 6):
        self.min_ngram = max(1, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))

    def draft(
        self,
        history_ids: Sequence[int],
        *,
        last_token: int,
        last_hidden: np.ndarray | mx.array | None = None,
        k: int = 4,
    ) -> list[int]:
        n = len(history_ids)
        if k <= 0 or n < self.min_ngram + 1:
            return []

        max_n = min(self.max_ngram, n - 1)
        best = []
        for ng in range(max_n, self.min_ngram - 1, -1):
            needle = tuple(history_ids[n - ng : n])
            # A match one position back suggests only one token. Prefer the
            # full requested continuation, then length, n-gram and recency.
            for pos in range(n - ng - len(best) - 1, -1, -1):
                if tuple(history_ids[pos : pos + ng]) == needle:
                    start = pos + ng
                    best = [int(t) for t in history_ids[start:min(start + k, n)]]
                    if len(best) == k:
                        return best
        return best

    def draft_paths_from_state(self, history_ids, *, last_token, state, k):
        # Supplement the full-history SAM with two local continuations. Bound
        # the scan so a long prompt with no matches does not dominate decode.
        paths = []
        n = len(history_ids)
        if k <= 0:
            return paths
        search_start = max(0, n - 4096)
        for ng in range(min(self.max_ngram, n - 1), self.min_ngram - 1, -1):
            needle = tuple(history_ids[n - ng:n])
            for pos in range(n - ng - 1, search_start - 1, -1):
                if history_ids[pos + ng - 1] != needle[-1] or tuple(history_ids[pos:pos + ng]) != needle:
                    continue
                start = pos + ng
                path = list(history_ids[start:start + k])
                for i, existing in enumerate(paths):
                    overlap = min(len(path), len(existing))
                    if path[:overlap] == existing[:overlap]:
                        if len(path) > len(existing):
                            paths[i] = path
                        break
                else:
                    paths.append(path)
                    if len(paths) == 2:
                        return paths
        return paths


class SAMDrafter(BaseDrafter):
    """Draft from the latest earlier occurrence of the longest repeated suffix.

    The decoder passes the same append-only history list at each step. A new
    sequence object (or a shorter one) is treated as a replacement history.
    Standalone callers can instead use ``extend`` and then ``draft(k=...)``.
    """

    def __init__(self, *, min_match_len: int = 2, max_tokens: int = 1_048_576, library_path=None):
        from .zig_io_backend import ZigSuffixAutomaton

        self.min_match_len = max(1, int(min_match_len))
        self.automaton = ZigSuffixAutomaton(max_tokens, library_path=library_path)
        self._history = None

    def reset(self) -> None:
        self.automaton.reset()
        self._history = None

    def finish(self) -> None:
        self._history = None

    def close(self) -> None:
        self.automaton.close()
        self.finish()

    def extend(self, tokens: Sequence[int]) -> None:
        self._history = None
        self.automaton.extend(tokens)

    def draft(self, history_ids=None, *, last_token=None, last_hidden=None, k=4) -> list[int]:
        if k <= 0:
            return []
        if history_ids is not None:
            size = len(history_ids)
            if size > self.automaton.max_tokens:
                return []  # Fall back to the target, not a truncated history.
            if history_ids is not self._history or size < len(self.automaton):
                self.reset()
            self.automaton.extend(history_ids[len(self.automaton):])
            self._history = history_ids
        return self.automaton.draft(self.min_match_len, k)


class CascadeDrafter(BaseDrafter):
    """Use a cheap primary proposal when long enough, otherwise ask the fallback."""

    def __init__(self, primary: BaseDrafter | None = None, fallback: BaseDrafter | None = None,
                 *, min_primary_tokens: int = 1):
        if min_primary_tokens < 1:
            raise ValueError("min_primary_tokens must be positive")
        self.primary = SAMDrafter() if primary is None else primary
        self.fallback = fallback
        self.min_primary_tokens = int(min_primary_tokens)
        self.primary_hits = 0
        self.fallback_calls = 0

    def reset(self) -> None:
        self.primary_hits = self.fallback_calls = 0
        self.primary.reset()
        if self.fallback is not None:
            self.fallback.reset()

    def finish(self) -> None:
        self.primary.finish()
        if self.fallback is not None:
            self.fallback.finish()

    def _select(self, method, history_ids, k, **kwargs):
        if k <= 0:
            return []
        proposed = getattr(self.primary, method)(history_ids, k=k, **kwargs)[:k]
        if len(proposed) >= min(k, self.min_primary_tokens):
            self.primary_hits += 1
            return proposed
        if self.fallback is None:
            return proposed
        self.fallback_calls += 1
        return getattr(self.fallback, method)(history_ids, k=k, **kwargs)[:k] or proposed

    def draft(self, history_ids, *, last_token, last_hidden, k):
        return self._select("draft", history_ids, k, last_token=last_token, last_hidden=last_hidden)

    def draft_from_state(self, history_ids, *, last_token, state, k):
        return self._select("draft_from_state", history_ids, k, last_token=last_token, state=state)


class TreeDrafter(BaseDrafter):
    """Union the available predictors' continuations, sharing common prefixes."""

    def __init__(self, *sources: BaseDrafter):
        if not sources:
            raise ValueError("a tree drafter needs at least one source")
        self.sources = sources

    def reset(self) -> None:
        for source in self.sources:
            source.reset()

    def finish(self) -> None:
        for source in self.sources:
            source.finish()

    def draft(self, history_ids, *, last_token, last_hidden, k):
        for source in self.sources:
            if path := source.draft(history_ids, last_token=last_token, last_hidden=last_hidden, k=k):
                return path[:k]
        return []

    def draft_from_state(self, history_ids, *, last_token, state, k):
        for source in self.sources:
            if path := source.draft_from_state(history_ids, last_token=last_token, state=state, k=k):
                return path[:k]
        return []

    def draft_paths_from_state(self, history_ids, *, last_token, state, k):
        if k <= 0:
            return []
        return [path for source in self.sources for path in source.draft_paths_from_state(
            history_ids, last_token=last_token, state=state, k=k,
        )]


def _alternate_draft_token(scores, best):
    """Top non-greedy proposal without another draft-model forward."""
    import mlx.core as mx

    ids = mx.arange(scores.shape[-1])
    return mx.argmax(mx.where(ids == best, -float("inf"), scores))


@dataclass
class Qwen4MTPWeights:
    """Exact 31-tensor `mtp.*` draft-layer weight container for `Qwen/Qwen4-35B-A3B`."""

    pre_fc_norm_embedding: mx.array   # [H]
    pre_fc_norm_hidden: mx.array      # [hc_count * H]
    fc_embedding: Any                 # [H, H] dense or QuantizedLinear
    fc_hidden: Any                    # [H, H] dense or QuantizedLinear
    attn_hc: HyperConnectionWeights
    qsa: QSAWeights
    mlp_hc: HyperConnectionWeights
    g_w: mx.array                     # [num_experts, H]
    sh_g: Any
    sh_u: Any
    sh_d: Any
    sh_gate: mx.array
    exp_gu: mx.array                  # [num_experts, 2*I, H]
    exp_dn: mx.array                  # [num_experts, H, I]
    final_hc: HyperConnectionWeights


class Qwen4MTPDrafter(BaseDrafter):
    """Native Qwen4-35B-A3B Multi-Token Prediction (MTP) 1-Layer Draft Head."""

    def __init__(
        self,
        cfg: Qwen4Config,
        mtp: Qwen4MTPWeights,
        *,
        embed_tokens: Any,
        lm_head: Any,
        dtype: mx.Dtype | None = None,
    ):
        import mlx.core as mx

        self.cfg = cfg
        self._cfg_dict = cfg.to_dict()
        self.mtp = mtp
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.dtype = mx.bfloat16 if dtype is None else dtype
        self._exp_gu_t = mtp.exp_gu.swapaxes(-1, -2)
        self._exp_dn_t = mtp.exp_dn.swapaxes(-1, -2)
        mx.eval(self._exp_gu_t, self._exp_dn_t)

    @classmethod
    def from_safetensors(
        cls,
        model_dir: str | Path,
        cfg: Qwen4Config,
        *,
        embed_tokens: Any,
        lm_head: Any,
        quantize_dense_bits: int | None = None,
    ) -> "Qwen4MTPDrafter":
        """Load the official 31 `mtp.*` tensors from `models/Qwen4-35B-A3B`."""
        import mlx.core as mx

        from .hadamard_gptq_moe import QuantizedLinear
        from .qwen4_loader import SafetensorsReader
        from .qwen4_runtime import HyperConnectionWeights, QSAWeights

        reader = SafetensorsReader(model_dir)

        def _qd(key: str):
            w = reader.read_mx(key)
            if quantize_dense_bits is not None and w.ndim == 2 and int(w.shape[-1]) % 64 == 0:
                return QuantizedLinear.from_dense(w, bits=quantize_dense_bits, group_size=64)
            return w

        p0 = "mtp.layers.0"
        mtp = Qwen4MTPWeights(
            pre_fc_norm_embedding=reader.read_mx("mtp.pre_fc_norm_embedding.weight"),
            pre_fc_norm_hidden=reader.read_mx("mtp.pre_fc_norm_hidden.weight"),
            fc_embedding=_qd("mtp.fc_embedding.weight"),
            fc_hidden=_qd("mtp.fc_hidden.weight"),
            attn_hc=HyperConnectionWeights(
                hc_norm=reader.read_mx(f"{p0}.attn_hyper_connection.hc_norm.weight"),
                w_down=reader.read_mx(f"{p0}.attn_hyper_connection.input_mix_weight_down.weight"),
                w_up=reader.read_mx(f"{p0}.attn_hyper_connection.input_mix_weight_up.weight"),
                w_inject=reader.read_mx(f"{p0}.attn_hyper_connection.block_inject_weight.weight"),
            ),
            qsa=QSAWeights(
                w_q=_qd(f"{p0}.self_attn.q_proj.weight"),
                w_k=_qd(f"{p0}.self_attn.k_proj.weight"),
                w_v=_qd(f"{p0}.self_attn.v_proj.weight"),
                w_o=_qd(f"{p0}.self_attn.o_proj.weight"),
                q_norm=reader.read_mx(f"{p0}.self_attn.q_norm.weight"),
                k_norm=reader.read_mx(f"{p0}.self_attn.k_norm.weight"),
            ),
            mlp_hc=HyperConnectionWeights(
                hc_norm=reader.read_mx(f"{p0}.mlp_hyper_connection.hc_norm.weight"),
                w_down=reader.read_mx(f"{p0}.mlp_hyper_connection.input_mix_weight_down.weight"),
                w_up=reader.read_mx(f"{p0}.mlp_hyper_connection.input_mix_weight_up.weight"),
                w_inject=reader.read_mx(f"{p0}.mlp_hyper_connection.block_inject_weight.weight"),
            ),
            g_w=reader.read_mx(f"{p0}.mlp.gate.weight"),
            sh_g=_qd(f"{p0}.mlp.shared_expert.gate_proj.weight"),
            sh_u=_qd(f"{p0}.mlp.shared_expert.up_proj.weight"),
            sh_d=_qd(f"{p0}.mlp.shared_expert.down_proj.weight"),
            sh_gate=reader.read_mx(f"{p0}.mlp.shared_expert_gate.weight"),
            exp_gu=reader.read_mx(f"{p0}.mlp.experts.gate_up_proj"),
            exp_dn=reader.read_mx(f"{p0}.mlp.experts.down_proj"),
            final_hc=HyperConnectionWeights(
                hc_norm=reader.read_mx("mtp.hyper_connection_mixer.hc_norm.weight"),
                w_down=reader.read_mx("mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
                w_up=reader.read_mx("mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
                w_inject=None,
            ),
        )
        return cls(cfg, mtp, embed_tokens=embed_tokens, lm_head=lm_head, dtype=mx.bfloat16)

    def _step_once(
        self,
        tok_id: int,
        prev_h: mx.array,
        kv_cache: HayateKVCache,
        pos_offset: int,
        *,
        alternate: list[int] | None = None,
    ) -> tuple[int, mx.array]:
        """Run one MTP draft step -> `(draft_token_id, next_hyper_h)`."""
        import mlx.core as mx
        import mlx.nn as nn

        from .metal_kernels import fused_swiglu_metal
        from .qwen4_runtime import _embed, _proj, qwen4_gated_residual, qwen4_rmsnorm, qwen4_rope_apply

        cfg = self.cfg
        mtp = self.mtp
        eps = cfg.rms_norm_eps
        hc = cfg.hc_count
        H = cfg.hidden_size

        # 1. Fuse normed next-token embedding + normed 4-stream hidden state
        e_raw = _embed(mx.array([int(tok_id)], dtype=mx.int32), self.embed_tokens)[None, :, :]  # [1, 1, H]
        e_norm = qwen4_rmsnorm(e_raw, mtp.pre_fc_norm_embedding, eps=eps)
        h_norm = qwen4_rmsnorm(prev_h, mtp.pre_fc_norm_hidden, eps=eps, group_size=H).reshape(1, 1, hc, H)
        e_proj = _proj(e_norm, mtp.fc_embedding)[:, :, None, :]  # [1, 1, 1, H]
        h_proj = _proj(h_norm, mtp.fc_hidden)                    # [1, 1, hc, H]
        h = (h_proj + e_proj).reshape(1, 1, hc * H).astype(self.dtype)

        # 2. MTP QSA subblock
        x_in, h_prev, inj_w = qwen4_gated_residual(
            h, mtp.attn_hc.hc_norm, mtp.attn_hc.w_down, mtp.attn_hc.w_up, mtp.attn_hc.w_inject,
            hc, H, eps,
        )
        nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qg = _proj(x_in, mtp.qsa.w_q).reshape(1, 1, nh, hd * 2)
        q = qwen4_rmsnorm(qg[:, :, :, :hd], mtp.qsa.q_norm, eps=eps).transpose(0, 2, 1, 3)
        gate = qg[:, :, :, hd:].reshape(1, 1, nh * hd)
        k = qwen4_rmsnorm(_proj(x_in, mtp.qsa.w_k).reshape(1, 1, nkv, hd), mtp.qsa.k_norm, eps=eps).transpose(0, 2, 1, 3)
        v = _proj(x_in, mtp.qsa.w_v).reshape(1, 1, nkv, hd).transpose(0, 2, 1, 3)
        q, k = qwen4_rope_apply(q, k, self._cfg_dict, offset=pos_offset)
        k_full, v_full = kv_cache.update(k, v)
        attn = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=hd ** -0.5, mask=None)
        attn = attn.transpose(0, 2, 1, 3).reshape(1, 1, nh * hd)
        attn = (attn.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x_in.dtype)
        attn_out = _proj(attn, mtp.qsa.w_o)
        h = (h_prev + (attn_out[:, :, None, :] * inj_w[:, :, :, None]).reshape(1, 1, -1)).astype(self.dtype)

        # 3. MTP Sparse MoE subblock
        x_m, h_prev_m, inj_m = qwen4_gated_residual(
            h, mtp.mlp_hc.hc_norm, mtp.mlp_hc.w_down, mtp.mlp_hc.w_up, mtp.mlp_hc.w_inject,
            hc, H, eps,
        )
        xf = x_m.reshape(1, H)
        sh_hid = nn.silu(_proj(xf, mtp.sh_g)) * _proj(xf, mtp.sh_u)
        sh_out = mx.sigmoid(_proj(xf, mtp.sh_gate)).astype(mx.float32) * _proj(sh_hid, mtp.sh_d).astype(mx.float32)

        r_probs = mx.softmax(xf.astype(mx.float32) @ mtp.g_w.astype(mx.float32).T, axis=-1)
        top_k = cfg.num_experts_per_tok
        top_idx = mx.argpartition(-r_probs, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.int32)
        top_w = mx.take_along_axis(r_probs, top_idx, axis=-1)
        if cfg.norm_topk_prob:
            top_w = top_w / mx.maximum(mx.sum(top_w, axis=-1, keepdims=True), 1e-12)

        flat_e = top_idx[0]
        zs = mx.broadcast_to(xf, (top_k, H))[:, None, :]
        gu = mx.gather_mm(zs, self._exp_gu_t, rhs_indices=flat_e).squeeze(1)
        hid = fused_swiglu_metal(gu)[:, None, :]
        y_e = mx.gather_mm(hid, self._exp_dn_t, rhs_indices=flat_e).squeeze(1).astype(mx.float32) * top_w[0][:, None]
        routed_out = mx.sum(y_e, axis=0, keepdims=True)
        moe_out = (routed_out + sh_out).astype(x_m.dtype)[None, :, :]
        h_next = (h_prev_m + (moe_out[:, :, None, :] * inj_m[:, :, :, None]).reshape(1, 1, -1)).astype(self.dtype)

        # 4. Collapse hyper-connections & predict next draft token via shared lm_head
        collapsed = qwen4_gated_residual(
            h_next, mtp.final_hc.hc_norm, mtp.final_hc.w_down, mtp.final_hc.w_up, None, hc, H, eps
        )
        logits = _proj(collapsed, self.lm_head).astype(mx.float32)
        next_tok = mx.argmax(logits[0, 0])
        if alternate is not None and logits.shape[-1] > 1:
            alt = _alternate_draft_token(logits[0, 0], next_tok)
            mx.eval(alt, next_tok, h_next)
            alternate.append(int(alt.item()))
        else:
            mx.eval(next_tok, h_next)
        return int(next_tok.item()), h_next

    def draft(
        self,
        history_ids: Sequence[int],
        *,
        last_token: int,
        last_hidden: mx.array | None,
        k: int = 3,
    ) -> list[int]:
        return self._draft(history_ids, last_token, last_hidden, k)

    def draft_paths_from_state(self, history_ids, *, last_token, state, k):
        alternate: list[int] = []
        path = self._draft(history_ids, last_token, getattr(state, "last_hidden", None), k, alternate)
        return [path, alternate] if alternate else [path]

    def _draft(self, history_ids, last_token, last_hidden, k, alternate=None):
        if k <= 0 or last_hidden is None:
            return []
        from .hayate import HayateKVCache

        kv_cache = HayateKVCache(enabled=False)
        cur_tok = int(last_token)
        cur_h = last_hidden
        base_pos = len(history_ids) - 1
        drafted: list[int] = []
        for step in range(int(k)):
            nxt, cur_h = self._step_once(cur_tok, cur_h, kv_cache, base_pos + step,
                                         alternate=alternate if step == 0 else None)
            drafted.append(nxt)
            cur_tok = nxt
            if nxt == self.cfg.eos_token_id:
                break
        return drafted


def build_synthetic_qwen4_mtp(runtime: Qwen4Runtime, *, seed: int = 999) -> Qwen4MTPDrafter:
    """Build a tiny (< 1 MB) synthetic `Qwen4MTPDrafter` matching `runtime.cfg` for unit tests."""
    import mlx.core as mx

    from .qwen4_runtime import HyperConnectionWeights, QSAWeights

    rng = np.random.default_rng(seed)
    cfg = runtime.cfg
    dt = runtime.weights.dtype
    H = cfg.hidden_size
    hc = cfg.hc_count
    hc_dim = hc * H

    def _w(shape: tuple[int, ...], s: float = 0.05) -> mx.array:
        return mx.array((rng.standard_normal(shape) * s).astype(np.float32)).astype(dt)

    def _hc(with_inject: bool = True) -> HyperConnectionWeights:
        return HyperConnectionWeights(
            hc_norm=_w((hc_dim,), 0.02),
            w_down=_w((cfg.hc_lowrank, hc_dim)),
            w_up=_w((hc_dim, cfg.hc_lowrank)),
            w_inject=_w((hc, hc_dim)) if with_inject else None,
        )

    mtp = Qwen4MTPWeights(
        pre_fc_norm_embedding=_w((H,), 0.02),
        pre_fc_norm_hidden=_w((hc_dim,), 0.02),
        fc_embedding=_w((H, H)),
        fc_hidden=_w((H, H)),
        attn_hc=_hc(True),
        qsa=QSAWeights(
            w_q=_w((cfg.num_attention_heads * cfg.head_dim * 2, H)),
            w_k=_w((cfg.num_key_value_heads * cfg.head_dim, H)),
            w_v=_w((cfg.num_key_value_heads * cfg.head_dim, H)),
            w_o=_w((H, cfg.num_attention_heads * cfg.head_dim)),
            q_norm=_w((cfg.head_dim,), 0.02),
            k_norm=_w((cfg.head_dim,), 0.02),
        ),
        mlp_hc=_hc(True),
        g_w=_w((cfg.num_experts, H), 0.1),
        sh_g=_w((cfg.shared_expert_intermediate_size, H)),
        sh_u=_w((cfg.shared_expert_intermediate_size, H)),
        sh_d=_w((H, cfg.shared_expert_intermediate_size)),
        sh_gate=_w((1, H)),
        exp_gu=_w((cfg.num_experts, 2 * cfg.moe_intermediate_size, H)),
        exp_dn=_w((cfg.num_experts, H, cfg.moe_intermediate_size)),
        final_hc=_hc(False),
    )
    return Qwen4MTPDrafter(
        cfg,
        mtp,
        embed_tokens=runtime.weights.embed_tokens,
        lm_head=runtime.weights.lm_head,
        dtype=dt,
    )


@dataclass
class DeepSeekDSparkHCWeights:
    fn: Any           # [(2 + hc_count) * hc_count, hc_count * H]
    scale: mx.array   # [3]: pre, post, residual mixing scales
    base: mx.array    # [(2 + hc_count) * hc_count]


@dataclass
class DeepSeekDSparkLayerWeights:
    attn_hc: DeepSeekDSparkHCWeights
    ffn_hc: DeepSeekDSparkHCWeights
    attn_norm: mx.array
    w_q_a: Any
    q_a_norm: mx.array
    w_q_b: Any
    w_kv: Any
    kv_norm: mx.array
    sinks: mx.array
    w_o_a: Any  # [groups, rank, in_per_group] or callable [T, groups, in_per_group] -> [T, groups, rank]
    w_o_b: Any
    ffn_norm: mx.array
    router: Any
    router_bias: mx.array
    sh_g: Any
    sh_u: Any
    sh_d: Any
    experts: Any  # forward_moe(activations, indices, weights), with draft SwiGLU clamp if applicable


@dataclass
class DeepSeekDSparkWeights:
    main_proj: Any   # [H, len(dspark_target_layer_ids) * H]
    main_norm: mx.array
    layers: Sequence[DeepSeekDSparkLayerWeights]
    output_norm: mx.array
    markov_embed: Any  # [vocab_size, markov_rank]
    markov_head: Any   # [vocab_size, markov_rank]
    confidence_proj: Any | None = None  # [1, H + markov_rank]


class _DenseDSparkExperts:
    def __init__(self, gate_up: mx.array, down: mx.array, limit: float):
        self.gu = gate_up.swapaxes(-1, -2)
        self.down = down.swapaxes(-1, -2)
        self.limit = limit

    def forward_moe(self, x, idx, weights):
        import mlx.core as mx
        import mlx.nn as nn

        gu = (x.astype(self.gu.dtype)[:, None, None, :] @ self.gu[idx]).squeeze(-2).astype(mx.float32)
        gate, up = mx.split(gu, 2, axis=-1)
        act = (nn.silu(mx.minimum(gate, self.limit)) * mx.clip(up, -self.limit, self.limit)).astype(self.down.dtype)
        y = (act[..., None, :] @ self.down[idx]).squeeze(-2).astype(mx.float32)
        return mx.sum(y * weights[..., None], axis=1)


class DeepSeekDSparkDrafter(BaseDrafter):
    """DeepSeek-V4.1 DSpark block proposer (weighted, checkpoint-format agnostic).

    Shares target token embeddings and the vocabulary head. The proposal KV is
    rebuilt from the bounded pre-anchor window plus the current noise block; no
    speculative proposal state survives a rollback or request boundary.
    """

    def __init__(
        self,
        cfg: DeepSeekV4Config,
        weights: DeepSeekDSparkWeights,
        *,
        embed_tokens: Any,
        lm_head: Any,
        noise_token_id: int,
        block_size: int = 5,
        output_groups: int = 1,
        num_experts_per_tok: int = 3,
        hc_eps: float = 1e-6,
        hc_sinkhorn_iters: int = 20,
        routed_scaling_factor: float = 1.5,
        swiglu_limit: float = 10.0,
        confidence_threshold: float | None = None,
    ):
        if not cfg.dspark_target_layer_ids or cfg.dspark_window_size < 1:
            raise ValueError("DSpark requires target tap IDs and a positive window")
        if not weights.layers or block_size < 1 or not 0 <= noise_token_id < cfg.vocab_size:
            raise ValueError("DSpark requires draft layers, a positive block size and a valid noise token")
        if output_groups < 1 or cfg.num_attention_heads % output_groups:
            raise ValueError("DSpark output groups must divide the number of attention heads")
        if num_experts_per_tok < 1 or any(num_experts_per_tok > w.router_bias.size for w in weights.layers):
            raise ValueError("DSpark expert top-k out of range")
        if confidence_threshold is not None and weights.confidence_proj is None:
            raise ValueError("DSpark confidence threshold requires confidence weights")
        for layer in weights.layers:
            if cfg.qk_rope_head_dim % 2 or not 0 < cfg.qk_rope_head_dim <= layer.kv_norm.size:
                raise ValueError("DSpark RoPE dimension must be positive, even, and fit in a head")
        self.cfg = cfg
        self.weights = weights
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.noise_token_id = int(noise_token_id)
        self.block_size = int(block_size)
        self.output_groups = int(output_groups)
        self.top_k = int(num_experts_per_tok)
        self.hc_eps = float(hc_eps)
        self.hc_sinkhorn_iters = int(hc_sinkhorn_iters)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.swiglu_limit = float(swiglu_limit)
        self.confidence_threshold = confidence_threshold

    @classmethod
    def from_safetensors(cls, path: str | Path, runtime: DeepSeekV4Runtime) -> DeepSeekDSparkDrafter:
        """Read a prepared dense DSpark bundle, not upstream ``mtp.*`` shards.

        Names follow the weight dataclasses. Experts use ``layers.N.experts.gate_up``
        and ``layers.N.experts.down``. The header's ``dspark_config`` JSON supplies
        ``num_layers`` and constructor options (including ``noise_token_id``).
        """
        import mlx.core as mx

        tensors, metadata = mx.load(str(path), return_metadata=True)
        config = json.loads(metadata.get("dspark_config", "{}"))
        n_layers = int(config.pop("num_layers", 0))
        if n_layers < 1 or "noise_token_id" not in config:
            raise ValueError("DSpark bundle metadata must specify num_layers and noise_token_id")
        for name in ("dspark_target_layer_ids", "dspark_window_size"):
            if name in config:
                expected = getattr(runtime.cfg, name)
                given = config.pop(name)
                if (tuple(given) if isinstance(given, list) else given) != expected:
                    raise ValueError(f"DSpark bundle {name} does not match the target config")

        def get(name):
            if name not in tensors:
                raise ValueError(f"DSpark bundle is missing {name}")
            return tensors[name]

        def hc(prefix):
            return DeepSeekDSparkHCWeights(*(get(f"{prefix}.{k}") for k in ("fn", "scale", "base")))

        layers = []
        for i in range(n_layers):
            p = f"layers.{i}"
            gu, down = get(f"{p}.experts.gate_up"), get(f"{p}.experts.down")
            layers.append(DeepSeekDSparkLayerWeights(
                attn_hc=hc(f"{p}.attn_hc"), ffn_hc=hc(f"{p}.ffn_hc"),
                experts=_DenseDSparkExperts(gu, down, float(config.get("swiglu_limit", 10.0))),
                **{f.name: get(f"{p}.{f.name}") for f in fields(DeepSeekDSparkLayerWeights)
                   if f.name not in ("attn_hc", "ffn_hc", "experts")},
            ))
        weights = DeepSeekDSparkWeights(
            layers=layers, confidence_proj=tensors.get("confidence_proj"),
            **{f.name: get(f.name) for f in fields(DeepSeekDSparkWeights)
               if f.name not in ("layers", "confidence_proj")},
        )
        return cls(runtime.cfg, weights, embed_tokens=runtime.weights.embed_tokens,
                   lm_head=runtime.weights.lm_head, **config)

    def _mix(self, h: mx.array, w: DeepSeekDSparkHCWeights):
        import mlx.core as mx

        from .qwen4_runtime import _proj

        n = self.cfg.hc_count
        flat = h.reshape(h.shape[0], -1).astype(mx.float32)
        norm = flat * mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + self.cfg.rms_norm_eps)
        mix = _proj(norm, w.fn).astype(mx.float32)
        pre = mx.sigmoid(mix[:, :n] * w.scale[0] + w.base[:n]) + self.hc_eps
        post = 2 * mx.sigmoid(mix[:, n:2*n] * w.scale[1] + w.base[n:2*n])
        comb = (mix[:, 2*n:] * w.scale[2] + w.base[2*n:]).reshape(-1, n, n)  # [T, src, dst]
        comb = mx.softmax(comb, axis=-1) + self.hc_eps
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + self.hc_eps)
        for _ in range(1, self.hc_sinkhorn_iters):
            comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + self.hc_eps)
            comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + self.hc_eps)
        return pre, post, comb

    @staticmethod
    def _pre(h: mx.array, pre: mx.array) -> mx.array:
        import mlx.core as mx

        return mx.sum(h * pre[..., None], axis=1).astype(h.dtype)

    @staticmethod
    def _post(h: mx.array, out: mx.array, post: mx.array, comb: mx.array) -> mx.array:
        return (comb.swapaxes(-1, -2) @ h + out[:, None, :] * post[..., None]).astype(h.dtype)

    def _rope(self, x: mx.array, offset: int, *, inverse: bool = False) -> mx.array:
        import mlx.core as mx

        d = self.cfg.qk_rope_head_dim
        tail = mx.fast.rope(x[..., -d:], d, traditional=True, base=self.cfg.rope_theta,
                            scale=-1.0 if inverse else 1.0, offset=offset)
        return mx.concatenate([x[..., :-d], tail], axis=-1)

    def _attention(self, w: DeepSeekDSparkLayerWeights, x: mx.array, main: mx.array, offset: int) -> mx.array:
        import mlx.core as mx

        from .qwen4_runtime import _proj, qwen4_rmsnorm

        n = x.shape[0]
        nh = self.cfg.num_attention_heads
        d = w.kv_norm.size
        eps = self.cfg.rms_norm_eps
        q_a = qwen4_rmsnorm(_proj(x, w.w_q_a), w.q_a_norm, eps=eps)
        q = _proj(q_a, w.w_q_b).reshape(1, n, nh, d).transpose(0, 2, 1, 3)
        q = self._rope(q, offset)
        # Every query sees the same main-track window and all the block keys.
        ctx = mx.concatenate([main, x], axis=0)
        kv = qwen4_rmsnorm(_proj(ctx, w.w_kv), w.kv_norm, eps=eps)[None, None, :, :]
        kv = self._rope(kv, offset - main.shape[0]).astype(q.dtype)
        y = mx.fast.scaled_dot_product_attention(q, kv, kv, scale=d ** -0.5, sinks=w.sinks.astype(q.dtype))
        y = self._rope(y, offset, inverse=True).transpose(0, 2, 1, 3).reshape(n, self.output_groups, -1)
        if callable(w.w_o_a):
            y = w.w_o_a(y)
        else:
            y = mx.einsum("tgi,gri->tgr", y.astype(w.w_o_a.dtype), w.w_o_a)
        return _proj(y.reshape(n, -1), w.w_o_b)

    def _moe(self, w: DeepSeekDSparkLayerWeights, x: mx.array) -> mx.array:
        import mlx.core as mx
        import mlx.nn as nn

        from .qwen4_runtime import _proj

        scores = mx.sqrt(nn.softplus(_proj(x, w.router).astype(mx.float32)))
        idx = mx.argpartition(-(scores + w.router_bias), kth=self.top_k - 1, axis=-1)[:, :self.top_k]
        top = mx.take_along_axis(scores, idx, axis=-1)
        if self.cfg.norm_topk_prob:
            top = top / mx.maximum(mx.sum(top, axis=-1, keepdims=True), 1e-12)
        routed = w.experts.forward_moe(x, idx.astype(mx.int32), top * self.routed_scaling_factor)
        gate = mx.minimum(_proj(x, w.sh_g).astype(mx.float32), self.swiglu_limit)
        up = mx.clip(_proj(x, w.sh_u).astype(mx.float32), -self.swiglu_limit, self.swiglu_limit)
        shared = _proj((nn.silu(gate) * up).astype(x.dtype), w.sh_d)
        return (routed + shared).astype(x.dtype)

    def draft_from_state(self, history_ids: Sequence[int], *, last_token: int, state, k: int) -> list[int]:
        return self.draft(history_ids, last_token=last_token,
                          last_hidden=getattr(state, "dspark_features", None), k=k)

    def draft(
        self,
        history_ids: Sequence[int],
        *,
        last_token: int,
        last_hidden: mx.array | None,
        k: int = 4,
    ) -> list[int]:
        """`last_hidden` is the concatenated pre-anchor DSpark feature window."""
        return self._draft(history_ids, last_token, last_hidden, k)

    def draft_paths_from_state(self, history_ids, *, last_token, state, k):
        alternate: list[int] = []
        path = self._draft(history_ids, last_token, getattr(state, "dspark_features", None), k, alternate)
        return [path, alternate] if path and alternate else [path]

    def _draft(self, history_ids, last_token, last_hidden, k, alternate=None):
        count = min(int(k), self.block_size)
        if count <= 0 or last_hidden is None:
            return []
        import mlx.core as mx

        from .qwen4_runtime import _embed, _proj, qwen4_rmsnorm

        w = self.weights
        eps = self.cfg.rms_norm_eps
        offset = len(history_ids) - 1
        main_len = min(offset, self.cfg.dspark_window_size - 1, last_hidden.shape[1])
        features = last_hidden[0, -main_len:, :] if main_len else last_hidden[0, :0, :]
        main = qwen4_rmsnorm(_proj(features, w.main_proj), w.main_norm, eps=eps) if main_len else None
        tokens = mx.array([last_token] + [self.noise_token_id] * (count - 1), dtype=mx.int32)
        e = _embed(tokens, self.embed_tokens)
        if main is None:
            main = e[:0]
        h = mx.broadcast_to(e[:, None, :], (count, self.cfg.hc_count, self.cfg.hidden_size))
        pre_prev = None
        for layer in w.layers:
            pre, post, comb = self._mix(h, layer.attn_hc)
            x = h[:, 0] if pre_prev is None else self._pre(h, pre_prev)
            x = qwen4_rmsnorm(x, layer.attn_norm, eps=eps)
            h = self._post(h, self._attention(layer, x, main, offset), post, comb)
            pre_prev, post, comb = self._mix(h, layer.ffn_hc)
            x = qwen4_rmsnorm(self._pre(h, pre), layer.ffn_norm, eps=eps)
            h = self._post(h, self._moe(layer, x), post, comb)
        hidden = self._pre(h, pre_prev)
        logits = _proj(qwen4_rmsnorm(hidden, w.output_norm, eps=eps), self.lm_head).astype(mx.float32)

        prev = tokens[:1]
        drafted, confidence = [], []
        alternate_token = None
        for i in range(count):
            markov = _embed(prev, w.markov_embed)
            scores = logits[i:i+1] + _proj(markov, w.markov_head).astype(mx.float32)
            prev = mx.argmax(scores, axis=-1)
            if i == 0 and alternate is not None and scores.shape[-1] > 1:
                alternate_token = _alternate_draft_token(scores[0], prev[0]).reshape(1)
            drafted.append(prev)
            if self.confidence_threshold is not None:
                z = mx.concatenate([hidden[i:i+1], markov], axis=-1)
                confidence.append(mx.sigmoid(_proj(z, w.confidence_proj).astype(mx.float32)).reshape(1))
        if alternate_token is not None:
            drafted.append(alternate_token)
        result = mx.concatenate(drafted).tolist()
        if alternate_token is not None:
            alternate.append(result.pop())
        probs = mx.concatenate(confidence).tolist() if confidence else None
        for i, t in enumerate(result):
            if probs is not None and probs[i] < self.confidence_threshold:
                return result[:i]
            if t == self.cfg.eos_token_id:
                return result[:i+1]
        return result


def build_synthetic_deepseek_dspark(runtime: DeepSeekV4Runtime, *, seed: int = 1001) -> DeepSeekDSparkDrafter:
    """Build a small two-stage DSpark head matching the synthetic target's taps."""
    import mlx.core as mx

    rng = np.random.default_rng(seed)
    cfg = runtime.cfg
    dtype = runtime.weights.dtype
    H, hc = cfg.hidden_size, cfg.hc_count
    d = cfg.qk_rope_head_dim + cfg.qk_nope_head_dim
    nh = cfg.num_attention_heads
    E, I, rank = 4, 16, 8
    groups = nh

    def w(shape, scale=0.05):
        return mx.array(rng.standard_normal(shape).astype(np.float32) * scale).astype(dtype)

    def rms(n):
        return mx.ones((n,), dtype=dtype)

    def hc_weights():
        dim = (2 + hc) * hc
        return DeepSeekDSparkHCWeights(w((dim, hc * H)), mx.ones(3), w((dim,)))

    layers = [DeepSeekDSparkLayerWeights(
        attn_hc=hc_weights(), ffn_hc=hc_weights(), attn_norm=rms(H),
        w_q_a=w((rank, H)), q_a_norm=rms(rank), w_q_b=w((nh * d, rank)),
        w_kv=w((d, H)), kv_norm=rms(d), sinks=mx.zeros(nh, dtype=dtype),
        w_o_a=w((groups, rank, d)), w_o_b=w((H, groups * rank)), ffn_norm=rms(H),
        router=w((E, H)), router_bias=w((E,), 0.02), sh_g=w((I, H)), sh_u=w((I, H)), sh_d=w((H, I)),
        experts=_DenseDSparkExperts(w((E, 2 * I, H)), w((E, H, I)), 10.0),
    ) for _ in range(2)]
    weights = DeepSeekDSparkWeights(
        main_proj=w((H, len(cfg.dspark_target_layer_ids) * H)), main_norm=rms(H), layers=layers,
        output_norm=rms(H), markov_embed=w((cfg.vocab_size, rank)), markov_head=w((cfg.vocab_size, rank)),
    )
    return DeepSeekDSparkDrafter(cfg, weights, embed_tokens=runtime.weights.embed_tokens,
                                lm_head=runtime.weights.lm_head, noise_token_id=cfg.vocab_size - 1,
                                output_groups=groups, num_experts_per_tok=2, hc_sinkhorn_iters=2)


@dataclass
class SpeculativeStats:
    accepted: int = 0
    drafted: int = 0
    steps: int = 0
    tokens_emitted: int = 0
    initial_k: int = 0
    final_k: int = 0
    requested_k: dict[int, int] = field(default_factory=dict)
    primary_hits: int = 0
    fallback_calls: int = 0
    target_forward_calls: int = 0
    target_tokens_processed: int = 0
    target_tokens_committed: int = 0
    tree_forward_calls: int = 0
    tree_nodes_verified: int = 0
    tree_nodes_committed: int = 0
    tree_fallbacks: int = 0
    tree_fallback_reasons: dict[str, int] = field(default_factory=dict)

    def record_tree_fallback(self, reason: str) -> None:
        self.tree_fallbacks += 1
        self.tree_fallback_reasons[reason] = self.tree_fallback_reasons.get(reason, 0) + 1

    @property
    def tokens_per_target_call(self) -> float:
        """Useful decode positions per target call (excludes prefill and rejected suffixes)."""
        return self.target_tokens_committed / max(1, self.target_forward_calls)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted > 0 else 0.0

    @property
    def avg_tokens_per_step(self) -> float:
        return self.tokens_emitted / self.steps if self.steps > 0 else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "speculative_accepted": self.accepted,
            "speculative_drafted": self.drafted,
            "acceptance_rate": round(self.acceptance_rate, 5),
            "avg_tokens_per_step": round(self.avg_tokens_per_step, 3),
            "steps": self.steps,
            "tokens_emitted": self.tokens_emitted,
            "initial_k": self.initial_k,
            "final_k": self.final_k,
            "requested_k": dict(self.requested_k),
            "primary_hits": self.primary_hits,
            "fallback_calls": self.fallback_calls,
            "target_forward_calls": self.target_forward_calls,
            "target_tokens_processed": self.target_tokens_processed,
            "target_tokens_committed": self.target_tokens_committed,
            "tokens_per_target_call": round(self.tokens_per_target_call, 3),
            "tree_forward_calls": self.tree_forward_calls,
            "tree_nodes_verified": self.tree_nodes_verified,
            "tree_nodes_committed": self.tree_nodes_committed,
            "tree_fallbacks": self.tree_fallbacks,
            "tree_fallback_reasons": dict(self.tree_fallback_reasons),
        }


class SpeculativeDecoder:
    """Verify an anchor plus a linear or tree draft, committing only its greedy path.

    With ``tree_verify=True``, a target supplies ``forward_tree(tree, state)``
    returning ``(logits, branch_state)`` without modifying the live state, and
    ``commit_tree(state, branch_state, node)`` to apply the selected path. Logits
    are [N, vocab] or [1, N, vocab] in candidate-node order. A target that cannot
    verify a tree can return False from optional ``supports_tree(state)`` or
    raise NotImplementedError from ``forward_tree`` before processing any nodes.

    Batched kernels can differ near numerical ties. ``batched_verify=False``
    selects canonical single-token transitions and argmax, including in tree mode.
    """

    def __init__(
        self, runtime: Any, drafter: BaseDrafter, *,
        num_speculative_tokens: int = 4, adaptive_k: bool = True, batched_verify: bool = True,
        tree_verify: bool = False,
    ):
        self.runtime = runtime
        self.drafter = drafter
        self.num_speculative_tokens = max(1, int(num_speculative_tokens))
        self.adaptive_k = bool(adaptive_k)
        self.batched_verify = bool(batched_verify)
        self.tree_verify = bool(tree_verify)
        self.max_k = min(8, self.num_speculative_tokens + 2) if adaptive_k else (
            min(8, self.num_speculative_tokens) if self.batched_verify else self.num_speculative_tokens
        )
        self.stats = SpeculativeStats()

    @staticmethod
    def _target_predictions(logits, n: int) -> list[int]:
        if logits.ndim == 3 and logits.shape[0] == 1:
            logits = logits[0]
        if logits.ndim != 2 or logits.shape[0] != n or logits.shape[1] == 0:
            raise ValueError(f"target verification must return one logits row for each of the {n} candidates")
        if isinstance(logits, np.ndarray):
            return np.argmax(logits, axis=-1).tolist()
        import mlx.core as mx

        return mx.argmax(logits, axis=-1).tolist()

    @staticmethod
    def _record_target_decode(rt, count: int, elapsed: float) -> None:
        if callable(record := getattr(rt, "_record_decode", None)):
            record(count, elapsed)
        elif hasattr(rt, "_total_decode_tokens"):
            rt._total_decode_tokens += count
            rt._total_decode_seconds += elapsed

    def verify_tree(self, tree: CandidateTree, state, *, anchor: int,
                    stats: SpeculativeStats | None = None) -> tuple[tuple[int, ...], int]:
        """Verify one tree and commit its longest greedy path in-place.

        ``anchor`` is the target's next greedy token for the current state; it
        must be a root. Returns the retained node indices (including the root)
        and the greedy token following them. Unsupported targets raise
        ``NotImplementedError`` without changing the state.
        """
        rt = self.runtime
        forward, commit = getattr(rt, "forward_tree", None), getattr(rt, "commit_tree", None)
        supports = getattr(rt, "supports_tree", None)
        if (not self.batched_verify or not callable(forward) or not callable(commit)
                or (callable(supports) and not supports(state))):
            raise NotImplementedError("Target does not support batched tree verification for this state")
        if not any(p == -1 and token == anchor for p, token in zip(tree.parents, tree.tokens)):
            raise ValueError("The greedy anchor must be a root of the candidate tree")
        start = time.perf_counter()
        logits, branch_state = forward(tree, state)
        predictions = self._target_predictions(logits, len(tree))
        path = tree.longest_matching_path(anchor, predictions, eos=rt.eos_token_id)
        commit(state, branch_state, path[-1])
        self._record_target_decode(rt, len(path), time.perf_counter() - start)
        stats = self.stats if stats is None else stats
        stats.accepted += len(path) - 1
        stats.drafted += len(tree) - 1
        stats.target_forward_calls += 1
        stats.target_tokens_processed += len(tree)
        stats.target_tokens_committed += len(path)
        stats.tree_forward_calls += 1
        stats.tree_nodes_verified += len(tree)
        stats.tree_nodes_committed += len(path)
        return path, predictions[path[-1]]

    def _verify_draft_tree(self, history, anchor, state, k, eos, stats) -> tuple[int, tuple[int, ...], int] | str:
        tree = self.drafter.draft_tree_from_state(history, last_token=anchor, state=state, k=k)._bounded(k, eos)
        if not any(parent != -1 for parent in tree.parents) or not any(
            parent == -1 and token == anchor for token, parent in zip(tree.tokens, tree.parents)
        ):
            return "no_draft"
        try:
            path, next_token = self.verify_tree(tree, state, anchor=anchor, stats=stats)
        except NotImplementedError:
            return "unsupported"
        return next_token, tuple(tree.tokens[node] for node in path[1:]), max(tree.position_offsets)

    def generate(
        self, prompt_ids: list[int] | np.ndarray, *, max_new_tokens: int = 32,
        temperature: float = 0.0, top_p: float = 1.0, seed: int = 42,
        prefix_cache=None, cache_split_prefix_len: int | None = None,
    ) -> Iterator[int]:
        rt = self.runtime
        eos = rt.eos_token_id
        limit = int(max_new_tokens)
        depth = min(self.num_speculative_tokens, self.max_k)
        stats = SpeculativeStats(initial_k=depth, final_k=depth)
        self.drafter.reset()
        full_streak = 0
        state = None
        try:
            if limit <= 0:
                return
            if temperature > 0.0:
                # An ID-only drafter has no proposal distribution for rejection sampling.
                for tok in rt.generate(
                    prompt_ids, max_new_tokens=limit, temperature=temperature, top_p=top_p, seed=seed,
                    prefix_cache=prefix_cache, cache_split_prefix_len=cache_split_prefix_len,
                ):
                    stats.steps += 1
                    stats.tokens_emitted += 1
                    yield tok
                return

            if callable(getattr(rt, "_prefill_generation", None)) and callable(getattr(rt, "step_next_token", None)):
                from .qwen4_runtime import _sample_next_mx

                state, logits = rt._prefill_generation(
                    prompt_ids, prefix_cache=prefix_cache, cache_split_prefix_len=cache_split_prefix_len,
                )
                anchor = int(_sample_next_mx(logits).item())

                def next_token(token):
                    start = time.perf_counter()
                    result = int(rt.step_next_token(token, state).item())
                    rt._total_decode_tokens += 1
                    rt._total_decode_seconds += time.perf_counter() - start
                    return result
            else:
                state, logits, _ = rt.prefill_with_prefix_cache(
                    prompt_ids, prefix_cache=prefix_cache, cache_split_prefix_len=cache_split_prefix_len,
                )
                anchor = int(np.argmax(logits))

                def next_token(token):
                    return int(np.argmax(rt.decode_token(token, state)))

            def advance(token):
                result = next_token(token)
                stats.target_forward_calls += 1
                stats.target_tokens_processed += 1
                stats.target_tokens_committed += 1
                return result

            checkpoint = getattr(rt, "speculative_checkpoint", None) if self.batched_verify and not self.tree_verify else None
            forward_tree = getattr(rt, "forward_tree", None)
            commit_tree = getattr(rt, "commit_tree", None)
            tree_unavailable = None
            if not self.batched_verify:
                tree_unavailable = "strict_single_token"
            elif self.tree_verify:
                supports_tree = getattr(rt, "supports_tree", None)
                if not (callable(forward_tree) and callable(commit_tree)) or (
                    callable(supports_tree) and not supports_tree(state)
                ):
                    tree_unavailable = "unsupported"
            prepare = getattr(rt, "_prepare_speculative_state", None)
            if callable(checkpoint) and callable(prepare):
                prepare(state)
            history = np.asarray(prompt_ids, dtype=np.int64).reshape(-1).tolist()
            while stats.tokens_emitted < limit:
                stats.steps += 1
                stats.tokens_emitted += 1
                history.append(anchor)
                yield anchor
                if anchor == eos or stats.tokens_emitted == limit:
                    return

                k = min(depth, limit - stats.tokens_emitted)
                capacity = getattr(rt, "max_seq_len", None)
                if capacity is not None and (self.tree_verify or callable(getattr(rt, "_record_decode", None))):
                    # Depth, not flattened tree width, consumes context positions.
                    position = state.position if hasattr(state, "position") else state.seq_len
                    k = max(0, min(k, capacity - position - 1))
                stats.requested_k[k] = stats.requested_k.get(k, 0) + 1
                accepted = 0
                if self.tree_verify:
                    result = tree_unavailable or ("context_limit" if k == 0 else None)
                    if result is None:
                        result = self._verify_draft_tree(history, anchor, state, k, eos, stats)
                    if isinstance(result, str):
                        if result == "unsupported":
                            tree_unavailable = result
                        stats.record_tree_fallback(result)
                        anchor = advance(anchor)
                        draft_depth = 0
                    else:
                        anchor, accepted_tokens, draft_depth = result
                        accepted = len(accepted_tokens)
                        for candidate in accepted_tokens:
                            stats.tokens_emitted += 1
                            history.append(candidate)
                            yield candidate
                            if candidate == eos or stats.tokens_emitted == limit:
                                return
                else:
                    draft = self.drafter.draft_from_state(history, last_token=anchor, state=state, k=k)[:k]
                    if eos in draft:
                        draft = draft[:draft.index(eos) + 1]
                    draft_depth = len(draft)
                    stats.drafted += draft_depth

                    if draft and callable(checkpoint):
                        start = time.perf_counter()
                        with checkpoint(state) as trim:
                            logits = rt.step([anchor, *draft], state, last_only=False)
                            predictions = self._target_predictions(logits, len(draft) + 1)
                            for candidate, prediction in zip(draft, predictions):
                                if candidate != prediction:
                                    break
                                accepted += 1
                            # Row i predicts token i+1. Retain the anchor plus the
                            # accepted draft prefix; row `accepted` is the next anchor.
                            trim(accepted + 1)
                        stats.target_forward_calls += 1
                        stats.target_tokens_processed += len(draft) + 1
                        stats.target_tokens_committed += accepted + 1
                        self._record_target_decode(rt, accepted + 1, time.perf_counter() - start)
                        anchor = predictions[accepted]
                        stats.accepted += accepted
                        for candidate in draft[:accepted]:
                            stats.tokens_emitted += 1
                            history.append(candidate)
                            yield candidate
                            if candidate == eos or stats.tokens_emitted == limit:
                                return
                    else:
                        pending = anchor
                        for candidate in draft:
                            anchor = advance(pending)
                            if anchor != candidate:
                                break
                            accepted += 1
                            stats.accepted += 1
                            stats.tokens_emitted += 1
                            history.append(candidate)
                            yield candidate
                            if candidate == eos or stats.tokens_emitted == limit:
                                return
                            pending = candidate
                        else:
                            anchor = advance(pending)

                if self.adaptive_k:
                    if draft_depth and accepted * 2 <= draft_depth:
                        depth = max(2, depth // 2) if depth > 2 else depth
                        full_streak = 0
                    elif accepted == depth:
                        full_streak += 1
                        if full_streak >= 2:
                            depth = min(self.max_k, depth + 1)
                            full_streak = 0
                    else:
                        full_streak = 0
                    stats.final_k = depth
        finally:
            self.drafter.finish()
            if callable(close := getattr(state, "close", None)):
                close()
            if isinstance(self.drafter, CascadeDrafter):
                stats.primary_hits = self.drafter.primary_hits
                stats.fallback_calls = self.drafter.fallback_calls
            self.stats = stats
            if callable(record := getattr(rt, "_record_speculative", None)):
                record(stats)
            else:
                if hasattr(rt, "speculative_drafted"):
                    rt.speculative_drafted += stats.drafted
                    rt.speculative_accepted += stats.accepted
                    rt.speculative_steps += stats.steps
                    rt.speculative_tokens_emitted += stats.tokens_emitted
                if hasattr(rt, "speculative_target_forward_calls"):
                    rt.speculative_target_forward_calls += stats.target_forward_calls
                    rt.speculative_target_tokens_committed += stats.target_tokens_committed
                    rt.speculative_target_tokens_processed += stats.target_tokens_processed


class TreeSpeculativeDecoder(SpeculativeDecoder):
    """Speculative decoder preset for branch-local tree verification."""

    def __init__(
        self, runtime: Any, drafter: BaseDrafter, *,
        num_speculative_tokens: int = 4, adaptive_k: bool = True, batched_verify: bool = True,
    ):
        super().__init__(runtime, drafter, num_speculative_tokens=num_speculative_tokens,
                         adaptive_k=adaptive_k, batched_verify=batched_verify, tree_verify=True)
