"""Stateful Autoregressive Runtime for `DeepSeek-V4.1-Flash-1214` (MLA + Engram + Hybrid MoE).

Reuses the exact core primitives built for `Qwen/Qwen4-35B-A3B`:
  - `HayateQuantizer` -> `MLAKVCache` compressing MLA latent `c_kv` + RoPE `k_pe`
  - `HayatePLETable`  -> External Engram N-gram lookup table (`.hple`, zero resident RAM)
  - `TieredMoEBank` + `ShadowPreRouter` (or resident `HadamardGPTQMoE`) -> Routed MoE with
    speculative pre-attention `L0-HC` / Level-1 prefetch overlapped with MLA attention
  - `BaseHybridMoERuntime` -> Plugs directly into `ZordServer` (`/v1/chat/completions`, `/v1/completions`, `/v1/metrics`)
"""
from __future__ import annotations

import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, Protocol, cast
from weakref import ref

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .hadamard_gptq_moe import (
    ROT64_MX,
    HadamardGPTQMoE,
    MixedBitrateHadamardLinear,
    PackedBitBucket,
    QuantizedLinear,
    eval_linear,
    fuse_linear_projections,
    packed_linear_rows,
)
from . import kv_cache as _kv_cache
from ._batch_decode import batching_metrics
from ._tree_runtime import tree_ngram_ids, tree_windows
from .hayate import HayatePLETable, HayateQuantizer
from .kv_cache import (
    PagedKVCache, StaticKVCache, static_kv_attention, static_kv_write,
    tiled_attention, validate_kv_bits, validate_prefill_chunk,
)
from .metal_kernels import (
    _metal_ready, fused_moe_in_sram_affine_metal, get_active_backend, lm_head_argmax_bf16_metal,
    rmsnorm_gemv_bf16_metal, rmsnorm_qmm_affine_metal,
)
from .qwen4_runtime import (
    HyperConnectionWeights,
    _MLXBatchRuntime,
    _batch_conv_window,
    _batch_ngram_ids,
    _ngram_activations,
    build_ple_layer_multipliers,
    compute_ple_ngram_ids,
    get_process_rss_mb,
    qwen4_gated_residual,
    qwen4_rmsnorm,
    total_ple_table_rows,
)
from .tiered_moe import MoETelemetry, ShadowPreRouter, TieredMoEBank, pack_expert_slab


if TYPE_CHECKING:
    from .qwen4_vision import VisionEncoder
    from .speculative import CandidateTree
    from .vulkan_backend import VulkanBackend


LinearWeight = mx.array | Callable[[mx.array], mx.array]


@dataclass(frozen=True)
class _ProjectionSlice:
    """One logical projection in a shared packed output matrix."""

    linear: LinearWeight
    start: int
    stop: int

    def __call__(self, x: mx.array) -> mx.array:
        return _linear(x, self.linear)[..., self.start:self.stop]


class _MoEBank(Protocol):
    def forward_moe(self, h_mid: mx.array, top_idx: mx.array, top_w: mx.array) -> mx.array: ...


def _linear(x: mx.array, w: LinearWeight) -> mx.array:
    """Pass all activation rows to a callable projection (e.g. Metal or Vulkan EXL3)."""
    if callable(w):
        if x.ndim == 2:
            return w(x)
        y = w(x.reshape(-1, x.shape[-1]))
        return y.reshape(*x.shape[:-1], y.shape[-1])
    return x.astype(w.dtype) @ w.T


def _apply_rope_single(x: mx.array, positions: mx.array, inv_freq: mx.array) -> mx.array:
    """Apply split-half RoPE to `[B,H,S,D]` using device-side row positions."""
    freqs = positions.astype(mx.float32)[:, None] * inv_freq[None, :]
    cos, sin = mx.cos(freqs), mx.sin(freqs)
    lo, hi = mx.split(x.astype(mx.float32), 2, axis=-1)
    return mx.concatenate([lo * cos - hi * sin, hi * cos + lo * sin], axis=-1).astype(x.dtype)


class MLAKVCache:
    """Compressed MLA Latent KV Cache (`c_kv` + `k_pe`) with optional HayateQuant compression.

    Stores only the low-rank KV latent `[B, S, kv_lora_rank]` and shared RoPE key
    `[B, 1, S, qk_rope_head_dim]`. Uncompressed rows use chunked static storage;
    native packed KV uses pages, and legacy Hayate compression optionally
    maintains a decoded view (`cache_decoded=True`).
    """

    def __init__(
        self,
        *,
        latent_bpw: float | None = None,
        pe_bpw: float | None = None,
        block_size: int = 128,
        latent_seed: int = 303,
        pe_seed: int = 404,
        cache_decoded: bool = True,
        capacity_step: int = 256,
        num_heads: int = 16,
        qk_nope_head_dim: int = 128,
        v_head_dim: int = 128,
        kv_bits: int | None = None,
        paged: bool = False,
    ):
        self.kv_bits = validate_kv_bits(kv_bits)
        self._native = PagedKVCache(self.kv_bits) if self.kv_bits is not None else None
        # Explicit native KV (including 16-bit) keeps its dense MLA baseline.
        self._native_metrics = paged or kv_bits is not None
        self.latent_bpw = None if self._native_metrics or latent_bpw is None else float(latent_bpw)
        self.pe_bpw = None if self._native_metrics or pe_bpw is None else float(pe_bpw)
        self.requested_block_size = int(block_size)
        self.latent_seed = int(latent_seed)
        self.pe_seed = int(pe_seed)
        self.cache_decoded = bool(cache_decoded)
        self.capacity_step = int(capacity_step)
        self._static = (
            StaticKVCache(step_alloc=self.capacity_step)
            if self._native is None and self.latent_bpw is None and self.pe_bpw is None else None
        )
        self._num_heads = int(num_heads)
        self._qk_nope_head_dim = int(qk_nope_head_dim)
        self._v_head_dim = int(v_head_dim)

        self.seq_len: int = 0
        self._batch: int = 0
        self._kv_lora_rank: int = 0
        self._rope_dim: int = 0
        self._capacity: int = 0

        self._lat_q: HayateQuantizer | None = None
        self._pe_q: HayateQuantizer | None = None
        self._lat_blocks: int = 0
        self._pe_blocks: int = 0

        self._lat_codes: np.ndarray | None = None
        self._lat_scales: np.ndarray | None = None
        self._pe_codes: np.ndarray | None = None
        self._pe_scales: np.ndarray | None = None

        self._lat_decoded: mx.array | None = None
        self._pe_decoded: mx.array | None = None

    def reset(self) -> None:
        if self._native is not None:
            self._native = PagedKVCache(self.kv_bits)
        if self._static is not None:
            self._static = StaticKVCache(step_alloc=self.capacity_step)
        self.seq_len = 0
        self._capacity = self._batch = self._kv_lora_rank = self._rope_dim = 0
        self._lat_q = self._pe_q = None
        self._lat_blocks = self._pe_blocks = 0
        self._lat_codes = self._lat_scales = None
        self._pe_codes = self._pe_scales = None
        self._lat_decoded = self._pe_decoded = None

    def _checkpoint(self) -> tuple[int, mx.array | None, mx.array | None]:
        return self.seq_len, self._lat_decoded, self._pe_decoded

    def _rewind(self, checkpoint: tuple[int, mx.array | None, mx.array | None]) -> None:
        # update() only appends compressed rows (growth preserves the old rows). The
        # decoded arrays are replaced, so their references capture the old prefix.
        length, lat, pe = checkpoint
        if self._native is not None or self._static is not None:
            self.truncate(length)
        elif length == 0:
            self.reset()
        else:
            self.seq_len, self._lat_decoded, self._pe_decoded = length, lat, pe

    def truncate(self, length: int) -> None:
        """Discard appended tokens without decoding or copying the retained prefix."""
        length = index(length)
        if not 0 <= length <= self.seq_len:
            raise ValueError("MLA truncation length is outside the cached sequence")
        if length == self.seq_len:
            return
        if self._native is not None or self._static is not None:
            store = self._native if self._native is not None else self._static
            store.truncate(length)
            self.seq_len = length
            return
        if length == 0:
            self.reset()
            return
        # Encoded buffers are capacity-sized. Reads are bounded by seq_len and
        # the next append overwrites the rejected rows (also after buffer growth).
        self.seq_len = length
        if self._lat_decoded is not None:
            self._lat_decoded = self._lat_decoded[:, :length, :]
        if self._pe_decoded is not None:
            self._pe_decoded = self._pe_decoded[:, :, :length, :]

    def clone(self) -> "MLAKVCache":
        """Create an independent snapshot clone for prefix-state caching (bit-exact)."""
        c = MLAKVCache(
            latent_bpw=self.latent_bpw,
            pe_bpw=self.pe_bpw,
            block_size=self.requested_block_size,
            latent_seed=self.latent_seed,
            pe_seed=self.pe_seed,
            cache_decoded=self.cache_decoded,
            capacity_step=self.capacity_step,
            num_heads=self._num_heads,
            qk_nope_head_dim=self._qk_nope_head_dim,
            v_head_dim=self._v_head_dim,
            kv_bits=self.kv_bits,
            paged=self._native_metrics,
        )
        if self._native is not None:
            c._native = self._native.clone()
        if self._static is not None:
            c._static = self._static.clone()
        c.seq_len = self.seq_len
        c._batch = self._batch
        c._kv_lora_rank = self._kv_lora_rank
        c._rope_dim = self._rope_dim
        c._capacity = self._capacity
        c._lat_q = self._lat_q
        c._pe_q = self._pe_q
        c._lat_blocks = self._lat_blocks
        c._pe_blocks = self._pe_blocks
        if self._lat_codes is not None and self._lat_scales is not None:
            c._lat_codes = self._lat_codes.copy()
            c._lat_scales = self._lat_scales.copy()
        if self._pe_codes is not None and self._pe_scales is not None:
            c._pe_codes = self._pe_codes.copy()
            c._pe_scales = self._pe_scales.copy()
        c._lat_decoded = self._lat_decoded
        c._pe_decoded = self._pe_decoded
        return c

    def _init_quant(self, batch: int, kv_lora_rank: int, rope_dim: int, needed: int) -> None:
        self._batch = batch
        self._kv_lora_rank = kv_lora_rank
        self._rope_dim = rope_dim
        if self.latent_bpw is not None:
            lb = min(self.requested_block_size, kv_lora_rank)
            self._lat_blocks = kv_lora_rank // lb
            self._lat_q = HayateQuantizer(bpw=self.latent_bpw, block_size=lb, seed=self.latent_seed)
        if self.pe_bpw is not None:
            pb = min(self.requested_block_size, rope_dim)
            self._pe_blocks = rope_dim // pb
            self._pe_q = HayateQuantizer(bpw=self.pe_bpw, block_size=pb, seed=self.pe_seed)
        cap = max(
            self.capacity_step,
            ((needed + self.capacity_step - 1) // self.capacity_step) * self.capacity_step,
        )
        self._alloc(cap)

    def _alloc(self, new_cap: int) -> None:
        s = self.seq_len
        if self._lat_q is not None:
            lc = np.empty((self._batch, new_cap, self._lat_blocks, self._lat_q.code_bytes), dtype=np.uint8)
            ls = np.empty((self._batch, new_cap, self._lat_blocks), dtype=np.float16)
            if s > 0 and self._lat_codes is not None and self._lat_scales is not None:
                lc[:, :s] = self._lat_codes[:, :s]
                ls[:, :s] = self._lat_scales[:, :s]
            self._lat_codes, self._lat_scales = lc, ls
        if self._pe_q is not None:
            pc = np.empty((self._batch, 1, new_cap, self._pe_blocks, self._pe_q.code_bytes), dtype=np.uint8)
            ps = np.empty((self._batch, 1, new_cap, self._pe_blocks), dtype=np.float16)
            if s > 0 and self._pe_codes is not None and self._pe_scales is not None:
                pc[:, :, :s] = self._pe_codes[:, :, :s]
                ps[:, :, :s] = self._pe_scales[:, :, :s]
            self._pe_codes, self._pe_scales = pc, ps
        self._capacity = new_cap

    def update(self, c_kv_new: mx.array, k_pe_new: mx.array) -> tuple[mx.array, mx.array]:
        """Append `c_kv_new [B, S_new, kv_lora_rank]` and `k_pe_new [B, 1, S_new, rope_dim]`."""
        self.append(c_kv_new, k_pe_new)
        return self.get_kv(c_kv_new.dtype)

    def append(self, c_kv_new: mx.array, k_pe_new: mx.array) -> None:
        if self._static is not None:
            self._static.append(c_kv_new[:, None], k_pe_new)
            self._accept_static(self._static.k_buf, self._static.v_buf, self._static.seq_len)
            return
        if self._native is not None:
            self._native.append(c_kv_new, k_pe_new)
            self.seq_len = self._native.seq_len
            self._batch, _, self._kv_lora_rank = c_kv_new.shape
            self._rope_dim = k_pe_new.shape[-1]
            return

        orig_dtype = c_kv_new.dtype
        batch, s_new, kv_lora_rank = [int(d) for d in c_kv_new.shape]
        rope_dim = int(k_pe_new.shape[-1])
        needed = self.seq_len + s_new

        if self._kv_lora_rank == 0:
            self._init_quant(batch, kv_lora_rank, rope_dim, needed)
        elif needed > self._capacity and (self._lat_q is not None or self._pe_q is not None):
            new_cap = max(
                self._capacity * 2,
                ((needed + self.capacity_step - 1) // self.capacity_step) * self.capacity_step,
            )
            self._alloc(new_cap)

        s0, s1 = self.seq_len, needed

        # Latent c_kv
        if self._lat_q is not None:
            assert self._lat_codes is not None and self._lat_scales is not None
            lat_np = np.asarray(c_kv_new.astype(mx.float32)).reshape(
                batch, s_new, self._lat_blocks, self._lat_q.block_size
            )
            lc, ls = self._lat_q.encode_blocks(lat_np)
            self._lat_codes[:, s0:s1] = lc
            self._lat_scales[:, s0:s1] = ls
            if self.cache_decoded:
                lat_hat_new = mx.array(
                    self._lat_q.decode_blocks(lc, ls).reshape(batch, s_new, kv_lora_rank)
                ).astype(orig_dtype)
                self._lat_decoded = (
                    lat_hat_new
                    if self._lat_decoded is None
                    else mx.concatenate([self._lat_decoded, lat_hat_new], axis=1)
                )
        else:
            self._lat_decoded = (
                c_kv_new
                if self._lat_decoded is None
                else mx.concatenate([self._lat_decoded, c_kv_new], axis=1)
            )

        # Shared RoPE key k_pe
        if self._pe_q is not None:
            assert self._pe_codes is not None and self._pe_scales is not None
            pe_np = np.asarray(k_pe_new.astype(mx.float32)).reshape(
                batch, 1, s_new, self._pe_blocks, self._pe_q.block_size
            )
            pc, ps = self._pe_q.encode_blocks(pe_np)
            self._pe_codes[:, :, s0:s1] = pc
            self._pe_scales[:, :, s0:s1] = ps
            if self.cache_decoded:
                pe_hat_new = mx.array(
                    self._pe_q.decode_blocks(pc, ps).reshape(batch, 1, s_new, rope_dim)
                ).astype(orig_dtype)
                self._pe_decoded = (
                    pe_hat_new
                    if self._pe_decoded is None
                    else mx.concatenate([self._pe_decoded, pe_hat_new], axis=2)
                )
        else:
            self._pe_decoded = (
                k_pe_new
                if self._pe_decoded is None
                else mx.concatenate([self._pe_decoded, k_pe_new], axis=2)
            )

        self.seq_len = s1

    def _accept_static(self, latent: mx.array, pe: mx.array, end: int) -> None:
        """Publish the functional output of an eager or compiled cache update."""
        assert self._static is not None
        self._static.k_buf, self._static.v_buf = latent, pe
        self.seq_len = self._static.seq_len = end
        self._batch, _, self._capacity, self._kv_lora_rank = latent.shape
        self._rope_dim = pe.shape[-1]

    def get_kv(self, dtype: mx.Dtype = mx.bfloat16) -> tuple[mx.array, mx.array]:
        if self.seq_len == 0:
            raise RuntimeError("MLAKVCache is empty")
        if self._native is not None:
            return self._native.get_kv(dtype)
        return self._tile(0, self.seq_len, dtype)

    def _tile(self, start: int, end: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        if self._static is not None:
            latent, pe = self._static.tile(start, end, dtype)
            return latent[:, 0], pe
        if self._native is not None:
            return self._native.tile(start, end, dtype)
        s = end - start

        if self._lat_q is not None and not self.cache_decoded:
            assert self._lat_codes is not None and self._lat_scales is not None
            lat_hat = self._lat_q.decode_blocks(
                self._lat_codes[:, start:end], self._lat_scales[:, start:end]
            ).reshape(self._batch, s, self._kv_lora_rank)
            lat_out = mx.array(lat_hat).astype(dtype)
        else:
            assert self._lat_decoded is not None
            lat_out = self._lat_decoded[:, start:end, :].astype(dtype)

        if self._pe_q is not None and not self.cache_decoded:
            assert self._pe_codes is not None and self._pe_scales is not None
            pe_hat = self._pe_q.decode_blocks(
                self._pe_codes[:, :, start:end], self._pe_scales[:, :, start:end]
            ).reshape(self._batch, 1, s, self._rope_dim)
            pe_out = mx.array(pe_hat).astype(dtype)
        else:
            assert self._pe_decoded is not None
            pe_out = self._pe_decoded[:, :, start:end, :].astype(dtype)

        return lat_out, pe_out

    def memory_bytes(self) -> int:
        if self._static is not None:
            # Keep the legacy MLA/MHA compression metric normalized to BF16,
            # even for float32 debugging weights. Native KV reports actual
            # active payload, as before; neither counts spare capacity.
            return (self._static.memory_bytes() if self._native_metrics else
                    self._static.bf16_equivalent_bytes())
        if self._native is not None:
            return self._native.memory_bytes()
        if self.seq_len == 0:
            return 0
        lat_per_tok = (
            self._lat_blocks * self._lat_q.block_bytes
            if self._lat_q is not None
            else self._kv_lora_rank * 2
        )
        pe_per_tok = (
            self._pe_blocks * self._pe_q.block_bytes
            if self._pe_q is not None
            else self._rope_dim * 2
        )
        return self._batch * self.seq_len * (lat_per_tok + pe_per_tok)

    def bf16_equivalent_bytes(self) -> int:
        """Native quantization compares with dense MLA; legacy metrics compare with MHA."""
        if self._native is not None:
            return self._native.bf16_equivalent_bytes()
        if self._static is not None and self._native_metrics:
            return self._static.bf16_equivalent_bytes()
        if self.seq_len == 0:
            return 0
        per_tok = self._num_heads * (self._qk_nope_head_dim + self._rope_dim + self._v_head_dim) * 2
        return self._batch * self.seq_len * per_tok

    @property
    def compression_ratio(self) -> float:
        mem = self.memory_bytes()
        if mem == 0:
            return 1.0
        return self.bf16_equivalent_bytes() / mem


@dataclass
class DeepSeekV4Config:
    model_name: str = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    vocab_size: int = 129280
    hidden_size: int = 2048
    hc_count: int = 4
    hc_lowrank: int = 256
    num_hidden_layers: int = 32
    rms_norm_eps: float = 1e-6
    # MLA (Multi-Head Latent Attention)
    num_attention_heads: int = 16
    q_lora_rank: int = 512
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    rope_theta: float = 10000.0
    # Sparse MoE (256 routed experts + shared expert)
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 1024
    norm_topk_prob: bool = True
    routing_func: str = "sigmoid"  # "sigmoid" (DeepSeek-V3/V4) | "softmax"
    # External Engram N-gram lookup (reusing HayatePLETable)
    engram_layer_indices: list[int] = field(default_factory=lambda: [1])
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    engram_row_dim: int = 128
    engram_conv_kernel_size: int = 4
    eos_token_id: int = 1
    # Opt in to DSpark taps (layer inputs, in checkpoint projection order).
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_window_size: int = 128
    image_token_id: int | None = 129264
    video_token_id: int | None = None

    def to_ple_dict(self) -> dict:
        return {
            "ngram_size": self.ngram_size,
            "heads_per_ngram": self.heads_per_ngram,
            "ngram_vocab_size_base": self.ngram_vocab_size_base,
            "eos_token_id": self.eos_token_id,
        }


@dataclass
class MLAWeights:
    w_q_a: LinearWeight   # [q_lora_rank, hidden_size]
    q_a_norm: mx.array    # [q_lora_rank]
    w_q_b: LinearWeight   # [num_heads * (d_nope + d_rope), q_lora_rank]
    w_kv_a: LinearWeight  # [kv_lora_rank + d_rope, hidden_size]
    kv_a_norm: mx.array   # [kv_lora_rank]
    w_kv_b: LinearWeight  # [num_heads * (d_nope + d_v), kv_lora_rank]
    w_o: LinearWeight     # [hidden_size, num_heads * d_v]


@dataclass
class EngramWeights:
    multipliers: np.ndarray
    table: HayatePLETable | np.ndarray
    w_key: mx.array
    w_val: mx.array
    norm_key: mx.array
    norm_query: mx.array
    norm_conv: mx.array
    conv_w: mx.array  # [hc_count * hidden_size, 1, conv_k]


@dataclass
class DeepSeekV4LayerWeights:
    layer_idx: int
    attn_hc: HyperConnectionWeights
    mlp_hc: HyperConnectionWeights
    mla: MLAWeights
    g_w: mx.array
    sh_g: LinearWeight
    sh_u: LinearWeight
    sh_d: LinearWeight
    router_bias: mx.array | None = None
    engram: EngramWeights | None = None
    moe_bank: _MoEBank | None = None
    dense_exp_gu: mx.array | None = None
    dense_exp_dn: mx.array | None = None


@dataclass
class DeepSeekV4ModelWeights:
    config: DeepSeekV4Config
    embed_tokens: mx.array
    layers: list[DeepSeekV4LayerWeights]
    final_hc: HyperConnectionWeights
    lm_head: LinearWeight
    dtype: mx.Dtype = mx.bfloat16


@dataclass(frozen=True)
class _DeepSeekV4Snapshot:
    seq_len: int
    history_len: int
    engram_conv_states: dict[int, mx.array]
    mla_checkpoints: dict[int, tuple[int, mx.array | None, mx.array | None]]
    last_hidden: mx.array | None
    dspark_features: mx.array | None


@dataclass
class _SpeculativeAppend:
    started: bool = False
    trimmed: bool = False
    hidden_rows: mx.array | None = None
    feature_rows: mx.array | None = None
    engram_windows: dict[int, mx.array] = field(default_factory=dict)


@dataclass
class DeepSeekV4DecodeState:
    seq_len: int = 0
    token_history: list[int] = field(default_factory=list)
    engram_conv_states: dict[int, mx.array] = field(default_factory=dict)
    mla_caches: dict[int, MLAKVCache] = field(default_factory=dict)
    last_hidden: mx.array | None = None  # [1, 1, hc_count * hidden_size]
    dspark_features: mx.array | None = None  # [1, window, len(tap_ids) * hidden_size]
    _speculative: _SpeculativeAppend | None = field(default=None, init=False, repr=False, compare=False)

    def clone(self) -> "DeepSeekV4DecodeState":
        """Independent branch for prefix caching; unlike snapshot(), may outlive rewinds."""
        return DeepSeekV4DecodeState(
            seq_len=self.seq_len,
            token_history=list(self.token_history),
            engram_conv_states=dict(self.engram_conv_states),
            mla_caches={k: v.clone() for k, v in self.mla_caches.items()},
            last_hidden=self.last_hidden,
            dspark_features=self.dspark_features,
        )

    def _prefix_aux(self):
        return self.engram_conv_states.copy(), self.last_hidden, self.dspark_features

    def _rewind_prefix(self, length, aux):
        for cache in self.mla_caches.values():
            cache.truncate(length)
        self.seq_len = length
        del self.token_history[length:]
        conv, self.last_hidden, self.dspark_features = aux
        self.engram_conv_states = conv.copy()

    def snapshot(self) -> _DeepSeekV4Snapshot:
        """Checkpoint the append-only state before verification, without copying MLA rows."""
        return _DeepSeekV4Snapshot(
            self.seq_len, len(self.token_history), dict(self.engram_conv_states),
            {k: v._checkpoint() for k, v in self.mla_caches.items()},
            self.last_hidden, self.dspark_features,
        )

    def rollback(self, snapshot: _DeepSeekV4Snapshot) -> None:
        """Undo appends on this state only; snapshots cannot restore discarded branches."""
        for k, checkpoint in snapshot.mla_checkpoints.items():
            self.mla_caches[k]._rewind(checkpoint)
        self.seq_len = snapshot.seq_len
        del self.token_history[snapshot.history_len:]
        self.engram_conv_states = dict(snapshot.engram_conv_states)
        self.last_hidden = snapshot.last_hidden
        self.dspark_features = snapshot.dspark_features


@dataclass(frozen=True)
class _DeepSeekTreeBranch:
    owner: DeepSeekV4DecodeState
    baseline_len: int
    baseline_hidden: mx.array | None
    tokens: tuple[int, ...]
    chains: tuple[tuple[int, ...], ...]
    mla_rows: dict[int, tuple[mx.array, mx.array]]
    engram_tails: dict[int, mx.array]
    hidden_rows: mx.array
    feature_rows: mx.array | None


class DeepSeekV4Runtime(_MLXBatchRuntime[DeepSeekV4DecodeState]):
    """Stateful prefill + decode engine for DeepSeek-V4.1-Flash (MLA + Engram + 4-stream HC + MoE)."""

    def __init__(
        self,
        weights: DeepSeekV4ModelWeights,
        *,
        mla_quant: tuple[float | None, float | None] = (None, None),
        mla_block_size: int = 128,
        prefill_chunk_size: int | None = None,
        kv_bits: int | None = None,
        cache_decoded: bool = True,
        enable_prefetch: bool = True,
        use_mlphc_prefetch: bool = True,
        k_prefetch: int | None = None,
        vision_encoder: VisionEncoder | None = None,
        fuse_projections: bool = True,
        own_projection_weights: bool = False,
        compile_decode: bool = True,
    ):
        self.weights = weights
        self.vision_encoder = vision_encoder
        self._fuse_projections = fuse_projections
        self._projection_packs: dict[tuple[int, str], tuple[LinearWeight, LinearWeight, LinearWeight | None, int]] = {}
        self.cfg = weights.config
        self.compile_decode = bool(compile_decode)
        self._compiled_decode_layers: dict[int, tuple[tuple, Callable]] = {}
        d_rope = self.cfg.qk_rope_head_dim
        self._rope_inv_freq = mx.array(1.0 / (self.cfg.rope_theta ** (
            np.arange(0, d_rope, 2, dtype=np.float32) / float(d_rope)
        )))
        mx.eval(self._rope_inv_freq)
        self._ple_cfg = self.cfg.to_ple_dict()
        self.prefill_chunk_size = validate_prefill_chunk(prefill_chunk_size)
        self.kv_bits = validate_kv_bits(kv_bits)
        self._native_kv = kv_bits is not None
        self.mla_quant = mla_quant if kv_bits is None else (None, None)
        self.mla_block_size = int(mla_block_size)
        self.cache_decoded = bool(cache_decoded)
        self.enable_prefetch = bool(enable_prefetch)
        self.use_mlphc_prefetch = bool(use_mlphc_prefetch)
        self.k_prefetch = k_prefetch
        taps = self.cfg.dspark_target_layer_ids
        layer_ids = {layer.layer_idx for layer in weights.layers}
        if len(set(taps)) != len(taps) or not set(taps) <= layer_ids:
            raise ValueError("DSpark tap IDs must be unique target layer IDs")
        if taps and self.cfg.dspark_window_size < 1:
            raise ValueError("DSpark window size must be positive")
        if fuse_projections and own_projection_weights:
            for layer in weights.layers:
                self._own_projection_pair(layer, "mla_a", layer.mla, "w_q_a", "w_kv_a")
                self._own_projection_pair(layer, "shared", layer, "sh_g", "sh_u")
                mx.clear_cache()

        self.speculative_accepted = 0
        self.speculative_drafted = 0
        self.speculative_steps = 0
        self.speculative_tokens_emitted = 0
        self.speculative_target_forward_calls = 0
        self.speculative_target_tokens_committed = 0
        self.speculative_target_tokens_processed = 0
        self._total_decode_tokens: int = 0
        self._total_decode_seconds: float = 0.0
        self._total_prefill_tokens: int = 0
        self._total_prefill_seconds: float = 0.0
        self._last_kv_bytes: int = 0
        self._last_kv_bf16_bytes: int = 0

    def _own_projection_pair(self, layer, kind, owner, first_name, second_name):
        first, second = getattr(owner, first_name), getattr(owner, second_name)
        if not all(isinstance(w, (mx.array, QuantizedLinear)) for w in (first, second)):
            return  # Packed EXL3 slices already share an allocation.
        packed, (n, m) = fuse_linear_projections([first, second])
        if isinstance(packed, list):
            return
        eval_linear(packed)
        first, second = packed_linear_rows(packed, 0, n), packed_linear_rows(packed, n, n+m)
        setattr(owner, first_name, first)
        setattr(owner, second_name, second)
        self._projection_packs[layer.layer_idx, kind] = first, second, packed, n

    def _projection_pack(self, layer, kind, first, second):
        key = (layer.layer_idx, kind)
        cached = self._projection_packs.get(key)
        if cached is not None and (cached[0] is not first or cached[1] is not second):
            self._projection_packs.pop(key, None)
            cached = None
        if not self._fuse_projections or not all(
            isinstance(w, (mx.array, QuantizedLinear)) for w in (first, second)
        ):
            return None
        if cached is None:
            packed, widths = fuse_linear_projections([first, second])
            if isinstance(packed, list):
                packed = None
            else:
                eval_linear(packed)
            # Materialize before publishing for reuse on other serving threads.
            cached = first, second, packed, widths[0]
            self._projection_packs[key] = cached
        return cached

    def _project_pair(
        self, x: mx.array, layer: DeepSeekV4LayerWeights, kind: str,
        first: LinearWeight, second: LinearWeight,
    ) -> tuple[mx.array, mx.array]:
        if (self._fuse_projections and isinstance(first, _ProjectionSlice) and isinstance(second, _ProjectionSlice)
                and first.linear is second.linear):
            outputs = _linear(x, first.linear)
            return outputs[..., first.start:first.stop], outputs[..., second.start:second.stop]
        cached = self._projection_pack(layer, kind, first, second)
        if cached is None or cached[2] is None:
            return _linear(x, first), _linear(x, second)
        _, _, packed, first_width = cached
        y = _linear(x, packed)
        return y[..., :first_width], y[..., first_width:]

    @property
    def model_name(self) -> str:
        return self.cfg.model_name

    @property
    def vocab_size(self) -> int:
        return self.cfg.vocab_size

    @property
    def eos_token_id(self) -> int:
        return self.cfg.eos_token_id

    def close(self) -> None:
        self._compiled_decode_layers.clear()
        self._projection_packs.clear()
        with ExitStack() as cleanup:
            seen = set()

            def close_later(resource):
                if isinstance(resource, _ProjectionSlice):
                    resource = resource.linear
                close = getattr(resource, "close", None)
                if close is not None and id(resource) not in seen:
                    seen.add(id(resource))
                    cleanup.callback(close)

            close_later(self.weights.lm_head)
            for layer in self.weights.layers:
                for name in ("w_q_a", "w_q_b", "w_kv_a", "w_kv_b", "w_o"):
                    close_later(getattr(layer.mla, name))
                for proj in (layer.sh_g, layer.sh_u, layer.sh_d):
                    close_later(proj)
                close_later(layer.moe_bank)
                if layer.engram is not None:
                    close_later(layer.engram.table)

    def new_state(
        self,
        *,
        mla_quant: tuple[float | None, float | None] | str = "default",
        cache_decoded: bool | None = None,
    ) -> DeepSeekV4DecodeState:
        q_cfg = self.mla_quant if mla_quant == "default" else mla_quant
        lat_bpw, pe_bpw = q_cfg  # type: ignore[misc]
        cd = (self.cache_decoded and self.prefill_chunk_size is None) if cache_decoded is None else bool(cache_decoded)
        state = DeepSeekV4DecodeState()
        for layer in self.weights.layers:
            state.mla_caches[layer.layer_idx] = MLAKVCache(
                latent_bpw=lat_bpw,
                pe_bpw=pe_bpw,
                block_size=self.mla_block_size,
                cache_decoded=cd,
                num_heads=self.cfg.num_attention_heads,
                qk_nope_head_dim=self.cfg.qk_nope_head_dim,
                v_head_dim=self.cfg.v_head_dim,
                kv_bits=self.kv_bits,
                paged=self._native_kv,
            )
        return state

    def _update_kv_metrics(self, state: DeepSeekV4DecodeState) -> None:
        self._last_kv_bytes = sum(c.memory_bytes() for c in state.mla_caches.values())
        self._last_kv_bf16_bytes = sum(c.bf16_equivalent_bytes() for c in state.mla_caches.values())

    def _dspark_tail(self, previous: mx.array | None, rows: mx.array) -> mx.array:
        width = self.cfg.dspark_window_size
        if previous is not None and rows.shape[1] < width:
            rows = mx.concatenate([previous, rows], axis=1)
        return rows[:, -width:, :]

    @contextmanager
    def speculative_checkpoint(self, state: DeepSeekV4DecodeState) -> Iterator[Callable[[int], None]]:
        """Allow one batched step and commit just its anchor plus accepted tokens.

        ``trim(count)`` is single-use; zero discards the entire append. Exiting
        without a trim or with an exception restores the entry state, even if
        trim had already run. No accepted token needs a second forward pass.
        """
        if state._speculative is not None:
            raise RuntimeError("DeepSeek speculative checkpoints cannot be nested")
        baseline = state.snapshot()
        append = _SpeculativeAppend()
        state._speculative = append

        def trim(retained_token_count: int) -> None:
            if state._speculative is not append or append.trimmed or append.hidden_rows is None:
                raise RuntimeError("trim requires one completed, untrimmed speculative step")
            retained = index(retained_token_count)
            appended = state.seq_len - baseline.seq_len
            if not 0 <= retained <= appended:
                raise ValueError("retained_token_count is outside the speculative append")
            if retained == 0:
                state.rollback(baseline)
            elif retained < appended:
                state.seq_len = baseline.seq_len + retained
                del state.token_history[baseline.history_len + retained:]
                for layer_idx, cache in state.mla_caches.items():
                    cache.truncate(baseline.mla_checkpoints[layer_idx][0] + retained)
                state.last_hidden = append.hidden_rows[:, retained - 1:retained, :]
                for layer_idx, window in append.engram_windows.items():
                    pad_len = window.shape[1] - appended
                    state.engram_conv_states[layer_idx] = window[:, retained:retained + pad_len, :]
                if append.feature_rows is not None:
                    state.dspark_features = self._dspark_tail(
                        baseline.dspark_features, append.feature_rows[:, :retained, :],
                    )
            if retained != appended:
                self._update_kv_metrics(state)
            append.trimmed = True

        committed = False
        try:
            yield trim
            committed = append.trimmed
        finally:
            state._speculative = None
            if not committed:
                state.rollback(baseline)
                self._update_kv_metrics(state)

    def _run_engram(
        self,
        layer: DeepSeekV4LayerWeights,
        h: mx.array,
        new_ids: np.ndarray,
        state: DeepSeekV4DecodeState,
        *,
        chains: tuple[tuple[int, ...], ...] | None = None,
        conv_tails: dict[int, mx.array] | None = None,
    ) -> mx.array:
        eg = layer.engram
        assert eg is not None
        cfg = self.cfg
        s_new = len(new_ids)

        ctx_len = cfg.ngram_size - 1
        if chains is not None:
            ng_ids = tree_ngram_ids(new_ids, chains, state.token_history, self._ple_cfg,
                                    eg.multipliers, cfg.eos_token_id)
        elif ctx_len > 0:
            hist_tail = state.token_history[-ctx_len:] if state.token_history else []
            if len(hist_tail) < ctx_len:
                hist_tail = [cfg.eos_token_id] * (ctx_len - len(hist_tail)) + hist_tail
            window = np.concatenate(
                [np.array(hist_tail, dtype=np.int64), new_ids.astype(np.int64)]
            )
            ng_ids = compute_ple_ngram_ids(window, self._ple_cfg, eg.multipliers)[-s_new:]
        else:
            ng_ids = compute_ple_ngram_ids(new_ids, self._ple_cfg, eg.multipliers)

        gv, gv_norm = _ngram_activations(h, ng_ids, eg, cfg)

        conv_k = cfg.engram_conv_kernel_size
        dilation = cfg.ngram_size
        pad_len = (conv_k - 1) * dilation
        taps = None
        gv_pad = gv_norm
        if pad_len > 0:
            prev = state.engram_conv_states.get(layer.layer_idx)
            if prev is None:
                prev = mx.zeros((1, pad_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            if chains is not None:
                assert conv_tails is not None
                taps = tree_windows(prev, gv_norm, chains)
                conv_tails[layer.layer_idx] = taps[:, 1:, :]
            else:
                gv_pad = mx.concatenate([prev, gv_norm], axis=1)
                state.engram_conv_states[layer.layer_idx] = gv_pad[:, -pad_len:, :]
                if state._speculative is not None:
                    state._speculative.engram_windows[layer.layer_idx] = gv_pad

        c_acc = mx.zeros_like(gv_norm, dtype=mx.float32)
        for j in range(conv_k):
            start = j * dilation
            values = gv_pad[:, start:start + s_new, :] if taps is None else taps[None, :, start, :]
            c_acc = c_acc + (values.astype(mx.float32) * eg.conv_w[:, 0, j].astype(mx.float32))
        c_out = nn.silu(c_acc).astype(h.dtype)
        return (h + gv + c_out).astype(h.dtype)

    def _mla_inputs(self, layer: DeepSeekV4LayerWeights, h: mx.array, positions: mx.array):
        mla = layer.mla
        cfg = self.cfg
        eps = cfg.rms_norm_eps

        x_in, h_prev, inj_w = qwen4_gated_residual(
            h,
            layer.attn_hc.hc_norm,
            layer.attn_hc.w_down,
            layer.attn_hc.w_up,
            layer.attn_hc.w_inject,
            cfg.hc_count,
            cfg.hidden_size,
            eps,
        )
        s_new = int(x_in.shape[1])
        nh = cfg.num_attention_heads
        d_nope = cfg.qk_nope_head_dim
        d_rope = cfg.qk_rope_head_dim

        q_a, kv_a = self._project_pair(x_in, layer, "mla_a", mla.w_q_a, mla.w_kv_a)
        # Compressed query path
        if self._fuse_projections and s_new == 1 and isinstance(mla.w_q_b, mx.array):
            q = rmsnorm_gemv_bf16_metal(q_a, mla.q_a_norm, mla.w_q_b, eps=eps, add_one=True)
        elif self._fuse_projections and s_new == 1 and isinstance(mla.w_q_b, QuantizedLinear):
            q = rmsnorm_qmm_affine_metal(q_a, mla.q_a_norm, mla.w_q_b, eps=eps, add_one=True)
        else:
            q = _linear(qwen4_rmsnorm(q_a, mla.q_a_norm, eps=eps), mla.w_q_b)
        q = q.reshape(1, s_new, nh, d_nope + d_rope).transpose(0, 2, 1, 3)
        q_pe = _apply_rope_single(q[..., d_nope:], positions, self._rope_inv_freq)
        q_full = mx.concatenate([q[..., :d_nope], q_pe], axis=-1)

        # Compressed KV latent + shared RoPE key path
        c_kv = qwen4_rmsnorm(kv_a[..., : cfg.kv_lora_rank], mla.kv_a_norm, eps=eps)
        k_pe = kv_a[..., cfg.kv_lora_rank :].reshape(1, s_new, 1, d_rope).transpose(0, 2, 1, 3)
        k_pe = _apply_rope_single(k_pe, positions, self._rope_inv_freq)
        return q_full, c_kv, k_pe, h_prev, inj_w

    def _mla_project_kv(self, layer, latent, pe):
        cfg = self.cfg
        nh, d_nope = cfg.num_attention_heads, cfg.qk_nope_head_dim
        width = latent.shape[1]
        kv_b = _linear(latent, layer.mla.w_kv_b).reshape(
            1, width, nh, d_nope + cfg.v_head_dim,
        ).transpose(0, 2, 1, 3)
        pe = mx.broadcast_to(pe, (1, nh, width, cfg.qk_rope_head_dim))
        return mx.concatenate([kv_b[..., :d_nope], pe], axis=-1), kv_b[..., d_nope:]

    def _mla_output(self, layer, attn, h_prev, inj_w):
        cfg = self.cfg
        s_new = attn.shape[2]
        attn_out = _linear(attn.transpose(0, 2, 1, 3).reshape(
            1, s_new, cfg.num_attention_heads * cfg.v_head_dim,
        ), layer.mla.w_o)
        inj = (attn_out[:, :, None, :] * inj_w[:, :, :, None]).reshape(1, s_new, -1)
        return (h_prev + inj).astype(self.weights.dtype)

    def _run_mla(self, layer, h, state):
        cfg, mla = self.cfg, layer.mla
        s_new = h.shape[1]
        positions = mx.arange(state.seq_len, state.seq_len + s_new, dtype=mx.int32)
        q_full, c_kv, k_pe, h_prev, inj_w = self._mla_inputs(layer, h, positions)
        cache = state.mla_caches[layer.layer_idx]
        cache.append(c_kv, k_pe)

        nh, d_nope, d_v = cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim
        scale = (d_nope + cfg.qk_rope_head_dim) ** -0.5
        if cache.kv_bits is not None and isinstance(mla.w_kv_b, mx.array):
            # Absorb W_K into Q and apply W_V after attention. Neither the
            # latent nor the shared rotary key is expanded across cache rows.
            assert cache._native is not None
            w = mla.w_kv_b.reshape(nh, d_nope + d_v, cfg.kv_lora_rank)
            q_latent = q_full[..., :d_nope].astype(mx.float32) @ w[:, :d_nope, :].astype(mx.float32)
            latent = cache._native.latent_attention(q_latent, q_full[..., d_nope:], scale=scale)
            attn = (latent @ w[:, d_nope:, :].astype(mx.float32).swapaxes(-1, -2)).astype(q_full.dtype)
        elif self.prefill_chunk_size is not None or cache._native is not None:
            # Opaque packed projections cannot be transposed: expand just one
            # tile of the latent into K/V, never the entire active prefix.
            attn = tiled_attention(q_full, cache.seq_len, scale,
                                   lambda a, b: self._mla_project_kv(layer, *cache._tile(a, b, c_kv.dtype)))
        else:
            k_full, v_full = self._mla_project_kv(layer, *cache.get_kv(c_kv.dtype))
            attn = mx.fast.scaled_dot_product_attention(
                q_full, k_full, v_full, scale=scale, mask=None if s_new == 1 else "causal",
            )
        return self._mla_output(layer, attn, h_prev, inj_w)

    def _static_decode_layer(self, layer, h, latent, pe, pos):
        q, c_new, pe_new, h_prev, inj_w = self._mla_inputs(layer, h, pos)
        latent = static_kv_write(latent, c_new[:, None], pos)
        pe = static_kv_write(pe, pe_new, pos)
        k, v = self._mla_project_kv(layer, latent[:, 0], pe)
        scale = (self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim) ** -0.5
        attn = static_kv_attention(q, k, v, pos, scale=scale)
        h = self._mla_output(layer, attn, h_prev, inj_w)
        return self._run_moe(layer, h), latent, pe

    @staticmethod
    def _layer_projections(layer):
        mla = layer.mla
        return (mla.w_q_a, mla.w_q_b, mla.w_kv_a, mla.w_kv_b, mla.w_o, layer.sh_g, layer.sh_u, layer.sh_d)

    @staticmethod
    def _projection_on_device(w):
        if isinstance(w, mx.array) or type(w) is QuantizedLinear:
            return True
        if type(w) is _ProjectionSlice:
            return DeepSeekV4Runtime._projection_on_device(w.linear)
        from .deepseek_loader import EXL3LinearAdapter
        return type(w) is EXL3LinearAdapter and not w.requires_host_dispatch

    @staticmethod
    def _bank_on_device(bank):
        if bank is None:
            return True
        if hasattr(bank, "prefetch_before_attention") or getattr(bank, "requires_host_dispatch", False):
            return False
        if type(bank) is HadamardGPTQMoE:
            return True
        from .deepseek_loader import EXL3MoEBank
        return type(bank) is EXL3MoEBank

    @staticmethod
    def _projection_dtype(w, input_dtype):
        if type(w) is _ProjectionSlice:
            return DeepSeekV4Runtime._projection_dtype(w.linear, input_dtype)
        if isinstance(w, mx.array):
            return w.dtype
        if type(w) is QuantizedLinear:
            return mx.result_type(input_dtype, w.scales.dtype, w.biases.dtype)
        return input_dtype  # known on-device EXL3 preserves its activation dtype

    def _run_static_decode_layer(self, layer, h, cache, offset, pos):
        store = cache._static
        assert store is not None
        cfg, mla = self.cfg, layer.mla
        dtype = self._projection_dtype(mla.w_kv_a, h.dtype)
        end = offset + 1
        latent, pe = store.prepare((1, 1, 1, cfg.kv_lora_rank), (1, 1, 1, cfg.qk_rope_head_dim),
                                   dtype, dtype, end)
        def warm_packs():
            # Prepare any lazy concatenation before tracing the device graph.
            self._projection_pack(layer, "mla_a", mla.w_q_a, mla.w_kv_a)
            self._projection_pack(layer, "shared", layer.sh_g, layer.sh_u)

        if self.compile_decode and layer.engram is None and self._bank_on_device(layer.moe_bank):
            signature = (self._fuse_projections, _metal_ready(), cfg.routing_func, cfg.norm_topk_prob,
                         cfg.num_experts_per_tok, cfg.rms_norm_eps, *map(id, (
                *vars(mla).values(), layer.sh_g, layer.sh_u, layer.sh_d,
                *vars(layer.attn_hc).values(), *vars(layer.mlp_hc).values(),
                layer.g_w, layer.router_bias, layer.moe_bank, layer.dense_exp_gu, layer.dense_exp_dn,
            )))
            compiled = self._compiled_decode_layers.get(layer.layer_idx)
            if compiled is None or compiled[0] != signature:
                warm_packs()
                owner = ref(self)  # Do not keep the runtime alive through the compiled closure.

                def decode(hidden, lat_buf, pe_buf, position):
                    return owner()._static_decode_layer(layer, hidden, lat_buf, pe_buf, position)

                compiled = (signature, mx.compile(decode))
                self._compiled_decode_layers[layer.layer_idx] = compiled
            h, latent, pe = compiled[1](h, latent, pe, pos)
        else:
            warm_packs()
            h, latent, pe = self._static_decode_layer(layer, h, latent, pe, pos)
        cache._accept_static(latent, pe, end)
        return h

    def _run_moe(self, layer: DeepSeekV4LayerWeights, h: mx.array, *, continuous=False) -> mx.array:
        cfg = self.cfg
        eps = cfg.rms_norm_eps

        x_in, h_prev, inj_w = qwen4_gated_residual(
            h,
            layer.mlp_hc.hc_norm,
            layer.mlp_hc.w_down,
            layer.mlp_hc.w_up,
            layer.mlp_hc.w_inject,
            cfg.hc_count,
            cfg.hidden_size,
            eps,
        )
        s_new = int(x_in.shape[1])
        xf = x_in.reshape(s_new, cfg.hidden_size)

        # Shared expert (DeepSeek SwiGLU shared MLP; accepts dense or EXL3 callable)
        cached = self._projection_packs.get((layer.layer_idx, "shared"))
        if (s_new == 1 and self._fuse_projections and cached is not None
                and cached[0] is layer.sh_g and cached[1] is layer.sh_u
                and isinstance(cached[2], QuantizedLinear) and isinstance(layer.sh_d, QuantizedLinear)
                and cached[2].out_features == 2 * cached[3] and layer.sh_d.in_features == cached[3] <= 2048):
            shared = fused_moe_in_sram_affine_metal(xf, cached[2], layer.sh_d, round_silu=True)
        else:
            sh_gate, sh_up = self._project_pair(xf, layer, "shared", layer.sh_g, layer.sh_u)
            shared = _linear(nn.silu(sh_gate) * sh_up, layer.sh_d)
        sh_out = shared.astype(mx.float32)

        # Router (DeepSeek sigmoid + optional aux-loss-free bias OR softmax)
        r_logits = xf.astype(mx.float32) @ layer.g_w.astype(mx.float32).T
        if cfg.routing_func == "sigmoid":
            scores = mx.sigmoid(r_logits)
            sel_scores = scores + layer.router_bias[None, :] if layer.router_bias is not None else scores
        else:
            scores = mx.softmax(r_logits, axis=-1)
            sel_scores = scores

        top_k = cfg.num_experts_per_tok
        top_idx = mx.argpartition(-sel_scores, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.int32)
        top_w = mx.take_along_axis(scores, top_idx, axis=-1)
        if cfg.norm_topk_prob:
            top_w = top_w / mx.maximum(mx.sum(top_w, axis=-1, keepdims=True), 1e-12)

        if layer.moe_bank is not None:
            bank = layer.moe_bank
            forward = getattr(bank, "forward_batch_moe", bank.forward_moe) if continuous else bank.forward_moe
            routed_out = forward(xf, top_idx, top_w)
        else:
            assert layer.dense_exp_gu is not None and layer.dense_exp_dn is not None
            exp_gu_t = layer.dense_exp_gu.swapaxes(-1, -2)
            exp_dn_t = layer.dense_exp_dn.swapaxes(-1, -2)
            flat_e = top_idx.reshape(-1)
            order = mx.argsort(flat_e)
            sorted_e = flat_e[order]
            tok_of = order // top_k
            ws_sorted = top_w.reshape(-1)[order][:, None]
            zs = xf[tok_of][:, None, :]
            gu = mx.gather_mm(zs, exp_gu_t, rhs_indices=sorted_e, sorted_indices=True).squeeze(1)
            d_mid = gu.shape[-1] // 2
            hid = (
                nn.silu(gu[:, :d_mid].astype(mx.float32)) * gu[:, d_mid:].astype(mx.float32)
            ).astype(x_in.dtype)[:, None, :]
            y_e = (
                mx.gather_mm(hid, exp_dn_t, rhs_indices=sorted_e, sorted_indices=True)
                .squeeze(1)
                .astype(mx.float32)
                * ws_sorted
            )
            if continuous:
                routed_out = mx.sum(y_e[mx.argsort(order)].reshape(s_new, top_k, cfg.hidden_size), axis=1)
            else:
                routed_out = mx.zeros((s_new, cfg.hidden_size), dtype=mx.float32).at[tok_of].add(y_e)

        moe_out = (routed_out + sh_out).astype(x_in.dtype)[None, :, :]
        inj = (moe_out[:, :, None, :] * inj_w[:, :, :, None]).reshape(1, s_new, -1)
        return (h_prev + inj).astype(self.weights.dtype)

    def _generation_embedding(self, ids: mx.array) -> mx.array:
        return self.weights.embed_tokens[ids]

    def _can_pipeline(self, state: DeepSeekV4DecodeState) -> bool:
        if any(c.latent_bpw is not None or c.pe_bpw is not None for c in state.mla_caches.values()):
            return False
        # A foreign callable (notably Vulkan EXL3) may synchronously read the
        # activations on the host. Only known-device projections pipeline.
        return self._projection_on_device(self.weights.lm_head) and all(
            layer.engram is None and not hasattr(layer.moe_bank, "prefetch_before_attention")
            and (layer.moe_bank is None or not getattr(layer.moe_bank, "requires_host_dispatch",
                                                       not isinstance(layer.moe_bank, HadamardGPTQMoE)))
            and all(self._projection_on_device(w) for w in self._layer_projections(layer))
            for layer in self.weights.layers
        )

    def step(
        self, input_ids: list[int] | np.ndarray | mx.array, state: DeepSeekV4DecodeState, *,
        inputs_embeds: mx.array | None = None, evaluate: bool = True, last_only: bool = False,
        return_hidden: bool = False, _skip_logits: bool = False,
        _greedy_head: bool = False,
    ) -> mx.array:
        """Append tokens and return logits or the final collapsed hidden rows."""
        append = state._speculative
        if append is not None:
            if return_hidden:
                raise ValueError("return_hidden is not supported during speculative verification")
            if append.started:
                raise RuntimeError("A DeepSeek speculative checkpoint allows only one step")
            append.started = True
            evaluate = True  # a successful speculative step must be evaluated before commit
        device_id = isinstance(input_ids, mx.array)
        needs_ids = (
            not device_id or append is not None or any(layer.engram is not None for layer in self.weights.layers)
        )
        ids_np = np.asarray(input_ids, dtype=np.int64).reshape(-1) if needs_ids else None
        s_new = len(ids_np) if ids_np is not None else input_ids.size
        if s_new == 0:
            raise ValueError("input_ids must be non-empty")

        e = inputs_embeds
        if e is None:
            ids = input_ids.reshape(-1) if device_id else mx.array(ids_np.astype(np.int32))
            e = self._generation_embedding(ids)
        elif e.shape != (s_new, self.cfg.hidden_size):
            raise ValueError("inputs_embeds must have shape [tokens, hidden_size]")
        h = mx.concatenate([e] * self.cfg.hc_count, axis=-1)[None, :, :].astype(self.weights.dtype)

        tap_ids = self.cfg.dspark_target_layer_ids
        taps: dict[int, mx.array] = {}
        # Single-row decode uses a dynamic position, never a closed-over Python
        # integer. A one-row tail of chunked prefill still uses tiled attention.
        pos = (mx.array([state.seq_len], dtype=mx.int32)
               if s_new == 1 and not (last_only and self.prefill_chunk_size is not None) else None)
        for layer in self.weights.layers:
            if layer.engram is not None:
                assert ids_np is not None
                h = self._run_engram(layer, h, ids_np, state)
            if layer.layer_idx in tap_ids:
                # A partially accepted block may retain rows outside the final
                # DSpark window, so keep its full tap inputs until trim.
                tail = h if append is not None else h[:, -self.cfg.dspark_window_size:, :]
                taps[layer.layer_idx] = mx.mean(
                    tail.reshape(1, tail.shape[1], self.cfg.hc_count, self.cfg.hidden_size), axis=2,
                )

            self._prefetch_layer(layer, h)
            cache = state.mla_caches[layer.layer_idx]
            if pos is not None and cache._static is not None and all(
                self._projection_on_device(w) for w in self._layer_projections(layer)
            ):
                h = self._run_static_decode_layer(layer, h, cache, state.seq_len, pos)
            else:
                h = self._run_mla(layer, h, state)
                h = self._run_moe(layer, h)
            if evaluate and hasattr(layer.moe_bank, "prefetch_before_attention"):
                mx.eval(h)

        state.last_hidden = h[:, -1:, :]
        if tap_ids:
            features = mx.concatenate([taps[t] for t in tap_ids], axis=-1)
            state.dspark_features = self._dspark_tail(state.dspark_features, features)
            if append is not None:
                append.feature_rows = features
        if ids_np is not None:
            state.token_history.extend(int(t) for t in ids_np)
        state.seq_len += s_new

        self._update_kv_metrics(state)

        if _skip_logits:
            ready = [state.last_hidden, *state.engram_conv_states.values()]
            if state.dspark_features is not None:
                ready.append(state.dspark_features)
            mx.eval(*ready)
            return state.last_hidden

        collapsed = qwen4_gated_residual(
            state.last_hidden if last_only or _greedy_head else h,
            self.weights.final_hc.hc_norm,
            self.weights.final_hc.w_down,
            self.weights.final_hc.w_up,
            None,
            self.cfg.hc_count,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
        )
        if return_hidden:
            logits = collapsed
        elif _greedy_head:
            logits = lm_head_argmax_bf16_metal(collapsed.astype(mx.bfloat16), self.weights.lm_head,
                                               round_output=True).reshape(1, 1)
        else:
            logits = _linear(collapsed, self.weights.lm_head).astype(mx.float32)
        if evaluate:
            ready = [logits, state.last_hidden]
            if state.dspark_features is not None:
                ready.append(state.dspark_features)
            mx.eval(*ready)
        elif state.dspark_features is not None:
            # Keep the draft feature cache materialized and bounded even when
            # sampling only one scalar (or a cascade keeps hitting prompt lookup).
            logits = mx.depends(logits, [state.dspark_features])
        if append is not None:
            append.hidden_rows = h
        return logits

    def supports_tree(self, state: DeepSeekV4DecodeState) -> bool:
        """Only uncompressed MLA currently supports independent speculative rows."""
        return all(cache._static is not None for cache in state.mla_caches.values())

    def _tree_mla_attention(self, layer, cache, q, latent, pe, branch_mask):
        # Online softmax across existing prefix tiles, then the small node
        # tile. No prefix is cloned, re-written, or concatenated with nodes.
        scale = (self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim) ** -0.5
        qf = q.astype(mx.float32)
        max_prev = sum_prev = out_prev = None

        def accumulate(k, v, mask=None):
            nonlocal max_prev, sum_prev, out_prev
            scores = (qf @ k.astype(mx.float32).swapaxes(-1, -2)) * scale
            if mask is not None:
                scores = mx.where(mask, scores, -float("inf"))
            largest = mx.max(scores, axis=-1, keepdims=True)
            if max_prev is not None:
                largest = mx.maximum(max_prev, largest)
            p = mx.exp(scores - largest)
            total, value = mx.sum(p, axis=-1, keepdims=True), p @ v.astype(mx.float32)
            if max_prev is not None:
                fade = mx.exp(max_prev - largest)
                total, value = total + sum_prev * fade, value + out_prev * fade
            max_prev, sum_prev, out_prev = largest, total, value

        for start in range(0, cache.seq_len, _kv_cache.PAGE_SIZE):
            end = min(start + _kv_cache.PAGE_SIZE, cache.seq_len)
            accumulate(*self._mla_project_kv(layer, *cache._tile(start, end, latent.dtype)))
            if cache.seq_len > _kv_cache.PAGE_SIZE:
                mx.eval(max_prev, sum_prev, out_prev)

        k, v = self._mla_project_kv(layer, latent, pe)
        if max_prev is None:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=branch_mask)
        accumulate(k, v, branch_mask)
        return (out_prev / sum_prev).astype(mx.result_type(q, k, v))

    def forward_tree(
        self, tree: CandidateTree, state: DeepSeekV4DecodeState,
    ) -> tuple[mx.array, _DeepSeekTreeBranch]:
        """Run each node once with its own ancestry, without modifying the prefix state."""
        if not self.supports_tree(state):
            raise NotImplementedError("DeepSeek tree verification requires uncompressed MLA KV")
        if state._speculative is not None:
            raise RuntimeError("DeepSeek tree verification cannot run inside a linear speculative checkpoint")
        tokens = tuple(int(t) for t in tree.tokens)
        ids = np.asarray(tokens, dtype=np.int64)
        if not ids.size or ((ids < 0) | (ids >= self.vocab_size)).any():
            raise ValueError("DeepSeek tree requires nonempty in-vocabulary token IDs")
        chains = tuple(tuple(tree.parent_chain(i)) for i in range(len(tokens)))
        positions = state.seq_len + mx.array(tree.position_offsets, dtype=mx.int32)
        branch_mask = mx.array(tree.attention_mask(0), dtype=mx.bool_)
        e = self._generation_embedding(mx.array(ids.astype(np.int32)))
        h = mx.concatenate([e] * self.cfg.hc_count, axis=-1)[None, :, :].astype(self.weights.dtype)
        tap_ids = self.cfg.dspark_target_layer_ids
        taps: dict[int, mx.array] = {}
        conv_tails: dict[int, mx.array] = {}
        mla_rows: dict[int, tuple[mx.array, mx.array]] = {}
        for layer in self.weights.layers:
            lid = layer.layer_idx
            if layer.engram is not None:
                h = self._run_engram(layer, h, ids, state, chains=chains, conv_tails=conv_tails)
            if lid in tap_ids:
                taps[lid] = mx.mean(h.reshape(1, len(tokens), self.cfg.hc_count, self.cfg.hidden_size), axis=2)
            q, latent, pe, h_prev, inj_w = self._mla_inputs(layer, h, positions)
            mla_rows[lid] = latent, pe
            attn = self._tree_mla_attention(layer, state.mla_caches[lid], q, latent, pe, branch_mask)
            h = self._run_moe(layer, self._mla_output(layer, attn, h_prev, inj_w))
        features = mx.concatenate([taps[t] for t in tap_ids], axis=-1) if tap_ids else None
        collapsed = qwen4_gated_residual(
            h, self.weights.final_hc.hc_norm, self.weights.final_hc.w_down, self.weights.final_hc.w_up,
            None, self.cfg.hc_count, self.cfg.hidden_size, self.cfg.rms_norm_eps,
        )
        logits = _linear(collapsed, self.weights.lm_head).astype(mx.float32)
        mx.eval(logits)
        return logits, _DeepSeekTreeBranch(state, state.seq_len, state.last_hidden, tokens, chains,
                                          mla_rows, conv_tails, h, features)

    def commit_tree(self, state: DeepSeekV4DecodeState, branch: _DeepSeekTreeBranch,
                    accepted_node: int | None) -> None:
        """Append only the selected ancestry; rejecting needs no cache operation."""
        if accepted_node is None:
            return
        if (branch.owner is not state or state._speculative is not None or state.seq_len != branch.baseline_len
                or state.last_hidden is not branch.baseline_hidden):
            raise ValueError("DeepSeek tree branch does not match the current prefix state")
        node = index(accepted_node)
        if not 0 <= node < len(branch.tokens):
            raise ValueError("DeepSeek accepted node is outside the tree")
        chain = branch.chains[node]
        path = mx.array(chain, dtype=mx.int32)
        for lid, (latent, pe) in branch.mla_rows.items():
            state.mla_caches[lid].append(mx.take(latent, path, axis=1), mx.take(pe, path, axis=2))
        for lid, tails in branch.engram_tails.items():
            state.engram_conv_states[lid] = tails[node:node + 1]
        if branch.feature_rows is not None:
            rows = mx.take(branch.feature_rows, path, axis=1)
            state.dspark_features = self._dspark_tail(state.dspark_features, rows)
        state.last_hidden = branch.hidden_rows[:, node:node + 1, :]
        state.token_history.extend(branch.tokens[i] for i in chain)
        state.seq_len += len(chain)
        self._update_kv_metrics(state)

    def _prefetch_layer(self, layer, h):
        bank = layer.moe_bank
        if not self.enable_prefetch or not hasattr(bank, "prefetch_before_attention"):
            return
        pr = bank.pre_router
        if self.use_mlphc_prefetch and pr is not None and pr.level == 0:
            cfg, hc = self.cfg, layer.mlp_hc
            x = qwen4_gated_residual(h, hc.hc_norm, hc.w_down, hc.w_up, None,
                                     cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps)
            kp = min(int(self.k_prefetch) if self.k_prefetch is not None else cfg.num_experts_per_tok + 2,
                     cfg.num_experts)
            scores = x[0].astype(mx.float32) @ layer.g_w.astype(mx.float32).T
            scores = scores[0] if h.shape[1] == 1 else mx.max(scores, axis=0)
            bank.prefetch_expert_ids(mx.argpartition(-scores, kth=kp - 1)[:kp].tolist())
        else:
            bank.prefetch_before_attention(h, k_prefetch=self.k_prefetch)

    def _batch_engram(self, layer, h, ids, states, ready):
        cfg, eg, lid = self.cfg, layer.engram, layer.layer_idx
        rows = _batch_ngram_ids(ids, states, self._ple_cfg, eg.multipliers, cfg.eos_token_id)
        gv, normed = _ngram_activations(h, rows, eg, cfg)
        width = (cfg.engram_conv_kernel_size - 1) * cfg.ngram_size
        windows = _batch_conv_window(normed, [s.engram_conv_states.get(lid) for s in states], width)
        if width:
            for i, state in enumerate(states):
                state.engram_conv_states[lid] = windows[i:i+1, 1:]
                ready.append(state.engram_conv_states[lid])
        accum = mx.zeros_like(gv, dtype=mx.float32)
        for j in range(cfg.engram_conv_kernel_size):
            accum = accum + windows[:, j * cfg.ngram_size][None].astype(mx.float32) * eg.conv_w[:, 0, j].astype(mx.float32)
        return (h + gv + nn.silu(accum).astype(h.dtype)).astype(h.dtype)

    def _batch_mla_attention(self, layer, q, caches, dtype):
        cfg, mla = self.cfg, layer.mla
        nope, vd = cfg.qk_nope_head_dim, cfg.v_head_dim
        scale = (nope + cfg.qk_rope_head_dim) ** -0.5
        if isinstance(mla.w_kv_b, mx.array) and all(c.kv_bits is not None for c in caches):
            # Same absorbed MLA path as single decode: W_K and W_V now take
            # all B queries, while quantized pages remain request-local.
            w = mla.w_kv_b.reshape(cfg.num_attention_heads, nope + vd, cfg.kv_lora_rank).astype(mx.float32)
            q_latent = q[..., :nope].astype(mx.float32) @ w[:, :nope]
            values = mx.concatenate([c._native.latent_attention(q_latent[:, :, i:i+1], q[:, :, i:i+1, nope:],
                                                                 scale=scale) for i, c in enumerate(caches)], axis=2)
            return (values @ w[:, nope:].swapaxes(-1, -2)).astype(q.dtype)

        # Packed/legacy MLA expands one bounded wave of cache rows at a time.
        # Concatenate *only valid* latent rows before W_KV_B and split again
        # before attention. This shares the weight across lanes without padding
        # or allocating a B x max_context expanded cache.
        page = _kv_cache.PAGE_SIZE
        lengths = [c.seq_len for c in caches]
        results = [None] * len(caches)
        running = [None] * len(caches)
        for start in range(0, max(lengths), page):
            tiles = [(i, min(page, length - start), caches[i]._tile(start, min(start + page, length), dtype))
                     for i, length in enumerate(lengths) if length > start]
            k, v = self._mla_project_kv(layer, mx.concatenate([tile[0] for _, _, tile in tiles], axis=1),
                                       mx.concatenate([tile[1] for _, _, tile in tiles], axis=2))
            offset = 0
            ready = []
            for i, width, _ in tiles:
                row = slice(offset, offset + width)
                qi, ki, vi = q[:, :, i:i+1], k[:, :, row], v[:, :, row]
                offset += width
                if lengths[i] <= page:
                    results[i] = mx.fast.scaled_dot_product_attention(qi, ki, vi, scale=scale)
                    ready.append(results[i])
                    continue
                scores = (qi.astype(mx.float32) @ ki.astype(mx.float32).swapaxes(-1, -2)) * scale
                high = mx.max(scores, axis=-1, keepdims=True)
                prev = running[i]
                if prev is not None:
                    high = mx.maximum(high, prev[0])
                probs = mx.exp(scores - high)
                total, value = mx.sum(probs, axis=-1, keepdims=True), probs @ vi.astype(mx.float32)
                if prev is not None:
                    fade = mx.exp(prev[0] - high)
                    total, value = total + prev[1] * fade, value + prev[2] * fade
                running[i] = high, total, value
                ready.extend(running[i])
            if max(lengths) > page:
                mx.eval(*ready)
        for i, partial in enumerate(running):
            if partial is not None:
                _, total, value = partial
                results[i] = (value / total).astype(q.dtype)
        return mx.concatenate(results, axis=2)

    def _step_batch(self, ids, states):
        if any(state._speculative is not None for state in states):
            raise ValueError("Cannot batch an open DeepSeek speculative checkpoint")
        cfg = self.cfg
        positions = mx.array([s.seq_len for s in states], dtype=mx.int32)
        e = self._generation_embedding(mx.array(ids, dtype=mx.int32))
        h = mx.concatenate([e] * cfg.hc_count, axis=-1)[None].astype(self.weights.dtype)
        ready, taps = [], {}
        for layer in self.weights.layers:
            lid = layer.layer_idx
            if layer.engram is not None:
                h = self._batch_engram(layer, h, ids, states, ready)
            if lid in cfg.dspark_target_layer_ids:
                taps[lid] = mx.mean(h.reshape(1, len(ids), cfg.hc_count, cfg.hidden_size), axis=2)
            self._prefetch_layer(layer, h)
            q, latent, pe, prev, inj = self._mla_inputs(layer, h, positions)
            caches = [state.mla_caches[lid] for state in states]
            for i, cache in enumerate(caches):
                cache.append(latent[:, i:i+1], pe[:, :, i:i+1])
            attn = self._batch_mla_attention(layer, q, caches, latent.dtype)
            h = self._run_moe(layer, self._mla_output(layer, attn, prev, inj), continuous=True)
            if hasattr(layer.moe_bank, "prefetch_before_attention"):
                mx.eval(h)
        features = mx.concatenate([taps[t] for t in cfg.dspark_target_layer_ids], axis=-1) if taps else None
        for i, (token, state) in enumerate(zip(ids, states)):
            state.last_hidden = h[:, i:i+1]
            ready.append(state.last_hidden)
            if features is not None:
                state.dspark_features = self._dspark_tail(state.dspark_features, features[:, i:i+1])
                ready.append(state.dspark_features)
            state.token_history.append(token)
            state.seq_len += 1
        self._update_kv_metrics(states[-1])
        hc = self.weights.final_hc
        collapsed = qwen4_gated_residual(h, hc.hc_norm, hc.w_down, hc.w_up, None,
                                        cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps)
        return mx.depends(_linear(collapsed, self.weights.lm_head)[0].astype(mx.float32), ready)

    def prefill(self, input_ids: np.ndarray | list[int], state: DeepSeekV4DecodeState) -> np.ndarray:
        ids_np = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        return np.asarray(self._prefill_logits(ids_np, state, time.perf_counter()), dtype=np.float32)

    def prefill_multimodal(
        self,
        input_ids: np.ndarray | list[int],
        state: DeepSeekV4DecodeState,
        *,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
    ) -> np.ndarray:
        """Replace placeholder embeddings while preserving the original IDs for Engram.

        The DeepSeek language stack still uses ordinary 1D text RoPE; the grid
        belongs to the vision encoder, not to the MLA text position mask.
        """
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        media = (
            ("image", self.cfg.image_token_id, pixel_values, image_grid_thw),
            ("video", self.cfg.video_token_id, pixel_values_videos, video_grid_thw),
        )
        active = []
        for name, token_id, pixels, grid in media:
            if token_id is None and (pixels is not None or grid is not None):
                raise ValueError(f"DeepSeek has no configured {name} placeholder ID")
            indices = np.flatnonzero(ids == token_id)
            if pixels is None and grid is None and not len(indices):
                continue
            if pixels is None or grid is None or not len(indices):
                raise ValueError(f"{name} pixels, grid and placeholder tokens must be provided together")
            grid = np.asarray(grid)
            if grid.shape == (3,):
                grid = grid[None, :]
            if grid.ndim != 2 or grid.shape[1] != 3 or not grid.size or grid.dtype.kind not in "iu" or (grid <= 0).any():
                raise ValueError(f"{name}_grid_thw must be a non-empty array of positive integer (T, H, W) rows")
            active.append((name, indices, pixels, grid))
        if not active:
            return self.prefill(ids, state)
        if self.vision_encoder is None:
            raise ValueError("DeepSeek runtime has no vision encoder")
        if self.cfg.image_token_id == self.cfg.video_token_id:
            raise ValueError("DeepSeek image and video placeholder IDs must differ")
        if ((ids < 0) | (ids >= self.cfg.vocab_size)).any():
            raise ValueError("Multimodal input_ids contain IDs outside the vocabulary")

        t0 = time.perf_counter()
        encoded = []
        for name, indices, pixels, grid in active:
            encoder = self.vision_encoder
            if name == "image":
                # Native V4.1 fills its whole image span, including learned
                # start, row-newline and end vectors, not just patch features.
                encoder = getattr(encoder, "encode_image_blocks", encoder)
            features = encoder(pixels, grid)
            expected = (len(indices), self.cfg.hidden_size)
            if features.shape != expected:
                raise ValueError(f"{name} encoder output shape {features.shape} does not match {expected}")
            features = mx.array(features)
            mx.eval(features)
            encoded.append((indices, features))
        logits = self._prefill_logits(ids, state, t0, media=encoded)
        return np.asarray(logits, dtype=np.float32)

    def decode_token(self, token_id: int, state: DeepSeekV4DecodeState) -> np.ndarray:
        t0 = time.perf_counter()
        logits = self.step(np.array([int(token_id)], dtype=np.int64), state)
        dt = time.perf_counter() - t0
        self._total_decode_tokens += 1
        self._total_decode_seconds += dt
        return np.asarray(logits[0, -1], dtype=np.float32)

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        prefix_cache=None,
        cache_split_prefix_len: int | None = None,
    ) -> Iterator[int]:
        if max_new_tokens <= 0:
            return
        state, logits = self._prefill_generation(
            prompt_ids, prefix_cache=prefix_cache, cache_split_prefix_len=cache_split_prefix_len,
            greedy_head=self._use_greedy_head(temperature),
        )
        yield from self._generate_from_logits(
            state, logits, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed,
        )

    def get_metrics(self) -> dict:
        agg_moe = MoETelemetry()
        for layer in self.weights.layers:
            if layer.moe_bank is not None and hasattr(layer.moe_bank, "telemetry"):
                agg_moe.merge(layer.moe_bank.telemetry)

        decode_tps = (
            self._total_decode_tokens / self._total_decode_seconds
            if self._total_decode_seconds > 0
            else 0.0
        )
        prefill_tps = (
            self._total_prefill_tokens / self._total_prefill_seconds
            if self._total_prefill_seconds > 0
            else 0.0
        )
        kv_ratio = (
            self._last_kv_bf16_bytes / self._last_kv_bytes
            if self._last_kv_bytes > 0
            else 1.0
        )
        return {
            "model": self.cfg.model_name,
            "batching": batching_metrics(self),
            "architecture": "deepseek_v4_mla_engram",
            "decode_tok_per_sec": round(decode_tps, 2),
            "prefill_tok_per_sec": round(prefill_tps, 2),
            "total_decode_tokens": self._total_decode_tokens,
            "total_prefill_tokens": self._total_prefill_tokens,
            "ram_rss_mb": round(get_process_rss_mb(), 2),
            "kv_cache": {
                "compressed_bytes": self._last_kv_bytes,
                "bf16_equivalent_bytes": self._last_kv_bf16_bytes,
                "compression_ratio": round(kv_ratio, 3),
            },
            "moe": agg_moe.to_dict(),
            "speculative": {
                "speculative_accepted": self.speculative_accepted,
                "speculative_drafted": self.speculative_drafted,
                "acceptance_rate": round(self.speculative_accepted / max(1, self.speculative_drafted), 5),
                "avg_tokens_per_step": round(self.speculative_tokens_emitted / self.speculative_steps, 3)
                if self.speculative_steps else 1.0,
                "target_forward_calls": self.speculative_target_forward_calls,
                "target_tokens_committed": self.speculative_target_tokens_committed,
                "target_tokens_processed": self.speculative_target_tokens_processed,
                "tokens_per_target_call": round(
                    self.speculative_target_tokens_committed / max(1, self.speculative_target_forward_calls), 3,
                ),
            },
        }


def _pack_hadamard_gptq_moe_synthetic(
    exp_gu: mx.array,
    exp_dn: mx.array,
    hidden_size: int,
    group_size: int = 64,
) -> HadamardGPTQMoE:
    """Quantize synthetic `[E, Out, In]` experts into mixed 4/3/2-bit Hadamard-GPTQ buckets."""
    n_exp = int(exp_gu.shape[0])
    # Split experts into 3 mixed-bitrate buckets (4b hot, 3b warm, 2b cold)
    b0 = np.arange(0, max(1, n_exp // 3), dtype=np.int32)
    b1 = np.arange(len(b0), max(len(b0) + 1, (2 * n_exp) // 3), dtype=np.int32)
    b2 = np.arange(len(b0) + len(b1), n_exp, dtype=np.int32)
    splits = [(b0, 4), (b1, 3), (b2, 2)]

    def _quant_linear(w_all: mx.array) -> MixedBitrateHadamardLinear:
        buckets: list[PackedBitBucket] = []
        wf = w_all.astype(mx.float32)
        in_dim = int(wf.shape[-1])
        # Pre-rotate weights by ROT64 so x @ R @ (W @ R)^T == x @ W^T
        w_rot = (wf.reshape(n_exp, int(wf.shape[1]), in_dim // 64, 64) @ ROT64_MX).reshape(wf.shape)
        w_rot_bf = w_rot.astype(mx.bfloat16)
        mx.eval(w_rot_bf)
        for eids, bits in splits:
            if len(eids) == 0:
                continue
            sub = w_rot_bf[mx.array(eids)]
            wq, sc, bi = mx.quantize(sub, group_size=group_size, bits=bits)
            mx.eval(wq, sc, bi)
            buckets.append(
                PackedBitBucket(
                    bits=bits,
                    group_size=group_size,
                    expert_ids=eids,
                    w_q=wq,
                    scales=sc.astype(mx.float16),
                    biases=bi.astype(mx.float16),
                )
            )
        return MixedBitrateHadamardLinear(n_exp, buckets, rot_mx=ROT64_MX, use_hadamard=True)

    return HadamardGPTQMoE(_quant_linear(exp_gu), _quant_linear(exp_dn), hidden_size)


def build_synthetic_deepseek_v4(
    work_dir: str | Path,
    *,
    seed: int = 2468,
    dtype: mx.Dtype = mx.float32,
    moe_backend: str | None = None,  # "tiered" | "hadamard_gptq" | "dense" | "exl3"
    backend: str = "auto",  # "auto" | "metal" | "vulkan"
    engram_bpw: float = 2.5,
    k_hot: int = 4,
    cold_lru_capacity: int = 4,
    mla_quant: tuple[float | None, float | None] = (4.0, 4.0),
    prefill_chunk_size: int | None = None,
    kv_bits: int | None = None,
    compile_decode: bool = True,
) -> DeepSeekV4Runtime:
    """Build a tiny 2-layer DeepSeek; explicit backends default to packed EXL3."""
    if backend not in ("auto", "metal", "vulkan"):
        raise ValueError("backend must be 'auto', 'metal', or 'vulkan'")
    if moe_backend is None:
        moe_backend = "tiered" if backend == "auto" else "exl3"
    if moe_backend not in ("tiered", "hadamard_gptq", "dense", "exl3"):
        raise ValueError(f"Unknown moe_backend={moe_backend}")
    exl3 = moe_backend == "exl3"
    vulkan = None
    if exl3:
        from .deepseek_loader import EXL3LinearAdapter, EXL3MoEBank, _resolve_deepseek_exl3_backend
        from .vulkan_backend import VulkanEXL3Linear

        vulkan = _resolve_deepseek_exl3_backend(backend)
    elif backend == "vulkan":
        if moe_backend != "hadamard_gptq":
            raise ValueError("Vulkan synthetic DeepSeek requires EXL3 or Hadamard-GPTQ MoE")
        vulkan = cast("VulkanBackend", get_active_backend("vulkan"))
    elif backend == "metal":
        get_active_backend("metal")
    rng = np.random.default_rng(seed)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    cfg = DeepSeekV4Config(
        model_name="deepseek-ai/DeepSeek-V4.1-Synthetic-2L",
        vocab_size=256,
        hidden_size=128 if exl3 else 64,
        hc_count=4,
        hc_lowrank=16,
        num_hidden_layers=2,
        rms_norm_eps=1e-6,
        num_attention_heads=4,
        q_lora_rank=128 if exl3 else 32,
        kv_lora_rank=128 if exl3 else 32,
        qk_nope_head_dim=32 if exl3 else 16,
        qk_rope_head_dim=32 if exl3 else 16,
        v_head_dim=32 if exl3 else 16,
        rope_theta=10000.0,
        num_experts=12,
        num_experts_per_tok=3,
        moe_intermediate_size=128 if exl3 else 64,
        shared_expert_intermediate_size=128 if exl3 else 32,
        norm_topk_prob=True,
        routing_func="sigmoid",
        engram_layer_indices=[1],
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=31,
        engram_row_dim=32,
        engram_conv_kernel_size=4,
        eos_token_id=0,
        dspark_target_layer_ids=(0, 1),
        dspark_window_size=8,
    )

    dtype_name = "float32" if dtype == mx.float32 else "bfloat16"

    def _w(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(dtype)

    def _hc(with_inject: bool = True) -> HyperConnectionWeights:
        hc_dim = cfg.hc_count * cfg.hidden_size
        return HyperConnectionWeights(
            hc_norm=_w((hc_dim,), 0.02),
            w_down=_w((cfg.hc_lowrank, hc_dim), 0.05),
            w_up=_w((hc_dim, cfg.hc_lowrank), 0.05),
            w_inject=_w((cfg.hc_count, hc_dim), 0.05) if with_inject else None,
        )

    def _weight(shape: tuple[int, int], *, bpw: float = 3.0) -> LinearWeight:
        n, k = shape
        if not exl3 or n % 128 or k % 128:
            return _w(shape)
        # Valid synthetic mul1 storage without invoking the quantizer.
        t = rng.integers(0, 65536, (k // 16, n // 16, int(16 * bpw)), dtype=np.uint16).view(np.int16)
        u = rng.choice(np.array([-1, 1], dtype=np.float32), k)
        v = rng.choice(np.array([-1, 1], dtype=np.float32), n)
        args = tuple(mx.array(a) for a in (t, u, v))
        scales = mx.full((n,), 0.05, dtype=mx.float32)
        if vulkan is not None:
            return VulkanEXL3Linear(*args, out_scales=scales, backend=vulkan)
        return EXL3LinearAdapter(*args, out_scales=scales)

    layers: list[DeepSeekV4LayerWeights] = []
    hc_dim = cfg.hc_count * cfg.hidden_size

    for L in range(cfg.num_hidden_layers):
        mla_w = MLAWeights(
            w_q_a=_weight((cfg.q_lora_rank, cfg.hidden_size)),
            q_a_norm=_w((cfg.q_lora_rank,), 0.02),
            w_q_b=_weight((cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank)),
            w_kv_a=_weight((cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.hidden_size)),
            kv_a_norm=_w((cfg.kv_lora_rank,), 0.02),
            w_kv_b=_weight((cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank)),
            w_o=_weight((cfg.hidden_size, cfg.num_attention_heads * cfg.v_head_dim)),
        )

        g_w = _w((cfg.num_experts, cfg.hidden_size), 0.1)
        exp_gu = exp_dn = None
        if not exl3:
            exp_gu = _w((cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), 0.05)
            exp_dn = _w((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), 0.05)

        moe_bank: _MoEBank | None = None
        if exl3:
            h, mid = cfg.hidden_size, cfg.moe_intermediate_size
            experts = {e: (_weight((mid, h), bpw=1.5 + e % 3 / 2),
                           _weight((mid, h), bpw=1.5 + e % 3 / 2),
                           _weight((h, mid), bpw=2.5)) for e in range(cfg.num_experts)}
            moe_bank = EXL3MoEBank(cfg.num_experts, h, experts=experts)
        elif moe_backend == "tiered":
            slab = pack_expert_slab(
                work / f"ds_layer_{L}_experts.zmoe",
                exp_gu,
                exp_dn,
                dtype=dtype_name,
                model_family="deepseek_v4",
                hot_expert_ids=list(range(k_hot)),
            )
            pre_router = ShadowPreRouter.from_frozen_gate(g_w, hc_count=cfg.hc_count)
            moe_bank = TieredMoEBank(
                slab,
                k_hot=k_hot,
                top_k=cfg.num_experts_per_tok,
                pre_router=pre_router,
                num_io_workers=2,
                cold_lru_capacity=cold_lru_capacity,
            )
        elif moe_backend == "hadamard_gptq":
            packed = _pack_hadamard_gptq_moe_synthetic(exp_gu, exp_dn, cfg.hidden_size)
            if vulkan is None:
                moe_bank = packed
            else:
                from .vulkan_backend import VulkanHadamardGPTQMoE

                moe_bank = VulkanHadamardGPTQMoE(packed.gate_up, packed.down, cfg.hidden_size, backend=vulkan)

        engram_w: EngramWeights | None = None
        if L in cfg.engram_layer_indices:
            n_rows = total_ple_table_rows(cfg.to_ple_dict())
            ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
            eg_dim = ngram_heads * cfg.engram_row_dim
            raw_table = (rng.standard_normal((n_rows, cfg.engram_row_dim)) * 0.1).astype(np.float32)
            eg_table = HayatePLETable.pack_array(
                work / f"ds_layer_{L}_engram.hple",
                raw_table,
                bpw=engram_bpw,
                block_size=cfg.engram_row_dim,
                seed=888,
            )
            engram_w = EngramWeights(
                multipliers=build_ple_layer_multipliers(cfg.vocab_size, cfg.ngram_size, L, seed=99),
                table=eg_table,
                w_key=_w((hc_dim, eg_dim), 0.05),
                w_val=_w((cfg.hidden_size, eg_dim), 0.05),
                norm_key=_w((hc_dim,), 0.02),
                norm_query=_w((hc_dim,), 0.02),
                norm_conv=_w((hc_dim,), 0.02),
                conv_w=_w((hc_dim, 1, cfg.engram_conv_kernel_size), 0.1),
            )

        attn_hc, mlp_hc = _hc(True), _hc(True)
        router_bias = _w((cfg.num_experts,), 0.01).astype(mx.float32)
        mid = cfg.shared_expert_intermediate_size
        if exl3:
            shared = _weight((2 * mid, cfg.hidden_size))
            sh_g, sh_u = _ProjectionSlice(shared, 0, mid), _ProjectionSlice(shared, mid, 2 * mid)
        else:
            sh_g, sh_u = _weight((mid, cfg.hidden_size)), _weight((mid, cfg.hidden_size))
        layers.append(
            DeepSeekV4LayerWeights(
                layer_idx=L,
                attn_hc=attn_hc,
                mlp_hc=mlp_hc,
                mla=mla_w,
                g_w=g_w,
                router_bias=router_bias,
                sh_g=sh_g,
                sh_u=sh_u,
                sh_d=_weight((cfg.hidden_size, mid)),
                engram=engram_w,
                moe_bank=moe_bank,
                dense_exp_gu=exp_gu if moe_backend == "dense" else None,
                dense_exp_dn=exp_dn if moe_backend == "dense" else None,
            )
        )

    weights = DeepSeekV4ModelWeights(
        config=cfg,
        embed_tokens=_w((cfg.vocab_size, cfg.hidden_size), 0.1),
        layers=layers,
        final_hc=_hc(False),
        lm_head=_weight((cfg.vocab_size, cfg.hidden_size)),
        dtype=dtype,
    )
    return DeepSeekV4Runtime(
        weights,
        mla_quant=mla_quant,
        prefill_chunk_size=prefill_chunk_size,
        kv_bits=kv_bits,
        mla_block_size=min(cfg.kv_lora_rank, cfg.qk_rope_head_dim),
        cache_decoded=True,
        enable_prefetch=(moe_backend == "tiered"),
        compile_decode=compile_decode,
    )
