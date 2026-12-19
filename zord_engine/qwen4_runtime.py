"""Stateful Autoregressive Runtime for Qwen4-35B-A3B (`qwen4_moe`) — extensible to DeepSeek-V4.1.

Bit-accurate port of `scripts/qwen4_mlx_engine.py` extended for stateful prefill + single-token
decode with:
  - GDN (`linear_attention`) causal conv1d cache + recurrent delta-rule state (`gated_delta_update`)
  - QSA (`full_attention`) partial RoPE with position offset + static MLX KV or compressed KV
  - Layer-1 PLE N-gram hashing + dilated causal conv1d cache + `HayatePLETable` (`.hple` sub-30us)
  - `TieredMoEBank` + `ShadowPreRouter` hook invoked BEFORE Attention in every layer to overlap
    async cold-expert POSIX `os.pread` with Metal Attention/GDN execution!
"""
from __future__ import annotations

import abc
import math
import os
import resource
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import accumulate
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Generic, Iterator, Sequence, TypeVar, cast
from weakref import ref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.gated_delta import gated_delta_update
from mlx_lm.models.qwen3_5 import normalize_qk

from ._batch_decode import batch_inputs, batching_metrics, sample_numpy, sampling_inputs
from ._tree_runtime import tree_ngram_ids, tree_windows
from .hadamard_gptq_moe import HadamardGPTQMoE, QuantizedLinear, eval_linear, fuse_linear_projections, packed_linear_rows
from .hayate import HayateKVCache, HayatePLETable
from .kv_cache import (
    PAGE_SIZE, PagedKVCache, StaticKVCache, media_embeddings, static_kv_attention,
    static_kv_write, tiled_attention, validate_kv_bits, validate_prefill_chunk,
)
from .metal_kernels import (
    fused_gdn_decode_step_metal, fused_moe_in_sram_affine_metal, fused_rmsnorm_gated_sigmoid_metal, fused_swiglu_metal,
    _metal_ready, _qwen4_gated_residual_batch, _qwen4_gated_residual_mega,
    _qwen4_hc_batch_supported, _qwen4_hc_mega_supported, _softmax_topk_reference,
    fused_moe_router_topk_metal, get_active_backend, lm_head_argmax_bf16_metal,
    qwen4_gated_residual_metal, qwen4_gdn_conv_silu_metal,
)
from .prefix_cache import PrefixStateCache
from .tiered_moe import MoETelemetry, ShadowPreRouter, TieredMoEBank, pack_expert_slab

# Read once before building any compiled decode graphs; set before import for A/B.
_QWEN4_EXL3_MOE_REFERENCE = os.environ.get("ZORD_QWEN4_EXL3_MOE_REFERENCE") == "1"

if TYPE_CHECKING:
    from .hadamard_gptq_moe import MixedBitrateHadamardLinear
    from .qwen4_vision import VisionEncoder
    from .speculative import CandidateTree
    from .vulkan_backend import VulkanBackend, VulkanHadamardGPTQMoE


def _resolve_qwen4_backend(backend: str, *, resident: bool) -> VulkanBackend | None:
    """Keep auto on the legacy MLX path; gate explicit choices before allocating weights."""
    if backend == "auto":
        return None
    if backend == "metal":
        get_active_backend("metal")
        return None
    if backend == "vulkan":
        if not resident:
            raise ValueError("Vulkan is not supported for tiered BF16 Qwen4; use resident Hadamard-GPTQ")
        return cast("VulkanBackend", get_active_backend("vulkan"))
    raise ValueError("backend must be 'auto', 'metal', or 'vulkan'")


def _build_resident_moe(
    gate_up: MixedBitrateHadamardLinear,
    down: MixedBitrateHadamardLinear,
    hidden_size: int,
    *,
    vulkan: VulkanBackend | None,
    cleanup: ExitStack,
) -> HadamardGPTQMoE | VulkanHadamardGPTQMoE:
    if vulkan is None:
        return HadamardGPTQMoE(gate_up, down, hidden_size)

    from .vulkan_backend import VulkanHadamardGPTQMoE

    moe = VulkanHadamardGPTQMoE(gate_up, down, hidden_size, backend=vulkan)
    cleanup.callback(moe.close)
    return moe

# ---------------------------------------------------------------------------
# Exact Qwen4-35B-A3B Math Primitives (matching scripts/qwen4_mlx_engine.py)
# ---------------------------------------------------------------------------
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


@lru_cache(maxsize=32)
def _ple_head_layout(base_vocab: int, heads: int) -> tuple[np.ndarray, np.ndarray]:
    # The prime moduli are a property of the checkpoint, not of its tokens.
    # Re-enumerating all previous primes for every head cost milliseconds per
    # lookup on the 16-head Nano model, even with a warm Zig row decoder.
    sizes = np.empty(heads, dtype=np.int64)
    offsets = np.empty_like(sizes)
    prime, total = base_vocab - 1, 0
    for h in range(heads):
        prime = _find_nth_prime_after(prime, 1)
        sizes[h], offsets[h] = prime, total
        total += prime
    sizes.flags.writeable = offsets.flags.writeable = False
    return sizes, offsets


def build_ple_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int = 0, seed: int = 42
) -> np.ndarray:
    max_long = (1 << 63) - 1
    mult_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, mult_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    out = []
    for i in range(ngram_size):
        v = (base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64
        out.append(2 * (_splitmix64(v) % half_bound) + 1)
    return np.array(out, dtype=np.int64)


def _proj(x: mx.array, w) -> mx.array:
    """Apply either dense `[Out, In]` `mx.array` OR `QuantizedLinear` / callable projection."""
    if hasattr(w, "matmul"):
        return w.matmul(x)
    if callable(w):
        return w(x)
    return x.astype(w.dtype) @ w.T


def _embed(ids_mx: mx.array, w) -> mx.array:
    """Lookup embeddings from either dense `[V, H]` `mx.array` OR `QuantizedLinear`."""
    if hasattr(w, "dequantize_rows"):
        return w.dequantize_rows(ids_mx)
    return w[ids_mx]


@partial(mx.compile, shapeless=True)
def _rmsnorm_compiled(x: mx.array, w: mx.array, eps_arr: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    normed = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps_arr)
    return (normed * (1.0 + w.astype(mx.float32))).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def _gated_residual_mix_compiled(
    normed: mx.array,
    w_down: mx.array,
    w_up: mx.array,
    inv_hc: mx.array,
) -> mx.array:
    mix_mid = nn.silu((normed @ w_down.T) * inv_hc)
    return mx.sigmoid(mix_mid @ w_up.T)


_SCALAR_CACHE: dict[float, mx.array] = {}


def _scalar_f32(val: float) -> mx.array:
    arr = _SCALAR_CACHE.get(val)
    if arr is None:
        arr = mx.array(float(val), dtype=mx.float32)
        mx.eval(arr)
        _SCALAR_CACHE[val] = arr
    return arr


def qwen4_rmsnorm(
    x: mx.array, w: mx.array, eps: float = 1e-6, group_size: int | None = None
) -> mx.array:
    if group_size is None:
        return _rmsnorm_compiled(x, w, _scalar_f32(eps))
    if w.ndim == 1 and w.size in (group_size, x.shape[-1]):
        grouped = x.reshape(*x.shape[:-1], -1, group_size)
        grouped_w = w.reshape(-1, group_size)
        return _rmsnorm_compiled(grouped, grouped_w, _scalar_f32(eps)).reshape(x.shape)
    # Retain general broadcasting for unusual caller-provided norm weights.
    xf_g = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    normed = (xf_g * mx.rsqrt(mx.mean(xf_g * xf_g, axis=-1, keepdims=True) + eps)).reshape(x.shape)
    return (normed * (1.0 + w.astype(mx.float32))).astype(x.dtype)


def qwen4_rmsnorm_gated_sigmoid(
    x: mx.array, gate: mx.array, w: mx.array, eps: float = 1e-6
) -> mx.array:
    return fused_rmsnorm_gated_sigmoid_metal(x, gate, w, eps=eps)


@partial(mx.compile, shapeless=True)
def _hc_collapse(mix: mx.array, normed: mx.array) -> mx.array:
    return mx.mean(mix * normed, axis=-2).astype(normed.dtype)


@partial(mx.compile, shapeless=True)
def _hc_inject_weights(normed: mx.array, w: mx.array, inv_hc: mx.array) -> mx.array:
    return 2.0 * mx.sigmoid((normed @ w.T) * inv_hc)


@partial(mx.compile, shapeless=True)
def _post_attention_gate(attn: mx.array, gate: mx.array, x_in: mx.array) -> mx.array:
    return (attn.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x_in.dtype)


@partial(mx.compile, shapeless=True)
def _inject_residual(h: mx.array, out: mx.array, inject: mx.array) -> mx.array:
    return (h + out[:, :, None, :] * inject[:, :, :, None]).astype(h.dtype)


@partial(mx.compile, shapeless=True)
def _rope_rotated(q0, q1, k0, k1, pos, inv_freq):
    freqs = (pos * inv_freq[None, :])[None, None, :, :]
    c, s = mx.cos(freqs), mx.sin(freqs)

    def rotate(lo, hi):
        x, y = lo.astype(mx.float32), hi.astype(mx.float32)
        return (x * c - y * s).astype(lo.dtype), (y * c + x * s).astype(lo.dtype)

    return (*rotate(q0, q1), *rotate(k0, k1))


def qwen4_gated_residual(
    hyper_input: mx.array,
    hc_norm_w: mx.array,
    w_down: mx.array,
    w_up: mx.array,
    w_inject: mx.array | None,
    hc_count: int = 4,
    hidden_size: int = 2048,
    eps: float = 1e-6,
    *,
    use_metal: bool = True,
):
    if use_metal and (hyper_input.ndim == 1 or hyper_input.shape[-2:-1] == (1,)):
        return qwen4_gated_residual_metal(
            hyper_input, hc_norm_w, w_down, w_up, w_inject, hc_count, hidden_size, eps,
        )
    return _qwen4_gated_residual_reference(
        hyper_input, hc_norm_w, w_down, w_up, w_inject, hc_count, hidden_size, eps,
    )


def _qwen4_gated_residual_reference(
    hyper_input, hc_norm_w, w_down, w_up, w_inject, hc_count, hidden_size, eps,
):
    normed = qwen4_rmsnorm(hyper_input, hc_norm_w, eps=eps, group_size=hidden_size)
    inv_hc = _scalar_f32(1.0 / float(hc_count))
    mix_w = _gated_residual_mix_compiled(normed, w_down, w_up, inv_hc)
    mix_w = mix_w.reshape(*hyper_input.shape[:-1], hc_count, hidden_size)
    normed_s = normed.reshape(*hyper_input.shape[:-1], hc_count, hidden_size)
    mixed_input = _hc_collapse(mix_w, normed_s).astype(hyper_input.dtype)
    if w_inject is None:
        return mixed_input
    inj_w = _hc_inject_weights(normed, w_inject, inv_hc)
    return mixed_input, hyper_input, inj_w


def _mrope_axes(n_freq: int, section: tuple[int, ...], interleaved: bool) -> np.ndarray:
    if len(section) != 3 or any(n < 0 for n in section):
        raise ValueError("mrope_section must contain three nonnegative sizes")
    if interleaved:
        # Checkpoint layout: start with T everywhere, then overlay the H and W strides.
        axes = np.zeros(n_freq, dtype=np.int32)
        axes[1 : 3 * section[1] : 3] = 1
        axes[2 : 3 * section[2] : 3] = 2
        return axes
    if sum(section) != n_freq:
        raise ValueError("Non-interleaved mrope_section must sum to half the rotary dimension")
    return np.repeat(np.arange(3, dtype=np.int32), section)


def _mrope_grid_rows(grid_thw, merge: int, name: str) -> list[tuple[int, int, int]]:
    if grid_thw is None:
        return []
    grid = np.asarray(grid_thw)
    if grid.shape in ((0,), (0, 3)):
        return []
    if grid.shape == (3,):
        grid = grid[None, :]
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.dtype.kind not in "iu":
        raise ValueError(f"{name}_grid_thw must be an integer array of shape (N, 3)")
    if (grid <= 0).any() or (grid[:, 1:] % merge).any():
        raise ValueError(f"{name}_grid_thw must be positive with H and W divisible by spatial_merge_size")
    return [(int(t), int(h) // merge, int(w) // merge) for t, h, w in grid]


def compute_mrope_position_ids(
    input_ids: np.ndarray | list[int],
    *,
    image_grid_thw=None,
    video_grid_thw=None,
    vision_start_token_id: int,
    image_token_id: int,
    video_token_id: int,
    spatial_merge_size: int,
) -> tuple[np.ndarray, int]:
    """Return (T,H,W) positions and the difference between rotary and cache lengths.

    Text (including delimiters and timestamps) advances all axes together. Native
    Qwen4 video uses one delimited pad run per temporal patch; a single contiguous
    pad run for an entire video is also accepted for direct runtime callers.
    """
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    if len({vision_start_token_id, image_token_id, video_token_id}) != 3:
        raise ValueError("vision start, image and video token IDs must be distinct")
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    grids = {
        image_token_id: _mrope_grid_rows(image_grid_thw, spatial_merge_size, "image"),
        video_token_id: _mrope_grid_rows(video_grid_thw, spatial_merge_size, "video"),
    }
    consumed = dict.fromkeys(grids, 0)
    pending_video_slices = 0
    positions = np.empty((3, len(ids)), dtype=np.int64)
    pads = np.flatnonzero((ids == image_token_id) | (ids == video_token_id))
    boundaries = np.flatnonzero((np.diff(pads) != 1) | (np.diff(ids[pads]) != 0)) + 1
    runs = np.split(pads, boundaries) if len(pads) else ()
    last = next_pos = 0
    for run in runs:
        start, stop = int(run[0]), int(run[-1]) + 1
        if start == 0 or ids[start - 1] != vision_start_token_id:
            raise ValueError("Visual placeholder run must follow a vision start token")
        token = int(ids[start])
        name = "image" if token == image_token_id else "video"
        index = consumed[token]
        if index >= len(grids[token]):
            raise ValueError(f"Missing {name} grid for placeholder run")
        t, h, w = grids[token][index]
        if pending_video_slices and token != video_token_id:
            raise ValueError("Image placeholder run interrupts a video grid")
        if token == video_token_id and (pending_video_slices or stop - start == h * w):
            remaining = pending_video_slices or t
            t = 1
            pending_video_slices = remaining - 1
        if stop - start != t * h * w:
            raise ValueError(f"{name} placeholder count ({stop - start}) does not match grid ({t * h * w})")
        if token != video_token_id or not pending_video_slices:
            consumed[token] += 1

        positions[:, last:start] = np.arange(next_pos, next_pos + start - last, dtype=np.int64)
        next_pos += start - last
        # Flatten with W as the fastest axis, in the same order as the merger outputs.
        positions[0, start:stop] = next_pos + np.repeat(np.arange(t), h * w)
        positions[1, start:stop] = next_pos + np.tile(np.repeat(np.arange(h), w), t)
        positions[2, start:stop] = next_pos + np.tile(np.arange(w), t * h)
        next_pos += max(t, h, w)
        last = stop

    if any(consumed[token] != len(rows) for token, rows in grids.items()):
        raise ValueError("Visual grids do not match the placeholder runs in input_ids")
    positions[:, last:] = np.arange(next_pos, next_pos + len(ids) - last, dtype=np.int64)
    return positions, next_pos - last


def qwen4_rope_apply(
    q: mx.array, k: mx.array, cfg: dict, *, offset: int = 0, position_ids: np.ndarray | None = None
) -> tuple[mx.array, mx.array]:
    """Qwen4 partial RoPE with either a 1D offset or absolute (3, sequence) positions."""
    rp = cfg.get("rope_parameters", {})
    theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000000.0)))
    pf = float(rp.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 0.25)))
    head_dim = int(cfg["head_dim"])
    rot_dim = int(head_dim * pf)
    s_len = int(q.shape[2])

    inv_freq = 1.0 / (theta ** (np.arange(0, rot_dim, 2, dtype=np.float32) / float(rot_dim)))
    if position_ids is None:
        pos = np.arange(offset, offset + s_len, dtype=np.float32)
        freqs = np.outer(pos, inv_freq)
    else:
        pos = np.asarray(position_ids, dtype=np.float32)
        if pos.shape != (3, s_len):
            raise ValueError(f"position_ids must have shape (3, {s_len})")
        axes = _mrope_axes(len(inv_freq), tuple(rp.get("mrope_section", (11, 11, 10))),
                           bool(rp.get("mrope_interleaved", True)))
        freqs = pos[axes].T * inv_freq
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = mx.array(np.cos(emb))[None, None, :, :]
    sin = mx.array(np.sin(emb))[None, None, :, :]

    def rot_half(x: mx.array) -> mx.array:
        h = x.shape[-1] // 2
        return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)

    q_rot, q_pass = q[..., :rot_dim].astype(mx.float32), q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim].astype(mx.float32), k[..., rot_dim:]
    q_rot = (q_rot * cos + rot_half(q_rot) * sin).astype(q.dtype)
    k_rot = (k_rot * cos + rot_half(k_rot) * sin).astype(k.dtype)
    return mx.concatenate([q_rot, q_pass], axis=-1), mx.concatenate([k_rot, k_pass], axis=-1)


def compute_ple_ngram_ids(
    input_ids: np.ndarray, cfg: dict, multipliers: np.ndarray
) -> np.ndarray:
    """Exact port of `Qwen4MoeTextNGramEmbedding.forward` hashing -> `[S, ngram_heads]` int64."""
    ngram_size = int(cfg["ngram_size"])
    heads_per = int(cfg["heads_per_ngram"])
    ngram_heads = (ngram_size - 1) * heads_per
    base_v = int(cfg["ngram_vocab_size_base"])
    eos_raw = cfg["eos_token_id"]
    eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)

    head_sizes_np, head_offsets_np = _ple_head_layout(base_v, ngram_heads)

    ctx_len = ngram_size - 1
    hist = np.concatenate([np.full(ctx_len, eos_id, dtype=np.int64), input_ids.astype(np.int64)])
    L = len(hist)
    pos = np.arange(L, dtype=np.int64)
    eos_pos = np.where(hist == eos_id, pos, -1)
    prev_eos_inc = np.maximum.accumulate(eos_pos)
    prev_eos = np.concatenate([np.array([-1], dtype=np.int64), prev_eos_inc[:-1]])
    seg_start = prev_eos + 1
    pos_in_seg = pos - seg_start

    shifted = []
    for sh in range(ngram_size):
        if sh == 0:
            shifted.append(hist)
        else:
            src = np.clip(pos - sh, 0, L - 1)
            valid = (pos_in_seg >= sh) & ((pos - sh) >= 0)
            shifted.append(np.where(valid, hist[src], eos_id))

    blocks = []
    for ng in range(2, ngram_size + 1):
        s0 = (ng - 2) * heads_per
        s1 = s0 + heads_per
        mixed = shifted[0] * multipliers[0]
        for p in range(1, ng):
            mixed = np.bitwise_xor(mixed, shifted[p] * multipliers[p])
        ids_b = np.remainder(mixed[:, None], head_sizes_np[None, s0:s1]) + head_offsets_np[None, s0:s1]
        blocks.append(ids_b)

    return np.concatenate(blocks, axis=-1)[-len(input_ids) :]


def total_ple_table_rows(cfg: dict) -> int:
    """Total number of rows across all N-gram heads in the PLE embedding table."""
    ngram_size = int(cfg["ngram_size"])
    heads_per = int(cfg["heads_per_ngram"])
    ngram_heads = (ngram_size - 1) * heads_per
    base_v = int(cfg["ngram_vocab_size_base"])
    sizes, offsets = _ple_head_layout(base_v, ngram_heads)
    return int(offsets[-1] + sizes[-1]) if ngram_heads else 0


def get_process_rss_mb() -> float:
    """Return process peak/resident memory in MB (macOS bytes vs Linux KiB handled cleanly)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


# ---------------------------------------------------------------------------
# Architecture Config, Weight Containers, and Stateful Decode Cache
# ---------------------------------------------------------------------------
@dataclass
class Qwen4Config:
    model_name: str = "Qwen/Qwen4-35B-A3B"
    vocab_size: int = 248320
    hidden_size: int = 2048
    hc_count: int = 4
    hc_lowrank: int = 256
    num_hidden_layers: int = 40
    layer_types: list[str] = field(
        default_factory=lambda: [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
        ]
    )
    rms_norm_eps: float = 1e-6
    # GDN (linear_attention)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    # QSA (full_attention)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    # Sparse MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    # External PLE (Layer-1 by default: ple_layer_ids=[2] -> 0-based index 1)
    ple_layer_index: int | None = 1
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    ple_row_dim: int = 128
    ple_conv_kernel_size: int = 4
    eos_token_id: int = 248044
    # Multimodal fields are defaulted to the official checkpoint's special tokens.
    mrope_interleaved: bool = True
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    image_token_id: int = 248056
    video_token_id: int = 248057

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "hc_count": self.hc_count,
            "hc_lowrank": self.hc_lowrank,
            "num_hidden_layers": self.num_hidden_layers,
            "layer_types": list(self.layer_types),
            "rms_norm_eps": self.rms_norm_eps,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "partial_rotary_factor": self.partial_rotary_factor,
            "rope_parameters": {
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
                "mrope_interleaved": self.mrope_interleaved,
                "mrope_section": list(self.mrope_section),
            },
            "vision_start_token_id": self.vision_start_token_id,
            "vision_end_token_id": self.vision_end_token_id,
            "image_token_id": self.image_token_id,
            "video_token_id": self.video_token_id,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "norm_topk_prob": self.norm_topk_prob,
            "ngram_size": self.ngram_size,
            "heads_per_ngram": self.heads_per_ngram,
            "ngram_vocab_size_base": self.ngram_vocab_size_base,
            "ple_conv_kernel_size": self.ple_conv_kernel_size,
            "eos_token_id": self.eos_token_id,
        }


@dataclass
class HyperConnectionWeights:
    hc_norm: mx.array
    w_down: mx.array
    w_up: mx.array
    w_inject: mx.array | None = None
    w_down_inject: mx.array | None = field(default=None, kw_only=True)
    _packed_sources: tuple[mx.array, mx.array] | None = field(default=None, kw_only=True, repr=False, compare=False)


@dataclass(slots=True)
class _HCAttentionResidual:
    prev: mx.array
    delta: mx.array
    gate: mx.array

    def materialize(self, count, hidden):
        grouped = self.prev.reshape(*self.prev.shape[:-1], count, hidden)
        return _inject_residual(grouped, self.delta, self.gate).reshape(self.prev.shape)


@dataclass
class PLEWeights:
    multipliers: np.ndarray
    table: HayatePLETable | np.ndarray
    w_key: mx.array
    w_val: mx.array
    norm_key: mx.array
    norm_query: mx.array
    norm_conv: mx.array
    conv_w: mx.array  # [hc_count * hidden_size, 1, conv_k]


@dataclass
class GDNWeights:
    w_qkv: mx.array
    w_z: mx.array
    w_b: mx.array
    w_a: mx.array
    w_conv: mx.array
    dt_bias: mx.array
    A_log: mx.array
    norm_w: mx.array
    w_out: mx.array


@dataclass
class QSAWeights:
    w_q: mx.array
    w_k: mx.array
    w_v: mx.array
    w_o: mx.array
    q_norm: mx.array
    k_norm: mx.array


@dataclass
class Qwen4LayerWeights:
    layer_idx: int
    layer_type: str  # "linear_attention" | "full_attention"
    attn_hc: HyperConnectionWeights
    mlp_hc: HyperConnectionWeights
    g_w: mx.array
    sh_g: mx.array
    sh_u: mx.array
    sh_d: mx.array
    sh_gate: mx.array
    gdn: GDNWeights | None = None
    qsa: QSAWeights | None = None
    ple: PLEWeights | None = None
    moe_bank: TieredMoEBank | HadamardGPTQMoE | VulkanHadamardGPTQMoE | None = None
    dense_exp_gu: mx.array | None = None
    dense_exp_dn: mx.array | None = None


@dataclass
class Qwen4ModelWeights:
    config: Qwen4Config
    embed_tokens: mx.array
    layers: list[Qwen4LayerWeights]
    final_hc: HyperConnectionWeights
    lm_head: mx.array
    dtype: mx.Dtype = mx.bfloat16


@dataclass
class _Qwen4SpeculativeStep:
    """Prefix state produced by one verification forward, indexed by retained length.

    Each convolution stores its padded input once; its prefix state is a window
    starting at the retained count. Recurrent row i is the state after token i.
    """

    started: bool = False
    size: int = 0  # nonzero only after a successful step
    ple_conv: dict[int, tuple[mx.array, int]] = field(default_factory=dict)
    gdn_conv: dict[int, tuple[mx.array, int]] = field(default_factory=dict)
    gdn_recurrent: dict[int, list[mx.array]] = field(default_factory=dict)
    hidden: mx.array | None = None
    max_rope_positions: np.ndarray | None = None


@dataclass
class Qwen4DecodeState:
    """Mutable per-request autoregressive state across all hybrid layers."""

    seq_len: int = 0
    token_history: list[int] = field(default_factory=list)
    ple_conv_states: dict[int, mx.array] = field(default_factory=dict)
    gdn_conv_states: dict[int, mx.array] = field(default_factory=dict)
    gdn_recurrent_states: dict[int, mx.array | None] = field(default_factory=dict)
    kv_caches: dict[int, HayateKVCache | PagedKVCache | StaticKVCache] = field(default_factory=dict)
    last_hidden: mx.array | None = None  # [1, 1, hc_count * hidden_size] for MTP drafter
    rope_delta: int = 0  # next rotary position = seq_len + rope_delta; KV keeps physical indices
    _speculative_step: _Qwen4SpeculativeStep | None = field(default=None, init=False, repr=False, compare=False)

    def clone(self) -> "Qwen4DecodeState":
        """Create an independent snapshot clone for prefix-state caching."""
        return Qwen4DecodeState(
            seq_len=self.seq_len,
            token_history=list(self.token_history),
            ple_conv_states=dict(self.ple_conv_states),
            gdn_conv_states=dict(self.gdn_conv_states),
            gdn_recurrent_states=dict(self.gdn_recurrent_states),
            kv_caches={k: v.clone() for k, v in self.kv_caches.items()},
            last_hidden=self.last_hidden,
            rope_delta=self.rope_delta,
        )

    def _prefix_aux(self):
        return (self.ple_conv_states.copy(), self.gdn_conv_states.copy(), self.gdn_recurrent_states.copy(),
                self.last_hidden, self.rope_delta)

    def _rewind_prefix(self, length, aux):
        for cache in self.kv_caches.values():
            cache.truncate(length)
        self.seq_len = length
        del self.token_history[length:]
        ple, conv, recurrent, self.last_hidden, self.rope_delta = aux
        self.ple_conv_states, self.gdn_conv_states, self.gdn_recurrent_states = ple.copy(), conv.copy(), recurrent.copy()


@dataclass
class _Qwen4TreeState:
    """Only branch rows and snapshots; no cloned or temporarily extended prefix."""

    base: Qwen4DecodeState
    seq_len: int
    rope_delta: int
    last_hidden: mx.array | None
    tokens: tuple[int, ...]
    chains: tuple[tuple[int, ...], ...]
    ple_conv: dict[int, mx.array] = field(default_factory=dict)  # [N, width, C]
    gdn_conv: dict[int, mx.array] = field(default_factory=dict)
    gdn_recurrent: dict[int, list[mx.array]] = field(default_factory=dict)
    kv_rows: dict[int, tuple[mx.array, mx.array]] = field(default_factory=dict)
    hidden: mx.array | None = None


def _sample_next_mx(
    logits_1d: mx.array, *, temperature: float = 0.0, top_p: float = 1.0, key: mx.array | None = None,
) -> mx.array:
    """Device-only greedy or nucleus sampling; transfer only the selected ID."""
    if temperature <= 0.0:
        return mx.argmax(logits_1d).astype(mx.int32)
    logits = (logits_1d.astype(mx.float32) - mx.max(logits_1d)) / float(temperature)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-logits)
        ranked = logits[order]
        probs = mx.softmax(ranked)
        # Include the token that crosses the threshold.
        keep = mx.concatenate([mx.array([True]), mx.cumsum(probs)[:-1] < top_p])
        idx = mx.random.categorical(mx.where(keep, ranked, -float("inf")), key=key)
        return order[idx].astype(mx.int32)
    return mx.random.categorical(logits, key=key).astype(mx.int32)


class BaseHybridMoERuntime(abc.ABC):
    """Abstract runtime contract shared by the hybrid Qwen4 and DeepSeek backends."""

    _sample_next_mx = staticmethod(_sample_next_mx)
    _queue_host_embeddings = False
    prefill_chunk_size: int | None = None

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        ...

    @property
    @abc.abstractmethod
    def vocab_size(self) -> int:
        ...

    @property
    @abc.abstractmethod
    def eos_token_id(self) -> int:
        ...

    @abc.abstractmethod
    def new_state(self, **kwargs):
        ...

    @abc.abstractmethod
    def prefill(self, input_ids: np.ndarray, state) -> np.ndarray:
        ...

    @abc.abstractmethod
    def decode_token(self, token_id: int, state) -> np.ndarray:
        ...

    def decode_batch(self, token_ids: Sequence[int], states: Sequence) -> np.ndarray:
        """Consume one token per independent state, returning float32 [batch, vocab]."""
        ids, states = batch_inputs(token_ids, states, self.vocab_size)
        if not ids:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        return np.asarray([self.decode_token(token, state) for token, state in zip(ids, states)], dtype=np.float32)

    def decode_batch_tokens(self, token_ids, states, *, temperatures, top_ps, rngs) -> list[int]:
        temperatures, top_ps, rngs = sampling_inputs(len(token_ids), temperatures, top_ps, rngs)
        return [sample_numpy(row, t, p, rng) for row, t, p, rng in
                zip(self.decode_batch(token_ids, states), temperatures, top_ps, rngs)]

    @abc.abstractmethod
    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Iterator[int]:
        ...

    @abc.abstractmethod
    def get_metrics(self) -> dict:
        ...

    def embed_text(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """Return the normalized last-token state before the LM head."""
        from ._embeddings import normalize_embedding

        ids = np.asarray(token_ids).reshape(-1)
        if not ids.size or ids.dtype.kind not in "iu":
            raise ValueError("input_ids must be non-empty integers")
        if ids.min() < 0 or ids.max() >= self.vocab_size:
            raise ValueError("Token id is outside the vocabulary")
        start = time.perf_counter()
        state = self.new_state()
        chunk = self.prefill_chunk_size or len(ids)
        for offset in range(0, len(ids), chunk):
            end = min(offset + chunk, len(ids))
            hidden = self.step(ids[offset:end], state, last_only=True,
                               return_hidden=end == len(ids), _skip_logits=end < len(ids))
        result = normalize_embedding(hidden.astype(mx.float32))
        self._total_prefill_seconds += time.perf_counter() - start
        self._total_prefill_tokens += len(ids)
        return result

    def _prefix_cache_scope(self):
        # Do not key by id(self): IDs may be reused after a runtime is freed.
        identity = self.__dict__.setdefault("_prefix_namespace", object())
        return (identity, self.prefill_chunk_size, getattr(self, "kv_bits", None),
                getattr(self, "kv_hayate", None), getattr(self, "mla_quant", None),
                getattr(self, "cache_decoded", None))

    def prefill_with_prefix_cache(
        self,
        prompt_ids: list[int] | np.ndarray,
        prefix_cache=None,
        *,
        cache_split_prefix_len: int | None = None,
        state_kwargs: dict | None = None,
    ) -> tuple:
        """Prefill `prompt_ids` reusing the longest cached prefix state when available.

        Returns `(state, last_logits, matched_prefix_tokens)`.
        """
        ids = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        overrides = {k: v for k, v in (state_kwargs or {}).items()
                     if not (k in ("kv_hayate", "mla_quant") and isinstance(v, str) and v == "default")
                     and not (k == "cache_decoded" and v is None)}
        if prefix_cache is None or overrides:
            state = self.new_state(**overrides)
            return state, self.prefill(ids, state), 0

        is_builtin = isinstance(prefix_cache, PrefixStateCache)
        scope = {"namespace": self._prefix_cache_scope()} if is_builtin else {}
        state, exact_logits, matched_len = prefix_cache.match(ids, **scope)
        if state is not None and exact_logits is not None:
            update_metrics = getattr(self, "_update_kv_telemetry", None) or getattr(self, "_update_kv_metrics", None)
            if update_metrics is not None:
                update_metrics(state)
            return state, exact_logits, matched_len

        if state is None:
            state = self.new_state()
        if is_builtin:
            logits = prefix_cache.prefill_suffix(ids, state, matched_len, self.prefill,
                                                 split=cache_split_prefix_len, **scope)
            return state, logits, matched_len

        ids_list = ids.tolist()
        # Optionally snapshot an intermediate system-prompt boundary before prefilling the rest
        if (
            cache_split_prefix_len is not None
            and matched_len < cache_split_prefix_len < len(ids_list)
        ):
            mid_chunk = np.asarray(ids_list[matched_len:cache_split_prefix_len], dtype=np.int64)
            mid_logits = self.prefill(mid_chunk, state)
            prefix_cache.insert(ids_list[:cache_split_prefix_len], state, mid_logits)
            rem_chunk = np.asarray(ids_list[cache_split_prefix_len:], dtype=np.int64)
            logits = self.prefill(rem_chunk, state)
        else:
            rem_chunk = np.asarray(ids_list[matched_len:], dtype=np.int64)
            logits = self.prefill(rem_chunk, state)

        prefix_cache.insert(ids_list, state, logits)
        return state, logits, matched_len

    def _use_greedy_head(self, temperature):
        head = self.weights.lm_head
        return temperature <= 0.0 and isinstance(head, mx.array) and head.dtype == mx.bfloat16 and _metal_ready()

    def _prefill_generation(self, prompt_ids, *, prefix_cache=None, cache_split_prefix_len=None,
                            state_kwargs=None, greedy_head=False):
        if prefix_cache is not None:
            state, logits, _ = self.prefill_with_prefix_cache(
                prompt_ids, prefix_cache, cache_split_prefix_len=cache_split_prefix_len, state_kwargs=state_kwargs,
            )
            return state, mx.array(logits)
        ids = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        state = self.new_state(**(state_kwargs or {}))
        start = time.perf_counter()
        return state, self._prefill_logits(ids, state, start, greedy_head=greedy_head)

    def _prefill_logits(self, ids, state, start_time, *, media=(), position_ids=None, greedy_head=False):
        if not len(ids):
            raise ValueError("input_ids must be non-empty")
        chunk = self.prefill_chunk_size or len(ids)
        max_position = -1
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            kwargs = {}
            if media:
                kwargs["inputs_embeds"] = media_embeddings(self._generation_embedding, ids, start, end, media)
            if position_ids is not None:
                kwargs["position_ids"] = position_ids[:, start:end]
            if end < len(ids):
                kwargs["_skip_logits"] = True
            elif greedy_head:
                kwargs["_greedy_head"] = True
            logits = self.step(ids[start:end], state, last_only=True, **kwargs)
            if position_ids is not None:
                # An earlier chunk can contain the highest spatial coordinate.
                max_position = max(max_position, int(kwargs["position_ids"].max()))
                state.rope_delta = max_position + 1 - state.seq_len
        self._total_prefill_seconds += time.perf_counter() - start_time
        self._total_prefill_tokens += len(ids)
        return logits[0, -1]

    def step_next_token(self, token: int | mx.array, state, *, temperature=0.0, top_p=1.0, key=None) -> mx.array:
        """Consume one token and return the next sampled scalar as a lazy MLX array."""
        if isinstance(token, mx.array):
            embedding = self._generation_embedding(token.reshape(1))
            mx.async_eval(embedding)
            token = int(token.item())
        else:
            embedding = None
        greedy = self._use_greedy_head(temperature)
        logits = self.step(np.array([token], dtype=np.int64), state, inputs_embeds=embedding, evaluate=False,
                           **({"_greedy_head": True} if greedy else {}))
        if greedy:
            return logits[0, -1]
        return self._sample_next_mx(logits[0, -1], temperature=temperature, top_p=top_p, key=key)

    def _generate_from_logits(
        self, state, logits, *, max_new_tokens, temperature=0.0, top_p=1.0, seed=42, stop_on_eos=True,
    ) -> Iterator[int]:
        """Own the mutable request state; device-only paths may decode one token ahead."""
        n = int(max_new_tokens)
        if n <= 0:
            return
        random_key = mx.random.key(seed) if temperature > 0 else None

        def sample(row):
            nonlocal random_key
            key = None
            if random_key is not None:
                random_key, key = mx.random.split(random_key)
            return self._sample_next_mx(row, temperature=temperature, top_p=top_p, key=key)

        greedy = self._use_greedy_head(temperature)
        head_args = {"_greedy_head": True} if greedy else {}

        def advance(ids, **kw):
            value = self.step(ids, state, evaluate=False, **head_args, **kw)[0, -1]
            return value if greedy else sample(value)

        tok = logits if greedy and logits.ndim == 0 else sample(mx.array(logits) if isinstance(logits, np.ndarray) else logits)
        device_only = self._can_pipeline(state)
        queue_host_embedding = not device_only and self._queue_host_embeddings

        def submit(token, has_successor):
            # Queue the next embedding in the *same* evaluation as sampling.
            # PLE still needs the ID on the host; no model state is advanced here.
            if queue_host_embedding and has_successor:
                embedding = self._generation_embedding(token.reshape(1))
                mx.async_eval(token, embedding)
                return embedding
            mx.async_eval(token)
            return None

        embedding = submit(tok, n > 1)
        previous_submit = None
        for i in range(n):
            next_tok, submit_seconds = None, None
            if i + 1 < n and device_only:
                started = time.perf_counter()
                # No host-dependent operations: dispatch the full next-token graph
                # before reading the current ID. Record the ID only after submission.
                next_tok = advance(tok)
                mx.async_eval(next_tok)
                submit_seconds = time.perf_counter() - started
            elif i + 1 < n and not queue_host_embedding:
                # Backends with host-dependent state still queue token-dependent
                # embedding work before waiting for the scalar ID.
                embedding = self._generation_embedding(tok.reshape(1))
                mx.async_eval(embedding)
            wait_start = time.perf_counter()
            token_id = int(tok.item())
            if previous_submit is not None:
                self._total_decode_tokens += 1
                self._total_decode_seconds += previous_submit + (time.perf_counter() - wait_start)
            if next_tok is not None:
                state.token_history.append(token_id)
            if stop_on_eos and token_id == self.eos_token_id:
                yield token_id
                break
            if i + 1 < n and not device_only:
                started = time.perf_counter()
                ids = np.array([token_id], dtype=np.int64)
                next_tok = advance(ids, inputs_embeds=embedding)
                embedding = submit(next_tok, i + 2 < n)
                submit_seconds = time.perf_counter() - started
            yield token_id
            tok, previous_submit = next_tok, submit_seconds

    def close(self) -> None:
        pass


class _MLXBatchRNG:
    def __init__(self, seed):
        self.key = mx.random.key(seed)

    def next_key(self):
        self.key, key = mx.random.split(self.key)
        return key


_DecodeStateT = TypeVar("_DecodeStateT")


class _MLXBatchRuntime(BaseHybridMoERuntime, Generic[_DecodeStateT]):
    """Batch front end shared by the MLX model stacks."""

    _new_batch_rng = staticmethod(_MLXBatchRNG)

    def _batch_sample_device(self, logits, temperature, top_p, rng):
        key = None
        if temperature > 0 and rng is not None:
            key = (rng.next_key() if isinstance(rng, _MLXBatchRNG) else
                   mx.random.key(int(rng.integers(0, 2**32))))
        return self._sample_next_mx(logits, temperature=temperature, top_p=top_p, key=key)

    def _sample_batch_prefill(self, logits, temperature, top_p, rng):
        return int(self._batch_sample_device(mx.array(logits), temperature, top_p, rng).item())

    @abc.abstractmethod
    def _step_batch(self, ids, states):
        """Advance distinct states, returning lazy device logits [batch, vocab]."""

    def _batch_logits(self, ids, states):
        if len(ids) == 1:
            return self.step(np.asarray(ids), states[0], evaluate=False)[0]
        return self._step_batch(ids, states)

    def _record_batch(self, size, start):
        self._total_decode_tokens += size
        self._total_decode_seconds += time.perf_counter() - start

    def decode_batch(self, token_ids: Sequence[int], states: Sequence[_DecodeStateT]) -> np.ndarray:
        ids, states = batch_inputs(token_ids, states, self.vocab_size)
        if not ids:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        start = time.perf_counter()
        rows = np.asarray(self._batch_logits(ids, states), dtype=np.float32)
        self._record_batch(len(ids), start)
        return rows

    def decode_batch_tokens(
        self, token_ids: Sequence[int], states: Sequence[_DecodeStateT], *, temperatures: Sequence[float],
        top_ps: Sequence[float], rngs: Sequence[np.random.Generator | _MLXBatchRNG | None],
    ) -> list[int]:
        ids, states = batch_inputs(token_ids, states, self.vocab_size)
        temperatures, top_ps, rngs = sampling_inputs(len(ids), temperatures, top_ps, rngs)
        if not ids:
            return []
        start = time.perf_counter()
        greedy = all(t <= 0 for t in temperatures)
        if len(ids) == 1 and greedy and self._use_greedy_head(0):
            tokens = self.step(np.asarray(ids), states[0], evaluate=False, _greedy_head=True).reshape(1)
        else:
            logits = self._batch_logits(ids, states)
            if greedy:
                tokens = mx.argmax(logits, axis=-1).astype(mx.int32)
            else:
                tokens = mx.stack([self._batch_sample_device(logits[i], t, p, rng)
                                   for i, (t, p, rng) in enumerate(zip(temperatures, top_ps, rngs))])
        result = tokens.tolist()  # One synchronization; no full logits cross to the host.
        self._record_batch(len(ids), start)
        return result


def _decode_ngram_ids(ids, histories, cfg, multipliers, eos):
    """Hash only the new row of each independent lane, with the original int64 wraparound."""
    width, heads = cfg["ngram_size"] - 1, cfg["heads_per_ngram"]
    sizes, offsets = _ple_head_layout(cfg["ngram_vocab_size_base"], width * heads)
    eos_raw = cfg["eos_token_id"]
    hash_eos = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
    tokens = np.full((len(ids), width + 1), hash_eos, dtype=np.int64)
    tokens[:, 0] = ids
    for row, history in enumerate(histories):
        # `eos` pads the runtime's window; the checkpoint EOS splits n-grams.
        # They can differ when a caller changes generation's stop token.
        for i in range(1, width + 1):
            prev = history[-i] if i <= len(history) else eos
            if prev == hash_eos:
                break
            tokens[row, i] = prev
    mixed = np.bitwise_xor.accumulate(tokens * multipliers[:width + 1], axis=1)[:, 1:]
    return np.remainder(mixed.repeat(heads, axis=1), sizes) + offsets


def _batch_ngram_ids(ids, states, cfg, multipliers, eos):
    return _decode_ngram_ids(ids, (s.token_history for s in states), cfg, multipliers, eos)


def _ngram_embedding(table, ng_ids, n):
    raw = (table.decode_rows(ng_ids) if hasattr(table, "decode_rows") else
           table[ng_ids].astype(np.float32, copy=False))
    return mx.array(raw.reshape(1, n, -1))


def _ngram_activations(h, ng_ids, weights, cfg, *, signed_sqrt=False):
    emb = _ngram_embedding(weights.table, ng_ids, h.shape[1])
    return _apply_ngram_gate(h, emb, weights, cfg, signed_sqrt=signed_sqrt)


def _apply_ngram_gate(h, emb, weights, cfg, *, signed_sqrt=False):
    n, width, eps = h.shape[1], cfg.hidden_size, cfg.rms_norm_eps
    emb = emb.astype(h.dtype)
    k = qwen4_rmsnorm(emb @ weights.w_key.T, weights.norm_key, eps=eps, group_size=width)
    q = qwen4_rmsnorm(h, weights.norm_query, eps=eps, group_size=width)
    gate = mx.sum((k.astype(mx.float32) * q.astype(mx.float32)).reshape(1, n, cfg.hc_count, width),
                  axis=-1, keepdims=True) / math.sqrt(width)
    if signed_sqrt:
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    val = emb @ weights.w_val.T
    gv = (mx.sigmoid(gate) * val[:, :, None, :].astype(mx.float32)).astype(h.dtype).reshape(1, n, -1)
    return gv, qwen4_rmsnorm(gv, weights.norm_conv, eps=eps, group_size=width)


def _batch_conv_window(activations, tails, width):
    """Transpose packed [1,B,C] projections to [B,1,C] for causal convolution."""
    if not width:
        return activations.swapaxes(0, 1)
    empty = mx.zeros((1, width, activations.shape[-1]), dtype=activations.dtype)
    return mx.concatenate([mx.concatenate([empty if t is None else t for t in tails], axis=0),
                           activations.swapaxes(0, 1)], axis=1)


class Qwen4Runtime(_MLXBatchRuntime[Qwen4DecodeState]):
    """Stateful prefill + single-token decode engine for Qwen4-35B-A3B (`qwen4_moe`)."""

    def __init__(
        self,
        weights: Qwen4ModelWeights,
        *,
        kv_hayate: tuple[float, float] | None = None,
        kv_block_size: int = 128,
        prefill_chunk_size: int | None = None,
        kv_bits: int | None = None,
        use_gdn_kernel: bool = True,
        enable_prefetch: bool = True,
        use_mlphc_prefetch: bool = True,
        k_prefetch: int | None = None,
        vision_encoder: VisionEncoder | None = None,
        fuse_projections: bool = True,
        own_projection_weights: bool = False,
        vulkan: VulkanBackend | None = None,
        compile_decode: bool = True,
    ):
        self.weights = weights
        self._vulkan = vulkan
        self._fuse_projections = fuse_projections
        self._fuse_moe_router = vulkan is None
        self._queue_host_embeddings = (vulkan is None and _metal_ready()
                                       and os.environ.get("ZORD_ASYNC_HOST_EMBEDDINGS") == "1")
        self._projection_packs: dict[tuple[int, str], tuple[tuple, tuple]] = {}
        self.compile_decode = bool(compile_decode)
        self.use_hc_megakernel = os.environ.get("ZORD_HC_MEGAKERNEL", "1") != "0"
        self.use_hc_batch = os.environ.get("ZORD_HC_BATCH", "1") != "0"
        self._decode_graphs: dict[int, tuple[tuple[int, ...], Callable]] = {}
        self.vision_encoder = vision_encoder
        self.cfg = weights.config
        self._cfg_dict = self.cfg.to_dict()
        self.prefill_chunk_size = validate_prefill_chunk(prefill_chunk_size)
        self.kv_bits = validate_kv_bits(kv_bits)
        self._native_kv = kv_bits is not None
        self.kv_hayate = kv_hayate if kv_bits is None else None
        self.kv_block_size = int(kv_block_size)
        self.use_gdn_kernel = bool(use_gdn_kernel)
        self.enable_prefetch = bool(enable_prefetch)
        self.use_mlphc_prefetch = bool(use_mlphc_prefetch)
        self.k_prefetch = k_prefetch
        self._closed = False

        # Precompute Metal RoPE inverse frequencies (ZERO per-token NumPy/CPU allocation!)
        self._rot_dim = int(self.cfg.head_dim * self.cfg.partial_rotary_factor)
        inv_freq_np = 1.0 / (
            float(self.cfg.rope_theta)
            ** (np.arange(0, self._rot_dim, 2, dtype=np.float32) / float(self._rot_dim))
        )
        self._rope_inv_freq_mx = mx.array(inv_freq_np, dtype=mx.float32)
        mx.eval(self._rope_inv_freq_mx)

        # Precompute transposed conv1d tap weights [1, ck, C] for vectorized single-token decode
        self._gdn_conv_t: dict[int, mx.array] = {}
        self._ple_conv_t: dict[int, mx.array] = {}
        if self._ple_layers:
            total_ple_table_rows(self._cfg_dict)  # cache immutable head moduli before serving
        for layer in self.weights.layers:
            if self._fuse_projections and own_projection_weights:
                self._own_projection_group(layer, "shared", layer, ("sh_g", "sh_u"))
                if layer.gdn is not None:
                    self._own_projection_group(layer, "gdn", layer.gdn, ("w_qkv", "w_z", "w_b", "w_a"))
                if layer.qsa is not None:
                    self._own_projection_group(layer, "qsa", layer.qsa, ("w_q", "w_k", "w_v"))
                # Drop the old allocations from MLX's allocator too, rather
                # than keeping every layer's pre-fusion storage until return.
                mx.clear_cache()
            if layer.gdn is not None:
                # w_conv: [C, 1, ck] -> [1, ck, C] float32
                wc = layer.gdn.w_conv[:, 0, :].T[None, :, :].astype(mx.float32)
                mx.eval(wc)
                self._gdn_conv_t[layer.layer_idx] = wc
            if layer.ple is not None:
                pc = layer.ple.conv_w[:, 0, :].T[None, :, :].astype(mx.float32)
                mx.eval(pc)
                self._ple_conv_t[layer.layer_idx] = pc

        # Live runtime telemetry
        self._total_decode_tokens: int = 0
        self._total_decode_seconds: float = 0.0
        self._total_prefill_tokens: int = 0
        self._total_prefill_seconds: float = 0.0
        self._last_kv_bytes: int = 0
        self._last_kv_bf16_bytes: int = 0
        # Speculative decoding telemetry
        self.speculative_accepted: int = 0
        self.speculative_drafted: int = 0
        self.speculative_steps: int = 0
        self.speculative_tokens_emitted: int = 0
        self.speculative_target_forward_calls = 0
        self.speculative_target_tokens_committed = 0
        self.speculative_target_tokens_processed = 0

    def _own_projection_group(self, layer, kind, owner, names):
        # Only loaders transfer ownership. Keep public fields usable, but
        # rebase them onto materialized row views of the packed allocation.
        original = tuple(getattr(owner, name) for name in names)
        groups = self._pack_projections(layer, kind, original)
        views = []
        for packed, splits in groups:
            if not splits:
                views.append(packed)
                continue
            end = packed.shape[0] if isinstance(packed, mx.array) else packed.out_features
            views.extend(self._view_fused_projection(packed, start, stop)
                         for start, stop in zip((0, *splits), (*splits, end)))
        for name, view in zip(names, views, strict=True):
            setattr(owner, name, view)
        self._projection_packs[layer.layer_idx, kind] = (tuple(views), groups)

    def _fuse_projection_group(self, weights):
        if all(isinstance(w, (mx.array, QuantizedLinear)) for w in weights):
            packed, widths = fuse_linear_projections(list(weights))
            if not isinstance(packed, list):
                eval_linear(packed)
                return packed, tuple(accumulate(widths[:-1]))
        elif self._vulkan is None and _metal_ready():
            from .deepseek_loader import fuse_exl3_projections

            return fuse_exl3_projections(weights)
        return None

    def _view_fused_projection(self, packed, start, stop):
        if hasattr(packed, "projection_view"):
            return packed.projection_view(start, stop)
        return packed_linear_rows(packed, start, stop)

    def _pack_projections(self, layer, kind, weights):
        """Materialize packs before publishing; re-pack if a public field is replaced."""
        key = (layer.layer_idx, kind)
        if not self._fuse_projections:
            return tuple((w, ()) for w in weights)
        hit = self._projection_packs.get(key)
        if hit is not None and len(hit[0]) == len(weights) and all(a is b for a, b in zip(hit[0], weights)):
            return hit[1]

        def group(ws):
            if not ws:
                return []
            if len(ws) == 1:
                return [(ws[0], ())]
            # Keep mixed precision exactly as loaded. E.g. Megazord's GDN
            # Q6/Q8 QKV/Z and dense B/A can still use two dispatches, not four.
            for n in range(len(ws), 1, -1):
                fused = self._fuse_projection_group(ws[:n])
                if fused is not None:
                    return [fused, *group(ws[n:])]
            return [(ws[0], ()), *group(ws[1:])]

        groups = tuple(group(weights))
        self._projection_packs[key] = (weights, groups)
        return groups

    def _project(self, x, w):
        if (self._vulkan is not None and isinstance(w, QuantizedLinear)
                and w.bits in (4, 6, 8) and w.group_size in (32, 64)):
            return self._vulkan.qmm_dense_affine(
                x, w.w_q, w.scales, w.biases, group_size=w.group_size, bits=w.bits,
            )
        return _proj(x, w)

    def _project_group(self, x, layer, kind, weights):
        outputs = []
        for w, splits in self._pack_projections(layer, kind, weights):
            value = self._project(x, w)
            outputs.extend(mx.split(value, list(splits), axis=-1) if splits else (value,))
        return outputs

    @property
    def config(self) -> Qwen4Config:
        return self.cfg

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
        if self._closed:
            return
        self._closed = True
        self._projection_packs.clear()
        self._decode_graphs.clear()
        with ExitStack() as cleanup:
            for layer in self.weights.layers:
                if layer.moe_bank is not None and hasattr(layer.moe_bank, "close"):
                    cleanup.callback(layer.moe_bank.close)
                if layer.ple is not None and hasattr(layer.ple.table, "close"):
                    cleanup.callback(layer.ple.table.close)

    def new_state(
        self, *, kv_hayate: tuple[float, float] | None | str = "default"
    ) -> Qwen4DecodeState:
        """Create a fresh state with one append-only KV cache per QSA layer."""
        kv_cfg = self.kv_hayate if kv_hayate == "default" else kv_hayate
        state = Qwen4DecodeState()
        for layer in self.weights.layers:
            if layer.layer_type == "full_attention":
                if self.kv_bits is not None:
                    state.kv_caches[layer.layer_idx] = PagedKVCache(self.kv_bits)
                elif kv_cfg is None or self._native_kv:  # explicit kv_bits=16 is uncompressed
                    state.kv_caches[layer.layer_idx] = StaticKVCache()
                else:
                    k_bpw, v_bpw = kv_cfg
                    state.kv_caches[layer.layer_idx] = HayateKVCache(
                        k_bpw=float(k_bpw),
                        v_bpw=float(v_bpw),
                        block_size=self.kv_block_size,
                        enabled=True,
                        cache_decoded=self.prefill_chunk_size is None,
                    )
            else:
                state.gdn_recurrent_states[layer.layer_idx] = None
        return state

    def _update_kv_telemetry(self, state: Qwen4DecodeState) -> None:
        self._last_kv_bytes = sum(c.memory_bytes() for c in state.kv_caches.values())
        self._last_kv_bf16_bytes = sum(c.bf16_equivalent_bytes() for c in state.kv_caches.values())

    @contextmanager
    def speculative_checkpoint(self, state: Qwen4DecodeState) -> Iterator[Callable[[int], None]]:
        """Run one step and call trim(retained_token_count) once to commit its prefix.

        The decoder counts the anchor among the retained tokens. Zero rolls back
        the whole step. On an exception or an exit without trim, restore the
        baseline. QSA is append-only, so only its logical length is checkpointed.
        """
        if state._speculative_step is not None:
            raise RuntimeError("State already has a speculative checkpoint")
        baseline_len = state.seq_len
        baseline_history_len = len(state.token_history)
        baseline_rope = state.rope_delta
        baseline_hidden = state.last_hidden
        baseline_ple = state.ple_conv_states.copy()
        baseline_conv = state.gdn_conv_states.copy()
        baseline_recurrent = state.gdn_recurrent_states.copy()
        baseline_kv = [(cache, cache.seq_len) for cache in state.kv_caches.values()]
        verify: _Qwen4SpeculativeStep | None = _Qwen4SpeculativeStep()
        state._speculative_step = verify
        trimmed = False

        def restore_baseline() -> None:
            for cache, length in baseline_kv:
                if cache.seq_len != length:
                    cache.truncate(length)
            state.ple_conv_states.clear()
            state.ple_conv_states.update(baseline_ple)
            state.gdn_conv_states.clear()
            state.gdn_conv_states.update(baseline_conv)
            state.gdn_recurrent_states.clear()
            state.gdn_recurrent_states.update(baseline_recurrent)
            state.last_hidden = baseline_hidden
            state.seq_len = baseline_len
            state.rope_delta = baseline_rope
            del state.token_history[baseline_history_len:]
            self._update_kv_telemetry(state)

        def trim(retained_token_count: int) -> None:
            nonlocal trimmed
            if verify is None or trimmed or not verify.size:
                raise RuntimeError("trim requires one completed, untrimmed speculative step")
            retained = index(retained_token_count)
            if not 0 <= retained <= verify.size:
                raise ValueError(f"retained_token_count must be in [0, {verify.size}]")
            if retained == 0:
                restore_baseline()
            elif retained < verify.size:
                for cache, length in baseline_kv:
                    cache.truncate(length + retained)
                for layer_idx, (pad, width) in verify.ple_conv.items():
                    state.ple_conv_states[layer_idx] = pad[:, retained : retained + width, :]
                for layer_idx, (pad, width) in verify.gdn_conv.items():
                    state.gdn_conv_states[layer_idx] = pad[:, retained : retained + width, :]
                for layer_idx, rows in verify.gdn_recurrent.items():
                    state.gdn_recurrent_states[layer_idx] = rows[retained - 1]
                assert verify.hidden is not None
                state.last_hidden = verify.hidden[:, retained - 1 : retained, :]
                state.seq_len = baseline_len + retained
                pos = verify.max_rope_positions
                state.rope_delta = baseline_rope if pos is None else int(pos[retained - 1]) + 1 - state.seq_len
                del state.token_history[baseline_history_len + retained:]
                self._update_kv_telemetry(state)
            trimmed = True

        try:
            yield trim
        except BaseException:
            restore_baseline()
            raise
        else:
            if not trimmed:
                restore_baseline()
        finally:
            state._speculative_step = None
            verify = None  # drop all unselected snapshots, even if caller keeps trim
            baseline_ple.clear()
            baseline_conv.clear()
            baseline_recurrent.clear()
            baseline_kv.clear()
            baseline_hidden = None

    @property
    def _ple_layers(self):
        # Public layer weights can be replaced (including disabling PLE).
        return tuple(layer for layer in self.weights.layers if layer.ple is not None)

    def _prepare_ple(self, ids, history, tree_state=None):
        """Materialize token-only PLE rows before running any model layer."""
        layers = self._ple_layers
        rows = {}
        if not layers:
            return rows
        cfg, n = self.cfg, len(ids)
        if tree_state is None and n == 1:
            for layer in layers:
                ple = layer.ple
                ng_ids = _decode_ngram_ids(ids, (history,), self._cfg_dict, ple.multipliers, cfg.eos_token_id)
                rows[layer.layer_idx] = _ngram_embedding(ple.table, ng_ids, 1)
            return rows
        window = ids
        if tree_state is None and (width := cfg.ngram_size - 1) > 0:
            tail = history[-width:]
            prefix = np.asarray([cfg.eos_token_id] * (width - len(tail)) + tail, dtype=np.int64)
            window = np.concatenate((prefix, ids))
        for layer in layers:
            ple = layer.ple
            if tree_state is None:
                ng_ids = compute_ple_ngram_ids(window, self._cfg_dict, ple.multipliers)[-n:]
            else:
                ng_ids = tree_ngram_ids(tree_state.tokens, tree_state.chains, history,
                                        self._cfg_dict, ple.multipliers, cfg.eos_token_id)
            rows[layer.layer_idx] = _ngram_embedding(ple.table, ng_ids, n)
        return rows

    def _run_ple(
        self,
        layer: Qwen4LayerWeights,
        h: mx.array,
        emb: mx.array,
        state: Qwen4DecodeState,
        tree_state: _Qwen4TreeState | None = None,
    ) -> mx.array:
        ple = layer.ple
        assert ple is not None
        cfg, s_new = self.cfg, h.shape[1]
        gv, gv_norm = _apply_ngram_gate(h, emb, ple, cfg, signed_sqrt=True)

        conv_k = cfg.ple_conv_kernel_size
        dilation = cfg.ngram_size
        pad_len = (conv_k - 1) * dilation

        if tree_state is not None:
            prev = state.ple_conv_states.get(layer.layer_idx)
            if prev is None:
                prev = mx.zeros((1, pad_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            windows = tree_windows(prev, gv_norm, tree_state.chains)
            if pad_len:
                tree_state.ple_conv[layer.layer_idx] = windows[:, 1:, :]
            taps = windows[:, ::dilation, :].astype(mx.float32)
            c_acc = mx.sum(taps * self._ple_conv_t[layer.layer_idx], axis=1)[None, :, :]
            return (h + gv + nn.silu(c_acc).astype(h.dtype)).astype(h.dtype)

        if pad_len > 0:
            prev_conv = state.ple_conv_states.get(layer.layer_idx)
            if prev_conv is None:
                prev_conv = mx.zeros((1, pad_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            gv_pad = mx.concatenate([prev_conv, gv_norm], axis=1)
            state.ple_conv_states[layer.layer_idx] = gv_pad[:, -pad_len:, :]
            if state._speculative_step is not None and s_new > 1:
                state._speculative_step.ple_conv[layer.layer_idx] = (gv_pad, pad_len)
        else:
            gv_pad = gv_norm

        if s_new == 1 and pad_len > 0:
            # Vectorized 4-tap dilated conv1d on single token (zero Python loop!)
            taps = gv_pad[:, 0 : conv_k * dilation : dilation, :].astype(mx.float32)
            c_acc = mx.sum(taps * self._ple_conv_t[layer.layer_idx], axis=1, keepdims=True)
        else:
            c_acc = mx.zeros_like(gv_norm, dtype=mx.float32)
            for j in range(conv_k):
                c_acc = c_acc + (
                    gv_pad[:, j * dilation : j * dilation + s_new, :].astype(mx.float32)
                    * ple.conv_w[:, 0, j][None, None, :].astype(mx.float32)
                )
        c_out = nn.silu(c_acc).astype(h.dtype)
        return (h + gv + c_out).astype(h.dtype)

    def _can_use_hc_mega(self, h, hc, w_inject):
        cfg = self.cfg
        if not self.use_hc_megakernel or self._vulkan is not None:
            return False
        sources = hc._packed_sources
        if w_inject is not None and (sources is None or sources[0] is not hc.w_down or sources[1] is not w_inject):
            return False  # A caller replaced a source field after loading.
        return _qwen4_hc_mega_supported(
            h, hc.hc_norm, hc.w_down, hc.w_up, w_inject,
            cfg.hc_count, cfg.hidden_size, hc.w_down_inject,
        )

    def _apply_hc(self, h, hc, *, with_inject=True, use_metal=True, allow_single_mega=True):
        cfg = self.cfg
        prior = h if isinstance(h, _HCAttentionResidual) else None
        prev = h if prior is None else prior.prev
        w_inject = hc.w_inject if with_inject else None
        if use_metal:
            if allow_single_mega and self._can_use_hc_mega(prev, hc, w_inject):
                down = hc.w_down if w_inject is None else hc.w_down_inject
                return _qwen4_gated_residual_mega(
                    prev, hc.hc_norm, down, hc.w_up, cfg.hidden_size, cfg.rms_norm_eps,
                    with_inject=w_inject is not None, prior=None if prior is None else (prior.delta, prior.gate),
                )
            if (self.use_hc_batch and self.use_hc_megakernel and self._vulkan is None and prior is None
                    and _qwen4_hc_batch_supported(
                        prev, hc.hc_norm, hc.w_down, hc.w_up, w_inject, cfg.hc_count, cfg.hidden_size,
                    )):
                return _qwen4_gated_residual_batch(
                    prev, hc.hc_norm, hc.w_down, hc.w_up, w_inject, cfg.hidden_size, cfg.rms_norm_eps,
                )
        if prior is not None:
            h = prior.materialize(cfg.hc_count, cfg.hidden_size)
        return qwen4_gated_residual(
            h, hc.hc_norm, hc.w_down, hc.w_up, w_inject,
            cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, use_metal=use_metal,
        )

    def _attention_input(self, layer, h):
        return self._apply_hc(h, layer.attn_hc)

    def _attention_residual(self, layer, prev, delta, gate, defer_hc):
        # Only the immediate attention -> MLP edge is deferred. PLE, expert
        # prefetch, state snapshots and all graph outputs still see tensors.
        next_hc = layer.mlp_hc
        if (defer_hc and next_hc.w_inject is not None and gate.dtype == mx.float32
                and delta.dtype in (mx.bfloat16, mx.float32)
                and self._can_use_hc_mega(prev, next_hc, next_hc.w_inject)):
            return _HCAttentionResidual(prev, delta, gate)
        grouped = prev.reshape(*prev.shape[:-1], self.cfg.hc_count, self.cfg.hidden_size)
        return _inject_residual(grouped, delta, gate).reshape(prev.shape)

    def _gdn_inputs(self, layer, h):
        gdn = layer.gdn
        x_in, h_prev, inj_w = self._attention_input(layer, h)
        qkv, z, b, a = self._project_group(
            x_in, layer, "gdn", (gdn.w_qkv, gdn.w_z, gdn.w_b, gdn.w_a),
        )
        return x_in, h_prev, inj_w, qkv, z, b, a

    def _gdn_split(self, conv, dtype):
        return self._gdn_split_activated(nn.silu(conv).astype(dtype))

    def _gdn_split_activated(self, out):
        cfg = self.cfg
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        size = out.shape[1]
        k_dim = nk * dk
        return (out[:, :, :k_dim].reshape(1, size, nk, dk),
                out[:, :, k_dim:2 * k_dim].reshape(1, size, nk, dk),
                out[:, :, 2 * k_dim:].reshape(1, size, nv, dv))

    def _gdn_output(self, layer, out, z, h_prev, inj_w, *, defer_hc=False):
        gdn = layer.gdn
        cfg = self.cfg
        size = out.shape[1]
        out = fused_rmsnorm_gated_sigmoid_metal(
            out, z.reshape(out.shape), gdn.norm_w, eps=cfg.rms_norm_eps,
        ).reshape(1, size, -1)
        attn_out = self._project(out, gdn.w_out)
        return self._attention_residual(layer, h_prev, attn_out, inj_w, defer_hc)

    def _gdn_one(self, q, k, v, a, b, gdn, rec):
        if self.use_gdn_kernel:
            return self._gdn_decode_step(q, k, v, a, b, gdn, rec)
        q, k = normalize_qk(q, k, inv_scale=q.shape[-1] ** -0.5, eps=1e-6)
        return gated_delta_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=rec, use_kernel=False)

    def _gdn_single(self, layer, h, conv, rec, *, defer_hc=False):
        x_in, h_prev, inj_w, qkv, z, b, a = self._gdn_inputs(layer, h)
        activated, tail = qwen4_gdn_conv_silu_metal(
            conv, qkv, self._gdn_conv_t[layer.layer_idx], dtype=x_in.dtype,
        )
        q, k, v = self._gdn_split_activated(activated)
        out, rec = self._gdn_one(q, k, v, a, b, layer.gdn, rec)
        return self._gdn_output(layer, out, z, h_prev, inj_w, defer_hc=defer_hc), tail, rec

    def _run_gdn(
        self, layer: Qwen4LayerWeights, h: mx.array, state: Qwen4DecodeState, *, defer_hc=False,
    ) -> mx.array | _HCAttentionResidual:
        gdn = layer.gdn
        cfg = self.cfg
        x_in, h_prev, inj_w, qkv, z, b, a = self._gdn_inputs(layer, h)
        s_new = x_in.shape[1]
        dk = cfg.linear_key_head_dim
        ck = cfg.linear_conv_kernel_dim

        if ck > 1:
            conv_state = state.gdn_conv_states.get(layer.layer_idx)
            if conv_state is None:
                conv_state = mx.zeros((1, ck - 1, qkv.shape[-1]), dtype=qkv.dtype)
            qkv_pad = mx.concatenate([conv_state, qkv], axis=1)
            state.gdn_conv_states[layer.layer_idx] = qkv_pad[:, -(ck - 1) :, :]
            if state._speculative_step is not None and s_new > 1:
                state._speculative_step.gdn_conv[layer.layer_idx] = (qkv_pad, ck - 1)
        else:
            qkv_pad = qkv

        if s_new == 1:
            # Vectorized single-token 4-tap depthwise conv1d (zero Python loop!)
            c_acc = mx.sum(qkv_pad.astype(mx.float32) * self._gdn_conv_t[layer.layer_idx], axis=1, keepdims=True)
        else:
            c_acc = mx.zeros_like(qkv, dtype=mx.float32)
            for j in range(ck):
                c_acc = c_acc + (
                    qkv_pad[:, j : j + s_new, :].astype(mx.float32)
                    * gdn.w_conv[:, 0, j][None, None, :].astype(mx.float32)
                )
        q, k, v = self._gdn_split(c_acc, x_in.dtype)
        rec_in = state.gdn_recurrent_states.get(layer.layer_idx)
        verify = state._speculative_step
        if verify is not None and s_new > 1:
            # Only the time-dependent recurrence is unrolled. The convolution,
            # projections (including MoE), and output gating still take all rows.
            if not self.use_gdn_kernel:
                q, k = normalize_qk(q, k, inv_scale=dk ** -0.5, eps=1e-6)
            outputs, snapshots = [], []
            rec_out = rec_in
            for i in range(s_new):
                row = slice(i, i + 1)
                args = (q[:, row], k[:, row], v[:, row], a[:, row], b[:, row])
                if self.use_gdn_kernel:
                    y, rec_out = self._gdn_decode_step(*args, gdn, rec_out)
                else:
                    y, rec_out = gated_delta_update(
                        *args, gdn.A_log, gdn.dt_bias, state=rec_out, use_kernel=False,
                    )
                outputs.append(y)
                snapshots.append(rec_out)
            verify.gdn_recurrent[layer.layer_idx] = snapshots
            out = mx.concatenate(outputs, axis=1)
        elif s_new == 1 and self.use_gdn_kernel:
            out, rec_out = self._gdn_decode_step(q, k, v, a, b, gdn, rec_in)
        else:
            q, k = normalize_qk(q, k, inv_scale=dk ** -0.5, eps=1e-6)
            out, rec_out = gated_delta_update(
                q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=rec_in, use_kernel=self.use_gdn_kernel,
            )
        state.gdn_recurrent_states[layer.layer_idx] = rec_out

        return self._gdn_output(layer, out, z, h_prev, inj_w, defer_hc=defer_hc)

    def _run_gdn_tree(self, layer, h, state, branch, parents, levels):
        x_in, h_prev, inj_w, qkv, z, b, a = self._gdn_inputs(layer, h)
        idx = layer.layer_idx
        prev = state.gdn_conv_states.get(idx)
        width = self.cfg.linear_conv_kernel_dim - 1
        if prev is None:
            prev = mx.zeros((1, width, qkv.shape[-1]), dtype=qkv.dtype)
        taps = tree_windows(prev, qkv, branch.chains)
        if width:
            branch.gdn_conv[idx] = taps[:, 1:, :]
        conv = mx.sum(taps.astype(mx.float32) * self._gdn_conv_t[idx], axis=1)[None, :, :]
        q, k, v = self._gdn_split(conv, x_in.dtype)

        # GDN is serial only along a path. Run sibling/unrelated updates as
        # separate batch lanes, all starting from their own parent snapshot.
        outputs, snapshots = [None] * q.shape[1], [None] * q.shape[1]
        base_rec = state.gdn_recurrent_states.get(idx)
        for depth, nodes in enumerate(levels):
            rows = mx.array(nodes, dtype=mx.int32)
            if depth == 0:
                rec = base_rec
                if rec is not None and len(nodes) > 1:
                    rec = mx.broadcast_to(rec, (len(nodes), *rec.shape[1:]))
            else:
                rec = mx.concatenate([snapshots[parents[node]] for node in nodes], axis=0)
            step_inputs = (mx.take(x[0], rows, axis=0)[:, None] for x in (q, k, v, a, b))
            out, recurrent = self._gdn_one(*step_inputs, layer.gdn, rec)
            for i, node in enumerate(nodes):
                outputs[node] = out[i:i+1]
                snapshots[node] = recurrent[i:i+1]
        branch.gdn_recurrent[idx] = snapshots
        return self._gdn_output(layer, mx.concatenate(outputs, axis=1), z, h_prev, inj_w)

    def _gdn_decode_step(self, q, k, v, a, b, gdn: GDNWeights, state):
        if self._vulkan is None:
            return fused_gdn_decode_step_metal(q, k, v, a, b, gdn.A_log, gdn.dt_bias, state)
        y, new_state = self._vulkan.gdn_decode_step(q, k, v, a, b, gdn.A_log, gdn.dt_bias, state)
        return mx.array(y).astype(q.dtype), mx.array(new_state)

    def _rope_apply_metal(
        self, q: mx.array, k: mx.array, *, offset: int = 0, mrope_pos: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        """MLX partial RoPE; visual positions are preselected per frequency for all QSA layers."""
        rot_dim = self._rot_dim
        if mrope_pos is None:
            s_len = int(q.shape[2])
            pos = mx.arange(offset, offset + s_len, dtype=mx.float32)[:, None]
        else:
            pos = mrope_pos
        if not rot_dim:
            return q, k
        half = rot_dim // 2
        q0, q1, k0, k1 = _rope_rotated(
            q[..., :half], q[..., half:rot_dim], k[..., :half], k[..., half:rot_dim],
            pos, self._rope_inv_freq_mx,
        )
        return (mx.concatenate([q0, q1, q[..., rot_dim:]], axis=-1),
                mx.concatenate([k0, k1, k[..., rot_dim:]], axis=-1))

    def _qsa_inputs(self, layer, h, *, offset=0, mrope_pos=None):
        cfg, qsa = self.cfg, layer.qsa
        eps = cfg.rms_norm_eps
        x_in, h_prev, inj_w = self._attention_input(layer, h)
        s_new = x_in.shape[1]
        nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

        qg, k, v = self._project_group(x_in, layer, "qsa", (qsa.w_q, qsa.w_k, qsa.w_v))
        qg = qg.reshape(1, s_new, nh, hd * 2)
        q = qwen4_rmsnorm(qg[:, :, :, :hd], qsa.q_norm, eps=eps).transpose(0, 2, 1, 3)
        gate = qg[:, :, :, hd:].reshape(1, s_new, nh * hd)
        k = qwen4_rmsnorm(k.reshape(1, s_new, nkv, hd), qsa.k_norm, eps=eps).transpose(0, 2, 1, 3)
        v = v.reshape(1, s_new, nkv, hd).transpose(0, 2, 1, 3)

        q, k = self._rope_apply_metal(q, k, offset=offset, mrope_pos=mrope_pos)
        return q, k, v, gate, x_in, h_prev, inj_w

    def _qsa_output(self, layer, attn, gate, x_in, h_prev, inj_w, *, defer_hc=False):
        attn = attn.transpose(0, 2, 1, 3).reshape(gate.shape)
        attn = _post_attention_gate(attn, gate, x_in)
        attn_out = self._project(attn, layer.qsa.w_o)
        return self._attention_residual(layer, h_prev, attn_out, inj_w, defer_hc)

    def _qsa_static_update(self, q, k, v, k_buf, v_buf, pos):
        k_buf = static_kv_write(k_buf, k, pos)
        v_buf = static_kv_write(v_buf, v, pos)
        attn = static_kv_attention(q, k_buf, v_buf, pos, scale=self.cfg.head_dim ** -0.5)
        return attn, k_buf, v_buf

    def _qsa_single(self, layer, h, k_buf, v_buf, pos, rope_pos, *, defer_hc=False):
        q, k, v, *post = self._qsa_inputs(layer, h, mrope_pos=rope_pos)
        attn, k_buf, v_buf = self._qsa_static_update(q, k, v, k_buf, v_buf, pos)
        return self._qsa_output(layer, attn, *post, defer_hc=defer_hc), k_buf, v_buf

    def _run_qsa(
        self, layer: Qwen4LayerWeights, h: mx.array, state: Qwen4DecodeState,
        *, mrope_pos: mx.array | None = None, static_single: bool = True, defer_hc=False,
    ) -> mx.array | _HCAttentionResidual:
        q, k, v, *post = self._qsa_inputs(layer, h, offset=state.seq_len + state.rope_delta, mrope_pos=mrope_pos)
        attn = self._qsa_attention(q, k, v, state.kv_caches[layer.layer_idx], static_single=static_single)
        return self._qsa_output(layer, attn, *post, defer_hc=defer_hc)

    def _qsa_attention(self, q, k, v, cache, *, static_single=True):
        s_new = q.shape[2]
        scale = self.cfg.head_dim ** -0.5
        if isinstance(cache, StaticKVCache) and s_new == 1 and static_single:
            end = cache.seq_len + 1
            k_buf, v_buf = cache.prepare(k.shape, v.shape, k.dtype, v.dtype, end)
            pos = mx.array([cache.seq_len], dtype=mx.int32)
            attn, cache.k_buf, cache.v_buf = self._qsa_static_update(q, k, v, k_buf, v_buf, pos)
            cache.seq_len = end
        elif isinstance(cache, PagedKVCache):
            cache.append(k, v)
            attn = cache.attention(q, scale=scale)
        elif self.prefill_chunk_size is not None:
            cache.append(k, v)
            attn = tiled_attention(q, cache.seq_len, scale, lambda a, b: cache.tile(a, b, q.dtype))
        else:
            k_full, v_full = cache.update(k, v)
            attn = mx.fast.scaled_dot_product_attention(
                q, k_full, v_full, scale=scale, mask=None if s_new == 1 else "causal",
            )
        return attn

    def _run_qsa_tree(self, layer, h, cache, branch, rope_pos, mask):
        q, k, v, *post = self._qsa_inputs(layer, h, mrope_pos=rope_pos)
        branch.kv_rows[layer.layer_idx] = k, v
        scale = self.cfg.head_dim ** -0.5
        if cache.seq_len == 0:
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        else:
            # Online softmax across the masked branch and read-only prefix
            # tiles. Appending all candidate K/V to a shared buffer would
            # copy its prefix (and make rejected rows part of the live cache).
            batch, heads, nodes, width = q.shape
            kv_heads = k.shape[1]
            grouped_q = q.reshape(batch, kv_heads, heads // kv_heads * nodes, width).astype(mx.float32)
            grouped_mask = mx.broadcast_to(mask, (heads // kv_heads, *mask.shape)).reshape(
                heads // kv_heads * nodes, nodes,
            )
            scores = (grouped_q @ k.astype(mx.float32).swapaxes(-1, -2)) * scale
            scores = mx.where(grouped_mask, scores, -float("inf"))
            largest = mx.max(scores, axis=-1, keepdims=True)
            p = mx.exp(scores - largest)
            total, weighted = mx.sum(p, axis=-1, keepdims=True), p @ v.astype(mx.float32)
            for start in range(0, cache.seq_len, PAGE_SIZE):
                pk, pv = cache.tile(start, min(start + PAGE_SIZE, cache.seq_len), mx.float32)
                scores = (grouped_q @ pk.swapaxes(-1, -2)) * scale
                high = mx.maximum(largest, mx.max(scores, axis=-1, keepdims=True))
                p, fade = mx.exp(scores - high), mx.exp(largest - high)
                total = total * fade + mx.sum(p, axis=-1, keepdims=True)
                weighted = weighted * fade + p @ pv
                largest = high
                if cache.seq_len > PAGE_SIZE:
                    mx.eval(largest, total, weighted)
            attn = (weighted / total).reshape(batch, heads, nodes, -1).astype(q.dtype)
        return self._qsa_output(layer, attn, *post)

    def _route_moe(self, xf, weight):
        top_k, renorm = self.cfg.num_experts_per_tok, self.cfg.norm_topk_prob
        if self._fuse_moe_router:
            return fused_moe_router_topk_metal(xf, weight, top_k, renormalize=renorm)
        logits = xf.astype(mx.float32) @ weight.astype(mx.float32).T
        return _softmax_topk_reference(logits, top_k, renorm)

    def _run_moe(self, layer: Qwen4LayerWeights, h: mx.array | _HCAttentionResidual, *, continuous=False) -> mx.array:
        cfg = self.cfg
        x_in, h_prev, inj_w = self._apply_hc(h, layer.mlp_hc)
        s_new = int(x_in.shape[1])
        xf = x_in.reshape(s_new, cfg.hidden_size)

        fast_decode = not continuous and self._exl3_moe_decode_enabled(s_new)
        sh_out = self._shared_expert(layer, xf, fast_decode=fast_decode)

        top_k = cfg.num_experts_per_tok
        top_idx, top_w = self._route_moe(xf, layer.g_w)

        combined_out = None
        if layer.moe_bank is not None:
            bank = layer.moe_bank
            decode = getattr(bank, "_forward_decode_metal", None) if fast_decode else None
            if decode is not None:
                combined_out = decode(xf, top_idx, top_w, sh_out)
            if combined_out is None:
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
            hid = fused_swiglu_metal(gu)[:, None, :]
            y_e = (
                mx.gather_mm(hid, exp_dn_t, rhs_indices=sorted_e, sorted_indices=True)
                .squeeze(1)
                .astype(mx.float32)
                * ws_sorted
            )
            # Single-token decode needs no scatter. A fixed reduction order
            # avoids nondeterministic floating-point atomics after rewind.
            if s_new == 1:
                routed_out = mx.sum(y_e, axis=0, keepdims=True)
            elif continuous:
                routed_out = mx.sum(y_e[mx.argsort(order)].reshape(s_new, top_k, cfg.hidden_size), axis=1)
            else:
                routed_out = mx.zeros((s_new, cfg.hidden_size), dtype=mx.float32).at[tok_of].add(y_e)

        if combined_out is None:
            combined_out = (routed_out + sh_out).astype(x_in.dtype)
        moe_out = combined_out[None, :, :]
        return _inject_residual(
            h_prev.reshape(1, s_new, cfg.hc_count, cfg.hidden_size), moe_out, inj_w,
        ).reshape(1, s_new, -1)

    def _exl3_moe_decode_enabled(self, rows):
        return (not _QWEN4_EXL3_MOE_REFERENCE and rows == 1 and self._vulkan is None and _metal_ready())

    def _shared_expert(self, layer, xf, *, fast_decode=None):
        """Return the FP32 gated shared output, with native decode when eligible."""
        rows = xf.shape[0]
        if fast_decode is None:
            fast_decode = self._exl3_moe_decode_enabled(rows)
        (gu, splits), *rest = self._pack_projections(layer, "shared", (layer.sh_g, layer.sh_u))
        packed_pair = not rest and len(splits) == 1 and splits[0] * 2 == (
            gu.shape[0] if isinstance(gu, mx.array) else gu.out_features
        )
        if fast_decode and packed_pair:
            decode = getattr(gu, "_shared_decode_metal", None)
            if decode is not None:
                sh_out = decode(xf, layer.sh_d, layer.sh_gate)
                if sh_out is not None:
                    return sh_out
        if (rows == 1 and self._vulkan is None and packed_pair and isinstance(gu, QuantizedLinear)
                and isinstance(layer.sh_d, QuantizedLinear) and layer.sh_d.in_features == splits[0] <= 2048):
            shared = fused_moe_in_sram_affine_metal(xf, gu, layer.sh_d, round_silu=True)
        else:
            if packed_pair:
                sh_hid = fused_swiglu_metal(self._project(xf, gu), round_silu=True)
            else:
                g, u = self._project_group(xf, layer, "shared", (layer.sh_g, layer.sh_u))
                sh_hid = nn.silu(g) * u
            shared = self._project(sh_hid, layer.sh_d)
        return mx.sigmoid(self._project(xf, layer.sh_gate)).astype(mx.float32) * shared.astype(mx.float32)

    @staticmethod
    def _projection_dtype(w, input_dtype):
        if isinstance(w, mx.array):
            return w.dtype
        if isinstance(w, QuantizedLinear):
            return mx.result_type(input_dtype, w.scales.dtype, w.biases.dtype)
        # The resident MLX EXL3 adapter preserves input dtype. Other external
        # projectors need to produce their rows before allocating state.
        if getattr(w, "_native_mul1", False) and not getattr(w, "requires_host_dispatch", True):
            return input_dtype
        return None

    def _make_decode_graph(self, layer):
        # Only arrays cross the graph boundary. Do not retain the runtime and
        # its weights in a cycle through the compiled function's closure.
        owner = ref(self)
        if layer.gdn is not None:
            def run(h, conv, recurrent):
                runtime = owner()
                h, conv, recurrent = runtime._gdn_single(layer, h, conv, recurrent, defer_hc=True)
                return runtime._run_moe(layer, h), conv, recurrent
        else:
            def run(h, k_buf, v_buf, pos, rope_pos):
                runtime = owner()
                h, k_buf, v_buf = runtime._qsa_single(layer, h, k_buf, v_buf, pos, rope_pos, defer_hc=True)
                return runtime._run_moe(layer, h), k_buf, v_buf
        return run

    def _decode_graph(self, layer, h):
        if not self.compile_decode or self._vulkan is not None:
            return self._make_decode_graph(layer)
        bank = layer.moe_bank
        if (hasattr(bank, "prefetch_before_attention") or (bank is not None and getattr(
                bank, "requires_host_dispatch", not isinstance(bank, HadamardGPTQMoE)))):
            return self._make_decode_graph(layer)
        attn = layer.gdn if layer.gdn is not None else layer.qsa
        shared = (layer.sh_g, layer.sh_u, layer.sh_d, layer.sh_gate)
        attn_weights = tuple(vars(attn).values())
        if any(self._projection_dtype(w, h.dtype) is None for w in (*attn_weights, *shared)):
            return self._make_decode_graph(layer)
        sig = (self.use_gdn_kernel, self._fuse_projections, self._fuse_moe_router, _metal_ready(),
               self.use_hc_megakernel, *map(id, (
            *attn_weights, *shared, *vars(layer.attn_hc).values(), *vars(layer.mlp_hc).values(),
            layer.g_w, bank, layer.dense_exp_gu, layer.dense_exp_dn,
        )))
        hit = self._decode_graphs.get(layer.layer_idx)
        if hit is None or hit[0] != sig:
            # Projection packs can contain lazy quantized concatenations. Let
            # the eager packer materialize them before mx.compile traces run.
            if layer.gdn is not None:
                self._pack_projections(layer, "gdn", (attn.w_qkv, attn.w_z, attn.w_b, attn.w_a))
            else:
                self._pack_projections(layer, "qsa", (attn.w_q, attn.w_k, attn.w_v))
            self._pack_projections(layer, "shared", shared[:2])
            hit = (sig, mx.compile(self._make_decode_graph(layer)))
            self._decode_graphs[layer.layer_idx] = hit
        return hit[1]

    def _run_single_layer(self, layer, h, state, pos, rope_pos):
        cfg, idx = self.cfg, layer.layer_idx
        if layer.gdn is not None:
            dtype = self._projection_dtype(layer.gdn.w_qkv, h.dtype)
            if dtype is None:
                return None  # external projection with no static output contract
            conv = state.gdn_conv_states.get(idx)
            if conv is None:
                taps = self._gdn_conv_t[idx]
                conv = mx.zeros((1, taps.shape[1] - 1, taps.shape[2]), dtype=dtype)
            recurrent = state.gdn_recurrent_states.get(idx)
            if recurrent is None:
                recurrent = mx.zeros((1, cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                      cfg.linear_key_head_dim), dtype=mx.float32)
            h, conv, recurrent = self._decode_graph(layer, h)(h, conv, recurrent)
            if conv.shape[1]:
                state.gdn_conv_states[idx] = conv
            state.gdn_recurrent_states[idx] = recurrent
        else:
            cache = state.kv_caches[idx]
            if not isinstance(cache, StaticKVCache):
                return None
            k_dtype = self._projection_dtype(layer.qsa.w_k, h.dtype)
            v_dtype = self._projection_dtype(layer.qsa.w_v, h.dtype)
            if k_dtype is None or v_dtype is None:
                return None
            shape = (1, cfg.num_key_value_heads, 1, cfg.head_dim)
            end = cache.seq_len + 1
            k_buf, v_buf = cache.prepare(shape, shape, k_dtype, v_dtype, end)
            h, cache.k_buf, cache.v_buf = self._decode_graph(layer, h)(h, k_buf, v_buf, pos, rope_pos)
            cache.seq_len = end
        return h

    def _prefetch_layer(self, layer, h):
        bank = layer.moe_bank
        needs_cpu_sync = hasattr(bank, "prefetch_before_attention")
        if not self.enable_prefetch or not needs_cpu_sync:
            return needs_cpu_sync
        pr = bank.pre_router
        if self.use_mlphc_prefetch and pr is not None and pr.level == 0:
            # Transfer only the top-k IDs; prefetch across all rows in a batch.
            cfg, hc = self.cfg, layer.mlp_hc
            x_pre = self._apply_hc(h, hc, with_inject=False)
            kp = min(int(self.k_prefetch) if self.k_prefetch is not None else cfg.num_experts_per_tok + 2,
                     cfg.num_experts)
            logits = x_pre.reshape(-1, cfg.hidden_size).astype(mx.float32) @ layer.g_w.astype(mx.float32).T
            scores = logits[0] if logits.shape[0] == 1 else mx.max(logits, axis=0)
            top = mx.argpartition(-scores, kth=kp - 1)[:kp].astype(mx.int32)
            mx.eval(top)
            bank.prefetch_expert_ids(top.tolist())
        else:
            mx.eval(h)
            bank.prefetch_before_attention(h, k_prefetch=self.k_prefetch)
        return needs_cpu_sync

    def _generation_embedding(self, ids: mx.array) -> mx.array:
        return _embed(ids, self.weights.embed_tokens)

    def _can_pipeline(self, state: Qwen4DecodeState) -> bool:
        return self._vulkan is None and not any(isinstance(c, HayateKVCache) and c.enabled for c in state.kv_caches.values()) and not any(
            layer.ple is not None or hasattr(layer.moe_bank, "prefetch_before_attention")
            or getattr(layer.moe_bank, "requires_host_dispatch", False) for layer in self.weights.layers
        )

    def step(
        self,
        input_ids: np.ndarray | mx.array | list[int],
        state: Qwen4DecodeState,
        *,
        position_ids: np.ndarray | None = None,
        inputs_embeds: mx.array | None = None,
        last_only: bool = False,
        evaluate: bool = True,
        return_hidden: bool = False,
        _skip_logits: bool = False,
        _greedy_head: bool = False,
    ) -> mx.array:
        """Advance state, returning logits or the final collapsed hidden rows.

        A device-only ID is used by the pipeline, which commits its history entry
        after asynchronous submission. PLE and checkpoints require host IDs for
        n-gram lookup or committing the verified prefix, respectively.
        """
        verify = state._speculative_step
        if verify is not None:
            if return_hidden:
                raise ValueError("return_hidden is not supported during speculative verification")
            if verify.started:
                raise RuntimeError("A speculative checkpoint permits exactly one step")
            verify.started = True
        device_id = isinstance(input_ids, mx.array) and verify is None and not self._ple_layers
        ids_np = None if device_id else np.asarray(input_ids, dtype=np.int64).reshape(-1)
        s_new = input_ids.size if device_id else len(ids_np)
        if s_new == 0:
            raise ValueError("input_ids must be non-empty")

        mrope_pos = None
        if position_ids is not None:
            pos = np.asarray(position_ids)
            if pos.shape != (3, s_new) or pos.dtype.kind not in "iu" or (pos < 0).any():
                raise ValueError(f"position_ids must be nonnegative integers of shape (3, {s_new})")
            axes = _mrope_axes(self._rope_inv_freq_mx.size, self.cfg.mrope_section, self.cfg.mrope_interleaved)
            mrope_pos = mx.array(np.ascontiguousarray(pos[axes].T, dtype=np.float32))
        e = inputs_embeds
        if e is None:
            ids = input_ids.reshape(-1) if device_id else mx.array(ids_np.astype(np.int32))
            e = self._generation_embedding(ids)
        elif e.shape != (s_new, self.cfg.hidden_size):
            raise ValueError(f"inputs_embeds must have shape ({s_new}, {self.cfg.hidden_size})")
        ple_rows = self._prepare_ple(ids_np, state.token_history)
        h = mx.concatenate([e] * self.cfg.hc_count, axis=-1)[None, :, :].astype(self.weights.dtype)

        single_decode = s_new == 1 and not last_only
        if single_decode:
            pos_device = mx.array([state.seq_len], dtype=mx.int32)
            rope_device = (mx.array([[state.seq_len + state.rope_delta]], dtype=mx.float32)
                           if mrope_pos is None else mrope_pos)
        for layer in self.weights.layers:
            if layer.ple is not None:
                h = self._run_ple(layer, h, ple_rows[layer.layer_idx], state)
            needs_cpu_sync = self._prefetch_layer(layer, h)
            decoded = self._run_single_layer(layer, h, state, pos_device, rope_device) if single_decode else None
            if decoded is not None:
                h = decoded
            else:
                if layer.layer_type == "linear_attention":
                    h = self._run_gdn(layer, h, state, defer_hc=single_decode)
                else:
                    h = self._run_qsa(layer, h, state, mrope_pos=mrope_pos, static_single=single_decode,
                                      defer_hc=single_decode)
                h = self._run_moe(layer, h)
            if needs_cpu_sync:
                mx.eval(h)

        state.last_hidden = h[:, -1:, :]
        if ids_np is not None:
            state.token_history.extend(int(t) for t in ids_np)
        state.seq_len += s_new

        self._update_kv_telemetry(state)

        if _skip_logits:
            if position_ids is not None:
                state.rope_delta = int(pos.max()) + 1 - state.seq_len
            mx.eval(state.last_hidden, *state.ple_conv_states.values(), *state.gdn_conv_states.values(),
                    *(x for x in state.gdn_recurrent_states.values() if x is not None))
            return state.last_hidden

        collapsed = self._apply_hc(
            state.last_hidden if last_only or _greedy_head else h, self.weights.final_hc,
            with_inject=False, use_metal=s_new == 1,
        )
        if return_hidden:
            logits = collapsed
        elif _greedy_head:
            logits = lm_head_argmax_bf16_metal(collapsed.astype(mx.bfloat16), self.weights.lm_head,
                                               round_output=True).reshape(1, 1)
        else:
            logits = self._project(collapsed, self.weights.lm_head).astype(mx.float32)
        if evaluate:
            mx.eval(logits, state.last_hidden)
        if position_ids is not None:
            state.rope_delta = int(pos.max()) + 1 - state.seq_len
        if verify is not None:
            verify.hidden = h
            if position_ids is not None:
                verify.max_rope_positions = np.maximum.accumulate(pos.max(axis=0))
            verify.size = s_new
        return logits

    def forward_tree(self, tree: CandidateTree, state: Qwen4DecodeState) -> tuple[mx.array, _Qwen4TreeState]:
        """Verify a candidate forest in one batched pass, leaving ``state`` untouched."""
        if any(not isinstance(c, StaticKVCache) for c in state.kv_caches.values()):
            raise NotImplementedError("Qwen4 tree verification requires uncompressed static KV")
        if state._speculative_step is not None:
            raise RuntimeError("Cannot verify a tree during a linear speculative checkpoint")
        tokens = tuple(tree.tokens)
        if not tokens or any(not 0 <= t < self.vocab_size for t in tokens):
            raise ValueError("Tree must contain at least one node and all token IDs must be in range")
        chains = tuple(tree.parent_chain(i) for i in range(len(tokens)))
        branch = _Qwen4TreeState(state, state.seq_len, state.rope_delta, state.last_hidden, tokens, chains)
        levels = [[] for _ in range(max(tree.position_offsets) + 1)]
        for node, depth in enumerate(tree.position_offsets):
            levels[depth].append(node)
        # Every node sees the committed prefix. Only the branch part needs an
        # explicit mask; do not allocate a host mask that scales with context.
        mask = mx.array(tree.attention_mask(0))
        rope_pos = (mx.array(tree.position_offsets, dtype=mx.int32)
                    + (state.seq_len + state.rope_delta)).astype(mx.float32)[:, None]
        ids = np.asarray(tokens, dtype=np.int64)
        e = self._generation_embedding(mx.array(ids.astype(np.int32)))
        ple_rows = self._prepare_ple(ids, state.token_history, branch)
        h = mx.concatenate([e] * self.cfg.hc_count, axis=-1)[None, :, :].astype(self.weights.dtype)
        for layer in self.weights.layers:
            if layer.ple is not None:
                h = self._run_ple(layer, h, ple_rows[layer.layer_idx], state, branch)
            needs_cpu_sync = self._prefetch_layer(layer, h)
            if layer.layer_type == "linear_attention":
                h = self._run_gdn_tree(layer, h, state, branch, tree.parents, levels)
            else:
                h = self._run_qsa_tree(layer, h, state.kv_caches[layer.layer_idx], branch, rope_pos, mask)
            h = self._run_moe(layer, h)
            if needs_cpu_sync:
                mx.eval(h)
        branch.hidden = h
        collapsed = self._apply_hc(h, self.weights.final_hc, with_inject=False, allow_single_mega=False)
        logits = self._project(collapsed, self.weights.lm_head).astype(mx.float32)
        mx.eval(logits)
        return logits, branch

    def commit_tree(self, state: Qwen4DecodeState, branch: _Qwen4TreeState, accepted_node: int | None) -> None:
        """Append only the winning path; rejection is a no-op on the live state."""
        if accepted_node is None:
            return
        if (state is not branch.base or state.seq_len != branch.seq_len or state.rope_delta != branch.rope_delta
                or state.last_hidden is not branch.last_hidden or state._speculative_step is not None):
            raise ValueError("Tree snapshot no longer matches the live Qwen4 state")
        node = index(accepted_node)
        if not 0 <= node < len(branch.tokens):
            raise IndexError("Accepted tree node out of range")
        chain = branch.chains[node]
        rows = mx.array(chain, dtype=mx.int32)
        for idx, (k, v) in branch.kv_rows.items():
            state.kv_caches[idx].append(mx.take(k, rows, axis=2), mx.take(v, rows, axis=2))
        for idx, tails in branch.ple_conv.items():
            state.ple_conv_states[idx] = tails[node:node+1]
        for idx, tails in branch.gdn_conv.items():
            state.gdn_conv_states[idx] = tails[node:node+1]
        for idx, recurrent in branch.gdn_recurrent.items():
            state.gdn_recurrent_states[idx] = recurrent[node]
        state.last_hidden = branch.hidden[:, node:node+1, :]
        state.seq_len += len(chain)
        state.token_history.extend(branch.tokens[i] for i in chain)
        self._update_kv_telemetry(state)

    def _batch_ple(self, layer, h, emb, states, ready):
        cfg, ple, lid = self.cfg, layer.ple, layer.layer_idx
        gv, normed = _apply_ngram_gate(h, emb, ple, cfg, signed_sqrt=True)
        width = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
        windows = _batch_conv_window(normed, [s.ple_conv_states.get(lid) for s in states], width)
        if width:
            for i, state in enumerate(states):
                state.ple_conv_states[lid] = windows[i:i+1, 1:]
                ready.append(state.ple_conv_states[lid])
        taps = windows[:, ::cfg.ngram_size].astype(mx.float32)
        conv = mx.sum(taps * self._ple_conv_t[lid], axis=1)[None]
        return (h + gv + nn.silu(conv).astype(h.dtype)).astype(h.dtype)

    def _batch_gdn(self, layer, h, states, ready):
        cfg, lid = self.cfg, layer.layer_idx
        x, prev, inj, qkv, z, b, a = self._gdn_inputs(layer, h)
        width = cfg.linear_conv_kernel_dim - 1
        windows = _batch_conv_window(qkv, [s.gdn_conv_states.get(lid) for s in states], width)
        conv = mx.sum(windows.astype(mx.float32) * self._gdn_conv_t[lid], axis=1)[None]
        q, k, v = self._gdn_split(conv, x.dtype)
        recs = [state.gdn_recurrent_states.get(lid) for state in states]
        zero = mx.zeros((1, cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                         cfg.linear_key_head_dim), dtype=mx.float32)
        recs = mx.concatenate([zero if r is None else r for r in recs], axis=0)
        out, next_rec = self._gdn_one(*(row.swapaxes(0, 1) for row in (q, k, v, a, b)), layer.gdn, recs)
        for i, state in enumerate(states):
            if width:
                state.gdn_conv_states[lid] = windows[i:i+1, 1:]
                ready.append(state.gdn_conv_states[lid])
            state.gdn_recurrent_states[lid] = next_rec[i:i+1]
            ready.append(state.gdn_recurrent_states[lid])
        return self._gdn_output(layer, out.swapaxes(0, 1), z, prev, inj)

    def _step_batch(self, ids, states, *, embeddings=None):
        if any(state._speculative_step is not None for state in states):
            raise ValueError("Cannot batch an open Qwen4 speculative checkpoint")
        cfg = self.cfg
        positions = mx.array([s.seq_len + s.rope_delta for s in states], dtype=mx.float32)[:, None]
        e = self._generation_embedding(mx.array(ids, dtype=mx.int32)) if embeddings is None else embeddings
        ple_rows = {}
        for layer in self._ple_layers:
            ple = layer.ple
            ng_ids = _batch_ngram_ids(ids, states, self._cfg_dict, ple.multipliers, cfg.eos_token_id)
            ple_rows[layer.layer_idx] = _ngram_embedding(ple.table, ng_ids, len(ids))
        # Pack request rows on the GEMM M axis, not as B separate GEMV calls.
        # Only stateful ops reinterpret this axis as independent [B,1,...] lanes.
        h = mx.concatenate([e] * cfg.hc_count, axis=-1)[None].astype(self.weights.dtype)
        ready = []
        for layer in self.weights.layers:
            if layer.ple is not None:
                h = self._batch_ple(layer, h, ple_rows[layer.layer_idx], states, ready)
            sync = self._prefetch_layer(layer, h)
            if layer.gdn is not None:
                h = self._batch_gdn(layer, h, states, ready)
            else:
                q, k, v, *post = self._qsa_inputs(layer, h, mrope_pos=positions)
                attn = mx.concatenate([
                    self._qsa_attention(q[:, :, i:i+1], k[:, :, i:i+1], v[:, :, i:i+1],
                                        state.kv_caches[layer.layer_idx])
                    for i, state in enumerate(states)
                ], axis=2)
                h = self._qsa_output(layer, attn, *post)
            h = self._run_moe(layer, h, continuous=True)
            if sync:
                mx.eval(h)
        for i, (token, state) in enumerate(zip(ids, states)):
            state.last_hidden = h[:, i:i+1]
            ready.append(state.last_hidden)
            state.token_history.append(token)
            state.seq_len += 1
        self._update_kv_telemetry(states[-1])
        collapsed = self._apply_hc(h, self.weights.final_hc, with_inject=False, allow_single_mega=False)
        logits = self._project(collapsed, self.weights.lm_head)[0].astype(mx.float32)
        return mx.depends(logits, ready)

    def _decode_batch_greedy_loop(self, ids, states, steps):
        """Fixed lanes only: queue each following embedding while sampling the IDs."""
        ids, states = batch_inputs(ids, states, self.vocab_size)
        if len(ids) <= 1 or not self._queue_host_embeddings:
            options = dict(temperatures=[0.0] * len(ids), top_ps=[1.0] * len(ids), rngs=[None] * len(ids))
            for _ in range(steps):
                ids = self.decode_batch_tokens(ids, states, **options)
            return ids
        embeddings = None
        for i in range(steps):
            start = time.perf_counter()
            logits = self._step_batch(ids, states, embeddings=embeddings)
            tokens = mx.argmax(logits, axis=-1).astype(mx.int32)
            if i + 1 < steps:
                embeddings = self._generation_embedding(tokens)
                mx.async_eval(tokens, embeddings)
            ids = tokens.tolist()
            self._record_batch(len(ids), start)
        return ids

    def prefill(self, input_ids: np.ndarray | list[int], state: Qwen4DecodeState) -> np.ndarray:
        """Prefill prompt tokens and return last-token logits `[vocab_size]` float32."""
        ids_np = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        return np.asarray(self._prefill_logits(ids_np, state, time.perf_counter()), dtype=np.float32)

    def prefill_multimodal(
        self,
        input_ids: np.ndarray | list[int],
        state: Qwen4DecodeState,
        *,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
    ) -> np.ndarray:
        """Scatter vision features before the hybrid text stack; keep original IDs for PLE."""
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        cfg = self.cfg
        media = (
            ("image", cfg.image_token_id, pixel_values, image_grid_thw),
            ("video", cfg.video_token_id, pixel_values_videos, video_grid_thw),
        )
        active = []
        for name, token_id, pixels, grid in media:
            indices = np.flatnonzero(ids == token_id)
            if pixels is None and grid is None and not len(indices):
                continue
            if pixels is None or grid is None or not len(indices):
                raise ValueError(f"{name} pixels, grid and placeholder tokens must be provided together")
            active.append((name, indices, pixels, grid))
        if not active:
            return self.prefill(ids, state)
        if self.vision_encoder is None:
            raise ValueError("Qwen4 runtime has no vision encoder")
        if ((ids < 0) | (ids >= cfg.vocab_size)).any():
            raise ValueError("Multimodal input_ids contain IDs outside the vocabulary")

        t0 = time.perf_counter()
        position_ids, _ = compute_mrope_position_ids(
            ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            vision_start_token_id=cfg.vision_start_token_id,
            image_token_id=cfg.image_token_id,
            video_token_id=cfg.video_token_id,
            spatial_merge_size=self.vision_encoder.config.spatial_merge_size,
        )
        position_ids += state.seq_len + state.rope_delta
        encoded = []
        for name, indices, pixels, grid in active:
            features = self.vision_encoder(pixels, np.asarray(grid).reshape(-1, 3))
            if features.shape != (len(indices), cfg.hidden_size):
                raise ValueError(
                    f"{name} encoder output shape {features.shape} does not match "
                    f"({len(indices)}, {cfg.hidden_size}) for the placeholder tokens"
                )
            features = mx.array(features)
            mx.eval(features)
            encoded.append((indices, features))

        logits = self._prefill_logits(ids, state, t0, position_ids=position_ids, media=encoded)
        return np.asarray(logits, dtype=np.float32)

    def decode_token(self, token_id: int, state: Qwen4DecodeState) -> np.ndarray:
        """Decode one token incrementally and return next-token logits `[vocab_size]` float32."""
        t0 = time.perf_counter()
        logits = self.step(np.array([int(token_id)], dtype=np.int64), state)
        dt = time.perf_counter() - t0
        self._total_decode_tokens += 1
        self._total_decode_seconds += dt
        return np.asarray(logits[0, -1], dtype=np.float32)

    @staticmethod
    def _sample_next(
        logits: np.ndarray, *, temperature: float = 0.0, top_p: float = 1.0, rng: np.random.Generator
    ) -> int:
        if temperature <= 0.0:
            return int(np.argmax(logits))
        scaled = (logits - np.max(logits)) / float(temperature)
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        if 0.0 < top_p < 1.0:
            order = np.argsort(-probs)
            csum = np.cumsum(probs[order])
            keep = int(np.searchsorted(csum, top_p)) + 1
            mask = np.zeros_like(probs, dtype=bool)
            mask[order[:keep]] = True
            probs = np.where(mask, probs, 0.0)
            probs /= np.sum(probs)
        return int(rng.choice(len(probs), p=probs))

    def generate(
        self,
        prompt_ids: list[int] | np.ndarray,
        *,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        kv_hayate: tuple[float, float] | None | str = "default",
        prefix_cache=None,
        cache_split_prefix_len: int | None = None,
    ) -> Iterator[int]:
        """Autoregressive streaming token generator (prefill + optional prefix cache + decode)."""
        if max_new_tokens <= 0:
            return
        state, logits = self._prefill_generation(
            prompt_ids, prefix_cache=prefix_cache, cache_split_prefix_len=cache_split_prefix_len,
            state_kwargs={"kv_hayate": kv_hayate}, greedy_head=self._use_greedy_head(temperature),
        )
        yield from self._generate_from_logits(
            state, logits, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed,
        )

    def get_metrics(self) -> dict:
        """Return live throughput, RAM, KV compression, and aggregated TieredMoEBank telemetry."""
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
        acc_rate = (
            self.speculative_accepted / self.speculative_drafted
            if self.speculative_drafted > 0
            else 0.0
        )
        avg_tps_step = (
            self.speculative_tokens_emitted / self.speculative_steps
            if self.speculative_steps > 0
            else 1.0
        )
        return {
            "model": self.cfg.model_name,
            "batching": batching_metrics(self),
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
                "acceptance_rate": round(acc_rate, 5),
                "avg_tokens_per_step": round(avg_tps_step, 3),
                "target_forward_calls": self.speculative_target_forward_calls,
                "target_tokens_committed": self.speculative_target_tokens_committed,
                "target_tokens_processed": self.speculative_target_tokens_processed,
                "tokens_per_target_call": round(
                    self.speculative_target_tokens_committed / max(1, self.speculative_target_forward_calls), 3,
                ),
            },
        }


# ---------------------------------------------------------------------------
# Fast Tiny Synthetic Qwen4 Builder (< 5 MB RAM!) for Tests & Demo Server
# ---------------------------------------------------------------------------
def _pack_synthetic_hadamard_linear(w: mx.array) -> MixedBitrateHadamardLinear:
    from .hadamard_gptq_moe import ROT64_MX, MixedBitrateHadamardLinear, PackedBitBucket

    num_experts = int(w.shape[0])
    rotated = (w.astype(mx.float32).reshape(*w.shape[:-1], -1, 64) @ ROT64_MX).reshape(w.shape)
    buckets = []
    for bits, expert_ids in zip((4, 3, 2), np.array_split(np.arange(num_experts, dtype=np.int32), 3)):
        w_q, scales, biases = mx.quantize(rotated[mx.array(expert_ids)], group_size=64, bits=bits)
        scales, biases = scales.astype(mx.float16), biases.astype(mx.float16)
        mx.eval(w_q, scales, biases)
        buckets.append(PackedBitBucket(bits, 64, expert_ids, w_q, scales, biases))
    return MixedBitrateHadamardLinear(num_experts, buckets)


def build_synthetic_qwen4(
    work_dir: str | Path,
    *,
    seed: int = 1234,
    dtype: mx.Dtype = mx.float32,
    use_tiered_moe: bool = True,
    use_hayate_ple: bool = True,
    ple_bpw: float = 2.5,
    k_hot: int = 4,
    kv_hayate: tuple[float, float] | None = (4.0, 2.0),
    prefill_chunk_size: int | None = None,
    kv_bits: int | None = None,
    backend: str = "auto",
    use_hadamard_moe: bool = False,
    hc_count: int = 4,
    hc_lowrank: int = 16,
    compile_decode: bool = True,
) -> Qwen4Runtime:
    """Build a tiny GDN + QSA + PLE fixture, tiered by default.

    ``use_hadamard_moe=True`` overrides the tiered/dense expert choice and packs the
    same resident 64-wide experts for either backend. Vulkan implies this option
    and selects the Vulkan recurrence for GDN decode. ``compile_decode=False``
    runs the same eligible single-token layer graphs eagerly.
    """
    hc_count, hc_lowrank = index(hc_count), index(hc_lowrank)
    if hc_count <= 0 or hc_lowrank <= 0:
        raise ValueError("Synthetic HC stream count and rank must be positive")
    vulkan = _resolve_qwen4_backend(backend, resident=True)
    with ExitStack() as cleanup:
        rt = _build_synthetic_qwen4(
            work_dir,
            seed=seed,
            dtype=dtype,
            use_tiered_moe=use_tiered_moe,
            use_hayate_ple=use_hayate_ple,
            ple_bpw=ple_bpw,
            k_hot=k_hot,
            kv_hayate=kv_hayate,
            prefill_chunk_size=prefill_chunk_size,
            kv_bits=kv_bits,
            use_hadamard_moe=use_hadamard_moe or vulkan is not None,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            compile_decode=compile_decode,
            vulkan=vulkan,
            cleanup=cleanup,
        )
        cleanup.pop_all()  # Ownership transfers to rt.close().
    return rt


def _build_synthetic_qwen4(
    work_dir: str | Path,
    *,
    seed: int,
    dtype: mx.Dtype,
    use_tiered_moe: bool,
    use_hayate_ple: bool,
    ple_bpw: float,
    k_hot: int,
    kv_hayate: tuple[float, float] | None,
    prefill_chunk_size: int | None,
    kv_bits: int | None,
    use_hadamard_moe: bool,
    hc_count: int,
    hc_lowrank: int,
    compile_decode: bool,
    vulkan: VulkanBackend | None,
    cleanup: ExitStack,
) -> Qwen4Runtime:
    rng = np.random.default_rng(seed)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    cfg = Qwen4Config(
        model_name="Qwen/Qwen4-Synthetic-2L",
        vocab_size=256,
        hidden_size=64,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        rms_norm_eps=1e-6,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.25,
        rope_theta=10000.0,
        num_experts=12,
        num_experts_per_tok=3,
        moe_intermediate_size=64 if use_hadamard_moe else 32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        ple_layer_index=1,
        ngram_size=3,
        heads_per_ngram=2,  # (3-1)*2 = 4 heads -> 4 * 32 = 128 PLE embed dim
        ngram_vocab_size_base=31,
        ple_row_dim=32,
        ple_conv_kernel_size=4,
        eos_token_id=0,
    )

    dtype_name = "float32" if dtype == mx.float32 else "bfloat16"

    def _w(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        return mx.array(arr).astype(dtype)

    def _hc(with_inject: bool = True) -> HyperConnectionWeights:
        hc_dim = cfg.hc_count * cfg.hidden_size
        return HyperConnectionWeights(
            hc_norm=_w((hc_dim,), 0.02),
            w_down=_w((cfg.hc_lowrank, hc_dim), 0.05),
            w_up=_w((hc_dim, cfg.hc_lowrank), 0.05),
            w_inject=_w((cfg.hc_count, hc_dim), 0.05) if with_inject else None,
        )

    layers: list[Qwen4LayerWeights] = []
    hc_dim = cfg.hc_count * cfg.hidden_size

    for L, ltype in enumerate(cfg.layer_types):
        g_w = _w((cfg.num_experts, cfg.hidden_size), 0.1)
        exp_gu = _w((cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size), 0.05)
        exp_dn = _w((cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), 0.05)

        moe_bank = None
        if use_hadamard_moe:
            moe_bank = _build_resident_moe(
                _pack_synthetic_hadamard_linear(exp_gu),
                _pack_synthetic_hadamard_linear(exp_dn),
                cfg.hidden_size,
                vulkan=vulkan,
                cleanup=cleanup,
            )
        elif use_tiered_moe:
            slab = pack_expert_slab(
                work / f"layer_{L}_experts.zmoe",
                exp_gu,
                exp_dn,
                dtype=dtype_name,
                hot_expert_ids=list(range(k_hot)),
            )
            pre_router = ShadowPreRouter.from_frozen_gate(g_w, hc_count=cfg.hc_count)
            moe_bank = TieredMoEBank(
                slab,
                k_hot=k_hot,
                top_k=cfg.num_experts_per_tok,
                pre_router=pre_router,
                num_io_workers=2,
            )
            cleanup.callback(moe_bank.close)

        gdn_w: GDNWeights | None = None
        qsa_w: QSAWeights | None = None
        if ltype == "linear_attention":
            k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            conv_dim = 2 * k_dim + v_dim
            gdn_w = GDNWeights(
                w_qkv=_w((conv_dim, cfg.hidden_size), 0.05),
                w_z=_w((v_dim, cfg.hidden_size), 0.05),
                w_b=_w((cfg.linear_num_value_heads, cfg.hidden_size), 0.05),
                w_a=_w((cfg.linear_num_value_heads, cfg.hidden_size), 0.05),
                w_conv=_w((conv_dim, 1, cfg.linear_conv_kernel_dim), 0.1),
                dt_bias=_w((cfg.linear_num_value_heads,), 0.05),
                A_log=_w((cfg.linear_num_value_heads,), 0.1),
                norm_w=_w((cfg.linear_value_head_dim,), 0.05),
                w_out=_w((cfg.hidden_size, v_dim), 0.05),
            )
        else:
            q_out = cfg.num_attention_heads * cfg.head_dim * 2
            kv_out = cfg.num_key_value_heads * cfg.head_dim
            qsa_w = QSAWeights(
                w_q=_w((q_out, cfg.hidden_size), 0.05),
                w_k=_w((kv_out, cfg.hidden_size), 0.05),
                w_v=_w((kv_out, cfg.hidden_size), 0.05),
                w_o=_w((cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim), 0.05),
                q_norm=_w((cfg.head_dim,), 0.02),
                k_norm=_w((cfg.head_dim,), 0.02),
            )

        ple_w: PLEWeights | None = None
        if cfg.ple_layer_index == L:
            n_rows = total_ple_table_rows(cfg.to_dict())
            ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
            ple_embed_dim = ngram_heads * cfg.ple_row_dim
            raw_table = (rng.standard_normal((n_rows, cfg.ple_row_dim)) * 0.1).astype(np.float32)
            if use_hayate_ple:
                ple_table: HayatePLETable | np.ndarray = HayatePLETable.pack_array(
                    work / "layer_1_ple.hple",
                    raw_table,
                    bpw=ple_bpw,
                    block_size=cfg.ple_row_dim,
                    seed=777,
                )
                cleanup.callback(ple_table.close)
            else:
                ple_table = raw_table
            ple_w = PLEWeights(
                multipliers=build_ple_layer_multipliers(cfg.vocab_size, cfg.ngram_size, 0, seed=42),
                table=ple_table,
                w_key=_w((hc_dim, ple_embed_dim), 0.05),
                w_val=_w((cfg.hidden_size, ple_embed_dim), 0.05),
                norm_key=_w((hc_dim,), 0.02),
                norm_query=_w((hc_dim,), 0.02),
                norm_conv=_w((hc_dim,), 0.02),
                conv_w=_w((hc_dim, 1, cfg.ple_conv_kernel_size), 0.1),
            )

        layers.append(
            Qwen4LayerWeights(
                layer_idx=L,
                layer_type=ltype,
                attn_hc=_hc(True),
                mlp_hc=_hc(True),
                g_w=g_w,
                sh_g=_w((cfg.shared_expert_intermediate_size, cfg.hidden_size), 0.05),
                sh_u=_w((cfg.shared_expert_intermediate_size, cfg.hidden_size), 0.05),
                sh_d=_w((cfg.hidden_size, cfg.shared_expert_intermediate_size), 0.05),
                sh_gate=_w((1, cfg.hidden_size), 0.05),
                gdn=gdn_w,
                qsa=qsa_w,
                ple=ple_w,
                moe_bank=moe_bank,
                dense_exp_gu=exp_gu if moe_bank is None else None,
                dense_exp_dn=exp_dn if moe_bank is None else None,
            )
        )

    weights = Qwen4ModelWeights(
        config=cfg,
        embed_tokens=_w((cfg.vocab_size, cfg.hidden_size), 0.1),
        layers=layers,
        final_hc=_hc(False),
        lm_head=_w((cfg.vocab_size, cfg.hidden_size), 0.05),
        dtype=dtype,
    )
    return Qwen4Runtime(
        weights,
        kv_hayate=kv_hayate,
        prefill_chunk_size=prefill_chunk_size,
        kv_bits=kv_bits,
        kv_block_size=cfg.head_dim,
        use_gdn_kernel=True,
        enable_prefetch=not use_hadamard_moe,
        vulkan=vulkan,
        compile_decode=compile_decode,
    )
