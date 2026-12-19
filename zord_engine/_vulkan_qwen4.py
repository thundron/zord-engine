"""NumPy request state and native Vulkan kernels for the Qwen4 text backbone.

Weight conversion is intentionally duck-typed; the runtime does not need the
Metal config, weight classes or runtime to be importable.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field, fields, replace
from math import isqrt, sqrt
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np

from ._vulkan_common import (
    AffineLinear, HeroMoE, HeroProjection, KV_TILE, NativeKVPair, NativeRuntime, PLETable, RoutedMoE, as_f32, batch_moe, bf16_bits,
    causal_conv, conv_tail, convert_linear, convert_moe, embedding, grouped_experts, head_mode, linear, ngram_hashes, pack_affine_pair,
    round_precision as _round, route, sigmoid, tiled_sdpa,
)
from ._vulkan_model_graphs import qwen_attention, qwen_exl3_expert, qwen_greedy_head, qwen_mlp
from ._vulkan_state import DeviceStorage, VulkanDecodeState


@dataclass(frozen=True, slots=True)
class _Config:
    model_name: str = "Qwen/Qwen4-Synthetic-2L"
    vocab_size: int = 256
    eos_token_id: int = 0
    hidden_size: int = 64
    hc_count: int = 4
    hc_lowrank: int = 16
    num_hidden_layers: int = 2
    layer_types: tuple[str, ...] = ("linear_attention", "full_attention")
    rms_norm_eps: float = 1e-6
    linear_num_key_heads: int = 2
    linear_num_value_heads: int = 4
    linear_key_head_dim: int = 16
    linear_value_head_dim: int = 16
    linear_conv_kernel_dim: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 64
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000.0
    mrope_interleaved: bool = True
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054
    image_token_id: int = 248056
    video_token_id: int = 248057
    num_experts: int = 12
    num_experts_per_tok: int = 3
    moe_intermediate_size: int = 32
    shared_expert_intermediate_size: int = 32
    norm_topk_prob: bool = True
    ple_layer_index: int | None = 1
    ple_row_dim: int = 32
    ngram_size: int = 3
    heads_per_ngram: int = 2
    ngram_vocab_size_base: int = 31
    ple_conv_kernel_size: int = 4

    @classmethod
    def from_source(cls, cfg):
        data = {f.name: getattr(cfg, f.name, f.default) for f in fields(cls)}
        data["layer_types"] = tuple(data["layer_types"])
        data["mrope_section"] = tuple(data["mrope_section"])
        return cls(**data)


def _dtype(dtype) -> str:
    name = getattr(dtype, "__name__", str(dtype).rsplit(".", 1)[-1])
    return {"bf16": "bfloat16", "fp32": "float32", "fp16": "float16"}.get(name, name)


def _promote(x_dtype: str, w_dtype: str) -> str:
    return x_dtype if x_dtype == w_dtype else "float32"


def _activation_sigmoid(x, dtype):
    if dtype == "float32":
        return sigmoid(x)
    # The low-precision SiLU and expert-gating expressions use the typed
    # stable sigmoid (exp/denominator/reciprocal each cast), unlike QSA's
    # explicit FP32 post-attention sigmoid.
    with np.errstate(over="ignore"):
        exp = _round(np.exp(np.abs(x)), dtype)
        neg = _round(1.0 / _round(1.0 + exp, dtype), dtype)
    return _round(np.where(x < 0, neg, 1.0 - neg), dtype)


@dataclass(frozen=True, slots=True)
class _Projection:
    value: object
    dtype: str
    kind: str
    bias: np.ndarray | None = None
    output_slice: slice | None = None

    @classmethod
    def from_source(cls, weight):
        if hasattr(weight, "trellis"):
            bias = getattr(weight, "bias", None)
            # EXL3 rounds its scaled product to the activation dtype before
            # adding the separately cast bias. The shared linear API is FP32.
            packed = SimpleNamespace(trellis=weight.trellis, suh=weight.suh, svh=weight.svh,
                                     codebook=getattr(weight, "codebook", "mul1"),
                                     out_scales=getattr(weight, "out_scales", None), bias=None)
            return cls(convert_linear(packed), "float32", "exl3", None if bias is None else as_f32(bias))
        elif hasattr(weight, "w_q"):
            kind = "affine"
        else:
            kind = "dense"
        dtype = _dtype(getattr(weight, "dtype", getattr(getattr(weight, "scales", None), "dtype", None)))
        return cls(convert_linear(weight), dtype, kind)

    def output_dtype(self, x_dtype: str) -> str:
        if self.kind == "dense":
            return self.dtype
        if self.kind == "affine":
            return _promote(x_dtype, self.dtype)
        return x_dtype

    def __call__(self, backend, x, x_dtype: str):
        if self.kind == "dense":
            x = _round(x, self.dtype)
        dtype = self.output_dtype(x_dtype)
        y = _round(linear(backend, x, self.value), dtype)
        if self.output_slice is not None:
            y = y[..., self.output_slice]
        return y if self.bias is None else _round(y + _round(self.bias, dtype), dtype)


@dataclass(frozen=True, slots=True)
class _HC:
    hc_norm: np.ndarray
    w_down: np.ndarray
    w_up: np.ndarray
    w_inject: np.ndarray | None
    down_dtype: str = "float32"
    inject_dtype: str = "float32"
    w_down_inject: np.ndarray | None = None

    def pack_down_inject(self, hidden, max_bytes):
        if self.w_inject is None or self.w_down.ndim != 2:
            return self
        rank, width = self.w_down.shape
        if (width != 4 * hidden or not 1 <= rank <= 1024 or self.w_up.shape != (width, rank)
                or self.w_inject.shape != (4, width) or (rank + 4) * width * 4 > max_bytes):
            return self if self.w_down_inject is None else replace(self, w_down_inject=None)
        if self.w_down_inject is not None:
            return self
        packed = np.concatenate((self.w_down, self.w_inject), axis=0, dtype=np.float32)
        # Host HC remains available for prefill; use views so the packed
        # runtime doesn't keep a second copy of either weight on the host.
        return replace(self, w_down=packed[:rank], w_inject=packed[rank:], w_down_inject=packed)

    def graph_weights(self):
        if self.w_down_inject is not None:
            return self.hc_norm, self.w_down_inject, self.w_up, None
        return self.hc_norm, self.w_down, self.w_up, self.w_inject

    @classmethod
    def from_source(cls, w):
        return cls(as_f32(w.hc_norm), as_f32(w.w_down), as_f32(w.w_up),
                   None if w.w_inject is None else as_f32(w.w_inject),
                   _dtype(w.w_down.dtype), _dtype(getattr(w.w_inject, "dtype", None)))


@dataclass(frozen=True, slots=True)
class _GDN:
    w_qkv: _Projection
    w_z: _Projection
    w_b: _Projection
    w_a: _Projection
    w_conv: np.ndarray
    dt_bias: np.ndarray
    A_log: np.ndarray
    norm_w: np.ndarray
    w_out: _Projection
    dt_dtype: str = "float32"

    @classmethod
    def from_source(cls, w):
        return cls(*(_Projection.from_source(p) for p in (w.w_qkv, w.w_z, w.w_b, w.w_a)),
                   *(as_f32(x) for x in (w.w_conv, w.dt_bias, w.A_log, w.norm_w)),
                   _Projection.from_source(w.w_out), _dtype(w.dt_bias.dtype))


@dataclass(frozen=True, slots=True)
class _QSA:
    w_q: _Projection
    w_k: _Projection
    w_v: _Projection
    w_o: _Projection
    q_norm: np.ndarray
    k_norm: np.ndarray

    @classmethod
    def from_source(cls, w):
        return cls(*(_Projection.from_source(p) for p in (w.w_q, w.w_k, w.w_v, w.w_o)),
                   as_f32(w.q_norm), as_f32(w.k_norm))


@dataclass(frozen=True, slots=True)
class _PLE:
    table: object
    multipliers: np.ndarray
    w_key: _Projection
    w_val: _Projection
    norm_key: np.ndarray
    norm_query: np.ndarray
    norm_conv: np.ndarray
    conv_w: np.ndarray


@dataclass(frozen=True, slots=True)
class _Layer:
    layer_idx: int
    attn_hc: _HC
    mlp_hc: _HC
    g_w: np.ndarray
    sh_g: _Projection
    sh_u: _Projection
    sh_d: _Projection
    sh_gate: _Projection
    attention: _GDN | _QSA
    ple: _PLE | None
    moe: object


def _pack_shared(layer):
    g, u = layer.sh_g, layer.sh_u
    if (g.kind == u.kind == "affine" and g.dtype == u.dtype and g.bias is u.bias is None
            and g.output_slice is u.output_slice is None and layer.sh_d.kind == "affine"):
        packed = pack_affine_pair(g.value, u.value)
        if packed is not None:
            mid = g.value.out_features
            return replace(layer, sh_g=replace(g, value=packed, output_slice=slice(0, mid)),
                           sh_u=replace(u, value=packed, output_slice=slice(mid, 2*mid)))
    return layer


@dataclass(frozen=True, slots=True)
class _Weights:
    config: _Config
    dtype: str
    embed_tokens: object
    layers: tuple[_Layer, ...]
    final_hc: _HC
    lm_head: _Projection


class Qwen4KVCache(NativeKVPair):
    """QSA storage, with physical positions independent of MRoPE positions."""

    def heads_tile(self, start, end):
        return tuple(a.swapaxes(0, 1) for a in self.tile(start, end))

    def active(self) -> tuple[np.ndarray, np.ndarray]:
        return self.heads_tile(0, self.seq_len)


@dataclass(slots=True)
class VulkanQwen4State(VulkanDecodeState):
    position: int = 0
    token_history: list[int] = field(default_factory=list)
    kv_caches: dict[int, Qwen4KVCache] = field(default_factory=dict)
    gdn_conv_states: dict[int, np.ndarray] = field(default_factory=dict)
    gdn_recurrent_states: dict[int, np.ndarray] = field(default_factory=dict)
    ple_conv_states: dict[int, np.ndarray] = field(default_factory=dict)
    rope_delta: int = 0
    last_hidden: np.ndarray | None = None
    last_logits: np.ndarray | None = None
    _device_storage: DeviceStorage | None = field(default=None, repr=False)
    _device_active: bool = field(default=False, repr=False)
    _closed: bool = field(default=False, repr=False)

    @property
    def seq_len(self) -> int:
        return self.position

    def fork(self, *, length=None, aux=None) -> VulkanQwen4State:
        self._check_open()
        length = self.position if length is None else length
        if length != self.position and aux is None:
            raise ValueError("A shorter fork requires a causal checkpoint")
        gdn_conv, recurrent, ple_conv, rope, hidden, logits = self._aux() if aux is None else aux

        def clone(x):
            return None if x is None else x.copy()

        return VulkanQwen4State(
            position=length, token_history=self.token_history[:length], rope_delta=rope,
            kv_caches=self._fork_caches(self.kv_caches, length),
            gdn_conv_states={i: x.copy() for i, x in gdn_conv.items()},
            gdn_recurrent_states={i: x.copy() for i, x in recurrent.items()},
            ple_conv_states={i: x.copy() for i, x in ple_conv.items()},
            last_hidden=clone(hidden), last_logits=clone(logits),
            _device_storage=self._device_storage, _device_active=self._device_active,
        )

    clone = fork

    @property
    def kv_nbytes(self) -> int:
        return sum(cache.memory_bytes() for cache in self.kv_caches.values())

    @property
    def kv_bf16_nbytes(self) -> int:
        return sum(cache.bf16_equivalent_bytes() for cache in self.kv_caches.values())

    def _caches(self):
        return self.kv_caches.values()

    def _aux(self):
        return (self.gdn_conv_states, self.gdn_recurrent_states, self.ple_conv_states,
                self.rope_delta, self.last_hidden, self.last_logits)

    def _set_aux(self, aux):
        (self.gdn_conv_states, self.gdn_recurrent_states, self.ple_conv_states,
         self.rope_delta, self.last_hidden, self.last_logits) = aux


def _mrope_axes(count: int, section: tuple[int, ...], interleaved: bool) -> np.ndarray:
    if len(section) != 3 or any(n < 0 for n in section):
        raise ValueError("mrope_section must contain three nonnegative sizes")
    if interleaved:
        axes = np.zeros(count, dtype=np.uint32)
        axes[1:3 * section[1]:3] = 1
        axes[2:3 * section[2]:3] = 2
        return axes
    if sum(section) != count:
        raise ValueError("Non-interleaved mrope_section must sum to half the rotary dimension")
    return np.repeat(np.arange(3, dtype=np.uint32), section)


def _prime_sizes(cfg: _Config) -> np.ndarray:
    def prime(p):
        return p >= 2 and (p == 2 or p % 2 and all(p % d for d in range(3, isqrt(p) + 1, 2)))

    p = max(2, cfg.ngram_vocab_size_base)
    sizes = []
    for _ in range((cfg.ngram_size - 1) * cfg.heads_per_ngram):
        while not prime(p):
            p += 1
        sizes.append(p)
        p += 1
    return np.asarray(sizes, dtype=np.int64)


def _ngram_multipliers(vocab: int, size: int) -> np.ndarray:
    mask, gamma = (1 << 64) - 1, 0x9E3779B97F4A7C15
    bound = max(1, ((1 << 63) - 1) // max(vocab, 1) // 2)
    mults = []
    for i in range(size):
        v = (42 + gamma * (i + 2)) & mask
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
        mults.append(2 * ((v ^ (v >> 31)) % bound) + 1)
    return np.asarray(mults, dtype=np.int64)


class VulkanQwen4Runtime(NativeRuntime):
    """Hybrid GDN/QSA, HC, routed MoE and optional Hayate PLE on Vulkan."""

    def __init__(self, weights: _Weights, *, backend=None, prefill_chunk_size=None, kv_bits=None, vision_encoder=None):
        cfg = weights.config
        if cfg.hc_count <= 0:
            raise ValueError("Qwen4 HC stream count must be positive")
        if cfg.num_hidden_layers != len(cfg.layer_types) or len(weights.layers) != cfg.num_hidden_layers:
            raise ValueError("Qwen4 layer count and layer_types disagree")
        if not 1 <= cfg.num_experts_per_tok <= cfg.num_experts:
            raise ValueError("Invalid Qwen4 top-k expert count")
        super().__init__(cfg, backend=backend, prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits)
        self.vision_encoder = vision_encoder
        self._rot_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        if not 0 <= self._rot_dim <= cfg.head_dim or self._rot_dim % 2:
            raise ValueError("Qwen4 partial rotary dimension must be even and within the QSA head")
        self._inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, self._rot_dim, 2, dtype=np.float32)
                                                 / max(1, self._rot_dim)))
        self._axes = _mrope_axes(len(self._inv_freq), cfg.mrope_section, cfg.mrope_interleaved)
        tables = [layer.ple.table for layer in weights.layers if layer.ple is not None]
        if tables:
            if cfg.ngram_size < 2 or cfg.heads_per_ngram < 1:
                raise ValueError("Qwen4 PLE requires at least bigrams and one head per n-gram")
            self._ple_sizes = _prime_sizes(cfg)
            self._ple_offsets = np.cumsum(self._ple_sizes) - self._ple_sizes
            rows = int(self._ple_sizes.sum())
            for table in tables:
                shape = table.shape if isinstance(table, np.ndarray) else (
                    getattr(table, "num_rows", rows), getattr(table, "dim", cfg.ple_row_dim),
                )
                if len(shape) != 2 or shape[0] < rows or shape[1] != cfg.ple_row_dim:
                    raise ValueError(f"Qwen4 PLE table must contain at least {rows} rows of width {cfg.ple_row_dim}")

        from ._vulkan_decode_graphs import prepare_qwen
        from ._vulkan_indexed_moe import prepare_indexed_layers
        from .vulkan_backend import VulkanBackend

        try:
            can_pack_hc = (cfg.hc_count == 4 and isinstance(self.backend, VulkanBackend)
                           and self.backend.supports_hc_down_inject())
            max_bytes = self.backend.storage_buffer_limits()[0] if can_pack_hc else 0

            def pack(hc):
                return hc.pack_down_inject(cfg.hidden_size, max_bytes)

            layers = tuple(_pack_shared(replace(layer, attn_hc=pack(layer.attn_hc), mlp_hc=pack(layer.mlp_hc)))
                           for layer in weights.layers)
            weights = self.weights = replace(weights, layers=layers, final_hc=pack(weights.final_hc))
            graph_weights = (weight for layer in weights.layers for hc in (layer.attn_hc, layer.mlp_hc)
                             if cfg.hc_count == 4 and hc.w_down.shape[0] <= 1024 for weight in hc.graph_weights())
            self._decode_indexed_experts = {}
            self._prepare_weights((weights.layers, weights.lm_head), graph_weights=graph_weights,
                                  prepare_indexed=lambda: prepare_indexed_layers(self, "qwen"))
            prepare_qwen(self)
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_qwen4_weights(
        cls, weights, *, backend=None, prefill_chunk_size=None, kv_bits=None, ple_hple_path=None, vision_encoder=None,
    ) -> VulkanQwen4Runtime:
        """Convert Metal-style weights (or equivalent duck types) to native buffers.

        Supports dense experts, signed block-64 HERO buckets, and fused EXL3
        experts. An explicit `.hple` path overrides the source PLE table; any
        opened Zig table belongs to the new runtime, not the source model.
        A supplied `gather(ids)` handle without a file path is borrowed.
        """
        cfg = _Config.from_source(weights.config)
        dtype = _dtype(weights.dtype)
        if dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"Unsupported Qwen4 activation dtype {weights.dtype!r}")

        def projection(obj, name):
            return _Projection.from_source(getattr(obj, name))

        with ExitStack() as cleanup:
            layers = []
            for i, layer in enumerate(weights.layers):
                if layer.layer_idx != i or i >= len(cfg.layer_types) or cfg.layer_types[i] != layer.layer_type:
                    raise ValueError("Qwen4 source layers must match the configured order and types")
                if layer.layer_type == "linear_attention" and layer.gdn is not None:
                    attention = _GDN.from_source(layer.gdn)
                elif layer.layer_type == "full_attention" and layer.qsa is not None:
                    attention = _QSA.from_source(layer.qsa)
                else:
                    raise ValueError(f"Invalid Qwen4 attention at layer {i}: {layer.layer_type!r}")

                ple = None
                if (src := getattr(layer, "ple", None)) is not None:
                    table = _convert_ple_table(src.table, ple_hple_path, cleanup)
                    mults = np.asarray(src.multipliers, dtype=np.int64)
                    if mults.shape != (cfg.ngram_size,):
                        raise ValueError("Invalid Qwen4 PLE multipliers")
                    ple = _PLE(table, mults.copy(), projection(src, "w_key"), projection(src, "w_val"),
                               as_f32(src.norm_key), as_f32(src.norm_query), as_f32(src.norm_conv), as_f32(src.conv_w))

                bank = getattr(layer, "moe_bank", None)
                if bank is None:
                    if layer.dense_exp_gu is None or layer.dense_exp_dn is None:
                        raise ValueError(f"Qwen4 layer {i} has no routed expert weights")
                    moe = _RoutedProjections.from_dense(layer.dense_exp_gu, layer.dense_exp_dn)
                elif hasattr(bank, "gate_up") and hasattr(bank, "down"):
                    moe = _convert_hero(bank.gate_up, bank.down, dtype)
                elif hasattr(bank, "experts"):
                    pairs = [bank.experts[j] for j in range(cfg.num_experts)]
                    if any(len(pair) != 2 for pair in pairs):
                        raise ValueError("Qwen4 EXL3 experts must have fused gate/up and down projections")
                    gu, dn = zip(*pairs)
                    moe = _RoutedProjections(tuple(map(_Projection.from_source, gu)),
                                             tuple(map(_Projection.from_source, dn)))
                else:
                    moe = convert_moe(bank)
                if hasattr(moe, "close"):
                    cleanup.callback(moe.close)
                layers.append(_Layer(
                    i, _HC.from_source(layer.attn_hc), _HC.from_source(layer.mlp_hc), as_f32(layer.g_w),
                    *(projection(layer, n) for n in ("sh_g", "sh_u", "sh_d", "sh_gate")), attention, ple, moe,
                ))

            if ple_hple_path is not None and not any(layer.ple is not None for layer in layers):
                raise ValueError("PLE path supplied for Qwen4 weights without PLE projections")
            native = _Weights(cfg, dtype, convert_linear(weights.embed_tokens), tuple(layers),
                              _HC.from_source(weights.final_hc), projection(weights, "lm_head"))
            runtime = cls(native, backend=backend, prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits,
                          vision_encoder=vision_encoder)
            runtime._cleanup.callback(cleanup.pop_all().close)
            return runtime

    def new_state(self) -> VulkanQwen4State:
        with self._lock:
            self._require_open()
            return VulkanQwen4State(
                kv_caches={layer.layer_idx: Qwen4KVCache(self.kv_bits) for layer in self.weights.layers
                           if isinstance(layer.attention, _QSA)}, _device_storage=self._state_storage,
            )

    def _can_record_decode(self, state, count):
        cfg = self.cfg
        return (KV_TILE >= 64 and cfg.hc_count == 4 and cfg.linear_key_head_dim <= 1024 and cfg.head_dim <= 1024
                and all(isinstance(layer.moe, (_RoutedProjections, RoutedMoE, _TypedRoutedHero, HeroMoE)) for layer in self.weights.layers))

    def _record_decode_block(self, ids, state, logits_mode, **kwargs):
        from ._vulkan_decode_graphs import qwen_decode

        return qwen_decode(self, ids, state, logits_mode, **kwargs)

    def _hc(self, h: np.ndarray, w: _HC):
        cfg, dtype = self.cfg, self.weights.dtype
        if cfg.hc_count == 4 and len(w.w_down) <= 1024:
            rounding = (dtype, _promote(dtype, w.down_dtype), _promote(dtype, w.inject_dtype))
            return self.backend.hc_gated_residual(h, w.hc_norm, w.w_down, w.w_up, w.w_inject,
                                                  cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps, rounding=rounding)
        # Nonstandard stream counts/ranks cannot use the four-stream shader.
        norm = self._group_norm(h, w.hc_norm).reshape(h.shape)

        def dot(weight, rows):
            # Keep GEMV accumulation unchanged between a batch and decode.
            return np.stack([weight @ row for row in rows])

        down = _round(dot(w.w_down, norm), _promote(dtype, w.down_dtype)) / cfg.hc_count
        mix = sigmoid(dot(w.w_up, down * sigmoid(down)))
        x = _round((mix * norm).reshape(len(h), cfg.hc_count, cfg.hidden_size).mean(axis=1), dtype)
        if w.w_inject is None:
            return x
        inject = _round(dot(w.w_inject, norm), _promote(dtype, w.inject_dtype)) / cfg.hc_count
        return x, h, 2.0 * sigmoid(inject)

    def _inject(self, h_prev, out, inject):
        width = self.cfg.hidden_size
        h = h_prev.reshape(len(h_prev), self.cfg.hc_count, width)
        return _round((h + inject[..., None] * out[:, None, :]).reshape(h_prev.shape), self.weights.dtype)

    def _run_gdn(self, w: _GDN, x, history, recurrent, trace, projected=None):
        cfg, dtype, backend = self.cfg, self.weights.dtype, self._ops
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        qkv, z, b, a = projected if projected is not None else (p(backend, x, dtype) for p in (w.w_qkv, w.w_z, w.w_b, w.w_a))
        rows = len(qkv)
        c, padded = causal_conv(qkv, history, w.w_conv[:, 0, :].T)
        q, k, v = np.split(_round(c * sigmoid(c), dtype), (nk * dk, 2 * nk * dk), axis=-1)
        rounding = (dtype, _promote(w.w_a.output_dtype(dtype), w.dt_dtype), w.w_b.output_dtype(dtype))
        # Only the causal recurrence is sequential; all learned projections
        # around it are submitted once for the block.
        rec_rows = []
        y = np.empty((rows, nv, dv), dtype=np.float32)
        for i in range(rows):
            value, recurrent = backend.gdn_decode_step(
                q[i].reshape(1, 1, nk, dk), k[i].reshape(1, 1, nk, dk), v[i].reshape(1, 1, nv, dv),
                a[i].reshape(1, 1, nv), b[i].reshape(1, 1, nv), w.A_log, w.dt_bias, recurrent, rounding=rounding,
            )
            y[i] = value[0, 0]
            if trace:
                rec_rows.append(recurrent)
        norm = backend.rmsnorm_gated_sigmoid(_round(y, dtype), z.reshape(y.shape), w.norm_w, eps=cfg.rms_norm_eps)
        out = w.w_out(backend, _round(norm.reshape(rows, -1), dtype), dtype)
        return out, padded, recurrent, rec_rows

    def _run_qsa(self, w: _QSA, x, cache: Qwen4KVCache, rope_pos, projected=None):
        cfg, dtype, backend = self.cfg, self.weights.dtype, self._ops
        nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        qg, k_raw, v = projected if projected is not None else (p(backend, x, dtype) for p in (w.w_q, w.w_k, w.w_v))
        rows = len(qg)
        qg, k_raw, v = qg.reshape(rows, nh, 2 * hd), k_raw.reshape(rows, nkv, hd), v.reshape(rows, nkv, hd)
        q_dtype, k_dtype = w.w_q.output_dtype(dtype), w.w_k.output_dtype(dtype)
        q = _round(backend.rmsnorm(qg[..., :hd], w.q_norm, cfg.rms_norm_eps, add_one=True), q_dtype)
        k = _round(backend.rmsnorm(k_raw, w.k_norm, cfg.rms_norm_eps, add_one=True), k_dtype)
        if self._rot_dim:
            phase = np.asarray(rope_pos, dtype=np.float32)[..., None] * self._inv_freq
            axes = self._axes if phase.ndim == 3 else None
            q = _round(backend.rope_mrope(q.swapaxes(0, 1), phase, self._rot_dim, axis_map=axes).swapaxes(0, 1), q_dtype)
            k = _round(backend.rope_mrope(k.swapaxes(0, 1), phase, self._rot_dim, axis_map=axes).swapaxes(0, 1), k_dtype)
        start = cache.seq_len
        cache.append_batch(k, v)
        scale = hd ** -0.5
        attn = np.stack([
            backend.sdpa_decode(query, *cache.heads_tile(0, end), scale=scale) if end <= KV_TILE
            else tiled_sdpa(query, end, scale, cache.heads_tile)
            for end, query in enumerate(q, start + 1)
        ])
        return w.w_o(backend, _round(_round(attn, q_dtype) * sigmoid(qg[..., hd:]), dtype).reshape(rows, -1), dtype)

    def _run_moe(self, layer: _Layer, x, projected=None):
        cfg, dtype, backend = self.cfg, self.weights.dtype, self._ops
        if projected is not None:
            g, u, gate = projected
        elif layer.sh_g.output_slice is not None and layer.sh_g.value is layer.sh_u.value:
            combined = replace(layer.sh_g, output_slice=None)(backend, x, dtype)
            g, u = combined[..., layer.sh_g.output_slice], combined[..., layer.sh_u.output_slice]
            gate = layer.sh_gate(backend, x, dtype)
        else:
            g, u, gate = (p(backend, x, dtype) for p in (layer.sh_g, layer.sh_u, layer.sh_gate))
        g_dtype = layer.sh_g.output_dtype(dtype)
        sh_dtype = _promote(g_dtype, layer.sh_u.output_dtype(dtype))
        hid = _round(_round(g * _activation_sigmoid(g, g_dtype), g_dtype) * u, sh_dtype)
        shared_gate = _activation_sigmoid(gate, layer.sh_gate.output_dtype(dtype))
        shared = shared_gate * layer.sh_d(backend, hid, sh_dtype)
        logits = np.stack([layer.g_w @ row for row in x])
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        ids, weights = route(probs, cfg.num_experts_per_tok, cfg.norm_topk_prob)
        if isinstance(layer.moe, _RoutedProjections):
            moe = layer.moe
            routed = backend.routed_exl3(x, ids, weights, lambda g, v, e, **kw: (
                qwen_exl3_expert(g, v, moe.gu[e], moe.dn[e], dtype, **kw)))
            if routed is None:
                routed = moe(backend, x, ids, weights, dtype)
        elif isinstance(layer.moe, _TypedRoutedHero):
            routed = layer.moe(backend, x, ids, weights)
        else:
            routed = batch_moe(layer.moe, backend, x, ids, weights)
        return _round(routed + shared, dtype)

    def _group_norm(self, x, w):
        cfg = self.cfg
        x = x.reshape(len(x), cfg.hc_count, cfg.hidden_size)
        if w.size == cfg.hidden_size:
            y = self.backend.rmsnorm(x, w, cfg.rms_norm_eps, add_one=True)
        else:
            y = np.stack([self.backend.rmsnorm(a, b, cfg.rms_norm_eps, add_one=True)
                          for a, b in zip(x.swapaxes(0, 1), w.reshape(x.shape[1:]), strict=True)], axis=1)
        return _round(y, self.weights.dtype)

    def _run_ple(self, w: _PLE, h, tokens, state, history):
        cfg, dtype, backend = self.cfg, self.weights.dtype, self._ops
        mixed = ngram_hashes(tokens, state.token_history, cfg.ngram_size, cfg.eos_token_id, w.multipliers)
        ids = np.repeat(mixed, cfg.heads_per_ngram, axis=-1) % self._ple_sizes + self._ple_offsets
        raw = w.table.gather(ids.ravel()) if hasattr(w.table, "gather") else w.table[ids]
        emb = _round(np.asarray(raw).reshape(len(h), -1), dtype)
        kn = self._group_norm(w.w_key(backend, emb, dtype), w.norm_key)
        qn = self._group_norm(h, w.norm_query)
        val = w.w_val(backend, emb, dtype)
        gate = np.sum(kn * qn, axis=-1, keepdims=True) / sqrt(cfg.hidden_size)
        gate = np.sign(gate) * np.sqrt(np.maximum(np.abs(gate), 1e-6))
        gv = _round(sigmoid(gate) * val[:, None, :], dtype).reshape(h.shape)
        conv, padded = causal_conv(self._group_norm(gv, w.norm_conv).reshape(h.shape), history,
                                   w.conv_w[:, 0, :].T, cfg.ngram_size)
        return _round(_round(h + gv, dtype) + _round(conv * sigmoid(conv), dtype), dtype), padded

    def _forward(self, ids, state, logits_mode, *, trace, position_ids=None, inputs_embeds=None, graph_decode=False):
        dtype, size = self.weights.dtype, len(ids)
        embeds = embedding(self.weights.embed_tokens, ids) if inputs_embeds is None else inputs_embeds
        h = _round(np.tile(embeds, (1, self.cfg.hc_count)), dtype)
        positions = state.position + np.arange(size)
        rope_pos = positions + state.rope_delta if position_ids is None else position_ids
        # Another chunk may have seen a larger W/H coordinate (e.g. W wraps
        # between two spatial rows). Preserve that maximum for decode/trim.
        rope_max = None if position_ids is None else np.maximum.accumulate(
            np.maximum(position_ids.max(axis=0), state.position + state.rope_delta - 1)
        )
        gdn_conv, recurrent, ple_conv = {}, {}, {}
        for layer in self.weights.layers:
            i = layer.layer_idx
            if layer.ple is not None:
                h, padded = self._run_ple(layer.ple, h, ids, state, state.ple_conv_states.get(i))
                if padded is not None:
                    ple_conv[i] = padded
            a = layer.attention
            is_gdn = isinstance(a, _GDN)
            projected = None
            if graph_decode:
                projections = (a.w_qkv, a.w_z, a.w_b, a.w_a) if is_gdn else (a.w_q, a.w_k, a.w_v)
                projected = qwen_attention(self, h, layer.attn_hc, projections)
            if projected is None:
                x, prev, inj = self._hc(h, layer.attn_hc)
                x = _round(x, dtype)
            else:
                inj, *projected = projected
                x, prev = None, h
            if is_gdn:
                out, padded, rec, rec_rows = self._run_gdn(
                    a, x, state.gdn_conv_states.get(i), state.gdn_recurrent_states.get(i), trace, projected,
                )
                recurrent[i] = rec_rows if trace else rec
                if padded is not None:
                    gdn_conv[i] = padded
            else:
                out = self._run_qsa(a, x, state.kv_caches[i], rope_pos, projected)
            h = self._inject(prev, out, inj)
            projected = qwen_mlp(self, h, layer) if graph_decode else None
            if projected is None:
                x, prev, inj = self._hc(h, layer.mlp_hc)
            else:
                x, inj, *projected = projected
                prev = h
            h = self._inject(prev, self._run_moe(layer, _round(x, dtype), projected), inj)
        logits = None
        if logits_mode != "none":
            last = h if logits_mode in ("all", "hidden_all") else h[-1:]
            x = _round(self._hc(last, self.weights.final_hc), dtype)
            if logits_mode.startswith("hidden_"):
                logits = x
            else:
                head = self.weights.lm_head
                selected = (self._ops.record_graph(x, lambda g, v: (qwen_greedy_head(g, v, head, dtype),))
                            if logits_mode == "argmax" and self._ops.lm_head_argmax else None)
                if selected is not None:
                    logits = selected[0]
                else:
                    logits = head(self._ops, x, dtype)
                    if logits_mode == "argmax":
                        logits = np.array([[np.argmax(logits)]], dtype=np.int32)

        def aux(retained):
            i = retained - 1
            return (
                {**state.gdn_conv_states, **{k: conv_tail(v, size, retained) for k, v in gdn_conv.items()}},
                {**state.gdn_recurrent_states, **{k: v[i] if trace else v for k, v in recurrent.items()}},
                {**state.ple_conv_states, **{k: conv_tail(v, size, retained) for k, v in ple_conv.items()}},
                state.rope_delta if rope_max is None else int(rope_max[i]) - int(positions[i]),
                h[i].copy(), None if logits_mode not in ("all", "last") else logits[i if logits_mode == "all" else -1].copy(),
            )

        checkpoints = [aux(i) for i in range(1, size + 1)] if trace else None
        state._set_aux(checkpoints[-1] if trace else aux(size))
        return logits, checkpoints

    def prefill_multimodal(
        self, input_ids, state: VulkanQwen4State, *,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
    ) -> np.ndarray:
        """Scatter image/video features, applying 3D mRoPE but retaining IDs for PLE."""
        from .qwen4_vision import compute_mrope_position_ids

        ids = self._check_ids(input_ids)
        c, encoder = self.cfg, self.vision_encoder
        media = []
        for name, token_id, pixels, grid in (
            ("image", c.image_token_id, pixel_values, image_grid_thw),
            ("video", c.video_token_id, pixel_values_videos, video_grid_thw),
        ):
            indices = np.flatnonzero(ids == token_id)
            if pixels is None and grid is None and not len(indices):
                continue
            if pixels is None or grid is None or not len(indices):
                raise ValueError(f"{name} pixels, grid and placeholder tokens must be provided together")
            media.append((name, indices, pixels, grid))
        if not media:
            return self.prefill(ids, state)
        if encoder is None:
            raise ValueError("Qwen4 runtime has no vision encoder")

        with self._lock:
            self._require_open()
            start = time.perf_counter()
            positions, _ = compute_mrope_position_ids(
                ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                vision_start_token_id=c.vision_start_token_id, image_token_id=c.image_token_id,
                video_token_id=c.video_token_id, spatial_merge_size=encoder.config.spatial_merge_size,
            )
            positions += state.seq_len + state.rope_delta
            encoded = []
            for name, indices, pixels, grid in media:
                features = as_f32(encoder(pixels, np.asarray(grid).reshape(-1, 3)))
                expected = (len(indices), c.hidden_size)
                if features.shape != expected:
                    raise ValueError(f"{name} encoder output shape {features.shape} does not match {expected}")
                encoded.append((indices, features))

            chunk = self.prefill_chunk_size or 64
            for i in range(0, len(ids), chunk):
                end = min(i + chunk, len(ids))
                embeds = None
                for indices, features in encoded:
                    lo, hi = np.searchsorted(indices, (i, end))
                    if lo < hi:
                        if embeds is None:
                            embeds = embedding(self.weights.embed_tokens, ids[i:end])
                        embeds[indices[lo:hi] - i] = features[lo:hi]
                logits = self._consume(ids[i:end], state, logits_mode="last" if end == len(ids) else "none",
                                       position_ids=positions[:, i:end], inputs_embeds=embeds)
            self._prefill_tokens += len(ids)
            self._prefill_seconds += time.perf_counter() - start
        return logits[-1]

    def step(self, input_ids, state: VulkanQwen4State, *, position_ids=None, inputs_embeds=None,
             last_only: bool = False, return_hidden: bool = False) -> np.ndarray:
        """Consume tokens with optional absolute `(T,H,W)` positions / embeddings.

        Callers with precomputed vision features can supply them in
        `inputs_embeds` while retaining the token IDs for PLE. As on Metal,
        decode then continues after the max mRoPE
        position, not after the physical number of KV entries.
        """
        ids = self._check_ids(input_ids)
        if position_ids is not None:
            position_ids = np.asarray(position_ids)
            if position_ids.shape != (3, len(ids)) or position_ids.dtype.kind not in "iu" or (position_ids < 0).any():
                raise ValueError(f"position_ids must be nonnegative integers of shape (3, {len(ids)})")
        if inputs_embeds is not None:
            inputs_embeds = as_f32(inputs_embeds)
            if inputs_embeds.shape != (len(ids), self.cfg.hidden_size):
                raise ValueError(f"inputs_embeds must have shape ({len(ids)}, {self.cfg.hidden_size})")
        with self._lock:
            logits = self._consume(ids, state, logits_mode=head_mode(last_only, return_hidden),
                                   position_ids=position_ids, inputs_embeds=inputs_embeds)
        return logits[None, ...]


def _convert_ple_table(table, path, cleanup: ExitStack):
    if path is None and isinstance(table, (str, PathLike)):
        path = table
    elif path is None and getattr(table, "block_size", 128) == 128:
        path = getattr(table, "path", None)
    if path is not None:
        zig_table = PLETable(path)
        cleanup.callback(zig_table.close)
        return zig_table
    if hasattr(table, "gather"):
        return table
    if hasattr(table, "decode_rows"):
        # The legacy CPU fixture can use a non-128 block size (Zig's native
        # codec is block-128). Materialize only a bounded, tiny fixture.
        rows, dim = getattr(table, "num_rows", 0), getattr(table, "dim", 0)
        if 0 < rows * dim <= 1024**2:
            return as_f32(table.decode_rows(np.arange(rows, dtype=np.int64)))
        raise ValueError("Qwen4 PLE conversion needs a block-128 .hple path or a native gather handle")
    return as_f32(table)


@dataclass(frozen=True, slots=True)
class _RoutedProjections:
    """Apply projection and SwiGLU rounding before the FP32 weighted sum."""

    gu: tuple[_Projection, ...]
    dn: tuple[_Projection, ...]

    @classmethod
    def from_dense(cls, gu, dn):
        if len(gu.shape) != 3 or len(dn.shape) != 3 or gu.shape[0] != dn.shape[0]:
            raise ValueError("Qwen4 dense expert weights must be [experts, out, in]")
        return cls(tuple(_Projection.from_source(gu[i]) for i in range(gu.shape[0])),
                   tuple(_Projection.from_source(dn[i]) for i in range(dn.shape[0])))

    def __call__(self, backend, x, ids, weights, dtype):
        def forward(expert, rows):
            gu = self.gu[expert](backend, rows, dtype)
            gu_dtype = self.gu[expert].output_dtype(dtype)
            hidden = _round(backend.fused_swiglu(gu), gu_dtype)
            return self.dn[expert](backend, hidden, gu_dtype)

        return grouped_experts(x, ids, weights, forward)


def _convert_hero(gu, dn, dtype):
    if dtype == "float32":
        return convert_moe(gu, dn)
    # The resident path keeps all intermediates in FP32. For mixed-bitrate
    # low-precision checkpoints preserve the casts in the Metal FWHT, QMM and
    # SwiGLU while still executing each expert kernel on Vulkan.
    return _TypedRoutedHero(HeroProjection(gu), HeroProjection(dn), dtype)


class _TypedRoutedHero:
    def __init__(self, gate_up, down, dtype):
        self.dtype = dtype
        self.gu = self._map(gate_up)
        self.dn = self._map(down)
        if self.gu.keys() != self.dn.keys():
            raise ValueError("HERO gate/up and down expert IDs must match")
        self.gu_signs, self.dn_signs = gate_up.signs_mx, down.signs_mx
        self.gu_cast = len(gate_up.buckets) > 1
        self.dn_cast = len(down.buckets) > 1

    @staticmethod
    def _map(projection):
        if not (projection.use_hadamard and projection.use_fwht_kernel and projection.signs_mx is not None):
            raise ValueError("Vulkan HERO requires signed block-64 FWHT projections")
        experts = {}
        for bucket in projection.buckets:
            for i, expert in enumerate(bucket.expert_ids):
                experts[int(expert)] = AffineLinear(bucket.w_q[i], bucket.scales[i], bucket.biases[i],
                                                     bucket.bits, bucket.group_size)
        if experts.keys() != set(range(projection.num_experts)):
            raise ValueError("HERO buckets must cover every expert")
        return experts

    def resident_weights(self):
        return self.gu, self.dn

    @staticmethod
    def _projection_dtype(weight, activation, force_cast):
        return activation if force_cast else _promote(activation, "float16")

    def __call__(self, backend, h, ids, weights):
        x = _round(backend.fwht64_signed(h, self.gu_signs), self.dtype)

        def forward(expert, rows):
            gu_w, dn_w = self.gu[expert], self.dn[expert]
            gu_dtype = self._projection_dtype(gu_w, self.dtype, self.gu_cast)
            dn_dtype = self._projection_dtype(dn_w, gu_dtype, self.dn_cast)
            gu = _round(linear(backend, rows, gu_w), gu_dtype)
            hidden = _round(backend.fused_swiglu(gu), gu_dtype)
            down = _round(backend.fwht64_signed(hidden, self.dn_signs), gu_dtype)
            return _round(linear(backend, down, dn_w), dn_dtype)

        return grouped_experts(x, ids, weights, forward)


def _pack_synthetic_hero(w: np.ndarray):
    """Generate ordinary mixed-rate affine buckets in the signed FWHT domain."""
    signs = np.random.default_rng(42).choice(np.array([-1, 1], dtype=np.float32), 64)
    rot = np.ones((1, 1), dtype=np.float32)
    while rot.shape[0] < 64:
        rot = np.block([[rot, rot], [rot, -rot]])
    rotated = w.reshape(*w.shape[:-1], -1, 64) @ (signs[:, None] * rot * 0.125)
    buckets = []
    for bits, ids in zip((4, 3, 2), np.array_split(np.arange(len(w), dtype=np.int32), 3)):
        if not len(ids):
            continue
        rows = rotated[ids]
        low = rows.min(axis=-1, keepdims=True)
        scale = np.maximum((rows.max(axis=-1, keepdims=True) - low) / ((1 << bits) - 1), 1e-8)
        codes = np.clip(np.rint((rows - low) / scale), 0, (1 << bits) - 1).astype(np.uint32)
        words = np.zeros((*rows.shape[:-1], 2 * bits), dtype=np.uint32)
        for col in range(64):
            word, shift = divmod(col * bits, 32)
            words[..., word] |= codes[..., col] << shift
            if shift + bits > 32:
                words[..., word + 1] |= codes[..., col] >> (32 - shift)
        buckets.append(SimpleNamespace(bits=bits, group_size=64, expert_ids=ids,
                                       w_q=words.reshape(*rows.shape[:2], -1), scales=scale[..., 0].astype(np.float16),
                                       biases=low[..., 0].astype(np.float16)))
    return SimpleNamespace(buckets=buckets, num_experts=len(w), signs_mx=signs, use_hadamard=True,
                           use_fwht_kernel=True, nbytes=sum(b.w_q.nbytes + b.scales.nbytes + b.biases.nbytes
                                                          for b in buckets))


def build_synthetic_vulkan_qwen4(
    work_dir: str | Path | None = None, *, seed: int = 1234, dtype="float32",
    use_hadamard_moe: bool = False, use_hayate_ple: bool = False,
    ple_hple_path: str | Path | None = None, ple_bpw: float = 2.5,
    prefill_chunk_size: int | None = None, kv_bits: int | None = None, backend=None, vision_encoder=None,
    hc_count: int = 4, hc_lowrank: int = 16,
    hidden_size: int = 64, num_layers: int = 2, vocab_size: int = 256, num_experts: int = 12, top_k: int = 3,
) -> VulkanQwen4Runtime:
    """Build a tiny deterministic Qwen4 GDN + QSA model with routed experts.

    Defaults to in-memory PLE and dense experts so only Vulkan is required.
    `use_hadamard_moe=True` exercises mixed-bitrate HERO; `use_hayate_ple=True`
    uses a Zig-packed PLE table or an explicitly supplied compatible file.
    """
    dtype = _dtype(dtype)
    if dtype not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"Unsupported Qwen4 activation dtype {dtype!r}")
    if not 1 <= hc_count <= 8 or not 1 <= hc_lowrank <= 1024:
        raise ValueError("Synthetic Vulkan HC requires 1–8 streams and rank in [1, 1024]")
    if min(hidden_size, num_layers, vocab_size) <= 0 or not 1 <= top_k <= num_experts:
        raise ValueError("Invalid synthetic Qwen4 dimensions or top-k routing")
    if vision_encoder is not None and vocab_size < 5:
        raise ValueError("Synthetic Qwen4 vision requires space for four special token IDs")
    if use_hadamard_moe and hidden_size % 64:
        raise ValueError("Synthetic HERO needs hidden_size divisible by 64")
    use_hayate_ple |= ple_hple_path is not None
    if use_hayate_ple and num_layers < 2:
        raise ValueError("Synthetic Hayate PLE needs at least two Qwen4 layers")
    cfg = _Config(model_name=f"Qwen/Qwen4-Synthetic-{num_layers}L", hc_count=hc_count, hc_lowrank=hc_lowrank,
                  hidden_size=hidden_size, num_hidden_layers=num_layers, vocab_size=vocab_size,
                  num_experts=num_experts, num_experts_per_tok=top_k,
                  layer_types=tuple("full_attention" if i % 2 else "linear_attention" for i in range(num_layers)),
                  moe_intermediate_size=64 if use_hadamard_moe else 32, ple_layer_index=1 if num_layers >= 2 else None,
                  ple_row_dim=128 if use_hayate_ple else 32,
                  vision_start_token_id=vocab_size - 4, vision_end_token_id=vocab_size - 3,
                  image_token_id=vocab_size - 2, video_token_id=vocab_size - 1)
    rng = np.random.default_rng(seed)
    width, hidden, rank = cfg.hc_count * cfg.hidden_size, cfg.hidden_size, cfg.hc_lowrank

    def w(shape, scale=0.05):
        return _round((rng.standard_normal(shape) * scale).astype(np.float32), dtype)

    def proj(shape, scale=0.05):
        return to_proj(w(shape, scale))

    def to_proj(value):
        return _Projection(convert_linear(bf16_bits(value) if dtype == "bfloat16" else value), dtype, "dense")

    def hc(inject=True):
        return _HC(w((width,), 0.02), w((rank, width)), w((width, rank)),
                   w((cfg.hc_count, width)) if inject else None, dtype, dtype)

    with ExitStack() as cleanup:
        layers = []
        for i, layer_type in enumerate(cfg.layer_types):
            router = w((cfg.num_experts, hidden), 0.1)
            mid = cfg.moe_intermediate_size
            gu = w((cfg.num_experts, 2 * mid, hidden))
            dn = w((cfg.num_experts, hidden, mid))
            if use_hadamard_moe:
                moe = _convert_hero(_pack_synthetic_hero(gu), _pack_synthetic_hero(dn), dtype)
                if hasattr(moe, "close"):
                    cleanup.callback(moe.close)
            else:
                moe = _RoutedProjections(tuple(map(to_proj, gu)), tuple(map(to_proj, dn)))
            if layer_type == "linear_attention":
                key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
                val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
                gates = cfg.linear_num_value_heads
                conv_dim = 2 * key_dim + val_dim
                attention = _GDN(proj((conv_dim, hidden)), proj((val_dim, hidden)), proj((gates, hidden)),
                                 proj((gates, hidden)), w((conv_dim, 1, cfg.linear_conv_kernel_dim), 0.1),
                                 w((gates,)), w((gates,), 0.1), w((cfg.linear_value_head_dim,)), proj((hidden, val_dim)), dtype)
            else:
                q_dim = cfg.num_attention_heads * cfg.head_dim
                kv_dim = cfg.num_key_value_heads * cfg.head_dim
                attention = _QSA(proj((2 * q_dim, hidden)), proj((kv_dim, hidden)), proj((kv_dim, hidden)),
                                 proj((hidden, q_dim)), w((cfg.head_dim,), 0.02), w((cfg.head_dim,), 0.02))
            ple = None
            if i == cfg.ple_layer_index:
                sizes = _prime_sizes(cfg)
                dims = len(sizes) * cfg.ple_row_dim
                table = (rng.standard_normal((int(sizes.sum()), cfg.ple_row_dim)) * 0.1).astype(np.float32)
                if use_hayate_ple:
                    if ple_hple_path is None:
                        directory = Path(work_dir) if work_dir else Path(cleanup.enter_context(TemporaryDirectory()))
                        directory.mkdir(parents=True, exist_ok=True)
                        path = directory / f"synthetic_qwen4_ple_{seed}_{ple_bpw:g}.hple"
                        table = PLETable.pack_array(path, table, bpw=ple_bpw, block_size=128, backend="zig")
                        cleanup.callback(table.close)
                    else:
                        table = _convert_ple_table(table, ple_hple_path, cleanup)
                ple = _PLE(table, _ngram_multipliers(cfg.vocab_size, cfg.ngram_size), proj((width, dims)),
                           proj((hidden, dims)), w((width,), 0.02), w((width,), 0.02), w((width,), 0.02),
                           w((width, 1, cfg.ple_conv_kernel_size), 0.1))
            sh = cfg.shared_expert_intermediate_size
            layers.append(_Layer(i, hc(), hc(), router, proj((sh, hidden)), proj((sh, hidden)),
                                 proj((hidden, sh)), proj((1, hidden)), attention, ple, moe))
        native = _Weights(cfg, dtype, proj((cfg.vocab_size, hidden), 0.1).value, tuple(layers),
                          hc(False), proj((cfg.vocab_size, hidden)))
        runtime = VulkanQwen4Runtime(native, backend=backend, prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits,
                                     vision_encoder=vision_encoder)
        runtime._cleanup.callback(cleanup.pop_all().close)
        return runtime


def from_qwen4_weights(weights, **kwargs) -> VulkanQwen4Runtime:
    """Convert Qwen4 weights; equivalent to `VulkanQwen4Runtime.from_qwen4_weights`."""
    return VulkanQwen4Runtime.from_qwen4_weights(weights, **kwargs)
