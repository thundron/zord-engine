"""DeepSeek V4 backbone for the standalone NumPy/Vulkan runtime."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field, replace
import math
from operator import index
from pathlib import Path
import time

import numpy as np

from ._vulkan_common import (
    HeroMoE, KV_TILE, NativeKVPair, NativeRuntime, PLETable, RoutedMoE, as_f32, batch_moe, causal_conv, conv_tail,
    convert_linear, convert_moe, grouped_experts, head_mode, linear, ngram_hashes, pack_affine_pair, route, sigmoid, tiled_sdpa,
)
from ._vulkan_model_graphs import deepseek_exl3_expert, deepseek_greedy_head, deepseek_mla, deepseek_shared
from ._vulkan_state import DeviceStorage, VulkanDecodeState


def _dtype_name(dtype) -> str:
    if dtype is np.float32 or dtype is np.float16:
        return np.dtype(dtype).name
    return str(dtype).rsplit(".", 1)[-1]


def _precision(dtype) -> str:
    name = _dtype_name(dtype)
    if name not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"Unsupported DeepSeek activation dtype {dtype!r}")
    return name


def _round(x, precision: str) -> np.ndarray:
    """Keep the Metal cast boundaries while carrying FP32 NumPy activations."""
    x = np.asarray(x, dtype=np.float32)
    if precision == "float32":
        return x
    if precision == "float16":
        return x.astype(np.float16).astype(np.float32)
    words = x.view(np.uint32)
    rounded = ((words + np.uint32(0x7fff) + ((words >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
    return np.where(np.isnan(x), x, rounded)


def _low_precision_silu(x: np.ndarray, precision: str) -> np.ndarray:
    # The Metal shared expert evaluates sigmoid in the gate dtype, including
    # its intermediates (unlike the routed expert's explicit FP32 cast).
    with np.errstate(over="ignore"):
        exponential = _round(np.exp(np.abs(x)), precision)
    reciprocal = _round(1.0 / _round(1.0 + exponential, precision), precision)
    gate = _round(np.where(x < 0, reciprocal, 1.0 - reciprocal), precision)
    return _round(x * gate, precision)


def _promote(*precisions: str) -> str:
    return precisions[0] if all(p == precisions[0] for p in precisions) else "float32"


@dataclass(frozen=True)
class _Projection:
    weight: object
    precision: str | None = None  # Dense weight: cast the input to this dtype.
    metadata_precision: str | None = None  # Affine QMM: promote the inputs.
    output_slice: slice | None = None

    def dtype(self, activation: str, *, promote: bool = False) -> str:
        if self.precision is not None:
            return _promote(activation, self.precision) if promote else self.precision
        if self.metadata_precision is not None:
            return _promote(activation, self.metadata_precision)
        return activation  # EXL3 preserves its input dtype.

    def __call__(self, backend, x, activation: str, *, promote: bool = False):
        precision = self.dtype(activation, promote=promote)
        if self.precision is not None and activation != precision:
            x = _round(x, precision)
        y = linear(backend, x, self.weight)
        return _round(y if self.output_slice is None else y[..., self.output_slice], precision)


def _projection(w) -> _Projection:
    # Metal's packed projection slice is a callable, but can be translated
    # without executing it or importing the defining module.
    if all(hasattr(w, name) for name in ("linear", "start", "stop")):
        inner = _projection(w.linear)
        if inner.output_slice is not None:
            raise ValueError("Nested DeepSeek projection slices are not supported")
        return _Projection(inner.weight, inner.precision, inner.metadata_precision, slice(w.start, w.stop))
    if all(hasattr(w, name) for name in ("w_q", "scales", "biases")):
        return _Projection(convert_linear(w), metadata_precision=_promote(
            _precision(w.scales.dtype), _precision(w.biases.dtype),
        ))
    precision = getattr(w, "dtype", None)
    return _Projection(convert_linear(w), precision=None if precision is None else _precision(precision))


def _pair(backend, x, precision: str, first: _Projection, second: _Projection):
    if (first.output_slice is not None and second.output_slice is not None
            and first.weight is second.weight and first.dtype(precision) == second.dtype(precision)):
        unsliced = _Projection(first.weight, first.precision, first.metadata_precision)
        y = unsliced(backend, x, precision)
        return y[..., first.output_slice], y[..., second.output_slice]
    return first(backend, x, precision), second(backend, x, precision)


def _projection_pair(first, second) -> tuple[_Projection, _Projection]:
    if (hasattr(first, "linear") and first.linear is getattr(second, "linear", None)
            and all(hasattr(w, k) for w in (first, second) for k in ("start", "stop"))):
        inner = _projection(first.linear)
        if inner.output_slice is not None:
            raise ValueError("Nested DeepSeek projection slices are not supported")
        def sliced(w):
            return _Projection(inner.weight, inner.precision, inner.metadata_precision, slice(w.start, w.stop))
        return sliced(first), sliced(second)
    return _projection(first), _projection(second)


@dataclass(frozen=True)
class _HC:
    norm: np.ndarray
    down: _Projection
    up: _Projection
    inject: _Projection | None


@dataclass(frozen=True)
class _MLA:
    q_a: _Projection
    q_norm: np.ndarray
    q_b: _Projection
    kv_a: _Projection
    kv_norm: np.ndarray
    kv_b: _Projection
    out: _Projection


@dataclass(frozen=True)
class _Engram:
    multipliers: np.ndarray
    table: PLETable | np.ndarray
    key: _Projection
    val: _Projection
    norm_key: np.ndarray
    norm_query: np.ndarray
    norm_conv: np.ndarray
    conv: np.ndarray


@dataclass(frozen=True)
class _RoutedExperts:
    projections: tuple[tuple[_Projection, ...], ...]

    def __call__(self, backend, x, ids, weights, precision):
        def forward(expert, rows):
            proj = self.projections[expert]
            if len(proj) == 2:
                gu, down = proj
                mid = backend.fused_swiglu(gu(backend, rows, precision))
            else:
                gate, up, down = proj
                g, u = _pair(backend, rows, precision, gate, up)
                mid = backend.fused_swiglu(np.concatenate((g, u), axis=-1))
            return down(backend, _round(mid, precision), precision)

        return grouped_experts(x, ids, weights, forward)


@dataclass(frozen=True)
class _Layer:
    layer_idx: int
    attn_hc: _HC
    mlp_hc: _HC
    mla: _MLA
    router: _Projection
    router_bias: np.ndarray | None
    sh_g: _Projection
    sh_u: _Projection
    sh_d: _Projection
    experts: object
    engram: _Engram | None


@dataclass(frozen=True)
class _Weights:
    config: object
    embed_tokens: np.ndarray
    layers: tuple[_Layer, ...]
    final_hc: _HC
    lm_head: _Projection
    dtype: str


class _MLAKVCache(NativeKVPair):
    """Cache normalized c_kv and a single rotated key per token, never expanded K/V."""

    def __init__(self, latent_width: int, rope_width: int, bits=None):
        super().__init__(bits, ((latent_width,), (rope_width,)))

    @property
    def latent(self) -> np.ndarray:
        return self.tile(0, self.seq_len)[0]

    @property
    def rope(self) -> np.ndarray:
        return self.tile(0, self.seq_len)[1]


@dataclass
class VulkanDeepSeekState(VulkanDecodeState):
    mla_caches: dict[int, _MLAKVCache]
    position: int = 0
    token_history: list[int] = field(default_factory=list)
    engram_conv_states: dict[int, np.ndarray] = field(default_factory=dict)
    last_logits: np.ndarray | None = None
    _expanded_bf16_bytes_per_token: int = 0
    _device_storage: DeviceStorage | None = field(default=None, repr=False)
    _device_active: bool = field(default=False, repr=False)
    _closed: bool = field(default=False, repr=False)

    @property
    def seq_len(self) -> int:
        return self.position

    @property
    def kv_nbytes(self) -> int:
        return sum(cache.memory_bytes() for cache in self.mla_caches.values())

    @property
    def kv_bf16_nbytes(self) -> int:
        return self.position * self._expanded_bf16_bytes_per_token

    def _caches(self):
        return self.mla_caches.values()

    def _aux(self):
        return self.engram_conv_states, self.last_logits

    def _set_aux(self, aux):
        self.engram_conv_states, self.last_logits = aux

    def fork(self, *, length=None, aux=None) -> VulkanDeepSeekState:
        self._check_open()
        length = self.position if length is None else length
        if length != self.position and aux is None:
            raise ValueError("A shorter fork requires a causal checkpoint")
        conv, logits = self._aux() if aux is None else aux
        return VulkanDeepSeekState(
            self._fork_caches(self.mla_caches, length), length, self.token_history[:length],
            {i: state.copy() for i, state in conv.items()},
            None if logits is None else logits.copy(), self._expanded_bf16_bytes_per_token,
            _device_storage=self._device_storage, _device_active=self._device_active,
        )

    clone = fork


def _ple_heads(cfg):
    n = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    primes = []
    candidate = max(2, cfg.ngram_vocab_size_base)
    while len(primes) < n:
        if all(candidate % p for p in range(2, math.isqrt(candidate) + 1)):
            primes.append(candidate)
        candidate += 1
    sizes = np.asarray(primes, dtype=np.int64)
    return sizes, np.cumsum(sizes, dtype=np.int64) - sizes


def _pack_shared(layer):
    g, u = layer.sh_g, layer.sh_u
    if (g.output_slice is u.output_slice is None and g.metadata_precision == u.metadata_precision
            and getattr(g, "bias", None) is None and getattr(u, "bias", None) is None):
        packed = pack_affine_pair(g.weight, u.weight)
        if packed is not None:
            mid = g.weight.out_features
            return replace(layer, sh_g=replace(g, weight=packed, output_slice=slice(0, mid)),
                           sh_u=replace(u, weight=packed, output_slice=slice(mid, 2 * mid)))
    return layer


class VulkanDeepSeekRuntime(NativeRuntime):
    """DeepSeek V4 HC, MLA, Engram and routed/shared MoE using native Vulkan kernels."""

    def __init__(self, weights: _Weights, *, backend=None, max_seq_len: int | None = None,
                 prefill_chunk_size=None, kv_bits=None, vision_encoder=None):
        super().__init__(weights.config, backend=backend, prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits)
        weights = replace(weights, layers=tuple(map(_pack_shared, weights.layers)))
        self.weights = weights
        self.vision_encoder = vision_encoder
        self._precision = weights.dtype
        self.max_seq_len = None if max_seq_len is None else index(max_seq_len)
        if self.max_seq_len is not None and self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        cfg = self.cfg
        if cfg.routing_func not in ("sigmoid", "softmax"):
            raise ValueError("DeepSeek routing_func must be 'sigmoid' or 'softmax'")
        if not 0 < cfg.num_experts_per_tok <= cfg.num_experts:
            raise ValueError("DeepSeek requires 1 <= top_k <= num_experts")
        if (cfg.qk_rope_head_dim <= 0 or cfg.qk_rope_head_dim % 2
                or not math.isfinite(cfg.rope_theta) or cfg.rope_theta <= 0):
            raise ValueError("DeepSeek requires a positive even RoPE width and finite positive theta")
        if weights.embed_tokens.shape != (cfg.vocab_size, cfg.hidden_size):
            raise ValueError("DeepSeek embeddings must have shape [vocab_size, hidden_size]")
        ids = [layer.layer_idx for layer in weights.layers]
        if len(set(ids)) != len(ids):
            raise ValueError("DeepSeek layer IDs must be unique")
        self._rope_freq = 1.0 / (cfg.rope_theta ** (
            np.arange(0, cfg.qk_rope_head_dim, 2, dtype=np.float32) / float(cfg.qk_rope_head_dim)
        ))
        if any(layer.engram is not None for layer in weights.layers):
            if min(cfg.heads_per_ngram, cfg.engram_conv_kernel_size) < 1 or cfg.ngram_size < 2:
                raise ValueError("Invalid Engram head or convolution dimensions")
            self._ple_sizes, self._ple_offsets = _ple_heads(cfg)
        from ._vulkan_indexed_moe import prepare_indexed_layers

        self._resources = ()
        self._decode_indexed_experts = {}
        self._prepare_weights((weights.layers, weights.final_hc, weights.lm_head),
                              graph_weights=(layer.mla.q_norm for layer in weights.layers),
                              prepare_indexed=lambda: prepare_indexed_layers(self, "deepseek"))
        resources = {}
        for layer in weights.layers:
            if layer.engram is not None and isinstance(layer.engram.table, PLETable):
                table = layer.engram.table
                resources[id(table)] = table
            if hasattr(layer.experts, "close"):
                resources[id(layer.experts)] = layer.experts
        self._resources = tuple(resources.values())
        from ._vulkan_decode_graphs import prepare_deepseek

        try:
            prepare_deepseek(self)
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_deepseek_weights(cls, weights, *, backend=None, max_seq_len: int | None = None,
                              prefill_chunk_size=None, kv_bits=None, vision_encoder=None):
        """Convert Metal-style weights structurally. The source runtime is not invoked.

        Routed weights may be a Metal EXL3 expert map, a packed gate_up/down
        bank supported by the shared converter, or dense gate_up/down tensors.
        An HPLE file is opened independently of the source table's handle.
        Only backbone weights are converted. Supply an independent NumPy image
        encoder via ``vision_encoder``; DSpark drafts are not supported here.
        """
        precision = _precision(weights.dtype)

        def hc(source):
            return _HC(as_f32(source.hc_norm), _projection(source.w_down), _projection(source.w_up),
                       None if source.w_inject is None else _projection(source.w_inject))

        with ExitStack() as cleanup:
            ple_tables = {}

            def engram(source):
                if source is None:
                    return None
                table = source.table
                if hasattr(table, "path"):
                    path = Path(table.path).resolve()
                    if path not in ple_tables:
                        ple_tables[path] = PLETable(path)
                        cleanup.callback(ple_tables[path].close)
                    table = ple_tables[path]
                else:
                    table = as_f32(table)
                return _Engram(np.asarray(source.multipliers, dtype=np.int64), table,
                               _projection(source.w_key), _projection(source.w_val),
                               as_f32(source.norm_key), as_f32(source.norm_query), as_f32(source.norm_conv),
                               as_f32(source.conv_w)[:, 0, :])

            layers = []
            for layer in weights.layers:
                a = layer.mla
                q_a, kv_a = _projection_pair(a.w_q_a, a.w_kv_a)
                mla = _MLA(q_a, as_f32(a.q_a_norm), _projection(a.w_q_b), kv_a,
                           as_f32(a.kv_a_norm), _projection(a.w_kv_b), _projection(a.w_o))
                bank = getattr(layer, "moe_bank", None)
                if bank is not None and hasattr(bank, "experts"):
                    if set(bank.experts) != set(range(weights.config.num_experts)):
                        raise ValueError("DeepSeek EXL3 bank must contain all configured experts")
                    experts = _RoutedExperts(tuple(
                        tuple(_projection(w) for w in bank.experts[i]) for i in range(weights.config.num_experts)
                    ))
                elif bank is not None and hasattr(bank, "gate_up") and hasattr(bank, "down"):
                    experts = convert_moe(bank.gate_up, bank.down)
                else:
                    gu, dn = getattr(layer, "dense_exp_gu", None), getattr(layer, "dense_exp_dn", None)
                    if gu is None or dn is None:
                        raise ValueError("Unsupported DeepSeek expert bank; expected EXL3, packed, or dense weights")
                    if len(gu) != weights.config.num_experts or len(dn) != len(gu):
                        raise ValueError("DeepSeek dense expert tensors must contain all configured experts")
                    experts = _RoutedExperts(tuple((_projection(gu[i]), _projection(dn[i])) for i in range(len(gu))))
                bias = getattr(layer, "router_bias", None)
                sh_g, sh_u = _projection_pair(layer.sh_g, layer.sh_u)
                # Metal deliberately runs the router with both operands cast to FP32.
                router = _projection(as_f32(layer.g_w))
                layers.append(_Layer(layer.layer_idx, hc(layer.attn_hc), hc(layer.mlp_hc), mla, router,
                                     None if bias is None else as_f32(bias), sh_g, sh_u,
                                     _projection(layer.sh_d), experts, engram(getattr(layer, "engram", None))))
            converted = _Weights(weights.config, _round(as_f32(weights.embed_tokens), precision), tuple(layers),
                                 hc(weights.final_hc), _projection(weights.lm_head), precision)
            runtime = cls(converted, backend=backend, max_seq_len=max_seq_len,
                          prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits, vision_encoder=vision_encoder)
            cleanup.pop_all()
            return runtime

    def close(self) -> None:
        with self._lock, ExitStack() as cleanup:
            cleanup.callback(super().close)
            resources, self._resources = self._resources, ()
            for resource in resources:
                cleanup.callback(resource.close)

    def new_state(self) -> VulkanDeepSeekState:
        with self._lock:
            self._require_open()
            cfg = self.cfg
            expanded = len(self.weights.layers) * cfg.num_attention_heads * (
                cfg.qk_nope_head_dim + cfg.qk_rope_head_dim + cfg.v_head_dim
            ) * 2
            return VulkanDeepSeekState({
                layer.layer_idx: _MLAKVCache(cfg.kv_lora_rank, cfg.qk_rope_head_dim, self.kv_bits)
                for layer in self.weights.layers
            }, _expanded_bf16_bytes_per_token=expanded, _device_storage=self._state_storage)

    def _can_record_decode(self, state, count):
        # A deliberately smaller legacy tile policy selects the host oracle.
        return (64 <= KV_TILE and self.cfg.v_head_dim <= 1024 and self.cfg.qk_nope_head_dim > 0
                and all(isinstance(layer.router, _Projection) and isinstance(layer.experts, (_RoutedExperts, RoutedMoE, HeroMoE))
                        for layer in self.weights.layers))

    def _record_decode_block(self, ids, state, logits_mode, **kwargs):
        from ._vulkan_decode_graphs import deepseek_decode

        return deepseek_decode(self, ids, state, logits_mode, **kwargs)

    def _norm(self, x, w, precision, *, stream_size=None):
        if stream_size is None:
            normed = self.backend.rmsnorm(x, w, self.cfg.rms_norm_eps, add_one=True)
        else:
            grouped = x.reshape(-1, stream_size)
            if w.size == stream_size:
                normed = self.backend.rmsnorm(grouped, w, self.cfg.rms_norm_eps, add_one=True).reshape(x.shape)
            else:
                # The kernel shares one weight vector across rows. Apply the
                # different per-stream weights before rounding the norm result.
                unit = self.backend.rmsnorm(grouped, np.zeros(stream_size, dtype=np.float32),
                                            self.cfg.rms_norm_eps, add_one=True)
                normed = unit.reshape(x.shape) * (1.0 + w)
        return _round(normed, precision)

    def _hc(self, h: np.ndarray, hc: _HC):
        cfg, precision = self.cfg, self._precision
        normed = self._norm(h, hc.norm, precision, stream_size=cfg.hidden_size)
        mid = hc.down(self._ops, normed, precision, promote=True) / cfg.hc_count
        mid = mid * sigmoid(mid)
        mix = sigmoid(hc.up(self._ops, mid, "float32", promote=True))
        collapsed = _round(np.mean((mix * normed).reshape(len(h), cfg.hc_count, cfg.hidden_size), axis=1), precision)
        inject = None if hc.inject is None else 2.0 * sigmoid(
            hc.inject(self._ops, normed, precision, promote=True) / cfg.hc_count
        )
        return collapsed, inject

    def _engram(self, layer, h, tokens, history, previous):
        eg, cfg, precision = layer.engram, self.cfg, self._precision
        mixed = ngram_hashes(tokens, history, cfg.ngram_size, cfg.eos_token_id, eg.multipliers)
        ids = np.repeat(mixed, cfg.heads_per_ngram, axis=-1) % self._ple_sizes + self._ple_offsets
        if isinstance(eg.table, np.ndarray):
            raw = eg.table[ids]
        elif getattr(eg.table, "block_size", 128) != 128:
            # Zig reads the canonical layout; legacy smaller blocks use NumPy.
            raw = eg.table.decode_rows(ids.ravel(), backend="numpy")
        else:
            raw = eg.table.gather(ids.ravel())
        embed = _round(raw.reshape(len(h), -1), precision)
        key = self._norm(eg.key(self._ops, embed, precision, promote=True), eg.norm_key,
                         eg.key.dtype(precision, promote=True), stream_size=cfg.hidden_size)
        val = eg.val(self._ops, embed, precision, promote=True)
        query = self._norm(h, eg.norm_query, precision, stream_size=cfg.hidden_size)
        gate = sigmoid(np.sum((key * query).reshape(len(h), cfg.hc_count, cfg.hidden_size), axis=-1)
                       / math.sqrt(cfg.hidden_size))
        gv = _round((gate[..., None] * val[:, None, :]).reshape(h.shape), precision)
        gv_norm = self._norm(gv, eg.norm_conv, precision, stream_size=cfg.hidden_size)
        conv, padded = causal_conv(gv_norm, previous, eg.conv.T, cfg.ngram_size)
        conv = _round(conv * sigmoid(conv), precision)
        return _round(_round(h + gv, precision) + conv, precision), padded

    def _mla(self, layer, h, cache, phase, *, graph_decode=False):
        cfg, a, backend, precision = self.cfg, layer.mla, self._ops, self._precision
        heads, d_nope, d_rope, d_v = (cfg.num_attention_heads, cfg.qk_nope_head_dim,
                                     cfg.qk_rope_head_dim, cfg.v_head_dim)
        x, inject = self._hc(h, layer.attn_hc)
        projected = deepseek_mla(self, x, a) if graph_decode else None
        qa_dtype, kv_dtype = a.q_a.dtype(precision), a.kv_a.dtype(precision)
        if projected is None:
            q_a, kv_a = _pair(backend, x, precision, a.q_a, a.kv_a)
            c_q = self._norm(q_a, a.q_norm, qa_dtype)
            q = a.q_b(backend, c_q, qa_dtype)
        else:
            q, kv_a = projected
        q = q.reshape(len(h), heads, d_nope + d_rope)
        q_pe = backend.rope_mrope(q[..., d_nope:].swapaxes(0, 1), phase, d_rope).swapaxes(0, 1)
        q_full = np.concatenate((q[..., :d_nope], _round(q_pe, a.q_b.dtype(qa_dtype))), axis=-1)
        c_kv = self._norm(kv_a[..., :cfg.kv_lora_rank], a.kv_norm, kv_dtype)
        k_pe = backend.rope_mrope(kv_a[None, :, cfg.kv_lora_rank:], phase, d_rope)[0]
        start = cache.seq_len
        cache.append_batch(c_kv, _round(k_pe, kv_dtype))

        # Expand only a bounded tile of latent rows. In the short-context case
        # the same KV-B submission serves every query of the causal block.
        def expand(lo, hi):
            latent, rope = cache.tile(lo, hi)
            kv = a.kv_b(backend, _round(latent, kv_dtype), kv_dtype)
            kv = kv.reshape(hi - lo, heads, d_nope + d_v).transpose(1, 0, 2)
            shared = np.broadcast_to(_round(rope, kv_dtype), (heads, hi - lo, d_rope))
            return np.concatenate((kv[..., :d_nope], shared), axis=-1), kv[..., d_nope:]

        first_k, first_v = expand(0, min(KV_TILE, cache.seq_len))

        def get_tile(lo, hi):
            return (first_k[:, :hi], first_v[:, :hi]) if lo == 0 else expand(lo, hi)

        attn_dtype = _promote(a.q_b.dtype(qa_dtype), a.kv_b.dtype(kv_dtype), kv_dtype)
        attn = np.stack([
            self._attention(query, *get_tile(0, end), attn_dtype) if end <= KV_TILE
            else self._tiled_attention(query, end, get_tile, attn_dtype, d_v)
            for end, query in enumerate(q_full, start + 1)
        ])
        y = a.out(backend, _round(attn.reshape(len(h), -1), attn_dtype), attn_dtype)
        return _round(h + (inject[..., None] * y[:, None, :]).reshape(h.shape), precision)

    def _attention(self, q, keys, values, precision):
        scale = np.float32(q.shape[-1] ** -0.5)
        if precision != "bfloat16" or q.shape[-1] == values.shape[-1]:
            return self.backend.sdpa_decode(q, keys, values, scale=scale)

        # Metal's unequal-width BF16 attention rounds the scaled Q, QK
        # scores and normalized probabilities. The fused Vulkan SDPA
        # accumulates them all in FP32, so use two native BF16 GEMVs here
        # to retain those cast boundaries. Softmax still reduces in FP32.
        def words(x):
            return (x.view(np.uint32) >> 16).astype(np.uint16, order="C")

        query = _round(q * _round(scale, precision), precision)
        out = np.empty((len(q), values.shape[-1]), dtype=np.float32)
        for head, (q_h, keys_h, values_h) in enumerate(zip(query, keys, values)):
            score = _round(self.backend.gemv_bf16(q_h, words(keys_h)), precision)
            p = np.exp(score - np.max(score))
            out[head] = self.backend.gemv_bf16(_round(p / p.sum(), precision), words(values_h.T))
        return out

    def _tiled_attention(self, q, length, get_tile, precision, value_width):
        scale = np.float32(q.shape[-1] ** -0.5)
        if precision != "bfloat16" or q.shape[-1] == value_width:
            return tiled_sdpa(q, length, scale, get_tile)

        # The unequal-width BF16 path rounds normalized probabilities. Two
        # bounded passes are needed; rounding tile-local probabilities first
        # would not preserve that arithmetic.
        query = _round(q * _round(scale, precision), precision)

        def scores_and_values():
            for start in range(0, length, KV_TILE):
                k, v = get_tile(start, min(start + KV_TILE, length))
                score = np.einsum("hd,hsd->hs", query, k)
                yield _round(score, precision), v

        peak = total = None
        for score, _ in scores_and_values():
            cur = score.max(axis=-1, keepdims=True)
            if peak is not None:
                cur = np.maximum(peak, cur)
            size = np.exp(score - cur).sum(axis=-1, keepdims=True)
            total = size if peak is None else size + total * np.exp(peak - cur)
            peak = cur
        out = np.zeros((len(q), value_width), dtype=np.float32)
        for score, v in scores_and_values():
            probs = _round(np.exp(score - peak) / total, precision)
            out += np.einsum("hs,hsv->hv", probs, v)
        return out

    def _moe(self, layer, h, *, graph_decode=False):
        cfg, backend, precision = self.cfg, self._ops, self._precision
        x, inject = self._hc(h, layer.mlp_hc)
        shared = deepseek_shared(self, x, layer) if graph_decode else None
        if shared is None:
            g, u = _pair(backend, x, precision, layer.sh_g, layer.sh_u)
            gate_dtype, up_dtype = layer.sh_g.dtype(precision), layer.sh_u.dtype(precision)
            sh_dtype = _promote(gate_dtype, up_dtype)
            if sh_dtype == "float32" and gate_dtype == "float32":
                sh_mid = backend.fused_swiglu(np.concatenate((g, u), axis=-1))
            else:
                sh_mid = _round(_low_precision_silu(g, gate_dtype) * u, sh_dtype)
            shared = layer.sh_d(backend, sh_mid, sh_dtype)

        if isinstance(layer.router, _Projection):
            r_logits = layer.router(backend, x, "float32")
        else:
            r_logits = np.stack([layer.router(self.backend, row, "float32") for row in x])
        if cfg.routing_func == "sigmoid":
            scores = sigmoid(r_logits)
            affinity = scores if layer.router_bias is None else scores + layer.router_bias
        else:
            scores = np.exp(r_logits - r_logits.max(axis=-1, keepdims=True))
            scores /= scores.sum(axis=-1, keepdims=True)
            affinity = scores
        ids, _ = route(affinity, cfg.num_experts_per_tok, normalize=False)
        # Expert selection uses the correction bias; mixture weights never do.
        weights = np.take_along_axis(scores, ids, axis=-1)
        if cfg.norm_topk_prob:
            weights = weights / np.maximum(weights.sum(axis=-1, keepdims=True), np.float32(1e-12))
        if isinstance(layer.experts, _RoutedExperts):
            moe = layer.experts
            routed = backend.routed_exl3(x, ids, weights, lambda g, v, e, **kw: (
                deepseek_exl3_expert(g, v, moe.projections[e], precision, **kw)))
            if routed is None:
                routed = moe(backend, x, ids, weights, precision)
        else:
            routed = batch_moe(layer.experts, backend, x, ids, weights)
        moe = _round(routed + shared, precision)
        return _round(h + (inject[..., None] * moe[:, None, :]).reshape(h.shape), precision)

    def _forward(self, ids, state, logits_mode, *, trace, inputs_embeds=None, graph_decode=False):
        size = len(ids)
        phase = self._rope_freq * (state.position + np.arange(size, dtype=np.float32))[:, None]
        embeds = self.weights.embed_tokens[ids] if inputs_embeds is None else _round(inputs_embeds, self._precision)
        h = np.tile(embeds, (1, self.cfg.hc_count))
        eng_conv = {}
        for layer in self.weights.layers:
            i = layer.layer_idx
            if layer.engram is not None:
                h, padded = self._engram(layer, h, ids, state.token_history, state.engram_conv_states.get(i))
                if padded is not None:
                    eng_conv[i] = padded
            h = self._mla(layer, h, state.mla_caches[i], phase, graph_decode=graph_decode)
            h = self._moe(layer, h, graph_decode=graph_decode)
        logits = None
        if logits_mode != "none":
            last = h if logits_mode in ("all", "hidden_all") else h[-1:]
            collapsed, _ = self._hc(last, self.weights.final_hc)
            if logits_mode.startswith("hidden_"):
                logits = collapsed
            else:
                head = self.weights.lm_head
                selected = (self._ops.record_graph(collapsed, lambda g, v: (deepseek_greedy_head(g, v, head, self._precision),))
                            if logits_mode == "argmax" and self._ops.lm_head_argmax else None)
                if selected is not None:
                    logits = selected[0]
                else:
                    logits = head(self._ops, collapsed, self._precision)
                    if logits_mode == "argmax":
                        logits = np.array([[np.argmax(logits)]], dtype=np.int32)

        def aux(retained):
            return (
                {**state.engram_conv_states, **{k: conv_tail(v, size, retained) for k, v in eng_conv.items()}},
                None if logits_mode not in ("all", "last") else logits[retained - 1 if logits_mode == "all" else -1].copy(),
            )

        checkpoints = [aux(i) for i in range(1, size + 1)] if trace else None
        state._set_aux(checkpoints[-1] if trace else aux(size))
        return logits, checkpoints

    def step(self, input_ids, state: VulkanDeepSeekState, *, inputs_embeds=None, last_only=False,
             return_hidden=False) -> np.ndarray:
        """Consume tokens with optional precomputed embeddings while retaining IDs for Engram."""
        ids = self._check_ids(input_ids)
        if inputs_embeds is not None:
            inputs_embeds = as_f32(inputs_embeds)
            if inputs_embeds.shape != (len(ids), self.cfg.hidden_size):
                raise ValueError(f"inputs_embeds must have shape ({len(ids)}, {self.cfg.hidden_size})")
        with self._lock:
            return self._consume(ids, state, logits_mode=head_mode(last_only, return_hidden),
                                 inputs_embeds=inputs_embeds)[None, ...]

    def prefill_multimodal(
        self, input_ids, state: VulkanDeepSeekState, *,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
    ) -> np.ndarray:
        """Fill complete image spans (including learned sentinels) before 1D MLA RoPE."""
        ids = self._check_ids(input_ids)
        video = getattr(self.cfg, "video_token_id", None)
        if pixel_values_videos is not None or video_grid_thw is not None or (video is not None and np.any(ids == video)):
            raise ValueError("DeepSeek multimodal prefill supports still images only")
        pad = getattr(self.cfg, "image_token_id", None)
        indices = np.flatnonzero(ids == pad) if pad is not None else np.empty(0, dtype=np.int64)
        if pixel_values is None and image_grid_thw is None and not len(indices):
            return self.prefill(ids, state)
        if pad is None:
            raise ValueError("DeepSeek has no configured image placeholder ID")
        if pixel_values is None or image_grid_thw is None or not len(indices):
            raise ValueError("image pixels, grid and placeholder tokens must be provided together")
        if self.vision_encoder is None:
            raise ValueError("DeepSeek runtime has no vision encoder")
        grid = np.asarray(image_grid_thw)
        if grid.shape == (3,):
            grid = grid[None, :]
        if grid.ndim != 2 or grid.shape[1] != 3 or not grid.size or grid.dtype.kind not in "iu" or (grid <= 0).any():
            raise ValueError("image_grid_thw must be a non-empty array of positive integer (T, H, W) rows")
        if np.any(grid[:, 0] != 1):
            raise ValueError("DeepSeek multimodal prefill supports still images only (T must be 1)")

        with self._lock:
            self._require_open()
            self._check_capacity(state, len(ids))
            start = time.perf_counter()
            encode = getattr(self.vision_encoder, "encode_image_blocks", self.vision_encoder)
            features = as_f32(encode(pixel_values, grid))
            expected = (len(indices), self.cfg.hidden_size)
            if features.shape != expected:
                raise ValueError(f"image encoder output shape {features.shape} does not match {expected}")

            chunk = self.prefill_chunk_size or 64
            for i in range(0, len(ids), chunk):
                end = min(i + chunk, len(ids))
                embeds = None
                lo, hi = np.searchsorted(indices, (i, end))
                if lo < hi:
                    embeds = self.weights.embed_tokens[ids[i:end]]
                    embeds[indices[lo:hi] - i] = features[lo:hi]
                logits = self._consume(ids[i:end], state, logits_mode="last" if end == len(ids) else "none",
                                       inputs_embeds=embeds)
            self._prefill_tokens += len(ids)
            self._prefill_seconds += time.perf_counter() - start
        return logits[-1]


@dataclass(frozen=True)
class _SyntheticConfig:
    model_name: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    engram_layer_indices: tuple[int, ...]
    hc_count: int = 4
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    norm_topk_prob: bool = True
    routing_func: str = "sigmoid"
    eos_token_id: int = 0
    ngram_size: int = 3
    heads_per_ngram: int = 2
    ngram_vocab_size_base: int = 31
    engram_row_dim: int = 32
    engram_conv_kernel_size: int = 4
    image_token_id: int | None = None
    video_token_id: int | None = None


@dataclass(frozen=True)
class _EXL3Source:
    """Synthetic duck type accepted by the same converter as Metal EXL3 weights."""
    trellis: np.ndarray
    suh: np.ndarray
    svh: np.ndarray
    out_scales: np.ndarray
    codebook: str = "mul1"
    bias: None = None


def build_synthetic_vulkan_deepseek(
    work_dir: str | Path | None = None,
    *, seed: int = 2468, dtype="float32", backend=None, moe_backend: str = "exl3",
    hidden_size: int | None = None, num_layers: int = 2, vocab_size: int = 256,
    num_experts: int = 12, top_k: int = 3, max_seq_len: int | None = None, engram: bool = True,
    prefill_chunk_size: int | None = None, kv_bits: int | None = None, vision_encoder=None,
) -> VulkanDeepSeekRuntime:
    """Build a small deterministic EXL3 or dense DeepSeek, without importing MLX.

    ``work_dir`` is optional for bench/server compatibility; synthetic Engram
    rows are kept in-memory and no artifact is written.
    """
    if moe_backend not in ("dense", "exl3"):
        raise ValueError("Synthetic Vulkan DeepSeek moe_backend must be 'dense' or 'exl3'")
    precision = _precision(dtype)
    exl3 = moe_backend == "exl3"
    hidden = (128 if exl3 else 64) if hidden_size is None else index(hidden_size)
    num_layers, vocab_size, num_experts, top_k = map(index, (num_layers, vocab_size, num_experts, top_k))
    if min(hidden, num_layers, vocab_size, num_experts, top_k) <= 0 or top_k > num_experts:
        raise ValueError("Synthetic DeepSeek dimensions must be positive and top_k <= num_experts")
    if vision_encoder is not None and vocab_size < 2:
        raise ValueError("Synthetic DeepSeek vision requires an image token ID distinct from EOS")
    if exl3 and hidden % 128:
        raise ValueError("Synthetic EXL3 DeepSeek hidden_size must be a multiple of 128")
    rank, head_width, mid, shared = (128, 32, 128, 128) if exl3 else (32, 16, 64, 32)
    cfg = _SyntheticConfig(
        f"deepseek-ai/DeepSeek-V4.1-Synthetic-{num_layers}L", vocab_size, hidden, num_layers, 4,
        rank, rank, head_width, head_width, head_width, num_experts, top_k, mid, shared,
        (min(1, num_layers - 1),) if engram else (),
        image_token_id=vocab_size - 1 if vision_encoder is not None else None,
    )
    rng = np.random.default_rng(seed)
    hc_dim = cfg.hc_count * hidden

    def w(shape, scale=0.05):
        return _round((rng.standard_normal(shape) * scale).astype(np.float32), precision)

    def dense(value):
        return _Projection(convert_linear(value), precision=precision)

    def proj(shape, bpw=3.0):
        n, k = shape
        if not exl3 or n % 128 or k % 128:
            return dense(w(shape))
        # Valid synthetic packed mul1 trellis; no quantizer or random large weights.
        packed = rng.integers(0, 65536, (k // 16, n // 16, int(16 * bpw)), dtype=np.uint16).view(np.int16)
        signs = np.asarray([-1.0, 1.0], dtype=np.float32)
        return _projection(_EXL3Source(packed, rng.choice(signs, k), rng.choice(signs, n),
                                      np.full(n, 0.05, dtype=np.float32)))

    def hc(inject):
        return _HC(w((hc_dim,), 0.02), dense(w((cfg.hc_lowrank, hc_dim))), dense(w((hc_dim, cfg.hc_lowrank))),
                   dense(w((cfg.hc_count, hc_dim))) if inject else None)

    layers = []
    for i in range(num_layers):
        mla = _MLA(proj((rank, hidden)), w((rank,), 0.02), proj((8 * head_width, rank)),
                   proj((rank + head_width, hidden)), w((rank,), 0.02),
                   proj((8 * head_width, rank)), proj((hidden, 4 * head_width)))
        router = _projection(w((num_experts, hidden), 0.1))
        if exl3:
            experts = _RoutedExperts(tuple(
                (proj((mid, hidden), 1.5 + e % 3 / 2), proj((mid, hidden), 1.5 + e % 3 / 2),
                 proj((hidden, mid), 2.5)) for e in range(num_experts)
            ))
        else:
            gu, dn = w((num_experts, 2 * mid, hidden)), w((num_experts, hidden, mid))
            experts = _RoutedExperts(tuple((dense(gu[e]), dense(dn[e])) for e in range(num_experts)))
        eg = None
        if i in cfg.engram_layer_indices:
            rows = int(_ple_heads(cfg)[0].sum())
            dim = (cfg.ngram_size - 1) * cfg.heads_per_ngram * cfg.engram_row_dim
            table = (rng.standard_normal((rows, cfg.engram_row_dim)) * 0.1).astype(np.float32)
            mult = rng.integers(0, ((1 << 63) - 1) // (2 * vocab_size), size=cfg.ngram_size, dtype=np.int64)
            eg = _Engram(2 * mult + 1, table, dense(w((hc_dim, dim))), dense(w((hidden, dim))),
                         w((hc_dim,), 0.02), w((hc_dim,), 0.02), w((hc_dim,), 0.02),
                         w((hc_dim, cfg.engram_conv_kernel_size), 0.1))
        attn_hc, mlp_hc = hc(True), hc(True)
        bias = w((num_experts,), 0.01)
        if exl3:
            gu = proj((2 * shared, hidden))
            sh_g = _Projection(gu.weight, gu.precision, gu.metadata_precision, slice(0, shared))
            sh_u = _Projection(gu.weight, gu.precision, gu.metadata_precision, slice(shared, 2 * shared))
        else:
            sh_g, sh_u = proj((shared, hidden)), proj((shared, hidden))
        layers.append(_Layer(i, attn_hc, mlp_hc, mla, router, bias, sh_g, sh_u,
                             proj((hidden, shared)), experts, eg))
    weights = _Weights(cfg, w((vocab_size, hidden), 0.1), tuple(layers), hc(False),
                       proj((vocab_size, hidden)), precision)
    return VulkanDeepSeekRuntime(weights, backend=backend, max_seq_len=max_seq_len,
                                 prefill_chunk_size=prefill_chunk_size, kv_bits=kv_bits, vision_encoder=vision_encoder)
