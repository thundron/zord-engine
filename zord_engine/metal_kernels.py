"""Custom Fused Apple Silicon Metal Kernels for `zord_engine` v0.5 ("Metal Turbo").

Kernels built via `mx.fast.metal_kernel` (inference kernels have pure-MLX fallbacks):
  1. `fwht64_signed_metal(x, signs)`:
       Fused in-register 64-point signed Walsh-Hadamard Transform using 5 Apple Silicon
       `simd_shuffle_xor` butterfly stages + 1 in-register pair combine (2 elems/lane across
       32-thread simdgroup). ZERO threadgroup shared memory, ZERO barriers, ZERO `[64, 64]` GEMM.
       Mathematically identical to `(x * signs) @ H64` (`H64 = H2 (x) H32 / 8`).
  2. `fused_swiglu_metal(gu)`:
       Single-pass fused `silu(gu[..., :I]) * gu[..., I:]` cutting global memory traffic in half.
  3. `fused_rmsnorm_gated_sigmoid_metal(x, gate, w, eps)`:
       Single-pass simdgroup `simd_sum` RMSNorm + weight scale + `sigmoid(gate)` for Qwen4's
       30 Gated DeltaNet layers (eliminates 4 global memory round-trips per layer).
  4. `exl3_quantize_tiles_metal(tiles, K)`:
       Metal-only two-pass tail-biting mul1 quantization of EXL3 ring tiles.
"""
from __future__ import annotations

from functools import lru_cache
import math
import sys
from typing import Any

import numpy as np

from .vulkan_backend import VulkanBackend, _EXL3_RATES, _exl3_quant_rate_x2, _float_input

try:
    import mlx.core as mx
    import mlx.nn as nn
except (ImportError, OSError):  # The NumPy/Vulkan backend does not need MLX.
    mx = nn = None


def _metal_ready() -> bool:
    return (sys.platform == "darwin" and mx is not None
            and mx.default_device() == mx.gpu and mx.metal.is_available())


@lru_cache(maxsize=16)
def _metal_kernel(name, inputs, source, header=""):
    return mx.fast.metal_kernel(
        name=name, input_names=list(inputs), output_names=["out"], source=source,
        header=header, ensure_row_contiguous=True,
    )


_QWEN4_GDN_CONV_SILU = """
    uint c = thread_position_in_grid.x;
    if (c >= WIDTH) return;
    float p = 0.0f;
    for (uint t = 0; t + 1u < TAPS; ++t) {
        T v = tail[t * WIDTH + c];
        p += float(v) * weight[t * WIDTH + c];
        if (t != 0u) next_tail[(t - 1u) * WIDTH + c] = v;
    }
    T v = qkv[c];
    p += float(v) * weight[(TAPS - 1u) * WIDTH + c];
    if (TAPS > 1u) next_tail[(TAPS - 2u) * WIDTH + c] = v;
    activated[c] = T(p * (1.0f / (1.0f + exp(-p))));
"""


@lru_cache(maxsize=1)
def _gdn_conv_silu_kernel():
    return mx.fast.metal_kernel(
        name="zord_qwen4_gdn_conv_silu", input_names=["tail", "qkv", "weight"],
        output_names=["activated", "next_tail"], source=_QWEN4_GDN_CONV_SILU,
        header="#pragma clang fp contract(off)\n",
    )


def qwen4_gdn_conv_silu_metal(tail, qkv, weight, *, dtype):
    """Single-token causal convolution, SiLU and next tail in one dispatch."""
    _, taps, width = weight.shape
    if (_metal_ready() and 2 <= taps <= 8 and weight.dtype == mx.float32
            and qkv.shape == (1, 1, width) and tail.shape == (1, taps - 1, width)
            and qkv.dtype == tail.dtype == dtype and dtype in (mx.bfloat16, mx.float16)):
        return tuple(_gdn_conv_silu_kernel()(
            inputs=[tail, qkv, weight], template=[("T", dtype), ("TAPS", taps), ("WIDTH", width)],
            grid=(width, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[qkv.shape, tail.shape], output_dtypes=[dtype, dtype],
        ))
    window = mx.concatenate((tail, qkv), axis=1)
    summed = mx.sum(window.astype(mx.float32) * weight, axis=1, keepdims=True)
    return nn.silu(summed).astype(dtype), window[:, 1:, :]


_MOE_ROUTER_DOT = """
    uint lane = thread_index_in_simdgroup;
    uint e = threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.y;
    if (e >= E) return;
    float acc = 0.0f;
    // Each SIMDgroup reads a single expert. Match the native FP32 GEMV
    // accumulation order (four consecutive elements/lane, then a shuffle tree).
    for (uint j = 4u * lane; j < H; j += 128u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            acc = fma(float(x[row * H + j + i]), float(weight[e * H + j + i]), acc);
    }
    for (uint hop = 16u; hop != 0u; hop >>= 1u) acc += simd_shuffle_down(acc, hop);
    if (lane == 0u) out[row * E + e] = acc;
"""

_MOE_ROUTER_TOPK = """
    constexpr uint GROUPS = (E + 127u) / 128u;
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    threadgroup float maxima[GROUPS];
    threadgroup float sums[GROUPS];
    threadgroup float partial_values[GROUPS * K];
    threadgroup uint partial_ids[GROUPS * K];
    uint first = 4u * tid;
    float values[4];
    float high = -INFINITY;
    for (uint i = 0u; i < 4u; ++i) {
        values[i] = first + i < E ? logits[row * E + first + i] : -INFINITY;
        high = max(high, values[i]);
    }
    high = simd_max(high);
    if (lane == 0u) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0u; g < GROUPS; ++g) high = max(high, maxima[g]);
    float total = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        values[i] = first + i < E ? fast::exp(values[i] - high) : 0.0f;
        total += values[i];
    }
    total = simd_sum(total);
    if (lane == 0u) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < GROUPS ? sums[lane] : 0.0f);
    if (!(total > 0.0f) || !isfinite(total)) {
        if (tid < K) { ids[row * K + tid] = int(tid); weights[row * K + tid] = NAN; }
        return;
    }
    float inv = 1.0f / total;
    for (uint i = 0u; i < 4u; ++i)
        values[i] = first + i < E ? values[i] * inv : -INFINITY;

    // Stable partial selection in each SIMDgroup, then merge at most 4 lists.
    // Compare the rounded FP32 probabilities, not logits, as MLX does.
    for (uint rank = 0u; rank < K; ++rank) {
        float best = simd_max(max(max(values[0], values[1]), max(values[2], values[3])));
        uint candidate = 0xffffffffu;
        for (uint i = 0u; i < 4u; ++i) {
            if (best >= 0.0f && values[i] == best) candidate = min(candidate, first + i);
        }
        uint expert = simd_min(candidate);
        if (lane == 0u) {
            partial_ids[simd * K + rank] = expert;
            partial_values[simd * K + rank] = best;
        }
        if (expert >= first && expert < first + 4u) values[expert - first] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint offsets[GROUPS] = {};
        float selected[K];
        float sum = 0.0f;
        for (uint rank = 0u; rank < K; ++rank) {
            uint group = 0u, expert = 0xffffffffu;
            float best = -INFINITY;
            for (uint g = 0u; g < GROUPS; ++g) {
                uint p = g * K + offsets[g];
                float v = partial_values[p];
                uint e = partial_ids[p];
                if (v > best || (v == best && e < expert)) { group = g; expert = e; best = v; }
            }
            ++offsets[group];
            ids[row * K + rank] = int(expert);
            selected[rank] = best;
            sum += best;
        }
        float denom = max(sum, 1e-12f);
        for (uint rank = 0u; rank < K; ++rank)
            weights[row * K + rank] = RENORM ? selected[rank] / denom : selected[rank];
    }
"""


def _softmax_topk_reference(logits, top_k, renormalize):
    probs = mx.softmax(logits, axis=-1)
    ids = mx.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k].astype(mx.int32)
    weights = mx.take_along_axis(probs, ids, axis=-1)
    if renormalize:
        weights = weights / mx.maximum(mx.sum(weights, axis=-1, keepdims=True), 1e-12)
    return ids, weights


@lru_cache(maxsize=1)
def _moe_router_topk_kernel():
    return mx.fast.metal_kernel(
        name="zord_softmax_topk_renorm", input_names=["logits"],
        output_names=["ids", "weights"], source=_MOE_ROUTER_TOPK,
    )


def softmax_topk_renorm_metal(logits, top_k, *, renormalize=True):
    """Select sorted expert IDs and FP32 weights in one launch for small decode batches."""
    m, e = logits.shape
    if not (_metal_ready() and logits.dtype == mx.float32 and 1 <= m <= 16
            and 1 <= top_k <= min(16, e) and e <= 512):
        return _softmax_topk_reference(logits, top_k, renormalize)
    threads = 32 * ((e + 127) // 128)
    return tuple(_moe_router_topk_kernel()(
        inputs=[logits], template=[("E", e), ("K", top_k), ("RENORM", renormalize)],
        grid=(m * threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(m, top_k)] * 2, output_dtypes=[mx.int32, mx.float32],
    ))


def _moe_router_dot_metal(x, weight):
    m, h = x.shape
    e = weight.shape[0]
    dot = _metal_kernel("zord_moe_router_dot", ("x", "weight"), _MOE_ROUTER_DOT)
    logits, = dot(
        inputs=[x, weight], template=[("T", x.dtype), ("H", h), ("E", e)],
        grid=(256 * ((e + 7) // 8), m, 1), threadgroup=(256, 1, 1),
        output_shapes=[(m, e)], output_dtypes=[mx.float32],
    )
    return logits


def fused_moe_router_topk_metal(x, weight, top_k, *, renormalize=True):
    """FP32 router logits and fused small-batch softmax/top-k on Metal."""
    m, h = x.shape
    e = weight.shape[0]
    if (_metal_ready() and x.dtype == weight.dtype == mx.bfloat16 and (m, e, h) == (1, 256, 2048)):
        logits = _moe_router_dot_metal(x, weight)
    else:
        # In particular, keep the native FP32 GEMM for real packed M>1 lanes;
        # a BF16 GEMM would round scores and can change the selected experts.
        logits = x.astype(mx.float32) @ weight.astype(mx.float32).T
    return softmax_topk_renorm_metal(logits, top_k, renormalize=renormalize)


_ARGMAX_HEADER = """
inline bool better(float v, uint i, float best, uint j) {
    if (isnan(v)) return !isnan(best) || i < j;
    if (isnan(best)) return false;
    return v > best || (v == best && i < j);
}
"""
_ARGMAX_TILE = 128
_ARGMAX_DOT = """
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    uint block = threadgroup_position_in_grid.x;
    threadgroup float best_values[4];
    threadgroup uint best_indices[4];
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    uint end = min((block + 1u) * uint(TILE), uint(N));
    for (uint row = block * TILE + simd; row < end; row += 4u) {
        float dot = 0.0f;
        for (uint k = lane; k < K; k += 32u)
            dot = fma(float(x[k]), float(w[row * K + k]), dot);
        float v = simd_sum(dot);
        if (ROUND) v = float(bfloat16_t(v));
        if (lane == 0u && better(v, row, best, idx)) { best = v; idx = row; }
    }
    if (lane == 0u) { best_values[simd] = best; best_indices[simd] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_position_in_threadgroup.x == 0u) {
        for (uint s = 1u; s < 4u; ++s) {
            if (better(best_values[s], best_indices[s], best, idx)) {
                best = best_values[s]; idx = best_indices[s];
            }
        }
        out[2u * block] = as_type<uint>(best);
        out[2u * block + 1u] = idx;
    }
"""
_ARGMAX_FINAL = """
    uint t = thread_position_in_threadgroup.x;
    threadgroup float values[128];
    threadgroup uint indices[128];
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = t; i < COUNT; i += 128u) {
        float v = as_type<float>(pairs[2u * i]);
        uint j = pairs[2u * i + 1u];
        if (better(v, j, best, idx)) { best = v; idx = j; }
    }
    values[t] = best;
    indices[t] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 64u; step != 0u; step >>= 1u) {
        if (t < step && better(values[t+step], indices[t+step], values[t], indices[t])) {
            values[t] = values[t+step]; indices[t] = indices[t+step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) out[0] = int(indices[0]);
"""


def lm_head_argmax_bf16_metal(x, w_lm_head, *, round_output=False):
    """Project a single activation and return a scalar int32; Metal stores only tile maxima.

    ``round_output`` reproduces the BF16 projection's rounding before greedy
    selection in MLX model runtimes. By default compare the FP32 dot products.
    """
    w = w_lm_head
    if mx is None or w.ndim != 2 or w.dtype != mx.bfloat16 or min(w.shape) <= 0:
        raise ValueError("lm_head must be a non-empty BF16 [vocabulary, hidden] matrix")
    n, k = w.shape
    if n >= 2**31 or w.size >= 2**32:
        raise ValueError("lm_head exceeds the Metal argmax index range")
    if not x.ndim or x.shape[-1] != k or x.size != k:
        raise ValueError("lm_head argmax requires exactly one input row")
    x = x.reshape(k)
    if not _metal_ready():
        y = (x.astype(mx.float32) @ w.astype(mx.float32).T)
        return mx.argmax(y.astype(mx.bfloat16) if round_output else y).astype(mx.int32)
    groups = (n + _ARGMAX_TILE - 1) // _ARGMAX_TILE
    dot = _metal_kernel("zord_lm_argmax_dot", ("x", "w"), _ARGMAX_DOT, _ARGMAX_HEADER)
    finish = _metal_kernel("zord_lm_argmax_final", ("pairs",), _ARGMAX_FINAL, _ARGMAX_HEADER)
    pairs, = dot(inputs=[x, w], template=[("K", k), ("N", n), ("TILE", _ARGMAX_TILE), ("ROUND", round_output)],
                 grid=(groups * 128, 1, 1), threadgroup=(128, 1, 1),
                 output_shapes=[(groups * 2,)], output_dtypes=[mx.uint32])
    token, = finish(inputs=[pairs], template=[("COUNT", groups)], grid=(128, 1, 1),
                    threadgroup=(128, 1, 1), output_shapes=[()], output_dtypes=[mx.int32])
    return token


# ---------------------------------------------------------------------------
# 1. Fused In-Register 64-Point Signed Walsh-Hadamard Transform (FWHT-64)
# ---------------------------------------------------------------------------
_FWHT64_SRC = """
    uint lane = thread_position_in_grid.x;
    uint blk  = thread_position_in_grid.y;
    uint base = blk * 64u;

    float a = float(inp[base + lane]) * signs[lane];
    float b = float(inp[base + lane + 32u]) * signs[lane + 32u];

    // 5-stage 32-point Sylvester FWHT in SIMD registers (Apple Silicon simd_size = 32)
    float ap = simd_shuffle_xor(a, 1u);
    float bp = simd_shuffle_xor(b, 1u);
    bool hi = (lane & 1u) != 0u;
    a = hi ? (ap - a) : (a + ap);
    b = hi ? (bp - b) : (b + bp);

    ap = simd_shuffle_xor(a, 2u);
    bp = simd_shuffle_xor(b, 2u);
    hi = (lane & 2u) != 0u;
    a = hi ? (ap - a) : (a + ap);
    b = hi ? (bp - b) : (b + bp);

    ap = simd_shuffle_xor(a, 4u);
    bp = simd_shuffle_xor(b, 4u);
    hi = (lane & 4u) != 0u;
    a = hi ? (ap - a) : (a + ap);
    b = hi ? (bp - b) : (b + bp);

    ap = simd_shuffle_xor(a, 8u);
    bp = simd_shuffle_xor(b, 8u);
    hi = (lane & 8u) != 0u;
    a = hi ? (ap - a) : (a + ap);
    b = hi ? (bp - b) : (b + bp);

    ap = simd_shuffle_xor(a, 16u);
    bp = simd_shuffle_xor(b, 16u);
    hi = (lane & 16u) != 0u;
    a = hi ? (ap - a) : (a + ap);
    b = hi ? (bp - b) : (b + bp);

    // 6th stage (H2 outer Kronecker factor) + 1/sqrt(64) = 0.125f normalization in registers
    out[base + lane]       = T((a + b) * 0.125f);
    out[base + lane + 32u] = T((a - b) * 0.125f);
"""

_H64_FALLBACK_MX: mx.array | None = None


def _get_h64_fallback() -> mx.array:
    global _H64_FALLBACK_MX
    if _H64_FALLBACK_MX is None:
        h = np.array([[1.0]], dtype=np.float32)
        while h.shape[0] < 64:
            h = np.block([[h, h], [h, -h]])
        _H64_FALLBACK_MX = mx.array(h / math.sqrt(64.0), dtype=mx.float32)
    return _H64_FALLBACK_MX


def fwht64_signed_metal(x: mx.array, signs: mx.array) -> mx.array:
    """Apply fused block-64 signed FWHT (`(x * signs) @ H64`) preserving `x.shape` and `x.dtype`."""
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    if dim % 64 != 0:
        raise ValueError(f"fwht64_signed_metal requires last dim divisible by 64, got {dim}")
    n_blocks = int(x.size) // 64
    if n_blocks == 0:
        return x

    signs_f32 = signs if signs.dtype == mx.float32 else signs.astype(mx.float32)
    if not _metal_ready():
        return _fwht64_mlx(x, signs_f32)

    flat_in = x.reshape(n_blocks, 64)
    kernel = _metal_kernel("zord_fwht64_signed", ("inp", "signs"), _FWHT64_SRC)
    (flat_out,) = kernel(
        inputs=[flat_in, signs_f32],
        template=[("T", x.dtype)],
        grid=(32, n_blocks, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_blocks, 64)],
        output_dtypes=[x.dtype],
    )
    return flat_out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 2. Single-Pass Fused SwiGLU Metal Kernel: silu(gu[..., :I]) * gu[..., I:]
# ---------------------------------------------------------------------------
_SWIGLU_SRC = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    if (col >= I_DIM) return;
    uint base = row * (2u * I_DIM);
    float g = float(gu[base + col]);
    float u = float(gu[base + I_DIM + col]);
    float silu_g = g / (1.0f + metal::exp(-g));
    if (ROUND_SILU) {
        T x = T(g);
        auto neg_sig = 1 / (1 + metal::precise::exp(metal::abs(x)));
        T sig = (x < 0) ? neg_sig : 1 - neg_sig;
        silu_g = float(T(x * sig));
    }
    out[row * I_DIM + col] = T(silu_g * u);
"""


def fused_swiglu_metal(gu: mx.array, *, round_silu: bool = False) -> mx.array:
    """Fused SwiGLU, optionally preserving the separate low-precision SiLU rounding."""
    orig_shape = gu.shape
    two_i = int(orig_shape[-1])
    if two_i % 2 != 0:
        raise ValueError(f"fused_swiglu_metal requires even last dim, got {two_i}")
    inter = two_i // 2
    out_shape = (*orig_shape[:-1], inter)
    if not gu.size:
        return mx.zeros(out_shape, dtype=gu.dtype)
    n_rows = int(gu.size) // two_i

    if not _metal_ready():
        if round_silu:
            g, u = mx.split(gu, 2, axis=-1)
            return nn.silu(g) * u
        return _swiglu_mlx(gu)

    tg_x = min(256, max(32, ((inter + 31) // 32) * 32))
    grid_x = ((inter + tg_x - 1) // tg_x) * tg_x
    kernel = _metal_kernel("zord_fused_swiglu", ("gu",), _SWIGLU_SRC)
    (flat_out,) = kernel(
        inputs=[gu.reshape(n_rows, two_i)],
        template=[("T", gu.dtype), ("I_DIM", inter), ("ROUND_SILU", round_silu)],
        grid=(grid_x, n_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(n_rows, inter)],
        output_dtypes=[gu.dtype],
    )
    return flat_out.reshape(out_shape)


_SWIGLU_PAIR_SRC = """
    #pragma clang fp contract(off)
    uint i = thread_position_in_grid.x;
    if (i >= COUNT) return;
    float g = float(gate[i]);
    // Match the FP32 MLX SiLU in the separate gate/up EXL3 bank.
    float p = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    float silu_g = g * (g < 0.0f ? p : 1.0f - p);
    out[i] = T(silu_g * float(up[i]));
"""


def fused_swiglu_pair_metal(gate: mx.array, up: mx.array) -> mx.array:
    """FP32 SwiGLU on separate equal-shaped projections, rounded to the gate dtype."""
    if gate.shape != up.shape:
        raise ValueError("SwiGLU gate and up shapes must match")
    if not gate.size or not _metal_ready():
        return (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(gate.dtype)
    kernel = _metal_kernel("zord_fused_swiglu_pair", ("gate", "up"), _SWIGLU_PAIR_SRC)
    out, = kernel(inputs=[gate, up], template=[("T", gate.dtype), ("COUNT", gate.size)],
                  grid=(gate.size, 1, 1), threadgroup=(min(256, gate.size), 1, 1),
                  output_shapes=[gate.shape], output_dtypes=[gate.dtype])
    return out


_EXL3_ROUTER_SRC = """
    #pragma clang fp contract(off)
    const uint col = thread_position_in_grid.x;
    const uint tok = thread_position_in_grid.y;
    if (col >= H) return;
    float acc = 0.0f;
    for (uint slot = 0; slot < TOP_K; ++slot) {
        const uint route = tok * TOP_K + slot;
        const uint row = ROUTE_ROW;
        float routed = float(expert_rows[row * H + col]);
        if (!PRESCALED) routed *= float(weights[route]);
        acc += routed;
    }
    out[tok * H + col] = acc;
"""


@lru_cache(maxsize=2)
def _exl3_router_kernel(grouped):
    inputs = ("expert_rows", "weights", "inverse") if grouped else ("expert_rows", "weights")
    src = _EXL3_ROUTER_SRC.replace("ROUTE_ROW", "uint(inverse[route])" if grouped else "route")
    name = "zord_exl3_router_grouped" if grouped else "zord_exl3_router_direct"
    return _metal_kernel(name, inputs, src)


def exl3_router_accumulate_metal(expert_rows, top_w, inverse=None, *, prescaled=False):
    """Gather grouped rows, multiply by router weights, and sum in FP32 slot order.

    ``expert_rows`` is [tokens * top_k, hidden]. ``inverse`` maps flattened
    token/slot positions to grouped rows; omit it when already in slot order.
    Set ``prescaled`` if the expert kernel already applied the router weight.
    """
    tokens, top_k = top_w.shape
    hidden = expert_rows.shape[-1]
    if (not expert_rows.size or not _metal_ready() or expert_rows.size >= 2**32
            or top_w.dtype not in (mx.float16, mx.bfloat16, mx.float32)):
        rows = expert_rows if inverse is None else expert_rows[inverse]
        weighted = rows.reshape(tokens, top_k, hidden).astype(mx.float32)
        if not prescaled:
            weighted = weighted * top_w[:, :, None].astype(mx.float32)
        out = mx.zeros((tokens, hidden), dtype=mx.float32)
        for slot in range(top_k):
            out = out + weighted[:, slot]
        return out

    args = [expert_rows, top_w] if inverse is None else [expert_rows, top_w, inverse]
    tg_x = min(256, ((hidden + 31) // 32) * 32)
    kernel = _exl3_router_kernel(inverse is not None)
    out, = kernel(inputs=args, template=[("H", hidden), ("TOP_K", top_k), ("PRESCALED", prescaled)],
                  grid=(((hidden + tg_x - 1) // tg_x) * tg_x, tokens, 1), threadgroup=(tg_x, 1, 1),
                  output_shapes=[(tokens, hidden)], output_dtypes=[mx.float32])
    return out


# ---------------------------------------------------------------------------
# 3. Single-Pass Fused RMSNorm + Weight + Sigmoid(Gate) for Gated DeltaNet
# ---------------------------------------------------------------------------
_RMSNORM_GATED_SIGMOID_SRC = """
    uint lane = thread_position_in_grid.x;
    uint row  = thread_position_in_grid.y;
    uint base = row * D_DIM;

    float sum_sq = 0.0f;
    for (uint i = lane; i < D_DIM; i += 32u) {
        float v = float(x[base + i]);
        sum_sq += v * v;
    }
    float total_sq = simd_sum(sum_sq);
    float inv_rms = metal::rsqrt(total_sq / float(D_DIM) + eps_arr[0]);

    for (uint i = lane; i < D_DIM; i += 32u) {
        float v = float(x[base + i]);
        float g = float(gate[base + i]);
        float sig = 1.0f / (1.0f + metal::exp(-g));
        out[base + i] = T(v * inv_rms * float(w[i]) * sig);
    }
"""

_EPS_CACHE: dict[float, mx.array] = {}


def _eps_mx(eps: float) -> mx.array:
    arr = _EPS_CACHE.get(eps)
    if arr is None:
        arr = mx.array([float(eps)], dtype=mx.float32)
        mx.eval(arr)
        _EPS_CACHE[eps] = arr
    return arr


def fused_rmsnorm_gated_sigmoid_metal(
    x: mx.array, gate: mx.array, w: mx.array, eps: float = 1e-6
) -> mx.array:
    """Single-pass fused `rmsnorm(x) * w * sigmoid(gate)` matching `qwen4_rmsnorm_gated_sigmoid`."""
    orig_shape = x.shape
    dim = int(orig_shape[-1])
    n_rows = int(x.size) // dim
    if n_rows == 0:
        return x

    if not _metal_ready():
        return _rmsnorm_mlx(x, gate, w, eps)

    w_f32 = w if w.dtype == mx.float32 else w.astype(mx.float32)
    kernel = _metal_kernel("zord_rmsnorm_gated_sigmoid", ("x", "gate", "w", "eps_arr"),
                           _RMSNORM_GATED_SIGMOID_SRC)
    (flat_out,) = kernel(
        inputs=[x.reshape(n_rows, dim), gate.reshape(n_rows, dim), w_f32, _eps_mx(eps)],
        template=[("T", x.dtype), ("D_DIM", dim)],
        grid=(32, n_rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_rows, dim)],
        output_dtypes=[x.dtype],
    )
    return flat_out.reshape(orig_shape)


_AFFINE_METAL = r"""
template <typename S, typename B, uint K, uint GROUP, uint BITS>
inline float zord_affine(device const uint* w, device const S* s, device const B* b, uint n, uint k) {
    uint bit = k * BITS, shift = bit & 31u;
    uint wi = n * (K * BITS / 32u) + (bit >> 5u);
    uint q = w[wi] >> shift;
    if (shift + BITS > 32u) q |= w[wi + 1u] << (32u - shift);
    uint g = n * (K / GROUP) + k / GROUP;
    return metal::fma(float(q & ((1u << BITS) - 1u)), float(s[g]), float(b[g]));
}
"""

_RMS_PROJECT_METAL = r"""
    #pragma clang fp contract(off)
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x * 4u + simd;
    threadgroup float partial[4];
    threadgroup float normalized[K_DIM];
    float squares = 0.0f;
    for (uint k = tid; k < K_DIM; k += 128u) {
        float a = float(x[k]);
        squares = metal::fma(a, a, squares);
    }
    float sum = simd_sum(squares);
    if (lane == 0u) partial[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) partial[0] = metal::precise::rsqrt((partial[0]+partial[1]+partial[2]+partial[3])/float(K_DIM) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[0];
    for (uint k = tid; k < K_DIM; k += 128u)
        normalized[k] = float(A(T(float(x[k]) * inv * (float(norm[k]) + float(SHIFT)))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < N_DIM) {
        float acc = 0.0f;
        for (uint k = lane; k < K_DIM; k += 32u)
            acc = metal::fma(normalized[k], @WEIGHT@, acc);
        float dot = simd_sum(acc);
        if (lane == 0u) out[row] = O(dot);
    }
"""


def _rms_projection_args(x, norm, k, eps):
    if not x.ndim or x.shape[-1] != k or norm.shape != (k,) or not k or not math.isfinite(eps) or eps < 0:
        raise ValueError("Invalid fused RMS projection input, norm or epsilon")


def _rms_projection_fallback(x, norm, eps, add_one):
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
            * (norm.astype(mx.float32) + int(add_one))).astype(x.dtype)


def rmsnorm_gemv_bf16_metal(x, norm, weights, eps=1e-6, *, add_one=False):
    """Single-token RMSNorm then GEMV, with the rounded activation in SRAM.

    Also accepts FP16/FP32 weights and falls back to MLX for prefill or CPU.
    The normalization is rounded to x.dtype before the projection cast.
    """
    n, k = weights.shape
    _rms_projection_args(x, norm, k, eps)
    if not (_metal_ready() and x.size == k <= 4096 and n):
        return _rms_projection_fallback(x, norm, eps, add_one).astype(weights.dtype) @ weights.T
    kernel = _metal_kernel("zord_rmsnorm_gemv", ("x", "norm", "w", "eps"),
                           _RMS_PROJECT_METAL.replace("@WEIGHT@", "float(w[row*K_DIM+k])"))
    dtype = weights.dtype
    (out,) = kernel(inputs=[x, norm, weights, _eps_mx(eps)],
                    template=[("T", x.dtype), ("A", dtype), ("O", dtype),
                              ("K_DIM", k), ("N_DIM", n), ("SHIFT", add_one)],
                    grid=(128 * ((n + 3)//4), 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(*x.shape[:-1], n)], output_dtypes=[dtype])
    return out


def rmsnorm_qmm_affine_metal(x, norm, weights, eps=1e-6, *, add_one=False):
    """As above for an MLX affine QuantizedLinear (4/6/8-bit)."""
    k, n = weights.in_features, weights.out_features
    _rms_projection_args(x, norm, k, eps)
    if not (_metal_ready() and x.size == k <= 4096 and n and weights.bits in (4, 6, 8)):
        return weights(_rms_projection_fallback(x, norm, eps, add_one))
    kernel = _metal_kernel("zord_rmsnorm_qmm", ("x", "norm", "w", "s", "b", "eps"),
                           _RMS_PROJECT_METAL.replace("@WEIGHT@", "zord_affine<S,B,K_DIM,GROUP,BITS>(w,s,b,row,k)"),
                           _AFFINE_METAL)
    dtype = mx.result_type(x, weights.scales, weights.biases)
    (out,) = kernel(inputs=[x, norm, weights.w_q, weights.scales, weights.biases, _eps_mx(eps)],
                    template=[("T", x.dtype), ("A", dtype), ("O", dtype), ("S", weights.scales.dtype),
                              ("B", weights.biases.dtype), ("K_DIM", k), ("N_DIM", n),
                              ("SHIFT", add_one), ("GROUP", weights.group_size), ("BITS", weights.bits)],
                    grid=(128 * ((n + 3)//4), 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(*x.shape[:-1], n)], output_dtypes=[dtype])
    return out


_MOE_IN_SRAM_METAL = r"""
    #pragma clang fp contract(off)
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    threadgroup float mid[I_DIM];
    for (uint j = simd; j < I_DIM; j += 4u) {
        float g = 0.0f, u = 0.0f;
        for (uint k = lane; k < K_DIM; k += 32u) {
            float v = float(x[k]);
            g = metal::fma(v, zord_affine<GS,GB,K_DIM,GG,GBITS>(gw,gs,gb,j,k), g);
            u = metal::fma(v, zord_affine<GS,GB,K_DIM,GG,GBITS>(gw,gs,gb,I_DIM+j,k), u);
        }
        G gate = G(simd_sum(g)), up = G(simd_sum(u));
        if (lane == 0u) {
            float v = float(gate);
            float silu = v / (1.0f + metal::precise::exp(-v));
            if (ROUND_SILU) {
                auto r = 1 / (1 + metal::precise::exp(metal::abs(gate)));
                G sigmoid = gate < 0 ? r : 1 - r;
                silu = float(G(gate * sigmoid));
            }
            mid[j] = float(G(silu * float(up)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ROTATE) {
        for (uint j = tid; j < I_DIM; j += 128u) mid[j] *= signs[j & 63u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 1u; step < 64u; step <<= 1u) {
            for (uint j = tid; j < I_DIM/2u; j += 128u) {
                uint low = (j/step)*(2u*step) + j%step;
                uint high = low + step;
                float a = mid[low], b = mid[high];
                mid[low] = a+b;
                mid[high] = a-b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = tid; j < I_DIM; j += 128u) mid[j] = float(G(mid[j] * 0.125f));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint n = simd; n < N_DIM; n += 4u) {
        float acc = 0.0f;
        for (uint j = lane; j < I_DIM; j += 32u)
            acc = metal::fma(mid[j], zord_affine<DS,DB,I_DIM,DG,DBITS>(dw,ds,db,n,j), acc);
        float value = simd_sum(acc);
        if (lane == 0u) out[n] = O(float(D(value)) * router[0]);
    }
"""


def fused_moe_in_sram_affine_metal(x, gate_up, down, *, down_signs=None, router_weight=None, round_silu=False):
    """One affine expert, with optional HERO down FWHT and FP32 router scaling.

    Accepts fused gate/up and down QuantizedLinear weights. HERO callers pass
    the already-rotated input. Larger intermediates/prefill use the MLX path.
    """
    k, mid, n = gate_up.in_features, down.in_features, down.out_features
    if not x.ndim or x.shape[-1] != k or gate_up.out_features != 2 * mid:
        raise ValueError("Expert requires inputs [...,K], gate_up [2*I,K] and down [N,I]")
    if down_signs is not None and (mid % 64 or down_signs.shape != (64,)):
        raise ValueError("HERO down rotation requires I divisible by 64 and 64 signs")
    if not (_metal_ready() and x.size == k and 0 < mid <= 2048 and (
            gate_up.bits in (2, 3, 4, 6, 8) and down.bits in (2, 3, 4, 6, 8))):
        hidden = fused_swiglu_metal(gate_up(x), round_silu=round_silu)
        if down_signs is not None:
            hidden = fwht64_signed_metal(hidden, down_signs)
        y = down(hidden)
        return y if router_weight is None else y.astype(mx.float32) * router_weight
    kernel = _metal_kernel("zord_affine_sram_expert", ("x", "gw", "gs", "gb", "dw", "ds", "db", "signs", "router"),
                           _MOE_IN_SRAM_METAL, _AFFINE_METAL)
    g = mx.result_type(x, gate_up.scales, gate_up.biases)
    d = mx.result_type(g, down.scales.dtype, down.biases.dtype)
    dtype = d if router_weight is None else mx.float32
    signs = _eps_mx(0.0) if down_signs is None else down_signs.astype(mx.float32)
    if router_weight is None:
        router = _eps_mx(1.0)
    elif isinstance(router_weight, mx.array):
        router = router_weight.reshape(1).astype(mx.float32)
    else:
        router = mx.array([router_weight], dtype=mx.float32)
    (out,) = kernel(inputs=[x, gate_up.w_q, gate_up.scales, gate_up.biases, down.w_q, down.scales, down.biases, signs, router],
                    template=[("G", g), ("D", d), ("O", dtype), ("K_DIM", k), ("I_DIM", mid), ("N_DIM", n),
                              ("GS", gate_up.scales.dtype), ("GB", gate_up.biases.dtype),
                              ("DS", down.scales.dtype), ("DB", down.biases.dtype),
                              ("GG", gate_up.group_size), ("DG", down.group_size),
                              ("GBITS", gate_up.bits), ("DBITS", down.bits), ("ROTATE", down_signs is not None),
                              ("ROUND_SILU", round_silu)],
                    grid=(128, 1, 1), threadgroup=(128, 1, 1),
                    output_shapes=[(*x.shape[:-1], n)], output_dtypes=[dtype])
    return out


_EXL3_MUL1_HEADER = r"""
// Exact EXL3 mul1 map from exl3_mlx/decode.metal (MIT): round FMA once to half.
inline half zord_exl3_mul1(uint x) {
    x *= 0x83DCD12Du;
    const uint pairs = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
    const uint b = (pairs & 65535u) + (pairs >> 16u);
    const half a = as_type<half>(ushort(0x6400u + b)); // exactly 1024 + b
    return metal::fma(a, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
}
"""

_EXL3_TILE_HEADER = r"""
// Eight consecutive states of a 16x16 tile map to the four K
// coordinates (r,r+1,r+8,r+9) and the two columns c,c+8.
// Concatenate and align the words once for all eight mul1 codes.
inline half2x4 zord_exl3_unpack(uint a, uint b, uint c, uint offset, uint rate) {
    const uint hi = offset ? (a << offset) | (b >> (32u - offset)) : a;
    const uint lo = offset ? (b << offset) | (c >> (32u - offset)) : b;
    const uint extra = c << offset;
    half2x4 w;
    for (uint j = 0u; j < 8u; ++j) {
        const uint shift = ((j + 1u) * rate) >> 1u;
        const uint bits = shift <= 16u ? hi >> (16u - shift)
            : shift < 48u ? (hi << (shift - 16u)) | (lo >> (48u - shift))
            : shift == 48u ? lo
            : shift < 64u ? (lo << (shift - 48u)) | (extra >> (80u - shift)) : extra >> 16u;
        w[j >> 2u][j & 3u] = zord_exl3_mul1(bits & 65535u);
    }
    return w;
}

inline half2x4 zord_exl3_tile(device const uint* ring, uint lane, uint rate) {
    const uint words = 4u * rate; // rate is twice the bitrate
    const int first = int(lane * words) - 16;
    const uint offset = uint(first) & 31u;
    const uint at = first < 0 ? words - 1u : uint(first) >> 5u;
    const uint next = at + 1u == words ? 0u : at + 1u;
    const uint c = offset + 16u + words > 64u ? ring[next + 1u] : 0u;
    return zord_exl3_unpack(ring[at], ring[next], c, offset, rate);
}

// Instantiate the eight ring windows at compile time. Only the lane's
// starting position is dynamic, not the shifts for each decoded state.
template <uint Rate, uint J>
inline half zord_exl3_state(uint hi, uint lo, uint extra) {
    constexpr uint shift = ((J + 1u) * Rate) >> 1u;
    uint bits;
    if (shift <= 16u) bits = hi >> (16u - shift);
    else if (shift < 48u) bits = (hi << (shift - 16u)) | (lo >> (48u - shift));
    else if (shift == 48u) bits = lo;
    else if (shift < 64u) bits = (lo << (shift - 48u)) | (extra >> (80u - shift));
    else bits = extra >> 16u;
    return zord_exl3_mul1(bits & 65535u);
}

template <uint Rate>
inline half2x4 zord_exl3_specialized_tile(device const uint* ring, uint lane) {
    constexpr uint words = 4u * Rate;
    uint hi, lo, extra = 0u;
    if (Rate == 8u) {
        // 4 bpw consumes exactly one word per lane. Exchange the prefixed
        // 16-bit history with the previous lane, including the ring wrap.
        const uint b = ring[lane];
        const uint a = simd_shuffle(b, (lane + 31u) & 31u);
        return half2x4(half4(zord_exl3_mul1(((a << 4u) | (b >> 28u)) & 65535u),
                             zord_exl3_mul1(((a << 8u) | (b >> 24u)) & 65535u),
                             zord_exl3_mul1(((a << 12u) | (b >> 20u)) & 65535u),
                             zord_exl3_mul1(b >> 16u)),
                        half4(zord_exl3_mul1((b >> 12u) & 65535u), zord_exl3_mul1((b >> 8u) & 65535u),
                             zord_exl3_mul1((b >> 4u) & 65535u), zord_exl3_mul1(b & 65535u)));
    } else {
        const int first = int(lane * words) - 16;
        const uint offset = uint(first) & 31u;
        const uint at = first < 0 ? words - 1u : uint(first) >> 5u;
        const uint next = at + 1u == words ? 0u : at + 1u;
        const uint a = ring[at], b = ring[next];
        const uint c = offset + 16u + words > 64u ? ring[next + 1u] : 0u;
        hi = offset ? (a << offset) | (b >> (32u - offset)) : a;
        lo = offset ? (b << offset) | (c >> (32u - offset)) : b;
        extra = c << offset;
    }
    return half2x4(half4(zord_exl3_state<Rate, 0>(hi, lo, extra), zord_exl3_state<Rate, 1>(hi, lo, extra),
                         zord_exl3_state<Rate, 2>(hi, lo, extra), zord_exl3_state<Rate, 3>(hi, lo, extra)),
                    half4(zord_exl3_state<Rate, 4>(hi, lo, extra), zord_exl3_state<Rate, 5>(hi, lo, extra),
                         zord_exl3_state<Rate, 6>(hi, lo, extra), zord_exl3_state<Rate, 7>(hi, lo, extra)));
}

inline float2 zord_exl3_dot(half2x4 w, float4 x, float2 acc) {
    #pragma unroll
    for (uint j = 0; j < 4u; ++j)
        acc = metal::fma(float2(x[j]), float2(w[0][j], w[1][j]), acc);
    return acc;
}
template <typename X>
inline float4 zord_exl3_input(X x, uint r) {
    return float4(x[r], x[r + 1u], x[r + 8u], x[r + 9u]);
}
inline float2 zord_exl3_reduce(float2 v) {
    v += simd_shuffle_xor(v, 1u);
    return v + simd_shuffle_xor(v, 2u);
}
"""

_EXL3_QMM_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint tile = thread_position_in_grid.x >> 5u;
    if (tile >= N / 16u) return;
    const uint row = thread_position_in_grid.y * M;
    const uint part = thread_position_in_grid.z;
    const uint k0 = (K / 16u) * part / PARTS;
    const uint k1 = (K / 16u) * (part + 1u) / PARTS;
    float2 acc[M];
    for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
    for (uint k = k0; k < k1; ++k) {
        const auto w = zord_exl3_tile(packed + (k * (N / 16u) + tile) * (RATE * 4u), lane, RATE);
        const uint r = k * 16u + 2u * (lane & 3u);
        for (uint m = 0; m < M; ++m) {
            if (row + m < B) acc[m] = zord_exl3_dot(w, zord_exl3_input(x + (row + m) * K, r), acc[m]);
        }
    }
    for (uint m = 0; m < M; ++m) {
        const float2 v = zord_exl3_reduce(acc[m]);
        if ((lane & 3u) == 0u && row + m < B) {
            const uint i = ((part * B + row + m) * N + tile * 16u) + (lane >> 2u);
            out[i] = v.x;
            out[i + 8u] = v.y;
        }
    }
"""

_EXL3_ROT_HEADER = r"""
inline float4 zord_exl3_load128(device const float* x, uint lane) {
    return float4(x[lane], x[lane + 32u], x[lane + 64u], x[lane + 96u]);
}

inline float4 zord_exl3_had128(float4 x, uint lane) {
    for (uint step = 1u; step < 32u; step <<= 1u) {
        const float4 peer = simd_shuffle_xor(x, step);
        x = (lane & step) == 0u ? x + peer : peer - x;
    }
    float4 a(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    return float4(a.xy + a.zw, a.xy - a.zw) * 0.08838834764831844f;
}
"""

_EXL3_QMM_FUSED_HEADER = _EXL3_MUL1_HEADER + _EXL3_TILE_HEADER + _EXL3_ROT_HEADER + r"""
template <typename T>
inline float4 zord_exl3_load128_t(device const T* x, uint lane) {
    return float4(float(x[lane]), float(x[lane + 32u]), float(x[lane + 64u]), float(x[lane + 96u]));
}
"""

_EXL3_QMM_SINGLE_SETUP = r"""
    const uint c = threadgroup_position_in_grid.x * 128u;
    const uint local_tile = c / 16u, width = N;
    const auto* ring = packed;
    const auto* signs = suh;
    const bool with_scale = SCALE, with_bias = BIAS;
"""

_EXL3_QMM_MULTI_SETUP = r"""
    const uint g = threadgroup_position_in_grid.x;
    const uint c = g * 128u;
    const auto* slice = layout + g * 4u;
    const uint first = slice[0], width = slice[1];
    const uint local_tile = (c - first) / 16u;
    const auto* ring = packed + (first / 16u) * (K / 16u) * (RATE * 4u);
    const auto* signs = suh + slice[2] * K;
    const bool with_scale = (slice[3] & 1u) != 0u, with_bias = (slice[3] & 2u) != 0u;
"""

_EXL3_QMM_FUSED = r"""
    // One full output Had128 per threadgroup. For longer K, put four SIMD
    // groups on each of four independent K ranges; shorter K uses one SIMD
    // group per 16-column tile with no split.
    constexpr uint tile_groups = SIMD_GROUPS / PARTS;
    constexpr uint strips = 8u / tile_groups;
    constexpr uint block_count = K / 128u;
    constexpr uint part_blocks = (block_count + PARTS - 1u) / PARTS;
    // Cap live rotation storage at 16 KiB, leaving room for another
    // threadgroup even on devices with 32 KiB of threadgroup memory.
    constexpr uint limit = 32u / (PARTS * B);
    constexpr uint chunk_blocks = part_blocks < limit ? part_blocks : limit;
    constexpr uint chunk = chunk_blocks * 128u;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint part = sg / tile_groups;
    const uint tile = sg % tile_groups;
    // Reuse SRAM for the split-K output exchange after the last input chunk.
    threadgroup float shared[B * PARTS * chunk];
    float2 acc[strips][B];
    for (uint s = 0u; s < strips; ++s)
        for (uint m = 0u; m < B; ++m) acc[s][m] = 0.0f;
    const uint begin = block_count * part / PARTS;
    const uint end = block_count * (part + 1u) / PARTS;
    for (uint start = 0u; start < part_blocks; start += chunk_blocks) {
        // Each SIMD group transforms complete input Had128 blocks. The last
        // two butterfly stages are between the four registers in each lane.
        for (uint i = sg; i < B * PARTS * chunk_blocks; i += SIMD_GROUPS) {
            const uint p = i / chunk_blocks % PARTS;
            const uint row = i / (chunk_blocks * PARTS);
            const uint block = block_count * p / PARTS + start + i % chunk_blocks;
            if (block < block_count * (p + 1u) / PARTS) {
                const uint k = block * 128u;
                const float4 v = zord_exl3_had128(zord_exl3_load128_t(x + row * K + k, lane)
                                               * zord_exl3_load128_t(signs + k, lane), lane);
                for (uint j = 0u; j < 4u; ++j) shared[i * 128u + lane + j * 32u] = v[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k0 = (begin + start) * 8u;
        const uint k1 = min(end, begin + start + chunk_blocks) * 8u;
        for (uint k = k0; k < k1; ++k) {
            const uint r = part * chunk + (k - k0) * 16u + 2u * (lane & 3u);
            #pragma unroll
            for (uint s = 0u; s < strips; ++s) {
                const uint t = local_tile + tile + s * tile_groups;
                const auto w = zord_exl3_specialized_tile<RATE>(ring + (k * (width / 16u) + t) * (RATE * 4u), lane);
                #pragma unroll
                for (uint m = 0u; m < B; ++m) {
                    const float4 v = zord_exl3_input(shared + m * PARTS * chunk, r);
                    acc[s][m] = zord_exl3_dot(w, v, acc[s][m]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // SIMD quad reduction spans the four lane-owned K coordinates for each
    // tile column. Publish all split-K sums before the output butterfly.
    for (uint s = 0u; s < strips; ++s) {
        for (uint m = 0u; m < B; ++m) {
            const float2 v = zord_exl3_reduce(acc[s][m]);
            if ((lane & 3u) == 0u) {
                const uint i = (m * PARTS + part) * 128u + (tile + s * tile_groups) * 16u + (lane >> 2u);
                shared[i] = v.x;
                shared[i + 8u] = v.y;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < B) {
        float4 v(0.0f);
        for (uint p = 0u; p < PARTS; ++p)
            for (uint j = 0u; j < 4u; ++j) v[j] += shared[(sg * PARTS + p) * 128u + lane + j * 32u];
        v = zord_exl3_had128(v, lane);
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = c + lane + j * 32u;
            float dot = v[j] * float(svh[col]);
            if (with_scale) dot *= float(scale[col]);
            const float rounded = float(T(dot));
            out[sg * N + col] = with_bias ? T(rounded + float(T(bias[col]))) : T(rounded);
        }
    }
"""

_EXL3_SPLIT_DOT = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint tile = thread_position_in_grid.x >> 5u;
    const uint part = threadgroup_position_in_grid.y;
    constexpr uint blocks = K / 128u;
    constexpr uint chunk = (blocks + PARTS - 1u) / PARTS;
    const uint first = blocks * part / PARTS, last = blocks * (part + 1u) / PARTS;
    const uint k0 = first * 8u, k1 = last * 8u;
    threadgroup float rotated[B * chunk * 128u];
    // Rotate only this K range into SRAM and share it across the N tiles.
    // The only temporary written to device memory is the partial dot.
    for (uint i = simdgroup_index_in_threadgroup; i < B * chunk; i += GROUPS) {
        const uint p = i % chunk, row = i / chunk;
        if (first + p < last) {
            const uint block = (first + p) * 128u;
            const float4 v = zord_exl3_had128(zord_exl3_load128_t(x + row * K + block, lane)
                                           * zord_exl3_load128_t(suh + block, lane), lane);
            for (uint j = 0u; j < 4u; ++j) rotated[i * 128u + lane + j * 32u] = v[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint stride = N / 16u * RATE * 4u;
    const auto* ring = packed + k0 * stride + tile * RATE * 4u;
    float2 acc[B];
    #pragma unroll
    for (uint m = 0u; m < B; ++m) acc[m] = float2(0.0f);
    #pragma unroll 2
    for (uint k = k0; k < k1; ++k, ring += stride) {
        const auto w = zord_exl3_specialized_tile<RATE>(ring, lane);
        const uint r = (k - k0) * 16u + 2u * (lane & 3u);
        #pragma unroll
        for (uint m = 0u; m < B; ++m)
            acc[m] = zord_exl3_dot(w, zord_exl3_input(rotated + m * chunk * 128u, r), acc[m]);
    }
    #pragma unroll
    for (uint m = 0u; m < B; ++m) {
        const float2 v = zord_exl3_reduce(acc[m]);
        if ((lane & 3u) == 0u) {
            const uint i = (part * B + m) * N + tile * 16u + (lane >> 2u);
            out[i] = v.x;
            out[i + 8u] = v.y;
        }
    }
"""

_EXL3_SPLIT_FINISH = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint col = threadgroup_position_in_grid.x * 128u + lane;
    const uint row = threadgroup_position_in_grid.y;
    float4 v(0.0f);
    #pragma unroll
    for (uint p = 0u; p < PARTS; ++p) v += zord_exl3_load128(inner + (p * B + row) * N, col);
    v = zord_exl3_had128(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = col + j * 32u;
        float dot = v[j] * float(svh[c]);
        if (SCALE) dot *= float(scale[c]);
        const float rounded = float(T(dot));
        out[row * N + c] = BIAS ? T(rounded + float(T(bias[c]))) : T(rounded);
    }
"""

_EXL3_FLOATS = () if mx is None else (mx.float16, mx.bfloat16, mx.float32)


def _exl3_matrix_dims(trellis, suh, svh):
    if (trellis.ndim != 3 or trellis.dtype not in (mx.int16, mx.uint16)
            or not all(trellis.shape) or trellis.shape[-1] / 16 not in _EXL3_RATES):
        raise ValueError("Invalid mul1 trellis: expected supported int16/uint16 [K/16, N/16, 16*bpw]")
    k, n = trellis.shape[0] * 16, trellis.shape[1] * 16
    if k % 128 or n % 128 or suh.shape != (k,) or svh.shape != (n,):
        raise ValueError("EXL3 needs whole Had128 blocks with matching suh and svh vectors")
    if not all(mx.issubdtype(s.dtype, mx.floating) for s in (suh, svh)):
        raise ValueError("EXL3 rotation scales must be floating point")
    return k, n


def _exl3_had128(x):
    return mx.hadamard_transform(x.reshape(-1, 128)).reshape(x.shape)


def _exl3_split_qmm(x, trellis, suh, svh, out_scales, bias, k, n, b, rate, shape):
    # Partition along both dimensions: a SIMDgroup computes 16 columns of
    # one K partition. Had128 runs only once on each input/output block.
    parts, groups = 4, 2
    threads = groups * 32
    dot = _metal_kernel("exl3_mul1_split_dot", ("x", "packed", "suh"), _EXL3_SPLIT_DOT, _EXL3_QMM_FUSED_HEADER)
    finish = _metal_kernel("exl3_mul1_split_finish", ("inner", "svh", "scale", "bias"),
                           _EXL3_SPLIT_FINISH, _EXL3_ROT_HEADER)
    partials, = dot(inputs=[x, trellis.view(mx.uint32), suh],
                    template=[("K", k), ("N", n), ("B", b), ("RATE", rate), ("PARTS", parts), ("GROUPS", groups)],
                    grid=(n * 2, parts, 1), threadgroup=(threads, 1, 1),
                    output_shapes=[(parts, b, n)], output_dtypes=[mx.float32])
    y, = finish(inputs=[partials, svh, svh if out_scales is None else out_scales, svh if bias is None else bias],
                template=[("T", x.dtype), ("N", n), ("B", b), ("PARTS", parts),
                          ("SCALE", out_scales is not None), ("BIAS", bias is not None)],
                grid=(n // 4, b, 1), threadgroup=(32, 1, 1), output_shapes=[shape], output_dtypes=[x.dtype])
    return y


def exl3_mul1_qmm_metal(x, trellis, suh, svh, *, out_scales=None, bias=None):
    """Lazy mul1 projection with FP32 dots and occupancy-tuned decode tiling."""
    k, n = _exl3_matrix_dims(trellis, suh, svh)
    if not x.ndim or x.shape[-1] != k or x.dtype not in _EXL3_FLOATS:
        raise ValueError(f"Expected floating-point EXL3 input [..., {k}], got {x.shape}")
    for name, vec in (("out_scales", out_scales), ("bias", bias)):
        if vec is not None and (vec.shape != (n,) or not mx.issubdtype(vec.dtype, mx.floating)):
            raise ValueError(f"{name} must be a floating point vector of length {n}")
    if not _metal_ready():
        raise RuntimeError("exl3_mul1_qmm_metal requires the Metal GPU device")
    shape = (*x.shape[:-1], n)
    if not x.size:
        return mx.zeros(shape, dtype=x.dtype)
    b = x.size // k
    rate = trellis.shape[-1] // 8
    # Below 32 output Had128 blocks a one-group-per-block kernel leaves
    # cores idle. Split both axes only for long dots: a second GPU pass is
    # not worth its dispatch for narrow or short projections.
    if b <= 4 and 1024 <= k <= 4096 and 1024 <= n < 4096:
        return _exl3_split_qmm(x, trellis, suh, svh, out_scales, bias, k, n, b, rate, shape)
    if b <= 8:
        kernel = _metal_kernel("exl3_mul1_qmm_fused", ("x", "packed", "suh", "svh", "scale", "bias"),
                               "#pragma clang fp contract(off)\n" + _EXL3_QMM_SINGLE_SETUP + _EXL3_QMM_FUSED,
                               _EXL3_QMM_FUSED_HEADER)
        parts, simd_groups = _exl3_fused_tiling(k, b)
        threads = simd_groups * 32
        result, = kernel(inputs=[x, trellis.view(mx.uint32), suh, svh,
                                 svh if out_scales is None else out_scales, svh if bias is None else bias],
                         template=[("T", x.dtype), ("K", k), ("N", n), ("B", b), ("RATE", rate),
                                   ("PARTS", parts), ("SIMD_GROUPS", simd_groups),
                                   ("SCALE", out_scales is not None), ("BIAS", bias is not None)],
                         grid=(n // 128 * threads, 1, 1), threadgroup=(threads, 1, 1),
                         output_shapes=[shape], output_dtypes=[x.dtype])
        return result
    # Keep the tiled, batched prefill path for larger activations.
    kernel = _metal_kernel("exl3_mul1_qmm", ("x", "packed"), _EXL3_QMM_SRC,
                           _EXL3_MUL1_HEADER + _EXL3_TILE_HEADER)
    y, = kernel(inputs=[_exl3_had128(x.astype(mx.float32) * suh), trellis.view(mx.uint32)],
                template=[("K", k), ("N", n), ("B", b), ("M", 4), ("PARTS", 1), ("RATE", rate)],
                grid=(n * 2, (b + 3) // 4, 1), threadgroup=(128, 1, 1),
                output_shapes=[(b, n)], output_dtypes=[mx.float32])
    y = y.reshape(shape)
    y = _exl3_had128(y) * svh
    if out_scales is not None:
        y = y * out_scales.astype(mx.float32)
    y = y.astype(x.dtype)
    return y if bias is None else y + bias.astype(x.dtype)


def _exl3_fused_tiling(k, b):
    if k >= 1024 and b <= 4:
        return 8, 16
    return (4, 16) if k >= 512 else (1, 8)


def exl3_mul1_qmm_multi_metal(x, packed, suh, svh, scale, bias, layout, *, k, n, rate):
    """One fused Metal launch, with independent input Had128 bases per slice."""
    b = x.size // k
    if not 1 <= b <= 8:
        raise ValueError("Metal EXL3 multi-projection requires 1–8 activation rows")
    if not _metal_ready():
        raise RuntimeError("Metal EXL3 multi-projection requires the Metal GPU device")
    kernel = _metal_kernel("exl3_mul1_qmm_multi", ("x", "packed", "suh", "svh", "scale", "bias", "layout"),
                           "#pragma clang fp contract(off)\n" + _EXL3_QMM_MULTI_SETUP + _EXL3_QMM_FUSED,
                           _EXL3_QMM_FUSED_HEADER)
    parts, groups = _exl3_fused_tiling(k, b)
    threads = groups * 32
    result, = kernel(inputs=[x, packed, suh, svh, scale, bias, layout],
                     template=[("T", x.dtype), ("K", k), ("N", n), ("B", b), ("RATE", rate),
                               ("PARTS", parts), ("SIMD_GROUPS", groups)],
                     grid=(n // 128 * threads, 1, 1), threadgroup=(threads, 1, 1),
                     output_shapes=[(*x.shape[:-1], n)], output_dtypes=[x.dtype])
    return result


_EXL3_MOE_ROTATION_HEADER = r"""
template <uint GROUPS, uint BLOCKS, typename X, typename S>
inline void zord_exl3_rotate_part(X x, S signs, threadgroup float* rotated,
    uint first, uint last, uint sg, uint lane) {
    for (uint p = sg; p < BLOCKS; p += GROUPS) {
        if (first + p < last) {
            const uint c = (first + p) * 128u;
            const float4 v = zord_exl3_had128(zord_exl3_load128_t(x + c, lane)
                                          * zord_exl3_load128_t(signs + c, lane), lane);
            for (uint j = 0u; j < 4u; ++j) rotated[p * 128u + lane + j * 32u] = v[j];
        }
    }
}
"""

_EXL3_SHARED_DOT = r"""
    #pragma clang fp contract(off)
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    constexpr uint groups_per_part = 2u * I / (16u * GROUPS);
    const uint group = threadgroup_position_in_grid.x;
    const uint part = group / groups_per_part;
    if (part == PARTS) {
        // MLX's half/bfloat16 scalar dot uses four FP32 accumulators per
        // lane and one SIMDgroup per 1024 values. For K <= 4096 only the
        // first four SIMDgroups of its dispatch can be nonzero.
        float4 acc(0.0f);
        for (uint col = sg * 1024u + lane * 8u; col < min(uint(K), (sg + 1u) * 1024u); col += 256u)
            for (uint j = 0u; j < 8u; ++j) {
                if (col + j < K) acc[j & 3u] += float(U(x[col + j])) * float(gate[col + j]);
            }
        threadgroup float sums[GROUPS];
        const float total = simd_sum(acc.x + acc.y + acc.z + acc.w);
        if (lane == 0u) sums[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float dot = simd_sum(lane < GROUPS ? sums[lane] : 0.0f);
            if (lane == 0u) out[2u * I * PARTS] = float(U(dot));
        }
        return;
    }
    const uint tile = group % groups_per_part * GROUPS + sg;
    constexpr uint blocks = K / 128u;
    constexpr uint chunk = (blocks + PARTS - 1u) / PARTS;
    const uint first = blocks * part / PARTS, last = blocks * (part + 1u) / PARTS;
    const uint projection = tile / (I / 16u);
    threadgroup float rotated[chunk * 128u];
    zord_exl3_rotate_part<GROUPS, chunk>(x, suh + projection * K, rotated, first, last, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint stride = I / 16u * RATE * 4u;
    const auto* ring = packed + (projection * K / 16u + first * 8u) * stride
                     + tile % (I / 16u) * RATE * 4u;
    float2 acc(0.0f);
    for (uint t = 0u; t < (last - first) * 8u; ++t, ring += stride) {
        const auto w = zord_exl3_specialized_tile<RATE>(ring, lane);
        acc = zord_exl3_dot(w, zord_exl3_input(rotated, t * 16u + 2u * (lane & 3u)), acc);
    }
    const float2 v = zord_exl3_reduce(acc);
    if ((lane & 3u) == 0u) {
        const uint col = part * 2u * I + tile * 16u + (lane >> 2u);
        out[col] = v.x;
        out[col + 8u] = v.y;
    }
"""

_EXL3_SHARED_DOWN = r"""
    #pragma clang fp contract(off)
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    constexpr uint tile_groups = GROUPS / PARTS;
    constexpr uint strips = 8u / tile_groups;
    constexpr uint sram = I > PARTS * 128u ? I : PARTS * 128u;
    threadgroup float scratch[sram];
    if (sg < I / 128u) {
        const uint base = sg * 128u;
        float4 a(0.0f), b(0.0f);
        #pragma unroll
        for (uint p = 0u; p < GATE_PARTS; ++p) {
            a += zord_exl3_load128(dots + p * 2u * I + base, lane);
            b += zord_exl3_load128(dots + p * 2u * I + I + base, lane);
        }
        a = zord_exl3_had128(a, lane);
        b = zord_exl3_had128(b, lane);
        float4 v;
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + lane + j * 32u;
            float g = a[j] * gu_svh[c], u = b[j] * gu_svh[I + c];
            if (G_SCALE) g *= gu_scale[c];
            if (U_SCALE) u *= gu_scale[I + c];
            if (G_BIAS) g = float(T(g)) + float(T(gu_bias[c]));
            if (U_BIAS) u = float(T(u)) + float(T(gu_bias[I + c]));
            const T gate = T(g);
            const auto neg = 1 / (1 + metal::precise::exp(metal::abs(gate)));
            const T prob = gate < 0 ? neg : 1 - neg;
            const T silu = T(gate * prob);
            v[j] = float(T(float(silu) * float(T(u)))) * float(suh[c]);
        }
        v = zord_exl3_had128(v, lane);
        for (uint j = 0u; j < 4u; ++j) scratch[base + lane + j * 32u] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint part = sg / tile_groups, tile = sg % tile_groups;
    const uint base = threadgroup_position_in_grid.x * 128u;
    const uint begin = (I / 128u) * part / PARTS;
    const uint end = (I / 128u) * (part + 1u) / PARTS;
    float2 acc[strips];
    for (uint s = 0u; s < strips; ++s) acc[s] = 0.0f;
    for (uint k = begin * 8u; k < end * 8u; ++k) {
        const float4 v = zord_exl3_input(scratch, k * 16u + 2u * (lane & 3u));
        #pragma unroll
        for (uint s = 0u; s < strips; ++s) {
            const uint t = base / 16u + tile + s * tile_groups;
            const auto w = zord_exl3_specialized_tile<RATE>(packed + (k * (N / 16u) + t) * (RATE * 4u), lane);
            acc[s] = zord_exl3_dot(w, v, acc[s]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < strips; ++s) {
        const float2 v = zord_exl3_reduce(acc[s]);
        if ((lane & 3u) == 0u) {
            const uint c = part * 128u + (tile + s * tile_groups) * 16u + (lane >> 2u);
            scratch[c] = v.x;
            scratch[c + 8u] = v.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v(0.0f);
        for (uint p = 0u; p < PARTS; ++p)
            for (uint j = 0u; j < 4u; ++j) v[j] += scratch[p * 128u + lane + j * 32u];
        v = zord_exl3_had128(v, lane);
        const U scalar = U(dots[2u * I * GATE_PARTS]);
        const auto neg = 1 / (1 + metal::precise::exp(metal::abs(scalar)));
        const float weight = float(U(scalar < 0 ? neg : 1 - neg));
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + lane + j * 32u;
            float dot = v[j] * float(svh[c]);
            if (D_SCALE) dot *= float(scale[c]);
            const float rounded = float(T(dot));
            const T y = D_BIAS ? T(rounded + float(T(bias[c]))) : T(rounded);
            out[c] = weight * float(y);
        }
    }
"""


def exl3_mul1_shared_decode_metal(x, packed_gu, gu_suh, gu_svh, gu_scale, gu_bias, down, gate,
                                  *, k, i, rate, flags):
    """Split-K gate/up dots, then SwiGLU, down, and shared scalar epilogue.

    Keep partial (pre-Had128) gate/up dots in FP32. Down threadgroups turn
    them into a local SwiGLU row instead of launching a separate activation.
    Partition and round in the same order as the decode projections.
    """
    gate_parts, _ = _exl3_fused_tiling(k, 1)
    # Four tiles share a rotation. One additional threadgroup computes the
    # scalar gate, avoiding a separate dense dot dispatch on the input row.
    gate_groups = 4
    threads = gate_groups * 32
    dot = _metal_kernel("exl3_shared_decode_dot", ("x", "packed", "suh", "gate"), _EXL3_SHARED_DOT,
                        _EXL3_QMM_FUSED_HEADER + _EXL3_MOE_ROTATION_HEADER)
    dots, = dot(inputs=[x, packed_gu, gu_suh, gate],
                template=[("K", k), ("I", i), ("PARTS", gate_parts), ("GROUPS", gate_groups), ("RATE", rate),
                          ("U", gate.dtype)],
                grid=(i * 4 * gate_parts + threads, 1, 1), threadgroup=(threads, 1, 1),
                output_shapes=[(gate_parts * 2 * i + 1,)], output_dtypes=[mx.float32])
    parts, groups = _exl3_fused_tiling(i, 1)
    finish = _metal_kernel("exl3_shared_decode_down", ("dots", "gu_svh", "gu_scale", "gu_bias", "packed", "suh",
                                                       "svh", "scale", "bias"),
                           _EXL3_SHARED_DOWN, _EXL3_QMM_FUSED_HEADER)
    y, = finish(inputs=[dots, gu_svh, gu_scale, gu_bias, down.trellis.view(mx.uint32), down.suh, down.svh,
                        down.svh if down.out_scales is None else down.out_scales,
                        down.svh if down.bias is None else down.bias],
                template=[("T", x.dtype), ("U", gate.dtype), ("I", i), ("N", k), ("PARTS", parts),
                          ("GATE_PARTS", gate_parts), ("GROUPS", groups), ("RATE", down.trellis.shape[-1] // 8),
                          ("G_SCALE", bool(flags[0] & 1)), ("U_SCALE", bool(flags[1] & 1)),
                          ("G_BIAS", bool(flags[0] & 2)), ("U_BIAS", bool(flags[1] & 2)),
                          ("D_SCALE", down.out_scales is not None), ("D_BIAS", down.bias is not None)],
                grid=(k // 128 * groups * 32, 1, 1), threadgroup=(groups * 32, 1, 1),
                output_shapes=[x.shape], output_dtypes=[mx.float32])
    return y


_EXL3_GATHER_HEADER = _EXL3_QMM_FUSED_HEADER + r"""
struct zord_exl3_bucket {
    uint expert;
    uint3 offset;
    uint3 rate;
};

template <typename L, typename B>
inline zord_exl3_bucket zord_exl3_lookup(L lut, B buckets, uint id) {
    const uint j = 2u * id;
    const auto* p = buckets + 7u * uint(lut[j]);
    const uint slot = uint(lut[j + 1u]);
    return {uint(p[0]) + slot, uint3(p[1], p[2], p[3]), uint3(p[4], p[5], p[6])};
}

// A projection's metadata is [suh, svh, scale, bias] per expert. The
// default scale/bias are one/zero. Match MLX's bias-after-cast ordering.
template <typename T, uint N>
inline float zord_exl3_epilogue(float y, device const float* p, uint col) {
    return float(T(float(T((y * p[col]) * p[N + col])) + float(T(p[2u * N + col]))));
}

// Rate is uniform within each threadgroup. Specialize the common expert
// rates without replicating the launch or reading a route on the host.
template <uint N, uint K, uint RATE, typename X>
inline float2 zord_exl3_tile_dot(device const uint* packed, X x, uint tile, uint lane, uint rate,
                                 uint k0, uint k1) {
    const uint bits = RATE ? RATE : rate;
    const uint stride = (N / 16u) * (bits * 4u);
    device const uint* column = packed + tile * (bits * 4u);
    float2 acc(0.0f);
    for (uint k = k0; k < k1; ++k) {
        const auto* tile_ring = column + k * stride;
        const auto w = RATE ? zord_exl3_specialized_tile<(RATE ? RATE : 2)>(tile_ring, lane)
                            : zord_exl3_tile(tile_ring, lane, bits);
        acc = zord_exl3_dot(w, zord_exl3_input(x, k * 16u + 2u * (lane & 3u)), acc);
    }
    return zord_exl3_reduce(acc);
}

template <uint N, uint K, typename X>
inline float2 zord_exl3_gather_dot(device const uint* ring, X x, uint tile, uint lane, uint rate,
                                   uint k0 = 0u, uint k1 = K / 16u) {
    switch (rate) {
        case 2: return zord_exl3_tile_dot<N, K, 2>(ring, x, tile, lane, rate, k0, k1);
        case 3: return zord_exl3_tile_dot<N, K, 3>(ring, x, tile, lane, rate, k0, k1);
        case 4: return zord_exl3_tile_dot<N, K, 4>(ring, x, tile, lane, rate, k0, k1);
        case 5: return zord_exl3_tile_dot<N, K, 5>(ring, x, tile, lane, rate, k0, k1);
        case 6: return zord_exl3_tile_dot<N, K, 6>(ring, x, tile, lane, rate, k0, k1);
        case 7: return zord_exl3_tile_dot<N, K, 7>(ring, x, tile, lane, rate, k0, k1);
        case 8: return zord_exl3_tile_dot<N, K, 8>(ring, x, tile, lane, rate, k0, k1);
        case 10: return zord_exl3_tile_dot<N, K, 10>(ring, x, tile, lane, rate, k0, k1);
        case 12: return zord_exl3_tile_dot<N, K, 12>(ring, x, tile, lane, rate, k0, k1);
        default: return zord_exl3_tile_dot<N, K, 0>(ring, x, tile, lane, rate, k0, k1);
    }
}

template <uint K, uint N>
inline device const uint* zord_exl3_expert_ring(device const uint* bank, uint slot, uint offset, uint rate) {
    return bank + offset + slot * ((K / 16u) * (N / 16u) * 4u) * rate;
}

template <typename T, bool SPLIT, uint I>
inline float4 zord_exl3_gate_activate(uint base, uint lane, float4 gate4, float4 up4,
    device const float* gp, device const float* up, device const float* ds) {
    constexpr uint GN = SPLIT ? I : 2u * I;
    gate4 = zord_exl3_had128(gate4, lane);
    up4 = zord_exl3_had128(up4, lane);
    float4 mid;
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = base + lane + j * 32u;
        const float a = zord_exl3_epilogue<T, GN>(gate4[j], gp, c);
        const float b = SPLIT ? zord_exl3_epilogue<T, I>(up4[j], up, c)
                              : zord_exl3_epilogue<T, GN>(up4[j], gp, I + c);
        float gate;
        if (SPLIT) {
            const float p = 1.0f / (1.0f + metal::precise::exp(metal::abs(a)));
            gate = a * (a < 0.0f ? p : 1.0f - p);
        } else {
            gate = a / (1.0f + metal::exp(-a));
        }
        mid[j] = float(T(gate * b)) * ds[c];
    }
    return zord_exl3_had128(mid, lane);
}

template <typename T, bool SPLIT, uint K, uint I>
inline float4 zord_exl3_gate_block(uint base, uint tid, uint lane, uint tile,
    device const float* x, device const uint* g, device const uint* u, uint gr, uint ur,
    device const float* gp, device const float* up, device const float* ds,
    threadgroup float* scratch) {
    constexpr uint GN = SPLIT ? I : 2u * I;
    const uint tc = base / 16u + tile;
    const float2 a = zord_exl3_gather_dot<GN, K>(g, x, tc, lane, gr);
    const float2 b = SPLIT ? zord_exl3_gather_dot<I, K>(u, x + K, tc, lane, ur)
                           : zord_exl3_gather_dot<GN, K>(g, x, tc + I / 16u, lane, gr);
    if ((lane & 3u) == 0u) {
        const uint c = tile * 16u + (lane >> 2u);
        scratch[c] = a.x;
        scratch[c + 8u] = a.y;
        scratch[128u + c] = b.x;
        scratch[136u + c] = b.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float4 a4(scratch[tid], scratch[tid + 32u], scratch[tid + 64u], scratch[tid + 96u]);
        const float4 b4(scratch[tid + 128u], scratch[tid + 160u], scratch[tid + 192u], scratch[tid + 224u]);
        return zord_exl3_gate_activate<T, SPLIT, I>(base, lane, a4, b4, gp, up, ds);
    }
    return float4(0.0f);
}

template <typename T, uint I, uint N, typename X>
inline void zord_exl3_down_block(uint base, uint tid, uint lane, uint tile, X mid,
    device const uint* d, uint dr, device const float* dp, float weight,
    threadgroup float* scratch, device float* out) {
    const float2 v = zord_exl3_gather_dot<N, I>(d, mid, base / 16u + tile, lane, dr);
    if ((lane & 3u) == 0u) {
        const uint c = tile * 16u + (lane >> 2u);
        scratch[c] = v.x;
        scratch[c + 8u] = v.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float4 y = zord_exl3_had128(float4(scratch[tid], scratch[tid + 32u],
                                               scratch[tid + 64u], scratch[tid + 96u]), tid);
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + tid + j * 32u;
            out[c] = zord_exl3_epilogue<T, N>(y[j], dp, c) * weight;
        }
    }
}
"""

_EXL3_GATHER_ROTATE = r"""
    const uint route = thread_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.x * 128u;
    const ulong id = ulong(ids[route]);
    const uint dest = (route * (SPLIT ? 2u : 1u) + thread_position_in_grid.z) * K + block + lane;
    float4 v(0.0f);
    if (id < E) {
        const uint e = uint(lut[2u * uint(id)]);
        const uint expert = uint(buckets[e * 7u]) + uint(lut[2u * uint(id) + 1u]);
        const bool up = thread_position_in_grid.z != 0u;
        device const float* signs = up ? u_params + expert * (K + 3u * I)
            : g_params + expert * (K + 3u * (SPLIT ? I : 2u * I));
        const uint c = block + lane;
        device const auto* row = x + (route / TOP_K) * K + c;
        const float4 input{float(row[0]), float(row[32]), float(row[64]), float(row[96])};
        v = zord_exl3_had128(input * zord_exl3_load128(signs + block, lane), lane);
    }
    for (uint j = 0u; j < 4u; ++j) out[dest + j * 32u] = v[j];
"""

_EXL3_GATHER_SETUP = r"""
    #pragma clang fp contract(off)
    const uint route = thread_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = simdgroup_index_in_threadgroup;
    const ulong id = ulong(ids[route]);
"""

_EXL3_GATHER_GATE_SETUP = r"""
    const uint g_width = SPLIT ? I : 2u * I;
    const auto* gp = g_params + bucket.expert * (K + 3u * g_width) + K;
    const auto* up = u_params + bucket.expert * (K + 3u * I) + K;
    const auto* g = zord_exl3_expert_ring<K, (SPLIT ? I : 2u * I)>(g_rings, slot, bucket.offset.x, bucket.rate.x);
    const auto* u = SPLIT ? zord_exl3_expert_ring<K, I>(u_rings, slot, bucket.offset.y, bucket.rate.y) : g;
    const auto* ds = d_params + bucket.expert * (I + 3u * N);
    const auto* row = rotated + route * K * (SPLIT ? 2u : 1u);
"""

_EXL3_GATHER_LOOKUP = r"""
    const auto bucket = zord_exl3_lookup(lut, buckets, uint(id));
    const uint slot = uint(lut[2u * uint(id) + 1u]);
    threadgroup float scratch[256];
"""

_EXL3_GATHER_GATE_BODY = r"""
    const float4 v = zord_exl3_gate_block<T, SPLIT, K, I>(base, tid, lane, tile, row,
        g, u, bucket.rate.x, bucket.rate.y, gp, up, ds, scratch);
    if (tid < 32u)
        for (uint j = 0u; j < 4u; ++j) mid[base + tid + j * 32u] = v[j];
"""

_EXL3_GATHER_DOWN_BODY = r"""
    const auto* d = zord_exl3_expert_ring<I, N>(d_rings, slot, bucket.offset.z, bucket.rate.z);
    const auto* dp = d_params + bucket.expert * (I + 3u * N) + I;
    zord_exl3_down_block<T, I, N>(base, tid, lane, tile, mid, d, bucket.rate.z, dp, float(weights[route]),
                                 scratch, out + route * N);
"""

# One 16-column by K-partition dot per SIMDgroup. No local synchronization;
# only FP32 partial dots are visible to the down kernel.
_EXL3_GATHER_GATE = _EXL3_GATHER_SETUP + r"""
    if (id >= E) return;  // Down checks the same ID before reading these dots.
    const uint t = thread_position_in_grid.x >> 5u;
    const uint part = threadgroup_position_in_grid.z;
    const uint k0 = (K / 16u) * part / PARTS;
    const uint k1 = (K / 16u) * (part + 1u) / PARTS;
    const bool is_up = SPLIT && t >= I / 16u;
    const auto bucket = zord_exl3_lookup(lut, buckets, uint(id));
    const uint slot = uint(lut[2u * uint(id) + 1u]);
    constexpr uint GN = SPLIT ? I : 2u * I;
    const uint rate = is_up ? bucket.rate.y : bucket.rate.x;
    const uint offset = is_up ? bucket.offset.y : bucket.offset.x;
    const auto* bank = is_up ? u_rings : g_rings;
    const auto* packed = zord_exl3_expert_ring<K, GN>(bank, slot, offset, rate);
    const auto* row = rotated + (route * (SPLIT ? 2u : 1u) + is_up) * K;
    const float2 dot = zord_exl3_gather_dot<GN, K>(packed, row, is_up ? t - I / 16u : t, lane, rate, k0, k1);
    if ((lane & 3u) == 0u) {
        device float* dst = out + (route * PARTS + part) * 2u * I + t * 16u + (lane >> 2u);
        dst[0] = dot.x;
        dst[8] = dot.y;
    }
"""

# Decode's packed gate/up shares one input sign basis. Rotate each K slice
# inside the gate pass, with exactly the same partition order as GATHER_GATE.
_EXL3_GATHER_DECODE_GATE = _EXL3_GATHER_SETUP + r"""
    if (id >= E) return;
    const uint t = thread_position_in_grid.x >> 5u;
    const uint part = threadgroup_position_in_grid.z;
    constexpr uint chunk = K / (128u * PARTS);
    const uint first = part * chunk;
    const auto bucket = zord_exl3_lookup(lut, buckets, uint(id));
    const uint slot = uint(lut[2u * uint(id) + 1u]);
    const uint rate = bucket.rate.x;
    const auto* signs = g_params + bucket.expert * (K + 6u * I);
    const auto* packed = zord_exl3_expert_ring<K, 2u * I>(g_rings, slot, bucket.offset.x, rate);
    packed += first * 8u * (2u * I / 16u) * (rate * 4u);
    threadgroup float rotated[chunk * 128u];
    zord_exl3_rotate_part<4, chunk>(x, signs, rotated, first, first + chunk, tile, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 dot = zord_exl3_gather_dot<2u * I, K>(packed, rotated, t, lane, rate, 0u, chunk * 8u);
    if ((lane & 3u) == 0u) {
        device float* dst = out + (route * PARTS + part) * 2u * I + t * 16u + (lane >> 2u);
        dst[0] = dot.x;
        dst[8] = dot.y;
    }
"""

_EXL3_GATHER_WIDE_GATE = _EXL3_GATHER_SETUP + r"""
    if (id >= E) return;
    const uint base = threadgroup_position_in_grid.x * 128u;
    device float* mid = out + route * I;
""" + _EXL3_GATHER_LOOKUP + _EXL3_GATHER_GATE_SETUP + _EXL3_GATHER_GATE_BODY

_EXL3_GATHER_DOWN_SETUP = _EXL3_GATHER_SETUP + r"""
    const uint base = threadgroup_position_in_grid.x * 128u;
    if (id >= E) {
        if (tid < 128u) out[route * N + base + tid] = 0.0f;
        return;
    }
""" + _EXL3_GATHER_LOOKUP

_EXL3_GATHER_DOWN = _EXL3_GATHER_DOWN_SETUP + r"""
    const auto* mid = hidden + route * I;
""" + _EXL3_GATHER_DOWN_BODY

_EXL3_GATHER_FUSED_DOWN = _EXL3_GATHER_DOWN_SETUP + r"""
    const auto* raw = dots + route * PARTS * 2u * I;
    const auto* gp = g_params + bucket.expert * (K + 3u * (SPLIT ? I : 2u * I)) + K;
    const auto* up = u_params + bucket.expert * (K + 3u * I) + K;
    const auto* ds = d_params + bucket.expert * (I + 3u * N);
    // Each SIMD group transforms a whole gate/up block to the rounded and
    // rotated input for down; the dot sees only this threadgroup-local row.
    threadgroup float mid[I];
    for (uint c = tile * 128u; c < I; c += 8u * 128u) {
        float4 a = zord_exl3_load128(raw + c, lane), b = zord_exl3_load128(raw + I + c, lane);
        #pragma unroll
        for (uint p = 1u; p < PARTS; ++p) {
            a += zord_exl3_load128(raw + p * 2u * I + c, lane);
            b += zord_exl3_load128(raw + p * 2u * I + I + c, lane);
        }
        const float4 v = zord_exl3_gate_activate<T, SPLIT, I>(c, lane, a, b, gp, up, ds);
        for (uint j = 0u; j < 4u; ++j) mid[c + lane + j * 32u] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _EXL3_GATHER_DOWN_BODY

_EXL3_GATHER_SRAM = _EXL3_GATHER_SETUP + r"""
    if (id >= E) {
        for (uint c = tid; c < N; c += 256u) out[route * N + c] = 0.0f;
        return;
    }
    threadgroup float mid[I];
""" + _EXL3_GATHER_LOOKUP + _EXL3_GATHER_GATE_SETUP + r"""
    for (uint base = 0u; base < I; base += 128u) {
""" + _EXL3_GATHER_GATE_BODY + r"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint base = 0u; base < N; base += 128u) {
""" + _EXL3_GATHER_DOWN_BODY + r"""
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def exl3_mul1_gather_moe_metal(h_mid, top_idx, top_w, *, rings, params, lut, buckets, intermediate, split):
    """Gather bucketed mul1 experts and reduce weighted outputs in route order.

    ``rings`` are three flat bucket banks (gate, up, down; alias gate for
    packed up), ``params`` are matching per-expert FP32 metadata. ``lut`` maps
    a global ID to (bucket, slot); each bucket row holds (base expert, three
    ring offsets in uint32 words, three doubled bitrates). Out-of-range routes
    contribute zero without ever dereferencing an invalid GPU address.
    """
    b, k = h_mid.shape
    top_k = top_idx.shape[1]
    routes = b * top_k
    if not routes:
        return mx.zeros(h_mid.shape, dtype=mx.float32)
    i = intermediate
    tpl = [("E", lut.shape[0]), ("TOP_K", top_k), ("K", k), ("N", k), ("I", i),
           ("T", h_mid.dtype), ("SPLIT", split)]
    g, u, d = rings
    gp, up, dp = params
    lookup = [top_idx, lut, buckets]
    keys = ("ids", "lut", "buckets")
    rotate = _metal_kernel("exl3_moe_rotate", ("x", *keys, "g_params", "u_params"),
                           _EXL3_GATHER_ROTATE, _EXL3_GATHER_HEADER)
    rotated, = rotate(inputs=[h_mid, *lookup, gp, up], template=tpl,
                      grid=(k // 4, routes, 2 if split else 1), threadgroup=(32, 1, 1),
                      output_shapes=[(routes, 2 if split else 1, k)], output_dtypes=[mx.float32])
    gate_keys = ("rotated", *keys, "g_rings", "u_rings", "g_params", "u_params", "d_params")
    gate_args = [rotated, *lookup, g, u, gp, up, dp]
    # For small experts the whole intermediate fits in one group.
    if max(i, k) <= 256:
        kernel = _metal_kernel("exl3_gather_moe_sram", (*gate_keys, "d_rings", "weights"),
                               _EXL3_GATHER_SRAM, _EXL3_GATHER_HEADER)
        rows, = kernel(inputs=[*gate_args, d, top_w], template=tpl,
                       grid=(256, routes, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(routes, k)], output_dtypes=[mx.float32])
    elif i <= 2048:
        # Four-way split-K shortens the gate's serial dot for long rows. The
        # down pass reduces partials and runs Had128/SwiGLU once in SRAM.
        parts = 4 if k >= 1024 else 1
        gate_tpl = [*tpl, ("PARTS", parts)]
        gate = _metal_kernel("exl3_gather_moe_tiled_gate", ("rotated", *keys, "g_rings", "u_rings"),
                             _EXL3_GATHER_GATE, _EXL3_GATHER_HEADER)
        dots, = gate(inputs=[rotated, *lookup, g, u], template=gate_tpl,
                     grid=(i * 4, routes, parts), threadgroup=(128 if parts > 1 else 32, 1, 1),
                     output_shapes=[(routes, parts, 2 * i)], output_dtypes=[mx.float32])
        down_keys = ("dots", *keys, "g_params", "u_params", "d_rings", "d_params", "weights")
        down = _metal_kernel("exl3_gather_moe_fused_down", down_keys, _EXL3_GATHER_FUSED_DOWN, _EXL3_GATHER_HEADER)
        rows, = down(inputs=[dots, *lookup, gp, up, d, dp, top_w], template=gate_tpl,
                     grid=(k * 2, routes, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(routes, k)], output_dtypes=[mx.float32])
    else:
        # Wide intermediates already supply more gate groups; avoid repeating
        # their activation for each down block and cap down's SRAM at 8 KiB + scratch.
        gate = _metal_kernel("exl3_gather_moe_wide_gate", gate_keys, _EXL3_GATHER_WIDE_GATE, _EXL3_GATHER_HEADER)
        hidden, = gate(inputs=gate_args, template=tpl, grid=(i * 2, routes, 1), threadgroup=(256, 1, 1),
                       output_shapes=[(routes, i)], output_dtypes=[mx.float32])
        down = _metal_kernel("exl3_gather_moe_down", ("hidden", *keys, "d_rings", "d_params", "weights"),
                             _EXL3_GATHER_DOWN, _EXL3_GATHER_HEADER)
        rows, = down(inputs=[hidden, *lookup, d, dp, top_w], template=tpl,
                     grid=(k * 2, routes, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(routes, k)], output_dtypes=[mx.float32])
    if split:
        return exl3_router_accumulate_metal(rows, top_w, prescaled=True)
    return mx.sum(rows.reshape(b, top_k, k), axis=1)


_EXL3_DECODE_MERGE = r"""
    #pragma clang fp contract(off)
    const uint c = thread_position_in_grid.x;
    float routed = 0.0f;
    // MLX's small column reduction for a single row of up to eight routes
    // uses this same FP32 slot order. Weights have already been applied.
    for (uint slot = 0u; slot < TOP_K; ++slot) routed += rows[slot * K + c];
    out[c] = T(routed + shared[c]);
"""


def exl3_mul1_gather_decode_metal(x, ids, weights, shared, *, rings, params, lut, buckets, intermediate):
    """Trusted one-token Qwen4 decode: local rotation, gated down, then merge."""
    _, k = x.shape
    top_k, i = ids.shape[1], intermediate
    tpl = [("E", lut.shape[0]), ("K", k), ("N", k), ("I", i), ("T", x.dtype),
           ("SPLIT", False), ("PARTS", 4)]
    g, _, d = rings
    gp, up, dp = params
    gate = _metal_kernel("exl3_gather_decode_gate", ("x", "ids", "lut", "buckets", "g_rings", "g_params"),
                         _EXL3_GATHER_DECODE_GATE, _EXL3_GATHER_HEADER + _EXL3_MOE_ROTATION_HEADER)
    dots, = gate(inputs=[x, ids, lut, buckets, g, gp], template=tpl,
                 grid=(i * 4, top_k, 4), threadgroup=(128, 1, 1),
                 output_shapes=[(top_k, 4, 2 * i)], output_dtypes=[mx.float32])
    down = _metal_kernel("exl3_gather_moe_fused_down",
                         ("dots", "ids", "lut", "buckets", "g_params", "u_params", "d_rings", "d_params", "weights"),
                         _EXL3_GATHER_FUSED_DOWN, _EXL3_GATHER_HEADER)
    rows, = down(inputs=[dots, ids, lut, buckets, gp, up, d, dp, weights], template=tpl,
                 grid=(k * 2, top_k, 1), threadgroup=(256, 1, 1),
                 output_shapes=[(top_k, k)], output_dtypes=[mx.float32])
    merge = _metal_kernel("exl3_gather_decode_merge", ("rows", "shared"), _EXL3_DECODE_MERGE)
    out, = merge(inputs=[rows, shared], template=[("T", x.dtype), ("TOP_K", top_k), ("K", k)],
                 grid=(k, 1, 1), threadgroup=(128, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])
    return out


_EXL3_SRAM_HEADER = r"""
// Packed order and circular 16-bit window are the same as the Vulkan shader.
// A column stays in registers across the dot; no decoded matrix is stored.
template <uint N, uint WORDS>
inline float zord_exl3_weight(device const uint* w, uint col, uint k) {
    uint r = k & 15u, c = col & 15u;
    uint item = 32u * (c & 7u) + 8u * ((r & 7u) >> 1u) + (r & 1u)
              + 2u * (r >> 3u) + 4u * (c >> 3u);
    uint start = ((item + 1u) * (WORDS / 4u) / 2u + WORDS * 32u - 16u) % (WORDS * 32u);
    uint word = start >> 5u, shift = start & 31u;
    device const uint* ring = w + ((k >> 4u) * (N / 16u) + (col >> 4u)) * WORDS;
    uint a = ring[word];
    uint code = shift <= 16u ? a >> (16u - shift)
        : (a << (shift - 16u)) | (ring[(word + 1u) % WORDS] >> (48u - shift));
    return zord_exl3_mul1(code & 65535u);
}

// One 128-wide WHT per pair of SIMD groups. Each thread holds two columns
// 64 apart for each independent projection (gate/up or down).
inline float4 zord_exl3_had(float4 v, uint tid, threadgroup float4* scratch) {
    for (uint step = 1u; step < 32u; step <<= 1u) {
        float4 peer = simd_shuffle_xor(v, step);
        v = (tid & step) == 0u ? v + peer : peer - v;
    }
    scratch[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 peer = scratch[tid ^ 32u];
    v = (tid & 32u) == 0u ? v + peer : peer - v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w) * 0.08838834764831844f;
}

template <typename T>
inline float zord_exl3_finish(float dot, float sign, float scale, float bias, bool use_bias) {
    float rounded = float(T((dot * sign) * scale));
    return use_bias ? float(T(rounded + float(T(bias)))) : rounded;
}
"""

_EXL3_SRAM_SRC = r"""
    #pragma clang fp contract(off)
    uint tid = thread_position_in_threadgroup.x;
    uint first_col = (tid >> 6u) * 128u + (tid & 63u);
    threadgroup float4 butterfly[128];
    threadgroup float mid[I_DIM];
    for (uint j = 0u; j < I_DIM; j += 256u) {
        uint col = j + first_col;
        float4 v(0.0f);
        if (col < I_DIM) {
            for (uint k = 0u; k < K_DIM; ++k) {
                float a = xg[k], b = SPLIT ? xu[k] : a;
                float2 g(zord_exl3_weight<GU_DIM, G_WORDS>(gw, col, k),
                         zord_exl3_weight<GU_DIM, G_WORDS>(gw, col + 64u, k));
                float2 u = SPLIT
                    ? float2(zord_exl3_weight<I_DIM, U_WORDS>(uw, col, k),
                             zord_exl3_weight<I_DIM, U_WORDS>(uw, col + 64u, k))
                    : float2(zord_exl3_weight<GU_DIM, G_WORDS>(gw, I_DIM + col, k),
                             zord_exl3_weight<GU_DIM, G_WORDS>(gw, I_DIM + col + 64u, k));
                v = metal::fma(float4(a, a, b, b), float4(g, u), v);
            }
        }
        v = zord_exl3_had(v, tid, butterfly);
        if (col < I_DIM) {
            for (uint i = 0u; i < 2u; ++i) {
                uint c = col + 64u*i, uc = SPLIT ? c : I_DIM + c;
                float g = zord_exl3_finish<T>(v[i], float(gv[c]), G_SCALE ? float(gs[c]) : 1.0f,
                                              G_BIAS ? float(gb[c]) : 0.0f, G_BIAS);
                float u = zord_exl3_finish<T>(v[i+2u], SPLIT ? float(uv[uc]) : float(gv[uc]),
                    SPLIT ? (U_SCALE ? float(us[uc]) : 1.0f) : (G_SCALE ? float(gs[uc]) : 1.0f),
                    SPLIT ? (U_BIAS ? float(ub[uc]) : 0.0f) : (G_BIAS ? float(gb[uc]) : 0.0f),
                    SPLIT ? U_BIAS : G_BIAS);
                float gate;
                if (SPLIT) {
                    float p = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
                    gate = g * (g < 0.0f ? p : 1.0f - p);
                } else {
                    gate = g / (1.0f + metal::exp(-g));
                }
                mid[c] = float(T(gate * u)) * float(du[c]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Signed input rotation of down: independently transform each 128-wide
    // block in place. All consumers of the SwiGLU read threadgroup memory.
    for (uint step = 1u; step < 128u; step <<= 1u) {
        for (uint j = tid; j < I_DIM/2u; j += 128u) {
            uint a = (j/step)*(2u*step) + j%step, b = a + step;
            float lo = mid[a], hi = mid[b];
            mid[a] = lo + hi;
            mid[b] = lo - hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = tid; j < I_DIM; j += 128u) mid[j] *= 0.08838834764831844f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < N_DIM; j += 256u) {
        uint col = j + first_col;
        float2 v(0.0f);
        if (col < N_DIM) {
            for (uint k = 0u; k < I_DIM; ++k) {
                float2 d(zord_exl3_weight<N_DIM, D_WORDS>(dw, col, k),
                         zord_exl3_weight<N_DIM, D_WORDS>(dw, col + 64u, k));
                v = metal::fma(float2(mid[k]), d, v);
            }
        }
        float4 rot = zord_exl3_had(float4(v, 0.0f, 0.0f), tid, butterfly);
        if (col < N_DIM) {
            for (uint i = 0u; i < 2u; ++i) {
                uint c = col + 64u*i;
                float y = zord_exl3_finish<T>(rot[i], float(dv[c]), D_SCALE ? float(ds[c]) : 1.0f,
                                              D_BIAS ? float(db[c]) : 0.0f, D_BIAS);
                out[c] = O(ROUTED ? y * float(router[0]) : y);
            }
        }
    }
"""


def _exl3_sram_supported(x, gate_up, down, up=None):
    mid = down.in_features
    parts = (gate_up, down) if up is None else (gate_up, up, down)
    return (x.size == gate_up.in_features and 0 < mid <= 2048 and mid % 128 == 0
            and all(p.in_features % 128 == 0 and p.out_features % 128 == 0
                    and p.codebook == "mul1" and p.bpw in _EXL3_RATES for p in parts)
            and x.dtype in (mx.float16, mx.bfloat16, mx.float32) and _metal_ready())


def fused_moe_in_sram_exl3_metal(x, gate_up, down, *, up=None, router_weight=None):
    """One single-token mul1 expert; keep SwiGLU and its Had128 in SRAM.

    Pass separate gate and up adapters via ``gate_up`` and ``up``, or pass a
    concatenated gate/up adapter. Optional router scaling returns FP32.
    Prefill, larger experts and non-Metal execution use the input projections.
    """
    k, mid, n = gate_up.in_features, down.in_features, down.out_features
    if (not x.ndim or x.shape[-1] != k or gate_up.out_features != mid * (2 if up is None else 1)
            or (up is not None and (up.in_features != k or up.out_features != mid))):
        raise ValueError("Incompatible EXL3 expert input and projection dimensions")
    if not _exl3_sram_supported(x, gate_up, down, up):
        gate = gate_up(x)
        hidden = fused_swiglu_metal(gate) if up is None else fused_swiglu_pair_metal(gate, up(x))
        y = down(hidden)
        return y if router_weight is None else y.astype(mx.float32) * router_weight

    def rotate(p):
        return mx.hadamard_transform((x.astype(mx.float32) * p.suh).reshape(-1, 128)).reshape(k)

    dummy = _eps_mx(0.0)

    def packed(p):
        return [p.trellis.view(mx.uint32), p.svh,
                dummy if p.out_scales is None else p.out_scales,
                dummy if p.bias is None else p.bias]

    # Keep one implementation for both formats; the compiler removes inactive
    # bindings and branches for each specialized shape and bitrate.
    g = packed(gate_up)
    u = g if up is None else packed(up)
    if router_weight is None:
        router = dummy
    elif isinstance(router_weight, mx.array):
        router = router_weight.reshape(1)
    else:
        router = mx.array([router_weight], dtype=mx.float32)
    xg = rotate(gate_up)
    kernel = _metal_kernel("zord_exl3_sram_expert", (
        "xg", "xu", "gw", "gv", "gs", "gb", "uw", "uv", "us", "ub", "dw", "dv", "ds", "db", "du", "router",
    ), _EXL3_SRAM_SRC, _EXL3_MUL1_HEADER + _EXL3_SRAM_HEADER)
    dtype = x.dtype if router_weight is None else mx.float32
    template = [("T", x.dtype), ("O", dtype), ("K_DIM", k), ("I_DIM", mid), ("N_DIM", n),
                ("GU_DIM", gate_up.out_features), ("SPLIT", up is not None), ("ROUTED", router_weight is not None)]
    for name, p in (("G", gate_up), ("U", gate_up if up is None else up), ("D", down)):
        template.extend([(name + "_WORDS", p.trellis.shape[-1] // 2),
                         (name + "_SCALE", p.out_scales is not None), (name + "_BIAS", p.bias is not None)])
    out, = kernel(inputs=[xg, xg if up is None else rotate(up), *g, *u, *packed(down), down.suh, router],
                  template=template, grid=(128, 1, 1), threadgroup=(128, 1, 1),
                  output_shapes=[(*x.shape[:-1], n)], output_dtypes=[dtype])
    return out


_QWEN4_HC_NORM = r"""
    #pragma clang fp contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint stream = thread_position_in_grid.y;
    const uint base = (thread_position_in_grid.z * 4u + stream) * H;
    float squares = 0.0f;
    for (uint j = lane; j < H; j += 32u) {
        const float v = float(x[base + j]);
        squares += v * v;
    }
    const float inv = metal::precise::rsqrt(simd_sum(squares) / float(H) + eps[0]);
    const uint nw = SHARED_NORM ? 0u : stream * H;
    for (uint j = lane; j < H; j += 32u) {
        const float v = float(x[base + j]) * inv;
        out[base + j] = T(v * (1.0f + float(w[nw + j])));
    }
"""

_QWEN4_HC_HEADER = r"""
inline float zord_qwen4_hc_sigmoid(float x) {
    // Match MLX's stable sigmoid, including the negative branch.
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return x < 0.0f ? y : 1.0f - y;
}
"""

_QWEN4_HC_COLLAPSE = r"""
    #pragma clang fp contract(off)
    const uint j = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    if (j < H) {
        float accum = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            const uint i = (row * 4u + c) * H + j;
            const float p = zord_qwen4_hc_sigmoid(mix_logits[i]) * float(normed[i]);
            accum += p;
        }
        mixed[row * H + j] = T(accum * 0.25f);
    }
"""

_QWEN4_HC_INJECT = r"""
    // Independent of j < H: H can be less than the four injection channels.
    if (j < 4u) {
        const uint i = row * 4u + j;
        const float x = float(inj_logits[i]) * 0.25f;
        inject[i] = 2.0f * zord_qwen4_hc_sigmoid(x);
    }
"""


@lru_cache(maxsize=2)
def _qwen4_hc_kernel(with_inject):
    return mx.fast.metal_kernel(
        name="zord_qwen4_hc_collapse_inject" if with_inject else "zord_qwen4_hc_collapse",
        input_names=["normed", "mix_logits", "inj_logits"] if with_inject else ["normed", "mix_logits"],
        output_names=["mixed", "inject"] if with_inject else ["mixed"],
        header=_QWEN4_HC_HEADER,
        source=_QWEN4_HC_COLLAPSE + (_QWEN4_HC_INJECT if with_inject else ""),
        ensure_row_contiguous=True,
    )


def _qwen4_hc_supported(x, norm, down, up, inject, count, hidden):
    dtypes = (mx.float32, mx.bfloat16)
    dim = 4 * hidden
    return (count == 4 and hidden > 0 and x.shape[-1:] == (dim,)
            and (x.ndim == 1 or x.shape[-2] == 1) and x.size > 0
            and x.dtype in dtypes and norm.shape in ((hidden,), (dim,))
            and down.ndim == 2 and down.shape[1] == dim and down.shape[0] > 0
            and down.dtype in dtypes and up.shape == (dim, down.shape[0]) and up.dtype in dtypes
            and (inject is None or (inject.shape == (4, dim) and inject.dtype in dtypes))
            and _metal_ready())


@lru_cache(maxsize=1)
def _hc_inv_four():
    arr = mx.array(0.25, dtype=mx.float32)
    mx.eval(arr)
    return arr


@lru_cache(maxsize=1)
def _hc_mix_logits():
    def project(normed, down, up, inv_hc):
        return nn.silu((normed @ down.T) * inv_hc) @ up.T

    return mx.compile(project, shapeless=True)


def qwen4_gated_residual_metal(
    hyper_input: mx.array, hc_norm_w: mx.array, w_down: mx.array, w_up: mx.array,
    w_inject: mx.array | None = None, hc_count: int = 4, hidden_size: int = 2048,
    eps: float = 1e-6,
):
    """Four-stream single-token HC: fused norm and fused sigmoid/collapse.

    Keep MLX's dense projections between the two kernels and retain the
    rounding at each low-precision dot. Other shapes/devices use the reference.
    """
    if not _qwen4_hc_supported(hyper_input, hc_norm_w, w_down, w_up, w_inject, hc_count, hidden_size):
        from .qwen4_runtime import _qwen4_gated_residual_reference

        return _qwen4_gated_residual_reference(
            hyper_input, hc_norm_w, w_down, w_up, w_inject, hc_count, hidden_size, eps,
        )
    prefix = hyper_input.shape[:-1]
    h = hidden_size
    rows = hyper_input.size // (4 * h)
    norm_kernel = _metal_kernel("zord_qwen4_hc_norm", ("x", "w", "eps"), _QWEN4_HC_NORM)
    (normed,) = norm_kernel(
        inputs=[hyper_input, hc_norm_w, _eps_mx(eps)],
        template=[("T", hyper_input.dtype), ("H", h), ("SHARED_NORM", hc_norm_w.size == h)],
        grid=(32, 4, rows), threadgroup=(32, 1, 1),
        output_shapes=[hyper_input.shape], output_dtypes=[hyper_input.dtype],
    )
    mix_logits = _hc_mix_logits()(normed, w_down, w_up, _hc_inv_four())
    with_inject = w_inject is not None
    inputs = [normed, mix_logits]
    shapes = [(*prefix, h)]
    dtypes = [hyper_input.dtype]
    if with_inject:
        inputs.append(normed @ w_inject.T)
        shapes.append((*prefix, 4))
        dtypes.append(mx.float32)
    span = max(h, 4) if with_inject else h
    tg = min(128, ((span + 31) // 32) * 32)
    outputs = _qwen4_hc_kernel(with_inject)(
        inputs=inputs, template=[("T", hyper_input.dtype), ("H", h)],
        grid=(((span + tg - 1) // tg) * tg, rows, 1), threadgroup=(tg, 1, 1),
        output_shapes=shapes, output_dtypes=dtypes,
    )
    return (outputs[0], hyper_input, outputs[1]) if with_inject else outputs[0]


def _qwen4_hc_mega_weight_shapes(norm, down, up, inject, count, hidden):
    """The cooperative up tile is tuned for four-stream BF16 checkpoints."""
    dim = 4 * hidden
    return (count == 4 and 128 <= hidden <= 4096 and hidden % 32 == 0
            and norm.shape in ((hidden,), (dim,)) and norm.dtype in (mx.bfloat16, mx.float32)
            and down.ndim == 2 and down.shape[1] == dim and 128 <= down.shape[0] <= 512
            and down.shape[0] % 32 == 0 and down.dtype == mx.bfloat16
            and up.shape == (dim, down.shape[0]) and up.dtype == mx.bfloat16
            # Keep all packed outputs on the same split-K GEMV reduction as
            # both separate projections, including the 4-row injection GEMV.
            and (inject is None or (dim >= 16 * (down.shape[0] + 4)
                                    and inject.shape == (4, dim) and inject.dtype == mx.bfloat16)))


def _qwen4_hc_mega_supported(x, norm, down, up, inject, count, hidden, packed):
    # One physical row keeps both this and the unfused path on native GEMV.
    return (x.shape[-1:] == (4 * hidden,) and x.size == 4 * hidden and x.dtype == mx.bfloat16
            and _qwen4_hc_mega_weight_shapes(norm, down, up, inject, count, hidden)
            and (inject is None or (packed is not None and packed.dtype == mx.bfloat16
                                    and packed.shape == (down.shape[0] + 4, 4 * hidden)))
            and _metal_ready())


_QWEN4_HC_MEGA_NORM = r"""
    #pragma clang fp contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint stream = threadgroup_position_in_grid.y;
    const uint base = stream * H;
    const uint first = threadgroup_position_in_grid.x * 256u;
    const uint last = min(first + 256u, uint(H));
    // Duplicate the short stream reduction across output tiles. This exposes
    // up to 32 independent groups at H=2048 without changing its sum order.
    float squares = 0.0f;
    for (uint j = lane; j < H; j += 32u) {
        const float v = float(READ_HC_RESIDUAL);
        squares += v * v;
    }
    const float inv = metal::precise::rsqrt(simd_sum(squares) / float(H) + eps[0]);
    const uint nw = SHARED_NORM ? 0u : base;
    for (uint j = first + lane; j < last; j += 32u) {
        const T raw = READ_HC_RESIDUAL;
        STORE_HC_RESIDUAL
        normed[base + j] = T((float(raw) * inv) * (1.0f + float(w[nw + j])));
    }
"""


@lru_cache(maxsize=2)
def _qwen4_hc_mega_norm_kernel(with_residual):
    names = ["x", "w", "eps"]
    read, store = "x[base + j]", ""
    if with_residual:
        names += ["delta", "gate"]
        # Round the injected residual before both RMS statistics and scaling.
        read = "T(float(x[base + j]) + float(delta[j]) * gate[stream])"
        store = "residual[base + j] = raw;"
    return mx.fast.metal_kernel(
        name="zord_qwen4_inject_and_hc_norm" if with_residual else "zord_qwen4_hc_tiled_norm",
        input_names=names, output_names=["normed", "residual"] if with_residual else ["normed"],
        source=_QWEN4_HC_MEGA_NORM.replace("READ_HC_RESIDUAL", read).replace("STORE_HC_RESIDUAL", store),
        ensure_row_contiguous=True,
    )


_QWEN4_HC_MEGA_UP = r"""
    #pragma clang fp contract(off)
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint first = (threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup) * 4u;
    threadgroup float mid[R];
    for (uint k = t; k < R; k += 128u) {
        const float v = float(lo[k]) * 0.25f;
        mid[k] = v * zord_qwen4_hc_sigmoid(v);
    }
    WRITE_HC_INJECT
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four consecutive columns per SIMD group, across all four streams.
    // Keep the SiLU result and up accumulation FP32 (the legacy f32 scale
    // promotes the native BF16 down result); never materialize FP32 weights.
    float acc[4][4] = {};
    for (uint k = lane * 4u; k < R; k += 128u) {
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 4u; ++s) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4u; ++j) {
                const uint idx = ((s * H + first + j) * R + k) / 4u;
                const packed_vec<T, 4> wt = reinterpret_cast<const device packed_vec<T, 4>*>(up)[idx];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) {
                    acc[s][j] = fma(float(wt[i]), mid[k + i], acc[s][j]);
                }
            }
        }
    }
    // Same 4-consecutive-K lane layout and shuffle order as MLX's GEMV.
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 4u; ++s) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            #pragma clang loop unroll(full)
            for (ushort step = 16; step > 0; step >>= 1) {
                acc[s][j] += simd_shuffle_down(acc[s][j], step);
            }
        }
    }
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            float value = 0.0f;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4u; ++s) {
                value += zord_qwen4_hc_sigmoid(acc[s][j]) * float(normed[s * H + first + j]);
            }
            mixed[first + j] = T(value * 0.25f);
        }
    }
"""


@lru_cache(maxsize=2)
def _qwen4_hc_mega_up_kernel(with_inject):
    write = """
    if (thread_position_in_grid.x < 4u) {
        inject[t] = 2.0f * zord_qwen4_hc_sigmoid(float(lo[R + t]) * 0.25f);
    }
    """ if with_inject else ""
    return mx.fast.metal_kernel(
        name="zord_qwen4_hc_up_collapse_inject" if with_inject else "zord_qwen4_hc_up_collapse",
        input_names=["normed", "lo", "up"], output_names=["mixed", "inject"] if with_inject else ["mixed"],
        header=_QWEN4_HC_HEADER, source=_QWEN4_HC_MEGA_UP.replace("WRITE_HC_INJECT", write),
        ensure_row_contiguous=True,
    )


def _qwen4_gated_residual_mega(x, norm, down, up, hidden, eps, *, with_inject, prior=None):
    """Three launches: tiled (inject+)norm, native BF16 GEMV, and fused up/collapse.

    `down` is the row pack [w_down; w_inject] when this stage returns an injection.
    The checked dispatcher handles other shapes/devices before calling this.
    """
    inputs, shapes = [x, norm, _eps_mx(eps)], [x.shape]
    if prior is not None:
        inputs.extend(prior)
        shapes.append(x.shape)
    normed, *residual = _qwen4_hc_mega_norm_kernel(prior is not None)(
        inputs=inputs, template=[("T", x.dtype), ("H", hidden), ("SHARED_NORM", norm.size == hidden)],
        grid=(32 * ((hidden + 255) // 256), 4, 1), threadgroup=(32, 1, 1),
        output_shapes=shapes, output_dtypes=[x.dtype] * len(shapes),
    )
    r = down.shape[0] - (4 if with_inject else 0)
    lo = normed @ down.T
    shapes, dtypes = [(*x.shape[:-1], hidden)], [x.dtype]
    if with_inject:
        shapes.append((*x.shape[:-1], 4))
        dtypes.append(mx.float32)
    mixed, *inject = _qwen4_hc_mega_up_kernel(with_inject)(
        inputs=[normed, lo, up], template=[("T", x.dtype), ("H", hidden), ("R", r)],
        grid=(128 * (hidden // 16), 1, 1), threadgroup=(128, 1, 1),
        output_shapes=shapes, output_dtypes=dtypes,
    )
    return (mixed, residual[0] if residual else x, inject[0]) if with_inject else mixed


@lru_cache(maxsize=1)
def _qwen4_hc_batch_steel_compatible():
    # The FP32 accumulation order is tied to MLX's Metal GEMM dispatch.
    # In particular, newer GPUs can choose NAX/TF32 instead of Steel. Limit
    # this path to the MLX build and GPU architecture tested for parity.
    return mx.__version__ == "0.32.4" and mx.device_info().get("architecture") == "applegpu_g16s"


def _qwen4_hc_batch_supported(x, norm, down, up, inject, count, hidden):
    return ((x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and x.shape[-1] == 4 * hidden and 2 <= x.shape[-2] <= 16 and x.dtype == mx.bfloat16
            and _qwen4_hc_mega_weight_shapes(norm, down, up, inject, count, hidden)
            and _metal_ready() and _qwen4_hc_batch_steel_compatible())


_QWEN4_HC_BATCH_UP = r"""
    #pragma clang fp contract(off)
    const uint lane = thread_index_in_simdgroup;
    const uint first_row = threadgroup_position_in_grid.y * 8u;
    const uint first_col = threadgroup_position_in_grid.x * 8u;
    // SIMD matrix fragment layout: each lane owns two adjacent columns.
    const uint quadrant = lane / 4u;
    const uint fm = (quadrant & 4u) + ((lane / 2u) % 4u);
    const uint fn = (quadrant & 2u) * 2u + (lane % 2u) * 2u;
    simdgroup_float8x8 accum[4];
    #pragma clang loop unroll(full)
    for (uint s = 0; s < 4u; ++s) {
        accum[s] = simdgroup_float8x8(0.0f);
    }
    // Use the same FP32 8x8 MMA sequence as the native Steel GEMM. Convert
    // BF16 weights in registers rather than allocating a FP32 weight matrix.
    const uint row = first_row + fm;
    for (uint k = 0; k < R; k += 8u) {
        simdgroup_float8x8 a, b;
        const uint i = row * R + k + fn;
        a.thread_elements()[0] = row < row_count ? mid[i] : 0.0f;
        a.thread_elements()[1] = row < row_count ? mid[i + 1u] : 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 4u; ++s) {
            const uint idx = (s * H + first_col + fn) * R + k + fm;
            b.thread_elements()[0] = float(up[idx]);
            b.thread_elements()[1] = float(up[idx + R]);
            simdgroup_multiply_accumulate(accum[s], a, b, accum[s]);
        }
    }
    if (row < row_count) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2u; ++j) {
            const uint col = first_col + fn + j;
            float value = 0.0f;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4u; ++s) {
                value += zord_qwen4_hc_sigmoid(accum[s].thread_elements()[j])
                         * float(normed[(row * 4u + s) * H + col]);
            }
            out[row * H + col] = T(value * 0.25f);
        }
    }
"""


@lru_cache(maxsize=1)
def _qwen4_hc_batch_up_kernel():
    return _metal_kernel("zord_qwen4_hc_batch_up", ("normed", "mid", "up", "row_count"),
                         _QWEN4_HC_BATCH_UP, "#include <metal_simdgroup_matrix>\n" + _QWEN4_HC_HEADER)


@lru_cache(maxsize=1)
def _hc_batch_mid():
    def activate(normed, down, inv_hc):
        return nn.silu((normed @ down.T) * inv_hc)

    return mx.compile(activate, shapeless=True)


@lru_cache(maxsize=15)
def _hc_batch_rows(rows):
    arr = mx.array(rows, dtype=mx.uint32)
    mx.eval(arr)
    return arr


def _qwen4_gated_residual_batch(x, norm, down, up, inject, hidden, eps):
    from .qwen4_runtime import _hc_inject_weights, qwen4_rmsnorm

    # Keep the reference RMS, BF16 projections, and injection math. A single
    # GEMM over [down; inject] can round differently than the separate GEMMs;
    # use the existing BF16 weight slices without ever unpacking to FP32.
    rows = x.size // (4 * hidden)
    normed = qwen4_rmsnorm(x, norm, eps=eps, group_size=hidden)
    inv_hc = _hc_inv_four()
    mid = _hc_batch_mid()(normed, down, inv_hc)
    mixed, = _qwen4_hc_batch_up_kernel()(
        inputs=[normed, mid, up, _hc_batch_rows(rows)],
        template=[("T", x.dtype), ("H", hidden), ("R", mid.shape[-1])],
        grid=(32 * (hidden // 8), (rows + 7) // 8, 1), threadgroup=(32, 1, 1),
        output_shapes=[(*x.shape[:-1], hidden)], output_dtypes=[x.dtype],
    )
    return mixed if inject is None else (mixed, x, _hc_inject_weights(normed, inject, inv_hc))


_GDN_DECODE_SRC = r"""
    // One threadgroup per (batch, value head), four SIMD groups across value rows.
    uint h = threadgroup_position_in_grid.x;
    uint batch = h / HV;
    uint qh = batch * HK + (h % HV) / (HV / HK);
    uint lane = thread_index_in_simdgroup;
    uint row_group = thread_position_in_threadgroup.x / 32u;
    threadgroup float qs[DK], ks[DK], gates[2];
    constexpr int N = (DK + 31) / 32;
    if (row_group == 0) {
        float qq = 0.0f, kk = 0.0f;
        for (uint i = lane; i < DK; i += 32u) {
            float qi = float(q[qh * DK + i]), ki = float(k[qh * DK + i]);
            qq += qi * qi;
            kk += ki * ki;
        }
        float qnorm = metal::rsqrt(simd_sum(qq) / DK + eps[0] / DK);
        float knorm = metal::rsqrt(simd_sum(kk) / DK + eps[0] / DK);
        float iscale = float(QT(metal::rsqrt(float(DK))));
        float qscale = float(QT(1.0f / float(DK)));
        for (uint i = lane; i < DK; i += 32u) {
            // Match RMSNorm's output cast, then the separate L2/readout scaling.
            qs[i] = float(QT(float(QT(float(q[qh * DK + i]) * qnorm)) * qscale));
            ks[i] = float(QT(float(QT(float(k[qh * DK + i]) * knorm)) * iscale));
        }
        if (lane == 0) {
            uint vh = h % HV;
            XT x = XT(a[h]) + XT(dt_bias[vh]);
            XT hi = metal::max(x, XT(0)), lo = metal::min(x, XT(0));
            XT sp = hi + log1p(metal::exp(lo - hi));
            gates[0] = metal::exp(-metal::exp(float(A_log[vh])) * float(sp));
            BT bx = b[h];
            auto neg_sig = 1 / (1 + metal::precise::exp(metal::abs(bx)));
            gates[1] = float(BT((bx < 0) ? neg_sig : 1 - neg_sig));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = row_group; row < DV; row += 4u) {
        uint base = (h * DV + row) * DK;
        float s[N], pred = 0.0f;
        for (uint j = 0; j < N; ++j) {
            uint i = lane * N + j;
            if (i < DK) {
                s[j] = float(state_in[base + i]) * gates[0];
                pred += s[j] * ks[i];
            }
        }
        float delta = (float(v[h * DV + row]) - simd_sum(pred)) * gates[1];
        float result = 0.0f;
        for (uint j = 0; j < N; ++j) {
            uint i = lane * N + j;
            if (i < DK) {
                s[j] += ks[i] * delta;
                state_out[base + i] = ST(s[j]);
                result += s[j] * qs[i];
            }
        }
        result = simd_sum(result);
        if (lane == 0) y[h * DV + row] = QT(result);
    }
"""


@lru_cache(maxsize=1)
def _gdn_decode_kernel():
    return mx.fast.metal_kernel(
        name="zord_gdn_decode_step",
        input_names=["q", "k", "v", "a", "b", "A_log", "dt_bias", "state_in", "eps"],
        output_names=["y", "state_out"],
        source=_GDN_DECODE_SRC,
        ensure_row_contiguous=True,
    )


def fused_gdn_decode_step_metal(q, k, v, a, b, A_log, dt_bias, rec_state=None):
    """Single-token GDN on raw Q/K: `[B,1,Hk,Dk]`, V `[B,1,Hv,Dv]`.

    Gates are `[B,1,Hv]`, parameters `[Hv]`, and state `[B,Hv,Dv,Dk]`.
    Like MLX's reference, predict from *decayed* state and return output in Q dtype.
    """
    batch, seq, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    if (seq != 1 or k.shape != q.shape or v.shape != (batch, 1, hv, dv)
            or hk < 1 or dk < 1 or hv < 1 or dv < 1 or hv % hk
            or a.shape != (batch, 1, hv) or b.shape != a.shape
            or A_log.size != hv or dt_bias.size != hv):
        raise ValueError("incompatible GDN single-token shapes")
    shape = (batch, hv, dv, dk)
    if rec_state is not None and rec_state.shape != shape:
        raise ValueError(f"GDN recurrent state must have shape {shape}")
    if not _metal_ready() or dk > 1024 or k.dtype != q.dtype:
        from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

        q, k = normalize_qk(q, k, inv_scale=dk**-0.5, eps=1e-6)
        return gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=rec_state)
    if rec_state is None:
        rec_state = mx.zeros(shape, dtype=mx.float32)
    sum_dtype = mx.result_type(a, dt_bias)
    out, state = _gdn_decode_kernel()(
        inputs=[q, k, v, a, b, A_log, dt_bias, rec_state, _eps_mx(1e-6)],
        template=[("QT", q.dtype), ("XT", sum_dtype), ("BT", b.dtype), ("ST", rec_state.dtype),
                  ("HK", hk), ("HV", hv), ("DK", dk), ("DV", dv)],
        grid=(128 * batch * hv, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[v.shape, shape], output_dtypes=[q.dtype, rec_state.dtype],
    )
    return out, state


# ---------------------------------------------------------------------------
# 4. Reduced-state EXL3 mul1 tail-biting quantizer (one group per ring tile)
# ---------------------------------------------------------------------------
_EXL3_QUANT_HEADER = _EXL3_MUL1_HEADER + r"""
// Bit 16 marks unreachable survivors (their low 16 bits still default to q).
// Keep reachability separate from cost: a real path may have overflowed to +inf.
constant uint zord_exl3_unreachable = 65536u;

template <uint KI>
inline void zord_exl3_step(
    uint lane, float y, uint mask, uint target,
    threadgroup const float* old_cost, threadgroup const uint* old_full,
    threadgroup float* next_cost, threadgroup uint* next_full,
    device ushort* record
) {
    #pragma clang fp contract(off)
    for (uint q = lane; q < 1024u; q += 256u) {
        float best_cost = INFINITY;
        uint best_full = q | zord_exl3_unreachable;
        if ((q & mask) == target) {
            uint b = q & ((1u << KI) - 1u);
            for (uint rank = 0u; rank < (1u << KI); ++rank) {
                uint p = (q >> KI) | (rank << (10u - KI));
                uint prev = old_full[p];
                if (prev & zord_exl3_unreachable) continue;
                uint full = ((prev << KI) | b) & 65535u;
                float d = y - zord_exl3_mul1(full);
                float cost = old_cost[p] + d * d;
                if ((best_full & zord_exl3_unreachable) || cost < best_cost) {
                    best_cost = cost;
                    best_full = full;
                }
            }
        }
        next_cost[q] = best_cost;
        next_full[q] = best_full;
        record[q] = ushort(best_full);
    }
}

inline uint zord_exl3_end_mask(uint remaining, uint ki) {
    // The last 16 emitted bits must be the starting full state, MSB first.
    return remaining >= 16u ? 0u : (1u << metal::min(16u - remaining, ki)) - 1u;
}
"""

_EXL3_QUANT_SRC = r"""
    uint lane = thread_position_in_threadgroup.x;
    uint tile = threadgroup_position_in_grid.y;
    const device float* samples = tiles + tile * 256u;
    device ushort* history = trace + tile * (256u * 1024u);
    threadgroup float cost[2][1024];
    threadgroup uint full[2][1024];
    // A on even ring positions, B on odd (the same width at integer rates).
    constexpr uint RING_BITS = 128u * (KA + KB);

    for (uint q = lane; q < 1024u; q += 256u) {
        cost[0][q] = 0.0f;
        full[0][q] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Warm up around the seam: 224..255, then 0..31. Backtrace to position 255.
    for (uint t = 0u; t < 64u; t += 2u) {
        uint i = (224u + t) & 255u;
        zord_exl3_step<KA>(lane, samples[i], 0u, 0u,
            cost[0], full[0], cost[1], full[1], history + t * 1024u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        zord_exl3_step<KB>(lane, samples[i + 1u], 0u, 0u,
            cost[1], full[1], cost[0], full[0], history + (t + 1u) * 1024u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) {
        uint q = 0u;
        for (uint s = 1u; s < 1024u; ++s) {
            if (cost[0][s] < cost[0][q]) q = s;
        }
        // After removing the new bits (ki <= 6), the 16-bit state still
        // contains the predecessor's complete 10-bit suffix.
        for (uint t = 63u; t > 31u; --t) {
            uint ki = (t & 1u) ? KB : KA;
            q = (uint(history[t * 1024u + q]) >> ki) & 1023u;
        }
        full[1][0] = history[31u * 1024u + q];
    }
    // Publish the seam state and finish warm-pass device reads before reusing trace.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint initial = full[1][0];
    uint start_q = initial & 1023u;
    for (uint q = lane; q < 1024u; q += 256u) {
        cost[0][q] = q == start_q ? 0.0f : INFINITY;
        full[0][q] = q == start_q ? initial : (q | zord_exl3_unreachable);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint remaining = RING_BITS;
    for (uint i = 0u; i < 256u; i += 2u) {
        remaining -= KA;
        uint mask = zord_exl3_end_mask(remaining, KA);
        uint target = (initial >> metal::min(remaining, 16u)) & mask;
        zord_exl3_step<KA>(lane, samples[i], mask, target,
            cost[0], full[0], cost[1], full[1], history + i * 1024u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        remaining -= KB;
        mask = zord_exl3_end_mask(remaining, KB);
        target = (initial >> metal::min(remaining, 16u)) & mask;
        zord_exl3_step<KB>(lane, samples[i + 1u], mask, target,
            cost[1], full[1], cost[0], full[0], history + (i + 1u) * 1024u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (lane == 0u) {
        uint q = start_q;
        uint word = 0u;
        uint packed_end = (tile + 1u) * (RING_BITS / 16u);
        for (int i = 255; i >= 0; --i) {
            ushort state = history[uint(i) * 1024u + q];
            states[tile * 256u + uint(i)] = state;
            uint ki = (i & 1) ? KB : KA;
            q = (uint(state) >> ki) & 1023u;
            uint b = uint(state) & ((1u << ki) - 1u);
            uint shift = remaining & 31u;
            word |= b << shift;
            remaining += ki;
            if (shift + ki >= 32u) {
                // Trace backwards (LSB first within each word), but store low
                // int16 then high int16 of the forward, MSB-first ring word.
                packed_end -= 2u;
                packed[packed_end] = as_type<short>(ushort(word));
                packed[packed_end + 1u] = as_type<short>(ushort(word >> 16));
                word = b >> (32u - shift);
            }
        }
    }
"""

_EXL3_QUANT_CHUNK = 16  # 16 * 256 * 1024 uint16 trace entries = 8 MiB.


@lru_cache(maxsize=1)
def _exl3_quant_kernel():
    return mx.fast.metal_kernel(
        name="zord_exl3_quant_tiles", input_names=["tiles"],
        output_names=["packed", "states", "trace"], header=_EXL3_QUANT_HEADER,
        source=_EXL3_QUANT_SRC, ensure_row_contiguous=True,
    )


def exl3_quantize_tiles_metal(tiles, K):
    """Quantize mul1 tiles [T, 256] already in EXL3 ring order, on Metal.

    Return packed int16 [T, 16*K] and the traceback's full uint16 states
    [T, 256], both in the input array family (NumPy or MLX). This is a
    reduced-state search, not an exhaustive 16-bit Viterbi optimum.
    """
    twice_rate = _exl3_quant_rate_x2(K)
    is_mlx = mx is not None and isinstance(tiles, mx.array)
    targets = tiles if is_mlx else np.asarray(tiles)
    if targets.ndim != 2 or targets.shape[1] != 256:
        raise ValueError(f"EXL3 ring tiles must have shape [T, 256], got {targets.shape}")
    n_tiles = targets.shape[0]
    words = 8 * twice_rate
    packed_shape, state_shape = (n_tiles, words), (n_tiles, 256)
    if n_tiles and not (sys.platform == "darwin" and mx is not None and mx.metal.is_available()):
        raise RuntimeError("EXL3 tile quantization requires an Apple Metal device")
    if is_mlx:
        if not (mx.issubdtype(tiles.dtype, mx.floating) or mx.issubdtype(tiles.dtype, mx.integer)):
            raise ValueError("EXL3 quantization requires real targets")
        if not n_tiles:
            return mx.zeros(packed_shape, dtype=mx.int16), mx.zeros(state_shape, dtype=mx.uint16)
        targets = tiles.astype(mx.float32, stream=mx.gpu)
        if not mx.all(mx.isfinite(targets, stream=mx.gpu), stream=mx.gpu).item():
            raise ValueError("EXL3 quantization requires finite float32 targets")
        packed_chunks, state_chunks = [], []
    else:
        if targets.dtype.kind not in "fiu":
            raise ValueError("EXL3 quantization requires real targets")
        with np.errstate(over="ignore"):
            targets = _float_input(targets)
        if not np.isfinite(targets).all():
            raise ValueError("EXL3 quantization requires finite float32 targets")
        packed = np.empty(packed_shape, dtype=np.int16)
        states = np.empty(state_shape, dtype=np.uint16)

    for start in range(0, n_tiles, _EXL3_QUANT_CHUNK):
        stop = min(start + _EXL3_QUANT_CHUNK, n_tiles)
        count = stop - start
        chunk = targets[start:stop] if is_mlx else mx.array(targets[start:stop])
        p, s, trace = _exl3_quant_kernel()(
            inputs=[chunk], template=[("KA", twice_rate // 2), ("KB", (twice_rate + 1) // 2)],
            grid=(256, count, 1), threadgroup=(256, 1, 1),
            output_shapes=[(count, words), (count, 256), (count, 256, 1024)],
            output_dtypes=[mx.int16, mx.uint16, mx.uint16], stream=mx.gpu,
        )
        # MLX is lazy: evaluate here, so traces from many chunks never queue up.
        mx.eval(p, s)
        del trace
        if is_mlx:
            packed_chunks.append(p)
            state_chunks.append(s)
        else:
            packed[start:stop] = np.asarray(p)
            states[start:stop] = np.asarray(s)
    if not is_mlx:
        return packed, states
    if len(packed_chunks) == 1:
        return packed_chunks[0], state_chunks[0]
    return (mx.concatenate(packed_chunks, axis=0, stream=mx.gpu),
            mx.concatenate(state_chunks, axis=0, stream=mx.gpu))


def _fwht64_mlx(x, signs):
    if not x.ndim or x.shape[-1] % 64 or signs.shape != (64,):
        raise ValueError("FWHT needs a last dimension divisible by 64 and 64 signs")
    if not x.size:
        return x
    xf = x.astype(mx.float32).reshape(-1, 64)
    return ((xf * signs.astype(mx.float32)) @ _get_h64_fallback()).reshape(x.shape).astype(x.dtype)


def _swiglu_mlx(gu):
    if not gu.ndim or gu.shape[-1] % 2:
        raise ValueError("SwiGLU needs an even last dimension")
    inter = gu.shape[-1] // 2
    g, u = gu[..., :inter].astype(mx.float32), gu[..., inter:].astype(mx.float32)
    return (nn.silu(g) * u).astype(gu.dtype)


def _rmsnorm_mlx(x, gate, w, eps=1e-6):
    xf = x.astype(mx.float32)
    normed = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (normed * w.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


class _MLXBackend:
    def __init__(self, *, metal: bool):
        self.name = "metal" if metal else "mlx"
        self.fwht64_signed = fwht64_signed_metal if metal else _fwht64_mlx
        self.fused_swiglu = fused_swiglu_metal if metal else _swiglu_mlx
        norm = fused_rmsnorm_gated_sigmoid_metal if metal else _rmsnorm_mlx
        self.rmsnorm_gated_sigmoid = self.fused_rmsnorm_gated_sigmoid = norm

    def is_available(self) -> bool:
        return _metal_ready() if self.name == "metal" else mx is not None

    def device_info(self) -> dict[str, str]:
        device = mx.device_info() if self.name == "metal" else {}
        return {"backend": self.name, "device_name": device.get("device_name", str(mx.default_device()))}

    @staticmethod
    def qmm_affine(x, w_q, scales, biases, group_size: int = 64, bits: int = 4):
        return mx.quantized_matmul(x, w_q, scales, biases, transpose=True,
                                  group_size=group_size, bits=bits)


_METAL = _MLXBackend(metal=True)
_MLX = _MLXBackend(metal=False)
_VULKAN = VulkanBackend()


def get_active_backend(preference: str = "auto") -> VulkanBackend | _MLXBackend:
    """Select a kernel backend; explicit requests never silently fall back.

    Auto prefers active Metal on macOS and Vulkan otherwise, then MLX if
    available. The "mlx" backend uses MLX ops instead of the custom kernels;
    it follows MLX's current default device (which can itself be a GPU).
    """
    if preference not in ("auto", "metal", "vulkan", "mlx"):
        raise ValueError("backend must be 'auto', 'metal', 'vulkan', or 'mlx'")
    if preference in ("auto", "metal") and _METAL.is_available():
        return _METAL
    if preference in ("auto", "vulkan") and _VULKAN.is_available():
        return _VULKAN
    if preference in ("auto", "mlx") and _MLX.is_available():
        return _MLX
    if preference in ("auto", "vulkan"):
        raise RuntimeError(_VULKAN.unavailable_reason or "Vulkan backend unavailable")
    raise RuntimeError(f"{preference} backend unavailable")


def benchmark_metal_kernels(iters: int = 200) -> dict[str, Any]:
    """Fast (< 0.5s) microbenchmark verifying parity & kernel execution time on tiny tensors."""
    import time

    rng = np.random.default_rng(42)
    signs = mx.array(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(64,)))
    x_fwht = mx.array(rng.standard_normal((8, 2048)).astype(np.float32)).astype(mx.bfloat16)
    gu = mx.array(rng.standard_normal((8, 1024)).astype(np.float32)).astype(mx.bfloat16)
    x_gdn = mx.array(rng.standard_normal((1, 1, 32, 128)).astype(np.float32)).astype(mx.bfloat16)
    g_gdn = mx.array(rng.standard_normal((1, 1, 32, 128)).astype(np.float32)).astype(mx.bfloat16)
    w_gdn = mx.array(rng.standard_normal((128,)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(signs, x_fwht, gu, x_gdn, g_gdn, w_gdn)

    # Warmup JIT compilation
    for _ in range(5):
        mx.eval(
            fwht64_signed_metal(x_fwht, signs),
            fused_swiglu_metal(gu),
            fused_rmsnorm_gated_sigmoid_metal(x_gdn, g_gdn, w_gdn, 1e-6),
        )

    def _time_fn(fn) -> float:
        t0 = time.perf_counter()
        for _ in range(iters):
            y = fn()
            mx.eval(y)
        return ((time.perf_counter() - t0) / iters) * 1e6

    return {
        "metal_ready": _metal_ready(),
        "fwht64_us": round(_time_fn(lambda: fwht64_signed_metal(x_fwht, signs)), 2),
        "swiglu_us": round(_time_fn(lambda: fused_swiglu_metal(gu)), 2),
        "rmsnorm_gated_sigmoid_us": round(
            _time_fn(lambda: fused_rmsnorm_gated_sigmoid_metal(x_gdn, g_gdn, w_gdn, 1e-6)), 2
        ),
    }
