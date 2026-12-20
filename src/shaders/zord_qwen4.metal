#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Native Qwen4 B=1 stage ABI r1. This file is the binding contract.
// A name below is prefixed by qwen4_. Bind arguments at successive indices
// starting at zero. The final parameter block is `setBytes` or a constant
// buffer; each field is one tightly packed 32-bit uint except explicit f32.
// Grid dimensions in this comment are *threadgroups* (dispatchThreadgroups),
// not threads. Use complete groups with the stated 1D threadgroup width.
// Tensors are contiguous BF16 payloads (ushort bits), unless marked otherwise.
// All weights are raw row-major Safetensors tensors unless specified otherwise.
// Mutable state buffers are in-place; other buffers are disjoint unless noted.
// Host validates dimensions, integer products, offsets, and buffer extents.
// Compile in Metal safe math mode (-fmetal-math-mode=safe) for NaN/Inf behavior.
//
// Core primitives / embedding
//   embed_bf16(embedding[V,H], token[1]:u32, h[S,H], Embed)
//     Embed = {hidden, streams, vocab}. TG=128, grid=(ceil(S*H/128)).
//   float_to_bf16(x[N]:f32, out[N], Count)
//     Count = {count}. TG=128, grid=(ceil(N/128)).
//   gemv_bf16(x[K], w[N,K], out[N], Matvec) and
//   gemv_bf16_f32(x[K], w[N,K], out[N]:f32, Matvec)
//     Matvec = {in_size, out_size}. TG=128, grid=(ceil(N/4)).
//   gemv_bf16_k8192: same bindings as gemv_bf16, K=8192 only. TG=32, grid=(N).
//   rmsnorm(x[R,D], w[D] or w[R,D], out[R,D], Norm)
//     Norm = {width, weight_stride, epsilon:f32}; stride=0 for shared weights,
//     D for per-row. Computes RMS(x)*(1+w). TG=32, grid=(R). Can alias x/out.
//
// HC (also final HC norm/collapse, no separate post-mixer norm in this export)
//   rmsnorm(h[S,H], hc_norm, normed[S,H], {H,H,eps}), then
//   gemv_bf16(normed[S*H], w_down[L,S*H], lo[L], {S*H,L}), then
//   hc_mix(normed[S,H], lo[L], w_up[S*H,L], mixed[H], HC)
//     HC = {hidden, streams, rank}. TG=128, grid=(ceil(H/4)). L<=1024, S=4 native.
//   hc_inject_weights(normed[S*H], w_inject[S,S*H], inject[S]:f32, Residual)
//     Residual = {hidden, streams}. TG=128, grid=(ceil(S/4)). May skip for final.
//   hc_residual(h[S,H], delta[H], inject[S]:f32, Residual)
//     h updated in place. TG=128, grid=(ceil(S*H/128)).
//   Three-pass HC (S=4, H%16=0, 0<L<=512, L%4=0):
//     hc_tiled_norm(h[4,H], w_norm, normed[4,H], Norm) or
//     hc_residual_norm(h[4,H], w_norm, delta[H], prev_inject[4]:f32,
//                      normed[4,H], h_out[4,H], Norm).
//       Norm={H,weight_stride,eps}; weight_stride is 0 or H as for rmsnorm.
//       TG=32, grid=(ceil(H/256),4). h, normed and h_out must be disjoint:
//       every tile reads the whole source stream. Residual is rounded to BF16
//       before its statistics and stored as h_out for the later MoE merge.
//     gemv_bf16(normed[4*H], packed_down[L+4,4*H], lo[L+4], {4*H,L+4})
//       packed_down is [w_down; w_inject], down rows first. For final HC use
//       ordinary down[L,4*H], lo[L], Matvec={4*H,L}.
//     hc_up_collapse_inject(normed[4,H], lo[L+4], w_up[4*H,L], mixed[H],
//                           inject[4]:f32, HC) or, for final HC,
//     hc_up_collapse(normed[4,H], lo[L], w_up[4*H,L], mixed[H], HC).
//       HC={H,4,L}. TG=128, grid=(H/16).
//   Native B=1 fast paths keep those bindings and the same BF16 scratch:
//     hc_{tiled,residual}_norm_parallel: H=2048. TG=256, grid=(8,4).
//     gemv_bf16_k8192: K=4*H. TG=32, grid=(L+4), or (L) for final HC.
//     hc_up_collapse[_inject]_streams: TG=128, grid=(H/4).
//
// GDN (raw qkv/z are EXL3 outputs, a/b from BF16 GEMV)
//   gdn_conv(qkv[W], w_conv[W,1,T], tail[T-1,W], activated[W], Conv)
//     Conv = {width, taps}, taps>=1. W=2*HK*DK + HV*DV; tail oldest first,
//     zero on reset. Use a valid dummy tail binding for taps=1.
//     TG=128, grid=(ceil(W/128)).
//   gdn_step(activated[W], a[HV], b[HV], A_log[HV], dt_bias[HV],
//            state[HV,DV,DK]:f32, y[HV,DV], GDN)
//     GDN = {key_heads, value_heads, key_width, value_width}; DK<=1024, HV%HK=0.
//     State updated in place, zero on reset. TG=128, grid=(HV).
//   gdn_gate(y[HV,DV], z[HV,DV], w_norm[DV], out[HV,DV], Norm)
//     Norm = {DV,0,eps}. Direct w (no +1). TG=32, grid=(HV). Can alias y/out.
//   gdn_step_gate(activated, a, b, A_log, dt_bias, state, z, w_norm, out,
//                 {key_heads,value_heads,key_width,value_width,epsilon:f32})
//     Native DK=DV=128 only. TG=128, grid=(HV). Keeps the intermediate
//     rounded recurrent output in threadgroup SRAM before gated RMSNorm.
//
// QSA (raw projection buffers, text RoPE, full causal GQA like qwen4_runtime.py)
//   qsa_prepare(qg[HQ,2*D], k[HK,D], v[HK,D], q_norm[D], k_norm[D],
//               inv_freq[rotary/2]:f32, q[HQ,D], Kcache[C,HK,D], Vcache[C,HK,D], QSA)
//   qsa_split(q[HQ,D], Kcache[C,HK,D], Vcache[C,HK,D], partial[HQ,S,D+2]:f32, QSASplit)
//   qsa_split_combine(qg[HQ,2*D], partial[HQ,S,D+2]:f32, out[HQ,D], QSASplit)
//     QSA = {heads, kv_heads, width, rotary, position, rope_position:f32, epsilon:f32, kv_bits};
//     QSASplit = {QSA, splits}. L=position+1<=C, HQ%HK=0, D=256. Cache time-major.
//     Prepare TG=32, grid=(HQ+HK); split TG=128, grid=(HQ,S);
//     combine TG=128, grid=(HQ). Output is already gated, for EXL3 o_proj.
//     inv_freq[i] = 1 / pow(theta, 2*i/rotary); bind a dummy if rotary=0.
//     For text rope_position=position. Slots beyond position are never read.
//
// PLE (host HPLE token lookup before encoding, no layer round trip)
//   float_to_bf16(input[N]:f32, emb[N], {N}) if input is f32, then
//   gemv_bf16(emb[N], w_key[S*H,N], k[S,H], {N,S*H}); rmsnorm(k,norm_key,k,{H,H,eps});
//   rmsnorm(h,norm_query,q,{H,H,eps}); gemv_bf16(emb,w_val[H,N],v[H],{N,H});
//   ple_gate(k[S,H], q[S,H], v[H], gv[S,H], Residual)
//     k/q already normalized. TG=32, grid=(S).
//   rmsnorm(gv,norm_conv,gv_norm,{H,H,eps}), then
//   ple_conv(h[W], gv[W], gv_norm[W], w_conv[W,1,T], tail[(T-1)*D,W], PLE)
//     PLE={width, taps, dilation, position}; taps,dilation>=1; W=S*H. Tail is
//     a zeroed ring (valid dummy if taps=1). Position starts at 0 and increases
//     sequentially; no reset at EOS.
//     h/tail updated in place. TG=128, grid=(ceil(W/128)).
//
// MoE router, shared support
//   gemv_bf16_f32(x[H], w[E,H], logits[E], {H,E}), then
//   router_topk(logits[E]:f32, ids[K]:u32, weights[K]:f32, Router)
//     Router={experts, top_k, renormalize}; 1<=E<=512, 1<=K<=min(16,E).
//     TG=32*ceil(E/128), grid=(1). Prob-descending, lower IDs win ties.
//   swiglu(gate[N], up[N], out[N], SwiGLU)
//     SwiGLU={count, round_silu}; TG=128, grid=(ceil(N/128)).
//   shared_gate(down[H], gate_logit[1], out[H]:f32, Count)
//     TG=128, grid=(ceil(H/128)). Not needed if EXL3 shared decode already gates.
//
// Output head (after final HC). BF16 uses raw dense [V,H]. Q6/Q8 use MLX
// affine uint32 little-endian bit packs [V,H*bits/32] (NOT GGML), scales and
// additive biases [V,H/G] BF16, H divisible by G and H*bits divisible by 32.
//   head_bf16(x[H], w[V,H], logits[V]:f32, Head)
//   head_q6 / head_q8(x[H], packed: u32, scales, biases, logits[V]:f32, Head)
//     Head={in_size, out_size, group_size, round_output}; group_size unused
//     for BF16; round_output=1 rounds logits to BF16 before widening to f32.
//     TG=128, grid=(ceil(V/4)).
//   head_argmax_bf16 / head_argmax_q6 / head_argmax_q8(same args as their
//   head_* counterpart except pairs[ceil(V/128),2]:u32 instead of logits)
//     TG=128, grid=(ceil(V/128)). Pairs are [FP32 bits, token ID].
//   argmax_final(pairs[N,2]:u32, token[1]:u32, Count)
//     TG=128, grid=(1). Stable lower token ID for ties; NaN wins per reference.
//   head_*_vec / head_argmax_*_vec (BF16, Q6, Q8): same ABI as their baseline
//     counterpart; additionally H%128=0 and G%4=0 for Q6/Q8. Optional vector
//     heads use a different FP32 sum order (four consecutive columns per lane),
//     so values near a rounding boundary can differ.

struct Count { uint count; };
struct Embed { uint hidden, streams, vocab; };
struct Matvec { uint in_size, out_size; };
struct Norm { uint width, weight_stride; float epsilon; };
struct HC { uint hidden, streams, rank; };
struct Residual { uint hidden, streams; };
struct Conv { uint width, taps; };
struct GDN { uint key_heads, value_heads, key_width, value_width; };
struct QSA {
    uint heads, kv_heads, width, rotary, position;
    float rope_position, epsilon;
    uint kv_bits;
};
struct PLE { uint width, taps, dilation, position; };
struct Router { uint experts, top_k, renormalize; };
struct SwiGLU { uint count, round_silu; };
struct Head { uint in_size, out_size, group_size, round_output; };
static_assert(sizeof(Count) == 4 && sizeof(Embed) == 12 && sizeof(Matvec) == 8 &&
              sizeof(Norm) == 12 && sizeof(HC) == 12 && sizeof(Residual) == 8 &&
              sizeof(Conv) == 8 && sizeof(GDN) == 16 && sizeof(QSA) == 32 &&
              sizeof(PLE) == 16 && sizeof(Router) == 12 && sizeof(SwiGLU) == 8 &&
              sizeof(Head) == 16, "Qwen4 stage parameter ABI r1");

#pragma clang fp contract(off)

// Keep the wire types independent of MSL's bfloat availability. The finite
// conversion is round-to-nearest/even; NaNs remain NaNs and are made quiet.
inline float bf16_load(ushort x) { return as_type<float>(uint(x) << 16u); }
inline ushort bf16_store(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x0040u);
    return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}
inline float bf16_round(float x) { return bf16_load(bf16_store(x)); }

inline float sigmoid_stable(float x) {
    const float y = 1.0f / (1.0f + precise::exp(abs(x)));
    return x < 0.0f ? y : 1.0f - y;
}

// Native MLX GEMV/router traversal: consecutive four columns per lane, with
// explicit shuffles. The guard preserves the same layout for short tail rows.
inline float reduce_dot(float partial) {
    for (ushort hop = 16; hop; hop >>= 1u) partial += simd_shuffle_down(partial, hop);
    return partial;
}
inline float bf16_dot(device const ushort* x, device const ushort* row, uint k, uint lane) {
    float a = 0.0f;
    for (uint j = 4u * lane; j < k; j += 128u) {
        if (j + 3u < k) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) a = fma(bf16_load(x[j + i]), bf16_load(row[j + i]), a);
        } else {
            for (uint i = j; i < k; ++i) a = fma(bf16_load(x[i]), bf16_load(row[i]), a);
        }
    }
    return reduce_dot(a);
}

inline float bf16_dot_hc(device const ushort* x, device const ushort* row, uint lane) {
    // Pack the existing four consecutive elements without changing the lane
    // assignment, accumulation dependency chain or horizontal reduction.
    device const packed_ushort4* xv = reinterpret_cast<device const packed_ushort4*>(x);
    device const packed_ushort4* wv = reinterpret_cast<device const packed_ushort4*>(row);
    float a = 0.0f;
    #pragma unroll 8
    for (uint j = lane; j < 8192u / 4u; j += 32u) {
        const packed_ushort4 v = xv[j], w = wv[j];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) a = fma(bf16_load(v[i]), bf16_load(w[i]), a);
    }
    return reduce_dot(a);
}

kernel void qwen4_embed_bf16(
    device const ushort* embedding [[buffer(0)]], device const uint* token [[buffer(1)]],
    device ushort* h [[buffer(2)]], constant Embed& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i < p.hidden * p.streams) {
        const uint t = token[0];
        h[i] = t < p.vocab ? embedding[size_t(t) * p.hidden + i % p.hidden] : ushort(0);
    }
}

kernel void qwen4_float_to_bf16(
    device const float* x [[buffer(0)]], device ushort* out [[buffer(1)]],
    constant Count& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count) out[i] = bf16_store(x[i]);
}

kernel void qwen4_gemv_bf16(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant Matvec& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = block * 4u + simd;
    if (r >= p.out_size) return;
    device const ushort* row = w + size_t(r) * p.in_size;
    const float dot = p.in_size == 8192u ? bf16_dot_hc(x, row, lane) : bf16_dot(x, row, p.in_size, lane);
    if (lane == 0) out[r] = bf16_store(dot);
}

kernel void qwen4_gemv_bf16_f32(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device float* out [[buffer(2)]], constant Matvec& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint r = block * 4u + simd;
    if (r >= p.out_size) return;
    const float dot = bf16_dot(x, w + size_t(r) * p.in_size, p.in_size, lane);
    if (lane == 0) out[r] = dot;
}

// A group per row spreads the narrow HC down matrix across the GPU without
// changing the per-lane FMA chain, its shuffle tree or the final BF16 round.
kernel void qwen4_gemv_bf16_k8192(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant Matvec& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const float dot = bf16_dot_hc(x, w + size_t(row) * p.in_size, lane);
    if (lane == 0) out[row] = bf16_store(dot);
}

inline float dot_k2048(device const packed_ushort4* x, device const packed_ushort4* w, uint lane) {
    float a = 0.0f;
    for (uint j = lane; j < 512u; j += 32u) {
        const packed_ushort4 v = x[j], b = w[j];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) a = fma(bf16_load(v[i]), bf16_load(b[i]), a);
    }
    return reduce_dot(a);
}

kernel void qwen4_gdn_ba_vec(
    device const packed_ushort4* x [[buffer(0)]], device const packed_ushort4* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const float a = dot_k2048(x, w + row * 512u, lane);
    if (lane == 0) y[row] = bf16_store(a);
}

kernel void qwen4_router_dot_vec(
    device const packed_ushort4* x [[buffer(0)]], device const packed_ushort4* w [[buffer(1)]],
    device float* y [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 2u + sg;
    const float a = dot_k2048(x, w + row * 512u, lane);
    if (lane == 0) y[row] = a;
}

template <typename P>
inline float rms_inverse(P x, uint width, uint lane, float eps) {
    float squares = 0.0f;
    for (uint j = lane; j < width; j += 32u) {
        const float v = bf16_load(x[j]);
        squares += v * v;
    }
    return precise::rsqrt(simd_sum(squares) / float(width) + eps);
}

kernel void qwen4_rmsnorm(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant Norm& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const size_t base = size_t(row) * p.width, nw = size_t(row) * p.weight_stride;
    const float inv = rms_inverse(x + base, p.width, lane, p.epsilon);
    for (uint j = lane; j < p.width; j += 32u) {
        out[base + j] = bf16_store((bf16_load(x[base + j]) * inv) * (1.0f + bf16_load(w[nw + j])));
    }
}

kernel void qwen4_hc_mix(
    device const ushort* normed [[buffer(0)]], device const ushort* lo [[buffer(1)]],
    device const ushort* w_up [[buffer(2)]], device ushort* mixed [[buffer(3)]],
    constant HC& p [[buffer(4)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float mid[1024];
    const float inv_streams = 1.0f / float(p.streams);
    for (uint k = tid; k < p.rank; k += 128u) {
        const float x = bf16_load(lo[k]) * inv_streams;
        mid[k] = x * sigmoid_stable(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = block * 4u + simd;
    if (col >= p.hidden) return;

    float collapsed = 0.0f;
    for (uint s = 0; s < p.streams; ++s) {
        const size_t i = size_t(s) * p.hidden + col;
        device const ushort* w = w_up + i * p.rank;
        float dot = 0.0f;
        for (uint j = 4u * lane; j < p.rank; j += 128u) {
            if (j + 3u < p.rank) {
                #pragma unroll
                for (uint k = 0; k < 4; ++k) dot = fma(mid[j + k], bf16_load(w[j + k]), dot);
            } else {
                for (uint k = j; k < p.rank; ++k) dot = fma(mid[k], bf16_load(w[k]), dot);
            }
        }
        dot = reduce_dot(dot);
        if (lane == 0) collapsed += sigmoid_stable(dot) * bf16_load(normed[i]);
    }
    if (lane == 0) mixed[col] = bf16_store(collapsed * inv_streams);
}

kernel void qwen4_hc_inject_weights(
    device const ushort* normed [[buffer(0)]], device const ushort* w_inject [[buffer(1)]],
    device float* inject [[buffer(2)]], constant Residual& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint stream = block * 4u + simd;
    if (stream >= p.streams) return;
    const uint width = p.streams * p.hidden;
    const float dot = bf16_dot(normed, w_inject + size_t(stream) * width, width, lane);
    if (lane == 0) inject[stream] = 2.0f * sigmoid_stable(bf16_round(dot) / float(p.streams));
}

kernel void qwen4_hc_residual(
    device ushort* h [[buffer(0)]], device const ushort* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]], constant Residual& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.hidden * p.streams) return;
    h[i] = bf16_store(bf16_load(h[i]) + bf16_load(delta[i % p.hidden]) * inject[i / p.hidden]);
}

// Tile the output, not the reduction: duplicating the per-stream RMS across
// tiles gives more independent groups without changing the reduction order.
// h_out must not alias h; Metal offers no inter-group barrier for these reads.
inline ushort hc_injected(ushort h, ushort delta, float gate) {
    return bf16_store(bf16_load(h) + bf16_load(delta) * gate);
}

template <bool WithResidual>
inline void hc_tiled_norm(device const ushort* h, device const ushort* w_norm,
                          device const ushort* delta, device const float* prev_inject,
                          device ushort* normed, device ushort* h_out, constant Norm& p,
                          uint2 group, uint lane) {
    const uint first = group.x * 256u, last = min(first + 256u, p.width);
    const size_t base = size_t(group.y) * p.width, nw = size_t(group.y) * p.weight_stride;
    float inv;
    float gate = 0.0f;
    if (WithResidual) {
        gate = prev_inject[group.y];
        float squares = 0.0f;
        for (uint j = lane; j < p.width; j += 32u) {
            const float v = bf16_load(hc_injected(h[base + j], delta[j], gate));
            squares += v * v;
        }
        inv = precise::rsqrt(simd_sum(squares) / float(p.width) + p.epsilon);
    } else {
        inv = rms_inverse(h + base, p.width, lane, p.epsilon);
    }
    for (uint j = first + lane; j < last; j += 32u) {
        const ushort raw = WithResidual ? hc_injected(h[base + j], delta[j], gate) : h[base + j];
        if (WithResidual) h_out[base + j] = raw;
        normed[base + j] = bf16_store((bf16_load(raw) * inv) * (1.0f + bf16_load(w_norm[nw + j])));
    }
}

kernel void qwen4_hc_tiled_norm(
    device const ushort* h [[buffer(0)]], device const ushort* w_norm [[buffer(1)]],
    device ushort* normed [[buffer(2)]], constant Norm& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    hc_tiled_norm<false>(h, w_norm, nullptr, nullptr, normed, nullptr, p, group, lane);
}

kernel void qwen4_hc_residual_norm(
    device const ushort* h [[buffer(0)]], device const ushort* w_norm [[buffer(1)]],
    device const ushort* delta [[buffer(2)]], device const float* prev_inject [[buffer(3)]],
    device ushort* normed [[buffer(4)]], device ushort* h_out [[buffer(5)]],
    constant Norm& p [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    hc_tiled_norm<true>(h, w_norm, delta, prev_inject, normed, h_out, p, group, lane);
}

// Parallelize BF16 residual rounding and squaring, but sum along the same
// 32 lane-strided chains as hc_tiled_norm. The only inter-SIMD results are
// the FP32 squares before reduction and the inverse RMS afterwards.
template <bool WithResidual>
inline void hc_norm_parallel(device const ushort* h, device const ushort* w_norm,
                             device const ushort* delta, device const float* prev_inject,
                             device ushort* normed, device ushort* h_out, constant Norm& p,
                             threadgroup float* squares, threadgroup float& inv_slot,
                             uint2 group, uint lane, uint simd, uint tid) {
    const uint first = group.x * 256u;
    const size_t base = size_t(group.y) * p.width, nw = size_t(group.y) * p.weight_stride;
    const float gate = WithResidual ? prev_inject[group.y] : 0.0f;
    ushort raw = 0;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const uint j = i * 256u + tid;
        const ushort r = WithResidual ? hc_injected(h[base + j], delta[j], gate) : h[base + j];
        const float v = bf16_load(r);
        squares[j] = v * v;
        if (i == group.x) raw = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float total = 0.0f;
        #pragma unroll 8
        for (uint j = lane; j < 2048u; j += 32u) total += squares[j];
        total = simd_sum(total);
        if (lane == 0) inv_slot = precise::rsqrt(total * (1.0f / 2048.0f) + p.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_slot;
    const uint j = first + tid;
    if (WithResidual) h_out[base + j] = raw;
    normed[base + j] = bf16_store((bf16_load(raw) * inv) * (1.0f + bf16_load(w_norm[nw + j])));
}

kernel void qwen4_hc_tiled_norm_parallel(
    device const ushort* h [[buffer(0)]], device const ushort* w_norm [[buffer(1)]],
    device ushort* normed [[buffer(2)]], constant Norm& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float squares[2048], inv;
    hc_norm_parallel<false>(h, w_norm, nullptr, nullptr, normed, nullptr, p, squares, inv, group, lane, simd, tid.x);
}

kernel void qwen4_hc_residual_norm_parallel(
    device const ushort* h [[buffer(0)]], device const ushort* w_norm [[buffer(1)]],
    device const ushort* delta [[buffer(2)]], device const float* prev_inject [[buffer(3)]],
    device ushort* normed [[buffer(4)]], device ushort* h_out [[buffer(5)]], constant Norm& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float squares[2048], inv;
    hc_norm_parallel<true>(h, w_norm, delta, prev_inject, normed, h_out, p, squares, inv, group, lane, simd, tid.x);
}

template <bool WithInject>
inline void hc_up_collapse(device const ushort* normed, device const ushort* lo,
                           device const ushort* w_up, device ushort* mixed, device float* inject,
                           constant HC& p, threadgroup float* mid, uint block, uint simd,
                           uint lane, uint tid) {
    const uint first = (block * 4u + simd) * 4u;
    for (uint k = tid; k < p.rank; k += 128u) {
        const float v = bf16_load(lo[k]) * 0.25f;
        mid[k] = v * sigmoid_stable(v);
    }
    if (WithInject && block == 0 && tid < 4u) {
        inject[tid] = 2.0f * sigmoid_stable(bf16_load(lo[p.rank + tid]) * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four consecutive output columns per SIMD, across all four streams.
    // Keep 4-consecutive-K lane traversal, FP32 SiLU, FMA order, shuffle
    // tree, and sequential stream collapse for deterministic rounding.
    device const packed_ushort4* up = reinterpret_cast<device const packed_ushort4*>(w_up);
    const uint stride = p.rank / 4u;
    float acc[4][4] = {};
    for (uint k = lane; k < stride; k += 32u) {
        const float4 v = float4(mid[k * 4u], mid[k * 4u + 1u], mid[k * 4u + 2u], mid[k * 4u + 3u]);
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            device const packed_ushort4* w = up + (size_t(s) * p.hidden + first) * stride + k;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const packed_ushort4 a = w[j * stride];
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) acc[s][j] = fma(bf16_load(a[i]), v[i], acc[s][j]);
            }
        }
    }
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) acc[s][j] = reduce_dot(acc[s][j]);
    }
    if (lane == 0) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            float value = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 4u; ++s) {
                value += sigmoid_stable(acc[s][j]) * bf16_load(normed[size_t(s) * p.hidden + first + j]);
            }
            mixed[first + j] = bf16_store(value * 0.25f);
        }
    }
}

kernel void qwen4_hc_up_collapse_inject(
    device const ushort* normed [[buffer(0)]], device const ushort* lo [[buffer(1)]],
    device const ushort* w_up [[buffer(2)]], device ushort* mixed [[buffer(3)]],
    device float* inject [[buffer(4)]], constant HC& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float mid[512];
    hc_up_collapse<true>(normed, lo, w_up, mixed, inject, p, mid, block, simd, lane, tid);
}

kernel void qwen4_hc_up_collapse(
    device const ushort* normed [[buffer(0)]], device const ushort* lo [[buffer(1)]],
    device const ushort* w_up [[buffer(2)]], device ushort* mixed [[buffer(3)]],
    constant HC& p [[buffer(4)]], uint block [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float mid[512];
    hc_up_collapse<false>(normed, lo, w_up, mixed, nullptr, p, mid, block, simd, lane, tid);
}

// One output column per SIMD. Move its four sigmoid evaluations into
// different lanes but add the stream contributions in the original order.
template <bool WithInject>
inline void hc_up_collapse_streams(device const ushort* normed, device const ushort* lo,
                                   device const ushort* w_up, device ushort* mixed, device float* inject,
                                   constant HC& p, threadgroup float* mid,
                                   uint block, uint simd, uint lane, uint tid) {
    const uint col = block * 4u + simd;
    for (uint k = tid; k < p.rank; k += 128u) {
        const float v = bf16_load(lo[k]) * 0.25f;
        mid[k] = v * sigmoid_stable(v);
    }
    if (WithInject && block == 0 && tid < 4u) {
        inject[tid] = 2.0f * sigmoid_stable(bf16_load(lo[p.rank + tid]) * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const packed_ushort4* up = reinterpret_cast<device const packed_ushort4*>(w_up);
    const uint stride = p.rank / 4u;
    float acc[4] = {};
    for (uint k = lane; k < stride; k += 32u) {
        const float4 v = float4(mid[k * 4u], mid[k * 4u + 1u], mid[k * 4u + 2u], mid[k * 4u + 3u]);
        device const packed_ushort4* w = up + size_t(col) * stride + k;
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            const packed_ushort4 a = w[size_t(s) * p.hidden * stride];
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) acc[s] = fma(bf16_load(a[i]), v[i], acc[s]);
        }
    }
    float dot = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {
        const float d = simd_shuffle(reduce_dot(acc[s]), 0);
        if (lane == s) dot = d;
    }
    float product = 0.0f;
    if (lane < 4u) product = sigmoid_stable(dot) * bf16_load(normed[size_t(lane) * p.hidden + col]);
    float value = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) value += simd_shuffle(product, ushort(s));
    if (lane == 0) mixed[col] = bf16_store(value * 0.25f);
}

kernel void qwen4_hc_up_collapse_inject_streams(
    device const ushort* normed [[buffer(0)]], device const ushort* lo [[buffer(1)]],
    device const ushort* w_up [[buffer(2)]], device ushort* mixed [[buffer(3)]],
    device float* inject [[buffer(4)]], constant HC& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float mid[512];
    hc_up_collapse_streams<true>(normed, lo, w_up, mixed, inject, p, mid, block, simd, lane, tid);
}

kernel void qwen4_hc_up_collapse_streams(
    device const ushort* normed [[buffer(0)]], device const ushort* lo [[buffer(1)]],
    device const ushort* w_up [[buffer(2)]], device ushort* mixed [[buffer(3)]],
    constant HC& p [[buffer(4)]], uint block [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float mid[512];
    hc_up_collapse_streams<false>(normed, lo, w_up, mixed, nullptr, p, mid, block, simd, lane, tid);
}

inline void gdn_conv(device const ushort* qkv, device const ushort* w_conv,
                     device const ushort* prior, device ushort* tail, device ushort* activated,
                     constant Conv& p, uint c) {
    if (c >= p.width) return;
    device const ushort* w = w_conv + size_t(c) * p.taps;
    float a = 0.0f;
    for (uint t = 0; t + 1u < p.taps; ++t) {
        const ushort v = prior[size_t(t) * p.width + c];
        a += bf16_load(v) * bf16_load(w[t]);
        if (t) tail[size_t(t - 1u) * p.width + c] = v;
    }
    const ushort v = qkv[c];
    a += bf16_load(v) * bf16_load(w[p.taps - 1u]);
    if (p.taps > 1u) tail[size_t(p.taps - 2u) * p.width + c] = v;
    activated[c] = bf16_store(a * (1.0f / (1.0f + precise::exp(-a))));
}

kernel void qwen4_gdn_conv(
    device const ushort* qkv [[buffer(0)]], device const ushort* w_conv [[buffer(1)]],
    device ushort* tail [[buffer(2)]], device ushort* activated [[buffer(3)]],
    constant Conv& p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    gdn_conv(qkv, w_conv, tail, tail, activated, p, c);
}

kernel void qwen4_gdn_conv_branch(
    device const ushort* qkv [[buffer(0)]], device const ushort* w_conv [[buffer(1)]],
    device const ushort* prior [[buffer(2)]], device ushort* tail [[buffer(3)]],
    device ushort* activated [[buffer(4)]], constant Conv& p [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    gdn_conv(qkv, w_conv, prior, tail, activated, p, c);
}

inline float gdn_softplus_bf16(float x) {
    const float e = bf16_round(precise::exp(-abs(x)));
    // MSL has no log1p; use the compensated form used by MLX for e in [0,1].
    const float one_plus = 1.0f + e;
    const float l = one_plus == 1.0f ? e : bf16_round(e * (log(one_plus) / (one_plus - 1.0f)));
    return bf16_round(max(x, 0.0f) + l);
}
// Some MLX kernels deliberately apply sigmoid's operators in the input
// dtype, not just cast its final result, so preserve each BF16 round here.
inline float sigmoid_bf16(float x) {
    const float e = bf16_round(precise::exp(abs(x)));
    const float n = bf16_round(1.0f / bf16_round(1.0f + e));
    return x < 0.0f ? n : bf16_round(1.0f - n);
}

template <typename Y>
inline void gdn_state(device const ushort* activated, device const ushort* a,
                      device const ushort* b, device const ushort* A_log,
                      device const ushort* dt_bias, device const float* prior, device float* state, Y y, GDN p,
                      uint h, uint simd, uint lane, uint simds, threadgroup float* qs,
                      threadgroup float* ks, threadgroup float* gates) {
    const uint dk = p.key_width, dv = p.value_width;
    const uint key_dim = p.key_heads * dk;
    if (simd == 0) {
        const uint qh = h / (p.value_heads / p.key_heads);
        device const ushort* q = activated + qh * dk;
        device const ushort* k = q + key_dim;
        float qq = 0.0f, kk = 0.0f;
        for (uint i = lane; i < dk; i += 32u) {
            const float qi = bf16_load(q[i]), ki = bf16_load(k[i]);
            qq = fma(qi, qi, qq);
            kk = fma(ki, ki, kk);
        }
        const float qnorm = rsqrt(simd_sum(qq) / float(dk) + 1e-6f / float(dk));
        const float knorm = rsqrt(simd_sum(kk) / float(dk) + 1e-6f / float(dk));
        const float qscale = bf16_round(1.0f / float(dk));
        const float kscale = bf16_round(rsqrt(float(dk)));
        for (uint i = lane; i < dk; i += 32u) {
            qs[i] = bf16_round(bf16_round(bf16_load(q[i]) * qnorm) * qscale);
            ks[i] = bf16_round(bf16_round(bf16_load(k[i]) * knorm) * kscale);
        }
        if (lane == 0) {
            const float x = bf16_round(bf16_load(a[h]) + bf16_load(dt_bias[h]));
            gates[0] = precise::exp(-precise::exp(bf16_load(A_log[h])) * gdn_softplus_bf16(x));
            gates[1] = sigmoid_bf16(bf16_load(b[h]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const ushort* v = activated + key_dim * 2u + size_t(h) * dv;
    if (dk == 128u) {
        // The native head stores exactly four consecutive key values per
        // lane. Load/store the state as a vector and keep it in registers;
        // each dot still has the same four dependent FMAs and SIMD sum.
        const uint i = lane * 4u;
        const float4 q = float4(qs[i], qs[i + 1u], qs[i + 2u], qs[i + 3u]);
        const float4 k = float4(ks[i], ks[i + 1u], ks[i + 2u], ks[i + 3u]);
        const float decay = gates[0], beta = gates[1];
        for (uint row = simd; row < dv; row += simds) {
            const size_t base = (size_t(h) * dv + row) * 128u;
            device const packed_float4* prev = reinterpret_cast<device const packed_float4*>(prior + base);
            device packed_float4* sr = reinterpret_cast<device packed_float4*>(state + base);
            const float4 s = float4(prev[lane]) * decay;
            float pred = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) pred = fma(s[j], k[j], pred);
            const float delta = (bf16_load(v[row]) - simd_sum(pred)) * beta;
            const float4 t = fma(k, float4(delta), s);
            sr[lane] = packed_float4(t);
            float r = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) r = fma(t[j], q[j], r);
            r = simd_sum(r);
            if (lane == 0) y[row] = bf16_store(r);
        }
        return;
    }
    const uint n = (dk + 31u) / 32u;
    for (uint row = simd; row < dv; row += simds) {
        const size_t base = (size_t(h) * dv + row) * dk;
        device const float* prev = prior + base;
        device float* srow = state + base;
        float s[32], pred = 0.0f;
        for (uint j = 0; j < n; ++j) {
            const uint i = lane * n + j;
            if (i < dk) {
                s[j] = prev[i] * gates[0];
                pred = fma(s[j], ks[i], pred);
            }
        }
        const float delta = (bf16_load(v[row]) - simd_sum(pred)) * gates[1];
        float r = 0.0f;
        for (uint j = 0; j < n; ++j) {
            const uint i = lane * n + j;
            if (i < dk) {
                const float t = fma(ks[i], delta, s[j]);
                srow[i] = t;
                r = fma(t, qs[i], r);
            }
        }
        r = simd_sum(r);
        if (lane == 0) y[row] = bf16_store(r);
    }
}

kernel void qwen4_gdn_step(
    device const ushort* activated [[buffer(0)]], device const ushort* a [[buffer(1)]],
    device const ushort* b [[buffer(2)]], device const ushort* A_log [[buffer(3)]],
    device const ushort* dt_bias [[buffer(4)]], device float* state [[buffer(5)]],
    device ushort* y [[buffer(6)]], constant GDN& p [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float qs[1024], ks[1024], gates[2];
    gdn_state(activated, a, b, A_log, dt_bias, state, state, y + size_t(h) * p.value_width, p, h, simd, lane, 4u, qs, ks, gates);
}

struct GDNPost { GDN dims; float epsilon; };

inline void gdn_step_gate(
    device const ushort* activated, device const ushort* a, device const ushort* b,
    device const ushort* A_log, device const ushort* dt_bias, device const float* prior,
    device float* state, device const ushort* z, device const ushort* w_norm, device ushort* out,
    constant GDNPost& p, uint h, uint tid, uint simd, uint lane, uint n,
    threadgroup float* qs, threadgroup float* ks, threadgroup float* gates,
    threadgroup ushort* y, threadgroup float* inv) {
    gdn_state(activated, a, b, A_log, dt_bias, prior, state, y, p.dims, h, simd, lane, n / 32u, qs, ks, gates);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float local = rms_inverse(y, 128u, lane, p.epsilon);
        if (lane == 0u) inv[0] = local;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 128u) return;
    const uint j = h * 128u + tid;
    const float sig = 1.0f / (1.0f + precise::exp(-bf16_load(z[j])));
    const float rms = bf16_load(y[tid]) * inv[0] * bf16_load(w_norm[tid]);
    out[j] = bf16_store(rms * sig);
}

kernel void qwen4_gdn_step_gate(
    device const ushort* activated [[buffer(0)]], device const ushort* a [[buffer(1)]],
    device const ushort* b [[buffer(2)]], device const ushort* A_log [[buffer(3)]],
    device const ushort* dt_bias [[buffer(4)]], device float* state [[buffer(5)]],
    device const ushort* z [[buffer(6)]], device const ushort* w_norm [[buffer(7)]],
    device ushort* out [[buffer(8)]], constant GDNPost& p [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint n [[threads_per_threadgroup]]) {
    threadgroup float qs[128], ks[128], gates[2], inv[1];
    threadgroup ushort y[128];
    gdn_step_gate(activated, a, b, A_log, dt_bias, state, state, z, w_norm, out, p, h, tid, simd, lane, n, qs, ks, gates, y, inv);
}

kernel void qwen4_gdn_step_gate_branch(
    device const ushort* activated [[buffer(0)]], device const ushort* a [[buffer(1)]],
    device const ushort* b [[buffer(2)]], device const ushort* A_log [[buffer(3)]],
    device const ushort* dt_bias [[buffer(4)]], device const float* prior [[buffer(5)]],
    device float* state [[buffer(6)]], device const ushort* z [[buffer(7)]],
    device const ushort* w_norm [[buffer(8)]], device ushort* out [[buffer(9)]],
    constant GDNPost& p [[buffer(10)]], uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n [[threads_per_threadgroup]]) {
    threadgroup float qs[128], ks[128], gates[2], inv[1];
    threadgroup ushort y[128];
    gdn_step_gate(activated, a, b, A_log, dt_bias, prior, state, z, w_norm, out, p, h, tid, simd, lane, n, qs, ks, gates, y, inv);
}

kernel void qwen4_gdn_gate(
    device const ushort* y [[buffer(0)]], device const ushort* z [[buffer(1)]],
    device const ushort* w_norm [[buffer(2)]], device ushort* out [[buffer(3)]],
    constant Norm& p [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const size_t base = size_t(h) * p.width;
    const float inv = rms_inverse(y + base, p.width, lane, p.epsilon);
    for (uint j = lane; j < p.width; j += 32u) {
        const float sig = 1.0f / (1.0f + precise::exp(-bf16_load(z[base + j])));
        const float rms = bf16_load(y[base + j]) * inv * bf16_load(w_norm[j]);
        out[base + j] = bf16_store(rms * sig);
    }
}

constant uint gdn_rows_width = 8192u, gdn_rows_raw = 12288u, gdn_rows_out = 4096u;

// Independent decode rows. The packed row maps to a unique physical lane;
// only that lane's state is read and written, with the single-token math.
constant Conv gdn_active_conv{gdn_rows_width, 4u};
struct GdnActive { GDNPost post; uint lanes[16]; };

kernel void qwen4_gdn_active_conv(
    device const ushort* raw [[buffer(0)]], device const ushort* w_conv [[buffer(1)]],
    device ushort* tails [[buffer(2)]], device ushort* activated [[buffer(3)]],
    constant uint* lanes [[buffer(4)]], uint2 c [[thread_position_in_grid]]) {
    device ushort* tail = tails + size_t(lanes[c.y]) * (3u * gdn_rows_width);
    gdn_conv(raw + size_t(c.y) * gdn_rows_raw, w_conv, tail, tail,
             activated + size_t(c.y) * gdn_rows_width, gdn_active_conv, c.x);
}

kernel void qwen4_gdn_active_step_gate(
    device const ushort* activated [[buffer(0)]], device const ushort* ba [[buffer(1)]],
    device const ushort* A_log [[buffer(2)]], device const ushort* dt_bias [[buffer(3)]],
    device float* states [[buffer(4)]], device const ushort* raw [[buffer(5)]],
    device const ushort* w_norm [[buffer(6)]], device ushort* out [[buffer(7)]],
    constant GdnActive& p [[buffer(8)]], uint2 g [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 n [[threads_per_threadgroup]]) {
    const uint row = g.y;
    device const ushort* b = ba + row * 64u;
    device float* state = states + size_t(p.lanes[row]) * (gdn_rows_out * 128u);
    threadgroup float qs[128], ks[128], gates[2], inv[1];
    threadgroup ushort y[128];
    gdn_step_gate(activated + row * gdn_rows_width, b + 32u, b, A_log, dt_bias, state, state,
                  raw + row * gdn_rows_raw + gdn_rows_width, w_norm, out + row * gdn_rows_out,
                  p.post, g.x, tid.x, simd, lane, n.x, qs, ks, gates, y, inv);
}

// Causal Nano GDN prefill. Keep a value row's recurrent state in
// registers across the entire slab instead of round-tripping it per token.
struct GdnRows { uint rows; float epsilon; };

kernel void qwen4_gdn_rows_conv(
    device const ushort* raw [[buffer(0)]], device const ushort* weight [[buffer(1)]],
    device ushort* tail [[buffer(2)]], device ushort* activated [[buffer(3)]],
    constant GdnRows& p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    const float4 w = float4(bf16_load(weight[4u*c]), bf16_load(weight[4u*c+1u]),
                            bf16_load(weight[4u*c+2u]), bf16_load(weight[4u*c+3u]));
    ushort a = tail[c], b = tail[gdn_rows_width+c], d = tail[2u*gdn_rows_width+c];
    for (uint r = 0u; r < p.rows; ++r) {
        const ushort v = raw[r * gdn_rows_raw + c];
        float dot = 0.0f;
        dot += bf16_load(a) * w.x;
        dot += bf16_load(b) * w.y;
        dot += bf16_load(d) * w.z;
        dot += bf16_load(v) * w.w;
        activated[r * gdn_rows_width + c] = bf16_store(dot * (1.0f / (1.0f + precise::exp(-dot))));
        a = b; b = d; d = v;
    }
    tail[c] = a; tail[gdn_rows_width+c] = b; tail[2u*gdn_rows_width+c] = d;
}

kernel void qwen4_gdn_rows_params(
    device const ushort* activated [[buffer(0)]], device const ushort* ba [[buffer(1)]],
    device const ushort* A_log [[buffer(2)]], device const ushort* dt_bias [[buffer(3)]],
    device ushort* qk [[buffer(4)]], device float2* gates [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = g.x, r = g.y;
    device const ushort* q = activated + r * gdn_rows_width + h / 2u * 128u;
    device const ushort* k = q + 2048u;
    float qq = 0.0f, kk = 0.0f;
    #pragma unroll
    for (uint i = lane; i < 128u; i += 32u) {
        const float qv = bf16_load(q[i]), kv = bf16_load(k[i]);
        qq = fma(qv, qv, qq);
        kk = fma(kv, kv, kk);
    }
    const float qnorm = rsqrt(simd_sum(qq) / 128.0f + 1e-6f / 128.0f);
    const float knorm = rsqrt(simd_sum(kk) / 128.0f + 1e-6f / 128.0f);
    const float qscale = bf16_round(1.0f / 128.0f), kscale = bf16_round(rsqrt(128.0f));
    device ushort* out = qk + (r * 32u + h) * 256u;
    #pragma unroll
    for (uint i = lane; i < 128u; i += 32u) {
        out[i] = bf16_store(bf16_round(bf16_load(q[i]) * qnorm) * qscale);
        out[128u+i] = bf16_store(bf16_round(bf16_load(k[i]) * knorm) * kscale);
    }
    if (lane == 0u) {
        const float a = bf16_round(bf16_load(ba[r * 64u + 32u + h]) + bf16_load(dt_bias[h]));
        gates[r * 32u + h] = float2(precise::exp(-precise::exp(bf16_load(A_log[h])) * gdn_softplus_bf16(a)),
                                    sigmoid_bf16(bf16_load(ba[r * 64u + h])));
    }
}

kernel void qwen4_gdn_rows_state(
    device const ushort* activated [[buffer(0)]], device const packed_ushort4* qk [[buffer(1)]],
    device const float2* gates [[buffer(2)]], device packed_float4* state [[buffer(3)]],
    device ushort* y [[buffer(4)]], constant GdnRows& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = g.y, v = g.x * 4u + sg, col = h * 128u + v;
    const uint idx = col * 32u + lane;
    float4 t = float4(state[idx]);
    for (uint r = 0u; r < p.rows; ++r) {
        const float2 coeff = gates[r * 32u + h];
        const uint base = (r * 32u + h) * 64u + lane;
        const packed_ushort4 q = qk[base], k = qk[base + 32u];
        const float4 kv = float4(bf16_load(k[0]), bf16_load(k[1]), bf16_load(k[2]), bf16_load(k[3]));
        const float4 s = t * coeff.x;
        float pred = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) pred = fma(s[j], kv[j], pred);
        const float delta = (bf16_load(activated[r * gdn_rows_width + gdn_rows_out + col]) - simd_sum(pred)) * coeff.y;
        t = fma(kv, float4(delta), s);
        float dot = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) dot = fma(t[j], bf16_load(q[j]), dot);
        dot = simd_sum(dot);
        if (lane == 0u) y[r * gdn_rows_out + col] = bf16_store(dot);
    }
    state[idx] = packed_float4(t);
}

kernel void qwen4_gdn_rows_post(
    device const ushort* y [[buffer(0)]], device const ushort* raw [[buffer(1)]],
    device const ushort* w_norm [[buffer(2)]], device ushort* out [[buffer(3)]],
    constant GdnRows& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = g.y, base = g.x * 128u;
    y += row * gdn_rows_out + base;
    out += row * gdn_rows_out + base;
    device const ushort* z = raw + row * gdn_rows_raw + gdn_rows_width + base;
    const float inv = rms_inverse(y, 128u, lane, p.epsilon);
    #pragma unroll
    for (uint j = lane; j < 128u; j += 32u) {
        const float sig = 1.0f / (1.0f + precise::exp(-bf16_load(z[j])));
        const float rms = bf16_load(y[j]) * inv * bf16_load(w_norm[j]);
        out[j] = bf16_store(rms * sig);
    }
}

inline float qsa_norm_value(device const ushort* x, device const ushort* w, uint j, float inv) {
    return bf16_round((bf16_load(x[j]) * inv) * (1.0f + bf16_load(w[j])));
}

// Per KV head: BF16, or eight BF16 scales followed by signed Q8 / biased
// Q4 codes. Groups of 32 contiguous channels share a scale (same ABI as
// qsa_online.metal). Dequantization rounds back to BF16 at the cache boundary.
inline uint qsa_head_bytes(uint d, uint bits) {
    return bits == 16u ? 2u * d : d / 16u + d * bits / 8u;
}

inline void qsa_pack_group(float v, device uchar* row, uint d, uint j, uint bits, uint lane) {
    const int limit = bits == 8u ? 127 : 7;
    const float amax = simd_max(abs(v));
    const ushort scale = bf16_store(amax / float(limit));
    const float stored = bf16_load(scale);
    const int code = stored > 0.0f ? int(clamp(rint(v / stored), -float(limit), float(limit))) : 0;
    if (lane == 0u) reinterpret_cast<device ushort*>(row)[j / 32u] = scale;
    device uchar* codes = row + d / 16u;
    if (bits == 8u) {
        codes[j] = as_type<uchar>(char(code));
    } else {
        const uint peer = uint(simd_shuffle_xor(code, 1u) + 8);
        if ((lane & 1u) == 0u) codes[j / 2u] = uchar(uint(code + 8) | (peer << 4u));
    }
}

// Grid Y walks a causal slab in one stream; a single token has Y=0.
template <bool Axial>
inline void qsa_prepare(
    device const ushort* qg, device const ushort* k, device const ushort* v,
    device const ushort* q_norm, device const ushort* k_norm, device const float* inv_freq,
    device ushort* q, device uchar* kcache, device uchar* vcache,
    device const float* positions, QSA p, uint2 g, uint lane) {
    const uint h = g.x, row = g.y, d = p.width;
    const size_t raw_offset = size_t(row) * (2u * (p.heads + p.kv_heads) * d);
    qg += raw_offset;
    k += raw_offset;
    v += raw_offset;
    q += size_t(row) * p.heads * d;
    const bool key = h >= p.heads;
    const uint kh = key ? h - p.heads : 0u;
    const size_t cache_base = (size_t(p.position + row) * p.kv_heads + kh) * qsa_head_bytes(d, p.kv_bits);
    device const ushort* x = key ? k + size_t(kh) * d : qg + size_t(h) * (2u * d);
    device const ushort* w = key ? k_norm : q_norm;
    device ushort* dst = key ? reinterpret_cast<device ushort*>(kcache + cache_base) : q + size_t(h) * d;
    const float inv = rms_inverse(x, d, lane, p.epsilon);
    const uint half_rot = p.rotary / 2u;
    for (uint j = lane; j < d; j += 32u) {
        float value = qsa_norm_value(x, w, j, inv);
        if (j < p.rotary) {
            const bool upper = j >= half_rot;
            const uint f = upper ? j - half_rot : j;
            const uint partner = upper ? f : j + half_rot;
            const float other = qsa_norm_value(x, w, partner, inv);
            // [11,11,10] interleaved mRoPE: the last bin (31) uses H;
            // there is no W bin at index 32. Cache addressing stays physical.
            const float pos = Axial ? positions[3u * row + f % 3u] : p.rope_position + float(row);
            const float angle = pos * inv_freq[f];
            const float cosine = precise::cos(angle), sine = precise::sin(angle);
            value = value * cosine + (upper ? other : -other) * sine;
        }
        if (!key || p.kv_bits == 16u) {
            dst[j] = bf16_store(value);
            if (key) reinterpret_cast<device ushort*>(vcache + cache_base)[j] = v[size_t(kh) * d + j];
        } else {
            qsa_pack_group(bf16_round(value), kcache + cache_base, d, j, p.kv_bits, lane);
            qsa_pack_group(bf16_load(v[size_t(kh) * d + j]), vcache + cache_base, d, j, p.kv_bits, lane);
        }
    }
}

kernel void qwen4_qsa_prepare(
    device const ushort* qg [[buffer(0)]], device const ushort* k [[buffer(1)]],
    device const ushort* v [[buffer(2)]], device const ushort* q_norm [[buffer(3)]],
    device const ushort* k_norm [[buffer(4)]], device const float* inv_freq [[buffer(5)]],
    device ushort* q [[buffer(6)]], device uchar* kcache [[buffer(7)]],
    device uchar* vcache [[buffer(8)]], constant QSA& p [[buffer(9)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    qsa_prepare<false>(qg, k, v, q_norm, k_norm, inv_freq, q, kcache, vcache, nullptr, p, g, lane);
}

kernel void qwen4_qsa_prepare_mrope64(
    device const ushort* qg [[buffer(0)]], device const ushort* k [[buffer(1)]],
    device const ushort* v [[buffer(2)]], device const ushort* q_norm [[buffer(3)]],
    device const ushort* k_norm [[buffer(4)]], device const float* inv_freq [[buffer(5)]],
    device ushort* q [[buffer(6)]], device uchar* kcache [[buffer(7)]],
    device uchar* vcache [[buffer(8)]], device const float* positions [[buffer(9)]],
    constant QSA& p [[buffer(10)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    qsa_prepare<true>(qg, k, v, q_norm, k_norm, inv_freq, q, kcache, vcache, positions, p, g, lane);
}

// Matches qsa_online.metal and the Zig launch parameters.
struct QSAActiveRow { uint lane, position; float rope_position; };
struct QSAActive { uint capacity, kv_bits; QSAActiveRow rows[16]; };

kernel void qwen4_qsa_prepare_active(
    device const ushort* raw [[buffer(0)]], device const ushort* q_norm [[buffer(1)]],
    device const ushort* k_norm [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device ushort* q [[buffer(4)]], device uchar* kcache [[buffer(5)]],
    device uchar* vcache [[buffer(6)]], constant QSAActive& active [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint heads = 16u, kv_heads = 2u, d = 256u;
    const QSAActiveRow row = active.rows[g.y];
    if (row.lane == 0xffffffffu) return; // Detached lane uses its own binding.
    const size_t cache_base = size_t(row.lane) * active.capacity * kv_heads * qsa_head_bytes(d, active.kv_bits);
    const QSA p{heads, kv_heads, d, 64u, row.position, row.rope_position, 1e-6f, active.kv_bits};
    const device ushort* qg = raw + size_t(g.y) * 2u * (heads + kv_heads) * d;
    const device ushort* k = qg + 2u * heads * d;
    qsa_prepare<false>(qg, k, k + kv_heads * d, q_norm, k_norm, inv_freq,
                       q + size_t(g.y) * heads * d, kcache + cache_base, vcache + cache_base,
                       nullptr, p, uint2(g.x, 0u), lane);
}

struct MediaEmbed { uint hidden, streams; };
kernel void qwen4_replace_vision_rows(
    device ushort* output [[buffer(0)]], device const float* features [[buffer(1)]],
    device const uint* mask [[buffer(2)]], constant MediaEmbed& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint width = p.hidden * p.streams;
    if (gid.x >= width || mask[gid.y] == 0u) return;
    output[size_t(gid.y) * width + gid.x] = bf16_store(features[size_t(gid.y) * p.hidden + gid.x % p.hidden]);
}

struct QSASplit { QSA qsa; uint splits; };
static_assert(sizeof(QSASplit) == 36, "QSA split parameter ABI");

enum : uint { qsa_split_width = 256u, qsa_partial_stride = qsa_split_width + 2u };

inline float4 qsa_float4(ushort4 bits) { return as_type<float4>(uint4(bits) << 16u); }

// Four contiguous channels always share one scale. Preserve the BF16
// dequantization boundary used by the short decode and prefill paths.
template <uint Bits>
inline float4 qsa_load4(device const uchar* row, uint j) {
    if (Bits == 16u) return qsa_float4(reinterpret_cast<device const ushort4*>(row)[j]);
    device const uchar* codes = row + 16u;
    int4 code;
    if (Bits == 8u) {
        code = int4(reinterpret_cast<device const char4*>(codes)[j]);
    } else {
        const uint word = reinterpret_cast<device const ushort*>(codes)[j];
        code = int4((uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 15u) - 8;
    }
    const float scale = bf16_load(reinterpret_cast<device const ushort*>(row)[j / 8u]);
    const uint4 x = as_type<uint4>(float4(code) * scale);
    const uint4 rounded = (x + 0x7fffu + ((x >> 16u) & 1u)) & 0xffff0000u;
    return as_type<float4>(select(rounded, (x & 0xffff0000u) | 0x00400000u,
                                  (x & 0x7fffffffu) > 0x7f800000u));
}

template <uint Bits>
inline void qsa_split(
    device const ushort4* q, device const uchar* kcache, device const uchar* vcache,
    uint begin, uint end, uint step, uint simd, uint lane,
    threadgroup float4* numerators, threadgroup float2* stats) {
    constexpr uint Groups = 4u, Tile = 8u;
    const float4 q0 = qsa_float4(q[lane]), q1 = qsa_float4(q[lane + 32u]);
    float m = -INFINITY, l = 0.0f;
    float4 a(0.0f), b(0.0f);
    // Each SIMD group owns independent online-softmax state. Only the lanes
    // holding logits evaluate the exponentials; the FMA lanes shuffle weights.
    for (uint start = begin + simd * Tile; start < end; start += Groups * Tile) {
        const uint count = min(Tile, end - start);
        float score = -INFINITY;
        #pragma unroll
        for (uint t = 0u; t < Tile; ++t) {
            if (t >= count) break;
            device const uchar* key = kcache + size_t(start + t) * step;
            const float4 k0 = qsa_load4<Bits>(key, lane), k1 = qsa_load4<Bits>(key, lane + 32u);
            float dot = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) dot = fma(q0[j], k0[j], dot);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) dot = fma(q1[j], k1[j], dot);
            const float logit = simd_broadcast_first(reduce_dot(dot)) * 0.0625f;
            if (lane == t) score = logit;
        }
        // Use the next lane to rescale the previous tile with the same exp.
        if (lane == Tile) score = m;
        const float high = simd_max(score);
        const float w = (lane < count || lane == Tile) ? fast::exp(score - high) : 0.0f;
        const float decay = simd_shuffle(w, ushort(Tile));
        m = high;
        l = fma(l, decay, simd_sum(lane < count ? w : 0.0f));
        a *= decay;
        b *= decay;
        #pragma unroll
        for (uint t = 0u; t < Tile; ++t) {
            if (t >= count) break;
            device const uchar* value = vcache + size_t(start + t) * step;
            const float4 weight(simd_shuffle(w, ushort(t)));
            a = fma(weight, qsa_load4<Bits>(value, lane), a);
            b = fma(weight, qsa_load4<Bits>(value, lane + 32u), b);
        }
    }
    numerators[simd * 64u + lane] = a;
    numerators[simd * 64u + lane + 32u] = b;
    if (lane == 0u) stats[simd] = float2(m, l);
}

kernel void qwen4_qsa_split(
    device const ushort4* q [[buffer(0)]], device const uchar* kcache [[buffer(1)]],
    device const uchar* vcache [[buffer(2)]], device float* partial [[buffer(3)]],
    constant QSASplit& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 numerators[4u * 64u];
    threadgroup float2 stats[4];
    threadgroup float weights[4];
    const uint length = p.qsa.position + 1u;
    const uint begin = length * g.y / p.splits, end = length * (g.y + 1u) / p.splits;
    // Neighboring groups with the same KV head read the same part of the cache.
    const uint kh = g.x / (p.qsa.heads / p.qsa.kv_heads);
    const uint bytes = qsa_head_bytes(qsa_split_width, p.qsa.kv_bits);
    const uint step = p.qsa.kv_heads * bytes;
    q += g.x * 64u;
    kcache += kh * bytes;
    vcache += kh * bytes;
    if (p.qsa.kv_bits == 16u) {
        qsa_split<16>(q, kcache, vcache, begin, end, step, simd, lane, numerators, stats);
    } else if (p.qsa.kv_bits == 8u) {
        qsa_split<8>(q, kcache, vcache, begin, end, step, simd, lane, numerators, stats);
    } else {
        qsa_split<4>(q, kcache, vcache, begin, end, step, simd, lane, numerators, stats);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* dst = partial + (g.x * p.splits + g.y) * qsa_partial_stride;
    if (simd == 0u) {
        const float2 part = lane < 4u ? stats[lane] : float2(-INFINITY, 0.0f);
        const float high = simd_max(part.x);
        const float w = part.y > 0.0f ? fast::exp(part.x - high) : 0.0f;
        const float sum = simd_sum(w * part.y);
        if (lane < 4u) weights[lane] = w;
        if (lane == 0u) {
            dst[qsa_split_width] = high;
            dst[qsa_split_width + 1u] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float4 result(0.0f);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) result = fma(float4(weights[i]), numerators[i * 64u + tid], result);
        // The extra two floats in each record make it only 8-byte aligned.
        device float2* dst2 = reinterpret_cast<device float2*>(dst);
        dst2[2u * tid] = result.xy;
        dst2[2u * tid + 1u] = result.zw;
    }
}

kernel void qwen4_qsa_split_combine(
    device const ushort2* qg [[buffer(0)]], device const float* partial [[buffer(1)]],
    device ushort2* out [[buffer(2)]], constant QSASplit& p [[buffer(3)]],
    uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[64], maxima[4], sums[4];
    partial += h * p.splits * qsa_partial_stride;
    float2 part(-INFINITY, 0.0f);
    if (tid < p.splits) part = reinterpret_cast<device const float2*>(partial + tid * qsa_partial_stride)[128];
    const float high = simd_max(part.x);
    if (lane == 0u) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    const float w = part.y > 0.0f ? fast::exp(part.x - global_max) : 0.0f;
    if (tid < p.splits) weights[tid] = w;
    const float sum = simd_sum(w * part.y);
    if (lane == 0u) sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / ((sums[0] + sums[1]) + (sums[2] + sums[3]));
    float2 accum(0.0f);
    for (uint i = 0u; i < p.splits; ++i) {
        const float2 val = reinterpret_cast<device const float2*>(partial + i * qsa_partial_stride)[tid];
        accum = fma(float2(weights[i]), val, accum);
    }
    const ushort2 gate = qg[(2u * h + 1u) * 128u + tid];
    out[h * 128u + tid] = ushort2(bf16_store(bf16_round(accum.x * inv) * sigmoid_stable(bf16_load(gate.x))),
                                 bf16_store(bf16_round(accum.y * inv) * sigmoid_stable(bf16_load(gate.y))));
}

kernel void qwen4_ple_gate(
    device const ushort* k [[buffer(0)]], device const ushort* q [[buffer(1)]],
    device const ushort* v [[buffer(2)]], device ushort* gv [[buffer(3)]],
    constant Residual& p [[buffer(4)]], uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const size_t row = size_t(s) * p.hidden;
    float score = 0.0f;
    for (uint j = lane; j < p.hidden; j += 32u) score += bf16_load(k[row + j]) * bf16_load(q[row + j]);
    score = simd_sum(score) / precise::sqrt(float(p.hidden));
    const float root = score == 0.0f ? 0.0f : copysign(precise::sqrt(max(abs(score), 1e-6f)), score);
    const float gate = sigmoid_stable(root);
    for (uint j = lane; j < p.hidden; j += 32u) gv[row + j] = bf16_store(gate * bf16_load(v[j]));
}

kernel void qwen4_ple_conv(
    device ushort* h [[buffer(0)]], device const ushort* gv [[buffer(1)]],
    device const ushort* gv_norm [[buffer(2)]], device const ushort* w_conv [[buffer(3)]],
    device ushort* tail [[buffer(4)]], constant PLE& p [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= p.width) return;
    device const ushort* w = w_conv + size_t(c) * p.taps;
    const uint pad = (p.taps - 1u) * p.dilation;
    const uint slot = pad ? p.position % pad : 0u;
    float sum = 0.0f;
    for (uint t = 0; t + 1u < p.taps; ++t) {
        const uint read = (slot + t * p.dilation) % pad;
        sum += bf16_load(tail[size_t(read) * p.width + c]) * bf16_load(w[t]);
    }
    const ushort cur = gv_norm[c];
    sum += bf16_load(cur) * bf16_load(w[p.taps - 1u]);
    if (pad) tail[size_t(slot) * p.width + c] = cur;
    const float conv = bf16_round(sum * sigmoid_stable(sum));
    h[c] = bf16_store(bf16_round(bf16_load(h[c]) + bf16_load(gv[c])) + conv);
}

template <typename Logits>
inline void qwen4_router_select(
    Logits logits, device uint* ids, device float* weights, constant Router& p,
    uint lane, uint simd, uint tid, threadgroup float* maxima, threadgroup float* sums,
    threadgroup float* partial_values, threadgroup uint* partial_ids) {
    const uint groups = (p.experts + 127u) / 128u;
    const uint first = 4u * tid;
    const bool active = simd < groups;
    float values[4], high = -INFINITY;
    for (uint i = 0; i < 4; ++i) {
        values[i] = first + i < p.experts ? logits[first + i] : -INFINITY;
        high = max(high, values[i]);
    }
    high = simd_max(high);
    if (active && lane == 0) maxima[simd] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < groups; ++s) high = max(high, maxima[s]);
    float total = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        values[i] = first + i < p.experts ? fast::exp(values[i] - high) : 0.0f;
        total += values[i];
    }
    total = simd_sum(total);
    if (active && lane == 0) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < groups ? sums[lane] : 0.0f);
    if (!(total > 0.0f) || (as_type<uint>(total) & 0x7fffffffu) >= 0x7f800000u) {
        if (tid < p.top_k) { ids[tid] = tid; weights[tid] = NAN; }
        return;
    }
    const float inv = 1.0f / total;
    for (uint i = 0; i < 4; ++i)
        values[i] = first + i < p.experts ? values[i] * inv : -INFINITY;

    // Compare FP32 probabilities, not logits: underflow/rounding can tie them.
    if (active) for (uint rank = 0; rank < p.top_k; ++rank) {
        const float best = simd_max(max(max(values[0], values[1]), max(values[2], values[3])));
        uint candidate = 0xffffffffu;
        for (uint i = 0; i < 4; ++i) {
            if (best >= 0.0f && values[i] == best) candidate = min(candidate, first + i);
        }
        const uint expert = simd_min(candidate);
        if (lane == 0) {
            partial_ids[simd * 16u + rank] = expert;
            partial_values[simd * 16u + rank] = best;
        }
        if (expert >= first && expert < first + 4u) values[expert - first] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint offsets[4] = {};
        float selected[16], sum = 0.0f;
        for (uint rank = 0; rank < p.top_k; ++rank) {
            uint group = 0, expert = 0xffffffffu;
            float best = -INFINITY;
            for (uint s = 0; s < groups; ++s) {
                const uint j = s * 16u + offsets[s];
                const float v = partial_values[j];
                const uint e = partial_ids[j];
                if (v > best || (v == best && e < expert)) { group = s; expert = e; best = v; }
            }
            ++offsets[group];
            ids[rank] = expert;
            selected[rank] = best;
            sum += best;
        }
        for (uint rank = 0; rank < p.top_k; ++rank)
            weights[rank] = p.renormalize ? selected[rank] / max(sum, 1e-12f) : selected[rank];
    }
}

kernel void qwen4_router_topk(
    device const float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]], constant Router& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    threadgroup float maxima[4], sums[4], values[4 * 16];
    threadgroup uint picks[4 * 16];
    qwen4_router_select(logits + row * p.experts, ids + row * p.top_k, weights + row * p.top_k, p,
                        lane, simd, tid, maxima, sums, values, picks);
}

// A single threadgroup owns the exact global top-k; no cross-threadgroup
// spin loop or assumptions about inter-group scheduling. The benchmark can
// compare this with the massively parallel dot + separate reduction path.
kernel void qwen4_router_fused(
    device const packed_ushort4* x [[buffer(0)]], device const packed_ushort4* w [[buffer(1)]],
    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
    constant Router& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
    constexpr uint k = 2048u / 4u, simds = 32u;
    x += row * k;
    threadgroup float logits[256], maxima[4], sums[4], values[4 * 16];
    threadgroup uint picks[4 * 16];
    for (uint e = simd; e < p.experts; e += simds) {
        float dot = 0.0f;
        for (uint j = lane; j < k; j += 32u) {
            const packed_ushort4 a = x[j], b = w[e * k + j];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) dot = fma(bf16_load(a[i]), bf16_load(b[i]), dot);
        }
        dot = reduce_dot(dot);
        if (lane == 0u) logits[e] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qwen4_router_select(logits, ids + row * p.top_k, weights + row * p.top_k, p,
                        lane, simd, tid, maxima, sums, values, picks);
}

kernel void qwen4_swiglu(
    device const ushort* gate [[buffer(0)]], device const ushort* up [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant SwiGLU& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    const float g = bf16_load(gate[i]);
    const float silu = p.round_silu ? bf16_round(g * sigmoid_bf16(g)) : g * sigmoid_stable(g);
    out[i] = bf16_store(silu * bf16_load(up[i]));
}

kernel void qwen4_shared_gate(
    device const ushort* down [[buffer(0)]], device const ushort* gate_logit [[buffer(1)]],
    device float* out [[buffer(2)]], constant Count& p [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i < p.count) out[i] = bf16_load(down[i]) * sigmoid_bf16(bf16_load(gate_logit[0]));
}

// Both the fused and full-logits heads compare the BF16 projection with its
// reference reduction order (a *strided* traversal; unlike the router GEMV).
inline float head_bf16_dot(device const ushort* x, device const ushort* w, uint row,
                           uint lane, constant Head& p) {
    device const ushort* wt = w + size_t(row) * p.in_size;
    float dot = 0.0f;
    for (uint j = lane; j < p.in_size; j += 32u) dot = fma(bf16_load(x[j]), bf16_load(wt[j]), dot);
    return simd_sum(dot);
}

// Coalesced eight-byte loads and fewer loop iterations. Keep the strided
// kernels as the exact-order baseline; this changes the dot sum order.
inline float head_bf16_vec_dot(device const ushort* x, device const ushort* w, uint row,
                               uint lane, constant Head& p) {
    device const packed_ushort4* v = reinterpret_cast<device const packed_ushort4*>(x);
    device const packed_ushort4* wt = reinterpret_cast<device const packed_ushort4*>(w + size_t(row) * p.in_size);
    float dot = 0.0f;
    for (uint j = lane; j < p.in_size / 4u; j += 32u) {
        const packed_ushort4 a = v[j], b = wt[j];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) dot = fma(bf16_load(a[i]), bf16_load(b[i]), dot);
    }
    return simd_sum(dot);
}

template <uint Bits>
inline float affine_load(device const uint* packed, device const ushort* scales,
                         device const ushort* biases, uint k, uint group_size) {
    const uint bit = k * Bits, shift = bit & 31u;
    uint code = packed[bit >> 5u] >> shift;
    if (shift + Bits > 32u) code |= packed[(bit >> 5u) + 1u] << (32u - shift);
    const uint g = k / group_size;
    return fma(float(code & ((1u << Bits) - 1u)), bf16_load(scales[g]), bf16_load(biases[g]));
}

template <uint Bits>
inline float head_affine_dot(device const ushort* x, device const uint* packed,
                             device const ushort* scales, device const ushort* biases,
                             uint row, uint lane, constant Head& p) {
    packed += size_t(row) * (p.in_size * Bits / 32u);
    const size_t group_offset = size_t(row) * (p.in_size / p.group_size);
    scales += group_offset;
    biases += group_offset;
    float dot = 0.0f;
    for (uint j = lane; j < p.in_size; j += 32u) {
        dot = fma(bf16_load(x[j]), affine_load<Bits>(packed, scales, biases, j, p.group_size), dot);
    }
    return simd_sum(dot);
}

template <uint Bits>
inline float head_affine_vec_dot(device const ushort* x, device const uint* packed,
                                 device const ushort* scales, device const ushort* biases,
                                 uint row, uint lane, constant Head& p) {
    device const packed_ushort4* v = reinterpret_cast<device const packed_ushort4*>(x);
    packed += size_t(row) * (p.in_size * Bits / 32u);
    const size_t group_offset = size_t(row) * (p.in_size / p.group_size);
    scales += group_offset;
    biases += group_offset;
    float dot = 0.0f;
    for (uint j = lane; j < p.in_size / 4u; j += 32u) {
        const uint bit = j * (4u * Bits), shift = bit & 31u, word = bit >> 5u;
        uint codes = packed[word] >> shift;
        if (Bits == 6u && shift > 8u) codes |= packed[word + 1u] << (32u - shift);
        const uint g = (j * 4u) / p.group_size;
        const float sc = bf16_load(scales[g]), bi = bf16_load(biases[g]);
        const packed_ushort4 a = v[j];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const uint code = (codes >> (i * Bits)) & ((1u << Bits) - 1u);
            dot = fma(bf16_load(a[i]), fma(float(code), sc, bi), dot);
        }
    }
    return simd_sum(dot);
}

inline float head_logit(float dot, constant Head& p) {
    return p.round_output ? bf16_round(dot) : dot;
}

kernel void qwen4_head_bf16(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device float* logits [[buffer(2)]], constant Head& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = block * 4u + simd;
    if (row >= p.out_size) return;
    const float dot = head_bf16_dot(x, w, row, lane, p);
    if (lane == 0) logits[row] = head_logit(dot, p);
}

kernel void qwen4_head_bf16_vec(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device float* logits [[buffer(2)]], constant Head& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = block * 4u + simd;
    if (row >= p.out_size) return;
    const float dot = head_bf16_vec_dot(x, w, row, lane, p);
    if (lane == 0) logits[row] = head_logit(dot, p);
}

template <uint Bits, bool Vector = false>
inline void head_affine(device const ushort* x, device const uint* packed,
                        device const ushort* scales, device const ushort* biases,
                        device float* logits, constant Head& p, uint row, uint lane) {
    if (row >= p.out_size) return;
    const float dot = Vector ? head_affine_vec_dot<Bits>(x, packed, scales, biases, row, lane, p)
                             : head_affine_dot<Bits>(x, packed, scales, biases, row, lane, p);
    if (lane == 0) logits[row] = head_logit(dot, p);
}

kernel void qwen4_head_q6(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* logits [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    head_affine<6>(x, packed, scales, biases, logits, p, block * 4u + simd, lane);
}

kernel void qwen4_head_q8(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* logits [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    head_affine<8>(x, packed, scales, biases, logits, p, block * 4u + simd, lane);
}

kernel void qwen4_head_q6_vec(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* logits [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    head_affine<6, true>(x, packed, scales, biases, logits, p, block * 4u + simd, lane);
}

kernel void qwen4_head_q8_vec(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device float* logits [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    head_affine<8, true>(x, packed, scales, biases, logits, p, block * 4u + simd, lane);
}

inline bool head_better(float score, uint id, float best, uint best_id) {
    const bool n_score = (as_type<uint>(score) & 0x7fffffffu) > 0x7f800000u;
    const bool n_best = (as_type<uint>(best) & 0x7fffffffu) > 0x7f800000u;
    if (n_score) return !n_best || id < best_id;
    if (n_best) return false;
    return score > best || (score == best && id < best_id);
}

inline void head_store_pair(float best, uint idx, device uint* pairs,
                            threadgroup float* scores, threadgroup uint* ids,
                            uint block, uint simd, uint lane) {
    if (lane == 0) { scores[simd] = best; ids[simd] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane == 0) {
        for (uint s = 1; s < 4; ++s) {
            if (head_better(scores[s], ids[s], best, idx)) { best = scores[s]; idx = ids[s]; }
        }
        pairs[2u * block] = as_type<uint>(best);
        pairs[2u * block + 1u] = idx;
    }
}

kernel void qwen4_head_argmax_bf16(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device uint* pairs [[buffer(2)]], constant Head& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4];
    threadgroup uint ids[4];
    const uint end = min((block + 1u) * 128u, p.out_size);
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint row = block * 128u + simd; row < end; row += 4u) {
        const float value = head_logit(head_bf16_dot(x, w, row, lane, p), p);
        if (lane == 0 && head_better(value, row, best, idx)) { best = value; idx = row; }
    }
    head_store_pair(best, idx, pairs, scores, ids, block, simd, lane);
}

kernel void qwen4_head_argmax_bf16_vec(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device uint* pairs [[buffer(2)]], constant Head& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4];
    threadgroup uint ids[4];
    const uint end = min((block + 1u) * 128u, p.out_size);
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint row = block * 128u + simd; row < end; row += 4u) {
        const float value = head_logit(head_bf16_vec_dot(x, w, row, lane, p), p);
        if (lane == 0 && head_better(value, row, best, idx)) { best = value; idx = row; }
    }
    head_store_pair(best, idx, pairs, scores, ids, block, simd, lane);
}

template <uint Bits, bool Vector = false>
inline void head_argmax_affine(device const ushort* x, device const uint* packed,
                               device const ushort* scales, device const ushort* biases,
                               device uint* pairs, constant Head& p,
                               threadgroup float* scores, threadgroup uint* ids,
                               uint block, uint simd, uint lane) {
    const uint end = min((block + 1u) * 128u, p.out_size);
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint row = block * 128u + simd; row < end; row += 4u) {
        const float dot = Vector ? head_affine_vec_dot<Bits>(x, packed, scales, biases, row, lane, p)
                                 : head_affine_dot<Bits>(x, packed, scales, biases, row, lane, p);
        const float value = head_logit(dot, p);
        if (lane == 0 && head_better(value, row, best, idx)) { best = value; idx = row; }
    }
    head_store_pair(best, idx, pairs, scores, ids, block, simd, lane);
}

kernel void qwen4_head_argmax_q6(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device uint* pairs [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4];
    threadgroup uint ids[4];
    head_argmax_affine<6>(x, packed, scales, biases, pairs, p, scores, ids, block, simd, lane);
}

kernel void qwen4_head_argmax_q8(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device uint* pairs [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4];
    threadgroup uint ids[4];
    head_argmax_affine<8>(x, packed, scales, biases, pairs, p, scores, ids, block, simd, lane);
}

// Keep the vector head's four consecutive columns per lane and the same FMA
// order for each row, but reuse the FP32 activations across several rows.
template <uint Rows>
inline void head_argmax_q6_tiled(device const ushort* x, device const uint* packed,
                                device const ushort* scales, device const ushort* biases,
                                constant Head& p, uint first, uint lane,
                                thread float& best, thread uint& best_id) {
    // The engine binds x at offset zero in its Metal scratch buffer.
    device const ushort4* v = reinterpret_cast<device const ushort4*>(x);
    device const uchar* weights = reinterpret_cast<device const uchar*>(packed);
    float dot[Rows] = {};
    for (uint j = lane; j < p.in_size / 4u; j += 32u) {
        const float4 activ = as_type<float4>(uint4(v[j]) << 16u);
        const uint g = j / 16u;
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const uint row = first + r;
            const size_t group_offset = size_t(row) * (p.in_size / 64u) + g;
            const float sc = bf16_load(scales[group_offset]), bi = bf16_load(biases[group_offset]);
            // Four Q6 codes are exactly three little-endian bytes. The packed
            // byte vector needs no padding or overread, even at the row end.
            const size_t offset = size_t(row) * (p.in_size * 3u / 4u) + j * 3u;
            const packed_uchar3 pack = *reinterpret_cast<device const packed_uchar3*>(weights + offset);
            const uint codes = uint(pack[0]) | (uint(pack[1]) << 8u) | (uint(pack[2]) << 16u);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                dot[r] = fma(activ[i], fma(float((codes >> (6u * i)) & 63u), sc, bi), dot[r]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float value = head_logit(simd_sum(dot[r]), p);
        const uint row = first + r;
        if (lane == 0 && head_better(value, row, best, best_id)) { best = value; best_id = row; }
    }
}

kernel void qwen4_head_argmax_q6_vec(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device uint* pairs [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4];
    threadgroup uint ids[4];
    if (p.group_size == 64u && (block + 1u) * 128u <= p.out_size) {
        constexpr uint rows = 8;
        float best = -INFINITY;
        uint idx = 0xffffffffu;
        for (uint row = block * 128u + simd * rows; row < (block + 1u) * 128u; row += 4u * rows) {
            head_argmax_q6_tiled<rows>(x, packed, scales, biases, p, row, lane, best, idx);
        }
        head_store_pair(best, idx, pairs, scores, ids, block, simd, lane);
    } else {
        head_argmax_affine<6, true>(x, packed, scales, biases, pairs, p, scores, ids, block, simd, lane);
    }
}

kernel void qwen4_head_argmax_q8_vec(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device uint* pairs [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4];
    threadgroup uint ids[4];
    head_argmax_affine<8, true>(x, packed, scales, biases, pairs, p, scores, ids, block, simd, lane);
}

kernel void qwen4_argmax_final(
    device const uint* pairs [[buffer(0)]], device uint* token [[buffer(1)]],
    constant Count& p [[buffer(2)]], uint t [[thread_position_in_threadgroup]]) {
    threadgroup float values[128];
    threadgroup uint indices[128];
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint i = t; i < p.count; i += 128u) {
        const float v = as_type<float>(pairs[2u * i]);
        const uint j = pairs[2u * i + 1u];
        if (head_better(v, j, best, idx)) { best = v; idx = j; }
    }
    values[t] = best;
    indices[t] = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 64u; step; step >>= 1u) {
        if (t < step && head_better(values[t + step], indices[t + step], values[t], indices[t])) {
            values[t] = values[t + step];
            indices[t] = indices[t + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) token[0] = indices[0];
}

// Batch-4 greedy heads keep the _vec geometry and parameter ABI. Inputs are
// x[4,H]; pairs[4,ceil(V/128),2] can feed argmax_final once per batch lane.
struct HeadBF16Batch4Weights {
    device const ushort* w;

    inline float4 load(uint row, uint j, constant Head& p) const {
        device const packed_ushort4* wt = reinterpret_cast<device const packed_ushort4*>(w + size_t(row) * p.in_size);
        const packed_ushort4 v = wt[j];
        return float4(bf16_load(v[0]), bf16_load(v[1]), bf16_load(v[2]), bf16_load(v[3]));
    }
};

struct HeadQ8Batch4Weights {
    device const uint* packed;
    device const ushort* scales;
    device const ushort* biases;

    inline float4 load(uint row, uint j, constant Head& p) const {
        const uint codes = packed[size_t(row) * (p.in_size / 4u) + j];
        const size_t g = size_t(row) * (p.in_size / p.group_size) + (4u * j) / p.group_size;
        const float sc = bf16_load(scales[g]), bi = bf16_load(biases[g]);
        const uint4 q = (uint4(codes) >> uint4(0u, 8u, 16u, 24u)) & 0xffu;
        return fma(float4(q), float4(sc), float4(bi));
    }
};

static inline float head_accumulate_vec4(packed_ushort4 a, float4 w, float dot) {
    dot = fma(bf16_load(a[0]), w[0], dot);
    dot = fma(bf16_load(a[1]), w[1], dot);
    dot = fma(bf16_load(a[2]), w[2], dot);
    return fma(bf16_load(a[3]), w[3], dot);
}

template <typename Weights>
inline void head_argmax_vec_batch4(device const ushort* x, Weights weights,
                                   device uint* pairs, constant Head& p,
                                   threadgroup float* scores, threadgroup uint* ids,
                                   uint block, uint simd, uint lane, uint active = 4u) {
    device const packed_ushort4* v = reinterpret_cast<device const packed_ushort4*>(x);
    const uint vectors = p.in_size / 4u;
    const uint end = min((block + 1u) * 128u, p.out_size);
    float4 best(-INFINITY);
    uint4 idx(0xffffffffu);
    for (uint row = block * 128u + simd; row < end; row += 4u) {
        float4 dot(0.0f);
        for (uint j = lane; j < vectors; j += 32u) {
            // Load/dequantize once, then use the same weights in four independent
            // _vec accumulation chains, in the original four-column order.
            const float4 w = weights.load(row, j, p);
            dot[0] = head_accumulate_vec4(v[j], w, dot[0]);
            if (active > 1u) dot[1] = head_accumulate_vec4(v[j + size_t(vectors)], w, dot[1]);
            if (active > 2u) dot[2] = head_accumulate_vec4(v[j + 2u * size_t(vectors)], w, dot[2]);
            if (active > 3u) dot[3] = head_accumulate_vec4(v[j + 3u * size_t(vectors)], w, dot[3]);
        }
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            const float value = head_logit(simd_sum(dot[b]), p);
            if (lane == 0 && head_better(value, row, best[b], idx[b])) {
                best[b] = value;
                idx[b] = row;
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            scores[b * 4u + simd] = best[b];
            ids[b * 4u + simd] = idx[b];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < active) {
        // One SIMD lane per sequence for the cross-SIMD max; visit the four
        // candidates in the same order as head_store_pair.
        const uint base = lane * 4u;
        float value = scores[base];
        uint id = ids[base];
        for (uint s = 1; s < 4u; ++s) {
            if (head_better(scores[base + s], ids[base + s], value, id)) {
                value = scores[base + s];
                id = ids[base + s];
            }
        }
        const uint blocks = (p.out_size + 127u) / 128u;
        const size_t pair = 2u * (size_t(lane) * blocks + block);
        pairs[pair] = as_type<uint>(value);
        pairs[pair + 1u] = id;
    }
}

kernel void qwen4_head_argmax_bf16_batch4(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device uint* pairs [[buffer(2)]], constant Head& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[16];
    threadgroup uint ids[16];
    head_argmax_vec_batch4(x, HeadBF16Batch4Weights{w}, pairs, p, scores, ids, block, simd, lane);
}

kernel void qwen4_head_argmax_q8_batch4(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device uint* pairs [[buffer(4)]], constant Head& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[16];
    threadgroup uint ids[16];
    head_argmax_vec_batch4(x, HeadQ8Batch4Weights{packed, scales, biases}, pairs, p, scores, ids, block, simd, lane);
}

// A short final tile must not read beyond the packed activation slab or
// write candidates for nonexistent requests. Full tiles retain their ABI.
struct PartialHead4 { Head head; uint active; };

kernel void qwen4_head_argmax_bf16_partial4(
    device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device uint* pairs [[buffer(2)]], constant PartialHead4& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[16];
    threadgroup uint ids[16];
    head_argmax_vec_batch4(x, HeadBF16Batch4Weights{w}, pairs, p.head, scores, ids, block, simd, lane, p.active);
}

kernel void qwen4_head_argmax_q8_partial4(
    device const ushort* x [[buffer(0)]], device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]], device const ushort* biases [[buffer(3)]],
    device uint* pairs [[buffer(4)]], constant PartialHead4& p [[buffer(5)]],
    uint block [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[16];
    threadgroup uint ids[16];
    head_argmax_vec_batch4(x, HeadQ8Batch4Weights{packed, scales, biases}, pairs, p.head, scores, ids, block, simd, lane, p.active);
}

// Layer-major slabs for causal prefill and independent decode rows. The
// 4-row GEMV tile reuses each packed weight load without reordering a row's
// four-column FMA chain, horizontal shuffle tree, or BF16 boundaries.
struct RowsMatvec { uint k, n, rows; };
struct RowsHC { uint hidden, streams, rank, rows, low_stride; };

kernel void qwen4_rows_embed(
    device const ushort* embedding [[buffer(0)]], device const uint* tokens [[buffer(1)]],
    device ushort* h [[buffer(2)]], constant Embed& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
    const uint width = p.hidden * p.streams;
    if (at.x < width) h[size_t(at.y) * width + at.x] = embedding[size_t(tokens[at.y]) * p.hidden + at.x % p.hidden];
}

template <typename Out>
inline void qwen4_rows_gemv_impl(device const packed_ushort4* x, device const packed_ushort4* w,
    device Out* out, constant RowsMatvec& p, uint2 group, uint sg, uint lane) {
    const uint col = group.x * 2u + sg, row = group.y * 4u, k = p.k / 4u;
    if (col >= p.n) return;
    float a[4] = {};
    for (uint j = lane; j < k; j += 32u) {
        const packed_ushort4 wt = w[size_t(col) * k + j];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) if (row + r < p.rows) {
            const packed_ushort4 v = x[size_t(row + r) * k + j];
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) a[r] = fma(bf16_load(v[i]), bf16_load(wt[i]), a[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) if (row + r < p.rows) {
        const float dot = reduce_dot(a[r]);
        if (lane == 0) out[size_t(row + r) * p.n + col] = is_same_v<Out, float> ? Out(dot) : Out(bf16_store(dot));
    }
}

kernel void qwen4_rows_gemv(
    device const packed_ushort4* x [[buffer(0)]], device const packed_ushort4* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant RowsMatvec& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwen4_rows_gemv_impl(x, w, out, p, group, sg, lane);
}

kernel void qwen4_rows_gemv_f32(
    device const packed_ushort4* x [[buffer(0)]], device const packed_ushort4* w [[buffer(1)]],
    device float* out [[buffer(2)]], constant RowsMatvec& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwen4_rows_gemv_impl(x, w, out, p, group, sg, lane);
}

// BF16 operands and FP32 accumulation. Each 8x32 output tile is split
// across eight K slices to keep the narrow HC down matrix well occupied.
kernel void qwen4_hc_down_matrix(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* partial [[buffer(2)]], constant RowsMatvec& p [[buffer(3)]],
    uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint chunk = 1024u, k = 8192u;
    const uint row = g.y * 8u, col = g.x * 32u + sg * 8u;
    const uint stride = (p.n + 7u) & ~7u;
    if (col >= p.n) return;
    threadgroup bfloat tail[64];
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_bfloat8x8 a, b;
    const uint start = g.z * chunk;
    for (uint j = start; j < start + chunk; j += 8u) {
        simdgroup_load(a, x + row * k + j, k);
        if (col + 7u < p.n) {
            simdgroup_load(b, w + col * k + j, k, ulong2(0), true);
        } else {
            #pragma unroll
            for (uint t = lane; t < 64u; t += 32u) tail[t] = col + t / 8u < p.n ? w[(col + t / 8u) * k + j + t % 8u] : bfloat(0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(b, tail, 8u, ulong2(0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, partial + (g.z * p.rows + row) * stride + col, stride);
}

kernel void qwen4_hc_down_matrix_finish(
    device const float* partial [[buffer(0)]], device ushort* low [[buffer(1)]],
    constant RowsMatvec& p [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= p.n) return;
    const uint stride = (p.n + 7u) & ~7u;
    float a = 0.0f;
    #pragma unroll
    for (uint s = 0; s < 8u; ++s) a += partial[(s * p.rows + g.y) * stride + g.x];
    low[g.y * p.n + g.x] = bf16_store(a);
}

kernel void qwen4_hc_up_matrix_prep(
    device const ushort* low [[buffer(0)]], device float* mid [[buffer(1)]],
    device float* inject [[buffer(2)]], constant RowsHC& p [[buffer(3)]],
    uint2 g [[thread_position_in_grid]]) {
    const uint r = g.y, i = g.x;
    if (i >= p.rank) return;
    const float v = bf16_load(low[r * p.low_stride + i]) * 0.25f;
    mid[r * p.rank + i] = v * sigmoid_stable(v);
    if (p.low_stride != p.rank && i < 4u) inject[r * 4u + i] = 2.0f * sigmoid_stable(bf16_load(low[r * p.low_stride + p.rank + i]) * 0.25f);
}

kernel void qwen4_hc_up_matrix(
    device const float* mid [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* values [[buffer(2)]], constant RowsHC& p [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint k = 256u;
    const uint n = p.hidden * p.streams, row = g.y * 8u, col = g.x * 32u + sg * 8u;
    simdgroup_float8x8 a, acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_bfloat8x8 b;
    for (uint j = 0u; j < k; j += 8u) {
        simdgroup_load(a, mid + row * k + j, k);
        simdgroup_load(b, w + col * k + j, k, ulong2(0), true);
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    simdgroup_store(acc, values + row * n + col, n);
}

kernel void qwen4_hc_up_matrix_finish(
    device const float* values [[buffer(0)]], device const ushort* normed [[buffer(1)]],
    device ushort* x [[buffer(2)]], constant RowsHC& p [[buffer(3)]],
    uint2 g [[thread_position_in_grid]]) {
    const uint base = g.y * p.hidden * p.streams + g.x;
    float a = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint i = base + s * p.hidden;
        a += sigmoid_stable(values[i]) * bf16_load(normed[i]);
    }
    x[g.y * p.hidden + g.x] = bf16_store(a * 0.25f);
}

template <bool ResidualInput>
inline void qwen4_rows_norm_impl(device const ushort* h, device const ushort* w, device const ushort* delta,
                                 device const float* inject, device ushort* out, device ushort* next,
                                 constant Norm& p, uint3 group, uint lane) {
    const size_t base = (size_t(group.z) * 4u + group.y) * p.width;
    const size_t weight = size_t(group.y) * p.weight_stride;
    const size_t d = size_t(group.z) * p.width;
    const float gate = ResidualInput ? inject[4u * group.z + group.y] : 0.0f;
    float squares = 0.0f;
    for (uint j = lane; j < p.width; j += 32u) {
        const ushort raw = ResidualInput ? hc_injected(h[base + j], delta[d + j], gate) : h[base + j];
        if (ResidualInput) next[base + j] = raw;
        const float v = bf16_load(raw);
        squares += v * v;
    }
    const float inv = precise::rsqrt(simd_sum(squares) / float(p.width) + p.epsilon);
    for (uint j = lane; j < p.width; j += 32u) {
        const ushort raw = ResidualInput ? next[base + j] : h[base + j];
        out[base + j] = bf16_store((bf16_load(raw) * inv) * (1.0f + bf16_load(w[weight + j])));
    }
}

kernel void qwen4_rows_hc_norm(
    device const ushort* h [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant Norm& p [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    qwen4_rows_norm_impl<false>(h, w, nullptr, nullptr, out, nullptr, p, group, lane);
}

kernel void qwen4_rows_hc_residual_norm(
    device const ushort* h [[buffer(0)]], device const ushort* w [[buffer(1)]],
    device const ushort* delta [[buffer(2)]], device const float* inject [[buffer(3)]],
    device ushort* out [[buffer(4)]], device ushort* next [[buffer(5)]], constant Norm& p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    qwen4_rows_norm_impl<true>(h, w, delta, inject, out, next, p, group, lane);
}

kernel void qwen4_rows_hc_up(
    device const ushort* normed [[buffer(0)]], device const ushort* low [[buffer(1)]],
    device const packed_ushort4* up [[buffer(2)]], device ushort* x [[buffer(3)]],
    device float* inject [[buffer(4)]], constant RowsHC& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col = group.x * 4u + sg, row = group.y * 4u;
    threadgroup float mid[4][256];
    for (uint i = tid; i < 4u * 256u; i += 128u) {
        if (row + i / 256u < p.rows) {
            const float v = bf16_load(low[size_t(row + i / 256u) * p.low_stride + i % 256u]) * 0.25f;
            mid[i / 256u][i % 256u] = v * sigmoid_stable(v);
        }
    }
    if (p.low_stride != p.rank && group.x == 0u && tid < 16u && row + tid / 4u < p.rows) {
        const uint i = row + tid / 4u, stream = tid % 4u;
        inject[4u * i + stream] = 2.0f * sigmoid_stable(bf16_load(low[size_t(i) * p.low_stride + 256u + stream]) * 0.25f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col >= p.hidden) return;
    float result[4] = {};
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {
        const size_t i = size_t(s) * p.hidden + col;
        float dot[4] = {};
        #pragma unroll
        for (uint j = lane; j < 64u; j += 32u) {
            const packed_ushort4 w = up[i * 64u + j];
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) if (row + r < p.rows) {
                #pragma unroll
                for (uint k = 0; k < 4u; ++k) dot[r] = fma(bf16_load(w[k]), mid[r][4u * j + k], dot[r]);
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) if (row + r < p.rows) {
            const float d = reduce_dot(dot[r]);
            if (lane == 0) result[r] += sigmoid_stable(d) * bf16_load(normed[size_t(row + r) * p.hidden * 4u + i]);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) if (row + r < p.rows) x[size_t(row + r) * p.hidden + col] = bf16_store(result[r] * 0.25f);
    }
}

kernel void qwen4_rows_residual(
    device ushort* h [[buffer(0)]], device const ushort* delta [[buffer(1)]],
    device const float* inject [[buffer(2)]], constant Residual& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
    const uint width = p.hidden * p.streams;
    if (at.x < width) {
        const size_t i = size_t(at.y) * width + at.x;
        h[i] = hc_injected(h[i], delta[size_t(at.y) * p.hidden + at.x % p.hidden], inject[size_t(at.y) * p.streams + at.x / p.hidden]);
    }
}
