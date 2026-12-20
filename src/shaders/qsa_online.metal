#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// One 128-thread workgroup per query head. Time-major KV after qsa_prepare.
// This pass never writes an attention score/probability to device memory.
struct QSAOnline {
    uint heads, kv_heads, width, rotary, position;
    float rope_position, epsilon;
    uint kv_bits;
};
static_assert(sizeof(QSAOnline) == 32, "QSA parameter ABI");

inline float qsa_fp32(ushort x) { return as_type<float>(uint(x) << 16u); }
inline ushort qsa_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x0040u);
    return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}
inline float qsa_sigmoid(float v) {
    const float h = 1.0f / (1.0f + precise::exp(abs(v)));
    return v < 0.0f ? h : 1.0f - h;
}

// The packed cache ABI is shared with qsa_prepare in zord_qwen4.metal.
template <uint Bits>
inline float qsa_load(device const uchar* row, uint j) {
    device const ushort* words = reinterpret_cast<device const ushort*>(row);
    if (Bits == 16u) return qsa_fp32(words[j]);
    device const uchar* codes = row + 16u; // D=256, eight BF16 scales
    const int code = Bits == 8u ? int(as_type<char>(codes[j])) : int((codes[j / 2u] >> ((j & 1u) * 4u)) & 15u) - 8;
    return qsa_fp32(qsa_bf16(qsa_fp32(words[j / 32u]) * float(code)));
}

// Only D=256 is used here. Two output dimensions per thread stay in registers.
template <uint Bits>
inline void qsa_online(
    device const ushort* qg, device const ushort* q,
    device const uchar* kcache, device const uchar* vcache, device ushort* out,
    uint heads, uint kv_heads, uint length, uint h, uint tid, uint simd, uint lane,
    threadgroup float* weights, threadgroup float& tile_max, threadgroup float& tile_sum) {
    constexpr uint D = 256u, Tile = 32u, HeadBytes = Bits == 16u ? 512u : 16u + D * Bits / 8u;
    const uint kh = h / (heads / kv_heads);
    device const ushort* query = q + h * D;
    const ushort4 raw0 = reinterpret_cast<device const ushort4*>(query)[lane];
    const ushort4 raw1 = reinterpret_cast<device const ushort4*>(query)[lane + 32u];
    const float4 q0(qsa_fp32(raw0.x), qsa_fp32(raw0.y), qsa_fp32(raw0.z), qsa_fp32(raw0.w));
    const float4 q1(qsa_fp32(raw1.x), qsa_fp32(raw1.y), qsa_fp32(raw1.z), qsa_fp32(raw1.w));
    float max_so_far = -INFINITY, sum_so_far = 0.0f;
    float2 accum(0.0f);
    for (uint start = 0u; start < length; start += Tile) {
        const uint count = min(Tile, length - start);
        for (uint t = simd; t < Tile; t += 4u) {
            float score = -INFINITY;
            if (t < count) {
                device const uchar* past = kcache + (size_t(start + t) * kv_heads + kh) * HeadBytes;
                float4 a, b;
                if (Bits == 16u) {
                    device const ushort4* src = reinterpret_cast<device const ushort4*>(past);
                    const ushort4 a16 = src[lane], b16 = src[lane + 32u];
                    a = float4(qsa_fp32(a16.x), qsa_fp32(a16.y), qsa_fp32(a16.z), qsa_fp32(a16.w));
                    b = float4(qsa_fp32(b16.x), qsa_fp32(b16.y), qsa_fp32(b16.z), qsa_fp32(b16.w));
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        a[j] = qsa_load<Bits>(past, 4u * lane + j);
                        b[j] = qsa_load<Bits>(past, 4u * lane + j + 128u);
                    }
                }
                float dot = 0.0f;
                dot = fma(q0.x, a.x, dot);
                dot = fma(q0.y, a.y, dot);
                dot = fma(q0.z, a.z, dot);
                dot = fma(q0.w, a.w, dot);
                dot = fma(q1.x, b.x, dot);
                dot = fma(q1.y, b.y, dot);
                dot = fma(q1.z, b.z, dot);
                dot = fma(q1.w, b.w, dot);
                for (ushort j = 16; j; j >>= 1u) dot += simd_shuffle_down(dot, j);
                score = dot * 0.0625f;
            }
            if (lane == 0) weights[t] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            const float score = weights[lane];
            const float hi = max(max_so_far, simd_max(score));
            const float w = precise::exp(score - hi);
            const float sum = simd_sum(w);
            weights[lane] = w;
            if (lane == 0) {
                tile_max = hi;
                tile_sum = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float decay = start == 0 ? 0.0f : precise::exp(max_so_far - tile_max);
        max_so_far = tile_max;
        sum_so_far = fma(sum_so_far, decay, tile_sum);
        accum *= decay;
        for (uint t = 0u; t < count; ++t) {
            device const uchar* past = vcache + (size_t(start + t) * kv_heads + kh) * HeadBytes;
            accum = fma(float2(weights[t]), float2(qsa_load<Bits>(past, tid), qsa_load<Bits>(past, tid + 128u)), accum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / sum_so_far;
    device const ushort* gate = qg + (h * 2u + 1u) * D;
    out += h * D;
    out[tid] = qsa_bf16(qsa_fp32(qsa_bf16(accum.x * inv)) * qsa_sigmoid(qsa_fp32(gate[tid])));
    out[tid + 128u] = qsa_bf16(qsa_fp32(qsa_bf16(accum.y * inv)) * qsa_sigmoid(qsa_fp32(gate[tid + 128u])));
}

inline void qsa_dispatch(
    device const ushort* qg, device const ushort* q,
    device const uchar* kcache, device const uchar* vcache, device ushort* out,
    uint heads, uint kv_heads, uint length, uint h, uint tid, uint simd, uint lane, uint bits,
    threadgroup float* weights, threadgroup float& tile_max, threadgroup float& tile_sum) {
    if (bits == 16u) {
        qsa_online<16>(qg, q, kcache, vcache, out, heads, kv_heads, length, h, tid, simd, lane, weights, tile_max, tile_sum);
    } else if (bits == 8u) {
        qsa_online<8>(qg, q, kcache, vcache, out, heads, kv_heads, length, h, tid, simd, lane, weights, tile_max, tile_sum);
    } else {
        qsa_online<4>(qg, q, kcache, vcache, out, heads, kv_heads, length, h, tid, simd, lane, weights, tile_max, tile_sum);
    }
}

kernel void qwen4_qsa_online(
    device const ushort* qg [[buffer(0)]], device const ushort* q [[buffer(1)]],
    device const uchar* kcache [[buffer(2)]], device const uchar* vcache [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant QSAOnline& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]], uint2 thread_pos [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint d = 256u;
    const size_t query_base = size_t(g.y) * p.heads * d;
    const size_t raw_base = size_t(g.y) * (p.heads + p.kv_heads) * 2u * d;
    threadgroup float weights[32], tile_max, tile_sum;
    // K/V for the entire slab is now resident; never attend beyond this row.
    qsa_dispatch(qg + raw_base, q + query_base, kcache, vcache, out + query_base,
               p.heads, p.kv_heads, p.position + g.y + 1u, g.x, thread_pos.x, simd, lane, p.kv_bits,
               weights, tile_max, tile_sum);
}

struct QSAPrefill { QSAOnline qsa; uint rows; };
static_assert(sizeof(QSAPrefill) == 36, "QSA prefill parameter ABI");

// One group per query head and 8 consecutive queries. Four SIMD groups
// score a 32-key tile using BF16 matrix products, then reuse the tile's V
// across all eight queries. Scores and softmax never leave threadgroup memory.
// This is the BF16 long-slab fast path. Small/packed slabs use qsa_online.
kernel void qwen4_qsa_prefill(
    device const ushort* qg [[buffer(0)]], device const bfloat* q [[buffer(1)]],
    device const bfloat* kcache [[buffer(2)]], device const bfloat* vcache [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant QSAPrefill& slab [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 256u, QR = 8u, KT = 32u;
    const QSAOnline p = slab.qsa;
    const uint first = g.y * QR;
    const uint rows = min(QR, slab.rows - first);
    const uint end = p.position + first + rows;
    const uint kh = g.x / (p.heads / p.kv_heads);
    const uint q_stride = p.heads * D, kv_stride = p.kv_heads * D;
    q += size_t(first) * q_stride + g.x * D;
    kcache += kh * D;
    vcache += kh * D;
    threadgroup float weights[QR * KT];
    threadgroup float diagonal[QR * QR];
    threadgroup float highest[QR], sums[QR];
    threadgroup bfloat q_tail[QR * D];
    // Only the final incomplete 8-key block needs padding. Reuse its
    // scratch for the output reduction to keep threadgroup occupancy high.
    threadgroup union {
        bfloat kv_tail[8u * D];
        float result[QR * D];
    } scratch;
    threadgroup bfloat* kv_tail = scratch.kv_tail;
    threadgroup float* result = scratch.result;
    if (tid < QR) {
        highest[tid] = -INFINITY;
        sums[tid] = 0.0f;
    }
    if (rows != QR) {
        for (uint i = tid; i < QR * D; i += 128u)
            q_tail[i] = i / D < rows ? q[size_t(i / D) * q_stride + i % D] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 output[8];
    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) output[i] = zero;
    for (uint t = 0u; t < end; t += KT) {
        const uint count = min(KT, end - t);
        const uint aligned = count & ~7u;
        const uint tail = count - aligned;
        if (tail != 0u) {
            for (uint i = tid; i < 8u * D; i += 128u)
                kv_tail[i] = i / D < tail ? kcache[size_t(t + aligned + i / D) * kv_stride + i % D] : bfloat(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_float8x8 score = zero;
        const uint key = simd * 8u;
        if (key < count) {
            for (uint d = 0u; d < D; d += 8u) {
                simdgroup_bfloat8x8 a, b;
                if (rows == QR) simdgroup_load(a, q + d, q_stride);
                else simdgroup_load(a, q_tail + d, D);
                if (key == aligned) simdgroup_load(b, kv_tail + d, D, ulong2(0), true);
                else simdgroup_load(b, kcache + size_t(t + key) * kv_stride + d, kv_stride, ulong2(0), true);
                simdgroup_multiply_accumulate(score, a, b, score);
            }
        }
        simdgroup_store(score, weights + simd * 8u, KT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = simd; r < QR; r += 4u) {
            const float dot = weights[r * KT + lane];
            const float logit = t + lane <= p.position + first + r ? dot * 0.0625f : -INFINITY;
            const float old = highest[r];
            const float hi = max(old, simd_max(logit));
            const float scale = t == 0u ? 1.0f : precise::exp(old - hi);
            const float w = r < rows ? precise::exp(logit - hi) : 0.0f;
            const float total = simd_sum(w);
            weights[r * KT + lane] = w;
            if (lane < QR) diagonal[r * QR + lane] = lane == r ? scale : 0.0f;
            if (lane == 0u) {
                highest[r] = hi;
                sums[r] = fma(sums[r], scale, total);
            }
        }
        if (tail != 0u) {
            for (uint i = tid; i < 8u * D; i += 128u)
                kv_tail[i] = i / D < tail ? vcache[size_t(t + aligned + i / D) * kv_stride + i % D] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint r = lane % QR;
        if (simd_any(diagonal[r * QR + r] != 1.0f)) {
            simdgroup_float8x8 decay;
            simdgroup_load(decay, diagonal, QR);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) simdgroup_multiply_accumulate(output[i], decay, output[i], zero);
        }
        #pragma unroll
        for (uint k = 0u; k < KT / 8u; ++k) {
            if (k * 8u < count) {
                simdgroup_float8x8 w;
                simdgroup_load(w, weights + k * 8u, KT);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    simdgroup_bfloat8x8 v;
                    const uint d = simd * 64u + i * 8u;
                    if (k * 8u == aligned) simdgroup_load(v, kv_tail + d, D);
                    else simdgroup_load(v, vcache + size_t(t + k * 8u) * kv_stride + d, kv_stride);
                    simdgroup_multiply_accumulate(output[i], w, v, output[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) simdgroup_store(output[i], result + simd * 64u + i * 8u, D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < rows * D; i += 128u) {
        const uint row = i / D, d = i % D;
        const size_t raw_base = size_t(first + row) * 2u * (p.heads + p.kv_heads) * D;
        const float gate = qsa_fp32(qg[raw_base + (g.x * 2u + 1u) * D + d]);
        const float ctx = qsa_fp32(qsa_bf16(result[i] / sums[row]));
        out[size_t(first + row) * q_stride + g.x * D + d] = qsa_bf16(ctx * qsa_sigmoid(gate));
    }
}

struct QSAActiveRow { uint lane, position; float rope_position; };
struct QSAActive { uint capacity, kv_bits; QSAActiveRow rows[16]; };

kernel void qwen4_qsa_online_active(
    device const ushort* qg [[buffer(0)]], device const ushort* q [[buffer(1)]],
    device const uchar* kcache [[buffer(2)]], device const uchar* vcache [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant QSAActive& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]], uint2 thread_pos [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const QSAActiveRow row = p.rows[g.y];
    if (row.lane == 0xffffffffu) return; // Detached lane uses its own binding.
    constexpr uint d = 256u, heads = 16u, kv_heads = 2u;
    const uint head_bytes = p.kv_bits == 16u ? 2u * d : d / 16u + d * p.kv_bits / 8u;
    const size_t cache_base = size_t(row.lane) * p.capacity * kv_heads * head_bytes;
    const size_t query_base = size_t(g.y) * heads * d;
    const size_t raw_base = size_t(g.y) * (heads + kv_heads) * 2u * d;
    threadgroup float weights[32], tile_max, tile_sum;
    qsa_dispatch(qg + raw_base, q + query_base, kcache + cache_base, vcache + cache_base, out + query_base,
               heads, kv_heads, row.position + 1u, g.x, thread_pos.x, simd, lane, p.kv_bits,
               weights, tile_max, tile_sum);
}
