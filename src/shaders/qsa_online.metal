#include <metal_stdlib>
using namespace metal;

// One 128-thread workgroup per query head. Time-major KV after qsa_prepare.
// This pass never writes an attention score/probability to device memory.
struct QSAOnline {
    uint heads, kv_heads, width, rotary, position;
    float rope_position, epsilon;
};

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

// Only D=256 is used here. Two output dimensions per thread stay in registers.
kernel void qwen4_qsa_online(
    device const ushort* qg [[buffer(0)]], device const ushort* q [[buffer(1)]],
    device const ushort* kcache [[buffer(2)]], device const ushort* vcache [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant QSAOnline& p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]], uint2 thread_pos [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 256u, Tile = 32u;
    const uint h = g.x, row = g.y, tid = thread_pos.x;
    // K/V for the entire slab is now resident; never attend beyond this row.
    const uint length = p.position + row + 1u;
    const uint kh = h / (p.heads / p.kv_heads);
    const size_t query_offset = (size_t(row) * p.heads + h) * D;
    device const ushort* query = q + query_offset;
    const ushort4 raw0 = reinterpret_cast<device const ushort4*>(query)[lane];
    const ushort4 raw1 = reinterpret_cast<device const ushort4*>(query)[lane + 32u];
    const float4 q0(qsa_fp32(raw0.x), qsa_fp32(raw0.y), qsa_fp32(raw0.z), qsa_fp32(raw0.w));
    const float4 q1(qsa_fp32(raw1.x), qsa_fp32(raw1.y), qsa_fp32(raw1.z), qsa_fp32(raw1.w));
    threadgroup float weights[Tile];
    threadgroup float tile_max, tile_sum;
    float max_so_far = -INFINITY, sum_so_far = 0.0f;
    float2 accum(0.0f);
    for (uint start = 0u; start < length; start += Tile) {
        const uint count = min(Tile, length - start);
        for (uint t = simd; t < Tile; t += 4u) {
            float score = -INFINITY;
            if (t < count) {
                device const ushort4* past = reinterpret_cast<device const ushort4*>(kcache + ((start + t) * p.kv_heads + kh) * D);
                const ushort4 a = past[lane], b = past[lane + 32u];
                float dot = 0.0f;
                dot = fma(q0.x, qsa_fp32(a.x), dot);
                dot = fma(q0.y, qsa_fp32(a.y), dot);
                dot = fma(q0.z, qsa_fp32(a.z), dot);
                dot = fma(q0.w, qsa_fp32(a.w), dot);
                dot = fma(q1.x, qsa_fp32(b.x), dot);
                dot = fma(q1.y, qsa_fp32(b.y), dot);
                dot = fma(q1.z, qsa_fp32(b.z), dot);
                dot = fma(q1.w, qsa_fp32(b.w), dot);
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
            device const ushort* past = vcache + ((start + t) * p.kv_heads + kh) * D;
            accum = fma(float2(weights[t]), float2(qsa_fp32(past[tid]), qsa_fp32(past[tid + 128u])), accum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = 1.0f / sum_so_far;
    device const ushort* gate = qg + (size_t(row) * (p.heads + p.kv_heads) * 2u + h * 2u + 1u) * D;
    out += query_offset;
    out[tid] = qsa_bf16(qsa_fp32(qsa_bf16(accum.x * inv)) * qsa_sigmoid(qsa_fp32(gate[tid])));
    out[tid + 128u] = qsa_bf16(qsa_fp32(qsa_bf16(accum.y * inv)) * qsa_sigmoid(qsa_fp32(gate[tid + 128u])));
}
