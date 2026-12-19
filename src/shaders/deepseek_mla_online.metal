#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Standalone Zord export MLA primitive, not V4.1-Flash sparse/shared KV.
// Host ABI and buffer validation: src/deepseek_metal.zig.
struct DeepSeekMlaOnline {
    uint rank, rope, heads, queries, first_position;
    float scale;
};
static_assert(sizeof(DeepSeekMlaOnline) == 24, "DeepSeek MLA ABI");

// One full SIMDgroup per causal query/head. Store and read only c_kv and a
// shared rotated k_pe, not per-head keys/values. Queries on input have W_K
// absorbed; the output is a latent mixture for the caller to project by W_V.
// No attention score buffers or after-position cache reads.
kernel void deepseek_mla_online(
    device const float* cache [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device float* result [[buffer(2)]],
    constant DeepSeekMlaOnline& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint stride = p.rank + p.rope;
    const ulong head = ulong(group.y) * p.heads + group.x;
    query += head * stride;
    result += head * p.rank;

    constexpr uint lanes = 32;
    constexpr uint max_rank_chunks = 32; // rank <= 1024
    float accum[max_rank_chunks] = {};
    float q_latent[max_rank_chunks] = {};
    const uint chunks = (p.rank + lanes - 1) / lanes;
    for (uint j = 0; j < chunks; ++j) {
        const uint col = j * lanes + lane;
        if (col < p.rank) q_latent[j] = query[col];
    }

    const uint end = p.first_position + group.y + 1;
    float peak = -INFINITY;
    float mass = 0.0f;
    for (uint row = 0; row < end; ++row) {
        device const float* kv = cache + ulong(row) * stride;
        float dot = 0.0f;
        float latent[max_rank_chunks];
        for (uint j = 0; j < chunks; ++j) {
            const uint col = j * lanes + lane;
            const float c = col < p.rank ? kv[col] : 0.0f;
            latent[j] = c;
            dot += q_latent[j] * c;
        }
        for (uint col = lane; col < p.rope; col += lanes)
            dot += query[p.rank + col] * kv[p.rank + col];
        const float score = p.scale * simd_sum(dot);
        const float next_peak = metal::max(peak, score);
        const float prev = row == 0 ? 0.0f : metal::exp(peak - next_peak);
        const float weight = metal::exp(score - next_peak);
        mass = mass * prev + weight;
        for (uint j = 0; j < chunks; ++j) accum[j] = accum[j] * prev + weight * latent[j];
        peak = next_peak;
    }
    for (uint j = 0; j < chunks; ++j) {
        const uint col = j * lanes + lane;
        if (col < p.rank) result[col] = accum[j] / mass;
    }
}
