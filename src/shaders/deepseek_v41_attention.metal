#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Standalone V4.1-Flash shared key=value attention. See deepseek_v41_gpu.zig.
struct Attention {
    uint head_dim, heads, queries, raw_rows, compressed_rows, selected_len;
    float scale;
    uint output;
};
static_assert(sizeof(Attention) == 32, "DeepSeek V4.1 attention ABI");

inline float cast_output(float x, uint mode) {
    if (mode == 0) return x;
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u)
        return as_type<float>((bits & 0xffff0000u) | 0x00400000u);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// One full SIMDgroup per query/head. No materialized score buffer. Register
// chunks cover the entire packed latent, including all rotated tail columns.
kernel void deepseek_v41_attention(
    device const float* query [[buffer(0)]],
    device const float* raw [[buffer(1)]],
    device const float* compressed [[buffer(2)]],
    device const uint* routes [[buffer(3)]],
    device const float* sink [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Attention& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint lanes = 32;
    constexpr uint max_chunks = 16; // head_dim <= 512
    const uint base = (group.y * p.heads + group.x) * p.head_dim;
    const uint chunks = (p.head_dim + lanes - 1) / lanes;
    query += base;
    out += base;

    const uint route = group.y * 4;
    uint raw_row = routes[route];
    uint raw_left = routes[route + 1];
    uint selected = routes[route + 2];
    const uint selected_count = routes[route + 3];
    bool valid = raw_left <= p.raw_rows && (raw_left == 0 || raw_row < p.raw_rows) &&
                 selected <= p.selected_len && selected_count <= p.selected_len - selected;
    const uint end = valid ? selected + selected_count : selected;
    const uint selected_base = p.queries * 4;

    float q[max_chunks] = {};
    float acc[max_chunks] = {};
    for (uint j = 0; j < chunks; ++j) {
        const uint col = j * lanes + lane;
        if (col < p.head_dim) q[j] = query[col];
    }

    float peak = sink[group.x];
    float mass = 1.0f; // virtual zero-value sink row
    while (valid && (raw_left > 0 || selected < end)) {
        device const float* kv;
        if (raw_left > 0) {
            kv = raw + raw_row * p.head_dim;
            --raw_left;
            if (++raw_row == p.raw_rows) raw_row = 0;
        } else {
            const uint row = routes[selected_base + selected++];
            if (row >= p.compressed_rows) {
                valid = false;
                break;
            }
            kv = compressed + row * p.head_dim;
        }

        float v[max_chunks];
        float dot = 0;
        for (uint j = 0; j < chunks; ++j) {
            const uint col = j * lanes + lane;
            v[j] = col < p.head_dim ? kv[col] : 0.0f;
            dot += q[j] * v[j];
        }
        const float score = p.scale * simd_sum(dot);
        const float next_peak = metal::max(peak, score);
        const float prev = metal::precise::exp(peak - next_peak);
        const float weight = metal::precise::exp(score - next_peak);
        mass = mass * prev + weight;
        for (uint j = 0; j < chunks; ++j) acc[j] = acc[j] * prev + weight * v[j];
        peak = next_peak;
    }

    for (uint j = 0; j < chunks; ++j) {
        const uint col = j * lanes + lane;
        if (col < p.head_dim) out[col] = valid ? cast_output(acc[j] / mass, p.output) : 0.0f;
    }
}
