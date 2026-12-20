#include <metal_stdlib>
using namespace metal;

// Native host: src/quantize.zig. One 256-thread group per 256-value ring.
// This is the same reduced-state tail-biting search as the MLX/Vulkan paths.
#pragma clang fp contract(off)

constant constexpr uint suffixes = 1024u;
constant constexpr uint suffix_mask = suffixes - 1u;
constant constexpr uint unreachable_state = 65536u;

inline uint bits_at(uint i, uint rate) {
    return (rate >> 1u) + (rate & i & 1u);
}

inline void advance(uint lane, uint width, float sample, uint mask, uint required,
                    device const float* table, threadgroup const float* old_cost,
                    threadgroup const uint* old_full, threadgroup float* next_cost,
                    threadgroup uint* next_full, device ushort* trace) {
    const uint ranks = 1u << width;
    for (uint q = lane; q < suffixes; q += 256u) {
        float best_cost = INFINITY;
        uint best_full = unreachable_state | q;
        const uint b = q & (ranks - 1u);
        if ((b & mask) == required) {
            for (uint rank = 0u; rank < ranks; ++rank) {
                const uint p = (q >> width) | (rank << (10u - width));
                const uint prev = old_full[p];
                if (prev >= unreachable_state) continue;
                const uint full = ((prev << width) | b) & 65535u;
                const float delta = sample - table[full];
                const float cost = old_cost[p] + delta * delta;
                if (best_full >= unreachable_state || cost < best_cost) {
                    best_full = full;
                    best_cost = cost;
                }
            }
        }
        next_cost[q] = best_cost;
        next_full[q] = best_full;
        trace[q] = ushort(best_full);
    }
}

kernel void exl3_quantize_tiles(device const float* targets [[buffer(0)]],
                               device ushort* packed_words [[buffer(1)]],
                               device ushort* history [[buffer(2)]],
                               device const float* table [[buffer(3)]],
                               constant uint& rate [[buffer(4)]],
                               constant uint& first_tile [[buffer(5)]],
                               uint lane [[thread_index_in_threadgroup]],
                               uint group [[threadgroup_position_in_grid]]) {
    const uint tile = first_tile + group;
    const device float* samples = targets + tile * 256u;
    device ushort* trace = history + group * (256u * suffixes);
    threadgroup float cost[2][suffixes];
    threadgroup uint full[2][suffixes];
    for (uint q = lane; q < suffixes; q += 256u) {
        cost[0][q] = 0.0f;
        full[0][q] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0u; t < 64u; ++t) {
        const uint i = (224u + t) & 255u;
        const uint bank = t & 1u;
        advance(lane, bits_at(i, rate), samples[i], 0u, 0u, table,
                cost[bank], full[bank], cost[bank ^ 1u], full[bank ^ 1u], trace + t * suffixes);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) {
        uint q = 0u;
        for (uint s = 1u; s < suffixes; ++s) if (cost[0][s] < cost[0][q]) q = s;
        for (uint t = 63u; t >= 32u; --t)
            q = (uint(trace[t * suffixes + q]) >> bits_at(t - 32u, rate)) & suffix_mask;
        full[1][0] = trace[31u * suffixes + q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint initial = full[1][0];
    const uint terminal = initial & suffix_mask;
    for (uint q = lane; q < suffixes; q += 256u) {
        cost[0][q] = q == terminal ? 0.0f : INFINITY;
        full[0][q] = q == terminal ? initial : unreachable_state;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ring_bits = 128u * rate;
    uint remaining = ring_bits;
    for (uint i = 0u; i < 256u; ++i) {
        const uint width = bits_at(i, rate);
        remaining -= width;
        const uint mask = remaining < 16u ? (1u << min(16u - remaining, width)) - 1u : 0u;
        const uint required = (initial >> min(remaining, 16u)) & mask;
        const uint bank = i & 1u;
        advance(lane, width, samples[i], mask, required, table,
                cost[bank], full[bank], cost[bank ^ 1u], full[bank ^ 1u], trace + i * suffixes);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lane != 0u) return;

    uint q = terminal, word = 0u, filled = 0u;
    uint cursor = (tile + 1u) * (ring_bits / 16u);
    for (uint t = 256u; t != 0u; --t) {
        const uint i = t - 1u;
        const uint width = bits_at(i, rate);
        const uint state = trace[i * suffixes + q];
        q = (state >> width) & suffix_mask;
        const uint b = state & ((1u << width) - 1u);
        word |= b << filled;
        if (filled + width >= 32u) {
            // Low halfword first, while ring bits run MSB-first in each word.
            cursor -= 2u;
            packed_words[cursor] = ushort(word);
            packed_words[cursor + 1u] = ushort(word >> 16u);
            word = (b >> 1u) >> (31u - filled);
        }
        filled = (filled + width) & 31u;
    }
}
