#include <metal_stdlib>
using namespace metal;

// Native host: src/quantize.zig. One 256-thread group per 256-value ring.
// Reduced-state (1024 suffix survivors) tail-biting Viterbi search matching CPU/Vulkan bit-for-bit.
#pragma clang fp contract(off)

constant constexpr uint suffixes = 1024u;
constant constexpr uint suffix_mask = suffixes - 1u;

inline uint bits_at(uint i, uint rate) {
    return (rate >> 1u) + (rate & i & 1u);
}

inline float mul1_codebook(uint state) {
    const uint x = state * 0x83dcd12du;
    const uint s = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
    const uint b = (s & 0xffffu) + (s >> 16u);
    const int numerator = int(1024u + b) * 1774 - 1329 * 2048;
    return float(half(float(numerator) * (1.0f / 262144.0f)));
}

inline void advance_warmup(uint lane, uint width, float sample,
                           threadgroup const float* old_cost,
                           threadgroup const ushort* old_full,
                           threadgroup float* next_cost,
                           threadgroup ushort* next_full,
                           device ushort* trace) {
    const uint ranks = 1u << width;
    const uint b_mask = ranks - 1u;
    const uint shift_hi = 10u - width;
    for (uint q = lane; q < suffixes; q += 256u) {
        float best_cost = INFINITY;
        uint best_full = q;
        const uint b = q & b_mask;
        const uint q_hi = q >> width;
        for (uint rank = 0u; rank < ranks; ++rank) {
            const uint p = q_hi | (rank << shift_hi);
            const float oc = old_cost[p];
            if (oc >= best_cost) continue;
            const uint full = ((uint(old_full[p]) << width) | b) & 65535u;
            const float delta = sample - mul1_codebook(full);
            const float cost = oc + delta * delta;
            if (cost < best_cost) {
                best_full = full;
                best_cost = cost;
            }
        }
        next_cost[q] = best_cost;
        next_full[q] = ushort(best_full);
        trace[q] = ushort(best_full);
    }
}

inline void advance_main(uint lane, uint width, float sample, uint mask, uint required,
                         threadgroup const float* old_cost,
                         threadgroup const ushort* old_full,
                         threadgroup float* next_cost,
                         threadgroup ushort* next_full,
                         device uchar* rank_trace) {
    const uint ranks = 1u << width;
    const uint b_mask = ranks - 1u;
    const uint shift_hi = 10u - width;
    for (uint q = lane; q < suffixes; q += 256u) {
        float best_cost = INFINITY;
        uint best_full = q;
        uint best_rank = 0u;
        const uint b = q & b_mask;
        if ((b & mask) == required) {
            const uint q_hi = q >> width;
            for (uint rank = 0u; rank < ranks; ++rank) {
                const uint p = q_hi | (rank << shift_hi);
                const float oc = old_cost[p];
                if (oc >= best_cost) continue;
                const uint full = ((uint(old_full[p]) << width) | b) & 65535u;
                const float delta = sample - mul1_codebook(full);
                const float cost = oc + delta * delta;
                if (cost < best_cost) {
                    best_full = full;
                    best_cost = cost;
                    best_rank = rank;
                }
            }
        }
        next_cost[q] = best_cost;
        next_full[q] = ushort(best_full);
        rank_trace[q] = uchar(best_rank);
    }
}

kernel void exl3_quantize_tiles(device const float* targets [[buffer(0)]],
                                device ushort* packed_words [[buffer(1)]],
                                device uchar* history [[buffer(2)]],
                                constant uint& rate [[buffer(3)]],
                                constant uint& first_tile [[buffer(4)]],
                                uint lane [[thread_index_in_threadgroup]],
                                uint group [[threadgroup_position_in_grid]]) {
    const uint tile = first_tile + group;
    const device float* samples = targets + tile * 256u;
    device uchar* rank_trace = history + group * (256u * suffixes);
    device ushort* warm_trace = reinterpret_cast<device ushort*>(rank_trace);

    threadgroup float cost[2][suffixes];
    threadgroup ushort full[2][suffixes];

    for (uint q = lane; q < suffixes; q += 256u) {
        cost[0][q] = 0.0f;
        full[0][q] = ushort(q);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < 64u; ++t) {
        const uint i = (224u + t) & 255u;
        const uint bank = t & 1u;
        advance_warmup(lane, bits_at(i, rate), samples[i],
                       cost[bank], full[bank], cost[bank ^ 1u], full[bank ^ 1u],
                       warm_trace + t * suffixes);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) {
        uint q = 0u;
        for (uint s = 1u; s < suffixes; ++s) if (cost[0][s] < cost[0][q]) q = s;
        for (uint t = 63u; t >= 32u; --t)
            q = (uint(warm_trace[t * suffixes + q]) >> bits_at(t - 32u, rate)) & suffix_mask;
        full[1][0] = warm_trace[31u * suffixes + q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const uint initial = uint(full[1][0]);
    const uint terminal = initial & suffix_mask;
    for (uint q = lane; q < suffixes; q += 256u) {
        cost[0][q] = (q == terminal) ? 0.0f : INFINITY;
        full[0][q] = ushort(initial);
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
        advance_main(lane, width, samples[i], mask, required,
                     cost[bank], full[bank], cost[bank ^ 1u], full[bank ^ 1u],
                     rank_trace + i * suffixes);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lane != 0u) return;

    uint q = terminal, word = 0u, filled = 0u;
    uint cursor = (tile + 1u) * (ring_bits / 16u);
    for (uint t = 256u; t != 0u; --t) {
        const uint i = t - 1u;
        const uint width = bits_at(i, rate);
        const uint b = q & ((1u << width) - 1u);
        const uint rank = uint(rank_trace[i * suffixes + q]);
        q = (q >> width) | (rank << (10u - width));
        word |= b << filled;
        if (filled + width >= 32u) {
            cursor -= 2u;
            packed_words[cursor] = ushort(word);
            packed_words[cursor + 1u] = ushort(word >> 16u);
            word = (b >> 1u) >> (31u - filled);
        }
        filled = (filled + width) & 31u;
    }
}
