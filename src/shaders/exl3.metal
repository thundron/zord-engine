#include <metal_stdlib>
using namespace metal;

// Host/dispatch ABI: src/exl3.zig. This port uses the v120 Metal tile
// decoder, dot and Had128, with byte-addressed checkpoint descriptors.
#pragma clang fp contract(off)

struct Exl3Matrix {
    uint trellis, suh, svh, scale, bias, rate_x2, formats;
};
struct Exl3ProjectionParams {
    uint k, n;
    Exl3Matrix matrix;
};
struct Exl3Expert {
    Exl3Matrix gate_up, down;
};
struct Exl3ProjectionGroup {
    uint rows, count, input_width, output_width;
    Exl3ProjectionParams projections[3];
};
static_assert(sizeof(Exl3ProjectionGroup) == 124, "EXL3 group ABI");
struct Exl3SharedParams {
    Exl3Matrix gate, up, down;
};
struct Exl3MoeParams {
    uint k, i, expert_count, flags;
};
static_assert(sizeof(Exl3Matrix) == 28, "EXL3 matrix ABI");
static_assert(sizeof(Exl3ProjectionParams) == 36, "EXL3 projection ABI");
static_assert(sizeof(Exl3Expert) == 56, "EXL3 expert ABI");
static_assert(sizeof(Exl3SharedParams) == 84, "EXL3 shared expert ABI");
static_assert(sizeof(Exl3MoeParams) == 16, "EXL3 MoE ABI");

inline float exl3_from_bf16(ushort x) {
    return as_type<float>(uint(x) << 16u);
}

inline ushort exl3_to_bf16(float x) {
    const uint bits = as_type<uint>(x);
    // Round to nearest, ties to even. Never round a NaN payload to infinity.
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16u) | 0x0040u);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

inline float exl3_round(float x) {
    return exl3_from_bf16(exl3_to_bf16(x));
}

inline uint exl3_u32(device const uchar* p, bool aligned) {
    if (aligned) return *reinterpret_cast<device const uint*>(p);
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline float exl3_meta(device const uchar* weights, uint offset, uint format, uint i) {
    if (format == 2u) return as_type<float>(exl3_u32(weights + offset + i * 4u, (offset & 3u) == 0u));
    device const uchar* p = weights + offset + i * 2u;
    const ushort bits = (offset & 1u) == 0u ? *reinterpret_cast<device const ushort*>(p)
        : ushort(uint(p[0]) | (uint(p[1]) << 8u));
    return format == 1u ? exl3_from_bf16(bits) : float(as_type<half>(bits));
}

inline float exl3_epilogue(float y, device const uchar* weights, Exl3Matrix m, uint col) {
    y *= exl3_meta(weights, m.svh, (m.formats >> 2u) & 3u, col);
    if (m.scale != 0xffffffffu) y *= exl3_meta(weights, m.scale, (m.formats >> 4u) & 3u, col);
    // MLX applies projection bias after casting both sides to the activation type.
    y = exl3_round(y);
    if (m.bias != 0xffffffffu) y = exl3_round(y + exl3_round(exl3_meta(weights, m.bias, (m.formats >> 6u) & 3u, col)));
    return y;
}

// Exact EXL3 mul1 map from exl3_mlx/decode.metal (MIT): round FMA once to half.
inline half exl3_mul1(uint x) {
    x *= 0x83dcd12du;
    const uint pairs = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
    const uint b = (pairs & 65535u) + (pairs >> 16u);
    const half a = as_type<half>(ushort(0x6400u + b)); // exactly 1024 + b
    return metal::fma(a, as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
}

// Eight consecutive circular windows map to four K coordinates
// (r,r+1,r+8,r+9) and the two columns c,c+8 for one lane of a 16x16 tile.
inline half2x4 exl3_tile(device const uchar* ring, uint lane, uint rate, bool aligned) {
    if (rate == 8u) {
        // 4 bpw advances one word per lane. Exchange the history, including wrap.
        const uint b = exl3_u32(ring + lane * 4u, aligned);
        const uint a = simd_shuffle(b, (lane + 31u) & 31u);
        return half2x4(half4(exl3_mul1(((a << 4u) | (b >> 28u)) & 65535u),
                             exl3_mul1(((a << 8u) | (b >> 24u)) & 65535u),
                             exl3_mul1(((a << 12u) | (b >> 20u)) & 65535u),
                             exl3_mul1(b >> 16u)),
                        half4(exl3_mul1((b >> 12u) & 65535u), exl3_mul1((b >> 8u) & 65535u),
                             exl3_mul1((b >> 4u) & 65535u), exl3_mul1(b & 65535u)));
    }
    const uint words = 4u * rate;
    const int first = int(lane * words) - 16;
    const uint offset = uint(first) & 31u;
    const uint at = first < 0 ? words - 1u : uint(first) >> 5u;
    const uint next = at + 1u == words ? 0u : at + 1u;
    const uint third = next + 1u == words ? 0u : next + 1u;
    const uint a = exl3_u32(ring + at * 4u, aligned);
    const uint b = exl3_u32(ring + next * 4u, aligned);
    const uint c = offset + 16u + words > 64u ? exl3_u32(ring + third * 4u, aligned) : 0u;
    const uint hi = offset ? (a << offset) | (b >> (32u - offset)) : a;
    const uint lo = offset ? (b << offset) | (c >> (32u - offset)) : b;
    const uint extra = c << offset;
    half2x4 w;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint shift = ((j + 1u) * rate) >> 1u;
        const uint bits = shift <= 16u ? hi >> (16u - shift)
            : shift < 48u ? (hi << (shift - 16u)) | (lo >> (48u - shift))
            : shift == 48u ? lo
            : shift < 64u ? (lo << (shift - 48u)) | (extra >> (80u - shift)) : extra >> 16u;
        w[j >> 2u][j & 3u] = exl3_mul1(bits & 65535u);
    }
    return w;
}

// Compile out the alignment check. On non-word-aligned tensors, use
// native halfword loads wherever possible without touching bytes outside
// the word (including the first and last words of each ring).
template <uint Alignment>
inline uint exl3_load_word(device const uchar* p) {
    if (Alignment == 4u) return *reinterpret_cast<device const uint*>(p);
    if (Alignment == 2u) {
        device const ushort* h = reinterpret_cast<device const ushort*>(p);
        return uint(h[0]) | (uint(h[1]) << 16u);
    }
    // p is odd, so the two middle bytes can use a native aligned load.
    const uint mid = *reinterpret_cast<device const ushort*>(p + 1u);
    return uint(p[0]) | (mid << 8u) | (uint(p[3]) << 24u);
}

template <uint Rate, uint J>
inline half exl3_state(uint hi, uint lo, uint extra) {
    constexpr uint shift = ((J + 1u) * Rate) >> 1u;
    uint bits;
    if (shift <= 16u) bits = hi >> (16u - shift);
    else if (shift < 48u) bits = (hi << (shift - 16u)) | (lo >> (48u - shift));
    else if (shift == 48u) bits = lo;
    else if (shift < 64u) bits = (lo << (shift - 48u)) | (extra >> (80u - shift));
    else bits = extra >> 16u;
    return exl3_mul1(bits & 65535u);
}

template <uint Rate, uint Alignment>
inline half2x4 exl3_tile_specialized(device const uchar* ring, uint lane) {
    if (Rate == 8u) {
        const uint b = exl3_load_word<Alignment>(ring + lane * 4u);
        const uint a = simd_shuffle(b, (lane + 31u) & 31u);
        const uint ab = (a << 16u) | (b >> 16u);
        return half2x4(half4(exl3_mul1((ab >> 12u) & 65535u),
                             exl3_mul1((ab >> 8u) & 65535u),
                             exl3_mul1((ab >> 4u) & 65535u),
                             exl3_mul1(b >> 16u)),
                        half4(exl3_mul1((b >> 12u) & 65535u), exl3_mul1((b >> 8u) & 65535u),
                             exl3_mul1((b >> 4u) & 65535u), exl3_mul1(b & 65535u)));
    }
    if (Rate == 4u) {
        // The serialized ring starts at the most significant halfword of
        // each little-endian word. One halfword per lane plus its history
        // is the complete state window for this rate.
        device const uchar* p = ring + (lane ^ 1u) * 2u;
        const uint b = Alignment >= 2u ? *reinterpret_cast<device const ushort*>(p) : uint(p[0]) | (uint(p[1]) << 8u);
        const uint a = simd_shuffle(b, (lane + 31u) & 31u);
        const uint ab = (a << 16u) | b;
        return half2x4(half4(exl3_mul1((ab >> 14u) & 65535u), exl3_mul1((ab >> 12u) & 65535u),
                             exl3_mul1((ab >> 10u) & 65535u), exl3_mul1((ab >> 8u) & 65535u)),
                        half4(exl3_mul1((ab >> 6u) & 65535u), exl3_mul1((ab >> 4u) & 65535u),
                             exl3_mul1((ab >> 2u) & 65535u), exl3_mul1(b)));
    }
    constexpr uint words = 4u * Rate;
    const int first = int(lane * words) - 16;
    const uint offset = uint(first) & 31u;
    const uint at = first < 0 ? words - 1u : uint(first) >> 5u;
    const uint next = at + 1u == words ? 0u : at + 1u;
    const uint a = exl3_load_word<Alignment>(ring + at * 4u);
    const uint b = exl3_load_word<Alignment>(ring + next * 4u);
    const uint c = offset + 16u + words > 64u
        ? exl3_load_word<Alignment>(ring + (next + 1u == words ? 0u : next + 1u) * 4u) : 0u;
    // Split the right shift so offset zero inserts no history bits without
    // a select or a shift by 32 (undefined in MSL).
    const uint hi = (a << offset) | ((b >> 1u) >> (31u - offset));
    const uint lo = (b << offset) | ((c >> 1u) >> (31u - offset));
    const uint extra = c << offset;
    return half2x4(half4(exl3_state<Rate, 0>(hi, lo, extra), exl3_state<Rate, 1>(hi, lo, extra),
                         exl3_state<Rate, 2>(hi, lo, extra), exl3_state<Rate, 3>(hi, lo, extra)),
                    half4(exl3_state<Rate, 4>(hi, lo, extra), exl3_state<Rate, 5>(hi, lo, extra),
                         exl3_state<Rate, 6>(hi, lo, extra), exl3_state<Rate, 7>(hi, lo, extra)));
}

// Pick 4/5 bpw specializations outside the hot dot loops. Rate=0 keeps
// the same tiled math for other valid rings, using the descriptor's rate.
template <uint Rate>
inline half2x4 exl3_aligned_tile(device const uchar* ring, uint lane, uint rate) {
    if (Rate) return exl3_tile_specialized<Rate ? Rate : 8, 4>(ring, lane);
    return exl3_tile(ring, lane, rate, true);
}

inline float2 exl3_dot_value(half2x4 w, float4 v, float2 acc) {
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j)
        acc = metal::fma(float2(v[j]), float2(w[0][j], w[1][j]), acc);
    return acc;
}

inline float4 exl3_dot_input(threadgroup const float* x) {
    return float4(x[0], x[1], x[8], x[9]);
}

inline float2 exl3_dot(half2x4 w, threadgroup const float* x, float2 acc) {
    return exl3_dot_value(w, exl3_dot_input(x), acc);
}

inline void exl3_publish(float2 v, threadgroup float* out, uint lane) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    if ((lane & 3u) == 0u) {
        out[lane >> 2u] = v.x;
        out[(lane >> 2u) + 8u] = v.y;
    }
}

inline float4 exl3_had128(float4 x, uint lane) {
    for (uint step = 1u; step < 32u; step <<= 1u) {
        const float4 peer = simd_shuffle_xor(x, step);
        x = (lane & step) == 0u ? x + peer : peer - x;
    }
    const float4 a(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    return float4(a.xy + a.zw, a.xy - a.zw) * 0.08838834764831844f;
}

template <typename P>
inline float4 exl3_load128(P x, uint lane) {
    return float4(x[lane], x[lane + 32u], x[lane + 64u], x[lane + 96u]);
}

inline void exl3_input_rotate(device const ushort* x, device const uchar* weights, Exl3Matrix m,
                              threadgroup float* dst, uint block, uint lane) {
    float4 v;
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = block + lane + j * 32u;
        v[j] = exl3_from_bf16(x[c]) * exl3_meta(weights, m.suh, m.formats & 3u, c);
    }
    v = exl3_had128(v, lane);
    for (uint j = 0u; j < 4u; ++j) dst[lane + j * 32u] = v[j];
}

// Mirrors Matrix.alignedF16Layout on the host. Rate is independent of
// the metadata layout; optional scale/bias semantics stay generic.
inline bool exl3_aligned_f16(Exl3Matrix m) {
    return m.formats == 0u && m.bias == 0xffffffffu &&
        (m.trellis & 3u) == 0u && ((m.suh | m.svh | m.scale) & 1u) == 0u;
}

inline device const half* exl3_half_at(device const uchar* weights, uint offset) {
    return reinterpret_cast<device const half*>(weights + offset);
}

template <bool Aligned>
inline float4 exl3_load128_f16(device const uchar* p, uint lane) {
    if (Aligned) return exl3_load128(reinterpret_cast<device const half*>(p), lane);
    p += lane * 2u;
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const ushort u = ushort(uint(p[j * 64u]) | (uint(p[j * 64u + 1u]) << 8u));
        v[j] = float(as_type<half>(u));
    }
    return v;
}

inline void exl3_rotate_f16(device const ushort* x, device const half* suh,
                             threadgroup float* dst, uint block, uint lane) {
    const float4 v = exl3_had128(float4(exl3_from_bf16(x[block + lane]),
        exl3_from_bf16(x[block + lane + 32u]), exl3_from_bf16(x[block + lane + 64u]),
        exl3_from_bf16(x[block + lane + 96u])) * float4(exl3_load128(suh + block, lane)), lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) dst[lane + j * 32u] = v[j];
}

template <uint Rate, uint K, uint N, uint Parts>
inline void exl3_project_f16(device const ushort* x, device const uchar* weights, Exl3Matrix m,
                             device ushort* y, threadgroup float* scratch, uint group, uint sg, uint lane) {
    constexpr uint groups = 16u, tile_groups = groups / Parts, strips = 8u / tile_groups;
    constexpr uint blocks = K / 128u, chunk = K / Parts;
    constexpr uint bytes = Rate * 16u, stride = N / 16u * bytes;
    const uint part = sg / tile_groups, tile = sg % tile_groups;
    const uint base = group * 128u;
    device const half* suh = exl3_half_at(weights, m.suh);
    for (uint b = sg; b < blocks; b += groups) exl3_rotate_f16(x, suh, scratch + b * 128u, b * 128u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar* ring = weights + m.trellis + (part * (chunk / 16u)) * stride + (base / 16u + tile) * bytes;
    threadgroup const float* xp = scratch + part * chunk + 2u * (lane & 3u);
    float2 acc[strips];
    #pragma unroll
    for (uint s = 0u; s < strips; ++s) acc[s] = float2(0.0f);
    for (uint k = 0u; k < chunk / 16u; ++k, ring += stride, xp += 16u) {
        const float4 v = exl3_dot_input(xp);
        #pragma unroll
        for (uint s = 0u; s < strips; ++s)
            acc[s] = exl3_dot_value(exl3_tile_specialized<Rate, 4>(ring + s * tile_groups * bytes, lane), v, acc[s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0u; s < strips; ++s)
        exl3_publish(acc[s], scratch + part * 128u + (tile + s * tile_groups) * 16u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v(0.0f);
        #pragma unroll
        for (uint pi = 0u; pi < Parts; ++pi) v += exl3_load128(scratch + pi * 128u, lane);
        v = exl3_had128(v, lane);
        device const half* svh = exl3_half_at(weights, m.svh);
        device const half* scale = exl3_half_at(weights, m.scale);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + lane + j * 32u;
            y[c] = exl3_to_bf16((v[j] * float(svh[c])) * float(scale[c]));
        }
    }
}

template <uint Rate>
inline bool exl3_project_f16_shape(device const ushort* x, device const uchar* weights,
    Exl3ProjectionParams p, device ushort* y, threadgroup float* scratch, uint group, uint sg, uint lane) {
    const Exl3Matrix m = p.matrix;
    if (p.k == 2048u) {
        switch (p.n) {
            case 512u: exl3_project_f16<Rate, 2048, 512, 8>(x, weights, m, y, scratch, group, sg, lane); return true;
            case 4096u: exl3_project_f16<Rate, 2048, 4096, 8>(x, weights, m, y, scratch, group, sg, lane); return true;
            case 8192u: exl3_project_f16<Rate, 2048, 8192, 8>(x, weights, m, y, scratch, group, sg, lane); return true;
        }
    } else if (p.n == 2048u) {
        if (p.k == 512u) {
            exl3_project_f16<Rate, 512, 2048, 4>(x, weights, m, y, scratch, group, sg, lane);
            return true;
        }
        if (p.k == 4096u) {
            exl3_project_f16<Rate, 4096, 2048, 4>(x, weights, m, y, scratch, group, sg, lane);
            return true;
        }
    }
    return false;
}

inline void exl3_project_row(device const ushort* x, device const uchar* weights,
                             Exl3ProjectionParams p, device ushort* y, threadgroup float* scratch,
                             uint group, uint sg, uint lane) {
    const Exl3Matrix m = p.matrix;
    if (exl3_aligned_f16(m)) {
        if (m.rate_x2 == 8u && exl3_project_f16_shape<8>(x, weights, p, y, scratch, group, sg, lane)) return;
        if (m.rate_x2 == 10u && exl3_project_f16_shape<10>(x, weights, p, y, scratch, group, sg, lane)) return;
    }
    const uint base = group * 128u;
    const uint groups = p.k >= 512u ? 16u : 8u;
    // Use the reference M=1 K-partition order, including its 4-way split for
    // medium rectangular shapes, but finish the reduction in this group.
    const bool reference_split = p.k >= 1024u && p.k <= 4096u && p.n >= 1024u && p.n < 4096u;
    const uint parts = p.k >= 1024u && !reference_split ? 8u : p.k >= 512u ? 4u : 1u;
    const uint tile_groups = groups / parts;
    const uint strips = 8u / tile_groups;
    const uint part = sg / tile_groups, tile = sg % tile_groups;
    const uint blocks = p.k / 128u;
    const uint part_blocks = (blocks + parts - 1u) / parts;
    const uint chunk_blocks = min(part_blocks, 32u / parts);
    const uint chunk = chunk_blocks * 128u;
    const uint begin = blocks * part / parts, end = blocks * (part + 1u) / parts;
    const uint bytes = m.rate_x2 * 16u;
    const uint stride = (p.n / 16u) * bytes;
    const bool aligned = (m.trellis & 3u) == 0u;
    device const uchar* packed = weights + m.trellis;
    float2 acc[4] = { float2(0), float2(0), float2(0), float2(0) };
    for (uint start = 0u; start < part_blocks; start += chunk_blocks) {
        for (uint i = sg; i < parts * chunk_blocks; i += groups) {
            const uint pi = i / chunk_blocks;
            const uint block = blocks * pi / parts + start + i % chunk_blocks;
            if (block < blocks * (pi + 1u) / parts)
                exl3_input_rotate(x, weights, m, scratch + i * 128u, block * 128u, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k0 = (begin + start) * 8u;
        const uint k1 = min(end, begin + start + chunk_blocks) * 8u;
        for (uint k = k0; k < k1; ++k) {
            const uint r = part * chunk + (k - k0) * 16u + 2u * (lane & 3u);
            for (uint s = 0u; s < strips; ++s) {
                const uint t = base / 16u + tile + s * tile_groups;
                acc[s] = exl3_dot(exl3_tile(packed + k * stride + t * bytes, lane, m.rate_x2, aligned),
                                  scratch + r, acc[s]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint s = 0u; s < strips; ++s)
        exl3_publish(acc[s], scratch + part * 128u + (tile + s * tile_groups) * 16u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v(0.0f);
        for (uint pi = 0u; pi < parts; ++pi) v += exl3_load128(scratch + pi * 128u, lane);
        v = exl3_had128(v, lane);
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + lane + j * 32u;
            y[c] = exl3_to_bf16(exl3_epilogue(v[j], weights, m, c));
        }
    }
}

kernel void exl3_project(
    device const ushort* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    constant Exl3ProjectionParams& p [[buffer(2)]], device ushort* y [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[4096];
    exl3_project_row(x, weights, p, y, scratch, group, sg, lane);
}

// Two independently rotated prompt rows share the ring decode and weight
// traffic. Carry the original M=1 partials and epilogue order for each row.
template <uint Rate, uint N>
inline void exl3_project_pair(device const ushort* x, device const uchar* weights,
                              Exl3Matrix m, device ushort* y, uint row_stride,
                              threadgroup float* scratch, uint group, uint sg, uint lane) {
    constexpr uint K = 2048u, Parts = 8u, Strips = 4u, Bytes = Rate * 16u, Stride = N * Rate;
    const uint part = sg / 2u, tile = sg % 2u;
    const uint base = group * 128u;
    device const half* suh = exl3_half_at(weights, m.suh);
    exl3_rotate_f16(x, suh, scratch + sg * 128u, sg * 128u, lane);
    exl3_rotate_f16(x + K, suh, scratch + K + sg * 128u, sg * 128u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar* ring = weights + m.trellis + part * 16u * Stride + (base / 16u + tile) * Bytes;
    threadgroup const float* xp = scratch + part * 256u + 2u * (lane & 3u);
    float2 a[Strips], b[Strips];
    #pragma unroll
    for (uint s = 0u; s < Strips; ++s) { a[s] = float2(0); b[s] = float2(0); }
    for (uint k = 0u; k < 16u; ++k, ring += Stride, xp += 16u) {
        const float4 v0 = exl3_dot_input(xp), v1 = exl3_dot_input(xp + K);
        #pragma unroll
        for (uint s = 0u; s < Strips; ++s) {
            const half2x4 w = exl3_tile_specialized<Rate, 4>(ring + s * 2u * Bytes, lane);
            a[s] = exl3_dot_value(w, v0, a[s]);
            b[s] = exl3_dot_value(w, v1, b[s]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint s = 0u; s < Strips; ++s) {
        const uint col = part * 128u + (tile + s * 2u) * 16u;
        exl3_publish(a[s], scratch + col, lane);
        exl3_publish(b[s], scratch + K + col, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        float4 v(0.0f);
        #pragma unroll
        for (uint p = 0u; p < Parts; ++p) v += exl3_load128(scratch + sg * K + p * 128u, lane);
        v = exl3_had128(v, lane);
        device const half* svh = exl3_half_at(weights, m.svh);
        device const half* scale = exl3_half_at(weights, m.scale);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + lane + j * 32u;
            y[sg * row_stride + c] = exl3_to_bf16((v[j] * float(svh[c])) * float(scale[c]));
        }
    }
}

template <uint Rate>
inline bool exl3_project_pair_shape(device const ushort* x, device const uchar* weights,
    Exl3ProjectionParams p, device ushort* y, uint row_stride, threadgroup float* scratch, uint tile, uint sg, uint lane) {
    switch (p.n) {
        case 512u: exl3_project_pair<Rate, 512>(x, weights, p.matrix, y, row_stride, scratch, tile, sg, lane); return true;
        case 4096u: exl3_project_pair<Rate, 4096>(x, weights, p.matrix, y, row_stride, scratch, tile, sg, lane); return true;
        case 8192u: exl3_project_pair<Rate, 8192>(x, weights, p.matrix, y, row_stride, scratch, tile, sg, lane); return true;
        default: return false;
    }
}

kernel void exl3_project_group(
    device const ushort* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    constant Exl3ProjectionGroup& g [[buffer(2)]], device ushort* y [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y * 2u;
    const bool paired = row + 1u < g.rows;
    const uint col = group.x * 128u;
    uint i = 0, start = 0;
    while (i + 1u < g.count && col >= start + g.projections[i].n) start += g.projections[i++].n;
    const Exl3ProjectionParams p = g.projections[i];
    const uint tile = (col - start) / 128u;
    x += row * g.input_width;
    y += row * g.output_width + start;
    threadgroup float scratch[4096];
    if (paired && p.k == 2048u && exl3_aligned_f16(p.matrix)) {
        if (p.matrix.rate_x2 == 8u && exl3_project_pair_shape<8>(x, weights, p, y, g.output_width, scratch, tile, sg, lane)) return;
        if (p.matrix.rate_x2 == 10u && exl3_project_pair_shape<10>(x, weights, p, y, g.output_width, scratch, tile, sg, lane)) return;
    }
    exl3_project_row(x, weights, p, y, scratch, tile, sg, lane);
    if (paired) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        exl3_project_row(x + g.input_width, weights, p, y + g.output_width, scratch, tile, sg, lane);
    }
}

// Rotate each common dense attention input once, rather than once per
// 128-column output tile. Matrix-specific signs keep the original EXL3 math.
kernel void exl3_dense_input_had(
    device const ushort* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device float* rotated [[buffer(2)]], constant Exl3ProjectionGroup& g [[buffer(3)]],
    uint3 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint block = at.x * 128u, row = at.y, proj = at.z;
    x += row * 2048u + block;
    device const half* suh = exl3_half_at(weights, g.projections[proj].matrix.suh) + block;
    const float4 v = exl3_had128(float4(exl3_from_bf16(x[lane]), exl3_from_bf16(x[lane + 32u]),
        exl3_from_bf16(x[lane + 64u]), exl3_from_bf16(x[lane + 96u])) * float4(exl3_load128(suh, lane)), lane);
    rotated += (proj * g.rows + row) * 2048u + block;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) rotated[lane + j * 32u] = v[j];
}

template <uint Rate>
inline void exl3_dense_from_had(device const float* rotated, device const uchar* weights,
                                Exl3ProjectionParams p, device ushort* y, uint stride_y, uint active,
                                threadgroup float* scratch, uint block, uint sg, uint lane) {
    constexpr uint k = 2048u, parts = 8u, M = 4u;
    const Exl3Matrix m = p.matrix;
    const uint rate = Rate ? Rate : m.rate_x2, bytes = rate * 16u, stride = p.n * rate;
    const uint part = sg / 2u, tile = sg % 2u, base = block * 128u;
    device const uchar* ring = weights + m.trellis + part * 16u * stride + (base / 16u + tile) * bytes;
    device const float* at = rotated + part * 256u + 2u * (lane & 3u);
    float2 acc[M][4] = {};
    for (uint j = 0u; j < 16u; ++j, ring += stride, at += 16u) {
        float4 v[M];
        #pragma unroll
        for (uint r = 0u; r < M; ++r) if (r < active) {
            device const float* xp = at + r * k;
            v[r] = float4(xp[0], xp[1], xp[8], xp[9]);
        }
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const half2x4 w = exl3_aligned_tile<Rate>(ring + s * 2u * bytes, lane, rate);
            #pragma unroll
            for (uint r = 0u; r < M; ++r) if (r < active) acc[r][s] = exl3_dot_value(w, v[r], acc[r][s]);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < M; ++r) if (r < active) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) exl3_publish(acc[r][s], scratch + r * 1024u + part * 128u + (tile + s * 2u) * 16u, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < active) {
        float4 v(0.0f);
        #pragma unroll
        for (uint p = 0u; p < parts; ++p) v += exl3_load128(scratch + sg * 1024u + p * 128u, lane);
        v = exl3_had128(v, lane);
        device const half* svh = exl3_half_at(weights, m.svh);
        device const half* scale = exl3_half_at(weights, m.scale);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint i = base + lane + j * 32u;
            y[sg * stride_y + i] = exl3_to_bf16((v[j] * float(svh[i])) * float(scale[i]));
        }
    }
}

kernel void exl3_dense_input_dot(
    device const float* rotated [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant Exl3ProjectionGroup& g [[buffer(3)]],
    uint2 at [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col = at.x * 128u, row = at.y * 4u;
    uint i = 0u, start = 0u;
    while (i + 1u < g.count && col >= start + g.projections[i].n) start += g.projections[i++].n;
    const Exl3ProjectionParams p = g.projections[i];
    const uint block = (col - start) / 128u;
    rotated += (i * g.rows + row) * 2048u;
    y += row * g.output_width + start;
    threadgroup float scratch[4096];
    const uint active = min(4u, g.rows - row);
    switch (p.matrix.rate_x2) {
        case 8u: return exl3_dense_from_had<8>(rotated, weights, p, y, g.output_width, active, scratch, block, sg, lane);
        case 10u: return exl3_dense_from_had<10>(rotated, weights, p, y, g.output_width, active, scratch, block, sg, lane);
        default: return exl3_dense_from_had<0>(rotated, weights, p, y, g.output_width, active, scratch, block, sg, lane);
    }
}

template <uint Rate, uint Alignment, uint N = 0, uint Count = 0>
inline float2 exl3_dot_range(device const uchar* packed, threadgroup const float* x,
                              uint t, uint n, uint k0, uint count, uint lane, uint rate, float2 acc) {
    const uint bytes = (Rate ? Rate : rate) * 16u;
    const uint stride = (N ? N : n) / 16u * bytes;
    device const uchar* ring = packed + k0 * stride + t * bytes;
    x += 2u * (lane & 3u);
    #pragma clang loop unroll_count(2)
    for (uint k = 0u; k < (Count ? Count : count); ++k, ring += stride, x += 16u) {
        const half2x4 w = Rate ? exl3_tile_specialized<(Rate ? Rate : 2), Alignment>(ring, lane)
                              : exl3_tile(ring, lane, rate, Alignment == 4u);
        acc = exl3_dot(w, x, acc);
    }
    return acc;
}

template <uint N, uint Count>
inline float2 exl3_aligned_dot(device const uchar* packed, threadgroup const float* x,
    uint t, uint k0, uint lane, uint rate) {
    switch (rate) {
        case 8u: return exl3_dot_range<8, 4, N, Count>(packed, x, t, N, k0, Count, lane, rate, float2(0));
        case 10u: return exl3_dot_range<10, 4, N, Count>(packed, x, t, N, k0, Count, lane, rate, float2(0));
        default: return exl3_dot_range<0, 4, N, Count>(packed, x, t, N, k0, Count, lane, rate, float2(0));
    }
}

// Give each K slice its own threadgroup for the narrow 2048-column outputs.
// This keeps the original four K slices and FMA order but allows 64
// threadgroups (rather than 16) to execute the trellis dots concurrently.
kernel void exl3_out_dot(
    device const ushort* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device float* dots [[buffer(2)]], constant Exl3ProjectionParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint chunk = 1024u;
    const uint start = group.y * chunk, block = sg * 128u;
    threadgroup float rotated[chunk];
    exl3_rotate_f16(x, exl3_half_at(weights, p.matrix.suh), rotated + block, start + block, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = group.x * 8u + sg;
    float2 v = exl3_aligned_dot<2048, chunk / 16u>(weights + p.matrix.trellis, rotated, t,
        start / 16u, lane, p.matrix.rate_x2);
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    if ((lane & 3u) == 0u) {
        device float* dst = dots + group.y * 2048u + t * 16u + (lane >> 2u);
        dst[0] = v.x;
        dst[8] = v.y;
    }
}

// Same slice layout as exl3_out_dot, but share the trellis load and decode
// across two rows. All reductions remain independent and in M=1 order.
struct Exl3OutRows { Exl3ProjectionParams proj; uint rows; };

template <uint Rate>
inline void exl3_out_pair_acc(device const uchar* packed, threadgroup const float (*rotated)[1024],
    uint start, uint t, uint lane, uint rate, bool paired, thread float2& a, thread float2& b) {
    const uint bytes = (Rate ? Rate : rate) * 16u, stride = 2048u / 16u * bytes;
    device const uchar* ring = packed + start / 16u * stride + t * bytes;
    #pragma clang loop unroll_count(2)
    for (uint j = 0u; j < 1024u / 16u; ++j, ring += stride) {
        const uint col = j * 16u + 2u * (lane & 3u);
        const half2x4 w = exl3_aligned_tile<Rate>(ring, lane, rate);
        a = exl3_dot(w, rotated[0] + col, a);
        if (paired) b = exl3_dot(w, rotated[1] + col, b);
    }
}

kernel void exl3_out_pair_dot(
    device const ushort* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device float* dots [[buffer(2)]], constant Exl3OutRows& cfg [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint chunk = 1024u, k = 4096u, n = 2048u;
    const uint row = group.z * 2u, part = group.y, start = part * chunk, block = sg * 128u;
    const bool paired = row + 1u < cfg.rows;
    const Exl3ProjectionParams p = cfg.proj;
    threadgroup float rotated[2][chunk];
    device const half* suh = exl3_half_at(weights, p.matrix.suh);
    exl3_rotate_f16(x + row * k, suh, rotated[0] + block, start + block, lane);
    if (paired) exl3_rotate_f16(x + (row + 1u) * k, suh, rotated[1] + block, start + block, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = group.x * 8u + sg;
    device const uchar* packed = weights + p.matrix.trellis;
    const uint rate = p.matrix.rate_x2;
    float2 a(0.0f), b(0.0f);
    switch (rate) {
        case 8u: exl3_out_pair_acc<8>(packed, rotated, start, t, lane, rate, paired, a, b); break;
        case 10u: exl3_out_pair_acc<10>(packed, rotated, start, t, lane, rate, paired, a, b); break;
        default: exl3_out_pair_acc<0>(packed, rotated, start, t, lane, rate, paired, a, b); break;
    }
    a += simd_shuffle_xor(a, 1u);
    a += simd_shuffle_xor(a, 2u);
    if (paired) {
        b += simd_shuffle_xor(b, 1u);
        b += simd_shuffle_xor(b, 2u);
    }
    if ((lane & 3u) == 0u) {
        device float* dst = dots + (row * 4u + part) * n + t * 16u + (lane >> 2u);
        dst[0] = a.x;
        dst[8] = a.y;
        if (paired) { dst[4u * n] = b.x; dst[4u * n + 8u] = b.y; }
    }
}

kernel void exl3_out_finish(
    device const float* dots [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant Exl3ProjectionParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint base = group.x * 128u;
    dots += group.y * 4u * 2048u;
    y += group.y * 2048u;
    float4 v(0.0f);
    #pragma unroll
    for (uint part = 0u; part < 4u; ++part)
        v += exl3_load128(dots + part * 2048u + base, lane);
    v = exl3_had128(v, lane);
    device const half* svh = exl3_half_at(weights, p.matrix.svh);
    device const half* scale = exl3_half_at(weights, p.matrix.scale);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + j * 32u;
        y[col] = exl3_to_bf16((v[j] * float(svh[col])) * float(scale[col]));
    }
}

template <uint Alignment, uint N, uint Count>
inline float2 exl3_routed_rate(device const uchar* packed, threadgroup const float* x,
                               uint t, uint n, uint k0, uint count, uint lane, uint rate, float2 acc) {
    // Real expert rates vary by GPU-selected ID, but never within a group.
    switch (rate) {
        case 3u: return exl3_dot_range<3, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 4u: return exl3_dot_range<4, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 5u: return exl3_dot_range<5, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 6u: return exl3_dot_range<6, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 7u: return exl3_dot_range<7, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 8u: return exl3_dot_range<8, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 10u: return exl3_dot_range<10, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        case 12u: return exl3_dot_range<12, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
        default: return exl3_dot_range<0, Alignment, N, Count>(packed, x, t, n, k0, count, lane, rate, acc);
    }
}

template <uint N = 0, uint Count = 0>
inline float2 exl3_routed_dot(device const uchar* weights, Exl3Matrix m, threadgroup const float* x,
                              uint t, uint n, uint k0, uint count, uint lane, float2 acc) {
    device const uchar* packed = weights + m.trellis;
    switch (m.trellis & 3u) {
        case 0u: return exl3_routed_rate<4, N, Count>(packed, x, t, n, k0, count, lane, m.rate_x2, acc);
        case 2u: return exl3_routed_rate<2, N, Count>(packed, x, t, n, k0, count, lane, m.rate_x2, acc);
        default: return exl3_routed_rate<1, N, Count>(packed, x, t, n, k0, count, lane, m.rate_x2, acc);
    }
}

// Fixed-shape two-pass Qwen4 shared expert; see SharedParams in exl3.zig.
// This sigmoid intentionally rounds *each operator*, as in the unfused
// native qwen4_swiglu(round_silu=1) and qwen4_shared_gate kernels.
inline float exl3_shared_sigmoid(float x) {
    const float e = exl3_round(precise::exp(abs(x)));
    const float n = exl3_round(1.0f / exl3_round(1.0f + e));
    return x < 0.0f ? n : exl3_round(1.0f - n);
}

// Below 2^-9, exp(abs(x)) rounds to BF16 1. At and above 127.5 it
// overflows FP32. Therefore clamping finite or infinite magnitudes to
// [0x3b00, 0x42ff] leaves this exact BF16 sigmoid unchanged. Index NaN
// payloads separately so the original expression handles all bit patterns.
constant constexpr uint exl3_sig_lo = 0x3b00u;
constant constexpr uint exl3_sig_bins = 2048u;
constant constexpr uint exl3_sig_stride = 2304u;
inline float exl3_shared_decode_sigmoid(device const ushort* table, ushort bits) {
    const uint mag = bits & 0x7fffu;
    const uint i = mag > 0x7f80u ? exl3_sig_bins + mag - 0x7f81u
        : clamp(mag, exl3_sig_lo, exl3_sig_lo + exl3_sig_bins - 1u) - exl3_sig_lo;
    return exl3_from_bf16(table[i + (bits >> 15u) * exl3_sig_stride]);
}

template <uint groups>
inline void exl3_shared_dot_impl(device const ushort* x, device const uchar* weights,
    constant Exl3SharedParams& p, device const ushort* logit_weight, device float* dots,
    threadgroup float* rotated, uint2 at, uint sg, uint lane) {
    constexpr uint k = 2048u, i = 512u, parts = 8u;
    constexpr uint per_part = 2u * i / (groups * 16u), scalar_at = parts * 2u * i;
    const uint group = at.x;
    x += at.y * k;
    dots += at.y * (scalar_at + 1u);
    if (group == parts * per_part) {
        if (sg != 0u) return;
        float dot = 0.0f;
        for (uint j = 4u * lane; j < k; j += 128u) {
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z)
                dot = metal::fma(exl3_from_bf16(x[j + z]), exl3_from_bf16(logit_weight[j + z]), dot);
        }
        #pragma unroll
        for (ushort hop = 16u; hop; hop >>= 1u) dot += simd_shuffle_down(dot, hop);
        if (lane == 0u) dots[scalar_at] = exl3_shared_sigmoid(exl3_round(dot));
        return;
    }
    const uint part = group / per_part;
    const uint t = group % per_part * groups + sg;
    const Exl3Matrix m = t < i / 16u ? p.gate : p.up;
    constexpr uint blocks = k / (128u * parts);
    const uint first = part * blocks;
    if (sg < blocks)
        exl3_rotate_f16(x, exl3_half_at(weights, m.suh), rotated + sg * 128u, (first + sg) * 128u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 v = exl3_aligned_dot<i, blocks * 8u>(weights + m.trellis, rotated, t % (i / 16u),
        first * 8u, lane, m.rate_x2);
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    if ((lane & 3u) == 0u) {
        device float* dst = dots + part * 2u * i + t * 16u + (lane >> 2u);
        dst[0] = v.x;
        dst[8] = v.y;
    }
}

kernel void exl3_shared_dot(
    device const ushort* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]],
    device const ushort* logit_weight [[buffer(3)]],
    device float* dots [[buffer(4)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float rotated[256];
    exl3_shared_dot_impl<4>(x, weights, p, logit_weight, dots, rotated, at, sg, lane);
}

// 8 SIMDgroups share each sign/Had128 pair; keep the same eight K slices
// and the same scalar gate dot/reduction as the four-group entrypoint.
kernel void exl3_shared_decode_dot(
    device const ushort* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]],
    device const ushort* logit_weight [[buffer(3)]],
    device float* dots [[buffer(4)]],
    device ushort* table [[buffer(5)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint dot_groups = 8u * (2u * 512u / (8u * 16u)) + 1u;
    // The first shared dot dispatch of a B=1 step has extra groups to
    // generate the table on the same GPU. No additional dispatch or wait.
    if (at.x >= dot_groups) {
        const uint idx = (at.x - dot_groups) * 256u + tid;
        const uint local = idx % exl3_sig_stride;
        if (local < exl3_sig_bins + 127u) {
            const uint mag = local < exl3_sig_bins ? exl3_sig_lo + local : 0x7f81u + local - exl3_sig_bins;
            const ushort bits = ushort(mag + (idx / exl3_sig_stride) * 0x8000u);
            table[idx] = exl3_to_bf16(exl3_shared_sigmoid(exl3_from_bf16(bits)));
        }
        return;
    }
    threadgroup float rotated[256];
    exl3_shared_dot_impl<8>(x, weights, p, logit_weight, dots, rotated, at, sg, lane);
}

// Shared down uses two 16-column tiles per SIMDgroup, reusing them across
// rows when running batched prefill.
template <uint Rate, uint Rows>
inline void exl3_shared_down_acc(device const uchar* packed, threadgroup const float (*x)[512],
    uint part, uint tile, uint lane, uint rate, thread float2 (&low)[Rows], thread float2 (&high)[Rows]) {
    constexpr uint k = 2048u, chunk = 128u, tile_groups = 4u;
    const uint bytes = (Rate ? Rate : rate) * 16u, stride = k / 16u * bytes;
    device const uchar* ring = packed + part * (chunk / 16u) * stride + tile * bytes;
    const uint col = part * chunk + 2u * (lane & 3u);
    #pragma unroll
    for (uint j = 0u; j < chunk / 16u; ++j, ring += stride) {
        const half2x4 wl = exl3_aligned_tile<Rate>(ring, lane, rate);
        const half2x4 wh = exl3_aligned_tile<Rate>(ring + tile_groups * bytes, lane, rate);
        #pragma unroll
        for (uint r = 0u; r < Rows; ++r) {
            const float4 v = exl3_dot_input(x[r] + col + j * 16u);
            low[r] = exl3_dot_value(wl, v, low[r]);
            high[r] = exl3_dot_value(wh, v, high[r]);
        }
    }
}

template <uint Rows>
inline void exl3_shared_down_acc_rate(device const uchar* packed, threadgroup const float (*x)[512],
    uint part, uint tile, uint lane, uint rate, thread float2 (&low)[Rows], thread float2 (&high)[Rows]) {
    switch (rate) {
        case 8u: return exl3_shared_down_acc<8>(packed, x, part, tile, lane, rate, low, high);
        case 10u: return exl3_shared_down_acc<10>(packed, x, part, tile, lane, rate, low, high);
        default: return exl3_shared_down_acc<0>(packed, x, part, tile, lane, rate, low, high);
    }
}

template <bool Lookup>
inline void exl3_shared_down_impl(device const float* dots, device const uchar* weights,
    constant Exl3SharedParams& p, device float* y, device const ushort* table,
    threadgroup float (*rows)[512], uint2 group, uint sg, uint lane) {
    constexpr uint k = 2048u, i = 512u, gate_parts = 8u, parts = 4u, tile_groups = 4u;
    threadgroup float* scratch = rows[0];
    const uint base = group.x * 128u;
    dots += group.y * (gate_parts * 2u * i + 1u);
    y += group.y * k;
    const Exl3Matrix down = p.down;
    if (sg < i / 128u) {
        const uint block = sg * 128u;
        float4 a(0.0f), b(0.0f);
        #pragma unroll
        for (uint part = 0u; part < gate_parts; ++part) {
            a += exl3_load128(dots + part * 2u * i + block, lane);
            b += exl3_load128(dots + part * 2u * i + i + block, lane);
        }
        a = exl3_had128(a, lane);
        b = exl3_had128(b, lane);
        const float4 gs = exl3_load128(exl3_half_at(weights, p.gate.svh) + block, lane);
        const float4 us = exl3_load128(exl3_half_at(weights, p.up.svh) + block, lane);
        const float4 gm = exl3_load128(exl3_half_at(weights, p.gate.scale) + block, lane);
        const float4 um = exl3_load128(exl3_half_at(weights, p.up.scale) + block, lane);
        const float4 signs = exl3_load128(exl3_half_at(weights, down.suh) + block, lane);
        float4 v;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const ushort gbits = exl3_to_bf16((a[j] * gs[j]) * gm[j]);
            const float g = exl3_from_bf16(gbits);
            const float u = exl3_round((b[j] * us[j]) * um[j]);
            const float prob = Lookup ? exl3_shared_decode_sigmoid(table, gbits) : exl3_shared_sigmoid(g);
            const float silu = exl3_round(g * prob);
            v[j] = exl3_round(silu * u) * signs[j];
        }
        v = exl3_had128(v, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) scratch[block + lane + j * 32u] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint part = sg / tile_groups, t = sg % tile_groups;
    float2 low[1] = {}, high[1] = {};
    exl3_shared_down_acc_rate(weights + down.trellis, rows, part, base / 16u + t, lane, down.rate_x2, low, high);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exl3_publish(low[0], scratch + part * 128u + t * 16u, lane);
    exl3_publish(high[0], scratch + part * 128u + (t + tile_groups) * 16u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v(0.0f);
        #pragma unroll
        for (uint j = 0u; j < parts; ++j) v += exl3_load128(scratch + j * 128u, lane);
        v = exl3_had128(v, lane);
        const float4 vs = exl3_load128(exl3_half_at(weights, down.svh) + base, lane);
        const float4 vm = exl3_load128(exl3_half_at(weights, down.scale) + base, lane);
        const float w = dots[gate_parts * 2u * i];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            y[base + lane + j * 32u] = exl3_round((v[j] * vs[j]) * vm[j]) * w;
    }
}

kernel void exl3_shared_down(
    device const float* dots [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]], device float* y [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[1][512];
    exl3_shared_down_impl<false>(dots, weights, p, y, nullptr, scratch, group, sg, lane);
}

kernel void exl3_shared_decode_down(
    device const float* dots [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]], device float* y [[buffer(3)]],
    device const ushort* table [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[1][512];
    exl3_shared_down_impl<true>(dots, weights, p, y, table, scratch, group, sg, lane);
}

// Batched shared expert. Each SIMD group advances independent per-row dot
// chains with the same decoded trellis tile, keeping the K slices, FMA order,
// reductions and BF16 round points of the single-row kernels above.
// Matches shared_rows_per_group in encodeRowsMoe; the dot/output layout is
// still row-major, including the scalar sigmoid at the end of each dot row.
constant constexpr uint exl3_shared_rows = 4u;

template <uint Rate, uint Chunk>
inline void exl3_shared_rows_acc(device const uchar* packed, threadgroup const float (*rotated)[Chunk],
    uint first, uint t, uint lane, uint rate, thread float2 (&v)[exl3_shared_rows]) {
    const uint bytes = (Rate ? Rate : rate) * 16u, stride = 512u / 16u * bytes;
    device const uchar* ring = packed + first * 8u * stride + t * bytes;
    #pragma clang loop unroll_count(2)
    for (uint j = 0u; j < Chunk / 16u; ++j, ring += stride) {
        const half2x4 w = exl3_aligned_tile<Rate>(ring, lane, rate);
        const uint col = j * 16u + 2u * (lane & 3u);
        #pragma unroll
        for (uint r = 0u; r < exl3_shared_rows; ++r) v[r] = exl3_dot(w, rotated[r] + col, v[r]);
    }
}

kernel void exl3_shared_rows_dot(
    device const ushort* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]],
    device const ushort* logit_weight [[buffer(3)]],
    device float* dots [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, parts = 8u, groups = 4u;
    constexpr uint per_part = 2u * i / (groups * 16u), scalar_at = parts * 2u * i;
    constexpr uint blocks = k / (128u * parts), chunk = blocks * 128u;
    const uint row = at.y * exl3_shared_rows;
    const uint live = min(rows - row, exl3_shared_rows);
    x += row * k;
    dots += row * (scalar_at + 1u);
    if (at.x == parts * per_part) {
        if (sg >= live) return;
        x += sg * k;
        float dot = 0.0f;
        for (uint j = 4u * lane; j < k; j += 128u) {
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z)
                dot = metal::fma(exl3_from_bf16(x[j + z]), exl3_from_bf16(logit_weight[j + z]), dot);
        }
        #pragma unroll
        for (ushort hop = 16u; hop; hop >>= 1u) dot += simd_shuffle_down(dot, hop);
        if (lane == 0u) dots[sg * (scalar_at + 1u) + scalar_at] = exl3_shared_sigmoid(exl3_round(dot));
        return;
    }
    const uint part = at.x / per_part;
    const uint t = at.x % per_part * groups + sg;
    const Exl3Matrix m = t < i / 16u ? p.gate : p.up;
    const uint first = part * blocks;
    threadgroup float rotated[exl3_shared_rows][chunk];
    // Cooperate on row/block rotations before the weight-major dot loop.
    #pragma unroll
    for (uint s = sg; s < blocks * exl3_shared_rows; s += groups) {
        const uint r = s / blocks, b = s % blocks;
        if (r < live) {
            exl3_rotate_f16(x + r * k, exl3_half_at(weights, m.suh), rotated[r] + b * 128u, (first + b) * 128u, lane);
        } else {
            // Pad a short final group without reading rows outside the slab.
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) rotated[r][b * 128u + lane + j * 32u] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar* packed = weights + m.trellis;
    const uint tile = t % (i / 16u), rate = m.rate_x2;
    float2 v[exl3_shared_rows] = {};
    switch (rate) {
        case 8u: exl3_shared_rows_acc<8>(packed, rotated, first, tile, lane, rate, v); break;
        case 10u: exl3_shared_rows_acc<10>(packed, rotated, first, tile, lane, rate, v); break;
        default: exl3_shared_rows_acc<0>(packed, rotated, first, tile, lane, rate, v); break;
    }
    #pragma unroll
    for (uint r = 0u; r < exl3_shared_rows; ++r) {
        if (r >= live) break;
        v[r] += simd_shuffle_xor(v[r], 1u);
        v[r] += simd_shuffle_xor(v[r], 2u);
        if ((lane & 3u) == 0u) {
            device float* dst = dots + r * (scalar_at + 1u) + part * 2u * i + t * 16u + (lane >> 2u);
            dst[0] = v[r].x;
            dst[8] = v[r].y;
        }
    }
}

kernel void exl3_shared_rows_down(
    device const float* dots [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, gate_parts = 8u, parts = 4u, tile_groups = 4u;
    constexpr uint scalar_at = gate_parts * 2u * i, blocks = i / 128u;
    const uint row = group.y * exl3_shared_rows;
    const uint live = min(rows - row, exl3_shared_rows);
    const uint base = group.x * 128u;
    dots += row * (scalar_at + 1u);
    y += row * k;
    const Exl3Matrix down = p.down;
    threadgroup float scratch[exl3_shared_rows][i];
    if (sg < blocks * exl3_shared_rows) {
        const uint r = sg / blocks, block = (sg % blocks) * 128u;
        float4 v(0.0f);
        if (r < live) {
            device const float* row_dots = dots + r * (scalar_at + 1u);
            float4 a(0.0f), b(0.0f);
            #pragma unroll
            for (uint part = 0u; part < gate_parts; ++part) {
                a += exl3_load128(row_dots + part * 2u * i + block, lane);
                b += exl3_load128(row_dots + part * 2u * i + i + block, lane);
            }
            a = exl3_had128(a, lane);
            b = exl3_had128(b, lane);
            const float4 gs = exl3_load128(exl3_half_at(weights, p.gate.svh) + block, lane);
            const float4 us = exl3_load128(exl3_half_at(weights, p.up.svh) + block, lane);
            const float4 gm = exl3_load128(exl3_half_at(weights, p.gate.scale) + block, lane);
            const float4 um = exl3_load128(exl3_half_at(weights, p.up.scale) + block, lane);
            const float4 signs = exl3_load128(exl3_half_at(weights, down.suh) + block, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float g = exl3_round((a[j] * gs[j]) * gm[j]);
                const float u = exl3_round((b[j] * us[j]) * um[j]);
                const float silu = exl3_round(g * exl3_shared_sigmoid(g));
                v[j] = exl3_round(silu * u) * signs[j];
            }
            v = exl3_had128(v, lane);
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) scratch[r][block + lane + j * 32u] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint part = sg / tile_groups, t = sg % tile_groups;
    float2 low[exl3_shared_rows] = {}, high[exl3_shared_rows] = {};
    exl3_shared_down_acc_rate(weights + down.trellis, scratch, part, base / 16u + t, lane, down.rate_x2, low, high);
    // Reuse each row's input scratch for that row's four K-slice sums.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint r = 0u; r < exl3_shared_rows; ++r) {
        exl3_publish(low[r], scratch[r] + part * 128u + t * 16u, lane);
        exl3_publish(high[r], scratch[r] + part * 128u + (t + tile_groups) * 16u, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < live) {
        float4 v(0.0f);
        #pragma unroll
        for (uint j = 0u; j < parts; ++j) v += exl3_load128(scratch[sg] + j * 128u, lane);
        v = exl3_had128(v, lane);
        const float4 vs = exl3_load128(exl3_half_at(weights, down.svh) + base, lane);
        const float4 vm = exl3_load128(exl3_half_at(weights, down.scale) + base, lane);
        const float w = dots[sg * (scalar_at + 1u) + scalar_at];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            y[sg * k + base + lane + j * 32u] = exl3_round((v[j] * vs[j]) * vm[j]) * w;
    }
}

// Nano B=1: 2048 -> 512, eight routes, four original K slices.
// Keep the full reduction order but reserve only the live partition's SRAM.
// Multi-row dispatch uses exl3_moe_rows_* below.
kernel void exl3_moe_gate(
    device const ushort* x [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    constant Exl3MoeParams& p [[buffer(4)]],
    device float* dots [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = 1024u, parts = 4u;
    const uint route = group.y, part = group.z;
    const uint id = ids[route];
    if (id >= p.expert_count) return; // down skips these scratch rows
    const Exl3Matrix m = experts[id].gate_up;
    const uint t = group.x * 4u + sg;
    threadgroup float rotated[512];
    exl3_input_rotate(x, weights, m, rotated + sg * 128u, (part * 4u + sg) * 128u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 acc = exl3_routed_dot<width, 32>(weights, m, rotated, t, width, part * 32u, 32u, lane, float2(0.0f));
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    if ((lane & 3u) == 0u) {
        device float* dst = dots + (route * parts + part) * width + t * 16u + (lane >> 2u);
        dst[0] = acc.x;
        dst[8] = acc.y;
    }
}

inline bool exl3_has_f16_scale(Exl3Matrix m) {
    return m.formats == 0u && m.scale != 0xffffffffu && m.bias == 0xffffffffu;
}

template <bool Aligned>
inline float4 exl3_gate_f16(float4 gate, float4 up, device const uchar* weights,
    Exl3Expert e, uint i, uint block, uint lane) {
    const device uchar* svh = weights + e.gate_up.svh + block * 2u;
    const device uchar* scale = weights + e.gate_up.scale + block * 2u;
    gate = (gate * exl3_load128_f16<Aligned>(svh, lane)) * exl3_load128_f16<Aligned>(scale, lane);
    up = (up * exl3_load128_f16<Aligned>(svh + i * 2u, lane)) * exl3_load128_f16<Aligned>(scale + i * 2u, lane);
    const float4 signs = exl3_load128_f16<Aligned>(weights + e.down.suh + block * 2u, lane);
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float a = exl3_round(gate[j]);
        const float b = exl3_round(up[j]);
        const float silu = a / (1.0f + metal::exp(-a));
        v[j] = exl3_round(silu * b) * signs[j];
    }
    return v;
}

kernel void exl3_moe_down(
    device const float* dots [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    constant Exl3MoeParams& p [[buffer(4)]],
    device const float* router_weights [[buffer(5)]],
    device float* rows [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, parts = 4u;
    const uint route = group.y, base = group.x * 128u;
    const uint id = ids[route];
    device float* out = rows + route * k + base;
    if (id >= p.expert_count) {
        if (sg == 0u) for (uint j = 0u; j < 4u; ++j) out[lane + j * 32u] = 0.0f;
        return;
    }
    const Exl3Expert e = experts[id];
    device const float* raw = dots + route * parts * 2u * i;
    threadgroup float mid[i];
    threadgroup float scratch[128];
    // Four disjoint 128-wide groups build the intermediate, while all eight
    // SIMDgroups compute the down tile. SRAM is 2.5 KiB rather than 8.5 KiB.
    if (sg < i / 128u) {
        const uint block = sg * 128u;
        float4 gate = exl3_load128(raw + block, lane);
        float4 up = exl3_load128(raw + i + block, lane);
        #pragma unroll
        for (uint part = 1u; part < parts; ++part) {
            gate += exl3_load128(raw + part * 2u * i + block, lane);
            up += exl3_load128(raw + (part * 2u + 1u) * i + block, lane);
        }
        gate = exl3_had128(gate, lane);
        up = exl3_had128(up, lane);
        float4 v;
        const uint odd = (e.gate_up.svh & 1u) + (e.gate_up.scale & 1u) + (e.down.suh & 1u);
        // Nano tensors share the shard's alignment. Check once per SIMD
        // group and apply the same sign, scale, and BF16 round per element.
        if (exl3_has_f16_scale(e.gate_up) && (e.down.formats & 3u) == 0u && odd == 0u) {
            v = exl3_gate_f16<true>(gate, up, weights, e, i, block, lane);
        } else if (exl3_has_f16_scale(e.gate_up) && (e.down.formats & 3u) == 0u && odd == 3u) {
            v = exl3_gate_f16<false>(gate, up, weights, e, i, block, lane);
        } else for (uint j = 0u; j < 4u; ++j) {
            const uint c = block + lane + j * 32u;
            const float a = exl3_epilogue(gate[j], weights, e.gate_up, c);
            const float b = exl3_epilogue(up[j], weights, e.gate_up, i + c);
            const float silu = a / (1.0f + metal::exp(-a));
            v[j] = exl3_round(silu * b) * exl3_meta(weights, e.down.suh, e.down.formats & 3u, c);
        }
        v = exl3_had128(v, lane);
        for (uint j = 0u; j < 4u; ++j) mid[block + lane + j * 32u] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 acc = exl3_routed_dot<k, i / 16u>(weights, e.down, mid, base / 16u + sg, k, 0u, i / 16u, lane, float2(0.0f));
    exl3_publish(acc, scratch + sg * 16u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = exl3_had128(exl3_load128(scratch, lane), lane);
        const float weight = router_weights[route];
        const uint odd = (e.down.svh & 1u) + (e.down.scale & 1u);
        if (exl3_has_f16_scale(e.down) && odd != 1u) {
            const device uchar* svh = weights + e.down.svh + base * 2u;
            const device uchar* scale = weights + e.down.scale + base * 2u;
            if (odd == 0u) v = (v * exl3_load128_f16<true>(svh, lane)) * exl3_load128_f16<true>(scale, lane);
            else v = (v * exl3_load128_f16<false>(svh, lane)) * exl3_load128_f16<false>(scale, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) out[lane + j * 32u] = exl3_round(v[j]) * weight;
        } else for (uint j = 0u; j < 4u; ++j) {
            const uint col = lane + j * 32u;
            out[col] = exl3_epilogue(v[j], weights, e.down, base + col) * weight;
        }
    }
}

// Group successive occurrences of each GPU-selected ID. Each result still
// lands in its original route slot: only the trellis load/decode is shared.
// A record holds the member count (zero for a follower) and up to three
// following slots. For a leader, its own slot is implicit.
constant uint exl3_group_limit = 4u;

kernel void exl3_moe_rows_prepare(
    device const ushort* x [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    device float* inputs [[buffer(4)]],
    device uint4* route_groups [[buffer(5)]],
    constant uint& slots [[buffer(6)]],
    uint slot [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u;
    const uint id = ids[slot];
    if (id >= 256u) return;
    if (sg == 0u) {
        uint earlier = 0u, count = 1u;
        uint4 record(0u);
        for (uint first = 0u; first < slots; first += 32u) {
            const uint s = first + lane;
            const bool match = s < slots && ids[s] == id;
            uint next = simd_or(match && s > slot ? (1u << lane) : 0u);
            earlier += simd_sum(uint(match && s < slot));
            if (lane == 0u) while (next != 0u && count < exl3_group_limit) {
                record[count++] = first + ctz(next);
                next &= next - 1u;
            }
        }
        if (lane == 0u) {
            record.x = earlier % exl3_group_limit == 0u ? count : 0u;
            route_groups[slot] = record;
        }
    }
    const uint block = sg * 128u;
    const Exl3Matrix m = experts[id].gate_up;
    x += slot / 8u * k + block;
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = lane + j * 32u;
        v[j] = exl3_from_bf16(x[col]) * exl3_meta(weights, m.suh, m.formats & 3u, block + col);
    }
    v = exl3_had128(v, lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) inputs[slot * k + block + lane + j * 32u] = v[j];
}

template <uint Rate, uint Alignment, uint N, uint Count>
inline void exl3_moe_group_range(device const uchar* packed, threadgroup const float* x,
    uint t, uint k0, uint lane, uint rate, uint count, thread float2 (&acc)[4]) {
    const uint bytes = (Rate ? Rate : rate) * 16u;
    constexpr uint tiles = N / 16u;
    const uint stride = tiles * bytes;
    device const uchar* ring = packed + k0 * stride + t * bytes;
    x += 2u * (lane & 3u);
    #pragma clang loop unroll_count(2)
    for (uint k = 0u; k < Count; ++k, ring += stride, x += 16u) {
        const half2x4 w = Rate ? exl3_tile_specialized<(Rate ? Rate : 2), Alignment>(ring, lane)
                              : exl3_tile(ring, lane, rate, Alignment == 4u);
        acc[0] = exl3_dot(w, x, acc[0]);
        if (count > 1u) acc[1] = exl3_dot(w, x + Count * 16u, acc[1]);
        if (count > 2u) acc[2] = exl3_dot(w, x + Count * 32u, acc[2]);
        if (count > 3u) acc[3] = exl3_dot(w, x + Count * 48u, acc[3]);
    }
}

template <uint Alignment, uint N, uint Count>
inline void exl3_moe_group_rate(device const uchar* packed, threadgroup const float* x,
    uint t, uint k0, uint lane, uint rate, uint count, thread float2 (&acc)[4]) {
    switch (rate) {
        case 3u: return exl3_moe_group_range<3, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
        case 4u: return exl3_moe_group_range<4, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
        case 5u: return exl3_moe_group_range<5, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
        case 6u: return exl3_moe_group_range<6, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
        case 7u: return exl3_moe_group_range<7, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
        case 8u: return exl3_moe_group_range<8, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
        default: return exl3_moe_group_range<0, Alignment, N, Count>(packed, x, t, k0, lane, rate, count, acc);
    }
}

template <uint N, uint Count>
inline void exl3_moe_group_dot(device const uchar* weights, Exl3Matrix m,
    threadgroup const float* x, uint t, uint k0, uint lane, uint count, thread float2 (&acc)[4]) {
    device const uchar* packed = weights + m.trellis;
    switch (m.trellis & 3u) {
        case 0u: return exl3_moe_group_rate<4, N, Count>(packed, x, t, k0, lane, m.rate_x2, count, acc);
        case 2u: return exl3_moe_group_rate<2, N, Count>(packed, x, t, k0, lane, m.rate_x2, count, acc);
        default: return exl3_moe_group_rate<1, N, Count>(packed, x, t, k0, lane, m.rate_x2, count, acc);
    }
}

kernel void exl3_moe_rows_gate(
    device const float* inputs [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    device const uint4* route_groups [[buffer(4)]],
    device float* dots [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, width = 1024u, parts = 4u, chunk = k / parts;
    const uint slot = group.z / parts * 8u + group.y, part = group.z % parts;
    const uint id = ids[slot];
    if (id >= 256u) return;
    const uint4 record = route_groups[slot];
    const uint count = record.x;
    if (count == 0u) return;
    const uint4 members(slot, record.yzw);
    threadgroup float rotated[4][chunk];
    #pragma unroll
    for (uint j = 0u; j < exl3_group_limit; ++j) if (j < count) {
        device const float* src = inputs + members[j] * k + part * chunk;
        rotated[j][tid] = src[tid];
        rotated[j][tid + 256u] = src[tid + 256u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint t = group.x * 8u + sg;
    float2 acc[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    exl3_moe_group_dot<width, chunk / 16u>(weights, experts[id].gate_up, rotated[0],
        t, part * (chunk / 16u), lane, count, acc);
    #pragma unroll
    for (uint j = 0u; j < exl3_group_limit; ++j) if (j < count) {
        float2 v = acc[j];
        v += simd_shuffle_xor(v, 1u);
        v += simd_shuffle_xor(v, 2u);
        if ((lane & 3u) == 0u) {
            const uint col = members[j] * parts * width + part * width + t * 16u + (lane >> 2u);
            dots[col] = v.x;
            dots[col + 8u] = v.y;
        }
    }
}

// Batched Qwen4: write the rotated SwiGLU activation once per route,
// in place over its dead first gate slice. Each SIMDgroup owns 128 columns.
kernel void exl3_moe_rows_activate(
    device float* dots [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint i = 512u, parts = 4u;
    const uint slot = group.y * 8u + group.x;
    const uint id = ids[slot];
    if (id >= 256u) return;
    const Exl3Expert e = experts[id];
    device float* raw = dots + slot * parts * 2u * i;
    const uint block = sg * 128u;
    float4 gate = exl3_load128(raw + block, lane);
    float4 up = exl3_load128(raw + i + block, lane);
    #pragma unroll
    for (uint part = 1u; part < parts; ++part) {
        gate += exl3_load128(raw + part * 2u * i + block, lane);
        up += exl3_load128(raw + (part * 2u + 1u) * i + block, lane);
    }
    gate = exl3_had128(gate, lane);
    up = exl3_had128(up, lane);
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = block + lane + j * 32u;
        const float a = exl3_epilogue(gate[j], weights, e.gate_up, c);
        const float b = exl3_epilogue(up[j], weights, e.gate_up, i + c);
        const float silu = a / (1.0f + metal::exp(-a));
        v[j] = exl3_round(silu * b) * exl3_meta(weights, e.down.suh, e.down.formats & 3u, c);
    }
    v = exl3_had128(v, lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) raw[block + lane + j * 32u] = v[j];
}

kernel void exl3_moe_rows_down(
    device const float* dots [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    device const float* router_weights [[buffer(4)]],
    device float* rows [[buffer(5)]],
    device const uint4* route_groups [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, parts = 4u;
    const uint slot = group.z * 8u + group.y;
    const uint base = group.x * 128u;
    const uint id = ids[slot];
    device float* out = rows + slot * k + base;
    if (id >= 256u) {
        if (tid < 128u) out[tid] = 0.0f;
        return;
    }
    const uint4 record = route_groups[slot];
    const uint count = record.x;
    if (count == 0u) return;
    const uint4 members(slot, record.yzw);
    const Exl3Matrix down = experts[id].down;
    threadgroup float mid[4][i], scratch[4][128];
    #pragma unroll
    for (uint j = 0u; j < exl3_group_limit; ++j) if (j < count) {
        device const float* raw = dots + members[j] * parts * 2u * i;
        mid[j][tid] = raw[tid];
        mid[j][tid + 256u] = raw[tid + 256u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 acc[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    exl3_moe_group_dot<k, i / 16u>(weights, down, mid[0], base / 16u + sg, 0u, lane, count, acc);
    #pragma unroll
    for (uint j = 0u; j < exl3_group_limit; ++j) if (j < count) exl3_publish(acc[j], scratch[j] + sg * 16u, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < count) {
        const float4 v = exl3_had128(exl3_load128(scratch[sg], lane), lane);
        const uint dst = members[sg];
        out = rows + dst * k + base;
        const float weight = router_weights[dst];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = lane + j * 32u;
            out[col] = exl3_epilogue(v[j], weights, down, base + col) * weight;
        }
    }
}

kernel void exl3_moe_merge(
    device const float* rows [[buffer(0)]],
    device const float* shared [[buffer(1)]],
    constant Exl3MoeParams& p [[buffer(2)]],
    device ushort* y [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
    const uint col = at.x;
    rows += at.y * 8u * p.k;
    shared += at.y * p.k;
    float sum = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) sum += rows[slot * p.k + col];
    if ((p.flags & 1u) != 0u) sum += shared[col];
    y[at.y * p.k + col] = exl3_to_bf16(sum);
}

// ============================================================================
// Prefill simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8 MMA EXL3
// GEMM kernels.
//
// Each threadgroup has 8 SIMDgroups (256 threads) owning one 128-column Had128
// output block: SIMDgroup sg in 0..7 decodes its own 16x16 EXL3 weight tile
// into a private threadgroup half[16][16] (512 B) and multiplies all M_TILE
// rows (8, 16, 32, or 64) against it via hardware FP16xFP16->FP32 MMA.
// Threadgroup memory overlays (A_buf + W_buf) with C_buf inside an 8 KiB union
// so up to 4 threadgroups can occupy each 32 KiB Apple Silicon GPU core.
// Every row's K-reduction order is independent of batch size M.
// ============================================================================

inline void exl3_store_tile_16x16(half2x4 w, threadgroup half* dst, uint lane) {
    const uint c = lane >> 2u;
    const uint r = (lane & 3u) * 2u;
    dst[(r + 0u) * 16u + c]      = w[0][0];
    dst[(r + 1u) * 16u + c]      = w[0][1];
    dst[(r + 8u) * 16u + c]      = w[0][2];
    dst[(r + 9u) * 16u + c]      = w[0][3];
    dst[(r + 0u) * 16u + c + 8u] = w[1][0];
    dst[(r + 1u) * 16u + c + 8u] = w[1][1];
    dst[(r + 8u) * 16u + c + 8u] = w[1][2];
    dst[(r + 9u) * 16u + c + 8u] = w[1][3];
}

template <uint M_TILE>
union Exl3MmaSmem {
    struct {
        half A[2][M_TILE * 16u];
        half W[8][256u];
    } k;
    float C[16][128u];
};

template <uint M_TILE>
inline void exl3_load_a_tile(
    device const float* A, uint stride_a, uint k_off, uint live,
    threadgroup half* dst, uint tid) {
    const uint a_col = tid & 15u;
    const uint a_row0 = tid >> 4u; // 0..15
    if (M_TILE == 8u) {
        if (a_row0 < 8u) dst[a_row0 * 16u + a_col] = a_row0 < live ? half(A[a_row0 * stride_a + k_off + a_col]) : half(0.0h);
        return;
    }
    #pragma unroll
    for (uint s = 0u; s < M_TILE / 16u; ++s) {
        const uint r = a_row0 + s * 16u;
        dst[r * 16u + a_col] = r < live ? half(A[r * stride_a + k_off + a_col]) : half(0.0h);
    }
}

// Shared core: 256 threads (8 SIMDgroups), M_TILE in {8, 16, 32, 64}, N_TILE = 128.
// Double-buffers A (2 x M_TILE x 16 halfs) so each K-step needs one barrier.
template <uint Rate, uint Alignment, uint M_TILE>
inline void exl3_mma_gemm_loop(
    device const float* A, uint stride_a, uint live,
    device const uchar* packed, uint k_tiles, uint n_tiles, uint base_tile, uint rate,
    threadgroup half (*A_buf)[M_TILE * 16u],
    threadgroup half (*W_buf)[256u],
    thread simdgroup_float8x8 (&acc)[M_TILE / 8u][2],
    uint tid, uint sg, uint lane) {
    const uint bytes = (Rate ? Rate : rate) * 16u;
    const uint w_stride = n_tiles * bytes;
    device const uchar* ring = packed + (base_tile + sg) * bytes;

    const simdgroup_float8x8 zero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint rm = 0u; rm < M_TILE / 8u; ++rm) {
        acc[rm][0] = zero;
        acc[rm][1] = zero;
    }

    exl3_load_a_tile<M_TILE>(A, stride_a, 0u, live, A_buf[0], tid);

    for (uint kt = 0u; kt < k_tiles; ++kt, ring += w_stride) {
        const uint cur = kt & 1u;
        const half2x4 w = Rate ? exl3_tile_specialized<(Rate ? Rate : 2), Alignment>(ring, lane)
                               : exl3_tile(ring, lane, rate, Alignment == 4u);
        exl3_store_tile_16x16(w, W_buf[sg], lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kt + 1u < k_tiles) {
            exl3_load_a_tile<M_TILE>(A, stride_a, (kt + 1u) * 16u, live, A_buf[cur ^ 1u], tid);
        }

        #pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, W_buf[sg] + ks * 16u, 16u);
            simdgroup_load(b1, W_buf[sg] + ks * 16u + 8u, 16u);
            #pragma unroll
            for (uint rm = 0u; rm < M_TILE / 8u; ++rm) {
                if (M_TILE == 8u || rm == 0u || rm * 8u < live) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, A_buf[cur] + (rm * 8u) * 16u + ks, 16u);
                    simdgroup_multiply_accumulate(acc[rm][0], a, b0, acc[rm][0]);
                    simdgroup_multiply_accumulate(acc[rm][1], a, b1, acc[rm][1]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint M_TILE>
inline void exl3_mma_gemm_aligned_rate(
    device const float* A, uint stride_a, uint live,
    device const uchar* packed, uint k_tiles, uint n_tiles, uint base_tile, uint rate,
    threadgroup half (*A_buf)[M_TILE * 16u],
    threadgroup half (*W_buf)[256u],
    thread simdgroup_float8x8 (&acc)[M_TILE / 8u][2],
    uint tid, uint sg, uint lane) {
    switch (rate) {
        case 8u:  exl3_mma_gemm_loop<8,  4, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 10u: exl3_mma_gemm_loop<10, 4, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        default:  exl3_mma_gemm_loop<0,  4, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
    }
}

template <uint Alignment, uint M_TILE>
inline void exl3_mma_gemm_routed_rate(
    device const float* A, uint stride_a, uint live,
    device const uchar* packed, uint k_tiles, uint n_tiles, uint base_tile, uint rate,
    threadgroup half (*A_buf)[M_TILE * 16u],
    threadgroup half (*W_buf)[256u],
    thread simdgroup_float8x8 (&acc)[M_TILE / 8u][2],
    uint tid, uint sg, uint lane) {
    switch (rate) {
        case 3u:  exl3_mma_gemm_loop<3,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 4u:  exl3_mma_gemm_loop<4,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 5u:  exl3_mma_gemm_loop<5,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 6u:  exl3_mma_gemm_loop<6,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 7u:  exl3_mma_gemm_loop<7,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 8u:  exl3_mma_gemm_loop<8,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 10u: exl3_mma_gemm_loop<10, Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        case 12u: exl3_mma_gemm_loop<12, Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
        default:  exl3_mma_gemm_loop<0,  Alignment, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, rate, A_buf, W_buf, acc, tid, sg, lane); break;
    }
}

template <uint M_TILE>
inline void exl3_mma_gemm_routed(
    device const float* A, uint stride_a, uint live,
    device const uchar* weights, Exl3Matrix m, uint k_tiles, uint n_tiles, uint base_tile,
    threadgroup half (*A_buf)[M_TILE * 16u],
    threadgroup half (*W_buf)[256u],
    thread simdgroup_float8x8 (&acc)[M_TILE / 8u][2],
    uint tid, uint sg, uint lane) {
    device const uchar* packed = weights + m.trellis;
    switch (m.trellis & 3u) {
        case 0u: exl3_mma_gemm_routed_rate<4, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, m.rate_x2, A_buf, W_buf, acc, tid, sg, lane); break;
        case 2u: exl3_mma_gemm_routed_rate<2, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, m.rate_x2, A_buf, W_buf, acc, tid, sg, lane); break;
        default: exl3_mma_gemm_routed_rate<1, M_TILE>(A, stride_a, live, packed, k_tiles, n_tiles, base_tile, m.rate_x2, A_buf, W_buf, acc, tid, sg, lane); break;
    }
}

// 1. Dense input projection MMA: 64 rows x 128 cols per threadgroup (256 threads, 8 KiB SRAM).
// Consumes `rotated` from `exl3_dense_input_had` (stride 2048).
kernel void exl3_dense_input_mma(
    device const float* rotated [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device ushort* y [[buffer(2)]],
    constant Exl3ProjectionGroup& g [[buffer(3)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 2048u, M_TILE = 64u;
    const uint col = at.x * 128u, row = at.y * M_TILE;
    if (row >= g.rows) return;
    uint i = 0u, start = 0u;
    while (i + 1u < g.count && col >= start + g.projections[i].n) start += g.projections[i++].n;
    const Exl3ProjectionParams p = g.projections[i];
    const Exl3Matrix m = p.matrix;
    const uint base = col - start;
    const uint live = min(M_TILE, g.rows - row);
    device const float* A = rotated + (i * g.rows + row) * K;
    y += row * g.output_width + start;

    threadgroup Exl3MmaSmem<M_TILE> smem; // 8 KiB union
    simdgroup_float8x8 acc[M_TILE / 8u][2];

    exl3_mma_gemm_aligned_rate<M_TILE>(
        A, K, live, weights + m.trellis, K / 16u, p.n / 16u, base / 16u, m.rate_x2,
        smem.k.A, smem.k.W, acc, tid, sg, lane);

    device const half* svh = exl3_half_at(weights, m.svh) + base;
    device const half* scale = exl3_half_at(weights, m.scale) + base;
    const float4 sv = exl3_load128(svh, lane);
    const float4 sc = exl3_load128(scale, lane);

    #pragma unroll
    for (uint chunk = 0u; chunk < M_TILE / 16u; ++chunk) {
        const uint r0 = chunk * 16u;
        if (r0 >= live) break;
        const uint rm0 = chunk * 2u;
        simdgroup_store(acc[rm0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[rm0][1], &smem.C[0][sg * 16u + 8u], 128u);
        if (r0 + 8u < live) {
            simdgroup_store(acc[rm0 + 1u][0], &smem.C[8][sg * 16u],      128u);
            simdgroup_store(acc[rm0 + 1u][1], &smem.C[8][sg * 16u + 8u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint lr = sg + s * 8u;
            const uint r = r0 + lr;
            if (r < live) {
                float4 v = exl3_had128(exl3_load128(smem.C[lr], lane), lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    y[r * g.output_width + base + lane + j * 32u] = exl3_to_bf16((v[j] * sv[j]) * sc[j]);
            }
        }
        if (r0 + 16u < live) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 2. Dense output projection MMA (4096 -> 2048): rotate once, then 32x128 MMA (8 KiB SRAM).
kernel void exl3_out_had(
    device const ushort* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device float* rotated [[buffer(2)]],
    constant Exl3OutRows& cfg [[buffer(3)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint k = cfg.proj.k;
    const uint block = at.x * 128u, row = at.y;
    x += row * k + block;
    device const half* suh = exl3_half_at(weights, cfg.proj.matrix.suh) + block;
    const float4 v = exl3_had128(float4(exl3_from_bf16(x[lane]), exl3_from_bf16(x[lane + 32u]),
        exl3_from_bf16(x[lane + 64u]), exl3_from_bf16(x[lane + 96u])) * float4(exl3_load128(suh, lane)), lane);
    rotated += row * k + block;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) rotated[lane + j * 32u] = v[j];
}

kernel void exl3_out_mma(
    device const float* rotated [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device ushort* y [[buffer(2)]],
    constant Exl3OutRows& cfg [[buffer(3)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M_TILE = 32u;
    const Exl3ProjectionParams p = cfg.proj;
    const Exl3Matrix m = p.matrix;
    const uint base = at.x * 128u, row = at.y * M_TILE;
    if (row >= cfg.rows) return;
    const uint live = min(M_TILE, cfg.rows - row);

    threadgroup Exl3MmaSmem<M_TILE> smem; // 8 KiB union
    simdgroup_float8x8 acc[M_TILE / 8u][2];

    exl3_mma_gemm_aligned_rate<M_TILE>(
        rotated + row * p.k, p.k, live, weights + m.trellis, p.k / 16u, p.n / 16u, base / 16u, m.rate_x2,
        smem.k.A, smem.k.W, acc, tid, sg, lane);

    const float4 sv = exl3_load128(exl3_half_at(weights, m.svh) + base, lane);
    const float4 sc = exl3_load128(exl3_half_at(weights, m.scale) + base, lane);
    y += row * p.n + base;
    #pragma unroll
    for (uint chunk = 0u; chunk < M_TILE / 16u; ++chunk) {
        const uint r0 = chunk * 16u;
        if (r0 >= live) break;
        const uint rm0 = chunk * 2u;
        simdgroup_store(acc[rm0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[rm0][1], &smem.C[0][sg * 16u + 8u], 128u);
        if (r0 + 8u < live) {
            simdgroup_store(acc[rm0 + 1u][0], &smem.C[8][sg * 16u],      128u);
            simdgroup_store(acc[rm0 + 1u][1], &smem.C[8][sg * 16u + 8u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint lr = sg + s * 8u;
            const uint r = r0 + lr;
            if (r < live) {
                float4 v = exl3_had128(exl3_load128(smem.C[lr], lane), lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    y[r * p.n + lane + j * 32u] = exl3_to_bf16((v[j] * sv[j]) * sc[j]);
            }
        }
        if (r0 + 16u < live) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3. Shared expert MMA (2048 -> 512 gate/up -> SwiGLU -> 512 -> 2048 down, 32x128, 8 KiB SRAM).
kernel void exl3_shared_mma_had(
    device const ushort* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]],
    device const ushort* logit_weight [[buffer(3)]],
    device float* scratch [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u;
    const uint row = at.y;
    if (at.z == 2u) {
        if (at.x != 0u) return;
        x += row * k;
        float dot = 0.0f;
        for (uint j = 4u * lane; j < k; j += 128u) {
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z)
                dot = metal::fma(exl3_from_bf16(x[j + z]), exl3_from_bf16(logit_weight[j + z]), dot);
        }
        #pragma unroll
        for (ushort hop = 16u; hop; hop >>= 1u) dot += simd_shuffle_down(dot, hop);
        if (lane == 0u) scratch[rows * (2u * k + 1024u) + row] = exl3_shared_sigmoid(exl3_round(dot));
        return;
    }
    const uint block = at.x * 128u;
    const Exl3Matrix m = at.z == 0u ? p.gate : p.up;
    x += row * k + block;
    device const half* suh = exl3_half_at(weights, m.suh) + block;
    const float4 v = exl3_had128(float4(exl3_from_bf16(x[lane]), exl3_from_bf16(x[lane + 32u]),
        exl3_from_bf16(x[lane + 64u]), exl3_from_bf16(x[lane + 96u])) * float4(exl3_load128(suh, lane)), lane);
    device float* dst = scratch + (at.z * rows + row) * k + block;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) dst[lane + j * 32u] = v[j];
}

kernel void exl3_shared_mma_gate_up(
    device const uchar* weights [[buffer(0)]],
    constant Exl3SharedParams& p [[buffer(1)]],
    device float* scratch [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, M_TILE = 32u;
    const uint row = at.y * M_TILE;
    if (row >= rows) return;
    const uint live = min(M_TILE, rows - row);
    const bool is_up = at.x >= (i / 128u);
    const uint base = (at.x % (i / 128u)) * 128u;
    const Exl3Matrix m = is_up ? p.up : p.gate;
    device const float* A = scratch + ((is_up ? rows : 0u) + row) * k;
    device float* gu = scratch + 2u * rows * k + row * (2u * i) + (is_up ? i : 0u) + base;

    threadgroup Exl3MmaSmem<M_TILE> smem;
    simdgroup_float8x8 acc[M_TILE / 8u][2];

    exl3_mma_gemm_aligned_rate<M_TILE>(
        A, k, live, weights + m.trellis, k / 16u, i / 16u, base / 16u, m.rate_x2,
        smem.k.A, smem.k.W, acc, tid, sg, lane);

    const float4 sv = exl3_load128(exl3_half_at(weights, m.svh) + base, lane);
    const float4 sc = exl3_load128(exl3_half_at(weights, m.scale) + base, lane);
    #pragma unroll
    for (uint chunk = 0u; chunk < M_TILE / 16u; ++chunk) {
        const uint r0 = chunk * 16u;
        if (r0 >= live) break;
        const uint rm0 = chunk * 2u;
        simdgroup_store(acc[rm0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[rm0][1], &smem.C[0][sg * 16u + 8u], 128u);
        if (r0 + 8u < live) {
            simdgroup_store(acc[rm0 + 1u][0], &smem.C[8][sg * 16u],      128u);
            simdgroup_store(acc[rm0 + 1u][1], &smem.C[8][sg * 16u + 8u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint lr = sg + s * 8u;
            const uint r = r0 + lr;
            if (r < live) {
                float4 v = exl3_had128(exl3_load128(smem.C[lr], lane), lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    gu[r * (2u * i) + lane + j * 32u] = exl3_round((v[j] * sv[j]) * sc[j]);
            }
        }
        if (r0 + 16u < live) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void exl3_shared_mma_act(
    device const uchar* weights [[buffer(0)]],
    constant Exl3SharedParams& p [[buffer(1)]],
    device float* scratch [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u;
    const uint block = sg * 128u;
    device const float* gu = scratch + 2u * rows * k + row * (2u * i);
    const float4 g = exl3_load128(gu + block, lane);
    const float4 u = exl3_load128(gu + i + block, lane);
    const float4 signs = exl3_load128(exl3_half_at(weights, p.down.suh) + block, lane);
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float silu = exl3_round(g[j] * exl3_shared_sigmoid(g[j]));
        v[j] = exl3_round(silu * u[j]) * signs[j];
    }
    v = exl3_had128(v, lane);
    device float* mid = scratch + row * i + block;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) mid[lane + j * 32u] = v[j];
}

kernel void exl3_shared_mma_down(
    device const float* scratch [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    constant Exl3SharedParams& p [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, M_TILE = 32u;
    const uint row = at.y * M_TILE, base = at.x * 128u;
    if (row >= rows) return;
    const uint live = min(M_TILE, rows - row);
    const Exl3Matrix down = p.down;

    threadgroup Exl3MmaSmem<M_TILE> smem;
    simdgroup_float8x8 acc[M_TILE / 8u][2];

    exl3_mma_gemm_aligned_rate<M_TILE>(
        scratch + row * i, i, live, weights + down.trellis, i / 16u, k / 16u, base / 16u, down.rate_x2,
        smem.k.A, smem.k.W, acc, tid, sg, lane);

    const float4 vs = exl3_load128(exl3_half_at(weights, down.svh) + base, lane);
    const float4 vm = exl3_load128(exl3_half_at(weights, down.scale) + base, lane);
    device const float* scalar_w = scratch + rows * (2u * k + 1024u) + row;
    y += row * k + base;
    #pragma unroll
    for (uint chunk = 0u; chunk < M_TILE / 16u; ++chunk) {
        const uint r0 = chunk * 16u;
        if (r0 >= live) break;
        const uint rm0 = chunk * 2u;
        simdgroup_store(acc[rm0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[rm0][1], &smem.C[0][sg * 16u + 8u], 128u);
        if (r0 + 8u < live) {
            simdgroup_store(acc[rm0 + 1u][0], &smem.C[8][sg * 16u],      128u);
            simdgroup_store(acc[rm0 + 1u][1], &smem.C[8][sg * 16u + 8u], 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint lr = sg + s * 8u;
            const uint r = r0 + lr;
            if (r < live) {
                float4 v = exl3_had128(exl3_load128(smem.C[lr], lane), lane);
                const float w = scalar_w[r];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    y[r * k + lane + j * 32u] = exl3_round((v[j] * vs[j]) * vm[j]) * w;
            }
        }
        if (r0 + 16u < live) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4. Routed MoE expert-bucketed MMA (256 experts, up to 16 routes/tile).
// Bucket buffer layout (aliased onto dead r.route_logits, m * 256 u32s):
//   uint meta[0]        = total_tiles
//   uint meta[1]        = total_valid_slots
//   uint meta[2]        = tiles_off (16-byte aligned u32 offset)
//   uint meta[16..16+slots-1] = sorted_slots[pos]
//   uint4 tiles[0..total_tiles-1] at u32 offset tiles_off: (expert_id, pos_start, count, 0)
constant constexpr uint exl3_moe_sorted_off = 16u;

kernel void exl3_moe_mma_bucket(
    device const uint* ids [[buffer(0)]],
    device uint* bucket_buf [[buffer(1)]],
    constant uint& slots [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint tile_counts[256];
    threadgroup uint tile_offsets[256];
    threadgroup uint sg_sums[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < slots; s += 256u) {
        const uint id = ids[s];
        if (id < 256u) atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive prefix sum of counts[0..255] across 8 SIMDgroups.
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint sg_ex = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg] = sg_ex + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint v = lane < 8u ? sg_sums[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_sums[lane] = ex;
        if (lane == 7u) bucket_buf[1] = ex + v; // total_valid_slots
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off = sg_ex + sg_sums[sg];
    offsets[tid] = off;
    atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);

    // Number of 16-route tiles needed by expert `tid`.
    const uint nt = (c + 15u) >> 4u;
    tile_counts[tid] = nt;
    const uint t_ex = simd_prefix_exclusive_sum(nt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 31u) sg_sums[sg] = t_ex + nt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint v = lane < 8u ? sg_sums[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 8u) sg_sums[lane] = ex;
        if (lane == 7u) bucket_buf[0] = ex + v; // total_tiles
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tile_offsets[tid] = t_ex + sg_sums[sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter route slot indices into contiguous per-expert buckets.
    device uint* sorted_slots = bucket_buf + exl3_moe_sorted_off;
    for (uint s = tid; s < slots; s += 256u) {
        const uint id = ids[s];
        if (id < 256u) {
            const uint pos = atomic_fetch_add_explicit(&cursors[id], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
        }
    }

    // Emit tile descriptors (expert_id, pos_start, count, 0).
    const uint tiles_off = exl3_moe_sorted_off + ((slots + 3u) & ~3u);
    if (tid == 0u) bucket_buf[2] = tiles_off;
    device uint4* tiles = reinterpret_cast<device uint4*>(bucket_buf + tiles_off);
    const uint t0 = tile_offsets[tid];
    for (uint ti = 0u; ti < nt; ++ti) {
        const uint rem = min(16u, c - ti * 16u);
        tiles[t0 + ti] = uint4(tid, off + ti * 16u, rem, 0u);
    }
}

kernel void exl3_moe_mma_prepare(
    device const ushort* x [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    device const uint* bucket_buf [[buffer(4)]],
    device float* inputs [[buffer(5)]],
    uint pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u;
    if (pos >= bucket_buf[1]) return;
    const uint slot = bucket_buf[exl3_moe_sorted_off + pos];
    const uint id = ids[slot];
    const uint block = sg * 128u;
    const Exl3Matrix m = experts[id].gate_up;
    x += (slot / 8u) * k + block;
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = lane + j * 32u;
        v[j] = exl3_from_bf16(x[col]) * exl3_meta(weights, m.suh, m.formats & 3u, block + col);
    }
    v = exl3_had128(v, lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) inputs[pos * k + block + lane + j * 32u] = v[j];
}

kernel void exl3_moe_mma_gate(
    device const float* inputs [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const Exl3Expert* experts [[buffer(2)]],
    device const uint* bucket_buf [[buffer(3)]],
    device float* dots [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, width = 1024u;
    const uint tile_idx = group.y;
    if (tile_idx >= bucket_buf[0]) return;
    const device uint4* tiles = reinterpret_cast<device const uint4*>(bucket_buf + bucket_buf[2]);
    const uint4 desc = tiles[tile_idx];
    const uint id = desc.x, pos0 = desc.y, live = desc.z;
    const uint base = group.x * 128u;
    const Exl3Matrix m = experts[id].gate_up;

    threadgroup Exl3MmaSmem<16> smem; // 8 KiB union
    if (live <= 8u) {
        simdgroup_float8x8 acc[1][2];
        exl3_mma_gemm_routed<8>(
            inputs + pos0 * k, k, live, weights, m, k / 16u, width / 16u, base / 16u,
            reinterpret_cast<threadgroup half (*)[8u * 16u]>(smem.k.A), smem.k.W, acc, tid, sg, lane);
        simdgroup_store(acc[0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[0][1], &smem.C[0][sg * 16u + 8u], 128u);
    } else {
        simdgroup_float8x8 acc[2][2];
        exl3_mma_gemm_routed<16>(
            inputs + pos0 * k, k, live, weights, m, k / 16u, width / 16u, base / 16u,
            smem.k.A, smem.k.W, acc, tid, sg, lane);
        simdgroup_store(acc[0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[0][1], &smem.C[0][sg * 16u + 8u], 128u);
        simdgroup_store(acc[1][0], &smem.C[8][sg * 16u],      128u);
        simdgroup_store(acc[1][1], &smem.C[8][sg * 16u + 8u], 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        const uint r = sg + s * 8u;
        if (r < live) {
            const float4 v = exl3_had128(exl3_load128(smem.C[r], lane), lane);
            device float* dst = dots + (pos0 + r) * width + base;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = lane + j * 32u;
                dst[col] = exl3_epilogue(v[j], weights, m, base + col);
            }
        }
    }
}

kernel void exl3_moe_mma_activate(
    device float* dots [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uchar* weights [[buffer(2)]],
    device const Exl3Expert* experts [[buffer(3)]],
    device const uint* bucket_buf [[buffer(4)]],
    uint pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint i = 512u, width = 1024u;
    if (pos >= bucket_buf[1]) return;
    const uint slot = bucket_buf[exl3_moe_sorted_off + pos];
    const Exl3Matrix down = experts[ids[slot]].down;
    device float* raw = dots + pos * width;
    const uint block = sg * 128u;
    const float4 gate = exl3_load128(raw + block, lane);
    const float4 up = exl3_load128(raw + i + block, lane);
    float4 v;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = block + lane + j * 32u;
        const float a = gate[j];
        const float silu = a / (1.0f + metal::exp(-a));
        v[j] = exl3_round(silu * up[j]) * exl3_meta(weights, down.suh, down.formats & 3u, c);
    }
    v = exl3_had128(v, lane);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) raw[block + lane + j * 32u] = v[j];
}

kernel void exl3_moe_mma_down(
    device const float* dots [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const Exl3Expert* experts [[buffer(2)]],
    device const float* router_weights [[buffer(3)]],
    device float* rows [[buffer(4)]],
    device const uint* bucket_buf [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint k = 2048u, i = 512u, dot_stride = 1024u;
    const uint tile_idx = group.y;
    if (tile_idx >= bucket_buf[0]) return;
    const device uint4* tiles = reinterpret_cast<device const uint4*>(bucket_buf + bucket_buf[2]);
    const uint4 desc = tiles[tile_idx];
    const uint id = desc.x, pos0 = desc.y, live = desc.z;
    const uint base = group.x * 128u;
    const Exl3Matrix down = experts[id].down;

    threadgroup Exl3MmaSmem<16> smem; // 8 KiB union
    if (live <= 8u) {
        simdgroup_float8x8 acc[1][2];
        exl3_mma_gemm_routed<8>(
            dots + pos0 * dot_stride, dot_stride, live, weights, down, i / 16u, k / 16u, base / 16u,
            reinterpret_cast<threadgroup half (*)[8u * 16u]>(smem.k.A), smem.k.W, acc, tid, sg, lane);
        simdgroup_store(acc[0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[0][1], &smem.C[0][sg * 16u + 8u], 128u);
    } else {
        simdgroup_float8x8 acc[2][2];
        exl3_mma_gemm_routed<16>(
            dots + pos0 * dot_stride, dot_stride, live, weights, down, i / 16u, k / 16u, base / 16u,
            smem.k.A, smem.k.W, acc, tid, sg, lane);
        simdgroup_store(acc[0][0], &smem.C[0][sg * 16u],      128u);
        simdgroup_store(acc[0][1], &smem.C[0][sg * 16u + 8u], 128u);
        simdgroup_store(acc[1][0], &smem.C[8][sg * 16u],      128u);
        simdgroup_store(acc[1][1], &smem.C[8][sg * 16u + 8u], 128u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* sorted_slots = bucket_buf + exl3_moe_sorted_off;
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
        const uint r = sg + s * 8u;
        if (r < live) {
            const float4 v = exl3_had128(exl3_load128(smem.C[r], lane), lane);
            const uint dst_slot = sorted_slots[pos0 + r];
            device float* out = rows + dst_slot * k + base;
            const float weight = router_weights[dst_slot];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = lane + j * 32u;
                out[col] = exl3_epilogue(v[j], weights, down, base + col) * weight;
            }
        }
    }
}
