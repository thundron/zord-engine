#include <metal_stdlib>
using namespace metal;

// One SIMD group per 64 values. Each group writes 2*Bits uint32 words
// and one BF16 scale and bias. The CPU checks a single invalid-data flag.
inline float unbf16(ushort x) { return as_type<float>(uint(x) << 16u); }
inline ushort tobf16(float x) {
    const uint bits = as_type<uint>(x);
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

template <uint Bits>
inline void quantize(device const ushort* raw, device uint* packed,
                     device ushort* scales, device ushort* biases,
                     device atomic_uint* invalid, uint index, uint lane) {
    const float x = unbf16(raw[index * 64u + lane]);
    const float y = unbf16(raw[index * 64u + lane + 32u]);
    if (simd_any(!isfinite(x) || !isfinite(y))) {
        if (lane == 0) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    const float lo = simd_min(min(x, y)), hi = simd_max(max(x, y));
    const bool use_min = abs(lo) > abs(hi);
    const float bias = use_min ? lo : hi;
    constexpr float levels = float((1u << Bits) - 1u);
    float scale = max((hi - lo) / levels, 1.0e-7f) * (use_min ? 1.0f : -1.0f);
    const float zero = rint(bias / scale);
    if (zero != 0.0f) scale = bias / zero;
    if (!isfinite(scale)) {
        if (lane == 0) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    const uint2 codes(uint(clamp(rint((x - bias) / scale), 0.0f, levels)),
                      uint(clamp(rint((y - bias) / scale), 0.0f, levels)));
    const uint bit_start = (lane % (Bits * 2u)) * 32u;
    const uint first = bit_start / Bits, skip = bit_start % Bits;
    uint acc = 0;
    #pragma unroll
    for (uint j = 0u; j <= (31u + Bits - 1u) / Bits; ++j) {
        const uint col = min(63u, first + j);
        const uint2 pair = simd_shuffle(codes, ushort(col & 31u));
        const uint code = col < 32u ? pair.x : pair.y;
        if (j == 0) acc = code >> skip;
        else if (j * Bits - skip < 32u) acc |= code << (j * Bits - skip);
    }
    if (lane < Bits * 2u) packed[index * Bits * 2u + lane] = acc;
    if (lane == 0) {
        scales[index] = tobf16(scale);
        biases[index] = tobf16(bias);
    }
}

#define QUANT(BITS) \
  kernel void qwen4_quantize_head_##BITS( \
      device const ushort* raw [[buffer(0)]], device uint* packed [[buffer(1)]], \
      device ushort* scales [[buffer(2)]], device ushort* biases [[buffer(3)]], \
      device atomic_uint* invalid [[buffer(4)]], constant uint& count [[buffer(5)]], \
      uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]) { \
      const uint index = group * 4u + simd; \
      if (index < count) quantize<BITS>(raw, packed, scales, biases, invalid, index, lane); \
  }
QUANT(6)
QUANT(8)
