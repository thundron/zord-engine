#include <metal_stdlib>
using namespace metal;

// State snapshots are 16-byte aligned, with disjoint source/destination
// ranges even if both bindings point into one Metal slab. Copy bits, not
// values (preserve BF16/FP32 NaNs, signed zero, and exact recurrence state).
kernel void qwen4_speculative_copy(
    device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    if (index < count) dst[index] = src[index];
}
