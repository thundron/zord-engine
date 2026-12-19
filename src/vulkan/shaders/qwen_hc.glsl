// Fixed per-row Qwen Nano hyper-connection geometry. Graph activations
// are BF16-rounded FP32 except for the private packed norm scratch.
const uint H = 2048u;
const uint S = 4u;
const uint W = H * S;
const uint R = 256u;
const uint ROW_TILE = 4u;

uint bf16Bits(float x) {
    uint bits = floatBitsToUint(x);
    if ((bits & 0x7f800000u) == 0x7f800000u)
        return (bits >> 16u) | uint((bits & 0x007fffffu) != 0u) * 0x40u;
    return (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
}

float roundBf16(float x) {
    // Match vec_ops for resident FP32 NaN/Inf.
    return isnan(x) || isinf(x) ? x : uintBitsToFloat(bf16Bits(x) << 16u);
}

float sigmoid(float x) {
    float z = exp(-abs(x));
    return (x < 0.0 ? z : 1.0) / (1.0 + z);
}

vec4 bf16Even(uvec4 v) { return uintBitsToFloat(v << 16u); }
vec4 bf16Odd(uvec4 v) { return uintBitsToFloat(v & 0xffff0000u); }

float dotPart(vec4 even, vec4 odd) {
    return dot(even, vec4(1.0)) + dot(odd, vec4(1.0));
}

float injectResidual(float h, float delta, float gate) {
    precise float sum = h + delta * gate;
    return roundBf16(sum);
}

#ifdef QWEN_HC_NORM_REDUCE
shared float sums[64];

// Both norm paths use the same lane mapping, 64 strided FMA chains, and
// halving tree. The 32-lane shuffle path evaluates that same tree for lane 0.
float normInv(float squares, uint lane, bool fast) {
    sums[lane] = squares;
    barrier();
    if (fast) {
        uint slot = gl_SubgroupInvocationID;
        float sum = sums[slot] + sums[slot + 32u];
        for (uint stride = 16u; stride > 0u; stride >>= 1u)
            sum += subgroupShuffleXor(sum, stride);
        squares = subgroupShuffle(sum, 0u);
    } else {
        for (uint stride = 32u; stride > 0u; stride >>= 1u) {
            if (lane < stride) sums[lane] += sums[lane + stride];
            barrier();
        }
        squares = sums[0];
    }
    return inversesqrt(squares * (1.0 / float(H)) + 1e-6);
}
#endif
