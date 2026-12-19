// Fixed Qwen Nano B=1 hyper-connection geometry. Graph activations are
// BF16-rounded FP32 except for this graph's private packed norm scratch.
const uint H = 2048u;
const uint S = 4u;
const uint W = H * S;
const uint R = 256u;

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
