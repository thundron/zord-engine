// Fixed layout of the Qwen Nano resident decode graph (FP32 storage, BF16
// activation boundaries). Keep these shapes in sync with qwen4_vulkan.zig.
const uint QSA_HEADS = 16u;
const uint QSA_KV_HEADS = 2u;
const uint QSA_WIDTH = 256u;
const uint QSA_ROTARY = 64u;
const uint GDN_KEY_HEADS = 16u;
const uint GDN_VALUE_HEADS = 32u;
const uint GDN_DIM = 128u;
const uint GDN_QK = GDN_KEY_HEADS * GDN_DIM;
const uint GDN_QKV = 2u * GDN_QK + GDN_VALUE_HEADS * GDN_DIM;

float bf16_round(float x) {
    if (isnan(x) || isinf(x)) return x;
    uint bits = floatBitsToUint(x);
    return uintBitsToFloat((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
}
