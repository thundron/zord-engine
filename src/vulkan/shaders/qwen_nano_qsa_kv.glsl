#if QSA_KV_BITS != 8 && QSA_KV_BITS != 4
#error QSA_KV_BITS must be 8 or 4
#endif

// Metal's packed ABI: each 256-channel head begins with eight BF16 scales
// (one per 32 channels), then consecutive signed Q8 or biased Q4 codes.
// Access pairs of scales and groups of codes as full u32 words in Vulkan.
const uint QSA_KV_GROUP_VALUES = 32u;
const uint QSA_KV_SCALE_WORDS = QSA_WIDTH / (2u * QSA_KV_GROUP_VALUES);
const uint QSA_KV_CODES_PER_WORD = 32u / QSA_KV_BITS;
const uint QSA_KV_HEAD_WORDS = QSA_KV_SCALE_WORDS + QSA_WIDTH / QSA_KV_CODES_PER_WORD;
const uint QSA_KV_TOKEN_WORDS = QSA_KV_HEADS * QSA_KV_HEAD_WORDS;
const int QSA_KV_LIMIT = (1 << (QSA_KV_BITS - 1)) - 1;

uint qsa_kv_head_base(uint token, uint head) {
    return token * QSA_KV_TOKEN_WORDS + head * QSA_KV_HEAD_WORDS;
}

uint qsa_kv_scale_offset(uint d) {
    return d / (2u * QSA_KV_GROUP_VALUES);
}

uint qsa_kv_code_offset(uint d) {
    return QSA_KV_SCALE_WORDS + d / QSA_KV_CODES_PER_WORD;
}

float qsa_kv_decode_scale(uint packed, uint d) {
    uint half_index = (d / QSA_KV_GROUP_VALUES) & 1u;
    return uintBitsToFloat((packed << ((1u - half_index) * 16u)) & 0xffff0000u);
}

uint qsa_kv_encode(float value, float scale) {
    float limit = float(QSA_KV_LIMIT);
    int code = 0;
    if (scale > 0.0) {
        precise float quotient = value / scale;
        // Refine Vulkan's approximate divide before rounding exact half ties,
        // as in lm_head_quantize.comp. Skip the correction for nonfinite values.
        if (!isnan(quotient) && !isinf(quotient)) {
            precise float residual = fma(-quotient, scale, value);
            quotient = fma(residual, 1.0 / scale, quotient);
        }
        code = int(clamp(roundEven(quotient), -limit, limit));
    }
#if QSA_KV_BITS == 8
    return uint(code) & 255u;
#else
    return uint(code + 8);
#endif
}

vec4 qsa_kv_decode4(uint packed, uint d, float scale) {
    // Q4 has two vec4s per word; Q8 has one. Each vec4 uses a single scale.
    packed >>= (d % QSA_KV_CODES_PER_WORD) * QSA_KV_BITS;
    ivec4 code;
#if QSA_KV_BITS == 8
    code = ivec4(bitfieldExtract(int(packed), 0, 8), bitfieldExtract(int(packed), 8, 8),
                 bitfieldExtract(int(packed), 16, 8), bitfieldExtract(int(packed), 24, 8));
#else
    code = ivec4(uvec4(packed, packed >> 4u, packed >> 8u, packed >> 12u) & 15u) - 8;
#endif
    vec4 x = vec4(code) * scale;
    return vec4(bf16_round(x.x), bf16_round(x.y), bf16_round(x.z), bf16_round(x.w));
}
