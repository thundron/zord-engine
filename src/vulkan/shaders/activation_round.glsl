float round_bf16_activation(float x, uint enabled) {
    if (enabled == 0u || isnan(x) || isinf(x)) return x;
    uint b = floatBitsToUint(x);
    return uintBitsToFloat((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
}
