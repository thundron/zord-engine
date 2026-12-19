// Requires qwen_nano.glsl and the raw X, taps, previous and next history buffers.
float convolve(uint i, bool reset, bool save_tail, uint row) {
    precise float sum = 0.0;
    for (uint j = 0u; j < 3u; ++j) {
        uint t = row + j;
        // In a slab, the convolution tail is the original projected QKV,
        // not an output of a previous recurrence. Read earlier rows directly.
        float value = t >= 3u ? x[(t - 3u) * GDN_QKV + i] :
                      reset ? 0.0 : history[t * GDN_QKV + i];
        sum += value * w[j * GDN_QKV + i];
        if (save_tail && j != 0u) next[(j - 1u) * GDN_QKV + i] = value;
    }
    float x0 = x[row * GDN_QKV + i];
    sum += x0 * w[3u * GDN_QKV + i];
    if (save_tail) next[2u * GDN_QKV + i] = x0;
    float z = exp(-abs(sum));
    return bf16_round(sum * ((sum < 0.0 ? z : 1.0) / (1.0 + z)));
}

float softplus(float x) {
    float z = bf16_round(exp(-abs(x)));
    // As in the generic recurrence, preserve the tail when 1 + z rounds to 1.
    float log1p_z = z < 0.0625
        ? z * (1.0 + z * (-0.5 + z * (1.0 / 3.0 + z * (-0.25 + z * 0.2))))
        : log(1.0 + z);
    return bf16_round(max(x, 0.0) + bf16_round(log1p_z));
}

vec2 gdn_gates(float a, float b, float log_a, float bias) {
    // A/B arrive in FP32 words from the GEMV. Keep the BF16 boundaries.
    float dt = softplus(bf16_round(bf16_round(a) + bias));
    b = bf16_round(b);
    float neg_sig = bf16_round(1.0 / bf16_round(1.0 + bf16_round(exp(abs(b)))));
    return vec2(exp(-exp(log_a) * dt), bf16_round(b < 0.0 ? neg_sig : 1.0 - neg_sig));
}
