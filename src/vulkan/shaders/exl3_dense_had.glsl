// Apple SIMD32: one subgroup owns an aligned Had128 block, with four
// registers per lane. Preserve the final 64-then-32 butterfly order.
vec4 dense_had(vec4 v, uint lane) {
    [[unroll]] for (uint step = 1u; step < 32u; step <<= 1u) {
        vec4 peer = subgroupShuffleXor(v, step);
        v = (lane & step) == 0u ? v + peer : peer - v;
    }
    vec4 a = vec4(v.xy + v.zw, v.xy - v.zw);
    return vec4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w) * 0.08838834764831844;
}
