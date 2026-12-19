#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#define INDEXED_EXL3
#include "indexed_moe.glsl"

layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer Input { float x[]; };
layout(std430, binding = 6) writeonly buffer Output { float y[]; };

shared vec2 exchange[128];
const float norm = 0.08838834764831844;

uint subgroup_width() {
    // Logical indices are subgroup-major only when there are no partial waves.
    uint width = gl_SubgroupSize;
    return width >= 4u && width <= 128u && gl_NumSubgroups * width == 128u ? width : 1u;
}
uint logical_lane(uint width) {
    return width == 1u ? gl_LocalInvocationIndex : gl_SubgroupID * width + gl_SubgroupInvocationID;
}
vec2 had128(vec2 v, uint lane, uint width) {
    for (uint step = 1u; step < width; step <<= 1u) {
        vec2 peer = subgroupShuffleXor(v, step);
        v = (lane & step) == 0u ? v + peer : peer - v;
    }
    for (uint step = width; step < 128u; step <<= 1u) {
        exchange[lane] = v;
        barrier();
        vec2 peer = exchange[lane ^ step];
        v = (lane & step) == 0u ? v + peer : peer - v;
        barrier();
    }
    return v * norm;
}

bool route_projections(out Projection g, out Projection d, out Projection u) {
    uint expert = expert_id();
    if (expert >= pc.experts) return false;
    bool split = split_up();
    g = lut[expert * 3u]; d = lut[expert * 3u + 1u];
    u = split ? lut[expert * 3u + 2u] : g;
    return valid_exl3(g, pc.K, split ? pc.I : 2u * pc.I, slab_size(0u)) &&
           valid_exl3(d, pc.I, pc.N, slab_size(1u)) &&
           (!split || valid_exl3(u, pc.K, pc.I, slab_size(2u)));
}

float finish_projection(uint slot, Projection p, float v, uint col, uint mode) {
    precise float scaled = v * uintBitsToFloat(slab_word(slot, p.b + col));
    if (p.c != 0xffffffffu) scaled *= uintBitsToFloat(slab_word(slot, p.c + col));
    if (p.q != 0xffffffffu) scaled += uintBitsToFloat(slab_word(slot, p.q + col));
    v = rounded(scaled, mode);
    if (p.s != 0xffffffffu) v = rounded(v + rounded(uintBitsToFloat(slab_word(slot, p.s + col)), mode), mode);
    return v;
}
