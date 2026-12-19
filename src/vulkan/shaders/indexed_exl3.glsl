#ifndef INDEXED_EXL3_REDUCE
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
#define INDEXED_EXL3
#include "indexed_moe.glsl"

#ifdef INDEXED_EXL3_SHARED_DOT
layout(local_size_x = 32) in;
#else
layout(local_size_x = 128) in;
#endif

// The private EXL3 recorder uses the otherwise unused rank word for B.
// Rank zero retains the single-row push ABI and scratch layout.
#ifdef INDEXED_EXL3_SINGLE
bool batched() { return false; }
uint route_count() { return pc.top_k; }
#else
bool batched() { return pc.rank > 1u; }
uint route_count() { return max(pc.rank, 1u) * pc.top_k; }
#endif

#ifndef INDEXED_EXL3_REDUCE
#ifdef INDEXED_EXL3_VECTOR_INPUT
layout(std430, binding = 0) readonly buffer Input { vec2 x2[]; };
#else
layout(std430, binding = 0) readonly buffer Input { float x[]; };
#endif
layout(std430, binding = 6) writeonly buffer Output { float y[]; };

// Had writes four FP32 words per route: (count, follower1, follower2,
// follower3), with count=0 for nonleaders and the leader itself implicit.
// The tail survives recycling the rotated span as the mid span.
uint group_at(uint route) {
    uint planes = split_up() ? 2u : 1u;
    return route_count() * max(planes * pc.K, pc.I) + 4u * route;
}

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

bool expert_projections(uint expert, out Projection g, out Projection d, out Projection u) {
    if (expert >= pc.experts) return false;
    bool split = split_up();
    g = lut[expert * 3u]; d = lut[expert * 3u + 1u];
    u = g;
    if (split) u = lut[expert * 3u + 2u];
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
#endif
