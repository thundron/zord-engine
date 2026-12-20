layout(push_constant) uniform Params {
    uint K; uint I; uint N; uint experts; uint top_k; uint flags; uint modes; uint rank;
#ifdef INDEXED_EXL3
    uint parts;
#endif
} pc;

#ifndef INDEXED_EXL3_REDUCE
// Indexed expert LUT ABI: three eight-word records per GPU router ID,
// in gate (or fused gate/up), down, optional up order. Offsets count uints.
struct Projection { uint w; uint a; uint b; uint c; uint p; uint q; uint s; uint t; };
layout(std430, binding = 1) readonly buffer GateSlab { uint gate[]; };
layout(std430, binding = 2) readonly buffer DownSlab { uint down[]; };
layout(std430, binding = 3) readonly buffer UpSlab { uint up[]; };
layout(std430, binding = 4) readonly buffer Lookup { Projection lut[]; };
layout(std430, binding = 5) readonly buffer RouterIds { int ids[]; };

bool split_up() { return (pc.flags & 1u) != 0u; }
uint slab_word(uint slot, uint i) {
    if (slot == 0u) return gate[i];
    if (slot == 1u) return down[i];
    return up[i];
}
uint slab_size(uint slot) {
    if (slot == 0u) return uint(gate.length());
    if (slot == 1u) return uint(down.length());
    return uint(up.length());
}
bool span(uint size, uint off, uint words) {
    return off <= size && words <= size - off;
}
#ifdef INDEXED_EXL3
uint expert_id() { return uint(ids[gl_WorkGroupID.y]); }
#else
uint expert_id() { return uint(ids[pc.rank]); }
#endif

float rounded(float v, uint mode) {
    if (mode == 1u && !isnan(v)) {
        uint b = floatBitsToUint(v);
        return uintBitsToFloat((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
    }
    if (mode == 2u) return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;
    return v;
}

bool valid_exl3(Projection p, uint k, uint n, uint size) {
    // p.p is rate_x2, not bpw. Keep the full indexed runtime range; the
    // Qwen checkpoint loader validates its own narrower routed format.
    uint r = p.p;
    if (!((r >= 2u && r <= 8u) || (r >= 10u && r <= 16u && r % 2u == 0u))) return false;
    return span(size, p.w, (k / 16u) * (n / 16u) * r * 4u) && span(size, p.a, k) && span(size, p.b, n) &&
           (p.c == 0xffffffffu || span(size, p.c, n)) && (p.q == 0xffffffffu || span(size, p.q, n)) &&
           (p.s == 0xffffffffu || span(size, p.s, n));
}
#endif
