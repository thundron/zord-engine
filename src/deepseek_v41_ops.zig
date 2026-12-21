//! Device operations carried by the Flash Vulkan pipeline's existing six
//! storage bindings / 32-byte push ABI. Metal uses a separate entry point.
const std = @import("std");

pub const kernel = "deepseek_v41_ops";
pub const lanes = 32;
pub const missing = std.math.maxInt(u32);

pub const Op = enum(u32) {
    project_had = 1,
    project_dot,
    project_finish,
    hc_mix,
    hc_collapse,
    hc_combine,
    route,
    swiglu,
    reduce,
    argmax,
    rms_norm,
    engram_inject,
};

pub const Push = extern struct {
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    d: u32 = 0,
    e: u32 = 0,
    f: u32 = 0,
    g: u32 = 0,
    flags: u32,

    pub const tag: u32 = 1 << 31;
    pub const bf16: u32 = 1 << 8;
    pub const broadcast: u32 = 1 << 9;
    pub const route_normalize: u32 = 1 << 9;
    pub const route_softmax: u32 = 1 << 10;
    pub const project_direct: u32 = 1 << 11;
    pub const external_meta: u32 = 1 << 12;
    pub const row_parallel: u32 = 1 << 13;

    pub fn operation(op: Op, bf: bool) u32 {
        return tag | @backingInt(op) | if (bf) bf16 else 0;
    }
};

/// All offsets are in u32 words relative to this header. Native payloads
/// are K-major (packed in little-endian words); EXL3 payloads preserve
/// checkpoint tile order and their metadata is converted once to f32.
pub const Matrix = extern struct {
    encoding: Encoding,
    rate: u32 = 0,
    data: u32 = @sizeOf(Matrix) / 4,
    suh: u32 = missing,
    svh: u32 = missing,
    scale: u32 = missing,
    bias: u32 = missing,

    pub const Encoding = enum(u32) { f32, bf16, f16, mul1, fp8_e8m0 };
};

pub fn Dispatch(comptime Buffer: type) type {
    return struct {
        bindings: [6]Buffer,
        groups: u32,
        push: Push,
        barrier: bool = true,
    };
}

comptime {
    std.debug.assert(@sizeOf(Push) == 32);
    std.debug.assert(@sizeOf(Matrix) == 28);
}
