//! Declarative QuantCodec interface for freestanding ZordIR.
//! Every quantization format (GGUF Q*/IQ*, EXL3 mul1, NVFP4/MXFP4/FP8, Ternary 1.58b,
//! HayateQuant .hple, and dynamic KV packs) registers as a compact codec descriptor.
const std = @import("std");
const ir = @import("ir.zig");
pub const lbf11 = @import("codecs/lbf11_codec.zig");

pub const CodecId = enum(u16) {
    none = 0,
    // Standard floats
    f32 = 1,
    f16 = 2,
    bf16 = 3,
    lbf11 = 4,
    // Microscaling floats
    fp8_e4m3 = 10,
    fp8_e5m2 = 11,
    nvfp4_e2m1 = 12,
    mxfp4_e2m1 = 13,
    mxfp6 = 14,
    // GGUF block-affine / K-quants
    gguf_q4_0 = 20,
    gguf_q8_0 = 21,
    gguf_q2_k = 22,
    gguf_q3_k = 23,
    gguf_q4_k = 24,
    gguf_q5_k = 25,
    gguf_q6_k = 26,
    gguf_iq1_m = 27,
    gguf_iq2_xxs = 28,
    gguf_iq2_xs = 29,
    gguf_iq4_nl = 30,
    // Codebook / Trellis
    exl3_mul1_r3 = 40, // 1.5 bpw
    exl3_mul1_r4 = 41, // 2.0 bpw
    exl3_mul1_r5 = 42, // 2.5 bpw
    exl3_mul1_r6 = 43, // 3.0 bpw
    exl3_mul1_r7 = 44, // 3.5 bpw
    exl3_mul1_r8 = 45, // 4.0 bpw
    exl3_mul1_r10 = 46, // 5.0 bpw
    exl3_mul1_r12 = 47, // 6.0 bpw
    exl3_mul1_r2 = 48, // 1.0 bpw
    // Hadamard block-affine
    affine_gs32_b2 = 50,
    affine_gs32_b3 = 51,
    affine_gs32_b4 = 52,
    affine_gs64_b6 = 53,
    affine_gs64_b8 = 54,
    // Ternary / 1.58-bit
    ternary_i2_s = 60,
    ternary_tq1_0 = 61,
    ternary_tq2_0 = 62,
    // External folded-rotation table (.hple)
    hple_2b = 70,
    hple_2_5b = 71,
    hple_3b = 72,
    hple_4b = 73,
    _,
};

/// The EXL3 mul1 rate in half-bits per weight, or null for any other ID.
pub fn exl3Rate(id: CodecId) ?u32 {
    return switch (id) {
        .exl3_mul1_r2 => 2,
        .exl3_mul1_r3 => 3,
        .exl3_mul1_r4 => 4,
        .exl3_mul1_r5 => 5,
        .exl3_mul1_r6 => 6,
        .exl3_mul1_r7 => 7,
        .exl3_mul1_r8 => 8,
        .exl3_mul1_r10 => 10,
        .exl3_mul1_r12 => 12,
        else => null,
    };
}

pub const CodecFamily = enum(u8) {
    uncompressed,
    microscaling_float,
    block_affine,
    codebook_trellis,
    ternary,
    external_table,
    lossless_float,
};

pub const BlockGeometry = struct {
    /// Logical elements per quantized block.
    block_elems: u32,
    /// Packed bytes per quantized block, or the maximum per-block contribution
    /// (excluding stream-wide metadata) for a variable-size format.
    block_bytes: u32,
    variable_size: bool = false,
    /// Required byte alignment (1 = unaligned ok).
    alignment: u32 = 1,

    pub fn rowBytes(self: BlockGeometry, cols: u64) error{ MisalignedDimension, Overflow, VariableSize }!u64 {
        if (self.variable_size) return error.VariableSize;
        if (self.block_elems == 0 or cols % self.block_elems != 0) return error.MisalignedDimension;
        const blocks = cols / self.block_elems;
        return std.math.mul(u64, blocks, self.block_bytes) catch error.Overflow;
    }

    /// Nominal width, or a per-block upper bound for variable-size formats.
    /// A stream-wide directory sentinel is not included in that bound.
    pub fn bitsPerWeight(self: BlockGeometry) f32 {
        return @as(f32, @floatFromInt(self.block_bytes * 8)) / @as(f32, @floatFromInt(self.block_elems));
    }
};

/// Resolve a built-in descriptor without requiring a separate module import
/// from consumers of the freestanding core API.
pub fn lookup(id: CodecId) ?*const QuantCodec {
    return @import("codecs/registry.zig").lookup(id);
}

pub const QuantCodec = struct {
    id: CodecId,
    family: CodecFamily,
    name: []const u8,
    geometry: BlockGeometry,
    input_transform: ir.OrthTransformKind = .none,
    output_transform: ir.OrthTransformKind = .none,
    /// Hint whether integer dot-product instructions (dp4a / sdot4) accelerate this codec.
    prefers_int_dot: bool = false,
    /// Hint whether hardware FP4/FP8 tensor cores accelerate this codec directly.
    prefers_hw_fp_mma: bool = false,
    /// Optional lossless encoder for raw BF16 bit patterns. Returns the used
    /// prefix of caller-owned storage.
    encode_bf16: ?*const fn (src: []const u16, dst: []u8) error{InvalidBufferSize}![]u8 = null,
    /// Optional host-side reference row (or whole indexed stream) decoder.
    dequant_row: ?*const fn (src: []const u8, dst: []f32) error{InvalidBufferSize}!void = null,
};
