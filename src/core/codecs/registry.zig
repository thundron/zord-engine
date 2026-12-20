//! Built-in reference descriptors for the v2 core. Unregistered IDs are not
//! guessed from nearby values; the enum reserves IDs for future codecs.
const std = @import("std");
const quant = @import("../quant_codec.zig");
const gguf = @import("gguf_codecs.zig");
const microscaling = @import("fp4_fp8_codecs.zig");
const exl3 = @import("exl3_codecs.zig");
const ternary = @import("ternary_codecs.zig");
const hple = @import("hple_codecs.zig");

pub const CodecId = quant.CodecId;
pub const QuantCodec = quant.QuantCodec;

/// The immutable registry. Iteration order is not part of the ABI.
pub const all = gguf.all ++ microscaling.all ++ exl3.all ++ ternary.all ++ hple.all ++ [_]QuantCodec{.{
    .id = .lbf11,
    .family = .lossless_float,
    .name = "lbf11",
    .geometry = .{
        .block_elems = quant.lbf11.block_elems,
        .block_bytes = quant.lbf11.raw_bytes + quant.lbf11.offset_bytes,
        .variable_size = true,
    },
    .encode_bf16 = quant.lbf11.encode,
    .dequant_row = quant.lbf11.dequantRow,
}};

pub fn lookup(id: CodecId) ?*const QuantCodec {
    for (&all) |*c| if (c.id == id) return c;
    return null;
}

/// Bind descriptor geometry and decoder stride to the same compile-time values.
/// A null decoder marks formats handled outside the reference row path.
pub fn descriptor(
    id: CodecId,
    family: quant.CodecFamily,
    name: []const u8,
    comptime elems: usize,
    comptime bytes: usize,
    comptime one: ?*const fn (*const [bytes]u8, *[elems]f32) void,
) QuantCodec {
    if (elems == 0 or bytes == 0) @compileError("codec block geometry must be nonzero");
    return .{
        .id = id,
        .family = family,
        .name = name,
        .geometry = .{ .block_elems = elems, .block_bytes = bytes },
        .dequant_row = if (one) |decode| struct {
            fn row(src: []const u8, dst: []f32) error{InvalidBufferSize}!void {
                // Compare exact block counts instead of multiplying an unchecked
                // length; the indices inside the validated slices cannot overflow.
                if (dst.len % elems != 0 or src.len % bytes != 0 or dst.len / elems != src.len / bytes)
                    return error.InvalidBufferSize;
                for (0..dst.len / elems) |i| decode(src[i * bytes ..][0..bytes], dst[i * elems ..][0..elems]);
            }
        }.row else null,
    };
}

comptime {
    for (all, 0..) |c, i| {
        if (c.id == .none or c.geometry.block_elems == 0 or c.geometry.block_bytes == 0)
            @compileError("invalid built-in codec descriptor");
        for (all[0..i]) |earlier| {
            if (earlier.id == c.id) @compileError("duplicate built-in codec ID");
        }
    }
}

test "registry exposes exactly the requested IDs and geometry" {
    const expect = std.testing.expect;
    const equal = std.testing.expectEqual;
    const Shape = struct {
        id: CodecId,
        family: quant.CodecFamily,
        elems: u32,
        bytes: u32,
        host: bool,
        hw_fp: bool = false,
    };
    const expected = [_]Shape{
        .{ .id = .f32, .family = .uncompressed, .elems = 1, .bytes = 4, .host = true },
        .{ .id = .f16, .family = .uncompressed, .elems = 1, .bytes = 2, .host = true },
        .{ .id = .bf16, .family = .uncompressed, .elems = 1, .bytes = 2, .host = true },
        .{ .id = .gguf_q4_0, .family = .block_affine, .elems = 32, .bytes = 18, .host = true },
        .{ .id = .gguf_q8_0, .family = .block_affine, .elems = 32, .bytes = 34, .host = true },
        .{ .id = .gguf_q2_k, .family = .block_affine, .elems = 256, .bytes = 84, .host = false },
        .{ .id = .gguf_q3_k, .family = .block_affine, .elems = 256, .bytes = 110, .host = false },
        .{ .id = .gguf_q4_k, .family = .block_affine, .elems = 256, .bytes = 144, .host = true },
        .{ .id = .gguf_q5_k, .family = .block_affine, .elems = 256, .bytes = 176, .host = false },
        .{ .id = .gguf_q6_k, .family = .block_affine, .elems = 256, .bytes = 210, .host = true },
        .{ .id = .fp8_e4m3, .family = .microscaling_float, .elems = 1, .bytes = 1, .host = true, .hw_fp = true },
        .{ .id = .fp8_e5m2, .family = .microscaling_float, .elems = 1, .bytes = 1, .host = true, .hw_fp = true },
        .{ .id = .nvfp4_e2m1, .family = .microscaling_float, .elems = 16, .bytes = 9, .host = true, .hw_fp = true },
        .{ .id = .mxfp4_e2m1, .family = .microscaling_float, .elems = 32, .bytes = 17, .host = true },
        .{ .id = .exl3_mul1_r2, .family = .codebook_trellis, .elems = 256, .bytes = 32, .host = true },
        .{ .id = .exl3_mul1_r3, .family = .codebook_trellis, .elems = 256, .bytes = 48, .host = true },
        .{ .id = .exl3_mul1_r4, .family = .codebook_trellis, .elems = 256, .bytes = 64, .host = true },
        .{ .id = .exl3_mul1_r5, .family = .codebook_trellis, .elems = 256, .bytes = 80, .host = true },
        .{ .id = .exl3_mul1_r6, .family = .codebook_trellis, .elems = 256, .bytes = 96, .host = true },
        .{ .id = .exl3_mul1_r7, .family = .codebook_trellis, .elems = 256, .bytes = 112, .host = true },
        .{ .id = .exl3_mul1_r8, .family = .codebook_trellis, .elems = 256, .bytes = 128, .host = true },
        .{ .id = .exl3_mul1_r10, .family = .codebook_trellis, .elems = 256, .bytes = 160, .host = true },
        .{ .id = .exl3_mul1_r12, .family = .codebook_trellis, .elems = 256, .bytes = 192, .host = true },
        .{ .id = .ternary_i2_s, .family = .ternary, .elems = 128, .bytes = 32, .host = true },
        .{ .id = .ternary_tq1_0, .family = .ternary, .elems = 256, .bytes = 54, .host = true },
        .{ .id = .ternary_tq2_0, .family = .ternary, .elems = 256, .bytes = 66, .host = true },
        .{ .id = .hple_2b, .family = .external_table, .elems = 128, .bytes = 34, .host = false },
        .{ .id = .hple_2_5b, .family = .external_table, .elems = 128, .bytes = 45, .host = false },
        .{ .id = .hple_3b, .family = .external_table, .elems = 128, .bytes = 50, .host = false },
        .{ .id = .hple_4b, .family = .external_table, .elems = 128, .bytes = 66, .host = false },
    };
    try equal(expected.len + 1, all.len);
    const lossless = lookup(.lbf11).?;
    try equal(.lossless_float, lossless.family);
    try expect(lossless.encode_bf16 != null and lossless.dequant_row != null);
    try testingVariable(lossless.geometry);
    for (&all) |*c| try expect(lookup(c.id).? == c);
    for (expected) |e| {
        const c = lookup(e.id) orelse return error.TestUnexpectedResult;
        try equal(e.family, c.family);
        try expect(c.name.len != 0);
        try equal(quant.BlockGeometry{ .block_elems = e.elems, .block_bytes = e.bytes }, c.geometry);
        try equal(3 * @as(u64, e.bytes), try c.geometry.rowBytes(3 * @as(u64, e.elems)));
        try equal(e.host, c.dequant_row != null);
        try equal(e.hw_fp, c.prefers_hw_fp_mma);
        if (e.family == .codebook_trellis) {
            try equal(.had128, c.input_transform);
            try equal(.had128, c.output_transform);
        } else {
            try equal(.none, c.input_transform);
            try equal(.none, c.output_transform);
        }
    }
    try std.testing.expectError(error.MisalignedDimension, lookup(.gguf_q4_0).?.geometry.rowBytes(33));
    try std.testing.expectError(error.Overflow, lookup(.f32).?.geometry.rowBytes(std.math.maxInt(u64)));
    for ([_]CodecId{ .none, .gguf_iq1_m, .affine_gs32_b2, .mxfp6, @fromBackingInt(@intCast(0xffff)) }) |id| {
        try expect(lookup(id) == null);
    }
}

fn testingVariable(g: quant.BlockGeometry) !void {
    try std.testing.expect(g.variable_size);
    try std.testing.expectEqual(quant.lbf11.block_elems, g.block_elems);
    try std.testing.expectError(error.VariableSize, g.rowBytes(32));
}

test "v2.1 codec IDs and EXL3 half-bit rates match the serialized ABI" {
    const equal = std.testing.expectEqual;
    try equal(CodecId.exl3_mul1_r2, @as(CodecId, @fromBackingInt(48)));
    try equal(CodecId.ternary_tq1_0, @as(CodecId, @fromBackingInt(61)));
    try equal(CodecId.ternary_tq2_0, @as(CodecId, @fromBackingInt(62)));
    for ([_]u32{ 3, 4, 5, 6, 7, 8, 10, 12, 2 }, 40..) |rate, raw_id| {
        const id: CodecId = @fromBackingInt(@intCast(raw_id));
        try equal(@as(?u32, rate), quant.exl3Rate(id));
        try equal(16 * rate, lookup(id).?.geometry.block_bytes);
    }
    for (all) |c| {
        if (c.family != .codebook_trellis) try equal(@as(?u32, null), quant.exl3Rate(c.id));
    }
    try equal(@as(?u32, null), quant.exl3Rate(.none));
    try equal(@as(?u32, null), quant.exl3Rate(@fromBackingInt(49)));
}

test "every reference decoder rejects invalid lengths before writing" {
    const testing = std.testing;
    const src: [421]u8 = @splat(0);
    var out: [513]f32 = @splat(-17);
    for (all) |c| {
        const decode = c.dequant_row orelse continue;
        if (c.geometry.variable_size) continue; // Indexed stream validation lives with the codec tests.
        const n: usize = c.geometry.block_elems;
        const bytes: usize = c.geometry.block_bytes;
        try decode(&.{}, out[0..0]);
        // Missing one byte; extra one byte; complete extra block; equal
        // quotients but truncated outputs; complete extra output block.
        try testing.expectError(error.InvalidBufferSize, decode(src[0 .. bytes - 1], out[0..n]));
        try testing.expectError(error.InvalidBufferSize, decode(src[0 .. bytes + 1], out[0..n]));
        try testing.expectError(error.InvalidBufferSize, decode(src[0 .. 2 * bytes], out[0..n]));
        if (n > 1) try testing.expectError(error.InvalidBufferSize, decode(src[0..bytes], out[0 .. n + 1]));
        try testing.expectError(error.InvalidBufferSize, decode(src[0..bytes], out[0 .. 2 * n]));
        // No partial destination write even if the first block fits.
        try testing.expectError(error.InvalidBufferSize, decode(src[0 .. 2 * bytes - 1], out[0 .. 2 * n]));
    }
    for (out) |v| try testing.expectEqual(@as(f32, -17), v);
}
