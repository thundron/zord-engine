//! GGUF scalar and block layouts. Scalar, Q8_0 and Q4_K decode follow
//! zord-compiler's src/quant.zig; the block sizes and Q4_0/Q6_K lane layouts
//! were cross-checked against the upstream GGUF reference declarations and
//! row decoders. Multibyte fields are little-endian and may be unaligned.
const std = @import("std");
const QuantCodec = @import("../quant_codec.zig").QuantCodec;
const codec = @import("registry.zig").descriptor;

pub const all = [_]QuantCodec{
    codec(.f32, .uncompressed, "f32", 1, 4, f32Block),
    codec(.f16, .uncompressed, "f16", 1, 2, f16Block),
    codec(.bf16, .uncompressed, "bf16", 1, 2, bf16Block),
    codec(.gguf_q4_0, .block_affine, "q4_0", 32, 18, q4_0Block),
    codec(.gguf_q8_0, .block_affine, "q8_0", 32, 34, q8_0Block),
    codec(.gguf_q2_k, .block_affine, "q2_k", 256, 84, null),
    codec(.gguf_q3_k, .block_affine, "q3_k", 256, 110, null),
    codec(.gguf_q4_k, .block_affine, "q4_k", 256, 144, q4KBlock),
    codec(.gguf_q5_k, .block_affine, "q5_k", 256, 176, null),
    codec(.gguf_q6_k, .block_affine, "q6_k", 256, 210, q6KBlock),
};

fn half(bytes: *const [2]u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes, .little))));
}

fn f32Block(b: *const [4]u8, out: *[1]f32) void {
    out[0] = @bitCast(std.mem.readInt(u32, b, .little));
}

fn f16Block(b: *const [2]u8, out: *[1]f32) void {
    out[0] = half(b);
}

fn bf16Block(b: *const [2]u8, out: *[1]f32) void {
    out[0] = @bitCast(@as(u32, std.mem.readInt(u16, b, .little)) << 16);
}

fn f(n: anytype) f32 {
    return @floatFromInt(n);
}

// The low and high nibbles address halves of the output, not adjacent weights.
fn q4_0Block(b: *const [18]u8, out: *[32]f32) void {
    const d = half(b[0..2]);
    for (b[2..], 0..) |q, i| {
        out[i] = d * (f(q & 15) - 8);
        out[16 + i] = d * (f(q >> 4) - 8);
    }
}

fn q8_0Block(b: *const [34]u8, out: *[32]f32) void {
    const d = half(b[0..2]);
    for (out, b[2..]) |*v, q| v.* = d * f(@as(i8, @bitCast(q)));
}

fn scaleMin(bits: *const [12]u8, j: usize) struct { scale: u8, min: u8 } {
    if (j < 4) return .{ .scale = bits[j] & 63, .min = bits[j + 4] & 63 };
    return .{
        .scale = (bits[j + 4] & 15) | ((bits[j - 4] >> 6) << 4),
        .min = (bits[j + 4] >> 4) | ((bits[j] >> 6) << 4),
    };
}

// [d: f16, dmin: f16, 8 packed scale/min pairs, 128 nibble bytes].
// Each strip of 32 nibble bytes supplies two consecutive 32-weight groups.
fn q4KBlock(b: *const [144]u8, out: *[256]f32) void {
    const d = half(b[0..2]);
    const dmin = half(b[2..4]);
    for (0..4) |strip| {
        const lo = scaleMin(b[4..16], strip * 2);
        const hi = scaleMin(b[4..16], strip * 2 + 1);
        const dl = d * f(lo.scale);
        const dh = d * f(hi.scale);
        const ml = dmin * f(lo.min);
        const mh = dmin * f(hi.min);
        for (b[16 + strip * 32 ..][0..32], 0..) |q, i| {
            out[strip * 64 + i] = dl * f(q & 15) - ml;
            out[strip * 64 + 32 + i] = dh * f(q >> 4) - mh;
        }
    }
}

// [low 4 bits: 128 bytes, high 2 bits: 64 bytes, signed scales: 16 bytes,
// d: f16]. The two 128-weight halves repeat the same plane layout.
fn q6KBlock(b: *const [210]u8, out: *[256]f32) void {
    const d = half(b[208..210]);
    for (0..2) |tile| {
        const low = b[tile * 64 ..][0..64];
        const high = b[128 + tile * 32 ..][0..32];
        const scales = b[192 + tile * 8 ..][0..8];
        for (0..4) |plane| {
            const lo_shift: u3 = if (plane < 2) 0 else 4;
            const hi_shift: u3 = @intCast(2 * plane);
            for (0..32) |i| {
                const lo = (low[(plane % 2) * 32 + i] >> lo_shift) & 15;
                const hi = ((high[i] >> hi_shift) & 3) << 4;
                const scale: i8 = @bitCast(scales[plane * 2 + i / 16]);
                out[tile * 128 + plane * 32 + i] = d * f(scale) * (f(lo | hi) - 32);
            }
        }
    }
}

const testing = std.testing;

fn decode(comptime id: @import("../quant_codec.zig").CodecId, src: []const u8, dst: []f32) !void {
    inline for (all) |c| {
        if (comptime c.id == id) return c.dequant_row.?(src, dst);
    }
    unreachable;
}

test "GGUF scalar vectors including negative zero and smallest subnormals" {
    var out: [4]f32 = undefined;
    try decode(.f32, &.{ 0, 0, 0xc0, 0x3f, 0, 0, 0x10, 0xc0, 0, 0, 0, 0x80, 1, 0, 0, 0 }, &out);
    try testing.expectEqual([4]u32{ 0x3fc00000, 0xc0100000, 0x80000000, 1 }, @as([4]u32, @bitCast(out)));
    try decode(.f16, &.{ 0, 0x3e, 0x80, 0xc0, 0, 0x80, 1, 0 }, &out);
    try testing.expectEqual([4]u32{ 0x3fc00000, 0xc0100000, 0x80000000, 0x33800000 }, @as([4]u32, @bitCast(out)));
    try decode(.bf16, &.{ 0xc0, 0x3f, 0x10, 0xc0, 0, 0x80, 1, 0 }, &out);
    try testing.expectEqual([4]u32{ 0x3fc00000, 0xc0100000, 0x80000000, 0x00010000 }, @as([4]u32, @bitCast(out)));
}

test "GGUF Q4_0 all nibble values in split halves with unaligned blocks" {
    var padded: [37]u8 align(4) = @splat(0);
    const src = padded[1..];
    src[1] = 0x38; // 0.5
    src[19] = 0xc0; // -2
    for (0..16) |i| {
        src[2 + i] = @intCast(i | ((15 - i) << 4));
        src[20 + i] = src[2 + i];
    }
    var out: [64]f32 = undefined;
    try decode(.gguf_q4_0, src, &out);
    for (0..16) |i| {
        try testing.expectEqual(0.5 * (f(i) - 8), out[i]);
        try testing.expectEqual(0.5 * (7 - f(i)), out[16 + i]);
        try testing.expectEqual(-2 * (f(i) - 8), out[32 + i]);
        try testing.expectEqual(-2 * (7 - f(i)), out[48 + i]);
    }
}

test "GGUF Q8_0 signed bytes and independent block scales" {
    var src: [68]u8 = @splat(0);
    src[1] = 0x38;
    src[35] = 0xc0;
    for (0..32) |i| {
        src[2 + i] = @intCast(0x80 + i);
        src[36 + i] = @intCast(0x60 + i);
    }
    var out: [64]f32 = undefined;
    try decode(.gguf_q8_0, &src, &out);
    for (0..32) |i| {
        try testing.expectEqual(-64 + f(i) * 0.5, out[i]);
        try testing.expectEqual(-192 - f(i) * 2, out[32 + i]);
    }
}

test "GGUF Q4_K all packed scale/min fields and both blocks" {
    var src: [288]u8 = @splat(0);
    const header = [16]u8{ 0, 0x38, 0, 0x34, 129, 210, 227, 244, 71, 152, 233, 250, 0x11, 0x22, 0x3b, 0xcd };
    src[0..16].* = header; // d=0.5, dmin=0.25
    src[144..160].* = header;
    src[145] = 0xbc; // d=-1 for the second block
    for (0..128) |i| {
        const lo: u8 = @intCast(i % 16);
        const hi: u8 = @intCast((i / 16 + 7) % 16);
        src[16 + i] = lo | (hi << 4);
        src[160 + i] = src[16 + i];
    }
    const scales = [_]f32{ 1, 18, 35, 52, 33, 50, 59, 61 };
    const mins = [_]f32{ 7, 24, 41, 58, 17, 34, 51, 60 };
    var out: [512]f32 = undefined;
    try decode(.gguf_q4_k, &src, &out);
    for (scales, mins, 0..) |scale, min, j| {
        for (0..32) |i| {
            const n = f(if (j % 2 == 0) i % 16 else (j / 2 * 2 + i / 16 + 7) % 16);
            try testing.expectEqual(0.5 * scale * n - 0.25 * min, out[j * 32 + i]);
            try testing.expectEqual(-scale * n - 0.25 * min, out[256 + j * 32 + i]);
        }
    }
}

test "GGUF Q6_K decodes the four bit planes, signed scales and both 128-weight halves" {
    var src: [420]u8 = @splat(0);
    // Fixed high-bit bytes test every shift, alternating with complemented
    // values across weight positions; low nibbles differ fluidly by half.
    for (0..32) |i| {
        const a: u8 = @intCast(i % 16);
        const b: u8 = @intCast(i / 2);
        src[i] = a | ((15 - b) << 4);
        src[32 + i] = (15 - a) | (b << 4);
        src[64 + i] = (a ^ 10) | ((b ^ 5) << 4);
        src[96 + i] = (a ^ 5) | ((b ^ 10) << 4);
        src[128 + i] = if (i % 2 == 0) 0xe4 else 0x1b;
        src[160 + i] = if (i % 2 == 0) 0x4e else 0xb1;
    }
    const scales = [16]i8{ -128, 127, 2, -3, -4, 5, -6, 7, 8, -9, -10, 11, -12, 13, 14, -15 };
    src[192..208].* = @bitCast(scales);
    src[209] = 0x38; // 0.5
    src[210..418].* = src[0..208].*;
    src[419] = 0xc0; // -2
    var out: [512]f32 = undefined;
    try decode(.gguf_q6_k, &src, &out);
    for (0..32) |i| {
        const a = i % 16;
        const b = i / 2;
        const n = [8]usize{ a, 15 - a, 15 - b, b, a ^ 10, a ^ 5, b ^ 5, b ^ 10 };
        const hi = if (i % 2 == 0) [8]usize{ 0, 16, 32, 48, 32, 48, 0, 16 } else [8]usize{ 48, 32, 16, 0, 16, 0, 48, 32 };
        for (n, hi, 0..) |lo, h, group| {
            const expected = f(scales[group * 2 + i / 16]) * (f(lo + h) - 32);
            try testing.expectEqual(0.5 * expected, out[group * 32 + i]);
            try testing.expectEqual(-2 * expected, out[256 + group * 32 + i]);
        }
    }
}
