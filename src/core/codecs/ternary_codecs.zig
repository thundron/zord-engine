const std = @import("std");
const QuantCodec = @import("../quant_codec.zig").QuantCodec;
const codec = @import("registry.zig").descriptor;

// Packed I2_S payload as written by the 128-element parallel packer:
// byte i holds weights i, i+32, i+64, i+96 from most
// to least significant pair. The tensor-wide scale and trailing padding
// are not part of this geometry. The 64-element and four-row-interleaved
// variants need repacking before using this descriptor.
pub const descriptor: QuantCodec = codec(.ternary_i2_s, .ternary, "ternary_i2_s", 128, 32, i2sBlock);
const tq1 = codec(.ternary_tq1_0, .ternary, "tq1_0", 256, 54, tq1Block);
const tq2 = codec(.ternary_tq2_0, .ternary, "tq2_0", 256, 66, tq2Block);
pub const all = [_]QuantCodec{ descriptor, tq1, tq2 };

fn i2sBlock(src: *const [32]u8, dst: *[128]f32) void {
    // The writer only emits 0/1/2 for -1/0/+1. Expose reserved code 3 as
    // NaN, not a fourth weight; the row error set reports only size errors.
    const values = [4]f32{ -1, 0, 1, std.math.nan(f32) };
    for (src, 0..) |b, i| {
        dst[i] = values[b >> 6];
        dst[32 + i] = values[(b >> 4) & 3];
        dst[64 + i] = values[(b >> 2) & 3];
        dst[96 + i] = values[b & 3];
    }
}

fn half(bytes: *const [2]u8) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes, .little))));
}

// GGUF TQ1_0: 48 qs bytes, 4 qh bytes, then LE binary16 d. Each strip
// emits its planes before the next strip: 5x32, 5x16, and 4x4 weights.
fn tq1Block(src: *const [54]u8, dst: *[256]f32) void {
    const d = half(src[52..54]);
    tq1Strip(32, 5, src[0..32], dst[0..160], d);
    tq1Strip(16, 5, src[32..48], dst[160..240], d);
    tq1Strip(4, 4, src[48..52], dst[240..256], d);
}

fn tq1Strip(comptime lanes: usize, comptime planes: usize, src: *const [lanes]u8, dst: *[lanes * planes]f32, d: f32) void {
    const pow3 = [_]u8{ 1, 3, 9, 27, 81 };
    for (pow3[0..planes], 0..) |p, plane| {
        for (src, 0..) |byte, lane| {
            // ggml narrows the product to uint8_t before extracting the trit.
            const q = byte *% p;
            const digit: i16 = @intCast((@as(u16, q) * 3) >> 8);
            dst[plane * lanes + lane] = @as(f32, @floatFromInt(digit - 1)) * d;
        }
    }
}

// GGUF TQ2_0: 64 qs bytes and LE binary16 d. Within each 32-byte strip
// the four 2-bit planes are emitted low to high, 32 weights at a time.
fn tq2Block(src: *const [66]u8, dst: *[256]f32) void {
    const d = half(src[64..66]);
    for (0..2) |strip| {
        const qs = src[strip * 32 ..][0..32];
        for (0..4) |plane| {
            const shift: u3 = @intCast(2 * plane);
            for (qs, 0..) |byte, lane| {
                // Match ggml even for noncanonical code 3 (2*d).
                const digit: i8 = @intCast((byte >> shift) & 3);
                dst[strip * 128 + plane * 32 + lane] = @as(f32, @floatFromInt(digit - 1)) * d;
            }
        }
    }
}

test "I2_S split planes, reserved code and independent blocks" {
    const a = [3]u8{ 0x18, 0x61, 0x86 };
    const b = [3]u8{ 0x91, 0x26, 0x48 };
    var src: [64]u8 = undefined;
    for (0..32) |i| {
        src[i] = a[i % 3];
        src[32 + i] = b[i % 3];
    }
    var out: [256]f32 = undefined;
    try descriptor.dequant_row.?(&src, &out);
    const want = [8][3]f32{
        .{ -1, 0, 1 }, .{ 0, 1, -1 }, .{ 1, -1, 0 }, .{ -1, 0, 1 },
        .{ 1, -1, 0 }, .{ 0, 1, -1 }, .{ -1, 0, 1 }, .{ 0, 1, -1 },
    };
    for (want, 0..) |group, j| {
        for (0..32) |i| try std.testing.expectEqual(group[i % 3], out[j * 32 + i]);
    }
    src[63] = 0xff;
    try descriptor.dequant_row.?(&src, &out);
    for (0..4) |plane| try std.testing.expect(std.math.isNan(out[128 + 32 * plane + 31]));
}

test "GGUF ternary blocks match ggml row decoder goldens bit for bit" {
    const cases = .{
        .{ tq1, [2]u32{ 0x4d077508, 0x919b8125 } },
        .{ tq2, [2]u32{ 0xd02b45f5, 0xf5d37759 } },
    };
    inline for (cases) |case| {
        const c, const hashes = case;
        const bytes = c.geometry.block_bytes;
        var padded: [1 + 2 * bytes]u8 align(4) = undefined;
        const src = padded[1..];
        for ([_]u16{ 0x3e00, 0x8001 }, 0..) |scale, block| {
            const b = src[block * bytes ..][0..bytes];
            // Include noncanonical quant bytes as well as a negative
            // subnormal second scale (which also tests negative zero).
            for (b[0 .. bytes - 2], 0..) |*q, i| q.* = @truncate(i * 73 + i / 7 * 91 + block * 103 + 203);
            std.mem.writeInt(u16, b[bytes - 2 ..][0..2], scale, .little);
        }
        var out: [512]f32 = undefined;
        try c.dequant_row.?(src, &out);
        for (hashes, 0..) |expected, block| {
            var hash: u32 = 0x811c9dc5;
            for (out[block * 256 ..][0..256]) |value| {
                var bits: [4]u8 = undefined;
                std.mem.writeInt(u32, &bits, @bitCast(value), .little);
                for (bits) |byte| hash = (hash ^ byte) *% 0x01000193;
            }
            try std.testing.expectEqual(expected, hash);
        }
    }
}
