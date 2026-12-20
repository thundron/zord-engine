const std = @import("std");
const QuantCodec = @import("../quant_codec.zig").QuantCodec;
const codec = @import("registry.zig").descriptor;

// Packed I2_S payload as written by the 128-element parallel packer:
// byte i holds weights i, i+32, i+64, i+96 from most
// to least significant pair. The tensor-wide scale and trailing padding
// are not part of this geometry. The 64-element and four-row-interleaved
// variants need repacking before using this descriptor.
pub const descriptor: QuantCodec = codec(.ternary_i2_s, .ternary, "ternary_i2_s", 128, 32, decodeBlock);

fn decodeBlock(src: *const [32]u8, dst: *[128]f32) void {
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
