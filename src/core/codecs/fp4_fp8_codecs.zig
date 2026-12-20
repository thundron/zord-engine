const std = @import("std");
const QuantCodec = @import("../quant_codec.zig").QuantCodec;
const codec = @import("registry.zig").descriptor;

pub const all = [_]QuantCodec{
    hardware(codec(.fp8_e4m3, .microscaling_float, "fp8_e4m3", 1, 1, e4m3Block)),
    hardware(codec(.fp8_e5m2, .microscaling_float, "fp8_e5m2", 1, 1, e5m2Block)),
    hardware(codec(.nvfp4_e2m1, .microscaling_float, "nvfp4_e2m1", 16, 9, nvfp4Block)),
    codec(.mxfp4_e2m1, .microscaling_float, "mxfp4_e2m1", 32, 17, mxfp4Block),
};

fn hardware(c: QuantCodec) QuantCodec {
    var result = c;
    result.prefers_hw_fp_mma = true;
    return result;
}

// E4M3FN: maximum exponent is finite except fraction 7, no infinity.
// This is the signed-zero variant, not the format with a different bias.
fn e4m3(b: u8) f32 {
    const exp: u32 = (b >> 3) & 15;
    const mant = b & 7;
    const magnitude = if (exp == 15 and mant == 7) std.math.nan(f32) else if (exp == 0)
        @as(f32, @floatFromInt(mant)) * 0x1p-9
    else
        @as(f32, @floatFromInt(8 + mant)) * @as(f32, @bitCast((exp + 117) << 23));
    return if (b & 0x80 == 0) magnitude else -magnitude;
}

fn e4m3Block(b: *const [1]u8, out: *[1]f32) void {
    out[0] = e4m3(b[0]);
}

fn e5m2Block(b: *const [1]u8, out: *[1]f32) void {
    // E5M2 is binary16 with the same bias and eight fewer fraction bits.
    out[0] = @floatCast(@as(f16, @bitCast(@as(u16, b[0]) << 8)));
}

// Compact row contract: one E4M3FN scale, then eight adjacent E2M1 pairs,
// with the earlier value in the low nibble. A container with a swizzled or
// separate scale plane must repack; its outer tensor scale is applied separately.
fn nvfp4Block(b: *const [9]u8, out: *[16]f32) void {
    const scale = e4m3(b[0]);
    const values = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    for (b[1..], 0..) |q, i| {
        out[2 * i] = scale * values[q & 15];
        out[2 * i + 1] = scale * values[q >> 4];
    }
}

// E8M0 scale first, then 16 E2M1 pairs with the low nibbles for weights
// 0..15 and the high nibbles for weights 16..31 (the GGUF layout). The
// numerical semantics are OCP MX: exponent 255 is NaN, and E2M1 has signed
// zero. Container-specific fast paths need not handle those special cases.
fn mxfp4Block(b: *const [17]u8, out: *[32]f32) void {
    const e: u32 = b[0];
    if (e == 255) {
        out.* = @splat(std.math.nan(f32));
        return;
    }
    // Use twice the exact E2M1 value and half the scale, including the
    // scale's two subnormal cases, so the final product is rounded once.
    const magnitudes = [8]f32{ 0, 1, 2, 3, 4, 6, 8, 12 };
    const scale: f32 = @bitCast(if (e < 2) @as(u32, 0x00200000) << @as(u5, @intCast(e)) else (e - 1) << 23);
    for (b[1..], 0..) |q, i| {
        const lo = scale * magnitudes[q & 7];
        const hi = scale * magnitudes[(q >> 4) & 7];
        out[i] = if (q & 8 == 0) lo else -lo;
        out[16 + i] = if (q & 0x80 == 0) hi else -hi;
    }
}

test "FP8 reference matches the numeric specification for every byte" {
    var src: [256]u8 = undefined;
    for (&src, 0..) |*b, i| b.* = @intCast(i);
    var out: [256]f32 = undefined;
    for ([_]u3{ 3, 2 }, [_]i32{ 7, 15 }, all[0..2]) |fraction_bits, bias, desc| {
        try desc.dequant_row.?(&src, &out);
        const leading: u8 = @as(u8, 1) << fraction_bits;
        const max_exp: u8 = @as(u8, 127) >> fraction_bits;
        for (src, out) |b, actual| {
            const exp = (b & 127) >> fraction_bits;
            const frac = b & (leading - 1);
            const nan = exp == max_exp and if (fraction_bits == 3) frac == leading - 1 else frac != 0;
            if (nan) {
                try std.testing.expect(std.math.isNan(actual));
                continue;
            }
            const mant = frac + if (exp == 0) @as(u8, 0) else leading;
            const magnitude = if (fraction_bits == 2 and exp == max_exp) std.math.inf(f32) else std.math.ldexp(@as(f32, @floatFromInt(mant)), @as(i32, @max(1, exp)) - bias - fraction_bits);
            const want = if (b < 128) magnitude else -magnitude;
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(actual)));
        }
    }
}

test "NVFP4 applies independent E4M3 scales to adjacent signed E2M1 pairs" {
    const src = [_]u8{ 0x3c, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe } ++
        [_]u8{ 0x40, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
    const unscaled = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    var out: [32]f32 = undefined;
    try all[2].dequant_row.?(&src, &out);
    for ([_]f32{ 1.5, 2 }, 0..) |scale, block| {
        for (out[block * 16 ..][0..16], unscaled) |actual, x| {
            try std.testing.expectEqual(@as(u32, @bitCast(scale * x)), @as(u32, @bitCast(actual)));
        }
    }
    var reserved = src[0..9].*;
    reserved[0] = 0xff;
    try all[2].dequant_row.?(&reserved, out[0..16]);
    for (out[0..16]) |v| try std.testing.expect(std.math.isNan(v));
}

test "MXFP4 every E2M1 value and independent scales in two blocks" {
    var src: [34]u8 = undefined;
    src[0] = 127; // 1
    src[17] = 128; // 2
    for (0..16) |i| {
        src[1 + i] = @intCast(i | ((15 - i) << 4));
        src[18 + i] = src[1 + i];
    }
    const values = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    var out: [64]f32 = undefined;
    try all[3].dequant_row.?(&src, &out);
    for (0..2) |block| {
        const scale: f32 = @floatFromInt(block + 1);
        for (0..16) |i| {
            try std.testing.expectEqual(@as(u32, @bitCast(scale * values[i])), @as(u32, @bitCast(out[32 * block + i])));
            try std.testing.expectEqual(@as(u32, @bitCast(scale * values[15 - i])), @as(u32, @bitCast(out[32 * block + 16 + i])));
        }
    }
}

test "MXFP4 scale range, reserved scale and signed zero" {
    var src: [17]u8 = @splat(0x81); // weights +0.5, then -0.0
    var out: [32]f32 = undefined;
    for ([_]u8{ 0, 1, 2, 254 }, [_]u32{ 0x00200000, 0x00400000, 0x00800000, 0x7e800000 }) |e, want| {
        src[0] = e;
        try all[3].dequant_row.?(&src, &out);
        for (out[0..16]) |v| try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
        for (out[16..]) |v| try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(v)));
    }
    src[0] = 255;
    try all[3].dequant_row.?(&src, &out);
    for (out) |v| try std.testing.expect(std.math.isNan(v));
}
