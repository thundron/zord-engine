//! EXL3 mul1 trellis payload. `src/exl3.zig`'s Matrix documents the stored
//! shape [K/16][N/16][8*rate_x2] of little-endian 16-bit cells. `exl3_tile`,
//! `exl3_mul1`, and `exl3_project_row` in the in-tree projection source give
//! the exact bit order, codebook rounding, and lane-to-coordinate mapping.
//!
//! A block is one complete 16×16 tile (16*rate_x2 bytes); the reference
//! decoder emits consecutive 16×16 tiles with input-major order inside each
//! tile: weight (k,n) is at k*16+n. A slice of tiles is not a conventional
//! contiguous matrix row. The weights remain in the rotated basis; the
//! decoder does not apply the Hadamards or separate signs, scales, and bias.
const std = @import("std");
const quant = @import("../quant_codec.zig");
const codec = @import("registry.zig").descriptor;

// Register the eight standardized rates in the current IR and tile encoder
// from 1.5 through 6 bits per weight; rates 9 and 11 are not EXL3 formats.

pub const all = [_]quant.QuantCodec{
    descriptor(.exl3_mul1_r3, "exl3_mul1_r3", 3),
    descriptor(.exl3_mul1_r4, "exl3_mul1_r4", 4),
    descriptor(.exl3_mul1_r5, "exl3_mul1_r5", 5),
    descriptor(.exl3_mul1_r6, "exl3_mul1_r6", 6),
    descriptor(.exl3_mul1_r7, "exl3_mul1_r7", 7),
    descriptor(.exl3_mul1_r8, "exl3_mul1_r8", 8),
    descriptor(.exl3_mul1_r10, "exl3_mul1_r10", 10),
    descriptor(.exl3_mul1_r12, "exl3_mul1_r12", 12),
};

fn descriptor(id: quant.CodecId, name: []const u8, comptime rate: usize) quant.QuantCodec {
    var result = codec(id, .codebook_trellis, name, 256, rate * 16, Tile(rate).decode);
    result.input_transform = .had128;
    result.output_transform = .had128;
    return result;
}

fn mul1(state: u16) f16 {
    const x = @as(u32, state) *% 0x83dcd12d;
    const pairs = (x & 0x00ff00ff) + ((x >> 8) & 0x00ff00ff);
    const sum = (pairs & 0xffff) + (pairs >> 16);
    // The FMA of half constants 0x1eee and 0xc931 on input 1024+sum
    // is numerator * 2^-18. The numerator fits exactly in f32, so only
    // the final conversion rounds (to binary16, nearest ties-to-even).
    const numerator = @as(i32, @intCast((1024 + sum) * 1774)) - 1329 * 2048;
    const exact: f32 = @as(f32, @floatFromInt(numerator)) * 0x1p-18;
    return @floatCast(exact);
}

fn Tile(comptime rate: usize) type {
    return struct {
        const bytes = 16 * rate;
        const words = bytes / 4;
        const bits = bytes * 8;

        fn decode(b: *const [bytes]u8, out: *[256]f32) void {
            for (0..32) |lane| {
                for (0..8) |j| {
                    // Each word is loaded LE but traversed MSB-first. Each
                    // window ends after the next step (floor((j+1)*rate/2))
                    // and includes 16 bits of history, wrapping per tile.
                    const start = (lane * words + (j + 1) * rate / 2 + bits - 16) % bits;
                    const w = start / 32;
                    const a = std.mem.readInt(u32, b[w * 4 ..][0..4], .little);
                    const next = ((w + 1) % words) * 4;
                    const z = std.mem.readInt(u32, b[next..][0..4], .little);
                    const pair = (@as(u64, a) << 32) | z;
                    const shift: u6 = @intCast(48 - start % 32);
                    const k = 2 * (lane % 4) + (j % 2) + (j & 2) * 4;
                    const n = lane / 4 + (j / 4) * 8;
                    out[k * 16 + n] = @floatCast(mul1(@truncate(pair >> shift)));
                }
            }
        }
    };
}

fn hashHalf(hash: u32, v: f16) u32 {
    return (hash ^ @as(u16, @bitCast(v))) *% 0x01000193;
}

test "EXL3 mul1 half bits match the independent FMA over all states" {
    // Oracle: multiply-and-sum bytes, evaluate the half operands in a double,
    // round once to half, then hash the half words in state order.
    var hash: u32 = 0x811c9dc5;
    for (0..65536) |state| hash = hashHalf(hash, mul1(@intCast(state)));
    try std.testing.expectEqual(@as(u32, 0x9bd501bd), hash);
    try std.testing.expectEqual(@as(u16, 0xc2e8), @as(u16, @bitCast(mul1(0))));
    try std.testing.expectEqual(@as(u16, 0xb936), @as(u16, @bitCast(mul1(0xffff))));
}

test "EXL3 projection-reference tile vectors cover every rate and per-tile wrap" {
    // Goldens from the projection reference's branchy hi/lo/extra extraction
    // (also compared its dedicated rate-8 extraction), not Tile.decode.
    const expected = [_][2]u32{
        .{ 0xee8f0534, 0xee866c7e },
        .{ 0x03c0eca5, 0xd47ed6a5 },
        .{ 0x1d40b47b, 0xc084c979 },
        .{ 0x64a50902, 0x8a6b23ea },
        .{ 0x2afd2520, 0x8c82bac1 },
        .{ 0x4726dc9d, 0xbec05ed2 },
        .{ 0x22e46739, 0x14301b38 },
        .{ 0xa70b8705, 0x1ad0b6f5 },
    };
    for (all, expected) |d, hashes| {
        const block_bytes = d.geometry.block_bytes;
        var padded: [385]u8 align(4) = undefined;
        const src = padded[1..][0 .. 2 * @as(usize, block_bytes)];
        for (src, 0..) |*b, i| b.* = @truncate(i * 73 + (i / 7) * 91 + (i / block_bytes) * 103 + 203);
        var out: [512]f32 = undefined;
        try d.dequant_row.?(src, &out);
        for (hashes, 0..) |want, tile| {
            var hash: u32 = 0x811c9dc5;
            for (out[tile * 256 ..][0..256]) |v| {
                const narrow: f16 = @floatCast(v);
                try std.testing.expectEqual(@as(f32, @floatCast(narrow)), v);
                hash = hashHalf(hash, narrow);
            }
            try std.testing.expectEqual(want, hash);
        }
    }
}
