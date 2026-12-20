//! Seed-777 Hayate encoder for one 128-coordinate HPLE0001 block.
const std = @import("std");

pub const Rate = enum {
    two,
    two_half,
    three,
    four,

    pub fn codeBytes(self: Rate) usize {
        return switch (self) {
            .two => 32,
            .two_half => 43,
            .three => 48,
            .four => 64,
        };
    }

    pub fn text(self: Rate) []const u8 {
        return switch (self) {
            .two => "2.0",
            .two_half => "2.5",
            .three => "3.0",
            .four => "4.0",
        };
    }

    fn codebook(self: Rate) []const f32 {
        return switch (self) {
            .two => &.{ -1.5104, -0.4528, 0.4528, 1.5104 },
            .two_half => &.{ -1.8435, -1.0196, -0.3266, 0.3266, 1.0196, 1.8435 },
            .three => &.{ -2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519 },
            .four => &.{
                -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
                0.1284,  0.3880,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326,
            },
        };
    }
};

const width = 128;
const lanes = 4;
const F32x4 = @Vector(lanes, f32);
const U32x4 = @Vector(lanes, u32);
const epsilon: f32 = 1e-12;
const normalization: f32 = 1.0 / @sqrt(@as(f32, width));
const signs = blk: {
    // Bit i marks +1 in NumPy default_rng(777).choice([-1., 1.], 128).
    const positive: u128 = 0x5defba75aa0944513a4750183f52a0a3;
    var result: [width]f32 = undefined;
    for (&result, 0..) |*sign, i| sign.* = if ((positive >> @as(u7, @intCast(i))) & 1 == 1) 1 else -1;
    break :blk result;
};

/// NumPy/Accelerate dispatches to GEMV for a single-block matrix product.
pub const Rotation = enum { gemm, gemv };

/// Encode one block into exactly rate.codeBytes() bytes plus a little-endian
/// binary16 scale. Match NumPy/Accelerate's dense FMA order when FWHT
/// rounding could change a byte. Other BLAS kernels may round differently.
pub fn encode(comptime rate: Rate, values: *const [128]f32, codes: []u8, scale: *[2]u8, rotation: Rotation) !void {
    if (codes.len != rate.codeBytes()) return error.InvalidCodeLength;
    var rotated = values.*;
    const l1 = try rotate(&rotated);
    const rms = @sqrt(squaresSum(&rotated) / @as(f32, width) + epsilon);
    // Sequential FMA has at most 128 rounding steps, and the FWHT has
    // seven butterflies plus the final multiply. Bound the absolute
    // difference per coordinate by (gamma_128 + gamma_8) * norm * L1,
    // with room for the L1 reduction and subnormal rounding.
    const bound = if (l1 == 0) 0 else (l1 * normalization) * 8.5e-6 + 0x1p-136;
    if (std.math.isFinite(rms) and std.math.isFinite(bound)) {
        if (try quantize(rate, true, &rotated, rms, bound, codes, scale)) return;
    }
    switch (rotation) {
        inline else => |order| rotateDense(order, values, &rotated),
    }
    const dense_rms = @sqrt(squaresSum(&rotated) / @as(f32, width) + epsilon);
    if (!std.math.isFinite(dense_rms)) return error.ScaleOverflow;
    _ = try quantize(rate, false, &rotated, dense_rms, 0, codes, scale);
}

fn rotate(values: *[width]f32) !f32 {
    // The usual ascending-stride FWHT gives the signed Hadamard matrix
    // product, modulo floating-point operation ordering vs NumPy's BLAS.
    // The first two butterfly stages fit inside each SIMD vector.
    var l1: F32x4 = @splat(0);
    for (0..width / lanes) |i| {
        const offset = i * lanes;
        const input: F32x4 = values[offset..][0..lanes].*;
        if (!@reduce(.And, @abs(input) <= @as(F32x4, @splat(std.math.floatMax(f32))))) {
            return error.NonFiniteInput;
        }
        l1 += @abs(input);
        const v = input * @as(F32x4, signs[offset..][0..lanes].*);
        const a = @shuffle(f32, v, undefined, @Vector(lanes, i32){ 0, 0, 2, 2 });
        const b = @shuffle(f32, v, undefined, @Vector(lanes, i32){ 1, 1, 3, 3 });
        const stage = @select(f32, @Vector(lanes, bool){ true, false, true, false }, a + b, a - b);
        const c = @shuffle(f32, stage, undefined, @Vector(lanes, i32){ 0, 1, 0, 1 });
        const d = @shuffle(f32, stage, undefined, @Vector(lanes, i32){ 2, 3, 2, 3 });
        values[offset..][0..lanes].* = @select(f32, @Vector(lanes, bool){ true, true, false, false }, c + d, c - d);
    }
    inline for (.{ 4, 8, 16, 32, 64 }) |stride| {
        for (0..width / (2 * stride)) |group| {
            for (0..stride / lanes) |chunk| {
                const i = group * 2 * stride + chunk * lanes;
                const j = i + stride;
                const a: F32x4 = values[i..][0..lanes].*;
                const b: F32x4 = values[j..][0..lanes].*;
                const factor: F32x4 = @splat(if (stride == width / 2) normalization else 1.0);
                values[i..][0..lanes].* = (a + b) * factor;
                values[j..][0..lanes].* = (a - b) * factor;
            }
        }
    }
    return @reduce(.Add, l1);
}

const dense_width = 16;
const dense_matrix: [width / (dense_width * lanes)][width][dense_width]F32x4 align(64) = blk: {
    @setEvalBranchQuota(100_000);
    var matrix: [width / (dense_width * lanes)][width][dense_width]F32x4 = undefined;
    for (&matrix, 0..) |*tile, i| {
        for (tile, 0..) |*row, k| {
            for (row, 0..) |*v, j| {
                for (0..lanes) |lane| {
                    const col = i * dense_width * lanes + j * lanes + lane;
                    const h = if (@popCount(k & col) % 2 == 0) normalization else -normalization;
                    v[lane] = signs[k] * h;
                }
            }
        }
    }
    break :blk matrix;
};

fn rotateDense(comptime order: Rotation, input: *const [width]f32, output: *[width]f32) void {
    // GEMM accumulates in increasing input order. For GEMV, Accelerate
    // accumulates four interleaved streams, then combines (0+2) + (1+3).
    const streams = if (order == .gemv) 4 else 1;
    const vectors = dense_width / streams;
    for (&dense_matrix, 0..) |*matrix, i| {
        inline for (0..streams) |slice| {
            var acc: [streams][vectors]F32x4 = @splat(@splat(@splat(0)));
            for (0..width / streams) |group| {
                inline for (0..streams) |s| {
                    const k = group * streams + s;
                    const x: F32x4 = @splat(input[k]);
                    inline for (0..vectors) |j| acc[s][j] = @mulAdd(F32x4, x, matrix[k][slice * vectors + j], acc[s][j]);
                }
            }
            inline for (0..vectors) |j| {
                const v = if (order == .gemv) (acc[0][j] + acc[2][j]) + (acc[1][j] + acc[3][j]) else acc[0][j];
                output[(i * dense_width + slice * vectors + j) * lanes ..][0..lanes].* = v;
            }
        }
    }
}

// NumPy's contiguous float32 pairwise reduction uses eight running partials
// for a 128-element block, followed by this specific sum tree. Reordering
// additions (or fusing multiply-add) can shift the eventual FP16 rounding.
fn pairwiseTotal(lo: F32x4, hi: F32x4) f32 {
    const total = ((lo[0] + lo[1]) + (lo[2] + lo[3])) + ((hi[0] + hi[1]) + (hi[2] + hi[3]));
    // NumPy's add.reduce adds the pairwise result to its +0 identity.
    return 0.0 + total;
}

fn square(v: F32x4) F32x4 {
    return v * v;
}

fn squaresSum(values: *const [width]f32) f32 {
    var lo = square(values[0..4].*);
    var hi = square(values[4..8].*);
    for (1..width / 8) |group| {
        const offset = group * 8;
        lo += square(values[offset..][0..4].*);
        hi += square(values[offset + 4 ..][0..4].*);
    }
    return pairwiseTotal(lo, hi);
}

fn thresholds(comptime rate: Rate) [rate.codebook().len + 1]f32 {
    const book = rate.codebook();
    var cuts: [book.len + 1]f32 = undefined;
    cuts[0] = -std.math.inf(f32);
    for (0..book.len - 1) |i| {
        // Round the centroid sum to float32 before halving, like NumPy.
        cuts[i + 1] = 0.5 * (book[i] + book[i + 1]);
    }
    cuts[book.len] = std.math.inf(f32);
    return cuts;
}

fn findIndices(comptime rate: Rate, z: F32x4) U32x4 {
    var indices: U32x4 = @splat(0);
    const cuts = comptime thresholds(rate);
    inline for (cuts[1 .. cuts.len - 1]) |cut| {
        // searchsorted defaults to side='left': ties choose the lower index.
        indices += @select(u32, z > @as(F32x4, @splat(cut)), @as(U32x4, @splat(1)), @as(U32x4, @splat(0)));
    }
    return indices;
}

const Fit = struct { num: F32x4, den: F32x4, near_cut: bool };

fn fitChunk(comptime rate: Rate, comptime guard: bool, rot: F32x4, rms: F32x4, relative: F32x4, index_out: *[lanes]u8) Fit {
    const z = rot / rms;
    const indices = findIndices(rate, z);
    const book = comptime rate.codebook();
    const cuts = comptime thresholds(rate);
    var zq: F32x4 = undefined;
    var lower: F32x4 = undefined;
    var upper: F32x4 = undefined;
    inline for (0..lanes) |lane| {
        const i = indices[lane];
        index_out[lane] = @intCast(i);
        zq[lane] = book[i];
        if (guard) {
            lower[lane] = cuts[i];
            upper[lane] = cuts[i + 1];
        }
    }
    const near_cut = guard and @reduce(.Or, @min(z - lower, upper - z) <= relative * (@as(F32x4, @splat(1)) + @abs(z)));
    return .{ .num = z * zq, .den = zq * zq, .near_cut = near_cut };
}

fn quantize(comptime rate: Rate, comptime guard: bool, values: *const [width]f32, rms: f32, bound: f32, codes: []u8, scale: *[2]u8) !bool {
    var indices: [width]u8 = undefined;
    const divisor: F32x4 = @splat(rms);
    // The true RMS is 1-Lipschitz in the maximum coordinate error.
    // Allow extra error for both float32 RMS reductions and divisions.
    const relative: F32x4 = @splat(if (guard and bound > 0) 1.001 * (bound / rms) + 6e-6 else -1);
    var lo = fitChunk(rate, guard, values[0..4].*, divisor, relative, indices[0..4]);
    var hi = fitChunk(rate, guard, values[4..8].*, divisor, relative, indices[4..8]);
    if (guard and (lo.near_cut or hi.near_cut)) return false;
    for (1..width / 8) |group| {
        const offset = group * 8;
        const a = fitChunk(rate, guard, values[offset..][0..4].*, divisor, relative, indices[offset..][0..4]);
        const b = fitChunk(rate, guard, values[offset + 4 ..][0..4].*, divisor, relative, indices[offset + 4 ..][0..4]);
        if (guard and (a.near_cut or b.near_cut)) return false;
        lo.num += a.num;
        lo.den += a.den;
        hi.num += b.num;
        hi.den += b.den;
    }
    const num = pairwiseTotal(lo.num, hi.num);
    const den = pairwiseTotal(lo.den, hi.den) + epsilon;
    const gain = rms * (num / den);
    const effective_scale: f16 = @floatCast(gain);
    if (!std.math.isFinite(effective_scale)) {
        if (guard) return false;
        return error.ScaleOverflow;
    }
    const bits: u16 = @bitCast(effective_scale);
    if (guard and bound > 0) {
        // With identical codes the unfactored gain is dot(rot, q)/dot(q,q).
        // Cauchy-Schwarz bounds the change by bound * sqrt(128/dot(q,q)).
        // Allow for rounding in the actual (RMS-factored) computation, too.
        const error_bound = 1.01 * bound * @sqrt(128 / den) + 1e-5 * gain + 0x1p-136;
        const center: f32 = @floatCast(effective_scale);
        const next: f32 = if (bits == 0x7bff) 65536 else @floatCast(@as(f16, @bitCast(bits + 1)));
        if ((center + next) * 0.5 - gain <= error_bound) return false;
        if (bits != 0) {
            const prev: f32 = @floatCast(@as(f16, @bitCast(bits - 1)));
            if (gain - (prev + center) * 0.5 <= error_bound) return false;
        }
    }
    std.mem.writeInt(u16, scale, bits, .little);
    pack(rate, &indices, codes);
    return true;
}

fn pack(comptime rate: Rate, indices: *const [width]u8, codes: []u8) void {
    switch (rate) {
        .two => for (codes, 0..) |*out, i| {
            const g = indices[i * 4 ..][0..4];
            out.* = g[0] | (g[1] << 2) | (g[2] << 4) | (g[3] << 6);
        },
        .two_half => {
            for (codes[0 .. codes.len - 1], 0..) |*out, i| {
                const g = indices[i * 3 ..][0..3];
                out.* = g[0] + 6 * g[1] + 36 * g[2];
            }
            // Pad the final triple with one zero digit (128 == 42*3 + 2).
            codes[codes.len - 1] = indices[126] + 6 * indices[127];
        },
        .three => for (0..width / 8) |i| {
            var bits: u24 = 0;
            inline for (0..8) |j| bits |= @as(u24, indices[i * 8 + j]) << (j * 3);
            codes[i * 3 + 0] = @truncate(bits);
            codes[i * 3 + 1] = @truncate(bits >> 8);
            codes[i * 3 + 2] = @truncate(bits >> 16);
        },
        .four => for (codes, 0..) |*out, i| {
            out.* = indices[i * 2] | (indices[i * 2 + 1] << 4);
        },
    }
}

fn expectHex(hex: []const u8, actual: []const u8) !void {
    var expected: [64]u8 = undefined;
    try std.testing.expectEqualSlices(u8, try std.fmt.hexToBytes(&expected, hex), actual);
}

test "Python Hayate non-impulse codes and little-endian scales" {
    // Goldens from HayateQuantizer(bpw=rate, block_size=128, seed=777).
    // The alternate magnitudes land within float32 rounding distance of a
    // binary16 tie; sequential (instead of pairwise) summation rounds those
    // scales to an adjacent half value, without affecting the packed codes.
    const fixtures = .{
        .{ Rate.two, "6ab89c587e9995ab984979c5aa99540664445d6595b3a4b591db3a2b28b4562a", "b63c", 2987, "de52" },
        .{ Rate.two_half, "826e177d5bc7599f32ab397b149e2f92a57b3831104e0f4962562d79954b5d8b5087863f82722d8c33a403", "b43c", 3291, "8e53" },
        .{ Rate.three, "25079ef82a4af427ae93e892a13862eba5a165bb8ed2d401190761f3a651d2e894592b99cbe8cea465122215999dc612", "9b3c", 64, "9b3c" },
        .{ Rate.four, "8a69818ed1a78445d87e85b65794bc8994958770b64e64b18aaaa69744476b1163694170b777754844872d8b72aa458d3697acc6884c8c288448539d6a75a818", "9a3c", 4279, "cf54" },
    };
    inline for (fixtures) |fixture| {
        const rate = fixture[0];
        var codes: [rate.codeBytes()]u8 = undefined;
        var scale: [2]u8 = undefined;
        for ([_]f32{ 64, fixture[3] }, [_][]const u8{ fixture[2], fixture[4] }) |numerator, expected_scale| {
            var values: [width]f32 = undefined;
            for (&values, 0..) |*x, i| {
                const n = @as(i32, @intCast((i * 73 + 19) % 251)) - 125;
                x.* = @as(f32, @floatFromInt(n)) * (numerator / 4096);
            }
            try encode(rate, &values, &codes, &scale, .gemm);
            try expectHex(fixture[1], &codes);
            try expectHex(expected_scale, &scale);
        }
    }
}

test "float32 threshold bit patterns and lower ties, including signed zero" {
    // Exact midpoint bit patterns from the Python Hayate quantizer.
    const fixtures = .{
        .{ Rate.two, [_]u32{ 0xbf7b4a24, 0, 0x3f7b4a24 } },
        .{ Rate.two_half, [_]u32{ 0xbfb73d08, 0xbf2c5048, 0, 0x3f2c5048, 0x3fb73d08 } },
        .{ Rate.three, [_]u32{ 0xbfdfbb30, 0xbf8664c3, 0xbf00240b, 0, 0x3f00240b, 0x3f8664c3, 0x3fdfbb30 } },
        .{ Rate.four, [_]u32{
            0xc019a6b5, 0xbfebf7cf, 0xbfb7f2e4, 0xbf8cb439, 0xbf4caf4f, 0xbf05bc02, 0xbe8432ca, 0,
            0x3e8432ca, 0x3f05bc02, 0x3f4caf4f, 0x3f8cb439, 0x3fb7f2e4, 0x3febf7cf, 0x4019a6b5,
        } },
    };
    inline for (fixtures) |fixture| {
        for (fixture[1], 0..) |bits, i| {
            const negative = bits >> 31 != 0;
            const below: f32 = @bitCast(if (bits == 0) @as(u32, 0x80000001) else if (negative) bits + 1 else bits - 1);
            const at: f32 = @bitCast(bits);
            const above: f32 = @bitCast(if (negative) bits - 1 else bits + 1);
            const indices = findIndices(fixture[0], .{ below, at, above, -0.0 });
            const lower: u32 = @intCast(i);
            try std.testing.expectEqual(lower, indices[0]);
            try std.testing.expectEqual(lower, indices[1]);
            try std.testing.expectEqual(lower + 1, indices[2]);
            try std.testing.expectEqual(@as(u32, fixture[1].len / 2), indices[3]);
        }
    }
}

test "zero blocks, invalid output length, and non-finite or overflowing weights" {
    var values: [width]f32 = @splat(0);
    var codes: [43]u8 = undefined;
    var scale: [2]u8 = undefined;
    try encode(.two_half, &values, &codes, &scale, .gemm);
    try std.testing.expectEqual([2]u8{ 0, 0 }, scale);
    try std.testing.expectEqual(@as([42]u8, @splat(86)), codes[0..42].*);
    try std.testing.expectEqual(@as(u8, 14), codes[42]);
    try std.testing.expectError(error.InvalidCodeLength, encode(.two_half, &values, codes[1..], &scale, .gemm));

    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        values = @splat(0);
        values[127] = bad;
        try std.testing.expectError(error.NonFiniteInput, encode(.two_half, &values, &codes, &scale, .gemm));
    }
    // Overflow in the FWHT, the RMS reduction, and the final FP16 conversion.
    values = @splat(std.math.floatMax(f32));
    try std.testing.expectError(error.ScaleOverflow, encode(.two_half, &values, &codes, &scale, .gemm));
    for ([_]f32{ 1e20, 1e6 }) |bad| {
        values = @splat(0);
        values[0] = bad;
        try std.testing.expectError(error.ScaleOverflow, encode(.two_half, &values, &codes, &scale, .gemm));
    }
}
