//! Four-stream HC. Weights is the flat export's gated HC; V41Weights is
//! the published model's threaded Sinkhorn mHC. Both are [stream, hidden].
const std = @import("std");
const math = @import("deepseek_math.zig");
const config = @import("deepseek_config.zig");
const Matrix = math.Matrix;
const streams = config.streams;

pub const Weights = struct {
    norm: []const f32, // [hidden] shared, or [4 * hidden] per stream
    down: Matrix, // [rank, 4 * hidden]
    up: Matrix, // [4 * hidden, rank]
    injection: ?Matrix = null, // [4, 4 * hidden]; absent for final collapse

    /// Compute one collapse and optional injection gates. `scratch` is
    /// [4 * hidden + rank] floats; all buffers must be disjoint.
    pub fn collapse(self: Weights, residual: []const f32, mixed: []f32, injection: ?*[streams]f32, scratch: []f32, eps: f32) !void {
        try math.checkEps(eps);
        const hidden = mixed.len;
        const width = try math.count(streams, hidden);
        const rank = self.down.rows;
        if (residual.len != width or scratch.len != try std.math.add(usize, width, rank) or
            (self.norm.len != hidden and self.norm.len != width) or
            ((self.injection == null) != (injection == null))) return error.InvalidShape;
        try self.down.check(rank, width);
        try self.up.check(width, rank);
        if (self.injection) |w| try w.check(streams, width);
        const normed = scratch[0..width];
        const low_rank = scratch[width..];
        for (0..streams) |s| {
            const base = s * hidden;
            const norm_w = if (self.norm.len == hidden) self.norm else self.norm[base..][0..hidden];
            math.rms(residual[base..][0..hidden], norm_w, normed[base..][0..hidden], eps);
        }
        self.down.project(normed, low_rank);
        for (low_rank) |*x| x.* = math.silu(x.* * 0.25);
        for (mixed, 0..) |*x, c| {
            var acc: f32 = 0;
            for (0..streams) |s| {
                const i = s * hidden + c;
                acc += math.sigmoid(math.dot(low_rank, self.up.row(i))) * normed[i];
            }
            x.* = acc * 0.25;
        }
        if (self.injection) |w| {
            w.project(normed, injection.?);
            for (injection.?) |*gate| gate.* = 2 * math.sigmoid(gate.* * 0.25);
        }
    }
};

/// In-place injection. The sublayer's output must not alias the residual.
pub fn inject(residual: []f32, sublayer: []const f32, injection: [streams]f32) !void {
    if (residual.len != try math.count(streams, sublayer.len)) return error.InvalidShape;
    for (injection, 0..) |gate, s| for (sublayer, residual[s * sublayer.len ..][0..sublayer.len]) |x, *r| {
        r.* += gate * x;
    };
}

pub const PreMix = [streams]f32;
pub const initial_pre: PreMix = .{ 1, 0, 0, 0 };
pub const mix_count = (2 + streams) * streams;

pub const V41Weights = struct {
    function: math.Linear, // hc_{attn,ffn}_fn [24, 4*hidden]
    scale: [3]f32, // pre, post, comb
    base: [mix_count]f32,

    pub fn check(self: V41Weights, hidden: usize) !void {
        try self.function.check(mix_count, try math.count(streams, hidden));
    }

    /// The pre mix produced here is consumed at the *next* sublayer. The
    /// current sublayer uses the preceding mix (identity for first attention).
    pub fn mixes(self: V41Weights, residual: []const f32, norm_eps: f32, hc_eps: f32, iters: usize) Mixes {
        const inv = math.rmsInv(residual, norm_eps);
        var raw: [mix_count]f32 = undefined;
        self.function.project(residual, &raw);
        var out: Mixes = undefined;
        for (0..streams) |s| {
            out.pre[s] = math.sigmoid((raw[s] * inv) * self.scale[0] + self.base[s]) + hc_eps;
            const p = streams + s;
            out.post[s] = 2 * math.sigmoid((raw[p] * inv) * self.scale[1] + self.base[p]);
        }
        for (0..streams) |from| {
            for (0..streams) |to| {
                const p = 2 * streams + from * streams + to;
                out.comb[from][to] = (raw[p] * inv) * self.scale[2] + self.base[p];
            }
        }
        sinkhorn(&out.comb, iters, hc_eps);
        return out;
    }
};

pub const Mixes = struct {
    pre: PreMix,
    post: [streams]f32,
    comb: [streams][streams]f32, // [source stream][destination stream]
};

fn sinkhorn(comb: *[streams][streams]f32, iters: usize, eps: f32) void {
    std.debug.assert(iters > 0);
    for (comb) |*row| {
        var max: f32 = -std.math.inf(f32);
        for (row) |v| max = @max(max, v);
        var sum: f32 = 0;
        for (row) |*v| {
            v.* = @exp(v.* - max);
            sum += v.*;
        }
        for (row) |*v| v.* = v.* / sum + eps;
    }
    normalizeColumns(comb, eps);
    for (1..iters) |_| {
        for (comb) |*row| {
            var sum: f32 = eps;
            for (row) |v| sum += v;
            for (row) |*v| v.* /= sum;
        }
        normalizeColumns(comb, eps);
    }
}

fn normalizeColumns(comb: *[streams][streams]f32, eps: f32) void {
    for (0..streams) |to| {
        var sum: f32 = eps;
        for (comb) |row| sum += row[to];
        for (comb) |*row| row[to] /= sum;
    }
}

pub fn collapse(residual: []const f32, pre: PreMix, output: []f32, precision: math.Precision) void {
    std.debug.assert(residual.len == streams * output.len);
    for (output, 0..) |*x, c| {
        var acc: f32 = 0;
        for (pre, 0..) |gate, s| acc += residual[s * output.len + c] * gate;
        x.* = acc;
    }
    precision.cast(output);
}

/// In-place `comb.T * residual + post * value`. Each channel's streams are
/// gathered before writing it, so no overwritten stream enters its own mix.
pub fn combine(residual: []f32, m: Mixes, value: []const f32, precision: math.Precision) void {
    std.debug.assert(residual.len == streams * value.len);
    for (value, 0..) |x, c| {
        var src: [streams]f32 = undefined;
        for (&src, 0..) |*v, s| v.* = residual[s * value.len + c];
        for (m.post, 0..) |post, to| {
            var mixed: f32 = 0;
            for (src, 0..) |v, from| mixed += m.comb[from][to] * v;
            residual[to * value.len + c] = mixed + post * x;
        }
    }
    precision.cast(residual);
}

const t = std.testing;
test "4-stream nonlinear collapse, final collapse, and gated injection match NumPy" {
    var w: Weights = .{
        .norm = &.{ 0.1, -0.2, 0.3, -0.4, 0.5, 0.2, 0.0, -0.1 },
        .down = .{ .rows = 2, .cols = 8, .data = &.{ 1, 0, 0, 1, 0, 1, 1, 0, 0, -2, 0, 0, 1, 0, 0, -1 } },
        .up = .{ .rows = 8, .cols = 2, .data = &.{ 0, 1, 2, -1, 1, -2, 3, 0, 0, 1, -1, 1, -2, 2, 1, 1 } },
        .injection = .{ .rows = 4, .cols = 8, .data = &.{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, -1, 1, 0, 0, 0, 0, 3 } },
    };
    var residual = [_]f32{ 1, -2, 3, 1, -2, 4, 1, 1 };
    var mixed: [2]f32 = undefined;
    var gates: [4]f32 = undefined;
    var scratch: [10]f32 = undefined;
    try w.collapse(&residual, &mixed, &gates, &scratch, 1e-6);
    // NumPy f64 oracle: group-wise RMS, low-rank SiLU, sigmoid up-mix,
    // stream average; injection computed from the normalized flat input.
    const expected_mixed = [_]f32{ 0.30508200, 0.14560103 };
    const expected_gates = [_]f32{ 1.26984743, 0.84506233, 0.88049724, 1.59282294 };
    for (expected_mixed, mixed) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
    for (expected_gates, gates) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
    w.injection = null;
    var final: [2]f32 = undefined;
    try t.expectError(error.InvalidShape, w.collapse(&residual, &final, &gates, &scratch, 1e-6));
    try w.collapse(&residual, &final, null, &scratch, 1e-6);
    try t.expectEqual(mixed, final);
    try inject(&residual, &.{ 2, -1 }, gates);
    const expected_residual = [_]f32{ 3.53969487, -3.26984743, 4.69012466, 0.15493767, -0.23900551, 3.11950276, 4.18564589, -0.59282294 };
    for (expected_residual, residual) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
}
