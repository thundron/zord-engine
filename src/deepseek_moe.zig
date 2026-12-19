//! Scalar reference for the DeepSeek export's separate gate/up/down EXL3
//! mul1 experts. Supports 384 experts and up to 8 routes without inheriting
//! Qwen's packed gate_up or shared scalar gate. This is not a GPU dispatch
//! path. Projection rounding mirrors the native BF16 epilogue, but scalar
//! dot order is not a bit-exact Metal reduction oracle. V41Weights below
//! implements the published graph separately (sqrt-softplus + clamped SwiGLU).
const std = @import("std");
const config = @import("deepseek_config.zig");
const exl3 = @import("exl3.zig");
const math = @import("deepseek_math.zig");
const Allocator = std.mem.Allocator;

pub const Routes = struct {
    ids: [config.export_top_k_limit]u32 = @splat(0xffffffff),
    weights: [config.export_top_k_limit]f32 = @splat(0),
    count: usize = 0,
};

/// The flat Zord export uses unbiased probabilities for the mixture, even
/// when correction bias changes sigmoid selection. Softmax ignores bias.
/// Unlike MX argpartition, this orders the set deterministically: higher
/// selection score first, then lower expert ID on ties.
pub fn route(logits: []const f32, bias: ?[]const f32, kind: config.Routing, k: usize, normalize: bool) !Routes {
    if (logits.len > config.export_expert_limit or k == 0 or k > config.export_top_k_limit or k > logits.len)
        return error.InvalidRoutes;
    if (bias) |b| if (b.len != logits.len) return error.InvalidShape;
    var result: Routes = .{};
    var selection: [config.export_top_k_limit]f32 = @splat(-std.math.inf(f32));
    var max_logit: f32 = -std.math.inf(f32);
    for (logits) |x| {
        if (!std.math.isFinite(x)) return error.InvalidRouterScore;
        max_logit = @max(max_logit, x);
    }
    var denom: f32 = 0;
    if (kind == .softmax) for (logits) |x| {
        denom += @exp(x - max_logit);
    };
    for (logits, 0..) |x, id| {
        const prob = switch (kind) {
            .sigmoid => math.sigmoid(x),
            .softmax => @exp(x - max_logit) / denom,
        };
        const score = switch (kind) {
            .sigmoid => prob + if (bias) |b| b[id] else 0,
            // Monotonic logits preserve softmax top-k ordering even when a
            // non-leading probability underflows to zero.
            .softmax => x,
        };
        if (!std.math.isFinite(score)) return error.InvalidRouterScore;
        var slot: usize = 0;
        while (slot < result.count and score <= selection[slot]) : (slot += 1) {}
        if (slot == k) continue;
        result.count = @min(result.count + 1, k);
        var j = result.count - 1;
        while (j > slot) : (j -= 1) {
            selection[j] = selection[j - 1];
            result.ids[j] = result.ids[j - 1];
            result.weights[j] = result.weights[j - 1];
        }
        selection[slot] = score;
        result.ids[slot] = @intCast(id);
        result.weights[slot] = prob;
    }
    if (normalize) {
        var sum: f32 = 0;
        for (result.weights[0..k]) |w| sum += w;
        for (result.weights[0..k]) |*w| w.* /= @max(sum, 1e-12);
    }
    return result;
}

/// Published V4.1 text routing. The correction bias only selects experts;
/// the unbiased sqrt-softplus values weight the mixture. Exact ties choose
/// the lower expert ID (upstream torch.topk does not specify tie order).
pub fn routeV41(logits: []const f32, bias: []const f32, k: usize, normalize: bool, scale: f32) !Routes {
    if (logits.len > config.export_expert_limit or k == 0 or k > config.export_top_k_limit or
        k > logits.len or bias.len != logits.len or !std.math.isFinite(scale) or scale <= 0)
        return error.InvalidRoutes;
    var result: Routes = .{};
    var selection: [config.export_top_k_limit]f32 = @splat(-std.math.inf(f32));
    for (logits, bias, 0..) |x, correction, id| {
        if (!std.math.isFinite(x) or !std.math.isFinite(correction)) return error.InvalidRouterScore;
        const prob = @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(x))));
        const score = prob + correction;
        if (!std.math.isFinite(score)) return error.InvalidRouterScore;
        var slot: usize = 0;
        while (slot < result.count and score <= selection[slot]) : (slot += 1) {}
        if (slot == k) continue;
        result.count = @min(result.count + 1, k);
        var j = result.count - 1;
        while (j > slot) : (j -= 1) {
            selection[j] = selection[j - 1];
            result.ids[j] = result.ids[j - 1];
            result.weights[j] = result.weights[j - 1];
        }
        selection[slot] = score;
        result.ids[slot] = @intCast(id);
        result.weights[slot] = prob;
    }
    var sum: f32 = 1;
    if (normalize and k > 1) {
        sum = 0;
        for (result.weights[0..k]) |w| sum += w;
        sum += 1e-20;
    }
    for (result.weights[0..k]) |*w| w.* = (w.* / sum) * scale;
    return result;
}

pub fn routeConfiguredV41(c: config.V41Config, logits: []const f32, correction: []const f32) !Routes {
    switch (c.scoring_func) {
        .sqrtsoftplus => return routeV41(logits, correction, c.num_experts_per_tok, c.norm_topk_prob, c.routed_scaling_factor),
        .softmax => {
            // Conventional softmax selects by logits, not the correction
            // vector intended for the published sqrt-softplus router.
            var routes = try route(logits, null, .softmax, c.num_experts_per_tok, c.norm_topk_prob and c.num_experts_per_tok > 1);
            for (routes.weights[0..routes.count]) |*w| w.* *= c.routed_scaling_factor;
            return routes;
        },
    }
}

pub const V41Expert = struct {
    gate: math.Linear, // w1
    down: math.Linear, // w2
    up: math.Linear, // w3

    fn check(self: V41Expert, hidden: usize, intermediate: usize) !void {
        try self.gate.check(intermediate, hidden);
        try self.up.check(intermediate, hidden);
        try self.down.check(hidden, intermediate);
    }

    fn forward(self: V41Expert, x: []const f32, out: []f32, gate: []f32, up: []f32, coefficient: f32, limit: f32, p: math.Precision) void {
        p.project(self.gate, x, gate);
        p.project(self.up, x, up);
        for (gate, up) |*g, u| {
            const a = if (limit > 0) @min(g.*, limit) else g.*;
            const b = if (limit > 0) std.math.clamp(u, -limit, limit) else u;
            g.* = (math.silu(a) * b) * coefficient;
        }
        // Router weighting precedes the rounding and the down projection.
        p.cast(gate);
        p.project(self.down, gate, out);
    }
};

pub const V41Weights = struct {
    router: math.Linear,
    selection_bias: []const f32,
    experts: []const V41Expert,
    shared: V41Expert,

    pub fn check(self: V41Weights, c: config.V41Config) !void {
        if (self.selection_bias.len != c.n_routed_experts or self.experts.len != c.n_routed_experts)
            return error.InvalidShape;
        try self.router.check(c.n_routed_experts, c.hidden_size);
        for (self.selection_bias) |v| if (!std.math.isFinite(v)) return error.InvalidRouterScore;
        for (self.experts) |e| try e.check(c.hidden_size, c.moe_intermediate_size);
        try self.shared.check(c.hidden_size, c.moe_intermediate_size);
    }

    pub const Scratch = struct {
        gate: []f32,
        up: []f32,
        row: []f32,

        pub fn init(a: Allocator, c: config.V41Config) !Scratch {
            const gate = try a.alloc(f32, c.moe_intermediate_size);
            errdefer a.free(gate);
            const up = try a.alloc(f32, c.moe_intermediate_size);
            errdefer a.free(up);
            return .{ .gate = gate, .up = up, .row = try a.alloc(f32, c.hidden_size) };
        }
    };

    /// Checked graph-owned weights and scratch. A route error is returned
    /// before writing output. Sum expert outputs in ascending expert order.
    pub fn forward(self: V41Weights, c: config.V41Config, p: math.Precision, input: []const f32, out: []f32, scratch: Scratch) !void {
        var logits: [config.export_expert_limit]f32 = undefined;
        self.router.project(input, logits[0..self.experts.len]); // stays FP32
        const routes = try routeConfiguredV41(c, logits[0..self.experts.len], self.selection_bias);
        @memset(out, 0);
        for (self.experts, 0..) |expert, id| {
            const slot = std.mem.indexOfScalar(u32, routes.ids[0..routes.count], @intCast(id)) orelse continue;
            expert.forward(input, scratch.row, scratch.gate, scratch.up, routes.weights[slot], c.swiglu_limit, p);
            for (out, scratch.row) |*y, v| y.* += v;
        }
        self.shared.forward(input, scratch.row, scratch.gate, scratch.up, 1, c.swiglu_limit, p);
        for (out, scratch.row) |*y, v| y.* += v;
        p.cast(out);
    }
};

/// Byte-addressed native EXL3 matrix descriptor and its retained shard view.
/// The codebook must already have been identified as mul1 by the caller.
/// A Matrix only validates its local byte layout; it does not load an index
/// or infer tensor shapes/codebook from a checkpoint.
pub const PackedMatrix = struct {
    shard: []const u8,
    desc: exl3.Matrix,
    k: usize,
    n: usize,

    pub fn check(self: PackedMatrix, k: usize, n: usize) !void {
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or self.k != k or self.n != n)
            return error.InvalidShape;
        const d = self.desc;
        switch (d.rate_x2) {
            2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 => {},
            else => return error.UnsupportedExl3Rate,
        }
        if (d.formats >> 8 != 0) return error.UnsupportedExl3Dtype;
        const bytes_per_ring = @as(usize, d.rate_x2) * 16;
        const tiles = try math.count(k / 16, n / 16);
        try self.checkSpan(d.trellis, try math.count(tiles, bytes_per_ring));
        try self.checkMeta(d.suh, @truncate(d.formats), k, false);
        try self.checkMeta(d.svh, @truncate(d.formats >> 2), n, false);
        try self.checkMeta(d.scale, @truncate(d.formats >> 4), n, true);
        try self.checkMeta(d.bias, @truncate(d.formats >> 6), n, true);
    }

    fn checkSpan(self: PackedMatrix, offset: u32, bytes: usize) !void {
        if (offset == exl3.missing_offset or offset > self.shard.len or bytes > self.shard.len - offset)
            return error.InvalidExl3Span;
    }

    fn checkMeta(self: PackedMatrix, offset: u32, fmt: u2, len: usize, optional: bool) !void {
        const size: usize = switch (fmt) {
            0, 1 => 2,
            2 => 4,
            3 => return error.UnsupportedExl3Dtype,
        };
        if (optional and offset == exl3.missing_offset) return;
        try self.checkSpan(offset, try math.count(len, size));
    }

    fn meta(self: PackedMatrix, offset: u32, fmt: u2, i: usize) f32 {
        const bytes = self.shard[offset..];
        return switch (fmt) {
            0 => @as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little))),
            1 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16),
            2 => @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little)),
            3 => unreachable,
        };
    }

    /// Scalar BF16 projection. `input` is rounded to BF16 on entry. `tmp`
    /// has at least K floats; all buffers must be mutually disjoint.
    pub fn project(self: PackedMatrix, input: []const f32, output: []f32, tmp: []f32) !void {
        try self.check(input.len, output.len);
        if (tmp.len < input.len) return error.InvalidShape;
        self.projectChecked(input, output, tmp[0..input.len]);
    }

    fn projectChecked(self: PackedMatrix, input: []const f32, output: []f32, rotated: []f32) void {
        const d = self.desc;
        for (input, rotated, 0..) |x, *y, i| y.* = roundBF16(x) * self.meta(d.suh, @truncate(d.formats), i);
        had128(rotated);
        @memset(output, 0);
        const bytes_per_ring = @as(usize, d.rate_x2) * 16;
        const n_tiles = self.n / 16;
        for (0..self.k / 16) |r| for (0..n_tiles) |c| {
            const base = @as(usize, d.trellis) + (r * n_tiles + c) * bytes_per_ring;
            const ring = self.shard[base..][0..bytes_per_ring];
            const xs = rotated[r * 16 ..][0..16];
            const ys = output[c * 16 ..][0..16];
            for (0..32) |lane| {
                const input_base = 2 * (lane & 3);
                const column = lane >> 2;
                inline for (.{ 0, 1, 8, 9 }, 0..) |delta, j| {
                    const x = xs[input_base + delta];
                    const a = decodeMul1(ringState(ring, d.rate_x2, lane, j));
                    const b = decodeMul1(ringState(ring, d.rate_x2, lane, 4 + j));
                    ys[column] = @mulAdd(f32, x, a, ys[column]);
                    ys[column + 8] = @mulAdd(f32, x, b, ys[column + 8]);
                }
            }
        };
        had128(output);
        for (output, 0..) |*y, i| {
            y.* *= self.meta(d.svh, @truncate(d.formats >> 2), i);
            if (d.scale != exl3.missing_offset) y.* *= self.meta(d.scale, @truncate(d.formats >> 4), i);
            y.* = roundBF16(y.*);
            if (d.bias != exl3.missing_offset) y.* = roundBF16(y.* + roundBF16(self.meta(d.bias, @truncate(d.formats >> 6), i)));
        }
    }
};

const roundBF16 = math.roundBF16;

fn had128(buf: []f32) void {
    for (0..buf.len / 128) |block| {
        const xs = buf[block * 128 ..][0..128];
        var stride: usize = 1;
        while (stride < 128) : (stride *= 2) {
            var base: usize = 0;
            while (base < 128) : (base += 2 * stride) for (0..stride) |i| {
                const a = xs[base + i];
                const b = xs[base + stride + i];
                xs[base + i] = a + b;
                xs[base + stride + i] = a - b;
            };
        }
        for (xs) |*x| x.* *= 0.08838834764831844;
    }
}

/// Within a tile, serialized words are LE but the state windows read them
/// MSB-first; first lane's history wraps to the last word of the same tile.
fn ringState(ring: []const u8, rate_x2: u32, lane: usize, j: usize) u16 {
    const word_count = ring.len / 4;
    const bit_len = word_count * 32;
    const begin = (bit_len + lane * word_count + ((j + 1) * rate_x2) / 2 - 16) % bit_len;
    const word_offset = begin / 32;
    const bit_offset: u5 = @truncate(begin);
    const a = std.mem.readInt(u32, ring[word_offset * 4 ..][0..4], .little);
    if (bit_offset <= 16) return @truncate(a >> (16 - bit_offset));
    const b = std.mem.readInt(u32, ring[((word_offset + 1) % word_count) * 4 ..][0..4], .little);
    return @truncate((a << (bit_offset - 16)) | (b >> @as(u5, @intCast(48 - @as(u6, bit_offset)))));
}

fn decodeMul1(state: u16) f32 {
    const x = @as(u32, state) *% 0x83dcd12d;
    const pairs = (x & 0x00ff00ff) + ((x >> 8) & 0x00ff00ff);
    const sum = (pairs & 65535) + (pairs >> 16);
    const a: f16 = @bitCast(@as(u16, @intCast(0x6400 + sum)));
    const b: f16 = @bitCast(@as(u16, 0x1eee));
    const c: f16 = @bitCast(@as(u16, 0xc931));
    const out: f16 = @floatCast(@mulAdd(f32, a, b, c));
    return out;
}

pub const Expert = struct {
    gate: PackedMatrix,
    up: PackedMatrix,
    down: PackedMatrix,

    fn check(self: Expert, k: usize, mid: usize) !void {
        try self.gate.check(k, mid);
        try self.up.check(k, mid);
        try self.down.check(mid, k);
    }

    fn project(self: Expert, x: []const f32, gate: []f32, up: []f32, row: []f32, rotated: []f32) void {
        self.gate.projectChecked(x, gate, rotated[0..x.len]);
        self.up.projectChecked(x, up, rotated[0..x.len]);
        for (gate, up) |*g, u| g.* = roundBF16(math.silu(g.*) * u);
        self.down.projectChecked(gate, row, rotated[0..gate.len]);
    }
};

/// Borrowed checked matrix descriptors. Keep descriptors and byte slices
/// immutable and alive through use. The shared FFN is not router weighted.
pub const Bank = struct {
    k: usize,
    mid: usize,
    experts: []const Expert,
    shared: ?Expert,

    pub fn init(k: usize, mid: usize, exps: []const Expert, shared: ?Expert) !Bank {
        if (exps.len == 0 or exps.len > config.export_expert_limit) return error.InvalidRoutes;
        for (exps) |e| try e.check(k, mid);
        if (shared) |e| try e.check(k, e.gate.n);
        return .{ .k = k, .mid = mid, .experts = exps, .shared = shared };
    }

    /// Accumulate f32 route contributions in caller-supplied slot order;
    /// returns f32 before any residual injection/BF16 cast. Input/output
    /// must be disjoint; errors do not modify output.
    pub fn forward(self: Bank, a: Allocator, input: []const f32, routes: Routes, out: []f32) !void {
        if (input.len != self.k or out.len != self.k) return error.InvalidShape;
        if (routes.count == 0 or routes.count > config.export_top_k_limit) return error.InvalidRoutes;
        for (routes.ids[0..routes.count], routes.weights[0..routes.count]) |id, w|
            if (id >= self.experts.len or !std.math.isFinite(w) or w < 0) return error.InvalidRoutes;
        const max_mid = @max(self.mid, if (self.shared) |e| e.gate.n else 0);
        const rotated_size = @max(self.k, max_mid);
        const tmp = try a.alloc(f32, try std.math.add(usize, try math.count(2, max_mid), try std.math.add(usize, self.k, rotated_size)));
        defer a.free(tmp);
        const gate = tmp[0..max_mid];
        const up = tmp[max_mid..][0..max_mid];
        const row = tmp[2 * max_mid ..][0..self.k];
        const rotated = tmp[2 * max_mid + self.k ..];
        @memset(out, 0);
        for (routes.ids[0..routes.count], routes.weights[0..routes.count]) |id, w| {
            self.experts[id].project(input, gate[0..self.mid], up[0..self.mid], row, rotated);
            for (out, row) |*sum, value| sum.* += value * w;
        }
        if (self.shared) |e| {
            const mid = e.gate.n;
            e.project(input, gate[0..mid], up[0..mid], row, rotated);
            for (out, row) |*sum, value| sum.* += value;
        }
    }
};

const t = std.testing;
test "384-expert top-8 sigmoid selection bias does not leak into routed probability" {
    var logits: [384]f32 = @splat(-20);
    var bias: [384]f32 = @splat(0);
    logits[383] = -1;
    bias[383] = 2;
    logits[382] = 4;
    for (1..9) |i| logits[i] = 1;
    const r = try route(&logits, &bias, .sigmoid, 8, true);
    try t.expectEqual([_]u32{ 383, 382, 1, 2, 3, 4, 5, 6 }, r.ids);
    const den = math.sigmoid(-1) + math.sigmoid(4) + 6 * math.sigmoid(1);
    try t.expectApproxEqAbs(math.sigmoid(-1) / den, r.weights[0], 1e-7);
    try t.expectApproxEqAbs(math.sigmoid(4) / den, r.weights[1], 1e-7);
    var sum: f32 = 0;
    for (r.weights) |p| sum += p;
    try t.expectApproxEqAbs(@as(f32, 1), sum, 1e-6);
    const s = try route(&.{ 1000, 998, 999 }, &.{ 100, -100, 100 }, .softmax, 2, false);
    try t.expectEqualSlices(u32, &.{ 0, 2, 0xffffffff }, s.ids[0..3]);
    try t.expectApproxEqAbs(@as(f32, 0.66524096), s.weights[0], 1e-7);
    try t.expectApproxEqAbs(@as(f32, 0.24472847), s.weights[1], 1e-7);
    try t.expectError(error.InvalidRoutes, route(&logits, null, .sigmoid, 9, true));
    try t.expectError(error.InvalidRouterScore, route(&.{std.math.nan(f32)}, null, .sigmoid, 1, false));
}

test "EXL3 circular ring states across fractional rates and word boundaries" {
    var ring: [256]u8 = undefined;
    for (&ring, 0..) |*byte, i| byte.* = @truncate(i * 43 + 17);
    // Independent bit-at-a-time definition, not the two-word implementation.
    for ([_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 }) |rate| {
        const tile = ring[0 .. rate * 16];
        const bits = tile.len * 8;
        for (0..32) |lane| for (0..8) |j| {
            const start = bits + lane * (bits / 32) + ((j + 1) * rate) / 2 - 16;
            var state: u16 = 0;
            for (0..16) |b| {
                const pos = (start + b) % bits;
                const byte = tile[(pos / 32) * 4 + 3 - (pos % 32) / 8];
                state = (state << 1) | ((byte >> @as(u3, @intCast(7 - pos % 8))) & 1);
            }
            try t.expectEqual(state, ringState(tile, rate, lane, j));
        };
    }
    try t.expectEqual(@as(f32, -3.453125), decodeMul1(0));
    try t.expectEqual(@as(f32, -0.6513671875), decodeMul1(65535));
    try t.expectEqual(@as(f32, -0.935546875), decodeMul1(0x137a));
}

const packed_max_bytes = 1 + 64 * 8 * 16 + 128 * (2 + 2 + 4 + 2);

fn makePacked(buf: *[packed_max_bytes]u8, rate: u32, seed: usize) PackedMatrix {
    const trellis_len = 64 * rate * 16;
    const suh = 1 + trellis_len;
    const svh = suh + 128 * 2;
    const scale = svh + 128 * 2;
    const bias = scale + 128 * 4;
    const size = bias + 128 * 2;
    for (buf[1..suh], 0..) |*b, i| b.* = @truncate((i * 13 + seed * 23) ^ (i >> 3) ^ (i >> 8));
    for (0..128) |i| {
        std.mem.writeInt(u16, buf[suh + i * 2 ..][0..2], if ((i + seed) % 3 == 0) 0xbc00 else 0x3c00, .little);
        std.mem.writeInt(u16, buf[svh + i * 2 ..][0..2], if ((i ^ seed) & 1 != 0) 0xbf80 else 0x3f80, .little);
        const sc: f32 = @as(f32, @floatFromInt((i + seed) % 7 + 1)) * 0.015625;
        const b: f16 = @as(f16, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.03125;
        std.mem.writeInt(u32, buf[scale + i * 4 ..][0..4], @bitCast(sc), .little);
        std.mem.writeInt(u16, buf[bias + i * 2 ..][0..2], @bitCast(b), .little);
    }
    return .{
        .shard = buf[0..size],
        .desc = .{ .trellis = 1, .suh = suh, .svh = svh, .scale = scale, .bias = bias, .rate_x2 = rate, .formats = exl3.format(.f16, .bf16, .f32, .f16) },
        .k = 128,
        .n = 128,
    };
}

test "mixed 1.5/3.5/4-bit separate EXL3 experts and shared SwiGLU match dense expansion" {
    var gate_buf: [packed_max_bytes]u8 = undefined;
    var up_buf: [packed_max_bytes]u8 = undefined;
    var down_buf: [packed_max_bytes]u8 = undefined;
    const a: Expert = .{ .gate = makePacked(&gate_buf, 3, 1), .up = makePacked(&up_buf, 7, 5), .down = makePacked(&down_buf, 8, 7) };
    const b: Expert = .{ .gate = a.up, .up = a.gate, .down = a.down };
    var experts: [384]Expert = @splat(a);
    experts[383] = b;
    const bank = try Bank.init(128, 128, &experts, a);
    var input: [128]f32 = undefined;
    for (&input, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3) % 29)) - 14)) / 16;
    const cols = [_]usize{ 0, 1, 2, 7, 9, 38, 53, 81, 96, 127 };
    // NumPy f64 oracle: expand a 128x128 matrix by unpacking each ring
    // byte-by-byte, then multiply by normalized Walsh matrices on both
    // sides, round BF16, add bias. Apply separately to each expert's gate,
    // up and down then combine according to the unbiased router weights.
    const projection_oracle = [_]f32{ 0.169921875, 0.197265625, -0.16015625, 0.271484375, -0.328125, 0.189453125, 0.33984375, 0.703125, 2.15625, 0.07421875 };
    var projection: [128]f32 = undefined;
    var rotated: [128]f32 = undefined;
    try a.gate.project(&input, &projection, &rotated);
    for (cols, projection_oracle) |i, expected| try t.expectEqual(expected, projection[i]);
    var logits: [384]f32 = @splat(-20);
    var bias: [384]f32 = @splat(0);
    logits[383] = -1;
    bias[383] = 2;
    logits[382] = 4;
    for (1..9) |i| logits[i] = 1;
    var routes = try route(&logits, &bias, .sigmoid, 8, true);
    var out: [128]f32 = undefined;
    try bank.forward(t.allocator, &input, routes, &out);
    const bank_oracle = [_]f32{ -0.26167216, -0.16825010, -0.14831921, 0.21928396, -0.20756884, -0.09206748, 0.46948818, -0.39713300, 0.21847046, -0.15964558 };
    for (cols, bank_oracle) |i, expected| try t.expectApproxEqAbs(expected, out[i], 2e-6);
    routes.ids[0] = 384;
    try t.expectError(error.InvalidRoutes, bank.forward(t.allocator, &input, routes, &out));
    for (cols, bank_oracle) |i, expected| try t.expectApproxEqAbs(expected, out[i], 2e-6);
    var truncated = a.down;
    truncated.shard = truncated.shard[0 .. truncated.shard.len - 1];
    try t.expectError(error.InvalidExl3Span, truncated.check(128, 128));
    truncated = a.down;
    truncated.desc.rate_x2 = 9;
    try t.expectError(error.UnsupportedExl3Rate, truncated.check(128, 128));
}
