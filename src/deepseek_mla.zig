//! Scalar f32 reference for the flat Zord MLA export. The cache stores only
//! RMS-normalized c_kv and a *shared*, already rotated k_pe per position.
//! Attention absorbs dense W_K into Q and applies W_V after the weighted
//! latent sum. No per-head keys/values are persisted or expanded.
//! Opaque EXL3 MLA projections, 1214's sparse/shared KV, and GPU execution
//! are deliberately not handled here.
const std = @import("std");
const math = @import("deepseek_math.zig");
const config = @import("deepseek_config.zig");
const Matrix = math.Matrix;
const Allocator = std.mem.Allocator;

pub const Dimensions = struct {
    hidden: usize,
    heads: usize,
    q_rank: usize,
    kv_rank: usize,
    no_rope: usize,
    rope: usize,
    value: usize,

    pub fn fromConfig(cfg: *const config.ExportConfig) Dimensions {
        return .{
            .hidden = cfg.hidden_size,
            .heads = cfg.num_attention_heads,
            .q_rank = cfg.q_lora_rank,
            .kv_rank = cfg.kv_lora_rank,
            .no_rope = cfg.qk_nope_head_dim,
            .rope = cfg.qk_rope_head_dim,
            .value = cfg.v_head_dim,
        };
    }
};

pub const Weights = struct {
    q_a: Matrix,
    q_norm: []const f32,
    q_b: Matrix,
    kv_a: Matrix,
    kv_norm: []const f32,
    kv_b: Matrix,
    out: Matrix,
};

/// One sequence, one layer. Cache truncation changes only the logical length;
/// subsequently appended rows overwrite discarded values. RoPE positions
/// always equal the absolute row index from sequence start.
pub const Cache = struct {
    allocator: Allocator,
    storage: []f32,
    stride: usize,
    dims: Dimensions,
    len: usize = 0,

    pub fn init(a: Allocator, dims: Dimensions, capacity: usize) !Cache {
        if (dims.rope % 2 != 0 or dims.rope == 0 or dims.kv_rank == 0 or
            dims.no_rope == 0 or dims.hidden == 0 or dims.q_rank == 0 or dims.value == 0 or dims.heads == 0)
            return error.InvalidShape;
        const stride = try std.math.add(usize, dims.kv_rank, dims.rope);
        return .{ .allocator = a, .storage = try a.alloc(f32, try math.count(capacity, stride)), .stride = stride, .dims = dims };
    }

    pub fn deinit(self: *Cache) void {
        self.allocator.free(self.storage);
        self.* = undefined;
    }

    pub fn truncate(self: *Cache, new_len: usize) !void {
        if (new_len > self.len) return error.InvalidCacheLength;
        self.len = new_len;
    }

    pub fn activeFloats(self: *const Cache) usize {
        return self.len * self.stride;
    }

    /// Low-level append when callers already computed the normalized latent
    /// and split-half rotated shared key for position `len`.
    pub fn append(self: *Cache, latent: []const f32, key_pe: []const f32) !void {
        if (latent.len != self.dims.kv_rank or key_pe.len != self.dims.rope) return error.InvalidShape;
        if (self.len == self.storage.len / self.stride) return error.CacheFull;
        const dst = self.storage[self.activeFloats()..][0..self.stride];
        @memcpy(dst[0..latent.len], latent);
        @memcpy(dst[latent.len..], key_pe);
        self.len += 1;
    }

    /// Forward one or more causal input rows (after attention HC collapse).
    /// A chunk uses the same absolute positions and cache state as serial
    /// decode. For invalid shapes/capacity/allocation failure the cache is
    /// unchanged. All activation and scratch slices must be disjoint.
    pub fn forward(self: *Cache, w: Weights, input: []const f32, output: []f32, eps: f32, theta: f32) !void {
        try math.checkEps(eps);
        if (!std.math.isFinite(theta) or theta <= 0) return error.InvalidRopeTheta;
        const d = self.dims;
        if (input.len == 0 or input.len % d.hidden != 0 or output.len != input.len) return error.InvalidShape;
        const rows = input.len / d.hidden;
        if (rows > self.storage.len / self.stride - self.len) return error.CacheFull;
        const q_head = try std.math.add(usize, d.no_rope, d.rope);
        const kv_head = try std.math.add(usize, d.no_rope, d.value);
        const q_width = try math.count(d.heads, q_head);
        const kv_width = try math.count(d.heads, kv_head);
        const attn_width = try math.count(d.heads, d.value);
        try w.q_a.check(d.q_rank, d.hidden);
        try w.q_b.check(q_width, d.q_rank);
        try w.kv_a.check(self.stride, d.hidden);
        try w.kv_b.check(kv_width, d.kv_rank);
        try w.out.check(d.hidden, attn_width);
        if (w.q_norm.len != d.q_rank or w.kv_norm.len != d.kv_rank) return error.InvalidShape;

        var scratch = std.heap.ArenaAllocator.init(self.allocator);
        defer scratch.deinit();
        const a = scratch.allocator();
        const q_a = try a.alloc(f32, d.q_rank);
        const q = try a.alloc(f32, q_width);
        const kv_a = try a.alloc(f32, self.stride);
        const attn = try a.alloc(f32, attn_width);
        const q_absorbed = try a.alloc(f32, d.kv_rank);
        const sum_latent = try a.alloc(f32, d.kv_rank);
        const inv_freq = try a.alloc(f32, d.rope / 2);
        for (inv_freq, 0..) |*inv, i|
            inv.* = std.math.pow(f32, theta, -@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(d.rope)));
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(q_head)));

        for (0..rows) |r| {
            const x = input[r * d.hidden ..][0..d.hidden];
            w.q_a.project(x, q_a);
            math.rms(q_a, w.q_norm, q_a, eps);
            w.q_b.project(q_a, q);
            w.kv_a.project(x, kv_a);
            const latent = kv_a[0..d.kv_rank];
            const key_pe = kv_a[d.kv_rank..];
            math.rms(latent, w.kv_norm, latent, eps);
            const pos = self.len;
            rotate(key_pe, pos, inv_freq);
            for (0..d.heads) |h| rotate(q[h * q_head + d.no_rope ..][0..d.rope], pos, inv_freq);
            self.append(latent, key_pe) catch unreachable; // Capacity and lengths were checked above.

            for (0..d.heads) |h| {
                const query = q[h * q_head ..][0..q_head];
                // q_nope * W_K in the shared latent space.
                @memset(q_absorbed, 0);
                for (query[0..d.no_rope], 0..) |qi, j| {
                    const wk = w.kv_b.row(h * kv_head + j);
                    for (q_absorbed, wk) |*acc, weight| acc.* += qi * weight;
                }
                self.accumulate(q_absorbed, query[d.no_rope..], scale, sum_latent);
                const out_h = attn[h * d.value ..][0..d.value];
                for (out_h, 0..) |*v, j| v.* = math.dot(sum_latent, w.kv_b.row(h * kv_head + d.no_rope + j));
            }
            w.out.project(attn, output[r * d.hidden ..][0..d.hidden]);
        }
    }

    fn accumulate(self: *const Cache, q_latent: []const f32, q_rope: []const f32, scale: f32, sum_latent: []f32) void {
        @memset(sum_latent, 0);
        var maximum: f32 = -std.math.inf(f32);
        var sum_weight: f32 = 0;
        for (0..self.len) |r| {
            const row = self.storage[r * self.stride ..][0..self.stride];
            const latent = row[0..self.dims.kv_rank];
            const score = scale * (math.dot(q_latent, latent) + math.dot(q_rope, row[self.dims.kv_rank..]));
            const next_max = @max(maximum, score);
            const prev = @exp(maximum - next_max);
            const weight = @exp(score - next_max);
            sum_weight = sum_weight * prev + weight;
            for (sum_latent, latent) |*acc, v| acc.* = acc.* * prev + weight * v;
            maximum = next_max;
        }
        for (sum_latent) |*acc| acc.* /= sum_weight;
    }
};

fn rotate(x: []f32, pos: usize, inv_freq: []const f32) void {
    const n = inv_freq.len;
    for (x[0..n], x[n..], inv_freq) |*lo, *hi, inv| {
        const phase = @as(f32, @floatFromInt(pos)) * inv;
        const c = @cos(phase);
        const s = @sin(phase);
        const old = lo.*;
        lo.* = old * c - hi.* * s;
        hi.* = hi.* * c + old * s;
    }
}

const t = std.testing;
const fixture_dims: Dimensions = .{ .hidden = 2, .heads = 2, .q_rank = 2, .kv_rank = 2, .no_rope = 1, .rope = 4, .value = 1 };
const fixture: Weights = .{
    .q_a = .{ .rows = 2, .cols = 2, .data = &.{ 0.3, 0.2, -0.5, 0.4 } },
    .q_norm = &.{ 0.1, -0.2 },
    .q_b = .{ .rows = 10, .cols = 2, .data = &.{ 1, 0, 0, 2, -0.3, 0.2, 0.7, 0, 0.1, 0.1, -1, 2, 1, -1, 0.3, -0.5, 0.6, 0.4, -0.2, 0.1 } },
    .kv_a = .{ .rows = 6, .cols = 2, .data = &.{ 0.5, 0.2, 0.4, -0.8, 2, -1, 0.4, 0.2, -0.7, 0.8, 0.2, 0.1 } },
    .kv_norm = &.{ -0.3, 0.35 },
    .kv_b = .{ .rows = 4, .cols = 2, .data = &.{ 0.2, 0.8, 1.5, 0.5, -0.5, 0.25, 0.3, -1.3 } },
    .out = .{ .rows = 2, .cols = 2, .data = &.{ 1, 0.4, -0.5, 1 } },
};

test "MLA matches independently expanded dense causal attention (two heads and split-half RoPE)" {
    var cache = try Cache.init(t.allocator, fixture_dims, 4);
    defer cache.deinit();
    const input = [_]f32{ 1, 2, -1, 0.5, 3, 1 };
    var output: [input.len]f32 = undefined;
    try cache.forward(fixture, &input, &output, 1e-6, 10000);
    // NumPy f64 oracle: form per-head K/V = (c_kv @ kv_b.T), concatenate
    // each K with the shared split-half RoPE key, explicit lower triangle,
    // softmax over rows, multiply by expanded V then output projection.
    const expected = [_]f32{ 0.99277748, 2.10010621, 0.90880757, 2.05411231, -1.36328657, 0.48685205 };
    for (expected, output) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
    try t.expectEqual(@as(usize, input.len / 2 * (fixture_dims.kv_rank + fixture_dims.rope)), cache.activeFloats());
}

test "MLA decode matches chunked prefill, overwrites rejected rows and prechecks capacity" {
    var cache = try Cache.init(t.allocator, fixture_dims, 3);
    defer cache.deinit();
    const final = [_]f32{ 1, 2, -1, 0.5, 3, 1 };
    var expected: [6]f32 = undefined;
    try cache.forward(fixture, &final, &expected, 1e-6, 10000);
    try t.expectError(error.CacheFull, cache.forward(fixture, final[0..2], expected[0..2], 1e-6, 10000));
    try t.expectEqual(@as(usize, 3), cache.len);
    try t.expectError(error.InvalidCacheLength, cache.truncate(4));
    try cache.truncate(1);
    var rejected: [2]f32 = undefined;
    try cache.forward(fixture, &.{ -99, 2 }, &rejected, 1e-6, 10000);
    try cache.truncate(1);
    var got: [4]f32 = undefined;
    try cache.forward(fixture, final[2..4], got[0..2], 1e-6, 10000);
    try cache.forward(fixture, final[4..6], got[2..4], 1e-6, 10000);
    try t.expectEqualSlices(f32, expected[2..], &got);
}
