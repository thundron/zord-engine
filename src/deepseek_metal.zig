//! Standalone Metal attention primitive for the *flat* MLA export: apply
//! causal attention directly to compressed latent + shared RoPE cache rows.
//! This does not load a model, produce Q/KV projections, apply W_V, or expose
//! a Metal model forward. `shader_source` may be compiled into a standalone
//! library; no dependency on the Qwen metallib or Qwen model.
const std = @import("std");
const metal = @import("metal.zig");

pub const shader_source = @embedFile("shaders/deepseek_mla_online.metal");
pub const kernel_name = "deepseek_mla_online";
pub const simd_width = 32;

pub const Params = extern struct {
    rank: u32,
    rope: u32,
    heads: u32,
    queries: u32,
    first_position: u32,
    /// Original query dimension scaling, e.g. 1/sqrt(nope + rope), *not*
    /// 1/sqrt(rank + rope), because W_K has already been absorbed into Q.
    scale: f32,

    const Sizes = struct { cache: usize, query: usize, out: usize };

    fn sizes(self: Params) !Sizes {
        if (self.rank == 0 or self.rank > 1024 or self.rope == 0 or self.rope > 1024 or self.rope % 2 != 0 or
            self.heads == 0 or self.queries == 0 or !std.math.isFinite(self.scale) or self.scale <= 0)
            return error.InvalidMlaParams;
        const positions = try std.math.add(u32, self.first_position, self.queries);
        const stride: usize = @as(usize, self.rank) + self.rope;
        const q_heads = try std.math.mul(usize, self.queries, self.heads);
        const rank_bytes = @sizeOf(f32) * @as(usize, self.rank);
        const stride_bytes = @sizeOf(f32) * stride;
        return .{
            .cache = try std.math.mul(usize, positions, stride_bytes),
            .query = try std.math.mul(usize, q_heads, stride_bytes),
            .out = try std.math.mul(usize, q_heads, rank_bytes),
        };
    }
};

comptime {
    if (@sizeOf(Params) != 24 or @offsetOf(Params, "scale") != 20) @compileError("DeepSeek MLA ABI changed");
}

/// Bind f32 cache `[positions, rank + rope]` (all queried rows pre-written),
/// f32 query `[queries, heads, rank + rope]` (absorbed/rotated), and output
/// `[queries, heads, rank]`. The cached positional key is shared by all heads.
/// Caller owns same-queue ordering, resources, and finite inputs. Output must
/// not overlap either read binding. Record no GPU work on invalid input.
pub fn encode(enc: metal.Encoder, pipe: metal.Pipeline, params: Params, cache: metal.Binding, q: metal.Binding, out: metal.Binding) !void {
    const size = try params.sizes();
    try checkBinding(cache, size.cache);
    try checkBinding(q, size.query);
    try checkBinding(out, size.out);
    if (overlaps(cache, size.cache, out, size.out) or overlaps(q, size.query, out, size.out))
        return error.AliasedMlaOutput;
    if (pipe.threadExecutionWidth() != simd_width or pipe.maxThreads() < simd_width)
        return error.UnsupportedMlaSimd;
    enc.setPipeline(pipe);
    enc.setBuffer(0, cache);
    enc.setBuffer(1, q);
    enc.setBuffer(2, out);
    enc.setBytes(3, std.mem.asBytes(&params));
    enc.dispatchGroups(.{ .width = params.heads, .height = params.queries }, .{ .width = simd_width });
}

fn checkBinding(binding: metal.Binding, bytes: usize) !void {
    if (binding.offset % @alignOf(f32) != 0 or binding.offset > binding.buffer.length or
        bytes > binding.buffer.length - binding.offset) return error.InvalidMlaBuffer;
}

fn overlaps(a: metal.Binding, a_bytes: usize, b: metal.Binding, b_bytes: usize) bool {
    return a.buffer.raw == b.buffer.raw and a.offset < b.offset + b_bytes and b.offset < a.offset + a_bytes;
}

test "Metal latent attention matches dense softmax, causality and multi-query append" {
    const t = std.testing;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.compileLibrary(shader_source);
    defer lib.deinit();
    const pipe = try lib.pipeline(device, kernel_name);
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();

    const first = 31;
    const queries = 5;
    const rank = 37; // Exercises more than one rank chunk and a partial chunk.
    const rope = 6;
    const heads = 3;
    const stride = rank + rope;
    const params: Params = .{ .rank = rank, .rope = rope, .heads = heads, .queries = queries, .first_position = first, .scale = 1.0 / @sqrt(12.0) };
    const sizes = try params.sizes();
    const cache = try device.newBuffer(sizes.cache + 2 * stride * 4);
    defer cache.deinit();
    const q = try device.newBuffer(sizes.query);
    defer q.deinit();
    const out = try device.newBuffer(sizes.out);
    defer out.deinit();
    const serial = try device.newBuffer(sizes.out);
    defer serial.deinit();
    var prng = std.Random.DefaultPrng.init(1426);
    const random = prng.random();
    const cache_f32 = std.mem.bytesAsSlice(f32, cache.contents());
    const q_f32 = std.mem.bytesAsSlice(f32, q.contents());
    const active = first + queries;
    for (cache_f32[0 .. active * stride]) |*x| x.* = (random.float(f32) - 0.5) * 3;
    // Nontrivial suffixes distinguish causal rows; poisoned uncommitted
    // capacity would contaminate any accidental capacity-sized reduction.
    for (cache_f32[active * stride ..]) |*x| x.* = std.math.nan(f32);
    for (q_f32) |*x| x.* = (random.float(f32) - 0.5) * 100;
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    try t.expectError(error.AliasedMlaOutput, encode(enc, pipe, params, cache.binding(), q.binding(), q.binding()));
    try t.expectError(error.InvalidMlaBuffer, encode(enc, pipe, params, .{ .buffer = cache, .offset = 1 }, q.binding(), out.binding()));
    try encode(enc, pipe, params, cache.binding(), q.binding(), out.binding());
    for (0..queries) |i| {
        var single = params;
        single.queries = 1;
        single.first_position += @intCast(i);
        try encode(enc, pipe, single, cache.binding(), .{ .buffer = q, .offset = i * heads * stride * 4 }, .{ .buffer = serial, .offset = i * heads * rank * 4 });
    }
    enc.end();
    _ = try cmd.submitAndWait();
    const got = std.mem.bytesAsSlice(f32, out.contents());
    try t.expectEqualSlices(f32, std.mem.bytesAsSlice(f32, serial.contents()), got);
    for (0..queries * heads) |i| {
        // Independent, direct stable softmax over explicit absolute rows.
        const query = q_f32[i * stride ..][0..stride];
        var scores: [active]f64 = undefined;
        const visible = scores[0 .. first + (i / heads) + 1];
        var maximum: f64 = -std.math.inf(f64);
        for (visible, 0..) |*score, row| {
            var dot: f64 = 0;
            for (query, cache_f32[row * stride ..][0..stride]) |x, y| dot += @as(f64, x) * @as(f64, y);
            score.* = dot * @as(f64, params.scale);
            maximum = @max(maximum, score.*);
        }
        var den: f64 = 0;
        for (visible) |*w| {
            w.* = @exp(w.* - maximum);
            den += w.*;
        }
        for (got[i * rank ..][0..rank], 0..) |actual, c| {
            var acc: f64 = 0;
            for (visible, 0..) |w, row| acc += (w / den) * cache_f32[row * stride + c];
            try t.expectApproxEqAbs(acc, @as(f64, actual), 1.5e-5);
        }
    }
}
