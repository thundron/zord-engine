//! Synchronous host decode with the native Vulkan runtime and embedded SPIR-V.
//! One Engine owns its context; serialize calls to run and deinit.
const std = @import("std");
const gpu = @import("deepseek_v41_gpu.zig");
const vulkan = @import("vulkan.zig");
const allocator = std.heap.c_allocator;

pub const Engine = struct {
    device: vulkan.Device,
    capacity: gpu.Params,
    routes: []u8,

    pub fn init(head_dim: usize, heads: usize, max_raw_rows: usize, max_selected: usize) !Engine {
        if (!vulkan.enabled) return error.VulkanDisabledAtBuildTime;
        const selected = std.math.cast(u32, max_selected) orelse return error.InvalidV41AttentionParams;
        const capacity: gpu.Params = .{
            .head_dim = std.math.cast(u32, head_dim) orelse return error.InvalidV41AttentionParams,
            .heads = std.math.cast(u32, heads) orelse return error.InvalidV41AttentionParams,
            .queries = 1,
            .raw_rows = std.math.cast(u32, max_raw_rows) orelse return error.InvalidV41AttentionParams,
            .compressed_rows = selected,
            .selected_len = selected,
            .scale = 1,
        };
        const sizes = try capacity.sizes();
        var device = try vulkan.Device.init();
        errdefer device.deinit();
        const Runtime = @import("vulkan_runtime").runtime;
        comptime {
            if (@sizeOf(gpu.Params) != Runtime.deepseek_v41_push_bytes)
                @compileError("DeepSeek V4.1 Vulkan push constant size mismatch");
        }
        try device.state.prepareDeepseekV41Attention(capacity.heads, sizes);
        const routes = try allocator.alloc(u8, sizes[3]);
        return .{ .device = device, .capacity = capacity, .routes = routes };
    }

    pub fn deinit(self: *Engine) void {
        self.device.deinit();
        allocator.free(self.routes);
        self.* = undefined;
    }

    /// Raw rows are in physical ring order, including any unused slot.
    /// Host decode supplies only the selected compressed rows, with identity
    /// IDs. Only the prefixes described by params are copied. The route and
    /// ID semantics (including zero output for invalid routes) match the shader.
    pub fn run(self: *Engine, params: gpu.Params, route: gpu.Route, query: []const f32, raw: []const f32, compressed: []const f32, selected: []const u32, sink: []const f32, out: []f32) !void {
        if (!vulkan.enabled) return error.VulkanDisabledAtBuildTime;
        vulkan.common.clearError();
        const cap = self.capacity;
        if (params.queries != 1 or params.head_dim != cap.head_dim or params.heads != cap.heads or
            params.raw_rows > cap.raw_rows or params.compressed_rows > cap.compressed_rows or params.selected_len > cap.selected_len)
            return error.InvalidV41AttentionParams;
        const sizes = try params.sizes();
        const q_words = sizes[0] / @sizeOf(f32);
        const raw_words = if (params.raw_rows == 0) 0 else sizes[1] / @sizeOf(f32);
        const compressed_words = if (params.compressed_rows == 0) 0 else sizes[2] / @sizeOf(f32);
        if (query.len < q_words or raw.len < raw_words or compressed.len < compressed_words or
            selected.len < params.selected_len or sink.len < params.heads or out.len < q_words)
            return error.InvalidV41AttentionBuffer;
        if (self.device.state.broken) return error.VulkanUnavailable;

        const routes = self.routes[0..sizes[3]];
        @memcpy(routes[0..@sizeOf(gpu.Route)], std.mem.asBytes(&route));
        @memcpy(routes[@sizeOf(gpu.Route)..], std.mem.sliceAsBytes(selected[0..params.selected_len]));
        const dummy: [1]f32 = .{0}; // Vulkan storage descriptors cannot be empty.
        try self.device.state.dispatch(.deepseek_v41_attention, &.{
            .{ .ptr = @ptrCast(query.ptr), .bytes = sizes[0] },
            .{ .ptr = if (raw_words == 0) @ptrCast(&dummy) else @ptrCast(raw.ptr), .bytes = sizes[1] },
            .{ .ptr = if (compressed_words == 0) @ptrCast(&dummy) else @ptrCast(compressed.ptr), .bytes = sizes[2] },
            .{ .ptr = routes.ptr, .bytes = sizes[3] },
            .{ .ptr = @ptrCast(sink.ptr), .bytes = sizes[4] },
        }, @ptrCast(out.ptr), sizes[5], params.heads, 1, &params);
    }
};

test "DeepSeek V4.1 native Vulkan: wrapped raw ring, packed rows and repeated dispatch" {
    if (!vulkan.enabled) return error.SkipZigTest;
    const t = std.testing;
    const dim = 37; // Workgroup tail, not a multiple of 32.
    const heads = 2;
    var engine = Engine.init(dim, heads, 4, 2) catch |err| {
        if (err == error.VulkanUnavailable) return error.SkipZigTest;
        std.debug.print("Vulkan DeepSeek V4.1 init: {t}: {s}\n", .{ err, vulkan.lastError() });
        return err;
    };
    defer engine.deinit();

    var query: [heads * dim]f32 = undefined;
    var raw: [4 * dim]f32 = undefined;
    var compressed: [2 * dim]f32 = undefined;
    for (&query, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 11)) * 0.125 - 0.5;
    for (&raw, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) * 0.25 - 1;
    @memset(raw[2 * dim .. 3 * dim], std.math.nan(f32)); // Omitted physical slot
    for (&compressed, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 17)) * 0.125 - 0.75;
    const sink = [heads]f32{ -1.5, 0.75 };
    const selected = [2]u32{ 0, 1 };
    const route: gpu.Route = .{ .raw_start = 3, .raw_count = 3, .selected_first = 0, .selected_count = 2 };
    var params: gpu.Params = .{
        .head_dim = dim,
        .heads = heads,
        .queries = 1,
        .raw_rows = 4,
        .compressed_rows = 2,
        .selected_len = 2,
        .scale = 0.125,
    };
    var out: [heads * dim + 1]f32 = @splat(-999);
    try engine.run(params, route, &query, &raw, &compressed, &selected, &sink, &out);
    const visible = [_][]const f32{ raw[3 * dim ..], raw[0..dim], raw[dim .. 2 * dim], compressed[0..dim], compressed[dim..] };
    for (0..heads) |head| {
        // Independent, dense f64 softmax with the implicit sink value of zero.
        var total = @exp(@as(f64, sink[head]));
        var expected: [dim]f64 = @splat(0);
        for (visible) |row| {
            var dot: f64 = 0;
            for (query[head * dim ..][0..dim], row) |x, y| dot += @as(f64, x) * @as(f64, y);
            const weight = @exp(dot * @as(f64, params.scale));
            total += weight;
            for (&expected, row) |*x, v| x.* += weight * @as(f64, v);
        }
        for (out[head * dim ..][0..dim], expected) |x, want| try t.expectApproxEqAbs(want / total, @as(f64, x), 2e-6);
    }
    try t.expectEqual(@as(f32, -999), out[heads * dim]);

    try t.expectError(error.InvalidV41AttentionBuffer, engine.run(params, route, &query, raw[0..dim], &compressed, &selected, &sink, &out));
    params.queries = 2;
    try t.expectError(error.InvalidV41AttentionParams, engine.run(params, route, &query, &raw, &compressed, &selected, &sink, &out));
    params.queries = 1;
    // Reuse the same context at smaller ranges with an empty compressed cache
    // and exact BF16 halfway cases on a single row against a zero sink.
    @memset(&query, 0);
    raw[0..4].* = .{ 2.0078125, 2.0234375, -2.0078125, -2.0234375 };
    params.raw_rows = 1;
    params.compressed_rows = 0;
    params.selected_len = 0;
    params.output = .bf16;
    try engine.run(params, .{ .raw_start = 0, .raw_count = 1, .selected_first = 0, .selected_count = 0 }, &query, raw[0..dim], &.{}, &.{}, &.{ 0, 0 }, &out);
    try t.expectEqualSlices(f32, &.{ 1, 1.015625, -1, -1.015625 }, out[0..4]);

    params.raw_rows = 0;
    try engine.run(params, .{ .raw_start = 0xffffffff, .raw_count = 0, .selected_first = 0, .selected_count = 0 }, &query, &.{}, &.{}, &.{}, &sink, &out);
    for (out[0 .. heads * dim]) |x| try t.expectEqual(@as(f32, 0), x);
}
