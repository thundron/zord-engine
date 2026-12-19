//! Host/device bridge for Flash-1214 attention. Weight projections, route
//! selection and cache ownership remain on the host. A GPU sees only the
//! current token's causal raw suffix and selected compressed rows.
const std = @import("std");
const builtin = @import("builtin");
const shader = @import("deepseek_v41_gpu.zig");
const mla = @import("deepseek_mla.zig");
const forward = @import("deepseek_forward.zig");
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
const metal = if (has_metal) @import("metal.zig") else struct {};
const vulkan = @import("vulkan.zig");
const VulkanEngine = if (vulkan.enabled) @import("deepseek_v41_vulkan.zig").Engine else noreturn;
const Allocator = std.mem.Allocator;

pub const Kind = enum { metal, vulkan };

pub const Context = struct {
    a: Allocator,
    raw: []f32,
    comp: []f32,
    ids: []u32,
    driver: union(Kind) { metal: if (has_metal) MetalEngine else noreturn, vulkan: VulkanEngine },

    pub fn init(a: Allocator, c: forward.Config, capacity: usize, kind: Kind) !*Context {
        const self = try a.create(Context);
        errdefer a.destroy(self);
        const raw_rows = @min(capacity, c.sliding_window);
        const selected = @min(capacity, c.index_topk);
        const raw = try a.alloc(f32, try std.math.mul(usize, raw_rows, c.head_dim));
        errdefer a.free(raw);
        const comp = try a.alloc(f32, try std.math.mul(usize, selected, c.head_dim));
        errdefer a.free(comp);
        const ids = try a.alloc(u32, selected);
        errdefer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i);
        self.* = .{
            .a = a,
            .raw = raw,
            .comp = comp,
            .ids = ids,
            .driver = switch (kind) {
                .metal => if (has_metal) .{ .metal = try MetalEngine.init(c.head_dim, c.num_attention_heads, raw_rows, selected) } else return error.MetalBackendUnavailable,
                .vulkan => if (vulkan.enabled) .{ .vulkan = try VulkanEngine.init(c.head_dim, c.num_attention_heads, raw_rows, selected) } else return error.VulkanDisabledAtBuildTime,
            },
        };
        return self;
    }

    pub fn deinit(self: *Context) void {
        switch (self.driver) {
            .metal => |*driver| if (comptime has_metal) driver.deinit(),
            .vulkan => |*driver| if (comptime vulkan.enabled) driver.deinit(),
        }
        const a = self.a;
        a.free(self.ids);
        a.free(self.comp);
        a.free(self.raw);
        a.destroy(self);
    }

    pub fn executor(self: *Context) mla.V41AttentionExecutor {
        return .{ .context = self, .run = execute };
    }

    fn execute(ptr: *anyopaque, input: mla.V41AttentionInput, out: []f32) !void {
        const self: *Context = @ptrCast(@alignCast(ptr));
        const dim = input.head_dim;
        if (dim == 0 or input.raw_ring.len % dim != 0 or input.compressed.len % dim != 0 or
            input.raw_count > self.raw.len / dim or input.selected.len > self.comp.len / dim)
            return error.InvalidV41AttentionBuffer;
        const available = input.raw_ring.len / dim;
        if (input.raw_count == 0 or input.raw_count > available or input.raw_start >= available)
            return error.InvalidV41AttentionBuffer;
        const raw = self.raw[0 .. input.raw_count * dim];
        for (0..input.raw_count) |i| {
            const row = (i + input.raw_start) % available;
            @memcpy(raw[i * dim ..][0..dim], input.raw_ring[row * dim ..][0..dim]);
        }
        const comp = self.comp[0 .. input.selected.len * dim];
        for (input.selected, 0..) |row, i| {
            if (row >= input.compressed.len / dim) return error.InvalidV41AttentionBuffer;
            @memcpy(comp[i * dim ..][0..dim], input.compressed[row * dim ..][0..dim]);
        }
        const params: shader.Params = .{
            .head_dim = @intCast(dim),
            .heads = @intCast(input.sink.len),
            .queries = 1,
            .raw_rows = @intCast(input.raw_count),
            .compressed_rows = @intCast(input.selected.len),
            .selected_len = @intCast(input.selected.len),
            .scale = input.scale,
            .output = switch (input.precision) {
                .bf16, .bf16_attention_quantized => .bf16,
                else => .f32,
            },
        };
        const route: shader.Route = .{ .raw_start = 0, .raw_count = params.raw_rows, .selected_first = 0, .selected_count = params.selected_len };
        const ids = self.ids[0..input.selected.len];
        switch (self.driver) {
            .metal => |*driver| if (comptime has_metal) try driver.run(params, route, input.query, raw, comp, ids, input.sink, out),
            .vulkan => |*driver| if (comptime vulkan.enabled) try driver.run(params, route, input.query, raw, comp, ids, input.sink, out),
        }
    }
};

const MetalEngine = if (has_metal) struct {
    device: metal.Device,
    queue: metal.Queue,
    pipe: metal.Pipeline,
    buffers: [6]metal.Buffer,

    fn init(dim: usize, heads: usize, max_raw: usize, max_selected: usize) !MetalEngine {
        const p: shader.Params = .{
            .head_dim = @intCast(dim),
            .heads = @intCast(heads),
            .queries = 1,
            .raw_rows = @intCast(max_raw),
            .compressed_rows = @intCast(max_selected),
            .selected_len = @intCast(max_selected),
            .scale = 1,
        };
        const sizes = try p.sizes();
        const pool = metal.Pool.init();
        defer pool.deinit();
        const device = try metal.Device.init();
        errdefer device.deinit();
        const queue = try device.newQueue();
        errdefer queue.deinit();
        const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
        defer lib.deinit();
        const pipe = try lib.pipeline(device, shader.metal_kernel);
        errdefer pipe.deinit();
        var buffers: [6]metal.Buffer = undefined;
        var ready: usize = 0;
        errdefer for (buffers[0..ready]) |b| b.deinit();
        for (&buffers, sizes) |*buffer, size| {
            buffer.* = try device.newBuffer(size);
            ready += 1;
        }
        return .{ .device = device, .queue = queue, .pipe = pipe, .buffers = buffers };
    }

    fn deinit(self: *MetalEngine) void {
        for (self.buffers) |buffer| buffer.deinit();
        self.pipe.deinit();
        self.queue.deinit();
        self.device.deinit();
    }

    fn run(self: *MetalEngine, p: shader.Params, route: shader.Route, query: []const f32, raw: []const f32, compressed: []const f32, selected: []const u32, sink: []const f32, out: []f32) !void {
        const sizes = try p.sizes();
        const inputs = [_][]const u8{ std.mem.sliceAsBytes(query), std.mem.sliceAsBytes(raw), std.mem.sliceAsBytes(compressed), std.mem.asBytes(&route), std.mem.sliceAsBytes(sink) };
        // p.sizes reports a required 4-byte dummy buffer for an empty cache.
        for (inputs, self.buffers[0..5], sizes[0..5]) |input, buffer, size| {
            if (input.len > size or size > buffer.length) return error.InvalidV41AttentionBuffer;
            @memcpy(buffer.contents()[0..input.len], input);
        }
        const routes = self.buffers[3].contents()[@sizeOf(shader.Route)..];
        const ids = std.mem.sliceAsBytes(selected);
        if (@sizeOf(shader.Route) + ids.len != sizes[3] or sizes[5] != out.len * @sizeOf(f32)) return error.InvalidV41AttentionBuffer;
        @memcpy(routes[0..ids.len], ids);
        const pool = metal.Pool.init();
        defer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        const enc = try cmd.encoder();
        try shader.encodeMetal(enc, self.pipe, p, .{
            .query = self.buffers[0].binding(),
            .raw = self.buffers[1].binding(),
            .compressed = self.buffers[2].binding(),
            .routes = self.buffers[3].binding(),
            .sink = self.buffers[4].binding(),
            .out = self.buffers[5].binding(),
        });
        enc.end();
        _ = try cmd.submitAndWait();
        @memcpy(std.mem.sliceAsBytes(out), self.buffers[5].contents()[0..sizes[5]]);
    }
} else struct {};
