//! Standalone shared-K/V attention for the published DeepSeek-V4.1-Flash
//! text graph. The producer owns projections, RoPE, cache quantization,
//! causal visibility and top-k/index reuse. The consumer owns inverse RoPE,
//! any subsequent activation quantization and output projections.
const std = @import("std");
const metal = @import("metal.zig");
const ops = @import("deepseek_v41_ops.zig");

pub const metal_source = @embedFile("shaders/deepseek_v41_attention.metal");
pub const metal_kernel = "deepseek_v41_attention";
pub const vulkan_source = @embedFile("shaders/deepseek_v41_attention.comp");
pub const workgroup_width = 32;
pub const max_head_dim = 512;

pub const Output = enum(u32) {
    f32 = 0,
    /// BF16 round-to-nearest-even, stored as an f32 carrying that value.
    bf16 = 1,
};

/// Vulkan push constants / Metal inline buffer(6). Dispatch (heads, queries, 1).
/// Vulkan callers must also check their device's storage-buffer count/ranges,
/// align descriptor offsets, and record compute synchronization.
pub const Params = extern struct {
    head_dim: u32,
    heads: u32,
    queries: u32,
    raw_rows: u32,
    compressed_rows: u32,
    selected_len: u32,
    scale: f32, // e.g. 1 / sqrt(head_dim), applies to row scores but not sinks
    output: Output = .f32,

    pub fn sizes(p: Params) ![6]usize {
        if (p.head_dim == 0 or p.head_dim > max_head_dim or p.heads == 0 or p.heads > 65535 or
            p.queries == 0 or p.queries > 65535 or !std.math.isFinite(p.scale) or p.scale <= 0)
            return error.InvalidV41AttentionParams;
        // Both shaders use u32 element offsets. Include a dummy 4-byte
        // descriptor range for an unused raw or compressed cache.
        const q_elements = try std.math.mul(u32, try std.math.mul(u32, p.heads, p.queries), p.head_dim);
        const route_words = try std.math.add(u32, p.queries * 4, p.selected_len);
        const raw_elements = try std.math.mul(u32, p.raw_rows, p.head_dim);
        const comp_elements = try std.math.mul(u32, p.compressed_rows, p.head_dim);
        var result: [6]usize = undefined;
        for (&result, [6]u32{ q_elements, @max(1, raw_elements), @max(1, comp_elements), route_words, p.heads, q_elements }) |*bytes, words| {
            bytes.* = try std.math.mul(usize, words, 4);
        }
        return result;
    }
};

/// Route buffer: `[queries]Route` followed immediately by `[selected_len]u32`
/// compressed row IDs. Raw rows are already present in a physical ring. For
/// each query, visit `raw_count` slots starting at `raw_start` (wrapping in
/// `Params.raw_rows`), then `selected_count` IDs starting at `selected_first`
/// in the trailing array. The producer's order is preserved, including repeats.
/// Each query owns its visibility; neither shader derives causality. All its
/// rows must still be resident (not overwritten by later tokens in the ring).
/// Invalid spans or row IDs yield zero output for that query, never a cache read
/// outside the declared rows. No raw_start constraint when raw_count is zero.
pub const Route = extern struct {
    raw_start: u32,
    raw_count: u32,
    selected_first: u32,
    selected_count: u32,
};

comptime {
    if (@sizeOf(Params) != 32 or @offsetOf(Params, "scale") != 24 or @offsetOf(Params, "output") != 28 or
        @sizeOf(Route) != 16) @compileError("DeepSeek V4.1 attention ABI changed");
}

/// Shader binding order (Vulkan descriptor set 0, or Metal buffer indices).
/// Query/output are `[queries, heads, head_dim]`; raw/compressed are each
/// `[rows, head_dim]`, with each f32 row serving as **both** key and value.
/// The already-rotated tail participates in the dot product and the mixture.
/// Sink is `[heads]` in logit units; its virtual value is all zeros. Inputs
/// and logits must be finite. Output is cast here, before host inverse RoPE.
/// Keep resources alive and synchronize producers/consumers on the caller's
/// queue. Output must not overlap any input. The shader never writes inputs.
pub const MetalBindings = struct {
    query: metal.Binding,
    raw: metal.Binding,
    compressed: metal.Binding,
    routes: metal.Binding,
    sink: metal.Binding,
    out: metal.Binding,
};

/// Record only this primitive on a caller-owned encoder and pipeline. Buffer
/// offsets, lengths and overlap within one MTLBuffer are checked before any
/// encoding. The caller must prevent aliased backing memory across buffers.
pub fn encodeMetal(enc: metal.Encoder, pipe: metal.Pipeline, p: Params, b: MetalBindings) !void {
    const bindings = [_]metal.Binding{ b.query, b.raw, b.compressed, b.routes, b.sink, b.out };
    const sizes = try p.sizes();
    for (bindings, sizes) |binding, bytes| {
        if (binding.offset % 4 != 0 or binding.offset > binding.buffer.length or
            bytes > binding.buffer.length - binding.offset) return error.InvalidV41AttentionBuffer;
    }
    for (bindings[0..5], sizes[0..5]) |input, bytes| {
        if (input.buffer.raw == b.out.buffer.raw and input.offset < b.out.offset + sizes[5] and
            b.out.offset < input.offset + bytes) return error.AliasedV41AttentionOutput;
    }
    if (pipe.threadExecutionWidth() != workgroup_width or pipe.maxThreads() < workgroup_width)
        return error.UnsupportedV41AttentionSimdWidth;
    enc.setPipeline(pipe);
    for (bindings, 0..) |binding, index| enc.setBuffer(index, binding);
    enc.setBytes(6, std.mem.asBytes(&p));
    enc.dispatchGroups(.{ .width = p.heads, .height = p.queries }, .{ .width = workgroup_width });
}

pub const Compute = struct {
    device: metal.Device,
    queue: metal.Queue,
    pipeline: metal.Pipeline,

    pub fn init(device: metal.Device, queue: metal.Queue, lib: metal.Library) !Compute {
        return .{ .device = device, .queue = queue, .pipeline = try lib.pipeline(device, ops.kernel) };
    }

    pub fn deinit(self: *Compute) void {
        self.pipeline.deinit();
    }

    pub fn limit(self: Compute) usize {
        return self.device.maxBufferLength();
    }

    pub fn allocate(self: Compute, bytes: usize) !metal.Buffer {
        return self.device.newBuffer(bytes);
    }

    pub fn upload(self: Compute, bytes: []const u8) !metal.Buffer {
        return self.device.copyBuffer(bytes);
    }

    pub fn map(self: Compute, bytes: []const u8) !metal.Buffer {
        return self.device.mapBuffer(bytes);
    }

    pub fn submit(self: Compute, calls: anytype) !void {
        if (calls.len == 0) return;
        const pool = metal.Pool.init();
        defer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        const enc = try cmd.concurrentEncoder();
        enc.setPipeline(self.pipeline);
        for (calls, 0..) |call, i| {
            if (i != 0 and call.barrier) enc.barrier();
            for (call.bindings, 0..) |buffer, index| enc.setBuffer(index, buffer.metal.binding());
            enc.setBytes(6, std.mem.asBytes(&call.push));
            enc.dispatchGroups(.{ .width = call.groups }, .{ .width = ops.lanes });
        }
        enc.end();
        _ = try cmd.submitAndWait();
    }
};
