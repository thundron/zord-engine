//! Flash device projections, hyper-connections and expert banks. Host and
//! device share the checked logical weight layout, not the Qwen FFN math.
//! Matrices are uploaded lazily; routed banks are immutable, bounded storage
//! slabs. Top-k IDs stay on-device when gathering and reducing experts.
const std = @import("std");
const builtin = @import("builtin");
const ops = @import("deepseek_v41_ops.zig");
const forward = @import("deepseek_forward.zig");
const hc = @import("deepseek_hc.zig");
const math = @import("deepseek_math.zig");
const model = @import("deepseek_model.zig");
const checkpoint = @import("deepseek_checkpoint.zig");
const dspark = @import("deepseek_dspark.zig");
const StageWeights = @import("deepseek_draft.zig").StageWeights;
const vulkan = @import("vulkan.zig");
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
const Metal = if (has_metal) @import("deepseek_v41_gpu.zig").Compute else noreturn;
const MetalBuffer = if (has_metal) @import("metal.zig").Buffer else noreturn;
const Vulkan = if (vulkan.enabled) @import("deepseek_v41_vulkan.zig").Compute else noreturn;
const VulkanBuffer = if (vulkan.enabled) Vulkan.Buffer else noreturn;
const Allocator = std.mem.Allocator;

pub const Driver = union(enum) { metal: Metal, vulkan: Vulkan };
const Buffer = union(enum) { metal: MetalBuffer, vulkan: VulkanBuffer };
const Call = ops.Dispatch(Buffer);
const Scratch = enum { dummy, input, rotated, dots, gate, up, mid, down, routes, out, aux, extra, token, draft_input, markov, hc_mix, hc_pre, collapsed, norm, norm_kv, query_latent, query_normal, raw_kv, query_kv, grouped, residual, engram_q, engram_k, engram_kv, combined, normalized, attn_mix, router_bias };
const max_slab = 128 * 1024 * 1024;

const Key = struct {
    ptr: usize,
    width: usize,
    height: usize,
    row: usize,
    count: usize,
    encoding: ops.Matrix.Encoding,
    meta: [4]usize,
};

const Source = struct {
    rows: usize,
    cols: usize,
    data: union(ops.Matrix.Encoding) {
        f32: []const u8,
        bf16: []const u8,
        f16: []const u8,
        mul1: checkpoint.EXL3Weight,
        fp8_e8m0: struct { data: []const u8, scales: []const u8 },
    },

    fn linear(w: math.Linear) !Source {
        return .{ .rows = w.rows, .cols = w.cols, .data = switch (w.storage) {
            .f32 => |v| .{ .f32 = std.mem.sliceAsBytes(v) },
            .bf16_le => |v| .{ .bf16 = v },
            .custom => .{ .mul1 = model.packedWeight(w) orelse return error.UnsupportedDeviceProjection },
        } };
    }

    fn view(w: checkpoint.FloatView, rows: usize, cols: usize) !Source {
        if (w.len() != try std.math.mul(usize, rows, cols)) return error.InvalidShape;
        const bytes = w.view.tensor.bytes;
        return .{ .rows = rows, .cols = cols, .data = switch (w.view.tensor.dtype) {
            .f32 => .{ .f32 = bytes },
            .bf16 => .{ .bf16 = bytes },
            .f16 => .{ .f16 = bytes },
            else => return error.UnsupportedDeviceProjection,
        } };
    }

    fn asPacked(w: checkpoint.EXL3Weight) !Source {
        _ = try model.ScalarProjection.init(w);
        return .{ .rows = w.n, .cols = w.k, .data = .{ .mul1 = w } };
    }

    fn key(s: Source, first: usize, count: usize) Key {
        const bytes = switch (s.data) {
            .f32, .bf16, .f16 => |v| v,
            .mul1 => |w| w.trellis.tensor.bytes,
            .fp8_e8m0 => |w| w.data,
        };
        const meta: [4]usize = switch (s.data) {
            .mul1 => |w| .{
                @intFromPtr(w.suh.view.tensor.bytes.ptr),
                @intFromPtr(w.svh.view.tensor.bytes.ptr),
                if (w.out_scales) |f| @intFromPtr(f.view.tensor.bytes.ptr) else 0,
                if (w.bias) |f| @intFromPtr(f.view.tensor.bytes.ptr) else 0,
            },
            .fp8_e8m0 => |w| .{ @intFromPtr(w.scales.ptr), 0, 0, 0 },
            else => @splat(0),
        };
        return .{ .ptr = @intFromPtr(bytes.ptr), .width = s.cols, .height = s.rows, .row = first, .count = count, .encoding = s.data, .meta = meta };
    }

    fn rowBlock(s: Source) usize {
        return switch (s.data) {
            .mul1 => 128,
            .fp8_e8m0 => 32,
            else => 1,
        };
    }

    fn size(s: Source, n: usize) !usize {
        const cells = try std.math.mul(usize, s.cols, n);
        const data = switch (s.data) {
            .f32 => try std.math.mul(usize, cells, 4),
            .bf16, .f16 => try std.math.mul(usize, cells, 2),
            .fp8_e8m0 => std.mem.alignForward(usize, cells, 4) + divUp(n, 32) * divUp(s.cols, 32),
            .mul1 => |w| blk: {
                const ring = try std.math.mul(usize, cells / 16, w.rate_x2);
                const meta = try std.math.mul(usize, s.cols + n * (@as(usize, 1) + @intFromBool(w.out_scales != null) + @intFromBool(w.bias != null)), 4);
                break :blk try std.math.add(usize, ring, meta);
            },
        };
        return @sizeOf(ops.Matrix) + std.mem.alignForward(usize, data, 4);
    }

    fn write(s: Source, dst: []u8, first: usize, count: usize) void {
        var header: ops.Matrix = .{ .encoding = s.data };
        const data = dst[@sizeOf(ops.Matrix)..];
        switch (s.data) {
            .f32 => |v| transposePayload(4, data, v, s.cols, first, count),
            .bf16, .f16 => |v| transposePayload(2, data, v, s.cols, first, count),
            .fp8_e8m0 => |w| {
                const cells = s.cols * count;
                const start = std.mem.alignForward(usize, cells, 4);
                const stride = divUp(s.cols, 32);
                const scale_len = divUp(count, 32) * stride;
                transposePayload(1, data[0..start], w.data, s.cols, first, count);
                @memcpy(data[start..][0..scale_len], w.scales[(first / 32) * stride ..][0..scale_len]);
                @memset(data[start + scale_len ..], 0);
                header.rate = @intCast(stride);
                header.scale = @intCast((@sizeOf(ops.Matrix) + start) / 4);
            },
            .mul1 => |w| {
                const ring_bytes = @as(usize, w.rate_x2) * 16;
                const row_bytes = count / 16 * ring_bytes;
                const all_rows = s.rows / 16 * ring_bytes;
                const offset = first / 16 * ring_bytes;
                const src = w.trellis.tensor.bytes;
                for (0..s.cols / 16) |kt|
                    @memcpy(data[kt * row_bytes ..][0..row_bytes], src[kt * all_rows + offset ..][0..row_bytes]);
                var pos = (s.cols / 16) * row_bytes;
                header.rate = w.rate_x2;
                header.suh = appendMeta(data, &pos, w.suh, 0, s.cols);
                header.svh = appendMeta(data, &pos, w.svh, first, count);
                if (w.out_scales) |m| header.scale = appendMeta(data, &pos, m, first, count);
                if (w.bias) |m| header.bias = appendMeta(data, &pos, m, first, count);
            },
        }
        @memcpy(dst[0..@sizeOf(ops.Matrix)], std.mem.asBytes(&header));
    }
};

/// One invocation owns an output row and preserves the oracle's addition
/// order. Store native weights K-major so adjacent invocations coalesce.
fn transposePayload(comptime bytes: usize, dest: []u8, src: []const u8, k: usize, first: usize, rows: usize) void {
    const tile = 32;
    var r: usize = 0;
    while (r < rows) : (r += tile) {
        var c: usize = 0;
        while (c < k) : (c += tile) {
            for (c..@min(c + tile, k)) |col| for (r..@min(r + tile, rows)) |row| {
                const at = ((first + row) * k + col) * bytes;
                @memcpy(dest[(col * rows + row) * bytes ..][0..bytes], src[at..][0..bytes]);
            };
        }
    }
    @memset(dest[rows * k * bytes ..], 0);
}

fn appendMeta(dest: []u8, cursor: *usize, w: checkpoint.FloatView, first: usize, count: usize) u32 {
    const offset: u32 = @intCast((cursor.* + @sizeOf(ops.Matrix)) / 4);
    for (first..first + count) |i| {
        std.mem.writeInt(u32, dest[cursor.*..][0..4], @bitCast(w.at(i)), .little);
        cursor.* += 4;
    }
    return offset;
}

const BankKey = struct { experts: usize, count: usize, shared: [3]Key };
const Bank = struct { first: usize, count: usize, weights: [3]Buffer, mul1: [3]bool };

pub const Compute = struct {
    a: Allocator,
    driver: Driver,
    buffers: std.ArrayList(Buffer) = .empty,
    scratch: std.EnumArray(Scratch, Buffer) = undefined,
    commands: std.ArrayList(Call) = .empty,
    slab_limit: usize = max_slab,
    native: std.AutoHashMapUnmanaged(Key, Buffer) = .empty,
    banks: std.AutoHashMapUnmanaged(BankKey, []Bank) = .empty,

    /// Driver ownership transfers even if setup fails. Model mappings must
    /// outlive the context, including all cache keys and borrowed sources.
    pub fn init(a: Allocator, driver: Driver, c: forward.Config, draft_width: usize) !Compute {
        var self: Compute = .{ .a = a, .driver = driver };
        errdefer self.deinit();
        const slots = @import("deepseek_config.zig").export_top_k_limit + 1;
        const cols = @max(5 * c.hidden_size, c.moe_intermediate_size, c.q_lora_rank, c.o_groups * c.o_lora_rank, c.num_attention_heads * c.head_dim, if (c.engram) |e| e.width() else 0, draft_width);
        const vector = @max(c.num_attention_heads * c.head_dim, c.vocab_size, cols, c.index_head_dim * c.index_n_heads, 384);
        const routed = try std.math.mul(usize, @max(c.hidden_size, c.moe_intermediate_size), slots);
        for (0..std.enums.values(Scratch).len) |i| {
            const s: Scratch = @fromBackingInt(@intCast(i));
            const words: usize = switch (s) {
                .dummy, .token => 1,
                .routes => 2 * slots,
                .input, .draft_input, .markov => cols,
                .rotated, .dots => @max(vector, routed),
                .gate, .up, .mid, .down => @max(routed, c.n_routed_experts, 24),
                .out, .extra => vector,
                .aux => @max(c.n_routed_experts, 27),
                .hc_mix, .attn_mix => hc.mix_count,
                .router_bias => @import("deepseek_config.zig").export_expert_limit,
                .combined => 4 * c.hidden_size,
                .hc_pre => 4,
                .collapsed, .normalized => c.hidden_size,
                .norm => @max(c.hidden_size, c.q_lora_rank),
                .norm_kv, .raw_kv, .query_kv => c.head_dim,
                .query_latent, .query_normal => c.q_lora_rank,
                .grouped => c.o_groups * c.o_lora_rank,
                .residual, .engram_q, .engram_k => if (c.engram != null) c.hidden_size * 4 else 1,
                .engram_kv => if (c.engram != null) c.hidden_size * 5 else 1,
            };
            const bytes = try std.math.mul(usize, words, 4);
            if (words > std.math.maxInt(u32) or bytes > self.limit()) return error.DeepSeekDeviceBufferLimit;
            const buffer = switch (self.driver) {
                .metal => |drv| if (has_metal) Buffer{ .metal = try drv.allocate(bytes) } else unreachable,
                .vulkan => |drv| if (vulkan.enabled) Buffer{ .vulkan = try drv.allocate(bytes) } else unreachable,
            };
            self.scratch.set(s, try self.own(buffer));
        }
        return self;
    }

    pub fn deinit(self: *Compute) void {
        switch (self.driver) {
            .metal => |*drv| if (has_metal) drv.deinit(),
            .vulkan => |*drv| if (vulkan.enabled) drv.deinit(),
        }
        for (self.buffers.items) |b| self.free(b);
        self.buffers.deinit(self.a);
        self.commands.deinit(self.a);
        var it = self.banks.valueIterator();
        while (it.next()) |v| self.a.free(v.*);
        self.banks.deinit(self.a);
        self.native.deinit(self.a);
    }

    /// Reject checkpoints whose kept weights alone exceed the advertised
    /// resident budget, before a prefill can commit any token. This is not a
    /// reservation: other GPU users and allocation overhead can reduce the
    /// usable budget further. The host cache and HPLE tables are not counted.
    pub fn checkCapacity(self: *const Compute, graph: forward.Graph, stages: []const StageWeights, draft: ?dspark.HeadWeights) !void {
        const budget = switch (self.driver) {
            .metal => |drv| if (has_metal) drv.device.recommendedMaxWorkingSetSize() else unreachable,
            .vulkan => |drv| if (vulkan.enabled) drv.device.deviceLocalBytes() else unreachable,
        };
        if (budget == 0) return;
        var bytes = try weightBytes(graph.weights.head);
        for (graph.weights.layers) |l| {
            bytes += try layerBytes(l.attn_hc, l.ffn_hc, l.attention, l.moe);
            if (l.engram) |e| bytes += try weightBytes(e.wkv);
            if (bytes > budget) return error.DeepSeekDeviceMemoryBudget;
        }
        for (stages) |s| {
            bytes += try layerBytes(s.attn_hc, s.ffn_hc, s.attention, s.moe);
            if (bytes > budget) return error.DeepSeekDeviceMemoryBudget;
        }
        if (draft) |head_weights| {
            const h = head_weights.cfg.taps.hidden;
            const k = try head_weights.cfg.taps.width();
            const r = head_weights.cfg.markov_rank;
            const main: Source = switch (head_weights.main) {
                .native => |w| try Source.view(w, h, k),
                .exl3 => |w| try Source.asPacked(w),
                .fp8 => |w| .{ .rows = h, .cols = k, .data = .{ .fp8_e8m0 = .{ .data = w.weight.tensor.bytes, .scales = w.scale.tensor.bytes } } },
            };
            const markov = try Source.view(head_weights.markov_head, head_weights.cfg.vocab, r);
            const confidence = try Source.view(head_weights.confidence_proj, 1, h + r);
            bytes += try main.size(h) + try markov.size(markov.rows) + try confidence.size(1);
        }
        if (bytes > budget) return error.DeepSeekDeviceMemoryBudget;
    }

    fn limit(self: Compute) usize {
        return @min(self.slab_limit, switch (self.driver) {
            .metal => |drv| if (has_metal) drv.limit() else unreachable,
            .vulkan => |drv| if (vulkan.enabled) drv.limit() else unreachable,
        });
    }

    fn free(self: Compute, b: Buffer) void {
        switch (b) {
            .metal => |buf| if (has_metal) buf.deinit(),
            .vulkan => |buf| if (vulkan.enabled) self.driver.vulkan.free(buf),
        }
    }

    fn own(self: *Compute, b: Buffer) !Buffer {
        errdefer self.free(b);
        try self.buffers.append(self.a, b);
        return b;
    }

    fn upload(self: *Compute, data: []const u8) !Buffer {
        if (data.len > self.limit()) return error.DeepSeekDeviceBufferLimit;
        return self.own(switch (self.driver) {
            .metal => |drv| if (has_metal) .{ .metal = try drv.upload(data) } else unreachable,
            .vulkan => |drv| if (vulkan.enabled) .{ .vulkan = try drv.upload(data) } else unreachable,
        });
    }

    fn write(self: *Compute, slot: Scratch, data: []const u8) !void {
        const buffer = self.scratch.get(slot);
        switch (buffer) {
            .metal => |b| if (has_metal) {
                if (data.len > b.length) return error.DeepSeekDeviceBufferLimit;
                @memcpy(b.contents()[0..data.len], data);
            } else unreachable,
            .vulkan => |b| if (vulkan.enabled) try self.driver.vulkan.write(b, data) else unreachable,
        }
    }

    fn read(self: *Compute, slot: Scratch, data: []u8) !void {
        const buffer = self.scratch.get(slot);
        switch (buffer) {
            .metal => |b| if (has_metal) {
                if (data.len > b.length) return error.DeepSeekDeviceBufferLimit;
                @memcpy(data, b.contents()[0..data.len]);
            } else unreachable,
            .vulkan => |b| if (vulkan.enabled) try self.driver.vulkan.read(b, data) else unreachable,
        }
    }

    fn run(self: *Compute) !void {
        switch (self.driver) {
            .metal => |drv| if (has_metal) try drv.submit(self.commands.items) else unreachable,
            .vulkan => |*drv| if (vulkan.enabled) try drv.submit(self.commands.items) else unreachable,
        }
    }

    fn emit(self: *Compute, push: ops.Push, groups: usize, slots: [6]Scratch, weight: ?Buffer) !void {
        var bs: [6]Buffer = undefined;
        for (&bs, slots) |*b, s| b.* = self.scratch.get(s);
        if (weight) |w| bs[1] = w;
        try self.commands.append(self.a, .{ .push = push, .groups = try narrow(groups), .bindings = bs });
    }

    fn matrix(self: *Compute, source: Source, first: usize, count: usize) !Buffer {
        const k = source.key(first, count);
        if (self.native.get(k)) |b| return b;
        try self.native.ensureUnusedCapacity(self.a, 1);
        const bytes = try self.a.alloc(u8, try source.size(count));
        defer self.a.free(bytes);
        source.write(bytes, first, count);
        const b = try self.upload(bytes);
        self.native.putAssumeCapacity(k, b);
        return b;
    }

    fn projectChunk(self: *Compute, w: Buffer, x: Scratch, y: Scratch, k: usize, n: usize, bf: bool, in_offset: usize, out_offset: usize, bank: ?Bank, slots: usize, broadcast: bool, mul1: bool) !void {
        var p: ops.Push = .{
            .a = try narrow(k),
            .b = try narrow(n),
            .c = if (bank != null) try narrow(slots) else 0,
            .d = if (bank) |b| try narrow(b.first) else 0,
            .e = if (bank) |b| try narrow(b.count) else 0,
            .f = try narrow(out_offset),
            .g = try narrow(in_offset),
            .flags = ops.Push.operation(.project_had, bf) | if (broadcast) ops.Push.broadcast else 0,
        };
        if (mul1) try self.emit(p, (k / 128) * slots, .{ x, .dummy, .routes, .dummy, .dummy, .rotated }, w);
        p.flags = (p.flags & ~@as(u32, 255)) | @backingInt(ops.Op.project_dot);
        if (!mul1) p.flags |= ops.Push.project_direct;
        try self.emit(p, divUp(n, ops.lanes) * slots, .{ x, .dummy, .routes, .rotated, .dummy, if (mul1) .dots else y }, w);
        if (mul1) {
            p.flags = (p.flags & ~@as(u32, 255)) | @backingInt(ops.Op.project_finish);
            try self.emit(p, divUp(n, 128) * slots, .{ .dots, .dummy, .routes, .dummy, .dummy, y }, w);
        }
    }

    fn staticProject(self: *Compute, source: Source, first: usize, rows: usize, x: Scratch, y: Scratch, bf: bool) !void {
        try self.staticProjectAt(source, first, rows, x, y, bf, 0, 0);
    }

    fn staticProjectAt(self: *Compute, source: Source, first: usize, rows: usize, x: Scratch, y: Scratch, bf: bool, in_offset: usize, out_offset: usize) !void {
        if (rows == 0) return;
        if (first > source.rows or rows > source.rows - first) return error.InvalidShape;
        const block = source.rowBlock();
        if (first % block != 0 or (rows % block != 0 and (source.data != .fp8_e8m0 or first + rows != source.rows)))
            return error.UnsupportedDeviceProjection;
        // Bound both the descriptor range and the workgroup grid, including
        // on Vulkan's minimum guaranteed maxComputeWorkGroupCount[0].
        const max_rows = (65535 * ops.lanes / block) * block;
        var offset: usize = 0;
        while (offset < rows) {
            var n: usize = @min(rows - offset, max_rows);
            while (try source.size(n) > self.limit()) {
                if (n <= block) return error.DeepSeekDeviceBufferLimit;
                n = @max(1, n / block / 2) * block;
            }
            const w = try self.matrix(source, first + offset, n);
            try self.projectChunk(w, x, y, source.cols, n, bf, in_offset, out_offset + offset, null, 1, false, source.data == .mul1);
            offset += n;
        }
    }

    const RowView = struct { source: Source, first: usize };
    fn rowView(w: math.Linear, first: usize, rows: usize) !RowView {
        if (model.groupedWeights(w)) |groups| {
            const rank = groups[0].rows;
            const within = first % rank;
            if (first / rank >= groups.len or rows > rank - within) return error.UnsupportedDeviceProjection;
            return .{ .source = try Source.linear(groups[first / rank]), .first = within };
        }
        return .{ .source = try Source.linear(w), .first = first };
    }

    pub fn project(self: *Compute, p: math.Precision, w: math.Linear, first: usize, input: []const f32, out: []f32) !void {
        const view = try rowView(w, first, out.len);
        try self.projectSource(view.source, view.first, bf16(p), input, out);
    }

    fn projectSource(self: *Compute, source: Source, first: usize, bf: bool, input: []const f32, out: []f32) !void {
        if (input.len != source.cols) return error.InvalidShape;
        if (out.len == 0) return;
        self.commands.clearRetainingCapacity();
        try self.staticProject(source, first, out.len, .input, .out, bf);
        try self.write(.input, std.mem.sliceAsBytes(input));
        try self.run();
        try self.read(.out, std.mem.sliceAsBytes(out));
    }

    fn encodeNorm(self: *Compute, x: Scratch, weight: Scratch, out: Scratch, width: usize, eps: f32, bf: bool) !void {
        try self.emit(.{ .a = try narrow(width), .g = @bitCast(eps), .flags = ops.Push.operation(.rms_norm, bf) }, 1, .{ x, weight, .dummy, .dummy, .dummy, out }, null);
    }

    fn encodePrepare(self: *Compute, weights: hc.V41Weights, residual: Scratch, pre: Scratch, norm: []const f32, c: forward.Config, p: math.Precision, out: Scratch) !void {
        try self.staticProject(try Source.linear(weights.function), 0, hc.mix_count, residual, .gate, false);
        try self.emit(.{
            .a = try narrow(4 * c.hidden_size),
            .b = try narrow(c.hc_sinkhorn_iters),
            .c = @bitCast(c.rms_norm_eps),
            .d = @bitCast(c.hc_eps),
            .flags = ops.Push.operation(.hc_mix, false),
        }, 1, .{ residual, .aux, .dummy, .gate, .dummy, .hc_mix }, null);
        try self.emit(.{ .a = try narrow(norm.len), .flags = ops.Push.operation(.hc_collapse, bf16(p)) }, divUp(norm.len, ops.lanes), .{ residual, pre, .dummy, .dummy, .dummy, .collapsed }, null);
        try self.encodeNorm(.collapsed, .norm, out, norm.len, c.rms_norm_eps, bf16(p));
        const coefficients = weights.scale ++ weights.base;
        try self.write(.aux, std.mem.asBytes(&coefficients));
        try self.write(.norm, std.mem.sliceAsBytes(norm));
    }

    pub fn prepare(self: *Compute, weights: hc.V41Weights, residual: []const f32, pre: hc.PreMix, norm: []const f32, c: forward.Config, p: math.Precision, out: []f32) !hc.Mixes {
        self.commands.clearRetainingCapacity();
        try self.encodePrepare(weights, .input, .hc_pre, norm, c, p, .out);
        try self.write(.hc_pre, std.mem.asBytes(&pre));
        try self.write(.input, std.mem.sliceAsBytes(residual));
        try self.run();
        var v: [hc.mix_count]f32 = undefined;
        try self.read(.hc_mix, std.mem.asBytes(&v));
        try self.read(.out, std.mem.sliceAsBytes(out));
        return .{ .pre = v[0..4].*, .post = v[4..8].*, .comb = .{ v[8..12].*, v[12..16].*, v[16..20].*, v[20..24].* } };
    }

    pub fn collapse(self: *Compute, residual: []const f32, pre: hc.PreMix, p: math.Precision, out: []f32, norm: ?[]const f32, eps: f32) !void {
        self.commands.clearRetainingCapacity();
        try self.emit(.{ .a = try narrow(out.len), .flags = ops.Push.operation(.hc_collapse, bf16(p)) }, divUp(out.len, ops.lanes), .{ .input, .aux, .dummy, .dummy, .dummy, if (norm == null) .out else .collapsed }, null);
        if (norm) |w| {
            try self.encodeNorm(.collapsed, .norm, .out, out.len, eps, bf16(p));
            try self.write(.norm, std.mem.sliceAsBytes(w));
        }
        try self.write(.input, std.mem.sliceAsBytes(residual));
        try self.write(.aux, std.mem.asBytes(&pre));
        try self.run();
        try self.read(.out, std.mem.sliceAsBytes(out));
    }

    fn encodeCombine(self: *Compute, residual: Scratch, mix: Scratch, value: Scratch, out: Scratch, hidden: usize, p: math.Precision) !void {
        try self.emit(.{ .a = try narrow(hidden), .flags = ops.Push.operation(.hc_combine, bf16(p)) }, divUp(hidden, ops.lanes), .{ residual, mix, .dummy, value, .dummy, out }, null);
    }

    pub fn finishLayer(self: *Compute, ffn: forward.Ffn, c: forward.Config, p: math.Precision, residual: []f32, m: hc.Mixes, attn: []const f32) !hc.PreMix {
        self.commands.clearRetainingCapacity();
        try self.encodeCombine(.input, .attn_mix, .extra, .combined, c.hidden_size, p);
        try self.encodePrepare(ffn.hc, .combined, .attn_mix, ffn.norm, c, p, .normalized);
        try self.encodeMixture(ffn.moe, c, p, .normalized, .extra);
        try self.encodeCombine(.combined, .hc_mix, .extra, .out, c.hidden_size, p);
        const mix = m.pre ++ m.post ++ m.comb[0] ++ m.comb[1] ++ m.comb[2] ++ m.comb[3];
        try self.write(.input, std.mem.sliceAsBytes(residual));
        try self.write(.attn_mix, std.mem.asBytes(&mix));
        try self.write(.extra, std.mem.sliceAsBytes(attn));
        try self.run();
        try self.read(.out, std.mem.sliceAsBytes(residual));
        if (std.math.isNan(residual[0])) return error.InvalidRouterScore;
        var pre: hc.PreMix = undefined;
        try self.read(.hc_mix, std.mem.asBytes(&pre));
        return pre;
    }

    pub fn injectEngram(self: *Compute, w: forward.Engram, embedding: []const f32, residual: []f32, eps: f32, p: math.Precision) !void {
        self.commands.clearRetainingCapacity();
        const bf = bf16(p);
        try self.staticProject(try Source.linear(w.wkv), 0, w.wkv.rows, .input, .engram_kv, bf);
        try self.emit(.{ .a = try narrow(residual.len / 4), .g = @bitCast(eps), .flags = ops.Push.operation(.engram_inject, bf) }, 4, .{ .residual, .engram_q, .engram_k, .engram_kv, .dummy, .out }, null);
        try self.write(.input, std.mem.sliceAsBytes(embedding));
        try self.write(.residual, std.mem.sliceAsBytes(residual));
        try self.write(.engram_q, std.mem.sliceAsBytes(w.q_weight));
        try self.write(.engram_k, std.mem.sliceAsBytes(w.k_weight));
        try self.run();
        try self.read(.out, std.mem.sliceAsBytes(residual));
    }

    pub fn attentionInput(self: *Compute, weights: forward.Attention, x: []const f32, qr: []f32, q: []f32, kv: []f32, eps: f32, p: math.Precision) !void {
        self.commands.clearRetainingCapacity();
        const bf = bf16(p);
        try self.staticProject(try Source.linear(weights.q_a), 0, qr.len, .input, .query_latent, bf);
        try self.encodeNorm(.query_latent, .norm, .query_normal, qr.len, eps, bf);
        try self.staticProject(try Source.linear(weights.q_b), 0, q.len, .query_normal, .out, bf);
        try self.staticProject(try Source.linear(weights.kv), 0, kv.len, .input, .raw_kv, bf);
        try self.encodeNorm(.raw_kv, .norm_kv, .query_kv, kv.len, eps, bf);
        try self.write(.input, std.mem.sliceAsBytes(x));
        try self.write(.norm, std.mem.sliceAsBytes(weights.q_norm));
        try self.write(.norm_kv, std.mem.sliceAsBytes(weights.kv_norm));
        try self.run();
        try self.read(.query_normal, std.mem.sliceAsBytes(qr));
        try self.read(.out, std.mem.sliceAsBytes(q));
        try self.read(.query_kv, std.mem.sliceAsBytes(kv));
    }

    pub fn attentionOutput(self: *Compute, weights: forward.Attention, groups: usize, rank: usize, x: []const f32, out: []f32, p: math.Precision) !void {
        self.commands.clearRetainingCapacity();
        const width = x.len / groups;
        for (0..groups) |group| {
            const first = group * rank;
            const view = try rowView(weights.o_a, first, rank);
            try self.staticProjectAt(view.source, view.first, rank, .input, .grouped, bf16(p), group * width, first);
        }
        try self.staticProject(try Source.linear(weights.o_b), 0, out.len, .grouped, .out, bf16(p));
        try self.write(.input, std.mem.sliceAsBytes(x));
        try self.run();
        try self.read(.out, std.mem.sliceAsBytes(out));
    }

    fn getBanks(self: *Compute, weights: forward.Moe) ![]const Bank {
        const shared = try expertSources(weights.shared);
        const key: BankKey = .{
            .experts = @intFromPtr(weights.experts.ptr),
            .count = weights.experts.len,
            .shared = .{ shared[0].key(0, 0), shared[1].key(0, 0), shared[2].key(0, 0) },
        };
        if (self.banks.get(key)) |banks| return banks;
        try self.banks.ensureUnusedCapacity(self.a, 1);
        const keep = self.buffers.items.len;
        errdefer {
            for (self.buffers.items[keep..]) |b| self.free(b);
            self.buffers.shrinkRetainingCapacity(keep);
        }
        var banks: std.ArrayList(Bank) = .empty;
        defer banks.deinit(self.a);
        const total = weights.experts.len + 1;
        var first: usize = 0;
        while (first < total) {
            var spans: [3]usize = @splat(0);
            var end = first;
            while (end < total) : (end += 1) {
                const src = try expertSources(expertAt(weights, end));
                var next = spans;
                for (src, &next) |s, *span| span.* += 4 + try s.size(s.rows);
                if (@max(next[0], next[1], next[2]) > self.limit()) break;
                spans = next;
            }
            if (end == first) return error.DeepSeekDeviceBufferLimit;
            const n = end - first;
            var bank: Bank = .{ .first = first, .count = n, .weights = undefined, .mul1 = @splat(false) };
            for (spans, &bank.weights, 0..) |len, *b, branch| {
                const bytes = try self.a.alloc(u8, len);
                defer self.a.free(bytes);
                var cursor = n * 4;
                for (first..end, 0..) |id, j| {
                    const src = (try expertSources(expertAt(weights, id)))[branch];
                    bank.mul1[branch] = bank.mul1[branch] or src.data == .mul1;
                    const size = try src.size(src.rows);
                    std.mem.writeInt(u32, bytes[j * 4 ..][0..4], @intCast(cursor / 4), .little);
                    src.write(bytes[cursor..][0..size], 0, src.rows);
                    cursor += size;
                }
                b.* = try self.upload(bytes);
            }
            try banks.append(self.a, bank);
            first = end;
        }
        const result = try banks.toOwnedSlice(self.a);
        self.banks.putAssumeCapacity(key, result);
        return result;
    }

    fn encodeMixture(self: *Compute, weights: forward.Moe, c: forward.Config, p: math.Precision, x: Scratch, out: Scratch) !void {
        const banks = try self.getBanks(weights);
        const k = c.hidden_size;
        const n = c.moe_intermediate_size;
        const top = c.num_experts_per_tok;
        const slots = top + 1;
        const bf = bf16(p);
        try self.staticProject(try Source.linear(weights.router), 0, weights.experts.len, x, .out, false);
        try self.emit(.{
            .a = try narrow(weights.experts.len),
            .b = try narrow(top),
            .g = @bitCast(c.routed_scaling_factor),
            .flags = ops.Push.operation(.route, false) |
                (if (c.norm_topk_prob) ops.Push.route_normalize else 0) |
                (if (c.scoring_func == .softmax) ops.Push.route_softmax else 0),
        }, 1, .{ .out, .router_bias, .dummy, .dummy, .dummy, .routes }, null);
        for (banks) |bank| {
            try self.projectChunk(bank.weights[0], x, .gate, k, n, bf, 0, 0, bank, slots, true, bank.mul1[0]);
            try self.projectChunk(bank.weights[1], x, .up, k, n, bf, 0, 0, bank, slots, true, bank.mul1[1]);
        }
        try self.emit(.{
            .a = try narrow(n),
            .b = try narrow(slots),
            .g = @bitCast(c.swiglu_limit),
            .flags = ops.Push.operation(.swiglu, bf),
        }, divUp(n * slots, ops.lanes), .{ .gate, .up, .routes, .dummy, .dummy, .mid }, null);
        for (banks) |bank| try self.projectChunk(bank.weights[2], .mid, .down, n, k, bf, 0, 0, bank, slots, false, bank.mul1[2]);
        try self.emit(.{
            .a = try narrow(k),
            .b = try narrow(slots),
            .flags = ops.Push.operation(.reduce, bf),
        }, divUp(k, ops.lanes), .{ .down, .dummy, .routes, .dummy, .dummy, out }, null);
        try self.write(.router_bias, std.mem.sliceAsBytes(weights.selection_bias));
    }

    pub fn mixture(self: *Compute, weights: forward.Moe, c: forward.Config, p: math.Precision, x: []const f32, out: []f32) !void {
        self.commands.clearRetainingCapacity();
        try self.encodeMixture(weights, c, p, .input, .out);
        try self.write(.input, std.mem.sliceAsBytes(x));
        try self.run();
        try self.read(.out, std.mem.sliceAsBytes(out));
        if (std.math.isNan(out[0])) return error.InvalidRouterScore;
    }

    pub fn draftMain(self: *Compute, weights: dspark.MainProjection, x: []const f32, out: []f32) !void {
        const source: Source = switch (weights) {
            .native => |w| try Source.view(w, out.len, x.len),
            .exl3 => |w| try Source.asPacked(w),
            .fp8 => |w| blk: {
                try w.weight.check(.f8_e4m3, &.{ out.len, x.len });
                try w.scale.check(.f8_e8m0, &.{ divUp(out.len, 32), divUp(x.len, 32) });
                break :blk .{
                    .rows = out.len,
                    .cols = x.len,
                    .data = .{ .fp8_e8m0 = .{ .data = w.weight.tensor.bytes, .scales = w.scale.tensor.bytes } },
                };
            },
        };
        try self.projectSource(source, 0, false, x, out);
    }

    pub fn draftScore(self: *Compute, weights: dspark.HeadWeights, head_weights: dspark.VocabularyProjection, previous: u32, hidden: []const f32, norm: []const f32) !dspark.HeadWeights.Score {
        const rank = weights.cfg.markov_rank;
        const vocab = weights.cfg.vocab;
        if (previous >= vocab) return error.TokenOutOfRange;
        const row = try self.a.alloc(f32, hidden.len + rank);
        defer self.a.free(row);
        @memcpy(row[0..hidden.len], hidden);
        for (row[hidden.len..], 0..) |*val, i| val.* = weights.markov_embed.at(@as(usize, previous) * rank + i);
        const source = switch (head_weights) {
            .native => |w| try Source.view(w, vocab, norm.len),
            .exl3 => |w| try Source.asPacked(w),
        };
        self.commands.clearRetainingCapacity();
        try self.staticProject(source, 0, vocab, .input, .out, false);
        try self.staticProject(try Source.view(weights.markov_head, vocab, rank), 0, vocab, .markov, .extra, false);
        try self.staticProject(try Source.view(weights.confidence_proj, 1, row.len), 0, 1, .draft_input, .gate, false);
        try self.emit(.{
            .a = try narrow(vocab),
            .c = try narrow(vocab),
            .d = ops.missing,
            .e = 1,
            .flags = ops.Push.operation(.argmax, false),
        }, 1, .{ .out, .dummy, .dummy, .dummy, .extra, .token }, null);
        try self.write(.input, std.mem.sliceAsBytes(norm));
        try self.write(.markov, std.mem.sliceAsBytes(row[hidden.len..]));
        try self.write(.draft_input, std.mem.sliceAsBytes(row));
        try self.run();
        var token: u32 = undefined;
        var confidence: f32 = undefined;
        try self.read(.token, std.mem.asBytes(&token));
        try self.read(.gate, std.mem.asBytes(&confidence));
        if (token >= vocab or !std.math.isFinite(confidence)) return error.InvalidDSparkScore;
        return .{ .token = token, .confidence_logit = confidence };
    }

    /// Project and select before any vocabulary-sized readback. Optional
    /// logits retain the unmasked scores for callers doing general sampling.
    pub fn head(self: *Compute, w: math.Linear, p: math.Precision, input: []const f32, lo: u32, hi: u32, excluded: ?u32, logits: ?[]f32) !u32 {
        self.commands.clearRetainingCapacity();
        try self.staticProject(try Source.linear(w), 0, w.rows, .input, .out, bf16(p));
        try self.emit(.{
            .a = try narrow(w.rows),
            .b = lo,
            .c = hi,
            .d = excluded orelse ops.missing,
            .flags = ops.Push.operation(.argmax, false),
        }, 1, .{ .out, .dummy, .dummy, .dummy, .dummy, .token }, null);
        try self.write(.input, std.mem.sliceAsBytes(input));
        try self.run();
        var token: u32 = undefined;
        try self.read(.token, std.mem.asBytes(&token));
        if (logits) |out| try self.read(.out, std.mem.sliceAsBytes(out));
        if (token >= w.rows) return error.InvalidDeviceArgmax;
        return token;
    }
};

fn weightBytes(w: math.Linear) !usize {
    if (model.groupedWeights(w)) |groups| {
        var total: usize = 0;
        for (groups) |g| total += try weightBytes(g);
        return total;
    }
    const src = try Source.linear(w);
    return src.size(w.rows);
}

fn layerBytes(attn_hc: hc.V41Weights, ffn_hc: hc.V41Weights, attn: forward.Attention, moe: forward.Moe) !usize {
    const projections = [_]math.Linear{ attn_hc.function, ffn_hc.function, attn.q_a, attn.q_b, attn.kv, attn.o_a, attn.o_b, moe.router };
    var bytes: usize = 0;
    for (projections) |w| bytes += try weightBytes(w);
    if (attn.compressor) |comp| {
        bytes += try weightBytes(comp.kv) + try weightBytes(comp.index_key);
        if (comp.gate) |gate| bytes += try weightBytes(gate);
    }
    if (attn.indexer) |idx| bytes += try weightBytes(idx.q_b) + try weightBytes(idx.weight);
    for (0..moe.experts.len + 1) |id| {
        for (try expertSources(expertAt(moe, id))) |src| bytes += 4 + try src.size(src.rows);
    }
    return bytes;
}

fn expertAt(w: forward.Moe, id: usize) forward.Expert {
    return if (id < w.experts.len) w.experts[id] else w.shared;
}

fn expertSources(w: forward.Expert) ![3]Source {
    return .{ try Source.linear(w.gate), try Source.linear(w.up), try Source.linear(w.down) };
}

fn divUp(n: usize, d: usize) usize {
    return n / d + @intFromBool(n % d != 0);
}

fn narrow(n: usize) !u32 {
    return std.math.cast(u32, n) orelse error.DeepSeekDeviceBufferLimit;
}

fn bf16(p: math.Precision) bool {
    return p == .bf16 or p == .bf16_attention_quantized;
}
