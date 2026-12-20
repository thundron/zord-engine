//! Portable schedule space. Analytic estimates shortlist candidates; only measurements select a winner.
const std = @import("std");
const caps = @import("caps.zig");
const ir = @import("ir.zig");

pub const KernelTemplate = enum(u8) {
    matvec_quant = 0,
    matmul_tiled = 1,
    conv_nd_im2col = 2,
    elementwise_fused = 3,
    reduce_warp = 4,
    scan_linear = 5,
    sdpa_flash = 6,
    gather_scatter = 7,

    fn allowsSplit(self: KernelTemplate) bool {
        return switch (self) {
            .matvec_quant, .matmul_tiled, .conv_nd_im2col, .reduce_warp => true,
            else => false,
        };
    }

    fn allowsStaging(self: KernelTemplate) bool {
        return switch (self) {
            .elementwise_fused, .gather_scatter => false,
            else => true,
        };
    }
};

// Snapshot codes are independent of declaration order in the tensor IR.
const dtypes = [_]ir.DType{
    .f32, .f16, .bf16, .f8_e4m3, .f8_e5m2, .f4_e2m1, .i32,
    .u32, .i16, .u16,  .i8,      .u8,      .bool_,   .packed_quant,
};

/// Static extents after lowering: (rows, columns, contraction) for linear/convolution
/// templates; (queries, keys, depth) for attention; (1, sequences, length) for
/// reduction/scan; (1, elements, 1) for elementwise/indexing. `batch` counts
/// independent instances, including groups or heads when applicable.
/// `variant_hash` distinguishes semantics not described by these axes (layout,
/// strides, masks, etc.); the caller supplies a stable value when those vary.
pub const ShapeKey = struct {
    template: KernelTemplate,
    m: u64 = 1,
    n: u64 = 1,
    k: u64 = 1,
    batch: u64 = 1,
    dtype: ir.DType = .f32,
    /// Optional packed right operand of a contraction; registry ID and actual block geometry.
    rhs_codec_id: u16 = 0,
    rhs_block_elems: u32 = 0,
    rhs_block_bytes: u32 = 0,
    variant_hash: u64 = 0,
    epilogue_hash: u64 = 0,

    pub const encoded_size = 60;

    pub fn isValid(self: ShapeKey) bool {
        if (self.m == 0 or self.n == 0 or self.k == 0 or self.batch == 0 or self.dtype == .packed_quant) return false;
        switch (self.template) {
            .matvec_quant, .reduce_warp, .scan_linear => if (self.m != 1) return false,
            .elementwise_fused, .gather_scatter => if (self.m != 1 or self.k != 1) return false,
            else => {},
        }
        if (self.rhs_codec_id == 0) return self.rhs_block_elems == 0 and self.rhs_block_bytes == 0;
        return switch (self.template) {
            .matvec_quant, .matmul_tiled, .conv_nd_im2col => self.rhs_block_elems != 0 and
                self.rhs_block_bytes != 0 and self.k % self.rhs_block_elems == 0,
            else => false,
        };
    }

    pub fn eql(a: ShapeKey, b: ShapeKey) bool {
        return std.mem.eql(u8, &a.toBytes(), &b.toBytes());
    }

    pub fn hash(self: ShapeKey) u64 {
        return std.hash.Fnv1a_64.hash(&self.toBytes());
    }

    pub fn toBytes(self: ShapeKey) [encoded_size]u8 {
        var bytes: [encoded_size]u8 = undefined;
        bytes[0] = @backingInt(self.template);
        bytes[1] = @intCast(std.mem.findScalar(ir.DType, &dtypes, self.dtype).?);
        std.mem.writeInt(u16, bytes[2..4], self.rhs_codec_id, .little);
        std.mem.writeInt(u32, bytes[4..8], self.rhs_block_elems, .little);
        std.mem.writeInt(u32, bytes[8..12], self.rhs_block_bytes, .little);
        inline for (.{ "m", "n", "k", "batch", "variant_hash", "epilogue_hash" }, 0..) |name, i| {
            std.mem.writeInt(u64, bytes[12 + 8 * i ..][0..8], @field(self, name), .little);
        }
        return bytes;
    }

    pub fn fromBytes(bytes: *const [encoded_size]u8) ?ShapeKey {
        if (bytes[1] >= dtypes.len) return null;
        var key: ShapeKey = .{
            .template = std.enums.fromInt(KernelTemplate, bytes[0]) orelse return null,
            .dtype = dtypes[bytes[1]],
            .rhs_codec_id = std.mem.readInt(u16, bytes[2..4], .little),
            .rhs_block_elems = std.mem.readInt(u32, bytes[4..8], .little),
            .rhs_block_bytes = std.mem.readInt(u32, bytes[8..12], .little),
        };
        inline for (.{ "m", "n", "k", "batch", "variant_hash", "epilogue_hash" }, 0..) |name, i| {
            @field(key, name) = std.mem.readInt(u64, bytes[12 + 8 * i ..][0..8], .little);
        }
        return if (key.isValid()) key else null;
    }
};

pub const Staging = enum(u8) { direct = 0, shared = 1 };

/// Workgroup tile extents and dispatch choices. Split partitions contain
/// whole K tiles; their partials are combined separately. A direct tile uses
/// no explicitly staged storage. Non-subgroup devices use logical warps of one lane.
pub const ScheduleCandidate = struct {
    template: KernelTemplate,
    tile_m: u32 = 1,
    tile_n: u32 = 1,
    tile_k: u32 = 1,
    warps_per_workgroup: u32 = 1,
    lanes_per_warp: u32 = 1,
    split_k: u32 = 1,
    staging: Staging = .direct,

    pub const encoded_size = 26;
    const axes = .{ "tile_m", "tile_n", "tile_k", "warps_per_workgroup", "lanes_per_warp", "split_k" };

    pub fn workgroupThreads(self: ScheduleCandidate) u64 {
        return @as(u64, self.warps_per_workgroup) * self.lanes_per_warp;
    }

    /// Structural check without a device. Use `estimate` to check current resource limits.
    pub fn fitsShape(self: ScheduleCandidate, shape: ShapeKey) bool {
        if (!shape.isValid() or self.template != shape.template or !self.hasPositiveAxes()) return false;
        if (self.workgroupThreads() > std.math.maxInt(u32)) return false;
        if (self.tile_m > shape.m or self.tile_n > shape.n or self.tile_k > shape.k) return false;
        if (shape.rhs_block_elems != 0 and self.tile_k % shape.rhs_block_elems != 0) return false;
        if (self.staging == .shared and !self.template.allowsStaging()) return false;
        return self.split_k == 1 or (self.template.allowsSplit() and self.split_k <= ceilDiv(shape.k, self.tile_k));
    }

    fn hasPositiveAxes(self: ScheduleCandidate) bool {
        inline for (axes) |name| if (@field(self, name) == 0) return false;
        return true;
    }

    pub fn toBytes(self: ScheduleCandidate) [encoded_size]u8 {
        var bytes: [encoded_size]u8 = undefined;
        bytes[0] = @backingInt(self.template);
        bytes[1] = @backingInt(self.staging);
        inline for (axes, 0..) |name, i| {
            std.mem.writeInt(u32, bytes[2 + 4 * i ..][0..4], @field(self, name), .little);
        }
        return bytes;
    }

    pub fn fromBytes(bytes: *const [encoded_size]u8) ?ScheduleCandidate {
        var candidate: ScheduleCandidate = .{
            .template = std.enums.fromInt(KernelTemplate, bytes[0]) orelse return null,
            .staging = std.enums.fromInt(Staging, bytes[1]) orelse return null,
        };
        inline for (axes, 0..) |name, i| {
            @field(candidate, name) = std.mem.readInt(u32, bytes[2 + 4 * i ..][0..4], .little);
        }
        return if (candidate.hasPositiveAxes()) candidate else null;
    }
};

pub const RooflineEstimate = struct {
    bytes_moved: u64,
    flops: u64,
    shared_bytes_per_workgroup: u32,
    bw_floor_us: f64,
    compute_floor_us: f64,
    shared_floor_us: f64,
    estimated_utilization: f64,
    roof_us: f64,

    /// Pareto comparison: no worse latency, traffic, scratch, or utilization,
    /// and strictly better on at least one of those axes.
    pub fn dominates(a: RooflineEstimate, b: RooflineEstimate) bool {
        return a.roof_us <= b.roof_us and a.bytes_moved <= b.bytes_moved and
            a.shared_bytes_per_workgroup <= b.shared_bytes_per_workgroup and
            a.estimated_utilization >= b.estimated_utilization and
            (a.roof_us < b.roof_us or a.bytes_moved < b.bytes_moved or
                a.shared_bytes_per_workgroup < b.shared_bytes_per_workgroup or
                a.estimated_utilization > b.estimated_utilization);
    }
};

pub const Finalist = struct { candidate: ScheduleCandidate, estimate: RooflineEstimate };
pub const EstimateError = error{ InvalidShape, InvalidDeviceCaps, InvalidCandidate, Overflow };

const Limits = struct {
    units: u32,
    lanes: u32,
    max_threads: u32,
    shared_bytes: u32,
    dram_gbs: f64,
    shared_gbs: f64,
    launch_us: f64,
    compute_tflops: f64,

    fn from(device: *const caps.DeviceCaps) EstimateError!Limits {
        const limits: Limits = .{
            .units = device.compute_units.value,
            .lanes = if (device.supports_subgroups.value) device.warp_size.value else 1,
            .max_threads = device.max_workgroup_threads.value,
            .shared_bytes = device.shared_mem_bytes.value,
            .dram_gbs = device.dram_bw_gbs.value,
            .shared_gbs = device.shared_bw_gbs.value,
            .launch_us = device.launch_overhead_us.value,
            .compute_tflops = device.fp16_tflops.value,
        };
        if (limits.units == 0 or limits.lanes == 0 or limits.lanes > limits.max_threads or limits.dram_gbs <= 0)
            return error.InvalidDeviceCaps;
        for ([_]f64{ limits.dram_gbs, limits.shared_gbs, limits.launch_us, limits.compute_tflops }) |value| {
            if (!std.math.isFinite(value) or value < 0) return error.InvalidDeviceCaps;
        }
        return limits;
    }
};

pub fn estimate(device: *const caps.DeviceCaps, shape: ShapeKey, candidate: ScheduleCandidate) EstimateError!RooflineEstimate {
    if (!shape.isValid()) return error.InvalidShape;
    return evaluate(try Limits.from(device), shape, candidate);
}

fn evaluate(limits: Limits, shape: ShapeKey, c: ScheduleCandidate) EstimateError!RooflineEstimate {
    if (!c.fitsShape(shape) or c.lanes_per_warp != limits.lanes or c.workgroupThreads() > limits.max_threads)
        return error.InvalidCandidate;
    const m_tiles = ceilDiv(shape.m, c.tile_m);
    const n_tiles = ceilDiv(shape.n, c.tile_n);
    const streamed_n = c.template == .sdpa_flash;
    const groups = try mul(try mul(try mul(m_tiles, if (streamed_n) 1 else n_tiles), shape.batch), c.split_k);
    const staged = c.staging == .shared;
    const outputs = try mul(shape.m, shape.n);
    var bytes: u64 = 0;
    var flops: u64 = 0;
    var shared: u64 = 0;
    var stages: u64 = 1;
    switch (c.template) {
        .matvec_quant, .matmul_tiled, .conv_nd_im2col => {
            // Traffic without inferred cache reuse vs. explicit operand staging.
            const lhs = try mul(try denseBytes(shape.dtype, shape.k), shape.m);
            const rhs = try mul(try rhsRowBytes(shape, shape.k), shape.n);
            bytes = try add(try add(
                try mul(lhs, if (staged) n_tiles else shape.n),
                try mul(rhs, if (staged) m_tiles else shape.m),
            ), try denseBytes(shape.dtype, outputs));
            flops = try mul(2, try mul(outputs, shape.k));
            if (staged) shared = try add(
                try mul(try denseBytes(shape.dtype, c.tile_k), c.tile_m),
                try mul(try rhsRowBytes(shape, c.tile_k), c.tile_n),
            );
        },
        .sdpa_flash => {
            const row = try denseBytes(shape.dtype, shape.k);
            bytes = try mul(2, try mul(row, try add(shape.m, try mul(shape.n, if (staged) m_tiles else shape.m))));
            flops = try mul(outputs, try add(try mul(4, shape.k), 5)); // two contractions and normalization
            if (staged) shared = try mul(try denseBytes(shape.dtype, c.tile_k), @as(u64, c.tile_m) + 2 * @as(u64, c.tile_n));
        },
        .reduce_warp, .scan_linear => {
            const elements = try mul(shape.n, shape.k);
            const written = if (c.template == .scan_linear) elements else shape.n;
            bytes = try add(try denseBytes(shape.dtype, elements), try denseBytes(shape.dtype, written));
            flops = elements;
            if (staged) shared = try denseBytes(shape.dtype, @as(u64, c.tile_n) * c.tile_k);
        },
        .elementwise_fused, .gather_scatter => {
            bytes = try mul(2, try denseBytes(shape.dtype, outputs));
            if (c.template == .gather_scatter) bytes = try add(bytes, try mul(@sizeOf(u32), outputs));
            flops = outputs;
        },
    }
    if (shared > limits.shared_bytes) return error.InvalidCandidate;
    if (c.split_k > 1) {
        // Separate partial write/read pass; partials use full-width accumulators.
        const partials = try mul(outputs, c.split_k);
        bytes = try add(bytes, try mul(partials, 2 * @sizeOf(f32)));
        flops = try add(flops, partials - outputs);
        stages += 1;
    }
    bytes = try mul(bytes, shape.batch);
    flops = try mul(flops, shape.batch);

    const threads = c.workgroupThreads();
    const items = @as(u64, c.tile_m) *| c.tile_n *| c.tile_k;
    const grid_fill = @min(1, asFloat(groups) / asFloat(limits.units));
    const lane_fill = asFloat(@min(items, threads)) / asFloat(threads);
    const m_fill = (asFloat(shape.m) / asFloat(m_tiles)) / asFloat(c.tile_m);
    const n_fill = (asFloat(shape.n) / asFloat(n_tiles)) / asFloat(c.tile_n);
    const utilization = grid_fill * lane_fill * m_fill * n_fill;
    const bw_us = (asFloat(bytes) / 1e3) / limits.dram_gbs;
    // The available compute roof is a proxy, not a per-operation throughput.
    // A zero compute/local-bandwidth roof is unavailable and adds no constraint.
    const compute_us = if (limits.compute_tflops > 0) (asFloat(flops) / 1e6) / limits.compute_tflops else 0;
    const shared_us = if (staged and limits.shared_gbs > 0) (asFloat(bytes) / 1e3) / limits.shared_gbs else 0;
    const roof_us = @max(bw_us, @max(compute_us, shared_us)) / utilization + limits.launch_us * asFloat(stages);
    if (!std.math.isFinite(roof_us)) return error.Overflow;
    return .{
        .bytes_moved = bytes,
        .flops = flops,
        .shared_bytes_per_workgroup = @intCast(shared),
        .bw_floor_us = bw_us,
        .compute_floor_us = compute_us,
        .shared_floor_us = shared_us,
        .estimated_utilization = utilization,
        .roof_us = roof_us,
    };
}

fn rhsRowBytes(shape: ShapeKey, elems: u64) error{Overflow}!u64 {
    if (shape.rhs_codec_id == 0) return denseBytes(shape.dtype, elems);
    return mul(elems / shape.rhs_block_elems, shape.rhs_block_bytes);
}

fn denseBytes(dtype: ir.DType, elems: u64) error{Overflow}!u64 {
    if (dtype == .f4_e2m1) return ceilDiv(elems, 2);
    return mul(elems, dtype.byteSize().?);
}

fn ceilDiv(a: u64, b: u64) u64 {
    return a / b + @intFromBool(a % b != 0);
}

fn asFloat(value: u64) f64 {
    return @floatFromInt(value);
}

fn add(a: u64, b: u64) error{Overflow}!u64 {
    return std.math.add(u64, a, b);
}

fn mul(a: u64, b: u64) error{Overflow}!u64 {
    return std.math.mul(u64, a, b);
}

const Samples = struct {
    // Search density, not a device limit. Samples are rounded to the axis quantum.
    values: [4]u32 = undefined,
    len: usize = 0,

    fn init(bound: u64, quantum: u32, hints: [4]u64) Samples {
        var self: Samples = .{};
        for (hints) |hint| {
            const units = @min(@min(bound, std.math.maxInt(u32)) / quantum, @max(1, hint));
            const value: u32 = @intCast(units * quantum);
            if (std.mem.findScalar(u32, self.values[0..self.len], value) != null) continue;
            self.values[self.len] = value;
            self.len += 1;
        }
        return self;
    }

    fn slice(self: *const Samples) []const u32 {
        return self.values[0..self.len];
    }
};

const Ranked = struct {
    finalist: Finalist,
    dominated: bool = false,
    picked: bool = false,

    fn lessThan(_: void, a: Ranked, b: Ranked) bool {
        const x = a.finalist.estimate;
        const y = b.finalist.estimate;
        if (x.roof_us != y.roof_us) return x.roof_us < y.roof_us;
        if (x.bytes_moved != y.bytes_moved) return x.bytes_moved < y.bytes_moved;
        if (x.shared_bytes_per_workgroup != y.shared_bytes_per_workgroup) return x.shared_bytes_per_workgroup < y.shared_bytes_per_workgroup;
        if (x.estimated_utilization != y.estimated_utilization) return x.estimated_utilization > y.estimated_utilization;
        const c = a.finalist.candidate;
        const d = b.finalist.candidate;
        if (c.staging != d.staging) return @backingInt(c.staging) < @backingInt(d.staging);
        inline for (ScheduleCandidate.axes) |name| {
            if (@field(c, name) != @field(d, name)) return @field(c, name) < @field(d, name);
        }
        return false;
    }
};

/// Return up to `best_k` valid schedules in deterministic measurement order.
/// First retain the Pareto front: its best estimate goes first, then the best
/// representative of each unused (warps, split, staging) family, then remaining
/// front members by rank. Only to fill unused slots, repeat that policy for
/// dominated candidates. Caller owns the returned slice.
pub fn generate(
    allocator: std.mem.Allocator,
    device: *const caps.DeviceCaps,
    shape: ShapeKey,
    best_k: usize,
) (EstimateError || std.mem.Allocator.Error)![]Finalist {
    if (!shape.isValid()) return error.InvalidShape;
    const limits = try Limits.from(device);
    if (best_k == 0) return allocator.alloc(Finalist, 0);
    const max_warps = limits.max_threads / limits.lanes;
    const warps = Samples.init(max_warps, 1, .{ 1, 2, ceilDiv(max_warps, 2), max_warps });
    const quantum = @max(1, shape.rhs_block_elems);
    var ranked: std.ArrayList(Ranked) = .empty;
    defer ranked.deinit(allocator);
    for (warps.slice()) |w| {
        const threads = @as(u64, w) * limits.lanes;
        const ms = Samples.init(shape.m, 1, .{ 1, w, limits.lanes, threads });
        const ns = Samples.init(shape.n, 1, .{ 1, w, limits.lanes, threads });
        const ks = Samples.init(shape.k, quantum, .{ 1, w, ceilDiv(limits.lanes, quantum), ceilDiv(threads, quantum) });
        for (ms.slice()) |m| for (ns.slice()) |n| for (ks.slice()) |k| {
            const grid = ceilDiv(shape.m, m) *| ceilDiv(shape.n, n) *| shape.batch;
            const goal = @max(2, ceilDiv(limits.units, grid));
            const max_split = if (shape.template.allowsSplit()) @min(limits.units, ceilDiv(shape.k, k)) else 1;
            const splits = Samples.init(@min(goal, max_split), 1, .{ 1, 2, ceilDiv(goal, 2), goal });
            for (splits.slice()) |split| for ([_]Staging{ .direct, .shared }) |staging| {
                const candidate: ScheduleCandidate = .{
                    .template = shape.template,
                    .tile_m = m,
                    .tile_n = n,
                    .tile_k = k,
                    .warps_per_workgroup = w,
                    .lanes_per_warp = limits.lanes,
                    .split_k = split,
                    .staging = staging,
                };
                const roof = evaluate(limits, shape, candidate) catch |err| switch (err) {
                    error.InvalidCandidate, error.Overflow => continue,
                    else => return err,
                };
                try ranked.append(allocator, .{ .finalist = .{ .candidate = candidate, .estimate = roof } });
            };
        };
    }
    // The all-one direct launch (one packed block for K if needed) always fits
    // resource limits. If no estimate survived, the arithmetic was unrepresentable.
    if (ranked.items.len == 0) return error.Overflow;
    return shortlist(allocator, ranked.items, best_k);
}

fn shortlist(allocator: std.mem.Allocator, ranked: []Ranked, best_k: usize) std.mem.Allocator.Error![]Finalist {
    std.mem.sortUnstable(Ranked, ranked, {}, Ranked.lessThan);
    for (ranked, 0..) |*item, i| {
        // Every dominator precedes its victims in rank. A dominated entry
        // cannot add any comparisons not already covered by its dominator.
        for (ranked[0..i]) |earlier| {
            if (!earlier.dominated and earlier.finalist.estimate.dominates(item.finalist.estimate)) {
                item.dominated = true;
                break;
            }
        }
    }
    const out = try allocator.alloc(Finalist, @min(best_k, ranked.len));
    var used: usize = 0;
    for ([_]bool{ false, true }) |dominated| for ([_]bool{ true, false }) |novel_only| {
        for (ranked) |*item| {
            if (used == out.len) return out;
            if (item.dominated != dominated or item.picked) continue;
            const c = item.finalist.candidate;
            if (novel_only) {
                for (out[0..used]) |existing| {
                    const e = existing.candidate;
                    if (c.warps_per_workgroup == e.warps_per_workgroup and c.split_k == e.split_k and c.staging == e.staging) break;
                } else {
                    out[used] = item.finalist;
                    item.picked = true;
                    used += 1;
                }
            } else {
                out[used] = item.finalist;
                item.picked = true;
                used += 1;
            }
        }
    };
    return out;
}

fn fixture() caps.DeviceCaps {
    return .{
        .fingerprint = .{ .backend = .cpu, .device_index = 0, .arch_hash = 1, .driver_hash = 2, .compiler_hash = 3 },
        .compute_units = .{ .value = 23, .provenance = .queried },
        .warp_size = .{ .value = 7, .provenance = .queried },
        .max_workgroup_threads = .{ .value = 37, .provenance = .pinned },
        .shared_mem_bytes = .{ .value = 1400, .provenance = .queried },
        .vram_bytes = .{ .value = 0, .provenance = .queried },
        .unified_memory = .{ .value = true, .provenance = .queried },
        .supports_fp16 = .{ .value = true, .provenance = .queried },
        .supports_bf16 = .{ .value = false, .provenance = .queried },
        .supports_int_dot4 = .{ .value = false, .provenance = .queried },
        .supports_hw_fp8 = .{ .value = false, .provenance = .queried },
        .supports_hw_fp4 = .{ .value = false, .provenance = .queried },
        .supports_subgroups = .{ .value = true, .provenance = .queried },
        .supports_external_mem_p2p = .{ .value = false, .provenance = .queried },
        .dram_bw_gbs = .{ .value = 75, .provenance = .measured },
        .l2_bw_gbs = .{ .value = 0, .provenance = .measured },
        .shared_bw_gbs = .{ .value = 300, .provenance = .measured },
        .launch_overhead_us = .{ .value = 0.125, .provenance = .measured },
        .graph_launch_overhead_us = .{ .value = 0, .provenance = .measured },
        .fp16_tflops = .{ .value = 8, .provenance = .measured },
    };
}

const testing = std.testing;

test "shape and candidate have canonical wire representations" {
    const base: ShapeKey = .{
        .template = .matmul_tiled,
        .m = 0x0102_0304_0506_0708,
        .n = 33,
        .k = 80,
        .batch = 3,
        .dtype = .bf16,
        .rhs_codec_id = 0x1234,
        .rhs_block_elems = 5,
        .rhs_block_bytes = 3,
        .variant_hash = 17,
        .epilogue_hash = 23,
    };
    const bytes = base.toBytes();
    try testing.expectEqualSlices(u8, &.{ 1, 2, 0x34, 0x12, 5, 0, 0, 0, 3, 0, 0, 0, 8, 7, 6, 5, 4, 3, 2, 1 }, bytes[0..20]);
    try testing.expectEqualDeep(base, ShapeKey.fromBytes(&bytes).?);
    inline for (.{ "m", "n", "k", "batch", "rhs_codec_id", "rhs_block_elems", "rhs_block_bytes", "variant_hash", "epilogue_hash" }) |name| {
        var key = base;
        @field(key, name) += 1;
        try testing.expect(!base.eql(key));
        try testing.expect(base.hash() != key.hash());
    }
    for (std.enums.values(ir.DType)) |dtype| {
        var key = base;
        key.dtype = dtype;
        const decoded = ShapeKey.fromBytes(&key.toBytes());
        if (dtype == .packed_quant) try testing.expect(decoded == null) else try testing.expectEqualDeep(key, decoded.?);
    }
    const plan: ScheduleCandidate = .{ .template = base.template, .tile_k = 15, .tile_m = 0x0102, .lanes_per_warp = 7, .split_k = 2, .staging = .shared };
    try testing.expect(plan.fitsShape(base));
    const encoded = plan.toBytes();
    try testing.expectEqualSlices(u8, &.{ 1, 1, 2, 1, 0, 0 }, encoded[0..6]);
    try testing.expectEqualDeep(plan, ScheduleCandidate.fromBytes(&encoded).?);
}

test "all templates yield deterministic legal finalists" {
    const device = fixture();
    const shapes = [_]ShapeKey{
        .{ .template = .matvec_quant, .n = 3, .k = 420, .rhs_codec_id = 6, .rhs_block_elems = 5, .rhs_block_bytes = 3 },
        .{ .template = .matmul_tiled, .m = 11, .n = 13, .k = 17 },
        .{ .template = .conv_nd_im2col, .m = 61, .n = 15, .k = 51 },
        .{ .template = .elementwise_fused, .n = 997 },
        .{ .template = .reduce_warp, .n = 3, .k = 211 },
        .{ .template = .scan_linear, .n = 17, .k = 53 },
        .{ .template = .sdpa_flash, .m = 11, .n = 17, .k = 41, .batch = 3 },
        .{ .template = .gather_scatter, .n = 997 },
    };
    for (shapes) |shape| {
        const out = try generate(testing.allocator, &device, shape, 8);
        defer testing.allocator.free(out);
        try testing.expectEqual(@as(usize, 8), out.len);
        const again = try generate(testing.allocator, &device, shape, 8);
        defer testing.allocator.free(again);
        try testing.expectEqualDeep(out, again);
        for (out, 0..) |item, i| {
            const c = item.candidate;
            try testing.expect(c.fitsShape(shape));
            try testing.expectEqual(device.warp_size.value, c.lanes_per_warp);
            try testing.expect(c.workgroupThreads() <= device.max_workgroup_threads.value);
            try testing.expect(item.estimate.shared_bytes_per_workgroup <= device.shared_mem_bytes.value);
            try testing.expectEqualDeep(item.estimate, try estimate(&device, shape, c));
            for (out[0..i]) |earlier| try testing.expect(!std.mem.eql(u8, &earlier.candidate.toBytes(), &c.toBytes()));
        }
    }
}

test "limits, split benefit, packed alignment and invalid estimates" {
    var device = fixture();
    const shape: ShapeKey = .{ .template = .matvec_quant, .k = 50_000, .rhs_codec_id = 9, .rhs_block_elems = 5, .rhs_block_bytes = 3 };
    device.shared_mem_bytes.value = 0;
    const out = try generate(testing.allocator, &device, shape, 12);
    defer testing.allocator.free(out);
    const best = out[0].candidate;
    try testing.expect(best.split_k > 1);
    for (out) |item| {
        try testing.expectEqual(Staging.direct, item.candidate.staging);
        try testing.expectEqual(@as(u32, 0), item.candidate.tile_k % shape.rhs_block_elems);
    }
    var bad = best;
    bad.staging = .shared;
    try testing.expectError(error.InvalidCandidate, estimate(&device, shape, bad));
    bad = best;
    bad.tile_k += 1;
    try testing.expectError(error.InvalidCandidate, estimate(&device, shape, bad));
    bad = best;
    bad.warps_per_workgroup = 6;
    try testing.expectError(error.InvalidCandidate, estimate(&device, shape, bad));

    device.supports_subgroups.value = false;
    device.warp_size.value = 0;
    const scalar = try generate(testing.allocator, &device, shape, 1);
    defer testing.allocator.free(scalar);
    try testing.expectEqual(@as(u32, 1), scalar[0].candidate.lanes_per_warp);
    const empty = try generate(testing.allocator, &device, shape, 0);
    defer testing.allocator.free(empty);
    try testing.expectEqual(@as(usize, 0), empty.len);
    device.supports_subgroups.value = true;
    try testing.expectError(error.InvalidDeviceCaps, generate(testing.allocator, &device, shape, 1));
    device = fixture();
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |bw| {
        device.dram_bw_gbs.value = bw;
        try testing.expectError(error.InvalidDeviceCaps, generate(testing.allocator, &device, shape, 1));
    }
    device = fixture();
    var invalid = shape;
    invalid.k -= 1;
    try testing.expectError(error.InvalidShape, generate(testing.allocator, &device, invalid, 1));
    try testing.expectError(error.Overflow, generate(testing.allocator, &device, .{
        .template = .matmul_tiled,
        .m = std.math.maxInt(u64),
        .n = 2,
    }, 1));
}

test "roofline uses packed bytes, tracked roofs and split partial traffic" {
    var device = fixture();
    device.compute_units.value = 1;
    const shape: ShapeKey = .{ .template = .matvec_quant, .n = 2, .k = 20, .rhs_codec_id = 9, .rhs_block_elems = 5, .rhs_block_bytes = 3 };
    var c: ScheduleCandidate = .{ .template = shape.template, .tile_n = 2, .tile_k = 5, .lanes_per_warp = 7, .staging = .shared };
    const unsplit = try estimate(&device, shape, c);
    try testing.expectEqual(@as(u64, 112), unsplit.bytes_moved); // input 80, weights 24, output 8
    try testing.expectEqual(@as(u64, 80), unsplit.flops);
    try testing.expectEqual(@as(u32, 26), unsplit.shared_bytes_per_workgroup);
    try testing.expectEqual(@as(f64, 1), unsplit.estimated_utilization);
    c.split_k = 3;
    const split = try estimate(&device, shape, c);
    try testing.expectEqual(@as(u64, 160), split.bytes_moved);
    try testing.expectEqual(@as(u64, 84), split.flops);
    try testing.expect(split.roof_us > unsplit.roof_us);
    device.dram_bw_gbs.value /= 2;
    const slower = try estimate(&device, shape, c);
    try testing.expectEqual(split.bw_floor_us * 2, slower.bw_floor_us);
    c.split_k = 5;
    try testing.expectError(error.InvalidCandidate, estimate(&device, shape, c));
}

test "shortlist prefers the Pareto front and diverse families before filling remaining slots" {
    const base: Ranked = .{ .finalist = .{
        .candidate = .{ .template = .matmul_tiled },
        .estimate = .{
            .bytes_moved = 20,
            .flops = 20,
            .shared_bytes_per_workgroup = 0,
            .bw_floor_us = 1,
            .compute_floor_us = 1,
            .shared_floor_us = 0,
            .estimated_utilization = 1,
            .roof_us = 1,
        },
    } };
    var same = base;
    same.finalist.candidate.tile_n = 2;
    same.finalist.estimate.bytes_moved = 19;
    same.finalist.estimate.roof_us = 2;
    var diverse = same;
    diverse.finalist.candidate.split_k = 2;
    diverse.finalist.estimate.bytes_moved = 10;
    diverse.finalist.estimate.roof_us = 3;
    var dominated = base;
    dominated.finalist.candidate.staging = .shared;
    dominated.finalist.estimate.roof_us = 4;
    try testing.expect(base.finalist.estimate.dominates(dominated.finalist.estimate));
    try testing.expect(!base.finalist.estimate.dominates(base.finalist.estimate));
    try testing.expect(!base.finalist.estimate.dominates(same.finalist.estimate));
    var pool = [_]Ranked{ dominated, same, base, diverse };
    const out = try shortlist(testing.allocator, &pool, 4);
    defer testing.allocator.free(out);
    try testing.expectEqualDeep(&[_]Finalist{ base.finalist, diverse.finalist, same.finalist, dominated.finalist }, out);
}
