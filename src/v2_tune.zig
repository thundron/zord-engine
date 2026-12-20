//! Kernel compilation, numerical certification, and measured schedule selection.
const std = @import("std");
const hal = @import("hal/device.zig");
const caps = @import("core/caps.zig");
const schedule = @import("core/schedule.zig");
const verdict_cache = @import("core/verdict_cache.zig");
const msl = @import("core/codegen/msl.zig");
const spirv = @import("core/codegen/spirv.zig");
const cpu = @import("core/codegen/cpu_simd.zig");
const host = @import("pal/host_os.zig");
const Alloc = std.mem.Allocator;

const ir = @import("core/ir.zig");

pub const Stats = struct {
    /// Wall time spent trying cold measurements (not mandatory compilation).
    elapsed_ns: u64 = 0,
    hits: usize = 0,
    /// Classes with a timed, numerically validated implementation.
    measured: usize = 0,
    /// Classes that used the baseline without a completed measurement.
    skipped: usize = 0,
};

pub const Compiled = struct { id: hal.KernelId, launch: hal.LaunchConfig, spec: msl.KernelSpec };

/// The returned kernel ID belongs to the caller. Compilers consume source
/// synchronously. CPU dispatches pass std.mem.asBytes(&compiled.spec).
pub fn compileKernel(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, spec: msl.KernelSpec) !Compiled {
    switch (dev.kind()) {
        .cpu => {
            _ = try cpuLayout(spec);
            return .{ .id = try dev.compileKernel(.{ .cpu_fn = cpuAdapter }), .launch = .{ .block = .{ 1, 1, 1 } }, .spec = spec };
        },
        .metal => {
            const d = try metalDispatch(spec, device_caps);
            const source = try msl.emit(a, spec);
            defer a.free(source);
            return .{
                .id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }),
                .launch = .{ .grid = d.groups, .block = d.local },
                .spec = spec,
            };
        },
        .vulkan => {
            const d = try spirv.dispatch(spec);
            const words = try spirv.emit(a, spec);
            defer a.free(words);
            return .{
                .id = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }),
                .launch = .{ .grid = d.groups, .block = d.local },
                .spec = spec,
            };
        },
        else => return error.UnsupportedBackend,
    }
}

fn metalDispatch(spec: msl.KernelSpec, device_caps: caps.DeviceCaps) !msl.Dispatch {
    const d = try msl.dispatch(spec, device_caps.warp_size.value);
    if (@as(u64, d.local[0]) * d.local[1] * d.local[2] > device_caps.max_workgroup_threads.value)
        return error.InvalidLaunch;
    for (d.groups, d.local) |g, l| _ = std.math.mul(u32, g, l) catch return error.InvalidLaunch;
    const scratch: u64 = switch (spec) {
        .matvec_quant => |p| if (p.split_k > 1) @as(u64, p.rows_per_wg) * p.split_k * @sizeOf(f32) else 0,
        .matmul_tiled => |p| @as(u64, p.tile_k) * (p.tile_m + p.tile_n) * @sizeOf(f32),
        else => 0,
    };
    if (scratch > device_caps.shared_mem_bytes.value) return error.InvalidLaunch;
    // Scratch in these shaders is statically declared, not a HAL allocation.
    return d;
}

const slot_count = 4 + ir.max_epilogue_ops;
const Slot = struct {
    kind: enum { f32, u32, packed_bytes } = .f32,
    count: usize = 0,

    fn bytes(self: Slot) usize {
        return self.count * (if (self.kind == .packed_bytes) @as(usize, 1) else 4);
    }

    fn words(count: usize) Slot {
        return .{ .kind = .u32, .count = count };
    }

    fn floats(count: usize) Slot {
        return .{ .count = count };
    }

    fn packedBytes(codec: msl.CodecId, rows: u32, width: u32) !Slot {
        const row = (try msl.geometry(codec)).rowBytes(width) catch return error.InvalidShape;
        return .{ .kind = .packed_bytes, .count = @intCast(row * rows) };
    }
};

const Layout = struct {
    slots: [slot_count]Slot = @splat(.{}),

    fn bindingLen(self: Layout) usize {
        var len = self.slots.len;
        while (len > 0 and self.slots[len - 1].count == 0) len -= 1;
        return len;
    }
};

/// Minimum accessible CPU bytes at each binding, after its byte offset. Zero
/// means unused; preserve interior slot numbers with a valid dummy binding.
/// Nonpacked bindings with nonzero size are naturally aligned (4 bytes). No
/// input aliases the output. CPU never requires the SPIR-V packed tail pad.
/// CPU SDPA takes a u32 in slot 4 for either dynamic mode: a key count for
/// runtime_visible, or a zero-based token position for position_slot.
pub fn cpuBindingBytes(spec: msl.KernelSpec) ![slot_count]usize {
    const layout = try cpuLayout(spec);
    var result: [slot_count]usize = undefined;
    for (layout.slots, &result) |slot, *bytes| bytes.* = slot.bytes();
    return result;
}

fn cpuLayout(spec: msl.KernelSpec) !Layout {
    const n = try spec.outputLen();
    var result: Layout = .{};
    const s = &result.slots;
    s[0] = Slot.floats(n);
    const channels: usize = switch (spec) {
        .matvec_quant => |p| blk: {
            s[1] = Slot.floats(p.k);
            s[2] = try Slot.packedBytes(p.codec_id, p.n, p.k);
            break :blk p.n;
        },
        .matmul_tiled => |p| blk: {
            s[1] = Slot.floats(@as(usize, p.m) * p.k);
            s[2] = try Slot.packedBytes(p.codec_id, p.n, p.k);
            break :blk p.n;
        },
        .conv2d_direct => |p| blk: {
            s[1] = Slot.floats(@as(usize, p.batch) * p.in_c * p.in_h * p.in_w);
            s[2] = Slot.floats(@as(usize, p.out_c) * (p.in_c / p.groups) * p.kh * p.kw);
            break :blk p.out_c;
        },
        .elementwise => |p| blk: {
            s[1] = Slot.floats(p.lhsBroadcast().inputLen(p.count));
            s[2] = Slot.floats(switch (p.op) {
                .unary => 0,
                .swiglu => p.count,
                .rope => |width| width,
                .binary => p.rhsBroadcast().inputLen(p.count),
            });
            break :blk if (p.channels == 0) n else p.channels;
        },
        .reduce_norm => |p| blk: {
            if (p.kind == .argmax) s[0] = Slot.words(n);
            s[1] = Slot.floats(@as(usize, p.rows) * p.width);
            break :blk 0;
        },
        .sdpa_decode => |p| blk: {
            const keys = p.keyCount();
            s[1] = Slot.floats(n);
            s[2] = Slot.floats(@as(usize, keys) * p.kv_heads * p.head_dim);
            s[3] = s[2];
            if (p.position_slot or p.runtime_visible) s[4] = Slot.words(1);
            break :blk 0;
        },
        .gather => |p| blk: {
            s[1] = Slot.floats(@as(usize, p.rows) * p.width);
            s[3] = Slot.words(p.count);
            break :blk 0;
        },
        .tensor => |tensor| blk: {
            try tensorLayout(tensor, n, s);
            break :blk 0;
        },
        .probe_bandwidth, .probe_fma => blk: {
            s[1] = Slot.floats(n);
            break :blk 0;
        },
    };
    const ep = spec.epilogue();
    const bindings = try msl.epilogueBindings(ep);
    for (ep.slice()) |op| {
        const id = msl.bindingValue(op) orelse continue;
        const i = 4 + bindings.index(id).?;
        const count = if (op == .add_residual) n else channels;
        s[i] = Slot.floats(@max(s[i].count, count));
    }
    for (s) |slot| {
        if (slot.kind != .packed_bytes and slot.count > std.math.maxInt(usize) / 4) return error.InvalidBufferSize;
    }
    return result;
}

fn tensorLayout(tensor: msl.Tensor, n: usize, s: *[slot_count]Slot) !void {
    switch (tensor) {
        .copy => {
            s[0] = Slot.words(n);
            s[1] = Slot.words(n);
        },
        .u32_to_f32 => s[1] = Slot.words(n),
        .decode => |p| s[1] = try Slot.packedBytes(p.codec_id, p.rows, p.width),
        .gather_rows => |p| {
            s[1] = if (p.codec_id == .f32) Slot.floats(@as(usize, p.rows) * p.width) else try Slot.packedBytes(p.codec_id, p.rows, p.width);
            s[3] = Slot.words(p.count);
        },
        .gather_last => |p| {
            s[1] = Slot.floats(@as(usize, p.rows) * p.width * p.inner);
            s[3] = Slot.words(p.count);
        },
        .concat_last => |p| {
            s[1] = Slot.floats(@as(usize, p.rows) * p.left);
            s[2] = Slot.floats(@as(usize, p.rows) * p.right);
        },
        .reduce_sum, .reduce_max => |p| s[1] = Slot.floats(@as(usize, p.outer) * p.width * p.inner),
        .cache_append => |p| {
            s[1] = Slot.floats(p.width);
            s[3] = Slot.words(1);
        },
    }
}

fn typed(comptime T: type, ptr: [*]u8, count: usize) []T {
    return @as([*]T, @ptrCast(@alignCast(ptr)))[0..count];
}

fn runCpu(spec: msl.KernelSpec, layout: Layout, ptrs: []const [*]u8) !void {
    if (ptrs.len < layout.bindingLen()) return error.InvalidBufferSize;
    var f: [slot_count][]f32 = @splat(&.{});
    var u: [slot_count][]u32 = @splat(&.{});
    var b: [slot_count][]u8 = @splat(&.{});
    for (layout.slots[0..layout.bindingLen()], 0..) |slot, i| {
        if (slot.count == 0) continue;
        if (slot.kind != .packed_bytes and @intFromPtr(ptrs[i]) % @alignOf(u32) != 0) return error.InvalidBufferAlignment;
        switch (slot.kind) {
            .f32 => f[i] = typed(f32, ptrs[i], slot.count),
            .u32 => u[i] = typed(u32, ptrs[i], slot.count),
            .packed_bytes => b[i] = ptrs[i][0..slot.count],
        }
    }
    var args: cpu.Buffers = .{ .out = f[0], .out_indices = u[0], .input = f[1], .rhs = f[2], .values = f[3], .weights = b[2], .indices = u[3] };
    if (spec == .sdpa_decode and spec.sdpa_decode.runtime_visible) args.visible = u[4][0];
    if (spec == .tensor) {
        args.input_u32 = u[1];
        args.weights = b[1];
    }
    if (spec == .sdpa_decode and spec.sdpa_decode.position_slot) args.indices = u[4];
    const bindings = try msl.epilogueBindings(spec.epilogue());
    var ep: [ir.max_epilogue_ops][]const f32 = undefined;
    for (ep[0..bindings.len], f[4 .. 4 + bindings.len]) |*dst, src| dst.* = src;
    args.epilogue = ep[0..bindings.len];
    try cpu.run(spec, args);
}

fn cpuAdapter(ptrs: []const [*]u8, push: []const u8, _: [3]u32) void {
    if (push.len != @sizeOf(msl.KernelSpec)) return;
    var spec: msl.KernelSpec = undefined;
    @memcpy(std.mem.asBytes(&spec), push);
    // HAL passes trusted native pointers, not lengths. The caller must meet
    // cpuBindingBytes; missing pointers/alignment can be caught, short slices
    // cannot. The CPU callback is void so bad ABI input has no status channel.
    const layout = cpuLayout(spec) catch return;
    runCpu(spec, layout, ptrs) catch return;
}

pub const Tuner = struct {
    a: Alloc,
    dev: hal.Device,
    device_caps: caps.DeviceCaps,
    cache: ?*verdict_cache.VerdictCache,
    deadline_ns: u64,
    clock: @TypeOf(host.clock) = host.clock,
    stats: Stats = .{},

    pub fn init(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, cache: ?*verdict_cache.VerdictCache, budget_s: u32) Tuner {
        const budget_ns = @min(@as(u64, budget_s) * std.time.ns_per_s, verdict_cache.TuningBudget.max_ms * std.time.ns_per_ms);
        return .{ .a = a, .dev = dev, .device_caps = device_caps, .cache = cache, .deadline_ns = host.clock.nowNs() +| budget_ns };
    }

    fn remaining(self: *const Tuner) u64 {
        return self.deadline_ns -| self.clock.nowNs();
    }

    /// A cache hit does not require a cold budget. The caller deduplicates by
    /// full ShapeKey. If time runs out, an unmeasured baseline is not cached.
    pub fn compile(self: *Tuner, baseline: msl.KernelSpec, key: schedule.ShapeKey) !Compiled {
        const fingerprint = self.device_caps.fingerprint;
        const fixed = baselineCandidate(key);
        if (self.cache) |cache| {
            if (cache.get(key, fingerprint)) |v| hit: {
                const spec = if (std.meta.eql(v.candidate, fixed)) baseline else blk: {
                    _ = schedule.estimate(&self.device_caps, key, v.candidate) catch break :hit;
                    break :blk candidateSpec(baseline, v.candidate, self.device_caps) orelse break :hit;
                };
                const compiled = compileKernel(self.a, self.dev, self.device_caps, spec) catch break :hit;
                self.stats.hits += 1;
                return compiled;
            }
        }
        const fallback = try compileKernel(self.a, self.dev, self.device_caps, baseline);
        errdefer self.dev.destroyKernel(fallback.id);
        if (self.remaining() >= min_trial_ns and affordable(baseline, key, fallback.launch)) {
            const start = self.clock.nowNs();
            defer self.stats.elapsed_ns +|= self.clock.nowNs() -| start;
            const measured = self.measure(fallback, key) catch |err| switch (err) {
                error.NumericalMismatch, error.InvalidReference => return err,
                else => null,
            };
            if (measured) |winner| {
                errdefer if (winner.plan != null) self.dev.destroyKernel(winner.compiled.id);
                self.stats.measured += 1;
                if (self.cache) |cache| try cache.put(key, fingerprint, .{
                    .candidate = winner.plan orelse fixed,
                    .median_us = @as(f64, @floatFromInt(winner.ns)) / std.time.ns_per_us,
                });
                if (winner.plan != null) self.dev.destroyKernel(fallback.id);
                return winner.compiled;
            }
        }
        self.stats.skipped += 1;
        return fallback;
    }

    const Winner = struct { compiled: Compiled, ns: u64, plan: ?schedule.ScheduleCandidate = null };

    fn measure(self: *Tuner, baseline: Compiled, key: schedule.ShapeKey) !?Winner {
        const search = matchesShape(baseline.spec, key) and (self.dev.kind() == .metal or self.dev.kind() == .vulkan);
        const finalists = if (search) try schedule.generate(self.a, &self.device_caps, key, shortlist_len) else &.{};
        defer if (search) self.a.free(finalists);
        var options: [max_alternatives]struct { spec: msl.KernelSpec, plan: schedule.ScheduleCandidate } = undefined;
        var count: usize = 0;
        for (finalists) |f| {
            if (count == options.len) break;
            if (std.meta.eql(f.candidate, baselineCandidate(key))) continue;
            const spec = candidateSpec(baseline.spec, f.candidate, self.device_caps) orelse continue;
            const d = (if (self.dev.kind() == .metal) metalDispatch(spec, self.device_caps) else spirv.dispatch(spec)) catch continue;
            if (!affordable(spec, key, .{ .grid = d.groups, .block = d.local })) continue;
            if (self.dev.kind() == .vulkan and std.meta.eql(d.groups, baseline.launch.grid) and std.meta.eql(d.local, baseline.launch.block)) continue;
            for (options[0..count]) |prior| {
                if (sameSchedule(spec, prior.spec)) break;
                if (self.dev.kind() == .vulkan) {
                    const prev = spirv.dispatch(prior.spec) catch continue;
                    if (std.meta.eql(d, prev)) break;
                }
            } else {
                options[count] = .{ .spec = spec, .plan = f.candidate };
                count += 1;
            }
        }
        if (self.remaining() < min_trial_ns) return null;
        var fixture = try Fixture.init(self, baseline.spec, key);
        defer fixture.deinit();
        const baseline_ns = fixture.bench(self, baseline) catch |err| switch (err) {
            error.NumericalMismatch => null,
            else => return err,
        };
        var best: Winner = .{ .compiled = baseline, .ns = baseline_ns orelse std.math.maxInt(u64) };
        var keep_best = false;
        defer if (!keep_best and best.plan != null) self.dev.destroyKernel(best.compiled.id);
        var lead_ns = @max(min_trial_ns, (baseline_ns orelse 0) *| 6);
        for (options[0..count]) |option| {
            if (self.remaining() < lead_ns) break;
            const start = self.clock.nowNs();
            defer lead_ns = @max(lead_ns, (self.clock.nowNs() -| start) *| 2);
            const compiled = compileKernel(self.a, self.dev, self.device_caps, option.spec) catch continue;
            var keep = false;
            defer if (!keep) self.dev.destroyKernel(compiled.id);
            const ns = fixture.bench(self, compiled) catch continue;
            if (ns < best.ns) {
                if (best.plan != null) self.dev.destroyKernel(best.compiled.id);
                best = .{ .compiled = compiled, .ns = ns, .plan = option.plan };
                keep = true;
            }
        }
        if (self.remaining() == 0 or best.ns == std.math.maxInt(u64)) {
            if (baseline_ns == null) return error.NumericalMismatch;
            return null;
        }
        keep_best = true;
        return best;
    }
};

const shortlist_len = 96;
const max_alternatives = 4;
// Native compile/submit are synchronous and not interruptible. Bound work,
// reserve lead time for a trial and refuse to publish any result after expiry.
const min_trial_ns: u64 = 50 * std.time.ns_per_ms;
const max_trial_bytes = 352 * 1024 * 1024;
const max_trial_macs = 400 * 1024 * 1024;
const max_trial_groups = 1 << 20;

// The compact snapshot already has a candidate field. Reserve the canonical
// unit-tile, one-lane direct entry for the backend's untiled/default emission.
fn baselineCandidate(key: schedule.ShapeKey) schedule.ScheduleCandidate {
    return .{ .template = key.template, .tile_k = @max(1, key.rhs_block_elems) };
}

fn matchesShape(baseline: msl.KernelSpec, key: schedule.ShapeKey) bool {
    if (!key.isValid() or key.batch != 1 or key.dtype != .f32) return false;
    const k, const n, const id = switch (baseline) {
        .matvec_quant => |p| if (key.template == .matvec_quant and key.m == 1) .{ p.k, p.n, p.codec_id } else return false,
        .matmul_tiled => |p| if (key.template == .matmul_tiled and key.m == p.m) .{ p.k, p.n, p.codec_id } else return false,
        else => return false,
    };
    if (key.k != k or key.n != n) return false;
    // A dense f32 RHS may omit the registry ID and block geometry.
    if (id == .f32 and key.rhs_codec_id == 0) return true;
    const geom = msl.geometry(id) catch return false;
    return key.rhs_codec_id == @backingInt(id) and key.rhs_block_elems == geom.block_elems and key.rhs_block_bytes == geom.block_bytes;
}

fn affordable(spec: msl.KernelSpec, key: schedule.ShapeKey, launch: hal.LaunchConfig) bool {
    const layout = cpuLayout(spec) catch return false;
    var bytes: usize = 0;
    for (layout.slots) |slot| bytes +|= slot.bytes();
    return bytes <= max_trial_bytes and key.m *| key.n *| key.k *| key.batch <= max_trial_macs and
        @as(u64, launch.grid[0]) *| launch.grid[1] *| launch.grid[2] <= max_trial_groups;
}

fn sameSchedule(a: msl.KernelSpec, b: msl.KernelSpec) bool {
    return switch (a) {
        .matvec_quant => |p| b == .matvec_quant and p.rows_per_wg == b.matvec_quant.rows_per_wg and p.split_k == b.matvec_quant.split_k,
        .matmul_tiled => |p| b == .matmul_tiled and p.tile_m == b.matmul_tiled.tile_m and p.tile_n == b.matmul_tiled.tile_n and p.tile_k == b.matmul_tiled.tile_k,
        else => false,
    };
}

fn candidateSpec(baseline: msl.KernelSpec, c: schedule.ScheduleCandidate, device_caps: caps.DeviceCaps) ?msl.KernelSpec {
    if (device_caps.fingerprint.backend == .vulkan) {
        if (baseline != .matvec_quant) return null;
        var spec = baseline;
        spec.matvec_quant.rows_per_wg = @min(16, c.tile_n, spec.matvec_quant.n);
        spec.matvec_quant.split_k = @min(8, c.split_k, spec.matvec_quant.k);
        if (sameSchedule(baseline, spec)) return null;
        const d = spirv.dispatch(spec) catch return null;
        if (d.local[0] > device_caps.max_workgroup_threads.value) return null;
        return spec;
    }
    if (device_caps.fingerprint.backend != .metal) return null;
    var spec = baseline;
    switch (spec) {
        .matvec_quant => |*p| {
            const lanes = device_caps.warp_size.value;
            if (lanes == 0 or c.split_k == 0) return null;
            const groups = @min(1024, device_caps.max_workgroup_threads.value) / lanes;
            if (groups == 0) return null;
            p.split_k = @min(c.split_k, p.k, groups, 8);
            p.rows_per_wg = @min(c.tile_n, c.warps_per_workgroup, p.n, 16, groups / p.split_k);
        },
        .matmul_tiled => |*p| {
            p.tile_m = c.tile_m;
            p.tile_n = c.tile_n;
            p.tile_k = c.tile_k;
        },
        else => return null,
    }
    if (sameSchedule(baseline, spec)) return null;
    _ = metalDispatch(spec, device_caps) catch return null;
    return spec;
}

const Fixture = struct {
    a: Alloc,
    dev: hal.Device,
    ids: [slot_count]hal.BufferId = undefined,
    len: usize = 0,
    reference: []align(4) u8,
    readback: []align(4) u8,
    output_words: bool,
    preserves_output: bool,

    fn init(tuner: *const Tuner, spec: msl.KernelSpec, key: schedule.ShapeKey) !Fixture {
        const a = tuner.a;
        const dev = tuner.dev;
        const layout = try cpuLayout(spec);
        const packed_layout: ?struct { msl.CodecId, u32 } = switch (spec) {
            .matvec_quant => |p| .{ p.codec_id, p.k },
            .matmul_tiled => |p| .{ p.codec_id, p.k },
            .tensor => |t| switch (t) {
                .decode => |p| .{ p.codec_id, p.width },
                .gather_rows => |p| if (p.codec_id != .f32) .{ p.codec_id, p.width } else null,
                else => null,
            },
            else => null,
        };
        const output_bytes = layout.slots[0].bytes();
        const reference = try a.alignedAlloc(u8, .@"4", output_bytes);
        errdefer a.free(reference);
        const readback = try a.alignedAlloc(u8, .@"4", output_bytes);
        errdefer a.free(readback);
        var fixture: Fixture = .{
            .a = a,
            .dev = dev,
            .reference = reference,
            .readback = readback,
            .output_words = layout.slots[0].kind == .u32,
            .preserves_output = spec == .tensor and spec.tensor == .cache_append,
        };
        errdefer fixture.freeBuffers();
        const len = layout.bindingLen();
        var arrays: [slot_count][]align(4) u8 = undefined;
        var ptrs: [slot_count][*]u8 = undefined;
        var allocated: usize = 0;
        defer for (arrays[1 .. 1 + allocated]) |bytes| a.free(bytes);
        arrays[0] = reference;
        for (layout.slots[1..len], 1..) |slot, i| {
            arrays[i] = try a.alignedAlloc(u8, .@"4", @max(4, std.mem.alignForward(usize, slot.bytes(), 4)));
            allocated += 1;
        }
        var prng = std.Random.DefaultPrng.init(0x20_02_0a_7e_5eed);
        const rng = prng.random();
        for (arrays[0..len], layout.slots[0..len], 0..) |bytes, slot, i| {
            if (tuner.remaining() < min_trial_ns) return error.TuningDeadline;
            ptrs[i] = bytes.ptr;
            fixture.ids[i] = try dev.allocBuffer(bytes.len, .host_shared);
            fixture.len += 1;
            if (i == 0) continue;
            @memset(bytes, 0); // also initialize dummy bindings and packed tail padding
            switch (slot.kind) {
                .packed_bytes => {
                    const codec_id, const width = packed_layout orelse return error.UnsupportedKernel;
                    try fillWeights(bytes[0..slot.bytes()], codec_id, width, rng);
                },
                .f32 => for (std.mem.bytesAsSlice(f32, bytes)[0..slot.count]) |*x| {
                    x.* = switch (spec) {
                        .elementwise => 0.25 + 0.125 * signedSample(rng),
                        else => 0.25 * signedSample(rng),
                    };
                },
                .u32 => for (std.mem.bytesAsSlice(u32, bytes)[0..slot.count], 0..) |*x, index| {
                    x.* = fixtureIndex(spec, index, rng);
                },
            }
            try dev.upload(fixture.ids[i], 0, bytes);
        }
        // Leave lead time for the host reference, especially packed decode in
        // Debug builds. This is advisory; the MAC cap is the hard work bound.
        const reference_lead = min_trial_ns +| (32 *| key.m *| key.n *| key.k *| key.batch);
        if (tuner.remaining() < reference_lead) return error.TuningDeadline;
        fixture.resetOutput(reference);
        try runCpu(spec, layout, ptrs[0..len]);
        if (!fixture.output_words) for (std.mem.bytesAsSlice(f32, reference)) |f| {
            if (!std.math.isFinite(f)) return error.InvalidReference;
        };
        return fixture;
    }

    fn freeBuffers(self: *Fixture) void {
        for (self.ids[0..self.len]) |id| self.dev.freeBuffer(id);
    }

    fn deinit(self: *Fixture) void {
        self.freeBuffers();
        self.a.free(self.reference);
        self.a.free(self.readback);
    }

    fn resetOutput(self: *const Fixture, bytes: []align(4) u8) void {
        if (self.output_words) {
            @memset(bytes, 0x7f);
        } else @memset(std.mem.bytesAsSlice(f32, bytes), if (self.preserves_output) -1.75 else std.math.nan(f32));
    }

    fn bench(self: *Fixture, tuner: *const Tuner, compiled: Compiled) !u64 {
        const dispatch: hal.DispatchDesc = .{
            .kernel = compiled.id,
            .buffers = self.ids[0..self.len],
            .launch = compiled.launch,
            .push_constants = if (self.dev.kind() == .cpu) std.mem.asBytes(&compiled.spec) else &.{},
        };
        if (tuner.remaining() == 0) return error.TuningDeadline;
        self.resetOutput(self.readback);
        try self.dev.upload(self.ids[0], 0, self.readback);
        if (tuner.remaining() == 0) return error.TuningDeadline;
        _ = try self.dev.submitBatch(&.{dispatch}); // warm-up, and verify full output
        if (tuner.remaining() == 0) return error.TuningDeadline;
        try self.dev.download(self.ids[0], 0, self.readback);
        const valid = if (self.output_words) std.mem.eql(u8, self.reference, self.readback) else validOutput(std.mem.bytesAsSlice(f32, self.reference), std.mem.bytesAsSlice(f32, self.readback));
        if (!valid) return error.NumericalMismatch;
        var samples: [3]u64 = undefined;
        for (&samples) |*sample| {
            if (tuner.remaining() == 0) return error.TuningDeadline;
            const timing = try self.dev.submitBatch(&.{dispatch});
            sample.* = if (self.dev.kind() == .cpu) timing.host_ns else timing.gpu_ns;
            if (sample.* == 0) return error.MissingTiming;
        }
        if (tuner.remaining() == 0) return error.TuningDeadline;
        std.mem.sort(u64, &samples, {}, std.sort.asc(u64));
        return samples[1];
    }
};

fn fixtureIndex(spec: msl.KernelSpec, i: usize, rng: std.Random) u32 {
    return switch (spec) {
        .gather => |p| rng.int(u32) % p.rows,
        .sdpa_decode => |p| if (p.position_slot) p.tokens - 1 else p.keyCount(),
        .tensor => |t| switch (t) {
            .gather_rows => |p| rng.int(u32) % p.rows,
            .gather_last => |p| if (p.signed and i % 2 == 0) 0xffffffff else rng.int(u32) % p.width,
            .cache_append => |p| p.capacity +| 1,
            .u32_to_f32 => rng.int(u16),
            else => rng.int(u32),
        },
        else => rng.int(u32),
    };
}

fn signedSample(rng: std.Random) f32 {
    const value: f32 = @floatFromInt(rng.int(u16));
    return value * (1.0 / 32768.0) - 1.0;
}

fn f16le(out: *[2]u8, value: f32) void {
    std.mem.writeInt(u16, out, @bitCast(@as(f16, @floatCast(value))), .little);
}

fn fillWeights(data: []u8, codec: msl.CodecId, k: u32, rng: std.Random) !void {
    const geom = try msl.geometry(codec);
    const amp = 1.0 / @sqrt(@as(f32, @floatFromInt(k)));
    var offset: usize = 0;
    while (offset < data.len) : (offset += geom.block_bytes) {
        const block = data[offset..][0..geom.block_bytes];
        switch (codec) {
            .f32 => std.mem.writeInt(u32, block[0..4], @bitCast(signedSample(rng) * amp), .little),
            .f16 => f16le(block[0..2], signedSample(rng) * amp),
            .bf16 => {
                const bits: u32 = @bitCast(signedSample(rng) * amp);
                std.mem.writeInt(u16, block[0..2], @truncate(bits >> 16), .little);
            },
            .gguf_q4_0, .gguf_q8_0 => {
                rng.bytes(block[2..]);
                f16le(block[0..2], amp / (if (codec == .gguf_q4_0) @as(f32, 8) else 128));
            },
            .gguf_q4_k => {
                f16le(block[0..2], amp / 60);
                f16le(block[2..4], (amp / 60) * 7.5);
                for (0..4) |j| {
                    const lo = 1 + @as(u8, rng.int(u2));
                    const hi = 1 + @as(u8, rng.int(u2));
                    block[4 + j] = lo;
                    block[8 + j] = lo;
                    block[12 + j] = hi | (hi << 4);
                }
                rng.bytes(block[16..]);
            },
            .gguf_q6_k => {
                rng.bytes(block[0..192]);
                for (block[192..208]) |*x| {
                    const signed = @as(i8, @intCast(rng.int(u3))) - 4;
                    x.* = @bitCast(signed);
                }
                f16le(block[208..210], amp / 128);
            },
            else => return error.UnsupportedCodec,
        }
    }
}

fn validOutput(reference: []const f32, actual: []const f32) bool {
    if (reference.len != actual.len) return false;
    for (reference, actual) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y) or @abs(x - y) > 0.01) return false;
    }
    return true;
}

const testing = std.testing;

fn testCaps(backend: caps.BackendKind) caps.DeviceCaps {
    const u32_value = caps.Tracked(u32).init;
    const flag = caps.Tracked(bool).init;
    const roof = caps.Tracked(f64).init;
    return .{
        .fingerprint = .{ .backend = backend, .device_index = 0, .arch_hash = 1, .driver_hash = 2, .compiler_hash = 3 },
        .compute_units = u32_value(24, .queried),
        .warp_size = u32_value(32, .queried),
        .max_workgroup_threads = u32_value(1024, .queried),
        .shared_mem_bytes = u32_value(32 * 1024, .queried),
        .vram_bytes = caps.Tracked(u64).init(0, .queried),
        .unified_memory = flag(true, .queried),
        .supports_fp16 = flag(true, .queried),
        .supports_bf16 = flag(false, .queried),
        .supports_int_dot4 = flag(false, .queried),
        .supports_hw_fp8 = flag(false, .queried),
        .supports_hw_fp4 = flag(false, .queried),
        .supports_subgroups = flag(true, .queried),
        .supports_external_mem_p2p = flag(false, .queried),
        .dram_bw_gbs = roof(200, .measured),
        .l2_bw_gbs = roof(0, .measured),
        .shared_bw_gbs = roof(500, .measured),
        .launch_overhead_us = roof(2, .measured),
        .graph_launch_overhead_us = roof(0, .measured),
        .fp16_tflops = roof(6, .measured),
    };
}

fn expectCpu(spec: msl.KernelSpec, inputs: []const []const u8, expected: []const u8, output_init: ?[]const u8) !void {
    const dev = try @import("hal/cpu.zig").init(testing.allocator, host.clock);
    defer dev.deinit();
    const compiled = try compileKernel(testing.allocator, dev, testCaps(.cpu), spec);
    defer dev.destroyKernel(compiled.id);
    const sizes = try cpuBindingBytes(spec);
    try testing.expectEqual(sizes[0], expected.len);
    var ids: [slot_count]hal.BufferId = undefined;
    for (sizes[0 .. inputs.len + 1], 0..) |size, i| {
        ids[i] = try dev.allocBuffer(@max(size, 4), .host_shared);
        if (i == 0) {
            if (output_init) |bytes| try dev.upload(ids[i], 0, bytes);
        } else {
            try testing.expectEqual(size, inputs[i - 1].len);
            try dev.upload(ids[i], 0, inputs[i - 1]);
        }
    }
    _ = try dev.submitBatch(&.{.{
        .kernel = compiled.id,
        .buffers = ids[0 .. inputs.len + 1],
        .push_constants = std.mem.asBytes(&compiled.spec),
        .launch = compiled.launch,
    }});
    const result = try testing.allocator.alloc(u8, expected.len);
    defer testing.allocator.free(result);
    try dev.download(ids[0], 0, result);
    try testing.expectEqualSlices(u8, expected, result);
}

fn asBytes(comptime T: type, x: []const T) []const u8 {
    return std.mem.sliceAsBytes(x);
}

test "Wave 2 CPU HAL binding ABI: packed weights, repeated epilogue slot, integer outputs and holes" {
    var p: msl.Matmul = .{ .m = 2, .n = 1, .k = 3, .codec_id = .f16 };
    try p.epilogue.append(.{ .add_bias = 6 });
    try p.epilogue.append(.{ .add_residual = 6 });
    try expectCpu(.{ .matmul_tiled = p }, &.{
        asBytes(f32, &.{ -3, 5, 1, 2, -4, 3 }),
        asBytes(f16, &.{ 1, 2, -3 }),
        &.{},
        asBytes(f32, &.{ 1, 2 }),
    }, asBytes(f32, &.{ 6, -12 }), null);
    try expectCpu(.{ .reduce_norm = .{ .kind = .argmax, .width = 3, .rows = 2 } }, &.{
        asBytes(f32, &.{ -7, -2, -2, -1, -8, -3 }),
    }, asBytes(u32, &.{ 1, 0 }), null);
    try expectCpu(.{ .gather = .{ .rows = 2, .width = 2, .count = 3 } }, &.{
        asBytes(f32, &.{ -3, 1, 2, -1 }),
        &.{},
        asBytes(u32, &.{ 1, std.math.maxInt(u32), 0 }),
    }, asBytes(f32, &.{ 2, -1, 0, 0, -3, 1 }), null);
    const attention: msl.KernelSpec = .{ .sdpa_decode = .{ .tokens = 2, .head_dim = 2, .q_heads = 1, .kv_heads = 1, .runtime_visible = true } };
    try expectCpu(attention, &.{
        asBytes(f32, &.{ 0, 0 }),        asBytes(f32, &.{ 1, 2, 3, 4 }),
        asBytes(f32, &.{ -1, 2, 3, 4 }), asBytes(u32, &.{1}),
    }, asBytes(f32, &.{ -1, 2 }), null);
}

test "Wave 2 CPU HAL primitive binding ABI" {
    try expectCpu(.{ .tensor = .{ .copy = 3 } }, &.{asBytes(u32, &.{ 0x7fa00001, 0x80000000, 0xffffffff })}, asBytes(u32, &.{ 0x7fa00001, 0x80000000, 0xffffffff }), null);
    try expectCpu(.{ .tensor = .{ .u32_to_f32 = 3 } }, &.{asBytes(u32, &.{ 0, 3, 0xffffffff })}, asBytes(f32, &.{ 0, 3, 0x1p32 }), null);
    try expectCpu(.{ .tensor = .{ .decode = .{ .codec_id = .f16, .rows = 2, .width = 2 } } }, &.{
        asBytes(f16, &.{ -3, 2, 1, -7 }),
    }, asBytes(f32, &.{ -3, 2, 1, -7 }), null);
    try expectCpu(.{ .tensor = .{ .gather_rows = .{ .codec_id = .f16, .rows = 2, .width = 2, .count = 3 } } }, &.{
        asBytes(f16, &.{ -3, 2, 1, -7 }), &.{}, asBytes(u32, &.{ 1, std.math.maxInt(u32), 0 }),
    }, asBytes(f32, &.{ 1, -7, 0, 0, -3, 2 }), null);
    try expectCpu(.{ .tensor = .{ .gather_last = .{ .rows = 2, .width = 2, .count = 3 } } }, &.{
        asBytes(f32, &.{ -3, 2, 1, -7 }), &.{}, asBytes(u32, &.{ 1, std.math.maxInt(u32), 0 }),
    }, asBytes(f32, &.{ 2, 0, -3, -7, 0, 1 }), null);
    try expectCpu(.{ .tensor = .{ .concat_last = .{ .rows = 2, .left = 1, .right = 2 } } }, &.{
        asBytes(f32, &.{ -3, 8 }), asBytes(f32, &.{ 4, 2, -1, 7 }),
    }, asBytes(f32, &.{ -3, 4, 2, 8, -1, 7 }), null);
    try expectCpu(.{ .tensor = .{ .reduce_sum = .{ .outer = 1, .width = 2, .inner = 2 } } }, &.{
        asBytes(f32, &.{ -3, 8, 1, 7 }),
    }, asBytes(f32, &.{ -2, 15 }), null);
    try expectCpu(.{ .tensor = .{ .reduce_max = .{ .outer = 1, .width = 2, .inner = 2 } } }, &.{
        asBytes(f32, &.{ -3, -8, -1, -7 }),
    }, asBytes(f32, &.{ -1, -7 }), null);
    try expectCpu(.{ .tensor = .{ .cache_append = .{ .capacity = 3, .width = 2 } } }, &.{
        asBytes(f32, &.{ -3, 7 }), &.{}, asBytes(u32, &.{4}),
    }, asBytes(f32, &.{ 1, 2, -3, 7, 5, 6 }), asBytes(f32, &.{ 1, 2, 3, 4, 5, 6 }));
    try expectCpu(.{ .elementwise = .{ .op = .{ .binary = .sub }, .count = 6, .lhs_period = 2, .lhs_repeat = 3, .rhs_period = 2 } }, &.{
        asBytes(f32, &.{ 2, -4 }), asBytes(f32, &.{ -1, 3 }),
    }, asBytes(f32, &.{ 3, -1, 3, -7, -3, -7 }), null);
    try expectCpu(.{ .sdpa_decode = .{ .tokens = 2, .head_dim = 2, .q_heads = 1, .kv_heads = 1, .position_slot = true } }, &.{
        asBytes(f32, &.{ 0, 0 }),        asBytes(f32, &.{ 1, 2, 3, 4 }),
        asBytes(f32, &.{ -1, 2, 3, 4 }), asBytes(u32, &.{std.math.maxInt(u32)}),
    }, asBytes(f32, &.{ 1, 3 }), null);
}

// A deterministic timing seam around the real HAL allocation/callback ABI.
// This also injects both a GPU output that never writes and deadline expiry in
// an optional dispatch. A real Metal run exercises the actual emitted shaders.
const TestMetal = struct {
    backing: hal.Device,
    spec: msl.KernelSpec,
    first: ?hal.KernelId = null,
    compiled: usize = 0,
    destroyed: usize = 0,
    submits: usize = 0,
    time: u64 = 0,
    mode: enum { faster, baseline_wins, bad_outputs, expires } = .faster,

    fn state(ctx: *anyopaque) *TestMetal {
        return @ptrCast(@alignCast(ctx));
    }
    fn now(ctx: ?*anyopaque) u64 {
        return state(ctx.?).time;
    }
    fn device(self: *TestMetal) hal.Device {
        return .{ .ctx = self, .vtable = &.{
            .kind = kind,
            .query_caps = queryCaps,
            .alloc_buffer = allocBuffer,
            .free_buffer = freeBuffer,
            .upload = upload,
            .download = download,
            .compile_kernel = compileTest,
            .destroy_kernel = destroy,
            .submit_batch = submit,
            .deinit = noDeinit,
        } };
    }
    fn kind(_: *anyopaque) caps.BackendKind {
        return .metal;
    }
    fn queryCaps(_: *anyopaque) anyerror!caps.DeviceCaps {
        return testCaps(.metal);
    }
    fn allocBuffer(ctx: *anyopaque, n: u64, usage: hal.MemoryUsage) anyerror!hal.BufferId {
        return state(ctx).backing.allocBuffer(n, usage);
    }
    fn freeBuffer(ctx: *anyopaque, id: hal.BufferId) void {
        state(ctx).backing.freeBuffer(id);
    }
    fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, bytes: []const u8) anyerror!void {
        return state(ctx).backing.upload(id, offset, bytes);
    }
    fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, bytes: []u8) anyerror!void {
        return state(ctx).backing.download(id, offset, bytes);
    }
    fn compileTest(ctx: *anyopaque, source: hal.KernelSource) anyerror!hal.KernelId {
        const self = state(ctx);
        if (source != .msl_source or !std.mem.eql(u8, source.msl_source.entry, msl.entry_point)) return error.BadTestSource;
        const id = try self.backing.compileKernel(.{ .cpu_fn = cpuAdapter });
        if (self.first == null) self.first = id;
        self.compiled += 1;
        return id;
    }
    fn destroy(ctx: *anyopaque, id: hal.KernelId) void {
        const self = state(ctx);
        self.destroyed += 1;
        self.backing.destroyKernel(id);
    }
    fn submit(ctx: *anyopaque, dispatches: []const hal.DispatchDesc) anyerror!hal.SubmitTiming {
        const self = state(ctx);
        var d = dispatches[0];
        const baseline = d.kernel == self.first.?;
        d.push_constants = std.mem.asBytes(&self.spec);
        if (baseline or self.mode != .bad_outputs) _ = try self.backing.submitBatch(&.{d});
        if (!baseline and self.mode == .expires) self.time = std.time.ns_per_s;
        self.submits += 1;
        // Deliberately invert host/GPU rankings, so the test distinguishes them.
        const faster = if (self.mode == .baseline_wins) baseline else !baseline;
        return .{ .gpu_ns = if (faster) 200 else 400, .host_ns = if (faster) 8000 else 4000 };
    }
    fn noDeinit(_: *anyopaque) void {}
};

test "Wave 2 measures distinct Metal schedules, skips invalid/expired work, and reuses an exact warm verdict" {
    const a = testing.allocator;
    const spec: msl.KernelSpec = .{ .matvec_quant = .{ .k = 129, .n = 19, .codec_id = .f32 } };
    const key: schedule.ShapeKey = .{ .template = .matvec_quant, .n = 19, .k = 129 };
    const device_caps = testCaps(.metal);
    for ([_]@FieldType(TestMetal, "mode"){ .faster, .baseline_wins, .bad_outputs, .expires }) |mode| {
        const backing = try @import("hal/cpu.zig").init(a, host.clock);
        defer backing.deinit();
        var fake: TestMetal = .{ .backing = backing, .spec = spec, .mode = mode };
        const dev = fake.device();
        var cache = verdict_cache.VerdictCache.init(a);
        defer cache.deinit();
        var tuner = Tuner.init(a, dev, device_caps, &cache, 1);
        tuner.clock = .{ .ctx = &fake, .now_ns_fn = TestMetal.now };
        tuner.deadline_ns = std.time.ns_per_s;
        const compiled = try tuner.compile(spec, key);
        defer dev.destroyKernel(compiled.id);
        try testing.expect(fake.compiled > 1);
        try testing.expectEqual(fake.compiled - 1, fake.destroyed);
        if (mode == .faster) {
            try testing.expectEqual(@as(usize, 1), tuner.stats.measured);
            try testing.expectEqual(@as(usize, 0), tuner.stats.skipped);
            try testing.expect(!sameSchedule(spec, compiled.spec));
            try testing.expectEqual(@as(f64, 0.2), cache.get(key, device_caps.fingerprint).?.median_us);
            const before = fake.submits;
            var warm = Tuner.init(a, dev, device_caps, &cache, 0);
            const hit = try warm.compile(spec, key);
            defer dev.destroyKernel(hit.id);
            try testing.expectEqual(@as(usize, 1), warm.stats.hits);
            try testing.expect(sameSchedule(compiled.spec, hit.spec));
            try testing.expectEqual(before, fake.submits);
            var other_key = key;
            other_key.variant_hash += 1;
            const miss = try warm.compile(spec, other_key);
            defer dev.destroyKernel(miss.id);
            try testing.expect(sameSchedule(spec, miss.spec));
            try testing.expectEqual(@as(usize, 1), warm.stats.skipped);
        } else {
            try testing.expectEqual(@as(usize, @intFromBool(mode != .expires)), cache.count());
            try testing.expectEqual(@intFromBool(mode != .expires), tuner.stats.measured);
            try testing.expectEqual(@intFromBool(mode == .expires), tuner.stats.skipped);
            if (mode != .expires) try testing.expectEqual(baselineCandidate(key), cache.get(key, device_caps.fingerprint).?.candidate);
            try testing.expectEqual(fake.first.?, compiled.id);
        }
    }
}

test "Wave 2 live Metal compares odd-tail matvec and matmul schedules" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = testing.allocator;
    const dev = @import("hal/metal.zig").init(a, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    const device_caps = try dev.queryCaps();
    var tuner = Tuner.init(a, dev, device_caps, null, 10);
    var p: msl.Matmul = .{ .m = 13, .n = 59, .k = 69, .codec_id = .f16 };
    try p.epilogue.append(.{ .add_bias = 1 });
    try p.epilogue.append(.{ .add_residual = 2 });
    const specs = [_]msl.KernelSpec{ .{ .matvec_quant = .{ .n = 53, .k = 288, .codec_id = .gguf_q4_0 } }, .{ .matmul_tiled = p } };
    const keys = [_]schedule.ShapeKey{
        .{ .template = .matvec_quant, .n = 53, .k = 288, .rhs_codec_id = @backingInt(msl.CodecId.gguf_q4_0), .rhs_block_elems = 32, .rhs_block_bytes = 18 },
        .{ .template = .matmul_tiled, .m = 13, .n = 59, .k = 69, .rhs_codec_id = @backingInt(msl.CodecId.f16), .rhs_block_elems = 1, .rhs_block_bytes = 2 },
    };
    for (specs, keys) |spec, key| {
        const compiled = try tuner.compile(spec, key);
        dev.destroyKernel(compiled.id);
    }
    try testing.expectEqual(@as(usize, 2), tuner.stats.measured);
    try testing.expectEqual(@as(usize, 0), tuner.stats.skipped);
}

test "Wave 2 validation rejects shape mismatch, absolute signed error and nonfinite output" {
    try testing.expect(validOutput(&.{ -0.5, 0.4 }, &.{ -0.505, 0.406 }));
    try testing.expect(!validOutput(&.{-0.5}, &.{0.5}));
    try testing.expect(!validOutput(&.{0}, &.{}));
    try testing.expect(!validOutput(&.{0}, &.{std.math.nan(f32)}));
    try testing.expect(!validOutput(&.{0}, &.{std.math.inf(f32)}));
    try testing.expect(!validOutput(&.{std.math.inf(f32)}, &.{std.math.inf(f32)}));
    const p: msl.KernelSpec = .{ .matmul_tiled = .{ .codec_id = .gguf_q4_k, .m = 3, .n = 7, .k = 256 } };
    const key: schedule.ShapeKey = .{ .template = .matmul_tiled, .m = 3, .n = 7, .k = 256, .rhs_codec_id = @backingInt(msl.CodecId.gguf_q4_k), .rhs_block_elems = 256, .rhs_block_bytes = 144 };
    try testing.expect(matchesShape(p, key));
    var wrong = key;
    wrong.n += 1;
    try testing.expect(!matchesShape(p, wrong));
    wrong = key;
    wrong.rhs_block_bytes += 1;
    try testing.expect(!matchesShape(p, wrong));
    var rng = std.Random.DefaultPrng.init(42);
    for ([_]msl.CodecId{ .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k }) |codec| {
        var bytes: [1024]u8 = undefined;
        const row = bytes[0..try (try msl.geometry(codec)).rowBytes(256)];
        try fillWeights(row, codec, 256, rng.random());
        var decoded: [256]f32 = undefined;
        try cpu.decodeRow(codec, row, &decoded);
        var sign_choices: [2]bool = @splat(false);
        for (decoded) |x| {
            try testing.expect(std.math.isFinite(x) and @abs(x) < 0.07);
            if (x != 0) sign_choices[@intFromBool(x < 0)] = true;
        }
        try testing.expect(sign_choices[0] and sign_choices[1]);
    }
}
