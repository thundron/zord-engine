//! Synchronous host-memory HAL. Serialize access to each Device; native kernels
//! must not re-enter it. A callback runs once per dispatch with the exact grid,
//! not once per workgroup or lane. Block dimensions are logical metadata only.
//! Callbacks are trusted native code: binding pointers are borrowed for the call
//! and the kernel is responsible for alignment and extent past each binding.
const std = @import("std");
const builtin = @import("builtin");
const caps = @import("../core/caps.zig");
const pal = @import("../pal/pal.zig");
const host_os = @import("../pal/host_os.zig");
const hal = @import("device.zig");
const probes = @import("probes.zig");

// Suitable for typed and fixed-width SIMD loads at the base. An offset is a
// byte offset; the kernel author is responsible for alignment and extent at it.
const buffer_alignment: std.mem.Alignment = .@"64";
const Buffer = []align(buffer_alignment.toByteUnits()) u8;
const Kernel = @FieldType(hal.KernelSource, "cpu_fn");
// CPU blocks are logical only, with the volume representable as a u32.
const max_block_threads = std.math.maxInt(u32);
const shared_mem_bytes: u32 = 0;

const State = struct {
    allocator: std.mem.Allocator,
    clock: pal.Clock,
    buffers: std.AutoHashMapUnmanaged(hal.BufferId, Buffer) = .empty,
    kernels: std.AutoHashMapUnmanaged(hal.KernelId, Kernel) = .empty,
    next_id: u64 = 1,
    cached_caps: ?caps.DeviceCaps = null,

    fn takeId(self: *State) !u64 {
        const id = self.next_id;
        if (id == 0) return error.IdExhausted;
        self.next_id +%= 1;
        return id;
    }

    fn device(self: *State) hal.Device {
        return .{ .ctx = self, .vtable = &vtable };
    }
};

/// The allocator and any state borrowed by clock must outlive the returned device.
pub fn init(allocator: std.mem.Allocator, clock: pal.Clock) !hal.Device {
    const self = try allocator.create(State);
    self.* = .{ .allocator = allocator, .clock = clock };
    return self.device();
}

fn state(ctx: *anyopaque) *State {
    return @ptrCast(@alignCast(ctx));
}

fn kind(_: *anyopaque) caps.BackendKind {
    return .cpu;
}

fn deinit(ctx: *anyopaque) void {
    const self = state(ctx);
    const allocator = self.allocator;
    var it = self.buffers.valueIterator();
    while (it.next()) |buffer| allocator.free(buffer.*);
    self.buffers.deinit(allocator);
    self.kernels.deinit(allocator);
    allocator.destroy(self);
}

fn allocBuffer(ctx: *anyopaque, bytes: u64, usage: hal.MemoryUsage) !hal.BufferId {
    if (usage == .external_p2p) return error.UnsupportedMemoryUsage;
    if (bytes == 0 or bytes > std.math.maxInt(isize)) return error.InvalidBufferSize;
    const self = state(ctx);
    const buffer = try self.allocator.alignedAlloc(u8, buffer_alignment, @intCast(bytes));
    errdefer self.allocator.free(buffer);
    const id = try self.takeId();
    try self.buffers.putNoClobber(self.allocator, id, buffer);
    return id;
}

fn freeBuffer(ctx: *anyopaque, id: hal.BufferId) void {
    const self = state(ctx);
    if (self.buffers.fetchRemove(id)) |entry| self.allocator.free(entry.value);
}

fn transferRange(self: *State, id: hal.BufferId, offset: u64, len: usize) ![]u8 {
    const buffer = self.buffers.get(id) orelse return error.InvalidBufferId;
    if (offset > buffer.len) return error.BufferOutOfBounds;
    const start: usize = @intCast(offset);
    if (len > buffer.len - start) return error.BufferOutOfBounds;
    return buffer[start..][0..len];
}

fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, src: []const u8) !void {
    @memmove(try transferRange(state(ctx), id, offset, src.len), src);
}

fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, dst: []u8) !void {
    @memmove(dst, try transferRange(state(ctx), id, offset, dst.len));
}

fn compileKernel(ctx: *anyopaque, source: hal.KernelSource) !hal.KernelId {
    const kernel = switch (source) {
        .cpu_fn => |callback| callback,
        else => return error.UnsupportedKernelSource,
    };
    const self = state(ctx);
    const id = try self.takeId();
    try self.kernels.putNoClobber(self.allocator, id, kernel);
    return id;
}

fn destroyKernel(ctx: *anyopaque, id: hal.KernelId) void {
    _ = state(ctx).kernels.remove(id);
}

fn validateLaunch(launch: hal.LaunchConfig) !void {
    var groups: u64 = 1;
    var threads: u32 = 1;
    for (launch.grid, launch.block) |g, b| {
        if (g == 0 or b == 0) return error.InvalidLaunch;
        groups = std.math.mul(u64, groups, g) catch return error.InvalidLaunch;
        threads = std.math.mul(u32, threads, b) catch return error.InvalidLaunch;
    }
    if (launch.shared_mem_bytes > shared_mem_bytes) return error.UnsupportedSharedMemory;
}

const Call = struct {
    kernel: Kernel,
    bindings: []const [*]u8,
    push_constants: []const u8,
    grid: [3]u32,
};

fn submitBatch(ctx: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.SubmitTiming {
    const self = state(ctx);
    const started = self.clock.nowNs();
    var binding_count: usize = 0;
    for (dispatches) |desc| {
        try validateLaunch(desc.launch);
        if (desc.offsets.len != 0 and desc.offsets.len != desc.buffers.len) return error.InvalidOffsets;
        binding_count = try std.math.add(usize, binding_count, desc.buffers.len);
    }

    // Keep ordinary submissions allocation-free. Resolve all calls before the
    // first callback, so even a late invalid handle or OOM cannot run a prefix.
    var local_calls: [32]Call = undefined;
    var local_bindings: [64][*]u8 = undefined;
    const calls = if (dispatches.len <= local_calls.len)
        local_calls[0..dispatches.len]
    else
        try self.allocator.alloc(Call, dispatches.len);
    defer if (dispatches.len > local_calls.len) self.allocator.free(calls);
    const bindings = if (binding_count <= local_bindings.len)
        local_bindings[0..binding_count]
    else
        try self.allocator.alloc([*]u8, binding_count);
    defer if (binding_count > local_bindings.len) self.allocator.free(bindings);

    var cursor: usize = 0;
    for (dispatches, calls) |desc, *call| {
        const kernel = self.kernels.get(desc.kernel) orelse return error.InvalidKernelId;
        const args = bindings[cursor..][0..desc.buffers.len];
        for (desc.buffers, args, 0..) |id, *arg, i| {
            const offset = if (desc.offsets.len == 0) 0 else desc.offsets[i];
            // A binding must address a byte, unlike an empty transfer at EOF.
            arg.* = (try transferRange(self, id, offset, 1)).ptr;
        }
        call.* = .{ .kernel = kernel, .bindings = args, .push_constants = desc.push_constants, .grid = desc.launch.grid };
        cursor += args.len;
    }
    // Synchronous ordered execution already satisfies every barrier_before.
    for (calls) |call| call.kernel(call.bindings, call.push_constants, call.grid);
    return .{ .host_ns = self.clock.nowNs() -| started, .gpu_ns = 0 };
}

const Isa = struct {
    // These are host instruction capabilities used by this backend, not a
    // promise about what instructions a precompiled callback contains.
    fp16: bool = false,
    bf16: bool = false,
    dot4: bool = false,
    model_hash: u64 = 0,
};

fn detectIsa() !Isa {
    switch (builtin.cpu.arch) {
        .x86, .x86_64 => {
            // Zig's public native resolver uses CPUID and checks OS register
            // state support. Specifying OS/ABI makes filesystem I/O unnecessary.
            const native = try std.zig.system.resolveTargetQuery(.failing, .{
                .cpu_model = .native,
                .os_tag = builtin.os.tag,
                .abi = builtin.abi,
            });
            const features = native.cpu.features;
            const x86 = std.Target.x86;
            return .{
                .fp16 = x86.featureSetHas(features, .avx512fp16), // F16C is conversion only.
                .bf16 = x86.featureSetHas(features, .avx512bf16),
                .dot4 = x86.featureSetHasAny(features, .{ .avxvnni, .avx512vnni, .avxvnniint8 }),
                .model_hash = std.hash.Wyhash.hash(0, native.cpu.model.name),
            };
        },
        else => {
            const host = (try host_os.cpuIsaFeatures()).value;
            return .{ .fp16 = host.neon_fp16, .bf16 = host.neon_bf16, .dot4 = host.neon_dotprod };
        },
    }
}

fn queryCaps(ctx: *anyopaque) !caps.DeviceCaps {
    const self = state(ctx);
    if (self.cached_caps) |cached| return cached;

    const ram = try host_os.hostRamBytes();
    const cores = try host_os.cpuCores();
    const simd = try host_os.cpuSimdBits();
    const isa = try detectIsa();
    const caches = host_os.cpuCaches();
    const l2_bytes = if (caches.l2_bytes) |l2| l2.value else null;
    const llc_bytes = if (caches.last_level_bytes) |llc| llc.value else null;
    // Probes exercise ordinary submissions only, never queryCaps on this device.
    // CPU roofs describe the built callback implementation; a baseline build
    // need not exercise every native instruction the host advertises.
    const roofs = try probes.measure(self.device(), .{
        .block_threads = (hal.LaunchConfig{}).block[0],
        .supports_fp16 = isa.fp16,
        .l2_bytes = l2_bytes,
        .last_level_bytes = llc_bytes,
        .shared_mem_bytes = shared_mem_bytes,
        .clock = self.clock,
    });

    var arch = std.hash.Wyhash.init(isa.model_hash);
    arch.update(@tagName(builtin.cpu.arch));
    arch.update(std.mem.asBytes(&simd.value));
    arch.update(std.mem.asBytes(&cores.value));
    if (l2_bytes) |bytes| arch.update(std.mem.asBytes(&bytes));
    if (llc_bytes) |bytes| arch.update(std.mem.asBytes(&bytes));
    arch.update(&.{ @intFromBool(isa.fp16), @intFromBool(isa.bf16), @intFromBool(isa.dot4) });
    var compiler = std.hash.Wyhash.init(0);
    compiler.update(builtin.zig_version_string);
    compiler.update(builtin.cpu.model.name);
    compiler.update(@tagName(builtin.mode));
    compiler.update(std.mem.asBytes(&builtin.cpu.features));

    const result: caps.DeviceCaps = .{
        .fingerprint = .{
            .backend = .cpu,
            .device_index = 0, // A single logical host device.
            .arch_hash = arch.final(),
            .driver_hash = std.hash.Wyhash.hash(0, @tagName(builtin.os.tag)), // No GPU driver.
            .compiler_hash = compiler.final(),
        },
        .compute_units = cores,
        .warp_size = .init(1, .queried), // SIMD is inside a callback; no HAL subgroups.
        .max_workgroup_threads = .init(max_block_threads, .queried),
        .shared_mem_bytes = .init(shared_mem_bytes, .queried),
        .vram_bytes = ram, // Physical host RAM, not an allocation guarantee.
        .unified_memory = .init(true, .queried),
        .supports_fp16 = .init(isa.fp16, .queried),
        .supports_bf16 = .init(isa.bf16, .queried),
        .supports_int_dot4 = .init(isa.dot4, .queried),
        .supports_hw_fp8 = .init(false, .queried), // No native FP8 path exposed by this backend.
        .supports_hw_fp4 = .init(false, .queried),
        .supports_subgroups = .init(false, .queried),
        .supports_external_mem_p2p = .init(false, .queried),
        .dram_bw_gbs = roofs.dram_bw_gbs,
        .l2_bw_gbs = roofs.l2_bw_gbs,
        .shared_bw_gbs = roofs.shared_bw_gbs,
        .launch_overhead_us = roofs.launch_overhead_us,
        .graph_launch_overhead_us = roofs.graph_launch_overhead_us,
        .fp16_tflops = roofs.fp16_tflops,
    };
    self.cached_caps = result;
    return result;
}

const vtable: hal.Device.VTable = .{
    .kind = kind,
    .query_caps = queryCaps,
    .alloc_buffer = allocBuffer,
    .free_buffer = freeBuffer,
    .upload = upload,
    .download = download,
    .compile_kernel = compileKernel,
    .destroy_kernel = destroyKernel,
    .submit_batch = submitBatch,
    .deinit = deinit,
};

fn testNow(ctx: ?*anyopaque) u64 {
    const tick: *u64 = @ptrCast(@alignCast(ctx.?));
    tick.* += 7;
    return tick.*;
}

test "CPU transfers, aligned bindings, and ordered exact-grid callbacks" {
    const t = std.testing;
    var tick: u64 = 0;
    const dev = try init(t.allocator, .{ .ctx = &tick, .now_ns_fn = testNow });
    defer dev.deinit();
    try t.expectEqual(.cpu, dev.kind());

    const id = try dev.allocBuffer(72, .host_shared);
    const kernel = try dev.compileKernel(.{ .cpu_fn = struct {
        fn run(buffers: []const [*]u8, push: []const u8, grid: [3]u32) void {
            const base: *align(64) u32 = @ptrCast(@alignCast(buffers[0]));
            const target: *u32 = @ptrCast(@alignCast(buffers[1]));
            target.* = base.* + target.* + grid[0] + grid[1] * 10 + grid[2] * 100 + push[0];
        }
    }.run });
    const initial: u32 = 1;
    try dev.upload(id, 0, std.mem.asBytes(&initial));
    try dev.upload(id, 68, std.mem.asBytes(&initial));
    try dev.upload(id, 72, &.{});
    try dev.download(id, 72, &.{});

    const desc: hal.DispatchDesc = .{
        .kernel = kernel,
        .buffers = &.{ id, id },
        .offsets = &.{ 0, 68 },
        .launch = .{ .grid = .{ 2, 3, 4 }, .block = .{ 8, 2, 1 } },
        .push_constants = &.{5},
        .barrier_before = false,
    };
    const timing = try dev.submitBatch(&.{ desc, desc });
    try t.expectEqual(7, timing.host_ns);
    try t.expectEqual(0, timing.gpu_ns);
    var out: u32 = undefined;
    try dev.download(id, 68, std.mem.asBytes(&out));
    try t.expectEqual(877, out);
}

test "CPU rejects invalid operations before running any prefix of a batch" {
    const t = std.testing;
    var tick: u64 = 0;
    var heap = t.FailingAllocator.init(t.allocator, .{});
    const dev = try init(heap.allocator(), .{ .ctx = &tick, .now_ns_fn = testNow });
    defer dev.deinit();

    try t.expectError(error.UnsupportedMemoryUsage, dev.allocBuffer(16, .external_p2p));
    try t.expectError(error.InvalidBufferSize, dev.allocBuffer(0, .host_shared));
    try t.expectError(error.InvalidBufferSize, dev.allocBuffer(std.math.maxInt(u64), .host_shared));
    try t.expectError(error.UnsupportedKernelSource, dev.compileKernel(.{ .ptx_source = .{ .source = "", .entry = "" } }));
    const id = try dev.allocBuffer(1, .staging_readback);
    try dev.upload(id, 0, &.{0});
    try t.expectError(error.BufferOutOfBounds, dev.upload(id, std.math.maxInt(u64), &.{1}));
    try t.expectError(error.BufferOutOfBounds, dev.upload(id, 0, &.{ 1, 2 }));
    var byte: [1]u8 = undefined;
    try t.expectError(error.BufferOutOfBounds, dev.download(id, 1, &byte));

    const callback = struct {
        fn run(buffers: []const [*]u8, _: []const u8, _: [3]u32) void {
            buffers[0][0] = 1;
        }
    }.run;
    const kernel = try dev.compileKernel(.{ .cpu_fn = callback });
    const stale_kernel = try dev.compileKernel(.{ .cpu_fn = callback });
    dev.destroyKernel(stale_kernel);
    const stale_buffer = try dev.allocBuffer(1, .host_shared);
    dev.freeBuffer(stale_buffer);
    try t.expectError(error.InvalidBufferId, dev.download(stale_buffer, 0, &byte));
    const good: hal.DispatchDesc = .{ .kernel = kernel, .buffers = &.{id}, .launch = .{} };
    const cases = [_]struct { desc: hal.DispatchDesc, err: anyerror }{
        .{ .desc = .{ .kernel = stale_kernel, .buffers = &.{id}, .launch = .{} }, .err = error.InvalidKernelId },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{stale_buffer}, .launch = .{} }, .err = error.InvalidBufferId },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .offsets = &.{ 0, 0 }, .launch = .{} }, .err = error.InvalidOffsets },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .offsets = &.{1}, .launch = .{} }, .err = error.BufferOutOfBounds },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .launch = .{ .grid = .{ 1, 0, 1 } } }, .err = error.InvalidLaunch },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .launch = .{ .grid = @splat(std.math.maxInt(u32)) } }, .err = error.InvalidLaunch },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .launch = .{ .block = .{ 1, 1, 0 } } }, .err = error.InvalidLaunch },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .launch = .{ .block = .{ 65536, 65536, 1 } } }, .err = error.InvalidLaunch },
        .{ .desc = .{ .kernel = kernel, .buffers = &.{id}, .launch = .{ .shared_mem_bytes = 1 } }, .err = error.UnsupportedSharedMemory },
    };
    for (cases) |case| {
        try t.expectError(case.err, dev.submitBatch(&.{ good, case.desc }));
        try dev.download(id, 0, &byte);
        try t.expectEqual(0, byte[0]);
    }

    _ = try dev.submitBatch(&.{});
    // Exercises both allocation fallbacks and the empty offsets convention.
    const batch: [65]hal.DispatchDesc = @splat(good);
    for (0..2) |successful_allocs| {
        heap.fail_index = heap.alloc_index + successful_allocs;
        try t.expectError(error.OutOfMemory, dev.submitBatch(&batch));
        try dev.download(id, 0, &byte);
        try t.expectEqual(0, byte[0]);
    }
    heap.fail_index = std.math.maxInt(usize);
    _ = try dev.submitBatch(&batch);
    try dev.download(id, 0, &byte);
    try t.expectEqual(1, byte[0]);
}

test "CPU caches only a complete successful probe" {
    const t = std.testing;
    switch (builtin.os.tag) {
        .macos, .linux, .windows => {},
        else => return error.SkipZigTest,
    }
    var tick: u64 = 0;
    var heap = t.FailingAllocator.init(t.allocator, .{});
    const dev = try init(heap.allocator(), .{ .ctx = &tick, .now_ns_fn = testNow });
    defer dev.deinit();

    heap.fail_index = heap.alloc_index;
    try t.expectError(error.OutOfMemory, dev.queryCaps());
    heap.fail_index = std.math.maxInt(usize);
    const first = try dev.queryCaps();
    try t.expect(tick > 0);
    try t.expectEqual(.measured, first.dram_bw_gbs.provenance);
    try t.expectEqual(.queried, first.shared_bw_gbs.provenance);
    try t.expectEqual(0, first.shared_bw_gbs.value);
    const after_probe = tick;
    heap.fail_index = heap.alloc_index;
    try t.expectEqualDeep(first, try dev.queryCaps());
    try t.expectEqual(after_probe, tick);
}
