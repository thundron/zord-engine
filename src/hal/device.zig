//! Hardware Abstraction Layer (HAL) device interface.
//! Implemented by v2 (Metal, Vulkan, CUDA, HIP, CPU), v3 (Linux HCQ + DMA-BUF),
//! and v4 (ZordOS UEFI Ring-0 PCIe MMIO) without changing src/core/.
const std = @import("std");
const caps = @import("../core/caps.zig");

pub const BufferId = u64;
pub const KernelId = u64;
pub const GraphId = u64;

pub const MemoryUsage = enum(u8) {
    device_local,
    host_shared,
    staging_upload,
    staging_readback,
    external_p2p,
};

pub const KernelSource = union(enum) {
    msl_source: struct { source: []const u8, entry: []const u8, precise_math: bool = false },
    spirv_words: struct { words: []const u32, entry: []const u8 },
    ptx_source: struct { source: []const u8, entry: []const u8 },
    amdgcn_elf: struct { bytes: []const u8, entry: []const u8 },
    cpu_fn: *const fn (buffers: []const [*]u8, push_constants: []const u8, grid: [3]u32) void,
};

pub const LaunchConfig = struct {
    grid: [3]u32 = .{ 1, 1, 1 },
    block: [3]u32 = .{ 64, 1, 1 },
    shared_mem_bytes: u32 = 0,
};

pub const DispatchDesc = struct {
    kernel: KernelId,
    buffers: []const BufferId,
    offsets: []const u64 = &.{},
    push_constants: []const u8 = &.{},
    launch: LaunchConfig,
    /// Barrier required before this dispatch (false allows concurrent execution on Metal/Vulkan).
    barrier_before: bool = true,
};

pub const SubmitTiming = struct {
    gpu_ns: u64 = 0,
    host_ns: u64 = 0,
};

pub const Device = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        kind: *const fn (ctx: *anyopaque) caps.BackendKind,
        query_caps: *const fn (ctx: *anyopaque) anyerror!caps.DeviceCaps,
        /// Maximum byte range bindable as one storage buffer (zero = unknown).
        storage_limit: ?*const fn (ctx: *anyopaque) u64 = null,
        cooperative_caps: ?*const fn (ctx: *anyopaque) anyerror!caps.CooperativeCaps = null,
        alloc_buffer: *const fn (ctx: *anyopaque, bytes: u64, usage: MemoryUsage) anyerror!BufferId,
        free_buffer: *const fn (ctx: *anyopaque, id: BufferId) void,
        upload: *const fn (ctx: *anyopaque, id: BufferId, offset: u64, src: []const u8) anyerror!void,
        download: *const fn (ctx: *anyopaque, id: BufferId, offset: u64, dst: []u8) anyerror!void,
        compile_kernel: *const fn (ctx: *anyopaque, src: KernelSource) anyerror!KernelId,
        destroy_kernel: *const fn (ctx: *anyopaque, id: KernelId) void,
        submit_batch: *const fn (ctx: *anyopaque, dispatches: []const DispatchDesc) anyerror!SubmitTiming,
        // These three hooks are implemented together. Preparation snapshots
        // dispatch metadata; referenced buffers and kernels must outlive the graph.
        prepare_batch: ?*const fn (ctx: *anyopaque, dispatches: []const DispatchDesc) anyerror!GraphId = null,
        submit_prepared: ?*const fn (ctx: *anyopaque, id: GraphId) anyerror!SubmitTiming = null,
        destroy_prepared: ?*const fn (ctx: *anyopaque, id: GraphId) void = null,
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn kind(self: Device) caps.BackendKind {
        return self.vtable.kind(self.ctx);
    }
    pub fn queryCaps(self: Device) !caps.DeviceCaps {
        return self.vtable.query_caps(self.ctx);
    }
    pub fn cooperativeCaps(self: Device) !caps.CooperativeCaps {
        return if (self.vtable.cooperative_caps) |query| try query(self.ctx) else .{};
    }
    pub fn storageLimit(self: Device) u64 {
        return if (self.vtable.storage_limit) |limit| limit(self.ctx) else 0;
    }
    pub fn allocBuffer(self: Device, bytes: u64, usage: MemoryUsage) !BufferId {
        return self.vtable.alloc_buffer(self.ctx, bytes, usage);
    }
    pub fn freeBuffer(self: Device, id: BufferId) void {
        self.vtable.free_buffer(self.ctx, id);
    }
    pub fn upload(self: Device, id: BufferId, offset: u64, src: []const u8) !void {
        return self.vtable.upload(self.ctx, id, offset, src);
    }
    pub fn download(self: Device, id: BufferId, offset: u64, dst: []u8) !void {
        return self.vtable.download(self.ctx, id, offset, dst);
    }
    pub fn compileKernel(self: Device, src: KernelSource) !KernelId {
        return self.vtable.compile_kernel(self.ctx, src);
    }
    pub fn destroyKernel(self: Device, id: KernelId) void {
        self.vtable.destroy_kernel(self.ctx, id);
    }
    pub fn submitBatch(self: Device, dispatches: []const DispatchDesc) !SubmitTiming {
        return self.vtable.submit_batch(self.ctx, dispatches);
    }
    /// Returns null on devices that only implement immediate submission.
    pub fn prepareBatch(self: Device, dispatches: []const DispatchDesc) !?GraphId {
        const prepare = self.vtable.prepare_batch orelse return null;
        if (self.vtable.submit_prepared == null or self.vtable.destroy_prepared == null) return error.IncompletePreparedBatchSupport;
        return try prepare(self.ctx, dispatches);
    }
    /// A replay is synchronous: output is ready to read when this returns.
    pub fn submitPrepared(self: Device, id: GraphId) !SubmitTiming {
        const submit = self.vtable.submit_prepared orelse return error.UnsupportedPreparedBatch;
        return submit(self.ctx, id);
    }
    pub fn destroyPrepared(self: Device, id: GraphId) void {
        if (self.vtable.destroy_prepared) |destroy| destroy(self.ctx, id);
    }
    pub fn deinit(self: Device) void {
        self.vtable.deinit(self.ctx);
    }
};
