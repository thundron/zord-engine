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
    msl_source: struct { source: []const u8, entry: []const u8 },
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
        alloc_buffer: *const fn (ctx: *anyopaque, bytes: u64, usage: MemoryUsage) anyerror!BufferId,
        free_buffer: *const fn (ctx: *anyopaque, id: BufferId) void,
        upload: *const fn (ctx: *anyopaque, id: BufferId, offset: u64, src: []const u8) anyerror!void,
        download: *const fn (ctx: *anyopaque, id: BufferId, offset: u64, dst: []u8) anyerror!void,
        compile_kernel: *const fn (ctx: *anyopaque, src: KernelSource) anyerror!KernelId,
        destroy_kernel: *const fn (ctx: *anyopaque, id: KernelId) void,
        submit_batch: *const fn (ctx: *anyopaque, dispatches: []const DispatchDesc) anyerror!SubmitTiming,
        deinit: *const fn (ctx: *anyopaque) void,
    };

    pub fn kind(self: Device) caps.BackendKind {
        return self.vtable.kind(self.ctx);
    }
    pub fn queryCaps(self: Device) !caps.DeviceCaps {
        return self.vtable.query_caps(self.ctx);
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
    pub fn deinit(self: Device) void {
        self.vtable.deinit(self.ctx);
    }
};
