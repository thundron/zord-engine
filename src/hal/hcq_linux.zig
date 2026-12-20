//! Linux HCQ transport foundation. KFD accepts caller-owned, GPU-mapped AQL
//! storage; NVIDIA GPFIFO accepts caller-provisioned RM channel mappings.
//! DMA-BUF supports sharing GEM objects and CPU cache maintenance.
//! This is not a GPU VM allocator or an AMD ELF/NVIDIA module loader.
const std = @import("std");
const hal = @import("device.zig");
const caps = @import("../core/caps.zig");
const linux = std.os.linux;
const enabled = @import("builtin").os.tag == .linux;
const Allocator = std.mem.Allocator;

fn ioc(comptime dir: u32, comptime group: u8, comptime nr: u8, comptime T: type) u32 {
    return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, group) << 8) | nr;
}

fn ioctl(fd: i32, request: u32, arg: anytype) !void {
    if (!enabled) return error.DriverUnavailable;
    while (true) switch (linux.errno(linux.ioctl(fd, request, @intFromPtr(arg)))) {
        .SUCCESS => return,
        .INTR, .AGAIN => if (request == dma_sync) continue else return error.IoctlInterrupted,
        .NODEV, .NOTTY, .NOSYS => return error.DriverUnavailable,
        .ACCES, .PERM => return error.AccessDenied,
        else => return error.IoctlFailed,
    };
}

fn openNode(path: [:0]const u8) !i32 {
    if (!enabled) return error.DriverUnavailable;
    const rc = linux.openat(linux.AT.FDCWD, path, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return error.DriverUnavailable;
    return @intCast(rc);
}

const Prime = extern struct { handle: u32, flags: u32, fd: i32 = -1 };
const GemClose = extern struct { handle: u32, pad: u32 = 0 };
const prime_export = ioc(3, 'd', 0x2d, Prime);
const prime_import = ioc(3, 'd', 0x2e, Prime);
const dma_sync = ioc(1, 'b', 0, u64);

/// The DRM render node is separate from the vendor's compute device node.
/// The result is a new close-on-exec fd owned by the caller.
pub fn exportPrime(render_fd: i32, gem_handle: u32) !i32 {
    if (!enabled) return error.DriverUnavailable;
    const flags: linux.O = .{ .ACCMODE = .RDWR, .CLOEXEC = true };
    var args: Prime = .{ .handle = gem_handle, .flags = @bitCast(flags) };
    try ioctl(render_fd, prime_export, &args);
    return args.fd;
}

/// GEM handles are scoped to the destination DRM file description. Caller
/// retains the DMA-BUF fd and owns the resulting GEM handle on success.
pub fn importPrime(render_fd: i32, dma_fd: i32) !u32 {
    var args: Prime = .{ .handle = 0, .flags = 0, .fd = dma_fd };
    try ioctl(render_fd, prime_import, &args);
    return args.handle;
}

const CreateQueue = extern struct {
    ring_base_address: u64,
    write_pointer_address: u64,
    read_pointer_address: u64,
    doorbell_offset: u64 = 0,
    ring_size: u32,
    gpu_id: u32,
    queue_type: u32 = 2, // COMPUTE_AQL
    queue_percentage: u32 = 100,
    queue_priority: u32 = 7,
    queue_id: u32 = 0,
    eop_buffer_address: u64,
    eop_buffer_size: u64,
    ctx_save_restore_address: u64,
    ctx_save_restore_size: u32,
    ctl_stack_size: u32,
    sdma_engine_id: u32 = 0,
    pad: u32 = 0,
};
const DestroyQueue = extern struct { queue_id: u32, pad: u32 = 0 };
const create_queue = ioc(3, 'K', 2, CreateQueue);
const destroy_queue = ioc(3, 'K', 3, DestroyQueue);

pub fn closeGem(render_fd: i32, gem_handle: u32) !void {
    try ioctl(render_fd, ioc(1, 'd', 0x09, GemClose), &GemClose{ .handle = gem_handle });
}

pub const AqlPacket = [64]u8;
pub const AqlMemory = struct {
    ring: []align(64) AqlPacket,
    read: *u64,
    write: *u64,
    eop_address: u64,
    eop_bytes: u64,
    context_address: u64,
    context_bytes: u32,
    stack_bytes: u32,
};

pub const AqlQueue = struct {
    kfd_fd: i32,
    queue_id: u32,
    storage: AqlMemory,
    mapping: []u8,
    doorbell: *volatile u64,

    /// Coherent, aligned, GPU-visible storage and doorbell page geometry must
    /// come from the caller's AMD VM setup (modern 64-bit AQL doorbells only).
    /// Keep fd and memory alive until destroy succeeds. Do not copy the queue.
    pub fn init(kfd_fd: i32, gpu_id: u32, storage: AqlMemory, doorbell_page: usize) !AqlQueue {
        if (!enabled) return error.DriverUnavailable;
        if (storage.ring.len < 2 or !std.math.isPowerOfTwo(storage.ring.len) or storage.read == storage.write or
            doorbell_page < std.heap.pageSize() or !std.math.isPowerOfTwo(doorbell_page)) return error.InvalidQueue;
        const bytes = std.math.cast(u32, storage.ring.len *| @sizeOf(AqlPacket)) orelse return error.InvalidQueue;
        // HSA packet type 1 is INVALID. Clear stale dispatch headers before
        // asking KFD to schedule the queue.
        for (storage.ring) |*p| std.mem.writeInt(u16, p[0..2], 1, .little);
        storage.read.* = 0;
        storage.write.* = 0;
        var args: CreateQueue = .{
            .ring_base_address = @intFromPtr(storage.ring.ptr),
            .write_pointer_address = @intFromPtr(storage.write),
            .read_pointer_address = @intFromPtr(storage.read),
            .ring_size = bytes,
            .gpu_id = gpu_id,
            .eop_buffer_address = storage.eop_address,
            .eop_buffer_size = storage.eop_bytes,
            .ctx_save_restore_address = storage.context_address,
            .ctx_save_restore_size = storage.context_bytes,
            .ctl_stack_size = storage.stack_bytes,
        };
        try ioctl(kfd_fd, create_queue, &args);
        errdefer ioctl(kfd_fd, destroy_queue, &DestroyQueue{ .queue_id = args.queue_id }) catch {};
        const offset = args.doorbell_offset % doorbell_page;
        if (offset % 8 != 0) return error.InvalidDoorbell;
        const base = std.math.cast(i64, args.doorbell_offset - offset) orelse return error.InvalidDoorbell;
        const rc = linux.mmap(null, doorbell_page, .{ .WRITE = true }, .{ .TYPE = .SHARED }, kfd_fd, base);
        if (linux.errno(rc) != .SUCCESS) return error.MapFailed;
        const ptr: [*]u8 = @ptrFromInt(rc);
        return .{ .kfd_fd = kfd_fd, .queue_id = args.queue_id, .storage = storage, .mapping = ptr[0..doorbell_page], .doorbell = @ptrFromInt(rc + offset) };
    }

    /// Single producer. Caller supplies a valid kernel dispatch and owns its
    /// completion signal. The index published to the doorbell is the packet
    /// ID (the last deposited index), not the next free slot.
    pub fn submit(self: *AqlQueue, packet: *const AqlPacket) !void {
        if (!enabled) return error.DriverUnavailable;
        const header = std.mem.readInt(u16, packet[0..2], .little);
        if (header & 0xff != 2) return error.InvalidPacket;
        const w = @atomicLoad(u64, self.storage.write, .monotonic);
        const r = @atomicLoad(u64, self.storage.read, .acquire);
        if (w -% r >= self.storage.ring.len) return error.QueueFull;
        const slot = &self.storage.ring[w & (self.storage.ring.len - 1)];
        @memcpy(slot[2..], packet[2..]);
        const published: *u16 = @ptrCast(@alignCast(slot));
        @atomicStore(u16, published, header, .release);
        @atomicStore(u64, self.storage.write, w +% 1, .release);
        deviceWriteFence();
        self.doorbell.* = w;
    }

    /// Caller must synchronize GPU work before releasing queue storage.
    pub fn deinit(self: *AqlQueue) !void {
        if (!enabled) return error.DriverUnavailable;
        try ioctl(self.kfd_fd, destroy_queue, &DestroyQueue{ .queue_id = self.queue_id });
        _ = linux.munmap(self.mapping.ptr, self.mapping.len);
        self.* = undefined;
    }
};

fn deviceWriteFence() void {
    switch (@import("builtin").cpu.arch) {
        .x86_64 => asm volatile ("sfence" ::: .{ .memory = true }),
        .aarch64 => asm volatile ("dmb oshst" ::: .{ .memory = true }),
        else => @compileError("HCQ publication is implemented for x86_64 and aarch64"),
    }
}

/// NVIDIA A06F-compatible user GPFIFO entry, not an RM ioctl. Reject any
/// kernel privilege or subroutine flags by construction. The caller must
/// provide a pushbuffer already mapped readably in this channel's GPU VA.
pub fn gpfifoEntry(gpu_va: u64, words: u32) !u64 {
    if (gpu_va == 0 or gpu_va % 4 != 0 or words == 0 or words >= 1 << 21 or
        gpu_va >= 1 << 40 or @as(u64, words) * 4 > (1 << 40) - gpu_va) return error.InvalidPushbuffer;
    return gpu_va | (@as(u64, words) << 42);
}

/// Borrowed channel resources from a compatible NVIDIA RM bootstrap. The
/// vendor channel owner must keep the ring, USERD pointers and mapped user
/// doorbell alive and coherent, and synchronize GPU completion before reuse.
pub const NvidiaChannel = struct {
    fifo: []volatile u64,
    get: *volatile u32,
    put: *volatile u32,
    doorbell: *volatile u32,
    token: u32,

    pub fn submit(self: NvidiaChannel, gpu_va: u64, words: u32) !void {
        if (!enabled) return error.DriverUnavailable;
        const entry = try gpfifoEntry(gpu_va, words);
        const slots = std.math.cast(u32, self.fifo.len) orelse return error.InvalidQueue;
        if (slots < 2 or !std.math.isPowerOfTwo(slots)) return error.InvalidQueue;
        const get = self.get.*;
        const put = self.put.*;
        if (get >= slots or put >= slots) return error.InvalidQueue;
        const next = (put + 1) & (slots - 1);
        if (next == get) return error.QueueFull;
        self.fifo[put] = entry;
        deviceWriteFence();
        self.put.* = next;
        deviceWriteFence();
        self.doorbell.* = self.token;
    }
};

const Buffer = struct { fd: i32, map: []u8 };
pub const Hcq = struct {
    a: Allocator,
    control_fd: i32,
    vendor: Vendor,
    buffers: std.AutoHashMapUnmanaged(hal.BufferId, Buffer) = .empty,
    next_id: u64 = 1,

    pub const Vendor = enum { amd, nvidia };

    /// NVIDIA RM/UVM compute queues require a vendor-specific bootstrap not
    /// implemented here. Opening nvidiactl does not imply compute capability.
    pub fn open(a: Allocator, vendor: Vendor) !*Hcq {
        if (!enabled) return error.DriverUnavailable;
        const fd = try openNode(switch (vendor) {
            .amd => "/dev/kfd",
            .nvidia => "/dev/nvidiactl",
        });
        errdefer _ = linux.close(fd);
        const self = try a.create(Hcq);
        self.* = .{ .a = a, .control_fd = fd, .vendor = vendor };
        return self;
    }

    /// Open an RM per-GPU node for an externally provisioned NVIDIA channel.
    /// The caller owns the returned descriptor; driver ordinal is not a PCI ID.
    pub fn openNvidiaGpu(self: *const Hcq, ordinal: u32) !i32 {
        if (self.vendor != .nvidia) return error.UnsupportedQueue;
        var path: [32]u8 = undefined;
        return openNode(try std.mem.printSentinel(&path, "/dev/nvidia{d}", .{ordinal}, 0));
    }

    pub fn device(self: *Hcq) hal.Device {
        return .{ .ctx = self, .vtable = &vtable };
    }

    pub fn createAql(self: *Hcq, gpu_id: u32, storage: AqlMemory, doorbell_page: usize) !AqlQueue {
        if (self.vendor != .amd) return error.UnsupportedQueue;
        return AqlQueue.init(self.control_fd, gpu_id, storage, doorbell_page);
    }

    /// Takes ownership of a DMA-BUF fd only upon success. The caller must
    /// wait on GPU fences before passing the imported object to upload/download;
    /// DMA_BUF_IOCTL_SYNC is cache maintenance, not a mutual exclusion lock.
    pub fn adoptDmaBuf(self: *Hcq, fd: i32, bytes: usize) !hal.BufferId {
        if (!enabled) return error.DriverUnavailable;
        if (bytes == 0) return error.InvalidBufferSize;
        const end = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(end) != .SUCCESS or bytes > end) return error.InvalidBufferSize;
        _ = linux.lseek(fd, 0, linux.SEEK.SET);
        const rc = linux.mmap(null, bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
        if (linux.errno(rc) != .SUCCESS) return error.MapFailed;
        const ptr: [*]u8 = @ptrFromInt(rc);
        errdefer _ = linux.munmap(ptr, bytes);
        const id = self.next_id;
        self.next_id = try std.math.add(u64, id, 1);
        try self.buffers.put(self.a, id, .{ .fd = fd, .map = ptr[0..bytes] });
        return id;
    }

    fn context(ctx: *anyopaque) *Hcq {
        return @ptrCast(@alignCast(ctx));
    }
    fn kind(_: *anyopaque) caps.BackendKind {
        return .hcq_linux;
    }
    fn query(_: *anyopaque) !caps.DeviceCaps {
        return error.CapabilitiesUnavailable;
    }
    fn alloc(_: *anyopaque, _: u64, _: hal.MemoryUsage) !hal.BufferId {
        return error.UseDmaBufImport;
    }
    fn compile(_: *anyopaque, _: hal.KernelSource) !hal.KernelId {
        return error.KernelLoaderUnavailable;
    }
    fn destroy(_: *anyopaque, _: hal.KernelId) void {}
    fn submitBatch(_: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.SubmitTiming {
        if (dispatches.len == 0) return .{};
        return error.KernelLoaderUnavailable;
    }
    fn release(b: Buffer) void {
        if (!enabled) return;
        _ = linux.munmap(b.map.ptr, b.map.len);
        _ = linux.close(b.fd);
    }
    fn free(ctx: *anyopaque, id: hal.BufferId) void {
        if (context(ctx).buffers.fetchRemove(id)) |entry| release(entry.value);
    }
    fn transfer(ctx: *anyopaque, id: hal.BufferId, offset: u64, data: anytype, comptime writing: bool) !void {
        const b = context(ctx).buffers.get(id) orelse return error.InvalidBuffer;
        if (offset > b.map.len or data.len > b.map.len - offset) return error.InvalidBufferRange;
        const view = b.map[@as(usize, @intCast(offset))..][0..data.len];
        const flags: u64 = if (writing) 2 else 1;
        try ioctl(b.fd, dma_sync, &flags);
        if (writing) @memcpy(view, data) else @memcpy(data, view);
        const end = flags | 4;
        try ioctl(b.fd, dma_sync, &end);
    }
    fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, data: []const u8) !void {
        try transfer(ctx, id, offset, data, true);
    }
    fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, data: []u8) !void {
        try transfer(ctx, id, offset, data, false);
    }
    fn deinit(ctx: *anyopaque) void {
        if (!enabled) return;
        const self = context(ctx);
        var buffers = self.buffers.valueIterator();
        while (buffers.next()) |b| release(b.*);
        self.buffers.deinit(self.a);
        _ = linux.close(self.control_fd);
        self.a.destroy(self);
    }
    const vtable: hal.Device.VTable = .{
        .kind = kind,
        .query_caps = query,
        .alloc_buffer = alloc,
        .free_buffer = free,
        .upload = upload,
        .download = download,
        .compile_kernel = compile,
        .destroy_kernel = destroy,
        .submit_batch = submitBatch,
        .deinit = deinit,
    };
};

test "Linux HCQ ioctl contracts and host guard" {
    try std.testing.expectEqual(@as(u32, 0xc0604b02), create_queue);
    try std.testing.expectEqual(@as(u32, 0xc0084b03), destroy_queue);
    try std.testing.expectEqual(@as(u32, 0xc00c642d), prime_export);
    try std.testing.expectEqual(@as(u32, 0x40086200), dma_sync);
    try std.testing.expectEqual(@as(u64, 0x0000101200000004), try gpfifoEntry(0x1200000004, 4));
    try std.testing.expectError(error.InvalidPushbuffer, gpfifoEntry((1 << 40) - 4, 2));
    if (!enabled) return std.testing.expectError(error.DriverUnavailable, Hcq.open(std.testing.allocator, .amd));
    var fifo: [2]u64 = @splat(0);
    var get: u32 = 0;
    var put: u32 = 0;
    var doorbell: u32 = 0;
    const channel: NvidiaChannel = .{ .fifo = &fifo, .get = &get, .put = &put, .doorbell = &doorbell, .token = 17 };
    try channel.submit(4, 1);
    try std.testing.expectEqual(@as(u64, (1 << 42) | 4), fifo[0]);
    try std.testing.expectEqual(@as(u32, 1), put);
    try std.testing.expectEqual(@as(u32, 17), doorbell);
    try std.testing.expectError(error.QueueFull, channel.submit(4, 1));
    const a = std.testing.allocator;
    for ([_]Hcq.Vendor{ .amd, .nvidia }) |vendor| {
        const state = Hcq.open(a, vendor) catch |err| switch (err) {
            error.DriverUnavailable => continue,
            else => return err,
        };
        defer state.device().deinit();
        try std.testing.expectEqual(.hcq_linux, state.device().kind());
        try std.testing.expectError(error.UseDmaBufImport, state.device().allocBuffer(64, .external_p2p));
    }
    // Force cross-target analysis without opening or programming any queue.
    std.testing.refAllDecls(NvidiaChannel);
    std.testing.refAllDecls(Hcq);
    std.testing.refAllDecls(AqlQueue);
    std.testing.refAllDecls(@This());
}
