//! Platform Abstraction Layer (PAL) boundary for v2 (host OS), v3 (Linux io_uring/HugePages),
//! and v4 (ZordOS freestanding UEFI Ring-0).
const std = @import("std");

pub const FileHandle = *anyopaque;

pub const MappedRegion = struct {
    ptr: [*]const u8,
    len: usize,
    ctx: ?*anyopaque = null,
    unmap_fn: *const fn (ctx: ?*anyopaque, ptr: [*]const u8, len: usize) void,

    pub fn slice(self: MappedRegion) []const u8 {
        return self.ptr[0..self.len];
    }

    pub fn deinit(self: MappedRegion) void {
        self.unmap_fn(self.ctx, self.ptr, self.len);
    }
};

pub const FileIo = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        open_read: *const fn (ctx: *anyopaque, path: []const u8) anyerror!FileHandle,
        close: *const fn (ctx: *anyopaque, handle: FileHandle) void,
        file_size: *const fn (ctx: *anyopaque, handle: FileHandle) anyerror!u64,
        pread_all: *const fn (ctx: *anyopaque, handle: FileHandle, offset: u64, dst: []u8) anyerror!void,
        map_read_only: *const fn (ctx: *anyopaque, handle: FileHandle, len: usize) anyerror!MappedRegion,
    };

    pub fn openRead(self: FileIo, path: []const u8) !FileHandle {
        return self.vtable.open_read(self.ctx, path);
    }
    pub fn close(self: FileIo, handle: FileHandle) void {
        self.vtable.close(self.ctx, handle);
    }
    pub fn fileSize(self: FileIo, handle: FileHandle) !u64 {
        return self.vtable.file_size(self.ctx, handle);
    }
    pub fn preadAll(self: FileIo, handle: FileHandle, offset: u64, dst: []u8) !void {
        return self.vtable.pread_all(self.ctx, handle, offset, dst);
    }
    pub fn mapReadOnly(self: FileIo, handle: FileHandle, len: usize) !MappedRegion {
        return self.vtable.map_read_only(self.ctx, handle, len);
    }
};

pub const Clock = struct {
    ctx: ?*anyopaque = null,
    now_ns_fn: *const fn (ctx: ?*anyopaque) u64,

    pub fn nowNs(self: Clock) u64 {
        return self.now_ns_fn(self.ctx);
    }
};

pub const Platform = struct {
    io: FileIo,
    clock: Clock,
};
