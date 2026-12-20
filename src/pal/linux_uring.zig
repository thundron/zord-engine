//! Linux O_DIRECT PAL. Zig's Linux IoUring implementation calls setup,
//! enter and register directly and owns the shared SQ/CQ mappings.
//! One outstanding fixed-buffer read, no fallback to buffered reads. A PAL
//! instance must be externally serialized and outlive its open handles.
const std = @import("std");
const pal = @import("pal.zig");
const linux = std.os.linux;
const enabled = @import("builtin").os.tag == .linux;
const Allocator = std.mem.Allocator;
const block = 64 * 1024;
const huge = 2 * 1024 * 1024;

pub const Uring = struct {
    ring: if (enabled) ?linux.IoUring else void,
    bounce: []align(block) u8,
    allocator: Allocator,

    pub fn init(a: Allocator) !Uring {
        if (!enabled) return error.DriverUnavailable;
        var ring = try linux.IoUring.init(2, 0);
        errdefer ring.deinit();
        // Use an isolated mapping, not a suballocation from the caller's
        // heap. A fatal enter error can leave a kernel reference to the
        // registered pages until ring teardown completes.
        const bounce = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(block), block);
        errdefer std.heap.page_allocator.free(bounce);
        try ring.register_buffers(&.{.{ .base = bounce.ptr, .len = bounce.len }});
        return .{ .ring = ring, .bounce = bounce, .allocator = a };
    }

    pub fn deinit(self: *Uring) void {
        if (!enabled) return;
        self.closeRing();
        std.heap.page_allocator.free(self.bounce);
        self.* = undefined;
    }

    fn closeRing(self: *Uring) void {
        if (self.ring) |*ring| ring.deinit(); // releases registrations too
        self.ring = null;
    }

    pub fn platform(self: *Uring) pal.Platform {
        return .{ .io = .{ .ctx = self, .vtable = &vtable }, .clock = .{ .now_ns_fn = now } };
    }

    const File = struct { fd: i32, size: u64, align_bytes: usize };
    const vtable: pal.FileIo.VTable = .{
        .open_read = open,
        .close = close,
        .file_size = size,
        .pread_all = pread,
        .map_read_only = map,
    };

    fn open(ctx: *anyopaque, path: []const u8) !pal.FileHandle {
        if (!enabled) return error.DriverUnavailable;
        const self: *Uring = @ptrCast(@alignCast(ctx));
        if (self.ring == null) return error.RingUnavailable;
        if (std.mem.findScalar(u8, path, 0) != null) return error.InvalidPath;
        const z = try self.allocator.dupeSentinel(u8, path, 0);
        defer self.allocator.free(z);
        const rc = linux.openat(linux.AT.FDCWD, z, .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.DirectOpenFailed;
        const fd: i32 = @intCast(rc);
        errdefer _ = linux.close(fd);
        var st: linux.Statx = undefined;
        if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .TYPE = true, .SIZE = true, .DIOALIGN = true }, &st)) != .SUCCESS or
            !st.mask.SIZE or !st.mask.TYPE or st.mode & linux.S.IFMT != linux.S.IFREG) return error.InvalidDirectFile;
        var alignment: usize = 4096; // conservative fallback for older kernels
        if (st.mask.DIOALIGN) {
            if (st.dio_mem_align == 0 or st.dio_offset_align == 0 or
                block % st.dio_mem_align != 0 or block % st.dio_offset_align != 0) return error.UnsupportedDirectAlignment;
            alignment = st.dio_offset_align;
        }
        const file = try self.allocator.create(File);
        file.* = .{ .fd = fd, .size = st.size, .align_bytes = alignment };
        return file;
    }

    fn fileFrom(handle: pal.FileHandle) *File {
        return @ptrCast(@alignCast(handle));
    }

    fn close(ctx: *anyopaque, handle: pal.FileHandle) void {
        if (!enabled) return;
        const self: *Uring = @ptrCast(@alignCast(ctx));
        const file = fileFrom(handle);
        _ = linux.close(file.fd);
        self.allocator.destroy(file);
    }

    fn size(_: *anyopaque, handle: pal.FileHandle) !u64 {
        if (!enabled) return error.DriverUnavailable;
        return fileFrom(handle).size;
    }

    fn pread(ctx: *anyopaque, handle: pal.FileHandle, offset: u64, dst: []u8) !void {
        if (!enabled) return error.DriverUnavailable;
        const self: *Uring = @ptrCast(@alignCast(ctx));
        const file = fileFrom(handle);
        if (offset > file.size or dst.len > file.size - offset) return error.UnexpectedEof;
        if (dst.len == 0) return;
        const ring = if (self.ring) |*r| r else return error.RingUnavailable;
        var done: usize = 0;
        while (done < dst.len) {
            const at = offset + done;
            const prefix: usize = @intCast(at % file.align_bytes);
            const count = @min(dst.len - done, block - prefix);
            const request = ((count + prefix + file.align_bytes - 1) / file.align_bytes) * file.align_bytes;
            var iov: std.posix.iovec = .{ .base = self.bounce.ptr, .len = request };
            _ = try ring.read_fixed(1, file.fd, &iov, at - prefix, 0);
            // Recompute the SQ head on EINTR; the request may already have
            // been submitted. An unrecoverable enter error poisons the ring.
            while (true) {
                _ = ring.submit_and_wait(1) catch |err| switch (err) {
                    error.SignalInterrupt => continue,
                    else => {
                        self.closeRing();
                        return err;
                    },
                };
                break;
            }
            const cqe = ring.copy_cqe() catch |err| {
                self.closeRing();
                return err;
            };
            if (cqe.res < 0) return error.DirectReadFailed;
            if (cqe.res < prefix + count) return error.UnexpectedEof;
            @memcpy(dst[done..][0..count], self.bounce[prefix..][0..count]);
            done += count;
        }
    }

    fn map(_: *anyopaque, handle: pal.FileHandle, len: usize) !pal.MappedRegion {
        if (!enabled) return error.DriverUnavailable;
        const file = fileFrom(handle);
        if (len == 0 or len > file.size) return error.InvalidMapSize;
        const rc = linux.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.fd, 0);
        if (linux.errno(rc) != .SUCCESS) return error.MapFailed;
        return .{ .ptr = @ptrFromInt(rc), .len = len, .unmap_fn = unmap };
    }

    fn unmap(_: ?*anyopaque, ptr: [*]const u8, len: usize) void {
        _ = linux.munmap(ptr, len);
    }

    fn now(_: ?*anyopaque) u64 {
        if (!enabled) return 0;
        var ts: linux.timespec = undefined;
        if (linux.errno(linux.clock_gettime(.MONOTONIC, &ts)) != .SUCCESS) return 0;
        return @as(u64, @intCast(ts.sec)) *| std.time.ns_per_s +| @as(u64, @intCast(ts.nsec));
    }
};

/// Explicit 2 MiB huge pages. Failure to reserve a huge page is OOM, not a
/// silent fallback. Each nonempty allocation is a separate mapping.
pub const huge_page_allocator: Allocator = .{ .ptr = undefined, .vtable = &.{
    .alloc = hugeAlloc,
    .resize = Allocator.noResize,
    .remap = Allocator.noRemap,
    .free = hugeFree,
} };

fn hugeLen(len: usize) ?usize {
    if (len == 0 or len > std.math.maxInt(usize) - (huge - 1)) return null;
    return std.mem.alignForward(usize, len, huge);
}

fn hugeAlloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
    if (!enabled or alignment.toByteUnits() > huge) return null;
    const flags: linux.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .HUGETLB = true };
    const rc = linux.mmap(null, hugeLen(len) orelse return null, .{ .READ = true, .WRITE = true }, @bitCast(@as(u32, @bitCast(flags)) | linux.HUGETLB_FLAG_ENCODE_2MB), -1, 0);
    return if (linux.errno(rc) == .SUCCESS) @ptrFromInt(rc) else null;
}

fn hugeFree(_: *anyopaque, memory: []u8, _: std.mem.Alignment, _: usize) void {
    if (!enabled) return;
    _ = linux.munmap(memory.ptr, hugeLen(memory.len).?);
}

test "Linux PAL direct ring contracts" {
    const a = std.testing.allocator;
    if (!enabled) return std.testing.expectError(error.DriverUnavailable, Uring.init(a));
    try std.testing.expectEqual(@as(?usize, huge), hugeLen(1));
    try std.testing.expectEqual(@as(?usize, null), hugeLen(std.math.maxInt(usize)));
    if (huge_page_allocator.alloc(u8, 1)) |mem| huge_page_allocator.free(mem) else |_| {}
    var ring = Uring.init(a) catch return error.SkipZigTest;
    defer ring.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "sample", .data = "abcdef" });
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPathFile(io, "sample", &buf)];
    const files = ring.platform().io;
    const file = files.openRead(path) catch |err| switch (err) {
        error.DirectOpenFailed, error.UnsupportedDirectAlignment => return error.SkipZigTest,
        else => return err,
    };
    defer files.close(file);
    var read: [4]u8 = undefined;
    try files.preadAll(file, 1, &read);
    try std.testing.expectEqualStrings("bcde", &read);
    const region = try files.mapReadOnly(file, 6);
    defer region.deinit();
    try std.testing.expectEqualStrings("abcdef", region.slice());
}
