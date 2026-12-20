//! Host PAL for macOS/Linux (libc) and Windows (Win32).
//! The backend owns no runtime state. A handle owns an OS file; a region
//! owns its mapping or its page allocation, independently of the handle.
//! Windows paths use Win32 syntax encoded as WTF-8.
const std = @import("std");
const builtin = @import("builtin");
const pal = @import("pal.zig");
const caps = @import("../core/caps.zig");

const os = builtin.os.tag;
const posix_host = os == .macos or os == .linux;
const c = std.c;
const linux = std.os.linux;
const allocator = std.heap.page_allocator;
const max_io_chunk = 1 << 30;
const max_file_offset = std.math.maxInt(i64);

// FileIo requires a non-null context, even when the vtable needs no state.
var stateless_context: u8 = 0;

pub const clock: pal.Clock = .{ .now_ns_fn = nowNs };

pub fn platform() pal.Platform {
    if (!posix_host and os != .windows) @compileError("unsupported host PAL OS");
    return .{
        .io = .{ .ctx = &stateless_context, .vtable = &file_vtable },
        .clock = clock,
    };
}

const file_vtable: pal.FileIo.VTable = .{
    .open_read = openRead,
    .close = close,
    .file_size = fileSize,
    .pread_all = preadAll,
    .map_read_only = mapReadOnly,
};

const posix_open = if (std.posix.lfs64_abi) c.open64 else c.open;
const posix_pread = if (std.posix.lfs64_abi) c.pread64 else c.pread;
const posix_mmap = if (std.posix.lfs64_abi) c.mmap64 else c.mmap;

fn openRead(_: *anyopaque, path: []const u8) !pal.FileHandle {
    if (path.len == 0) return error.FileNotFound;
    if (std.mem.indexOfScalar(u8, path, 0) != null) return error.BadPathName;
    if (os == .windows) return win.openRead(path);

    var stack_path: [4096]u8 = undefined;
    const path_z = if (path.len < stack_path.len) blk: {
        @memcpy(stack_path[0..path.len], path);
        stack_path[path.len] = 0;
        break :blk stack_path[0..path.len :0];
    } else try allocator.dupeSentinel(u8, path, 0);
    defer if (path.len >= stack_path.len) allocator.free(path_z);

    const fd = try openPosix(path_z);
    // Encode fd + 1 so that fd 0 is representable. Never dereference it.
    return @ptrFromInt(@as(usize, @intCast(fd)) + 1);
}

fn openPosix(path: [*:0]const u8) !c.fd_t {
    while (true) {
        const fd = posix_open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        switch (c.errno(fd)) {
            .SUCCESS => return fd,
            .INTR => continue,
            .NOENT, .NOTDIR => return error.FileNotFound,
            .ACCES, .PERM => return error.AccessDenied,
            .NAMETOOLONG => return error.NameTooLong,
            else => return error.OpenFailed,
        }
    }
}

fn posixFd(handle: pal.FileHandle) c.fd_t {
    return @intCast(@intFromPtr(handle) - 1);
}

fn close(_: *anyopaque, handle: pal.FileHandle) void {
    // Do not retry close after EINTR: the descriptor may already be reused.
    if (os == .windows) {
        _ = win.CloseHandle(handle);
    } else {
        _ = c.close(posixFd(handle));
    }
}

fn fileSize(_: *anyopaque, handle: pal.FileHandle) !u64 {
    if (os == .windows) {
        var size: i64 = undefined;
        if (win.GetFileSizeEx(handle, &size) == 0 or size < 0) return error.FileSizeFailed;
        return @intCast(size);
    }

    const fd = posixFd(handle);
    if (os == .linux) {
        var info: linux.Statx = undefined;
        while (true) switch (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &info))) {
            .SUCCESS => if (info.mask.SIZE) return info.size else break,
            .INTR => continue,
            .NOSYS, .PERM => break, // older kernel or a statx-blocking sandbox
            else => return error.FileSizeFailed,
        };
        // A seekable model file can still report its size without statx.
        // PAL operations never use or expose the shared descriptor position.
        const size = if (std.posix.lfs64_abi) c.lseek64(fd, 0, c.SEEK.END) else c.lseek(fd, 0, c.SEEK.END);
        if (size < 0) return error.FileSizeFailed;
        return @intCast(size);
    }

    var info: c.Stat = undefined;
    while (true) switch (c.errno(c.fstat(fd, &info))) {
        .SUCCESS => return std.math.cast(u64, info.size) orelse error.FileSizeFailed,
        .INTR => continue,
        else => return error.FileSizeFailed,
    };
}

fn checkReadRange(offset: u64, len: usize) !void {
    const count = std.math.cast(u64, len) orelse return error.FileOffsetOverflow;
    const end = std.math.add(u64, offset, count) catch return error.FileOffsetOverflow;
    if (end > max_file_offset) return error.FileOffsetOverflow;
}

fn preadAll(_: *anyopaque, handle: pal.FileHandle, offset: u64, dst: []u8) !void {
    try checkReadRange(offset, dst.len);
    if (dst.len == 0) return;
    if (os == .windows) return win.preadAll(handle, offset, dst);
    const fd = posixFd(handle);
    var done: usize = 0;
    while (done < dst.len) {
        // The entire range was checked before any I/O. Keep positions in u64
        // until making the call; usize is only used to index the buffer.
        const n = posix_pread(fd, dst[done..].ptr, @min(dst.len - done, max_io_chunk), @intCast(offset + done));
        switch (c.errno(n)) {
            .SUCCESS => {
                if (n == 0) return error.EndOfStream;
                done += @intCast(n);
            },
            .INTR => continue,
            else => return error.ReadFailed,
        }
    }
}

fn mapReadOnly(ctx: *anyopaque, handle: pal.FileHandle, len: usize) !pal.MappedRegion {
    if (len == 0) return .{ .ptr = "", .len = 0, .unmap_fn = unmap };
    if (len > try fileSize(ctx, handle)) return error.EndOfStream;
    if (os == .windows) {
        const bytes = try allocator.alloc(u8, len);
        errdefer allocator.free(bytes);
        try preadAll(ctx, handle, 0, bytes);
        return .{ .ptr = bytes.ptr, .len = bytes.len, .unmap_fn = unmap };
    }

    // Keep the backing file stable while readers use the mapping. The EOF
    // check above avoids mapping past its current end, not concurrent truncation.
    const addr = posix_mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, posixFd(handle), 0);
    if (addr == c.MAP_FAILED) return error.MapFailed;
    _ = c.madvise(@alignCast(addr), len, c.MADV.SEQUENTIAL); // advisory only
    return .{ .ptr = @ptrCast(addr), .len = len, .unmap_fn = unmap };
}

fn unmap(_: ?*anyopaque, ptr: [*]const u8, len: usize) void {
    if (len == 0) return;
    if (os == .windows) {
        allocator.free(ptr[0..len]);
    } else {
        _ = c.munmap(@ptrCast(@alignCast(ptr)), len);
    }
}

fn nowNs(_: ?*anyopaque) u64 {
    // Clock has no error channel. An OS failure is not a valid zero timestamp.
    if (os == .windows) {
        var counter: i64 = undefined;
        var frequency: i64 = undefined;
        const ntdll = std.os.windows.ntdll;
        if (!ntdll.RtlQueryPerformanceFrequency(&frequency).toBool() or frequency <= 0 or
            !ntdll.RtlQueryPerformanceCounter(&counter).toBool() or counter < 0)
            @panic("performance counter unavailable");
        const nanos = @as(u128, @intCast(counter)) * std.time.ns_per_s / @as(u64, @intCast(frequency));
        return @intCast(@min(nanos, std.math.maxInt(u64)));
    }
    var ts: c.timespec = undefined;
    // Darwin's adjusted MONOTONIC clock can return microsecond-aligned values.
    const id: c.clockid_t = if (os == .macos) .MONOTONIC_RAW else .MONOTONIC;
    if (c.clock_gettime(id, &ts) != 0) @panic("monotonic clock unavailable");
    const seconds: u64 = @intCast(ts.sec);
    const nanos: u64 = @intCast(ts.nsec);
    return (seconds *| std.time.ns_per_s) +| nanos;
}

fn queried(value: anytype) caps.Tracked(@TypeOf(value)) {
    return .init(value, .queried);
}

/// Physical RAM reported by the OS, not a process or container memory limit.
pub fn hostRamBytes() !caps.Tracked(u64) {
    const bytes: u64 = switch (os) {
        .macos => macSysctlInt("hw.memsize") orelse return error.HostRamUnavailable,
        .linux => blk: {
            var info: linux.Sysinfo = undefined;
            if (linux.errno(linux.sysinfo(&info)) != .SUCCESS) return error.HostRamUnavailable;
            break :blk std.math.mul(u64, info.totalram, info.mem_unit) catch return error.HostRamUnavailable;
        },
        .windows => blk: {
            var status: win.MemoryStatus = .{ .length = @sizeOf(win.MemoryStatus) };
            if (win.GlobalMemoryStatusEx(&status) == 0) return error.HostRamUnavailable;
            break :blk status.total_phys;
        },
        else => return error.Unsupported,
    };
    if (bytes == 0) return error.HostRamUnavailable;
    return queried(bytes);
}

/// Logical CPU count (SMT threads included). Linux honors the calling thread's affinity.
pub fn cpuCores() !caps.Tracked(u32) {
    const count = if (os == .windows) win.GetActiveProcessorCount(0xffff) else try std.Thread.getCpuCount();
    if (count == 0) return error.CpuCountUnavailable;
    return queried(std.math.cast(u32, count) orelse return error.CpuCountUnavailable);
}

pub const CpuIsaFeatures = struct {
    sse: bool = false,
    sse2: bool = false,
    avx: bool = false,
    avx2: bool = false,
    avx512f: bool = false,
    fma: bool = false,
    f16c: bool = false,
    neon: bool = false,
    neon_dotprod: bool = false,
    neon_fp16: bool = false,
    neon_bf16: bool = false,
    neon_i8mm: bool = false,
};

/// Runtime x86/AArch64/ARM feature query, independent of the Zig compile target's
/// feature set. Only dispatch on positive flags; false may mean not exposed.
pub fn cpuIsaFeatures() !caps.Tracked(CpuIsaFeatures) {
    const features: CpuIsaFeatures = switch (builtin.cpu.arch) {
        .x86, .x86_64 => try x86Isa(),
        .aarch64, .aarch64_be => switch (os) {
            .macos => .{
                .neon = (macSysctlInt("hw.optional.neon") orelse return error.CpuIsaUnavailable) != 0,
                .neon_dotprod = macFeature("hw.optional.arm.FEAT_DotProd"),
                .neon_fp16 = macFeature("hw.optional.arm.FEAT_FP16"),
                .neon_bf16 = macFeature("hw.optional.arm.FEAT_BF16"),
                .neon_i8mm = macFeature("hw.optional.arm.FEAT_I8MM"),
            },
            .linux => blk: {
                const hwcap = c.getauxval(16); // AT_HWCAP
                if (hwcap == 0) return error.CpuIsaUnavailable;
                const hwcap2 = c.getauxval(26); // AT_HWCAP2; absent on older kernels
                const H = linux.HWCAP;
                break :blk .{
                    .neon = hwcap & H.ASIMD != 0,
                    .neon_dotprod = hwcap & H.ASIMDDP != 0,
                    .neon_fp16 = hwcap & H.ASIMDHP != 0,
                    .neon_bf16 = hwcap2 & H.@"2".BF16 != 0,
                    .neon_i8mm = hwcap2 & H.@"2".I8MM != 0,
                };
            },
            .windows => .{
                .neon = win.hasFeature(.ARM_NEON_INSTRUCTIONS_AVAILABLE),
                .neon_dotprod = win.hasFeature(.ARM_V82_DP_INSTRUCTIONS_AVAILABLE),
                .neon_fp16 = win.hasFeature(.ARM_V82_FP16_INSTRUCTIONS_AVAILABLE),
                .neon_bf16 = win.hasFeature(.ARM_V86_BF16_INSTRUCTIONS_AVAILABLE),
                .neon_i8mm = win.hasFeature(.ARM_V82_I8MM_INSTRUCTIONS_AVAILABLE),
            },
            else => return error.CpuIsaUnavailable,
        },
        .arm, .armeb, .thumb, .thumbeb => blk: {
            if (os != .linux) return error.CpuIsaUnavailable;
            const hwcap = c.getauxval(16); // AT_HWCAP
            if (hwcap == 0) return error.CpuIsaUnavailable;
            break :blk .{ .neon = hwcap & linux.HWCAP.NEON != 0 };
        },
        else => return error.CpuIsaUnavailable,
    };
    return queried(features);
}

/// Widest queried fixed-width vector ISA covered by cpuIsaFeatures (not SVE/SME
/// or a performance estimate). Zero means none of those vector ISAs is exposed.
pub fn cpuSimdBits() !caps.Tracked(u32) {
    const isa = (try cpuIsaFeatures()).value;
    const bits: u32 = if (isa.avx512f) 512 else if (isa.avx) 256 else if (isa.sse or isa.neon) 128 else 0;
    return queried(bits);
}

fn macSysctlInt(name: [*:0]const u8) ?u64 {
    // Darwin exposes cache and feature sysctls with both 32- and 64-bit values.
    var value: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (c.sysctlbyname(name, &value, &len, null, 0) != 0) return null;
    return switch (len) {
        @sizeOf(u32) => std.mem.readInt(u32, std.mem.asBytes(&value)[0..4], builtin.cpu.arch.endian()),
        @sizeOf(u64) => value,
        else => null,
    };
}

fn macFeature(name: [*:0]const u8) bool {
    return (macSysctlInt(name) orelse 0) != 0;
}

const Cpuid = struct { ebx: u32, ecx: u32, edx: u32, eax: u32 };

fn cpuid(leaf: u32, subleaf: u32) Cpuid {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={eax}" (eax),
          [_] "={ebx}" (ebx),
          [_] "={ecx}" (ecx),
          [_] "={edx}" (edx),
        : [_] "{eax}" (leaf),
          [_] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn x86Isa() !CpuIsaFeatures {
    const max_leaf = cpuid(0, 0).eax;
    if (max_leaf < 1) return error.CpuIsaUnavailable;
    const leaf1 = cpuid(1, 0);
    const xcr0 = if (leaf1.ecx & (1 << 27) != 0 and leaf1.ecx & (1 << 28) != 0)
        asm volatile ("xgetbv"
            : [_] "={eax}" (-> u32),
            : [_] "{ecx}" (@as(u32, 0)),
            : .{ .edx = true })
    else
        0;
    const avx = xcr0 & 0x06 == 0x06;
    const leaf7_ebx = if (max_leaf >= 7) cpuid(7, 0).ebx else 0;
    // Darwin lazily enables ZMM state on first use; on other OSes check XCR0.
    const zmm = if (os == .macos) macFeature("hw.optional.avx512f") else xcr0 & 0xe6 == 0xe6;
    return .{
        .sse = leaf1.edx & (1 << 25) != 0,
        .sse2 = leaf1.edx & (1 << 26) != 0,
        .avx = avx,
        .avx2 = avx and leaf7_ebx & (1 << 5) != 0,
        .avx512f = avx and zmm and leaf7_ebx & (1 << 16) != 0,
        .fma = avx and leaf1.ecx & (1 << 12) != 0,
        .f16c = avx and leaf1.ecx & (1 << 29) != 0,
    };
}

pub const CpuCaches = struct {
    l2_bytes: ?caps.Tracked(u64) = null,
    last_level_bytes: ?caps.Tracked(u64) = null,
};

/// Individual data/unified cache sizes, not sums across cores or sockets.
/// The LLC is the highest level reported by the OS; an unreported system
/// cache is not inferred. macOS uses the generic sysctls, Linux uses CPU 0,
/// and Windows uses the largest cache instance at the selected level.
pub fn cpuCaches() CpuCaches {
    var result: CacheQuery = .{};
    switch (os) {
        .macos => {
            // Representative Darwin values (the generic sysctls, not per cluster).
            var sizes: [16]u64 = undefined;
            var len: usize = @sizeOf(@TypeOf(sizes));
            if (c.sysctlbyname("hw.cachesize", &sizes, &len, null, 0) == 0 and len <= @sizeOf(@TypeOf(sizes))) {
                // Index 0 is memory, not a cache level.
                for (1..@max(1, len / @sizeOf(u64))) |level| result.add(@intCast(level), sizes[level]);
            }
            result.add(1, macSysctlInt("hw.l1dcachesize") orelse 0);
            result.add(2, macSysctlInt("hw.l2cachesize") orelse 0);
            result.add(3, macSysctlInt("hw.l3cachesize") orelse 0);
        },
        .linux => queryLinuxCaches(&result),
        .windows => win.queryCaches(&result),
        else => {},
    }
    return result.caches;
}

pub fn cpuL2CacheBytes() ?caps.Tracked(u64) {
    return cpuCaches().l2_bytes;
}

pub fn cpuLastLevelCacheBytes() ?caps.Tracked(u64) {
    return cpuCaches().last_level_bytes;
}

const CacheQuery = struct {
    caches: CpuCaches = .{},
    last_level: u32 = 0,

    fn add(self: *CacheQuery, level: u32, size: u64) void {
        if (level == 0 or size == 0) return;
        if (level == 2 and (self.caches.l2_bytes == null or self.caches.l2_bytes.?.value < size)) {
            self.caches.l2_bytes = queried(size);
        }
        if (level > self.last_level or
            (level == self.last_level and size > self.caches.last_level_bytes.?.value))
        {
            self.last_level = level;
            self.caches.last_level_bytes = queried(size);
        }
    }
};

fn queryLinuxCaches(result: *CacheQuery) void {
    // sysfs represents each cache visible to CPU 0; this avoids summing
    // shared caches multiple times and works without glibc cache sysconfs.
    var index: u32 = 0;
    while (true) : (index += 1) {
        var level_buf: [64]u8 = undefined;
        const level_text = readCacheAttribute(index, "level", &level_buf) orelse break;
        const level = std.fmt.parseInt(u32, level_text, 10) catch continue;
        var kind_buf: [64]u8 = undefined;
        const kind = readCacheAttribute(index, "type", &kind_buf) orelse continue;
        if (!std.mem.eql(u8, kind, "Unified") and !std.mem.eql(u8, kind, "Data")) continue;
        var size_buf: [64]u8 = undefined;
        const size = readCacheAttribute(index, "size", &size_buf) orelse continue;
        result.add(level, parseCacheSize(size) orelse continue);
    }
}

fn readCacheAttribute(index: u32, comptime attribute: []const u8, out: *[64]u8) ?[]const u8 {
    var path_buf: [96]u8 = undefined;
    const path = std.mem.printSentinel(&path_buf, "/sys/devices/system/cpu/cpu0/cache/index{d}/" ++ attribute, .{index}, 0) catch unreachable;
    const fd = openPosix(path) catch return null;
    defer _ = c.close(fd);
    while (true) {
        const len = c.read(fd, out, out.len);
        switch (c.errno(len)) {
            .SUCCESS => return std.mem.trim(u8, out[0..@intCast(len)], " \t\r\n"),
            .INTR => continue,
            else => return null,
        }
    }
}

fn parseCacheSize(text: []const u8) ?u64 {
    if (text.len == 0) return null;
    const scale: u64 = switch (text[text.len - 1]) {
        'K', 'k' => 1 << 10,
        'M', 'm' => 1 << 20,
        'G', 'g' => 1 << 30,
        else => 1,
    };
    const digits = if (scale == 1) text else text[0 .. text.len - 1];
    const value = std.fmt.parseInt(u64, digits, 10) catch return null;
    return std.math.mul(u64, value, scale) catch null;
}

const win = struct {
    const generic_read = 0x80000000;
    const share_read_write_delete = 0x7;
    const open_existing = 3;
    const overlapped_flag = 0x40000000;
    const eof_error = 38;
    const io_pending_error = 997;

    const Overlapped = extern struct {
        internal: usize = 0,
        internal_high: usize = 0,
        offset: u32,
        offset_high: u32,
        event: pal.FileHandle,
    };

    const MemoryStatus = extern struct {
        length: u32,
        memory_load: u32 = 0,
        total_phys: u64 = 0,
        avail_phys: u64 = 0,
        total_page_file: u64 = 0,
        avail_page_file: u64 = 0,
        total_virtual: u64 = 0,
        avail_virtual: u64 = 0,
        avail_extended_virtual: u64 = 0,
    };

    extern "kernel32" fn CreateFileW([*:0]const u16, u32, u32, ?*anyopaque, u32, u32, ?pal.FileHandle) callconv(.winapi) pal.FileHandle;
    extern "kernel32" fn GetFileSizeEx(pal.FileHandle, *i64) callconv(.winapi) c_int;
    extern "kernel32" fn CloseHandle(pal.FileHandle) callconv(.winapi) c_int;
    extern "kernel32" fn CreateEventW(?*anyopaque, c_int, c_int, ?[*:0]const u16) callconv(.winapi) ?pal.FileHandle;
    extern "kernel32" fn ReadFile(pal.FileHandle, [*]u8, u32, ?*u32, *Overlapped) callconv(.winapi) c_int;
    extern "kernel32" fn GetOverlappedResult(pal.FileHandle, *Overlapped, *u32, c_int) callconv(.winapi) c_int;
    extern "kernel32" fn GetLastError() callconv(.winapi) u32;
    extern "kernel32" fn GlobalMemoryStatusEx(*MemoryStatus) callconv(.winapi) c_int;
    extern "kernel32" fn GetActiveProcessorCount(u16) callconv(.winapi) u32;
    extern "kernel32" fn GetLogicalProcessorInformationEx(u32, ?[*]u8, *u32) callconv(.winapi) c_int;
    extern "kernel32" fn IsProcessorFeaturePresent(std.os.windows.PF) callconv(.winapi) c_int;

    fn hasFeature(feature: std.os.windows.PF) bool {
        return IsProcessorFeaturePresent(feature) != 0;
    }

    fn openRead(path: []const u8) !pal.FileHandle {
        const utf16 = std.unicode.wtf8ToWtf16LeAllocZ(allocator, path) catch |err| switch (err) {
            error.InvalidWtf8 => return error.BadPathName,
            error.OutOfMemory => return err,
        };
        defer allocator.free(utf16);
        const handle = CreateFileW(utf16, generic_read, share_read_write_delete, null, open_existing, overlapped_flag, null);
        if (@intFromPtr(handle) == std.math.maxInt(usize)) return switch (GetLastError()) {
            2, 3 => error.FileNotFound,
            5 => error.AccessDenied,
            123 => error.BadPathName,
            206 => error.NameTooLong,
            else => error.OpenFailed,
        };
        return handle;
    }

    fn preadAll(handle: pal.FileHandle, offset: u64, dst: []u8) !void {
        // A private event for this call keeps concurrent reads (even on the
        // same file handle) independent. No OVERLAPPED escapes its wait.
        const event = CreateEventW(null, 1, 0, null) orelse return error.ReadFailed;
        defer _ = CloseHandle(event);
        var done: usize = 0;
        while (done < dst.len) {
            const position = offset + done;
            var overlapped: Overlapped = .{
                .offset = @truncate(position),
                .offset_high = @intCast(position >> 32),
                .event = event,
            };
            const len: u32 = @intCast(@min(dst.len - done, max_io_chunk));
            if (ReadFile(handle, dst[done..].ptr, len, null, &overlapped) == 0) {
                switch (GetLastError()) {
                    eof_error => return error.EndOfStream,
                    io_pending_error => {},
                    else => return error.ReadFailed,
                }
            }
            var n: u32 = undefined;
            if (GetOverlappedResult(handle, &overlapped, &n, 1) == 0) {
                return if (GetLastError() == eof_error) error.EndOfStream else error.ReadFailed;
            }
            if (n == 0) return error.EndOfStream;
            done += n;
        }
    }

    fn queryCaches(result: *CacheQuery) void {
        const relation_cache = 2;
        var len: u32 = 0;
        if (GetLogicalProcessorInformationEx(relation_cache, null, &len) != 0 or len == 0) return;
        const buf = allocator.alloc(u8, len) catch return;
        defer allocator.free(buf);
        if (GetLogicalProcessorInformationEx(relation_cache, buf.ptr, &len) == 0 or len > buf.len) return;
        // CACHE_RELATIONSHIP has a trailing processor-group array. Parse only
        // the fixed fields preceding it and advance by each record's Size.
        var records = buf[0..len];
        while (records.len >= 20) {
            const kind = std.mem.readInt(u32, records[0..4], .little);
            const record_size = std.mem.readInt(u32, records[4..8], .little);
            if (record_size < 20 or record_size > records.len) return;
            if (kind == relation_cache) {
                const size = std.mem.readInt(u32, records[12..16], .little);
                const cache_type = std.mem.readInt(u32, records[16..20], .little);
                if (cache_type == 0 or cache_type == 2) result.add(records[8], size);
            }
            records = records[record_size..];
        }
    }
};

test "checked file range uses signed OS offsets without losing high bits" {
    try checkReadRange((@as(u64, 1) << 32) + 99, 4096);
    try checkReadRange(max_file_offset - 1, 1);
    try std.testing.expectError(error.FileOffsetOverflow, checkReadRange(max_file_offset, 1));
    try std.testing.expectError(error.FileOffsetOverflow, checkReadRange(std.math.maxInt(u64), 1));
}

test "cache sizes preserve the queried hierarchy" {
    var q: CacheQuery = .{};
    try std.testing.expect(q.caches.l2_bytes == null and q.caches.last_level_bytes == null);
    q.add(2, parseCacheSize("512K").?);
    q.add(3, parseCacheSize("24M").?);
    q.add(2, parseCacheSize("1024K").?);
    try std.testing.expectEqual(queried(@as(u64, 1 << 20)), q.caches.l2_bytes.?);
    try std.testing.expectEqual(queried(@as(u64, 24 << 20)), q.caches.last_level_bytes.?);
    try std.testing.expect(parseCacheSize("18446744073709551615K") == null);
}

test "host file operations, monotonic clock and capability provenance" {
    if (!posix_host and os != .windows) return error.SkipZigTest;
    const host = platform();
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const far: u64 = if (posix_host) (1 << 32) + 77 else 128;
    {
        const file = try tmp.dir.createFile(t.io, "payload", .{});
        defer file.close(t.io);
        try file.writePositionalAll(t.io, "head", 0);
        try file.writePositionalAll(t.io, "tail", far);
    }
    var path: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPathFile(t.io, "payload", &path);
    const handle = try host.io.openRead(path[0..path_len]);
    defer host.io.close(handle);
    const size = try host.io.fileSize(handle);
    try t.expectEqual(far + 4, size);
    const empty = try host.io.mapReadOnly(handle, 0);
    defer empty.deinit();
    try std.testing.expectEqual(@as(usize, 0), empty.slice().len);
    const region = try host.io.mapReadOnly(handle, 4);
    defer region.deinit();
    var buf: [4]u8 = undefined;
    try host.io.preadAll(handle, far, &buf);
    try t.expectEqualStrings("tail", &buf);
    try t.expectEqualStrings("head", region.slice());
    try t.expectError(error.EndOfStream, host.io.preadAll(handle, size - 1, &buf));
    if (std.math.cast(usize, size + 1)) |over| {
        try t.expectError(error.EndOfStream, host.io.mapReadOnly(handle, over));
    }
    const start = host.clock.nowNs();
    try std.testing.expect(host.clock.nowNs() >= start);
    const ram = try hostRamBytes();
    try std.testing.expect(ram.provenance == .queried and ram.value > 0);
    const cores = try cpuCores();
    try std.testing.expect(cores.provenance == .queried and cores.value > 0);
    if (cpuSimdBits()) |bits| try std.testing.expectEqual(.queried, bits.provenance) else |err| {
        try std.testing.expectEqual(error.CpuIsaUnavailable, err);
    }
    const cache = cpuCaches();
    if (cache.l2_bytes) |l2| try std.testing.expect(l2.provenance == .queried and l2.value > 0);
    if (cache.last_level_bytes) |llc| try std.testing.expect(llc.provenance == .queried and llc.value > 0);
}
