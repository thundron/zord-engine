//! Standalone AMD HIP HAL (no SDK headers or link-time HIP). Use `deviceCount`,
//! `deviceInfo` and `peerAccess` for driver ordinals, properties (including the
//! full `gfx` target ID), and directed P2P queries. `init` selects ordinal 0;
//! `initDevice` selects another. Linux needs libc and libamdhip64.so (or its
//! ROCm 6/7 SONAME). On Windows put amdhip64.dll (or the SDK's amdhip64_6.dll /
//! amdhip64_7.dll) in an app or system DLL directory, or register its directory
//! with AddDllDirectory. Windows does not search the current directory or PATH.
//! Requires the versioned HIP 6+ properties ABI.
//!
//! Serialize calls per Device, deinit once, and use only its own resource IDs.
//! Buffers are device-local; upload/download take ordinary host slices. Peer
//! queries do not enable access or import/export external memory.
//!
//! Supply trusted, linked ELF64 AMDGPU HSA code objects (`.amdgcn_elf`) with
//! MessagePack kernel metadata, not LLVM IR, source, relocatables, or fatbins.
//! Input slices are borrowed only during load. The packed argument layout is
//! 64-bit little-endian device addresses with byte offsets in buffer order,
//! then verbatim `push_constants` (include native padding). The selected
//! kernel's explicit argument extent must match. Hidden HIP arguments are
//! handled by the driver. `grid` counts workgroups, `block` counts threads.
//! Batches execute in stream order, regardless of `barrier_before`, and return
//! only after synchronization, with driver event timing. No graph hooks.
const std = @import("std");
const hal = @import("device.zig");
const pal = @import("../pal/pal.zig");
const caps = @import("../core/caps.zig");
const common = @import("cuda.zig");
const Handle = common.Handle;

const Backend = common.Standalone(Driver);
pub const DeviceInfo = common.DeviceInfo;
pub const deviceCount = Backend.deviceCount;
pub const deviceInfo = Backend.deviceInfo;
pub const peerAccess = Backend.peerAccess;
pub const initDevice = Backend.initDevice;

pub fn init(allocator: std.mem.Allocator, clock: pal.Clock) !hal.Device {
    return initDevice(allocator, clock, 0);
}

// hipDeviceProp_tR0600, introduced by ROCm 6. The unused fields retain their
// exact byte ranges. Sizes/offsets checked against ROCm 6.0, 6.4 and 7.0 on
// the 64-bit Linux and Windows ABIs. Don't bind the legacy unversioned symbol
// to this layout (gfx name and other offsets differ).
const PropertiesR0600 = extern struct {
    prefix: [288]u8,
    total_global_mem: u64,
    shared_mem_per_block: u64,
    regs_per_block: c_int,
    warp_size: c_int,
    mem_pitch: u64,
    max_threads_per_block: c_int,
    max_threads_dim: [3]c_int,
    max_grid_size: [3]c_int,
    before_cu_count: [40]u8,
    multi_processor_count: c_int,
    kernel_exec_timeout: c_int,
    integrated: c_int,
    before_arch: [760]u8,
    gcn_arch_name: [256]u8,
    before_arch_flags: [12]u8,
    arch_flags: u32,
    suffix: [40]u8,
};

comptime {
    if (common.supported) {
        std.debug.assert(@sizeOf(PropertiesR0600) == 1472);
        std.debug.assert(@offsetOf(PropertiesR0600, "multi_processor_count") == 388);
        std.debug.assert(@offsetOf(PropertiesR0600, "gcn_arch_name") == 1160);
        std.debug.assert(@offsetOf(PropertiesR0600, "arch_flags") == 1428);
    }
}

const Driver = struct {
    pub const name = caps.BackendKind.amd_gcn;
    pub const DevPtr = *anyopaque; // hipDeviceptr_t on AMD.
    pub const Token = c_int; // Previous thread-local HIP device ordinal.
    const Api = struct {
        hipInit: *const fn (c_uint) callconv(.c) c_int,
        hipGetDeviceCount: *const fn (*c_int) callconv(.c) c_int,
        hipGetDevicePropertiesR0600: *const fn (*PropertiesR0600, c_int) callconv(.c) c_int,
        hipDeviceCanAccessPeer: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
        hipRuntimeGetVersion: *const fn (*c_int) callconv(.c) c_int,
        hipGetDevice: *const fn (*c_int) callconv(.c) c_int,
        hipSetDevice: *const fn (c_int) callconv(.c) c_int,
        hipMemcpyHtoD: *const fn (DevPtr, [*]const u8, usize) callconv(.c) c_int,
        hipMemcpyDtoH: *const fn ([*]u8, DevPtr, usize) callconv(.c) c_int,
        hipModuleLoadData: *const fn (*Handle, *const anyopaque) callconv(.c) c_int,
    };

    lib: common.Library,
    api: Api,
    core: common.CoreApi(DevPtr, .c),
    ordinal: c_int = undefined,

    pub fn open() !Driver {
        var lib = common.openLibrary("libamdhip64.so", "amdhip64.dll", false) catch
            (common.openLibrary("libamdhip64.so.7", "amdhip64_7.dll", false) catch
                try common.openLibrary("libamdhip64.so.6", "amdhip64_6.dll", false));
        errdefer lib.close();
        const api = try common.loadSymbols(Api, &lib);
        const result = api.hipInit(0);
        if (result != 0 and result != 100) return if (result == 2) error.OutOfMemory else error.DriverUnavailable;
        return .{
            .lib = lib,
            .api = api,
            .core = try common.loadCore(DevPtr, .c, &lib, .{
                .alloc = "hipMalloc",
                .free = "hipFree",
                .get_function = "hipModuleGetFunction",
                .unload = "hipModuleUnload",
                .launch = "hipModuleLaunchKernel",
                .stream_create = "hipStreamCreateWithFlags",
                .stream_sync = "hipStreamSynchronize",
                .stream_destroy = "hipStreamDestroy",
                .event_create = "hipEventCreateWithFlags",
                .event_destroy = "hipEventDestroy",
                .event_record = "hipEventRecord",
                .event_time = "hipEventElapsedTime",
            }),
        };
    }

    pub fn check(result: c_int) !void {
        return switch (result) {
            0 => {},
            2 => error.OutOfMemory,
            100 => error.NoDevice,
            101 => error.InvalidDevice,
            200, 209 => error.InvalidKernelImage,
            500 => error.KernelEntryNotFound,
            else => error.HipDriverFailure,
        };
    }

    pub fn count(self: *const Driver) !u32 {
        var total: c_int = 0;
        const status = self.api.hipGetDeviceCount(&total);
        if (status == 100) return 0;
        try check(status);
        return common.unsigned(total);
    }

    pub fn peer(self: *const Driver, src: u32, dst: u32) !bool {
        if (src == dst) return false;
        var accessible: c_int = 0;
        try check(self.api.hipDeviceCanAccessPeer(&accessible, @intCast(src), @intCast(dst)));
        return accessible != 0;
    }

    pub fn info(self: *const Driver, ordinal: u32) !DeviceInfo {
        var version: c_int = 0;
        try check(self.api.hipRuntimeGetVersion(&version));
        var props: PropertiesR0600 = std.mem.zeroes(PropertiesR0600);
        try check(self.api.hipGetDevicePropertiesR0600(&props, @intCast(ordinal)));
        const target = std.mem.sliceTo(&props.gcn_arch_name, 0);
        if (target.len == props.gcn_arch_name.len or !std.mem.startsWith(u8, target, "gfx"))
            return error.InvalidDriverValue;
        const arch = std.mem.sliceTo(target, ':'); // Ignore xnack/sramecc suffixes for ISA predicates.
        const warp = try common.unsigned(props.warp_size);
        var result: DeviceInfo = .{
            .arch = props.gcn_arch_name,
            .driver_version = try common.unsigned(version),
            .max_grid = try dimensions(props.max_grid_size),
            .max_block = try dimensions(props.max_threads_dim),
            .capabilities = undefined,
        };
        // hipDeviceArch_t flags: vote, ballot, then shuffle (bits 8..10).
        const cross_lane = 0b111 << 8;
        const cdna3 = std.mem.eql(u8, arch, "gfx940") or std.mem.eql(u8, arch, "gfx941") or std.mem.eql(u8, arch, "gfx942");
        const cdna4 = std.mem.eql(u8, arch, "gfx950");
        const rdna3 = std.mem.startsWith(u8, arch, "gfx110") or std.mem.startsWith(u8, arch, "gfx115");
        const rdna4 = std.mem.eql(u8, arch, "gfx1200") or std.mem.eql(u8, arch, "gfx1201");
        const cdna12 = std.mem.eql(u8, arch, "gfx908") or std.mem.eql(u8, arch, "gfx90a");
        result.capabilities = common.makeCaps(name, ordinal, &result, .{
            .compute_units = try common.unsigned(props.multi_processor_count),
            .warp_size = warp,
            .max_threads = try common.unsigned(props.max_threads_per_block),
            .shared_mem = std.math.cast(u32, props.shared_mem_per_block) orelse return error.InvalidDriverValue,
            .vram = props.total_global_mem,
            .integrated = props.integrated != 0,
            .subgroups = warp > 1 and (props.arch_flags & cross_lane) == cross_lane,
            .fp16 = feature(std.mem.startsWith(u8, arch, "gfx9") or std.mem.startsWith(u8, arch, "gfx10") or rdna3 or rdna4),
            .bf16 = feature(cdna12 or cdna3 or cdna4 or rdna3 or rdna4),
            .int_dot4 = feature(std.mem.eql(u8, arch, "gfx906") or cdna12 or cdna3 or cdna4 or std.mem.startsWith(u8, arch, "gfx103") or rdna3 or rdna4),
            .fp8 = feature(cdna3 or cdna4 or rdna4),
            .fp4 = feature(cdna4), // Native scaled MFMA on gfx950.
        });
        return result;
    }

    fn feature(known_supported: bool) caps.Tracked(bool) {
        return .init(known_supported, if (known_supported) .queried else .pinned);
    }

    fn dimensions(raw: [3]c_int) ![3]u32 {
        return .{ try common.unsigned(raw[0]), try common.unsigned(raw[1]), try common.unsigned(raw[2]) };
    }

    pub fn activate(self: *Driver, ordinal: u32) !void {
        self.ordinal = std.math.cast(c_int, ordinal) orelse return error.InvalidDevice;
    }

    pub fn deactivate(_: *Driver) void {} // Don't reset a shared HIP runtime device.

    pub fn enter(self: *const Driver) !Token {
        var previous: c_int = 0;
        try check(self.api.hipGetDevice(&previous));
        if (previous != self.ordinal) try check(self.api.hipSetDevice(self.ordinal));
        return previous;
    }

    pub fn leave(self: *const Driver, previous: Token) !void {
        if (previous != self.ordinal) try check(self.api.hipSetDevice(previous));
    }

    pub fn upload(self: *const Driver, ptr: DevPtr, src: []const u8) !void {
        try check(self.api.hipMemcpyHtoD(ptr, src.ptr, src.len));
        try check(self.core.stream_sync(null));
    }

    pub fn download(self: *const Driver, ptr: DevPtr, dst: []u8) !void {
        try check(self.api.hipMemcpyDtoH(dst.ptr, ptr, dst.len));
    }

    pub fn loadKernel(self: *const Driver, allocator: std.mem.Allocator, source: hal.KernelSource) !common.Kernel {
        const hsaco = switch (source) {
            .amdgcn_elf => |code| code,
            else => return error.UnsupportedKernelSource,
        };
        const entry = try common.cString(allocator, hsaco.entry);
        defer allocator.free(entry);
        const layout = try kernelLayout(try hsacoMetadata(hsaco.bytes), entry);
        // The size-less loader may read native ELF headers by aligned pointer.
        const image = try allocator.alignedAlloc(u8, .@"8", hsaco.bytes.len);
        errdefer allocator.free(image);
        @memcpy(image, hsaco.bytes);
        var module: Handle = undefined;
        try check(self.api.hipModuleLoadData(&module, image.ptr));
        errdefer _ = self.core.unload(module);
        var function: Handle = undefined;
        try check(self.core.get_function(&function, module, entry.ptr));
        return .{ .module = module, .function = function, .parameter_bytes = layout.explicit, .segment_bytes = layout.segment, .image = image };
    }

    pub const extra_end: ?*anyopaque = @ptrFromInt(3); // HIP_LAUNCH_PARAM_END differs from CUDA.
    pub const limit_global_size = true;
};

// ROCm's packed launch API can read according to kernel metadata rather than
// the supplied buffer size. Read the selected kernel's layout before launch.
// This also checks ELF file extents before giving a length-less pointer to HIP.
// It is not a general ELF validator or a sandbox for untrusted GPU code.
const invalid = error.InvalidKernelImage;

fn fileRange(file: []const u8, offset: u64, size: u64) ![]const u8 {
    if (offset > file.len or size > file.len - offset) return invalid;
    return file[@as(usize, @intCast(offset))..][0..@intCast(size)];
}

fn elfInt(comptime T: type, file: []const u8, comptime offset: usize) T {
    return std.mem.readInt(T, file[offset..][0..@sizeOf(T)], .little);
}

fn hsacoMetadata(file: []const u8) ![]const u8 {
    const elf = std.elf.Elf64;
    if (file.len < @sizeOf(elf.Ehdr) or !std.mem.eql(u8, file[0..8], "\x7fELF\x02\x01\x01\x40") or
        elfInt(u16, file, 16) != 3 or elfInt(u16, file, 18) != 224 or elfInt(u32, file, 20) != 1 or
        elfInt(u16, file, 52) != @sizeOf(elf.Ehdr)) return invalid; // ELF64 LE, AMDGPU_HSA, ET_DYN, EM_AMDGPU.

    const ph_size = elfInt(u16, file, 54);
    const ph_count = elfInt(u16, file, 56);
    const sh_size = elfInt(u16, file, 58);
    const sh_count = elfInt(u16, file, 60);
    if (ph_size != @sizeOf(elf.Phdr) or ph_count == 0 or ph_count == 0xffff or
        sh_size != @sizeOf(elf.Shdr) or sh_count == 0 or elfInt(u16, file, 62) >= sh_count) return invalid;
    const programs = try fileRange(file, elfInt(u64, file, 32), @as(u64, ph_size) * ph_count);
    const sections = try fileRange(file, elfInt(u64, file, 40), @as(u64, sh_size) * sh_count);
    var metadata: ?[]const u8 = null;
    var i: usize = 0;
    while (i < programs.len) : (i += ph_size) {
        const header = programs[i..][0..@sizeOf(elf.Phdr)];
        _ = try fileRange(file, elfInt(u64, header, 8), elfInt(u64, header, 32));
    }
    i = 0;
    while (i < sections.len) : (i += sh_size) {
        const header = sections[i..][0..@sizeOf(elf.Shdr)];
        const section_type = elfInt(u32, header, 4);
        if (section_type == 8) continue; // SHT_NOBITS has no file contents.
        const data = try fileRange(file, elfInt(u64, header, 24), elfInt(u64, header, 32));
        if (section_type == 7) { // SHT_NOTE
            if (try metadataNote(data)) |note| {
                if (metadata != null) return invalid;
                metadata = note;
            }
        }
    }
    return metadata orelse invalid;
}

fn metadataNote(data: []const u8) !?[]const u8 {
    var pos: usize = 0;
    var found: ?[]const u8 = null;
    while (pos < data.len) {
        const head = try fileRange(data, pos, 12);
        pos += head.len;
        const name = try fileRange(data, pos, elfInt(u32, head, 0));
        pos += std.mem.alignForward(usize, name.len, 4);
        const desc = try fileRange(data, pos, elfInt(u32, head, 4));
        pos += std.mem.alignForward(usize, desc.len, 4);
        if (pos > data.len) return invalid;
        if (elfInt(u32, head, 8) == 32 and std.mem.eql(u8, name, "AMDGPU\x00")) { // NT_AMDGPU_METADATA
            if (found != null) return invalid;
            found = desc;
        }
    }
    return found;
}

const Layout = struct { explicit: usize, segment: usize };

fn kernelLayout(metadata: []const u8, entry: []const u8) !Layout {
    var msg: Msg = .{ .remaining = metadata };
    var result: ?Layout = null;
    for (0..try msg.container(.map)) |_| {
        const key = try msg.string();
        if (std.mem.eql(u8, key, "amdhsa.kernels")) {
            for (0..try msg.container(.array)) |_| {
                const candidate = try readKernel(&msg, entry);
                if (candidate) |layout| {
                    if (result != null) return invalid;
                    result = layout;
                }
            }
        } else try msg.skip(0);
    }
    if (msg.remaining.len != 0) return invalid;
    return result orelse error.KernelEntryNotFound;
}

fn readKernel(msg: *Msg, entry: []const u8) !?Layout {
    var name: ?[]const u8 = null;
    var segment: ?usize = null;
    var args: ?Layout = null;
    for (0..try msg.container(.map)) |_| {
        const key = try msg.string();
        if (std.mem.eql(u8, key, ".name")) {
            if (name != null) return invalid;
            name = try msg.string();
        } else if (std.mem.eql(u8, key, ".kernarg_segment_size")) {
            if (segment != null) return invalid;
            segment = try msg.natural();
        } else if (std.mem.eql(u8, key, ".args")) {
            if (args != null) return invalid;
            args = try readArguments(msg);
        } else try msg.skip(0);
    }
    if (!std.mem.eql(u8, name orelse return invalid, entry)) return null;
    const size = segment orelse return invalid;
    const layout = args orelse Layout{ .explicit = 0, .segment = 0 };
    if ((args == null and size != 0) or size > common.max_arguments or layout.segment > size) return invalid;
    return .{ .explicit = layout.explicit, .segment = size };
}

fn readArguments(msg: *Msg) !Layout {
    var layout: Layout = .{ .explicit = 0, .segment = 0 };
    for (0..try msg.container(.array)) |_| {
        var offset: ?usize = null;
        var size: ?usize = null;
        var kind: ?[]const u8 = null;
        for (0..try msg.container(.map)) |_| {
            const key = try msg.string();
            if (std.mem.eql(u8, key, ".offset")) {
                if (offset != null) return invalid;
                offset = try msg.natural();
            } else if (std.mem.eql(u8, key, ".size")) {
                if (size != null) return invalid;
                size = try msg.natural();
            } else if (std.mem.eql(u8, key, ".value_kind")) {
                if (kind != null) return invalid;
                kind = try msg.string();
            } else try msg.skip(0);
        }
        const end = std.math.add(usize, offset orelse return invalid, size orelse return invalid) catch return invalid;
        layout.segment = @max(layout.segment, end);
        if (!std.mem.startsWith(u8, kind orelse return invalid, "hidden_")) layout.explicit = @max(layout.explicit, end);
    }
    return layout;
}

const Msg = struct {
    remaining: []const u8,
    const Container = enum { map, array };

    fn take(self: *Msg, count: usize) ![]const u8 {
        if (count > self.remaining.len) return invalid;
        const prefix = self.remaining[0..count];
        self.remaining = self.remaining[count..];
        return prefix;
    }

    fn integer(self: *Msg, comptime T: type) !T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .big);
    }

    fn natural(self: *Msg) !usize {
        return switch (try self.integer(u8)) {
            0...127 => |n| n,
            0xcc => try self.integer(u8),
            0xcd => try self.integer(u16),
            0xce => try self.integer(u32),
            0xcf => std.math.cast(usize, try self.integer(u64)) orelse return invalid,
            else => invalid,
        };
    }

    fn container(self: *Msg, comptime which: Container) !usize {
        const tag = try self.integer(u8);
        const fixed = if (which == .map) 0x80 else 0x90;
        const extended = if (which == .map) 0xde else 0xdc;
        if (tag & 0xf0 == fixed) return tag & 0xf;
        if (tag == extended) return try self.integer(u16);
        if (tag == extended + 1) return try self.integer(u32);
        return invalid;
    }

    fn string(self: *Msg) ![]const u8 {
        const count: usize = switch (try self.integer(u8)) {
            0xa0...0xbf => |tag| tag & 0x1f,
            0xd9 => try self.integer(u8),
            0xda => try self.integer(u16),
            0xdb => try self.integer(u32),
            else => return invalid,
        };
        return self.take(count);
    }

    fn skip(self: *Msg, depth: u8) error{InvalidKernelImage}!void {
        if (depth == 32 or self.remaining.len == 0) return invalid;
        return switch (self.remaining[0]) {
            0x80...0x8f, 0xde, 0xdf => {
                const count = try self.container(.map);
                for (0..count) |_| {
                    try self.skip(depth + 1);
                    try self.skip(depth + 1);
                }
            },
            0x90...0x9f, 0xdc, 0xdd => {
                const count = try self.container(.array);
                for (0..count) |_| try self.skip(depth + 1);
            },
            0xa0...0xbf, 0xd9...0xdb => {
                _ = try self.string();
            },
            else => {
                const tag = try self.integer(u8);
                const count: usize = switch (tag) {
                    0...0x7f, 0xe0...0xff, 0xc0, 0xc2, 0xc3 => 0,
                    0xcc, 0xd0 => 1,
                    0xcd, 0xd1, 0xd4 => 2,
                    0xd5 => 3,
                    0xca, 0xce, 0xd2 => 4,
                    0xd6 => 5,
                    0xcb, 0xcf, 0xd3 => 8,
                    0xd7 => 9,
                    0xd8 => 17,
                    0xc4 => try self.integer(u8),
                    0xc5 => try self.integer(u16),
                    0xc6 => try self.integer(u32),
                    0xc7 => @as(usize, try self.integer(u8)) + 1,
                    0xc8 => @as(usize, try self.integer(u16)) + 1,
                    0xc9 => std.math.add(usize, try self.integer(u32), 1) catch return invalid,
                    else => return invalid,
                };
                _ = try self.take(count);
            },
        };
    }
};

test "HIP discovery and initialization without an SDK" {
    const clock: pal.Clock = .{ .now_ns_fn = struct {
        fn now(_: ?*anyopaque) u64 {
            return 0;
        }
    }.now };
    if (!common.supported) {
        try std.testing.expectError(error.DriverUnavailable, deviceCount());
        try std.testing.expectError(error.DriverUnavailable, deviceInfo(0));
        try std.testing.expectError(error.DriverUnavailable, peerAccess(0, 0));
        try std.testing.expectError(error.DriverUnavailable, init(std.testing.allocator, clock));
        return;
    }
    const count = deviceCount() catch |err| if (err == error.DriverUnavailable) return error.SkipZigTest else return err;
    if (count == 0) return error.SkipZigTest;
    const info = try deviceInfo(0);
    try std.testing.expect(std.mem.startsWith(u8, info.architecture(), "gfx"));
    try std.testing.expect(!(try peerAccess(0, 0)));
    const gpu = try init(std.testing.allocator, clock);
    defer gpu.deinit();
    try std.testing.expectEqual(info.capabilities, try gpu.queryCaps());
    const buffer = try gpu.allocBuffer(8, .device_local);
    defer gpu.freeBuffer(buffer);
    try gpu.upload(buffer, 4, &.{ 12, 34, 56, 78 });
    var result: [4]u8 = undefined;
    try gpu.download(buffer, 4, &result);
    try std.testing.expectEqualSlices(u8, &.{ 12, 34, 56, 78 }, &result);
}

const sample_metadata = "\x82\xaeamdhsa.version\x92\x01\x02\xaeamdhsa.kernels\x91\x83" ++
    "\xa5.name\xaa" ++ "write_word" ++ "\xb5.kernarg_segment_size\x18\xa5.args\x93" ++
    "\x83\xa7.offset\x00\xa5.size\x08\xab.value_kind\xadglobal_buffer" ++
    "\x83\xa7.offset\x08\xa5.size\x04\xab.value_kind\xa8by_value" ++
    "\x83\xa7.offset\x10\xa5.size\x08\xab.value_kind\xb6hidden_global_offset_x";

test "HSACO argument extent separates explicit arguments from hidden ROCm arguments" {
    try std.testing.expectEqual(Layout{ .explicit = 12, .segment = 24 }, try kernelLayout(sample_metadata, "write_word"));
    try std.testing.expectError(error.KernelEntryNotFound, kernelLayout(sample_metadata, "missing"));
    for (0..sample_metadata.len) |end|
        try std.testing.expectError(error.InvalidKernelImage, kernelLayout(sample_metadata[0..end], "write_word"));
    var bad = sample_metadata.*;
    const offset = std.mem.indexOf(u8, &bad, "\xa7.offset\x10").? + "\xa7.offset".len;
    bad[offset] = 100; // Argument offset cannot run beyond its declared segment.
    try std.testing.expectError(error.InvalidKernelImage, kernelLayout(&bad, "write_word"));
}

test "HSACO file bounds and AMDGPU note selection are checked before the driver call" {
    const phoff = 64;
    const shoff = phoff + 56;
    const note_section = shoff + 64;
    const note_offset = note_section + 64;
    const metadata_offset = note_offset + 20;
    const tail = comptime std.mem.alignForward(usize, sample_metadata.len, 4);
    var elf: [metadata_offset + tail]u8 = @splat(0);
    @memcpy(elf[0..8], "\x7fELF\x02\x01\x01\x40");
    std.mem.writeInt(u16, elf[16..18], 3, .little);
    std.mem.writeInt(u16, elf[18..20], 224, .little);
    std.mem.writeInt(u32, elf[20..24], 1, .little);
    std.mem.writeInt(u64, elf[32..40], phoff, .little);
    std.mem.writeInt(u64, elf[40..48], shoff, .little);
    std.mem.writeInt(u16, elf[52..54], 64, .little);
    std.mem.writeInt(u16, elf[54..56], 56, .little);
    std.mem.writeInt(u16, elf[56..58], 1, .little);
    std.mem.writeInt(u16, elf[58..60], 64, .little);
    std.mem.writeInt(u16, elf[60..62], 2, .little);
    std.mem.writeInt(u32, elf[note_section + 4 ..][0..4], 7, .little);
    std.mem.writeInt(u64, elf[note_section + 24 ..][0..8], note_offset, .little);
    std.mem.writeInt(u64, elf[note_section + 32 ..][0..8], 20 + tail, .little);
    std.mem.writeInt(u32, elf[note_offset..][0..4], 7, .little);
    std.mem.writeInt(u32, elf[note_offset + 4 ..][0..4], sample_metadata.len, .little);
    std.mem.writeInt(u32, elf[note_offset + 8 ..][0..4], 32, .little);
    @memcpy(elf[note_offset + 12 ..][0..7], "AMDGPU\x00");
    @memcpy(elf[metadata_offset..][0..sample_metadata.len], sample_metadata);
    try std.testing.expectEqualSlices(u8, sample_metadata, try hsacoMetadata(&elf));
    try std.testing.expectError(error.InvalidKernelImage, hsacoMetadata(elf[0 .. elf.len - 1]));
    std.mem.writeInt(u64, elf[phoff + 8 ..][0..8], std.math.maxInt(u64), .little);
    try std.testing.expectError(error.InvalidKernelImage, hsacoMetadata(&elf));
}
