//! Standalone NVIDIA CUDA Driver HAL (no SDK or link-time CUDA). Use `deviceCount`
//! and `deviceInfo` to enumerate driver ordinals, `peerAccess` for a directed
//! peer query, and `init` (ordinal 0) or `initDevice` to obtain a HAL Device.
//! Link libc on Linux. On Windows the NVIDIA DLL is loaded from System32.
//!
//! The returned Device is owned, not independently copyable. Serialize calls
//! on each Device and deinit once. Buffer/kernel IDs are local to it. Only
//! `device_local` allocations are supported; uploads/downloads accept host
//! slices. P2P queries do not enable peer access, import, or export memory.
//!
//! Supply trusted PTX (`.ptx_source`) for the target; input slices are borrowed
//! only during compilation. The shader ABI is a packed little-endian sequence
//! of 64-bit device addresses (buffer order, plus byte offsets), followed by
//! `push_constants` verbatim. Include native inter-argument padding; the
//! HAL caps this block at 32 KiB and the driver may impose a lower limit.
//! `grid` counts blocks; `block` counts threads per block.
//! One stream orders all dispatches regardless of `barrier_before`. Submit is
//! synchronous, times the stream with driver events, and has no graph hooks.
const std = @import("std");
const builtin = @import("builtin");
const caps = @import("../core/caps.zig");
const hal = @import("device.zig");
const pal = @import("../pal/pal.zig");

const Backend = Standalone(Driver);

pub const deviceCount = Backend.deviceCount;
pub const deviceInfo = Backend.deviceInfo;
pub const peerAccess = Backend.peerAccess;
pub const initDevice = Backend.initDevice;

pub fn init(allocator: std.mem.Allocator, clock: pal.Clock) !hal.Device {
    return initDevice(allocator, clock, 0);
}

/// The un-hashed architecture and driver values that accompany DeviceCaps.
pub const DeviceInfo = struct {
    arch: [256]u8 = @splat(0),
    compute_capability: ?struct { major: u32, minor: u32 } = null,
    driver_version: u32,
    max_grid: [3]u32,
    max_block: [3]u32,
    capabilities: caps.DeviceCaps,

    pub fn architecture(self: *const DeviceInfo) []const u8 {
        return std.mem.sliceTo(&self.arch, 0);
    }
};

const cuda_cc: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .winapi else .c;
const Driver = struct {
    pub const name = caps.BackendKind.cuda_ptx;
    const DevPtr = u64; // CUdeviceptr on the supported 64-bit hosts.
    const Token = void;
    const status = c_int;
    const Api = struct {
        cuInit: *const fn (c_uint) callconv(cuda_cc) status,
        cuDeviceGetCount: *const fn (*c_int) callconv(cuda_cc) status,
        cuDeviceGet: *const fn (*c_int, c_int) callconv(cuda_cc) status,
        cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(cuda_cc) status,
        cuDeviceTotalMem_v2: *const fn (*usize, c_int) callconv(cuda_cc) status,
        cuDeviceCanAccessPeer: *const fn (*c_int, c_int, c_int) callconv(cuda_cc) status,
        cuDriverGetVersion: *const fn (*c_int) callconv(cuda_cc) status,
        cuCtxCreate_v2: *const fn (*Handle, c_uint, c_int) callconv(cuda_cc) status,
        cuCtxDestroy_v2: *const fn (Handle) callconv(cuda_cc) status,
        cuCtxPushCurrent_v2: *const fn (Handle) callconv(cuda_cc) status,
        cuCtxPopCurrent_v2: *const fn (*Handle) callconv(cuda_cc) status,
        cuMemcpyHtoD_v2: *const fn (DevPtr, [*]const u8, usize) callconv(cuda_cc) status,
        cuMemcpyDtoH_v2: *const fn ([*]u8, DevPtr, usize) callconv(cuda_cc) status,
        cuModuleLoadDataEx: *const fn (*Handle, *const anyopaque, c_uint, ?[*]c_int, ?[*]?*anyopaque) callconv(cuda_cc) status,
    };
    const ParamInfo = *const fn (Handle, usize, *usize, *usize) callconv(cuda_cc) status;

    lib: Library,
    api: Api,
    core: CoreApi(DevPtr, cuda_cc),
    param_info: ?ParamInfo,
    context: Handle = undefined,

    fn open() !Driver {
        var lib = try openLibrary("libcuda.so.1", "nvcuda.dll", true);
        errdefer lib.close();
        const api = try loadSymbols(Api, &lib);
        const result = api.cuInit(0);
        if (result != 0 and result != 100) return if (result == 2) error.OutOfMemory else error.DriverUnavailable;
        return .{
            .lib = lib,
            .api = api,
            .core = try loadCore(DevPtr, cuda_cc, &lib, .{
                .alloc = "cuMemAlloc_v2",
                .free = "cuMemFree_v2",
                .get_function = "cuModuleGetFunction",
                .unload = "cuModuleUnload",
                .launch = "cuLaunchKernel",
                .stream_create = "cuStreamCreate",
                .stream_sync = "cuStreamSynchronize",
                .stream_destroy = "cuStreamDestroy_v2",
                .event_create = "cuEventCreate",
                .event_destroy = "cuEventDestroy_v2",
                .event_record = "cuEventRecord",
                .event_time = "cuEventElapsedTime",
            }),
            // Optional on older drivers; their packed argument API still takes
            // an explicit byte length.
            .param_info = lib.lookup(ParamInfo, "cuFuncGetParamInfo"),
        };
    }

    fn check(result: c_int) !void {
        return switch (result) {
            0 => {},
            2 => error.OutOfMemory,
            100 => error.NoDevice,
            101 => error.InvalidDevice,
            200, 209, 218, 222 => error.InvalidKernelImage,
            500 => error.KernelEntryNotFound,
            else => error.CudaDriverFailure,
        };
    }

    fn count(self: *const Driver) !u32 {
        var total: c_int = 0;
        const status_code = self.api.cuDeviceGetCount(&total);
        if (status_code == 100) return 0;
        try check(status_code);
        return unsigned(total);
    }

    fn device(self: *const Driver, ordinal: u32) !c_int {
        var value: c_int = 0;
        try check(self.api.cuDeviceGet(&value, std.math.cast(c_int, ordinal) orelse return error.InvalidDevice));
        return value;
    }

    fn peer(self: *const Driver, src: u32, dst: u32) !bool {
        const from = try self.device(src);
        const to = try self.device(dst);
        if (src == dst) return false;
        var accessible: c_int = 0;
        try check(self.api.cuDeviceCanAccessPeer(&accessible, from, to));
        return accessible != 0;
    }

    fn attribute(self: *const Driver, dev: c_int, attr: c_int) !u32 {
        var value: c_int = 0;
        try check(self.api.cuDeviceGetAttribute(&value, attr, dev));
        return unsigned(value);
    }

    fn info(self: *const Driver, ordinal: u32) !DeviceInfo {
        const dev = try self.device(ordinal);
        var version: c_int = 0;
        var total: usize = 0;
        try check(self.api.cuDriverGetVersion(&version));
        try check(self.api.cuDeviceTotalMem_v2(&total, dev));
        const major = try self.attribute(dev, 75); // COMPUTE_CAPABILITY_MAJOR
        const minor = try self.attribute(dev, 76); // COMPUTE_CAPABILITY_MINOR
        var result: DeviceInfo = .{
            .compute_capability = .{ .major = major, .minor = minor },
            .driver_version = try unsigned(version),
            .max_grid = .{ try self.attribute(dev, 5), try self.attribute(dev, 6), try self.attribute(dev, 7) },
            .max_block = .{ try self.attribute(dev, 2), try self.attribute(dev, 3), try self.attribute(dev, 4) },
            .capabilities = undefined,
        };
        _ = try std.fmt.bufPrint(&result.arch, "sm_{d}{d}", .{ major, minor });
        const sm = @as(u64, major) * 10 + minor;
        const warp = try self.attribute(dev, 10); // WARP_SIZE
        result.capabilities = makeCaps(name, ordinal, &result, .{
            .compute_units = try self.attribute(dev, 16), // MULTIPROCESSOR_COUNT
            .warp_size = warp,
            .max_threads = try self.attribute(dev, 1), // MAX_THREADS_PER_BLOCK
            .shared_mem = try self.attribute(dev, 8), // MAX_SHARED_MEMORY_PER_BLOCK (non-opt-in)
            .vram = total,
            .integrated = try self.attribute(dev, 18) != 0, // INTEGRATED, not unified addressing
            .subgroups = warp > 1 and sm >= 30, // Warp shuffle, vote, and ballot.
            .fp16 = .init(sm >= 53, .queried),
            .bf16 = .init(sm >= 80, .queried),
            .int_dot4 = .init(sm >= 61, .queried),
            .fp8 = .init(sm >= 89, .queried),
            // Hardware on these documented Blackwell targets, not a promise
            // that a generic `sm_*` PTX target enables the instructions.
            .fp4 = .init(sm == 100 or sm == 103 or sm == 120 or sm == 121, .queried),
        });
        return result;
    }

    fn activate(self: *Driver, ordinal: u32) !void {
        try check(self.api.cuCtxCreate_v2(&self.context, 0, try self.device(ordinal)));
        errdefer _ = self.api.cuCtxDestroy_v2(self.context);
        try self.leave({}); // Detach the newly created context from this thread.
    }

    fn deactivate(self: *Driver) void {
        _ = self.api.cuCtxDestroy_v2(self.context);
    }

    fn enter(self: *const Driver) !void {
        try check(self.api.cuCtxPushCurrent_v2(self.context));
    }

    fn leave(self: *const Driver, _: void) !void {
        var popped: Handle = undefined;
        try check(self.api.cuCtxPopCurrent_v2(&popped));
    }

    fn upload(self: *const Driver, ptr: DevPtr, src: []const u8) !void {
        try check(self.api.cuMemcpyHtoD_v2(ptr, src.ptr, src.len));
        // Pageable host memory may have only reached the driver's staging
        // buffer on return. Our nonblocking stream does not order against it.
        try check(self.core.stream_sync(null));
    }

    fn download(self: *const Driver, ptr: DevPtr, dst: []u8) !void {
        try check(self.api.cuMemcpyDtoH_v2(dst.ptr, ptr, dst.len));
    }

    fn loadKernel(self: *const Driver, allocator: std.mem.Allocator, source: hal.KernelSource) !Kernel {
        const ptx = switch (source) {
            .ptx_source => |text| text,
            else => return error.UnsupportedKernelSource,
        };
        const entry = try cString(allocator, ptx.entry);
        defer allocator.free(entry);
        const text = try cString(allocator, ptx.source);
        defer allocator.free(text);
        var module: Handle = undefined;
        try check(self.api.cuModuleLoadDataEx(&module, @ptrCast(text.ptr), 0, null, null));
        errdefer _ = self.core.unload(module);
        var function: Handle = undefined;
        try check(self.core.get_function(&function, module, entry.ptr));
        return .{
            .module = module,
            .function = function,
            .parameter_bytes = if (self.param_info) |query| try parameterBytes(query, function) else null,
        };
    }

    fn parameterBytes(query: ParamInfo, function: Handle) !usize {
        var end: usize = 0;
        var index: usize = 0;
        while (true) : (index += 1) {
            var offset: usize = 0;
            var size: usize = 0;
            const status_code = query(function, index, &offset, &size);
            if (status_code == 1) return end; // CUDA_ERROR_INVALID_VALUE: index out of range.
            try check(status_code);
            if (size == 0 or offset < end or offset > max_arguments or size > max_arguments - offset)
                return error.InvalidKernelImage;
            end = offset + size;
        }
    }

    const extra_end: ?*anyopaque = null; // CU_LAUNCH_PARAM_END
    const limit_global_size = false;
};

// Internal implementation shared with hip.zig. Linux std.DynLib needs the
// libc loader for vendor DSOs. Zig 0.17.1's std.DynLib has no Windows backend;
// use the OS loader there, with an explicit safe search policy.
pub const supported = (builtin.os.tag == .windows or
    (builtin.os.tag == .linux and builtin.link_libc and !(builtin.abi == .musl and builtin.link_mode == .static))) and
    @sizeOf(usize) == 8 and builtin.cpu.arch.endian() == .little;

pub const Library = if (builtin.os.tag == .windows) WindowsLibrary else std.DynLib;
const WindowsLibrary = struct {
    const windows = std.os.windows;
    const FarProc = *const fn () callconv(.winapi) isize;
    handle: windows.HANDLE,

    extern "kernel32" fn LoadLibraryExW([*:0]const u16, ?windows.HANDLE, u32) callconv(.winapi) ?windows.HANDLE;
    extern "kernel32" fn GetProcAddress(windows.HANDLE, [*:0]const u8) callconv(.winapi) ?FarProc;
    extern "kernel32" fn FreeLibrary(windows.HANDLE) callconv(.winapi) windows.BOOL;

    fn open(comptime dll: []const u8, comptime system_only: bool) !WindowsLibrary {
        const search_flags = if (system_only) 0x800 else 0x1000; // SYSTEM32 or DEFAULT_DIRS
        const handle = LoadLibraryExW(std.unicode.utf8ToUtf16LeStringLiteral(dll), null, search_flags) orelse
            return error.DriverUnavailable;
        return .{ .handle = handle };
    }

    pub fn lookup(self: *WindowsLibrary, comptime T: type, symbol: [:0]const u8) ?T {
        return @ptrCast(GetProcAddress(self.handle, symbol));
    }

    pub fn close(self: *WindowsLibrary) void {
        _ = FreeLibrary(self.handle);
    }
};

pub fn openLibrary(comptime so: []const u8, comptime dll: []const u8, comptime system_only: bool) !Library {
    if (!supported) return error.DriverUnavailable;
    if (builtin.os.tag == .windows) return WindowsLibrary.open(dll, system_only);
    return std.DynLib.open(so) catch error.DriverUnavailable;
}

pub fn loadSymbols(comptime Api: type, lib: *Library) !Api {
    var result: Api = undefined;
    inline for (@typeInfo(Api).@"struct".field_names) |name|
        @field(result, name) = lib.lookup(@FieldType(Api, name), name) orelse return error.DriverUnavailable;
    return result;
}

pub const Handle = *opaque {};
pub const Kernel = struct {
    module: Handle,
    function: Handle,
    parameter_bytes: ?usize = null,
    segment_bytes: usize = 0,
    // ROCm can keep pointers into the original image as part of the module.
    image: ?[]align(8) u8 = null,
};
pub const max_arguments = 32 * 1024;

pub fn CoreApi(comptime Ptr: type, comptime cc: std.builtin.CallingConvention) type {
    return struct {
        alloc: *const fn (*Ptr, usize) callconv(cc) c_int,
        free: *const fn (Ptr) callconv(cc) c_int,
        get_function: *const fn (*Handle, Handle, [*:0]const u8) callconv(cc) c_int,
        unload: *const fn (Handle) callconv(cc) c_int,
        launch: *const fn (Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, ?[*]*anyopaque, ?[*]?*anyopaque) callconv(cc) c_int,
        stream_create: *const fn (*Handle, c_uint) callconv(cc) c_int,
        stream_sync: *const fn (?Handle) callconv(cc) c_int,
        stream_destroy: *const fn (Handle) callconv(cc) c_int,
        event_create: *const fn (*Handle, c_uint) callconv(cc) c_int,
        event_destroy: *const fn (Handle) callconv(cc) c_int,
        event_record: *const fn (Handle, Handle) callconv(cc) c_int,
        event_time: *const fn (*f32, Handle, Handle) callconv(cc) c_int,
    };
}

pub fn loadCore(comptime Ptr: type, comptime cc: std.builtin.CallingConvention, lib: *Library, comptime names: anytype) !CoreApi(Ptr, cc) {
    const Api = CoreApi(Ptr, cc);
    var result: Api = undefined;
    inline for (@typeInfo(Api).@"struct".field_names) |name|
        @field(result, name) = lib.lookup(@FieldType(Api, name), @field(names, name)) orelse return error.DriverUnavailable;
    return result;
}

pub fn unsigned(value: c_int) !u32 {
    return std.math.cast(u32, value) orelse error.InvalidDriverValue;
}

pub fn cString(allocator: std.mem.Allocator, bytes: []const u8) ![:0]u8 {
    if (bytes.len == 0 or std.mem.indexOfScalar(u8, bytes, 0) != null) return error.InvalidKernelSource;
    return allocator.dupeSentinel(u8, bytes, 0);
}

pub const StaticCaps = struct {
    compute_units: u32,
    warp_size: u32,
    max_threads: u32,
    shared_mem: u32,
    vram: u64,
    integrated: bool,
    subgroups: bool,
    // These are derived from documented architecture support, not benchmark
    // results. Do not infer native feature support for unknown targets.
    fp16: caps.Tracked(bool),
    bf16: caps.Tracked(bool),
    int_dot4: caps.Tracked(bool),
    fp8: caps.Tracked(bool),
    fp4: caps.Tracked(bool),
};

pub fn makeCaps(kind: caps.BackendKind, ordinal: u32, info: *const DeviceInfo, raw: StaticCaps) caps.DeviceCaps {
    // DeviceCaps has no Unknown provenance. A pinned zero means unavailable,
    // not a measurement, on these standalone (unprobed) backends.
    const unmeasured: caps.Tracked(f64) = .init(0, .pinned);
    return .{
        .fingerprint = .{
            .backend = kind,
            .device_index = ordinal,
            .arch_hash = std.hash.Wyhash.hash(0, info.architecture()),
            .driver_hash = info.driver_version,
            .compiler_hash = if (kind == .cuda_ptx) info.driver_version else 0, // No HIP compiler here.
        },
        .compute_units = .init(raw.compute_units, .queried),
        .warp_size = .init(raw.warp_size, .queried),
        .max_workgroup_threads = .init(raw.max_threads, .queried),
        .shared_mem_bytes = .init(raw.shared_mem, .queried),
        .vram_bytes = .init(raw.vram, .queried),
        .unified_memory = .init(raw.integrated, .queried),
        .supports_fp16 = raw.fp16,
        .supports_bf16 = raw.bf16,
        .supports_int_dot4 = raw.int_dot4,
        .supports_hw_fp8 = raw.fp8,
        .supports_hw_fp4 = raw.fp4,
        .supports_subgroups = .init(raw.subgroups, .queried),
        .supports_external_mem_p2p = .init(false, .queried), // No external memory API in this HAL.
        .dram_bw_gbs = unmeasured,
        .l2_bw_gbs = unmeasured,
        .shared_bw_gbs = unmeasured,
        .launch_overhead_us = unmeasured,
        .graph_launch_overhead_us = unmeasured,
        .fp16_tflops = unmeasured,
    };
}

pub fn Standalone(comptime D: type) type {
    return struct {
        const State = @This();
        const Buffer = struct { address: D.DevPtr, bytes: usize };
        allocator: std.mem.Allocator,
        clock: pal.Clock,
        driver: D,
        info: DeviceInfo,
        stream: Handle,
        start_event: Handle,
        stop_event: Handle,
        buffers: std.AutoHashMapUnmanaged(hal.BufferId, Buffer) = .empty,
        kernels: std.AutoHashMapUnmanaged(hal.KernelId, Kernel) = .empty,
        next_id: u64 = 1,
        poisoned: bool = false,

        pub fn deviceCount() !u32 {
            if (!supported) return error.DriverUnavailable;
            var driver = try D.open();
            defer driver.lib.close();
            return driver.count();
        }

        pub fn deviceInfo(ordinal: u32) !DeviceInfo {
            if (!supported) return error.DriverUnavailable;
            var driver = try D.open();
            defer driver.lib.close();
            try validOrdinal(&driver, ordinal);
            return driver.info(ordinal);
        }

        pub fn peerAccess(src: u32, dst: u32) !bool {
            if (!supported) return error.DriverUnavailable;
            var driver = try D.open();
            defer driver.lib.close();
            try validOrdinal(&driver, src);
            try validOrdinal(&driver, dst);
            return driver.peer(src, dst);
        }

        fn validOrdinal(driver: *const D, ordinal: u32) !void {
            const count = try driver.count();
            if (count == 0) return error.NoDevice;
            if (ordinal >= count) return error.InvalidDevice;
        }

        pub fn initDevice(allocator: std.mem.Allocator, clock: pal.Clock, ordinal: u32) !hal.Device {
            if (!supported) return error.DriverUnavailable;
            var driver = try D.open();
            errdefer driver.lib.close();
            return start(allocator, clock, &driver, ordinal);
        }

        // On success the State inherits the driver/library lifetime.
        fn start(allocator: std.mem.Allocator, clock: pal.Clock, driver: *D, ordinal: u32) !hal.Device {
            try validOrdinal(driver, ordinal);
            const info = try driver.info(ordinal);
            const self = try allocator.create(State);
            errdefer allocator.destroy(self);
            try driver.activate(ordinal);
            errdefer driver.deactivate();
            const token = try driver.enter();
            var restore = true;
            defer if (restore) driver.leave(token) catch {};
            var stream: Handle = undefined;
            try D.check(driver.core.stream_create(&stream, 1)); // Nonblocking, in order.
            errdefer _ = driver.core.stream_destroy(stream);
            var start_event: Handle = undefined;
            try D.check(driver.core.event_create(&start_event, 0));
            errdefer _ = driver.core.event_destroy(start_event);
            var stop_event: Handle = undefined;
            try D.check(driver.core.event_create(&stop_event, 0));
            errdefer _ = driver.core.event_destroy(stop_event);
            try driver.leave(token);
            restore = false;
            self.* = .{ .allocator = allocator, .clock = clock, .driver = driver.*, .info = info, .stream = stream, .start_event = start_event, .stop_event = stop_event };
            return .{ .ctx = self, .vtable = &vtable };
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

        fn of(ctx: *anyopaque) *State {
            return @ptrCast(@alignCast(ctx));
        }

        fn kind(_: *anyopaque) caps.BackendKind {
            return D.name;
        }

        fn queryCaps(ctx: *anyopaque) !caps.DeviceCaps {
            return of(ctx).info.capabilities;
        }

        fn healthy(self: *State) !void {
            if (self.poisoned) return error.DeviceLost;
        }

        fn restoreDevice(self: *State, token: D.Token) void {
            self.driver.leave(token) catch {
                self.poisoned = true;
            };
        }

        fn newId(self: *State) !u64 {
            const id = self.next_id;
            self.next_id = std.math.add(u64, id, 1) catch return error.ResourceIdExhausted;
            return id;
        }

        fn allocBuffer(ctx: *anyopaque, bytes: u64, usage: hal.MemoryUsage) !hal.BufferId {
            const self = of(ctx);
            try self.healthy();
            if (usage != .device_local) return error.UnsupportedMemoryUsage;
            const size = std.math.cast(usize, bytes) orelse return error.InvalidBufferSize;
            if (size == 0) return error.InvalidBufferSize;
            try self.buffers.ensureUnusedCapacity(self.allocator, 1);
            const id = try self.newId();
            const token = try self.driver.enter();
            defer self.restoreDevice(token);
            var ptr: D.DevPtr = undefined;
            try D.check(self.driver.core.alloc(&ptr, size));
            self.buffers.putAssumeCapacityNoClobber(id, .{ .address = ptr, .bytes = size });
            return id;
        }

        fn freeBuffer(ctx: *anyopaque, id: hal.BufferId) void {
            const self = of(ctx);
            if (self.poisoned) return;
            const buffer = self.buffers.get(id) orelse return;
            const token = self.driver.enter() catch return;
            defer self.restoreDevice(token);
            D.check(self.driver.core.free(buffer.address)) catch return;
            _ = self.buffers.remove(id);
        }

        fn checkedBuffer(self: *const State, id: hal.BufferId, offset: u64, bytes: usize) !Buffer {
            const buffer = self.buffers.get(id) orelse return error.InvalidBuffer;
            if (offset > buffer.bytes or bytes > buffer.bytes - offset) return error.OffsetOutOfBounds;
            return buffer;
        }

        fn address(ptr: D.DevPtr) u64 {
            return if (@typeInfo(D.DevPtr) == .pointer) @intFromPtr(ptr) else ptr;
        }

        fn displaced(buffer: Buffer, offset: u64) !u64 {
            return std.math.add(u64, address(buffer.address), offset) catch error.OffsetOutOfBounds;
        }

        fn nativeAddress(value: u64) D.DevPtr {
            return if (@typeInfo(D.DevPtr) == .pointer) @ptrFromInt(@as(usize, @intCast(value))) else value;
        }

        fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, src: []const u8) !void {
            const self = of(ctx);
            try self.healthy();
            const buffer = try self.checkedBuffer(id, offset, src.len);
            if (src.len == 0) return;
            const token = try self.driver.enter();
            defer self.restoreDevice(token);
            const ptr = nativeAddress(try displaced(buffer, offset));
            self.driver.upload(ptr, src) catch |err| {
                D.check(self.driver.core.stream_sync(null)) catch {
                    self.poisoned = true;
                };
                return err;
            };
        }

        fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, dst: []u8) !void {
            const self = of(ctx);
            try self.healthy();
            const buffer = try self.checkedBuffer(id, offset, dst.len);
            if (dst.len == 0) return;
            const token = try self.driver.enter();
            defer self.restoreDevice(token);
            try self.driver.download(nativeAddress(try displaced(buffer, offset)), dst);
        }

        fn compileKernel(ctx: *anyopaque, source: hal.KernelSource) !hal.KernelId {
            const self = of(ctx);
            try self.healthy();
            try self.kernels.ensureUnusedCapacity(self.allocator, 1);
            const id = try self.newId();
            const token = try self.driver.enter();
            defer self.restoreDevice(token);
            const kernel = try self.driver.loadKernel(self.allocator, source);
            self.kernels.putAssumeCapacityNoClobber(id, kernel);
            return id;
        }

        fn destroyKernel(ctx: *anyopaque, id: hal.KernelId) void {
            const self = of(ctx);
            if (self.poisoned) return;
            const kernel = self.kernels.get(id) orelse return;
            const token = self.driver.enter() catch return;
            defer self.restoreDevice(token);
            D.check(self.driver.core.unload(kernel.module)) catch return;
            _ = self.kernels.remove(id);
            if (kernel.image) |image| self.allocator.free(image);
        }

        fn checkedLaunch(self: *const State, config: hal.LaunchConfig) !void {
            var threads: u128 = 1;
            for (config.grid, config.block, self.info.max_grid, self.info.max_block) |grid, block, max_grid, max_block| {
                if (grid == 0 or grid > max_grid or block == 0 or block > max_block) return error.InvalidLaunchDimensions;
                if (D.limit_global_size and @as(u64, grid) * block > std.math.maxInt(u32)) return error.InvalidLaunchDimensions;
                threads *= block;
            }
            if (threads > self.info.capabilities.max_workgroup_threads.value) return error.InvalidLaunchDimensions;
            if (config.shared_mem_bytes > self.info.capabilities.shared_mem_bytes.value) return error.InvalidSharedMemorySize;
        }

        fn offsetOf(desc: hal.DispatchDesc, index: usize) u64 {
            return if (desc.offsets.len == 0) 0 else desc.offsets[index];
        }

        fn argumentBytes(desc: hal.DispatchDesc) !usize {
            if (desc.buffers.len > max_arguments / @sizeOf(u64)) return error.KernelArgumentsTooLarge;
            const prefix = desc.buffers.len * @sizeOf(u64);
            if (desc.push_constants.len > max_arguments - prefix) return error.KernelArgumentsTooLarge;
            return prefix + desc.push_constants.len;
        }

        fn checkedDispatch(self: *const State, desc: hal.DispatchDesc) !usize {
            const kernel = self.kernels.get(desc.kernel) orelse return error.InvalidKernel;
            try self.checkedLaunch(desc.launch);
            if (desc.offsets.len != 0 and desc.offsets.len != desc.buffers.len) return error.InvalidBufferOffsets;
            const bytes = try argumentBytes(desc);
            if (kernel.parameter_bytes) |expected| if (bytes != expected) return error.InvalidKernelArguments;
            for (desc.buffers, 0..) |id, index| {
                const offset = offsetOf(desc, index);
                const buffer = try self.checkedBuffer(id, offset, 1);
                _ = try displaced(buffer, offset);
            }
            return @max(bytes, kernel.segment_bytes);
        }

        fn launch(self: *const State, desc: hal.DispatchDesc, scratch: []u8) !void {
            const kernel = self.kernels.get(desc.kernel).?;
            var bytes = try argumentBytes(desc);
            if (bytes != 0 or kernel.segment_bytes != 0) @memset(scratch[0..@max(bytes, kernel.segment_bytes)], 0);
            for (desc.buffers, 0..) |id, index| {
                const ptr = try displaced(self.buffers.get(id).?, offsetOf(desc, index));
                std.mem.writeInt(u64, scratch[index * 8 ..][0..8], ptr, .little);
            }
            @memcpy(scratch[desc.buffers.len * 8 ..][0..desc.push_constants.len], desc.push_constants);
            var extra = [_]?*anyopaque{ @ptrFromInt(1), scratch.ptr, @ptrFromInt(2), &bytes, D.extra_end };
            const grid = desc.launch.grid;
            const block = desc.launch.block;
            try D.check(self.driver.core.launch(kernel.function, grid[0], grid[1], grid[2], block[0], block[1], block[2], desc.launch.shared_mem_bytes, self.stream, null, if (bytes != 0) &extra else null));
        }

        fn submitBatch(ctx: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.SubmitTiming {
            const self = of(ctx);
            try self.healthy();
            if (dispatches.len == 0) return .{};
            const host_start = self.clock.nowNs();
            var max_bytes: usize = 0;
            // Resolve every resource and validate before the first launch, so
            // a malformed later dispatch cannot execute an earlier one.
            for (dispatches) |desc| max_bytes = @max(max_bytes, try self.checkedDispatch(desc));
            const scratch = try self.allocator.alignedAlloc(u8, .@"16", max_bytes);
            defer self.allocator.free(scratch);
            const token = try self.driver.enter();
            defer self.restoreDevice(token);
            var pending = true;
            // Even when a later launch or event fails, drain earlier work
            // before returning or allowing user buffers/modules to be freed.
            errdefer if (pending) {
                D.check(self.driver.core.stream_sync(self.stream)) catch {
                    self.poisoned = true;
                };
            };
            try D.check(self.driver.core.event_record(self.start_event, self.stream));
            for (dispatches) |desc| try self.launch(desc, scratch);
            try D.check(self.driver.core.event_record(self.stop_event, self.stream));
            D.check(self.driver.core.stream_sync(self.stream)) catch |err| {
                self.poisoned = true;
                pending = false;
                return err;
            };
            pending = false;
            var ms: f32 = 0;
            try D.check(self.driver.core.event_time(&ms, self.start_event, self.stop_event));
            return .{ .host_ns = self.clock.nowNs() -| host_start, .gpu_ns = try elapsedNs(ms) };
        }

        fn releaseGpu(self: *State) void {
            _ = self.driver.core.stream_sync(self.stream);
            _ = self.driver.core.event_destroy(self.stop_event);
            _ = self.driver.core.event_destroy(self.start_event);
            var kernels = self.kernels.valueIterator();
            while (kernels.next()) |kernel| _ = self.driver.core.unload(kernel.module);
            var buffers = self.buffers.valueIterator();
            while (buffers.next()) |buffer| _ = self.driver.core.free(buffer.address);
            _ = self.driver.core.stream_destroy(self.stream);
        }

        fn deinit(ctx: *anyopaque) void {
            const self = of(ctx);
            if (self.driver.enter()) |token| {
                self.releaseGpu();
                self.restoreDevice(token);
            } else |_| {}
            self.driver.deactivate();
            self.driver.lib.close();
            var kernels = self.kernels.valueIterator();
            while (kernels.next()) |kernel| if (kernel.image) |image| self.allocator.free(image);
            self.kernels.deinit(self.allocator);
            self.buffers.deinit(self.allocator);
            self.allocator.destroy(self);
        }
    };
}

fn elapsedNs(milliseconds: f32) !u64 {
    const ns = @as(f64, milliseconds) * 1_000_000;
    if (!std.math.isFinite(ns) or ns < 0 or ns >= 0x1p64) return error.InvalidEventTiming;
    return @intFromFloat(ns);
}

test "CUDA discovery and initialization without an SDK" {
    const clock: pal.Clock = .{ .now_ns_fn = struct {
        fn now(_: ?*anyopaque) u64 {
            return 0;
        }
    }.now };
    if (!supported) {
        try std.testing.expectError(error.DriverUnavailable, deviceCount());
        try std.testing.expectError(error.DriverUnavailable, deviceInfo(0));
        try std.testing.expectError(error.DriverUnavailable, peerAccess(0, 0));
        try std.testing.expectError(error.DriverUnavailable, init(std.testing.allocator, clock));
        return;
    }
    const count = deviceCount() catch |err| if (err == error.DriverUnavailable) return error.SkipZigTest else return err;
    if (count == 0) return error.SkipZigTest;
    const info = try deviceInfo(0);
    try std.testing.expect(info.compute_capability != null);
    try std.testing.expect(!(try peerAccess(0, 0)));
    try std.testing.expectError(error.InvalidDevice, deviceInfo(count));
    const gpu = try init(std.testing.allocator, clock);
    defer gpu.deinit();
    try std.testing.expectEqual(info.capabilities, try gpu.queryCaps());
    const buffer = try gpu.allocBuffer(8, .device_local);
    defer gpu.freeBuffer(buffer);
    try gpu.upload(buffer, 4, &.{ 0, 0, 0, 0 });
    const kernel = try gpu.compileKernel(.{ .ptx_source = .{ .source = test_ptx, .entry = "write_word" } });
    defer gpu.destroyKernel(kernel);
    _ = try gpu.submitBatch(&.{.{
        .kernel = kernel,
        .buffers = &.{buffer},
        .offsets = &.{4},
        .push_constants = &.{ 42, 0, 0, 0 },
        .launch = .{ .block = .{ 1, 1, 1 } },
    }});
    var result: [4]u8 = undefined;
    try gpu.download(buffer, 4, &result);
    try std.testing.expectEqualSlices(u8, &.{ 42, 0, 0, 0 }, &result);
}

const test_ptx =
    \\.version 6.0
    \\.target sm_30
    \\.address_size 64
    \\.visible .entry write_word(.param .u64 out, .param .u32 value) {
    \\    .reg .b64 %ptr;
    \\    .reg .b32 %word;
    \\    ld.param.u64 %ptr, [out];
    \\    ld.param.u32 %word, [value];
    \\    st.global.u32 [%ptr], %word;
    \\    ret;
    \\}
;

// A narrow FFI stand-in exercises the same Device vtable even on macOS, where
// native loader calls are deliberately not reachable.
const TestDriver = struct {
    pub const name = Driver.name;
    const DevPtr = Driver.DevPtr;
    const Token = void;
    const extra_end = Driver.extra_end;
    const limit_global_size = false;
    const check = Driver.check;
    const Lib = struct {
        fn close(_: *Lib) void {
            reached.closed += 1;
        }
    };
    lib: Lib = .{},
    core: CoreApi(DevPtr, cuda_cc) = .{
        .alloc = alloc,
        .free = free,
        .get_function = getFunction,
        .unload = unload,
        .launch = launch,
        .stream_create = create,
        .stream_sync = sync,
        .stream_destroy = destroy,
        .event_create = create,
        .event_destroy = destroy,
        .event_record = record,
        .event_time = eventTime,
    },
    threadlocal var reached: struct {
        memory: [24]u8 = @splat(0),
        loads: usize = 0,
        launches: usize = 0,
        syncs: usize = 0,
        destroyed: usize = 0,
        closed: usize = 0,
        entered: bool = false,
        fail_launch: bool = false,
        fail_sync: bool = false,
    } = .{};

    fn count(_: *const TestDriver) !u32 {
        return 2;
    }
    fn info(_: *const TestDriver, ordinal: u32) !DeviceInfo {
        var props: DeviceInfo = .{ .driver_version = 1234, .max_grid = @splat(10), .max_block = @splat(8), .capabilities = undefined };
        props.capabilities = makeCaps(name, ordinal, &props, .{
            .compute_units = 4,
            .warp_size = 32,
            .max_threads = 8,
            .shared_mem = 128,
            .vram = 24,
            .integrated = false,
            .subgroups = true,
            .fp16 = .init(true, .queried),
            .bf16 = .init(false, .queried),
            .int_dot4 = .init(false, .queried),
            .fp8 = .init(false, .queried),
            .fp4 = .init(false, .queried),
        });
        return props;
    }
    fn activate(_: *TestDriver, _: u32) !void {}
    fn deactivate(_: *TestDriver) void {}
    fn enter(_: *const TestDriver) !void {
        if (reached.entered) return error.TestContextAlreadyCurrent;
        reached.entered = true;
    }
    fn leave(_: *const TestDriver, _: void) !void {
        if (!reached.entered) return error.TestContextNotCurrent;
        reached.entered = false;
    }
    fn create(out: *Handle, _: c_uint) callconv(cuda_cc) c_int {
        out.* = @ptrFromInt(0x10);
        return if (reached.entered) 0 else 7;
    }
    fn destroy(_: Handle) callconv(cuda_cc) c_int {
        reached.destroyed += 1;
        return if (reached.entered) 0 else 7;
    }
    fn alloc(out: *DevPtr, bytes: usize) callconv(cuda_cc) c_int {
        if (bytes > reached.memory.len) return 2;
        out.* = @intFromPtr(&reached.memory);
        return if (reached.entered) 0 else 7;
    }
    fn free(_: DevPtr) callconv(cuda_cc) c_int {
        reached.destroyed += 1;
        return if (reached.entered) 0 else 7;
    }
    fn upload(_: *const TestDriver, ptr: DevPtr, data: []const u8) !void {
        const dst: [*]u8 = @ptrFromInt(ptr);
        @memcpy(dst[0..data.len], data);
    }
    fn download(_: *const TestDriver, ptr: DevPtr, dst: []u8) !void {
        const data: [*]const u8 = @ptrFromInt(ptr);
        @memcpy(dst, data[0..dst.len]);
    }
    fn moduleLoad(out: *Handle, img: *const anyopaque, option_count: c_uint, options: ?[*]c_int, values: ?[*]?*anyopaque) callconv(cuda_cc) c_int {
        if (option_count != 0 or options != null or values != null) return 1;
        const text: [*:0]const u8 = @ptrCast(img);
        if (!std.mem.eql(u8, std.mem.span(text), test_ptx)) return 200;
        reached.loads += 1;
        return create(out, 0);
    }
    fn getFunction(out: *Handle, _: Handle, entry: [*:0]const u8) callconv(cuda_cc) c_int {
        if (!std.mem.eql(u8, std.mem.span(entry), "write_word")) return 500;
        return create(out, 0);
    }
    fn params(_: Handle, i: usize, offset: *usize, size: *usize) callconv(cuda_cc) c_int {
        if (i > 1) return 1;
        offset.* = i * 8;
        size.* = if (i == 0) 8 else 4;
        return 0;
    }
    const unload = destroy;
    fn loadKernel(self: *const TestDriver, allocator: std.mem.Allocator, source: hal.KernelSource) !Kernel {
        // Reuse the production CUDA module and entry loading path.
        var real: Driver = undefined;
        real.core = self.core;
        real.api.cuModuleLoadDataEx = moduleLoad;
        real.param_info = params;
        return real.loadKernel(allocator, source);
    }
    fn launch(_: Handle, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: Handle, raw: ?[*]*anyopaque, args: ?[*]?*anyopaque) callconv(cuda_cc) c_int {
        if (gx != 2 or gy != 1 or gz != 1 or bx != 4 or by != 1 or bz != 1 or shared != 16 or raw != null) return 7;
        const list = args orelse return 7;
        if (@intFromPtr(list[0]) != 1 or @intFromPtr(list[2]) != 2 or list[4] != null) return 7;
        const size: *const usize = @ptrCast(@alignCast(list[3] orelse return 7));
        if (size.* != 12) return 7;
        const data: [*]const u8 = @ptrCast(list[1] orelse return 7);
        const ptr = std.mem.readInt(u64, data[0..8], .little);
        if (ptr != @intFromPtr(&reached.memory) + 4) return 7;
        reached.launches += 1;
        if (reached.fail_launch and reached.launches == 2) return 7;
        @memcpy(reached.memory[4..8], data[8..12]);
        return 0;
    }
    fn sync(_: ?Handle) callconv(cuda_cc) c_int {
        reached.syncs += 1;
        return if (reached.fail_sync) 7 else 0;
    }
    fn record(_: Handle, _: Handle) callconv(cuda_cc) c_int {
        return if (reached.entered) 0 else 7;
    }
    fn eventTime(ms: *f32, _: Handle, _: Handle) callconv(cuda_cc) c_int {
        ms.* = 1.25;
        return 0;
    }
    fn now(_: ?*anyopaque) u64 {
        return reached.syncs * 10;
    }
};

test "CUDA vtable packs launch addresses, reports timing, and releases owned resources" {
    const a = std.testing.allocator;
    const expect = std.testing.expect;
    const eq = std.testing.expectEqual;
    const expectError = std.testing.expectError;
    TestDriver.reached = .{};
    var driver: TestDriver = .{};
    const gpu = try Standalone(TestDriver).start(a, .{ .now_ns_fn = TestDriver.now }, &driver, 1);
    {
        defer gpu.deinit();
        try eq(.cuda_ptx, gpu.kind());
        try eq(1, (try gpu.queryCaps()).fingerprint.device_index);
        try eq(null, try gpu.prepareBatch(&.{}));
        try expectError(error.InvalidBufferSize, gpu.allocBuffer(0, .device_local));
        try expectError(error.UnsupportedMemoryUsage, gpu.allocBuffer(8, .external_p2p));
        const buffer = try gpu.allocBuffer(8, .device_local);
        try expectError(error.OffsetOutOfBounds, gpu.upload(buffer, 7, &.{ 1, 2 }));
        try gpu.upload(buffer, 4, &.{ 4, 3, 2, 1 });
        var bytes: [4]u8 = undefined;
        try gpu.download(buffer, 4, &bytes);
        try eq([4]u8{ 4, 3, 2, 1 }, bytes);
        try expectError(error.UnsupportedKernelSource, gpu.compileKernel(.{ .amdgcn_elf = .{ .bytes = "not PTX", .entry = "write_word" } }));
        try expectError(error.InvalidKernelSource, gpu.compileKernel(.{ .ptx_source = .{ .source = "nul\x00embedded", .entry = "write_word" } }));
        const kernel = try gpu.compileKernel(.{ .ptx_source = .{ .source = test_ptx, .entry = "write_word" } });
        const good: hal.DispatchDesc = .{
            .kernel = kernel,
            .buffers = &.{buffer},
            .offsets = &.{4},
            .push_constants = &.{ 27, 8, 9, 10 },
            .launch = .{ .grid = .{ 2, 1, 1 }, .block = .{ 4, 1, 1 }, .shared_mem_bytes = 16 },
        };
        var bad = good;
        bad.offsets = &.{8};
        try expectError(error.OffsetOutOfBounds, gpu.submitBatch(&.{ good, bad }));
        bad = good;
        bad.push_constants = &.{};
        try expectError(error.InvalidKernelArguments, gpu.submitBatch(&.{bad}));
        bad = good;
        bad.launch.block = .{ 4, 4, 1 };
        try expectError(error.InvalidLaunchDimensions, gpu.submitBatch(&.{bad}));
        try eq(0, TestDriver.reached.launches);
        const timing = try gpu.submitBatch(&.{good});
        try eq(1_250_000, timing.gpu_ns);
        try eq(10, timing.host_ns);
        try gpu.download(buffer, 4, &bytes);
        try eq([4]u8{ 27, 8, 9, 10 }, bytes);
        gpu.destroyKernel(kernel);
        try expectError(error.InvalidKernel, gpu.submitBatch(&.{good}));
        gpu.freeBuffer(buffer);
        try expectError(error.InvalidBuffer, gpu.download(buffer, 0, &bytes));
        try eq(1, TestDriver.reached.loads);
        try expect(!TestDriver.reached.entered);
    }
    try eq(5, TestDriver.reached.destroyed); // Two events, stream, module, buffer.
    try eq(1, TestDriver.reached.closed);
}

test "CUDA vtable drains a partly submitted batch and refuses reuse after sync failure" {
    TestDriver.reached = .{};
    var driver: TestDriver = .{};
    const gpu = try Standalone(TestDriver).start(std.testing.allocator, .{ .now_ns_fn = TestDriver.now }, &driver, 0);
    defer gpu.deinit();
    const buffer = try gpu.allocBuffer(8, .device_local);
    const kernel = try gpu.compileKernel(.{ .ptx_source = .{ .source = test_ptx, .entry = "write_word" } });
    const desc: hal.DispatchDesc = .{
        .kernel = kernel,
        .buffers = &.{buffer},
        .offsets = &.{4},
        .push_constants = &.{ 27, 8, 9, 10 },
        .launch = .{ .grid = .{ 2, 1, 1 }, .block = .{ 4, 1, 1 }, .shared_mem_bytes = 16 },
    };
    TestDriver.reached.fail_launch = true;
    try std.testing.expectError(error.CudaDriverFailure, gpu.submitBatch(&.{ desc, desc }));
    try std.testing.expectEqual(2, TestDriver.reached.launches);
    try std.testing.expectEqual(1, TestDriver.reached.syncs);
    _ = try gpu.submitBatch(&.{desc});
    TestDriver.reached.fail_sync = true;
    try std.testing.expectError(error.CudaDriverFailure, gpu.submitBatch(&.{desc}));
    try std.testing.expectError(error.DeviceLost, gpu.submitBatch(&.{desc}));
}

test "CUDA event millisecond conversion rejects non-finite, negative and overflowing timings" {
    try std.testing.expectEqual(0, try elapsedNs(0));
    try std.testing.expectError(error.InvalidEventTiming, elapsedNs(std.math.nan(f32)));
    try std.testing.expectError(error.InvalidEventTiming, elapsedNs(-1));
    try std.testing.expectError(error.InvalidEventTiming, elapsedNs(1e20));
}
