//! Synchronous Metal HAL. Grid dimensions count threadgroups; block dimensions
//! count threads per threadgroup. MSL storage buffers occupy indices 0–7,
//! inline push constants buffer(8), and dynamic scratch threadgroup(0).
const std = @import("std");
const builtin = @import("builtin");
const hal = @import("device.zig");
const caps = @import("../core/caps.zig");
const pal = @import("../pal/pal.zig");
const probes = @import("probes.zig");

pub fn init(allocator: std.mem.Allocator, clock: pal.Clock) !hal.Device {
    if (comptime builtin.os.tag != .macos) return error.BackendUnavailable;
    return Mac.init(allocator, clock);
}

/// Query the core count for an already identified GPU, e.g. one matched by
/// another API to MTLDevice.registryID. Never substitutes a different GPU.
pub fn computeUnitsForRegistryId(registry_id: u64) !u32 {
    if (comptime builtin.os.tag != .macos) return error.BackendUnavailable;
    const service = try Mac.registryService(registry_id);
    defer _ = Mac.IOObjectRelease(service);
    return Mac.computeUnits(service);
}

const Mac = struct {
    const Obj = ?*anyopaque;
    const Sel = *const anyopaque;
    const CF = ?*const anyopaque;
    const ObjcBool = if (builtin.cpu.arch == .x86_64) i8 else bool;

    extern "objc" fn objc_getClass([*:0]const u8) Obj;
    extern "objc" fn sel_registerName([*:0]const u8) Sel;
    extern "objc" fn objc_msgSend() void;
    extern "objc" fn objc_msgSend_stret(*Size, Obj, Sel) void;
    extern "objc" fn objc_autoreleasePoolPush() *anyopaque;
    extern "objc" fn objc_autoreleasePoolPop(*anyopaque) void;
    extern "Metal" fn MTLCreateSystemDefaultDevice() Obj;
    extern "IOKit" fn IORegistryEntryIDMatching(u64) CF;
    extern "IOKit" fn IOServiceGetMatchingService(u32, CF) u32;
    extern "IOKit" fn IORegistryEntryCreateCFProperty(u32, CF, CF, u32) CF;
    extern "IOKit" fn IOObjectRelease(u32) c_int;
    // CoreFoundation is reexported by Foundation.
    extern "c" fn CFStringCreateWithCString(CF, [*:0]const u8, u32) CF;
    extern "c" fn CFGetTypeID(CF) usize;
    extern "c" fn CFNumberGetTypeID() usize;
    extern "c" fn CFStringGetTypeID() usize;
    extern "c" fn CFNumberGetValue(CF, isize, *i64) u8;
    extern "c" fn CFRelease(CF) void;
    extern "c" fn sysctlbyname([*:0]const u8, [*]u8, *usize, ?*const anyopaque, usize) c_int;

    fn selector(comptime name: [:0]const u8) Sel {
        return struct {
            var cached: std.atomic.Value(?Sel) = .init(null);
            fn get() Sel {
                if (cached.load(.monotonic)) |ptr| return ptr;
                const ptr = sel_registerName(name.ptr);
                cached.store(ptr, .monotonic);
                return ptr;
            }
        }.get();
    }

    fn send(comptime R: type, obj: Obj, comptime name: [:0]const u8, args: anytype) R {
        const fields = @typeInfo(@TypeOf(args)).@"struct".field_types;
        const F = comptime blk: {
            var params: [fields.len + 2]type = undefined;
            params[0] = Obj;
            params[1] = Sel;
            for (fields, 2..) |field, i| params[i] = field;
            break :blk @Fn(&params, &(@as([fields.len + 2]std.lang.Type.Fn.ParamAttributes, @splat(.{}))), R, .{ .@"callconv" = .c });
        };
        const impl: *const F = @ptrCast(&objc_msgSend);
        return @call(.auto, impl, .{ obj, selector(name) } ++ args);
    }

    fn yes(obj: Obj, comptime name: [:0]const u8, args: anytype) bool {
        const result = send(ObjcBool, obj, name, args);
        if (comptime ObjcBool == bool) return result;
        return result != 0;
    }

    fn responds(obj: Obj, comptime name: [:0]const u8) bool {
        return yes(obj, "respondsToSelector:", .{selector(name)});
    }

    fn release(obj: Obj) void {
        send(void, obj, "release", .{});
    }

    fn utf8(obj: Obj) ?[]const u8 {
        const ptr = send(?[*:0]const u8, obj, "UTF8String", .{}) orelse return null;
        return std.mem.span(ptr);
    }

    fn logError(action: []const u8, err_obj: Obj) void {
        std.log.debug("Metal {s}: {s}", .{ action, utf8(send(Obj, err_obj, "localizedDescription", .{})) orelse "no description" });
    }

    const Size = extern struct {
        width: usize,
        height: usize,
        depth: usize,

        fn from(value: [3]u32) Size {
            return .{ .width = value[0], .height = value[1], .depth = value[2] };
        }
    };

    fn maxBlock(device: Obj) [3]usize {
        const size = blk: {
            if (comptime builtin.cpu.arch == .x86_64) {
                var result: Size = undefined;
                objc_msgSend_stret(&result, device, selector("maxThreadsPerThreadgroup"));
                break :blk result;
            }
            break :blk send(Size, device, "maxThreadsPerThreadgroup", .{});
        };
        return .{ size.width, size.height, size.depth };
    }

    const max_buffers = 8;
    const max_push_bytes = 4096;
    const Buffer = struct { raw: *anyopaque, bytes: []u8 };
    const Binding = struct { min_size: usize, alignment: usize };
    const Kernel = struct {
        pipeline: *anyopaque,
        max_threads: usize,
        static_shared: usize,
        storage: [max_buffers]?Binding = @splat(null),
        push_min: ?usize = null,
        scratch_min: usize = 0,
    };

    // HAL operations on a device and its resources are serial. IDs are unique
    // across devices too, so another device's handle cannot alias a live one.
    var next_id: std.atomic.Value(u64) = .init(1);

    fn resourceId() !u64 {
        var id = next_id.load(.monotonic);
        while (id != std.math.maxInt(u64)) {
            id = next_id.cmpxchgWeak(id, id + 1, .monotonic, .monotonic) orelse return id;
        }
        return error.ResourceIdExhausted;
    }

    const Context = struct {
        allocator: std.mem.Allocator,
        clock: pal.Clock,
        device: *anyopaque,
        queue: *anyopaque,
        compile_options: *anyopaque,
        max_buffer: usize,
        max_block: [3]usize,
        max_shared: usize,
        buffers: std.AutoHashMapUnmanaged(hal.BufferId, Buffer) = .{},
        kernels: std.AutoHashMapUnmanaged(hal.KernelId, Kernel) = .{},
        cached_caps: ?caps.DeviceCaps = null,
    };

    fn context(ptr: *anyopaque) *Context {
        return @ptrCast(@alignCast(ptr));
    }

    fn init(allocator: std.mem.Allocator, clock: pal.Clock) !hal.Device {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const device = MTLCreateSystemDefaultDevice() orelse return error.BackendUnavailable;
        errdefer release(device);
        if (!responds(device, "hasUnifiedMemory") or !responds(device, "maxBufferLength"))
            return error.BackendUnavailable;
        const queue = send(Obj, device, "newCommandQueue", .{}) orelse return error.MetalQueueCreationFailed;
        errdefer release(queue);
        const options = send(Obj, objc_getClass("MTLCompileOptions"), "new", .{}) orelse return error.MetalCompileOptionsUnavailable;
        errdefer release(options);
        const ctx = try allocator.create(Context);
        ctx.* = .{
            .allocator = allocator,
            .clock = clock,
            .device = device,
            .queue = queue,
            .compile_options = options,
            .max_buffer = send(usize, device, "maxBufferLength", .{}),
            .max_block = maxBlock(device),
            .max_shared = send(usize, device, "maxThreadgroupMemoryLength", .{}),
        };
        return .{ .ctx = ctx, .vtable = &vtable };
    }

    fn kind(_: *anyopaque) caps.BackendKind {
        return .metal;
    }

    fn registryService(id: u64) !u32 {
        const matching = IORegistryEntryIDMatching(id) orelse return error.MetalRegistryDeviceUnavailable;
        // kIOMainPortDefault = 0; matching dictionary ownership is consumed.
        const service = IOServiceGetMatchingService(0, matching);
        if (service == 0) return error.MetalRegistryDeviceUnavailable;
        return service;
    }

    fn registryProperty(service: u32, key_name: [*:0]const u8) CF {
        const key = CFStringCreateWithCString(null, key_name, 0x08000100) orelse return null; // kCFStringEncodingUTF8
        defer CFRelease(key);
        return IORegistryEntryCreateCFProperty(service, key, null, 0);
    }

    fn computeUnits(service: u32) !u32 {
        const property = registryProperty(service, "gpu-core-count") orelse return error.ComputeUnitCountUnavailable;
        defer CFRelease(property);
        var count: i64 = 0;
        if (CFGetTypeID(property) != CFNumberGetTypeID() or
            CFNumberGetValue(property, 4, &count) == 0 or count <= 0) // kCFNumberSInt64Type
            return error.ComputeUnitCountUnavailable;
        return std.math.cast(u32, count) orelse error.ComputeUnitCountUnavailable;
    }

    fn queried(value: anytype) caps.Tracked(@TypeOf(value)) {
        return .init(value, .queried);
    }

    fn fingerprint(ctx: *const Context, service: u32, count: u32) !caps.HardwareFingerprint {
        const dev = ctx.device;
        const arch: Obj = if (responds(dev, "architecture")) send(Obj, dev, "architecture", .{}) else dev;
        const arch_name = utf8(send(Obj, arch, "name", .{})) orelse return error.MetalArchitectureUnavailable;
        var arch_hash = std.hash.Wyhash.init(0);
        arch_hash.update(arch_name);
        arch_hash.update(std.mem.asBytes(&count));
        if (responds(dev, "supportsFamily:")) {
            // MTLGPUFamily SDK constants, not a model-to-feature table. The
            // reported family profile is part of pipeline cache identity.
            const families = [_]isize{ 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 2001, 2002, 3001, 3002, 3003, 5001, 5002 };
            for (families) |family| arch_hash.update(&.{@intFromBool(yes(dev, "supportsFamily:", .{family}))});
        }

        var os_buf: [64]u8 = undefined;
        var os_len: usize = os_buf.len;
        if (sysctlbyname("kern.osversion", &os_buf, &os_len, null, 0) != 0 or os_len == 0 or os_len > os_buf.len)
            return error.MetalVersionUnavailable;
        const os_build = os_buf[0..os_len];
        var driver_hash = std.hash.Wyhash.init(0);
        driver_hash.update(os_build);
        for ([_][*:0]const u8{ "CFBundleIdentifier", "IOSourceVersion" }) |key| {
            if (registryProperty(service, key)) |property| {
                defer CFRelease(property);
                if (CFGetTypeID(property) == CFStringGetTypeID()) {
                    if (utf8(@constCast(property))) |text| driver_hash.update(text);
                }
            }
        }
        // The shipping runtime JIT is part of the OS. There is no public JIT
        // version query; identify it by OS build and its selected MSL version.
        const language = send(usize, ctx.compile_options, "languageVersion", .{});
        var compiler_hash = std.hash.Wyhash.init(0);
        compiler_hash.update(os_build);
        compiler_hash.update(std.mem.asBytes(&language));
        return .{
            .backend = .metal,
            .device_index = 0, // This HAL opens the system default device only.
            .arch_hash = arch_hash.final(),
            .driver_hash = driver_hash.final(),
            .compiler_hash = compiler_hash.final(),
        };
    }

    fn queryCaps(ptr: *anyopaque) !caps.DeviceCaps {
        const ctx = context(ptr);
        if (ctx.cached_caps) |cached| return cached;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);

        const service = try registryService(send(u64, ctx.device, "registryID", .{}));
        defer _ = IOObjectRelease(service);
        const count = try computeUnits(service);
        const identity = try fingerprint(ctx, service, count);
        const baseline = try makePipeline(ctx, "kernel void cap_main(device uint *out [[buffer(0)]]) { *out = 1u; }", "cap_main", null);
        defer release(baseline);
        const width = std.math.cast(u32, send(usize, baseline, "threadExecutionWidth", .{})) orelse return error.MetalLimitsUnavailable;
        const threads = std.math.cast(u32, send(usize, baseline, "maxTotalThreadsPerThreadgroup", .{})) orelse return error.MetalLimitsUnavailable;
        const shared = std.math.cast(u32, ctx.max_shared) orelse return error.MetalLimitsUnavailable;
        const working_set = send(u64, ctx.device, "recommendedMaxWorkingSetSize", .{});
        if (width == 0 or threads < width or shared == 0 or working_set == 0) return error.MetalLimitsUnavailable;

        const fp16 = try supportsShader(ctx, "kernel void cap_main(device half *out [[buffer(0)]]) { *out = *out + half(1); }");
        const bf16 = try supportsShader(ctx, "kernel void cap_main(device bfloat *out [[buffer(0)]]) { *out = *out + bfloat(1); }");
        const subgroups = try supportsShader(ctx, "#include <metal_stdlib>\nusing namespace metal;\n" ++
            "kernel void cap_main(device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) { out[t] = simd_sum(out[t]); }");
        const roofs = try probes.measure(.{ .ctx = ctx, .vtable = &vtable }, .{
            .block_threads = @intCast(@min(threads, ctx.max_block[0])),
            .supports_fp16 = fp16,
            // No public Metal query for GPU L2 size.
            .shared_mem_bytes = shared,
        });
        const result: caps.DeviceCaps = .{
            .fingerprint = identity,
            .compute_units = queried(count),
            .warp_size = queried(width),
            .max_workgroup_threads = queried(threads),
            .shared_mem_bytes = queried(shared),
            .vram_bytes = queried(working_set),
            .unified_memory = queried(yes(ctx.device, "hasUnifiedMemory", .{})),
            .supports_fp16 = queried(fp16),
            .supports_bf16 = queried(bf16),
            // No native int-dot4 or low-bit FP capability is exposed by this
            // MSL compute backend. Do not advertise emulated arithmetic.
            .supports_int_dot4 = queried(false),
            .supports_hw_fp8 = queried(false),
            .supports_hw_fp4 = queried(false),
            .supports_subgroups = queried(subgroups),
            .supports_external_mem_p2p = queried(false),
            .dram_bw_gbs = roofs.dram_bw_gbs,
            .l2_bw_gbs = roofs.l2_bw_gbs,
            .shared_bw_gbs = roofs.shared_bw_gbs,
            .launch_overhead_us = roofs.launch_overhead_us,
            .graph_launch_overhead_us = roofs.graph_launch_overhead_us,
            .fp16_tflops = roofs.fp16_tflops,
        };
        ctx.cached_caps = result;
        return result;
    }

    fn allocBuffer(ptr: *anyopaque, bytes: u64, usage: hal.MemoryUsage) !hal.BufferId {
        if (usage == .external_p2p) return error.UnsupportedMemoryUsage;
        const ctx = context(ptr);
        if (bytes == 0 or bytes > ctx.max_buffer) return error.InvalidBufferSize;
        const length: usize = @intCast(bytes);
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const raw = send(Obj, ctx.device, "newBufferWithLength:options:", .{ length, @as(usize, 0) }) orelse return error.MetalAllocationFailed; // MTLStorageModeShared
        errdefer release(raw);
        const contents = send(?[*]u8, raw, "contents", .{}) orelse return error.MetalBufferNotMapped;
        const id = try resourceId();
        try ctx.buffers.put(ctx.allocator, id, .{ .raw = raw, .bytes = contents[0..length] });
        return id;
    }

    fn freeBuffer(ptr: *anyopaque, id: hal.BufferId) void {
        const entry = context(ptr).buffers.fetchRemove(id) orelse return;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        release(entry.value.raw);
    }

    fn bufferRange(ctx: *const Context, id: hal.BufferId, offset: u64, len: usize) ![]u8 {
        const buffer = ctx.buffers.get(id) orelse return error.InvalidBufferId;
        if (offset > buffer.bytes.len) return error.BufferOutOfBounds;
        const start: usize = @intCast(offset);
        if (len > buffer.bytes.len - start) return error.BufferOutOfBounds;
        return buffer.bytes[start..][0..len];
    }

    fn upload(ptr: *anyopaque, id: hal.BufferId, offset: u64, src: []const u8) !void {
        @memcpy(try bufferRange(context(ptr), id, offset, src.len), src);
    }

    fn download(ptr: *anyopaque, id: hal.BufferId, offset: u64, dst: []u8) !void {
        @memcpy(dst, try bufferRange(context(ptr), id, offset, dst.len));
    }

    fn makeString(text: []const u8) !*anyopaque {
        if (text.len == 0 or std.mem.indexOfScalar(u8, text, 0) != null) return error.InvalidMetalSource;
        const raw = send(Obj, objc_getClass("NSString"), "alloc", .{});
        // NSUTF8StringEncoding = 4. init returns an owned NSString or nil.
        return send(Obj, raw, "initWithBytes:length:encoding:", .{ text.ptr, text.len, @as(usize, 4) }) orelse error.InvalidMetalSource;
    }

    fn makePipeline(ctx: *const Context, source: []const u8, entry: []const u8, reflection: ?*Obj) !*anyopaque {
        const text = try makeString(source);
        defer release(text);
        const name = try makeString(entry);
        defer release(name);
        var diagnostic: Obj = null;
        const library = send(Obj, ctx.device, "newLibraryWithSource:options:error:", .{ text, ctx.compile_options, &diagnostic }) orelse {
            logError("library compilation failed", diagnostic);
            return error.MetalLibraryCompilationFailed;
        };
        defer release(library);
        const function = send(Obj, library, "newFunctionWithName:", .{name}) orelse return error.MetalFunctionNotFound;
        defer release(function);
        if (send(usize, function, "functionType", .{}) != 3) return error.UnsupportedKernelSource; // MTLFunctionTypeKernel
        const pipeline = if (reflection) |out|
            send(Obj, ctx.device, "newComputePipelineStateWithFunction:options:reflection:error:", .{ function, @as(usize, 3), out, &diagnostic }) // BindingInfo | BufferTypeInfo
        else
            send(Obj, ctx.device, "newComputePipelineStateWithFunction:error:", .{ function, &diagnostic });
        return pipeline orelse {
            logError("pipeline creation failed", diagnostic);
            return error.MetalPipelineCreationFailed;
        };
    }

    fn supportsShader(ctx: *const Context, source: []const u8) !bool {
        const pipeline = makePipeline(ctx, source, "cap_main", null) catch |err| switch (err) {
            error.MetalLibraryCompilationFailed, error.MetalPipelineCreationFailed => return false,
            else => return err,
        };
        release(pipeline);
        return true;
    }

    fn reflect(pipeline: *anyopaque, reflection: Obj) !Kernel {
        if (reflection == null) return error.MetalReflectionUnavailable;
        const modern = responds(reflection, "bindings");
        const args = if (modern) send(Obj, reflection, "bindings", .{}) else send(Obj, reflection, "arguments", .{});
        if (args == null) return error.MetalReflectionUnavailable;
        var kernel: Kernel = .{
            .pipeline = pipeline,
            .max_threads = send(usize, pipeline, "maxTotalThreadsPerThreadgroup", .{}),
            .static_shared = send(usize, pipeline, "staticThreadgroupMemoryLength", .{}),
        };
        for (0..send(usize, args, "count", .{})) |i| {
            const arg = send(Obj, args, "objectAtIndex:", .{i});
            if (!(if (modern) yes(arg, "isUsed", .{}) else yes(arg, "isActive", .{}))) continue;
            const index = send(usize, arg, "index", .{});
            switch (send(usize, arg, "type", .{})) {
                0 => { // MTLBindingTypeBuffer
                    const pointer = send(Obj, arg, "bufferPointerType", .{});
                    if (pointer != null and yes(pointer, "elementIsArgumentBuffer", .{})) return error.UnsupportedKernelBinding;
                    const size = send(usize, arg, "bufferDataSize", .{});
                    if (index < max_buffers) {
                        kernel.storage[index] = .{
                            .min_size = size,
                            .alignment = @max(1, send(usize, arg, "bufferAlignment", .{})),
                        };
                    } else if (index == max_buffers and send(usize, arg, "access", .{}) == 0 and size <= max_push_bytes) {
                        kernel.push_min = @max(1, size);
                    } else return error.UnsupportedKernelBinding;
                },
                1 => { // MTLBindingTypeThreadgroupMemory
                    if (index != 0) return error.UnsupportedKernelBinding;
                    kernel.scratch_min = @max(1, send(usize, arg, "threadgroupMemoryDataSize", .{}));
                },
                else => return error.UnsupportedKernelBinding,
            }
        }
        return kernel;
    }

    fn compileKernel(ptr: *anyopaque, src: hal.KernelSource) !hal.KernelId {
        const msl = switch (src) {
            .msl_source => |msl| msl,
            else => return error.UnsupportedKernelSource,
        };
        const ctx = context(ptr);
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var reflection: Obj = null;
        const pipeline = try makePipeline(ctx, msl.source, msl.entry, &reflection);
        errdefer release(pipeline);
        const kernel = try reflect(pipeline, reflection);
        const id = try resourceId();
        try ctx.kernels.put(ctx.allocator, id, kernel);
        return id;
    }

    fn destroyKernel(ptr: *anyopaque, id: hal.KernelId) void {
        const entry = context(ptr).kernels.fetchRemove(id) orelse return;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        release(entry.value.pipeline);
    }

    fn bindingOffset(desc: hal.DispatchDesc, i: usize) u64 {
        return if (desc.offsets.len == 0) 0 else desc.offsets[i];
    }

    fn scratchLength(requested: u32) usize {
        // Metal's dynamic threadgroup allocation granularity is 16 bytes.
        return std.mem.alignForward(usize, requested, 16);
    }

    fn validateDispatch(ctx: *const Context, desc: hal.DispatchDesc) !void {
        const kernel = ctx.kernels.getPtr(desc.kernel) orelse return error.InvalidKernelId;
        if (desc.buffers.len > max_buffers) return error.TooManyBuffers;
        if (desc.offsets.len != 0 and desc.offsets.len != desc.buffers.len) return error.InvalidOffsets;
        for (desc.buffers, 0..) |id, i| {
            const buffer = ctx.buffers.get(id) orelse return error.InvalidBufferId;
            const offset = bindingOffset(desc, i);
            if (offset >= buffer.bytes.len) return error.BufferOutOfBounds;
            if (kernel.storage[i]) |binding| {
                if (offset % binding.alignment != 0) return error.InvalidBufferAlignment;
                if (binding.min_size > buffer.bytes.len - offset) return error.BufferOutOfBounds;
            }
        }
        for (kernel.storage[desc.buffers.len..]) |binding| {
            if (binding != null) return error.MissingBufferBinding;
        }
        if (desc.push_constants.len > max_push_bytes or desc.push_constants.len < (kernel.push_min orelse 0))
            return error.InvalidPushConstants;
        var threads: usize = 1;
        var groups: u64 = 1;
        for (desc.launch.grid, desc.launch.block, ctx.max_block) |grid, block, max| {
            if (grid == 0 or block == 0 or block > max) return error.InvalidLaunch;
            // MSL grid coordinates are uint-width in each dimension.
            _ = std.math.mul(u32, grid, block) catch return error.InvalidLaunch;
            groups = std.math.mul(u64, groups, grid) catch return error.InvalidLaunch;
            threads = std.math.mul(usize, threads, block) catch return error.InvalidLaunch;
        }
        if (threads > kernel.max_threads) return error.InvalidLaunch;
        if (desc.launch.shared_mem_bytes < kernel.scratch_min or kernel.static_shared > ctx.max_shared or
            scratchLength(desc.launch.shared_mem_bytes) > ctx.max_shared - kernel.static_shared)
            return error.InvalidThreadgroupMemory;
    }

    fn submitBatch(ptr: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.SubmitTiming {
        if (dispatches.len == 0) return .{};
        const ctx = context(ptr);
        const start_ns = ctx.clock.nowNs();
        // Reject the whole batch before constructing any GPU work.
        for (dispatches) |desc| try validateDispatch(ctx, desc);

        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const command = send(Obj, ctx.queue, "commandBuffer", .{}) orelse return error.MetalCommandBufferUnavailable;
        const encoder = send(Obj, command, "computeCommandEncoderWithDispatchType:", .{@as(usize, 1)}) orelse return error.MetalEncoderUnavailable; // MTLDispatchTypeConcurrent
        var bound_buffers: usize = 0;
        var has_push = false;
        var has_scratch = false;
        for (dispatches) |desc| {
            const kernel = ctx.kernels.getPtr(desc.kernel).?;
            if (desc.barrier_before) send(void, encoder, "memoryBarrierWithScope:", .{@as(usize, 1)}); // MTLBarrierScopeBuffers
            send(void, encoder, "setComputePipelineState:", .{kernel.pipeline});
            for (desc.buffers, 0..) |id, i| {
                const buffer = ctx.buffers.get(id).?;
                send(void, encoder, "setBuffer:offset:atIndex:", .{ buffer.raw, @as(usize, @intCast(bindingOffset(desc, i))), i });
            }
            if (desc.buffers.len < bound_buffers) {
                for (desc.buffers.len..bound_buffers) |i|
                    send(void, encoder, "setBuffer:offset:atIndex:", .{ @as(Obj, null), @as(usize, 0), i });
            }
            bound_buffers = desc.buffers.len;
            if (desc.push_constants.len != 0) {
                send(void, encoder, "setBytes:length:atIndex:", .{ desc.push_constants.ptr, desc.push_constants.len, @as(usize, max_buffers) });
            } else if (has_push) {
                send(void, encoder, "setBuffer:offset:atIndex:", .{ @as(Obj, null), @as(usize, 0), @as(usize, max_buffers) });
            }
            has_push = desc.push_constants.len != 0;
            if (desc.launch.shared_mem_bytes != 0 or has_scratch) {
                send(void, encoder, "setThreadgroupMemoryLength:atIndex:", .{ scratchLength(desc.launch.shared_mem_bytes), @as(usize, 0) });
            }
            has_scratch = desc.launch.shared_mem_bytes != 0;
            send(void, encoder, "dispatchThreadgroups:threadsPerThreadgroup:", .{ Size.from(desc.launch.grid), Size.from(desc.launch.block) });
        }
        send(void, encoder, "endEncoding", .{});
        send(void, command, "commit", .{});
        send(void, command, "waitUntilCompleted", .{});
        const host_ns = ctx.clock.nowNs() -| start_ns;
        if (send(usize, command, "status", .{}) != 4) { // MTLCommandBufferStatusCompleted
            logError("command buffer execution failed", send(Obj, command, "error", .{}));
            return error.MetalExecutionFailed;
        }
        const start = send(f64, command, "GPUStartTime", .{});
        const end = send(f64, command, "GPUEndTime", .{});
        const ns = @round((end - start) * std.time.ns_per_s);
        if (start <= 0 or !std.math.isFinite(ns) or ns <= 0 or ns >= 0x1p64)
            return error.MetalGpuTimestampUnavailable;
        return .{ .gpu_ns = @intFromFloat(ns), .host_ns = host_ns };
    }

    fn deinit(ptr: *anyopaque) void {
        const ctx = context(ptr);
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        var kernels = ctx.kernels.valueIterator();
        while (kernels.next()) |kernel| release(kernel.pipeline);
        var buffers = ctx.buffers.valueIterator();
        while (buffers.next()) |buffer| release(buffer.raw);
        ctx.kernels.deinit(ctx.allocator);
        ctx.buffers.deinit(ctx.allocator);
        release(ctx.compile_options);
        release(ctx.queue);
        release(ctx.device);
        ctx.allocator.destroy(ctx);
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
};
