//! Synchronous Metal HAL. Grid dimensions count threadgroups; block dimensions
//! count threads per threadgroup. MSL storage buffers occupy indices 0–7,
//! inline push constants buffer(8), and dynamic scratch threadgroup(0).
const std = @import("std");
const builtin = @import("builtin");
const hal = @import("device.zig");
const caps = @import("../core/caps.zig");
const abi = @import("../core/codegen/metal_abi.zig");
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

    const max_buffers = abi.storage_slots;
    const max_push_bytes = 4096;
    const Buffer = struct { raw: *anyopaque, bytes: []u8 };
    const Binding = struct { min_size: usize, alignment: usize, read_only: bool };
    const Kernel = struct {
        pipeline: *anyopaque,
        max_threads: usize,
        static_shared: usize,
        storage: [max_buffers]?Binding = @splat(null),
        push_min: ?usize = null,
        scratch_min: usize = 0,
    };

    const NativeDispatch = struct {
        pipeline: *anyopaque,
        buffers: [max_buffers]Obj = @splat(null),
        offsets: [max_buffers]usize = @splat(0),
        binding_count: usize,
        push: []const u8,
        grid: Size,
        block: Size,
        scratch: usize,
        barrier_before: bool,
        read_only_mask: u16 = 0,
    };

    const indirect_chunk = 16_384;
    const IndirectBatch = struct {
        commands: []*anyopaque,
        resources: []Obj,
        read_only_count: usize,

        fn deinit(self: IndirectBatch, allocator: std.mem.Allocator) void {
            for (self.commands) |command| release(command);
            allocator.free(self.commands);
            allocator.free(self.resources);
        }
    };
    const PreparedBatch = struct {
        dispatches: []const NativeDispatch,
        push_bytes: []const u8,
        concurrent: bool,
        indirect: ?IndirectBatch,

        fn deinit(self: PreparedBatch, allocator: std.mem.Allocator) void {
            if (self.indirect) |batch| batch.deinit(allocator);
            for (self.dispatches) |desc| {
                release(desc.pipeline);
                for (desc.buffers[0..desc.binding_count]) |buffer| release(buffer);
            }
            allocator.free(self.dispatches);
            allocator.free(self.push_bytes);
        }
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
        prepared: std.AutoHashMapUnmanaged(hal.GraphId, PreparedBatch) = .{},
        cached_caps: ?caps.DeviceCaps = null,
        cached_mma: ?bool = null,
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

    fn storageLimit(ptr: *anyopaque) u64 {
        return context(ptr).max_buffer;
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
        const baseline = try makePipeline(ctx, "kernel void cap_main(device uint *out [[buffer(0)]]) { *out = 1u; }", "cap_main", null, false);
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

    fn makePipeline(ctx: *const Context, source: []const u8, entry: []const u8, reflection: ?*Obj, precise_math: bool) !*anyopaque {
        const text = try makeString(source);
        defer release(text);
        const name = try makeString(entry);
        defer release(name);
        const options = if (!precise_math) ctx.compile_options else blk: {
            const opt = send(Obj, objc_getClass("MTLCompileOptions"), "new", .{}) orelse return error.MetalCompileOptionsUnavailable;
            if (responds(opt, "setMathMode:") and responds(opt, "setMathFloatingPointFunctions:")) {
                send(void, opt, "setMathMode:", .{@as(isize, 0)}); // MTLMathModeSafe
                send(void, opt, "setMathFloatingPointFunctions:", .{@as(isize, 1)}); // MTLMathFloatingPointFunctionsPrecise
            } else send(void, opt, "setFastMathEnabled:", .{@as(u8, 0)});
            break :blk opt;
        };
        defer if (precise_math) release(options);
        var diagnostic: Obj = null;
        const library = send(Obj, ctx.device, "newLibraryWithSource:options:error:", .{ text, options, &diagnostic }) orelse {
            logError("library compilation failed", diagnostic);
            return error.MetalLibraryCompilationFailed;
        };
        defer release(library);
        const function = send(Obj, library, "newFunctionWithName:", .{name}) orelse return error.MetalFunctionNotFound;
        defer release(function);
        if (send(usize, function, "functionType", .{}) != 3) return error.UnsupportedKernelSource; // MTLFunctionTypeKernel
        if (reflection) |out| {
            if (responds(ctx.device, "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:")) {
                const desc = send(Obj, objc_getClass("MTLComputePipelineDescriptor"), "new", .{});
                defer release(desc);
                if (desc != null and responds(desc, "setSupportIndirectCommandBuffers:")) {
                    send(void, desc, "setComputeFunction:", .{function});
                    send(void, desc, "setSupportIndirectCommandBuffers:", .{@as(u8, 1)});
                    if (send(Obj, ctx.device, "newComputePipelineStateWithDescriptor:options:reflection:error:", .{ desc, @as(usize, 3), out, &diagnostic })) |pipeline| return pipeline;
                    out.* = null;
                    diagnostic = null;
                }
            }
        }
        const pipeline = if (reflection) |out|
            send(Obj, ctx.device, "newComputePipelineStateWithFunction:options:reflection:error:", .{ function, @as(usize, 3), out, &diagnostic }) // BindingInfo | BufferTypeInfo
        else
            send(Obj, ctx.device, "newComputePipelineStateWithFunction:error:", .{ function, &diagnostic });
        return pipeline orelse {
            logError("pipeline creation failed", diagnostic);
            return error.MetalPipelineCreationFailed;
        };
    }

    fn cooperativeCaps(ptr: *anyopaque) !caps.CooperativeCaps {
        const ctx = context(ptr);
        if (ctx.cached_mma == null) {
            const pool = objc_autoreleasePoolPush();
            defer objc_autoreleasePoolPop(pool);
            ctx.cached_mma = try supportsShader(ctx,
                \\#include <metal_stdlib>
                \\#include <metal_simdgroup_matrix>
                \\using namespace metal;
                \\kernel void cap_main(device float* out [[buffer(0)]], device const float* in [[buffer(1)]]) {
                \\    simdgroup_float8x8 a, b, sum;
                \\    simdgroup_load(a, in, 8);
                \\    simdgroup_load(b, in+64, 8);
                \\    sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                \\    simdgroup_multiply_accumulate(sum, a, b, sum);
                \\    simdgroup_store(sum, out, 8);
                \\}
                \\
            );
        }
        return .{ .has_simdgroup_mma = .init(ctx.cached_mma.?, .queried) };
    }

    fn supportsShader(ctx: *const Context, source: []const u8) !bool {
        const pipeline = makePipeline(ctx, source, "cap_main", null, false) catch |err| switch (err) {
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
                    if (abi.storageSlot(index)) |slot| {
                        kernel.storage[slot] = .{
                            .min_size = size,
                            .alignment = @max(1, send(usize, arg, "bufferAlignment", .{})),
                            .read_only = send(usize, arg, "access", .{}) == 0, // MTLBindingAccessReadOnly
                        };
                    } else if (index == abi.push_index and send(usize, arg, "access", .{}) == 0 and size <= max_push_bytes) {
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
        const pipeline = try makePipeline(ctx, msl.source, msl.entry, &reflection, msl.precise_math);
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

    fn nativeDispatch(ctx: *const Context, desc: hal.DispatchDesc) NativeDispatch {
        // The entire batch has already been validated.
        const kernel = ctx.kernels.getPtr(desc.kernel).?;
        var native: NativeDispatch = .{
            .pipeline = kernel.pipeline,
            .binding_count = desc.buffers.len,
            .push = desc.push_constants,
            .grid = Size.from(desc.launch.grid),
            .block = Size.from(desc.launch.block),
            .scratch = scratchLength(desc.launch.shared_mem_bytes),
            .barrier_before = desc.barrier_before,
        };
        for (desc.buffers, 0..) |id, i| {
            native.buffers[i] = ctx.buffers.get(id).?.raw;
            native.offsets[i] = @intCast(bindingOffset(desc, i));
            if (kernel.storage[i]) |binding| if (binding.read_only) {
                native.read_only_mask |= @as(u16, 1) << @as(u4, @intCast(i));
            };
        }
        return native;
    }

    fn prepareBatch(ptr: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.GraphId {
        const ctx = context(ptr);
        const allocator = ctx.allocator;
        var push_size: usize = 0;
        var concurrent = false;
        for (dispatches, 0..) |desc, i| {
            try validateDispatch(ctx, desc);
            push_size = try std.math.add(usize, push_size, desc.push_constants.len);
            concurrent = concurrent or (i != 0 and !desc.barrier_before);
        }
        const native = try allocator.alloc(NativeDispatch, dispatches.len);
        errdefer allocator.free(native);
        const push = try allocator.alloc(u8, push_size);
        errdefer allocator.free(push);
        var offset: usize = 0;
        for (dispatches, native) |desc, *resolved| {
            resolved.* = nativeDispatch(ctx, desc);
            const bytes = push[offset..][0..desc.push_constants.len];
            @memcpy(bytes, desc.push_constants);
            resolved.push = bytes;
            offset += bytes.len;
        }
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const indirect = try prepareIndirect(ctx, native);
        errdefer if (indirect) |batch| batch.deinit(allocator);
        const id = try resourceId();
        try ctx.prepared.put(allocator, id, .{ .dispatches = native, .push_bytes = push, .concurrent = concurrent, .indirect = indirect });
        // Retain native resources so stored pointers cannot dangle, even if a
        // HAL handle is removed before its graph. Buffer contents remain live.
        for (native) |*desc| {
            _ = send(Obj, desc.pipeline, "retain", .{});
            for (desc.buffers[0..desc.binding_count]) |buffer| _ = send(Obj, buffer, "retain", .{});
        }
        return id;
    }

    fn prepareIndirect(ctx: *const Context, native: []const NativeDispatch) !?IndirectBatch {
        // MTLCommandBuffer is single-use; an ICB stores the reusable commands.
        // Keep the native replay path for inline bytes, dynamic scratch, and
        // devices/pipelines without compute ICB support.
        if (native.len == 0 or
            !responds(ctx.device, "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:")) return null;
        var bindings: usize = 0;
        var resources: std.AutoArrayHashMapUnmanaged(*anyopaque, bool) = .empty;
        defer resources.deinit(ctx.allocator);
        for (native) |*d| {
            if (d.push.len != 0 or d.scratch != 0 or !responds(d.pipeline, "supportIndirectCommandBuffers") or
                !yes(d.pipeline, "supportIndirectCommandBuffers", .{})) return null;
            if (d.binding_count != 0) bindings = @max(bindings, abi.storageIndex(d.binding_count - 1) + 1);
            for (d.buffers[0..d.binding_count], 0..) |buffer, i| {
                const read_only = d.read_only_mask & (@as(u16, 1) << @as(u4, @intCast(i))) != 0;
                const entry = try resources.getOrPut(ctx.allocator, buffer.?);
                entry.value_ptr.* = read_only and (!entry.found_existing or entry.value_ptr.*);
            }
        }
        const desc = send(Obj, objc_getClass("MTLIndirectCommandBufferDescriptor"), "new", .{}) orelse return null;
        defer release(desc);
        send(void, desc, "setCommandTypes:", .{@as(usize, 1 << 5)}); // concurrentDispatch
        send(void, desc, "setInheritPipelineState:", .{@as(u8, 0)});
        send(void, desc, "setInheritBuffers:", .{@as(u8, 0)});
        send(void, desc, "setMaxKernelBufferBindCount:", .{bindings});
        const refs = try ctx.allocator.alloc(Obj, resources.count());
        errdefer ctx.allocator.free(refs);
        const chunks = try ctx.allocator.alloc(*anyopaque, 1 + (native.len - 1) / indirect_chunk);
        var reads: usize = 0;
        var writes = refs.len;
        for (resources.keys(), resources.values()) |key, read_only| {
            if (read_only) {
                refs[reads] = key;
                reads += 1;
            } else {
                writes -= 1;
                refs[writes] = key;
            }
        }
        for (chunks, 0..) |*chunk, idx| {
            const from = idx * indirect_chunk;
            const span = native[from..][0..@min(indirect_chunk, native.len - from)];
            chunk.* = send(Obj, ctx.device, "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:", .{ desc, span.len, @as(usize, 0) }) orelse {
                for (chunks[0..idx]) |previous| release(previous);
                ctx.allocator.free(chunks);
                ctx.allocator.free(refs);
                return null;
            };
            for (span, 0..) |*d, i| {
                const command = send(Obj, chunk.*, "indirectComputeCommandAtIndex:", .{i});
                if (i != 0 and d.barrier_before) send(void, command, "setBarrier", .{});
                send(void, command, "setComputePipelineState:", .{d.pipeline});
                for (d.buffers[0..d.binding_count], d.offsets[0..d.binding_count], 0..) |buffer, offset, slot| {
                    send(void, command, "setKernelBuffer:offset:atIndex:", .{ buffer, offset, abi.storageIndex(slot) });
                }
                send(void, command, "concurrentDispatchThreadgroups:threadsPerThreadgroup:", .{ d.grid, d.block });
            }
        }
        return .{ .commands = chunks, .resources = refs, .read_only_count = reads };
    }

    fn destroyPrepared(ptr: *anyopaque, id: hal.GraphId) void {
        const ctx = context(ptr);
        const entry = ctx.prepared.fetchRemove(id) orelse return;
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        entry.value.deinit(ctx.allocator);
    }

    const Encoder = struct {
        raw: *anyopaque,
        concurrent: bool,
        pipeline: Obj = null,
        bound_buffers: usize = 0,
        has_push: bool = false,
        has_scratch: bool = false,

        fn init(command: Obj, concurrent: bool) !Encoder {
            // A serial encoder already orders all dispatches and makes writes
            // visible to the next dispatch. Only pay for explicit barriers
            // when the batch actually requests concurrency.
            const raw = if (concurrent)
                send(Obj, command, "computeCommandEncoderWithDispatchType:", .{@as(usize, 1)}) // MTLDispatchTypeConcurrent
            else
                send(Obj, command, "computeCommandEncoder", .{});
            return .{ .raw = raw orelse return error.MetalEncoderUnavailable, .concurrent = concurrent };
        }

        fn encode(self: *Encoder, desc: *const NativeDispatch) void {
            const raw = self.raw;
            // The first dispatch has no predecessor in this encoder, and all
            // prior submissions are already complete (this HAL is synchronous).
            if (self.concurrent and self.pipeline != null and desc.barrier_before)
                send(void, raw, "memoryBarrierWithScope:", .{@as(usize, 1)}); // MTLBarrierScopeBuffers
            if (self.pipeline != desc.pipeline) {
                send(void, raw, "setComputePipelineState:", .{desc.pipeline});
                self.pipeline = desc.pipeline;
            }
            // Bind the new range and clear any stale tail in one call.
            const Range = extern struct { location: usize, length: usize };
            const count = @max(desc.binding_count, self.bound_buffers);
            const prefix = @min(count, abi.push_index);
            if (prefix != 0) send(void, raw, "setBuffers:offsets:withRange:", .{ &desc.buffers, &desc.offsets, Range{ .location = 0, .length = prefix } });
            if (count > prefix) send(void, raw, "setBuffers:offsets:withRange:", .{ &desc.buffers[prefix], &desc.offsets[prefix], Range{ .location = abi.storageIndex(prefix), .length = count - prefix } });
            self.bound_buffers = desc.binding_count;
            if (desc.push.len != 0) {
                send(void, raw, "setBytes:length:atIndex:", .{ desc.push.ptr, desc.push.len, @as(usize, abi.push_index) });
            } else if (self.has_push) {
                send(void, raw, "setBuffer:offset:atIndex:", .{ @as(Obj, null), @as(usize, 0), @as(usize, abi.push_index) });
            }
            self.has_push = desc.push.len != 0;
            if (desc.scratch != 0 or self.has_scratch) {
                send(void, raw, "setThreadgroupMemoryLength:atIndex:", .{ desc.scratch, @as(usize, 0) });
            }
            self.has_scratch = desc.scratch != 0;
            send(void, raw, "dispatchThreadgroups:threadsPerThreadgroup:", .{ desc.grid, desc.block });
        }
    };

    fn submitBatch(ptr: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.SubmitTiming {
        if (dispatches.len == 0) return .{};
        const ctx = context(ptr);
        const start_ns = ctx.clock.nowNs();
        // Reject the whole batch before constructing any GPU work.
        var concurrent = false;
        for (dispatches, 0..) |desc, i| {
            try validateDispatch(ctx, desc);
            concurrent = concurrent or (i != 0 and !desc.barrier_before);
        }
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const command = send(Obj, ctx.queue, "commandBuffer", .{}) orelse return error.MetalCommandBufferUnavailable;
        var encoder = try Encoder.init(command, concurrent);
        for (dispatches) |desc| encoder.encode(&nativeDispatch(ctx, desc));
        return finishBatch(ctx, command, encoder, start_ns);
    }

    fn submitPrepared(ptr: *anyopaque, id: hal.GraphId) !hal.SubmitTiming {
        const ctx = context(ptr);
        const start_ns = ctx.clock.nowNs();
        const graph = ctx.prepared.get(id) orelse return error.InvalidGraphId;
        if (graph.dispatches.len == 0) return .{};
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const command = send(Obj, ctx.queue, "commandBuffer", .{}) orelse return error.MetalCommandBufferUnavailable;
        var encoder = try Encoder.init(command, graph.concurrent or graph.indirect != null);
        if (graph.indirect) |batch| {
            // Do not declare immutable weight banks writable. A resource
            // that is ever written (even through another binding) keeps the
            // conservative read|write usage for the whole replay.
            const read_only = batch.resources[0..batch.read_only_count];
            const writable = batch.resources[batch.read_only_count..];
            if (read_only.len != 0) send(void, encoder.raw, "useResources:count:usage:", .{ read_only.ptr, read_only.len, @as(usize, 1) });
            if (writable.len != 0) send(void, encoder.raw, "useResources:count:usage:", .{ writable.ptr, writable.len, @as(usize, 3) });
            const Range = extern struct { location: usize, length: usize };
            for (batch.commands, 0..) |icb, i| {
                if (i != 0) send(void, encoder.raw, "memoryBarrierWithScope:", .{@as(usize, 1)});
                const len = @min(indirect_chunk, graph.dispatches.len - i * indirect_chunk);
                send(void, encoder.raw, "executeCommandsInBuffer:withRange:", .{ icb, Range{ .location = 0, .length = len } });
            }
        } else for (graph.dispatches) |*desc| encoder.encode(desc);
        return finishBatch(ctx, command, encoder, start_ns);
    }

    fn finishBatch(ctx: *const Context, command: Obj, encoder: Encoder, start_ns: u64) !hal.SubmitTiming {
        send(void, encoder.raw, "endEncoding", .{});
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
        var prepared = ctx.prepared.valueIterator();
        while (prepared.next()) |graph| graph.deinit(ctx.allocator);
        ctx.prepared.deinit(ctx.allocator);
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
        .storage_limit = storageLimit,
        .cooperative_caps = cooperativeCaps,
        .alloc_buffer = allocBuffer,
        .free_buffer = freeBuffer,
        .upload = upload,
        .download = download,
        .compile_kernel = compileKernel,
        .destroy_kernel = destroyKernel,
        .submit_batch = submitBatch,
        .prepare_batch = prepareBatch,
        .submit_prepared = submitPrepared,
        .destroy_prepared = destroyPrepared,
        .deinit = deinit,
    };
};

test "Metal generated Split-K attention binds arena offsets and merges causal splits" {
    if (builtin.os.tag != .macos) return;
    const msl = @import("../core/codegen/msl.zig");
    const t = std.testing;
    const device = try init(t.allocator, @import("../pal/host_os.zig").platform().clock);
    defer device.deinit();

    const dim = 4;
    const queries = 2;
    const tokens = 5;
    const splits = 3;
    const Layout = extern struct {
        prefix: u32,
        q: [queries * dim]f32,
        k: [tokens * dim]f32,
        v: [tokens * dim]f32,
        scratch: [queries * splits * (dim + 2)]f32,
        other: [queries * splits * (dim + 2)]f32,
        out: [queries * dim]f32,
        suffix: u32,
    };
    const arena = try device.allocBuffer(@sizeOf(Layout), .host_shared);
    defer device.freeBuffer(arena);
    var data: Layout = .{
        .prefix = 0x1234,
        .q = @splat(1e30), // finite inputs, but both nonempty splits have +inf maxima
        .k = @splat(1e30),
        .v = .{ 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8, 9, 17, 18, 19, 20, 33, 34, 35, 36 },
        .scratch = @splat(std.math.nan(f32)),
        .other = @splat(std.math.nan(f32)),
        .out = @splat(std.math.nan(f32)),
        .suffix = 0x5678,
    };
    try device.upload(arena, 0, std.mem.asBytes(&data));
    const query = try device.allocBuffer(@sizeOf(@TypeOf(data.q)), .host_shared);
    defer device.freeBuffer(query);
    try device.upload(query, 0, std.mem.asBytes(&data.q));
    var descs: [2]hal.DispatchDesc = .{
        .{
            .kernel = undefined,
            .buffers = &.{ arena, query, arena, arena },
            .offsets = &.{ @offsetOf(Layout, "scratch"), 0, @offsetOf(Layout, "k"), @offsetOf(Layout, "v") },
            .launch = undefined,
            .barrier_before = false,
        },
        .{
            .kernel = undefined,
            .buffers = &.{ arena, arena },
            .offsets = &.{ @offsetOf(Layout, "out"), @offsetOf(Layout, "scratch") },
            .launch = undefined,
            .barrier_before = true,
        },
    };
    var compiled: usize = 0;
    defer for (descs[0..compiled]) |desc| device.destroyKernel(desc.kernel);
    for (&descs, [_]@FieldType(msl.Attention, "pass"){ .partial, .combine }) |*desc, pass| {
        const spec: msl.CodegenSpec = .{ .sdpa = .{
            .head_dim = dim,
            .q_heads = 1,
            .kv_heads = 1,
            .queries = queries,
            .tokens = tokens,
            .query_base = 1,
            .splits = splits,
            .pass = pass,
            .kv_codec = .f32,
        } };
        const source = try msl.emitCodegen(t.allocator, spec);
        defer t.allocator.free(source);
        desc.kernel = try device.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
        compiled += 1;
        const pipeline = Mac.context(device.ctx).kernels.get(desc.kernel).?.pipeline;
        const width: u32 = @intCast(Mac.send(usize, pipeline, "threadExecutionWidth", .{}));
        const launch = try msl.dispatchCodegen(spec, width);
        desc.launch = .{ .grid = launch.groups, .block = launch.local };
    }

    var other = descs[0];
    other.offsets = &.{ @offsetOf(Layout, "other"), 0, @offsetOf(Layout, "k"), @offsetOf(Layout, "v") };
    // The two partial dispatches write disjoint regions, so replay uses a
    // concurrent encoder and must explicitly fence before the combine.
    const graph = (try device.prepareBatch(&.{ descs[0], other, descs[1] })) orelse return error.MissingPreparedBatchSupport;
    defer device.destroyPrepared(graph);
    const ctx = Mac.context(device.ctx);
    const prepared = ctx.prepared.get(graph).?;
    try t.expect(prepared.concurrent);
    if (prepared.indirect) |batch| {
        try t.expectEqual(@as(usize, 1), batch.read_only_count);
        try t.expectEqual(ctx.buffers.get(query).?.raw, batch.resources[0].?);
        try t.expectEqual(ctx.buffers.get(arena).?.raw, batch.resources[1].?);
    }
    // With only one producer, immediate submission can use a serial encoder.
    _ = try device.submitBatch(&descs);
    try device.download(arena, 0, std.mem.asBytes(&data));
    try t.expectEqual(@as(u32, 0x1234), data.prefix);
    try t.expectEqual(@as(u32, 0x5678), data.suffix);
    try t.expectEqual([dim + 2]f32{ 3, 5, 7, 9, std.math.inf(f32), 2 }, data.scratch[0..][0 .. dim + 2].*);
    try t.expectEqual([dim + 2]f32{ 0, 0, 0, 0, -std.math.inf(f32), 0 }, data.scratch[dim + 2 ..][0 .. dim + 2].*);
    try t.expectEqual([queries * dim]f32{ 1.5, 2.5, 3.5, 4.5, 3, 4, 5, 6 }, data.out);

    // Replay sees live buffers rather than a snapshot of the previous result.
    data.out = @splat(std.math.nan(f32));
    data.scratch = @splat(std.math.nan(f32));
    for (&data.v) |*v| v.* += 1;
    try device.upload(arena, 0, std.mem.asBytes(&data));
    _ = try device.submitPrepared(graph);
    try device.download(arena, 0, std.mem.asBytes(&data));
    try t.expectEqual([queries * dim]f32{ 2.5, 3.5, 4.5, 5.5, 4, 5, 6, 7 }, data.out);
    try t.expectEqual(data.scratch, data.other);
}

test "Metal prepared batches own descriptors and replay dependent dispatches" {
    if (builtin.os.tag != .macos) return;
    const t = std.testing;
    const clock = @import("../pal/host_os.zig").platform().clock;
    const device = try init(t.allocator, clock);
    defer device.deinit();

    const source =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void produce(device const uint* in [[buffer(0)]], device uint* tmp [[buffer(1)]],
        \\                    device uint* pad [[buffer(2)]], constant uint& delta [[buffer(8)]],
        \\                    threadgroup uint* scratch [[threadgroup(0)]],
        \\                    uint lane [[thread_index_in_threadgroup]]) {
        \\    scratch[lane] = in[lane] + delta;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    tmp[lane] = scratch[(lane + 1) & 3];
        \\    pad[lane] = 0;
        \\}
        \\kernel void consume(device const uint* tmp [[buffer(0)]], device uint* out [[buffer(1)]],
        \\                    uint i [[thread_position_in_grid]]) { out[i] = tmp[i] * 2; }
    ;
    const produce = try device.compileKernel(.{ .msl_source = .{ .source = source, .entry = "produce" } });
    defer device.destroyKernel(produce);
    const consume = try device.compileKernel(.{ .msl_source = .{ .source = source, .entry = "consume" } });
    defer device.destroyKernel(consume);
    const offset = 256;
    const input = try device.allocBuffer(offset + 16, .host_shared);
    defer device.freeBuffer(input);
    const tmp = try device.allocBuffer(offset + 16, .host_shared);
    defer device.freeBuffer(tmp);
    const out = try device.allocBuffer(16, .host_shared);
    defer device.freeBuffer(out);
    const pad = try device.allocBuffer(16, .host_shared);
    defer device.freeBuffer(pad);

    var delta: u32 = 3;
    var bindings = [_]hal.BufferId{ input, tmp, pad };
    var offsets = [_]u64{ offset, offset, 0 };
    var descs = [_]hal.DispatchDesc{
        .{
            .kernel = produce,
            .buffers = &bindings,
            .offsets = &offsets,
            .push_constants = std.mem.asBytes(&delta),
            .launch = .{ .block = .{ 4, 1, 1 }, .shared_mem_bytes = 16 },
            .barrier_before = false,
        },
        .{
            .kernel = consume,
            .buffers = &.{ tmp, out },
            .offsets = &.{ offset, 0 },
            .launch = .{ .block = .{ 4, 1, 1 } },
        },
    };
    const values: [4]u32 = .{ 1, 2, 4, 8 };
    try device.upload(input, offset, std.mem.asBytes(&values));
    const zero: [4]u32 = @splat(0);
    try device.upload(out, 0, std.mem.asBytes(&zero));
    var invalid = descs[1];
    invalid.kernel = 0;
    try t.expectError(error.InvalidKernelId, device.prepareBatch(&.{ descs[0], invalid }));
    const first = (try device.prepareBatch(&descs)) orelse return error.MissingPreparedBatchSupport;
    defer device.destroyPrepared(first);
    delta = 13;
    const second = (try device.prepareBatch(&descs)) orelse return error.MissingPreparedBatchSupport;
    defer device.destroyPrepared(second);
    try t.expect(first != second);
    var result: [4]u32 = undefined;
    try device.download(out, 0, std.mem.asBytes(&result));
    try t.expectEqual(zero, result); // Preparing does not execute GPU work.
    _ = try device.submitBatch(&descs);
    try device.download(out, 0, std.mem.asBytes(&result));
    try t.expectEqual([4]u32{ 30, 34, 42, 28 }, result);

    // Invalidate all the original caller storage without affecting replay.
    delta = 99;
    bindings[0] = 0;
    offsets[1] = 0;
    descs[1].launch.block = .{ 0, 0, 0 };
    _ = try device.submitPrepared(first);
    try device.download(out, 0, std.mem.asBytes(&result));
    try t.expectEqual([4]u32{ 10, 14, 22, 8 }, result);
    _ = try device.submitPrepared(second);
    try device.download(out, 0, std.mem.asBytes(&result));
    try t.expectEqual([4]u32{ 30, 34, 42, 28 }, result);
    const updated: [4]u32 = .{ 5, 6, 7, 8 };
    try device.upload(input, offset, std.mem.asBytes(&updated));
    _ = try device.submitPrepared(first);
    try device.download(out, 0, std.mem.asBytes(&result));
    try t.expectEqual([4]u32{ 18, 20, 22, 16 }, result);

    const empty = (try device.prepareBatch(&.{})) orelse return error.MissingPreparedBatchSupport;
    try t.expectEqual(hal.SubmitTiming{}, try device.submitPrepared(empty));
    device.destroyPrepared(empty);
    try t.expectError(error.InvalidGraphId, device.submitPrepared(empty));
}
