//! Apple Silicon Metal ABI; all resource ownership is explicit. No Obj-C source.
const std = @import("std");

const Obj = ?*anyopaque;
const Sel = *const anyopaque;
extern "objc" fn objc_getClass([*:0]const u8) Obj;
extern "objc" fn sel_registerName([*:0]const u8) Sel;
extern "objc" fn objc_msgSend() void;
extern "objc" fn objc_autoreleasePoolPush() *anyopaque;
extern "objc" fn objc_autoreleasePoolPop(*anyopaque) void;
extern "Metal" fn MTLCreateSystemDefaultDevice() Obj;
extern "c" fn getpagesize() c_int;

// A unique comptime cache for every selector avoids registration on the hot path.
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

fn release(obj: Obj) void {
    send(void, obj, "release", .{});
}

fn nsstring(obj: Obj) []const u8 {
    if (obj == null) return "(no description)";
    const chars = send(?[*:0]const u8, obj, "UTF8String", .{}) orelse return "(invalid string)";
    return std.mem.span(chars);
}

fn logError(action: []const u8, err_obj: Obj) void {
    std.log.err("Metal {s}: {s}", .{ action, nsstring(send(Obj, err_obj, "localizedDescription", .{})) });
}

pub const Pool = struct {
    raw: *anyopaque,

    pub fn init() Pool {
        return .{ .raw = objc_autoreleasePoolPush() };
    }

    pub fn deinit(self: Pool) void {
        objc_autoreleasePoolPop(self.raw);
    }
};

pub const Buffer = struct {
    raw: *anyopaque,
    length: usize,

    pub fn deinit(self: Buffer) void {
        release(self.raw);
    }

    pub fn contents(self: Buffer) []align(16) u8 {
        return send([*]align(16) u8, self.raw, "contents", .{})[0..self.length];
    }

    pub fn binding(self: Buffer) Binding {
        return .{ .buffer = self };
    }
};

pub const Binding = struct {
    buffer: Buffer,
    offset: usize = 0,
};

pub const Device = struct {
    raw: *anyopaque,

    pub fn init() !Device {
        return .{ .raw = MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice };
    }

    pub fn deinit(self: Device) void {
        release(self.raw);
    }

    // Borrowed from the current autorelease pool.
    pub fn name(self: Device) []const u8 {
        return nsstring(send(Obj, self.raw, "name", .{}));
    }

    pub fn hasUnifiedMemory(self: Device) bool {
        return send(bool, self.raw, "hasUnifiedMemory", .{});
    }

    pub fn recommendedMaxWorkingSetSize(self: Device) u64 {
        return send(u64, self.raw, "recommendedMaxWorkingSetSize", .{});
    }

    pub fn maxThreadgroupMemory(self: Device) usize {
        return send(usize, self.raw, "maxThreadgroupMemoryLength", .{});
    }

    pub fn maxBufferLength(self: Device) usize {
        return send(usize, self.raw, "maxBufferLength", .{});
    }

    pub fn newQueue(self: Device) !Queue {
        return .{ .raw = send(Obj, self.raw, "newCommandQueue", .{}) orelse return error.NoMetalQueue };
    }

    pub fn newBuffer(self: Device, length: usize) !Buffer {
        if (length == 0 or length > self.maxBufferLength()) return error.InvalidBufferLength;
        return .{
            .raw = send(Obj, self.raw, "newBufferWithLength:options:", .{ length, @as(usize, 0) }) orelse return error.MetalAllocationFailed,
            .length = length,
        };
    }

    pub fn copyBuffer(self: Device, bytes: []const u8) !Buffer {
        const buf = try self.newBuffer(bytes.len);
        @memcpy(buf.contents(), bytes);
        return buf;
    }

    /// Wrap a whole mmap mapping, starting on a VM page boundary; the system
    /// maps the final page even when bytes.len ends in the middle of that page.
    /// Keep the mapping alive until the returned buffer AND all GPU uses end.
    /// Only bind this buffer as a read-only resource for read-only mappings.
    pub fn mapBuffer(self: Device, bytes: []const u8) !Buffer {
        if (bytes.len == 0) return error.InvalidBufferLength;
        const page: usize = @intCast(getpagesize());
        if (self.hasUnifiedMemory() and @intFromPtr(bytes.ptr) % page == 0) {
            const length = std.mem.alignForward(usize, bytes.len, page);
            if (length <= self.maxBufferLength()) {
                if (send(Obj, self.raw, "newBufferWithBytesNoCopy:length:options:deallocator:", .{
                    bytes.ptr, length, @as(usize, 0), @as(Obj, null),
                })) |raw| return .{ .raw = raw, .length = bytes.len };
            }
        }
        return self.copyBuffer(bytes);
    }

    pub fn loadLibrary(self: Device, bytes: []const u8) !Library {
        // newLibraryWithData accepts dispatch_data_t, not NSData.
        const data = dispatch_data_create(bytes.ptr, bytes.len, null, null) orelse return error.LibraryDataAllocationFailed;
        defer dispatch_release(data);
        var err_obj: Obj = null;
        const raw = send(Obj, self.raw, "newLibraryWithData:error:", .{ data, &err_obj }) orelse {
            logError("library load failed", err_obj);
            return error.MetalLibraryLoadFailed;
        };
        return .{ .raw = raw };
    }

    pub fn compileLibrary(self: Device, source: [:0]const u8) !Library {
        const string = send(Obj, objc_getClass("NSString"), "stringWithUTF8String:", .{source.ptr}) orelse return error.InvalidMetalSource;
        var err_obj: Obj = null;
        const raw = send(Obj, self.raw, "newLibraryWithSource:options:error:", .{ string, @as(Obj, null), &err_obj }) orelse {
            logError("shader compilation failed", err_obj);
            return error.MetalLibraryLoadFailed;
        };
        return .{ .raw = raw };
    }
};

extern "c" fn dispatch_data_create([*]const u8, usize, Obj, Obj) Obj;
extern "c" fn dispatch_release(Obj) void;

pub const Library = struct {
    raw: *anyopaque,

    pub fn deinit(self: Library) void {
        release(self.raw);
    }

    pub fn pipeline(self: Library, device: Device, name: [:0]const u8) !Pipeline {
        const string = send(Obj, objc_getClass("NSString"), "stringWithUTF8String:", .{name.ptr});
        const func = send(Obj, self.raw, "newFunctionWithName:", .{string}) orelse {
            std.log.err("Metal function not found: {s}", .{name});
            return error.MetalFunctionNotFound;
        };
        defer release(func);
        var err_obj: Obj = null;
        const raw = send(Obj, device.raw, "newComputePipelineStateWithFunction:error:", .{ func, &err_obj }) orelse {
            logError("compute pipeline creation failed", err_obj);
            return error.MetalPipelineCreationFailed;
        };
        return .{ .raw = raw };
    }
};

pub const Pipeline = struct {
    raw: *anyopaque,

    pub fn deinit(self: Pipeline) void {
        release(self.raw);
    }

    pub fn threadExecutionWidth(self: Pipeline) usize {
        return send(usize, self.raw, "threadExecutionWidth", .{});
    }

    pub fn maxThreads(self: Pipeline) usize {
        return send(usize, self.raw, "maxTotalThreadsPerThreadgroup", .{});
    }
};

pub const Queue = struct {
    raw: *anyopaque,

    pub fn deinit(self: Queue) void {
        release(self.raw);
    }

    // Command buffers and encoders are autoreleased into the caller's pool.
    pub fn commandBuffer(self: Queue) !CommandBuffer {
        return .{ .raw = send(Obj, self.raw, "commandBuffer", .{}) orelse return error.NoMetalCommandBuffer };
    }
};

pub const CommandBuffer = struct {
    raw: *anyopaque,

    pub fn encoder(self: CommandBuffer) !Encoder {
        return .{ .raw = send(Obj, self.raw, "computeCommandEncoder", .{}) orelse return error.NoMetalComputeEncoder };
    }

    pub fn concurrentEncoder(self: CommandBuffer) !Encoder {
        // MTLDispatchTypeConcurrent = 1.
        return .{
            .raw = send(Obj, self.raw, "computeCommandEncoderWithDispatchType:", .{@as(usize, 1)}) orelse return error.NoMetalComputeEncoder,
            .concurrent = true,
        };
    }

    pub fn retain(self: CommandBuffer) void {
        _ = send(Obj, self.raw, "retain", .{});
    }

    pub fn releaseRetained(self: CommandBuffer) void {
        release(self.raw);
    }

    pub fn commit(self: CommandBuffer) void {
        send(void, self.raw, "commit", .{});
    }

    pub fn wait(self: CommandBuffer) !f64 {
        send(void, self.raw, "waitUntilCompleted", .{});
        if (send(usize, self.raw, "status", .{}) != 4) {
            logError("command buffer execution failed", send(Obj, self.raw, "error", .{}));
            return error.MetalExecutionFailed;
        }
        const start = send(f64, self.raw, "GPUStartTime", .{});
        const end = send(f64, self.raw, "GPUEndTime", .{});
        if (!std.math.isFinite(start) or !std.math.isFinite(end) or start <= 0 or end <= start)
            return error.MetalGpuTimestampUnavailable;
        return end - start;
    }

    pub fn submitAndWait(self: CommandBuffer) !f64 {
        self.commit();
        return self.wait();
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

/// State for one encoder only. setBytes invalidates the corresponding
/// entry; no cache is carried across command buffers or object lifetimes.
pub const BindingCache = struct {
    pipeline: ?*anyopaque = null,
    buffers: [12]?Binding = @splat(null),
};

pub const Encoder = struct {
    raw: *anyopaque,
    concurrent: bool = false,
    cache: ?*BindingCache = null,

    pub inline fn synchronize(self: Encoder) void {
        if (self.concurrent) self.barrier();
    }

    pub fn end(self: Encoder) void {
        send(void, self.raw, "endEncoding", .{});
    }

    pub fn setPipeline(self: Encoder, pipe: Pipeline) void {
        if (self.cache) |cache| {
            if (cache.pipeline == pipe.raw) return;
            cache.pipeline = pipe.raw;
        }
        send(void, self.raw, "setComputePipelineState:", .{pipe.raw});
    }

    pub fn setBuffer(self: Encoder, index: usize, binding: Binding) void {
        std.debug.assert(binding.offset < binding.buffer.length);
        if (self.cache) |cache| if (index < cache.buffers.len) {
            const previous = cache.buffers[index];
            cache.buffers[index] = binding;
            if (previous) |prev| {
                if (prev.buffer.raw == binding.buffer.raw) {
                    if (prev.offset != binding.offset) send(void, self.raw, "setBufferOffset:atIndex:", .{ binding.offset, index });
                    return;
                }
            }
        };
        send(void, self.raw, "setBuffer:offset:atIndex:", .{ binding.buffer.raw, binding.offset, index });
    }

    pub fn setBytes(self: Encoder, index: usize, bytes: []const u8) void {
        std.debug.assert(bytes.len > 0 and bytes.len < 4096);
        if (self.cache) |cache| {
            if (index < cache.buffers.len) cache.buffers[index] = null;
        }
        send(void, self.raw, "setBytes:length:atIndex:", .{ bytes.ptr, bytes.len, index });
    }

    pub fn setThreadgroupMemory(self: Encoder, index: usize, length: usize) void {
        send(void, self.raw, "setThreadgroupMemoryLength:atIndex:", .{ length, index });
    }

    pub fn dispatchThreads(self: Encoder, grid: Size, group: Size) void {
        send(void, self.raw, "dispatchThreads:threadsPerThreadgroup:", .{ grid, group });
    }

    pub fn dispatchGroups(self: Encoder, grid: Size, group: Size) void {
        send(void, self.raw, "dispatchThreadgroups:threadsPerThreadgroup:", .{ grid, group });
    }

    pub fn barrier(self: Encoder) void {
        send(void, self.raw, "memoryBarrierWithScope:", .{@as(usize, 1)}); // MTLBarrierScopeBuffers
    }
};

test "one Metal command buffer dispatches dependent stages into shared memory" {
    const pool = Pool.init();
    defer pool.deinit();
    const device = try Device.init();
    defer device.deinit();
    try std.testing.expect(device.hasUnifiedMemory());
    const library = try device.compileLibrary(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void transform(device uint* x [[buffer(0)]], constant uint& n [[buffer(1)]], uint t [[thread_position_in_grid]]) { x[t] = x[t] * 2 + n; }
    );
    defer library.deinit();
    const pipe = try library.pipeline(device, "transform");
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const buf = try device.newBuffer(@sizeOf(u32) * 32);
    defer buf.deinit();
    const out = std.mem.bytesAsSlice(u32, buf.contents());
    @memset(out, 1);
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    enc.setPipeline(pipe);
    enc.setBuffer(0, buf.binding());
    enc.setBytes(1, std.mem.asBytes(&@as(u32, 5)));
    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    enc.barrier();
    enc.dispatchThreads(.{ .width = 32 }, .{ .width = 32 });
    enc.end();
    _ = try cmd.submitAndWait();
    for (out) |x| try std.testing.expectEqual(@as(u32, 19), x);
}

test "encoder cache tracks offsets and invalidates after inline bytes" {
    const pool = Pool.init();
    defer pool.deinit();
    const device = try Device.init();
    defer device.deinit();
    const library = try device.compileLibrary(
        \\#include <metal_stdlib>
        \\kernel void copy_value(device uint* out [[buffer(0)]], constant uint& v [[buffer(1)]]) { out[0] = v; }
    );
    defer library.deinit();
    const pipe = try library.pipeline(device, "copy_value");
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const dest = try device.newBuffer(4 * @sizeOf(u32));
    defer dest.deinit();
    // Constant argument offsets are 16-byte aligned, including in this test.
    const src = try device.newBuffer(32);
    defer src.deinit();
    const src_u32 = std.mem.bytesAsSlice(u32, src.contents());
    src_u32[0] = 11;
    src_u32[4] = 22;
    const cmd = try queue.commandBuffer();
    var enc = try cmd.encoder();
    var cache: BindingCache = .{};
    enc.cache = &cache;
    for (0..4) |i| {
        enc.setPipeline(pipe);
        enc.setBuffer(0, .{ .buffer = dest, .offset = i * @sizeOf(u32) });
        if (i == 2) enc.setBytes(1, std.mem.asBytes(&@as(u32, 33))) else enc.setBuffer(1, .{ .buffer = src, .offset = if (i == 0) 0 else 16 });
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 1 });
    }
    enc.end();
    _ = try cmd.submitAndWait();
    try std.testing.expectEqualSlices(u32, &.{ 11, 22, 33, 22 }, std.mem.bytesAsSlice(u32, dest.contents()));
}
