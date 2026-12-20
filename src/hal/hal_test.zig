//! Standalone live HAL/PAL tests (run from the repository root). Zig 0.17
//! confines imports to the module directory, so bind the unchanged relative
//! cross-directory imports to explicit modules:
//! zig test -O ReleaseFast -mcpu=native -lc -framework Metal -framework Foundation -framework IOKit \
//!   --dep ../core/caps.zig=caps --dep ../pal/pal.zig=pal --dep ../pal/host_os.zig=host_os \
//!   -Mroot=src/hal/hal_test.zig -Mcaps=src/core/caps.zig -Mpal=src/pal/pal.zig \
//!   --dep ../core/caps.zig=caps --dep pal.zig=pal -Mhost_os=src/pal/host_os.zig
//! Omit the frameworks on non-macOS targets; an installed Vulkan loader is optional.
const std = @import("std");
const builtin = @import("builtin");
const hal = @import("device.zig");
const caps = @import("../core/caps.zig");
const host_os = @import("../pal/host_os.zig");
const cpu = @import("cpu.zig");
const metal = @import("metal.zig");
const vulkan = @import("vulkan.zig");
const t = std.testing;

fn expectFailure(result: anyerror!void) !void {
    if (result) |_| return error.ExpectedFailure else |_| {}
}

test "host PAL: positional reads, mappings, monotonic time and host queries" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const sparse = builtin.os.tag != .windows;
    const far: u64 = if (sparse) (1 << 32) + 77 else 128;
    const payload = "Zord filesystem fixture";
    const tail = "sparse-tail";
    const file = try tmp.dir.createFile(t.io, "payload", .{});
    {
        defer file.close(t.io);
        try file.writePositionalAll(t.io, payload, 0);
        try file.writePositionalAll(t.io, tail, far);
    }
    var path: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPathFile(t.io, "payload", &path);
    const host = host_os.platform();
    const mapped = blk: {
        const h = try host.io.openRead(path[0..path_len]);
        defer host.io.close(h);
        try t.expectEqual(far + tail.len, try host.io.fileSize(h));
        var dst: [tail.len]u8 = undefined;
        try host.io.preadAll(h, far, &dst);
        try t.expectEqualStrings(tail, &dst);
        try expectFailure(host.io.preadAll(h, far + tail.len - 1, &dst));
        try expectFailure(host.io.preadAll(h, std.math.maxInt(u64) - 1, &dst));
        const empty = try host.io.mapReadOnly(h, 0);
        defer empty.deinit();
        try t.expectEqual(@as(usize, 0), empty.len);
        break :blk try host.io.mapReadOnly(h, payload.len);
    };
    defer mapped.deinit();
    try t.expectEqualStrings(payload, mapped.slice());
    const start = host.clock.nowNs();
    try t.io.sleep(.fromMilliseconds(2), .awake);
    try t.expect(host.clock.nowNs() > start);
    const ram = try host_os.hostRamBytes();
    const cores = try host_os.cpuCores();
    const simd = try host_os.cpuSimdBits();
    try t.expect(ram.value > 0);
    try t.expect(cores.value > 0);
    try t.expectEqual(caps.Provenance.queried, ram.provenance);
    try t.expectEqual(caps.Provenance.queried, cores.provenance);
    try t.expectEqual(caps.Provenance.queried, simd.provenance);
}

const width = 64;
const data_offset = 256;

fn cpuAdd(buffers: []const [*]u8, push: []const u8, grid: [3]u32) void {
    const lhs: [*]const u32 = @ptrCast(@alignCast(buffers[0]));
    const rhs: [*]const u32 = @ptrCast(@alignCast(buffers[1]));
    const out: [*]u32 = @ptrCast(@alignCast(buffers[2]));
    const delta = std.mem.readInt(u32, push[0..4], builtin.cpu.arch.endian());
    for (0..grid[0] * width) |i| out[i] = lhs[i] + rhs[i] + delta;
}

const metal_add =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void vector_add(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]],
    \\                       device uint* c [[buffer(2)]], constant uint& delta [[buffer(8)]],
    \\                       uint i [[thread_position_in_grid]]) { c[i] = a[i] + b[i] + delta; }
;

fn runBatch(device: hal.Device, source: hal.KernelSource) !hal.SubmitTiming {
    const kernel = try device.compileKernel(source);
    defer device.destroyKernel(kernel);
    const n = width * 2;
    const payload_bytes = n * @sizeOf(u32);
    const bytes = data_offset + payload_bytes;
    var ids: [4]hal.BufferId = undefined;
    var allocated: usize = 0;
    defer for (ids[0..allocated]) |id| device.freeBuffer(id);
    for (&ids) |*id| {
        id.* = try device.allocBuffer(bytes, .host_shared);
        allocated += 1;
    }
    var a: [n]u32 = undefined;
    var b: [n]u32 = undefined;
    for (&a, &b, 0..) |*x, *y, i| {
        x.* = @intCast(i * 3);
        y.* = @intCast(i * 7 + 1);
    }
    try device.upload(ids[0], data_offset, std.mem.asBytes(&a));
    try device.upload(ids[1], data_offset, std.mem.asBytes(&b));
    try expectFailure(device.upload(ids[0], std.math.maxInt(u64), "!"));
    var out: [n]u32 = @splat(0xdeadbeef);
    try device.upload(ids[2], data_offset, std.mem.asBytes(&out));
    const delta: u32 = 23;
    const launch: hal.LaunchConfig = .{ .grid = .{ 2, 1, 1 }, .block = .{ width, 1, 1 } };
    const first: hal.DispatchDesc = .{
        .kernel = kernel,
        .buffers = &.{ ids[0], ids[1], ids[2] },
        .offsets = &.{ data_offset, data_offset, data_offset },
        .push_constants = std.mem.asBytes(&delta),
        .launch = launch,
        .barrier_before = false,
    };
    var second = first;
    second.buffers = &.{ ids[2], ids[1], ids[3] };
    second.barrier_before = true;
    var invalid = second;
    invalid.kernel = 0;
    if (device.submitBatch(&.{ first, invalid })) |_| return error.ExpectedInvalidKernel else |_| {}
    try device.download(ids[2], data_offset, std.mem.asBytes(&out));
    for (out) |x| try t.expectEqual(@as(u32, 0xdeadbeef), x);

    const timing = try device.submitBatch(&.{ first, second });
    try device.download(ids[3], data_offset, std.mem.asBytes(&out));
    for (out, a, b) |got, x, y| try t.expectEqual(x + y + y + delta + delta, got);
    if (device.kind() == .cpu) {
        try t.expectEqual(@as(u64, 0), timing.gpu_ns);
    } else {
        try t.expect(timing.gpu_ns > 0);
        try t.expect(timing.host_ns > 0);
    }
    return timing;
}

fn checkCaps(c: caps.DeviceCaps, backend: caps.BackendKind) !void {
    try t.expectEqual(backend, c.fingerprint.backend);
    try t.expect(c.compute_units.value > 0);
    try t.expect(c.warp_size.value > 0);
    try t.expect(c.max_workgroup_threads.value > 0);
    try t.expect(c.vram_bytes.value > 0);
    inline for (comptime std.meta.fieldNames(caps.DeviceCaps)) |name| {
        const T = @FieldType(caps.DeviceCaps, name);
        if (T != caps.HardwareFingerprint) {
            const field = @field(c, name);
            if (@typeInfo(T) == .optional) {
                if (field) |v| try t.expect(v.provenance == .queried or v.provenance == .measured);
            } else try t.expect(field.provenance == .queried or field.provenance == .measured);
        }
    }
    for ([_]caps.Tracked(f64){ c.dram_bw_gbs, c.l2_bw_gbs, c.launch_overhead_us, c.graph_launch_overhead_us }) |roof| {
        try t.expectEqual(caps.Provenance.measured, roof.provenance);
        try t.expect(roof.value > 0 and std.math.isFinite(roof.value));
    }
    if (c.supports_fp16.value) {
        try t.expectEqual(caps.Provenance.measured, c.fp16_tflops.provenance);
        try t.expect(c.fp16_tflops.value > 0 and std.math.isFinite(c.fp16_tflops.value));
    }
    if (backend != .cpu) {
        try t.expectEqual(caps.Provenance.measured, c.shared_bw_gbs.provenance);
        try t.expect(c.shared_bw_gbs.value > 0 and std.math.isFinite(c.shared_bw_gbs.value));
    }
}

fn printCaps(c: caps.DeviceCaps, timing: hal.SubmitTiming) void {
    std.debug.print("\n  {s}: {d} compute units, batch {d} GPU ns; measured {d:.2} GB/s DRAM, {d:.2} GB/s cache, {d:.2} GB/s workgroup, {d:.2} us launch, {d:.2} us/node batched, {d:.3} FP16 TFLOPS\n", .{
        @tagName(c.fingerprint.backend), c.compute_units.value,            timing.gpu_ns,
        c.dram_bw_gbs.value,             c.l2_bw_gbs.value,                c.shared_bw_gbs.value,
        c.launch_overhead_us.value,      c.graph_launch_overhead_us.value, c.fp16_tflops.value,
    });
}

test "CPU HAL: memory transfers, ordered callbacks, and complete queried caps" {
    const device = try cpu.init(t.allocator, host_os.platform().clock);
    defer device.deinit();
    const timing = try runBatch(device, .{ .cpu_fn = cpuAdd });
    const c = try device.queryCaps();
    try checkCaps(c, .cpu);
    try t.expectEqualDeep(c, try device.queryCaps());
    printCaps(c, timing);
}

test "Metal HAL: in-memory MSL JIT, vector add batch, and measured roofs" {
    if (builtin.os.tag != .macos) {
        try t.expectError(error.BackendUnavailable, metal.init(t.allocator, host_os.platform().clock));
        return;
    }
    const device = try metal.init(t.allocator, host_os.platform().clock);
    defer device.deinit();
    const timing = try runBatch(device, .{ .msl_source = .{ .source = metal_add, .entry = "vector_add" } });
    const c = try device.queryCaps();
    try checkCaps(c, .metal);
    try t.expectEqualDeep(c, try device.queryCaps());
    printCaps(c, timing);
}

test "Metal HAL: dynamic threadgroup storage is required and visible across lanes" {
    if (builtin.os.tag != .macos) return;
    const device = try metal.init(t.allocator, host_os.platform().clock);
    defer device.deinit();
    const kernel = try device.compileKernel(.{ .msl_source = .{
        .entry = "scratch_round_trip",
        .source =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void scratch_round_trip(device uint* out [[buffer(0)]], threadgroup uint* s [[threadgroup(0)]],
        \\                               uint lane [[thread_index_in_threadgroup]]) {
        \\    s[lane] = lane + 5;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    out[lane] = s[(lane + 7) & 63];
        \\}
        ,
    } });
    defer device.destroyKernel(kernel);
    var result: [width]u32 = undefined;
    const buffer = try device.allocBuffer(@sizeOf(@TypeOf(result)), .host_shared);
    defer device.freeBuffer(buffer);
    var dispatch: hal.DispatchDesc = .{ .kernel = kernel, .buffers = &.{buffer}, .launch = .{}, .barrier_before = false };
    try t.expectError(error.InvalidThreadgroupMemory, device.submitBatch(&.{dispatch}));
    dispatch.launch.shared_mem_bytes = @sizeOf(@TypeOf(result));
    _ = try device.submitBatch(&.{dispatch});
    try device.download(buffer, 0, std.mem.asBytes(&result));
    for (result, 0..) |got, i| try t.expectEqual(@as(u32, @intCast(((i + 7) & 63) + 5)), got);
}

fn openVulkanTest() !hal.Device {
    return vulkan.init(t.allocator, host_os.platform().clock) catch |err| switch (err) {
        error.BackendUnavailable => error.SkipZigTest,
        else => err,
    };
}

test "Vulkan HAL: raw SPIR-V, descriptor offsets, vector add batch and caps" {
    const device = try openVulkanTest();
    defer device.deinit();
    const timing = try runBatch(device, .{ .spirv_words = .{ .words = &vulkan_add, .entry = "main" } });
    const c = try device.queryCaps();
    try checkCaps(c, .vulkan);
    try t.expectEqualDeep(c, try device.queryCaps());
    printCaps(c, timing);
}

test "Vulkan HAL: descriptor cache grows across pools and survives resubmission" {
    const device = try openVulkanTest();
    defer device.deinit();
    const kernel = try device.compileKernel(.{ .spirv_words = .{ .words = &vulkan_add, .entry = "main" } });
    defer device.destroyKernel(kernel);
    const dispatch_count = 130; // More than one descriptor pool's 128 sets.
    const n = dispatch_count * width;
    const bytes = n * @sizeOf(u32);
    const input = try t.allocator.alloc(u32, n);
    defer t.allocator.free(input);
    const output = try t.allocator.alloc(u32, n);
    defer t.allocator.free(output);
    for (input, 0..) |*x, i| x.* = @intCast(i);
    const src = try device.allocBuffer(bytes, .host_shared);
    defer device.freeBuffer(src);
    const dst = try device.allocBuffer(bytes, .host_shared);
    defer device.freeBuffer(dst);
    try device.upload(src, 0, std.mem.sliceAsBytes(input));
    const buffers = [_]hal.BufferId{ src, src, dst };
    const delta: u32 = 42;
    var offsets: [dispatch_count][3]u64 = undefined;
    var batch: [dispatch_count]hal.DispatchDesc = undefined;
    for (&batch, &offsets, 0..) |*desc, *offs, i| {
        offs.* = @splat(i * width * @sizeOf(u32));
        desc.* = .{
            .kernel = kernel,
            .buffers = &buffers,
            .offsets = offs,
            .push_constants = std.mem.asBytes(&delta),
            .launch = .{},
            .barrier_before = true,
        };
    }
    for (0..2) |_| {
        @memset(output, 0xdeadbeef);
        try device.upload(dst, 0, std.mem.sliceAsBytes(output));
        _ = try device.submitBatch(&batch);
        try device.download(dst, 0, std.mem.sliceAsBytes(output));
        for (output, input) |got, x| try t.expectEqual(x * 2 + delta, got);
    }
}

// Compiled to Vulkan 1.1 words at development time; see probes.zig for commands.
// #version 450
// layout(local_size_x=64) in;
// layout(push_constant) uniform Params { uint delta; } args;
// layout(set=0, binding=0, std430) readonly buffer InputA { uint a[]; };
// layout(set=0, binding=1, std430) readonly buffer InputB { uint b[]; };
// layout(set=0, binding=2, std430) writeonly buffer Output { uint c[]; };
// void main() { uint i=gl_GlobalInvocationID.x; c[i]=a[i]+b[i]+args.delta; }
const vulkan_add = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x0000002d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00060010, 0x00000002,
    0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x0000000b, 0x0000001c,
    0x00040047, 0x00000004, 0x00000006, 0x00000004, 0x00030047, 0x00000005, 0x00000002, 0x00040048,
    0x00000005, 0x00000000, 0x00000019, 0x00050048, 0x00000005, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x00000006, 0x00000019, 0x00040047, 0x00000006, 0x00000021, 0x00000002, 0x00040047,
    0x00000006, 0x00000022, 0x00000000, 0x00040047, 0x00000007, 0x00000006, 0x00000004, 0x00030047,
    0x00000008, 0x00000002, 0x00040048, 0x00000008, 0x00000000, 0x00000018, 0x00050048, 0x00000008,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000009, 0x00000018, 0x00040047, 0x00000009,
    0x00000021, 0x00000000, 0x00040047, 0x00000009, 0x00000022, 0x00000000, 0x00040047, 0x0000000a,
    0x00000006, 0x00000004, 0x00030047, 0x0000000b, 0x00000002, 0x00040048, 0x0000000b, 0x00000000,
    0x00000018, 0x00050048, 0x0000000b, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000c,
    0x00000018, 0x00040047, 0x0000000c, 0x00000021, 0x00000001, 0x00040047, 0x0000000c, 0x00000022,
    0x00000000, 0x00030047, 0x0000000d, 0x00000002, 0x00050048, 0x0000000d, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x0000000e, 0x0000000b, 0x00000019, 0x00020013, 0x0000000f, 0x00030021,
    0x00000010, 0x0000000f, 0x00040015, 0x00000011, 0x00000020, 0x00000000, 0x00040017, 0x00000012,
    0x00000011, 0x00000003, 0x00040020, 0x00000013, 0x00000001, 0x00000012, 0x0004003b, 0x00000013,
    0x00000003, 0x00000001, 0x0004002b, 0x00000011, 0x00000014, 0x00000000, 0x00040020, 0x00000015,
    0x00000001, 0x00000011, 0x0003001d, 0x00000004, 0x00000011, 0x0003001e, 0x00000005, 0x00000004,
    0x00040020, 0x00000016, 0x0000000c, 0x00000005, 0x0004003b, 0x00000016, 0x00000006, 0x0000000c,
    0x00040015, 0x00000017, 0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000018, 0x00000000,
    0x0003001d, 0x00000007, 0x00000011, 0x0003001e, 0x00000008, 0x00000007, 0x00040020, 0x00000019,
    0x0000000c, 0x00000008, 0x0004003b, 0x00000019, 0x00000009, 0x0000000c, 0x00040020, 0x0000001a,
    0x0000000c, 0x00000011, 0x0003001d, 0x0000000a, 0x00000011, 0x0003001e, 0x0000000b, 0x0000000a,
    0x00040020, 0x0000001b, 0x0000000c, 0x0000000b, 0x0004003b, 0x0000001b, 0x0000000c, 0x0000000c,
    0x0003001e, 0x0000000d, 0x00000011, 0x00040020, 0x0000001c, 0x00000009, 0x0000000d, 0x0004003b,
    0x0000001c, 0x0000001d, 0x00000009, 0x00040020, 0x0000001e, 0x00000009, 0x00000011, 0x0004002b,
    0x00000011, 0x0000001f, 0x00000040, 0x0004002b, 0x00000011, 0x00000020, 0x00000001, 0x0006002c,
    0x00000012, 0x0000000e, 0x0000001f, 0x00000020, 0x00000020, 0x00050036, 0x0000000f, 0x00000002,
    0x00000000, 0x00000010, 0x000200f8, 0x00000021, 0x00050041, 0x00000015, 0x00000022, 0x00000003,
    0x00000014, 0x0004003d, 0x00000011, 0x00000023, 0x00000022, 0x00060041, 0x0000001a, 0x00000024,
    0x00000009, 0x00000018, 0x00000023, 0x0004003d, 0x00000011, 0x00000025, 0x00000024, 0x00060041,
    0x0000001a, 0x00000026, 0x0000000c, 0x00000018, 0x00000023, 0x0004003d, 0x00000011, 0x00000027,
    0x00000026, 0x00050080, 0x00000011, 0x00000028, 0x00000025, 0x00000027, 0x00050041, 0x0000001e,
    0x00000029, 0x0000001d, 0x00000018, 0x0004003d, 0x00000011, 0x0000002a, 0x00000029, 0x00050080,
    0x00000011, 0x0000002b, 0x00000028, 0x0000002a, 0x00060041, 0x0000001a, 0x0000002c, 0x00000006,
    0x00000018, 0x00000023, 0x0003003e, 0x0000002c, 0x0000002b, 0x000100fd, 0x00010038,
};
