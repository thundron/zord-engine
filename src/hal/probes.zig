//! Synchronous, effective throughput probes. Cache and DRAM numbers are working-set
//! measurements, not isolated physical-interface counters; cache residency is not
//! guaranteed. GPU bandwidth/FP16 use GPU time only, launch cost uses wall time.
const std = @import("std");
const hal = @import("device.zig");
const caps = @import("../core/caps.zig");
const pal = @import("../pal/pal.zig");

pub const Options = struct {
    block_threads: u32,
    supports_fp16: bool,
    shared_mem_bytes: u32,
    /// Reported cache sizes, not assumed residency of a particular working set.
    l2_bytes: ?u64 = null,
    last_level_bytes: ?u64 = null,
    /// A wall clock lets the CPU path aggregate sub-tick launch samples.
    clock: ?pal.Clock = null,
};

pub const Roofs = struct {
    dram_bw_gbs: caps.Tracked(f64),
    l2_bw_gbs: caps.Tracked(f64),
    shared_bw_gbs: caps.Tracked(f64),
    launch_overhead_us: caps.Tracked(f64),
    graph_launch_overhead_us: caps.Tracked(f64),
    fp16_tflops: caps.Tracked(f64),
};

const mib = 1024 * 1024;
const lanes = 64;
const repeats = 5;
const minimum_sample_ns = 1;
const Kernel = enum { copy, shared, fp16, empty };
const Params = [4]u32;

/// Does not call queryCaps. Backends can cache this successful result alongside
/// their static driver properties. Unsupported facilities are explicitly queried
/// zeroes rather than fabricated measurements; timing or dispatch failures propagate.
pub fn measure(device: hal.Device, options: Options) !Roofs {
    if (device.kind() != .cpu and options.block_threads < lanes) return error.ProbeWorkgroupUnsupported;
    const cache = options.l2_bytes orelse 0;
    const last_level = @max(cache, options.last_level_bytes orelse 0);
    const twice_llc = std.math.mul(u64, last_level, 2) catch return error.ProbeWorkingSetTooLarge;
    const hint = std.math.add(u64, twice_llc, mib) catch return error.ProbeWorkingSetTooLarge;
    // 128 MiB per GPU buffer when no larger working set is indicated by a
    // real cache query. This still fits Vulkan's required storage range.
    const stream_floor: u64 = if (device.kind() == .cpu and last_level != 0) 64 * mib else 128 * mib;
    const large = std.math.cast(usize, @max(stream_floor, hint)) orelse return error.ProbeWorkingSetTooLarge;
    const small = if (cache != 0) @min(mib, cache / 4) else mib;
    if (small < 16) return error.ProbeWorkingSetTooSmall;
    const copy = try compile(device, .copy);
    defer device.destroyKernel(copy);
    const dram = try bandwidth(device, copy, large & ~@as(usize, 15), 1);
    const l2 = try bandwidth(device, copy, @as(usize, @intCast(small)) & ~@as(usize, 15), 16);
    const shared = if (options.shared_mem_bytes >= 2 * lanes * @sizeOf(u32) and device.kind() != .cpu)
        tracked(try sharedBandwidth(device), .measured)
    else
        tracked(0, .queried);
    const fp16 = if (options.supports_fp16)
        tracked(try fp16Throughput(device), .measured)
    else
        tracked(0, .queried);
    const launches = try launchCosts(device, options.clock);
    return .{
        .dram_bw_gbs = tracked(dram, .measured),
        .l2_bw_gbs = tracked(l2, .measured),
        .shared_bw_gbs = shared,
        .launch_overhead_us = tracked(launches.single, .measured),
        .graph_launch_overhead_us = tracked(launches.batch, .measured),
        .fp16_tflops = fp16,
    };
}

fn tracked(value: f64, provenance: caps.Provenance) caps.Tracked(f64) {
    return caps.Tracked(f64).init(value, provenance);
}

fn ratio(numerator: u64, denominator: u64) f64 {
    return @as(f64, @floatFromInt(numerator)) / @as(f64, @floatFromInt(denominator));
}

fn bestTime(device: hal.Device, batch: []const hal.DispatchDesc, host: bool) !u64 {
    _ = try device.submitBatch(batch); // Warm pipeline, buffers, descriptors and clocks.
    var best: ?u64 = null;
    for (0..repeats) |_| {
        const timing = try device.submitBatch(batch);
        const sample = if (host or device.kind() == .cpu) timing.host_ns else timing.gpu_ns;
        if (sample >= minimum_sample_ns) best = @min(best orelse sample, sample);
    }
    return best orelse error.ProbeTimingUnavailable;
}

fn bandwidth(device: hal.Device, kernel: hal.KernelId, len: usize, passes: u32) !f64 {
    const vectors = std.math.cast(u32, len / 16) orelse return error.ProbeWorkingSetTooLarge;
    // Leave room for the shader's last strided-index increment without wraparound.
    if (vectors > std.math.maxInt(u32) - 65536) return error.ProbeWorkingSetTooLarge;
    const a = try device.allocBuffer(len, .device_local);
    defer device.freeBuffer(a);
    const b = try device.allocBuffer(len, .device_local);
    defer device.freeBuffer(b);

    // Prefault source pages and make the result observable. A real copy reads
    // and writes len bytes per pass. The warmup faults destination pages in.
    var seed: [64 * 1024]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x362b4fa7);
    prng.random().bytes(&seed);
    var pos: usize = 0;
    while (pos < len) : (pos += @min(seed.len, len - pos))
        try device.upload(a, pos, seed[0..@min(seed.len, len - pos)]);
    const group_limit: u32 = if (passes == 1) 1024 else 256;
    const groups = @min((vectors + lanes - 1) / lanes, group_limit);
    const p: Params = .{ vectors, groups * lanes, passes, 0 };
    const d: hal.DispatchDesc = .{
        .kernel = kernel,
        .buffers = &.{ a, b },
        .push_constants = std.mem.asBytes(&p),
        .launch = .{ .grid = .{ groups, 1, 1 }, .block = .{ lanes, 1, 1 } },
        .barrier_before = false,
    };
    const ns = try bestTime(device, &.{d}, false);
    var result: [16]u8 = undefined;
    for ([_]usize{ 0, len - result.len }) |offset| {
        try device.download(b, offset, &result);
        const start = offset % seed.len;
        if (!std.mem.eql(u8, &result, seed[start..][0..result.len])) return error.ProbeIncorrectResult;
    }
    return ratio(@as(u64, len) * 2 * passes, ns); // byte/ns == GB/s
}

fn sharedBandwidth(device: hal.Device) !f64 {
    const groups = 1024;
    const iterations = 1024;
    const kernel = try compile(device, .shared);
    defer device.destroyKernel(kernel);
    const buffer = try device.allocBuffer(groups * lanes * @sizeOf(u32), .device_local);
    defer device.freeBuffer(buffer);
    const p: Params = .{ iterations, 0, 0, 0 };
    const ns = try bestTime(device, &.{.{
        .kernel = kernel,
        .buffers = &.{buffer},
        .push_constants = std.mem.asBytes(&p),
        .launch = .{ .grid = .{ groups, 1, 1 }, .block = .{ lanes, 1, 1 } },
        .barrier_before = false,
    }}, false);
    var sample: u32 = 0;
    try device.download(buffer, 0, std.mem.asBytes(&sample));
    // Compute the first lane's final value by tracing the permutation backwards.
    var lane: u32 = 0;
    var sum: u32 = 0;
    var i: u32 = iterations;
    while (i != 0) {
        i -= 1;
        sum += lane;
        lane = (lane + 1 + (i & 7)) & 63;
    }
    if (sample != sum + lane) return error.ProbeIncorrectResult;
    // One cross-lane read plus one threadgroup write per lane per iteration;
    // the measured rate includes synchronization cost.
    return ratio(groups * lanes * iterations * 2 * @sizeOf(u32), ns);
}

fn fp16Throughput(device: hal.Device) !f64 {
    // A longer GPU loop keeps timestamp granularity and startup latency
    // small relative to the sampled interval.
    const iterations: u32 = if (device.kind() == .cpu) 512 else 4096;
    const groups: u32 = if (device.kind() == .cpu) 16 else 1024;
    const items = groups * lanes;
    const kernel = try compile(device, .fp16);
    defer device.destroyKernel(kernel);
    const buffer = try device.allocBuffer(items * @sizeOf(f32), .device_local);
    defer device.freeBuffer(buffer);
    const p: Params = .{ iterations, @bitCast(@as(f32, 0.999)), @bitCast(@as(f32, 0.0007)), 0 };
    const ns = try bestTime(device, &.{.{
        .kernel = kernel,
        .buffers = &.{buffer},
        .push_constants = std.mem.asBytes(&p),
        .launch = .{ .grid = .{ groups, 1, 1 }, .block = .{ lanes, 1, 1 } },
        .barrier_before = false,
    }}, false);
    var sample: f32 = 0;
    try device.download(buffer, 0, std.mem.asBytes(&sample));
    const mul: f16 = @floatCast(@as(f32, @bitCast(p[1])));
    const add: f16 = @floatCast(@as(f32, @bitCast(p[2])));
    var expected: f32 = 0;
    for (0..32) |i| {
        var v: f16 = @as(f16, @floatFromInt(i / 4)) * 0.125 + @as(f16, @floatFromInt(i % 4)) * 0.015625;
        for (0..iterations) |_| v = @mulAdd(f16, v, mul, add);
        expected += v;
    }
    // Final reduction order may differ between backends.
    if (!std.math.isFinite(sample) or @abs(sample - expected) > expected * 0.01) return error.ProbeIncorrectResult;
    // Eight independent f16x4 FMAs, each counting 2 FLOPs per lane.
    return ratio(@as(u64, items) * iterations * 8 * 4 * 2, ns) / 1000;
}

fn launchCosts(device: hal.Device, clock: ?pal.Clock) !struct { single: f64, batch: f64 } {
    const kernel = try compile(device, .empty);
    defer device.destroyKernel(kernel);
    const d: hal.DispatchDesc = .{ .kernel = kernel, .buffers = &.{}, .launch = .{}, .barrier_before = false };
    const batch: [32]hal.DispatchDesc = @splat(d);
    return .{ .single = try launchCost(device, &.{d}, clock), .batch = try launchCost(device, &batch, clock) };
}

fn launchCost(device: hal.Device, batch: []const hal.DispatchDesc, clock: ?pal.Clock) !f64 {
    // The graph path uses one batch submission; report amortized cost per node.
    if (device.kind() == .cpu) if (clock) |wall| {
        _ = try device.submitBatch(batch);
        const samples = 256;
        var best: ?u64 = null;
        for (0..repeats) |_| {
            const start = wall.nowNs();
            for (0..samples) |_| _ = try device.submitBatch(batch);
            const elapsed = wall.nowNs() -| start;
            if (elapsed != 0) best = @min(best orelse elapsed, elapsed);
        }
        return ratio(best orelse return error.ProbeTimingUnavailable, samples * batch.len * 1000);
    };
    return ratio(try bestTime(device, batch, true), batch.len * 1000);
}

fn compile(device: hal.Device, which: Kernel) !hal.KernelId {
    return device.compileKernel(switch (device.kind()) {
        .metal => .{ .msl_source = .{ .source = msl, .entry = switch (which) {
            .copy => "copy_words",
            .shared => "shared_words",
            .fp16 => "half_fma",
            .empty => "empty_kernel",
        } } },
        .vulkan => .{ .spirv_words = .{ .words = switch (which) {
            .copy => &spv_copy,
            .shared => &spv_shared,
            .fp16 => &spv_fp16,
            .empty => &spv_empty,
        }, .entry = "main" } },
        .cpu => .{ .cpu_fn = switch (which) {
            .copy => cpuCopy,
            .fp16 => cpuFp16,
            .empty => cpuEmpty,
            .shared => return error.ProbeUnsupported,
        } },
        else => return error.ProbeUnsupported,
    });
}

fn params(bytes: []const u8) Params {
    var out: Params = undefined;
    @memcpy(std.mem.asBytes(&out), bytes[0..@sizeOf(Params)]);
    return out;
}

fn cpuCopy(bufs: []const [*]u8, push: []const u8, _: [3]u32) void {
    @setRuntimeSafety(false);
    const p = params(push);
    const len = @as(usize, p[0]) * 16;
    for (0..p[2]) |_| {
        @memcpy(bufs[1][0..len], bufs[0][0..len]);
        asm volatile ("" ::: .{ .memory = true });
    }
}

fn cpuFp16(bufs: []const [*]u8, push: []const u8, grid: [3]u32) void {
    @setRuntimeSafety(false);
    const p = params(push);
    const V = @Vector(8, f16);
    const mul: V = @splat(@floatCast(@as(f32, @bitCast(p[1]))));
    const add: V = @splat(@floatCast(@as(f32, @bitCast(p[2]))));
    const out: [*]f32 = @ptrCast(@alignCast(bufs[0]));
    for (0..grid[0] * lanes) |tid| {
        const seed: f16 = @as(f16, @floatFromInt(tid & 255)) * 0.00390625;
        var accum: [4]V = undefined;
        inline for (0..accum.len) |idx| {
            accum[idx] = @as(V, @splat(seed)) + @as(V, @splat(@as(f16, @floatFromInt(idx)) * 0.25)) +
                V{ 0, 0.015625, 0.03125, 0.046875, 0.125, 0.140625, 0.15625, 0.171875 };
        }
        for (0..p[0]) |_| inline for (&accum) |*v| {
            v.* = @mulAdd(V, v.*, mul, add);
        };
        out[tid] = @floatCast(@reduce(.Add, accum[0] + accum[1] + accum[2] + accum[3]));
    }
}

fn cpuEmpty(_: []const [*]u8, _: []const u8, _: [3]u32) void {}

const msl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void copy_words(volatile const device uint4* src [[buffer(0)]],
    \\                       volatile device uint4* dst [[buffer(1)]],
    \\                       constant uint4& p [[buffer(8)]], uint tid [[thread_position_in_grid]]) {
    \\    for (uint pass = 0; pass < p.z; ++pass)
    \\        for (uint i = tid; i < p.x; i += p.y) dst[i] = src[i];
    \\}
    \\kernel void shared_words(device uint* out [[buffer(0)]], constant uint4& p [[buffer(8)]],
    \\                         uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    \\    threadgroup uint scratch[2][64];
    \\    scratch[0][lane] = lane;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    uint x = lane;
    \\    for (uint i = 0; i < p.x; ++i) {
    \\        x = scratch[i & 1][(lane + 1 + (i & 7)) & 63] + lane;
    \\        scratch[(i & 1) ^ 1][lane] = x;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    out[tid] = x;
    \\}
    \\kernel void half_fma(device float* out [[buffer(0)]], constant uint4& p [[buffer(8)]],
    \\                     uint tid [[thread_position_in_grid]]) {
    \\    half4 s = half(tid & 255) * 0.00390625h + half4(0.h, 0.015625h, 0.03125h, 0.046875h);
    \\    half4 m = half(as_type<float>(p.y)), k = half(as_type<float>(p.z));
    \\    half4 a=s, b=s+0.125h, c=s+0.25h, d=s+0.375h, e=s+0.5h, f=s+0.625h, g=s+0.75h, h=s+0.875h;
    \\    for (uint i=0; i<p.x; ++i) {
    \\        a=fma(a,m,k); b=fma(b,m,k); c=fma(c,m,k); d=fma(d,m,k);
    \\        e=fma(e,m,k); f=fma(f,m,k); g=fma(g,m,k); h=fma(h,m,k);
    \\    }
    \\    float4 v=float4((a+b)+(c+d)+(e+f)+(g+h));
    \\    out[tid] = v.x+v.y+v.z+v.w;
    \\}
    \\kernel void empty_kernel() {}
;

// Embedded Vulkan 1.1 shaders; runtime does not need a shader compiler.
// Regenerate each from its GLSL below using
// glslangValidator --quiet --stdin -S comp -Os -V --target-env vulkan1.1 -o /dev/stdout
// | spirv-opt --strip-debug --compact-ids -o - -, then decode little-endian u32s.

// #version 450
// layout(local_size_x=64) in;
// layout(push_constant) uniform Params { uvec4 p; } args;
// layout(set=0, binding=0, std430) readonly volatile buffer Input { uvec4 a[]; };
// layout(set=0, binding=1, std430) writeonly volatile buffer Output { uvec4 b[]; };
// void main() {
//   for (uint pass=0; pass<args.p.z; ++pass)
//     for (uint i=gl_GlobalInvocationID.x; i<args.p.x; i+=args.p.y) b[i]=a[i];
// }
const spv_copy = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x0000003a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00060010, 0x00000002,
    0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00030047, 0x00000004, 0x00000002, 0x00050048,
    0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x0000000b, 0x0000001c,
    0x00040047, 0x00000005, 0x00000006, 0x00000010, 0x00030047, 0x00000006, 0x00000002, 0x00040048,
    0x00000006, 0x00000000, 0x00000015, 0x00040048, 0x00000006, 0x00000000, 0x00000017, 0x00040048,
    0x00000006, 0x00000000, 0x00000019, 0x00050048, 0x00000006, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x00000007, 0x00000015, 0x00030047, 0x00000007, 0x00000017, 0x00030047, 0x00000007,
    0x00000019, 0x00040047, 0x00000007, 0x00000021, 0x00000001, 0x00040047, 0x00000007, 0x00000022,
    0x00000000, 0x00040047, 0x00000008, 0x00000006, 0x00000010, 0x00030047, 0x00000009, 0x00000002,
    0x00040048, 0x00000009, 0x00000000, 0x00000015, 0x00040048, 0x00000009, 0x00000000, 0x00000017,
    0x00040048, 0x00000009, 0x00000000, 0x00000018, 0x00050048, 0x00000009, 0x00000000, 0x00000023,
    0x00000000, 0x00030047, 0x0000000a, 0x00000015, 0x00030047, 0x0000000a, 0x00000017, 0x00030047,
    0x0000000a, 0x00000018, 0x00040047, 0x0000000a, 0x00000021, 0x00000000, 0x00040047, 0x0000000a,
    0x00000022, 0x00000000, 0x00040047, 0x0000000b, 0x0000000b, 0x00000019, 0x00020013, 0x0000000c,
    0x00030021, 0x0000000d, 0x0000000c, 0x00040015, 0x0000000e, 0x00000020, 0x00000000, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x0000000e, 0x00000004, 0x0003001e,
    0x00000004, 0x00000010, 0x00040020, 0x00000011, 0x00000009, 0x00000004, 0x0004003b, 0x00000011,
    0x00000012, 0x00000009, 0x00040015, 0x00000013, 0x00000020, 0x00000001, 0x0004002b, 0x00000013,
    0x00000014, 0x00000000, 0x0004002b, 0x0000000e, 0x00000015, 0x00000002, 0x00040020, 0x00000016,
    0x00000009, 0x0000000e, 0x00020014, 0x00000017, 0x00040017, 0x00000018, 0x0000000e, 0x00000003,
    0x00040020, 0x00000019, 0x00000001, 0x00000018, 0x0004003b, 0x00000019, 0x00000003, 0x00000001,
    0x00040020, 0x0000001a, 0x00000001, 0x0000000e, 0x0003001d, 0x00000005, 0x00000010, 0x0003001e,
    0x00000006, 0x00000005, 0x00040020, 0x0000001b, 0x0000000c, 0x00000006, 0x0004003b, 0x0000001b,
    0x00000007, 0x0000000c, 0x0003001d, 0x00000008, 0x00000010, 0x0003001e, 0x00000009, 0x00000008,
    0x00040020, 0x0000001c, 0x0000000c, 0x00000009, 0x0004003b, 0x0000001c, 0x0000000a, 0x0000000c,
    0x00040020, 0x0000001d, 0x0000000c, 0x00000010, 0x0004002b, 0x0000000e, 0x0000001e, 0x00000001,
    0x0004002b, 0x00000013, 0x0000001f, 0x00000001, 0x0004002b, 0x0000000e, 0x00000020, 0x00000040,
    0x0006002c, 0x00000018, 0x0000000b, 0x00000020, 0x0000001e, 0x0000001e, 0x00050036, 0x0000000c,
    0x00000002, 0x00000000, 0x0000000d, 0x000200f8, 0x00000021, 0x000200f9, 0x00000022, 0x000200f8,
    0x00000022, 0x000700f5, 0x0000000e, 0x00000023, 0x0000000f, 0x00000021, 0x00000024, 0x00000025,
    0x00060041, 0x00000016, 0x00000026, 0x00000012, 0x00000014, 0x00000015, 0x0004003d, 0x0000000e,
    0x00000027, 0x00000026, 0x000500b0, 0x00000017, 0x00000028, 0x00000023, 0x00000027, 0x000400f6,
    0x00000029, 0x00000025, 0x00000000, 0x000400fa, 0x00000028, 0x0000002a, 0x00000029, 0x000200f8,
    0x0000002a, 0x00050041, 0x0000001a, 0x0000002b, 0x00000003, 0x0000000f, 0x0004003d, 0x0000000e,
    0x0000002c, 0x0000002b, 0x000200f9, 0x0000002d, 0x000200f8, 0x0000002d, 0x000700f5, 0x0000000e,
    0x0000002e, 0x0000002c, 0x0000002a, 0x0000002f, 0x00000030, 0x00060041, 0x00000016, 0x00000031,
    0x00000012, 0x00000014, 0x0000000f, 0x0004003d, 0x0000000e, 0x00000032, 0x00000031, 0x000500b0,
    0x00000017, 0x00000033, 0x0000002e, 0x00000032, 0x000400f6, 0x00000034, 0x00000030, 0x00000000,
    0x000400fa, 0x00000033, 0x00000030, 0x00000034, 0x000200f8, 0x00000030, 0x00060041, 0x0000001d,
    0x00000035, 0x0000000a, 0x00000014, 0x0000002e, 0x0004003d, 0x00000010, 0x00000036, 0x00000035,
    0x00060041, 0x0000001d, 0x00000037, 0x00000007, 0x00000014, 0x0000002e, 0x0003003e, 0x00000037,
    0x00000036, 0x00060041, 0x00000016, 0x00000038, 0x00000012, 0x00000014, 0x0000001e, 0x0004003d,
    0x0000000e, 0x00000039, 0x00000038, 0x00050080, 0x0000000e, 0x0000002f, 0x0000002e, 0x00000039,
    0x000200f9, 0x0000002d, 0x000200f8, 0x00000034, 0x000200f9, 0x00000025, 0x000200f8, 0x00000025,
    0x00050080, 0x0000000e, 0x00000024, 0x00000023, 0x0000001f, 0x000200f9, 0x00000022, 0x000200f8,
    0x00000029, 0x000100fd, 0x00010038,
};

// #version 450
// layout(local_size_x=64) in;
// layout(push_constant) uniform Params { uvec4 p; } args;
// layout(set=0, binding=0, std430) writeonly buffer Output { uint b[]; };
// shared uint scratch[2][64];
// void main() {
//   uint lane=gl_LocalInvocationIndex, x=lane;
//   scratch[0][lane]=lane;
//   barrier();
//   for (uint i=0; i<args.p.x; ++i) {
//     x=scratch[i&1][(lane+1+(i&7))&63]+lane;
//     scratch[(i&1)^1][lane]=x;
//     barrier();
//   }
//   b[gl_GlobalInvocationID.x]=x;
// }
const spv_shared = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x0000003f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00000004, 0x00060010,
    0x00000002, 0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x0000000b,
    0x0000001d, 0x00030047, 0x00000005, 0x00000002, 0x00050048, 0x00000005, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x00000006, 0x00000006, 0x00000004, 0x00030047, 0x00000007, 0x00000002,
    0x00040048, 0x00000007, 0x00000000, 0x00000019, 0x00050048, 0x00000007, 0x00000000, 0x00000023,
    0x00000000, 0x00030047, 0x00000008, 0x00000019, 0x00040047, 0x00000008, 0x00000021, 0x00000000,
    0x00040047, 0x00000008, 0x00000022, 0x00000000, 0x00040047, 0x00000004, 0x0000000b, 0x0000001c,
    0x00040047, 0x00000009, 0x0000000b, 0x00000019, 0x00020013, 0x0000000a, 0x00030021, 0x0000000b,
    0x0000000a, 0x00040015, 0x0000000c, 0x00000020, 0x00000000, 0x00040020, 0x0000000d, 0x00000001,
    0x0000000c, 0x0004003b, 0x0000000d, 0x00000003, 0x00000001, 0x0004002b, 0x0000000c, 0x0000000e,
    0x00000040, 0x0004001c, 0x0000000f, 0x0000000c, 0x0000000e, 0x0004002b, 0x0000000c, 0x00000010,
    0x00000002, 0x0004001c, 0x00000011, 0x0000000f, 0x00000010, 0x00040020, 0x00000012, 0x00000004,
    0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x00000004, 0x00040015, 0x00000014, 0x00000020,
    0x00000001, 0x0004002b, 0x00000014, 0x00000015, 0x00000000, 0x00040020, 0x00000016, 0x00000004,
    0x0000000c, 0x0004002b, 0x0000000c, 0x00000017, 0x00000108, 0x0004002b, 0x0000000c, 0x00000018,
    0x00000000, 0x00040017, 0x00000019, 0x0000000c, 0x00000004, 0x0003001e, 0x00000005, 0x00000019,
    0x00040020, 0x0000001a, 0x00000009, 0x00000005, 0x0004003b, 0x0000001a, 0x0000001b, 0x00000009,
    0x00040020, 0x0000001c, 0x00000009, 0x0000000c, 0x00020014, 0x0000001d, 0x0004002b, 0x0000000c,
    0x0000001e, 0x00000001, 0x0004002b, 0x0000000c, 0x0000001f, 0x00000007, 0x0004002b, 0x0000000c,
    0x00000020, 0x0000003f, 0x0004002b, 0x00000014, 0x00000021, 0x00000001, 0x0003001d, 0x00000006,
    0x0000000c, 0x0003001e, 0x00000007, 0x00000006, 0x00040020, 0x00000022, 0x0000000c, 0x00000007,
    0x0004003b, 0x00000022, 0x00000008, 0x0000000c, 0x00040017, 0x00000023, 0x0000000c, 0x00000003,
    0x00040020, 0x00000024, 0x00000001, 0x00000023, 0x0004003b, 0x00000024, 0x00000004, 0x00000001,
    0x00040020, 0x00000025, 0x0000000c, 0x0000000c, 0x0006002c, 0x00000023, 0x00000009, 0x0000000e,
    0x0000001e, 0x0000001e, 0x00050036, 0x0000000a, 0x00000002, 0x00000000, 0x0000000b, 0x000200f8,
    0x00000026, 0x0004003d, 0x0000000c, 0x00000027, 0x00000003, 0x00060041, 0x00000016, 0x00000028,
    0x00000013, 0x00000015, 0x00000027, 0x0003003e, 0x00000028, 0x00000027, 0x000400e0, 0x00000010,
    0x00000010, 0x00000017, 0x000200f9, 0x00000029, 0x000200f8, 0x00000029, 0x000700f5, 0x0000000c,
    0x0000002a, 0x00000027, 0x00000026, 0x0000002b, 0x0000002c, 0x000700f5, 0x0000000c, 0x0000002d,
    0x00000018, 0x00000026, 0x0000002e, 0x0000002c, 0x00060041, 0x0000001c, 0x0000002f, 0x0000001b,
    0x00000015, 0x00000018, 0x0004003d, 0x0000000c, 0x00000030, 0x0000002f, 0x000500b0, 0x0000001d,
    0x00000031, 0x0000002d, 0x00000030, 0x000400f6, 0x00000032, 0x0000002c, 0x00000000, 0x000400fa,
    0x00000031, 0x0000002c, 0x00000032, 0x000200f8, 0x0000002c, 0x000500c7, 0x0000000c, 0x00000033,
    0x0000002d, 0x0000001e, 0x00050080, 0x0000000c, 0x00000034, 0x00000027, 0x0000001e, 0x000500c7,
    0x0000000c, 0x00000035, 0x0000002d, 0x0000001f, 0x00050080, 0x0000000c, 0x00000036, 0x00000034,
    0x00000035, 0x000500c7, 0x0000000c, 0x00000037, 0x00000036, 0x00000020, 0x00060041, 0x00000016,
    0x00000038, 0x00000013, 0x00000033, 0x00000037, 0x0004003d, 0x0000000c, 0x00000039, 0x00000038,
    0x00050080, 0x0000000c, 0x0000002b, 0x00000039, 0x00000027, 0x000500c6, 0x0000000c, 0x0000003a,
    0x00000033, 0x0000001e, 0x00060041, 0x00000016, 0x0000003b, 0x00000013, 0x0000003a, 0x00000027,
    0x0003003e, 0x0000003b, 0x0000002b, 0x000400e0, 0x00000010, 0x00000010, 0x00000017, 0x00050080,
    0x0000000c, 0x0000002e, 0x0000002d, 0x00000021, 0x000200f9, 0x00000029, 0x000200f8, 0x00000032,
    0x00050041, 0x0000000d, 0x0000003c, 0x00000004, 0x00000018, 0x0004003d, 0x0000000c, 0x0000003d,
    0x0000003c, 0x00060041, 0x00000025, 0x0000003e, 0x00000008, 0x00000015, 0x0000003d, 0x0003003e,
    0x0000003e, 0x0000002a, 0x000100fd, 0x00010038,
};

// #version 450
// #extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
// layout(local_size_x=64) in;
// layout(push_constant) uniform Params { uvec4 p; } args;
// layout(set=0, binding=0, std430) writeonly buffer Output { float b[]; };
// void main() {
//   uint tid=gl_GlobalInvocationID.x;
//   f16vec4 s=float16_t(tid&255)*0.00390625hf+f16vec4(0.0hf,0.015625hf,0.03125hf,0.046875hf);
//   f16vec4 m=f16vec4(float16_t(uintBitsToFloat(args.p.y))), k=f16vec4(float16_t(uintBitsToFloat(args.p.z)));
//   f16vec4 a=s, b0=s+0.125hf, c=s+0.25hf, d=s+0.375hf, e=s+0.5hf, f=s+0.625hf, g=s+0.75hf, h=s+0.875hf;
//   for (uint i=0; i<args.p.x; ++i) {
//     a=fma(a,m,k); b0=fma(b0,m,k); c=fma(c,m,k); d=fma(d,m,k);
//     e=fma(e,m,k); f=fma(f,m,k); g=fma(g,m,k); h=fma(h,m,k);
//   }
//   b[tid]=dot(vec4((a+b0)+(c+d)+(e+f)+(g+h)),vec4(1.0));
// }
const spv_fp16 = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x00000073, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x00000009, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003,
    0x00060010, 0x00000002, 0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x00000003,
    0x0000000b, 0x0000001c, 0x00030047, 0x00000004, 0x00000002, 0x00050048, 0x00000004, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x00000005, 0x00000006, 0x00000004, 0x00030047, 0x00000006,
    0x00000002, 0x00040048, 0x00000006, 0x00000000, 0x00000019, 0x00050048, 0x00000006, 0x00000000,
    0x00000023, 0x00000000, 0x00030047, 0x00000007, 0x00000019, 0x00040047, 0x00000007, 0x00000021,
    0x00000000, 0x00040047, 0x00000007, 0x00000022, 0x00000000, 0x00040047, 0x00000008, 0x0000000b,
    0x00000019, 0x00020013, 0x00000009, 0x00030021, 0x0000000a, 0x00000009, 0x00040015, 0x0000000b,
    0x00000020, 0x00000000, 0x00040017, 0x0000000c, 0x0000000b, 0x00000003, 0x00040020, 0x0000000d,
    0x00000001, 0x0000000c, 0x0004003b, 0x0000000d, 0x00000003, 0x00000001, 0x0004002b, 0x0000000b,
    0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000001, 0x0000000b, 0x00030016, 0x00000010,
    0x00000010, 0x00040017, 0x00000011, 0x00000010, 0x00000004, 0x0004002b, 0x0000000b, 0x00000012,
    0x000000ff, 0x0004002b, 0x00000010, 0x00000013, 0x00001c00, 0x0004002b, 0x00000010, 0x00000014,
    0x00000000, 0x0004002b, 0x00000010, 0x00000015, 0x00002400, 0x0004002b, 0x00000010, 0x00000016,
    0x00002800, 0x0004002b, 0x00000010, 0x00000017, 0x00002a00, 0x0007002c, 0x00000011, 0x00000018,
    0x00000014, 0x00000015, 0x00000016, 0x00000017, 0x00040017, 0x00000019, 0x0000000b, 0x00000004,
    0x0003001e, 0x00000004, 0x00000019, 0x00040020, 0x0000001a, 0x00000009, 0x00000004, 0x0004003b,
    0x0000001a, 0x0000001b, 0x00000009, 0x00040015, 0x0000001c, 0x00000020, 0x00000001, 0x0004002b,
    0x0000001c, 0x0000001d, 0x00000000, 0x0004002b, 0x0000000b, 0x0000001e, 0x00000001, 0x00040020,
    0x0000001f, 0x00000009, 0x0000000b, 0x00030016, 0x00000020, 0x00000020, 0x0004002b, 0x0000000b,
    0x00000021, 0x00000002, 0x0004002b, 0x00000010, 0x00000022, 0x00003000, 0x0004002b, 0x00000010,
    0x00000023, 0x00003400, 0x0004002b, 0x00000010, 0x00000024, 0x00003600, 0x0004002b, 0x00000010,
    0x00000025, 0x00003800, 0x0004002b, 0x00000010, 0x00000026, 0x00003900, 0x0004002b, 0x00000010,
    0x00000027, 0x00003a00, 0x0004002b, 0x00000010, 0x00000028, 0x00003b00, 0x00020014, 0x00000029,
    0x0004002b, 0x0000001c, 0x0000002a, 0x00000001, 0x0003001d, 0x00000005, 0x00000020, 0x0003001e,
    0x00000006, 0x00000005, 0x00040020, 0x0000002b, 0x0000000c, 0x00000006, 0x0004003b, 0x0000002b,
    0x00000007, 0x0000000c, 0x00040017, 0x0000002c, 0x00000020, 0x00000004, 0x0004002b, 0x00000020,
    0x0000002d, 0x3f800000, 0x0007002c, 0x0000002c, 0x0000002e, 0x0000002d, 0x0000002d, 0x0000002d,
    0x0000002d, 0x00040020, 0x0000002f, 0x0000000c, 0x00000020, 0x0004002b, 0x0000000b, 0x00000030,
    0x00000040, 0x0006002c, 0x0000000c, 0x00000008, 0x00000030, 0x0000001e, 0x0000001e, 0x0007002c,
    0x00000011, 0x00000031, 0x00000022, 0x00000022, 0x00000022, 0x00000022, 0x0007002c, 0x00000011,
    0x00000032, 0x00000023, 0x00000023, 0x00000023, 0x00000023, 0x0007002c, 0x00000011, 0x00000033,
    0x00000024, 0x00000024, 0x00000024, 0x00000024, 0x0007002c, 0x00000011, 0x00000034, 0x00000025,
    0x00000025, 0x00000025, 0x00000025, 0x0007002c, 0x00000011, 0x00000035, 0x00000026, 0x00000026,
    0x00000026, 0x00000026, 0x0007002c, 0x00000011, 0x00000036, 0x00000027, 0x00000027, 0x00000027,
    0x00000027, 0x0007002c, 0x00000011, 0x00000037, 0x00000028, 0x00000028, 0x00000028, 0x00000028,
    0x00050036, 0x00000009, 0x00000002, 0x00000000, 0x0000000a, 0x000200f8, 0x00000038, 0x00050041,
    0x0000000f, 0x00000039, 0x00000003, 0x0000000e, 0x0004003d, 0x0000000b, 0x0000003a, 0x00000039,
    0x000500c7, 0x0000000b, 0x0000003b, 0x0000003a, 0x00000012, 0x00040070, 0x00000010, 0x0000003c,
    0x0000003b, 0x00050085, 0x00000010, 0x0000003d, 0x0000003c, 0x00000013, 0x00070050, 0x00000011,
    0x0000003e, 0x0000003d, 0x0000003d, 0x0000003d, 0x0000003d, 0x00050081, 0x00000011, 0x0000003f,
    0x0000003e, 0x00000018, 0x00060041, 0x0000001f, 0x00000040, 0x0000001b, 0x0000001d, 0x0000001e,
    0x0004003d, 0x0000000b, 0x00000041, 0x00000040, 0x0004007c, 0x00000020, 0x00000042, 0x00000041,
    0x00040073, 0x00000010, 0x00000043, 0x00000042, 0x00070050, 0x00000011, 0x00000044, 0x00000043,
    0x00000043, 0x00000043, 0x00000043, 0x00060041, 0x0000001f, 0x00000045, 0x0000001b, 0x0000001d,
    0x00000021, 0x0004003d, 0x0000000b, 0x00000046, 0x00000045, 0x0004007c, 0x00000020, 0x00000047,
    0x00000046, 0x00040073, 0x00000010, 0x00000048, 0x00000047, 0x00070050, 0x00000011, 0x00000049,
    0x00000048, 0x00000048, 0x00000048, 0x00000048, 0x00050081, 0x00000011, 0x0000004a, 0x0000003f,
    0x00000031, 0x00050081, 0x00000011, 0x0000004b, 0x0000003f, 0x00000032, 0x00050081, 0x00000011,
    0x0000004c, 0x0000003f, 0x00000033, 0x00050081, 0x00000011, 0x0000004d, 0x0000003f, 0x00000034,
    0x00050081, 0x00000011, 0x0000004e, 0x0000003f, 0x00000035, 0x00050081, 0x00000011, 0x0000004f,
    0x0000003f, 0x00000036, 0x00050081, 0x00000011, 0x00000050, 0x0000003f, 0x00000037, 0x000200f9,
    0x00000051, 0x000200f8, 0x00000051, 0x000700f5, 0x00000011, 0x00000052, 0x00000050, 0x00000038,
    0x00000053, 0x00000054, 0x000700f5, 0x00000011, 0x00000055, 0x0000004f, 0x00000038, 0x00000056,
    0x00000054, 0x000700f5, 0x00000011, 0x00000057, 0x0000004e, 0x00000038, 0x00000058, 0x00000054,
    0x000700f5, 0x00000011, 0x00000059, 0x0000004d, 0x00000038, 0x0000005a, 0x00000054, 0x000700f5,
    0x00000011, 0x0000005b, 0x0000004c, 0x00000038, 0x0000005c, 0x00000054, 0x000700f5, 0x00000011,
    0x0000005d, 0x0000004b, 0x00000038, 0x0000005e, 0x00000054, 0x000700f5, 0x00000011, 0x0000005f,
    0x0000004a, 0x00000038, 0x00000060, 0x00000054, 0x000700f5, 0x00000011, 0x00000061, 0x0000003f,
    0x00000038, 0x00000062, 0x00000054, 0x000700f5, 0x0000000b, 0x00000063, 0x0000000e, 0x00000038,
    0x00000064, 0x00000054, 0x00060041, 0x0000001f, 0x00000065, 0x0000001b, 0x0000001d, 0x0000000e,
    0x0004003d, 0x0000000b, 0x00000066, 0x00000065, 0x000500b0, 0x00000029, 0x00000067, 0x00000063,
    0x00000066, 0x000400f6, 0x00000068, 0x00000054, 0x00000000, 0x000400fa, 0x00000067, 0x00000054,
    0x00000068, 0x000200f8, 0x00000054, 0x0008000c, 0x00000011, 0x00000062, 0x00000001, 0x00000032,
    0x00000061, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x00000060, 0x00000001, 0x00000032,
    0x0000005f, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x0000005e, 0x00000001, 0x00000032,
    0x0000005d, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x0000005c, 0x00000001, 0x00000032,
    0x0000005b, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x0000005a, 0x00000001, 0x00000032,
    0x00000059, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x00000058, 0x00000001, 0x00000032,
    0x00000057, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x00000056, 0x00000001, 0x00000032,
    0x00000055, 0x00000044, 0x00000049, 0x0008000c, 0x00000011, 0x00000053, 0x00000001, 0x00000032,
    0x00000052, 0x00000044, 0x00000049, 0x00050080, 0x0000000b, 0x00000064, 0x00000063, 0x0000002a,
    0x000200f9, 0x00000051, 0x000200f8, 0x00000068, 0x00050081, 0x00000011, 0x00000069, 0x00000061,
    0x0000005f, 0x00050081, 0x00000011, 0x0000006a, 0x0000005d, 0x0000005b, 0x00050081, 0x00000011,
    0x0000006b, 0x00000069, 0x0000006a, 0x00050081, 0x00000011, 0x0000006c, 0x00000059, 0x00000057,
    0x00050081, 0x00000011, 0x0000006d, 0x0000006b, 0x0000006c, 0x00050081, 0x00000011, 0x0000006e,
    0x00000055, 0x00000052, 0x00050081, 0x00000011, 0x0000006f, 0x0000006d, 0x0000006e, 0x00040073,
    0x0000002c, 0x00000070, 0x0000006f, 0x00050094, 0x00000020, 0x00000071, 0x00000070, 0x0000002e,
    0x00060041, 0x0000002f, 0x00000072, 0x00000007, 0x0000001d, 0x0000003a, 0x0003003e, 0x00000072,
    0x00000071, 0x000100fd, 0x00010038,
};

// #version 450
// layout(local_size_x=64) in;
// void main() {}
const spv_empty = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x0000000b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0005000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00060010, 0x00000002, 0x00000011,
    0x00000040, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x0000000b, 0x00000019, 0x00020013,
    0x00000004, 0x00030021, 0x00000005, 0x00000004, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00040017, 0x00000007, 0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x00000008, 0x00000040,
    0x0004002b, 0x00000006, 0x00000009, 0x00000001, 0x0006002c, 0x00000007, 0x00000003, 0x00000008,
    0x00000009, 0x00000009, 0x00050036, 0x00000004, 0x00000002, 0x00000000, 0x00000005, 0x000200f8,
    0x0000000a, 0x000100fd, 0x00010038,
};
