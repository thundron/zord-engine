//! Kernel compilation, numerical certification, and measured schedule selection.
const std = @import("std");
const hal = @import("hal/device.zig");
const caps = @import("core/caps.zig");
const schedule = @import("core/schedule.zig");
const verdict_cache = @import("core/verdict_cache.zig");
const msl = @import("core/codegen/msl.zig");
const spirv = @import("core/codegen/spirv.zig");
const cpu = @import("core/codegen/cpu_simd.zig");
const host = @import("pal/host_os.zig");
const Alloc = std.mem.Allocator;

const ir = @import("core/ir.zig");

/// Expression layout and launch are derived from the same validated plan.
/// The program owns it through every prepared replay (including CPU callbacks).
pub fn compileDag(a: Alloc, dev: hal.Device, plan: *const msl.fused_dag.Dag, batch: msl.fused_dag.Batch) !struct { id: hal.KernelId, launch: hal.LaunchConfig } {
    switch (dev.kind()) {
        .cpu => {
            if (batch.rows != 1) return error.UnsupportedKernel;
            _ = try plan.layout();
            return .{ .id = try dev.compileKernel(.{ .cpu_fn = dagCpu }), .launch = .{} };
        },
        .metal => {
            const d = try msl.dispatchDagBatch(plan, batch);
            const source = try msl.emitDagBatch(a, plan, batch);
            defer a.free(source);
            return .{ .id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point, .precise_math = true } }), .launch = .{ .grid = d.groups, .block = d.local } };
        },
        .vulkan => {
            const d = try spirv.dispatchDagBatch(plan, batch);
            const words = try spirv.emitDagBatch(a, plan, batch);
            defer a.free(words);
            return .{ .id = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }), .launch = .{ .grid = d.groups, .block = d.local } };
        },
        else => return error.UnsupportedBackend,
    }
}

fn dagCpu(ptrs: []const [*]u8, push: []const u8, _: [3]u32) void {
    var plan: *const msl.fused_dag.Dag = undefined;
    if (push.len != @sizeOf(@TypeOf(plan))) return;
    @memcpy(std.mem.asBytes(&plan), push);
    if (ptrs.len != plan.binding_count) return;
    const layout = plan.layout() catch return;
    var buffers: [msl.fused_dag.bindings][]u8 = undefined;
    for (ptrs, layout.sizes[0..ptrs.len], buffers[0..ptrs.len]) |ptr, size, *buf| buf.* = ptr[0..size];
    cpu.runDag(plan, buffers[0..ptrs.len]) catch unreachable;
}

pub const Stats = struct {
    /// Wall time spent trying cold measurements (not mandatory compilation).
    elapsed_ns: u64 = 0,
    hits: usize = 0,
    /// Classes with a timed, numerically validated implementation.
    measured: usize = 0,
    /// Classes that used the baseline without a completed measurement.
    skipped: usize = 0,
};

pub const Compiled = struct { id: hal.KernelId, launch: hal.LaunchConfig, spec: msl.KernelSpec };
pub const CodegenCompiled = struct { id: hal.KernelId, launch: hal.LaunchConfig, spec: msl.CodegenSpec };

fn portableRsqrt(p: msl.CodegenSpec) bool {
    if (p != .elementwise) return false;
    const e = p.elementwise;
    const lhs = e.lhsBroadcast();
    return e.epilogue.len == 0 and lhs.period == e.count and lhs.repeat == 1 and e.op == .unary and e.op.unary == .rsqrt;
}

// RMS inputs are positive normals. Use the same f32 Newton steps on all
// backends: a one-ULP rsqrt difference can cross a later BF16 midpoint and
// then an int8 activation threshold. Keep the native IEEE special cases.
const rsqrt_seed = msl.stable_rsqrt_seed;
const rsqrt_iterations = msl.stable_rsqrt_iterations;
fn stableRsqrt(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if (bits < 0x00800000 or bits >= 0x7f800000) return 1 / @sqrt(x);
    var y: f32 = @bitCast(@as(u32, rsqrt_seed) - (bits >> 1));
    inline for (0..rsqrt_iterations) |_| {
        const err = @mulAdd(f32, -x * y, y, 1);
        y = @mulAdd(f32, 0.5 * y, err, y);
    }
    return y;
}

fn compileRsqrt(a: Alloc, dev: hal.Device, count: u32, launch: hal.LaunchConfig) !hal.KernelId {
    return if (dev.kind() == .metal) blk: {
        const source = try std.fmt.allocPrint(a,
            \\#include <metal_stdlib>
            \\using namespace metal;
            \\{s}
            \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* in [[buffer(1)]], uint i [[thread_position_in_grid]]) {{
            \\    if (i < {d}u) out[i] = zord_stable_rsqrt(in[i]);
            \\}}
        , .{ msl.stable_rsqrt_msl, count });
        defer a.free(source);
        break :blk try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
    } else blk: {
        const words = try vulkanRsqrtWords(a, count, launch);
        defer a.free(words);
        break :blk try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
    };
}

pub const ConvHistory = struct {
    channels: u32,
    taps: u32,
    dilation: u32,
    bias: bool,
    steps: u32 = 1,

    fn history(p: ConvHistory) u32 {
        return (p.taps - 1) * p.dilation;
    }

    fn bindingBytes(p: ConvHistory) ![8]usize {
        if (p.channels == 0 or p.taps < 2 or p.taps > 64 or p.dilation == 0 or p.steps == 0) return error.InvalidShape;
        const history_len = try std.math.mul(u32, p.taps - 1, p.dilation);
        const cells = try std.math.mul(u32, p.channels, history_len);
        const weights = try std.math.mul(u32, p.channels, p.taps);
        const row = 4 * @as(usize, p.channels);
        const seq = 4 * @as(usize, try std.math.mul(u32, p.channels, p.steps));
        return .{ seq, seq, 4 * @as(usize, weights), 4 * @as(usize, cells), if (p.bias) row else 0, 0, 0, 0 };
    }
};

pub const DeltaScan = struct {
    steps: u32,
    key_heads: u32,
    value_heads: u32,
    keys: u32,
    values: u32,
    persistent: bool,
    gate_stride: u32 = 0,

    fn gateStride(p: DeltaScan) u32 {
        return if (p.gate_stride == 0) p.value_heads else p.gate_stride;
    }

    fn bindingBytes(p: DeltaScan) ![8]usize {
        if (p.steps == 0 or p.key_heads == 0 or p.value_heads == 0 or p.value_heads % p.key_heads != 0 or p.keys == 0 or p.values == 0) return error.InvalidShape;
        const kh = try std.math.mul(u32, p.steps, p.key_heads);
        const vh = try std.math.mul(u32, p.steps, p.value_heads);
        const qk = try std.math.mul(u32, kh, p.keys);
        const v = try std.math.mul(u32, vh, p.values);
        const state = try std.math.mul(u32, try std.math.mul(u32, p.value_heads, p.values), p.keys);
        const gates = try stridedSpan(p.steps, p.gateStride(), p.value_heads);
        return .{ @as(usize, v) * 4, @as(usize, qk) * 4, @as(usize, qk) * 4, @as(usize, v) * 4, gates, gates, @as(usize, state) * 4, 0 };
    }
};

fn stridedSpan(rows: u32, stride: u32, width: u32) !usize {
    if (rows == 0 or stride < width) return error.InvalidShape;
    return @as(usize, try std.math.add(u32, try std.math.mul(u32, rows - 1, stride), width)) * 4;
}

const RowIndices = struct {
    rows: u32,
    width: u32,
    k: u32,
    output_stride: u32 = 0,

    fn outputStride(p: RowIndices) u32 {
        return if (p.output_stride == 0) p.k else p.output_stride;
    }
    fn bindingBytes(p: RowIndices) ![8]usize {
        if (p.rows == 0 or p.k == 0 or p.k > p.width) return error.InvalidShape;
        return .{ try stridedSpan(p.rows, p.outputStride(), p.k), @as(usize, try std.math.mul(u32, p.rows, p.width)) * 4, 0, 0, 0, 0, 0, 0 };
    }
};

const RowGather = struct {
    indices: RowIndices,
    fn bindingBytes(p: RowGather) ![8]usize {
        if (p.indices.output_stride != 0) return error.InvalidShape;
        var sizes = try p.indices.bindingBytes();
        sizes[2] = sizes[0];
        return sizes;
    }
};

const Select = struct {
    count: u32,
    fn bindingBytes(p: Select) ![8]usize {
        const row = @as(usize, p.count) * 4;
        return .{ row, row, row, 4, 0, 0, 0, 0 };
    }
};

/// Mixed-rate EXL3 bank. All routes have one common logical matrix shape;
/// tiling rate and byte offsets are selected independently for each expert.
pub const RoutedExl3 = struct {
    tokens: u32,
    top_k: u32,
    experts: u32,
    bank_bytes: u32,
    input_width: u32,
    output_width: u32,
    stage: enum { rotate_input, dot, rotate_output },
    broadcast_input: bool = false,
    route_stride: u32 = 0,

    fn routeStride(p: RoutedExl3) u32 {
        return if (p.route_stride == 0) p.top_k else p.route_stride;
    }

    fn bindingBytes(p: RoutedExl3) ![8]usize {
        if (p.top_k == 0 or p.tokens == 0 or p.top_k > p.experts or p.input_width == 0 or p.output_width == 0 or
            p.input_width % 128 != 0 or p.output_width % 128 != 0 or p.bank_bytes == 0 or p.bank_bytes % 4 != 0) return error.InvalidShape;
        const routes = try std.math.mul(u32, p.tokens, p.top_k);
        const input = try std.math.mul(u32, if (p.broadcast_input) p.tokens else routes, p.input_width);
        const output = try std.math.mul(u32, routes, p.output_width);
        _ = try std.math.mul(u32, p.input_width, p.output_width);
        _ = try std.math.mul(u32, p.experts, 5);
        return .{ @as(usize, output) * 4, @as(usize, input) * 4, p.bank_bytes, try stridedSpan(p.tokens, p.routeStride(), p.top_k), @as(usize, p.experts) * 20, 0, 0, 0 };
    }
};

pub const Extra = union(enum) {
    conv_history: ConvHistory,
    delta_scan: DeltaScan,
    topk: RowIndices,
    row_gather: RowGather,
    select_scalar_else: Select,
    routed_exl3: RoutedExl3,

    pub fn bindingBytes(p: Extra) ![8]usize {
        return switch (p) {
            inline else => |op| op.bindingBytes(),
        };
    }
};

pub fn compileExtra(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, spec: Extra) !struct { id: hal.KernelId, launch: hal.LaunchConfig } {
    _ = try spec.bindingBytes();
    if (dev.kind() == .cpu) return .{ .id = try dev.compileKernel(.{ .cpu_fn = extraCpu }), .launch = .{ .block = .{ 1, 1, 1 } } };
    if (spec == .routed_exl3) {
        const p = spec.routed_exl3;
        const routes = p.top_k * p.tokens;
        if (device_caps.max_workgroup_threads.value < 128 or device_caps.shared_mem_bytes.value < 512 or routes > 65535) return error.InvalidLaunch;
        if (dev.kind() == .vulkan) {
            const dot = p.stage == .dot;
            const local: u32 = if (dot) 32 else 128;
            const groups = p.output_width / (if (dot) @as(u32, 16) else 128);
            if (groups > 65535) return error.InvalidLaunch;
            const words = try routedExl3Words(a, p, local);
            defer a.free(words);
            return .{
                .id = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }),
                .launch = .{ .grid = .{ groups, routes, 1 }, .block = .{ local, 1, 1 } },
            };
        }
        if (dev.kind() != .metal or device_caps.warp_size.value != 32) return error.UnsupportedBackend;
        const source = try routedExl3Metal(a, p);
        defer a.free(source);
        const is_dot = p.stage == .dot;
        return .{
            .id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }),
            .launch = .{ .grid = .{ p.output_width / (if (is_dot) @as(u32, 64) else 128), p.top_k * p.tokens, 1 }, .block = .{ if (is_dot) 128 else 32, 1, 1 } },
        };
    }
    if (spec == .topk and spec.topk.width > 1 << 24) return error.InvalidShape;
    const count = switch (spec) {
        .conv_history => |p| p.channels,
        .delta_scan => |p| p.value_heads * p.values,
        .topk => |p| p.rows * p.width,
        .row_gather => |p| p.indices.rows * p.indices.k,
        .select_scalar_else => |p| p.count,
        .routed_exl3 => unreachable,
    };
    const local = @min(64, device_caps.max_workgroup_threads.value);
    if (local == 0) return error.InvalidLaunch;
    const groups = 1 + (count - 1) / local;
    if (groups > 65535) return error.InvalidLaunch;
    const id = switch (dev.kind()) {
        .metal => blk: {
            const source = switch (spec) {
                .conv_history => |p| try std.fmt.allocPrint(a,
                    \\#include <metal_stdlib>
                    \\using namespace metal;
                    \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                    \\    device const float* w [[buffer(2)]], device float* history [[buffer(3)]]{s}, uint ch [[thread_position_in_grid]]) {{
                    \\    #pragma clang fp contract(off)
                    \\    constexpr uint C={d}u, K={d}u, D={d}u, H=(K-1)*D, T={d}u;
                    \\    if (ch >= C) return;
                    \\    for(uint t=0; t<T; ++t) {{
                    \\        const uint row=t*C+ch;
                    \\        float sum={s};
                    \\        for(uint i=0; i<K-1; ++i) sum += history[ch*H+i*D] * w[ch*K+i];
                    \\        out[row]=sum + x[row]*w[ch*K+K-1];
                    \\        for(uint i=0; i<H-1; ++i) history[ch*H+i]=history[ch*H+i+1];
                    \\        history[ch*H+H-1]=x[row];
                    \\    }}
                    \\}}
                , .{ if (p.bias) ", device const float* bias [[buffer(4)]]" else "", p.channels, p.taps, p.dilation, p.steps, if (p.bias) "bias[ch]" else "0.0f" }),
                .delta_scan => |p| try std.fmt.allocPrint(a,
                    \\#include <metal_stdlib>
                    \\using namespace metal;
                    \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* q [[buffer(1)]],
                    \\    device const float* k [[buffer(2)]], device const float* v [[buffer(3)]],
                    \\    device const float* decay [[buffer(4)]], device const float* beta [[buffer(5)]],
                    \\    device float* state [[buffer(6)]], uint ch [[thread_position_in_grid]]) {{
                    \\    constexpr uint T={d}u, KH={d}u, VH={d}u, K={d}u, V={d}u, G={d}u;
                    \\    if (ch>=VH*V) return;
                    \\    const uint hv=ch/V, hk=hv/(VH/KH), s0=hv*K*V+ch%V;
                    \\    float saved[K];
                    \\    for(uint j=0; j<K; ++j) saved[j]={s};
                    \\    for(uint t=0; t<T; ++t) {{
                    \\        const uint qk=(t*KH+hk)*K, vi=t*VH*V+ch, b=t*G+hv;
                    \\        const float d=decay[b];
                    \\        float pred=0.0f;
                    \\        for(uint j=0; j<K; ++j) {{
                    \\            saved[j] *= d;
                    \\            pred=fma(saved[j],k[qk+j],pred);
                    \\        }}
                    \\        const float delta=beta[b]*(v[vi]-pred);
                    \\        float y=0.0f;
                    \\        for(uint j=0; j<K; ++j) {{
                    \\            saved[j]=fma(k[qk+j],delta,saved[j]);
                    \\            y=fma(q[qk+j],saved[j],y);
                    \\        }}
                    \\        out[vi]=y;
                    \\    }}
                    \\    for(uint j=0; j<K; ++j) state[s0+j*V]=saved[j];
                    \\}}
                , .{ p.steps, p.key_heads, p.value_heads, p.keys, p.values, p.gateStride(), if (p.persistent) "state[s0+j*V]" else "0.0f" }),
                .topk => |p| try std.fmt.allocPrint(a,
                    \\#include <metal_stdlib>
                    \\using namespace metal;
                    \\kernel void zord_kernel(device uint* out [[buffer(0)]], device const float* x [[buffer(1)]], uint i [[thread_position_in_grid]]) {{
                    \\    constexpr uint W={d}, K={d}, STRIDE={d};
                    \\    if(i>={d}u) return;
                    \\    const uint row=i/W, j=i%W;
                    \\    const float score=isnan(x[i]) ? -INFINITY : x[i];
                    \\    uint rank=0;
                    \\    for(uint p=0; p<W; ++p) {{
                    \\        const float v=x[row*W+p];
                    \\        const float other=isnan(v) ? -INFINITY : v;
                    \\        rank += uint(other>score || (other==score && p<j));
                    \\    }}
                    \\    if(rank<K) out[row*STRIDE+rank]=j;
                    \\}}
                , .{ p.width, p.k, p.outputStride(), count }),
                .row_gather => |p| try std.fmt.allocPrint(a,
                    \\#include <metal_stdlib>
                    \\using namespace metal;
                    \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                    \\    device const uint* indices [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
                    \\    constexpr uint W={d}, K={d};
                    \\    if(i<{d}u) {{ const uint j=indices[i]; out[i]=j<W ? x[(i/K)*W+j] : 0.0f; }}
                    \\}}
                , .{ p.indices.width, p.indices.k, count }),
                .select_scalar_else => try std.fmt.allocPrint(a,
                    \\#include <metal_stdlib>
                    \\using namespace metal;
                    \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* cond [[buffer(1)]],
                    \\    device const float* yes [[buffer(2)]], device const float* no [[buffer(3)]], uint i [[thread_position_in_grid]]) {{
                    \\    if(i<{d}u) out[i]=cond[i]!=0.0f ? yes[i] : no[0];
                    \\}}
                , .{count}),
                .routed_exl3 => unreachable,
            };
            defer a.free(source);
            break :blk try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
        },
        .vulkan => blk: {
            const words = try extraWords(a, spec, local, count);
            defer a.free(words);
            break :blk try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
        },
        else => return error.UnsupportedBackend,
    };
    return .{ .id = id, .launch = .{ .grid = .{ groups, 1, 1 }, .block = .{ local, 1, 1 } } };
}

fn extraCpu(ptrs: []const [*]u8, push: []const u8, _: [3]u32) void {
    if (push.len != @sizeOf(Extra)) return;
    var spec: Extra = undefined;
    @memcpy(std.mem.asBytes(&spec), push);
    const sizes = spec.bindingBytes() catch return;
    switch (spec) {
        .conv_history => |p| {
            if (ptrs.len < @as(usize, if (p.bias) 5 else 4)) return;
            var f: [4][]f32 = undefined;
            for (&f, ptrs[0..4], sizes[0..4]) |*buf, ptr, len| buf.* = typed(f32, ptr, len / 4);
            const bias = if (p.bias) typed(f32, ptrs[4], p.channels) else null;
            const history_len = p.history();
            for (f[0], f[1], 0..) |*out, x, element| {
                const ch = element % p.channels;
                const history = f[3][ch * history_len ..][0..history_len];
                const w = f[2][ch * p.taps ..][0..p.taps];
                var sum: f32 = if (bias) |b| b[ch] else 0;
                for (w[0 .. w.len - 1], 0..) |weight, i| sum += history[i * p.dilation] * weight;
                out.* = sum + x * w[w.len - 1];
                @memmove(history[0 .. history.len - 1], history[1..]);
                history[history.len - 1] = x;
            }
        },
        .delta_scan => |p| {
            if (ptrs.len < 7) return;
            var f: [7][]f32 = undefined;
            for (&f, ptrs[0..7], sizes[0..7]) |*buf, ptr, len| buf.* = typed(f32, ptr, len / 4);
            if (!p.persistent) @memset(f[6], 0);
            const channels = @as(usize, p.value_heads) * p.values;
            for (0..p.steps) |t| {
                for (0..channels) |ch| {
                    const vh = ch / p.values;
                    const kh = vh / (p.value_heads / p.key_heads);
                    const gate = t * p.gateStride() + vh;
                    const row = t * channels + ch;
                    const qk = (t * p.key_heads + kh) * p.keys;
                    const state = vh * p.keys * p.values + ch % p.values;
                    var predicted: f32 = 0;
                    for (0..p.keys) |j| {
                        const s = &f[6][state + j * p.values];
                        s.* *= f[4][gate];
                        predicted = @mulAdd(f32, s.*, f[2][qk + j], predicted);
                    }
                    const delta = f[5][gate] * (f[3][row] - predicted);
                    var y: f32 = 0;
                    for (0..p.keys) |j| {
                        const s = &f[6][state + j * p.values];
                        s.* = @mulAdd(f32, f[2][qk + j], delta, s.*);
                        y = @mulAdd(f32, f[1][qk + j], s.*, y);
                    }
                    f[0][row] = y;
                }
            }
        },
        .topk => |p| {
            if (ptrs.len < 2) return;
            const out = typed(u32, ptrs[0], sizes[0] / 4);
            const x = typed(f32, ptrs[1], sizes[1] / 4);
            for (0..p.rows) |row| {
                const values = x[row * p.width ..][0..p.width];
                const ids = out[row * p.outputStride() ..][0..p.k];
                var len: usize = 0;
                for (values, 0..) |v, j| {
                    const score = finiteScore(v);
                    var at: usize = 0;
                    while (at < len and finiteScore(values[ids[at]]) >= score) : (at += 1) {}
                    if (at == ids.len) continue;
                    len = @min(len + 1, ids.len);
                    @memmove(ids[at + 1 .. len], ids[at .. len - 1]);
                    ids[at] = @intCast(j);
                }
            }
        },
        .row_gather => |plan| {
            if (ptrs.len < 3) return;
            const p = plan.indices;
            const out = typed(f32, ptrs[0], sizes[0] / 4);
            const x = typed(f32, ptrs[1], sizes[1] / 4);
            const indices = typed(u32, ptrs[2], sizes[2] / 4);
            for (out, indices, 0..) |*dst, j, i| dst.* = if (j < p.width) x[(i / p.k) * p.width + j] else 0;
        },
        .select_scalar_else => |p| {
            if (ptrs.len < 4) return;
            const out = typed(f32, ptrs[0], p.count);
            const cond = typed(f32, ptrs[1], p.count);
            const yes = typed(f32, ptrs[2], p.count);
            const no = typed(f32, ptrs[3], 1)[0];
            for (out, cond, yes) |*dst, c, y| dst.* = if (c != 0) y else no;
        },
        .routed_exl3 => |p| routedExl3Cpu(p, ptrs, sizes),
    }
}

fn metalTrellis(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, spec: msl.KernelSpec) !?Compiled {
    if (device_caps.warp_size.value != 32 or !device_caps.supports_subgroups.value) return null;
    const k, const n, const codec, const rows, const ep = switch (spec) {
        .matvec_quant => |p| if (p.split_k == 1) .{ p.k, p.n, p.codec_id, @as(u32, 1), p.epilogue } else return null,
        .matmul_tiled => |p| if (p.m >= 4 and p.m % 4 == 0) .{ p.k, p.n, p.codec_id, p.m, p.epilogue } else return null,
        else => return null,
    };
    const rate = @import("core/quant_codec.zig").exl3Rate(codec) orelse return null;
    if (n == 0 or n % 32 != 0 or k == 0 or k % 128 != 0 or ep.len != 0) return null;
    const reference_partition = k >= 1024 and k <= 4096 and n >= 1024 and n < 4096;
    const parts: u32 = if (k >= 1024 and !reference_partition) 8 else if (k >= 512) 4 else 1;
    const local = parts * 2 * 32;
    const tile_m: u32 = if (rows == 1) 1 else if (rows % 8 == 0 and rows >= 16 and
        8 * parts * 32 * 4 <= device_caps.shared_mem_bytes.value) 8 else 4;
    if (local > device_caps.max_workgroup_threads.value or tile_m * parts * 32 * 4 > device_caps.shared_mem_bytes.value) return null;
    const source = try std.fmt.allocPrint(a,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\kernel void zord_kernel(device float* out [[buffer(0)]],device const float* x [[buffer(1)]],
        \\    device const uint* w [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
        \\    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
        \\    constexpr uint P={d}, K={d}, N={d}, R={d}, TM={d};
        \\    const uint part=simd/2u, tile=simd%2u, begin=part*(K/16u/P);
        \\    float2 y[TM];
        \\    project_rows<R,K,N,TM>(w,x+g.y*TM*K,g.x*2u+tile,lane,begin,begin+K/16u/P,y);
        \\    threadgroup float partial[TM*P*32u];
        \\    if((lane&3u)==0u) {{
        \\        #pragma unroll
        \\        for(uint m=0; m<TM; ++m) {{
        \\            const uint i=(m*P+part)*32u+tile*16u+lane/4u;
        \\            partial[i]=y[m].x; partial[i+8u]=y[m].y;
        \\        }}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(simd==0u) {{
        \\        #pragma unroll
        \\        for(uint m=0; m<TM; ++m) {{
        \\            float sum=partial[m*P*32u+lane];
        \\            #pragma unroll
        \\            for(uint s=1u; s<P; ++s) sum+=partial[(m*P+s)*32u+lane];
        \\            out[(g.y*TM+m)*N+g.x*32u+lane]=sum;
        \\        }}
        \\    }}
        \\}}
    , .{ msl.exl3_tile_msl, parts, k, n, rate, tile_m });
    defer a.free(source);
    return .{
        .id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }),
        .launch = .{ .grid = .{ n / 32, rows / tile_m, 1 }, .block = .{ local, 1, 1 } },
        .spec = spec,
    };
}

fn routedExl3Metal(a: Alloc, p: RoutedExl3) ![]u8 {
    const init =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\inline bool fits(uint offset, uint size, uint limit, uint align) {
        \\    return offset <= limit && size <= limit-offset && (offset & (align-1u))==0u;
        \\}
        \\
    ;
    if (p.stage == .dot) return std.fmt.allocPrint(a, "{s}{s}" ++
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\    device const uchar* bank [[buffer(2)]], device const uint* route [[buffer(3)]],
        \\    device const uint* meta [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
        \\    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {{
        \\    constexpr uint K={d}u, N={d}u, E={d}u, B={d}u, TK={d}u, RS={d}u;
        \\    const uint expert=route[(g.y/TK)*RS+g.y%TK], tile=g.x*4u+simd;
        \\    float2 y(0.0f);
        \\    if(expert<E) {{
        \\        const uint base=meta[expert*5u], rate=meta[expert*5u+1u];
        \\        if(rate<=12u && fits(base,(K*N/16u)*rate,B,4u)) {{
        \\            device const uint* matrix=reinterpret_cast<device const uint*>(bank+base);
        \\            device const float* input=x+g.y*K;
        \\            switch(rate) {{
        \\                case 2u: y=project<2u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 3u: y=project<3u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 4u: y=project<4u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 5u: y=project<5u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 6u: y=project<6u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 7u: y=project<7u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 8u: y=project<8u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 10u: y=project<10u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\                case 12u: y=project<12u,K,N>(matrix,input,tile,lane,0u,K/16u); break;
        \\            }}
        \\        }}
        \\    }}
        \\    const uint row=g.y*N+tile*16u+lane/4u;
        \\    if((lane&3u)==0u) {{ out[row]=y.x; out[row+8u]=y.y; }}
        \\}}
    , .{ init, msl.exl3_tile_msl, p.input_width, p.output_width, p.experts, p.bank_bytes, p.top_k, p.routeStride() });
    return std.fmt.allocPrint(a, "{s}" ++
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\    device const uchar* bank [[buffer(2)]], device const uint* route [[buffer(3)]],
        \\    device const uint* meta [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
        \\    constexpr uint W={d}u, E={d}u, B={d}u, TK={d}u, RS={d}u;
        \\    constexpr bool POST={s};
        \\    const uint expert=route[(g.y/TK)*RS+g.y%TK], base=g.x*128u+lane;
        \\    const uint idx={s}*W+base;
        \\    const uint4 strides(0u,32u,64u,96u);
        \\    float4 v(0.0f);
        \\    if(expert<E) {{
        \\        const uint sign_offset=meta[expert*5u+(POST ? 3u : 2u)], scale_offset=meta[expert*5u+4u];
        \\        if(fits(sign_offset,W*2u,B,2u)) {{
        \\            device const half* sign=reinterpret_cast<device const half*>(bank+sign_offset)+base;
        \\            #pragma unroll
        \\            for(uint j=0; j<4u; ++j) v[j]=x[idx+strides[j]]*(POST ? 1.0f : float(sign[strides[j]]));
        \\            #pragma unroll
        \\            for(uint s=1u; s<32u; s*=2u) {{
        \\                const float4 other=simd_shuffle_xor(v,s);
        \\                v=(lane&s)==0u ? v+other : other-v;
        \\            }}
        \\            const float4 d(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
        \\            v=float4(d.xy+d.zw,d.xy-d.zw)*0.08838834764831844f;
        \\            if(POST) {{
        \\                const bool has_scale=fits(scale_offset,W*2u,B,2u);
        \\                device const half* scale=reinterpret_cast<device const half*>(bank+(has_scale ? scale_offset : 0u))+base;
        \\                #pragma unroll
        \\                for(uint j=0; j<4u; ++j) v[j]=(v[j]*float(sign[strides[j]]))*(has_scale ? float(scale[strides[j]]) : 1.0f);
        \\            }}
        \\        }}
        \\    }}
        \\    #pragma unroll
        \\    for(uint j=0; j<4u; ++j) out[g.y*W+base+strides[j]]=v[j];
        \\}}
    , .{ init, p.output_width, p.experts, p.bank_bytes, p.top_k, p.routeStride(), if (p.stage == .rotate_output) "true" else "false", if (p.broadcast_input) "(g.y/TK)" else "g.y" });
}

fn routedExl3Cpu(p: RoutedExl3, ptrs: []const [*]u8, sizes: [8]usize) void {
    if (ptrs.len < 5) return;
    const out = typed(f32, ptrs[0], sizes[0] / 4);
    const x = typed(f32, ptrs[1], sizes[1] / 4);
    const bank = ptrs[2][0..sizes[2]];
    const routes = typed(u32, ptrs[3], sizes[3] / 4);
    const metadata = typed(u32, ptrs[4], sizes[4] / 4);
    for (0..@as(usize, p.tokens) * p.top_k) |route| {
        const expert = routes[route / p.top_k * p.routeStride() + route % p.top_k];
        const dst = out[route * p.output_width ..][0..p.output_width];
        if (expert >= p.experts) {
            @memset(dst, 0);
            continue;
        }
        const input_row = if (p.broadcast_input) route / p.top_k else route;
        const src = x[input_row * p.input_width ..][0..p.input_width];
        const meta = metadata[@as(usize, expert) * 5 ..][0..5];
        if (p.stage == .dot) {
            const codec: msl.CodecId = switch (meta[1]) {
                2 => .exl3_mul1_r2,
                3 => .exl3_mul1_r3,
                4 => .exl3_mul1_r4,
                5 => .exl3_mul1_r5,
                6 => .exl3_mul1_r6,
                7 => .exl3_mul1_r7,
                8 => .exl3_mul1_r8,
                10 => .exl3_mul1_r10,
                12 => .exl3_mul1_r12,
                else => {
                    @memset(dst, 0);
                    continue;
                },
            };
            const bytes = (@as(usize, p.input_width) * p.output_width / 16) * meta[1];
            if (meta[0] > bank.len or bytes > bank.len - meta[0]) {
                @memset(dst, 0);
                continue;
            }
            cpu.runCodegen(.{ .matvec_quant = .{ .k = p.input_width, .n = p.output_width, .codec_id = codec } }, .{ .out = dst, .input = src, .weights = bank[meta[0]..][0..bytes] }) catch @memset(dst, 0);
        } else {
            const post = p.stage == .rotate_output;
            const sign = meta[if (post) 3 else 2];
            const scale = meta[4];
            if (sign > bank.len or @as(usize, p.output_width) * 2 > bank.len - sign) {
                @memset(dst, 0);
                continue;
            }
            const scaled = post and scale <= bank.len and @as(usize, p.output_width) * 2 <= bank.len - scale;
            for (0..p.output_width / 128) |block| {
                var v: [128]f32 = undefined;
                const base = block * 128;
                for (&v, src[base..][0..128], 0..) |*val, input, j| val.* = input * (if (post) @as(f32, 1) else halfAt(bank, sign + (base + j) * 2));
                const y = dst[base..][0..128];
                cpu.runCodegen(.{ .orth_transform = .{ .kind = .had128, .rows = 1 } }, .{ .out = y, .input = &v }) catch unreachable;
                if (post) for (y, 0..) |*val, j| {
                    val.* *= halfAt(bank, sign + (base + j) * 2);
                    if (scaled) val.* *= halfAt(bank, scale + (base + j) * 2);
                };
            }
        }
    }
}

fn halfAt(data: []const u8, offset: usize) f32 {
    const v: f16 = @bitCast(std.mem.readInt(u16, data[offset..][0..2], .little));
    return v;
}

fn finiteScore(x: f32) f32 {
    return if (std.math.isNan(x)) -std.math.inf(f32) else x;
}

/// Factorized diagonal scan: [time, head, lane] X, [time, head]
/// decay/dt, [time, group, state] B/C, and [head] skip D.
pub const FactorizedScan = struct {
    steps: u32,
    heads: u32,
    head_dim: u32,
    groups: u32,
    state: u32,
    reverse: bool,
    persistent: bool = false,

    pub fn bindingBytes(p: FactorizedScan) ![8]usize {
        if (p.steps == 0 or p.heads == 0 or p.head_dim == 0 or p.groups == 0 or p.heads % p.groups != 0 or
            p.state == 0 or p.state > msl.ScanLinear.max_state_width) return error.InvalidShape;
        const th = try std.math.mul(u32, p.steps, p.heads);
        const cells = try std.math.mul(u32, th, p.head_dim);
        const coeffs = try std.math.mul(u32, try std.math.mul(u32, p.steps, p.groups), p.state);
        const state_cells = if (p.persistent) try std.math.mul(u32, try std.math.mul(u32, p.heads, p.head_dim), p.state) else 0;
        if (p.persistent and p.reverse) return error.InvalidShape;
        return .{ @as(usize, cells) * 4, @as(usize, cells) * 4, @as(usize, th) * 4, @as(usize, th) * 4, @as(usize, coeffs) * 4, @as(usize, coeffs) * 4, @as(usize, p.heads) * 4, @as(usize, state_cells) * 4 };
    }
};

pub fn compileFactorizedScan(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, p: FactorizedScan) !struct { id: hal.KernelId, launch: hal.LaunchConfig } {
    _ = try p.bindingBytes();
    if (dev.kind() == .cpu) return .{ .id = try dev.compileKernel(.{ .cpu_fn = factorizedScanCpu }), .launch = .{ .block = .{ 1, 1, 1 } } };
    const channels = p.heads * p.head_dim;
    const local = @min(64, device_caps.max_workgroup_threads.value);
    if (local == 0) return error.InvalidLaunch;
    const groups = 1 + (channels - 1) / local;
    if (groups > 65535) return error.InvalidLaunch;
    const id = switch (dev.kind()) {
        .metal => blk: {
            const source = try std.fmt.allocPrint(a,
                \\#include <metal_stdlib>
                \\using namespace metal;
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\    device const float* decay [[buffer(2)]], device const float* dt [[buffer(3)]],
                \\    device const float* b [[buffer(4)]], device const float* c [[buffer(5)]],
                \\    device const float* d [[buffer(6)]]{s}, uint ch [[thread_position_in_grid]]) {{
                \\    constexpr uint T={d}u, H={d}u, HD={d}u, G={d}u, S={d}u;
                \\    if (ch >= H*HD) return;
                \\    uint h = ch/HD, g = h/(H/G);
                \\    {s}
                \\    for (uint i = 0; i < T; ++i) {{
                \\        uint t = {s}, th = t*H + h, cell = t*H*HD + ch, base = (t*G + g)*S;
                \\        float xv = x[cell], drive = dt[th] * xv, sum = d[h] * xv;
                \\        for (uint j = 0; j < S; ++j) {{
                \\            state[j] = fma(decay[th], state[j], drive * b[base+j]);
                \\            sum = fma(state[j], c[base+j], sum);
                \\        }}
                \\        out[cell] = sum;
                \\    }}
                \\}}
            , .{ if (p.persistent) ", device float* saved [[buffer(7)]]" else "", p.steps, p.heads, p.head_dim, p.groups, p.state, if (p.persistent) "device float* state = saved + ch*S;" else "float state[S] = {};", if (p.reverse) "T - 1u - i" else "i" });
            defer a.free(source);
            break :blk try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
        },
        .vulkan => blk: {
            const words = try factorizedScanWords(a, p, local);
            defer a.free(words);
            break :blk try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
        },
        else => return error.UnsupportedBackend,
    };
    return .{ .id = id, .launch = .{ .grid = .{ groups, 1, 1 }, .block = .{ local, 1, 1 } } };
}

fn factorizedScanCpu(ptrs: []const [*]u8, push: []const u8, _: [3]u32) void {
    if (ptrs.len < 7 or push.len != @sizeOf(FactorizedScan)) return;
    var p: FactorizedScan = undefined;
    @memcpy(std.mem.asBytes(&p), push);
    const sizes = p.bindingBytes() catch return;
    var f: [7][]f32 = undefined;
    for (&f, ptrs[0..7], sizes[0..7]) |*buf, ptr, len| buf.* = typed(f32, ptr, len / 4);
    const channels = @as(usize, p.heads) * p.head_dim;
    const saved = if (p.persistent) blk: {
        if (ptrs.len < 8) return;
        break :blk typed(f32, ptrs[7], sizes[7] / 4);
    } else null;
    for (0..channels) |ch| {
        const h = ch / p.head_dim;
        const g = h / (p.heads / p.groups);
        var scratch: [msl.ScanLinear.max_state_width]f32 = undefined;
        const state = if (saved) |data| data[ch * p.state ..][0..p.state] else scratch[0..p.state];
        if (saved == null) @memset(state, 0);
        for (0..p.steps) |i| {
            const t = if (p.reverse) p.steps - 1 - i else i;
            const th = t * p.heads + h;
            const cell = t * channels + ch;
            const base = (t * p.groups + g) * p.state;
            const xv = f[1][cell];
            const drive = f[3][th] * xv;
            var sum = f[6][h] * xv;
            for (state, f[4][base..][0..p.state], f[5][base..][0..p.state]) |*s, b, c| {
                s.* = @mulAdd(f32, f[2][th], s.*, drive * b);
                sum = @mulAdd(f32, s.*, c, sum);
            }
            f[0][cell] = sum;
        }
    }
}

/// Compile one Wave 1 codegen pass. Position-backed attention can use the
/// backend's tiled Split-K implementation without changing bindings.
/// The caller owns the kernel ID. CPU dispatches pass the native bytes of
/// `compiled.spec`; GPU dispatches leave push_constants empty.
pub fn compileCodegen(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, spec: msl.CodegenSpec) !CodegenCompiled {
    _ = try codegenBindingLayout(spec);
    const backend = dev.kind();
    if (backend == .cpu) {
        if (usesVariableWeights(spec)) return error.UnsupportedCodec;
        if (spec == .orth_transform and (!std.meta.eql(spec.orth_transform.gains, @as([3]?msl.OrthTransform.Gain, @splat(null))) or spec.orth_transform.round_to != .f32)) return error.UnsupportedKernel;
        return .{
            .id = try dev.compileKernel(.{ .cpu_fn = codegenCpuAdapter }),
            .launch = .{ .block = .{ 1, 1, 1 } },
            .spec = spec,
        };
    }
    if (backend != .metal and backend != .vulkan) return error.UnsupportedBackend;
    // The legacy runtime-visible ABI uses inline constants on the GPU. Use
    // position_slot for a buffer-backed key count or the legacy compiler path.
    if (spec == .sdpa_decode) {
        if (spec.sdpa_decode.runtime_visible) return error.UnsupportedKernel;
        const tuned = try compileKernel(a, dev, device_caps, .{ .sdpa_decode = spec.sdpa_decode });
        return .{ .id = tuned.id, .launch = tuned.launch, .spec = spec };
    }
    if (backend == .vulkan and spec == .orth_transform and device_caps.max_workgroup_threads.value >= 32 and
        (try dev.cooperativeCaps()).allowsShuffle32())
    shuffled: {
        const p = spec.orth_transform;
        const d = try spirv.dispatchOrthShuffle(p);
        const words = try spirv.emitOrthShuffle(a, p);
        defer a.free(words);
        const id = dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }) catch |err| switch (err) {
            error.UnsupportedVulkan, error.VulkanFailure => break :shuffled,
            else => return err,
        };
        return .{ .id = id, .launch = .{ .grid = d.groups, .block = d.local }, .spec = spec };
    }
    const launch = try codegenGpuLaunch(backend, device_caps, spec);
    if (portableRsqrt(spec)) return .{ .id = try compileRsqrt(a, dev, spec.elementwise.count, launch), .launch = launch, .spec = spec };
    const id = if (backend == .metal) blk: {
        const source = try msl.emitCodegen(a, spec);
        defer a.free(source);
        break :blk try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
    } else blk: {
        const words = try spirv.emitCodegen(a, spec);
        defer a.free(words);
        break :blk try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
    };
    return .{ .id = id, .launch = launch, .spec = spec };
}

fn codegenGpuLaunch(backend: caps.BackendKind, device_caps: caps.DeviceCaps, spec: msl.CodegenSpec) !hal.LaunchConfig {
    const metal = backend == .metal;
    const d = if (metal) try msl.dispatchCodegen(spec, device_caps.warp_size.value) else try spirv.dispatchCodegen(spec);
    if (@as(u64, d.local[0]) * d.local[1] * d.local[2] > device_caps.max_workgroup_threads.value)
        return error.InvalidLaunch;
    if (metal) {
        // Match the Metal HAL's group-times-block representability check.
        for (d.groups, d.local) |g, l| _ = std.math.mul(u32, g, l) catch return error.InvalidLaunch;
        const needs_subgroups = switch (spec) {
            .matvec_quant, .sdpa_decode, .sdpa, .scan_linear, .grouped_matmul => true,
            .reduce_norm => |p| p.kind != .max_pool2d,
            .matmul_tiled => |p| metalMatrixTile(p),
            else => false,
        };
        if (needs_subgroups and !device_caps.supports_subgroups.value) return error.InvalidLaunch;
    }
    const scratch_words: u32 = switch (spec) {
        .orth_transform => |p| p.width() * (if (metal) @as(u32, 1) else 2),
        .matvec_quant => |p| if (metal)
            (if (p.split_k > 1) p.rows_per_wg * p.split_k else 0)
        else if (p.rows_per_wg == 1 and p.split_k == 1 and p.k <= 16) 0 else d.local[0],
        .matmul_tiled => |p| if (metal)
            (if (metalMatrixTile(p)) 2 * 8 * 9 else p.tile_k * (p.tile_m + p.tile_n))
        else
            vulkanCodegenMatmulScratch(p),
        else => 0,
    };
    if (scratch_words * @sizeOf(f32) > device_caps.shared_mem_bytes.value) return error.InvalidLaunch;
    // Wave 1 declares scratch in the shader, not as a dynamic HAL allocation.
    return .{ .grid = d.groups, .block = d.local };
}

// These are the static scratch selections in the matching Wave 1 emitters.
fn metalMatrixTile(p: msl.Matmul) bool {
    if (p.use_mma) |enabled| return enabled;
    return p.tile_n == 8 and ((p.tile_m == 8 and p.tile_k == 8) or
        (p.m >= 4 and p.tile_m == 4 and p.tile_k == 32));
}

fn vulkanCodegenMatmulScratch(p: msl.Matmul) u32 {
    if (p.tile_m == 4 and p.tile_n == 8 and p.tile_k == 32 and
        (p.m < 8 or @as(u64, p.m) * p.n * p.k < 1 << 20)) return 0;
    const n: u32 = @min(p.n, p.tile_n, 64);
    const m: u32 = @min(p.m, p.tile_m, 128 / n);
    const k: u32 = @min(p.k, p.tile_k, 32);
    return if (m >= 2 and n >= 2 and k >= 8) (m + n) * k else 0;
}

/// The returned kernel ID belongs to the caller. Compilers consume source
/// synchronously. CPU dispatches pass std.mem.asBytes(&compiled.spec).
fn usesVariableWeights(spec: msl.CodegenSpec) bool {
    return switch (spec) {
        .matvec_quant => |p| p.codec_id == .lbf11,
        .matmul_tiled => |p| p.codec_id == .lbf11,
        else => false,
    };
}

pub fn compileKernel(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, requested: msl.KernelSpec) !Compiled {
    var spec = requested;
    if (dev.kind() == .metal and spec == .matmul_tiled and spec.matmul_tiled.m >= 8 and
        spec.matmul_tiled.use_mma == null and device_caps.warp_size.value == 32 and device_caps.supports_subgroups.value)
    {
        spec.matmul_tiled = spec.matmul_tiled.withCooperativeCaps(try dev.cooperativeCaps());
    }
    switch (dev.kind()) {
        .cpu => {
            if (usesVariableWeights(spec.codegen())) return error.UnsupportedCodec;
            _ = try cpuLayout(spec);
            return .{ .id = try dev.compileKernel(.{ .cpu_fn = cpuAdapter }), .launch = .{ .block = .{ 1, 1, 1 } }, .spec = spec };
        },
        .metal => {
            if (spec == .sdpa_decode) {
                if (try metalSdpaGroups(spec, device_caps)) |groups|
                    return compileMetalSdpa(a, dev, spec, groups);
            }
            if (metalWideGemmDispatch(spec, device_caps)) |d| wide: {
                const source = try msl.WideMatmul.emit(a, spec.matmul_tiled);
                defer a.free(source);
                const id = dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }) catch |err| switch (err) {
                    error.MetalLibraryCompilationFailed, error.MetalPipelineCreationFailed => break :wide,
                    else => return err,
                };
                return .{ .id = id, .launch = .{ .grid = d.groups, .block = d.local }, .spec = spec };
            }
            if (try metalKGemmDispatch(spec, device_caps)) |d| fast: {
                const source = try emitMetalKGemm(a, spec.matmul_tiled);
                defer a.free(source);
                const id = dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }) catch |err| switch (err) {
                    // Subgroup support does not imply SIMDgroup matrix support.
                    error.MetalLibraryCompilationFailed, error.MetalPipelineCreationFailed => break :fast,
                    else => return err,
                };
                return .{ .id = id, .launch = .{ .grid = d.groups, .block = d.local }, .spec = spec };
            }
            if (try metalTrellis(a, dev, device_caps, spec)) |compiled| return compiled;
            setDefaultMetalQ4KGroups(&spec, device_caps);
            const rows = metalKGemvRows(spec, device_caps);
            const d = try metalDispatchRows(spec, device_caps, rows);
            const source = if (rows != 0) try emitMetalKGemv(a, spec.matvec_quant, rows) else try msl.emit(a, spec);
            defer a.free(source);
            return .{
                .id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }),
                .launch = .{ .grid = d.groups, .block = d.local },
                .spec = spec,
            };
        },
        .vulkan => {
            if (try compileVulkanKGemv(a, dev, device_caps, spec)) |compiled| return compiled;
            // Keep the baseline reduction/accumulation schedule for decode
            // and narrow slabs. Use the shuffle tile only for wide prefill.
            if (spec == .matmul_tiled and spec.matmul_tiled.m >= 32) if (spirv.dispatchTrellisShuffle(spec)) |launch| shuffled: {
                if (launch.local[0] > device_caps.max_workgroup_threads.value or !(try dev.cooperativeCaps()).allowsShuffle32()) break :shuffled;
                const words = try spirv.emitTrellisShuffle(a, spec);
                defer a.free(words);
                const id = dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }) catch |err| switch (err) {
                    error.UnsupportedVulkan, error.VulkanFailure => break :shuffled,
                    else => return err,
                };
                return .{ .id = id, .launch = .{ .grid = launch.groups, .block = launch.local }, .spec = spec };
            };
            const d = try spirv.dispatch(spec); // validates the shared spec
            if (vulkanSdpaPlan(spec, device_caps)) |plan| specialized: {
                const words = try vulkanSdpaWords(a, spec.sdpa_decode, plan);
                defer a.free(words);
                const id = dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }) catch |err| switch (err) {
                    error.UnsupportedVulkan, error.VulkanFailure => break :specialized,
                    else => return err,
                };
                const launch = plan.dispatch(spec.sdpa_decode);
                return .{ .id = id, .launch = .{ .grid = launch.groups, .block = launch.local }, .spec = spec };
            }
            if (vulkanWideGemmDispatch(spec, device_caps)) |launch| wide: {
                const words = try spirv.WideMatmul.emit(a, spec.matmul_tiled);
                defer a.free(words);
                const id = dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }) catch |err| switch (err) {
                    error.UnsupportedVulkan, error.VulkanFailure => break :wide,
                    else => return err,
                };
                return .{ .id = id, .launch = .{ .grid = launch.groups, .block = launch.local }, .spec = spec };
            }
            if (vulkanPrefillMatmulDispatch(spec, device_caps)) |launch| specialized: {
                const words = try vulkanPrefillMatmulWords(a, spec.matmul_tiled, launch);
                defer a.free(words);
                const id = dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }) catch |err| switch (err) {
                    error.UnsupportedVulkan, error.VulkanFailure => break :specialized,
                    else => return err,
                };
                return .{ .id = id, .launch = .{ .grid = launch.groups, .block = launch.local }, .spec = spec };
            }
            const words = try spirv.emit(a, spec);
            defer a.free(words);
            return .{
                .id = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }),
                .launch = .{ .grid = d.groups, .block = d.local },
                .spec = spec,
            };
        },
        else => return error.UnsupportedBackend,
    }
}

pub fn compileQ4KSwiGluPrefill(a: Alloc, dev: hal.Device, c: caps.DeviceCaps, matmul: msl.Matmul) !?Compiled {
    if (dev.kind() != .metal) return null;
    const p = matmul.withCooperativeCaps(try dev.cooperativeCaps());
    const d = msl.WideMatmul.dispatchSwiGlu(p) orelse return null;
    if (!c.supports_fp16.value or d.local[0] > c.max_workgroup_threads.value or
        c.shared_mem_bytes.value < msl.WideMatmul.swigluSharedBytes(p)) return null;
    const source = try msl.WideMatmul.emitSwiGlu(a, p);
    defer a.free(source);
    const id = dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }) catch |err| switch (err) {
        error.MetalLibraryCompilationFailed, error.MetalPipelineCreationFailed => return null,
        else => return err,
    };
    return .{ .id = id, .launch = .{ .grid = d.groups, .block = d.local }, .spec = .{ .matmul_tiled = p } };
}

pub fn compileQ4KSiblingPrefill(a: Alloc, dev: hal.Device, c: caps.DeviceCaps, pack: msl.Q4KSiblings, rows: u32) !?Compiled {
    if (dev.kind() != .metal) return null;
    const p = (msl.Matmul{
        .m = rows,
        .k = pack.k,
        .n = pack.maxColumns(),
        .codec_id = .gguf_q4_k,
        .tile_m = 8,
        .tile_n = 16,
        .tile_k = 32,
        .prefill = true,
    }).withCooperativeCaps(try dev.cooperativeCaps());
    const spec: msl.KernelSpec = .{ .matmul_tiled = p };
    _ = metalWideGemmDispatch(spec, c) orelse return null;
    const d = msl.WideMatmul.dispatchSiblings(p, pack) orelse return null;
    const source = try msl.WideMatmul.emitSiblings(a, p, pack);
    defer a.free(source);
    const id = dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }) catch |err| switch (err) {
        error.MetalLibraryCompilationFailed, error.MetalPipelineCreationFailed => return null,
        else => return err,
    };
    return .{ .id = id, .launch = .{ .grid = d.groups, .block = d.local }, .spec = spec };
}

fn metalWideGemmDispatch(spec: msl.KernelSpec, c: caps.DeviceCaps) ?msl.Dispatch {
    if (spec != .matmul_tiled or c.fingerprint.backend != .metal or c.warp_size.value != 32 or
        !c.supports_subgroups.value or !c.supports_fp16.value) return null;
    const launch = msl.WideMatmul.dispatch(spec.matmul_tiled) orelse return null;
    if (c.max_workgroup_threads.value < launch.local[0] or c.shared_mem_bytes.value < msl.WideMatmul.sharedBytes(spec.matmul_tiled)) return null;
    return launch;
}

fn metalDispatch(spec: msl.KernelSpec, device_caps: caps.DeviceCaps) !msl.Dispatch {
    if (metalWideGemmDispatch(spec, device_caps)) |d| return d;
    if (try metalKGemmDispatch(spec, device_caps)) |d| return d;
    var selected = spec;
    setDefaultMetalQ4KGroups(&selected, device_caps);
    return metalDispatchRows(selected, device_caps, metalKGemvRows(selected, device_caps));
}

fn setDefaultMetalQ4KGroups(spec: *msl.KernelSpec, c: caps.DeviceCaps) void {
    if (spec.* != .matvec_quant) return;
    const p = &spec.matvec_quant;
    if (p.codec_id == .gguf_q4_k and p.rows_per_wg == 1 and p.q4k_rows_per_simdgroup == 0 and
        p.n >= 8192 and c.max_workgroup_threads.value >= 64 and metalKGemvRows(spec.*, c) != 0)
        p.rows_per_wg = 2;
}

fn metalDispatchRows(spec: msl.KernelSpec, device_caps: caps.DeviceCaps, rows: u32) !msl.Dispatch {
    var d = try msl.dispatch(spec, device_caps.warp_size.value);
    if (rows != 0) {
        // With split-K disabled, keep the same SIMDgroups per threadgroup
        // as the chosen schedule but issue several rows in each SIMDgroup.
        const p = spec.matvec_quant;
        const tile = p.rows_per_wg * rows;
        d.groups[0] = p.n / tile + @intFromBool(p.n % tile != 0);
    }
    if (@as(u64, d.local[0]) * d.local[1] * d.local[2] > device_caps.max_workgroup_threads.value)
        return error.InvalidLaunch;
    for (d.groups, d.local) |g, l| _ = std.math.mul(u32, g, l) catch return error.InvalidLaunch;
    const scratch: u64 = switch (spec) {
        .matvec_quant => |p| if (p.split_k > 1) @as(u64, p.rows_per_wg) * p.split_k * @sizeOf(f32) else 0,
        .matmul_tiled => |p| @as(u64, p.tile_k) * (p.tile_m + p.tile_n) * @sizeOf(f32),
        else => 0,
    };
    if (scratch > device_caps.shared_mem_bytes.value) return error.InvalidLaunch;
    // Scratch in these shaders is statically declared, not a HAL allocation.
    return d;
}

// Unlike the generic lane-strided decoder, each lane consumes an entire
// packed word (eight weights) and reuses its x vectors for adjacent rows.
// Split-K and less common fused epilogues stay on the generic MSL emitter.
fn metalKGemvRows(spec: msl.KernelSpec, device_caps: caps.DeviceCaps) u32 {
    if (device_caps.fingerprint.backend != .metal or device_caps.warp_size.value != 32 or spec != .matvec_quant) return 0;
    const p = spec.matvec_quant;
    if (p.split_k != 1) return 0;
    if (p.codec_id == .gguf_q4_k and p.q4k_rows_per_simdgroup != 0) return p.q4k_rows_per_simdgroup;
    return metalKGemvFamilyRows(p);
}

fn metalKGemvFamilyRows(p: msl.Matvec) u32 {
    if ((p.codec_id != .gguf_q4_k and p.codec_id != .gguf_q6_k) or p.k == 0 or p.k % 256 != 0) return 0;
    _ = msl.epilogueBindings(p.epilogue) catch return 0;
    if (p.codec_id == .gguf_q6_k) for (p.epilogue.slice()) |op| switch (op) {
        .add_residual, .add_bias, .mul_scale => {},
        else => return 0,
    };
    if (metalKGemvOverride(p)) |rows| return rows;
    return if (p.codec_id == .gguf_q4_k and p.n >= 4096) 2 else 1;
}

fn metalKGemvOverride(p: msl.Matvec) ?u32 {
    const text = std.mem.span(std.c.getenv("ZORD_METAL_K_GEMV_ROWS") orelse return null);
    if (text.len != 1) return null;
    return switch (text[0]) {
        '0' => 0,
        '1', '2', '4' => @min(p.n, text[0] - '0'),
        '8' => if (p.codec_id == .gguf_q4_k) @min(p.n, 8) else null,
        else => null,
    };
}

const metal_k_preamble =
    \\inline uint4 load_u8x4(device const uchar* p) {
    \\    return uint4(uchar4(*(device const packed_uchar4*)p));
    \\}
    \\
;

const metal_k_q4 =
    \\inline float2 q4_d(device const uchar* b) {
    \\    return float2(as_type<half2>(uchar4(*(device const packed_uchar4*)b)));
    \\}
    \\inline void q4_scale_min(device const uchar* b, uint strip, thread uint2& sc, thread uint2& mn) {
    \\    const uint off = (strip & 1u) * 2u;
    \\    sc = uint2(uchar2(*(device const packed_uchar2*)(b + 4u + off)));
    \\    mn = uint2(uchar2(*(device const packed_uchar2*)(b + 8u + off)));
    \\    if (strip < 2u) {
    \\        sc &= 63u;
    \\        mn &= 63u;
    \\    } else {
    \\        const uint2 mid = uint2(uchar2(*(device const packed_uchar2*)(b + 12u + off)));
    \\        sc = (mid & 15u) | ((sc >> 6u) << 4u);
    \\        mn = (mid >> 4u) | ((mn >> 6u) << 4u);
    \\    }
    \\}
    \\
;

const metal_k_q6 =
    \\inline float q6_d(device const uchar* b) {
    \\    return float(as_type<half>(uchar2(*(device const packed_uchar2*)(b + 208u))));
    \\}
    \\inline float2 q6_scales(device const uchar* b, uint tile, uint plane, uint i) {
    \\    const uint off = 192u + tile*8u + plane*2u + i/16u;
    \\    return float2(as_type<char>(b[off]), as_type<char>(b[off + 4u]));
    \\}
    \\inline void q6_codes(uint4 ql, uint4 qh, thread float4& q0, thread float4& q1) {
    \\    q0 = float4((ql & 15u) | ((qh & 3u) << 4u)) - 32.0f;
    \\    q1 = float4((ql >> 4u) | (qh & 48u)) - 32.0f;
    \\}
    \\
;

const metal_k_gemv_q6 =
    \\inline float block_dot(device const uchar* b, uint tile, uint plane, uint i,
    \\                       float4 xl, float4 xh) {
    \\    // Planes 0/2 or 1/3 share the same four low and high bytes.
    \\    // The 210-byte stride precludes an aligned uint load on every block.
    \\    const uint4 ql = load_u8x4(b + tile*64u + plane*32u + i);
    \\    const uint4 qh = load_u8x4(b + 128u + tile*32u + i) >> (2u*plane);
    \\    const float2 sc = q6_scales(b, tile, plane, i);
    \\    float4 q0, q1;
    \\    q6_codes(ql, qh, q0, q1);
    \\    return q6_d(b) * (sc.x * dot(xl, q0) + sc.y * dot(xh, q1));
    \\}
    \\
;

fn emitMetalKGemv(a: Alloc, p: msl.Matvec, rows: u32) ![]u8 {
    if (p.codec_id == .gguf_q4_k) return msl.emitQ4KMatvecScheduled(a, p, rows, p.q4k_lanes);
    const geom = try msl.geometry(p.codec_id);
    const bindings = try msl.epilogueBindings(p.epilogue);
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(a);
    try source.appendSlice(a, "#include <metal_stdlib>\nusing namespace metal;\n" ++ metal_k_preamble ++ metal_k_q6 ++ metal_k_gemv_q6);
    try source.print(a,
        \\constant uint N = {d}u, BLOCKS = {d}u, BLOCK_BYTES = {d}u, ROWS = {d}u, SIMD_GROUPS = {d}u;
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\                        device const uchar* w [[buffer(2)]]
    , .{ p.n, p.k / geom.block_elems, geom.block_bytes, rows, p.rows_per_wg });
    for (0..bindings.len) |i| try source.print(a, ", device const float* e{d} [[buffer({d})]]", .{ i, 4 + i });
    try source.appendSlice(a,
        \\, uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        \\                         uint sg [[simdgroup_index_in_threadgroup]]) {
        \\    const uint row = (group * SIMD_GROUPS + sg) * ROWS;
        \\    if (row >= N) return;
        \\    const uint live = N % ROWS == 0u ? ROWS : min(ROWS, N - row);
        \\    const uint i = (lane & 7u) * 4u;
        \\    float acc[ROWS] = {0.0f};
        \\
    );
    try source.appendSlice(a,
        \\    const uint tile = lane / 16u, plane = (lane / 8u) & 1u;
        \\    const uint xoff = tile * 128u + plane * 32u + i;
        \\    const uint xspan = 64u;
        \\    const uint row_bytes = BLOCKS * BLOCK_BYTES;
        \\    for (uint k = 0u; k < BLOCKS; ++k) {
        \\        device const float* xk = x + k * 256u + xoff;
        \\        const float4 xl = float4(*(device const packed_float4*)xk);
        \\        const float4 xh = float4(*(device const packed_float4*)(xk + xspan));
        \\        #pragma clang loop unroll(full)
        \\        for (uint r = 0u; r < ROWS; ++r) {
        \\            if (r >= live) break;
        \\            device const uchar* b = w + (row + r) * row_bytes + k * BLOCK_BYTES;
        \\            acc[r] += block_dot(b, tile, plane, i, xl, xh);
        \\        }
        \\    }
        \\    #pragma clang loop unroll(full)
        \\    for (uint r = 0u; r < ROWS; ++r) {
        \\        if (r >= live) break;
        \\        float v = simd_sum(acc[r]);
        \\        if (lane == 0u) {
        \\            const uint j = row + r;
        \\
    );
    for (p.epilogue.slice()) |op| switch (op) {
        .add_bias, .add_residual => |id| try source.print(a, "            v += e{d}[j];\n", .{bindings.index(id).?}),
        .mul_scale => |id| try source.print(a, "            v *= e{d}[j];\n", .{bindings.index(id).?}),
        else => unreachable,
    };
    try source.appendSlice(a, "            out[j] = v;\n        }\n    }\n}\n");
    return source.toOwnedSlice(a);
}

// Match the packed eight-token slab from prefillMatmul. Other schedule
// shapes and epilogues remain available through the generic MSL emitter.
const metal_k_gemm_threads = 64;
const metal_k_gemm_cols = 16;

fn metalKGemmDispatch(spec: msl.KernelSpec, device_caps: caps.DeviceCaps) !?msl.Dispatch {
    if (spec != .matmul_tiled or device_caps.fingerprint.backend != .metal or
        device_caps.warp_size.value != 32 or !device_caps.supports_subgroups.value or
        !device_caps.supports_fp16.value or device_caps.max_workgroup_threads.value < metal_k_gemm_threads) return null;
    const p = spec.matmul_tiled;
    if (p.m != 8 or p.tile_m != 8 or p.tile_n != metal_k_gemm_cols or p.tile_k != 32) return null;
    const stripe: u32 = switch (p.codec_id) {
        .gguf_q4_k => 64,
        .gguf_q6_k => 128,
        else => return null,
    };
    if (device_caps.shared_mem_bytes.value < metal_k_gemm_cols * stripe * @sizeOf(f32)) return null;
    _ = try spec.outputLen();
    for (p.epilogue.slice()) |op| switch (op) {
        .add_residual, .add_bias, .mul_scale => {},
        else => return null,
    };
    return .{
        .groups = .{ p.n / metal_k_gemm_cols + @intFromBool(p.n % metal_k_gemm_cols != 0), 1, 1 },
        .local = .{ metal_k_gemm_threads, 1, 1 },
    };
}

const metal_k_gemm_q4 =
    \\constant uint STRIPE = 64u;
    \\inline void unpack_stripe(device const uchar* b, uint strip, uint i, threadgroup float4* dst, bool live) {
    \\    float2 s(0.0f), m(0.0f);
    \\    if (live) {
    \\        uint2 sc, mn;
    \\        q4_scale_min(b, strip, sc, mn);
    \\        const float2 d = q4_d(b);
    \\        s = d.x * float2(sc);
    \\        m = d.y * float2(mn);
    \\    }
    \\    #pragma unroll
    \\    for (uint j = 0u; j < 2u; ++j) {
    \\        const uint4 q = live ? load_u8x4(b + 16u + strip*32u + i + j*4u) : uint4(0u);
    \\        dst[j]       = s.x * float4(q & 15u) - m.x;
    \\        dst[64u + j] = s.y * float4(q >> 4u) - m.y;
    \\    }
    \\}
    \\
;

const metal_k_gemm_q6 =
    \\constant uint STRIPE = 128u;
    \\inline void unpack_stripe(device const uchar* b, uint tile, uint i, threadgroup float4* dst, bool live) {
    \\    const float d = live ? q6_d(b) : 0.0f;
    \\    #pragma unroll
    \\    for (uint p = 0u; p < 2u; ++p) {
    \\        const float2 s = live ? d * q6_scales(b, tile, p, i) : float2(0.0f);
    \\        #pragma unroll
    \\        for (uint j = 0u; j < 2u; ++j) {
    \\            const uint l = i + j*4u;
    \\            const uint4 ql = live ? load_u8x4(b + tile*64u + p*32u + l) : uint4(0u);
    \\            const uint4 qh = live ? load_u8x4(b + 128u + tile*32u + l) : uint4(0u);
    \\            float4 q0, q1;
    \\            q6_codes(ql, qh >> (2u*p), q0, q1);
    \\            dst[p*64u + j]          = s.x * q0;
    \\            dst[128u + p*64u + j]   = s.y * q1;
    \\        }
    \\    }
    \\}
    \\
;

fn emitMetalKGemm(a: Alloc, p: msl.Matmul) ![]u8 {
    const geom = try msl.geometry(p.codec_id);
    const bindings = try msl.epilogueBindings(p.epilogue);
    var s: std.ArrayList(u8) = .empty;
    defer s.deinit(a);
    try s.appendSlice(a, "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n");
    try s.appendSlice(a, metal_k_preamble);
    try s.appendSlice(a, if (p.codec_id == .gguf_q4_k) metal_k_q4 ++ metal_k_gemm_q4 else metal_k_q6 ++ metal_k_gemm_q6);
    try s.print(a,
        \\constant uint N = {d}u, K = {d}u, BLOCK_BYTES = {d}u, TN = {d}u;
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\                        device const uchar* w [[buffer(2)]]
    , .{ p.n, p.k, geom.block_bytes, metal_k_gemm_cols });
    for (0..bindings.len) |i| try s.print(a, ", device const float* e{d} [[buffer({d})]]", .{ i, 4 + i });
    try s.appendSlice(a,
        \\, uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        \\                         uint sg [[simdgroup_index_in_threadgroup]]) {
        \\    // One FP32 8x8 output matrix per SIMDgroup. Each unpacked weight is
        \\    // shared by all eight tokens, and each nibble load feeds two K planes.
        \\    const uint col = group * TN + sg * 8u;
        \\    if (col >= N) return;
        \\    const uint wc = col + lane / 4u, i = (lane % 4u) * 8u;
        \\    constexpr uint ROW_BYTES = (K / 256u) * BLOCK_BYTES;
        \\    device const uchar* row = w + min(wc, N - 1u) * ROW_BYTES;
        \\    threadgroup float4 scratch[TN * STRIPE / 4u];
        \\    threadgroup float4* tile = scratch + sg * 8u * STRIPE / 4u;
        \\    threadgroup float* stage = reinterpret_cast<threadgroup float*>(tile);
        \\    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\    for (uint base = 0u; base < K; base += 256u) {
        \\        device const uchar* block = row + (base / 256u) * BLOCK_BYTES;
        \\        for (uint stripe = 0u; stripe < 256u / STRIPE; ++stripe) {
        \\            // Pack STRIPE/8 consecutive 8x8 matrices as [output channel, k].
        \\            unpack_stripe(block, stripe, i, tile + (i / 8u)*16u + (lane / 4u)*2u, wc < N);
        \\            simdgroup_barrier(mem_flags::mem_threadgroup);
        \\            #pragma unroll
        \\            for (uint j = 0u; j < STRIPE; j += 8u) {
        \\                simdgroup_float8x8 a, b;
        \\                simdgroup_load(a, x + base + stripe*STRIPE + j, K);
        \\                simdgroup_load(b, stage + j*8u, 8u, ulong2(0), true);
        \\                simdgroup_multiply_accumulate(acc, a, b, acc);
        \\            }
        \\            simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        }
        \\    }
        \\
    );
    if (p.epilogue.len == 0 and p.n % 8 == 0) {
        try s.appendSlice(a, "    simdgroup_store(acc, out + col, N);\n}\n");
    } else {
        try s.appendSlice(a,
            \\    // Reuse private staging for the tail and fused epilogue, without
            \\    // depending on a hardware-specific matrix register lane layout.
            \\    simdgroup_store(acc, stage, 8u);
            \\    simdgroup_barrier(mem_flags::mem_threadgroup);
            \\    #pragma unroll
            \\    for (uint j = lane; j < 64u; j += 32u) {
            \\        const uint n = col + j % 8u;
            \\        if (n >= N) continue;
            \\        const uint idx = (j / 8u)*N + n;
            \\        float v = stage[j];
            \\
        );
        for (p.epilogue.slice()) |op| switch (op) {
            .add_bias => |id| try s.print(a, "        v += e{d}[n];\n", .{bindings.index(id).?}),
            .mul_scale => |id| try s.print(a, "        v *= e{d}[n];\n", .{bindings.index(id).?}),
            .add_residual => |id| try s.print(a, "        v += e{d}[idx];\n", .{bindings.index(id).?}),
            else => unreachable,
        };
        try s.appendSlice(a, "        out[idx] = v;\n    }\n}\n");
    }
    return s.toOwnedSlice(a);
}

// Metal long-context SDPA specialization. The layout and bindings are the
// baseline ones: each query head owns one threadgroup and each SIMD-group
// streams a disjoint range of token-major K/V for that head's GQA mapping.
// This keeps per-head parallelism: sibling query heads may reread the same
// cache rows, with hardware cache reuse but no explicit cross-head sharing.
// Fixed D/32 register chunks keep the inner loops unrolled and each lane's
// memory access adjacent to its peers. Merge scratch is O(groups * D), not
// O(context), with at most 16,512 bytes for sixteen groups at D=256.
/// Two-pass, position-backed FlashDecoding for a long KV cache. The
/// legacy single-workgroup kernel is kept for prefill and for short caches.
/// The second pass is the Wave 1 CodegenSpec.sdpa combine ABI.
pub const SplitDecode = struct {
    merge: msl.CodegenSpec,
    grid_y: u32,
    vk_plan: ?VulkanSdpaPlan = null,
    metal_f16_heads: u32 = 0,

    pub fn scratchBytes(self: SplitDecode) !usize {
        return (try codegenBindingBytes(self.merge))[1];
    }
};

fn metalF16Heads(p: msl.Sdpa, c: caps.DeviceCaps) u32 {
    if (c.fingerprint.backend != .metal or c.warp_size.value != 32 or !c.supports_subgroups.value or c.max_workgroup_threads.value < 32 or
        p.kv_dtype != .f16 or p.head_dim == 0 or p.head_dim % 128 != 0 or p.head_dim > 256 or p.kv_heads == 0 or
        p.valueWidth() != p.head_dim) return 0;
    const gqa = p.q_heads / p.kv_heads;
    for ([_]u32{ 4, 3, 2 }) |h| if (gqa % h == 0) return h;
    return 1;
}

pub fn splitDecodePlan(p: msl.Sdpa, c: caps.DeviceCaps) ?SplitDecode {
    if (!p.position_slot or !p.causal or p.runtime_visible or p.tokens < 2048 or p.q_heads > 65535 or
        p.valueWidth() != p.head_dim or !c.supports_subgroups.value) return null;
    const metal_f16_heads = metalF16Heads(p, c);
    const splits: u32 = switch (c.fingerprint.backend) {
        .metal => if (metal_f16_heads != 0) blk: {
            const keys = if (p.sliding_window != 0) @min(p.tokens, p.sliding_window) else p.tokens;
            const keys_per_split: u32 = if (p.q_heads / p.kv_heads > 4) 32 else 64;
            const partitions = std.math.clamp(std.math.divCeil(u32, keys, keys_per_split) catch unreachable, 16, 128);
            break :blk std.math.ceilPowerOfTwo(u32, partitions) catch unreachable;
        } else if (p.tokens >= 8192) 64 else 32,
        .vulkan => if (p.tokens >= 8192) 32 else 16,
        else => return null,
    };
    const merge: msl.CodegenSpec = .{
        .sdpa = .{
            .tokens = p.tokens,
            .head_dim = p.head_dim,
            .q_heads = p.q_heads,
            .kv_heads = p.kv_heads,
            .causal = false, // Visibility is already applied in the partial pass.
            .splits = splits,
            .pass = .combine,
        },
    };
    switch (c.fingerprint.backend) {
        .metal => {
            if (c.warp_size.value != 32 or c.max_workgroup_threads.value < 32 or p.head_dim == 0 or p.head_dim > 256 or p.head_dim % 32 != 0) return null;
            return .{ .merge = merge, .grid_y = splits, .metal_f16_heads = metal_f16_heads };
        },
        .vulkan => {
            var vk = vulkanSdpaPlan(.{ .sdpa_decode = p }, c) orelse return null;
            vk.threads = 128;
            return .{ .merge = merge, .grid_y = splits / vk.partitions(), .vk_plan = vk };
        },
        else => return null,
    }
}

pub const SplitCompiled = struct { partial: hal.KernelId, partial_launch: hal.LaunchConfig, combine: CodegenCompiled };

pub fn compileSplitDecode(a: Alloc, dev: hal.Device, c: caps.DeviceCaps, p: msl.Sdpa, plan: SplitDecode) !SplitCompiled {
    _ = try codegenBindingBytes(.{ .sdpa_decode = p });
    var launch: hal.LaunchConfig = .{ .grid = .{ p.q_heads, plan.grid_y, 1 }, .block = .{ 32, 1, 1 } };
    const partial = if (plan.vk_plan) |vk| blk: {
        const words = try vulkanSdpaWordsSplit(a, p, vk, plan.grid_y);
        defer a.free(words);
        launch.block = vk.dispatch(p).local;
        break :blk try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
    } else blk: {
        const source = if (plan.metal_f16_heads != 0) src: {
            launch.grid[0] /= plan.metal_f16_heads;
            break :src try msl.emitSplitDecodeF16(a, p, plan.grid_y, plan.metal_f16_heads);
        } else try emitMetalSdpa(a, p, 1, plan.grid_y);
        defer a.free(source);
        break :blk try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
    };
    errdefer dev.destroyKernel(partial);
    const combine = if (plan.vk_plan) |_| blk: {
        // Unlike the portable scalar combine, keep the metadata and the
        // accumulation on chip and distribute output lanes across the group.
        const local = plan.merge.sdpa.splits;
        const words = try vulkanAttentionCombineWords(a, plan.merge.sdpa, local);
        defer a.free(words);
        break :blk CodegenCompiled{
            .id = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } }),
            .launch = .{ .grid = .{ p.q_heads, 1, 1 }, .block = .{ local, 1, 1 } },
            .spec = plan.merge,
        };
    } else if (plan.metal_f16_heads != 0 and c.max_workgroup_threads.value >= 128 and
        c.shared_mem_bytes.value >= 4 * (p.head_dim + 2) * @sizeOf(f32))
    blk: {
        const groups: u32 = if (plan.grid_y >= 128 and c.max_workgroup_threads.value >= 256 and
            c.shared_mem_bytes.value >= 8 * (p.head_dim + 2) * @sizeOf(f32)) 8 else 4;
        const src = try msl.emitSplitDecodeCombine(a, plan.merge.sdpa, groups);
        defer a.free(src);
        break :blk CodegenCompiled{
            .id = try dev.compileKernel(.{ .msl_source = .{ .source = src, .entry = msl.entry_point } }),
            .launch = .{ .grid = .{ p.q_heads, 1, 1 }, .block = .{ groups * 32, 1, 1 } },
            .spec = plan.merge,
        };
    } else try compileCodegen(a, dev, c, plan.merge);
    return .{ .partial = partial, .partial_launch = launch, .combine = combine };
}

const metal_sdpa_min_keys = 128;
const metal_sdpa_lanes = 32;
const metal_sdpa_keys_per_group = 16;

fn metalSdpaGroups(spec: msl.KernelSpec, device_caps: caps.DeviceCaps) !?u32 {
    _ = try spec.outputLen();
    const p = spec.sdpa_decode;
    if (device_caps.warp_size.value != metal_sdpa_lanes or
        p.head_dim % metal_sdpa_lanes != 0 or p.head_dim > 256 or p.valueWidth() != p.head_dim or
        p.keyCount() < metal_sdpa_min_keys) return null;
    const preferred: u32 = if (p.keyCount() >= 2048) 16 else 8;
    for ([_]u32{ 16, 8, 4, 2 }) |groups| {
        if (groups > preferred) continue;
        const local = groups * metal_sdpa_lanes;
        const scratch = groups * (p.head_dim + 2) * @sizeOf(f32);
        if (local <= device_caps.max_workgroup_threads.value and
            scratch <= device_caps.shared_mem_bytes.value and
            p.q_heads <= std.math.maxInt(u32) / local) return groups;
    }
    return null;
}

fn compileMetalSdpa(a: Alloc, dev: hal.Device, spec: msl.KernelSpec, groups: u32) !Compiled {
    const p = spec.sdpa_decode;
    const source = try emitMetalSdpa(a, p, groups, 1);
    defer a.free(source);
    return .{
        .id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } }),
        .launch = .{ .grid = .{ p.q_heads, 1, 1 }, .block = .{ groups * metal_sdpa_lanes, 1, 1 } },
        .spec = spec,
    };
}

/// Independent prompt queries sharing already-published K/V slots. Strides
/// are in 32-bit elements, not the storage type of the key/value cache.
pub const PrefillQueries = struct { rows: u32, query: u32, out: u32, position: u32 };

pub fn compilePrefillQueries(a: Alloc, dev: hal.Device, c: caps.DeviceCaps, spec: msl.CodegenSpec, batch: PrefillQueries) !?CodegenCompiled {
    if (spec != .sdpa_decode) return null;
    const p = spec.sdpa_decode;
    const values = try spec.outputLen();
    const query_values = p.q_heads * p.head_dim;
    if (!p.position_slot or batch.rows < 2 or batch.rows > 65535 or batch.query < query_values or
        batch.out < values or batch.position == 0) return null;
    const tail: u64 = batch.rows - 1;
    if (tail * batch.query + query_values > std.math.maxInt(u32) or
        tail * batch.out + values > std.math.maxInt(u32) or tail * batch.position > std.math.maxInt(u32)) return null;
    const launch: hal.LaunchConfig, const id = switch (dev.kind()) {
        .metal => blk: {
            // Prompt queries also provide parallelism along grid Y. Use
            // fewer SIMDgroups per query than the one-token decode schedule.
            const groups: u32 = @min(4, (try metalSdpaGroups(.{ .sdpa_decode = p }, c)) orelse return null);
            const src = try emitMetalSdpaBatch(a, p, groups, 1, batch);
            defer a.free(src);
            const object = try dev.compileKernel(.{ .msl_source = .{ .source = src, .entry = msl.entry_point } });
            break :blk .{ .{ .grid = .{ p.q_heads, batch.rows, 1 }, .block = .{ groups * 32, 1, 1 } }, object };
        },
        .vulkan => blk: {
            var plan = vulkanSdpaPlan(.{ .sdpa_decode = p }, c) orelse return null;
            plan.threads = 128;
            const words = try vulkanSdpaWordsBatch(a, p, plan, 1, batch);
            defer a.free(words);
            const object = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
            break :blk .{ .{ .grid = .{ p.q_heads, batch.rows, 1 }, .block = plan.dispatch(p).local }, object };
        },
        else => return null,
    };
    return .{ .id = id, .spec = spec, .launch = launch };
}

fn emitMetalSdpa(a: Alloc, p: msl.Sdpa, groups: u32, splits: u32) ![]u8 {
    return emitMetalSdpaBatch(a, p, groups, splits, null);
}

fn emitMetalSdpaBatch(a: Alloc, p: msl.Sdpa, groups: u32, splits: u32, batch: ?PrefillQueries) ![]u8 {
    var s: std.ArrayList(u8) = .empty;
    defer s.deinit(a);
    try s.appendSlice(a,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\
    );
    try s.appendSlice(a, p.kv_dtype.mslRead());
    try s.appendSlice(a,
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* q [[buffer(1)]],
        \\    device const Kv* k [[buffer(2)]], device const Kv* v [[buffer(3)]],
        \\
    );
    if (p.position_slot) try s.appendSlice(a, "    device const uint* position [[buffer(4)]],\n");
    if (p.runtime_visible) try s.appendSlice(a, "    constant uint& runtime_keys [[buffer(4)]],\n");
    try s.appendSlice(a, if (splits > 1 or batch != null)
        \\    uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]]) {
        \\    const uint head = group.x;
        \\
    else
        \\    uint head [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]]) {
        \\
    );
    try s.print(a,
        \\    constexpr uint D = {d}u, KV = {d}u, GQA = {d}u, KEYS = {d}u;
        \\    constexpr uint GROUPS = {d}u, LANES = {d}u, MIN_SPAN = {d}u;
        \\    constexpr uint CHUNKS = D / LANES;
        \\    constexpr float SCALE = {e}f;
        \\
    , .{ p.head_dim, p.kv_heads, p.q_heads / p.kv_heads, p.keyCount(), groups, metal_sdpa_lanes, metal_sdpa_keys_per_group, p.factor() });
    if (batch) |batched| try s.print(a, "    q += group.y*{d}u; out += group.y*{d}u; position += group.y*{d}u;\n", .{ batched.query, batched.out, batched.position });
    try s.appendSlice(a, if (p.position_slot)
        "    const uint prefix = min(position[0], KEYS - 1u) + 1u;\n"
    else if (p.runtime_visible)
        "    const uint prefix = min(runtime_keys, KEYS);\n"
    else
        "    const uint prefix = KEYS;\n");
    if (p.sliding_window == 0) try s.appendSlice(a, "    const uint visible = prefix, first_key = 0u;\n") else try s.print(a, "    const uint visible = min(prefix, {d}u), first_key = prefix - visible;\n", .{p.sliding_window});
    if (splits > 1) {
        try s.print(a, "    constexpr uint SPLITS = {d}u;\n", .{splits});
        try s.appendSlice(a,
            \\    const uint span = max(32u, ((visible + SPLITS*4u - 1u)/(SPLITS*4u))*4u);
            \\    const uint slice_start = min(visible, group.y*span);
            \\    const uint keys = min(span, visible - slice_start);
            \\    const uint dst = (head*SPLITS + group.y)*(D+2u);
            \\    if (keys == 0u) {
            \\        if (lane == 0u) { out[dst + D] = -INFINITY; out[dst + D + 1u] = 0.0f; }
            \\        return;
            \\    }
            \\
        );
    } else try s.appendSlice(a,
        \\    const uint keys = visible, slice_start = 0u;
        \\    if (keys == 0u) {
        \\        if (sg == 0u) {
        \\            #pragma unroll
        \\            for (uint c = 0u; c < CHUNKS; ++c) out[head*D + lane + c*LANES] = 0.0f;
        \\        }
        \\        return;
        \\    }
        \\
    );
    try s.appendSlice(a,
        \\    const uint qb = head * D + lane;
        \\    const uint active = min(GROUPS, (keys - 1u) / MIN_SPAN + 1u);
        \\    float query[CHUNKS], acc[CHUNKS] = {};
        \\    float top = -INFINITY, den = 0.0f;
        \\    if (sg < active) {
        \\        const uint base = keys / active, extra = keys % active;
        \\        const uint first = first_key + slice_start + sg*base + min(sg, extra), end = first + base + uint(sg < extra);
        \\        const uint kb = (head / GQA) * D + lane;
        \\        #pragma unroll
        \\        for (uint c = 0u; c < CHUNKS; ++c) query[c] = q[qb + c * LANES];
        \\        uint t = first;
        \\        // Hoist four independent K/V streams at long context and decay the
        \\        // accumulated softmax only once per tile. The tail stays scalar.
        \\        constexpr uint STRIDE = KV * D;
        \\        if (KEYS >= 2048u) for (; end - t >= 4u; t += 4u) {
        \\            const uint i = t * STRIDE + kb;
        \\            float4 dots = 0.0f;
        \\            #pragma unroll
        \\            for (uint c = 0u; c < CHUNKS; ++c) {
        \\                const uint d = i + c * LANES;
        \\                dots = fma(float4(query[c]), float4(kv_read(k[d]), kv_read(k[d+STRIDE]), kv_read(k[d+2u*STRIDE]), kv_read(k[d+3u*STRIDE])), dots);
        \\            }
        \\            const float4 scores = float4(simd_sum(dots.x), simd_sum(dots.y), simd_sum(dots.z), simd_sum(dots.w)) * SCALE;
        \\            const float next = max(top, max(max(scores.x, scores.y), max(scores.z, scores.w)));
        \\            const float old = t == first ? 0.0f : exp(top - next);
        \\            const float4 weights = exp(scores - float4(next));
        \\            den = fma(den, old, dot(weights, float4(1.0f)));
        \\            #pragma unroll
        \\            for (uint c = 0u; c < CHUNKS; ++c) {
        \\                const uint d = i + c * LANES;
        \\                acc[c] = acc[c] * old + dot(weights, float4(kv_read(v[d]), kv_read(v[d+STRIDE]), kv_read(v[d+2u*STRIDE]), kv_read(v[d+3u*STRIDE])));
        \\            }
        \\            top = next;
        \\        }
        \\        for (; t < end; ++t) {
        \\            const uint i = t * STRIDE + kb;
        \\            float dot = 0.0f;
        \\            #pragma unroll
        \\            for (uint c = 0u; c < CHUNKS; ++c) dot = fma(query[c], kv_read(k[i + c * LANES]), dot);
        \\            const float score = simd_sum(dot) * SCALE, next = max(top, score);
        \\            const float old = t == first ? 0.0f : exp(top - next), weight = exp(score - next);
        \\            den = fma(den, old, weight);
        \\            #pragma unroll
        \\            for (uint c = 0u; c < CHUNKS; ++c) acc[c] = fma(weight, kv_read(v[i + c * LANES]), acc[c] * old);
        \\            top = next;
        \\        }
        \\    }
        \\
    );
    if (splits > 1) {
        try s.appendSlice(a,
            \\    #pragma unroll
            \\    for (uint c = 0u; c < CHUNKS; ++c) out[dst + lane + c*LANES] = acc[c];
            \\    if (lane == 0u) { out[dst + D] = top; out[dst + D + 1u] = den; }
            \\}
            \\
        );
        return s.toOwnedSlice(a);
    }
    try s.appendSlice(a,
        \\    if (active == 1u) {
        \\        if (sg == 0u) {
        \\            #pragma unroll
        \\            for (uint c = 0u; c < CHUNKS; ++c) out[qb + c * LANES] = acc[c] / den;
        \\        }
        \\        return;
        \\    }
        \\    threadgroup float tops[GROUPS], dens[GROUPS], partial[GROUPS][D];
        \\    if (sg < active) {
        \\        if (lane == 0u) { tops[sg] = top; dens[sg] = den; }
        \\        #pragma unroll
        \\        for (uint c = 0u; c < CHUNKS; ++c) partial[sg][lane + c * LANES] = acc[c];
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (sg != 0u) return;
        \\    // Rescale each local softmax state to the largest score in the entire head.
        \\    const float local_top = lane < active ? tops[lane] : -INFINITY;
        \\    const float global_top = simd_max(local_top);
        \\    const float scale = lane < active ? exp(local_top - global_top) : 0.0f;
        \\    const float total = simd_sum(lane < active ? scale * dens[lane] : 0.0f);
        \\    float merged[CHUNKS] = {};
        \\    #pragma unroll
        \\    for (uint g = 0u; g < GROUPS; ++g) if (g < active) {
        \\        const float weight = simd_shuffle(scale, ushort(g));
        \\        #pragma unroll
        \\        for (uint c = 0u; c < CHUNKS; ++c) merged[c] = fma(weight, partial[g][lane + c * LANES], merged[c]);
        \\    }
        \\    #pragma unroll
        \\    for (uint c = 0u; c < CHUNKS; ++c) out[qb + c * LANES] = merged[c] / total;
        \\}
        \\
    );
    return s.toOwnedSlice(a);
}

const slot_count = 4 + ir.max_epilogue_ops;
const codegen_slot_count = 8;
const Slot = struct {
    kind: enum { f32, u32, packed_bytes } = .f32,
    count: usize = 0,

    fn bytes(self: Slot) usize {
        return self.count * (if (self.kind == .packed_bytes) @as(usize, 1) else 4);
    }

    fn words(count: usize) Slot {
        return .{ .kind = .u32, .count = count };
    }

    fn floats(count: usize) Slot {
        return .{ .count = count };
    }

    fn packedBytes(codec: msl.CodecId, rows: u32, width: u32) !Slot {
        return .{ .kind = .packed_bytes, .count = try msl.matrixBytes(codec, width, rows) };
    }
};

const Layout = struct {
    slots: [slot_count]Slot = @splat(.{}),

    fn bindingLen(self: Layout) usize {
        var len = self.slots.len;
        while (len > 0 and self.slots[len - 1].count == 0) len -= 1;
        return len;
    }
};

/// Minimum accessible CPU bytes at each binding, after its byte offset. Zero
/// means unused; preserve interior slot numbers with a valid dummy binding.
/// Nonpacked bindings with nonzero size are naturally aligned (4 bytes). No
/// input aliases the output. CPU never requires the SPIR-V packed tail pad.
/// CPU SDPA takes a u32 in slot 4 for either dynamic mode: a key count for
/// runtime_visible, or a zero-based token position for position_slot.
pub fn cpuBindingBytes(spec: msl.KernelSpec) ![slot_count]usize {
    const layout = try cpuLayout(spec);
    var result: [slot_count]usize = undefined;
    for (layout.slots, &result) |slot, *bytes| bytes.* = slot.bytes();
    return result;
}

/// Logical minimum bytes per slot, excluding Vulkan's required trailing word
/// pad on each packed binding. Keep zero-size interior slots as dummy bindings;
/// respect the backend's buffer-offset alignment and do not alias the output.
pub fn codegenBindingBytes(spec: msl.CodegenSpec) ![8]usize {
    const layout = try codegenBindingLayout(spec);
    var result: [codegen_slot_count]usize = undefined;
    for (layout.slots[0..codegen_slot_count], &result) |slot, *bytes| bytes.* = slot.bytes();
    return result;
}

fn codegenBindingLayout(spec: msl.CodegenSpec) !Layout {
    const layout = try codegenLayout(spec);
    if (layout.bindingLen() > codegen_slot_count) return error.TooManyBindings;
    return layout;
}

fn cpuLayout(spec: msl.KernelSpec) !Layout {
    return codegenLayout(spec.codegen());
}

fn codegenLayout(spec: msl.CodegenSpec) !Layout {
    const n = try spec.outputLen();
    var result: Layout = .{};
    const s = &result.slots;
    s[0] = Slot.floats(n);
    const channels: usize = switch (spec) {
        .matvec_quant => |p| blk: {
            s[1] = Slot.floats(p.k);
            s[2] = .{ .kind = .packed_bytes, .count = try msl.matrixAllocationBound(p.codec_id, p.k, p.n) };
            break :blk p.n;
        },
        .matmul_tiled => |p| blk: {
            s[1] = Slot.floats(@as(usize, p.m) * p.k);
            s[2] = .{ .kind = .packed_bytes, .count = try msl.matrixAllocationBound(p.codec_id, p.k, p.n) };
            break :blk p.n;
        },
        .conv2d_direct => |p| blk: {
            s[1] = Slot.floats(@as(usize, p.batch) * p.in_c * p.in_h * p.in_w);
            s[2] = Slot.floats(@as(usize, p.out_c) * (p.in_c / p.groups) * p.kh * p.kw);
            break :blk p.out_c;
        },
        .elementwise => |p| blk: {
            s[1] = Slot.floats(p.lhsBroadcast().inputLen(p.count));
            s[2] = Slot.floats(switch (p.op) {
                .unary => 0,
                .swiglu => p.count,
                .rope => |width| width,
                .binary => p.rhsBroadcast().inputLen(p.count),
            });
            break :blk if (p.channels == 0) n else p.channels;
        },
        .reduce_norm => |p| blk: {
            if (p.kind == .argmax) s[0] = Slot.words(n);
            s[1] = Slot.floats(@as(usize, p.rows) * p.width);
            break :blk 0;
        },
        .sdpa_decode => |p| blk: {
            const keys = p.keyCount();
            s[1] = Slot.floats(@as(usize, p.q_heads) * p.head_dim);
            const rows = @as(usize, keys) * p.kv_heads;
            s[2] = if (p.kv_dtype == .f32) Slot.floats(rows * p.head_dim) else .{ .kind = .packed_bytes, .count = rows * p.head_dim * 2 };
            s[3] = if (p.kv_dtype == .f32) Slot.floats(rows * p.valueWidth()) else .{ .kind = .packed_bytes, .count = rows * p.valueWidth() * 2 };
            if (p.position_slot or p.runtime_visible) s[4] = Slot.words(1);
            break :blk 0;
        },
        .grouped_matmul => |p| blk: {
            const routes = @as(usize, p.tokens) * p.top_k;
            s[1] = Slot.floats(@as(usize, p.tokens) * p.k);
            s[2] = try Slot.packedBytes(p.codec_id, p.n, p.k);
            s[2].count *= p.experts; // Concatenate whole matrices, including EXL3 tiles.
            s[3] = Slot.words(routes);
            if (p.weighted_reduce) s[4] = Slot.floats(routes);
            break :blk 0;
        },
        .scan_linear => |p| blk: {
            if (p.delta_rule) {
                s[1] = Slot.floats(@as(usize, p.steps) * p.state_width);
                s[2] = Slot.floats(n);
                s[3] = Slot.floats(p.steps);
            } else {
                s[1] = Slot.floats(n);
                s[2] = Slot.floats(n * p.state_width * 3);
                s[3] = Slot.floats(p.channels);
            }
            break :blk 0;
        },
        .orth_transform => |p| blk: {
            s[1] = Slot.floats(n);
            var slot: usize = 2;
            for (p.gains) |maybe| if (maybe) |g| {
                s[slot] = if (g.dtype == .f32) Slot.floats(g.period) else try Slot.packedBytes(if (g.dtype == .f16) .f16 else .bf16, 1, g.period);
                slot += 1;
            };
            break :blk 0;
        },
        .sdpa => |p| blk: {
            const heads = @as(usize, p.queries) * p.q_heads;
            if (p.pass == .combine) {
                s[1] = Slot.floats(heads * p.splits * (p.head_dim + 2));
            } else {
                s[1] = Slot.floats(heads * p.head_dim);
                s[2] = try Slot.packedBytes(p.kv_codec, p.tokens * p.kv_heads, p.head_dim);
                s[3] = s[2];
            }
            break :blk 0;
        },
        .conv_nd => |p| blk: {
            const layout = try p.layout();
            s[1] = Slot.floats(layout.input_len);
            s[2] = Slot.floats(layout.weight_len);
            break :blk p.out_c;
        },
        .fft => |p| blk: {
            const layout = try p.layout();
            s[1] = Slot.floats(layout.input_len);
            break :blk 0;
        },
        .scatter_add => |p| blk: {
            const lens = try p.inputLengths();
            s[1] = Slot.floats(lens[0]);
            s[2] = Slot.floats(lens[1]);
            s[3] = Slot.words(lens[2]);
            break :blk 0;
        },
        .loop_region => |p| blk: {
            s[1] = Slot.floats(p.width);
            const inv = p.invariantCount();
            if (inv != 0) s[2] = Slot.floats(@as(usize, p.width) * inv);
            break :blk 0;
        },
        .upsample_nd => |p| blk: {
            const layout = try p.layout();
            s[1] = Slot.floats(layout.input_len);
            break :blk 0;
        },
        .gather => |p| blk: {
            s[1] = Slot.floats(@as(usize, p.rows) * p.width);
            s[3] = Slot.words(p.count);
            break :blk 0;
        },
        .tensor => |tensor| blk: {
            try tensorLayout(tensor, n, s);
            break :blk 0;
        },
        .probe_bandwidth, .probe_fma => blk: {
            s[1] = Slot.floats(n);
            break :blk 0;
        },
    };
    const ep = spec.epilogue();
    const bindings = try msl.epilogueBindings(ep);
    for (ep.slice()) |op| {
        const id = msl.bindingValue(op) orelse continue;
        const i = 4 + bindings.index(id).?;
        const count = if (op == .add_residual) n else channels;
        s[i] = Slot.floats(@max(s[i].count, count));
    }
    for (s) |slot| {
        if (slot.kind != .packed_bytes and slot.count > std.math.maxInt(usize) / 4) return error.InvalidBufferSize;
    }
    return result;
}

fn tensorLayout(tensor: msl.Tensor, n: usize, s: *[slot_count]Slot) !void {
    switch (tensor) {
        .copy => {
            s[0] = Slot.words(n);
            s[1] = Slot.words(n);
        },
        .u32_to_f32 => s[1] = Slot.words(n),
        .decode => |p| s[1] = try Slot.packedBytes(p.codec_id, p.rows, p.width),
        .gather_rows => |p| {
            s[1] = if (p.codec_id == .f32) Slot.floats(@as(usize, p.rows) * p.width) else try Slot.packedBytes(p.codec_id, p.rows, p.width);
            s[3] = Slot.words(p.count);
        },
        .gather_last => |p| {
            s[1] = Slot.floats(@as(usize, p.rows) * p.width * p.inner);
            s[3] = Slot.words(p.count);
        },
        .concat_last => |p| {
            s[1] = Slot.floats(@as(usize, p.rows) * p.left);
            s[2] = Slot.floats(@as(usize, p.rows) * p.right);
        },
        .reduce_sum, .reduce_max => |p| s[1] = Slot.floats(@as(usize, p.outer) * p.width * p.inner),
        .cache_append => |p| {
            if (p.dtype != .f32) s[0] = .{ .kind = .packed_bytes, .count = n * 2 };
            s[1] = Slot.floats(try p.inputLen());
            s[3] = Slot.words(1);
        },
    }
}

fn typed(comptime T: type, ptr: [*]u8, count: usize) []T {
    return @as([*]T, @ptrCast(@alignCast(ptr)))[0..count];
}

fn runCpu(spec: msl.KernelSpec, layout: Layout, ptrs: []const [*]u8) !void {
    return runCodegenCpu(spec.codegen(), layout, ptrs);
}

fn runCodegenCpu(spec: msl.CodegenSpec, layout: Layout, ptrs: []const [*]u8) !void {
    const len = layout.bindingLen();
    if (ptrs.len < len) return error.InvalidBufferSize;
    var f: [slot_count][]f32 = @splat(&.{});
    var u: [slot_count][]u32 = @splat(&.{});
    var b: [slot_count][]u8 = @splat(&.{});
    for (layout.slots[0..len], 0..) |slot, i| {
        if (slot.count == 0) continue;
        if (slot.kind != .packed_bytes and @intFromPtr(ptrs[i]) % @alignOf(u32) != 0) return error.InvalidBufferAlignment;
        switch (slot.kind) {
            .f32 => f[i] = typed(f32, ptrs[i], slot.count),
            .u32 => u[i] = typed(u32, ptrs[i], slot.count),
            .packed_bytes => b[i] = ptrs[i][0..slot.count],
        }
    }
    if (portableRsqrt(spec)) {
        for (f[0], f[1]) |*out, x| out.* = stableRsqrt(x);
        return;
    }
    if (spec == .tensor and spec.tensor == .reduce_sum and spec.tensor.reduce_sum.inner == 1) {
        // Match the GPU's left-to-right f32 reduction. Reassociating even
        // RMS sums can shift a downstream ternary activation across a 0.5 tie.
        const p = spec.tensor.reduce_sum;
        for (f[0], 0..) |*out, row| {
            var sum: f32 = 0;
            for (f[1][row * p.width ..][0..p.width]) |value| sum += value;
            out.* = sum;
        }
        return;
    }
    var args: cpu.Buffers = .{ .out = f[0], .out_indices = u[0], .input = f[1], .rhs = f[2], .values = f[3], .weights = b[2], .indices = u[3] };
    if (spec == .sdpa_decode and spec.sdpa_decode.runtime_visible) args.visible = u[4][0];
    if (spec == .tensor) {
        args.input_u32 = u[1];
        args.weights = b[1];
        args.packed_out = b[0];
    }
    if (spec == .sdpa_decode and spec.sdpa_decode.position_slot) args.indices = u[4];
    if (spec == .sdpa or spec == .sdpa_decode) {
        args.packed_k = b[2];
        args.packed_v = b[3];
    }
    const bindings = try msl.epilogueBindings(spec.epilogue());
    var ep: [ir.max_epilogue_ops][]const f32 = undefined;
    for (ep[0..bindings.len], f[4 .. 4 + bindings.len]) |*dst, src| dst.* = src;
    if (spec == .grouped_matmul and spec.grouped_matmul.weighted_reduce) args.rhs = f[4];
    args.epilogue = ep[0..bindings.len];
    try cpu.runCodegen(spec, args);
}

fn cpuAdapter(ptrs: []const [*]u8, push: []const u8, _: [3]u32) void {
    if (push.len != @sizeOf(msl.KernelSpec)) return;
    var spec: msl.KernelSpec = undefined;
    @memcpy(std.mem.asBytes(&spec), push);
    // HAL passes trusted native pointers, not lengths. The caller must meet
    // cpuBindingBytes; missing pointers/alignment can be caught, short slices
    // cannot. The CPU callback is void so bad ABI input has no status channel.
    const layout = cpuLayout(spec) catch return;
    runCpu(spec, layout, ptrs) catch return;
}

fn codegenCpuAdapter(ptrs: []const [*]u8, push: []const u8, _: [3]u32) void {
    if (push.len != @sizeOf(msl.CodegenSpec)) return;
    var spec: msl.CodegenSpec = undefined;
    @memcpy(std.mem.asBytes(&spec), push);
    // The native spec and accessible binding lengths are trusted, as above.
    const layout = codegenBindingLayout(spec) catch return;
    runCodegenCpu(spec, layout, ptrs) catch return;
}

pub const Tuner = struct {
    /// Keep the vectorized K-quant implementations and measured schedules
    /// for the matvec family; the resulting ABI is still a CodegenSpec.
    pub fn compileWave(self: *Tuner, spec: msl.CodegenSpec, key: schedule.ShapeKey) !CodegenCompiled {
        if (self.dev.kind() != .cpu and spec == .matvec_quant and (spec.matvec_quant.codec_id == .gguf_q4_k or spec.matvec_quant.codec_id == .gguf_q6_k)) {
            const tuned = try self.compile(.{ .matvec_quant = spec.matvec_quant }, key);
            return .{ .id = tuned.id, .launch = tuned.launch, .spec = tuned.spec.codegen() };
        }
        return compileCodegen(self.a, self.dev, self.device_caps, spec);
    }

    a: Alloc,
    dev: hal.Device,
    device_caps: caps.DeviceCaps,
    cache: ?*verdict_cache.VerdictCache,
    deadline_ns: u64,
    clock: @TypeOf(host.clock) = host.clock,
    stats: Stats = .{},

    pub fn init(a: Alloc, dev: hal.Device, device_caps: caps.DeviceCaps, cache: ?*verdict_cache.VerdictCache, budget_s: u32) Tuner {
        const budget_ns = @min(@as(u64, budget_s) * std.time.ns_per_s, verdict_cache.TuningBudget.max_ms * std.time.ns_per_ms);
        return .{ .a = a, .dev = dev, .device_caps = device_caps, .cache = cache, .deadline_ns = host.clock.nowNs() +| budget_ns };
    }

    fn remaining(self: *const Tuner) u64 {
        return self.deadline_ns -| self.clock.nowNs();
    }

    /// A cache hit does not require a cold budget. The caller deduplicates by
    /// full ShapeKey. If time runs out, an unmeasured baseline is not cached.
    pub fn compile(self: *Tuner, baseline: msl.KernelSpec, key: schedule.ShapeKey) !Compiled {
        // Synthetic fixed-size trial buffers are not encoded streams.
        if (usesVariableWeights(baseline.codegen())) {
            self.stats.skipped += 1;
            return compileKernel(self.a, self.dev, self.device_caps, baseline);
        }
        var fingerprint = self.device_caps.fingerprint;
        if (self.dev.kind() == .metal and self.device_caps.warp_size.value == 32 and baseline == .matvec_quant) {
            // Salt the entire candidate family: even a split-K baseline can
            // produce non-split candidates. A scalar verdict or a different
            // ROWS override cannot certify them. The ShapeKey is unchanged.
            const rows = metalKGemvFamilyRows(baseline.matvec_quant);
            if (rows != 0) fingerprint.compiler_hash = std.hash.Wyhash.hash(fingerprint.compiler_hash, &.{ 'K', 2, @intCast(rows) });
            if (@import("core/quant_codec.zig").exl3Rate(baseline.matvec_quant.codec_id) != null)
                fingerprint.compiler_hash = std.hash.Wyhash.hash(fingerprint.compiler_hash, "metal-trellis-gemv-v2");
        } else if (self.dev.kind() == .metal and (try metalKGemmDispatch(baseline, self.device_caps)) != null) {
            // Old scalar baseline verdicts do not certify the matrix path.
            fingerprint.compiler_hash = std.hash.Wyhash.hash(fingerprint.compiler_hash, "metal-k-gemm-v1");
        }
        const fixed = baselineCandidate(key);
        if (self.cache) |cache| {
            if (cache.get(key, fingerprint)) |v| hit: {
                const spec = if (std.meta.eql(v.candidate, fixed)) baseline else blk: {
                    _ = schedule.estimate(&self.device_caps, key, v.candidate) catch break :hit;
                    break :blk candidateSpec(baseline, v.candidate, self.device_caps) orelse break :hit;
                };
                const compiled = compileKernel(self.a, self.dev, self.device_caps, spec) catch break :hit;
                self.stats.hits += 1;
                return compiled;
            }
        }
        const fallback = try compileKernel(self.a, self.dev, self.device_caps, baseline);
        errdefer self.dev.destroyKernel(fallback.id);
        if (self.remaining() >= min_trial_ns and affordable(baseline, key, fallback.launch)) {
            const start = self.clock.nowNs();
            defer self.stats.elapsed_ns +|= self.clock.nowNs() -| start;
            const measured = self.measure(fallback, key) catch |err| switch (err) {
                error.NumericalMismatch, error.InvalidReference => return err,
                else => null,
            };
            if (measured) |winner| {
                errdefer if (winner.plan != null) self.dev.destroyKernel(winner.compiled.id);
                self.stats.measured += 1;
                if (self.cache) |cache| try cache.put(key, fingerprint, .{
                    .candidate = winner.plan orelse fixed,
                    .median_us = @as(f64, @floatFromInt(winner.ns)) / std.time.ns_per_us,
                });
                if (winner.plan != null) self.dev.destroyKernel(fallback.id);
                return winner.compiled;
            }
        }
        self.stats.skipped += 1;
        return fallback;
    }

    const Winner = struct { compiled: Compiled, ns: u64, plan: ?schedule.ScheduleCandidate = null };

    fn measure(self: *Tuner, baseline: Compiled, key: schedule.ShapeKey) !?Winner {
        const search = matchesShape(baseline.spec, key) and (self.dev.kind() == .metal or self.dev.kind() == .vulkan);
        const finalists = if (search) try schedule.generate(self.a, &self.device_caps, key, shortlist_len) else &.{};
        defer if (search) self.a.free(finalists);
        const packed_search = search and metalQ4KSearch(baseline.spec, self.device_caps);
        var options: [16]struct { spec: msl.KernelSpec, plan: schedule.ScheduleCandidate } = undefined;
        const baseline_is_generic_vk = self.dev.kind() == .vulkan and (try VkKGemv.select(baseline.spec, self.device_caps)) == null;
        var count: usize = 0;
        if (packed_search) {
            // Subgroup tile choices are not a scalar split-K schedule. Put the
            // measured packed family ahead of the generic roofline shortlist.
            for ([_]u32{ 2, 1, 4, 8 }) |rows| for ([_]u32{ 1, 4 }) |blocks| for ([_]u32{ 1, 2 }) |groups| {
                const candidate: schedule.ScheduleCandidate = .{
                    .template = .matvec_quant,
                    .tile_n = rows * groups,
                    .tile_k = blocks * 256,
                    .warps_per_workgroup = groups,
                    .lanes_per_warp = 32,
                };
                if (!candidate.fitsShape(key)) continue;
                const spec = candidateSpec(baseline.spec, candidate, self.device_caps) orelse continue;
                options[count] = .{ .spec = spec, .plan = candidate };
                count += 1;
            };
        }
        if (!packed_search) for (finalists) |f| {
            if (count == max_alternatives) break;
            if (std.meta.eql(f.candidate, baselineCandidate(key))) continue;
            const spec = candidateSpec(baseline.spec, f.candidate, self.device_caps) orelse continue;
            const d = (if (self.dev.kind() == .metal) metalDispatch(spec, self.device_caps) else spirv.dispatch(spec)) catch continue;
            if (!affordable(spec, key, .{ .grid = d.groups, .block = d.local })) continue;
            if (baseline_is_generic_vk and std.meta.eql(d.groups, baseline.launch.grid) and std.meta.eql(d.local, baseline.launch.block)) continue;
            for (options[0..count]) |prior| {
                if (sameSchedule(spec, prior.spec)) break;
                if (self.dev.kind() == .vulkan) {
                    const prev = spirv.dispatch(prior.spec) catch continue;
                    if (std.meta.eql(d, prev)) break;
                }
            } else {
                options[count] = .{ .spec = spec, .plan = f.candidate };
                count += 1;
            }
        };
        if (self.remaining() < min_trial_ns) return null;
        var fixture = try Fixture.init(self, baseline.spec, key);
        defer fixture.deinit();
        const baseline_ns = fixture.bench(self, baseline) catch |err| switch (err) {
            error.NumericalMismatch => null,
            else => return err,
        };
        var best: Winner = .{ .compiled = baseline, .ns = baseline_ns orelse std.math.maxInt(u64) };
        var keep_best = false;
        defer if (!keep_best and best.plan != null) self.dev.destroyKernel(best.compiled.id);
        var lead_ns = @max(min_trial_ns, (baseline_ns orelse 0) *| 6);
        for (options[0..count]) |option| {
            if (self.remaining() < lead_ns) break;
            const start = self.clock.nowNs();
            defer lead_ns = @max(lead_ns, (self.clock.nowNs() -| start) *| 2);
            const compiled = compileKernel(self.a, self.dev, self.device_caps, option.spec) catch continue;
            var keep = false;
            defer if (!keep) self.dev.destroyKernel(compiled.id);
            const ns = fixture.bench(self, compiled) catch continue;
            if (ns < best.ns) {
                if (best.plan != null) self.dev.destroyKernel(best.compiled.id);
                best = .{ .compiled = compiled, .ns = ns, .plan = option.plan };
                keep = true;
            }
        }
        if (self.remaining() == 0 or best.ns == std.math.maxInt(u64)) {
            if (baseline_ns == null) return error.NumericalMismatch;
            return null;
        }
        keep_best = true;
        return best;
    }
};

const shortlist_len = 96;
const max_alternatives = 4;
// Native compile/submit are synchronous and not interruptible. Bound work,
// reserve lead time for a trial and refuse to publish any result after expiry.
const min_trial_ns: u64 = 50 * std.time.ns_per_ms;
const max_trial_bytes = 352 * 1024 * 1024;
const max_trial_macs = 400 * 1024 * 1024;
const max_trial_groups = 1 << 20;

// The compact snapshot already has a candidate field. Reserve the canonical
// unit-tile, one-lane direct entry for the backend's untiled/default emission.
fn baselineCandidate(key: schedule.ShapeKey) schedule.ScheduleCandidate {
    return .{ .template = key.template, .tile_k = @max(1, key.rhs_block_elems) };
}

fn matchesShape(baseline: msl.KernelSpec, key: schedule.ShapeKey) bool {
    if (!key.isValid() or key.batch != 1 or key.dtype != .f32) return false;
    const k, const n, const id = switch (baseline) {
        .matvec_quant => |p| if (key.template == .matvec_quant and key.m == 1) .{ p.k, p.n, p.codec_id } else return false,
        .matmul_tiled => |p| if (key.template == .matmul_tiled and key.m == p.m) .{ p.k, p.n, p.codec_id } else return false,
        else => return false,
    };
    if (key.k != k or key.n != n) return false;
    // A dense f32 RHS may omit the registry ID and block geometry.
    if (id == .f32 and key.rhs_codec_id == 0) return true;
    const geom = msl.geometry(id) catch return false;
    return key.rhs_codec_id == @backingInt(id) and key.rhs_block_elems == geom.block_elems and key.rhs_block_bytes == geom.block_bytes;
}

fn affordable(spec: msl.KernelSpec, key: schedule.ShapeKey, launch: hal.LaunchConfig) bool {
    const layout = cpuLayout(spec) catch return false;
    var bytes: usize = 0;
    for (layout.slots) |slot| bytes +|= slot.bytes();
    return bytes <= max_trial_bytes and key.m *| key.n *| key.k *| key.batch <= max_trial_macs and
        @as(u64, launch.grid[0]) *| launch.grid[1] *| launch.grid[2] <= max_trial_groups;
}

fn sameSchedule(a: msl.KernelSpec, b: msl.KernelSpec) bool {
    return switch (a) {
        .matvec_quant => |p| b == .matvec_quant and p.rows_per_wg == b.matvec_quant.rows_per_wg and p.split_k == b.matvec_quant.split_k and
            p.q4k_rows_per_simdgroup == b.matvec_quant.q4k_rows_per_simdgroup and p.q4k_lanes == b.matvec_quant.q4k_lanes,
        .matmul_tiled => |p| b == .matmul_tiled and p.tile_m == b.matmul_tiled.tile_m and p.tile_n == b.matmul_tiled.tile_n and p.tile_k == b.matmul_tiled.tile_k,
        else => false,
    };
}

fn metalQ4KSearch(spec: msl.KernelSpec, c: caps.DeviceCaps) bool {
    return spec == .matvec_quant and c.fingerprint.backend == .metal and c.warp_size.value == 32 and
        spec.matvec_quant.codec_id == .gguf_q4_k and spec.matvec_quant.split_k == 1 and metalKGemvOverride(spec.matvec_quant) == null;
}

fn candidateSpec(baseline: msl.KernelSpec, c: schedule.ScheduleCandidate, device_caps: caps.DeviceCaps) ?msl.KernelSpec {
    if (device_caps.fingerprint.backend == .vulkan) {
        if (baseline != .matvec_quant) return null;
        var spec = baseline;
        spec.matvec_quant.rows_per_wg = @min(16, c.tile_n, spec.matvec_quant.n);
        spec.matvec_quant.split_k = @min(8, c.split_k, spec.matvec_quant.k);
        if (sameSchedule(baseline, spec)) return null;
        const d = spirv.dispatch(spec) catch return null;
        if (d.local[0] > device_caps.max_workgroup_threads.value) return null;
        return spec;
    }
    if (device_caps.fingerprint.backend != .metal) return null;
    var spec = baseline;
    switch (spec) {
        .matvec_quant => |*p| {
            const lanes = device_caps.warp_size.value;
            if (lanes == 0 or c.split_k == 0) return null;
            const groups = @min(1024, device_caps.max_workgroup_threads.value) / lanes;
            if (groups == 0) return null;
            if (metalQ4KSearch(baseline, device_caps)) {
                if (c.template != .matvec_quant or c.lanes_per_warp != 32 or c.split_k != 1 or c.staging != .direct or c.tile_m != 1 or
                    (c.tile_k != 256 and c.tile_k != 1024) or c.warps_per_workgroup == 0 or c.warps_per_workgroup > @min(2, groups) or
                    c.tile_n % c.warps_per_workgroup != 0) return null;
                const rows = c.tile_n / c.warps_per_workgroup;
                if (rows == 0 or rows > 8 or !std.math.isPowerOfTwo(rows)) return null;
                p.rows_per_wg = c.warps_per_workgroup;
                p.q4k_rows_per_simdgroup = @intCast(rows);
                p.q4k_lanes = if (c.tile_k == 256) .block else .strips;
            } else {
                p.split_k = @min(c.split_k, p.k, groups, 8);
                p.rows_per_wg = @min(c.tile_n, c.warps_per_workgroup, p.n, 16, groups / p.split_k);
            }
        },
        .matmul_tiled => |*p| {
            p.tile_m = c.tile_m;
            p.tile_n = c.tile_n;
            p.tile_k = c.tile_k;
        },
        else => return null,
    }
    if (sameSchedule(baseline, spec)) return null;
    _ = metalDispatch(spec, device_caps) catch return null;
    return spec;
}

const Fixture = struct {
    a: Alloc,
    dev: hal.Device,
    ids: [slot_count]hal.BufferId = undefined,
    len: usize = 0,
    reference: []align(4) u8,
    readback: []align(4) u8,
    output_words: bool,
    preserves_output: bool,
    fn init(tuner: *const Tuner, spec: msl.KernelSpec, key: schedule.ShapeKey) !Fixture {
        const a = tuner.a;
        const dev = tuner.dev;
        const layout = try cpuLayout(spec);
        const packed_layout: ?struct { msl.CodecId, u32 } = switch (spec) {
            .matvec_quant => |p| .{ p.codec_id, p.k },
            .matmul_tiled => |p| .{ p.codec_id, p.k },
            .tensor => |t| switch (t) {
                .decode => |p| .{ p.codec_id, p.width },
                .gather_rows => |p| if (p.codec_id != .f32) .{ p.codec_id, p.width } else null,
                else => null,
            },
            else => null,
        };
        const output_bytes = layout.slots[0].bytes();
        const reference = try a.alignedAlloc(u8, .@"4", output_bytes);
        errdefer a.free(reference);
        const readback = try a.alignedAlloc(u8, .@"4", output_bytes);
        errdefer a.free(readback);
        var fixture: Fixture = .{
            .a = a,
            .dev = dev,
            .reference = reference,
            .readback = readback,
            .output_words = layout.slots[0].kind == .u32,
            .preserves_output = spec == .tensor and spec.tensor == .cache_append,
        };
        errdefer fixture.freeBuffers();
        const len = layout.bindingLen();
        var arrays: [slot_count][]align(4) u8 = undefined;
        var ptrs: [slot_count][*]u8 = undefined;
        var allocated: usize = 0;
        defer for (arrays[1 .. 1 + allocated]) |bytes| a.free(bytes);
        arrays[0] = reference;
        for (layout.slots[1..len], 1..) |slot, i| {
            arrays[i] = try a.alignedAlloc(u8, .@"4", @max(4, std.mem.alignForward(usize, slot.bytes(), 4)));
            allocated += 1;
        }
        var prng = std.Random.DefaultPrng.init(0x20_02_0a_7e_5eed);
        const rng = prng.random();
        for (arrays[0..len], layout.slots[0..len], 0..) |bytes, slot, i| {
            if (tuner.remaining() < min_trial_ns) return error.TuningDeadline;
            ptrs[i] = bytes.ptr;
            fixture.ids[i] = try dev.allocBuffer(bytes.len, .host_shared);
            fixture.len += 1;
            if (i == 0) continue;
            @memset(bytes, 0); // also initialize dummy bindings and packed tail padding
            switch (slot.kind) {
                .packed_bytes => {
                    const codec_id, const width = packed_layout orelse return error.UnsupportedKernel;
                    try fillWeights(bytes[0..slot.bytes()], codec_id, width, rng);
                },
                .f32 => for (std.mem.bytesAsSlice(f32, bytes)[0..slot.count]) |*x| {
                    x.* = switch (spec) {
                        .elementwise => 0.25 + 0.125 * signedSample(rng),
                        else => 0.25 * signedSample(rng),
                    };
                },
                .u32 => for (std.mem.bytesAsSlice(u32, bytes)[0..slot.count], 0..) |*x, index| {
                    x.* = fixtureIndex(spec, index, rng);
                },
            }
            try dev.upload(fixture.ids[i], 0, bytes);
        }
        // Leave lead time for the host reference, especially packed decode in
        // Debug builds. This is advisory; the MAC cap is the hard work bound.
        const reference_lead = min_trial_ns +| (32 *| key.m *| key.n *| key.k *| key.batch);
        if (tuner.remaining() < reference_lead) return error.TuningDeadline;
        fixture.resetOutput(reference);
        try runCpu(spec, layout, ptrs[0..len]);
        if (!fixture.output_words) for (std.mem.bytesAsSlice(f32, reference)) |f| {
            if (!std.math.isFinite(f)) return error.InvalidReference;
        };
        return fixture;
    }

    fn freeBuffers(self: *Fixture) void {
        for (self.ids[0..self.len]) |id| self.dev.freeBuffer(id);
    }

    fn deinit(self: *Fixture) void {
        self.freeBuffers();
        self.a.free(self.reference);
        self.a.free(self.readback);
    }

    fn resetOutput(self: *const Fixture, bytes: []align(4) u8) void {
        if (self.output_words) {
            @memset(bytes, 0x7f);
        } else @memset(std.mem.bytesAsSlice(f32, bytes), if (self.preserves_output) -1.75 else std.math.nan(f32));
    }

    fn bench(self: *Fixture, tuner: *const Tuner, compiled: Compiled) !u64 {
        const dispatch: hal.DispatchDesc = .{
            .kernel = compiled.id,
            .buffers = self.ids[0..self.len],
            .launch = compiled.launch,
            .push_constants = if (self.dev.kind() == .cpu) std.mem.asBytes(&compiled.spec) else &.{},
        };
        if (tuner.remaining() == 0) return error.TuningDeadline;
        self.resetOutput(self.readback);
        try self.dev.upload(self.ids[0], 0, self.readback);
        if (tuner.remaining() == 0) return error.TuningDeadline;
        _ = try self.dev.submitBatch(&.{dispatch}); // warm-up, and verify full output
        if (tuner.remaining() == 0) return error.TuningDeadline;
        try self.dev.download(self.ids[0], 0, self.readback);
        const valid = if (self.output_words) std.mem.eql(u8, self.reference, self.readback) else validOutput(std.mem.bytesAsSlice(f32, self.reference), std.mem.bytesAsSlice(f32, self.readback));
        if (!valid) return error.NumericalMismatch;
        var samples: [3]u64 = undefined;
        for (&samples) |*sample| {
            if (tuner.remaining() == 0) return error.TuningDeadline;
            const timing = try self.dev.submitBatch(&.{dispatch});
            sample.* = if (self.dev.kind() == .cpu) timing.host_ns else timing.gpu_ns;
            if (sample.* == 0) return error.MissingTiming;
        }
        if (tuner.remaining() == 0) return error.TuningDeadline;
        std.mem.sort(u64, &samples, {}, std.sort.asc(u64));
        return samples[1];
    }
};

fn fixtureIndex(spec: msl.KernelSpec, i: usize, rng: std.Random) u32 {
    return switch (spec) {
        .gather => |p| rng.int(u32) % p.rows,
        .sdpa_decode => |p| if (p.position_slot) p.tokens - 1 else p.keyCount(),
        .tensor => |t| switch (t) {
            .gather_rows => |p| rng.int(u32) % p.rows,
            .gather_last => |p| if (p.signed and i % 2 == 0) 0xffffffff else rng.int(u32) % p.width,
            .cache_append => |p| p.capacity +| 1,
            .u32_to_f32 => rng.int(u16),
            else => rng.int(u32),
        },
        else => rng.int(u32),
    };
}

fn signedSample(rng: std.Random) f32 {
    const value: f32 = @floatFromInt(rng.int(u16));
    return value * (1.0 / 32768.0) - 1.0;
}

fn f16le(out: *[2]u8, value: f32) void {
    std.mem.writeInt(u16, out, @bitCast(@as(f16, @floatCast(value))), .little);
}

fn fillWeights(data: []u8, codec: msl.CodecId, k: u32, rng: std.Random) !void {
    const geom = try msl.geometry(codec);
    const amp = 1.0 / @sqrt(@as(f32, @floatFromInt(k)));
    var offset: usize = 0;
    while (offset < data.len) : (offset += geom.block_bytes) {
        const block = data[offset..][0..geom.block_bytes];
        switch (codec) {
            .f32 => std.mem.writeInt(u32, block[0..4], @bitCast(signedSample(rng) * amp), .little),
            .f16 => f16le(block[0..2], signedSample(rng) * amp),
            .bf16 => {
                const bits: u32 = @bitCast(signedSample(rng) * amp);
                std.mem.writeInt(u16, block[0..2], @truncate(bits >> 16), .little);
            },
            .gguf_q4_0, .gguf_q8_0 => {
                rng.bytes(block[2..]);
                f16le(block[0..2], amp / (if (codec == .gguf_q4_0) @as(f32, 8) else 128));
            },
            .gguf_q4_k => {
                f16le(block[0..2], amp / 1024);
                f16le(block[2..4], (amp / 1024) * 7.5);
                // Exercise every bit of the paired scale/min metadata,
                // including the upper bits spilled into the first 8 bytes.
                rng.bytes(block[4..]);
            },
            .gguf_q6_k => {
                rng.bytes(block[0..208]);
                f16le(block[208..210], amp / 4096);
            },
            else => return error.UnsupportedCodec,
        }
    }
}

fn validOutput(reference: []const f32, actual: []const f32) bool {
    if (reference.len != actual.len) return false;
    for (reference, actual) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y) or @abs(x - y) > 0.01) return false;
    }
    return true;
}

const testing = std.testing;

fn testCaps(backend: caps.BackendKind) caps.DeviceCaps {
    const u32_value = caps.Tracked(u32).init;
    const flag = caps.Tracked(bool).init;
    const roof = caps.Tracked(f64).init;
    return .{
        .fingerprint = .{ .backend = backend, .device_index = 0, .arch_hash = 1, .driver_hash = 2, .compiler_hash = 3 },
        .compute_units = u32_value(24, .queried),
        .warp_size = u32_value(32, .queried),
        .max_workgroup_threads = u32_value(1024, .queried),
        .shared_mem_bytes = u32_value(32 * 1024, .queried),
        .vram_bytes = caps.Tracked(u64).init(0, .queried),
        .unified_memory = flag(true, .queried),
        .supports_fp16 = flag(true, .queried),
        .supports_bf16 = flag(false, .queried),
        .supports_int_dot4 = flag(false, .queried),
        .supports_hw_fp8 = flag(false, .queried),
        .supports_hw_fp4 = flag(false, .queried),
        .supports_subgroups = flag(true, .queried),
        .supports_external_mem_p2p = flag(false, .queried),
        .dram_bw_gbs = roof(200, .measured),
        .l2_bw_gbs = roof(0, .measured),
        .shared_bw_gbs = roof(500, .measured),
        .launch_overhead_us = roof(2, .measured),
        .graph_launch_overhead_us = roof(0, .measured),
        .fp16_tflops = roof(6, .measured),
    };
}

fn expectCpu(spec: msl.KernelSpec, inputs: []const []const u8, expected: []const u8, output_init: ?[]const u8) !void {
    const dev = try @import("hal/cpu.zig").init(testing.allocator, host.clock);
    defer dev.deinit();
    const compiled = try compileKernel(testing.allocator, dev, testCaps(.cpu), spec);
    defer dev.destroyKernel(compiled.id);
    const sizes = try cpuBindingBytes(spec);
    try testing.expectEqual(sizes[0], expected.len);
    var ids: [slot_count]hal.BufferId = undefined;
    for (sizes[0 .. inputs.len + 1], 0..) |size, i| {
        ids[i] = try dev.allocBuffer(@max(size, 4), .host_shared);
        if (i == 0) {
            if (output_init) |bytes| try dev.upload(ids[i], 0, bytes);
        } else {
            try testing.expectEqual(size, inputs[i - 1].len);
            try dev.upload(ids[i], 0, inputs[i - 1]);
        }
    }
    _ = try dev.submitBatch(&.{.{
        .kernel = compiled.id,
        .buffers = ids[0 .. inputs.len + 1],
        .push_constants = std.mem.asBytes(&compiled.spec),
        .launch = compiled.launch,
    }});
    const result = try testing.allocator.alloc(u8, expected.len);
    defer testing.allocator.free(result);
    try dev.download(ids[0], 0, result);
    try testing.expectEqualSlices(u8, expected, result);
}

fn asBytes(comptime T: type, x: []const T) []const u8 {
    return std.mem.sliceAsBytes(x);
}

test "Wave 2 CPU HAL binding ABI: packed weights, repeated epilogue slot, integer outputs and holes" {
    var p: msl.Matmul = .{ .m = 2, .n = 1, .k = 3, .codec_id = .f16 };
    try p.epilogue.append(.{ .add_bias = 6 });
    try p.epilogue.append(.{ .add_residual = 6 });
    try expectCpu(.{ .matmul_tiled = p }, &.{
        asBytes(f32, &.{ -3, 5, 1, 2, -4, 3 }),
        asBytes(f16, &.{ 1, 2, -3 }),
        &.{},
        asBytes(f32, &.{ 1, 2 }),
    }, asBytes(f32, &.{ 6, -12 }), null);
    try expectCpu(.{ .reduce_norm = .{ .kind = .argmax, .width = 3, .rows = 2 } }, &.{
        asBytes(f32, &.{ -7, -2, -2, -1, -8, -3 }),
    }, asBytes(u32, &.{ 1, 0 }), null);
    try expectCpu(.{ .gather = .{ .rows = 2, .width = 2, .count = 3 } }, &.{
        asBytes(f32, &.{ -3, 1, 2, -1 }),
        &.{},
        asBytes(u32, &.{ 1, std.math.maxInt(u32), 0 }),
    }, asBytes(f32, &.{ 2, -1, 0, 0, -3, 1 }), null);
    const attention: msl.KernelSpec = .{ .sdpa_decode = .{ .tokens = 2, .head_dim = 2, .q_heads = 1, .kv_heads = 1, .runtime_visible = true } };
    try expectCpu(attention, &.{
        asBytes(f32, &.{ 0, 0 }),        asBytes(f32, &.{ 1, 2, 3, 4 }),
        asBytes(f32, &.{ -1, 2, 3, 4 }), asBytes(u32, &.{1}),
    }, asBytes(f32, &.{ -1, 2 }), null);
}

test "Wave 2 CPU HAL primitive binding ABI" {
    try expectCpu(.{ .tensor = .{ .copy = 3 } }, &.{asBytes(u32, &.{ 0x7fa00001, 0x80000000, 0xffffffff })}, asBytes(u32, &.{ 0x7fa00001, 0x80000000, 0xffffffff }), null);
    try expectCpu(.{ .tensor = .{ .u32_to_f32 = 3 } }, &.{asBytes(u32, &.{ 0, 3, 0xffffffff })}, asBytes(f32, &.{ 0, 3, 0x1p32 }), null);
    try expectCpu(.{ .tensor = .{ .decode = .{ .codec_id = .f16, .rows = 2, .width = 2 } } }, &.{
        asBytes(f16, &.{ -3, 2, 1, -7 }),
    }, asBytes(f32, &.{ -3, 2, 1, -7 }), null);
    try expectCpu(.{ .tensor = .{ .gather_rows = .{ .codec_id = .f16, .rows = 2, .width = 2, .count = 3 } } }, &.{
        asBytes(f16, &.{ -3, 2, 1, -7 }), &.{}, asBytes(u32, &.{ 1, std.math.maxInt(u32), 0 }),
    }, asBytes(f32, &.{ 1, -7, 0, 0, -3, 2 }), null);
    try expectCpu(.{ .tensor = .{ .gather_last = .{ .rows = 2, .width = 2, .count = 3 } } }, &.{
        asBytes(f32, &.{ -3, 2, 1, -7 }), &.{}, asBytes(u32, &.{ 1, std.math.maxInt(u32), 0 }),
    }, asBytes(f32, &.{ 2, 0, -3, -7, 0, 1 }), null);
    try expectCpu(.{ .tensor = .{ .concat_last = .{ .rows = 2, .left = 1, .right = 2 } } }, &.{
        asBytes(f32, &.{ -3, 8 }), asBytes(f32, &.{ 4, 2, -1, 7 }),
    }, asBytes(f32, &.{ -3, 4, 2, 8, -1, 7 }), null);
    try expectCpu(.{ .tensor = .{ .reduce_sum = .{ .outer = 1, .width = 2, .inner = 2 } } }, &.{
        asBytes(f32, &.{ -3, 8, 1, 7 }),
    }, asBytes(f32, &.{ -2, 15 }), null);
    try expectCpu(.{ .tensor = .{ .reduce_max = .{ .outer = 1, .width = 2, .inner = 2 } } }, &.{
        asBytes(f32, &.{ -3, -8, -1, -7 }),
    }, asBytes(f32, &.{ -1, -7 }), null);
    try expectCpu(.{ .tensor = .{ .cache_append = .{ .capacity = 3, .width = 2 } } }, &.{
        asBytes(f32, &.{ -3, 7 }), &.{}, asBytes(u32, &.{4}),
    }, asBytes(f32, &.{ 1, 2, -3, 7, 5, 6 }), asBytes(f32, &.{ 1, 2, 3, 4, 5, 6 }));
    try expectCpu(.{ .elementwise = .{ .op = .{ .binary = .sub }, .count = 6, .lhs_period = 2, .lhs_repeat = 3, .rhs_period = 2 } }, &.{
        asBytes(f32, &.{ 2, -4 }), asBytes(f32, &.{ -1, 3 }),
    }, asBytes(f32, &.{ 3, -1, 3, -7, -3, -7 }), null);
    try expectCpu(.{ .sdpa_decode = .{ .tokens = 2, .head_dim = 2, .q_heads = 1, .kv_heads = 1, .position_slot = true } }, &.{
        asBytes(f32, &.{ 0, 0 }),        asBytes(f32, &.{ 1, 2, 3, 4 }),
        asBytes(f32, &.{ -1, 2, 3, 4 }), asBytes(u32, &.{std.math.maxInt(u32)}),
    }, asBytes(f32, &.{ 1, 3 }), null);
}

fn codegenDispatch(dev: hal.Device, object: *const CodegenCompiled, ids: []const hal.BufferId) hal.DispatchDesc {
    return .{
        .kernel = object.id,
        .launch = object.launch,
        .buffers = ids,
        .push_constants = if (dev.kind() == .cpu) std.mem.asBytes(&object.spec) else &.{},
    };
}

fn allocCodegenTestBuffer(dev: hal.Device, size: usize, input: ?[]const u8) !hal.BufferId {
    const id = try dev.allocBuffer(@max(4, std.mem.alignForward(usize, size, 4)), .host_shared);
    errdefer dev.freeBuffer(id);
    if (input) |data| {
        try testing.expectEqual(size, data.len);
        if (size != 0) try dev.upload(id, 0, data);
        if (size % 4 != 0) try dev.upload(id, size, (&[_]u8{ 0, 0, 0 })[0 .. 4 - size % 4]);
    }
    return id;
}

fn checkCodegenPass(dev: hal.Device, device_caps: caps.DeviceCaps, spec: msl.CodegenSpec, inputs: []const []const u8, expected: []const u8) !void {
    const sizes = try codegenBindingBytes(spec);
    try testing.expectEqual(sizes[0], expected.len);
    const object = try compileCodegen(testing.allocator, dev, device_caps, spec);
    defer dev.destroyKernel(object.id);
    var ids: [codegen_slot_count]hal.BufferId = undefined;
    var count: usize = 0;
    defer for (ids[0..count]) |id| dev.freeBuffer(id);
    for (sizes[0 .. inputs.len + 1], 0..) |size, i| {
        ids[i] = try allocCodegenTestBuffer(dev, size, if (i == 0) null else inputs[i - 1]);
        count += 1;
    }
    _ = try dev.submitBatch(&.{codegenDispatch(dev, &object, ids[0..count])});
    const result = try testing.allocator.alloc(u8, sizes[0]);
    defer testing.allocator.free(result);
    try dev.download(ids[0], 0, result);
    try testing.expectEqualSlices(u8, expected, result);
}

fn checkWidePrefill(dev: hal.Device) !void {
    const a = testing.allocator;
    const c = testCaps(dev.kind());
    const tuner = Tuner.init(a, dev, c, null, 10);
    for ([_]msl.CodecId{ .gguf_q4_k, .gguf_q6_k, .gguf_q4_0, .f16, .bf16 }) |codec| {
        const p: msl.Matmul = .{ .m = if (codec == .gguf_q4_k) 127 else 19, .n = 67, .k = 256, .codec_id = codec, .prefill = true, .epilogue = try vulkanPrefillTestEpilogue() };
        const spec: msl.KernelSpec = .{ .matmul_tiled = p };
        const geom = try msl.geometry(codec);
        const key: schedule.ShapeKey = .{
            .template = .matmul_tiled,
            .m = p.m,
            .n = p.n,
            .k = p.k,
            .rhs_codec_id = @backingInt(codec),
            .rhs_block_elems = geom.block_elems,
            .rhs_block_bytes = geom.block_bytes,
        };
        var fixture = try Fixture.init(&tuner, spec, key);
        defer fixture.deinit();
        const item = try compileKernel(a, dev, c, spec);
        defer dev.destroyKernel(item.id);
        const launch = if (dev.kind() == .metal) metalWideGemmDispatch(item.spec, c) else vulkanWideGemmDispatch(spec, c);
        try testing.expectEqual(launch.?.groups, item.launch.grid);
        try testing.expectEqual(launch.?.local, item.launch.block);
        _ = try fixture.bench(&tuner, item);
    }
}

fn checkCompactKv(dev: hal.Device) !void {
    const c = testCaps(dev.kind());
    for ([_]msl.KvDType{ .f16, .bf16 }) |dtype| {
        const expected_words: [6]u16 = if (dtype == .f16)
            .{ 0x4200, 0x4400, 0x4500, 0x4600, 0x3c00, 0xc000 }
        else
            .{ 0x4040, 0x4080, 0x40a0, 0x40c0, 0x3f80, 0xc000 };
        try checkCodegenPass(dev, c, .{ .tensor = .{ .cache_append = .{
            .capacity = 3,
            .width = 2,
            .rows = 3,
            .input_stride = 4,
            .dtype = dtype,
        } } }, &.{
            asBytes(f32, &.{ 1, -2, 99, 99, 3, 4, 99, 99, 5, 6 }), &.{}, asBytes(u32, &.{2}),
        }, std.mem.asBytes(&expected_words));
        try checkCodegenPass(dev, c, .{ .sdpa_decode = .{
            .tokens = 3,
            .head_dim = 2,
            .q_heads = 1,
            .kv_heads = 1,
            .position_slot = true,
            .sliding_window = 2,
            .kv_dtype = dtype,
        } }, &.{
            asBytes(f32, &.{ 0, 0 }), std.mem.asBytes(&expected_words), std.mem.asBytes(&expected_words), asBytes(u32, &.{2}),
        }, asBytes(f32, &.{ 3, 2 }));
    }
}

fn checkPrefillQueries(dev: hal.Device) !void {
    const a = testing.allocator;
    const c = testCaps(dev.kind());
    const batch: PrefillQueries = .{ .rows = 3, .query = 128, .out = 192, .position = 2 };
    const p: msl.Sdpa = .{ .tokens = 128, .head_dim = 64, .q_heads = 2, .kv_heads = 1, .position_slot = true, .sliding_window = 2, .kv_dtype = .f16 };
    const item = (try compilePrefillQueries(a, dev, c, .{ .sdpa_decode = p }, batch)) orelse return error.UnsupportedKernel;
    defer dev.destroyKernel(item.id);
    var result: [batch.rows * batch.out]f32 = @splat(-5);
    const q: [batch.rows * batch.query]f32 = @splat(0);
    const k: [128 * 64]f16 = @splat(0);
    var v: [128 * 64]f16 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt(i / 64);
    const pos = [_]u32{ 0, 999, 2, 999, 127 };
    const data = [_][]const u8{ std.mem.asBytes(&result), std.mem.asBytes(&q), std.mem.asBytes(&k), std.mem.asBytes(&v), std.mem.asBytes(&pos) };
    var ids: [data.len]hal.BufferId = undefined;
    var count: usize = 0;
    defer for (ids[0..count]) |id| dev.freeBuffer(id);
    for (data, &ids) |bytes, *id| {
        id.* = try allocCodegenTestBuffer(dev, bytes.len, bytes);
        count += 1;
    }
    _ = try dev.submitBatch(&.{codegenDispatch(dev, &item, &ids)});
    try dev.download(ids[0], 0, std.mem.asBytes(&result));
    for ([_]f32{ 0, 1.5, 126.5 }, 0..) |want, r| {
        for (result[r * batch.out ..][0..128]) |v0| try testing.expectApproxEqAbs(want, v0, 1e-4);
        for (result[r * batch.out + 128 ..][0..64]) |v0| try testing.expectEqual(@as(f32, -5), v0);
    }
}

fn checkOrthGains(dev: hal.Device) !void {
    const x: [128]f32 = @splat(1);
    const pre: [64]f16 = @splat(1);
    const post: [64]u16 = @splat(0x3f80); // BF16 1.0
    const other = @as(f32, 2);
    var expected: [128]f32 = @splat(0);
    expected[0] = 16;
    expected[64] = 16;
    try checkCodegenPass(dev, try dev.queryCaps(), .{ .orth_transform = .{
        .kind = .fwht64,
        .rows = 2,
        .gains = .{ .{ .period = 64, .dtype = .f16 }, .{ .period = 64, .dtype = .bf16 }, .{ .period = 1, .dtype = .f32 } },
        .round_to = .bf16,
    } }, &.{ std.mem.asBytes(&x), std.mem.asBytes(&pre), std.mem.asBytes(&post), std.mem.asBytes(&other) }, std.mem.asBytes(&expected));
}

fn tryPackedProjectionFixtures(dev: hal.Device) !void {
    const a = testing.allocator;
    const c = try dev.queryCaps();
    const m, const k = .{ 19, 256 };
    const pack: msl.Q4KSiblings = .{ .count = 4, .n = .{ 67, 67, 129, 35 }, .k = k, .groups = 4, .rows = 2 };
    const pair: msl.Q4KSwiGlu = .{ .n = pack.n[0], .k = k, .groups = pack.groups, .rows = pack.rows };
    const x: [m * k]f32 = @splat(1);
    const activation = try allocCodegenTestBuffer(dev, @sizeOf(@TypeOf(x)), std.mem.asBytes(&x));
    defer dev.freeBuffer(activation);
    var outputs: [pack.count]hal.BufferId = undefined;
    var weights: [pack.count]hal.BufferId = undefined;
    var count: usize = 0;
    defer for (outputs[0..count], weights[0..count]) |y, w| {
        dev.freeBuffer(y);
        dev.freeBuffer(w);
    };
    for (pack.n, &outputs, &weights, 1..) |n, *y, *w, j| {
        const wire = try a.alloc(u8, n * 144);
        defer a.free(wire);
        for (0..n) |row| {
            const blk = wire[row * 144 ..][0..144];
            // d=1/256; scale=1, min=0 for all 32-value groups. The
            // projection of a row of ones is the nibble value.
            std.mem.writeInt(u16, blk[0..2], 0x1c00, .little);
            @memset(blk[2..4], 0);
            @memset(blk[4..8], 1);
            @memset(blk[8..12], 0);
            @memset(blk[12..16], 1);
            @memset(blk[16..], @intCast(0x11 * (j + row % 5)));
        }
        y.* = try allocCodegenTestBuffer(dev, m * n * 4, null);
        errdefer dev.freeBuffer(y.*);
        w.* = try allocCodegenTestBuffer(dev, wire.len, wire);
        count += 1;
    }
    for ([_]u32{ 1, m }) |rows| {
        const joint = if (rows == 1) blk: {
            const code = try msl.Q4KSiblings.emit(a, pack);
            defer a.free(code);
            const d = try pack.dispatch();
            break :blk Compiled{ .id = try dev.compileKernel(.{ .msl_source = .{ .source = code, .entry = msl.entry_point } }), .spec = .{ .tensor = .{ .copy = pack.n[0] } }, .launch = .{ .grid = d.groups, .block = d.local } };
        } else (try compileQ4KSiblingPrefill(a, dev, c, pack, rows)) orelse return error.UnsupportedKernel;
        defer dev.destroyKernel(joint.id);
        _ = try dev.submitBatch(&.{.{ .kernel = joint.id, .buffers = &(outputs ++ .{activation} ++ weights), .launch = joint.launch }});
        for (pack.n, outputs, 1..) |n, y, j| {
            const got = try a.alloc(f32, rows * n);
            defer a.free(got);
            try dev.download(y, 0, std.mem.sliceAsBytes(got));
            for (got, 0..) |v, i| try testing.expectEqual(@as(f32, @floatFromInt(j + (i % n) % 5)), v);
        }
        const fused = if (rows == 1) blk: {
            const code = try msl.Q4KSwiGlu.emit(a, pair);
            defer a.free(code);
            const d = try pair.dispatch();
            break :blk Compiled{ .id = try dev.compileKernel(.{ .msl_source = .{ .source = code, .entry = msl.entry_point } }), .spec = .{ .tensor = .{ .copy = pair.n } }, .launch = .{ .grid = d.groups, .block = d.local } };
        } else (try compileQ4KSwiGluPrefill(a, dev, c, .{ .m = m, .n = pair.n, .k = k, .codec_id = .gguf_q4_k, .prefill = true })) orelse return error.UnsupportedKernel;
        defer dev.destroyKernel(fused.id);
        _ = try dev.submitBatch(&.{.{ .kernel = fused.id, .buffers = &.{ outputs[0], activation, weights[0], weights[1] }, .launch = fused.launch }});
        const got = try a.alloc(f32, rows * pair.n);
        defer a.free(got);
        try dev.download(outputs[0], 0, std.mem.sliceAsBytes(got));
        for (got, 0..) |v, i| {
            const gate: f32 = @floatFromInt(1 + (i % pair.n) % 5);
            try testing.expectApproxEqAbs((gate / (1 + @exp(-gate))) * (gate + 1), v, 3e-5);
        }
    }
}

test "wide Metal MMA tails and strided compact-cache prefill" {
    const dev = @import("hal/metal.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    if (!(try dev.cooperativeCaps()).allowsSimdgroupMma()) return error.SkipZigTest;
    try checkWidePrefill(dev);
    try tryPackedProjectionFixtures(dev);
    try checkOrthGains(dev);
    try checkCompactKv(dev);
    try checkPrefillQueries(dev);
}

test "wide Vulkan GEMM tails and strided compact-cache prefill" {
    const dev = @import("hal/vulkan.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkWidePrefill(dev);
    try checkOrthGains(dev);
    try checkCompactKv(dev);
    const c = try dev.queryCaps();
    if (c.supports_subgroups.value and c.warp_size.value == 32) try checkPrefillQueries(dev);
}

fn checkTrellisBatch(dev: hal.Device) !void {
    const a = testing.allocator;
    const c = try dev.queryCaps();
    const m, const n, const k = .{ 32, 64, 512 };
    var x: [m * k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / k) % 31)) - 15)) / 16;
    const input = try allocCodegenTestBuffer(dev, @sizeOf(@TypeOf(x)), std.mem.asBytes(&x));
    defer dev.freeBuffer(input);
    const size = m * n * 4;
    const batched = try allocCodegenTestBuffer(dev, size, null);
    defer dev.freeBuffer(batched);
    const streamed = try allocCodegenTestBuffer(dev, size, null);
    defer dev.freeBuffer(streamed);
    for ([_]msl.CodecId{ .exl3_mul1_r3, .exl3_mul1_r8 }) |codec| {
        const bytes = try msl.matrixAllocationBound(codec, k, n);
        const wire = try a.alloc(u8, @intCast(bytes));
        defer a.free(wire);
        for (wire, 0..) |*v, i| v.* = @truncate((i * 73 + 19) ^ ((i >> 2) * 11));
        const weight = try allocCodegenTestBuffer(dev, wire.len, wire);
        defer dev.freeBuffer(weight);
        const mm = try compileKernel(a, dev, c, .{ .matmul_tiled = .{ .m = m, .n = n, .k = k, .codec_id = codec } });
        defer dev.destroyKernel(mm.id);
        const mv = try compileKernel(a, dev, c, .{ .matvec_quant = .{ .n = n, .k = k, .codec_id = codec } });
        defer dev.destroyKernel(mv.id);
        _ = try dev.submitBatch(&.{.{ .kernel = mm.id, .buffers = &.{ batched, input, weight }, .launch = mm.launch }});
        var ds: [m]hal.DispatchDesc = undefined;
        var offsets: [m][3]u64 = undefined;
        const buffers = [_]hal.BufferId{ streamed, input, weight };
        for (&ds, &offsets, 0..) |*d, *off, i| {
            off.* = .{ i * n * 4, i * k * 4, 0 };
            d.* = .{ .kernel = mv.id, .buffers = &buffers, .offsets = off, .launch = mv.launch, .barrier_before = i == 0 };
        }
        _ = try dev.submitBatch(&ds);
        var got: [m * n]f32 = undefined;
        var want: [m * n]f32 = undefined;
        try dev.download(batched, 0, std.mem.asBytes(&got));
        try dev.download(streamed, 0, std.mem.asBytes(&want));
        for (got, want) |g, w| try testing.expectApproxEqAbs(w, g, 1e-5);
    }
}

test "Metal trellis prefill reuses weights across 16 distinct rows" {
    const dev = @import("hal/metal.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkTrellisBatch(dev);
}

test "Vulkan trellis prefill reuses weights across 16 distinct rows" {
    const dev = @import("hal/vulkan.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkTrellisBatch(dev);
}

fn checkExtraPass(dev: hal.Device, spec: Extra, inputs: []const []const u8, steps: usize, integers: bool) !void {
    const a = testing.allocator;
    const sizes = try spec.bindingBytes();
    const object = try compileExtra(a, dev, try dev.queryCaps(), spec);
    defer dev.destroyKernel(object.id);
    var ids: [8]hal.BufferId = undefined;
    var refs: [8][]align(4) u8 = undefined;
    var ptrs: [8][*]u8 = undefined;
    var count: usize = 0;
    var ref_count: usize = 0;
    defer for (ids[0..count]) |id| dev.freeBuffer(id);
    defer for (refs[0..ref_count]) |bytes| a.free(bytes);
    for (sizes[0 .. inputs.len + 1], 0..) |size, i| {
        ids[i] = try allocCodegenTestBuffer(dev, size, if (i == 0) null else inputs[i - 1]);
        count += 1;
        refs[i] = try a.alignedAlloc(u8, .@"4", size);
        ref_count += 1;
        ptrs[i] = refs[i].ptr;
        if (i != 0) @memcpy(refs[i], inputs[i - 1]);
    }
    const got = try a.alignedAlloc(u8, .@"4", sizes[0]);
    defer a.free(got);
    const desc: hal.DispatchDesc = .{ .kernel = object.id, .launch = object.launch, .buffers = ids[0..count] };
    const prepared = (try dev.prepareBatch(&.{desc})) orelse return error.MissingPreparedBatch;
    defer dev.destroyPrepared(prepared);
    for (0..steps) |_| {
        extraCpu(ptrs[0..count], std.mem.asBytes(&spec), .{ 1, 1, 1 });
        _ = try dev.submitPrepared(prepared);
        try dev.download(ids[0], 0, got);
        if (integers) {
            try testing.expectEqualSlices(u8, refs[0], got);
        } else {
            for (std.mem.bytesAsSlice(f32, refs[0]), std.mem.bytesAsSlice(f32, got)) |want, actual| {
                try testing.expectApproxEqAbs(want, actual, 3e-4);
            }
        }
    }
}

fn checkStructuralExtras(dev: hal.Device) !void {
    const p: DeltaScan = .{ .steps = 1, .key_heads = 1, .value_heads = 2, .keys = 2, .values = 2, .persistent = true };
    try checkExtraPass(dev, .{ .delta_scan = p }, &.{
        asBytes(f32, &.{ 0.25, 0.5 }), asBytes(f32, &.{ 0.2, 0.8 }),  asBytes(f32, &.{ 2, -3, 5, 1 }),
        asBytes(f32, &.{ 0.3, 0.6 }),  asBytes(f32, &.{ 0.8, 0.25 }), asBytes(f32, &@as([8]f32, @splat(0))),
    }, 3, false);
    try checkExtraPass(dev, .{ .topk = .{ .rows = 2, .width = 4, .k = 2 } }, &.{asBytes(f32, &.{ 2, 8, 8, 1, 2, 8, std.math.nan(f32), 9 })}, 1, true);
    try checkExtraPass(dev, .{ .row_gather = .{ .indices = .{ .rows = 2, .width = 4, .k = 2 } } }, &.{
        asBytes(f32, &.{ 2, 8, 8, 1, 2, 8, 9, 3 }), asBytes(u32, &.{ 1, 9, 3, 0 }),
    }, 1, false);
    try checkExtraPass(dev, .{ .select_scalar_else = .{ .count = 3 } }, &.{ asBytes(f32, &.{ 0, 1, -3 }), asBytes(f32, &.{ 5, 2, 3 }), asBytes(f32, &.{7}) }, 1, false);
    // Distinct matrix rates, nonzero offsets/signs and one out-of-range
    // route. Compare all three passes against the CPU codec reference.
    const width = 128;
    const rates = [_]u32{ 3, 4, 5, 6, 7, 8, 10, 12 };
    const sum = comptime blk: {
        var total: u32 = 0;
        for (rates) |r| total += r;
        break :blk total;
    };
    const size = width * width / 16 * sum + rates.len * 3 * width * 2;
    const routes = asBytes(u32, &.{ 2, 0, 5, 3, 4, 6, 7, 1, 0, 99 });
    var bank: [size]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(14);
    rng.random().bytes(&bank);
    var meta: [rates.len][5]u32 = undefined;
    var offset: u32 = 0;
    for (rates, &meta, 0..) |rate, *row, expert| {
        const weights = width * width / 16 * rate;
        row.* = .{ offset, rate, offset + weights, offset + weights + width * 2, offset + weights + width * 4 };
        offset += weights;
        for (0..3 * width) |j| {
            const value: f16 = if ((j + expert) % 3 == 0) 0.5 else -1.0;
            std.mem.writeInt(u16, bank[offset..][0..2], @bitCast(value), .little);
            offset += 2;
        }
        if (expert == 1) row[4] = std.math.maxInt(u32);
    }
    var x: [10 * width]f32 = undefined;
    for (&x, 0..) |*val, i| val.* = @as(f32, @floatFromInt(i % 23)) * 0.02 - 0.25;
    var plan: RoutedExl3 = .{ .tokens = 5, .top_k = 2, .experts = rates.len, .bank_bytes = size, .input_width = width, .output_width = width, .stage = .dot };
    for ([_]@FieldType(RoutedExl3, "stage"){ .dot, .rotate_input, .rotate_output }) |stage| {
        plan.stage = stage;
        plan.broadcast_input = stage == .rotate_input;
        const n: usize = if (plan.broadcast_input) plan.tokens * width else x.len;
        try checkExtraPass(dev, .{ .routed_exl3 = plan }, &.{ asBytes(f32, x[0..n]), &bank, routes, std.mem.asBytes(&meta) }, 1, false);
    }
}

test "structural routed EXL3, GDN state and top-k pass on Metal" {
    const dev = @import("hal/metal.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkStructuralExtras(dev);
}

test "structural routed EXL3, GDN state and top-k pass on Vulkan" {
    const dev = @import("hal/vulkan.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkStructuralExtras(dev);
}

test "stateful and mixed-rate structural SPIR-V validates" {
    const a = testing.allocator;
    const io = testing.io;
    const plans = [_]Extra{
        .{ .conv_history = .{ .channels = 2, .taps = 3, .dilation = 2, .bias = false } },
        .{ .delta_scan = .{ .steps = 1, .key_heads = 1, .value_heads = 2, .keys = 2, .values = 2, .persistent = true } },
        .{ .topk = .{ .rows = 2, .width = 4, .k = 2 } },
        .{ .routed_exl3 = .{ .tokens = 1, .top_k = 1, .experts = 1, .bank_bytes = 16_384, .input_width = 128, .output_width = 128, .stage = .dot } },
        .{ .routed_exl3 = .{ .tokens = 1, .top_k = 1, .experts = 1, .bank_bytes = 16_384, .input_width = 128, .output_width = 128, .stage = .rotate_output } },
    };
    for (plans, [_]u32{ 2, 4, 8, 32, 128 }) |plan, count| {
        const words = if (plan == .routed_exl3) try routedExl3Words(a, plan.routed_exl3, count) else try extraWords(a, plan, 64, count);
        defer a.free(words);
        var validator = std.process.spawn(io, .{
            .argv = &.{ "spirv-val", "--target-env", "vulkan1.1", "-" },
            .stdin = .pipe,
            .stdout = .ignore,
            .stderr = .inherit,
        }) catch |err| switch (err) {
            error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
        defer validator.kill(io);
        const input = validator.stdin.?;
        const written = input.writeStreamingAll(io, std.mem.sliceAsBytes(words));
        input.close(io);
        validator.stdin = null;
        try testing.expect((try validator.wait(io)).success());
        try written;
    }
}

fn checkCodegenSuite(dev: hal.Device) !void {
    const device_caps = try dev.queryCaps();
    const inputs = [_]f32{ std.math.floatMin(f32), 0.03736892, 0.7096221, 1, 2, 17.4, std.math.floatMax(f32) };
    var inverse: [inputs.len]f32 = undefined;
    for (inputs, &inverse) |x, *y| {
        y.* = stableRsqrt(x);
        try testing.expectApproxEqRel(@as(f32, 1) / @sqrt(x), y.*, 2e-7);
    }
    try checkCodegenPass(dev, device_caps, .{ .elementwise = .{ .op = .{ .unary = .rsqrt }, .count = inputs.len } }, &.{asBytes(f32, &inputs)}, asBytes(f32, &inverse));
    var grouped: msl.CodegenSpec = .{ .grouped_matmul = .{ .n = 2, .k = 1, .tokens = 2, .experts = 2, .top_k = 2, .codec_id = .f16 } };
    const routed = [_][]const u8{
        asBytes(f32, &.{ 2, -1 }),      asBytes(f16, &.{ 1, 2, 3, 4 }),
        asBytes(u32, &.{ 1, 0, 9, 1 }), asBytes(f32, &.{ 0.5, -1, 7, 2 }),
    };
    try checkCodegenPass(dev, device_caps, grouped, &routed, asBytes(f32, &.{ 1, 0, -6, -8 }));
    grouped.grouped_matmul.weighted_reduce = false;
    try checkCodegenPass(dev, device_caps, grouped, routed[0..3], asBytes(f32, &.{ 6, 8, 2, 4, 0, 0, -3, -4 }));
    try checkCodegenPass(dev, device_caps, .{ .scan_linear = .{ .steps = 2, .channels = 1, .state_width = 1, .reverse = true } }, &.{
        asBytes(f32, &.{ 2, 4 }), asBytes(f32, &.{ 0.5, 1, 2, 0.5, 1, 2 }), asBytes(f32, &.{1}),
    }, asBytes(f32, &.{ 10, 12 }));
    try checkCodegenPass(dev, device_caps, .{ .scan_linear = .{ .steps = 2, .channels = 2, .state_width = 1, .delta_rule = true } }, &.{
        asBytes(f32, &.{ 1, 2 }), asBytes(f32, &.{ 3, -2, 7, 10 }), asBytes(f32, &.{ 0.5, 0.5 }),
    }, asBytes(f32, &.{ 3, -2, 7, 54 }));
    var impulse: [64]f32 = @splat(0);
    impulse[0] = 8;
    try checkCodegenPass(dev, device_caps, .{ .orth_transform = .{ .kind = .fwht64, .rows = 1 } }, &.{asBytes(f32, &impulse)}, asBytes(f32, &@as([64]f32, @splat(1))));
    try checkCodegenPass(dev, device_caps, .{ .matvec_quant = .{ .n = 1, .k = 3, .codec_id = .f16 } }, &.{
        asBytes(f32, &.{ 1, 2, 3 }), asBytes(f16, &.{ 5, 2, -2 }),
    }, asBytes(f32, &.{3}));
    try checkCodegenPass(dev, device_caps, .{ .tensor = .{ .gather_rows = .{ .codec_id = .f16, .width = 1, .rows = 3, .count = 2 } } }, &.{
        asBytes(f16, &.{ 1, -3, 7 }), &.{}, asBytes(u32, &.{ 2, 0 }),
    }, asBytes(f32, &.{ 7, 1 }));

    var spec: msl.CodegenSpec = .{ .sdpa = .{ .head_dim = 1, .q_heads = 1, .kv_heads = 1, .tokens = 3, .query_base = 1 } };
    const qkv = [_][]const u8{ asBytes(f32, &.{0}), asBytes(u16, &.{ 0x3f80, 0x4000, 0x4080 }), asBytes(u16, &.{ 0x4000, 0x4080, 0x4200 }) };
    try checkCodegenPass(dev, device_caps, spec, &qkv, asBytes(f32, &.{3}));

    // Exercise both split passes in one submission, including a causal-empty
    // split and independently word-padded K and V bindings.
    spec.sdpa.splits = 3;
    spec.sdpa.pass = .partial;
    const partial = try compileCodegen(testing.allocator, dev, device_caps, spec);
    defer dev.destroyKernel(partial.id);
    const p_sizes = try codegenBindingBytes(spec);
    try testing.expectEqual([8]usize{ 36, 4, 6, 6, 0, 0, 0, 0 }, p_sizes);
    spec.sdpa.pass = .combine;
    const combine = try compileCodegen(testing.allocator, dev, device_caps, spec);
    defer dev.destroyKernel(combine.id);
    try testing.expectEqual([8]usize{ 4, 36, 0, 0, 0, 0, 0, 0 }, try codegenBindingBytes(spec));
    const out = try allocCodegenTestBuffer(dev, 4, null);
    defer dev.freeBuffer(out);
    const scratch = try allocCodegenTestBuffer(dev, p_sizes[0], null);
    defer dev.freeBuffer(scratch);
    var ids = [4]hal.BufferId{ scratch, 0, 0, 0 };
    var count: usize = 1;
    defer for (ids[1..count]) |id| dev.freeBuffer(id);
    for (qkv, 1..) |data, i| {
        ids[i] = try allocCodegenTestBuffer(dev, p_sizes[i], data);
        count += 1;
    }
    _ = try dev.submitBatch(&.{ codegenDispatch(dev, &partial, &ids), codegenDispatch(dev, &combine, &.{ out, scratch }) });
    var result: f32 = undefined;
    try dev.download(out, 0, std.mem.asBytes(&result));
    try testing.expectEqual(@as(f32, 3), result);
}

test "Wave 2 CodegenSpec dispatches Wave 1 kernels through CPU HAL" {
    const dev = try @import("hal/cpu.zig").init(testing.allocator, host.clock);
    defer dev.deinit();
    try checkCodegenSuite(dev);
    try testing.expectError(error.InvalidShape, compileCodegen(testing.allocator, dev, try dev.queryCaps(), .{ .scan_linear = .{ .steps = 1, .channels = 1, .state_width = 257 } }));
}

test "Wave 2 CodegenSpec dispatches Wave 1 kernels through Metal HAL" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    const dev = @import("hal/metal.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkCodegenSuite(dev);
}

test "Wave 2 CodegenSpec dispatches Wave 1 kernels through Vulkan HAL" {
    const dev = @import("hal/vulkan.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkCodegenSuite(dev);
}

test "Wave 2 CodegenSpec validates binding budget, tiled codec bytes, and GPU launch caps" {
    var mv: msl.CodegenSpec = .{ .matvec_quant = .{ .codec_id = .exl3_mul1_r8, .k = 16, .n = 32 } };
    try testing.expectEqual([8]usize{ 128, 64, 256, 0, 0, 0, 0, 0 }, try codegenBindingBytes(mv));
    try testing.expectEqual([8]usize{ 2048, 256, 0, 0, 0, 0, 0, 0 }, try codegenBindingBytes(.{ .tensor = .{ .decode = .{ .codec_id = .exl3_mul1_r8, .width = 16, .rows = 32 } } }));
    for (0..5) |i| try mv.matvec_quant.epilogue.append(.{ .add_bias = @intCast(i) });
    try testing.expectError(error.TooManyBindings, codegenBindingBytes(mv));
    try testing.expectError(error.InvalidShape, codegenBindingBytes(.{ .sdpa = .{ .head_dim = 1, .q_heads = 1, .kv_heads = 1, .tokens = 3, .splits = 4, .pass = .partial } }));

    const ortho: msl.CodegenSpec = .{ .orth_transform = .{ .kind = .had128, .rows = 2 } };
    for ([_]caps.BackendKind{ .metal, .vulkan }, [_]u32{ 512, 1024 }) |backend, shared| {
        var limited = testCaps(backend);
        const threads: u32 = if (backend == .metal) 32 else 128;
        limited.max_workgroup_threads.value = threads - 1;
        try testing.expectError(error.InvalidLaunch, codegenGpuLaunch(backend, limited, ortho));
        limited.max_workgroup_threads.value = threads;
        limited.shared_mem_bytes.value = shared - 1;
        try testing.expectError(error.InvalidLaunch, codegenGpuLaunch(backend, limited, ortho));
        limited.shared_mem_bytes.value = shared;
        try testing.expectEqual([3]u32{ threads, 1, 1 }, (try codegenGpuLaunch(backend, limited, ortho)).block);
    }
}

// A deterministic timing seam around the real HAL allocation/callback ABI.
// This also injects both a GPU output that never writes and deadline expiry in
// an optional dispatch. A real Metal run exercises the actual emitted shaders.
const TestMetal = struct {
    backing: hal.Device,
    spec: msl.KernelSpec,
    first: ?hal.KernelId = null,
    compiled: usize = 0,
    destroyed: usize = 0,
    submits: usize = 0,
    time: u64 = 0,
    mode: enum { faster, baseline_wins, bad_outputs, expires } = .faster,

    fn state(ctx: *anyopaque) *TestMetal {
        return @ptrCast(@alignCast(ctx));
    }
    fn now(ctx: ?*anyopaque) u64 {
        return state(ctx.?).time;
    }
    fn device(self: *TestMetal) hal.Device {
        return .{ .ctx = self, .vtable = &.{
            .kind = kind,
            .query_caps = queryCaps,
            .alloc_buffer = allocBuffer,
            .free_buffer = freeBuffer,
            .upload = upload,
            .download = download,
            .compile_kernel = compileTest,
            .destroy_kernel = destroy,
            .submit_batch = submit,
            .deinit = noDeinit,
        } };
    }
    fn kind(_: *anyopaque) caps.BackendKind {
        return .metal;
    }
    fn queryCaps(_: *anyopaque) anyerror!caps.DeviceCaps {
        return testCaps(.metal);
    }
    fn allocBuffer(ctx: *anyopaque, n: u64, usage: hal.MemoryUsage) anyerror!hal.BufferId {
        return state(ctx).backing.allocBuffer(n, usage);
    }
    fn freeBuffer(ctx: *anyopaque, id: hal.BufferId) void {
        state(ctx).backing.freeBuffer(id);
    }
    fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, bytes: []const u8) anyerror!void {
        return state(ctx).backing.upload(id, offset, bytes);
    }
    fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, bytes: []u8) anyerror!void {
        return state(ctx).backing.download(id, offset, bytes);
    }
    fn compileTest(ctx: *anyopaque, source: hal.KernelSource) anyerror!hal.KernelId {
        const self = state(ctx);
        if (source != .msl_source or !std.mem.eql(u8, source.msl_source.entry, msl.entry_point)) return error.BadTestSource;
        const id = try self.backing.compileKernel(.{ .cpu_fn = cpuAdapter });
        if (self.first == null) self.first = id;
        self.compiled += 1;
        return id;
    }
    fn destroy(ctx: *anyopaque, id: hal.KernelId) void {
        const self = state(ctx);
        self.destroyed += 1;
        self.backing.destroyKernel(id);
    }
    fn submit(ctx: *anyopaque, dispatches: []const hal.DispatchDesc) anyerror!hal.SubmitTiming {
        const self = state(ctx);
        var d = dispatches[0];
        const baseline = d.kernel == self.first.?;
        d.push_constants = std.mem.asBytes(&self.spec);
        if (baseline or self.mode != .bad_outputs) _ = try self.backing.submitBatch(&.{d});
        if (!baseline and self.mode == .expires) self.time = std.time.ns_per_s;
        self.submits += 1;
        // Deliberately invert host/GPU rankings, so the test distinguishes them.
        const faster = if (self.mode == .baseline_wins) baseline else !baseline;
        return .{ .gpu_ns = if (faster) 200 else 400, .host_ns = if (faster) 8000 else 4000 };
    }
    fn noDeinit(_: *anyopaque) void {}
};

test "Wave 2 measures distinct Metal schedules, skips invalid/expired work, and reuses an exact warm verdict" {
    const a = testing.allocator;
    const spec: msl.KernelSpec = .{ .matvec_quant = .{ .k = 129, .n = 19, .codec_id = .f32 } };
    const key: schedule.ShapeKey = .{ .template = .matvec_quant, .n = 19, .k = 129 };
    const device_caps = testCaps(.metal);
    for ([_]@FieldType(TestMetal, "mode"){ .faster, .baseline_wins, .bad_outputs, .expires }) |mode| {
        const backing = try @import("hal/cpu.zig").init(a, host.clock);
        defer backing.deinit();
        var fake: TestMetal = .{ .backing = backing, .spec = spec, .mode = mode };
        const dev = fake.device();
        var cache = verdict_cache.VerdictCache.init(a);
        defer cache.deinit();
        var tuner = Tuner.init(a, dev, device_caps, &cache, 1);
        tuner.clock = .{ .ctx = &fake, .now_ns_fn = TestMetal.now };
        tuner.deadline_ns = std.time.ns_per_s;
        const compiled = try tuner.compile(spec, key);
        defer dev.destroyKernel(compiled.id);
        try testing.expect(fake.compiled > 1);
        try testing.expectEqual(fake.compiled - 1, fake.destroyed);
        if (mode == .faster) {
            try testing.expectEqual(@as(usize, 1), tuner.stats.measured);
            try testing.expectEqual(@as(usize, 0), tuner.stats.skipped);
            try testing.expect(!sameSchedule(spec, compiled.spec));
            try testing.expectEqual(@as(f64, 0.2), cache.get(key, device_caps.fingerprint).?.median_us);
            const before = fake.submits;
            var warm = Tuner.init(a, dev, device_caps, &cache, 0);
            const hit = try warm.compile(spec, key);
            defer dev.destroyKernel(hit.id);
            try testing.expectEqual(@as(usize, 1), warm.stats.hits);
            try testing.expect(sameSchedule(compiled.spec, hit.spec));
            try testing.expectEqual(before, fake.submits);
            var other_key = key;
            other_key.variant_hash += 1;
            const miss = try warm.compile(spec, other_key);
            defer dev.destroyKernel(miss.id);
            try testing.expect(sameSchedule(spec, miss.spec));
            try testing.expectEqual(@as(usize, 1), warm.stats.skipped);
        } else {
            try testing.expectEqual(@as(usize, @intFromBool(mode != .expires)), cache.count());
            try testing.expectEqual(@intFromBool(mode != .expires), tuner.stats.measured);
            try testing.expectEqual(@intFromBool(mode == .expires), tuner.stats.skipped);
            if (mode != .expires) try testing.expectEqual(baselineCandidate(key), cache.get(key, device_caps.fingerprint).?.candidate);
            try testing.expectEqual(fake.first.?, compiled.id);
        }
    }
}

test "Wave 2 live Metal compares odd-tail matvec and matmul schedules" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = testing.allocator;
    const dev = @import("hal/metal.zig").init(a, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    const device_caps = try dev.queryCaps();
    var tuner = Tuner.init(a, dev, device_caps, null, 10);
    var p: msl.Matmul = .{ .m = 13, .n = 59, .k = 69, .codec_id = .f16 };
    try p.epilogue.append(.{ .add_bias = 1 });
    try p.epilogue.append(.{ .add_residual = 2 });
    const specs = [_]msl.KernelSpec{ .{ .matvec_quant = .{ .n = 53, .k = 288, .codec_id = .gguf_q4_0 } }, .{ .matmul_tiled = p } };
    const keys = [_]schedule.ShapeKey{
        .{ .template = .matvec_quant, .n = 53, .k = 288, .rhs_codec_id = @backingInt(msl.CodecId.gguf_q4_0), .rhs_block_elems = 32, .rhs_block_bytes = 18 },
        .{ .template = .matmul_tiled, .m = 13, .n = 59, .k = 69, .rhs_codec_id = @backingInt(msl.CodecId.f16), .rhs_block_elems = 1, .rhs_block_bytes = 2 },
    };
    for (specs, keys) |spec, key| {
        const compiled = try tuner.compile(spec, key);
        dev.destroyKernel(compiled.id);
    }
    try testing.expectEqual(@as(usize, 2), tuner.stats.measured);
    try testing.expectEqual(@as(usize, 0), tuner.stats.skipped);
}

test "Metal K-GEMV checks packed metadata, odd row tails and fused epilogues" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = testing.allocator;
    const dev = @import("hal/metal.zig").init(a, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    const device_caps = try dev.queryCaps();
    if (device_caps.warp_size.value != 32) return error.SkipZigTest;
    var tuner = Tuner.init(a, dev, device_caps, null, 10);
    for ([_]msl.CodecId{ .gguf_q4_k, .gguf_q6_k }) |codec| {
        const geom = try msl.geometry(codec);
        var p: msl.Matvec = .{ .n = 37, .k = 768, .codec_id = codec };
        try p.epilogue.append(.{ .add_bias = 13 });
        try p.epilogue.append(.{ .mul_scale = 13 });
        try p.epilogue.append(.{ .add_residual = 11 });
        const spec: msl.KernelSpec = .{ .matvec_quant = p };
        const key: schedule.ShapeKey = .{
            .template = .matvec_quant,
            .n = p.n,
            .k = p.k,
            .rhs_codec_id = @backingInt(codec),
            .rhs_block_elems = geom.block_elems,
            .rhs_block_bytes = geom.block_bytes,
        };
        var fixture = try Fixture.init(&tuner, spec, key);
        defer fixture.deinit();
        for ([_]msl.Q4KLanes{ .strips, .block }) |lanes| {
            if (codec == .gguf_q6_k and lanes == .block) continue;
            const rows_to_test: []const u32 = if (codec == .gguf_q4_k) &.{ 1, 2, 4, 8 } else &.{ 1, 2, 4 };
            for (rows_to_test) |rows| {
                p.rows_per_wg = 2;
                p.q4k_lanes = lanes;
                const trial: msl.KernelSpec = .{ .matvec_quant = p };
                const d = try metalDispatchRows(trial, device_caps, rows);
                const source = try emitMetalKGemv(a, p, rows);
                defer a.free(source);
                const id = try dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = msl.entry_point } });
                defer dev.destroyKernel(id);
                _ = try fixture.bench(&tuner, .{ .id = id, .spec = trial, .launch = .{ .grid = d.groups, .block = d.local } });
                for (std.mem.bytesAsSlice(f32, fixture.reference), std.mem.bytesAsSlice(f32, fixture.readback)) |ref, got| {
                    try testing.expectApproxEqAbs(ref, got, 1e-5);
                }
            }
        }
    }
}

test "Metal K-GEMM dispatch keeps unsupported shapes, capabilities and epilogues generic" {
    var device_caps = testCaps(.metal);
    var spec: msl.KernelSpec = .{ .matmul_tiled = .{ .m = 8, .n = 37, .k = 768, .codec_id = .gguf_q6_k, .tile_m = 8, .tile_n = 16 } };
    try testing.expectEqual(msl.Dispatch{ .groups = .{ 3, 1, 1 }, .local = .{ 64, 1, 1 } }, (try metalKGemmDispatch(spec, device_caps)).?);
    device_caps.shared_mem_bytes.value = 8191;
    try testing.expectEqual(null, try metalKGemmDispatch(spec, device_caps));
    device_caps = testCaps(.metal);
    device_caps.supports_subgroups.value = false;
    try testing.expectEqual(null, try metalKGemmDispatch(spec, device_caps));
    device_caps = testCaps(.metal);
    spec.matmul_tiled.m = 7;
    try testing.expectEqual(null, try metalKGemmDispatch(spec, device_caps));
    spec.matmul_tiled.m = 8;
    try spec.matmul_tiled.epilogue.append(.{ .unary = .silu });
    try testing.expectEqual(null, try metalKGemmDispatch(spec, device_caps));
    try testing.expectEqual(try msl.dispatch(spec, 32), try metalDispatch(spec, device_caps));
}

test "Metal K-GEMM FP32 matrices match CPU for packed weights, tails and epilogues" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = testing.allocator;
    const dev = @import("hal/metal.zig").init(a, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    const device_caps = try dev.queryCaps();
    var tuner = Tuner.init(a, dev, device_caps, null, 10);
    for ([_]msl.CodecId{ .gguf_q4_k, .gguf_q6_k }) |codec| {
        const geom = try msl.geometry(codec);
        for ([_]u32{ 32, 37, 45 }) |n| {
            var p: msl.Matmul = .{ .m = 8, .n = n, .k = 768, .codec_id = codec, .tile_m = 8, .tile_n = 16 };
            if (n != 32) {
                try p.epilogue.append(.{ .add_bias = 13 });
                try p.epilogue.append(.{ .add_residual = 11 });
                try p.epilogue.append(.{ .mul_scale = 13 });
            }
            const spec: msl.KernelSpec = .{ .matmul_tiled = p };
            const key: schedule.ShapeKey = .{
                .template = .matmul_tiled,
                .m = p.m,
                .n = p.n,
                .k = p.k,
                .rhs_codec_id = @backingInt(codec),
                .rhs_block_elems = geom.block_elems,
                .rhs_block_bytes = geom.block_bytes,
            };
            var fixture = try Fixture.init(&tuner, spec, key);
            defer fixture.deinit();
            const compiled = try compileKernel(a, dev, device_caps, spec);
            defer dev.destroyKernel(compiled.id);
            try testing.expectEqual([3]u32{ metal_k_gemm_threads, 1, 1 }, compiled.launch.block);
            _ = try fixture.bench(&tuner, compiled);
            for (std.mem.bytesAsSlice(f32, fixture.reference), std.mem.bytesAsSlice(f32, fixture.readback)) |ref, got| {
                try testing.expectApproxEqAbs(ref, got, 1e-6);
            }
        }
    }
}

test "Metal paired Q4_K MMA stages handle partial tiles and a residual" {
    const a = testing.allocator;
    const dev = @import("hal/metal.zig").init(a, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    const c = try dev.queryCaps();
    if (!(try dev.cooperativeCaps()).allowsSimdgroupMma()) return error.SkipZigTest;
    var p: msl.Matmul = .{ .m = 63, .n = 67, .k = 256, .codec_id = .gguf_q4_k, .prefill = true, .use_mma = true };
    try p.epilogue.append(.{ .add_residual = 11 });
    const spec: msl.KernelSpec = .{ .matmul_tiled = p };
    const key: schedule.ShapeKey = .{
        .template = .matmul_tiled,
        .m = p.m,
        .n = p.n,
        .k = p.k,
        .rhs_codec_id = @backingInt(p.codec_id),
        .rhs_block_elems = 256,
        .rhs_block_bytes = 144,
    };
    const launch = metalWideGemmDispatch(spec, c) orelse return error.SkipZigTest;
    try testing.expectEqual([3]u32{ 3, 2, 1 }, launch.groups);
    const tuner = Tuner.init(a, dev, c, null, 10);
    var fixture = try Fixture.init(&tuner, spec, key);
    defer fixture.deinit();
    const item = try compileKernel(a, dev, c, spec);
    defer dev.destroyKernel(item.id);
    _ = try fixture.bench(&tuner, item);
    for (std.mem.bytesAsSlice(f32, fixture.reference), std.mem.bytesAsSlice(f32, fixture.readback)) |ref, got| {
        try testing.expectApproxEqAbs(ref, got, 4e-4);
    }
}

test "Metal SDPA selects supported long-context launch sizes" {
    var device_caps = testCaps(.metal);
    var spec: msl.KernelSpec = .{ .sdpa_decode = .{ .head_dim = 256, .q_heads = 8, .kv_heads = 2, .tokens = 1025 } };
    try testing.expectEqual(@as(?u32, 8), try metalSdpaGroups(spec, device_caps));
    device_caps.max_workgroup_threads.value = 128;
    try testing.expectEqual(@as(?u32, 4), try metalSdpaGroups(spec, device_caps));
    device_caps.shared_mem_bytes.value = 3000;
    try testing.expectEqual(@as(?u32, 2), try metalSdpaGroups(spec, device_caps));
    device_caps.shared_mem_bytes.value = 2000;
    try testing.expectEqual(null, try metalSdpaGroups(spec, device_caps));
    device_caps = testCaps(.metal);
    device_caps.warp_size.value = 64;
    try testing.expectEqual(null, try metalSdpaGroups(spec, device_caps));
    device_caps = testCaps(.metal);
    spec.sdpa_decode.visible = 127;
    try testing.expectEqual(null, try metalSdpaGroups(spec, device_caps));
    spec.sdpa_decode.position_slot = true;
    try testing.expectEqual(@as(?u32, 8), try metalSdpaGroups(spec, device_caps));
    spec.sdpa_decode.head_dim = 65;
    try testing.expectEqual(null, try metalSdpaGroups(spec, device_caps));
    spec.sdpa_decode.kv_heads = 0;
    try testing.expectError(error.InvalidShape, metalSdpaGroups(spec, device_caps));
}

test "Metal SDPA merges causal partitions and uses the live position and key count" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const a = testing.allocator;
    const dev = @import("hal/metal.zig").init(a, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    const device_caps = try dev.queryCaps();
    const cases: []const struct { p: msl.Sdpa, slot4: []const u32 } = &.{
        .{ .p = .{ .head_dim = 256, .q_heads = 8, .kv_heads = 2, .tokens = 1025, .position_slot = true }, .slot4 = &.{ 0, 15, 16, 97, 1024, 0xffffffff } },
        .{ .p = .{ .head_dim = 128, .q_heads = 3, .kv_heads = 1, .tokens = 4100, .position_slot = true }, .slot4 = &.{ 1, 2001, 4095, 4096, 0xffffffff } },
        .{ .p = .{ .head_dim = 128, .q_heads = 4, .kv_heads = 2, .tokens = 159, .visible = 137, .runtime_visible = true, .scale = -0.5 }, .slot4 = &.{ 0, 17, 137, 0xffffffff } },
        .{ .p = .{ .head_dim = 64, .q_heads = 2, .kv_heads = 1, .tokens = 131, .visible = 129 }, .slot4 = &.{0} },
    };
    var prng = std.Random.DefaultPrng.init(0x20_21_5d9a);
    for (cases) |case| {
        const p = case.p;
        const spec: msl.KernelSpec = .{ .sdpa_decode = p };
        const compiled = try compileKernel(a, dev, device_caps, spec);
        defer dev.destroyKernel(compiled.id);
        try testing.expect(compiled.launch.block[0] > metal_sdpa_lanes);
        const output_len = try spec.outputLen();
        const kv_len = p.tokens * p.kv_heads * p.head_dim;
        const q = try a.alloc(f32, output_len);
        defer a.free(q);
        const k = try a.alloc(f32, kv_len);
        defer a.free(k);
        const v = try a.alloc(f32, kv_len);
        defer a.free(v);
        for ([_][]f32{ q, k, v }) |data| for (data) |*x| {
            x.* = signedSample(prng.random());
        };
        const actual = try a.alloc(f32, output_len);
        defer a.free(actual);
        const expected = try a.alloc(f32, output_len);
        defer a.free(expected);
        const has_slot = p.position_slot or p.runtime_visible;
        const bytes = [_]usize{ actual.len * 4, q.len * 4, k.len * 4, v.len * 4, 4 };
        var ids: [bytes.len]hal.BufferId = undefined;
        var n: usize = 0;
        defer for (ids[0..n]) |id| dev.freeBuffer(id);
        for (bytes[0..if (has_slot) 5 else 4]) |size| {
            ids[n] = try dev.allocBuffer(size, .host_shared);
            n += 1;
        }
        for (ids[1..4], [_][]const f32{ q, k, v }) |id, data| try dev.upload(id, 0, std.mem.sliceAsBytes(data));
        for (case.slot4) |slot4| {
            if (has_slot) try dev.upload(ids[4], 0, std.mem.asBytes(&slot4));
            @memset(actual, std.math.nan(f32));
            try dev.upload(ids[0], 0, std.mem.sliceAsBytes(actual));
            _ = try dev.submitBatch(&.{.{ .kernel = compiled.id, .buffers = ids[0..n], .launch = compiled.launch }});
            try dev.download(ids[0], 0, std.mem.sliceAsBytes(actual));
            try cpu.run(spec, .{ .out = expected, .input = q, .rhs = k, .values = v, .visible = slot4, .indices = &.{slot4} });
            for (expected, actual) |x, y| try testing.expectApproxEqAbs(x, y, 0.0001);
        }
    }
}

test "Wave 2 validation rejects shape mismatch, absolute signed error and nonfinite output" {
    try testing.expect(validOutput(&.{ -0.5, 0.4 }, &.{ -0.505, 0.406 }));
    try testing.expect(!validOutput(&.{-0.5}, &.{0.5}));
    try testing.expect(!validOutput(&.{0}, &.{}));
    try testing.expect(!validOutput(&.{0}, &.{std.math.nan(f32)}));
    try testing.expect(!validOutput(&.{0}, &.{std.math.inf(f32)}));
    try testing.expect(!validOutput(&.{std.math.inf(f32)}, &.{std.math.inf(f32)}));
    const p: msl.KernelSpec = .{ .matmul_tiled = .{ .codec_id = .gguf_q4_k, .m = 3, .n = 7, .k = 256 } };
    const key: schedule.ShapeKey = .{ .template = .matmul_tiled, .m = 3, .n = 7, .k = 256, .rhs_codec_id = @backingInt(msl.CodecId.gguf_q4_k), .rhs_block_elems = 256, .rhs_block_bytes = 144 };
    try testing.expect(matchesShape(p, key));
    var wrong = key;
    wrong.n += 1;
    try testing.expect(!matchesShape(p, wrong));
    wrong = key;
    wrong.rhs_block_bytes += 1;
    try testing.expect(!matchesShape(p, wrong));
    var rng = std.Random.DefaultPrng.init(42);
    for ([_]msl.CodecId{ .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k }) |codec| {
        var bytes: [1024]u8 = undefined;
        const row = bytes[0..try (try msl.geometry(codec)).rowBytes(256)];
        try fillWeights(row, codec, 256, rng.random());
        var decoded: [256]f32 = undefined;
        try cpu.decodeRow(codec, row, &decoded);
        var sign_choices: [2]bool = @splat(false);
        for (decoded) |x| {
            try testing.expect(std.math.isFinite(x) and @abs(x) < 0.07);
            if (x != 0) sign_choices[@intFromBool(x < 0)] = true;
        }
        try testing.expect(sign_choices[0] and sign_choices[1]);
    }
}

// Vulkan long-context decode: one workgroup per Q head, one online-softmax
// state per subgroup, and four coalesced K/V rows per subgroup tile. Scratch
// holds only the partial (max, denominator, weighted V) states, not logits.
// This keeps the normal descriptor/push ABI and requires no extra dispatch.
const VulkanSdpaPlan = struct {
    width: u32,
    threads: u32,
    const tile = 4;

    fn partitions(p: VulkanSdpaPlan) u32 {
        return p.threads / p.width;
    }

    fn dispatch(p: VulkanSdpaPlan, shape: msl.Sdpa) msl.Dispatch {
        // Both X/Y stay inside Vulkan 1.1's guaranteed local axis limits.
        return .{ .groups = .{ shape.q_heads, 1, 1 }, .local = .{ 128, p.threads / 128, 1 } };
    }
};

fn vulkanSdpaPlan(spec: msl.KernelSpec, c: caps.DeviceCaps) ?VulkanSdpaPlan {
    if (spec != .sdpa_decode or !c.supports_subgroups.value) return null;
    const p = spec.sdpa_decode;
    const width = c.warp_size.value;
    if (p.keyCount() < 32 or p.q_heads > 65535 or p.valueWidth() != p.head_dim or (width != 32 and width != 64) or
        p.head_dim < width or p.head_dim > 256 or p.head_dim % width != 0) return null;
    for ([_]u32{ 256, 128 }) |threads| {
        if (threads > 128 and p.keyCount() < 512) continue;
        if (threads <= c.max_workgroup_threads.value and
            (threads / width) * (p.head_dim + 2) * @sizeOf(f32) <= c.shared_mem_bytes.value)
            return .{ .width = width, .threads = threads };
    }
    return null;
}

// Small, private SPIR-V 1.3 emitter used by the Vulkan specializations.
// The generic builder's instruction and structured-control helpers are
// private to core/codegen/spirv.zig.
const SdpaSpv = struct {
    const Id = u32;
    const Op = enum(u16) {
        ext_import = 11,
        ext_inst = 12,
        memory_model = 14,
        entry_point = 15,
        execution_mode = 16,
        capability = 17,
        type_void = 19,
        type_bool = 20,
        type_int = 21,
        type_float = 22,
        type_vector = 23,
        type_array = 28,
        type_runtime_array = 29,
        type_struct = 30,
        type_pointer = 32,
        type_function = 33,
        constant = 43,
        function = 54,
        function_end = 56,
        variable = 59,
        load = 61,
        store = 62,
        access_chain = 65,
        decorate = 71,
        member_decorate = 72,
        construct = 80,
        extract = 81,
        copy = 83,
        convert_f_to_u = 109,
        convert_u_to_f = 112,
        bitcast = 124,
        iadd = 128,
        fadd = 129,
        isub = 130,
        fsub = 131,
        imul = 132,
        fmul = 133,
        udiv = 134,
        fdiv = 136,
        umod = 137,
        vector_times_scalar = 142,
        dot = 148,
        is_nan = 156,
        logical_or = 166,
        logical_and = 167,
        logical_not = 168,
        select = 169,
        equal = 170,
        not_equal = 171,
        ult = 176,
        ford_equal = 180,
        funord_not_equal = 183,
        ford_greater = 186,
        shr = 194,
        shl = 196,
        bit_or = 197,
        bit_xor = 198,
        bit_and = 199,
        extract_u_bits = 203,
        barrier = 224,
        phi = 245,
        loop_merge = 246,
        selection_merge = 247,
        label = 248,
        branch = 249,
        branch_if = 250,
        switch_branch = 251,
        ret = 253,
        subgroup_fadd = 350,
    };
    const Ext = enum(u32) { exp = 27, inverse_sqrt = 32, max = 40, fma = 50, pack_half2 = 58, unpack_half2 = 62 };
    const Section = enum { preamble, annotations, types, code };
    const Storage = enum(u32) { input = 1, workgroup = 4, function = 7, push = 9, buffer = 12 };
    const Array = struct { id: Id, scalar: Id, ptr: Id, storage: Storage };
    const Loop = struct { header: Id, step: Id, end: Id, i: Id, next: Id };
    const Carry = struct { value: Id, next: Id };

    a: Alloc,
    streams: [4]std.ArrayList(u32) = @splat(.empty),
    constants: std.AutoHashMapUnmanaged(u64, Id) = .empty,
    pointers: std.AutoHashMapUnmanaged(u64, Id) = .empty,
    bound: Id = 1,
    block: Id = undefined,
    u32_t: Id = undefined,
    f32_t: Id = undefined,
    bool_t: Id = undefined,
    ext: Id = undefined,

    fn deinit(b: *SdpaSpv) void {
        for (&b.streams) |*s| s.deinit(b.a);
        b.constants.deinit(b.a);
        b.pointers.deinit(b.a);
    }
    fn id(b: *SdpaSpv) Id {
        defer b.bound += 1;
        return b.bound;
    }
    fn ins(b: *SdpaSpv, section: Section, op: Op, leading: []const u32, trailing: []const u32) !void {
        const s = &b.streams[@backingInt(section)];
        const count: u32 = @intCast(1 + leading.len + trailing.len);
        try s.ensureUnusedCapacity(b.a, count);
        s.appendAssumeCapacity((count << 16) | @backingInt(op));
        s.appendSliceAssumeCapacity(leading);
        s.appendSliceAssumeCapacity(trailing);
    }
    fn stringWords(comptime text: []const u8) [text.len / 4 + 1]u32 {
        var words: [text.len / 4 + 1]u32 = @splat(0);
        for (text, 0..) |byte, i| words[i / 4] |= @as(u32, byte) << @as(u5, @intCast(8 * (i % 4)));
        return words;
    }
    fn code(b: *SdpaSpv, op: Op, args: []const Id) !void {
        try b.ins(.code, op, args, &.{});
    }
    fn typ(b: *SdpaSpv, op: Op, args: []const u32) !Id {
        const r = b.id();
        try b.ins(.types, op, &.{r}, args);
        return r;
    }
    fn result(b: *SdpaSpv, op: Op, ty: Id, args: []const u32) !Id {
        const r = b.id();
        try b.ins(.code, op, &.{ ty, r }, args);
        return r;
    }
    fn constant(b: *SdpaSpv, ty: Id, bits: u32) !Id {
        const c = try b.constants.getOrPut(b.a, (@as(u64, ty) << 32) | bits);
        if (!c.found_existing) {
            c.value_ptr.* = b.id();
            try b.ins(.types, .constant, &.{ ty, c.value_ptr.*, bits }, &.{});
        }
        return c.value_ptr.*;
    }
    fn u(b: *SdpaSpv, bits: u32) !Id {
        return b.constant(b.u32_t, bits);
    }
    fn f(b: *SdpaSpv, value: f32) !Id {
        return b.constant(b.f32_t, @bitCast(value));
    }
    fn pointer(b: *SdpaSpv, storage: Storage, ty: Id) !Id {
        const p = try b.pointers.getOrPut(b.a, (@as(u64, @backingInt(storage)) << 32) | ty);
        if (!p.found_existing) p.value_ptr.* = try b.typ(.type_pointer, &.{ @backingInt(storage), ty });
        return p.value_ptr.*;
    }
    fn variable(b: *SdpaSpv, storage: Storage, ty: Id) !Id {
        const ptr = try b.pointer(storage, ty);
        const v = b.id();
        try b.ins(.types, .variable, &.{ ptr, v, @backingInt(storage) }, &.{});
        return v;
    }
    fn decorate(b: *SdpaSpv, target: Id, decoration: u32, args: []const u32) !void {
        try b.ins(.annotations, .decorate, &.{ target, decoration }, args);
    }
    fn builtinVar(b: *SdpaSpv, ty: Id, builtin_num: u32) !Id {
        const v = try b.variable(.input, ty);
        try b.decorate(v, 11, &.{builtin_num}); // BuiltIn
        return v;
    }
    fn blockType(b: *SdpaSpv, member: Id) !Id {
        const ty = try b.typ(.type_struct, &.{member});
        try b.decorate(ty, 2, &.{}); // Block
        try b.ins(.annotations, .member_decorate, &.{ ty, 0, 35, 0 }, &.{}); // Offset
        return ty;
    }
    fn buffer(b: *SdpaSpv, scalar: Id, binding: u32) !Array {
        return b.storageBuffer(scalar, binding, binding == 0);
    }
    fn storageBuffer(b: *SdpaSpv, scalar: Id, binding: u32, writable: bool) !Array {
        const arr = try b.typ(.type_runtime_array, &.{scalar});
        try b.decorate(arr, 6, &.{4}); // ArrayStride
        const v = try b.variable(.buffer, try b.blockType(arr));
        if (!writable) try b.decorate(v, 24, &.{}); // NonWritable
        try b.decorate(v, 33, &.{binding});
        try b.decorate(v, 34, &.{0});
        return .{ .id = v, .scalar = scalar, .ptr = try b.pointer(.buffer, scalar), .storage = .buffer };
    }
    fn shared(b: *SdpaSpv, len: u32) !Array {
        const arr = try b.typ(.type_array, &.{ b.f32_t, try b.u(len) });
        return .{ .id = try b.variable(.workgroup, arr), .scalar = b.f32_t, .ptr = try b.pointer(.workgroup, b.f32_t), .storage = .workgroup };
    }
    fn pushU32(b: *SdpaSpv) !Id {
        const v = try b.variable(.push, try b.blockType(b.u32_t));
        const ptr = try b.result(.access_chain, try b.pointer(.push, b.u32_t), &.{ v, try b.u(0) });
        return b.result(.load, b.u32_t, &.{ptr});
    }
    fn address(b: *SdpaSpv, array: Array, index: Id) !Id {
        return if (array.storage == .buffer)
            b.result(.access_chain, array.ptr, &.{ array.id, try b.u(0), index })
        else
            b.result(.access_chain, array.ptr, &.{ array.id, index });
    }
    fn read(b: *SdpaSpv, array: Array, index: Id) !Id {
        return b.result(.load, array.scalar, &.{try b.address(array, index)});
    }
    fn write(b: *SdpaSpv, array: Array, index: Id, value: Id) !void {
        try b.code(.store, &.{ try b.address(array, index), value });
    }
    fn ui(b: *SdpaSpv, op: Op, x: Id, y: Id) !Id {
        return b.result(op, b.u32_t, &.{ x, y });
    }
    fn imm(b: *SdpaSpv, op: Op, x: Id, y: u32) !Id {
        return b.ui(op, x, try b.u(y));
    }
    fn fp(b: *SdpaSpv, op: Op, x: Id, y: Id) !Id {
        return b.result(op, b.f32_t, &.{ x, y });
    }
    fn xf(b: *SdpaSpv, op: Ext, args: []const Id) !Id {
        const r = b.id();
        try b.ins(.code, .ext_inst, &.{ b.f32_t, r, b.ext, @backingInt(op) }, args);
        return r;
    }
    fn cmp(b: *SdpaSpv, op: Op, x: Id, y: Id) !Id {
        return b.result(op, b.bool_t, &.{ x, y });
    }
    fn select(b: *SdpaSpv, ty: Id, cond: Id, yes: Id, no: Id) !Id {
        return b.result(.select, ty, &.{ cond, yes, no });
    }
    fn minU(b: *SdpaSpv, x: Id, y: Id) !Id {
        return b.select(b.u32_t, try b.cmp(.ult, x, y), x, y);
    }
    fn label(b: *SdpaSpv, target: Id) !void {
        try b.code(.label, &.{target});
        b.block = target;
    }
    fn ifBegin(b: *SdpaSpv, cond: Id) !Id {
        const body = b.id();
        const end = b.id();
        try b.code(.selection_merge, &.{ end, 0 });
        try b.code(.branch_if, &.{ cond, body, end });
        try b.label(body);
        return end;
    }
    fn ifEnd(b: *SdpaSpv, end: Id) !void {
        try b.code(.branch, &.{end});
        try b.label(end);
    }
    fn loopBegin(b: *SdpaSpv, start: Id, limit: Id, initial: []const Id, carry: []Carry) !Loop {
        const pre = b.block;
        const l: Loop = .{ .header = b.id(), .step = b.id(), .end = b.id(), .i = b.id(), .next = b.id() };
        const body = b.id();
        try b.code(.branch, &.{l.header});
        try b.label(l.header);
        try b.code(.phi, &.{ b.u32_t, l.i, start, pre, l.next, l.step });
        for (initial, carry) |init, *v| {
            v.* = .{ .value = b.id(), .next = b.id() };
            try b.code(.phi, &.{ b.f32_t, v.value, init, pre, v.next, l.step });
        }
        const more = try b.cmp(.ult, l.i, limit);
        try b.code(.loop_merge, &.{ l.end, l.step, 0 });
        try b.code(.branch_if, &.{ more, body, l.end });
        try b.label(body);
        return l;
    }
    fn loopEnd(b: *SdpaSpv, l: Loop, stride: u32, carry: []const Carry, next: []const Id) !void {
        try b.code(.branch, &.{l.step});
        try b.label(l.step);
        try b.code(.iadd, &.{ b.u32_t, l.next, l.i, try b.u(stride) });
        for (carry, next) |v, n| try b.code(.copy, &.{ b.f32_t, v.next, n });
        try b.code(.branch, &.{l.header});
        try b.label(l.end);
    }
    fn finish(b: *SdpaSpv) ![]u32 {
        try b.code(.ret, &.{});
        try b.code(.function_end, &.{});
        var len: usize = 5;
        for (b.streams) |s| len += s.items.len;
        const words = try b.a.alloc(u32, len);
        words[0..5].* = .{ 0x07230203, 0x00010300, 0, b.bound, 0 };
        var cursor: usize = 5;
        for (b.streams) |s| {
            @memcpy(words[cursor..][0..s.items.len], s.items);
            cursor += s.items.len;
        }
        return words;
    }
};

const SdpaShader = struct {
    out: SdpaSpv.Array,
    q: SdpaSpv.Array,
    k: SdpaSpv.Array,
    v: SdpaSpv.Array,
    keys: SdpaSpv.Id,
    qb: SdpaSpv.Id,
    ob: SdpaSpv.Id,
    kvb: SdpaSpv.Id,
    p: msl.Sdpa,
    vk_half_pair: SdpaSpv.Id = undefined,
    spill: ?struct { begin: SdpaSpv.Id, dst: SdpaSpv.Id } = null,

    fn partition(s: SdpaShader, b: *SdpaSpv, head: SdpaSpv.Id, split: SdpaSpv.Id, splits: u32) !SdpaShader {
        const tile = VulkanSdpaPlan.tile;
        const balanced = try b.imm(.imul, try b.imm(.udiv, try b.imm(.iadd, s.keys, splits * tile - 1), splits * tile), tile);
        const min_span = try b.u(32);
        const span = try b.select(b.u32_t, try b.cmp(.ult, balanced, min_span), min_span, balanced);
        const begin = try b.ui(.imul, split, span);
        var result = s;
        result.keys = try b.minU(s.keys, try b.ui(.iadd, begin, span));
        const pair = try b.ui(.iadd, try b.imm(.imul, head, splits), split);
        result.spill = .{ .begin = begin, .dst = try b.imm(.imul, pair, s.p.head_dim + 2) };
        return result;
    }

    fn readKv(s: SdpaShader, b: *SdpaSpv, buffer: SdpaSpv.Array, index: SdpaSpv.Id) !SdpaSpv.Id {
        if (s.p.kv_dtype == .f32) return b.read(buffer, index);
        const word = try b.read(buffer, try b.imm(.shr, index, 1));
        const shift = try b.imm(.shl, try b.imm(.bit_and, index, 1), 4);
        const bits = try b.ui(.shr, word, shift);
        if (s.p.kv_dtype == .bf16) return b.result(.bitcast, b.f32_t, &.{try b.imm(.shl, bits, 16)});
        const half2 = try b.result(.ext_inst, s.vk_half_pair, &.{ b.ext, @backingInt(SdpaSpv.Ext.unpack_half2), bits });
        return b.result(.extract, b.f32_t, &.{ half2, 0 });
    }

    fn readKvPair(s: SdpaShader, b: *SdpaSpv, buffer: SdpaSpv.Array, even_index: SdpaSpv.Id) ![2]SdpaSpv.Id {
        const word = try b.read(buffer, try b.imm(.shr, even_index, 1));
        const pair = try b.result(.ext_inst, s.vk_half_pair, &.{ b.ext, @backingInt(SdpaSpv.Ext.unpack_half2), word });
        return .{ try b.result(.extract, b.f32_t, &.{ pair, 0 }), try b.result(.extract, b.f32_t, &.{ pair, 1 }) };
    }

    fn tokenBase(s: SdpaShader, b: *SdpaSpv, token: SdpaSpv.Id) !SdpaSpv.Id {
        return b.ui(.iadd, s.kvb, try b.imm(.imul, token, s.p.kv_heads * s.p.head_dim));
    }

    fn fast(s: SdpaShader, b: *SdpaSpv, plan: VulkanSdpaPlan, lane: SdpaSpv.Id, subgroup: SdpaSpv.Id, local: SdpaSpv.Id) !void {
        const tile = VulkanSdpaPlan.tile;
        const partitions = plan.partitions();
        const dim = s.p.head_dim;
        const chunks = dim / plan.width;
        const zero = try b.f(0);
        const neg_inf = try b.f(-std.math.inf(f32));
        const aliased_tail = s.p.position_slot or s.p.runtime_visible or s.p.sliding_window != 0 or s.p.keyCount() % tile != 0;

        // Match the physical half2 words in the long-context partial pass.
        // Four adjacent components need only two reads and two unpacks.
        // Keep the existing lane/reduction order in short decode and prefill.
        const paired = s.spill != null and s.p.kv_dtype == .f16 and chunks % 2 == 0;
        const lane_base = if (paired) try b.imm(.imul, lane, 2) else lane;
        var lane_dims: [8]SdpaSpv.Id = undefined;
        var query: [8]SdpaSpv.Id = undefined;
        for (lane_dims[0..chunks], query[0..chunks], 0..) |*d, *q, j| {
            const ix: u32 = @intCast(j);
            const offset = if (paired) ix / 2 * plan.width * 2 + ix % 2 else ix * plan.width;
            d.* = try b.imm(.iadd, lane_base, offset);
            q.* = try b.read(s.q, try b.ui(.iadd, s.qb, d.*));
        }

        // The condition is subgroup-uniform: all lanes contribute to each dot.
        // Interleave the tiles so a short runtime prefix activates its first
        // few subgroups without walking or touching the masked tail of K/V.
        var state: [2 + 8]SdpaSpv.Carry = undefined;
        var initial: [state.len]SdpaSpv.Id = @splat(zero);
        initial[0] = neg_inf;
        const active = state[0 .. 2 + chunks];
        const start = if (s.spill) |part| part.begin else try b.imm(.imul, subgroup, tile);
        const tiles = try b.loopBegin(start, s.keys, initial[0..active.len], active);
        var bases: [tile]SdpaSpv.Id = undefined;
        var scores: [tile]SdpaSpv.Id = undefined;
        var masks: [tile]?SdpaSpv.Id = @splat(null);
        var top = state[0].value;
        for (&bases, &scores, &masks, 0..) |*base, *score, *mask, r_usize| {
            const r: u32 = @intCast(r_usize);
            const token = try b.imm(.iadd, tiles.i, r);
            mask.* = if (aliased_tail and r != 0) try b.cmp(.ult, token, s.keys) else null;
            // Clamp the load, not just its contribution, to avoid reading
            // past the actual storage or beyond the initialized visible cache.
            const safe = if (mask.*) |valid| try b.select(b.u32_t, valid, token, tiles.i) else token;
            base.* = try s.tokenBase(b, safe);
            var dot = zero;
            var j: usize = 0;
            while (j < chunks) : (j += if (paired) @as(usize, 2) else 1) {
                const at = try b.ui(.iadd, base.*, lane_dims[j]);
                if (paired) {
                    const pair = try s.readKvPair(b, s.k, at);
                    dot = try b.xf(.fma, &.{ query[j], pair[0], dot });
                    dot = try b.xf(.fma, &.{ query[j + 1], pair[1], dot });
                } else dot = try b.xf(.fma, &.{ query[j], try s.readKv(b, s.k, at), dot });
            }
            const sum = try b.result(.subgroup_fadd, b.f32_t, &.{ try b.u(3), 0, dot }); // Subgroup, Reduce
            score.* = try b.fp(.fmul, sum, try b.f(s.p.factor()));
            const updated = try b.xf(.max, &.{ top, score.* });
            top = if (mask.*) |valid| try b.select(b.f32_t, valid, updated, top) else updated;
        }
        const old = try b.xf(.exp, &.{try b.fp(.fsub, state[0].value, top)});
        var weights: [tile]SdpaSpv.Id = undefined;
        var total = zero;
        for (scores, masks, &weights) |score, mask, *w| {
            const weight = try b.xf(.exp, &.{try b.fp(.fsub, score, top)});
            // Mask the weight directly. Driver fast math must not turn a
            // masked score's exp(-inf) into a non-zero contribution.
            w.* = if (mask) |valid| try b.select(b.f32_t, valid, weight, zero) else weight;
            total = try b.fp(.fadd, total, w.*);
        }
        var next: [state.len]SdpaSpv.Id = undefined;
        next[0] = top;
        next[1] = try b.xf(.fma, &.{ state[1].value, old, total });
        var j: usize = 0;
        while (j < chunks) : (j += if (paired) @as(usize, 2) else 1) {
            var lo = try b.fp(.fmul, old, active[2 + j].value);
            var hi = if (paired) try b.fp(.fmul, old, active[3 + j].value) else undefined;
            for (bases, weights) |base, w| {
                const at = try b.ui(.iadd, base, lane_dims[j]);
                if (paired) {
                    const pair = try s.readKvPair(b, s.v, at);
                    lo = try b.xf(.fma, &.{ w, pair[0], lo });
                    hi = try b.xf(.fma, &.{ w, pair[1], hi });
                } else lo = try b.xf(.fma, &.{ w, try s.readKv(b, s.v, at), lo });
            }
            next[2 + j] = lo;
            if (paired) next[3 + j] = hi;
        }
        try b.loopEnd(tiles, if (s.spill == null) partitions * tile else tile, active, next[0..active.len]);
        if (s.spill) |part| {
            for (lane_dims[0..chunks], active[2..]) |d, acc|
                try b.write(s.out, try b.ui(.iadd, part.dst, d), acc.value);
            const leader = try b.ifBegin(try b.cmp(.equal, lane, try b.u(0)));
            try b.write(s.out, try b.imm(.iadd, part.dst, dim), state[0].value);
            try b.write(s.out, try b.imm(.iadd, part.dst, dim + 1), state[1].value);
            try b.ifEnd(leader);
            return;
        }

        // Publish the independent states, then merge with a second max shift.
        // Only one workgroup barrier, irrespective of context length.
        const scratch = try b.shared(partitions * (dim + 2));
        const values = try b.imm(.imul, subgroup, dim);
        for (lane_dims[0..chunks], active[2..]) |d, acc|
            try b.write(scratch, try b.ui(.iadd, values, d), acc.value);
        const leader = try b.ifBegin(try b.cmp(.equal, lane, try b.u(0)));
        try b.write(scratch, try b.imm(.iadd, subgroup, partitions * dim), state[0].value);
        try b.write(scratch, try b.imm(.iadd, subgroup, partitions * (dim + 1)), state[1].value);
        try b.ifEnd(leader);
        const workgroup = try b.u(2);
        try b.code(.barrier, &.{ workgroup, workgroup, try b.u(0x108) }); // AcquireRelease | WorkgroupMemory

        const output = try b.loopBegin(local, try b.u(dim), &.{}, &.{});
        var tops: [8]SdpaSpv.Id = undefined;
        var max_score = neg_inf;
        for (tops[0..partitions], 0..) |*t, part| {
            t.* = try b.read(scratch, try b.u(partitions * dim + @as(u32, @intCast(part))));
            max_score = try b.xf(.max, &.{ max_score, t.* });
        }
        // Empty partitions have top=-inf and contribute 0. For a completely
        // empty runtime prefix use 0 for the shared maximum to avoid -inf-(-inf).
        const empty = try b.cmp(.equal, s.keys, try b.u(0));
        if (s.p.runtime_visible) max_score = try b.select(b.f32_t, empty, zero, max_score);
        var den = zero;
        var acc = zero;
        for (tops[0..partitions], 0..) |t, part_usize| {
            const part: u32 = @intCast(part_usize);
            const w = try b.xf(.exp, &.{try b.fp(.fsub, t, max_score)});
            const partial_den = try b.read(scratch, try b.u(partitions * (dim + 1) + part));
            const partial = try b.read(scratch, try b.imm(.iadd, output.i, part * dim));
            den = try b.xf(.fma, &.{ w, partial_den, den });
            acc = try b.xf(.fma, &.{ w, partial, acc });
        }
        if (s.p.runtime_visible) den = try b.select(b.f32_t, empty, try b.f(1), den);
        try b.write(s.out, try b.ui(.iadd, s.ob, output.i), try b.fp(.fdiv, acc, den));
        try b.loopEnd(output, plan.threads, &.{}, &.{});
    }

    // Vulkan 1.1 does not guarantee full subgroups. The uniform subgroup
    // count proves full participation by cardinality on the fast path (this
    // pipeline uses fixed subgroup size). If not, use the scalar recurrence.
    fn scalar(s: SdpaShader, b: *SdpaSpv) !void {
        const first = try b.u(0);
        const f0 = try b.f(0);
        const dim = try b.u(s.p.head_dim);
        const dst_base = if (s.spill) |part| part.dst else s.ob;
        const clear = try b.loopBegin(first, dim, &.{}, &.{});
        try b.write(s.out, try b.ui(.iadd, dst_base, clear.i), f0);
        try b.loopEnd(clear, 1, &.{}, &.{});
        var state: [2]SdpaSpv.Carry = undefined;
        const begin = if (s.spill) |part| part.begin else first;
        const keys = try b.loopBegin(begin, s.keys, &.{ try b.f(-std.math.inf(f32)), f0 }, &state);
        const base = try s.tokenBase(b, keys.i);
        var dot: [1]SdpaSpv.Carry = undefined;
        const d = try b.loopBegin(first, dim, &.{f0}, &dot);
        const q = try b.read(s.q, try b.ui(.iadd, s.qb, d.i));
        const k = try s.readKv(b, s.k, try b.ui(.iadd, base, d.i));
        try b.loopEnd(d, 1, &dot, &.{try b.xf(.fma, &.{ q, k, dot[0].value })});
        const score = try b.fp(.fmul, dot[0].value, try b.f(s.p.factor()));
        const top = try b.xf(.max, &.{ state[0].value, score });
        const old = try b.xf(.exp, &.{try b.fp(.fsub, state[0].value, top)});
        const w = try b.xf(.exp, &.{try b.fp(.fsub, score, top)});
        const accum = try b.loopBegin(first, dim, &.{}, &.{});
        const dst = try b.ui(.iadd, dst_base, accum.i);
        const a = try b.fp(.fmul, old, try b.read(s.out, dst));
        const v = try s.readKv(b, s.v, try b.ui(.iadd, base, accum.i));
        try b.write(s.out, dst, try b.xf(.fma, &.{ w, v, a }));
        try b.loopEnd(accum, 1, &.{}, &.{});
        try b.loopEnd(keys, 1, &state, &.{ top, try b.xf(.fma, &.{ state[1].value, old, w }) });
        if (s.spill) |part| {
            try b.write(s.out, try b.imm(.iadd, part.dst, s.p.head_dim), state[0].value);
            try b.write(s.out, try b.imm(.iadd, part.dst, s.p.head_dim + 1), state[1].value);
            return;
        }
        const normalize = try b.loopBegin(first, dim, &.{}, &.{});
        const elem = try b.ui(.iadd, s.ob, normalize.i);
        const den = if (s.p.runtime_visible)
            try b.select(b.f32_t, try b.cmp(.equal, s.keys, first), try b.f(1), state[1].value)
        else
            state[1].value;
        try b.write(s.out, elem, try b.fp(.fdiv, try b.read(s.out, elem), den));
        try b.loopEnd(normalize, 1, &.{}, &.{});
    }
};

fn vulkanSdpaWords(a: Alloc, p: msl.Sdpa, plan: VulkanSdpaPlan) ![]u32 {
    return vulkanSdpaWordsSplit(a, p, plan, 1);
}

fn vulkanSdpaWordsSplit(a: Alloc, p: msl.Sdpa, plan: VulkanSdpaPlan, workgroups: u32) ![]u32 {
    return vulkanSdpaWordsBatch(a, p, plan, workgroups, null);
}

fn vulkanSdpaWordsBatch(a: Alloc, p: msl.Sdpa, plan: VulkanSdpaPlan, workgroups: u32, batch: ?PrefillQueries) ![]u32 {
    const partitions = plan.partitions();
    const splits = workgroups * partitions;
    var b: SdpaSpv = .{ .a = a };
    defer b.deinit();
    for ([_]u32{ 1, 61, 63 }) |cap| try b.ins(.preamble, .capability, &.{cap}, &.{}); // Shader, GroupNonUniform, GroupNonUniformArithmetic
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &SdpaSpv.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{}); // Logical GLSL450
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const group_var = try b.builtinVar(vec3_t, 26); // WorkgroupId
    const local_var = try b.builtinVar(b.u32_t, 29); // LocalInvocationIndex
    const count_var = try b.builtinVar(b.u32_t, 38); // NumSubgroups
    const sg_var = try b.builtinVar(b.u32_t, 40); // SubgroupId
    const lane_var = try b.builtinVar(b.u32_t, 41); // SubgroupLocalInvocationId
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ SdpaSpv.stringWords(spirv.entry_point)), &.{ group_var, local_var, count_var, sg_var, lane_var });
    try b.ins(.preamble, .execution_mode, &.{ main, 17 }, &plan.dispatch(p).local);
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());
    const workgroup = try b.result(.load, vec3_t, &.{group_var});
    const head = try b.result(.extract, b.u32_t, &.{ workgroup, 0 });
    const y = if (workgroups > 1 or batch != null) try b.result(.extract, b.u32_t, &.{ workgroup, 1 }) else undefined;
    const first_split = if (workgroups > 1) try b.imm(.imul, y, partitions) else undefined;
    const local = try b.result(.load, b.u32_t, &.{local_var});
    const count = try b.result(.load, b.u32_t, &.{count_var});
    const subgroup = try b.result(.load, b.u32_t, &.{sg_var});
    const lane = try b.result(.load, b.u32_t, &.{lane_var});
    const prefix = if (p.position_slot) keys: {
        const at = if (batch) |batched| try b.imm(.imul, y, batched.position) else try b.u(0);
        const pos = try b.read(try b.buffer(b.u32_t, 4), at);
        break :keys try b.imm(.iadd, try b.minU(pos, try b.u(p.tokens - 1)), 1);
    } else if (p.runtime_visible)
        try b.minU(try b.pushU32(), try b.u(p.keyCount()))
    else
        try b.u(p.keyCount());
    const keys = if (p.sliding_window == 0) prefix else try b.minU(prefix, try b.u(p.sliding_window));
    const first = try b.ui(.isub, prefix, keys);
    const kv_head = try b.imm(.udiv, head, p.q_heads / p.kv_heads);
    const first_row = try b.ui(.iadd, try b.imm(.imul, first, p.kv_heads), kv_head);
    const kv_t = if (p.kv_dtype == .f32) b.f32_t else b.u32_t;
    const base = try b.imm(.imul, head, p.head_dim);
    const shader: SdpaShader = .{
        .p = p,
        .vk_half_pair = if (p.kv_dtype == .f16) try b.typ(.type_vector, &.{ b.f32_t, 2 }) else undefined,
        .out = try b.buffer(b.f32_t, 0),
        .q = try b.buffer(b.f32_t, 1),
        .k = try b.buffer(kv_t, 2),
        .v = try b.buffer(kv_t, 3),
        .keys = keys,
        .qb = if (batch) |batched| try b.ui(.iadd, base, try b.imm(.imul, y, batched.query)) else base,
        .ob = if (batch) |batched| try b.ui(.iadd, base, try b.imm(.imul, y, batched.out)) else base,
        .kvb = try b.imm(.imul, first_row, p.head_dim),
    };
    const full = try b.ifBegin(try b.cmp(.equal, count, try b.u(partitions)));
    const fast = if (workgroups > 1) try shader.partition(&b, head, try b.ui(.iadd, first_split, subgroup), splits) else shader;
    try fast.fast(&b, plan, lane, subgroup, local);
    try b.ifEnd(full);
    const partial = try b.ifBegin(try b.cmp(
        .logical_and,
        try b.cmp(.equal, local, try b.u(0)),
        try b.cmp(.not_equal, count, try b.u(partitions)),
    ));
    if (workgroups > 1) {
        const loop = try b.loopBegin(try b.u(0), try b.u(partitions), &.{}, &.{});
        const slow = try shader.partition(&b, head, try b.ui(.iadd, first_split, loop.i), splits);
        try slow.scalar(&b);
        try b.loopEnd(loop, 1, &.{}, &.{});
    } else try shader.scalar(&b);
    try b.ifEnd(partial);
    return b.finish();
}

fn vulkanAttentionCombineWords(a: Alloc, p: msl.Attention, local: u32) ![]u32 {
    var b: SdpaSpv = .{ .a = a };
    defer b.deinit();
    try b.ins(.preamble, .capability, &.{1}, &.{});
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &SdpaSpv.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{});
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const group_var = try b.builtinVar(vec3_t, 26);
    const local_var = try b.builtinVar(b.u32_t, 29);
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ SdpaSpv.stringWords(spirv.entry_point)), &.{ group_var, local_var });
    try b.ins(.preamble, .execution_mode, &.{ main, 17, local, 1, 1 }, &.{});
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());
    const qh = try b.result(.extract, b.u32_t, &.{ try b.result(.load, vec3_t, &.{group_var}), 0 });
    const lane = try b.result(.load, b.u32_t, &.{local_var});
    const out = try b.buffer(b.f32_t, 0);
    const parts = try b.buffer(b.f32_t, 1);
    const tile = try b.shared(p.splits * 2 + 1);
    const zero = try b.f(0);
    const neg_inf = try b.f(-std.math.inf(f32));
    const stride = p.head_dim + 2;
    const base = try b.imm(.imul, qh, p.splits * stride);
    const part = try b.ui(.iadd, base, try b.imm(.imul, lane, stride));
    const local_den = try b.read(parts, try b.imm(.iadd, part, p.head_dim + 1));
    const valid = try b.cmp(.ford_greater, local_den, zero);
    const top = try b.select(b.f32_t, valid, try b.read(parts, try b.imm(.iadd, part, p.head_dim)), neg_inf);
    try b.write(tile, lane, top);
    const wg = try b.u(2);
    const barrier = .{ wg, wg, try b.u(0x108) }; // AcquireRelease | WorkgroupMemory
    try b.code(.barrier, &barrier);
    const leader = try b.ifBegin(try b.cmp(.equal, lane, try b.u(0)));
    var max: [1]SdpaSpv.Carry = undefined;
    const tops = try b.loopBegin(try b.u(0), try b.u(p.splits), &.{neg_inf}, &max);
    try b.loopEnd(tops, 1, &max, &.{try b.xf(.max, &.{ max[0].value, try b.read(tile, tops.i) })});
    try b.write(tile, try b.u(2 * p.splits), max[0].value);
    try b.ifEnd(leader);
    try b.code(.barrier, &barrier);
    const delta = try b.fp(.fsub, top, try b.read(tile, try b.u(2 * p.splits)));
    const alpha = try b.select(b.f32_t, valid, try b.xf(.exp, &.{delta}), zero);
    try b.write(tile, lane, alpha);
    try b.write(tile, try b.imm(.iadd, lane, p.splits), try b.fp(.fmul, alpha, local_den));
    try b.code(.barrier, &barrier);
    const columns = try b.loopBegin(lane, try b.u(p.head_dim), &.{}, &.{});
    var sums: [2]SdpaSpv.Carry = undefined;
    const merge = try b.loopBegin(try b.u(0), try b.u(p.splits), &.{ zero, zero }, &sums);
    const src = try b.ui(.iadd, try b.ui(.iadd, base, try b.imm(.imul, merge.i, stride)), columns.i);
    const scaled = try b.xf(.fma, &.{ try b.read(parts, src), try b.read(tile, merge.i), sums[0].value });
    const total = try b.fp(.fadd, sums[1].value, try b.read(tile, try b.imm(.iadd, merge.i, p.splits)));
    try b.loopEnd(merge, 1, &sums, &.{ scaled, total });
    const out_i = try b.ui(.iadd, try b.imm(.imul, qh, p.head_dim), columns.i);
    const live = try b.cmp(.ford_greater, sums[1].value, zero);
    const den = try b.select(b.f32_t, live, sums[1].value, try b.f(1));
    try b.write(out, out_i, try b.fp(.fdiv, sums[0].value, den));
    try b.loopEnd(columns, local, &.{}, &.{});
    return b.finish();
}

fn vulkanRsqrtWords(a: Alloc, count: u32, launch: hal.LaunchConfig) ![]u32 {
    var b: SdpaSpv = .{ .a = a };
    defer b.deinit();
    try b.ins(.preamble, .capability, &.{1}, &.{});
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &SdpaSpv.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{});
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const global = try b.builtinVar(vec3_t, 28); // GlobalInvocationId
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ SdpaSpv.stringWords(spirv.entry_point)), &.{global});
    try b.ins(.preamble, .execution_mode, &.{ main, 17 }, &launch.block);
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());
    const gid = try b.result(.load, vec3_t, &.{global});
    const column = try b.result(.extract, b.u32_t, &.{ gid, 0 });
    const i = if (launch.grid[1] == 1) column else try b.ui(.iadd, column, try b.imm(.imul, try b.result(.extract, b.u32_t, &.{ gid, 1 }), launch.grid[0] * launch.block[0]));
    const live = try b.ifBegin(try b.cmp(.ult, i, try b.u(count)));
    const out = try b.buffer(b.f32_t, 0);
    const x = try b.read(try b.buffer(b.f32_t, 1), i);
    const bits = try b.result(.bitcast, b.u32_t, &.{x});
    const normal = try b.cmp(.logical_and, try b.cmp(.ult, try b.u(0x007fffff), bits), try b.cmp(.ult, bits, try b.u(0x7f800000)));
    const negative_x = try b.result(.bitcast, b.f32_t, &.{try b.imm(.bit_xor, bits, 0x80000000)});
    var y = try b.result(.bitcast, b.f32_t, &.{try b.ui(.isub, try b.u(rsqrt_seed), try b.imm(.shr, bits, 1))});
    for (0..rsqrt_iterations) |_| {
        const err = try b.xf(.fma, &.{ try b.fp(.fmul, negative_x, y), y, try b.f(1) });
        y = try b.xf(.fma, &.{ try b.fp(.fmul, try b.f(0.5), y), err, y });
    }
    try b.write(out, i, try b.select(b.f32_t, normal, y, try b.xf(.inverse_sqrt, &.{x})));
    try b.ifEnd(live);
    return b.finish();
}

fn extraWords(a: Alloc, spec: Extra, local: u32, count: u32) ![]u32 {
    var b: SdpaSpv = .{ .a = a };
    defer b.deinit();
    const i = try beginFlat(&b, local);
    const live = try b.ifBegin(try b.cmp(.ult, i, try b.u(count)));
    switch (spec) {
        .conv_history => |p| {
            const out = try b.buffer(b.f32_t, 0);
            const input = try b.buffer(b.f32_t, 1);
            const w = try b.buffer(b.f32_t, 2);
            const history = try b.storageBuffer(b.f32_t, 3, true);
            const h = try b.imm(.imul, i, p.history());
            const base = try b.imm(.imul, i, p.taps);
            const bias = if (p.bias) try b.read(try b.buffer(b.f32_t, 4), i) else try b.f(0);
            const row = if (p.steps == 1) null else try b.loopBegin(try b.u(0), try b.u(p.steps), &.{}, &.{});
            const item = if (row) |r| try b.ui(.iadd, i, try b.imm(.imul, r.i, p.channels)) else i;
            const x = try b.read(input, item);
            var sum = bias;
            for (0..p.taps) |tap| {
                const val = if (tap == p.taps - 1) x else try b.read(history, try b.imm(.iadd, h, @as(u32, @intCast(tap)) * p.dilation));
                const coeff = try b.read(w, try b.imm(.iadd, base, @intCast(tap)));
                const product = try b.fp(.fmul, val, coeff);
                sum = try b.fp(.fadd, sum, product);
                try b.decorate(product, 42, &.{}); // NoContraction: match replay's separate nodes
                try b.decorate(sum, 42, &.{});
            }
            try b.write(out, item, sum);
            const shift = try b.loopBegin(try b.u(0), try b.u(p.history() - 1), &.{}, &.{});
            const dst = try b.ui(.iadd, h, shift.i);
            try b.write(history, dst, try b.read(history, try b.imm(.iadd, dst, 1)));
            try b.loopEnd(shift, 1, &.{}, &.{});
            try b.write(history, try b.imm(.iadd, h, p.history() - 1), x);
            if (row) |r| try b.loopEnd(r, 1, &.{}, &.{});
        },
        .delta_scan => |p| try deltaScanSpv(&b, i, p),
        .topk => |p| {
            const out = try b.buffer(b.u32_t, 0);
            const x = try b.buffer(b.f32_t, 1);
            const row = try b.imm(.udiv, i, p.width);
            const j = try b.imm(.umod, i, p.width);
            const base = try b.imm(.imul, row, p.width);
            const score = try spvRankScore(&b, try b.read(x, i));
            var rank: [1]SdpaSpv.Carry = undefined;
            const loop = try b.loopBegin(try b.u(0), try b.u(p.width), &.{try b.f(0)}, &rank);
            const other = try spvRankScore(&b, try b.read(x, try b.ui(.iadd, base, loop.i)));
            const tie = try b.cmp(.logical_and, try b.cmp(.ford_equal, other, score), try b.cmp(.ult, loop.i, j));
            const earlier = try b.cmp(.logical_or, tie, try b.cmp(.ford_greater, other, score));
            try b.loopEnd(loop, 1, &rank, &.{try b.fp(.fadd, rank[0].value, try b.select(b.f32_t, earlier, try b.f(1), try b.f(0)))});
            const selected = try b.ifBegin(try b.cmp(.ford_greater, try b.f(@floatFromInt(p.k)), rank[0].value));
            const index = try b.result(.convert_f_to_u, b.u32_t, &.{rank[0].value});
            try b.write(out, try b.ui(.iadd, try b.imm(.imul, row, p.outputStride()), index), j);
            try b.ifEnd(selected);
        },
        .row_gather => |plan| {
            const p = plan.indices;
            const out = try b.buffer(b.f32_t, 0);
            const x = try b.buffer(b.f32_t, 1);
            const j = try b.read(try b.buffer(b.u32_t, 2), i);
            const valid = try b.cmp(.ult, j, try b.u(p.width));
            const safe = try b.select(b.u32_t, valid, j, try b.u(0));
            const idx = try b.ui(.iadd, try b.imm(.imul, try b.imm(.udiv, i, p.k), p.width), safe);
            try b.write(out, i, try b.select(b.f32_t, valid, try b.read(x, idx), try b.f(0)));
        },
        .select_scalar_else => {
            const out = try b.buffer(b.f32_t, 0);
            const c = try b.read(try b.buffer(b.f32_t, 1), i);
            const y = try b.read(try b.buffer(b.f32_t, 2), i);
            const n = try b.read(try b.buffer(b.f32_t, 3), try b.u(0));
            try b.write(out, i, try b.select(b.f32_t, try b.cmp(.funord_not_equal, c, try b.f(0)), y, n));
        },
        .routed_exl3 => unreachable,
    }
    try b.ifEnd(live);
    return b.finish();
}

const RoutedSpv = struct {
    const B = SdpaSpv;
    const Id = B.Id;
    b: *B,
    v2: Id,
    p: RoutedExl3,
    group: Id,
    lane: Id,
    route: Id,
    out: B.Array,
    input: B.Array,
    bank: B.Array,
    metadata: B.Array,
    expert: Id,

    fn field(s: RoutedSpv, j: u32) !Id {
        return s.b.read(s.metadata, try s.b.imm(.iadd, try s.b.imm(.imul, s.expert, 5), j));
    }

    fn fits(s: RoutedSpv, offset: Id, size: Id, alignment: u32) !Id {
        const b = s.b;
        const limit = try b.u(s.p.bank_bytes);
        const too_short = try b.cmp(.ult, try b.ui(.isub, limit, offset), size);
        const invalid = try b.cmp(.logical_or, too_short, try b.cmp(.ult, limit, offset));
        const aligned = try b.cmp(.equal, try b.imm(.bit_and, offset, alignment - 1), try b.u(0));
        return b.cmp(.logical_and, try b.result(.logical_not, b.bool_t, &.{invalid}), aligned);
    }

    fn half(s: RoutedSpv, word: Id) !Id {
        const b = s.b;
        const v = try b.result(.ext_inst, s.v2, &.{ b.ext, @backingInt(B.Ext.unpack_half2), word });
        return b.result(.extract, b.f32_t, &.{ v, 0 });
    }

    fn halfAt(s: RoutedSpv, base: Id, i: Id) !Id {
        const b = s.b;
        const address = try b.ui(.iadd, base, try b.imm(.imul, i, 2));
        const word = try b.read(s.bank, try b.imm(.shr, address, 2));
        return s.half(try b.ui(.shr, word, try b.imm(.shl, try b.imm(.bit_and, address, 2), 3)));
    }

    fn sync(s: RoutedSpv) !void {
        const b = s.b;
        const wg = try b.u(2);
        try b.code(.barrier, &.{ wg, wg, try b.u(0x108) }); // AcquireRelease | WorkgroupMemory
    }

    fn rotate(s: RoutedSpv, live: Id) !void {
        const b = s.b;
        const p = s.p;
        const post = p.stage == .rotate_output;
        const sign = try s.field(if (post) 3 else 2);
        const valid = try b.cmp(.logical_and, live, try s.fits(sign, try b.u(p.output_width * 2), 2));
        const j = try b.ui(.iadd, try b.imm(.imul, s.group, 128), s.lane);
        const dst = try b.ui(.iadd, try b.imm(.imul, s.route, p.output_width), j);
        const invalid = try b.ifBegin(try b.result(.logical_not, b.bool_t, &.{valid}));
        try b.write(s.out, dst, try b.f(0));
        try b.ifEnd(invalid);
        // Expert and decoded metadata are uniform within the workgroup.
        const work = try b.ifBegin(valid);
        const source_row = if (p.broadcast_input) try b.imm(.udiv, s.route, p.top_k) else s.route;
        const src = try b.ui(.iadd, try b.imm(.imul, source_row, p.input_width), j);
        const sign_value = try s.halfAt(sign, j);
        var v = try b.read(s.input, src);
        if (!post) v = try b.fp(.fmul, v, sign_value);
        const shared = try b.shared(128);
        try b.write(shared, s.lane, v);
        try s.sync();
        for (0..7) |stage| {
            const stride = @as(u32, 1) << @as(u5, @intCast(stage));
            const peer = try b.read(shared, try b.imm(.bit_xor, s.lane, stride));
            v = try b.select(b.f32_t, try b.cmp(.equal, try b.imm(.bit_and, s.lane, stride), try b.u(0)), try b.fp(.fadd, v, peer), try b.fp(.fsub, peer, v));
            if (stage != 6) {
                try s.sync();
                try b.write(shared, s.lane, v);
                try s.sync();
            }
        }
        v = try b.fp(.fmul, v, try b.f(1 / @sqrt(@as(f32, 128))));
        if (post) {
            v = try b.fp(.fmul, v, sign_value);
            const scale = try s.field(4);
            const scaled = try s.fits(scale, try b.u(p.output_width * 2), 2);
            const offset = try b.select(b.u32_t, scaled, scale, try b.u(0));
            const index = try b.select(b.u32_t, scaled, j, try b.u(0));
            v = try b.fp(.fmul, v, try b.select(b.f32_t, scaled, try s.halfAt(offset, index), try b.f(1)));
        }
        try b.write(s.out, dst, v);
        try b.ifEnd(work);
    }

    fn dot(s: RoutedSpv, live: Id) !void {
        const b = s.b;
        const p = s.p;
        const zero = try b.u(0);
        const base = try s.field(0);
        const rate = try s.field(1);
        const valid_rate = try b.cmp(.logical_and, try b.cmp(.ult, try b.u(1), rate), try b.cmp(.ult, rate, try b.u(13)));
        const hole = try b.cmp(.logical_or, try b.cmp(.equal, rate, try b.u(9)), try b.cmp(.equal, rate, try b.u(11)));
        const region = try s.fits(base, try b.imm(.imul, rate, p.input_width * p.output_width / 16), 4);
        const valid = try b.cmp(.logical_and, try b.cmp(.logical_and, live, region), try b.cmp(.logical_and, valid_rate, try b.result(.logical_not, b.bool_t, &.{hole})));
        const tile_out = try b.ui(.iadd, try b.imm(.imul, s.route, p.output_width), try b.imm(.imul, s.group, 16));
        const invalid = try b.ifBegin(try b.cmp(.logical_and, try b.result(.logical_not, b.bool_t, &.{valid}), try b.cmp(.ult, s.lane, try b.u(16))));
        try b.write(s.out, try b.ui(.iadd, tile_out, s.lane), try b.f(0));
        try b.ifEnd(invalid);
        const work = try b.ifBegin(valid);
        // An expert's rate is uniform across a workgroup. Specialize the
        // bit windows and ring addressing outside the hot K loop.
        const rates = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12 };
        const join = b.id();
        const fallback = b.block;
        var cases: [rates.len * 2]u32 = undefined;
        var phi: [2][(rates.len + 1) * 2]Id = undefined;
        const fzero = try b.f(0);
        for (&phi) |*col| col[0..2].* = .{ fzero, fallback };
        for (rates, 0..) |r, i| cases[2 * i ..][0..2].* = .{ r, b.id() };
        try b.code(.selection_merge, &.{ join, 0 });
        try b.ins(.code, .switch_branch, &.{ rate, join }, &cases);
        for (rates, 0..) |r, i| {
            try b.label(cases[2 * i + 1]);
            const values = try s.dotRate(base, r);
            for (&phi, values) |*col, value| col[2 + 2 * i ..][0..2].* = .{ value, b.block };
            try b.code(.branch, &.{join});
        }
        try b.label(join);
        const acc = [2]Id{ try b.result(.phi, b.f32_t, &phi[0]), try b.result(.phi, b.f32_t, &phi[1]) };
        const partial = try b.shared(64);
        try b.write(partial, s.lane, acc[0]);
        try b.write(partial, try b.imm(.iadd, s.lane, 32), acc[1]);
        try s.sync();
        const leader = try b.ifBegin(try b.cmp(.equal, try b.imm(.bit_and, s.lane, 3), zero));
        const row = try b.ui(.iadd, tile_out, try b.imm(.shr, s.lane, 2));
        for (0..2) |half_idx| {
            var v: [4]Id = undefined;
            for (&v, 0..) |*x, j| x.* = try b.read(partial, try b.imm(.iadd, s.lane, @intCast(32 * half_idx + j)));
            const sum = try b.fp(.fadd, try b.fp(.fadd, v[0], v[1]), try b.fp(.fadd, v[2], v[3]));
            try b.write(s.out, try b.imm(.iadd, row, @intCast(8 * half_idx)), sum);
        }
        try b.ifEnd(leader);
        try b.ifEnd(work);
    }

    fn dotRate(s: RoutedSpv, base: Id, rate: u32) ![2]Id {
        const b = s.b;
        const p = s.p;
        const ring = 4 * rate;
        const zero = try b.u(0);
        const first = try b.imm(.iadd, try b.imm(.imul, s.lane, ring), 32 * ring - 16);
        const bit_offset = try b.imm(.bit_and, first, 31);
        const inv_shift = try b.ui(.isub, try b.u(31), bit_offset);
        const start = try b.imm(.umod, try b.imm(.shr, first, 5), ring);
        const second = try b.imm(.umod, try b.imm(.iadd, start, 1), ring);
        const third = try b.imm(.umod, try b.imm(.iadd, start, 2), ring);
        const k0 = try b.imm(.imul, try b.imm(.bit_and, s.lane, 3), 2);
        const x_row = try b.imm(.imul, s.route, p.input_width);
        const bank_word = try b.imm(.shr, base, 2);
        var acc: [2]B.Carry = undefined;
        const kt = try b.loopBegin(zero, try b.u(p.input_width / 16), &.{ try b.f(0), try b.f(0) }, &acc);
        const tile = try b.ui(.iadd, try b.imm(.imul, kt.i, p.output_width / 16), s.group);
        const w = try b.ui(.iadd, bank_word, try b.imm(.imul, tile, ring));
        const wa = try b.read(s.bank, try b.ui(.iadd, w, start));
        const wb = try b.read(s.bank, try b.ui(.iadd, w, second));
        const wc = if (rate == 7 or rate == 10 or rate == 12) try b.read(s.bank, try b.ui(.iadd, w, third)) else zero;
        // Split the right shift so a zero offset inserts no history bits
        // without ever emitting a shift by 32.
        const hi = try b.ui(.bit_or, try b.ui(.shl, wa, bit_offset), try b.ui(.shr, try b.imm(.shr, wb, 1), inv_shift));
        const lo = try b.ui(.bit_or, try b.ui(.shl, wb, bit_offset), try b.ui(.shr, try b.imm(.shr, wc, 1), inv_shift));
        const x0 = try b.ui(.iadd, x_row, try b.ui(.iadd, try b.imm(.imul, kt.i, 16), k0));
        var xs: [4]Id = undefined;
        for (&xs, [_]u32{ 0, 1, 8, 9 }) |*x, j| x.* = try b.read(s.input, try b.imm(.iadd, x0, j));
        var values = [2]Id{ acc[0].value, acc[1].value };
        for (0..8) |e| {
            const offset: u32 = @intCast((e + 1) * rate / 2);
            const word = if (offset <= 16) try b.imm(.shr, hi, 16 - offset) else if (offset < 48)
                try b.ui(.bit_or, try b.imm(.shl, hi, offset - 16), try b.imm(.shr, lo, 48 - offset))
            else
                lo;
            const raw = try b.imm(.imul, try b.imm(.bit_and, word, 65535), 0x83dcd12d);
            const pairs = try b.ui(.iadd, try b.imm(.bit_and, raw, 0xff00ff), try b.imm(.bit_and, try b.imm(.shr, raw, 8), 0xff00ff));
            const bytes = try b.ui(.iadd, try b.imm(.bit_and, pairs, 65535), try b.imm(.shr, pairs, 16));
            const as_float = try b.result(.convert_u_to_f, b.f32_t, &.{bytes});
            const shifted = try b.xf(.fma, &.{ as_float, try b.f(1774.0 / 262144.0), try b.f((1774.0 * 1024.0 - 1329.0 * 2048.0) / 262144.0) });
            const pairs_f32 = try b.result(.construct, s.v2, &.{ shifted, try b.f(0) });
            const half_bits = try b.result(.ext_inst, b.u32_t, &.{ b.ext, @backingInt(B.Ext.pack_half2), pairs_f32 });
            values[e / 4] = try b.xf(.fma, &.{ xs[e % 4], try s.half(half_bits), values[e / 4] });
        }
        try b.loopEnd(kt, 1, &acc, &values);
        return .{ acc[0].value, acc[1].value };
    }
};

fn routedExl3Words(a: Alloc, p: RoutedExl3, local: u32) ![]u32 {
    var b: SdpaSpv = .{ .a = a };
    defer b.deinit();
    try b.ins(.preamble, .capability, &.{1}, &.{});
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &SdpaSpv.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{});
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const v2 = try b.typ(.type_vector, &.{ b.f32_t, 2 });
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const group = try b.builtinVar(vec3_t, 26);
    const lane = try b.builtinVar(vec3_t, 27);
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ SdpaSpv.stringWords(spirv.entry_point)), &.{ group, lane });
    try b.ins(.preamble, .execution_mode, &.{ main, 17, local, 1, 1 }, &.{});
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());
    const g = try b.result(.load, vec3_t, &.{group});
    const route = try b.result(.extract, b.u32_t, &.{ g, 1 });
    const route_index = if (p.routeStride() == p.top_k) route else try b.ui(.iadd, try b.imm(.imul, try b.imm(.udiv, route, p.top_k), p.routeStride()), try b.imm(.umod, route, p.top_k));
    const id = try b.read(try b.buffer(b.u32_t, 3), route_index);
    const valid = try b.cmp(.ult, id, try b.u(p.experts));
    const s: RoutedSpv = .{
        .b = &b,
        .p = p,
        .v2 = v2,
        .route = route,
        .group = try b.result(.extract, b.u32_t, &.{ g, 0 }),
        .lane = try b.result(.extract, b.u32_t, &.{ try b.result(.load, vec3_t, &.{lane}), 0 }),
        .out = try b.buffer(b.f32_t, 0),
        .input = try b.buffer(b.f32_t, 1),
        .bank = try b.buffer(b.u32_t, 2),
        .metadata = try b.buffer(b.u32_t, 4),
        .expert = try b.select(b.u32_t, valid, id, try b.u(0)),
    };
    if (p.stage == .dot) try s.dot(valid) else try s.rotate(valid);
    return b.finish();
}

fn spvRankScore(b: *SdpaSpv, x: SdpaSpv.Id) !SdpaSpv.Id {
    return b.select(b.f32_t, try b.result(.is_nan, b.bool_t, &.{x}), try b.f(-std.math.inf(f32)), x);
}

fn deltaScanSpv(b: *SdpaSpv, ch: SdpaSpv.Id, p: DeltaScan) !void {
    var f: [7]SdpaSpv.Array = undefined;
    for (&f, 0..) |*buf, i| buf.* = try b.storageBuffer(b.f32_t, @intCast(i), i == 0 or i == 6);
    const vh = try b.imm(.udiv, ch, p.values);
    const kh = try b.imm(.udiv, vh, p.value_heads / p.key_heads);
    const base = try b.ui(.iadd, try b.imm(.imul, vh, p.keys * p.values), try b.imm(.umod, ch, p.values));
    const zero = try b.u(0);
    const end = try b.u(p.keys);
    if (!p.persistent) {
        const init = try b.loopBegin(zero, end, &.{}, &.{});
        try b.write(f[6], try b.ui(.iadd, base, try b.imm(.imul, init.i, p.values)), try b.f(0));
        try b.loopEnd(init, 1, &.{}, &.{});
    }
    const t = try b.loopBegin(zero, try b.u(p.steps), &.{}, &.{});
    const qk = try b.imm(.imul, try b.ui(.iadd, try b.imm(.imul, t.i, p.key_heads), kh), p.keys);
    const vi = try b.ui(.iadd, try b.imm(.imul, t.i, p.value_heads * p.values), ch);
    const gate = try b.ui(.iadd, try b.imm(.imul, t.i, p.gateStride()), vh);
    const decay = try b.read(f[4], gate);
    var acc: [1]SdpaSpv.Carry = undefined;
    const pred = try b.loopBegin(zero, end, &.{try b.f(0)}, &acc);
    const si = try b.ui(.iadd, base, try b.imm(.imul, pred.i, p.values));
    const decayed = try b.fp(.fmul, decay, try b.read(f[6], si));
    try b.write(f[6], si, decayed);
    const key = try b.read(f[2], try b.ui(.iadd, qk, pred.i));
    try b.loopEnd(pred, 1, &acc, &.{try b.xf(.fma, &.{ decayed, key, acc[0].value })});
    const delta = try b.fp(.fmul, try b.read(f[5], gate), try b.fp(.fsub, try b.read(f[3], vi), acc[0].value));
    const loop = try b.loopBegin(zero, end, &.{try b.f(0)}, &acc);
    const j = try b.ui(.iadd, qk, loop.i);
    const si2 = try b.ui(.iadd, base, try b.imm(.imul, loop.i, p.values));
    const updated = try b.xf(.fma, &.{ try b.read(f[2], j), delta, try b.read(f[6], si2) });
    try b.write(f[6], si2, updated);
    try b.loopEnd(loop, 1, &acc, &.{try b.xf(.fma, &.{ try b.read(f[1], j), updated, acc[0].value })});
    try b.write(f[0], vi, acc[0].value);
    try b.loopEnd(t, 1, &.{}, &.{});
}

fn beginFlat(b: *SdpaSpv, local: u32) !SdpaSpv.Id {
    try b.ins(.preamble, .capability, &.{1}, &.{});
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &SdpaSpv.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{});
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const global = try b.builtinVar(vec3_t, 28);
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ SdpaSpv.stringWords(spirv.entry_point)), &.{global});
    try b.ins(.preamble, .execution_mode, &.{ main, 17, local, 1, 1 }, &.{});
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());
    return b.result(.extract, b.u32_t, &.{ try b.result(.load, vec3_t, &.{global}), 0 });
}

fn factorizedScanWords(a: Alloc, p: FactorizedScan, local: u32) ![]u32 {
    var b: SdpaSpv = .{ .a = a };
    defer b.deinit();
    try b.ins(.preamble, .capability, &.{1}, &.{});
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &SdpaSpv.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{});
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const global = try b.builtinVar(vec3_t, 28); // GlobalInvocationId
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ SdpaSpv.stringWords(spirv.entry_point)), &.{global});
    try b.ins(.preamble, .execution_mode, &.{ main, 17, local, 1, 1 }, &.{});
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());
    const state: SdpaSpv.Array = if (p.persistent) try b.storageBuffer(b.f32_t, 7, true) else blk: {
        const state_ty = try b.typ(.type_array, &.{ b.f32_t, try b.u(p.state) });
        const state_id = b.id();
        try b.code(.variable, &.{ try b.pointer(.function, state_ty), state_id, @backingInt(SdpaSpv.Storage.function) });
        break :blk .{ .id = state_id, .scalar = b.f32_t, .ptr = try b.pointer(.function, b.f32_t), .storage = .function };
    };
    var f: [7]SdpaSpv.Array = undefined;
    for (&f, 0..) |*buf, i| buf.* = try b.buffer(b.f32_t, @intCast(i));
    const ch = try b.result(.extract, b.u32_t, &.{ try b.result(.load, vec3_t, &.{global}), 0 });
    const channels = p.heads * p.head_dim;
    const live = try b.ifBegin(try b.cmp(.ult, ch, try b.u(channels)));
    const h = try b.imm(.udiv, ch, p.head_dim);
    const g = try b.imm(.udiv, h, p.heads / p.groups);
    const zero = try b.u(0);
    const end = try b.u(p.state);
    if (!p.persistent) {
        const init = try b.loopBegin(zero, end, &.{}, &.{});
        try b.write(state, init.i, try b.f(0));
        try b.loopEnd(init, 1, &.{}, &.{});
    }
    const state_base = if (p.persistent) try b.imm(.imul, ch, p.state) else zero;
    const time = try b.loopBegin(zero, try b.u(p.steps), &.{}, &.{});
    const t = if (p.reverse) try b.ui(.isub, try b.u(p.steps - 1), time.i) else time.i;
    const th = try b.ui(.iadd, try b.imm(.imul, t, p.heads), h);
    const cell = try b.ui(.iadd, try b.imm(.imul, t, channels), ch);
    const base = try b.imm(.imul, try b.ui(.iadd, try b.imm(.imul, t, p.groups), g), p.state);
    const x = try b.read(f[1], cell);
    const decay = try b.read(f[2], th);
    const drive = try b.fp(.fmul, try b.read(f[3], th), x);
    var acc: [1]SdpaSpv.Carry = undefined;
    const width = try b.loopBegin(zero, end, &.{try b.fp(.fmul, try b.read(f[6], h), x)}, &acc);
    const j = try b.ui(.iadd, base, width.i);
    const si = if (p.persistent) try b.ui(.iadd, state_base, width.i) else width.i;
    const s = try b.xf(.fma, &.{ decay, try b.read(state, si), try b.fp(.fmul, drive, try b.read(f[4], j)) });
    try b.write(state, si, s);
    try b.loopEnd(width, 1, &acc, &.{try b.xf(.fma, &.{ s, try b.read(f[5], j), acc[0].value })});
    try b.write(f[0], cell, acc[0].value);
    try b.loopEnd(time, 1, &.{}, &.{});
    try b.ifEnd(live);
    return b.finish();
}

fn checkPositionSplit(dev: hal.Device, window: u32, use_half: bool) !void {
    const a = testing.allocator;
    const c = try dev.queryCaps();
    const p: msl.Sdpa = .{ .tokens = 2053, .head_dim = if (use_half) 128 else 64, .q_heads = 6, .kv_heads = 2, .position_slot = true, .sliding_window = window, .kv_dtype = if (use_half) .f16 else .f32 };
    const plan = splitDecodePlan(p, c) orelse return error.SkipZigTest;
    const item = try compileSplitDecode(a, dev, c, p, plan);
    defer dev.destroyKernel(item.partial);
    defer dev.destroyKernel(item.combine.id);
    const sizes = try codegenBindingBytes(.{ .sdpa_decode = p });
    const query = try a.alloc(f32, sizes[1] / 4);
    defer a.free(query);
    const k = try a.alignedAlloc(u8, .@"4", sizes[2]);
    defer a.free(k);
    const v = try a.alignedAlloc(u8, .@"4", sizes[3]);
    defer a.free(v);
    for (query, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 23)) / 16 - 0.5;
    for (0..k.len / p.kv_dtype.bytes()) |i| {
        const key: f32 = @as(f32, @floatFromInt(i % 37)) / 64 - 0.25;
        const value: f32 = @as(f32, @floatFromInt(i % 71)) / 32 - 1;
        if (use_half) {
            std.mem.bytesAsSlice(f16, k)[i] = @floatCast(key);
            std.mem.bytesAsSlice(f16, v)[i] = @floatCast(value);
        } else {
            std.mem.bytesAsSlice(f32, k)[i] = key;
            std.mem.bytesAsSlice(f32, v)[i] = value;
        }
    }
    const qbuf = try allocCodegenTestBuffer(dev, sizes[1], std.mem.sliceAsBytes(query));
    defer dev.freeBuffer(qbuf);
    const kbuf = try allocCodegenTestBuffer(dev, sizes[2], k);
    defer dev.freeBuffer(kbuf);
    const vbuf = try allocCodegenTestBuffer(dev, sizes[3], v);
    defer dev.freeBuffer(vbuf);
    const pos = try allocCodegenTestBuffer(dev, 4, null);
    defer dev.freeBuffer(pos);
    const part = try allocCodegenTestBuffer(dev, try plan.scratchBytes(), null);
    defer dev.freeBuffer(part);
    const out = try allocCodegenTestBuffer(dev, sizes[0], null);
    defer dev.freeBuffer(out);
    const ds = [_]hal.DispatchDesc{
        .{ .kernel = item.partial, .launch = item.partial_launch, .buffers = &.{ part, qbuf, kbuf, vbuf, pos } },
        codegenDispatch(dev, &item.combine, &.{ out, part }),
    };
    const batch = (try dev.prepareBatch(&ds)) orelse return error.MissingPreparedBatch;
    defer dev.destroyPrepared(batch);
    var expected_storage: [128 * 6]f32 = undefined;
    var actual_storage: @TypeOf(expected_storage) = undefined;
    const expected = expected_storage[0 .. sizes[0] / 4];
    const actual = actual_storage[0 .. sizes[0] / 4];
    // Reuse the same batch across changing causal bounds, empty partitions,
    // a non-multiple-of-four tail, and a reset to a short prefix. 98 is the
    // last position before the 99-key window begins moving.
    for ([_]u32{ 0, 98, 99, 1024, p.tokens - 1, 3 }) |position| {
        try dev.upload(pos, 0, std.mem.asBytes(&position));
        _ = try dev.submitPrepared(batch);
        try dev.download(out, 0, std.mem.sliceAsBytes(actual));
        var inputs: cpu.Buffers = .{ .out = expected, .input = query, .indices = &.{position} };
        if (use_half) {
            inputs.packed_k = k;
            inputs.packed_v = v;
        } else {
            inputs.rhs = std.mem.bytesAsSlice(f32, k);
            inputs.values = std.mem.bytesAsSlice(f32, v);
        }
        try cpu.run(.{ .sdpa_decode = p }, inputs);
        for (expected, actual) |x, y| try testing.expectApproxEqAbs(x, y, 3e-5);
    }
}

test "position-backed two-pass Metal attention replays with live causal bounds" {
    const dev = @import("hal/metal.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkPositionSplit(dev, 0, false);
    try checkPositionSplit(dev, 99, false);
    try checkPositionSplit(dev, 0, true);
    try checkPositionSplit(dev, 99, true);
}

test "position-backed two-pass Vulkan attention replays with live causal bounds" {
    const dev = @import("hal/vulkan.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkPositionSplit(dev, 0, false);
    try checkPositionSplit(dev, 99, false);
    try checkPositionSplit(dev, 0, true);
}

fn checkWindowedUnequalSdpa(dev: hal.Device) !void {
    const a = testing.allocator;
    const spec: msl.CodegenSpec = .{ .sdpa_decode = .{
        .tokens = 4,
        .head_dim = 2,
        .value_dim = 3,
        .q_heads = 2,
        .kv_heads = 1,
        .position_slot = true,
        .sliding_window = 2,
    } };
    const compiled = try compileCodegen(a, dev, try dev.queryCaps(), spec);
    defer dev.destroyKernel(compiled.id);
    const sizes = try codegenBindingBytes(spec);
    try testing.expectEqualSlices(usize, &.{ 24, 16, 32, 48, 4 }, sizes[0..5]);
    const data: []const []const u8 = &.{
        "",
        std.mem.asBytes(&[_]f32{ 0, 1, 0, -1 }),
        std.mem.asBytes(&[_]f32{ 1, 100, 2, -100, 3, 0, 4, 0 }),
        std.mem.asBytes(&[_]f32{ 1, 10, 100, 3, 30, 300, 6, 60, 600, 8, 80, 800 }),
        "",
    };
    var bufs: [5]hal.BufferId = undefined;
    var allocated: usize = 0;
    defer for (bufs[0..allocated]) |id| dev.freeBuffer(id);
    for (&bufs, sizes[0..5], data) |*id, size, bytes| {
        id.* = try allocCodegenTestBuffer(dev, size, if (bytes.len == 0) null else bytes);
        allocated += 1;
    }
    for ([_]u32{ 0, 3, std.math.maxInt(u32) }) |pos| {
        try dev.upload(bufs[4], 0, std.mem.asBytes(&pos));
        _ = try dev.submitBatch(&.{codegenDispatch(dev, &compiled, &bufs)});
        var actual: [6]f32 = undefined;
        try dev.download(bufs[0], 0, std.mem.asBytes(&actual));
        // The huge scores for the first two keys would dominate if included.
        const want = if (pos == 0) [_]f32{ 1, 10, 100, 1, 10, 100 } else [_]f32{ 7, 70, 700, 7, 70, 700 };
        for (want, actual) |x, y| try testing.expectApproxEqAbs(x, y, 1e-5);
    }
}

test "generic CPU windowed SDPA separates key and value strides" {
    const dev = try @import("hal/cpu.zig").init(testing.allocator, host.clock);
    defer dev.deinit();
    try checkWindowedUnequalSdpa(dev);
}

test "generic Metal windowed SDPA separates key and value strides" {
    const dev = @import("hal/metal.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkWindowedUnequalSdpa(dev);
}

test "generic Vulkan windowed SDPA separates key and value strides" {
    const dev = @import("hal/vulkan.zig").init(testing.allocator, host.clock) catch return error.SkipZigTest;
    defer dev.deinit();
    try checkWindowedUnequalSdpa(dev);
}

test "Vulkan tiled SDPA keeps short workloads and unsupported devices on the generic path" {
    var c = testCaps(.vulkan);
    var spec: msl.KernelSpec = .{ .sdpa_decode = .{ .head_dim = 128, .q_heads = 32, .kv_heads = 8, .tokens = 8192 } };
    const plan = vulkanSdpaPlan(spec, c).?;
    try testing.expectEqual([3]u32{ 32, 1, 1 }, plan.dispatch(spec.sdpa_decode).groups);
    try testing.expectEqual([3]u32{ 128, 2, 1 }, plan.dispatch(spec.sdpa_decode).local);
    spec.sdpa_decode.visible = 64;
    try testing.expectEqual(@as(u32, 128), vulkanSdpaPlan(spec, c).?.threads);
    spec.sdpa_decode.visible = 16;
    try testing.expect(vulkanSdpaPlan(spec, c) == null);
    spec.sdpa_decode.position_slot = true;
    try testing.expect(vulkanSdpaPlan(spec, c) != null); // static visibility does not cap position
    c.shared_mem_bytes.value = 3 * 1024;
    try testing.expectEqual(@as(u32, 128), vulkanSdpaPlan(spec, c).?.threads);
    c.max_workgroup_threads.value = 64;
    try testing.expect(vulkanSdpaPlan(spec, c) == null);
    c = testCaps(.vulkan);
    c.supports_subgroups.value = false;
    try testing.expect(vulkanSdpaPlan(spec, c) == null);
    c.supports_subgroups.value = true;
    spec.sdpa_decode.head_dim = 129;
    try testing.expect(vulkanSdpaPlan(spec, c) == null);
}

test "Vulkan tiled SDPA SPIR-V validates in static, position and push modes" {
    const a = testing.allocator;
    const io = testing.io;
    for (0..3) |mode| {
        const p: msl.Sdpa = .{
            .head_dim = 256,
            .q_heads = 32,
            .kv_heads = 8,
            .tokens = 4099,
            .position_slot = mode == 1,
            .runtime_visible = mode == 2,
        };
        const spec: msl.KernelSpec = .{ .sdpa_decode = p };
        const words = try vulkanSdpaWords(a, p, vulkanSdpaPlan(spec, testCaps(.vulkan)).?);
        defer a.free(words);
        var validator = std.process.spawn(io, .{
            .argv = &.{ "spirv-val", "--target-env", "vulkan1.1", "-" },
            .stdin = .pipe,
            .stdout = .ignore,
            .stderr = .inherit,
        }) catch |err| switch (err) {
            error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
        defer validator.kill(io);
        const input = validator.stdin.?;
        const written = input.writeStreamingAll(io, std.mem.sliceAsBytes(words));
        input.close(io);
        validator.stdin = null;
        try testing.expect((try validator.wait(io)).success());
        try written;
    }
}

test "Vulkan tiled SDPA matches CPU for GQA, masked tails and runtime visibility" {
    const a = testing.allocator;
    const dev = @import("hal/vulkan.zig").init(a, host.clock) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const c = dev.queryCaps() catch |err| switch (err) {
        error.ComputeUnitCountUnavailable => return error.SkipZigTest,
        else => return err,
    };
    var p: msl.Sdpa = .{ .head_dim = 256, .q_heads = 4, .kv_heads = 2, .tokens = 8195, .position_slot = true, .scale = 0.25 };
    if (vulkanSdpaPlan(.{ .sdpa_decode = p }, c) == null) return error.SkipZigTest;
    const n = p.q_heads * p.head_dim;
    const kv_n = p.tokens * p.kv_heads * p.head_dim;
    var allocations: [5]hal.BufferId = undefined;
    var allocated: usize = 0;
    defer for (allocations[0..allocated]) |id| dev.freeBuffer(id);
    for ([_]u32{ n, n, kv_n, kv_n, 1 }) |len| {
        allocations[allocated] = try dev.allocBuffer(len * 4, .host_shared);
        allocated += 1;
    }
    const q = try a.alloc(f32, n);
    defer a.free(q);
    const k = try a.alloc(f32, kv_n);
    defer a.free(k);
    const v = try a.alloc(f32, kv_n);
    defer a.free(v);
    var rng = std.Random.DefaultPrng.init(0x75d9a);
    for ([_][]f32{ q, k, v }, allocations[1..4]) |values, id| {
        for (values) |*x| x.* = 2 * signedSample(rng.random());
        try dev.upload(id, 0, std.mem.sliceAsBytes(values));
    }
    const actual = try a.alloc(f32, n);
    defer a.free(actual);
    const reference = try a.alloc(f32, n);
    defer a.free(reference);
    for (0..4) |mode| {
        p.position_slot = mode == 0 or mode == 3;
        p.runtime_visible = mode == 1;
        p.visible = if (mode == 0) 7 else 4097;
        p.sliding_window = if (mode == 3) 257 else 0;
        var device_caps = c;
        // Exercise the smaller workgroup and the second output iteration too.
        if (mode == 2) device_caps.max_workgroup_threads.value = 128;
        const spec: msl.KernelSpec = .{ .sdpa_decode = p };
        const compiled = try compileKernel(a, dev, device_caps, spec);
        defer dev.destroyKernel(compiled.id);
        const launch = vulkanSdpaPlan(spec, device_caps).?.dispatch(p);
        try testing.expectEqual(launch.groups, compiled.launch.grid);
        try testing.expectEqual(launch.local, compiled.launch.block);
        const requests: []const u32 = switch (mode) {
            0, 3 => &.{ 0, 3, 4, 256, 257, 4095, 8191, std.math.maxInt(u32) },
            1 => &.{ 0, 1, 30, 31, 32, 33, std.math.maxInt(u32) },
            else => &.{0},
        };
        for (requests) |requested| {
            try cpu.run(spec, .{ .input = q, .rhs = k, .values = v, .indices = &.{requested}, .visible = requested, .out = reference });
            @memset(actual, std.math.nan(f32));
            try dev.upload(allocations[0], 0, std.mem.sliceAsBytes(actual));
            if (p.position_slot) try dev.upload(allocations[4], 0, std.mem.asBytes(&requested));
            _ = try dev.submitBatch(&.{.{
                .kernel = compiled.id,
                .buffers = allocations[0..if (p.position_slot) @as(usize, 5) else 4],
                .launch = compiled.launch,
                .push_constants = if (p.runtime_visible) std.mem.asBytes(&requested) else &.{},
            }});
            try dev.download(allocations[0], 0, std.mem.sliceAsBytes(actual));
            for (reference, actual) |want, got| try testing.expectApproxEqAbs(want, got, 1e-4);
        }
    }
}

// Vulkan K-block GEMV. Keep the generic lowering for explicit schedules,
// unsupported epilogues and devices without subgroup arithmetic.
const VkKGemv = struct {
    rows: u32,
    lanes: u32,
    grid: [3]u32,

    fn select(spec: msl.KernelSpec, device: caps.DeviceCaps) !?VkKGemv {
        if (spec != .matvec_quant or !device.supports_subgroups.value) return null;
        const p = spec.matvec_quant;
        if (p.codec_id != .gguf_q4_k and p.codec_id != .gguf_q6_k) return null;
        if (p.rows_per_wg != 1 or p.split_k != 1) return null;
        const lanes = device.warp_size.value;
        if (lanes != 32 and lanes != 64) return null;
        _ = try spec.outputLen();
        for (p.epilogue.slice()) |op| switch (op) {
            .add_bias, .add_residual, .mul_scale => {},
            .unary => |kind| if (kind != .relu and kind != .silu) return null,
            else => return null,
        };
        const target_rows: u32 = if (p.n >= 1024) 4 else if (p.n >= 256) 2 else 1;
        // Stay within Vulkan's guaranteed X dimension and invocation count.
        const rows = @min(target_rows, @min(128, device.max_workgroup_threads.value) / lanes);
        if (rows == 0 or device.shared_mem_bytes.value < rows * lanes * 4) return null;
        const groups = divUp(p.n, rows);
        const y = divUp(groups, 65535);
        return .{ .rows = rows, .lanes = lanes, .grid = .{ divUp(groups, y), y, 1 } };
    }

    fn divUp(x: u32, y: u32) u32 {
        return x / y + @intFromBool(x % y != 0);
    }
};

fn compileVulkanKGemv(a: Alloc, dev: hal.Device, device: caps.DeviceCaps, spec: msl.KernelSpec) !?Compiled {
    const config = (try VkKGemv.select(spec, device)) orelse return null;
    const words = try VkKSpirv.emit(a, spec.matvec_quant, config);
    defer a.free(words);
    const id = dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = "main" } }) catch |err| switch (err) {
        error.UnsupportedVulkan, error.VulkanFailure => return null,
        else => return err,
    };
    return .{ .id = id, .launch = .{ .grid = config.grid, .block = .{ config.rows * config.lanes, 1, 1 } }, .spec = spec };
}

// Small SPIR-V 1.3 assembler for the specialization. It uses only u32 packed
// storage (including FP16 data), FP32 arithmetic and basic/arithmetic subgroup
// features. Shape and workgroup constants are emitted directly into the module.
const VkKSpirv = struct {
    const Id = u32;
    const Op = enum(u16) {
        import = 11,
        ext = 12,
        memory_model = 14,
        entry = 15,
        execution_mode = 16,
        capability = 17,
        type_void = 19,
        type_bool = 20,
        type_int = 21,
        type_float = 22,
        type_vector = 23,
        type_array = 28,
        type_runtime_array = 29,
        type_struct = 30,
        type_pointer = 32,
        type_function = 33,
        constant = 43,
        constant_composite = 44,
        function = 54,
        function_end = 56,
        variable = 59,
        load = 61,
        store = 62,
        access_chain = 65,
        decorate = 71,
        member_decorate = 72,
        extract_dynamic = 77,
        composite = 80,
        extract = 81,
        s_to_f = 111,
        u_to_f = 112,
        bitcast = 124,
        fneg = 127,
        iadd = 128,
        fadd = 129,
        isub = 130,
        fsub = 131,
        imul = 132,
        fmul = 133,
        fdiv = 136,
        vector_scale = 142,
        dot = 148,
        logical_and = 167,
        select = 169,
        eq = 170,
        ult = 176,
        shr = 194,
        shl = 196,
        bor = 197,
        band = 199,
        signed_field = 202,
        unsigned_field = 203,
        barrier = 224,
        phi = 245,
        loop_merge = 246,
        selection_merge = 247,
        label = 248,
        branch = 249,
        branch_cond = 250,
        ret = 253,
        subgroup_add = 350,
    };
    const Glsl = enum(u32) { exp = 27, max = 40, unpack_half2 = 62 };
    const input = 1;
    const workgroup = 4;
    const storage_buffer = 12;
    const scope_workgroup = 2;
    const scope_subgroup = 3;

    fn Section(comptime capacity: usize) type {
        return struct {
            words: [capacity]u32 = undefined,
            len: usize = 0,

            fn op(s: *@This(), opcode: Op, leading: []const u32, operands: []const u32) void {
                const len = 1 + leading.len + operands.len;
                const dst = s.words[s.len..][0..len];
                dst[0] = @as(u32, @intCast(len)) << 16 | @backingInt(opcode);
                @memcpy(dst[1..][0..leading.len], leading);
                @memcpy(dst[1 + leading.len ..], operands);
                s.len += len;
            }
        };
    }

    const Block = struct { begin: Id, merge: Id };
    const Buffer = struct { id: Id, ty: Id, ptr: Id };
    const SsboType = struct { ty: Id, block_ptr: Id, elem_ptr: Id };
    const Loop = struct { head: Id, body: Id, next: Id, done: Id, value: Id, next_value: Id, index: Id, next_index: Id };

    header: Section(64) = .{},
    annotations: Section(256) = .{},
    globals: Section(512) = .{},
    body: Section(3072) = .{},
    next_id: Id = 1,
    constants: [96]struct { ty: Id, bits: u32, id: Id } = undefined,
    const_len: usize = 0,
    label: Id = undefined,
    glsl: Id = undefined,
    bool_ty: Id = undefined,
    u32_ty: Id = undefined,
    i32_ty: Id = undefined,
    f32_ty: Id = undefined,
    uv_ty: Id = undefined,
    xv_ty: Id = undefined,
    v2f_ty: Id = undefined,
    float_ssbo: SsboType = undefined,
    weight: Buffer = undefined,
    activation: Buffer = undefined,

    fn id(b: *VkKSpirv) Id {
        defer b.next_id += 1;
        return b.next_id;
    }

    fn decl(b: *VkKSpirv, opcode: Op, args: []const u32) Id {
        const result = b.id();
        b.globals.op(opcode, &.{result}, args);
        return result;
    }

    fn global(b: *VkKSpirv, opcode: Op, ty: Id, args: []const u32) Id {
        const result = b.id();
        b.globals.op(opcode, &.{ ty, result }, args);
        return result;
    }

    fn constant(b: *VkKSpirv, ty: Id, bits: u32) Id {
        for (b.constants[0..b.const_len]) |c| if (c.ty == ty and c.bits == bits) return c.id;
        const result = b.global(.constant, ty, &.{bits});
        b.constants[b.const_len] = .{ .ty = ty, .bits = bits, .id = result };
        b.const_len += 1;
        return result;
    }

    fn u(b: *VkKSpirv, val: u32) Id {
        return b.constant(b.u32_ty, val);
    }

    fn f(b: *VkKSpirv, val: f32) Id {
        return b.constant(b.f32_ty, @bitCast(val));
    }

    fn r(b: *VkKSpirv, opcode: Op, ty: Id, args: []const u32) Id {
        const result = b.id();
        b.body.op(opcode, &.{ ty, result }, args);
        return result;
    }

    fn ui(b: *VkKSpirv, opcode: Op, x: Id, y: Id) Id {
        return b.r(opcode, b.u32_ty, &.{ x, y });
    }

    fn imm(b: *VkKSpirv, opcode: Op, x: Id, y: u32) Id {
        return b.ui(opcode, x, b.u(y));
    }

    fn fi(b: *VkKSpirv, opcode: Op, x: Id, y: Id) Id {
        return b.r(opcode, b.f32_ty, &.{ x, y });
    }

    fn ext(b: *VkKSpirv, op: Glsl, ty: Id, args: []const u32) Id {
        const result = b.id();
        b.body.op(.ext, &.{ ty, result, b.glsl, @backingInt(op) }, args);
        return result;
    }

    fn decorate(b: *VkKSpirv, target: Id, annotation: u32, operands: []const u32) void {
        b.annotations.op(.decorate, &.{ target, annotation }, operands);
    }

    fn builtin(b: *VkKSpirv, ptr: Id, kind: u32) Id {
        const result = b.global(.variable, ptr, &.{input});
        b.decorate(result, 11, &.{kind}); // BuiltIn
        return result;
    }

    fn ssbo(b: *VkKSpirv, ty: Id, stride: u32) SsboType {
        const arr = b.decl(.type_runtime_array, &.{ty});
        const block = b.decl(.type_struct, &.{arr});
        b.decorate(arr, 6, &.{stride}); // ArrayStride
        b.decorate(block, 2, &.{}); // Block
        b.annotations.op(.member_decorate, &.{ block, 0, 35, 0 }, &.{}); // Offset
        return .{ .ty = ty, .block_ptr = b.decl(.type_pointer, &.{ storage_buffer, block }), .elem_ptr = b.decl(.type_pointer, &.{ storage_buffer, ty }) };
    }

    fn binding(b: *VkKSpirv, ty: SsboType, index: u32, read_only: bool) Buffer {
        const var_id = b.global(.variable, ty.block_ptr, &.{storage_buffer});
        b.decorate(var_id, 34, &.{0}); // DescriptorSet
        b.decorate(var_id, 33, &.{index}); // Binding
        b.decorate(var_id, if (read_only) 24 else 25, &.{}); // NonWritable / NonReadable
        return .{ .id = var_id, .ty = ty.ty, .ptr = ty.elem_ptr };
    }

    fn address(b: *VkKSpirv, buf: Buffer, index: Id) Id {
        return b.r(.access_chain, buf.ptr, &.{ buf.id, b.u(0), index });
    }

    fn read(b: *VkKSpirv, buf: Buffer, index: Id) Id {
        return b.r(.load, buf.ty, &.{b.address(buf, index)});
    }

    fn mark(b: *VkKSpirv, label: Id) void {
        b.body.op(.label, &.{label}, &.{});
        b.label = label;
    }

    fn ifBegin(b: *VkKSpirv, cond: Id) Block {
        const block: Block = .{ .begin = b.id(), .merge = b.id() };
        b.body.op(.selection_merge, &.{ block.merge, 0 }, &.{});
        b.body.op(.branch_cond, &.{ cond, block.begin, block.merge }, &.{});
        b.mark(block.begin);
        return block;
    }

    fn ifEnd(b: *VkKSpirv, block: Block) Id {
        const prev = b.label;
        b.body.op(.branch, &.{block.merge}, &.{});
        b.mark(block.merge);
        return prev;
    }

    fn loopBegin(b: *VkKSpirv, initial_index: Id, limit: u32) Loop {
        const prev = b.label;
        const l: Loop = .{ .head = b.id(), .body = b.id(), .next = b.id(), .done = b.id(), .value = b.id(), .next_value = b.id(), .index = b.id(), .next_index = b.id() };
        b.body.op(.branch, &.{l.head}, &.{});
        b.mark(l.head);
        b.body.op(.phi, &.{ b.u32_ty, l.index, initial_index, prev, l.next_index, l.next }, &.{});
        b.body.op(.phi, &.{ b.f32_ty, l.value, b.f(0), prev, l.next_value, l.next }, &.{});
        const test_id = b.r(.ult, b.bool_ty, &.{ l.index, b.u(limit) });
        b.body.op(.loop_merge, &.{ l.done, l.next, 0 }, &.{});
        b.body.op(.branch_cond, &.{ test_id, l.body, l.done }, &.{});
        b.mark(l.body);
        return l;
    }

    fn loopEnd(b: *VkKSpirv, l: Loop, addend: Id, step: u32) Id {
        b.body.op(.branch, &.{l.next}, &.{});
        b.mark(l.next);
        b.body.op(.fadd, &.{ b.f32_ty, l.next_value, l.value, addend }, &.{});
        b.body.op(.iadd, &.{ b.u32_ty, l.next_index, l.index, b.u(step) }, &.{});
        b.body.op(.branch, &.{l.head}, &.{});
        b.mark(l.done);
        return l.value;
    }

    fn field(b: *VkKSpirv, x: Id, offset: Id, bits: u32) Id {
        return b.r(.unsigned_field, b.u32_ty, &.{ x, offset, b.u(bits) });
    }

    fn q4(b: *VkKSpirv, lane: Id, block: Id, block_serial: Id) Id {
        // Eight lanes cover one superblock. The wave can read several
        // superblocks in parallel and unpack all four nibble strips with
        // one load of each scale word per lane.
        const base = b.imm(.imul, block_serial, 36);
        const payload_base = b.ui(.iadd, base, lane);
        const d = b.ext(.unpack_half2, b.v2f_ty, &.{b.read(b.weight, base)});
        const d0 = b.r(.extract, b.f32_ty, &.{ d, 0 });
        const d1 = b.r(.extract, b.f32_ty, &.{ d, 1 });
        const scale_lo = b.read(b.weight, b.imm(.iadd, base, 1));
        const min_lo = b.read(b.weight, b.imm(.iadd, base, 2));
        const upper = b.read(b.weight, b.imm(.iadd, base, 3));
        const x_base = b.ui(.iadd, b.imm(.imul, block, 64), lane);
        var dots: [2]Id = @splat(b.f(0));
        for (0..4) |stripe_i| {
            const stripe: u32 = @intCast(stripe_i);
            const payload = b.read(b.weight, b.imm(.iadd, payload_base, 4 + stripe * 8));
            const bytes = b.r(.composite, b.uv_ty, &.{ payload, payload, payload, payload });
            for (&dots, 0..) |*sum, g| {
                const group: u32 = @intCast(g);
                const shift = (stripe % 2) * 16 + group * 8;
                const sc = if (stripe < 2) b.field(scale_lo, b.u(shift), 6) else b.ui(.bor, b.field(upper, b.u(shift), 4), b.imm(.shl, b.field(scale_lo, b.u(shift + 6), 2), 4));
                const mn = if (stripe < 2) b.field(min_lo, b.u(shift), 6) else b.ui(.bor, b.field(upper, b.u(shift + 4), 4), b.imm(.shl, b.field(min_lo, b.u(shift + 6), 2), 4));
                const scale = b.fi(.fmul, d0, b.r(.u_to_f, b.f32_ty, &.{sc}));
                const minimum = b.fi(.fmul, d1, b.r(.u_to_f, b.f32_ty, &.{mn}));
                const q = b.wordPlane(bytes, group * 4, 15);
                const scaled = b.r(.vector_scale, b.xv_ty, &.{ b.r(.u_to_f, b.xv_ty, &.{q}), scale });
                const w = b.r(.fsub, b.xv_ty, &.{ scaled, b.r(.composite, b.xv_ty, &.{ minimum, minimum, minimum, minimum }) });
                const x = b.read(b.activation, b.imm(.iadd, x_base, stripe * 16 + group * 8));
                sum.* = b.fi(.fadd, sum.*, b.r(.dot, b.f32_ty, &.{ w, x }));
            }
        }
        return b.fi(.fadd, dots[0], dots[1]);
    }

    fn fourBytes(b: *VkKSpirv, word: Id, odd: Id) Id {
        // Used only on payload words: the following word exists even for
        // the final payload, since the scale and d fields follow it.
        const lo = b.read(b.weight, word);
        const hi = b.read(b.weight, b.imm(.iadd, word, 1));
        const unaligned = b.ui(.bor, b.imm(.shr, lo, 16), b.imm(.shl, hi, 16));
        const payload = b.r(.select, b.u32_ty, &.{ odd, unaligned, lo });
        return b.r(.composite, b.uv_ty, &.{ payload, payload, payload, payload });
    }

    fn wordPlane(b: *VkKSpirv, word: Id, shift: u32, mask: u32) Id {
        const shifts = b.global(.constant_composite, b.uv_ty, &.{ b.u(shift), b.u(shift + 8), b.u(shift + 16), b.u(shift + 24) });
        const masks = b.global(.constant_composite, b.uv_ty, &.{ b.u(mask), b.u(mask), b.u(mask), b.u(mask) });
        return b.r(.band, b.uv_ty, &.{ b.r(.shr, b.uv_ty, &.{ word, shifts }), masks });
    }

    fn q6(b: *VkKSpirv, lane: Id, block: Id, block_serial: Id) Id {
        // Two 16-lane packs per 32 invocations. Each lane handles four
        // contiguous codes in each of the four low/high bit-plane pairs.
        const half = b.imm(.shr, lane, 3);
        const l = b.imm(.band, lane, 7);
        const base = b.imm(.imul, block_serial, 105); // halfwords
        const parity = b.imm(.band, base, 1);
        const odd = b.r(.eq, b.bool_ty, &.{ parity, b.u(1) });
        const base_word = b.imm(.shr, base, 1);
        const lo = b.ui(.iadd, base_word, b.ui(.iadd, b.imm(.shl, half, 4), l));
        const lo0 = b.fourBytes(lo, odd);
        const lo1 = b.fourBytes(b.imm(.iadd, lo, 8), odd);
        const hi = b.fourBytes(b.ui(.iadd, lo, b.ui(.isub, b.u(32), b.imm(.shl, half, 3))), odd);
        const d_word = b.read(b.weight, b.imm(.iadd, base_word, 52));
        const factors = b.ext(.unpack_half2, b.v2f_ty, &.{d_word});
        const d = b.r(.extract_dynamic, b.f32_ty, &.{ factors, parity });
        const scale_hw = b.imm(.iadd, b.ui(.iadd, base, b.imm(.shl, half, 2)), 96);
        const x_base = b.ui(.iadd, b.imm(.imul, block, 64), b.ui(.iadd, b.imm(.shl, half, 5), l));
        const center = b.global(.constant_composite, b.xv_ty, &.{ b.f(32), b.f(32), b.f(32), b.f(32) });
        const sh4 = b.global(.constant_composite, b.uv_ty, &.{ b.u(4), b.u(4), b.u(4), b.u(4) });
        var dots: [4]Id = undefined;
        for (0..4) |g| {
            const group: u32 = @intCast(g);
            const scale_i = b.imm(.iadd, scale_hw, group);
            const shift_sc = b.ui(.iadd, b.imm(.shl, b.imm(.band, scale_i, 1), 4), b.imm(.shl, b.imm(.band, l, 4), 1));
            const sc_word = b.read(b.weight, b.imm(.shr, scale_i, 1));
            const sc = b.r(.signed_field, b.i32_ty, &.{ b.r(.bitcast, b.i32_ty, &.{sc_word}), shift_sc, b.u(8) });
            const scale = b.fi(.fmul, d, b.r(.s_to_f, b.f32_ty, &.{sc}));
            const qlo = b.wordPlane(if (group % 2 == 0) lo0 else lo1, group / 2 * 4, 15);
            const qhi = b.wordPlane(hi, group * 2, 3);
            const q = b.r(.bor, b.uv_ty, &.{ qlo, b.r(.shl, b.uv_ty, &.{ qhi, sh4 }) });
            const centered = b.r(.fsub, b.xv_ty, &.{ b.r(.u_to_f, b.xv_ty, &.{q}), center });
            const w = b.r(.vector_scale, b.xv_ty, &.{ centered, scale });
            dots[g] = b.r(.dot, b.f32_ty, &.{ w, b.read(b.activation, b.imm(.iadd, x_base, group * 8)) });
        }
        return b.fi(.fadd, b.fi(.fadd, dots[0], dots[1]), b.fi(.fadd, dots[2], dots[3]));
    }

    fn epilogue(b: *VkKSpirv, chain: ir.EpilogueChain, row: Id, sum: Id) !Id {
        const slots = try msl.epilogueBindings(chain);
        var operands: [ir.max_epilogue_ops]Buffer = undefined;
        for (operands[0..slots.len], 4..) |*buf, slot| buf.* = b.binding(b.float_ssbo, @intCast(slot), true);
        var v = sum;
        for (chain.slice()) |op| {
            if (msl.bindingValue(op)) |key| {
                const arg = b.read(operands[slots.index(key).?], row);
                v = b.fi(if (op == .mul_scale) .fmul else .fadd, v, arg);
            } else v = switch (op.unary) {
                .relu => b.ext(.max, b.f32_ty, &.{ v, b.f(0) }),
                .silu => b.fi(.fdiv, v, b.fi(.fadd, b.f(1), b.ext(.exp, b.f32_ty, &.{b.r(.fneg, b.f32_ty, &.{v})}))),
                else => unreachable,
            };
        }
        return v;
    }

    fn emit(a: Alloc, p: msl.Matvec, cfg: VkKGemv) ![]u32 {
        var b: VkKSpirv = .{};
        const block = cfg.rows * cfg.lanes;
        const quant4 = p.codec_id == .gguf_q4_k;
        const pack_shift: u32 = if (quant4) 3 else 4;
        b.glsl = b.id();
        for ([_]u32{ 1, 61, 63 }) |cap| b.header.op(.capability, &.{cap}, &.{}); // Shader, GroupNonUniform, GroupNonUniformArithmetic
        b.header.op(.import, &.{ b.glsl, 0x4c534c47, 0x6474732e, 0x3035342e, 0 }, &.{}); // GLSL.std.450
        b.header.op(.memory_model, &.{ 0, 1 }, &.{}); // Logical GLSL450
        const main = b.id();
        const void_ty = b.decl(.type_void, &.{});
        b.bool_ty = b.decl(.type_bool, &.{});
        b.u32_ty = b.decl(.type_int, &.{ 32, 0 });
        b.i32_ty = b.decl(.type_int, &.{ 32, 1 });
        b.f32_ty = b.decl(.type_float, &.{32});
        b.v2f_ty = b.decl(.type_vector, &.{ b.f32_ty, 2 });
        b.xv_ty = b.decl(.type_vector, &.{ b.f32_ty, 4 });
        b.uv_ty = b.decl(.type_vector, &.{ b.u32_ty, 4 });
        const u3_ty = b.decl(.type_vector, &.{ b.u32_ty, 3 });
        const function_ty = b.decl(.type_function, &.{void_ty});
        const in_ptr = b.decl(.type_pointer, &.{ input, b.u32_ty });
        const gid_var = b.builtin(b.decl(.type_pointer, &.{ input, u3_ty }), 26); // WorkgroupId
        const lid_var = b.builtin(in_ptr, 29); // LocalInvocationIndex
        const nsg_var = b.builtin(in_ptr, 38); // NumSubgroups
        const sg_var = b.builtin(in_ptr, 40); // SubgroupId
        const sl_var = b.builtin(in_ptr, 41); // SubgroupLocalInvocationId
        b.header.op(.entry, &.{ 5, main, 0x6e69616d, 0 }, &.{ gid_var, lid_var, nsg_var, sg_var, sl_var }); // GLCompute "main"
        b.header.op(.execution_mode, &.{ main, 17, block, 1, 1 }, &.{}); // LocalSize
        b.float_ssbo = b.ssbo(b.f32_ty, 4);
        const out = b.binding(b.float_ssbo, 0, false);
        b.activation = b.binding(b.ssbo(b.xv_ty, 16), 1, true);
        b.weight = b.binding(b.ssbo(b.u32_ty, 4), 2, true);
        const scratch_ty = b.decl(.type_array, &.{ b.f32_ty, b.u(block) });
        const scratch = b.global(.variable, b.decl(.type_pointer, &.{ workgroup, scratch_ty }), &.{workgroup});
        const scratch_ptr = b.decl(.type_pointer, &.{ workgroup, b.f32_ty });

        b.body.op(.function, &.{ void_ty, main, 0, function_ty }, &.{});
        b.mark(b.id());
        const gid = b.r(.load, u3_ty, &.{gid_var});
        const lid = b.r(.load, b.u32_ty, &.{lid_var});
        const gx = b.r(.extract, b.u32_ty, &.{ gid, 0 });
        const gy = b.r(.extract, b.u32_ty, &.{ gid, 1 });
        const group = b.ui(.iadd, gx, b.imm(.imul, gy, cfg.grid[0]));
        const sg = b.r(.load, b.u32_ty, &.{sg_var});
        const sl = b.r(.load, b.u32_ty, &.{sl_var});
        const nsg = b.r(.load, b.u32_ty, &.{nsg_var});
        // Vulkan 1.1 does not require full subgroups. With the fixed pipeline
        // subgroup size and the expected count, every subgroup must be full;
        // otherwise fall back to logical lanes and a workgroup reduction.
        const full = b.r(.eq, b.bool_ty, &.{ nsg, b.u(cfg.rows) });
        const lane_shift: u32 = if (cfg.lanes == 32) 5 else 6;
        const local_row = b.r(.select, b.u32_ty, &.{ full, sg, b.imm(.shr, lid, lane_shift) });
        const lane = b.r(.select, b.u32_ty, &.{ full, sl, b.imm(.band, lid, cfg.lanes - 1) });
        const row = b.ui(.iadd, b.imm(.imul, group, cfg.rows), local_row);
        const valid = b.r(.ult, b.bool_ty, &.{ row, b.u(p.n) });
        const outer = b.label;
        const active = b.ifBegin(valid);
        const blocks = p.k / 256;
        const serial_base = b.imm(.imul, row, blocks);
        const pack_lanes = @as(u32, 1) << @intCast(pack_shift);
        const dot_loop = b.loopBegin(b.imm(.shr, lane, pack_shift), blocks);
        const packed_lane = b.imm(.band, lane, pack_lanes - 1);
        const serial = b.ui(.iadd, serial_base, dot_loop.index);
        const partial = if (quant4) b.q4(packed_lane, dot_loop.index, serial) else b.q6(packed_lane, dot_loop.index, serial);
        const subtotal = b.loopEnd(dot_loop, partial, cfg.lanes / pack_lanes);
        const processed = b.ifEnd(active);
        const lane_sum = b.r(.phi, b.f32_ty, &.{ subtotal, processed, b.f(0), outer });

        const leader = b.r(.eq, b.bool_ty, &.{ lane, b.u(0) });
        const fast = b.id();
        const slow = b.id();
        const join = b.id();
        b.body.op(.selection_merge, &.{ join, 0 }, &.{});
        b.body.op(.branch_cond, &.{ full, fast, slow }, &.{});
        b.mark(fast);
        const reduced = b.r(.subgroup_add, b.f32_ty, &.{ b.u(scope_subgroup), 0, lane_sum }); // Reduce
        b.body.op(.branch, &.{join}, &.{});
        b.mark(slow);
        const own = b.r(.access_chain, scratch_ptr, &.{ scratch, lid });
        b.body.op(.store, &.{ own, lane_sum }, &.{});
        b.body.op(.barrier, &.{ b.u(scope_workgroup), b.u(scope_workgroup), b.u(0x108) }, &.{}); // AcquireRelease | WorkgroupMemory
        const folding = b.ifBegin(leader);
        const fold = b.loopBegin(b.u(0), cfg.lanes);
        const addr = b.r(.access_chain, scratch_ptr, &.{ scratch, b.ui(.iadd, lid, fold.index) });
        const folded = b.loopEnd(fold, b.r(.load, b.f32_ty, &.{addr}), 1);
        const folded_label = b.ifEnd(folding);
        const fallback = b.r(.phi, b.f32_ty, &.{ folded, folded_label, b.f(0), slow });
        b.body.op(.branch, &.{join}, &.{});
        b.mark(join);
        const sum = b.r(.phi, b.f32_ty, &.{ reduced, fast, fallback, folding.merge });
        const writer = b.ifBegin(b.r(.logical_and, b.bool_ty, &.{ valid, leader }));
        b.body.op(.store, &.{ b.address(out, row), try b.epilogue(p.epilogue, row, sum) }, &.{});
        _ = b.ifEnd(writer);
        b.body.op(.ret, &.{}, &.{});
        b.body.op(.function_end, &.{}, &.{});

        const words = try a.alloc(u32, 5 + b.header.len + b.annotations.len + b.globals.len + b.body.len);
        words[0..5].* = .{ 0x07230203, 0x00010300, 0, b.next_id, 0 };
        var at: usize = 5;
        inline for (.{ b.header, b.annotations, b.globals, b.body }) |s| {
            @memcpy(words[at..][0..s.len], s.words[0..s.len]);
            at += s.len;
        }
        return words;
    }
};

test "Vulkan K-block GEMV launch bounds and generic fallback eligibility" {
    var device = testCaps(.vulkan);
    var spec: msl.KernelSpec = .{ .matvec_quant = .{ .codec_id = .gguf_q6_k, .k = 256, .n = 400001 } };
    const d32 = (try VkKGemv.select(spec, device)).?;
    try testing.expectEqual([3]u32{ 50001, 2, 1 }, d32.grid);
    device.warp_size.value = 64;
    const d64 = (try VkKGemv.select(spec, device)).?;
    try testing.expectEqual(@as(u32, 128), d64.rows * d64.lanes);
    device.supports_subgroups.value = false;
    try testing.expect(try VkKGemv.select(spec, device) == null);
    device.supports_subgroups.value = true;
    spec.matvec_quant.k = 255;
    try testing.expectError(error.InvalidShape, VkKGemv.select(spec, device));
    spec.matvec_quant.k = 256;
    spec.matvec_quant.split_k = 2;
    try testing.expect(try VkKGemv.select(spec, device) == null);
    spec.matvec_quant.split_k = 1;
    try spec.matvec_quant.epilogue.append(.{ .unary = .exp });
    try testing.expect(try VkKGemv.select(spec, device) == null);
}

test "Vulkan K-block GEMV matches CPU on odd blocks, grid tails and fused epilogues" {
    const a = testing.allocator;
    const dev = @import("hal/vulkan.zig").init(a, host.clock) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const device = try dev.queryCaps();
    const n = 259;
    const k = 768;
    var chain: ir.EpilogueChain = .{};
    try chain.append(.{ .add_residual = 1 });
    try chain.append(.{ .unary = .silu });
    var prng = std.Random.DefaultPrng.init(0x6bbbe);
    const rng = prng.random();
    var x: [k]f32 = undefined;
    var residual: [n]f32 = undefined;
    for (&x) |*v| v.* = 0.25 * signedSample(rng);
    for (&residual) |*v| v.* = signedSample(rng);
    for ([_]msl.CodecId{ .gguf_q4_k, .gguf_q6_k }) |codec| {
        const spec: msl.KernelSpec = .{ .matvec_quant = .{ .k = k, .n = n, .codec_id = codec, .epilogue = chain } };
        const cfg = (try VkKGemv.select(spec, device)) orelse return error.SkipZigTest;
        const geom = try msl.geometry(codec);
        const packed_len = n * try geom.rowBytes(k);
        const weights = try a.alloc(u8, std.mem.alignForward(usize, packed_len, 4));
        defer a.free(weights);
        rng.bytes(weights[0..packed_len]); // Exercise every payload and scale bit.
        @memset(weights[packed_len..], 0);
        for (0..packed_len / geom.block_bytes) |i| {
            const bytes = weights[i * geom.block_bytes ..][0..geom.block_bytes];
            if (codec == .gguf_q4_k) {
                f16le(bytes[0..2], 0.000244140625);
                f16le(bytes[2..4], 0.00048828125);
            } else f16le(bytes[208..210], 0.0009765625);
        }
        var reference: [n]f32 = undefined;
        try cpu.run(spec, .{ .out = &reference, .input = &x, .weights = weights[0..packed_len], .epilogue = &.{&residual} });
        var actual: [n]f32 = @splat(std.math.nan(f32));
        const uploads = [_][]const u8{ std.mem.asBytes(&actual), std.mem.asBytes(&x), weights, &.{ 0, 0, 0, 0 }, std.mem.asBytes(&residual) };
        var ids: [uploads.len]hal.BufferId = undefined;
        var live: usize = 0;
        defer for (ids[0..live]) |id| dev.freeBuffer(id);
        for (uploads, &ids) |bytes, *id| {
            id.* = try dev.allocBuffer(bytes.len, .host_shared);
            live += 1;
            try dev.upload(id.*, 0, bytes);
        }
        const compiled = try compileKernel(a, dev, device, spec);
        defer dev.destroyKernel(compiled.id);
        try testing.expectEqual([3]u32{ cfg.rows * cfg.lanes, 1, 1 }, compiled.launch.block);
        try expectVkKOutput(dev, compiled.id, compiled.launch, &ids, &reference, &actual);

        // Force a 2D grid. On 32-wide devices put two physical subgroups in
        // each logical row to exercise the otherwise rare workgroup fallback.
        const groups = VkKGemv.divUp(n, cfg.rows);
        var alternate = cfg;
        alternate.grid = .{ VkKGemv.divUp(groups, 2), 2, 1 };
        if (cfg.lanes == 32 and device.max_workgroup_threads.value >= cfg.rows * 64) alternate.lanes = 64;
        const words = try VkKSpirv.emit(a, spec.matvec_quant, alternate);
        defer a.free(words);
        const kernel = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = "main" } });
        defer dev.destroyKernel(kernel);
        const launch: hal.LaunchConfig = .{ .grid = alternate.grid, .block = .{ alternate.rows * alternate.lanes, 1, 1 } };
        try expectVkKOutput(dev, kernel, launch, &ids, &reference, &actual);
    }
}

fn expectVkKOutput(dev: hal.Device, kernel: hal.KernelId, launch: hal.LaunchConfig, ids: []const hal.BufferId, reference: []const f32, actual: []f32) !void {
    @memset(actual, std.math.nan(f32));
    try dev.upload(ids[0], 0, std.mem.sliceAsBytes(actual));
    _ = try dev.submitBatch(&.{.{ .kernel = kernel, .launch = launch, .buffers = ids }});
    try dev.download(ids[0], 0, std.mem.sliceAsBytes(actual));
    for (reference, actual) |x, y| try testing.expectApproxEqAbs(x, y, 0.0002);
}

// Four output channels per workgroup, one logical 32-lane strip per
// channel. Each lane unpacks eight distinct weights and accumulates all
// eight token dots before the next packed block. Logical strips need not
// coincide with Vulkan subgroups; a single workgroup barrier suffices.
const vk_prefill_tokens = 8;
const vk_prefill_lanes = 32;
const vk_prefill_channels = 4;
const vk_prefill_threads = vk_prefill_lanes * vk_prefill_channels;
// Pad the lane stride so concurrent writes of one token don't all hit
// the same few shared-memory banks.
const vk_prefill_stride = vk_prefill_tokens + 1;
const vk_prefill_scratch = vk_prefill_threads * vk_prefill_stride;

fn vulkanWideGemmDispatch(spec: msl.KernelSpec, c: caps.DeviceCaps) ?msl.Dispatch {
    if (spec != .matmul_tiled or c.fingerprint.backend != .vulkan or
        c.max_workgroup_threads.value < spirv.WideMatmul.threads or c.shared_mem_bytes.value < spirv.WideMatmul.shared_bytes) return null;
    return spirv.WideMatmul.dispatch(spec.matmul_tiled);
}

/// The runtime may prefer replicated tuned GEMV to an unspecialized GEMM.
pub fn hasVulkanPrefillMatmul(spec: msl.KernelSpec, c: caps.DeviceCaps) bool {
    return vulkanWideGemmDispatch(spec, c) != null or vulkanPrefillMatmulDispatch(spec, c) != null;
}

fn vulkanPrefillMatmulDispatch(spec: msl.KernelSpec, c: caps.DeviceCaps) ?msl.Dispatch {
    if (spec != .matmul_tiled or c.fingerprint.backend != .vulkan or
        c.max_workgroup_threads.value < vk_prefill_threads or
        c.shared_mem_bytes.value < vk_prefill_scratch * @sizeOf(f32)) return null;
    const p = spec.matmul_tiled;
    if (p.m != vk_prefill_tokens or p.tile_m != vk_prefill_tokens or p.tile_n != 16 or p.tile_k != 32 or
        (p.codec_id != .gguf_q4_k and p.codec_id != .gguf_q6_k)) return null;
    _ = spec.outputLen() catch return null;
    for (p.epilogue.slice()) |op| switch (op) {
        .add_residual, .add_bias, .mul_scale => {},
        else => return null,
    };
    const groups = p.n / vk_prefill_channels + @intFromBool(p.n % vk_prefill_channels != 0);
    if (groups > 65535) return null; // Vulkan 1.1 guaranteed X dispatch limit.
    return .{ .groups = .{ groups, 1, 1 }, .local = .{ vk_prefill_threads, 1, 1 } };
}

const VulkanPrefillMatmul = struct {
    const B = SdpaSpv;
    const Id = B.Id;
    b: *B,
    weights: B.Array,
    v2: Id,
    v4: Id,

    fn field(s: VulkanPrefillMatmul, value: Id, offset: Id, bits: u32) !Id {
        return s.b.result(.extract_u_bits, s.b.u32_t, &.{ value, offset, try s.b.u(bits) });
    }

    fn float(s: VulkanPrefillMatmul, value: Id) !Id {
        return s.b.result(.convert_u_to_f, s.b.f32_t, &.{value});
    }

    fn half2(s: VulkanPrefillMatmul, word: Id) !Id {
        const b = s.b;
        return b.result(.ext_inst, s.v2, &.{ b.ext, @backingInt(B.Ext.unpack_half2), word });
    }

    fn nibbleVector(s: VulkanPrefillMatmul, word: Id, offset: u32, high: ?Id) !Id {
        const b = s.b;
        var elems: [4]Id = undefined;
        for (&elems, 0..) |*x, j| {
            const bit: u32 = @as(u32, @intCast(j)) * 8;
            const lo = try s.field(word, try b.u(bit + offset), 4);
            x.* = try s.float(if (high) |hi| try b.ui(.bit_or, lo, try b.imm(.shl, try s.field(hi, try b.u(bit), 2), 4)) else lo);
        }
        return b.result(.construct, s.v4, &elems);
    }

    fn q4Pair(s: VulkanPrefillMatmul, base: Id, lane: Id) ![2]Id {
        const b = s.b;
        // Four strips, each containing low/high nibbles for two groups of 32.
        const strip = try b.imm(.shr, lane, 3);
        const in_strip = try b.imm(.bit_and, lane, 7);
        const word_in_block = try b.ui(.iadd, try b.imm(.imul, strip, 8), in_strip);
        const word_base = try b.imm(.shr, base, 2);
        const word = try b.read(s.weights, try b.ui(.iadd, try b.imm(.iadd, word_base, 4), word_in_block));
        const dh = try s.half2(try b.read(s.weights, word_base));
        const d = try b.result(.extract, b.f32_t, &.{ dh, 0 });
        const dmin = try b.result(.extract, b.f32_t, &.{ dh, 1 });
        const scales = try b.read(s.weights, try b.imm(.iadd, word_base, 1));
        const mins = try b.read(s.weights, try b.imm(.iadd, word_base, 2));
        const mixed = try b.read(s.weights, try b.imm(.iadd, word_base, 3));
        const byte_pair = try b.imm(.shl, try b.imm(.bit_and, strip, 1), 4);
        const first = try b.cmp(.ult, strip, try b.u(2));
        var result: [2]Id = undefined;
        for (&result, 0..) |*v, i| {
            const bit = try b.imm(.iadd, byte_pair, @as(u32, @intCast(i)) * 8);
            const top = try b.imm(.iadd, bit, 6);
            const sc = try b.select(b.u32_t, first, try s.field(scales, bit, 6), try b.ui(.bit_or, try s.field(mixed, bit, 4), try b.imm(.shl, try s.field(scales, top, 2), 4)));
            const mn = try b.select(b.u32_t, first, try s.field(mins, bit, 6), try b.ui(.bit_or, try s.field(mixed, try b.imm(.iadd, bit, 4), 4), try b.imm(.shl, try s.field(mins, top, 2), 4)));
            const factor = try b.fp(.fmul, d, try s.float(sc));
            const offset = try b.fp(.fmul, dmin, try s.float(mn));
            const q = try s.nibbleVector(word, @as(u32, @intCast(i)) * 4, null);
            const scaled = try b.result(.vector_times_scalar, s.v4, &.{ q, factor });
            const offsets = try b.result(.construct, s.v4, &.{ offset, offset, offset, offset });
            v.* = try b.result(.fsub, s.v4, &.{ scaled, offsets });
        }
        return result;
    }

    fn q6UnalignedWord(s: VulkanPrefillMatmul, byte: Id, unaligned: Id) !Id {
        const b = s.b;
        const index = try b.imm(.shr, byte, 2);
        const lo = try b.read(s.weights, index);
        // All Q6_K block bases are even; at +2 stitch two half-words.
        // The extra word at either payload's end is inside the same block.
        const hi = try b.read(s.weights, try b.imm(.iadd, index, 1));
        const shifted = try b.ui(.bit_or, try b.imm(.shr, lo, 16), try b.imm(.shl, hi, 16));
        return b.select(b.u32_t, unaligned, shifted, lo);
    }

    fn q6Pair(s: VulkanPrefillMatmul, base: Id, lane: Id) ![2]Id {
        const b = s.b;
        const tile = try b.imm(.shr, lane, 4);
        const plane = try b.imm(.bit_and, try b.imm(.shr, lane, 3), 1);
        const byte = try b.imm(.shl, try b.imm(.bit_and, lane, 7), 2);
        const unaligned = try b.cmp(.not_equal, try b.imm(.bit_and, base, 2), try b.u(0));
        const lo = try s.q6UnalignedWord(try b.ui(.iadd, base, try b.ui(.iadd, byte, try b.ui(.iadd, try b.imm(.shl, tile, 6), try b.imm(.shl, plane, 5)))), unaligned);
        const hi_bytes = try s.q6UnalignedWord(try b.ui(.iadd, base, try b.ui(.iadd, byte, try b.imm(.iadd, try b.imm(.shl, tile, 5), 128))), unaligned);
        const hi = try b.ui(.shr, hi_bytes, try b.imm(.shl, plane, 1));
        // Like other Vulkan packed shaders, the weight buffer has a trailing
        // word pad (to read a final half from uint storage when needed).
        const half_addr = try b.imm(.iadd, base, 208);
        const halves = try s.half2(try b.read(s.weights, try b.imm(.shr, half_addr, 2)));
        const d = try b.select(b.f32_t, unaligned, try b.result(.extract, b.f32_t, &.{ halves, 1 }), try b.result(.extract, b.f32_t, &.{ halves, 0 }));
        const scale_addr = try b.ui(.iadd, try b.imm(.iadd, base, 192), try b.ui(.iadd, try b.imm(.shr, byte, 4), try b.ui(.iadd, try b.imm(.shl, tile, 3), try b.imm(.shl, plane, 1))));
        const center = try b.f(32);
        const centers = try b.result(.construct, s.v4, &.{ center, center, center, center });
        var result: [2]Id = undefined;
        for (&result, 0..) |*v, i| {
            const addr = try b.imm(.iadd, scale_addr, @as(u32, @intCast(i)) * 4);
            const raw = try s.field(try b.read(s.weights, try b.imm(.shr, addr, 2)), try b.imm(.shl, try b.imm(.bit_and, addr, 3), 3), 8);
            const scale = try b.fp(.fsub, try s.float(try b.imm(.bit_xor, raw, 128)), try b.f(128));
            const factor = try b.fp(.fmul, d, scale);
            // Planes 0/2 or 1/3 share the words. Their high two bits are
            // four bits apart in each byte of the Q6_K high payload.
            const q = try s.nibbleVector(lo, @as(u32, @intCast(i)) * 4, if (i == 0) hi else try b.imm(.shr, hi, 4));
            const signed = try b.result(.fsub, s.v4, &.{ q, centers });
            v.* = try b.result(.vector_times_scalar, s.v4, &.{ signed, factor });
        }
        return result;
    }

    fn activation(s: VulkanPrefillMatmul, x: B.Array, index: Id) !Id {
        const b = s.b;
        // Scalar buffer ABI: no new descriptor offset alignment requirement.
        var elems: [4]Id = undefined;
        for (&elems, 0..) |*v, i| v.* = try b.read(x, try b.imm(.iadd, index, @intCast(i)));
        return b.result(.construct, s.v4, &elems);
    }
};

fn vulkanPrefillMatmulWords(a: Alloc, p: msl.Matmul, launch: msl.Dispatch) ![]u32 {
    const B = SdpaSpv;
    var b: B = .{ .a = a };
    defer b.deinit();
    try b.ins(.preamble, .capability, &.{1}, &.{}); // Shader
    b.ext = b.id();
    try b.ins(.preamble, .ext_import, &.{b.ext}, &B.stringWords("GLSL.std.450"));
    try b.ins(.preamble, .memory_model, &.{ 0, 1 }, &.{}); // Logical GLSL450
    const void_t = try b.typ(.type_void, &.{});
    b.bool_t = try b.typ(.type_bool, &.{});
    b.u32_t = try b.typ(.type_int, &.{ 32, 0 });
    b.f32_t = try b.typ(.type_float, &.{32});
    const vec3_t = try b.typ(.type_vector, &.{ b.u32_t, 3 });
    const fn_t = try b.typ(.type_function, &.{void_t});
    const group_var = try b.builtinVar(vec3_t, 26); // WorkgroupId
    const local_var = try b.builtinVar(b.u32_t, 29); // LocalInvocationIndex
    const main = b.id();
    try b.ins(.preamble, .entry_point, &(.{ 5, main } ++ B.stringWords(spirv.entry_point)), &.{ group_var, local_var });
    try b.ins(.preamble, .execution_mode, &.{ main, 17 }, &launch.local);
    try b.code(.function, &.{ void_t, main, 0, fn_t });
    try b.label(b.id());

    const out = try b.buffer(b.f32_t, 0);
    const x = try b.buffer(b.f32_t, 1);
    const s: VulkanPrefillMatmul = .{
        .b = &b,
        .weights = try b.buffer(b.u32_t, 2),
        .v2 = try b.typ(.type_vector, &.{ b.f32_t, 2 }),
        .v4 = try b.typ(.type_vector, &.{ b.f32_t, 4 }),
    };
    const bindings = try msl.epilogueBindings(p.epilogue);
    var ep: [ir.max_epilogue_ops]B.Array = undefined;
    for (ep[0..bindings.len], 4..) |*e, slot| e.* = try b.buffer(b.f32_t, @intCast(slot));
    const scratch = try b.shared(vk_prefill_scratch);
    const local = try b.result(.load, b.u32_t, &.{local_var});
    const group = try b.result(.extract, b.u32_t, &.{ try b.result(.load, vec3_t, &.{group_var}), 0 });
    const lane = try b.imm(.bit_and, local, vk_prefill_lanes - 1);
    const strip = try b.imm(.shr, local, 5);
    const channel = try b.ui(.iadd, try b.imm(.imul, group, vk_prefill_channels), strip);
    const live = if (p.n % vk_prefill_channels != 0) try b.cmp(.ult, channel, try b.u(p.n)) else null;
    const compute = if (live) |valid| try b.ifBegin(valid) else null;
    const q4 = p.codec_id == .gguf_q4_k;
    const block_bytes = (try msl.geometry(p.codec_id)).block_bytes;
    const row_bytes = p.k / 256 * block_bytes;
    const weight_row = try b.imm(.imul, channel, row_bytes);
    const xlow = try b.ui(.iadd, try b.imm(.shl, try b.imm(.shr, lane, 3), if (q4) 6 else 5), try b.imm(.shl, try b.imm(.bit_and, lane, 7), 2));
    // Q6_K: strips 2/3 are in the second 128-element tile, with
    // two 32-element planes per strip pair.
    const xoff = if (q4) xlow else try b.ui(.iadd, xlow, try b.imm(.shl, try b.imm(.shr, lane, 4), 6));
    const xspan: u32 = if (q4) 32 else 64;
    var acc: [vk_prefill_tokens]B.Carry = undefined;
    const zero = try b.f(0);
    const blocks = try b.loopBegin(try b.u(0), try b.u(p.k / 256), &@as([vk_prefill_tokens]B.Id, @splat(zero)), &acc);
    const base = try b.ui(.iadd, weight_row, try b.imm(.imul, blocks.i, block_bytes));
    const weights = if (q4) try s.q4Pair(base, lane) else try s.q6Pair(base, lane);
    const xk = try b.ui(.iadd, try b.imm(.shl, blocks.i, 8), xoff);
    var next: [vk_prefill_tokens]B.Id = undefined;
    for (&next, acc, 0..) |*v, cur, t| {
        const low = try b.imm(.iadd, xk, @as(u32, @intCast(t)) * p.k);
        const xl = try s.activation(x, low);
        const dl = try b.result(.dot, b.f32_t, &.{ xl, weights[0] });
        const xh = try s.activation(x, try b.imm(.iadd, low, xspan));
        const dh = try b.result(.dot, b.f32_t, &.{ xh, weights[1] });
        v.* = try b.fp(.fadd, cur.value, try b.fp(.fadd, dl, dh));
    }
    try b.loopEnd(blocks, 1, &acc, &next);
    const partial = try b.imm(.imul, local, vk_prefill_stride);
    for (acc, 0..) |v, t| try b.write(scratch, try b.imm(.iadd, partial, @intCast(t)), v.value);
    if (compute) |end| try b.ifEnd(end);

    const workgroup = try b.u(2);
    try b.code(.barrier, &.{ workgroup, workgroup, try b.u(0x108) }); // AcquireRelease | WorkgroupMemory
    const is_token = try b.cmp(.ult, lane, try b.u(vk_prefill_tokens));
    const write = try b.ifBegin(if (live) |valid| try b.result(.logical_and, b.bool_t, &.{ valid, is_token }) else is_token);
    // Lanes 0..7 write token-major outputs. Four independent sums avoid
    // a serial 32-add dependency without any further synchronization.
    const start = try b.ui(.iadd, try b.imm(.imul, strip, vk_prefill_lanes * vk_prefill_stride), lane);
    var sums: [4]B.Id = @splat(zero);
    for (0..vk_prefill_lanes / sums.len) |r| for (&sums, 0..) |*sum, j| {
        const offset: u32 = @intCast((r * sums.len + j) * vk_prefill_stride);
        sum.* = try b.fp(.fadd, sum.*, try b.read(scratch, try b.imm(.iadd, start, offset)));
    };
    var value = try b.fp(.fadd, try b.fp(.fadd, sums[0], sums[1]), try b.fp(.fadd, sums[2], sums[3]));
    const index = try b.ui(.iadd, try b.imm(.imul, lane, p.n), channel);
    for (p.epilogue.slice()) |op| value = switch (op) {
        .add_residual => |id| try b.fp(.fadd, value, try b.read(ep[bindings.index(id).?], index)),
        .add_bias => |id| try b.fp(.fadd, value, try b.read(ep[bindings.index(id).?], channel)),
        .mul_scale => |id| try b.fp(.fmul, value, try b.read(ep[bindings.index(id).?], channel)),
        else => unreachable,
    };
    try b.write(out, index, value);
    try b.ifEnd(write);
    return b.finish();
}

const vk_prefill_test_shape: msl.Matmul = .{
    .m = 8,
    .n = 17,
    .k = 768,
    .tile_m = 8,
    .tile_n = 16,
    .tile_k = 32,
    .codec_id = .gguf_q6_k,
};

fn vulkanPrefillTestEpilogue() !msl.EpilogueChain {
    var ep: msl.EpilogueChain = .{};
    try ep.append(.{ .add_residual = 12 });
    try ep.append(.{ .mul_scale = 3 });
    try ep.append(.{ .add_bias = 9 });
    try ep.append(.{ .add_bias = 3 }); // repeated ID must reuse slot 5
    return ep;
}

test "Vulkan packed prefill launch is narrow and subgroup-independent" {
    var c = testCaps(.vulkan);
    c.supports_subgroups.value = false;
    c.warp_size.value = 64;
    var spec: msl.KernelSpec = .{ .matmul_tiled = vk_prefill_test_shape };
    const launch = vulkanPrefillMatmulDispatch(spec, c).?;
    try testing.expectEqual([3]u32{ 5, 1, 1 }, launch.groups);
    try testing.expectEqual([3]u32{ 128, 1, 1 }, launch.local);
    c.max_workgroup_threads.value = 127;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
    c.max_workgroup_threads.value = 128;
    c.shared_mem_bytes.value = vk_prefill_scratch * @sizeOf(f32) - 1;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
    c.shared_mem_bytes.value += 1;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) != null);
    spec.matmul_tiled.tile_k = 16;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
    spec.matmul_tiled = vk_prefill_test_shape;
    spec.matmul_tiled.m = 7;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
    spec.matmul_tiled = vk_prefill_test_shape;
    spec.matmul_tiled.codec_id = .gguf_q4_0;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
    spec.matmul_tiled = vk_prefill_test_shape;
    spec.matmul_tiled.n = 65535 * vk_prefill_channels + 1;
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
    spec.matmul_tiled = vk_prefill_test_shape;
    try spec.matmul_tiled.epilogue.append(.{ .unary = .relu });
    try testing.expect(vulkanPrefillMatmulDispatch(spec, c) == null);
}

test "Vulkan packed prefill SPIR-V validates for both codecs and epilogue modes" {
    const a = testing.allocator;
    const io = testing.io;
    for ([_]msl.CodecId{ .gguf_q4_k, .gguf_q6_k }) |codec| for ([_]bool{ false, true }) |fused| {
        var p = vk_prefill_test_shape;
        p.codec_id = codec;
        if (fused) p.epilogue = try vulkanPrefillTestEpilogue() else p.n = 16;
        const launch = vulkanPrefillMatmulDispatch(.{ .matmul_tiled = p }, testCaps(.vulkan)).?;
        const words = try vulkanPrefillMatmulWords(a, p, launch);
        defer a.free(words);
        var validator = std.process.spawn(io, .{
            .argv = &.{ "spirv-val", "--target-env", "vulkan1.1", "-" },
            .stdin = .pipe,
            .stdout = .ignore,
            .stderr = .inherit,
        }) catch |err| switch (err) {
            error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
        defer validator.kill(io);
        const input = validator.stdin.?;
        const written = input.writeStreamingAll(io, std.mem.sliceAsBytes(words));
        input.close(io);
        validator.stdin = null;
        try testing.expect((try validator.wait(io)).success());
        try written;
    };
}

test "Vulkan packed prefill matches CPU with channel tails and epilogue bindings" {
    const a = testing.allocator;
    const dev = @import("hal/vulkan.zig").init(a, host.clock) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    // Avoid throughput probes: the shader fits Vulkan 1.1 guaranteed limits.
    const c = testCaps(.vulkan);
    for ([_]msl.CodecId{ .gguf_q4_k, .gguf_q6_k }) |codec| for ([_]bool{ false, true }) |fused| {
        var p = vk_prefill_test_shape;
        p.codec_id = codec;
        if (fused) p.epilogue = try vulkanPrefillTestEpilogue() else p.n = 16;
        const spec: msl.KernelSpec = .{ .matmul_tiled = p };
        const geom = try msl.geometry(codec);
        const key: schedule.ShapeKey = .{
            .template = .matmul_tiled,
            .m = p.m,
            .n = p.n,
            .k = p.k,
            .rhs_codec_id = @backingInt(codec),
            .rhs_block_elems = geom.block_elems,
            .rhs_block_bytes = geom.block_bytes,
        };
        const tuner = Tuner.init(a, dev, c, null, 5);
        var fixture = try Fixture.init(&tuner, spec, key);
        defer fixture.deinit();
        const compiled = try compileKernel(a, dev, c, spec);
        defer dev.destroyKernel(compiled.id);
        const launch = vulkanPrefillMatmulDispatch(spec, c).?;
        try testing.expectEqual(launch.groups, compiled.launch.grid);
        try testing.expectEqual(launch.local, compiled.launch.block);
        fixture.resetOutput(fixture.readback);
        try dev.upload(fixture.ids[0], 0, fixture.readback);
        _ = try dev.submitBatch(&.{.{ .kernel = compiled.id, .buffers = fixture.ids[0..fixture.len], .launch = compiled.launch }});
        try dev.download(fixture.ids[0], 0, fixture.readback);
        for (std.mem.bytesAsSlice(f32, fixture.reference), std.mem.bytesAsSlice(f32, fixture.readback)) |ref, got|
            try testing.expectApproxEqAbs(ref, got, 1e-5);
    };
}
