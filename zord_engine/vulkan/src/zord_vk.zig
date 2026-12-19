const std = @import("std");
const common = @import("common.zig");
const runtime = @import("runtime.zig");
const report = common.report;
const io = common.io;
const positive = common.positive;
const wordBytes = common.wordBytes;
const lanes = common.lanes;

const runtime_tag = "zig-0.17.1-vulkan";
var mutex: std.Io.Mutex = .init;
var state: ?*runtime.State = null;
var context_handle: u64 = 0;
var next_handle: u64 = 1; // Never reuse a context or buffer ID, even across shutdown/reinit.

fn enter() void {
    common.clearError();
    mutex.lockUncancelable(io);
}

fn leave() void {
    mutex.unlock(io);
}

fn status(result: anyerror!void) i32 {
    result catch |err| {
        common.ensureError(err);
        return 1;
    };
    return 0;
}

fn active() common.Failure!*runtime.State {
    return state orelse report("zord_vk is not initialized", .{});
}

fn ready() common.Failure!*runtime.State {
    const s = try active();
    if (s.broken) return report("Vulkan queue is unavailable; reinitialize zord_vk", .{});
    return s;
}

fn init(spv_dir: ?[*:0]const u8) !void {
    const path = std.mem.span(spv_dir orelse return report("SPIR-V directory is required", .{}));
    if (path.len == 0) return report("SPIR-V directory is required", .{});
    const directory = std.Io.Dir.cwd().realPathFileAlloc(io, path, common.allocator) catch |err|
        return report("Cannot resolve SPIR-V directory {s}: {s}", .{ path, @errorName(err) });
    defer common.allocator.free(directory);
    if (state) |s| {
        if (!s.broken and std.mem.eql(u8, s.directory.?, directory)) return;
    }
    if (next_handle == 0) return report("Vulkan handle space exhausted", .{});
    const fresh = try runtime.open(directory);
    errdefer fresh.close() catch unreachable; // no submissions on a new context
    if (state) |old| try old.close();
    state = fresh;
    context_handle = next_handle;
    next_handle +%= 1;
}

export fn zord_vk_init(spv_dir: ?[*:0]const u8) callconv(.c) i32 {
    enter();
    defer leave();
    return status(init(spv_dir));
}

// Like zord_vk_init, this initializes the library's single active context.
// A second create for the same shader directory returns the same token.
export fn zord_vk_create(spv_dir: ?[*:0]const u8) callconv(.c) u64 {
    enter();
    defer leave();
    return if (status(init(spv_dir)) == 0) context_handle else 0;
}

export fn zord_vk_last_error() callconv(.c) [*:0]const u8 {
    return common.lastError();
}

fn deviceName(buf: ?[*]u8, len: i32) !void {
    if (len <= 0 or buf == null) return report("Invalid device name buffer", .{});
    const dst = try common.writeSpan(buf, @intCast(len));
    dst[0] = 0;
    const name = std.mem.sliceTo(&(try active()).properties.deviceName, 0);
    if (name.len >= dst.len) return report("Device name buffer is too small", .{});
    @memcpy(dst[0..name.len], name);
    dst[name.len] = 0;
}

export fn zord_vk_device_name(buf: ?[*]u8, buf_len: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(deviceName(buf, buf_len));
}

// Stable ABI prefix; out_len prevents writing past an older caller's struct.
const DeviceInfo = extern struct {
    device_local_bytes: u64,
    vendor_id: u32,
    api_version: u32,
    max_workgroup_size: [3]u32,
    max_workgroup_invocations: u32,
    max_shared_memory_bytes: u32,
    subgroup_size: u32,
    device_name: [256]u8,
};

fn deviceInfo(out: ?*DeviceInfo, out_len: usize) !void {
    const dst = out orelse return report("Device info pointer is null", .{});
    if (out_len < @sizeOf(DeviceInfo)) return report("Device info buffer is too small", .{});
    const s = try active();
    const limits = s.properties.limits;
    dst.* = .{
        .device_local_bytes = s.deviceLocalBytes(),
        .vendor_id = s.properties.vendorID,
        .api_version = s.properties.apiVersion,
        .max_workgroup_size = limits.maxComputeWorkGroupSize,
        .max_workgroup_invocations = limits.maxComputeWorkGroupInvocations,
        .max_shared_memory_bytes = limits.maxComputeSharedMemorySize,
        .subgroup_size = s.subgroup_size,
        .device_name = @bitCast(s.properties.deviceName),
    };
}

export fn zord_vk_device_info(out: ?*DeviceInfo, out_len: usize) callconv(.c) i32 {
    enter();
    defer leave();
    return status(deviceInfo(out, out_len));
}

fn deviceCaps(flags: ?*u32, subgroup_size: ?*u32, tag: ?[*]u8, tag_len: i32) !void {
    const flags_out = flags orelse return report("Device caps flags pointer is null", .{});
    const size_out = subgroup_size orelse return report("Device caps subgroup size pointer is null", .{});
    if (tag_len < runtime_tag.len + 1) return report("Device caps tag buffer is too small", .{});
    const tag_out = try common.writeSpan(tag, @intCast(tag_len));
    const s = try active();
    // Bit 0: cooperative matrix extension advertised. Bit 1: the optional
    // cooperativeMatrix feature is supported in compute (not enabled here).
    // Bit 2: the device supports the full graph's eight storage bindings.
    const limits = s.properties.limits;
    const full_graph: u32 = @intFromBool(@min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers) >= 8);
    const rms_projection: u32 = @intFromBool(s.supportsRmsProjection());
    const moe_sram: u32 = @intFromBool(s.supportsFusedMoe());
    const exl3_sram: u32 = @intFromBool(s.supportsFusedExl3(false));
    const exl3_split_sram: u32 = @intFromBool(s.supportsFusedExl3(true));
    const indexed_affine: u32 = @intFromBool(s.supportsIndexedMoe(false));
    const indexed_exl3: u32 = @intFromBool(s.supportsIndexedMoe(true));
    flags_out.* = s.caps | (full_graph << 2) | (rms_projection << 3) | (moe_sram << 4) |
        (exl3_sram << 5) | (exl3_split_sram << 6) | (indexed_affine << 7) | (indexed_exl3 << 8);
    size_out.* = s.subgroup_size;
    @memcpy(tag_out[0 .. runtime_tag.len + 1], runtime_tag[0 .. runtime_tag.len + 1]);
}

export fn zord_vk_device_caps(flags: ?*u32, subgroup_size: ?*u32, tag: ?[*]u8, tag_len: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(deviceCaps(flags, subgroup_size, tag, tag_len));
}

fn fwht(x: ?[*]const f32, signs: ?[*]const f32, out: ?[*]f32, num_vecs: i32) !void {
    const n = try positive(num_vecs);
    const bytes = try wordBytes(@as(u64, n) * lanes);
    try (try ready()).dispatch(.fwht, &.{
        .{ .ptr = @ptrCast(x), .bytes = bytes },
        .{ .ptr = @ptrCast(signs), .bytes = lanes * @sizeOf(f32) },
    }, @ptrCast(out), bytes, n, 1, null);
}

export fn zord_vk_fwht64_signed(x: ?[*]const f32, signs: ?[*]const f32, out: ?[*]f32, num_vecs: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(fwht(x, signs, out, num_vecs));
}

fn swiglu(gu: ?[*]const f32, out: ?[*]f32, rows: i32, inter: i32) !void {
    const m = try positive(rows);
    const width = try positive(inter);
    const elements = @as(u64, m) * width;
    try (try ready()).dispatch(.swiglu, &.{.{ .ptr = @ptrCast(gu), .bytes = try wordBytes(2 * elements) }}, @ptrCast(out), try wordBytes(elements), common.swigluGroups(width), m, &width);
}

export fn zord_vk_fused_swiglu(gu: ?[*]const f32, out: ?[*]f32, rows: i32, inter: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(swiglu(gu, out, rows, inter));
}

fn rms(x: ?[*]const f32, gate: ?[*]const f32, w: ?[*]const f32, out: ?[*]f32, rows: i32, dim: i32, eps: f32) !void {
    const m = try positive(rows);
    const d = try positive(dim);
    if (!std.math.isFinite(eps) or eps < 0) return report("RMS epsilon must be finite and nonnegative", .{});
    const bytes = try wordBytes(@as(u64, m) * d);
    const push = common.RmsPush{ .width = d, .eps = eps };
    try (try ready()).dispatch(.rms, &.{
        .{ .ptr = @ptrCast(x), .bytes = bytes },
        .{ .ptr = @ptrCast(gate), .bytes = bytes },
        .{ .ptr = @ptrCast(w), .bytes = try wordBytes(d) },
    }, @ptrCast(out), bytes, m, 1, &push);
}

export fn zord_vk_rmsnorm_gated_sigmoid(x: ?[*]const f32, gate: ?[*]const f32, w: ?[*]const f32, out: ?[*]f32, rows: i32, dim: i32, eps: f32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(rms(x, gate, w, out, rows, dim, eps));
}

fn plainRms(x: ?[*]const f32, w: ?[*]const f32, out: ?[*]f32, rows: i32, dim: i32, eps: f32, add_one: i32) !void {
    const m = try positive(rows);
    const d = try positive(dim);
    if (!std.math.isFinite(eps) or eps < 0) return report("RMS epsilon must be finite and nonnegative", .{});
    if (add_one != 0 and add_one != 1) return report("RMS add_one must be 0 or 1", .{});
    const bytes = try common.tensorBytes(&.{ m, d });
    const push = common.RmsNormPush{ .width = d, .eps = eps, .add_one = @intCast(add_one) };
    try (try ready()).dispatch(.rmsnorm, &.{
        .{ .ptr = @ptrCast(x), .bytes = bytes },
        .{ .ptr = @ptrCast(w), .bytes = try wordBytes(d) },
    }, @ptrCast(out), bytes, m, 1, &push);
}

export fn zord_vk_rmsnorm(x: ?[*]const f32, w: ?[*]const f32, out: ?[*]f32, rows: i32, dim: i32, eps: f32, add_one: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(plainRms(x, w, out, rows, dim, eps, add_one));
}

fn rope(x: ?[*]const f32, phase: ?[*]const f32, axes: ?[*]const u32, out: ?[*]f32, heads: i32, seq: i32, dim: i32, rot_dim: i32, three_axes: i32) !void {
    const h = try positive(heads);
    const s = try positive(seq);
    const d = try positive(dim);
    const r = try positive(rot_dim);
    if (r > d or r % 2 != 0) return report("rot_dim must be even and at most head_dim", .{});
    const bytes = try common.tensorBytes(&.{ h, s, d });
    if (three_axes != 0 and three_axes != 1) return report("RoPE axis mode must be 0 or 1", .{});
    const multi = three_axes == 1;
    const dummy_axis: u32 = 0;
    const push = common.RopePush{ .seq = s, .width = d, .rot_dim = r, .three_axes = @intCast(three_axes) };
    try (try ready()).dispatch(.rope_mrope, &.{
        .{ .ptr = @ptrCast(x), .bytes = bytes },
        .{ .ptr = @ptrCast(phase), .bytes = try common.tensorBytes(&.{ if (multi) 3 else 1, s, r / 2 }) },
        .{ .ptr = if (multi) @ptrCast(axes) else @ptrCast(&dummy_axis), .bytes = try wordBytes(if (multi) r / 2 else 1) },
    }, @ptrCast(out), bytes, (d - r / 2 + lanes - 1) / lanes, h * s, &push);
}

export fn zord_vk_rope_mrope(x: ?[*]const f32, phase: ?[*]const f32, axes: ?[*]const u32, out: ?[*]f32, heads: i32, seq: i32, dim: i32, rot_dim: i32, three_axes: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(rope(x, phase, axes, out, heads, seq, dim, rot_dim, three_axes));
}

fn sdpa(q: ?[*]const f32, k: ?[*]const f32, v: ?[*]const f32, out: ?[*]f32, batch: i32, heads: i32, kv_heads: i32, seq: i32, dim: i32, value_dim: i32, scale: f32) !void {
    const b = try positive(batch);
    const h = try positive(heads);
    const hk = try positive(kv_heads);
    const s = try positive(seq);
    const d = try positive(dim);
    const dv = try positive(value_dim);
    if (h % hk != 0) return report("Query heads must be a multiple of KV heads", .{});
    if (dv > lanes * 16) return report("SDPA value width exceeds 1024", .{});
    if (!std.math.isFinite(scale)) return report("SDPA scale must be finite", .{});
    const push = common.SdpaPush{ .heads = h, .kv_heads = hk, .seq = s, .width = d, .value_width = dv, .scale = scale };
    try (try ready()).dispatch(.sdpa_decode, &.{
        .{ .ptr = @ptrCast(q), .bytes = try common.tensorBytes(&.{ b, h, d }) },
        .{ .ptr = @ptrCast(k), .bytes = try common.tensorBytes(&.{ b, hk, s, d }) },
        .{ .ptr = @ptrCast(v), .bytes = try common.tensorBytes(&.{ b, hk, s, dv }) },
    }, @ptrCast(out), try common.tensorBytes(&.{ b, h, dv }), h, b, &push);
}

export fn zord_vk_sdpa_decode(q: ?[*]const f32, k: ?[*]const f32, v: ?[*]const f32, out: ?[*]f32, batch: i32, heads: i32, kv_heads: i32, seq: i32, dim: i32, value_dim: i32, scale: f32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(sdpa(q, k, v, out, batch, heads, kv_heads, seq, dim, value_dim, scale));
}

fn qmm(x: ?[*]const f32, weights: ?[*]const u32, scales: ?[*]const u16, biases: ?[*]const u16, out: ?[*]f32, rows: i32, width_out: i32, width_in: i32, group_size: i32, bits: i32) !void {
    const m = try positive(rows);
    const n = try positive(width_out);
    const shape = try common.Qmm.shape(m, n, try positive(width_in), try positive(group_size), try positive(bits));
    try (try ready()).dispatch(.qmm, &.{
        .{ .ptr = @ptrCast(x), .bytes = shape.x_bytes },
        .{ .ptr = @ptrCast(weights), .bytes = shape.weights_bytes },
        .{ .ptr = @ptrCast(scales), .bytes = shape.padded_meta_bytes, .raw_bytes = shape.meta_bytes },
        .{ .ptr = @ptrCast(biases), .bytes = shape.padded_meta_bytes, .raw_bytes = shape.meta_bytes },
    }, @ptrCast(out), shape.out_bytes, n, m, &shape.push);
}

fn gemvBf16(x: ?[*]const f32, weights: ?[*]const u32, out: ?[*]f32, rows: i32, width_out: i32, width_in: i32) !void {
    const m = try positive(rows);
    const n = try positive(width_out);
    const k = try positive(width_in);
    const push = common.GemvPush{ .out = n, .in = k };
    try (try ready()).dispatchDense(.gemv_bf16, &.{
        .{ .ptr = @ptrCast(x), .bytes = try common.tensorBytes(&.{ m, k }) },
        .{ .ptr = @ptrCast(weights), .bytes = try common.tensorBytes(&.{ n, (k + 1) / 2 }) },
    }, &.{}, @ptrCast(out), try common.tensorBytes(&.{ m, n }), n, m, &push);
}

// Row-major FP32 input/output; each weight row is ceil(K/2) uint32 words,
// with the first BF16 value in the low bits and the last high half padded if odd.
export fn zord_vk_gemv_bf16(x: ?[*]const f32, weights: ?[*]const u32, out: ?[*]f32, rows: i32, width_out: i32, width_in: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(gemvBf16(x, weights, out, rows, width_out, width_in));
}

fn gemvBf16Resident(x: ?[*]const f32, weights: u64, out: ?[*]f32, rows: i32, width_in: i32, width_out: i32) !void {
    const m = try positive(rows);
    const k = try positive(width_in);
    const n = try positive(width_out);
    const s = try ready();
    const w = try s.weightBinding(weights, try common.tensorBytes(&.{ n, (k + 1) / 2 }));
    const push = common.GemvPush{ .out = n, .in = k, .scalar_weights = common.scalarWeightLoads(w.offset) };
    try s.dispatchDense(.gemv_bf16, &.{
        .{ .ptr = @ptrCast(x), .bytes = try common.tensorBytes(&.{ m, k }) },
    }, &.{w}, @ptrCast(out), try common.tensorBytes(&.{ m, n }), n, m, &push);
}

// Same layout as the host GEMV, with the packed weight buffer already uploaded.
export fn zord_vk_gemv_bf16_resident(handle: u64, x: ?[*]const f32, weights: u64, out: ?[*]f32, b: i32, k: i32, n: i32) callconv(.c) i32 {
    enter();
    defer leave();
    if (status(checkContext(handle)) != 0) return 1;
    return status(gemvBf16Resident(x, weights, out, b, k, n));
}

fn affineMeta(ptr: ?[*]const u8, shape: common.Qmm, mode: u32) !runtime.Input {
    return switch (mode) {
        0, 1 => .{ .ptr = ptr, .bytes = shape.padded_meta_bytes, .raw_bytes = shape.meta_bytes },
        2 => .{ .ptr = ptr, .bytes = try wordBytes(shape.meta_bytes / 2) },
        else => report("Dense QMM metadata must be FP16, BF16 or FP32", .{}),
    };
}

fn lmHeadArgmax(x: ?[*]const u8, weights: ?[*]const u8, scales: ?[*]const u8, biases: ?[*]const u8, y: ?[*]u8, push: common.ArgmaxPush) !void {
    const shape = try push.shape();
    const s = try ready();
    if (shape) |q| {
        return s.lmHeadArgmax(&.{
            .{ .ptr = x, .bytes = q.x_bytes },
            .{ .ptr = weights, .bytes = q.weights_bytes },
            try affineMeta(scales, q, push.scale_mode),
            try affineMeta(biases, q, push.bias_mode),
        }, y, push);
    }
    return s.lmHeadArgmax(&.{
        .{ .ptr = x, .bytes = try wordBytes(push.in) },
        .{ .ptr = weights, .bytes = try common.tensorBytes(&.{ push.out, (push.in + 1) / 2 }) },
    }, y, push);
}

// One FP32 input row, BF16 weights packed like gemv_bf16, one int32 result.
export fn zord_vk_lm_head_argmax_bf16(x: ?[*]const u8, w: ?[*]const u8, y: ?[*]u8, k: u32, n: u32, mode: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(lmHeadArgmax(x, w, null, null, y, .{ .in = k, .out = n, .rounding = mode }));
}

export fn zord_vk_lm_head_argmax_affine(x: ?[*]const u8, w: ?[*]const u8, sc: ?[*]const u8, bi: ?[*]const u8, y: ?[*]u8, k: u32, n: u32, mode: u32, bits: u32, group: u32, sm: u32, bm: u32) callconv(.c) i32 {
    enter();
    defer leave();
    if (bits == 0) return status(report("Missing lm_head affine bitrate", .{}));
    return status(lmHeadArgmax(x, w, sc, bi, y, .{ .in = k, .out = n, .rounding = mode, .bits = bits, .group = group, .scale_mode = sm, .bias_mode = bm }));
}

fn denseAffine(x: ?[*]const f32, weights: ?[*]const u32, scales: ?[*]const u8, biases: ?[*]const u8, out: ?[*]f32, rows: i32, width_out: i32, width_in: i32, group_size: i32, bits: i32, scale_mode: u32, bias_mode: u32) !void {
    if (bits != 2 and bits != 3 and bits != 4 and bits != 6 and bits != 8)
        return report("Dense QMM bits must be 2, 3, 4, 6 or 8", .{});
    const m = try positive(rows);
    const n = try positive(width_out);
    const shape = try common.Qmm.shapePacked(m, n, try positive(width_in), try positive(group_size), @intCast(bits));
    const push = common.DensePush{ .qmm = shape.push, .scale_mode = scale_mode, .bias_mode = bias_mode };
    try (try ready()).dispatchDense(.qmm_dense_affine, &.{
        .{ .ptr = @ptrCast(x), .bytes = shape.x_bytes },
        .{ .ptr = @ptrCast(weights), .bytes = shape.weights_bytes },
        try affineMeta(scales, shape, scale_mode),
        try affineMeta(biases, shape, bias_mode),
    }, &.{}, @ptrCast(out), shape.out_bytes, n, m, &push);
}

// FP32 input/output. Packed MLX weights and two arrays of metadata in row/group
// order; each metadata encoding is selected by 0 (FP16), 1 (BF16) or 2 (FP32).
export fn zord_vk_qmm_dense_affine(x: ?[*]const f32, weights: ?[*]const u32, scales: ?[*]const u8, biases: ?[*]const u8, out: ?[*]f32, rows: i32, width_out: i32, width_in: i32, group_size: i32, bits: i32, scale_mode: u32, bias_mode: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(denseAffine(x, weights, scales, biases, out, rows, width_out, width_in, group_size, bits, scale_mode, bias_mode));
}

fn rmsProjection(k: i32, n: i32, eps: f32, add_one: u32, mode: u32) !common.RmsGemvPush {
    const p = common.RmsGemvPush{ .in = try positive(k), .out = try positive(n), .eps = eps, .add_one = add_one, .round_mode = mode };
    try common.validateRmsProjection(p.in, eps, add_one, mode);
    return p;
}

fn rmsGemv(x: ?[*]const u8, norm: ?[*]const u8, w: ?[*]const u8, y: ?[*]u8, b: i32, k: i32, n: i32, eps: f32, shift: u32, round_mode: u32) !void {
    const p = try rmsProjection(k, n, eps, shift, round_mode);
    const rows = try positive(b);
    const s = try ready();
    if (!s.supportsRmsProjection()) return report("Device does not support fused RMS projections", .{});
    try s.dispatchDense(.rmsnorm_gemv_bf16, &.{
        .{ .ptr = x, .bytes = try common.tensorBytes(&.{ rows, p.in }) },
        .{ .ptr = norm, .bytes = try common.wordBytes(p.in) },
        .{ .ptr = w, .bytes = try common.tensorBytes(&.{ p.out, (p.in + 1) / 2 }) },
    }, &.{}, y, try common.tensorBytes(&.{ rows, p.out }), (p.out - 1) / common.rms_tile + 1, rows, &p);
}

export fn zord_vk_rmsnorm_gemv_bf16(x: ?[*]const u8, norm: ?[*]const u8, w: ?[*]const u8, y: ?[*]u8, b: i32, k: i32, n: i32, eps: f32, shift: u32, round_mode: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(rmsGemv(x, norm, w, y, b, k, n, eps, shift, round_mode));
}

fn rmsQmm(x: ?[*]const u8, norm: ?[*]const u8, w: ?[*]const u8, sc: ?[*]const u8, bi: ?[*]const u8, y: ?[*]u8, b: i32, k: i32, n: i32, eps: f32, shift: u32, round_mode: u32, bits: u32, group: u32, sm: u32, bm: u32) !void {
    const p = try rmsProjection(k, n, eps, shift, round_mode);
    if (bits != 4 and bits != 6 and bits != 8) return report("Fused RMS QMM bits must be 4, 6 or 8", .{});
    const rows = try positive(b);
    const shape = try common.Qmm.shapePacked(rows, p.out, p.in, group, bits);
    const push = common.RmsQmmPush{ .rms = p, .group = group, .bits = bits, .scale_mode = sm, .bias_mode = bm };
    const s = try ready();
    if (!s.supportsRmsProjection()) return report("Device does not support fused RMS projections", .{});
    try s.dispatchDense(.rmsnorm_qmm_affine, &.{
        .{ .ptr = x, .bytes = shape.x_bytes },
        .{ .ptr = norm, .bytes = try wordBytes(p.in) },
        .{ .ptr = w, .bytes = shape.weights_bytes },
        try affineMeta(sc, shape, sm),
        try affineMeta(bi, shape, bm),
    }, &.{}, y, shape.out_bytes, (p.out - 1) / common.rms_tile + 1, rows, &push);
}

export fn zord_vk_rmsnorm_qmm_affine(x: ?[*]const u8, norm: ?[*]const u8, w: ?[*]const u8, sc: ?[*]const u8, bi: ?[*]const u8, y: ?[*]u8, b: i32, k: i32, n: i32, eps: f32, shift: u32, round_mode: u32, bits: u32, group: u32, sm: u32, bm: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(rmsQmm(x, norm, w, sc, bi, y, b, k, n, eps, shift, round_mode, bits, group, sm, bm));
}

fn fusedMoe(x: ?[*]const u8, gw: ?[*]const u8, gs: ?[*]const u8, gb: ?[*]const u8, dw: ?[*]const u8, ds: ?[*]const u8, db: ?[*]const u8, signs: ?[*]const u8, router: ?[*]const u8, y: ?[*]u8, config: ?*const common.ExpertPush) !void {
    const p = (config orelse return report("Expert config pointer is null", .{})).*;
    if (p.flags & common.ExpertPush.accumulate != 0) return report("Standalone expert cannot accumulate into uninitialized output", .{});
    const gu, const dn = try p.shapes();
    const dummy: [4]u8 = @splat(0);
    try (try ready()).fusedMoe(.{
        .{ .ptr = x, .bytes = gu.x_bytes },
        .{ .ptr = gw, .bytes = gu.weights_bytes },
        try affineMeta(gs, gu, p.gu.scale_mode),
        try affineMeta(gb, gu, p.gu.bias_mode),
        .{ .ptr = dw, .bytes = dn.weights_bytes },
        try affineMeta(ds, dn, p.dn.scale_mode),
        try affineMeta(db, dn, p.dn.bias_mode),
        if (p.flags & common.ExpertPush.rotate != 0) .{ .ptr = signs, .bytes = 64 * @sizeOf(f32) } else .{ .ptr = &dummy, .bytes = 4 },
        if (p.flags & common.ExpertPush.weighted != 0) .{ .ptr = router, .bytes = try wordBytes(@as(u64, p.rank) + 1) } else .{ .ptr = &dummy, .bytes = 4 },
    }, y, dn.out_bytes, p);
}

export fn zord_vk_fused_moe_in_sram(x: ?[*]const u8, gw: ?[*]const u8, gs: ?[*]const u8, gb: ?[*]const u8, dw: ?[*]const u8, ds: ?[*]const u8, db: ?[*]const u8, signs: ?[*]const u8, router: ?[*]const u8, y: ?[*]u8, config: ?*const common.ExpertPush) callconv(.c) i32 {
    enter();
    defer leave();
    return status(fusedMoe(x, gw, gs, gb, dw, ds, db, signs, router, y, config));
}

fn fusedExl3(src: ?*const [13]?[*]const u8, y: ?[*]u8, config: ?*const common.Exl3ExpertPush) !void {
    const inputs = (src orelse return report("EXL3 expert inputs pointer is null", .{})).*;
    const push = (config orelse return report("EXL3 expert config pointer is null", .{})).*;
    const p = common.Exl3ExpertPush;
    if (push.flags & p.accumulate != 0) return report("Standalone EXL3 expert cannot accumulate", .{});
    const shape = try push.shapes();
    const split = shape.up != null;
    const s = try ready();
    if (!s.supportsFusedExl3(split)) return report("Device does not support this fused EXL3 SRAM expert", .{});
    const dummy: [4]u8 = @splat(0);
    var info: [13]runtime.Input = undefined;
    const sizes = [_]usize{ shape.gu.x_bytes, shape.gu.weights_bytes[0], shape.gu.weights_bytes[2], shape.gu.weights_bytes[3], shape.dn.weights_bytes[0], shape.dn.weights_bytes[1], shape.dn.weights_bytes[2], shape.dn.weights_bytes[3], if (push.flags & p.weighted != 0) try wordBytes(@as(u64, push.rank) + 1) else 0 };
    for (sizes, 0..) |bytes, i| info[i] = if (bytes != 0) .{ .ptr = inputs[i], .bytes = bytes } else .{ .ptr = &dummy, .bytes = 4 };
    if (shape.up) |up| {
        const up_sizes = [_]usize{ up.x_bytes, up.weights_bytes[0], up.weights_bytes[2], up.weights_bytes[3] };
        for (up_sizes, 9..) |bytes, i| info[i] = if (bytes != 0) .{ .ptr = inputs[i], .bytes = bytes } else .{ .ptr = &dummy, .bytes = 4 };
    }
    try s.dispatch(runtime.State.exl3ExpertKernel(split), info[0..if (split) 13 else 9], y, shape.dn.out_bytes, 1, 1, &push);
}

export fn zord_vk_fused_moe_in_sram_exl3(inputs: ?*const [13]?[*]const u8, y: ?[*]u8, config: ?*const common.Exl3ExpertPush) callconv(.c) i32 {
    enter();
    defer leave();
    return status(fusedExl3(inputs, y, config));
}

fn denseAffineResident(x: ?[*]const f32, weights: u64, scales: u64, biases: u64, out: ?[*]f32, rows: i32, width_in: i32, width_out: i32, bits: i32, group_size: i32, bf16: bool) !void {
    if (bits != 2 and bits != 3 and bits != 4 and bits != 6 and bits != 8)
        return report("Dense QMM bits must be 2, 3, 4, 6 or 8", .{});
    const m = try positive(rows);
    const n = try positive(width_out);
    const shape = try common.Qmm.shapePacked(m, n, try positive(width_in), try positive(group_size), @intCast(bits));
    const s = try ready();
    const w = try s.weightBinding(weights, shape.weights_bytes);
    const scale = try s.affineMetaBinding(scales, shape.meta_bytes);
    const bias = try s.affineMetaBinding(biases, shape.meta_bytes);
    if (bf16 and (scale.mode != 0 or bias.mode != 0))
        return report("BF16 affine metadata must use 16-bit words", .{});
    const push = common.DensePush{
        .qmm = shape.push,
        .scale_mode = if (bf16) 1 else scale.mode,
        .bias_mode = if (bf16) 1 else bias.mode,
        .scalar_weights = common.scalarWeightLoads(w.offset),
    };
    try s.dispatchDense(.qmm_dense_affine, &.{
        .{ .ptr = @ptrCast(x), .bytes = shape.x_bytes },
    }, &.{ w, scale.binding, bias.binding }, @ptrCast(out), shape.out_bytes, n, m, &push);
}

// Packed uint32 weights; scales and biases are tightly packed row/group-order
// FP16 or FP32, distinguished by exact logical byte size. Host I/O is FP32.
export fn zord_vk_qmm_dense_affine_resident(handle: u64, x: ?[*]const f32, weights: u64, scales: u64, biases: u64, out: ?[*]f32, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    if (status(checkContext(handle)) != 0) return 1;
    return status(denseAffineResident(x, weights, scales, biases, out, b, k, n, bits, group_size, false));
}

// Same resident layout, with both metadata buffers explicitly BF16. The
// default entry point cannot distinguish BF16 from FP16 by byte size alone.
export fn zord_vk_qmm_dense_affine_resident_bf16(handle: u64, x: ?[*]const f32, weights: u64, scales: u64, biases: u64, out: ?[*]f32, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    if (status(checkContext(handle)) != 0) return 1;
    return status(denseAffineResident(x, weights, scales, biases, out, b, k, n, bits, group_size, true));
}

fn gatedResidual(x: ?[*]const f32, norm: ?[*]const f32, down: ?[*]const f32, up: ?[*]const f32, inject: ?[*]const f32, out: ?[*]f32, rows: i32, hidden: i32, rank: i32, norm_shared: u32, input_mode: u32, down_mode: u32, inject_mode: u32, eps: f32) !void {
    const m = try positive(rows);
    const d = try positive(hidden);
    const r = try positive(rank);
    if (r > 1024 or d > (std.math.maxInt(u32) / 4)) return report("Unsupported HC hidden size or rank", .{});
    if (norm_shared > 1 or input_mode > 2 or down_mode > 2 or inject_mode > 2)
        return report("Invalid HC norm layout or arithmetic precision", .{});
    if (!std.math.isFinite(eps) or eps < 0) return report("RMS epsilon must be finite and nonnegative", .{});
    const width = 4 * d;
    const with_inject: u32 = @intFromBool(inject != null);
    const dummy: f32 = 0;
    const push = common.HcPush{
        .hidden = d,
        .rank = r,
        .norm_stride = if (norm_shared == 1) 0 else d,
        .with_inject = with_inject,
        .input_mode = input_mode,
        .down_mode = down_mode,
        .inject_mode = inject_mode,
        .eps = eps,
    };
    const mix_bytes = try common.tensorBytes(&.{ r, width });
    try (try ready()).dispatch(.hc_gated_residual, &.{
        .{ .ptr = @ptrCast(x), .bytes = try common.tensorBytes(&.{ m, width }) },
        .{ .ptr = @ptrCast(norm), .bytes = try wordBytes(if (norm_shared == 1) d else width) },
        .{ .ptr = @ptrCast(down), .bytes = mix_bytes },
        .{ .ptr = @ptrCast(up), .bytes = mix_bytes },
        .{ .ptr = if (inject != null) @ptrCast(inject) else @ptrCast(&dummy), .bytes = if (inject != null) try common.tensorBytes(&.{ 4, width }) else @sizeOf(f32) },
    }, @ptrCast(out), try common.tensorBytes(&.{ m, d + 4 * with_inject }), m, 1, &push);
}

// All buffers are FP32. Mode flags select FP32 (0), BF16 (1), or FP16 (2)
// rounding at the same boundaries as MLX. Each output row is the collapse
// followed by the four injection gates if the injection matrix is non-null.
export fn zord_vk_hc_gated_residual(x: ?[*]const f32, norm: ?[*]const f32, down: ?[*]const f32, up: ?[*]const f32, inject: ?[*]const f32, out: ?[*]f32, rows: i32, hidden: i32, rank: i32, norm_shared: u32, input_mode: u32, down_mode: u32, inject_mode: u32, eps: f32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(gatedResidual(x, norm, down, up, inject, out, rows, hidden, rank, norm_shared, input_mode, down_mode, inject_mode, eps));
}

fn gdnDecodeStep(input: [7]?[*]const u8, state_in: ?[*]const u8, out: ?[*]u8, state_out: ?[*]u8, batch: i32, hk: i32, hv: i32, dk: i32, dv: i32, precision: u32) !void {
    try (try ready()).gdnDecodeStep(
        input,
        state_in,
        out,
        state_out,
        try positive(batch),
        try positive(hk),
        try positive(hv),
        try positive(dk),
        try positive(dv),
        precision,
    );
}

// FP32, contiguous, T=1. Null state_in means zero initial state.
export fn zord_vk_gdn_decode_step(
    q: ?[*]const f32,
    k: ?[*]const f32,
    v: ?[*]const f32,
    a: ?[*]const f32,
    b: ?[*]const f32,
    a_log: ?[*]const f32,
    dt_bias: ?[*]const f32,
    state_in: ?[*]const f32,
    out: ?[*]f32,
    state_out: ?[*]f32,
    batch: i32,
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
) callconv(.c) i32 {
    return zord_vk_gdn_decode_step_typed(q, k, v, a, b, a_log, dt_bias, state_in, out, state_out, batch, hk, hv, dk, dv, 0);
}

// FP32 storage ABI; precision controls emulated intermediate rounding in SPIR-V.
export fn zord_vk_gdn_decode_step_typed(
    q: ?[*]const f32,
    k: ?[*]const f32,
    v: ?[*]const f32,
    a: ?[*]const f32,
    b: ?[*]const f32,
    a_log: ?[*]const f32,
    dt_bias: ?[*]const f32,
    state_in: ?[*]const f32,
    out: ?[*]f32,
    state_out: ?[*]f32,
    batch: i32,
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
    precision: u32,
) callconv(.c) i32 {
    enter();
    defer leave();
    return status(gdnDecodeStep(
        .{ @ptrCast(q), @ptrCast(k), @ptrCast(v), @ptrCast(a), @ptrCast(b), @ptrCast(a_log), @ptrCast(dt_bias) },
        @ptrCast(state_in),
        @ptrCast(out),
        @ptrCast(state_out),
        batch,
        hk,
        hv,
        dk,
        dv,
        precision,
    ));
}

export fn zord_vk_qmm_affine(x: ?[*]const f32, weights: ?[*]const u32, scales: ?[*]const u16, biases: ?[*]const u16, out: ?[*]f32, rows: i32, width_out: i32, width_in: i32, group_size: i32, bits: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(qmm(x, weights, scales, biases, out, rows, width_out, width_in, group_size, bits));
}

fn exl3(weights: runtime.State.Exl3Weights, data: runtime.State.Exl3Io, rows: i32, width_out: i32, width_in: i32, rate_x2: i32) !void {
    const m = try positive(rows);
    const scaled = switch (weights) {
        .host => |ptrs| ptrs[3] != null,
        .resident, .persistent => |handles| handles[3] != 0,
    };
    const shape = try common.Exl3.shape(m, try positive(width_out), try positive(width_in), try positive(rate_x2), scaled);
    try (try ready()).exl3Forward(weights, data, shape, m);
}

// Storage: trellis int16/uint16[In/16, Out/16, 8*rate_x2] (low word first),
// input/output/signs/scales float32. A null/zero scales argument is identity.
export fn zord_vk_exl3_mul1_qmm(x: ?[*]const f32, trellis: ?[*]const u16, suh: ?[*]const f32, svh: ?[*]const f32, scales: ?[*]const f32, out: ?[*]f32, m: i32, n: i32, k: i32, rate_x2: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(exl3(.{ .host = .{ @ptrCast(trellis), @ptrCast(suh), @ptrCast(svh), @ptrCast(scales) } }, .{ .host = .{ .x = @ptrCast(x), .out = @ptrCast(out) } }, m, n, k, rate_x2));
}

// All-device EXL3 (formerly named zord_vk_exl3_mul1_qmm_resident).
export fn zord_vk_exl3_mul1_qmm_device(x: u64, trellis: u64, suh: u64, svh: u64, scales: u64, out: u64, m: i32, n: i32, k: i32, rate_x2: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(exl3(.{ .resident = .{ trellis, suh, svh, scales } }, .{ .resident = .{ .x = x, .out = out } }, m, n, k, rate_x2));
}

export fn zord_vk_exl3_mul1_qmm_resident_weights(x: ?[*]const f32, trellis: u64, suh: u64, svh: u64, scales: u64, out: ?[*]f32, m: i32, n: i32, k: i32, rate_x2: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(exl3(.{ .resident = .{ trellis, suh, svh, scales } }, .{ .host = .{ .x = @ptrCast(x), .out = @ptrCast(out) } }, m, n, k, rate_x2));
}

// Resident weights with host I/O, using B,K,N like the dense ops.
export fn zord_vk_exl3_mul1_qmm_resident(handle: u64, x: ?[*]const f32, trellis: u64, suh: u64, svh: u64, scales: u64, out: ?[*]f32, b: i32, k: i32, n: i32, rate_x2: i32) callconv(.c) i32 {
    enter();
    defer leave();
    if (status(checkContext(handle)) != 0) return 1;
    return status(exl3(.{ .persistent = .{ trellis, suh, svh, scales } }, .{ .host = .{ .x = @ptrCast(x), .out = @ptrCast(out) } }, b, n, k, rate_x2));
}

fn exl3QuantizeTiles(tiles: ?[*]const f32, packed_words: ?[*]i16, states: ?[*]u16, count: i32, rate_x2: i32) !void {
    if (!((rate_x2 >= 2 and rate_x2 <= 8) or rate_x2 == 10 or rate_x2 == 12))
        return report("Unsupported EXL3 quantization bitrate (rate_x2={d})", .{rate_x2});
    if (count == 0) return;
    const n = try positive(count);
    try (try ready()).exl3QuantizeTiles(
        tiles orelse return report("EXL3 target pointer is null", .{}),
        packed_words orelse return report("EXL3 packed output pointer is null", .{}),
        states orelse return report("EXL3 states output pointer is null", .{}),
        n,
        @intCast(rate_x2),
    );
}

// Non-overlapping host arrays: targets float32[T,256] in ring order,
// packed int16[T,8*rate_x2] (low half first), full states uint16[T,256].
export fn zord_vk_exl3_quantize_tiles(tiles: ?[*]const f32, packed_words: ?[*]i16, states: ?[*]u16, count: i32, rate_x2: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(exl3QuantizeTiles(tiles, packed_words, states, count, rate_x2));
}

fn createResident(ptr: ?[*]const u8, bytes: usize, init_mode: runtime.State.ResidentInit) !u64 {
    const handle = next_handle;
    if (handle == 0) return report("Vulkan resident handle space exhausted", .{});
    try (try ready()).createResident(handle, bytes, ptr, init_mode);
    next_handle +%= 1;
    return handle;
}

fn newHandle(ptr: ?[*]const u8, bytes: usize, init_mode: runtime.State.ResidentInit) u64 {
    return createResident(ptr, bytes, init_mode) catch |err| {
        common.ensureError(err);
        return 0;
    };
}

export fn zord_vk_upload_bytes(data: ?[*]const u8, nbytes: usize) callconv(.c) u64 {
    enter();
    defer leave();
    return newHandle(data, nbytes, .upload);
}

// The legacy API uses a single active context. Expose a generation token so
// explicit-context operations reject stale tokens after shutdown/reinit.
export fn zord_vk_context_handle() callconv(.c) u64 {
    enter();
    defer leave();
    return context_handle;
}

fn checkContext(handle: u64) common.Failure!void {
    if (handle == 0 or handle != context_handle)
        return report("Invalid Vulkan context handle", .{});
}

export fn zord_vk_buf_create(handle: u64, data: ?[*]const u8, size_bytes: usize) callconv(.c) u64 {
    enter();
    defer leave();
    checkContext(handle) catch return 0;
    return newHandle(data, size_bytes, .upload);
}

// Unlike legacy alloc, this does not initialize storage, on any memory type.
export fn zord_vk_buf_create_empty(handle: u64, size_bytes: usize) callconv(.c) u64 {
    enter();
    defer leave();
    checkContext(handle) catch return 0;
    return newHandle(null, size_bytes, .uninitialized);
}

fn contextReady(handle: u64) !*runtime.State {
    try checkContext(handle);
    return ready();
}

fn weightView(ctx: u64, base: u64, bytes: usize, offset: usize) !u64 {
    const id = next_handle;
    if (id == 0) return report("Vulkan resident handle space exhausted", .{});
    try (try contextReady(ctx)).createWeightView(id, base, bytes, offset);
    next_handle +%= 1;
    return id;
}

export fn zord_vk_buf_weight_view(handle: u64, base: u64, bytes: usize, offset: usize) callconv(.c) u64 {
    enter();
    defer leave();
    return weightView(handle, base, bytes, offset) catch |err| {
        common.ensureError(err);
        return 0;
    };
}

fn bufWrite(handle: u64, id: u64, data: ?[*]const u8, size: usize, offset: usize) !void {
    try (try contextReady(handle)).writeResident(id, data, size, offset);
}

export fn zord_vk_buf_write(handle: u64, id: u64, data: ?[*]const u8, size: usize, offset: usize) callconv(.c) i32 {
    enter();
    defer leave();
    return status(bufWrite(handle, id, data, size, offset));
}

fn bufRead(handle: u64, id: u64, data: ?[*]u8, size: usize, offset: usize) !void {
    try (try contextReady(handle)).readResident(id, data, size, offset);
}

export fn zord_vk_buf_read(handle: u64, id: u64, data: ?[*]u8, size: usize, offset: usize) callconv(.c) i32 {
    enter();
    defer leave();
    return status(bufRead(handle, id, data, size, offset));
}

// Resident buffers are zero-extended to a uint32 for shader access, but
// the byte ABI exposes only the requested logical size. Alloc starts zeroed.
export fn zord_vk_alloc(nbytes: usize) callconv(.c) u64 {
    enter();
    defer leave();
    return newHandle(null, nbytes, .zeroed);
}

fn downloadBytes(handle: u64, out_data: ?[*]u8, nbytes: usize) !void {
    try (try ready()).download(handle, out_data, nbytes);
}

export fn zord_vk_download_bytes(handle: u64, out_data: ?[*]u8, nbytes: usize) callconv(.c) i32 {
    enter();
    defer leave();
    return status(downloadBytes(handle, out_data, nbytes));
}

fn freeResident(handle: u64) !void {
    if (handle == 0) return;
    const s = try active();
    if (s.pending) return report("Cannot free a buffer while Vulkan work is pending", .{});
    try s.freeResident(handle);
}

export fn zord_vk_free(handle: u64) callconv(.c) void {
    enter();
    defer leave();
    _ = status(freeResident(handle));
}

fn destroyBuffer(handle: u64, buf_id: u64) !void {
    try checkContext(handle);
    if (buf_id == 0) return report("Invalid Vulkan resident handle", .{});
    try freeResident(buf_id);
}

export fn zord_vk_buf_destroy(handle: u64, buf_id: u64) callconv(.c) i32 {
    enter();
    defer leave();
    return status(destroyBuffer(handle, buf_id));
}

// Includes both explicit buffers and legacy upload/alloc handles.
export fn zord_vk_buf_count(handle: u64) callconv(.c) usize {
    enter();
    defer leave();
    checkContext(handle) catch return 0;
    return (active() catch return 0).residentCount();
}

fn batchControl(handle: u64, comptime method: anytype) !void {
    try method(try contextReady(handle));
}

export fn zord_vk_batch_begin(handle: u64) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchControl(handle, runtime.State.batchBegin));
}

export fn zord_vk_batch_barrier(handle: u64) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchControl(handle, runtime.State.batchBarrier));
}

export fn zord_vk_batch_submit(handle: u64) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchControl(handle, runtime.State.batchSubmit));
}

fn batchAbort(handle: u64) !void {
    try checkContext(handle);
    try (try active()).batchAbort();
}

export fn zord_vk_batch_abort(handle: u64) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchAbort(handle));
}

fn stats(handle: u64, total_submits: ?*u64, total_batched_dispatches: ?*u64) !void {
    try checkContext(handle);
    const s = try active();
    const submits = total_submits orelse return report("Total submits pointer is null", .{});
    const batched = total_batched_dispatches orelse return report("Total batched dispatches pointer is null", .{});
    if (submits == batched) return report("Stats pointers must be distinct", .{});
    submits.* = s.total_submits;
    batched.* = s.total_batched_dispatches;
}

export fn zord_vk_stats(handle: u64, total_submits: ?*u64, total_batched_dispatches: ?*u64) callconv(.c) i32 {
    enter();
    defer leave();
    return status(stats(handle, total_submits, total_batched_dispatches));
}

fn batchGemv(handle: u64, x: u64, w: u64, y: u64, b: i32, k: i32, n: i32) !void {
    try (try contextReady(handle)).batchGemv(x, w, y, try positive(b), try positive(k), try positive(n));
}

export fn zord_vk_batch_gemv(handle: u64, x: u64, w: u64, y: u64, b: i32, k: i32, n: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchGemv(handle, x, w, y, b, k, n));
}

export fn zord_vk_batch_gemv_bf16(handle: u64, x: u64, w: u64, y: u64, b: i32, k: i32, n: i32) callconv(.c) i32 {
    return zord_vk_batch_gemv(handle, x, w, y, b, k, n);
}

fn batchLmHeadArgmax(handle: u64, x: u64, y: u64, k: u32, mode: u32, shards: ?[*]const common.ArgmaxShard, count: u32) !void {
    const weights = shards orelse return report("lm_head shards pointer is null", .{});
    try (try contextReady(handle)).batchLmHeadArgmax(x, y, k, mode, weights[0..count]);
}

// The same ABI handles a single BF16 matrix, BF16 row shards, or affine shards.
// A shard's bits field is zero for BF16 and 4/6/8 for packed affine.
export fn zord_vk_batch_lm_head_argmax_bf16(handle: u64, x: u64, y: u64, k: u32, mode: u32, shards: ?[*]const common.ArgmaxShard, count: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchLmHeadArgmax(handle, x, y, k, mode, shards, count));
}

fn batchQmm(handle: u64, ids: [5]u64, b: i32, k: i32, n: i32, bits: i32, group_size: i32, mode: runtime.State.QmmMeta) !void {
    try (try contextReady(handle)).batchQmm(ids, try positive(b), try positive(k), try positive(n), try positive(bits), try positive(group_size), mode);
}

export fn zord_vk_batch_qmm(handle: u64, x: u64, w: u64, sc: u64, bi: u64, y: u64, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchQmm(handle, .{ x, w, sc, bi, y }, b, k, n, bits, group_size, .fp32));
}

export fn zord_vk_batch_qmm_bf16(handle: u64, x: u64, w: u64, sc: u64, bi: u64, y: u64, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchQmm(handle, .{ x, w, sc, bi, y }, b, k, n, bits, group_size, .bf16));
}

export fn zord_vk_batch_qmm_fp16(handle: u64, x: u64, w: u64, sc: u64, bi: u64, y: u64, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchQmm(handle, .{ x, w, sc, bi, y }, b, k, n, bits, group_size, .fp16));
}

// Like legacy resident affine QMM, infer FP16 or FP32 per metadata buffer.
export fn zord_vk_batch_qmm_dense_affine(handle: u64, x: u64, w: u64, sc: u64, bi: u64, y: u64, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchQmm(handle, .{ x, w, sc, bi, y }, b, k, n, bits, group_size, .infer_fp16_or_fp32));
}

export fn zord_vk_batch_qmm_dense_affine_bf16(handle: u64, x: u64, w: u64, sc: u64, bi: u64, y: u64, b: i32, k: i32, n: i32, bits: i32, group_size: i32) callconv(.c) i32 {
    return zord_vk_batch_qmm_bf16(handle, x, w, sc, bi, y, b, k, n, bits, group_size);
}

fn batchRmsGemv(handle: u64, ids: [4]u64, b: i32, k: i32, n: i32, eps: f32, shift: u32, mode: u32) !void {
    try (try contextReady(handle)).batchRmsGemv(ids, try positive(b), try rmsProjection(k, n, eps, shift, mode));
}

export fn zord_vk_batch_rmsnorm_gemv_bf16(handle: u64, x: u64, norm: u64, w: u64, y: u64, b: i32, k: i32, n: i32, eps: f32, shift: u32, mode: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchRmsGemv(handle, .{ x, norm, w, y }, b, k, n, eps, shift, mode));
}

fn batchRmsQmm(handle: u64, ids: [6]u64, b: i32, k: i32, n: i32, eps: f32, shift: u32, mode: u32, bits: u32, group: u32, sm: u32, bm: u32) !void {
    try (try contextReady(handle)).batchRmsQmm(ids, try positive(b), .{
        .rms = try rmsProjection(k, n, eps, shift, mode),
        .group = group,
        .bits = bits,
        .scale_mode = sm,
        .bias_mode = bm,
    });
}

export fn zord_vk_batch_rmsnorm_qmm_affine(handle: u64, x: u64, norm: u64, w: u64, sc: u64, bi: u64, y: u64, b: i32, k: i32, n: i32, eps: f32, shift: u32, mode: u32, bits: u32, group: u32, sm: u32, bm: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchRmsQmm(handle, .{ x, norm, w, sc, bi, y }, b, k, n, eps, shift, mode, bits, group, sm, bm));
}

fn batchFusedMoe(handle: u64, ids: [10]u64, config: ?*const common.ExpertPush) !void {
    try (try contextReady(handle)).batchFusedMoe(ids, (config orelse return report("Expert config pointer is null", .{})).*);
}

export fn zord_vk_batch_fused_moe_in_sram(handle: u64, x: u64, gw: u64, gs: u64, gb: u64, dw: u64, ds: u64, db: u64, signs: u64, router: u64, y: u64, config: ?*const common.ExpertPush) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchFusedMoe(handle, .{ x, gw, gs, gb, dw, ds, db, signs, router, y }, config));
}

fn batchFusedExl3(handle: u64, ids: ?*const [15]u64, config: ?*const common.Exl3ExpertPush) !void {
    const buffers = (ids orelse return report("EXL3 expert IDs pointer is null", .{})).*;
    const push = (config orelse return report("EXL3 expert config pointer is null", .{})).*;
    try (try contextReady(handle)).batchFusedExl3(buffers, push);
}

export fn zord_vk_batch_fused_moe_in_sram_exl3(handle: u64, ids: ?*const [15]u64, config: ?*const common.Exl3ExpertPush) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchFusedExl3(handle, ids, config));
}

fn indexedMoe(handle: u64, ids: ?*const [9]u64, config: ?*const common.IndexedMoePush, is_exl3: bool) !void {
    const buffers = (ids orelse return report("Indexed MoE handles pointer is null", .{})).*;
    const push = (config orelse return report("Indexed MoE config pointer is null", .{})).*;
    try (try contextReady(handle)).batchIndexedMoe(buffers, push, is_exl3);
}

export fn zord_vk_batch_fused_moe_indexed_affine(handle: u64, ids: ?*const [9]u64, config: ?*const common.IndexedMoePush) callconv(.c) i32 {
    enter();
    defer leave();
    return status(indexedMoe(handle, ids, config, false));
}

export fn zord_vk_batch_fused_moe_indexed_exl3(handle: u64, ids: ?*const [9]u64, config: ?*const common.IndexedMoePush) callconv(.c) i32 {
    enter();
    defer leave();
    return status(indexedMoe(handle, ids, config, true));
}

export fn zord_vk_storage_buffer_limits(handle: u64, range: ?*u32, alignment: ?*usize) callconv(.c) i32 {
    enter();
    defer leave();
    const s = contextReady(handle) catch |err| return status(err);
    const size = range orelse return status(report("Storage buffer range output pointer is null", .{}));
    const align_out = alignment orelse return status(report("Storage buffer alignment output pointer is null", .{}));
    size.* = s.storageBufferRange();
    align_out.* = s.storageBufferAlignment();
    return 0;
}

fn batchRmsNorm(handle: u64, x: u64, w: u64, y: u64, rows: i32, cols: i32, eps: f32, add_one: i32, per_row: bool) !void {
    if (!std.math.isFinite(eps) or eps < 0) return report("RMS epsilon must be finite and nonnegative", .{});
    if (add_one != 0 and add_one != 1) return report("RMS add_one must be 0 or 1", .{});
    try (try contextReady(handle)).batchRmsNorm(x, w, y, try positive(rows), try positive(cols), eps, @intCast(add_one), per_row);
}

export fn zord_vk_batch_rmsnorm(handle: u64, x: u64, w: u64, y: u64, rows: i32, cols: i32, eps: f32, add_one: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchRmsNorm(handle, x, w, y, rows, cols, eps, add_one, false));
}

export fn zord_vk_batch_rmsnorm_per_row(handle: u64, x: u64, w: u64, y: u64, rows: i32, cols: i32, eps: f32, add_one: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchRmsNorm(handle, x, w, y, rows, cols, eps, add_one, true));
}

fn batchHc(handle: u64, ids: [8]u64, b: i32, hc_count: i32, hidden: i32, eps: f32, has_inj: i32, concat: bool, modes: [3]i32) !void {
    if (hc_count != 4) return report("Vulkan HC requires four streams", .{});
    if (!std.math.isFinite(eps) or eps < 0) return report("RMS epsilon must be finite and nonnegative", .{});
    if (has_inj != 0 and has_inj != 1) return report("HC has_inj must be 0 or 1", .{});
    var rounding: [3]u32 = undefined;
    for (modes, &rounding) |mode, *dst| {
        if (mode < 0 or mode > 2) return report("HC rounding mode must be 0 (FP32), 1 (BF16) or 2 (FP16)", .{});
        dst.* = @intCast(mode);
    }
    try (try contextReady(handle)).batchHc(ids, try positive(b), try positive(hidden), eps, has_inj != 0, concat, rounding);
}

export fn zord_vk_batch_hc_gated_residual(handle: u64, h: u64, norm: u64, down: u64, up: u64, inj: u64, xout: u64, hprev: u64, injout: u64, b: i32, hc_count: i32, hidden: i32, eps: f32, has_inj: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchHc(handle, .{ h, norm, down, up, inj, xout, hprev, injout }, b, hc_count, hidden, eps, has_inj, false, .{ 0, 0, 0 }));
}

export fn zord_vk_batch_hc_gated_residual_typed(handle: u64, h: u64, norm: u64, down: u64, up: u64, inj: u64, xout: u64, hprev: u64, injout: u64, b: i32, hc_count: i32, hidden: i32, eps: f32, has_inj: i32, input_mode: i32, down_mode: i32, inject_mode: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchHc(handle, .{ h, norm, down, up, inj, xout, hprev, injout }, b, hc_count, hidden, eps, has_inj, false, .{ input_mode, down_mode, inject_mode }));
}

export fn zord_vk_batch_hc_gated_residual_concat(handle: u64, h: u64, norm: u64, down_inject: u64, up: u64, xout: u64, hprev: u64, injout: u64, b: i32, hidden: i32, eps: f32, input_mode: i32, down_mode: i32, inject_mode: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchHc(handle, .{ h, norm, down_inject, up, 0, xout, hprev, injout }, b, 4, hidden, eps, 1, true, .{ input_mode, down_mode, inject_mode }));
}

fn batchExl3(handle: u64, ids: [7]u64, b: i32, k: i32, n: i32, rate_x2: i32, rounding: i32) !void {
    if (rounding < 0 or rounding > 2)
        return report("EXL3 rounding must be 0 (FP32), 1 (BF16) or 2 (FP16)", .{});
    try (try contextReady(handle)).batchExl3(ids, try positive(b), try positive(k), try positive(n), try positive(rate_x2), @intCast(rounding));
}

export fn zord_vk_batch_exl3(handle: u64, x: u64, trellis: u64, suh: u64, svh: u64, outsc: u64, y: u64, b: i32, k: i32, n: i32, rate_x2: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchExl3(handle, .{ x, trellis, suh, svh, outsc, 0, y }, b, k, n, rate_x2, 0));
}

export fn zord_vk_batch_exl3_mul1_qmm(handle: u64, x: u64, trellis: u64, suh: u64, svh: u64, outsc: u64, y: u64, b: i32, k: i32, n: i32, rate_x2: i32) callconv(.c) i32 {
    return zord_vk_batch_exl3(handle, x, trellis, suh, svh, outsc, y, b, k, n, rate_x2);
}

// FP32 storage throughout. Optional FP32 scale and bias vectors are length N.
// Round the scaled projection, add the separately rounded bias, round again.
export fn zord_vk_batch_exl3_mul1_qmm_epilogue(handle: u64, x: u64, trellis: u64, suh: u64, svh: u64, outsc: u64, bias: u64, y: u64, b: i32, k: i32, n: i32, rate_x2: i32, rounding: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchExl3(handle, .{ x, trellis, suh, svh, outsc, bias, y }, b, k, n, rate_x2, rounding));
}

fn batchElementwise(handle: u64, comptime kernel: runtime.Kernel, inputs: []const u64, out: u64, count: i32) !void {
    try (try contextReady(handle)).batchElementwise(kernel, inputs, out, try positive(count));
}

export fn zord_vk_batch_fused_swiglu(handle: u64, gate: u64, up: u64, out: u64, count: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchElementwise(handle, .swiglu_split, &.{ gate, up }, out, count));
}

export fn zord_vk_batch_round_bf16(handle: u64, x: u64, y: u64, count: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchElementwise(handle, .round_bf16, &.{x}, y, count));
}

fn batchPointwise(handle: u64, x: u64, other: u64, out: u64, op: i32, rows: i32, width: i32, stride: i32, start: i32, modes: i32) !void {
    if (op < 0 or stride < 0 or start < 0 or modes < 0) return report("Vulkan pointwise parameters must be nonnegative", .{});
    try (try contextReady(handle)).batchPointwise(x, other, out, @intCast(op), try positive(rows), try positive(width), @intCast(stride), @intCast(start), @intCast(modes));
}

export fn zord_vk_batch_pointwise(handle: u64, x: u64, other: u64, out: u64, op: i32, rows: i32, width: i32, stride: i32, start: i32, modes: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchPointwise(handle, x, other, out, op, rows, width, stride, start, modes));
}

export fn zord_vk_batch_add(handle: u64, x: u64, y: u64, out: u64, count: i32) callconv(.c) i32 {
    return zord_vk_batch_pointwise(handle, x, y, out, 0, 1, count, 0, 0, 0);
}

fn batchGdn(handle: u64, ids: [8]u64, batch: i32, hk: i32, hv: i32, dk: i32, dv: i32, modes: u32) !void {
    try (try contextReady(handle)).batchGdn(ids, try positive(batch), try positive(hk), try positive(hv), try positive(dk), try positive(dv), modes);
}

export fn zord_vk_batch_gdn_decode_step(handle: u64, q: u64, k: u64, v: u64, a: u64, b: u64, params: u64, rec: u64, out: u64, batch: i32, hk: i32, hv: i32, dk: i32, dv: i32, modes: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchGdn(handle, .{ q, k, v, a, b, params, rec, out }, batch, hk, hv, dk, dv, modes));
}

fn batchGatedRms(handle: u64, ids: [4]u64, rows: i32, dim: i32, eps: f32) !void {
    try (try contextReady(handle)).batchGatedRms(ids, try positive(rows), try positive(dim), eps);
}

export fn zord_vk_batch_fused_rmsnorm_gated_sigmoid(handle: u64, x: u64, gate: u64, w: u64, out: u64, rows: i32, dim: i32, eps: f32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchGatedRms(handle, .{ x, gate, w, out }, rows, dim, eps));
}

fn batchRope(handle: u64, ids: [4]u64, heads: i32, seq: i32, dim: i32, rot: i32, offset: i32) !void {
    if (offset < 0) return report("RoPE offset must be nonnegative", .{});
    try (try contextReady(handle)).batchRope(ids, try positive(heads), try positive(seq), try positive(dim), try positive(rot), @intCast(offset));
}

export fn zord_vk_batch_rope_mrope(handle: u64, x: u64, phase: u64, axes: u64, out: u64, heads: i32, seq: i32, dim: i32, rot: i32, offset: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchRope(handle, .{ x, phase, axes, out }, heads, seq, dim, rot, offset));
}

fn batchKvAppend(handle: u64, ids: [4]u64, heads: i32, dk: i32, dv: i32, pos: i32) !void {
    if (pos < 0) return report("KV position must be nonnegative", .{});
    try (try contextReady(handle)).batchKvAppend(ids, try positive(heads), try positive(dk), try positive(dv), @intCast(pos));
}

export fn zord_vk_batch_kv_append(handle: u64, k: u64, v: u64, keys: u64, values: u64, heads: i32, dk: i32, dv: i32, pos: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchKvAppend(handle, .{ k, v, keys, values }, heads, dk, dv, pos));
}

fn batchSdpa(handle: u64, ids: [4]u64, b: i32, h: i32, hk: i32, seq: i32, dk: i32, dv: i32, scale: f32, token_major: u32, bf16: u32) !void {
    try (try contextReady(handle)).batchSdpa(ids, try positive(b), .{
        .heads = try positive(h),
        .kv_heads = try positive(hk),
        .seq = try positive(seq),
        .width = try positive(dk),
        .value_width = try positive(dv),
        .scale = scale,
        .token_major = token_major,
        .bf16 = bf16,
    });
}

export fn zord_vk_batch_sdpa_decode(handle: u64, q: u64, keys: u64, values: u64, out: u64, b: i32, heads: i32, kv_heads: i32, seq: i32, dk: i32, dv: i32, scale: f32, token_major: u32, bf16: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchSdpa(handle, .{ q, keys, values, out }, b, heads, kv_heads, seq, dk, dv, scale, token_major, bf16));
}

fn batchSdpaStream(handle: u64, ids: [5]u64, heads: i32, hk: i32, seq: i32, dk: i32, dv: i32, scale: f32, bf16: u32, first: u32, last: u32, values: u32) !void {
    try (try contextReady(handle)).batchSdpaStream(ids, .{ .sdpa = .{
        .heads = try positive(heads),
        .kv_heads = try positive(hk),
        .seq = try positive(seq),
        .width = try positive(dk),
        .value_width = try positive(dv),
        .scale = scale,
        .token_major = 1,
        .bf16 = bf16,
    }, .first = first, .last = last, .value_pass = values });
}

export fn zord_vk_batch_sdpa_stream(handle: u64, q: u64, k: u64, v: u64, out: u64, carry: u64, heads: i32, hk: i32, seq: i32, dk: i32, dv: i32, scale: f32, bf16: u32, first: u32, last: u32, values: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchSdpaStream(handle, .{ q, k, v, out, carry }, heads, hk, seq, dk, dv, scale, bf16, first, last, values));
}

fn batchVec(handle: u64, ids: [4]u64, op: u32, rows: i32, width: i32, streams: i32, modes: u32, index: u32) !void {
    try (try contextReady(handle)).batchVec(ids, op, try positive(rows), try positive(width), try positive(streams), modes, index);
}

export fn zord_vk_batch_silu_mul_or_add(handle: u64, a: u64, b: u64, c: u64, out: u64, op: u32, rows: i32, width: i32, streams: i32, modes: u32, index: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchVec(handle, .{ a, b, c, out }, op, rows, width, streams, modes, index));
}

fn batchRouter(handle: u64, ids: [4]u64, rows: i32, experts: i32, top_k: i32, mode: u32, normalize: u32) !void {
    try (try contextReady(handle)).batchRouter(ids, try positive(rows), try positive(experts), try positive(top_k), mode, normalize);
}

export fn zord_vk_batch_topk_router(handle: u64, logits: u64, bias: u64, ids: u64, weights: u64, rows: i32, experts: i32, top_k: i32, mode: u32, normalize: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchRouter(handle, .{ logits, bias, ids, weights }, rows, experts, top_k, mode, normalize));
}

fn batchCopy(handle: u64, src: u64, dst: u64, rows: i32, width: i32, src_stride: i32, dst_stride: i32, src_start: i32, dst_start: i32) !void {
    if (src_stride < 0 or src_start < 0 or dst_start < 0) return report("Tensor copy offsets must be nonnegative", .{});
    try (try contextReady(handle)).batchCopy(src, dst, try positive(rows), try positive(width), @intCast(src_stride), try positive(dst_stride), @intCast(src_start), @intCast(dst_start));
}

export fn zord_vk_batch_tensor_copy(handle: u64, src: u64, dst: u64, rows: i32, width: i32, src_stride: i32, dst_stride: i32, src_start: i32, dst_start: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchCopy(handle, src, dst, rows, width, src_stride, dst_stride, src_start, dst_start));
}

fn batchGdnConv(handle: u64, ids: [5]u64, width: i32, taps: i32, mode: u32, dilation: i32) !void {
    try (try contextReady(handle)).batchGdnConv(ids, try positive(width), try positive(taps), mode, try positive(dilation));
}

export fn zord_vk_batch_gdn_conv(handle: u64, x: u64, taps_buffer: u64, prev: u64, next: u64, out: u64, width: i32, taps: i32, mode: u32, dilation: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchGdnConv(handle, .{ x, taps_buffer, prev, next, out }, width, taps, mode, dilation));
}

fn batchFeatureMix(handle: u64, ids: [4]u64, rows: i32, width: i32, signed_sqrt: u32) !void {
    try (try contextReady(handle)).batchFeatureMix(ids, try positive(rows), try positive(width), signed_sqrt);
}

export fn zord_vk_batch_feature_mix(handle: u64, k: u64, q: u64, v: u64, out: u64, rows: i32, width: i32, signed_sqrt: u32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchFeatureMix(handle, .{ k, q, v, out }, rows, width, signed_sqrt));
}

fn batchFwht(handle: u64, ids: [3]u64, count: i32) !void {
    try (try contextReady(handle)).batchFwht(ids, try positive(count));
}

export fn zord_vk_batch_fwht64_signed(handle: u64, x: u64, signs: u64, out: u64, count: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchFwht(handle, .{ x, signs, out }, count));
}

fn batchMlaPack(handle: u64, ids: [4]u64, seq: i32, heads: i32, nope: i32, dr: i32, dv: i32) !void {
    try (try contextReady(handle)).batchMlaPack(ids, try positive(seq), try positive(heads), try positive(nope), try positive(dr), try positive(dv));
}

export fn zord_vk_batch_mla_pack(handle: u64, kv: u64, shared_rope: u64, keys: u64, values: u64, seq: i32, heads: i32, nope: i32, dr: i32, dv: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(batchMlaPack(handle, .{ kv, shared_rope, keys, values }, seq, heads, nope, dr, dv));
}

fn moeForward(handles: [7]u64, x: ?[*]const f32, out: ?[*]f32, m: i32, h: i32, i: i32, gu_bits: i32, dn_bits: i32, group_size: i32) !void {
    try (try ready()).moeForward(handles, @ptrCast(x), @ptrCast(out), try positive(m), try positive(h), try positive(i), try positive(gu_bits), try positive(dn_bits), try positive(group_size));
}

export fn zord_vk_moe_expert_forward_resident(gu_wq: u64, gu_sc: u64, gu_bi: u64, dn_wq: u64, dn_sc: u64, dn_bi: u64, signs: u64, x: ?[*]const f32, out: ?[*]f32, m: i32, h: i32, i: i32, gu_bits: i32, dn_bits: i32, group_size: i32) callconv(.c) i32 {
    enter();
    defer leave();
    return status(moeForward(.{ gu_wq, gu_sc, gu_bi, dn_wq, dn_sc, dn_bi, signs }, x, out, m, h, i, gu_bits, dn_bits, group_size));
}

fn shutdown() !void {
    if (state) |s| try s.close();
    state = null;
    context_handle = 0;
}

export fn zord_vk_destroy(handle: u64) callconv(.c) i32 {
    enter();
    defer leave();
    if (status(checkContext(handle)) != 0) return 1;
    return status(shutdown());
}

export fn zord_vk_shutdown() callconv(.c) void {
    enter();
    defer leave();
    _ = status(shutdown());
}
