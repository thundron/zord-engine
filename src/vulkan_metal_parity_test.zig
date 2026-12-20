const std = @import("std");
const metal = @import("metal.zig");
const vulkan = @import("vulkan.zig");
const qwen = @import("qwen4_vulkan.zig");

const heads = 16;
const kv_heads = 2;
const width = 256;
const rotary = 64;
const n_query = heads * width;
const n_kv = kv_heads * width;
const sequence = 7;

fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn pack(out: []u16, numbers: []const f32) void {
    for (out, numbers) |*dest, value| dest.* = @truncate(@as(u32, @bitCast(value)) >> 16);
}

fn fill(out: []f32, row: usize, prime: usize, divisor: f32) void {
    for (out, 0..) |*x, i| {
        const n: f32 = @floatFromInt((i * prime + (i / 32) + row * 17) % 31);
        x.* = (n - 15) / divisor;
    }
}

fn metalLaunch(enc: metal.Encoder, pipe: metal.Pipeline, inputs: []const metal.Binding, params: [8]u32, groups: usize, threads: usize) void {
    enc.setPipeline(pipe);
    for (inputs, 0..) |b, i| enc.setBuffer(i, b);
    enc.setBytes(inputs.len, std.mem.asBytes(&params));
    enc.dispatchGroups(.{ .width = groups }, .{ .width = threads });
}

test "synthetic Qwen4 QSA including BF16 rounding and causal cache agrees across Metal and Vulkan" {
    const t = std.testing;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const gpu = try metal.Device.init();
    defer gpu.deinit();
    const queue = try gpu.newQueue();
    defer queue.deinit();
    const lib = try gpu.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const prepare = try lib.pipeline(gpu, "qwen4_qsa_prepare");
    defer prepare.deinit();
    const attend = try lib.pipeline(gpu, "qwen4_qsa_online");
    defer attend.deinit();
    const dims = [_]usize{ 2 * n_query, n_kv, n_kv, width, width, n_query, sequence * n_kv, sequence * n_kv, n_query };
    var buffers: [dims.len]metal.Buffer = undefined;
    var opened: usize = 0;
    defer for (buffers[0..opened]) |buf| buf.deinit();
    for (dims, &buffers) |size, *buf| {
        buf.* = try gpu.newBuffer(size * @sizeOf(u16));
        opened += 1;
    }
    const qg, const key, const value, const q_norm, const k_norm, const q, const k_cache, const v_cache, const out = buffers;
    const freq = try gpu.newBuffer(rotary / 2 * @sizeOf(f32));
    defer freq.deinit();
    const inv_freq = std.mem.bytesAsSlice(f32, freq.contents());
    for (inv_freq, 0..) |*f, i| f.* = @floatCast(std.math.pow(f64, 10_000_000, -2.0 * @as(f64, @floatFromInt(i)) / rotary));

    var vk = try vulkan.Device.init();
    defer vk.deinit();
    var norms: [2 * width]f32 = undefined;
    var qg_values: [2 * n_query]f32 = undefined;
    var k_values: [n_kv]f32 = undefined;
    var v_values: [n_kv]f32 = undefined;
    var phase: [rotary / 2 + 1]f32 = undefined;
    var result: [n_query]f32 = undefined;
    // Use deliberately padded phase rows to exercise the matrix push ABI.
    const phase_pitch = rotary / 2 + 3;
    var slab_qg: [sequence][2 * n_query]f32 = undefined;
    var slab_k: [sequence][n_kv]f32 = undefined;
    var slab_v: [sequence][n_kv]f32 = undefined;
    var slab_phase: [sequence][phase_pitch]f32 = @splat(@splat(0));
    var slab_expected: [sequence][n_query]f32 = undefined;
    fill(norms[0..width], 0, 7, 512);
    fill(norms[width..], 1, 13, 512);
    pack(std.mem.bytesAsSlice(u16, q_norm.contents()), norms[0..width]);
    pack(std.mem.bytesAsSlice(u16, k_norm.contents()), norms[width..]);
    const vk_norm = try vk.upload(std.mem.asBytes(&norms));
    const bindings: qwen.QsaBindings = .{
        .qg = try vk.allocate(@sizeOf(@TypeOf(qg_values))),
        .key = try vk.allocate(@sizeOf(@TypeOf(k_values))),
        .value = try vk.allocate(@sizeOf(@TypeOf(v_values))),
        .norms = vk_norm,
        .phase = try vk.allocate(@sizeOf(@TypeOf(phase))),
        .q_rot = try vk.allocate(n_query * 4),
        .k_cache = try vk.allocate(sequence * n_kv * 4),
        .v_cache = try vk.allocate(sequence * n_kv * 4),
        .out = try vk.allocate(@sizeOf(@TypeOf(result))),
    };
    var max_err: f32 = 0;
    var max_signal: f32 = 0;
    for (0..sequence) |row| {
        const autorelease = metal.Pool.init();
        defer autorelease.deinit();
        fill(&qg_values, row, 11, 64);
        fill(&k_values, row * 2, 7, 64);
        fill(&v_values, row * 3, 29, 2048);
        const pos: f32 = @floatFromInt(row);
        for (phase[0 .. rotary / 2], inv_freq) |*f, inv| f.* = pos * inv;
        phase[rotary / 2] = @bitCast(@as(u32, @intCast(row)));
        slab_qg[row] = qg_values;
        slab_k[row] = k_values;
        slab_v[row] = v_values;
        slab_phase[row][0..phase.len].* = phase;
        pack(std.mem.bytesAsSlice(u16, qg.contents()), &qg_values);
        pack(std.mem.bytesAsSlice(u16, key.contents()), &k_values);
        pack(std.mem.bytesAsSlice(u16, value.contents()), &v_values);
        const cmd = try queue.commandBuffer();
        const enc = try cmd.encoder();
        const params = [8]u32{ heads, kv_heads, width, rotary, @intCast(row), @bitCast(pos), @bitCast(@as(f32, 1e-6)), 16 };
        metalLaunch(enc, prepare, &.{ qg.binding(), key.binding(), value.binding(), q_norm.binding(), k_norm.binding(), freq.binding(), q.binding(), k_cache.binding(), v_cache.binding() }, params, heads + kv_heads, 32);
        metalLaunch(enc, attend, &.{ qg.binding(), q.binding(), k_cache.binding(), v_cache.binding(), out.binding() }, params, heads, 128);
        enc.end();
        _ = try cmd.submitAndWait();

        const state = vk.state;
        try state.writeResident(bindings.qg, std.mem.asBytes(&qg_values).ptr, @sizeOf(@TypeOf(qg_values)), 0);
        try state.writeResident(bindings.key, std.mem.asBytes(&k_values).ptr, @sizeOf(@TypeOf(k_values)), 0);
        try state.writeResident(bindings.value, std.mem.asBytes(&v_values).ptr, @sizeOf(@TypeOf(v_values)), 0);
        try state.writeResident(bindings.phase, std.mem.asBytes(&phase).ptr, @sizeOf(@TypeOf(phase)), 0);
        try state.batchBegin();
        errdefer state.batchAbort() catch {};
        try qwen.recordQsa(state, bindings, @intCast(row));
        try state.batchSubmit();
        try state.download(bindings.out, std.mem.asBytes(&result).ptr, @sizeOf(@TypeOf(result)));
        slab_expected[row] = result;
        for (result, std.mem.bytesAsSlice(u16, out.contents())) |actual, expected_bits| {
            const expected = bf16(expected_bits);
            try t.expect(std.math.isFinite(actual) and std.math.isFinite(expected));
            max_signal = @max(max_signal, @abs(expected));
            max_err = @max(max_err, @abs(actual - expected));
        }
    }
    try t.expect(max_signal > 0.001);
    try t.expectApproxEqAbs(@as(f32, 0), max_err, 1e-4);

    const slab = qwen.QsaBindings{
        .qg = try vk.upload(std.mem.asBytes(&slab_qg)),
        .key = try vk.upload(std.mem.asBytes(&slab_k)),
        .value = try vk.upload(std.mem.asBytes(&slab_v)),
        .phase = try vk.upload(std.mem.asBytes(&slab_phase)),
        .norms = vk_norm,
        .q_rot = try vk.allocate(sequence * n_query * 4),
        .k_cache = try vk.allocate(sequence * n_kv * 4),
        .v_cache = try vk.allocate(sequence * n_kv * 4),
        .out = try vk.allocate(sequence * n_query * 4),
    };
    const state = vk.state;
    try state.batchBegin();
    errdefer state.batchAbort() catch {};
    try state.batchQwenNanoQsaPrepareRows(.{ slab.qg, slab.key, slab.value, slab.norms, slab.phase, slab.q_rot, slab.k_cache, slab.v_cache }, sequence - 1, sequence, phase_pitch);
    try state.batchBarrier();
    try state.batchQwenNanoQsaDecodeRows(.{ slab.q_rot, slab.k_cache, slab.v_cache, slab.qg, slab.out, slab.phase }, sequence - 1, sequence, phase_pitch);
    try state.batchSubmit();
    var slab_actual: @TypeOf(slab_expected) = undefined;
    try state.download(slab.out, std.mem.asBytes(&slab_actual).ptr, @sizeOf(@TypeOf(slab_actual)));
    for (&slab_expected, &slab_actual) |*want, *got| try t.expectEqualSlices(f32, want, got);
}
