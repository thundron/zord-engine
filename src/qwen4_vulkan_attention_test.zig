const std = @import("std");
const vulkan = @import("vulkan.zig");
const qwen = @import("qwen4_vulkan.zig");
const testing = std.testing;
const Id = u64;

fn openDevice() !vulkan.Device {
    return vulkan.Device.init() catch |err| {
        std.log.err("Vulkan GPU required for this suite: {s}", .{vulkan.lastError()});
        return err;
    };
}

fn fill(out: []f32, step: usize, prime: usize, divisor: f32) void {
    for (out, 0..) |*x, i| {
        const n: f32 = @floatFromInt((i * prime + (i / 257) * 13 + step * 17) % 211);
        x.* = (n - 105) / divisor;
    }
}

fn allocWords(gpu: *vulkan.Device, words: usize) !Id {
    return gpu.allocateUninitialized(words * @sizeOf(f32));
}

fn upload(gpu: *vulkan.Device, values: []const f32) !Id {
    return gpu.upload(std.mem.sliceAsBytes(values));
}

fn overwrite(gpu: *vulkan.Device, id: Id, values: []const f32) !void {
    const bytes = std.mem.sliceAsBytes(values);
    try gpu.state.writeResident(id, bytes.ptr, bytes.len, 0);
}

fn download(gpu: *vulkan.Device, id: Id, values: []f32) !void {
    const bytes = std.mem.sliceAsBytes(values);
    try gpu.state.download(id, bytes.ptr, bytes.len);
}

fn roundResident(state: anytype, id: Id, words: u32) !void {
    try state.batchPointwise(id, 0, id, 1, 1, words, 0, 0, 1);
}

test "fused Nano GDN matches separate Vulkan kernels across decode and reset" {
    const key_heads = 16;
    const value_heads = 32;
    const width = 128;
    const taps = 4;
    const qk_words = key_heads * width;
    const out_words = value_heads * width;
    const raw_words = 2 * qk_words + out_words;
    const state_words = out_words * width;
    var gpu = try openDevice();
    defer gpu.deinit();
    const state = gpu.state;

    var weights: [raw_words * taps]f32 = undefined;
    var gating: [out_words]f32 = undefined;
    var params: [2 * value_heads]f32 = undefined;
    var norm: [width]f32 = undefined;
    fill(&weights, 1, 3, 512);
    fill(&gating, 2, 7, 64);
    fill(&params, 3, 5, 64);
    fill(&norm, 4, 17, 256);
    const weights_id = try upload(&gpu, &weights);
    const gating_id = try upload(&gpu, &gating);
    const params_id = try upload(&gpu, &params);
    const norm_id = try upload(&gpu, &norm);

    const raw = try allocWords(&gpu, raw_words);
    const a = try allocWords(&gpu, value_heads);
    const b = try allocWords(&gpu, value_heads);
    const tails = [2][2]Id{
        .{ try allocWords(&gpu, raw_words * (taps - 1)), try allocWords(&gpu, raw_words * (taps - 1)) },
        .{ try allocWords(&gpu, raw_words * (taps - 1)), try allocWords(&gpu, raw_words * (taps - 1)) },
    };
    const conv = try allocWords(&gpu, raw_words);
    const packed_qkv = try allocWords(&gpu, raw_words + 2 * value_heads);
    const q = try allocWords(&gpu, qk_words);
    const k = try allocWords(&gpu, qk_words);
    const v = try allocWords(&gpu, out_words);
    const rec = [2]Id{ try allocWords(&gpu, state_words), try allocWords(&gpu, state_words) };
    const recurrent_y = [2]Id{ try allocWords(&gpu, out_words), try allocWords(&gpu, out_words) };
    const result = [2]Id{ try allocWords(&gpu, out_words), try allocWords(&gpu, out_words) };
    var raw_data: [raw_words]f32 = undefined;
    var a_data: [value_heads]f32 = undefined;
    var b_data: [value_heads]f32 = undefined;
    var expected: [out_words]f32 = undefined;
    var actual: [out_words]f32 = undefined;
    const expected_rec = try testing.allocator.alloc(f32, state_words);
    defer testing.allocator.free(expected_rec);
    const actual_rec = try testing.allocator.alloc(f32, state_words);
    defer testing.allocator.free(actual_rec);

    for ([_]usize{ 0, 1, 2, 0 }, 0..) |pos, step| {
        const parity = pos % 2;
        const reset = pos == 0;
        fill(&raw_data, step, 11, 64);
        fill(&a_data, step, 19, 13);
        fill(&b_data, step, 23, 19);
        try overwrite(&gpu, raw, &raw_data);
        try overwrite(&gpu, a, &a_data);
        try overwrite(&gpu, b, &b_data);

        try state.batchBegin();
        errdefer state.batchAbort() catch {};
        try state.batchQwenNanoGdnPrepare(.{ raw, weights_id, tails[1][1 - parity], tails[1][parity], packed_qkv, a, b, params_id }, reset);
        try state.batchBarrier();
        try state.batchQwenNanoGdnRecur(.{ packed_qkv, rec[1], recurrent_y[1] }, reset);
        try state.batchBarrier();
        try state.batchQwenNanoGdnRms(.{ recurrent_y[1], gating_id, norm_id, result[1] });

        // The reference rounds A/B in place only after the fused path reads
        // them, then uses a split convolution and explicit clear on reset.
        try state.batchBarrier();
        try roundResident(state, a, value_heads);
        try roundResident(state, b, value_heads);
        try state.batchGdnConv(.{ raw, weights_id, if (reset) 0 else tails[0][1 - parity], tails[0][parity], conv }, raw_words, taps, 1, 1);
        if (reset) try state.batchCopy(0, rec[0], 1, state_words, 0, state_words, 0, 0);
        try state.batchBarrier();
        try state.batchPointwise(conv, 0, q, 2, 1, qk_words, raw_words, 0, 0);
        try state.batchPointwise(conv, 0, k, 2, 1, qk_words, raw_words, qk_words, 0);
        try state.batchPointwise(conv, 0, v, 2, 1, out_words, raw_words, 2 * qk_words, 0);
        try state.batchBarrier();
        try state.batchGdn(.{ q, k, v, a, b, params_id, rec[0], recurrent_y[0] }, 1, key_heads, value_heads, width, width, 0x15);
        try state.batchBarrier();
        try state.batchGatedRms(.{ recurrent_y[0], gating_id, norm_id, result[0] }, value_heads, width, 1e-6);
        try state.batchBarrier();
        try roundResident(state, result[0], out_words);
        try state.batchSubmit();

        try download(&gpu, result[0], &expected);
        try download(&gpu, result[1], &actual);
        try testing.expectEqualSlices(f32, &expected, &actual);
        try download(&gpu, rec[0], expected_rec);
        try download(&gpu, rec[1], actual_rec);
        for (expected_rec, actual_rec) |want, got| try testing.expectApproxEqAbs(want, got, 1e-7);
    }
}

test "fused Nano QSA matches separate Vulkan kernels across SDPA tiles" {
    const heads = 16;
    const kv_heads = 2;
    const width = 256;
    const rotary = 64;
    const q_words = heads * width;
    const kv_words = kv_heads * width;
    const cache_words = 105 * kv_words;
    var gpu = try openDevice();
    defer gpu.deinit();
    const state = gpu.state;

    var norms: [2 * width]f32 = undefined;
    fill(norms[0..width], 1, 5, 512);
    fill(norms[width..], 2, 17, 512);
    const norms_id = try upload(&gpu, &norms);
    const q_norm = try upload(&gpu, norms[0..width]);
    const k_norm = try upload(&gpu, norms[width..]);
    const qg_id = try allocWords(&gpu, 2 * q_words);
    const key_id = try allocWords(&gpu, kv_words);
    const val_id = try allocWords(&gpu, kv_words);
    const phase_id = try allocWords(&gpu, rotary / 2 + 1);
    const q_id = try allocWords(&gpu, q_words);
    const k_id = try allocWords(&gpu, kv_words);
    const gate = try allocWords(&gpu, q_words);
    const k_rot = try allocWords(&gpu, kv_words);
    const q_rot = [2]Id{ try allocWords(&gpu, q_words), try allocWords(&gpu, q_words) };
    const result = [2]Id{ try allocWords(&gpu, q_words), try allocWords(&gpu, q_words) };
    const seeded = try testing.allocator.alloc(f32, cache_words);
    defer testing.allocator.free(seeded);
    // Seed both caches, including the future suffix. The long causal reads
    // must not use that suffix, and KV append must only change one position.
    fill(seeded, 3, 11, 64);
    const k_cache = [2]Id{ try upload(&gpu, seeded), try upload(&gpu, seeded) };
    fill(seeded, 4, 7, 512);
    const v_cache = [2]Id{ try upload(&gpu, seeded), try upload(&gpu, seeded) };
    var qg: [2 * q_words]f32 = undefined;
    var key: [kv_words]f32 = undefined;
    var val: [kv_words]f32 = undefined;
    var phase: [rotary / 2 + 1]f32 = undefined;
    var expected: [q_words]f32 = undefined;
    var actual: [q_words]f32 = undefined;
    const other_cache = try testing.allocator.alloc(f32, cache_words);
    defer testing.allocator.free(other_cache);

    for ([_]u32{ 0, 7, 63, 64, 99, 0 }, 0..) |pos, step| {
        fill(&qg, step, 19, 64);
        fill(&key, step, 13, 64);
        fill(&val, step, 23, 512);
        for (phase[0 .. rotary / 2], 0..) |*angle, i| {
            const freq: f32 = @floatCast(std.math.pow(f64, 10_000_000, -2.0 * @as(f64, @floatFromInt(i)) / rotary));
            angle.* = @as(f32, @floatFromInt(pos)) * freq;
        }
        try overwrite(&gpu, qg_id, &qg);
        try overwrite(&gpu, key_id, &key);
        try overwrite(&gpu, val_id, &val);
        phase[rotary / 2] = @bitCast(pos);
        try overwrite(&gpu, phase_id, &phase);
        try state.batchBegin();
        errdefer state.batchAbort() catch {};
        try qwen.recordQsa(state, .{
            .qg = qg_id,
            .key = key_id,
            .value = val_id,
            .norms = norms_id,
            .phase = phase_id,
            .q_rot = q_rot[1],
            .k_cache = k_cache[1],
            .v_cache = v_cache[1],
            .out = result[1],
        }, pos);

        try state.batchPointwise(qg_id, 0, q_id, 2, heads, width, 2 * width, 0, 0);
        try state.batchPointwise(qg_id, 0, gate, 2, heads, width, 2 * width, width, 0);
        try state.batchRmsNorm(key_id, k_norm, k_id, kv_heads, width, 1e-6, 1, false);
        try state.batchBarrier();
        try state.batchRmsNorm(q_id, q_norm, q_id, heads, width, 1e-6, 1, false);
        try state.batchBarrier();
        try roundResident(state, q_id, q_words);
        try roundResident(state, k_id, kv_words);
        try state.batchBarrier();
        try state.batchRope(.{ q_id, phase_id, 0, q_rot[0] }, heads, 1, width, rotary, 0);
        try state.batchRope(.{ k_id, phase_id, 0, k_rot }, kv_heads, 1, width, rotary, 0);
        try state.batchBarrier();
        try roundResident(state, q_rot[0], q_words);
        try roundResident(state, k_rot, kv_words);
        try state.batchBarrier();
        try state.batchKvAppend(.{ k_rot, val_id, k_cache[0], v_cache[0] }, kv_heads, width, width, pos);
        try state.batchBarrier();
        try state.batchSdpa(.{ q_rot[0], k_cache[0], v_cache[0], result[0] }, 1, .{
            .heads = heads,
            .kv_heads = kv_heads,
            .seq = pos + 1,
            .width = width,
            .value_width = width,
            .scale = 1.0 / @sqrt(@as(f32, width)),
            .token_major = 1,
        });
        try state.batchBarrier();
        try roundResident(state, result[0], q_words);
        try state.batchBarrier();
        try state.batchVec(.{ result[0], gate, 0, result[0] }, 1, 1, q_words, 1, 1, 0);
        try state.batchSubmit();
        try download(&gpu, result[0], &expected);
        try download(&gpu, result[1], &actual);
        try testing.expectEqualSlices(f32, &expected, &actual);
        for ([_][2]Id{ k_cache, v_cache }) |cache| {
            try download(&gpu, cache[0], seeded);
            try download(&gpu, cache[1], other_cache);
            try testing.expectEqualSlices(f32, seeded, other_cache);
        }
    }
}
