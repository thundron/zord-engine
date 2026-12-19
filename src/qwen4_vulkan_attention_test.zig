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
    const ba = try allocWords(&gpu, 2 * value_heads);
    const tails = [2][2]Id{
        .{ try allocWords(&gpu, raw_words * (taps - 1)), try allocWords(&gpu, raw_words * (taps - 1)) },
        .{ try allocWords(&gpu, raw_words * (taps - 1)), try allocWords(&gpu, raw_words * (taps - 1)) },
    };
    const fused_tails = [2]Id{ try allocWords(&gpu, raw_words * (taps - 1)), try allocWords(&gpu, raw_words * (taps - 1)) };
    const fused_next_tail = try allocWords(&gpu, raw_words * (taps - 1));
    const fused_rec = try allocWords(&gpu, state_words);
    const fused_next_rec = try allocWords(&gpu, state_words);
    const fused_out = try allocWords(&gpu, out_words);
    const slab_steps = 3;
    const slab_out = try allocWords(&gpu, slab_steps * out_words);
    const slab_rec = try allocWords(&gpu, state_words);
    const slab_tail = try allocWords(&gpu, raw_words * (taps - 1));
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
    var expected_tail: [raw_words * (taps - 1)]f32 = undefined;
    var actual_tail: [raw_words * (taps - 1)]f32 = undefined;
    var slab_raw: [slab_steps * raw_words]f32 = undefined;
    var slab_z: [slab_steps * out_words]f32 = undefined;
    var slab_ba: [slab_steps * 2 * value_heads]f32 = undefined;
    var slab_expected: [slab_steps * out_words]f32 = undefined;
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
        const packed_ba = a_data ++ b_data;
        try overwrite(&gpu, ba, &packed_ba);
        if (step < slab_steps) {
            slab_raw[step * raw_words ..][0..raw_words].* = raw_data;
            slab_z[step * out_words ..][0..out_words].* = gating;
            slab_ba[step * packed_ba.len ..][0..packed_ba.len].* = packed_ba;
        }

        try state.batchBegin();
        errdefer state.batchAbort() catch {};
        const out_rec = if (pos == 2) fused_next_rec else fused_rec;
        const out_tail = if (pos == 2) fused_next_tail else fused_tails[parity];
        const fused = try state.batchQwenNanoGdnStep(.{
            .raw = raw,
            .taps = weights_id,
            .tail_in = fused_tails[1 - parity],
            .tail_out = out_tail,
            .state_in = fused_rec,
            .state_out = out_rec,
            .z = gating_id,
            .ba = ba,
            .params = params_id,
            .norm = norm_id,
            .out = fused_out,
        }, reset);
        try state.batchQwenNanoGdnPrepareBa(.{ raw, weights_id, tails[1][1 - parity], tails[1][parity], packed_qkv, ba, params_id }, reset);
        try state.batchBarrier();
        try state.batchQwenNanoGdnRecurRms(.{ packed_qkv, rec[1], gating_id, norm_id, result[1], recurrent_y[1] }, reset);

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
        if (step < slab_steps) slab_expected[step * out_words ..][0..out_words].* = expected;
        try download(&gpu, result[1], &actual);
        try testing.expectEqualSlices(f32, &expected, &actual);
        try download(&gpu, rec[0], expected_rec);
        try download(&gpu, rec[1], actual_rec);
        for (expected_rec, actual_rec) |want, got| try testing.expectApproxEqAbs(want, got, 1e-7);
        if (fused) {
            try download(&gpu, fused_out, &actual);
            try testing.expectEqualSlices(f32, &expected, &actual);
            try download(&gpu, out_rec, actual_rec);
            for (expected_rec, actual_rec) |want, got| try testing.expectApproxEqAbs(want, got, 1e-7);
            try download(&gpu, tails[1][parity], &expected_tail);
            try download(&gpu, out_tail, &actual_tail);
            try testing.expectEqualSlices(f32, &expected_tail, &actual_tail);
        }
    }

    const slab_raw_id = try upload(&gpu, &slab_raw);
    const slab_z_id = try upload(&gpu, &slab_z);
    const slab_ba_id = try upload(&gpu, &slab_ba);
    try state.batchBegin();
    errdefer state.batchAbort() catch {};
    if (try state.batchQwenNanoGdnRows(.{
        .raw = slab_raw_id,
        .taps = weights_id,
        .tail_in = fused_tails[1],
        .tail_out = slab_tail,
        .state_in = slab_rec,
        .state_out = slab_rec,
        .z = slab_z_id,
        .ba = slab_ba_id,
        .params = params_id,
        .norm = norm_id,
        .out = slab_out,
    }, true, slab_steps)) {
        try state.batchSubmit();
        var slab_actual: [slab_steps * out_words]f32 = undefined;
        try download(&gpu, slab_out, &slab_actual);
        try testing.expectEqualSlices(f32, &slab_expected, &slab_actual);
        try download(&gpu, fused_next_tail, &expected_tail);
        try download(&gpu, slab_tail, &actual_tail);
        try testing.expectEqualSlices(f32, &expected_tail, &actual_tail);
        try download(&gpu, fused_next_rec, expected_rec);
        try download(&gpu, slab_rec, actual_rec);
        for (expected_rec, actual_rec) |want, got| try testing.expectApproxEqAbs(want, got, 1e-7);
    } else try state.batchAbort();
}

test "grouped EXL3 preserves distinct projection weights and BF16 SwiGLU" {
    const k = 640;
    const n = 1024;
    const wide = n + 128;
    const widths = [_]u32{ n, n, wide };
    const max_rows = 5;
    const a = testing.allocator;
    var gpu = try openDevice();
    defer gpu.deinit();
    const state = gpu.state;
    const P = struct { trellis: Id, suh: Id, svh: Id, scales: Id, k: u32 = 640, n: u32, rate: u32 = 8 };
    const words = try a.alloc(u32, k * wide / 8);
    defer a.free(words);
    var input: [k * max_rows]f32 = undefined;
    fill(&input, 2, 7, 64);
    const x = try upload(&gpu, &input);
    var projection: [3]P = undefined;
    var grouped: [3]Id = undefined;
    var separate: [3]Id = undefined;
    for (&projection, &grouped, &separate, widths, 0..) |*p, *g, *s, width, i| {
        var suh: [k]f32 = undefined;
        var svh: [wide]f32 = undefined;
        var scales: [wide]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(1234 + i);
        prng.random().bytes(std.mem.sliceAsBytes(words));
        fill(&suh, i, 19, 127);
        fill(&svh, i, 29, 128);
        fill(&scales, i, 23, 128);
        p.* = .{
            .trellis = try gpu.upload(std.mem.sliceAsBytes(words[0 .. k * width / 8])),
            .suh = try upload(&gpu, &suh),
            .svh = try upload(&gpu, svh[0..width]),
            .scales = try upload(&gpu, scales[0..width]),
            .n = width,
        };
        g.* = try allocWords(&gpu, max_rows * width);
        s.* = try allocWords(&gpu, max_rows * width);
    }
    const side_cols = 17;
    var side_weight: [side_cols * k]u16 = undefined;
    for (&side_weight, 0..) |*w, i| {
        const v = @as(f32, @floatFromInt(i % 23)) * (1.0 / 128.0);
        w.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    }
    const side_id = try gpu.upload(std.mem.sliceAsBytes(&side_weight));
    const side_out = try allocWords(&gpu, max_rows * side_cols);
    const side_ref = try allocWords(&gpu, max_rows * side_cols);
    const gate_up = try allocWords(&gpu, max_rows * n);
    const reference_gate_up = try allocWords(&gpu, max_rows * n);
    var got: [max_rows * wide]f32 = undefined;
    var want: [max_rows * wide]f32 = undefined;
    for ([_]u32{ 1, max_rows }) |m| {
        try state.batchBegin();
        errdefer state.batchAbort() catch {};
        const paired = try state.batchExl3GroupSide(x, &projection, &grouped, m, false, .{ .weight = side_id, .out = side_out, .cols = side_cols });
        if (!paired and !try state.batchExl3Group(x, &projection, &grouped, m, false)) return error.SkipZigTest;
        if (paired) try state.batchGemv(x, side_id, side_ref, m, k, side_cols);
        try state.batchBarrier();
        try testing.expect(try state.batchExl3Group(x, projection[0..2], &.{ gate_up, 0 }, m, true));
        for (projection, separate) |p, out| {
            try state.batchExl3(.{ x, p.trellis, p.suh, p.svh, p.scales, 0, out }, m, k, p.n, 8, 1);
        }
        try state.batchBarrier();
        try state.batchPointwise(separate[0], separate[1], reference_gate_up, 3, m, n, 0, 0, 1 << 2);
        try state.batchSubmit();
        if (paired) {
            const count = m * side_cols;
            try download(&gpu, side_out, got[0..count]);
            try download(&gpu, side_ref, want[0..count]);
            try testing.expectEqualSlices(f32, want[0..count], got[0..count]);
        }
        for (grouped ++ .{gate_up}, separate ++ .{reference_gate_up}, widths ++ .{n}, 0..) |g, s, width, i| {
            const count = m * width;
            errdefer std.debug.print("grouped EXL3 M={d}, output slot {d}\n", .{ m, i });
            try download(&gpu, g, got[0..count]);
            try download(&gpu, s, want[0..count]);
            try testing.expectEqualSlices(f32, want[0..count], got[0..count]);
        }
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
