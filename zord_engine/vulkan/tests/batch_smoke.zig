const std = @import("std");
const t = std.testing;
const shader_dir = @import("build_options").shader_dir ++ "";

extern fn zord_vk_create([*:0]const u8) u64;
extern fn zord_vk_destroy(u64) i32;
extern fn zord_vk_last_error() [*:0]const u8;
extern fn zord_vk_buf_create(u64, [*]const u8, usize) u64;
extern fn zord_vk_buf_create_empty(u64, usize) u64;
extern fn zord_vk_buf_read(u64, u64, ?[*]u8, usize, usize) i32;
extern fn zord_vk_buf_write(u64, u64, ?[*]const u8, usize, usize) i32;
extern fn zord_vk_buf_destroy(u64, u64) i32;
extern fn zord_vk_batch_begin(u64) i32;
extern fn zord_vk_batch_barrier(u64) i32;
extern fn zord_vk_batch_submit(u64) i32;
extern fn zord_vk_batch_abort(u64) i32;
extern fn zord_vk_stats(u64, *u64, *u64) i32;
extern fn zord_vk_batch_add(u64, u64, u64, u64, i32) i32;
extern fn zord_vk_batch_gemv(u64, u64, u64, u64, i32, i32, i32) i32;
extern fn zord_vk_batch_qmm(u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) i32;
extern fn zord_vk_batch_qmm_bf16(u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) i32;
extern fn zord_vk_batch_qmm_fp16(u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) i32;
extern fn zord_vk_batch_qmm_dense_affine(u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) i32;
extern fn zord_vk_batch_rmsnorm(u64, u64, u64, u64, i32, i32, f32, i32) i32;
extern fn zord_vk_batch_hc_gated_residual(u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, i32) i32;
extern fn zord_vk_batch_hc_gated_residual_typed(u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, i32, i32, i32, i32) i32;
extern fn zord_vk_batch_hc_gated_residual_concat(u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, f32, i32, i32, i32) i32;
extern fn zord_vk_batch_topk_router(u64, u64, u64, u64, u64, i32, i32, i32, u32, u32) i32;
extern fn zord_vk_batch_exl3(u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32) i32;
extern fn zord_vk_batch_fused_swiglu(u64, u64, u64, u64, i32) i32;
extern fn zord_vk_batch_round_bf16(u64, u64, u64, i32) i32;
extern fn zord_vk_batch_pointwise(u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) i32;
extern fn zord_vk_hc_gated_residual([*]const f32, [*]const f32, [*]const f32, [*]const f32, ?[*]const f32, [*]f32, i32, i32, i32, u32, u32, u32, u32, f32) i32;
extern fn zord_vk_exl3_mul1_qmm([*]const f32, [*]const u16, [*]const f32, [*]const f32, ?[*]const f32, [*]f32, i32, i32, i32, i32) i32;

fn ok(code: i32) !void {
    if (code != 0) {
        std.debug.print("zord_vk: {s}\n", .{zord_vk_last_error()});
        return error.VulkanCallFailed;
    }
}

fn invalid(code: i32) !void {
    try t.expect(code != 0);
    try t.expect(zord_vk_last_error()[0] != 0);
}

fn checkHandle(handle: u64) !u64 {
    try ok(@intFromBool(handle == 0));
    return handle;
}

fn upload(ctx: u64, values: anytype) !u64 {
    const bytes = std.mem.sliceAsBytes(values);
    return checkHandle(zord_vk_buf_create(ctx, bytes.ptr, bytes.len));
}

fn read(ctx: u64, id: u64, values: anytype) !void {
    const bytes = std.mem.sliceAsBytes(values);
    try ok(zord_vk_buf_read(ctx, id, bytes.ptr, bytes.len, 0));
}

fn empty(ctx: u64, comptime T: type, count: usize) !u64 {
    return checkHandle(zord_vk_buf_create_empty(ctx, @sizeOf(T) * count));
}

fn stats(ctx: u64) ![2]u64 {
    var counters: [2]u64 = undefined;
    try ok(zord_vk_stats(ctx, &counters[0], &counters[1]));
    return counters;
}

fn nearly(expected: []const f32, actual: []const f32, tolerance: f32) !void {
    try t.expectEqual(expected.len, actual.len);
    for (expected, actual) |a, b| {
        if (tolerance == 0) try t.expectEqual(a, b) else try t.expectApproxEqAbs(a, b, tolerance);
    }
}

fn bf16(x: f32) f32 {
    const raw: u32 = @bitCast(x);
    return @bitCast((raw +% 0x7fff +% ((raw >> 16) & 1)) & 0xffff0000);
}

test "byte offsets, abort, and stale context or buffer IDs" {
    const old = try checkHandle(zord_vk_create(shader_dir));
    errdefer _ = zord_vk_destroy(old);
    const id = try empty(old, u8, 7);
    try ok(zord_vk_buf_write(old, id, "abcdefg", 7, 0));
    try ok(zord_vk_buf_write(old, id, "XYZ", 3, 1));
    try ok(zord_vk_buf_write(old, id, "Q", 1, 6));
    var dst: [4]u8 = undefined;
    try ok(zord_vk_buf_read(old, id, &dst, dst.len, 2));
    try t.expectEqualStrings("YZef", &dst);
    try ok(zord_vk_buf_read(old, id, null, 0, 7));
    try invalid(zord_vk_buf_read(old, id, null, 0, 8));
    try invalid(zord_vk_buf_read(old, id, &dst, 4, std.math.maxInt(usize)));
    try invalid(zord_vk_buf_write(old, id, "X", 2, 6));
    try invalid(zord_vk_buf_read(old, id, null, 1, 0));
    try invalid(zord_vk_batch_barrier(old));
    try invalid(zord_vk_batch_submit(old));

    const x = try upload(old, &[_]f32{2});
    const before = try stats(old);
    try ok(zord_vk_batch_begin(old));
    const scratch = try empty(old, f32, 1);
    try invalid(zord_vk_batch_begin(old));
    try invalid(zord_vk_batch_abort(old + 1000));
    try invalid(zord_vk_batch_add(old, x, x, id + 1000, 1));
    try invalid(zord_vk_batch_add(old, x, x, x, 2));
    try ok(zord_vk_batch_add(old, x, x, scratch, 1));
    try ok(zord_vk_batch_add(old, x, x, x, 1));
    // Force descriptor slab rollover before abort; no command is submitted.
    for (0..256) |_| {
        try ok(zord_vk_batch_barrier(old));
        try ok(zord_vk_batch_round_bf16(old, scratch, scratch, 1));
    }
    try invalid(zord_vk_buf_read(old, id, &dst, 4, 0));
    try invalid(zord_vk_buf_write(old, id, "X", 1, 0));
    try invalid(zord_vk_buf_destroy(old, x));
    try t.expectEqual(before, try stats(old));
    try ok(zord_vk_batch_abort(old));
    try ok(zord_vk_batch_abort(old));
    try ok(zord_vk_buf_destroy(old, scratch));
    try ok(zord_vk_batch_begin(old));
    try ok(zord_vk_batch_submit(old));
    try t.expectEqual(before, try stats(old));
    var scalar: [1]f32 = undefined;
    try read(old, x, &scalar);
    try t.expectEqual(@as(f32, 2), scalar[0]);
    try ok(zord_vk_destroy(old));
    const fresh = try checkHandle(zord_vk_create(shader_dir));
    defer _ = zord_vk_destroy(fresh);
    try t.expect(fresh != old);
    try t.expectEqual([2]u64{ 0, 0 }, try stats(fresh));
    try invalid(zord_vk_batch_begin(old));
    try invalid(zord_vk_buf_read(fresh, id, &dst, 4, 0));
}

test "dependent dispatches, distinct repeated descriptor sets, and in-place BF16 ties" {
    const ctx = try checkHandle(zord_vk_create(shader_dir));
    defer _ = zord_vk_destroy(ctx);
    const x = try upload(ctx, &[_]f32{ 1, 2, 3, 3, 2, 1 });
    const w = try upload(ctx, &[_]u32{ 0x40000000, 0, 0, 0x3f80, 0x3f80, 0 });
    const norm = try upload(ctx, &[_]f32{ 0, 0, 0 });
    const w2 = try upload(ctx, &[_]u32{ 0x00003f80, 0, 0x3f800000, 0, 0, 0x3f80 });
    const tied_values = [_]u32{ 0x3f808000, 0x3f818000, 0xbf808000, 0x7f800000, 0xff800000, 0x7fc08000, 0x80000000 };
    const ties = try upload(ctx, &tied_values);
    const bias = try upload(ctx, &[_]f32{ 0.125, -0.5 });
    const before = try stats(ctx);
    try ok(zord_vk_batch_begin(ctx));
    const z = try empty(ctx, f32, 6);
    const v = try empty(ctx, f32, 6);
    try invalid(zord_vk_batch_gemv(ctx, x, w, x, 2, 3, 3));
    try ok(zord_vk_batch_gemv(ctx, x, w, z, 2, 3, 3));
    try ok(zord_vk_batch_barrier(ctx));
    try ok(zord_vk_batch_gemv(ctx, z, w2, v, 2, 3, 3));
    try ok(zord_vk_batch_barrier(ctx));
    try ok(zord_vk_batch_rmsnorm(ctx, v, norm, v, 2, 3, 0, 1));
    try ok(zord_vk_batch_barrier(ctx));
    try ok(zord_vk_batch_fused_swiglu(ctx, v, z, v, 6));
    try ok(zord_vk_batch_round_bf16(ctx, ties, ties, tied_values.len));
    const cut = try empty(ctx, f32, 4);
    const typed = try empty(ctx, f32, 4);
    try invalid(zord_vk_batch_pointwise(ctx, x, 0, cut, 2, 2, 2, 3, 2, 0));
    try invalid(zord_vk_batch_pointwise(ctx, x, 0, x, 2, 2, 2, 3, 1, 0));
    try ok(zord_vk_batch_pointwise(ctx, x, 0, cut, 2, 2, 2, 3, 1, 0));
    try ok(zord_vk_batch_barrier(ctx));
    try ok(zord_vk_batch_pointwise(ctx, cut, bias, cut, 4, 2, 2, 0, 0, 1));
    try ok(zord_vk_batch_barrier(ctx));
    try ok(zord_vk_batch_pointwise(ctx, cut, cut, typed, 3, 2, 2, 0, 0, 1 | (2 << 2)));
    try ok(zord_vk_batch_barrier(ctx));
    try ok(zord_vk_batch_pointwise(ctx, typed, 0, typed, 1, 2, 2, 0, 0, 1));
    try t.expectEqual(before, try stats(ctx));
    try ok(zord_vk_batch_submit(ctx));
    try t.expectEqual([2]u64{ before[0] + 1, before[1] + 9 }, try stats(ctx));

    const expected_z = [_]f32{ 4, 3, 1, 4, 1, 3 };
    var actual: [6]f32 = undefined;
    try read(ctx, z, &actual);
    try nearly(&expected_z, &actual, 0);
    try read(ctx, v, &actual);
    const r = @sqrt(@as(f32, 26.0 / 3.0));
    var expected: [6]f32 = undefined;
    for (expected_z, &expected) |elem, *out| {
        const g = elem / r;
        out.* = (g / (1 + @exp(-g))) * elem;
    }
    try nearly(&expected, &actual, 1e-5);
    var rounded: [tied_values.len]u32 = undefined;
    try read(ctx, ties, &rounded);
    for (tied_values, rounded) |raw, result| try t.expectEqual((raw +% 0x7fff +% ((raw >> 16) & 1)) & 0xffff0000, result);
    const expected_cut = [_]f32{ 2.125, 2.5, 2.125, 0.5 };
    var result: [4]f32 = undefined;
    try read(ctx, cut, &result);
    try nearly(&expected_cut, &result, 0);
    try read(ctx, typed, &result);
    for (expected_cut, result) |g, found| {
        const recip = bf16(1 / bf16(1 + bf16(@exp(g))));
        const silu = bf16(g * bf16(1 - recip));
        const prod_fp16: f16 = @floatCast(silu * g);
        try t.expectEqual(bf16(prod_fp16), found);
    }
}

test "affine QMM FP32 and odd-sized BF16 and FP16 metadata" {
    const ctx = try checkHandle(zord_vk_create(shader_dir));
    defer _ = zord_vk_destroy(ctx);
    const input = @as([32]f32, @splat(1)) ++ @as([32]f32, @splat(-2));
    const x = try upload(ctx, &input);
    const weights = try upload(ctx, &@as([2]u32, @splat(0x55555555)));
    const sc = try upload(ctx, &[_]f32{0.25});
    const bi = try upload(ctx, &[_]f32{0.5});
    const sc_bf16 = try upload(ctx, &[_]u16{0x3e80});
    const bi_bf16 = try upload(ctx, &[_]u16{0x3f00});
    const sc_fp16 = try upload(ctx, &[_]f16{0.25});
    const bi_fp16 = try upload(ctx, &[_]f16{0.5});
    const f32_out = try empty(ctx, f32, 2);
    const bf16_out = try empty(ctx, f32, 2);
    const fp16_out = try empty(ctx, f32, 2);
    const mixed_out = try empty(ctx, f32, 2);
    const before = try stats(ctx);
    try ok(zord_vk_batch_begin(ctx));
    try invalid(zord_vk_batch_qmm(ctx, x, weights, sc_bf16, bi_bf16, f32_out, 2, 32, 1, 2, 32));
    try invalid(zord_vk_batch_qmm(ctx, x, weights, sc, bi, f32_out, 2, 32, 1, 5, 32));
    try invalid(zord_vk_batch_qmm(ctx, x, weights, sc, bi, f32_out, 2, 31, 1, 2, 32));
    try ok(zord_vk_batch_qmm(ctx, x, weights, sc, bi, f32_out, 2, 32, 1, 2, 32));
    try ok(zord_vk_batch_qmm_bf16(ctx, x, weights, sc_bf16, bi_bf16, bf16_out, 2, 32, 1, 2, 32));
    try ok(zord_vk_batch_qmm_fp16(ctx, x, weights, sc_fp16, bi_fp16, fp16_out, 2, 32, 1, 2, 32));
    try ok(zord_vk_batch_qmm_dense_affine(ctx, x, weights, sc_fp16, bi, mixed_out, 2, 32, 1, 2, 32));
    try ok(zord_vk_batch_submit(ctx));
    try t.expectEqual([2]u64{ before[0] + 1, before[1] + 4 }, try stats(ctx));
    for ([_]u64{ f32_out, bf16_out, fp16_out, mixed_out }) |id| {
        var out: [2]f32 = undefined;
        try read(ctx, id, &out);
        try nearly(&.{ 24, -48 }, &out, 0);
    }
}

test "HC separate output layout and typed rounding match legacy" {
    const h = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2, 1 };
    const norm = [_]f32{ 0.125, -0.5 };
    const down_row = [_]f32{ 0.1, 0.2, 0.3, 0.4, -0.1, -0.2, -0.3, -0.4 };
    const down = down_row ++ down_row;
    var up: [16]f32 = undefined;
    var inj: [32]f32 = undefined;
    for (&up, 0..) |*elem, i| elem.* = ([_]f32{ 0.25, 0.125 })[i % 2];
    for (&inj, 0..) |*elem, i| elem.* = ([_]f32{ 0.3, 0.2, 0.1, 0.4 })[i % 4];
    const ctx = try checkHandle(zord_vk_create(shader_dir));
    defer _ = zord_vk_destroy(ctx);
    const hi = try upload(ctx, &h);
    const ni = try upload(ctx, &norm);
    const di = try upload(ctx, &down);
    const ui = try upload(ctx, &up);
    const ii = try upload(ctx, &inj);
    const concat = try upload(ctx, &(down ++ inj));
    const xout = try empty(ctx, f32, 4);
    const xout2 = try empty(ctx, f32, 4);
    const xout_concat = try empty(ctx, f32, 4);
    const prev = try empty(ctx, f32, h.len);
    const injout = try empty(ctx, f32, 8);
    const injout_concat = try empty(ctx, f32, 8);
    const before = try stats(ctx);
    var expected: [12]f32 = undefined;
    var expected2: [4]f32 = undefined;
    try ok(zord_vk_hc_gated_residual(&h, &norm, &down, &up, &inj, &expected, 2, 2, 2, 1, 1, 1, 2, 1e-6));
    try ok(zord_vk_hc_gated_residual(&h, &norm, &down, &up, null, &expected2, 2, 2, 2, 1, 0, 0, 0, 1e-6));
    try t.expectEqual([2]u64{ before[0] + 2, before[1] }, try stats(ctx));
    try ok(zord_vk_batch_begin(ctx));
    try invalid(zord_vk_batch_hc_gated_residual(ctx, hi, ni, di, ui, ii, hi, prev, injout, 2, 4, 2, 1e-6, 1));
    try ok(zord_vk_batch_hc_gated_residual_typed(ctx, hi, ni, di, ui, ii, xout, prev, injout, 2, 4, 2, 1e-6, 1, 1, 1, 2));
    try ok(zord_vk_batch_hc_gated_residual(ctx, hi, ni, di, ui, 0, xout2, hi, 0, 2, 4, 2, 1e-6, 0));
    try invalid(zord_vk_batch_hc_gated_residual_concat(ctx, hi, ni, di, ui, xout_concat, hi, injout_concat, 2, 2, 1e-6, 1, 1, 2));
    try invalid(zord_vk_batch_hc_gated_residual_concat(ctx, hi, ni, concat, ii, xout_concat, hi, injout_concat, 2, 2, 1e-6, 1, 1, 2));
    try invalid(zord_vk_batch_hc_gated_residual_concat(ctx, hi, ni, concat, ui, concat, hi, injout_concat, 2, 2, 1e-6, 1, 1, 2));
    try ok(zord_vk_batch_hc_gated_residual_concat(ctx, hi, ni, concat, ui, xout_concat, hi, injout_concat, 2, 2, 1e-6, 1, 1, 2));
    try ok(zord_vk_batch_submit(ctx));
    try t.expectEqual([2]u64{ before[0] + 3, before[1] + 3 }, try stats(ctx));
    var collapse: [4]f32 = undefined;
    var inject: [8]f32 = undefined;
    var previous: [h.len]f32 = undefined;
    try read(ctx, xout, &collapse);
    try read(ctx, injout, &inject);
    try read(ctx, prev, &previous);
    try t.expectEqual(h, previous);
    for (0..2) |row| {
        try nearly(expected[row * 6 ..][0..2], collapse[row * 2 ..][0..2], 1e-6);
        try nearly(expected[row * 6 + 2 ..][0..4], inject[row * 4 ..][0..4], 1e-6);
    }
    var concat_collapse: [4]f32 = undefined;
    var concat_inject: [8]f32 = undefined;
    try read(ctx, xout_concat, &concat_collapse);
    try read(ctx, injout_concat, &concat_inject);
    try nearly(&collapse, &concat_collapse, 1e-6);
    try nearly(&inject, &concat_inject, 1e-6);
    try read(ctx, xout2, &collapse);
    try nearly(&expected2, &collapse, 1e-6);
}

test "softmax top-k renormalization preserves scores and tie order across cache limit" {
    const ctx = try checkHandle(zord_vk_create(shader_dir));
    defer _ = zord_vk_destroy(ctx);
    const ids = try empty(ctx, i32, 6);
    const weights = try empty(ctx, f32, 6);
    for ([_]usize{ 511, 512, 513 }) |experts| {
        var logits: [2 * 513]f32 = @splat(-1000);
        logits[1] = 1001;
        logits[65] = 1001;
        logits[experts - 1] = 1000;
        logits[experts - 2] = 999;
        logits[experts + 3] = 1000;
        logits[experts + 63] = 1001;
        logits[experts + 129] = 999;
        logits[2 * experts - 1] = 1001;
        const x = try upload(ctx, logits[0 .. 2 * experts]);
        defer _ = zord_vk_buf_destroy(ctx, x);
        for (0..3) |normalize| {
            const before = try stats(ctx);
            try ok(zord_vk_batch_begin(ctx));
            try ok(zord_vk_batch_topk_router(ctx, x, 0, ids, weights, 2, @intCast(experts), 3, 0, @intCast(normalize)));
            try ok(zord_vk_batch_submit(ctx));
            try t.expectEqual([2]u64{ before[0] + 1, before[1] + 1 }, try stats(ctx));
            var actual_ids: [6]i32 = undefined;
            var actual_weights: [6]f32 = undefined;
            try read(ctx, ids, &actual_ids);
            try read(ctx, weights, &actual_weights);
            const last: i32 = @intCast(experts - 1);
            try t.expectEqual([6]i32{ 1, 65, last, 63, last, 3 }, actual_ids);
            const other = @exp(@as(f32, -1));
            const sum = 2 + other + if (normalize == 0) @exp(@as(f32, -2)) else 0;
            try nearly(&.{ 1 / sum, 1 / sum, other / sum, 1 / sum, 1 / sum, other / sum }, &actual_weights, 1e-6);
        }
    }
}

test "EXL3 fused and large-batch paths share one submission" {
    var x: [9 * 128]f32 = undefined;
    for (&x, 0..) |*elem, i| elem.* = @as(f32, @floatFromInt(i % 11)) * 0.125 - 0.5;
    var w: [8 * 8 * 8 * 3]u16 = undefined;
    for (&w, 0..) |*elem, i| elem.* = @truncate(i *% 17431 +% 89);
    var signs: [128]f32 = undefined;
    var scale: [128]f32 = undefined;
    for (&signs, &scale, 0..) |*sign, *s, i| {
        sign.* = if (i % 2 == 0) 1 else -1;
        s.* = ([_]f32{ 0.5, 0.75, 0.25, 1 })[i % 4];
    }
    const ctx = try checkHandle(zord_vk_create(shader_dir));
    defer _ = zord_vk_destroy(ctx);
    const xi = try upload(ctx, &x);
    const wi = try upload(ctx, &w);
    const si = try upload(ctx, &signs);
    const oi = try upload(ctx, &scale);
    const rows = [_]i32{ 1, 2, 9, 6, 2 };
    var outputs: [rows.len]u64 = undefined;
    const before = try stats(ctx);
    try ok(zord_vk_batch_begin(ctx));
    for (rows, &outputs) |b, *out| {
        out.* = try empty(ctx, f32, @intCast(b * 128));
        try ok(zord_vk_batch_exl3(ctx, xi, wi, si, si, if (b == 1) 0 else oi, out.*, b, 128, 128, 3));
    }
    try t.expectEqual(before, try stats(ctx));
    try ok(zord_vk_batch_submit(ctx));
    const after = try stats(ctx);
    try t.expectEqual(before[0] + 1, after[0]);
    const dispatches = after[1] - before[1];
    // Nine rows always take the two-stage path. Small batches fuse together
    // when the device can accommodate the kernel's workgroup and descriptors.
    try t.expect(dispatches == rows.len + 1 or dispatches == 2 * rows.len);
    for (rows, outputs) |b, id| {
        var expected: [x.len]f32 = undefined;
        var actual: [x.len]f32 = undefined;
        const len: usize = @intCast(b * 128);
        const prior = try stats(ctx);
        try ok(zord_vk_exl3_mul1_qmm(&x, &w, &signs, &signs, if (b == 1) null else &scale, &expected, b, 128, 128, 3));
        try t.expectEqual([2]u64{ prior[0] + 1, prior[1] }, try stats(ctx));
        try read(ctx, id, actual[0..len]);
        try nearly(expected[0..len], actual[0..len], 1e-6);
    }
}
