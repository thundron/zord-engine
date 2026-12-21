const std = @import("std");
const metal = @import("metal.zig");

test {
    _ = @import("main.zig");
    _ = @import("service.zig");
    _ = @import("service_cli.zig");
    _ = @import("server_test.zig");
    _ = @import("tui_monitor.zig");
    _ = @import("chat.zig");
    _ = @import("chat_prompt.zig");
    _ = @import("scheduler.zig");
    _ = @import("sampling.zig");
    _ = @import("text_stream.zig");
    _ = @import("model_family.zig");
    _ = @import("quantize_cli.zig");
    _ = @import("quantize.zig");
    _ = @import("vision.zig");
    _ = @import("vision_cli.zig");
    _ = @import("deepseek.zig");
    _ = @import("deepseek_metal.zig");
    _ = @import("deepseek_v41_gpu_test.zig");
    _ = @import("metal.zig");
    _ = @import("safetensors.zig");
    _ = @import("qwen4_config.zig");
    _ = @import("hple.zig");
    _ = @import("pack_hple.zig");
    _ = @import("kld.zig");
    _ = @import("tokenizer.zig");
    _ = @import("qwen4_model.zig");
    _ = @import("qwen4_metal.zig");
    _ = @import("qsa_metal_test.zig");
}

test "Flash-1214 native target logits match when offloading attention to Metal" {
    try @import("deepseek_cpu_test.zig").parity(.metal);
}

test "Flash-1214 native target logits match when offloading attention to Vulkan" {
    if (!@import("vulkan.zig").enabled) return error.SkipZigTest;
    @import("deepseek_cpu_test.zig").parity(.vulkan) catch |err| switch (err) {
        error.VulkanUnavailable => return error.SkipZigTest,
        else => return err,
    };
}

test "build-time metallib is embedded and loadable" {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const exl3 = try lib.pipeline(device, "exl3_project");
    defer exl3.deinit();
    const stages = try lib.pipeline(device, "qwen4_embed_bf16");
    defer stages.deinit();
    try std.testing.expectEqual(@as(usize, 32), exl3.threadExecutionWidth());
}

test "EXL3 5 bpw dense single, paired and four-row paths match generic projection" {
    const abi = @import("exl3.zig");
    const k = 2048;
    const n = 512;
    const rows = 3; // Exercise a pair and an unpaired row, and a short four-row group.
    const trellis_bytes = k * n * 10 / 16;
    const projection: abi.ProjectionParams = .{
        .k = k,
        .n = n,
        .matrix = .{ .trellis = 0, .suh = trellis_bytes, .svh = trellis_bytes + k * 2, .scale = trellis_bytes + (k + n) * 2, .rate_x2 = 10 },
    };
    const group: abi.ProjectionGroup = .{
        .rows = rows,
        .count = 1,
        .input_width = k,
        .output_width = n,
        .projections = @splat(projection),
    };
    var generic = group;
    generic.projections[0].matrix.scale = abi.missing_offset; // Same unit scale, but bypasses the FP16 fast path.

    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const pair = try lib.pipeline(device, "exl3_project_group");
    defer pair.deinit();
    const had = try lib.pipeline(device, "exl3_dense_input_had");
    defer had.deinit();
    const dot = try lib.pipeline(device, "exl3_dense_input_dot");
    defer dot.deinit();
    const weights = try device.newBuffer(trellis_bytes + (k + 2 * n) * 2);
    defer weights.deinit();
    const x = try device.newBuffer(rows * k * 2);
    defer x.deinit();
    const rotated = try device.newBuffer(rows * k * 4);
    defer rotated.deinit();
    const expected = try device.newBuffer(rows * n * 2);
    defer expected.deinit();
    const paired = try device.newBuffer(rows * n * 2);
    defer paired.deinit();
    const grouped = try device.newBuffer(rows * n * 2);
    defer grouped.deinit();

    var prng = std.Random.DefaultPrng.init(1210);
    const rng = prng.random();
    rng.bytes(weights.contents()[0..trellis_bytes]);
    @memset(std.mem.bytesAsSlice(u16, weights.contents()[trellis_bytes..][0 .. (k + 2 * n) * 2]), 0x3c00);
    for (std.mem.bytesAsSlice(u16, x.contents())[0 .. rows * k]) |*v|
        v.* = 0x3e00 | (rng.int(u16) & 0x807f);

    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    enc.setPipeline(pair);
    enc.setBuffer(0, x.binding());
    enc.setBuffer(1, weights.binding());
    for ([_]abi.ProjectionGroup{ generic, group }, [_]metal.Buffer{ expected, paired }) |params, y| {
        enc.setBytes(2, std.mem.asBytes(&params));
        enc.setBuffer(3, y.binding());
        enc.dispatchGroups(.{ .width = n / 128, .height = (rows + 1) / 2 }, .{ .width = 512 });
    }
    enc.setPipeline(had);
    enc.setBuffer(2, rotated.binding());
    enc.setBytes(3, std.mem.asBytes(&group));
    enc.dispatchGroups(.{ .width = k / 128, .height = rows }, .{ .width = 32 });
    enc.barrier();
    enc.setPipeline(dot);
    enc.setBuffer(0, rotated.binding());
    enc.setBuffer(2, grouped.binding());
    enc.dispatchGroups(.{ .width = n / 128 }, .{ .width = 512 });
    enc.end();
    _ = try cmd.submitAndWait();

    const ref = expected.contents()[0 .. rows * n * 2];
    try std.testing.expect(!std.mem.allEqual(u8, ref, 0));
    try std.testing.expectEqualSlices(u8, ref, paired.contents()[0..ref.len]);
    try std.testing.expectEqualSlices(u8, ref, grouped.contents()[0..ref.len]);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "EXL3 Metal MMA prefill kernels match scalar reference across dense, out, shared, and routed MoE" {
    const abi = @import("exl3.zig");
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();

    var prng = std.Random.DefaultPrng.init(424242);
    const rng = prng.random();

    // 1. Dense input MMA (M=37, K=2048, N=512, rate=8 -> 4.0 bpw) vs exl3_dense_input_dot
    {
        const k: u32 = 2048;
        const n: u32 = 512;
        const rows: u32 = 71; // exercises full 64-row tile + 7-row tail
        const trellis_bytes = k * n * 8 / 16;
        const proj: abi.ProjectionParams = .{
            .k = k,
            .n = n,
            .matrix = .{ .trellis = 0, .suh = trellis_bytes, .svh = trellis_bytes + k * 2, .scale = trellis_bytes + (k + n) * 2, .rate_x2 = 8 },
        };
        const group: abi.ProjectionGroup = .{
            .rows = rows,
            .count = 1,
            .input_width = k,
            .output_width = n,
            .projections = @splat(proj),
        };
        const weights = try device.newBuffer(trellis_bytes + (k + 2 * n) * 2);
        defer weights.deinit();
        const x = try device.newBuffer(rows * k * 2);
        defer x.deinit();
        const rotated = try device.newBuffer(rows * k * 4);
        defer rotated.deinit();
        const y_ref = try device.newBuffer(rows * n * 2);
        defer y_ref.deinit();
        const y_mma = try device.newBuffer(rows * n * 2);
        defer y_mma.deinit();

        rng.bytes(weights.contents()[0..trellis_bytes]);
        @memset(std.mem.bytesAsSlice(u16, weights.contents()[trellis_bytes..][0 .. (k + 2 * n) * 2]), 0x3c00);
        for (std.mem.bytesAsSlice(u16, x.contents())[0 .. rows * k]) |*v|
            v.* = 0x3d00 | (rng.int(u16) & 0x807f);

        const had = try lib.pipeline(device, "exl3_dense_input_had");
        defer had.deinit();
        const dot = try lib.pipeline(device, "exl3_dense_input_dot");
        defer dot.deinit();
        const mma = try lib.pipeline(device, "exl3_dense_input_mma");
        defer mma.deinit();

        const cmd = try queue.commandBuffer();
        const enc = try cmd.encoder();
        enc.setPipeline(had);
        enc.setBuffer(0, x.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, rotated.binding());
        enc.setBytes(3, std.mem.asBytes(&group));
        enc.dispatchGroups(.{ .width = k / 128, .height = rows }, .{ .width = 32 });
        enc.barrier();
        enc.setPipeline(dot);
        enc.setBuffer(0, rotated.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, y_ref.binding());
        enc.setBytes(3, std.mem.asBytes(&group));
        enc.dispatchGroups(.{ .width = n / 128, .height = (rows + 3) / 4 }, .{ .width = 512 });
        enc.setPipeline(mma);
        enc.setBuffer(0, rotated.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, y_mma.binding());
        enc.setBytes(3, std.mem.asBytes(&group));
        enc.dispatchGroups(.{ .width = n / 128, .height = (rows + 63) / 64 }, .{ .width = 256 });
        enc.end();
        _ = try cmd.submitAndWait();

        const ref_s = std.mem.bytesAsSlice(u16, y_ref.contents())[0 .. rows * n];
        const mma_s = std.mem.bytesAsSlice(u16, y_mma.contents())[0 .. rows * n];
        var max_err: f32 = 0;
        var non_zero: usize = 0;
        for (ref_s, mma_s) |a, b| {
            const fa = bf16ToF32(a);
            const fb = bf16ToF32(b);
            if (fa != 0) non_zero += 1;
            const err = @abs(fa - fb);
            if (err > max_err) max_err = err;
        }
        try std.testing.expect(non_zero > rows * n / 2);
        try std.testing.expect(max_err <= 0.05);
    }

    // 2. Output projection MMA (M=19, K=4096, N=2048, rate=10 -> 5.0 bpw) vs exl3_out_pair_dot + finish
    {
        const k: u32 = 4096;
        const n: u32 = 2048;
        const rows: u32 = 37; // exercises full 32-row tile + 5-row tail
        const trellis_bytes = k * n * 10 / 16;
        const proj: abi.ProjectionParams = .{
            .k = k,
            .n = n,
            .matrix = .{ .trellis = 0, .suh = trellis_bytes, .svh = trellis_bytes + k * 2, .scale = trellis_bytes + (k + n) * 2, .rate_x2 = 10 },
        };
        const cfg: extern struct { proj: abi.ProjectionParams, rows: u32 } = .{ .proj = proj, .rows = rows };
        const weights = try device.newBuffer(trellis_bytes + (k + 2 * n) * 2);
        defer weights.deinit();
        const x = try device.newBuffer(rows * k * 2);
        defer x.deinit();
        const scratch = try device.newBuffer(rows * 4 * n * 4);
        defer scratch.deinit();
        const y_ref = try device.newBuffer(rows * n * 2);
        defer y_ref.deinit();
        const y_mma = try device.newBuffer(rows * n * 2);
        defer y_mma.deinit();

        rng.bytes(weights.contents()[0..trellis_bytes]);
        @memset(std.mem.bytesAsSlice(u16, weights.contents()[trellis_bytes..][0 .. (k + 2 * n) * 2]), 0x3c00);
        for (std.mem.bytesAsSlice(u16, x.contents())[0 .. rows * k]) |*v|
            v.* = 0x3d00 | (rng.int(u16) & 0x807f);

        const pair_dot = try lib.pipeline(device, "exl3_out_pair_dot");
        defer pair_dot.deinit();
        const out_fin = try lib.pipeline(device, "exl3_out_finish");
        defer out_fin.deinit();
        const out_had = try lib.pipeline(device, "exl3_out_had");
        defer out_had.deinit();
        const out_mma = try lib.pipeline(device, "exl3_out_mma");
        defer out_mma.deinit();

        const cmd = try queue.commandBuffer();
        const enc = try cmd.encoder();
        enc.setPipeline(pair_dot);
        enc.setBuffer(0, x.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, scratch.binding());
        enc.setBytes(3, std.mem.asBytes(&cfg));
        enc.dispatchGroups(.{ .width = n / 128, .height = 4, .depth = (rows + 1) / 2 }, .{ .width = 256 });
        enc.barrier();
        enc.setPipeline(out_fin);
        enc.setBuffer(0, scratch.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, y_ref.binding());
        enc.setBytes(3, std.mem.asBytes(&proj));
        enc.dispatchGroups(.{ .width = n / 128, .height = rows }, .{ .width = 32 });
        enc.barrier();
        enc.setPipeline(out_had);
        enc.setBuffer(0, x.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, scratch.binding());
        enc.setBytes(3, std.mem.asBytes(&cfg));
        enc.dispatchGroups(.{ .width = k / 128, .height = rows }, .{ .width = 32 });
        enc.barrier();
        enc.setPipeline(out_mma);
        enc.setBuffer(0, scratch.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, y_mma.binding());
        enc.setBytes(3, std.mem.asBytes(&cfg));
        enc.dispatchGroups(.{ .width = n / 128, .height = (rows + 31) / 32 }, .{ .width = 256 });
        enc.end();
        _ = try cmd.submitAndWait();

        const ref_s = std.mem.bytesAsSlice(u16, y_ref.contents())[0 .. rows * n];
        const mma_s = std.mem.bytesAsSlice(u16, y_mma.contents())[0 .. rows * n];
        var max_err: f32 = 0;
        for (ref_s, mma_s) |a, b| {
            const err = @abs(bf16ToF32(a) - bf16ToF32(b));
            if (err > max_err) max_err = err;
        }
        try std.testing.expect(max_err <= 0.1);
    }

    // 3. Routed MoE bucketed MMA (M=20 -> 160 routes across 8 experts incl. hot >16 expert + mixed rates + unaligned offset)
    {
        const m: u32 = 20;
        const top_k: u32 = 8;
        const slots: u32 = m * top_k;
        const hidden: u32 = 2048;
        const inter: u32 = 512;
        const n_experts: u32 = 8;
        const rates = [_]u32{ 3, 4, 5, 6, 7, 8, 4, 3 };
        const extra_align = [_]u32{ 0, 2, 1, 0, 2, 0, 1, 0 }; // exercises Alignment 4, 2, and 1

        var total_bytes: u32 = 0;
        var descs: [256]abi.Expert = std.mem.zeroes([256]abi.Expert);
        for (0..n_experts) |e| {
            const rate = rates[e];
            total_bytes += extra_align[e];
            const gu_t = total_bytes;
            const gu_bytes = hidden * (2 * inter) * rate / 16;
            total_bytes += gu_bytes;
            const gu_suh = total_bytes;
            total_bytes += hidden * 2;
            const gu_svh = total_bytes;
            total_bytes += 2 * inter * 2;
            const gu_scale = total_bytes;
            total_bytes += 2 * inter * 2;

            total_bytes += extra_align[e];
            const dn_t = total_bytes;
            const dn_bytes = inter * hidden * rate / 16;
            total_bytes += dn_bytes;
            const dn_suh = total_bytes;
            total_bytes += inter * 2;
            const dn_svh = total_bytes;
            total_bytes += hidden * 2;
            const dn_scale = total_bytes;
            total_bytes += hidden * 2;

            descs[e] = .{
                .gate_up = .{ .trellis = gu_t, .suh = gu_suh, .svh = gu_svh, .scale = gu_scale, .rate_x2 = rate },
                .down = .{ .trellis = dn_t, .suh = dn_suh, .svh = dn_svh, .scale = dn_scale, .rate_x2 = rate },
            };
        }

        const weights = try device.newBuffer(total_bytes + 64);
        defer weights.deinit();
        rng.bytes(weights.contents());
        // Set all suh/svh/scale to FP16 1.0 (handles odd byte alignment via memcpy)
        const one_f16: [2]u8 = .{ 0x00, 0x3c };
        for (0..n_experts) |e| {
            const d = descs[e];
            for (0..hidden) |i| @memcpy(weights.contents()[d.gate_up.suh + i * 2 ..][0..2], &one_f16);
            for (0..2 * inter) |i| @memcpy(weights.contents()[d.gate_up.svh + i * 2 ..][0..2], &one_f16);
            for (0..2 * inter) |i| @memcpy(weights.contents()[d.gate_up.scale + i * 2 ..][0..2], &one_f16);
            for (0..inter) |i| @memcpy(weights.contents()[d.down.suh + i * 2 ..][0..2], &one_f16);
            for (0..hidden) |i| @memcpy(weights.contents()[d.down.svh + i * 2 ..][0..2], &one_f16);
            for (0..hidden) |i| @memcpy(weights.contents()[d.down.scale + i * 2 ..][0..2], &one_f16);
        }

        const desc_buf = try device.newBuffer(@sizeOf(@TypeOf(descs)));
        defer desc_buf.deinit();
        @memcpy(desc_buf.contents()[0..@sizeOf(@TypeOf(descs))], std.mem.asBytes(&descs));

        const x = try device.newBuffer(m * hidden * 2);
        defer x.deinit();
        for (std.mem.bytesAsSlice(u16, x.contents())[0 .. m * hidden]) |*v|
            v.* = 0x3c00 | (rng.int(u16) & 0x807f);

        const ids = try device.newBuffer(slots * 4);
        defer ids.deinit();
        const rweights = try device.newBuffer(slots * 4);
        defer rweights.deinit();
        const id_slice = std.mem.bytesAsSlice(u32, ids.contents())[0..slots];
        const rw_slice = std.mem.bytesAsSlice(f32, rweights.contents())[0..slots];
        for (id_slice, rw_slice, 0..) |*id, *rw, s| {
            // Make expert 0 super-hot (>25 routes -> 2 MMA tiles!) and distribute others across 1..7
            id.* = if (s % 5 == 0) 0 else @intCast((s % (n_experts - 1)) + 1);
            rw.* = 0.125;
        }

        const meta_buf = try device.newBuffer(m * 256 * 4);
        defer meta_buf.deinit();
        const dots = try device.newBuffer(slots * 4 * 2 * inter * 4);
        defer dots.deinit();
        const rows_ref = try device.newBuffer(slots * hidden * 4);
        defer rows_ref.deinit();
        const rows_mma = try device.newBuffer(slots * hidden * 4);
        defer rows_mma.deinit();

        const p_prep = try lib.pipeline(device, "exl3_moe_rows_prepare");
        defer p_prep.deinit();
        const p_gate = try lib.pipeline(device, "exl3_moe_rows_gate");
        defer p_gate.deinit();
        const p_act = try lib.pipeline(device, "exl3_moe_rows_activate");
        defer p_act.deinit();
        const p_down = try lib.pipeline(device, "exl3_moe_rows_down");
        defer p_down.deinit();

        const m_bkt = try lib.pipeline(device, "exl3_moe_mma_bucket");
        defer m_bkt.deinit();
        const m_prep = try lib.pipeline(device, "exl3_moe_mma_prepare");
        defer m_prep.deinit();
        const m_gate = try lib.pipeline(device, "exl3_moe_mma_gate");
        defer m_gate.deinit();
        const m_act = try lib.pipeline(device, "exl3_moe_mma_activate");
        defer m_act.deinit();
        const m_down = try lib.pipeline(device, "exl3_moe_mma_down");
        defer m_down.deinit();

        const cmd = try queue.commandBuffer();
        const enc = try cmd.encoder();
        // Scalar reference
        enc.setPipeline(p_prep);
        enc.setBuffer(0, x.binding());
        enc.setBuffer(1, ids.binding());
        enc.setBuffer(2, weights.binding());
        enc.setBuffer(3, desc_buf.binding());
        enc.setBuffer(4, rows_ref.binding());
        enc.setBuffer(5, meta_buf.binding());
        enc.setBytes(6, std.mem.asBytes(&slots));
        enc.dispatchGroups(.{ .width = slots }, .{ .width = 512 });
        enc.barrier();
        enc.setPipeline(p_gate);
        enc.setBuffer(0, rows_ref.binding());
        enc.setBuffer(1, ids.binding());
        enc.setBuffer(2, weights.binding());
        enc.setBuffer(3, desc_buf.binding());
        enc.setBuffer(4, meta_buf.binding());
        enc.setBuffer(5, dots.binding());
        enc.dispatchGroups(.{ .width = inter / 64, .height = top_k, .depth = 4 * m }, .{ .width = 256 });
        enc.barrier();
        enc.setPipeline(p_act);
        enc.setBuffer(0, dots.binding());
        enc.setBuffer(1, ids.binding());
        enc.setBuffer(2, weights.binding());
        enc.setBuffer(3, desc_buf.binding());
        enc.dispatchGroups(.{ .width = top_k, .height = m }, .{ .width = 128 });
        enc.barrier();
        enc.setPipeline(p_down);
        enc.setBuffer(0, dots.binding());
        enc.setBuffer(1, ids.binding());
        enc.setBuffer(2, weights.binding());
        enc.setBuffer(3, desc_buf.binding());
        enc.setBuffer(4, rweights.binding());
        enc.setBuffer(5, rows_ref.binding());
        enc.setBuffer(6, meta_buf.binding());
        enc.dispatchGroups(.{ .width = hidden / 128, .height = top_k, .depth = m }, .{ .width = 256 });
        enc.barrier();

        // MMA path
        const max_tiles = @min(slots, 256 + slots / 16);
        enc.setPipeline(m_bkt);
        enc.setBuffer(0, ids.binding());
        enc.setBuffer(1, meta_buf.binding());
        enc.setBytes(2, std.mem.asBytes(&slots));
        enc.dispatchGroups(.{ .width = 1 }, .{ .width = 256 });
        enc.barrier();
        enc.setPipeline(m_prep);
        enc.setBuffer(0, x.binding());
        enc.setBuffer(1, ids.binding());
        enc.setBuffer(2, weights.binding());
        enc.setBuffer(3, desc_buf.binding());
        enc.setBuffer(4, meta_buf.binding());
        enc.setBuffer(5, rows_mma.binding());
        enc.dispatchGroups(.{ .width = slots }, .{ .width = 512 });
        enc.barrier();
        enc.setPipeline(m_gate);
        enc.setBuffer(0, rows_mma.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, desc_buf.binding());
        enc.setBuffer(3, meta_buf.binding());
        enc.setBuffer(4, dots.binding());
        enc.dispatchGroups(.{ .width = 2 * inter / 128, .height = max_tiles }, .{ .width = 256 });
        enc.barrier();
        enc.setPipeline(m_act);
        enc.setBuffer(0, dots.binding());
        enc.setBuffer(1, ids.binding());
        enc.setBuffer(2, weights.binding());
        enc.setBuffer(3, desc_buf.binding());
        enc.setBuffer(4, meta_buf.binding());
        enc.dispatchGroups(.{ .width = slots }, .{ .width = 128 });
        enc.barrier();
        enc.setPipeline(m_down);
        enc.setBuffer(0, dots.binding());
        enc.setBuffer(1, weights.binding());
        enc.setBuffer(2, desc_buf.binding());
        enc.setBuffer(3, rweights.binding());
        enc.setBuffer(4, rows_mma.binding());
        enc.setBuffer(5, meta_buf.binding());
        enc.dispatchGroups(.{ .width = hidden / 128, .height = max_tiles }, .{ .width = 256 });
        enc.end();
        _ = try cmd.submitAndWait();

        const ref_f = std.mem.bytesAsSlice(f32, rows_ref.contents())[0 .. slots * hidden];
        const mma_f = std.mem.bytesAsSlice(f32, rows_mma.contents())[0 .. slots * hidden];
        var max_err: f32 = 0;
        var max_mag: f32 = 0;
        for (ref_f, mma_f) |a, b| {
            const mag = @abs(a);
            if (mag > max_mag) max_mag = mag;
            const err = @abs(a - b);
            if (err > max_err) max_err = err;
        }
        try std.testing.expect(max_mag > 0.1);
        try std.testing.expect(max_err <= 0.05 * max_mag + 0.02);
    }
}

test "batch4 BF16 and Q8 greedy heads match four vector dispatches bit for bit" {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const final = try lib.pipeline(device, "qwen4_argmax_final");
    defer final.deinit();

    const width = 256;
    const vocab = 273; // Multiple blocks, with a partial last block.
    const group = 32;
    const blocks = (vocab + 127) / 128;
    const pair_stride = blocks * 2 * @sizeOf(u32);
    const x = try device.newBuffer(4 * width * @sizeOf(u16));
    defer x.deinit();
    const pairs = try device.newBuffer(4 * pair_stride);
    defer pairs.deinit();
    const reference = try device.newBuffer(4 * pair_stride);
    defer reference.deinit();
    const tokens = try device.newBuffer(4 * @sizeOf(u32));
    defer tokens.deinit();
    const ref_tokens = try device.newBuffer(4 * @sizeOf(u32));
    defer ref_tokens.deinit();

    var prng = std.Random.DefaultPrng.init(9753);
    const random = prng.random();
    const input = std.mem.bytesAsSlice(u16, x.contents());
    for (input[0..width], input[width..][0..width]) |*pos, *neg| {
        pos.* = 0x3c00 | (random.int(u16) & 0x83ff);
        neg.* = pos.* ^ 0x8000;
    }
    @memset(input[2 * width ..], 0); // Lane 2 ties every token at zero.
    input[3 * width + 17] = 0x7fc0; // Lane 3 ties every token at NaN.

    inline for (.{ false, true }) |q8| {
        const vec = try lib.pipeline(device, if (q8) "qwen4_head_argmax_q8_vec" else "qwen4_head_argmax_bf16_vec");
        defer vec.deinit();
        const batch = try lib.pipeline(device, if (q8) "qwen4_head_argmax_q8_batch4" else "qwen4_head_argmax_bf16_batch4");
        defer batch.deinit();
        const weights = try device.newBuffer(vocab * width * (if (q8) @as(usize, 1) else 2));
        defer weights.deinit();
        const scales = if (q8) try device.newBuffer(vocab * (width / group) * @sizeOf(u16)) else {};
        defer if (q8) scales.deinit();
        const biases = if (q8) try device.newBuffer(vocab * (width / group) * @sizeOf(u16)) else {};
        defer if (q8) biases.deinit();
        if (q8) {
            for (weights.contents()) |*code| code.* = random.int(u8);
            for (std.mem.bytesAsSlice(u16, scales.contents())) |*scale| scale.* = 0x3b00 | @as(u16, random.int(u8));
            for (std.mem.bytesAsSlice(u16, biases.contents())) |*bias| bias.* = 0xbe00 | @as(u16, random.int(u8));
        } else {
            for (std.mem.bytesAsSlice(u16, weights.contents())) |*w| w.* = 0x3c00 | (random.int(u16) & 0x83ff);
        }

        for (0..2) |round_output| {
            const params = [4]u32{ width, vocab, if (q8) group else 0, @intCast(round_output) };
            const cmd = try queue.commandBuffer();
            const enc = try cmd.encoder();
            enc.setPipeline(batch);
            enc.setBuffer(0, x.binding());
            enc.setBuffer(1, weights.binding());
            if (q8) {
                enc.setBuffer(2, scales.binding());
                enc.setBuffer(3, biases.binding());
            }
            const output_slot = if (q8) 4 else 2;
            enc.setBuffer(output_slot, pairs.binding());
            enc.setBytes(output_slot + 1, std.mem.asBytes(&params));
            enc.dispatchGroups(.{ .width = blocks }, .{ .width = 128 });

            enc.setPipeline(vec);
            for (0..4) |b| {
                enc.setBuffer(0, .{ .buffer = x, .offset = b * width * @sizeOf(u16) });
                enc.setBuffer(output_slot, .{ .buffer = reference, .offset = b * pair_stride });
                enc.dispatchGroups(.{ .width = blocks }, .{ .width = 128 });
            }
            enc.barrier();

            enc.setPipeline(final);
            enc.setBytes(2, std.mem.asBytes(&@as(u32, blocks)));
            for (0..4) |b| {
                for ([_]metal.Buffer{ pairs, reference }, [_]metal.Buffer{ tokens, ref_tokens }) |candidates, out| {
                    enc.setBuffer(0, .{ .buffer = candidates, .offset = b * pair_stride });
                    enc.setBuffer(1, .{ .buffer = out, .offset = b * @sizeOf(u32) });
                    enc.dispatchGroups(.{ .width = 1 }, .{ .width = 128 });
                }
            }
            enc.end();
            _ = try cmd.submitAndWait();

            const got = std.mem.bytesAsSlice(u32, pairs.contents());
            try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, reference.contents()), got);
            const winners = std.mem.bytesAsSlice(u32, tokens.contents());
            try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, ref_tokens.contents()), winners);
            try std.testing.expect(winners[0] != winners[1]);
            try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, winners[2..]);
            for (2..4) |b| {
                for (0..blocks) |block| {
                    const pair = (b * blocks + block) * 2;
                    try std.testing.expectEqual(@as(u32, @intCast(block * 128)), got[pair + 1]);
                }
            }
        }
    }
}

const oracle = @import("qwen4_oracle.zig");
const coding_prompt = oracle.coding_prompt;
const prompt_ids = oracle.prompt_ids;
const expected_ids = oracle.expected_ids;

test "live tokenizer reproduces the complete Hugging Face coding prompt" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_TOKENIZER") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const path = try std.fs.path.join(a, &.{ root, "tokenizer.json" });
    defer a.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, a, .limited(128 * 1024 * 1024));
    defer a.free(json);
    var tokenizer = try @import("tokenizer.zig").Tokenizer.init(a, json);
    defer tokenizer.deinit();
    const actual = try tokenizer.encode(a, coding_prompt);
    defer a.free(actual);
    try std.testing.expectEqualSlices(u32, &prompt_ids, actual);
}

test "live Nano greedy decode matches every reference oracle token" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var model = try @import("qwen4_model.zig").Model.open(a, device, root);
    defer model.deinit();
    var hple = try @import("hple.zig").Hple.openWithIo(a, std.testing.io, hple_path);
    defer hple.deinit();
    var engine = try @import("qwen4_metal.zig").Engine.init(a, device, &model, prompt_ids.len + expected_ids.len, 16);
    defer engine.deinit();
    _ = try engine.prefill(&hple, &prompt_ids, .greedy);
    var actual: [expected_ids.len]u32 = undefined;
    for (&actual, 0..) |*slot, i| {
        slot.* = engine.winner();
        if (i + 1 < actual.len) _ = try engine.step(&hple, slot.*, .greedy);
    }
    try std.testing.expectEqualSlices(u32, &expected_ids, &actual);

    const native = @import("qwen4_metal.zig");
    if (engine.supportsFusedRouter()) {
        engine.reset();
        _ = try engine.prefill(&hple, &prompt_ids, .greedy);
        var profile: native.Profile = .{ .verify_router = true };
        try engine.profileStep(std.testing.io, &hple, engine.winner(), &profile);
        try std.testing.expectEqual(expected_ids[1], engine.winner());
        try std.testing.expectEqual(@as(usize, 40), profile.router_matches);
        try std.testing.expectEqual(@as(usize, 80), profile.stages.get(.hc_down_inject).calls);
        try std.testing.expectEqual(@as(usize, 30), profile.stages.get(.gdn_exl3_qkvz).calls);
        try std.testing.expectEqual(@as(usize, 10), profile.stages.get(.qsa_scores_attend).calls);
        try std.testing.expectEqual(@as(usize, 1), profile.stages.get(.lm_head_argmax).calls);
    }

    const Engine = native.Engine;
    var batch = try Engine.initBatch(a, device, &model, prompt_ids.len + expected_ids.len, 16, 4);
    defer batch.deinit();
    var ids: [4]u32 = undefined;
    for (&ids, 0..) |*id, lane| {
        _ = try batch.prefillLane(&hple, lane, &prompt_ids, .greedy);
        id.* = batch.winner();
    }
    for (expected_ids, 0..) |expected, i| {
        try std.testing.expectEqual(@as([4]u32, @splat(expected)), ids);
        if (i + 1 < expected_ids.len) ids = (try batch.stepBatch(&hple, ids)).tokens;
    }

    // Different prefixes and lengths, including replacing a request in
    // an occupied batch. Compare against B=1 at each decode position.
    batch.reset();
    var reference: [4][5]u32 = undefined;
    for (&ids, &reference, 0..) |*id, *ref, lane| {
        const prefix = prompt_ids[lane .. lane + 8 + lane];
        engine.reset();
        _ = try engine.prefill(&hple, prefix, .greedy);
        for (ref) |*token| {
            token.* = engine.winner();
            _ = try engine.step(&hple, token.*, .greedy);
        }
        if (lane != 2) {
            _ = try batch.prefillLane(&hple, lane, prefix, .greedy);
            id.* = batch.winner();
        }
    }
    _ = try batch.prefillLane(&hple, 2, &.{ 12, 34, 56 }, .greedy);
    try batch.resetLane(2);
    _ = try batch.prefillLane(&hple, 2, prompt_ids[2..12], .greedy);
    ids[2] = batch.winner();
    for (0..4) |i| {
        for (ids, reference) |got, want| try std.testing.expectEqual(want[i], got);
        if (i < 3) ids = (try batch.stepBatch(&hple, ids)).tokens;
    }

    // There is now a retained lookahead command for the next old batch.
    // Replacing a lane invalidates that command, not the other lane states.
    try batch.resetLane(2);
    const replacement = prompt_ids[0..9];
    _ = try batch.prefillLane(&hple, 2, replacement, .greedy);
    ids[2] = batch.winner();
    engine.reset();
    _ = try engine.prefill(&hple, replacement, .greedy);
    try std.testing.expectEqual(engine.winner(), ids[2]);
    _ = try engine.step(&hple, ids[2], .greedy);
    const resumed = try batch.stepBatch(&hple, ids);
    for (resumed.tokens, reference, 0..) |got, want, lane| {
        try std.testing.expectEqual(if (lane == 2) engine.winner() else want[4], got);
    }
}
