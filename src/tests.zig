const std = @import("std");
const metal = @import("metal.zig");

test {
    _ = @import("main.zig");
    _ = @import("service.zig");
    _ = @import("service_cli.zig");
    _ = @import("server_test.zig");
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

// Reference greedy coding prompt (upstream EXL3 oracle, 64 tokens,
// including the terminal newline and no chat template).
const coding_prompt = "Refactor this Python function to add type hints and preserve exact behavior:\n" ++
    "def fibonacci_cache(n):\n" ++
    "    memo = {0: 0, 1: 1}\n" ++
    "    for i in range(2, n + 1):\n" ++
    "        memo[i] = memo[i - 1] + memo[i - 2]\n" ++
    "    return memo[n]\n";
const prompt_ids = [_]u32{
    3812,  5444, 411,   12654, 709,  310,  884, 913,   29642, 321, 20480, 4581, 7465, 25,
    198,   727,  73111, 11198, 1393, 1590, 198, 262,   20781, 283, 313,   15,   25,   220,
    15,    11,   220,   16,    25,   220,  16,  92,    198,   262, 364,   585,  303,  2020,
    7,     17,   11,    307,   478,  220,  16,  1590,  198,   285, 20781, 957,  60,   283,
    20781, 957,  471,   220,   16,   60,   478, 20781, 957,   471, 220,   17,   60,   198,
    262,   460,  20781, 7426,  60,   198,
};
const expected_ids = [_]u32{
    727, 73111, 11198, 1393, 25,  514, 8,   1411, 514,   25,   198, 262, 20781, 283, 313,
    15,  25,    220,   15,   11,  220, 16,  25,   220,   16,   92,  198, 262,   364, 585,
    303, 2020,  7,     17,   11,  307, 478, 220,  16,    1590, 198, 285, 20781, 957, 60,
    283, 20781, 957,   471,  220, 16,  60,  478,  20781, 957,  471, 220, 17,    60,  198,
    262, 460,   20781, 7426,
};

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
