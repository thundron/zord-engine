const std = @import("std");
const vulkan = @import("vulkan.zig");
const testing = std.testing;

fn openDevice() !vulkan.Device {
    return vulkan.Device.init() catch |err| {
        std.log.err("Vulkan GPU required for this suite: {s}", .{vulkan.lastError()});
        return err;
    };
}

test {
    _ = @import("deepseek_v41_vulkan.zig");
    _ = @import("qwen4_vulkan_attention_test.zig");
}

test "embedded SPIR-V: resident RMSNorm, BF16 head and argmax" {
    var gpu = try openDevice();
    defer gpu.deinit();
    try testing.expect(gpu.name().len != 0);

    const x: [64]f32 = @splat(2);
    const norm_weights: [64]f32 = @splat(1);
    // Row 2 is slightly higher in FP32, but rows 1 and 2 tie after BF16 rounding.
    const head_weights = @as([64]u16, @splat(0x3f80)) ++ @as([127]u16, @splat(0x4000)) ++ .{0x4001};
    const input = try gpu.upload(std.mem.asBytes(&x));
    const scale = try gpu.upload(std.mem.asBytes(&norm_weights));
    const head = try gpu.upload(std.mem.asBytes(&head_weights));
    const normalized = try gpu.allocate(@sizeOf(@TypeOf(x)));
    const gemv_scores = try gpu.allocate(3 * @sizeOf(f32));
    const scores = try gpu.allocate(3 * @sizeOf(f32));
    const winner = try gpu.allocate(@sizeOf(u32));
    const compute = gpu.state;

    try compute.batchBegin();
    errdefer compute.batchAbort() catch {};
    try compute.batchRmsNorm(input, scale, normalized, 1, 64, 0, 0, false);
    try compute.batchBarrier();
    try compute.batchGemv(normalized, head, gemv_scores, 1, 64, 3);
    const shard: vulkan.common.ArgmaxShard = .{
        .weights = head,
        .scales = 0,
        .biases = 0,
        .out = 3,
        .bits = 0,
        .group = 0,
        .scale_mode = 0,
        .bias_mode = 0,
    };
    try compute.batchLmHeadLogits(normalized, scores, 64, 1, shard);
    try compute.batchLmHeadArgmax(normalized, winner, 64, 1, &.{shard});
    try compute.batchSubmit();

    var got: [3]f32 = undefined;
    var token: u32 = undefined;
    try compute.download(gemv_scores, std.mem.asBytes(&got).ptr, @sizeOf(@TypeOf(got)));
    try testing.expectEqual([3]f32{ 64, 128, 128.015625 }, got);
    try compute.download(scores, std.mem.asBytes(&got).ptr, @sizeOf(@TypeOf(got)));
    try compute.download(winner, std.mem.asBytes(&token).ptr, @sizeOf(u32));
    try testing.expectEqual([3]f32{ 64, 128, 128 }, got);
    try testing.expectEqual(@as(u32, 1), token);
}

fn headBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn headF32(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn headRoundEven(x: f32) f32 {
    const lo = @floor(x);
    if (x - lo == 0.5) return if (@mod(lo, 2) == 0) lo else lo + 1;
    return @round(x);
}

test "embedded SPIR-V: Q6 and Q8 head packing, logits and greedy ties" {
    var gpu = try openDevice();
    defer gpu.deinit();
    const compute = gpu.state;
    const rows = 19; // Partial last argmax tile and odd metadata count.
    const width = 192;
    const groups_per_row = width / 64;
    const groups = rows * groups_per_row;
    var x: [width]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(1 + i % 7)) / 16;
    const input = try gpu.upload(std.mem.asBytes(&x));
    const scores = try gpu.allocateUninitialized(rows * @sizeOf(f32));
    const winner = try gpu.allocateUninitialized(4);
    const zero_row: [width]u16 = @splat(0);
    const prefix: vulkan.common.ArgmaxShard = .{
        .weights = try gpu.upload(std.mem.asBytes(&zero_row)),
        .scales = 0,
        .biases = 0,
        .out = 1,
        .bits = 0,
        .group = 0,
        .scale_mode = 0,
        .bias_mode = 0,
    };

    inline for (.{ 6, 8 }) |bits| {
        const levels = (1 << bits) - 1;
        var raw: [rows * width]u16 = undefined;
        var want_words: [groups * 2 * bits]u32 = @splat(0);
        var want_scales: [groups]u16 = undefined;
        var want_biases: [groups]u16 = undefined;
        var want_logits: [rows]f32 = @splat(0);
        for (0..groups) |g| {
            // Two identical maxima spanning the tile boundary; the duplicate
            // shard below also exercises exact ties across shard offsets.
            const peak = g / groups_per_row == 15 or g / groups_per_row == 16;
            const lo: f32, const hi: f32 = if (peak) .{ 12.0, 12.0 } else switch (g % 3) {
                0 => .{ -@as(f32, levels - 16), 16.0 }, // Positive scale, halfway codes.
                1 => .{ -1.0, 2.25 }, // Negative scale with zero anchoring.
                else => .{ 0.0, 0.0 },
            };
            const use_min = @abs(lo) > @abs(hi);
            const bias = if (use_min) lo else hi;
            var scale: f32 = @max((hi - lo) / levels, 1e-7) * (if (use_min) @as(f32, 1) else -1);
            const zero = headRoundEven(bias / scale);
            if (zero != 0) scale = bias / zero;
            want_scales[g] = headBf16(scale);
            want_biases[g] = headBf16(bias);
            for (0..64) |j| {
                const value = switch (j) {
                    0 => lo,
                    63 => hi,
                    else => if (peak) lo else switch (g % 3) {
                        0 => -0.5 * @as(f32, @floatFromInt(j % 16)),
                        1 => -1.0 + @as(f32, @floatFromInt(j % 13)) / 4,
                        else => lo,
                    },
                };
                raw[g * 64 + j] = headBf16(value);
                const code: u32 = @intFromFloat(@max(0, @min(levels, headRoundEven((value - bias) / scale))));
                // Pack individual bits (independent of the GPU pair/word assembly).
                for (0..bits) |b| {
                    if (code & (@as(u32, 1) << @intCast(b)) == 0) continue;
                    const bit = (g * 64 + j) * bits + b;
                    want_words[bit / 32] |= @as(u32, 1) << @intCast(bit % 32);
                }
                const w = @mulAdd(f32, @floatFromInt(code), headF32(want_scales[g]), headF32(want_biases[g]));
                want_logits[g / groups_per_row] += x[(g % groups_per_row) * 64 + j] * w;
            }
        }
        const raw_id = try gpu.upload(std.mem.asBytes(&raw));
        const shard: vulkan.common.ArgmaxShard = .{
            .weights = try gpu.allocateUninitialized(@sizeOf(@TypeOf(want_words))),
            .scales = try gpu.allocateUninitialized(@sizeOf(@TypeOf(want_scales))),
            .biases = try gpu.allocateUninitialized(@sizeOf(@TypeOf(want_biases))),
            .out = rows,
            .bits = bits,
            .group = 64,
            .scale_mode = 1,
            .bias_mode = 1,
        };
        try compute.quantizeLmHead(raw_id, width, shard);
        var words: @TypeOf(want_words) = undefined;
        var scales: @TypeOf(want_scales) = undefined;
        var biases: @TypeOf(want_biases) = undefined;
        try compute.download(shard.weights, std.mem.asBytes(&words).ptr, @sizeOf(@TypeOf(words)));
        try compute.download(shard.scales, std.mem.asBytes(&scales).ptr, @sizeOf(@TypeOf(scales)));
        try compute.download(shard.biases, std.mem.asBytes(&biases).ptr, @sizeOf(@TypeOf(biases)));
        try testing.expectEqualSlices(u32, &want_words, &words);
        try testing.expectEqualSlices(u16, &want_scales, &scales);
        try testing.expectEqualSlices(u16, &want_biases, &biases);

        try compute.batchBegin();
        errdefer compute.batchAbort() catch {};
        try compute.batchLmHeadLogits(input, scores, width, 1, shard);
        try compute.batchLmHeadArgmax(input, winner, width, 1, &.{ prefix, shard, shard });
        try compute.batchSubmit();
        var logits: [rows]f32 = undefined;
        var id: u32 = undefined;
        try compute.download(scores, std.mem.asBytes(&logits).ptr, @sizeOf(@TypeOf(logits)));
        try compute.download(winner, std.mem.asBytes(&id).ptr, @sizeOf(@TypeOf(id)));
        for (logits, want_logits) |got, want| try testing.expectEqual(headF32(headBf16(want)), got);
        try testing.expectEqual(@as(u32, 16), id);

        // Make the last group invalid so another workgroup must flag it.
        const inf: u16 = 0x7f80;
        try compute.writeResident(raw_id, std.mem.asBytes(&inf).ptr, 2, @sizeOf(@TypeOf(raw)) - 2);
        try testing.expectError(error.NonFiniteHeadWeight, compute.quantizeLmHead(raw_id, width, shard));
    }
}

test "live Nano Vulkan graph: token advance, logits and reset" {
    const dir = std.mem.span(std.c.getenv("ZORD_VULKAN_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const qwen = @import("qwen4_vulkan.zig");
    const Config = @import("qwen4_config.zig").Config;
    const Hple = @import("hple.zig").Hple;
    const a = testing.allocator;
    var gpu = try openDevice();
    defer gpu.deinit();
    var config = try Config.load(a, dir);
    defer config.deinit();
    var hple = try Hple.openWithIo(a, testing.io, hple_path);
    defer hple.deinit();
    const bits = if (std.c.getenv("ZORD_VULKAN_QWEN4_HEAD_BITS")) |value| try std.fmt.parseInt(u8, std.mem.span(value), 10) else 16;
    var engine = qwen.Engine.init(a, &gpu, dir, &config, 3, bits) catch |err| {
        std.debug.print("Nano Vulkan init: {t}: {s}\n", .{ err, vulkan.lastError() });
        return err;
    };
    defer engine.deinit();
    engine.prefill(&hple, &.{ 12, 34 }, .greedy) catch |err| {
        std.debug.print("Nano Vulkan prefill: {t}: {s}\n", .{ err, vulkan.lastError() });
        return err;
    };
    const first = engine.winner();
    try engine.step(&hple, first, .logits);
    const next = engine.winner();
    // Observed on the Nano-EXL3 release with its 3.0bpw HPLE file, using
    // the existing native Metal implementation as the independent oracle.
    if (bits == 16) try testing.expectEqual([2]u32{ 79, 12 }, .{ first, next });
    try testing.expectEqual(config.vocab_size, engine.logits().len);
    try testing.expectError(error.EmptyPrompt, engine.prefill(&hple, &.{}, .none));
    try testing.expectError(error.InvalidContextLength, engine.step(&hple, next, .greedy));
    engine.reset();
    try engine.prefill(&hple, &.{ 12, 34 }, .logits);
    try testing.expectEqual(first, engine.winner());
    try engine.step(&hple, first, .greedy);
    try testing.expectEqual(next, engine.winner());
}

test "live Nano Vulkan pinned greedy oracle: single, SAM and tree" {
    const dir = std.mem.span(std.c.getenv("ZORD_VULKAN_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const oracle = @import("qwen4_oracle.zig");
    const spec = @import("spec_cli.zig");
    const a = testing.allocator;
    var gpu = try openDevice();
    defer gpu.deinit();
    var config = try @import("qwen4_config.zig").Config.load(a, dir);
    defer config.deinit();
    var hple = try @import("hple.zig").Hple.openWithIo(a, testing.io, hple_path);
    defer hple.deinit();
    const capacity = oracle.prompt_ids.len + oracle.expected_ids.len;
    var engine = try @import("qwen4_vulkan.zig").Engine.init(a, &gpu, dir, &config, capacity, 16);
    defer engine.deinit();

    const before_prefill = gpu.state.total_submits;
    try engine.prefill(&hple, &oracle.prompt_ids, .greedy);
    try testing.expect(gpu.state.total_submits - before_prefill < oracle.prompt_ids.len);
    try testing.expectEqual(oracle.expected_ids[0], engine.winner());
    const trace = try engine.profileStep(testing.io, &hple, engine.winner());
    try testing.expectEqual(@as(u64, 1), trace.submits);
    try testing.expectEqual(@as(u32, 0), trace.timing.descriptor_allocations);
    try testing.expectEqual(@as(u32, 0), trace.timing.descriptor_updates);
    try testing.expect(trace.dispatches > 0);
    if (trace.gpu_available) for (trace.gpu_ms) |ms| try testing.expect(std.math.isFinite(ms) and ms >= 0);
    for (oracle.expected_ids[1..], 1..) |expected, i| {
        try testing.expectEqual(expected, engine.winner());
        if (i + 1 < oracle.expected_ids.len) try engine.step(&hple, expected, .greedy);
    }

    try engine.prepareSpeculation();
    for ([_]spec.DraftMode{ .sam, .tree }) |mode| {
        engine.reset();
        try engine.prefill(&hple, &oracle.prompt_ids, .greedy);
        var drafter = try spec.Drafter.init(a, capacity, spec.min_match);
        defer drafter.deinit();
        try drafter.start(&oracle.prompt_ids);
        var actual: [oracle.expected_ids.len]u32 = undefined;
        const before = gpu.state.total_submits;
        const decoded = try spec.decode(&drafter, &engine, &hple, &actual, &.{}, mode, spec.default_k);
        try testing.expectEqualSlices(u32, &oracle.expected_ids, actual[0..decoded.count]);
        try testing.expect(decoded.stats.accepted > 0);
        try testing.expect(decoded.stats.verification_calls > 0);
        try testing.expectEqual(decoded.stats.target_forward_calls, gpu.state.total_submits - before);
    }
}

test "live Nano Vulkan pinned greedy oracle: all four active lanes" {
    const dir = std.mem.span(std.c.getenv("ZORD_VULKAN_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const oracle = @import("qwen4_oracle.zig");
    const Engine = @import("qwen4_vulkan.zig").Engine;
    const a = testing.allocator;
    var gpu = try openDevice();
    defer gpu.deinit();
    var config = try @import("qwen4_config.zig").Config.load(a, dir);
    defer config.deinit();
    var hple = try @import("hple.zig").Hple.openWithIo(a, testing.io, hple_path);
    defer hple.deinit();
    var engine = try Engine.initBatch(a, &gpu, dir, &config, oracle.prompt_ids.len + oracle.expected_ids.len, 16, 4);
    defer engine.deinit();
    for (0..4) |lane| try engine.prefillLane(&hple, lane, &oracle.prompt_ids, .greedy);
    for (oracle.expected_ids, 0..) |expected, i| {
        var rows: [4]Engine.Advance = undefined;
        for (&rows, 0..) |*row, lane| {
            try testing.expectEqual(expected, (try engine.sequence(lane)).winner());
            row.* = .{ .lane = lane, .token = expected };
        }
        if (i + 1 == oracle.expected_ids.len) break;
        if (i == 0) try testing.expectError(error.DuplicateLane, engine.stepActive(&hple, &.{ rows[0], rows[0] }));
        const before = gpu.state.total_submits;
        try engine.stepActive(&hple, &rows);
        try testing.expectEqual(before + 1, gpu.state.total_submits);
    }
}
