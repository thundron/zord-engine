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
}

test "embedded SPIR-V: resident RMSNorm, BF16 head and argmax" {
    var gpu = try openDevice();
    defer gpu.deinit();
    try testing.expect(gpu.name().len != 0);

    const x: [64]f32 = @splat(2);
    const norm_weights: [64]f32 = @splat(1);
    const head_weights = @as([64]u16, @splat(0x3f80)) ++ @as([128]u16, @splat(0x4000));
    const input = try gpu.upload(std.mem.asBytes(&x));
    const scale = try gpu.upload(std.mem.asBytes(&norm_weights));
    const head = try gpu.upload(std.mem.asBytes(&head_weights));
    const normalized = try gpu.allocate(@sizeOf(@TypeOf(x)));
    const scores = try gpu.allocate(3 * @sizeOf(f32));
    const winner = try gpu.allocate(@sizeOf(u32));
    const compute = gpu.state;

    try compute.batchBegin();
    errdefer compute.batchAbort() catch {};
    try compute.batchRmsNorm(input, scale, normalized, 1, 64, 0, 0, false);
    try compute.batchBarrier();
    try compute.batchGemv(normalized, head, scores, 1, 64, 3);
    try compute.batchLmHeadArgmax(normalized, winner, 64, 0, &.{.{
        .weights = head,
        .scales = 0,
        .biases = 0,
        .out = 3,
        .bits = 0,
        .group = 0,
        .scale_mode = 0,
        .bias_mode = 0,
    }});
    try compute.batchSubmit();

    var got: [3]f32 = undefined;
    var token: u32 = undefined;
    try compute.download(scores, std.mem.asBytes(&got).ptr, @sizeOf(@TypeOf(got)));
    try compute.download(winner, std.mem.asBytes(&token).ptr, @sizeOf(u32));
    try testing.expectEqual([3]f32{ 64, 128, 128 }, got);
    try testing.expectEqual(@as(u32, 1), token);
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
    var engine = qwen.Engine.init(a, &gpu, dir, &config, 3, 16) catch |err| {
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
    try testing.expectEqual([2]u32{ 79, 12 }, .{ first, next });
    try testing.expectEqual(config.vocab_size, engine.logits().len);
    try testing.expectError(error.EmptyPrompt, engine.prefill(&hple, &.{}, .none));
    try testing.expectError(error.InvalidContextLength, engine.step(&hple, next, .greedy));
    engine.reset();
    try engine.prefill(&hple, &.{ 12, 34 }, .logits);
    try testing.expectEqual(first, engine.winner());
    try engine.step(&hple, first, .greedy);
    try testing.expectEqual(next, engine.winner());
}
