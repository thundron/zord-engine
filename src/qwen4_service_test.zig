const std = @import("std");
const metal = @import("metal.zig");
const native = @import("qwen4_metal.zig");
const Model = @import("qwen4_model.zig").Model;
const Hple = @import("hple.zig").Hple;
const testing = std.testing;

fn hiddenIsLive(x: []const f32) !void {
    try testing.expectEqual(native.hidden_size, x.len);
    var nonzero: usize = 0;
    for (x) |v| {
        try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)) & 0xffff); // BF16 checkpoint activation rounding
        if (v != 0) nonzero += 1;
    }
    try testing.expect(nonzero > x.len / 2);
}

pub fn metalProof() !void {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var model = try Model.open(a, device, root);
    defer model.deinit();
    var hple = try Hple.openWithIo(a, testing.io, hple_path);
    defer hple.deinit();
    const capacity = 520;
    var serial = try native.Engine.init(a, device, &model, capacity, 16);
    defer serial.deinit();
    var batch = try native.Engine.initBatch(a, device, &model, capacity, 16, native.max_lanes);
    defer batch.deinit();

    const inputs_base = [_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 913, 29642, 321, 20480, 4581, 7465, 25, 198, 727, 73111, 11198, 1393, 1590 };
    var inputs: [native.max_lanes]native.LaneToken = undefined;
    var winners: [native.max_lanes]u32 = undefined;
    var vectors: [native.max_lanes][native.hidden_size]f32 = undefined;
    var serial_gpu: f64 = 0;
    for (&inputs, &winners, &vectors, 0..) |*row, *winner, *vector, slot| {
        const lane = (slot * 5 + 15) % native.max_lanes;
        const prefix = inputs_base[lane..][0 .. lane % 4 + 1];
        const token = inputs_base[inputs_base.len - 1 - lane];
        try testing.expect(batch.hiddenStateLane(lane) == null);
        _ = try batch.prefillLane(&hple, lane, prefix, .none);
        try testing.expect(batch.hiddenStateLane(lane) == null);
        row.* = .{ .lane = lane, .token = token };
        serial.reset();
        _ = try serial.prefill(&hple, prefix, .none);
        serial_gpu += try serial.step(&hple, token, .greedy);
        winner.* = serial.winner();
        @memcpy(vector, serial.hiddenState().?);
    }
    try testing.expectEqual(@as(usize, 0), (try batch.stepActive(&hple, &.{})).count);
    try testing.expectError(error.DuplicateLane, batch.stepActive(&hple, &.{ inputs[0], inputs[0] }));
    try testing.expectError(error.InvalidLane, batch.stepActive(&hple, &.{ inputs[0], .{ .lane = native.max_lanes, .token = 10 } }));
    try testing.expectError(error.TokenOutOfRange, batch.stepActive(&hple, &.{ inputs[0], .{ .lane = inputs[1].lane, .token = 1_000_000 } }));

    const full = try batch.stepActive(&hple, &inputs);
    try testing.expectEqual(inputs.len, full.count);
    try testing.expect(full.gpu > 0);
    if (std.c.getenv("ZORD_REPORT_ACTIVE_TIMINGS") != null)
        std.debug.print("Nano active16 GPU: {d:.2} ms for 16 rows vs {d:.2} ms summed serial\n", .{ full.gpu * 1000, serial_gpu * 1000 });
    for (inputs, full.tokens[0..full.count], winners, &vectors) |row, got, want, *vector| {
        try testing.expectEqual(want, got.?);
        try testing.expectEqualSlices(f32, vector, batch.hiddenStateLane(row.lane).?);
    }
    try hiddenIsLive(batch.hiddenState().?);
    const live_lane = inputs[0].lane;
    const untouched_lane = inputs[1].lane;

    // Shrink/reorder the active set with a partial greedy head, mixed logits,
    // hidden-only and state-only. A retained 16-row lookahead cannot be used.
    const mixed = [_]native.LaneToken{
        .{ .lane = inputs[3].lane, .token = 12 },
        .{ .lane = inputs[2].lane, .token = 34 },
        .{ .lane = live_lane, .token = 56, .output = .logits },
        .{ .lane = inputs[4].lane, .token = 78, .output = .hidden },
        .{ .lane = inputs[5].lane, .token = 90, .output = .none },
    };
    const partial = try batch.stepActive(&hple, &mixed);
    try testing.expectEqual(mixed.len, partial.count);
    try testing.expect(partial.tokens[0] != null and partial.tokens[1] != null);
    try testing.expectEqualSlices(?u32, &.{ null, null, null }, partial.tokens[2..5]);
    try testing.expectEqual(winners[1], batch.winnerLane(untouched_lane).?);
    try testing.expectEqualSlices(f32, &vectors[1], batch.hiddenStateLane(untouched_lane).?);
    try hiddenIsLive(batch.hiddenStateLane(mixed[3].lane).?);
    try testing.expect(batch.logitsLane(mixed[3].lane) == null);
    try testing.expect(batch.hiddenStateLane(mixed[4].lane) == null);

    const lane_prefix = inputs_base[live_lane..][0 .. live_lane % 4 + 1];
    serial.reset();
    _ = try serial.prefill(&hple, lane_prefix, .none);
    _ = try serial.step(&hple, inputs[0].token, .none);
    _ = try serial.step(&hple, mixed[2].token, .logits);
    try testing.expectEqualSlices(f32, serial.hiddenState().?, batch.hiddenStateLane(live_lane).?);
    try testing.expectEqualSlices(f32, serial.logits(), batch.logitsLane(live_lane).?);

    // Budget before allocation, then restore exact state after source reuse.
    const size = try batch.snapshotBytes(live_lane);
    try testing.expectError(error.SnapshotBudgetExceeded, batch.snapshotLane(live_lane, size - 1));
    var saved = try batch.snapshotLane(live_lane, size);
    defer saved.deinit();
    try testing.expectEqual(size, saved.byteSize());
    try testing.expectEqual(lane_prefix.len + 2, saved.tokenCount());
    try testing.expectError(error.InvalidPrefixSnapshot, serial.restoreLane(0, &saved));
    try batch.resetLane(live_lane);
    try testing.expectError(error.EmptyPrefix, batch.snapshotLane(live_lane, size));
    _ = try batch.prefillLane(&hple, live_lane, &.{ 12, 34, 56 }, .greedy);
    const restored_lane = inputs[6].lane;
    try batch.restoreLane(restored_lane, &saved);
    try testing.expectEqualSlices(f32, serial.hiddenState().?, batch.hiddenState().?);
    try testing.expectEqualSlices(f32, serial.logits(), batch.logits());
    {
        var copy = try batch.snapshotLane(restored_lane, size);
        defer copy.deinit();
        try testing.expect(std.mem.eql(u8, saved.data, copy.data));
    }
    _ = try serial.step(&hple, 411, .greedy);
    const restored_step = try batch.stepActive(&hple, &.{.{ .lane = restored_lane, .token = 411 }});
    try testing.expectEqual(serial.winner(), restored_step.tokens[0].?);
    try testing.expectEqualSlices(f32, serial.hiddenState().?, batch.hiddenState().?);

    // Image insertion and lane-local M-RoPE must survive unrelated text
    // decode and snapshot/restore too. The feature fixture is direct input,
    // not a fabricated final hidden vector.
    const vision_lane = inputs[7].lane;
    const vision_ids = [_]u32{ 3812, 248056, 248056, 5444 };
    var image_features: [2 * native.hidden_size]f32 = undefined;
    for (&image_features, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) / 32.0 - 0.25;
    const prompt: native.VisionPrompt = .{
        .rows = &.{ 1, 2 },
        .positions = &.{ .{ 0, 0, 0 }, .{ 1, 2, 1 }, .{ 1, 2, 2 }, .{ 8, 8, 8 } },
        .features = &image_features,
    };
    serial.reset();
    try batch.resetLane(vision_lane);
    _ = try serial.prefillVision(&hple, &vision_ids, prompt, .hidden);
    _ = try batch.prefillVisionLane(&hple, vision_lane, &vision_ids, prompt, .hidden);
    try testing.expectEqualSlices(f32, serial.hiddenState().?, batch.hiddenState().?);
    var vision_snapshot = try batch.snapshotLane(vision_lane, 80 * 1024 * 1024);
    defer vision_snapshot.deinit();
    try batch.resetLane(vision_lane);
    try batch.restoreLane(restored_lane, &vision_snapshot);
    const vision_decode = try batch.stepActive(&hple, &.{ .{ .lane = live_lane, .token = 12 }, .{ .lane = restored_lane, .token = 34 } });
    _ = try serial.step(&hple, 34, .greedy);
    try testing.expectEqual(serial.winner(), vision_decode.tokens[1].?);
    try testing.expectEqualSlices(f32, serial.hiddenState().?, batch.hiddenStateLane(restored_lane).?);
    try testing.expect(batch.hiddenStateLane(vision_lane) == null);

    // Exercise both QSA algorithms in one packed iteration at different
    // physical positions, then prove a full lane fails before any advance.
    var long_prefix: [capacity - 1]u32 = undefined;
    for (&long_prefix, 0..) |*id, i| id.* = inputs_base[i % inputs_base.len];
    serial.reset();
    try batch.resetLane(untouched_lane);
    _ = try serial.prefill(&hple, &long_prefix, .none);
    _ = try batch.prefillLane(&hple, untouched_lane, &long_prefix, .none);
    _ = try serial.step(&hple, 411, .greedy);
    const pair = [_]native.LaneToken{ .{ .lane = restored_lane, .token = 44 }, .{ .lane = untouched_lane, .token = 411 } };
    const long_decode = try batch.stepActive(&hple, &pair);
    try testing.expectEqual(serial.winner(), long_decode.tokens[1].?);
    try testing.expectEqualSlices(f32, serial.hiddenState().?, batch.hiddenStateLane(untouched_lane).?);
    try testing.expectError(error.ContextFull, batch.stepActive(&hple, &pair));
    try testing.expectEqual(long_decode.tokens[0], batch.winnerLane(restored_lane));
    try testing.expectEqual(long_decode.tokens[1], batch.winnerLane(untouched_lane));
}

test "live Qwen4 Backend resolves checkpoint context and opens with Q4 KV" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const config = @import("qwen4_config.zig");
    const a = testing.allocator;
    var cfg = try config.Config.load(a, root);
    defer cfg.deinit();
    const opts: @import("inference_backend.zig").Options = .{ .root = root, .hple = hple, .backend = .metal, .slots = 4, .kv_bits = 4 };
    var backend = try @import("inference_backend.zig").Backend.init(testing.io, a, opts);
    defer backend.deinit();
    try testing.expectEqual(@min(config.max_context, cfg.max_position_embeddings), backend.options.context);
    try testing.expectEqual(4, backend.slots);
    try backend.prefill(3, &.{ 12, 34, 56 }, .greedy);
    const result = try backend.hidden(a, 3);
    defer a.free(result);
    try hiddenIsLive(result);
}

test "live Qwen4 1M grow-on-demand KV preserves independent lanes and prefix restores" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var model = try Model.open(a, device, root);
    defer model.deinit();
    var hple = try Hple.openWithIo(a, testing.io, hple_path);
    defer hple.deinit();

    const lanes = 4;
    const limit = @import("qwen4_config.zig").max_context;
    const sample = [_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 913, 29642, 321 };
    var prompt: [600]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = sample[i % sample.len];
    for ([_]u8{ 16, 8, 4 }, [_]usize{ 20_480, 10_880, 5760 }) |bits, bytes_per_token| {
        var engine = try native.Engine.initBatchWithKv(a, device, &model, limit, 16, lanes, bits);
        defer engine.deinit();
        engine.prefill_chunk = native.max_prefill_chunk;
        const initial = engine.allocatedKvBytes();
        const base = initial / lanes / bytes_per_token;
        try testing.expectEqual(initial, base * lanes * bytes_per_token);
        try testing.expect(base >= 2 and initial <= 16 * 1024 * 1024);
        try testing.expectEqual(limit, engine.capacity);

        // The first active step fills the last base-slab slot of lane 3. The
        // next step must not reuse a preencoded command targeting that slab.
        _ = try engine.prefillLane(&hple, 3, prompt[0 .. base - 1], .greedy);
        _ = try engine.prefillLane(&hple, 0, prompt[0..3], .greedy);
        _ = try engine.prefillLane(&hple, 1, prompt[0..3], .greedy);
        const peer = engine.winnerLane(1);
        const active = [_]native.LaneToken{ .{ .lane = 3, .token = prompt[base - 1] }, .{ .lane = 0, .token = 44 } };
        _ = try engine.stepActive(&hple, &active);
        try testing.expectEqual(initial, engine.allocatedKvBytes());
        _ = try engine.stepActive(&hple, &.{ .{ .lane = 0, .token = 55 }, .{ .lane = 3, .token = prompt[base] } });
        try testing.expectEqual(initial + 2 * base * bytes_per_token, engine.allocatedKvBytes());
        try testing.expectEqual(peer, engine.winnerLane(1));

        // Advance the detached lane into the long decode path, restore it
        // directly into an idle lane, then verify both keep identical state.
        _ = try engine.prefillLane(&hple, 3, prompt[base + 1 ..], .greedy);
        var saved = try engine.snapshotLane(3, 128 * 1024 * 1024);
        defer saved.deinit();
        try testing.expectEqual(prompt.len, saved.tokenCount());
        const before_restore = engine.allocatedKvBytes();
        try engine.restoreLane(2, &saved);
        try testing.expectEqual(2 * before_restore - initial, engine.allocatedKvBytes());
        var copy = try engine.snapshotLane(2, saved.byteSize());
        defer copy.deinit();
        try testing.expectEqualSlices(u8, saved.data, copy.data);
        try testing.expectEqual(engine.winnerLane(3), engine.winnerLane(2));
        const next = engine.winnerLane(3).?;
        _ = try engine.stepLane(&hple, 3, next, .greedy);
        const mixed = try engine.stepActive(&hple, &.{ .{ .lane = 2, .token = next }, .{ .lane = 0, .token = 66 } });
        try testing.expectEqual(engine.winnerLane(3), mixed.tokens[0]);
        try testing.expectEqualSlices(f32, engine.hiddenStateLane(3).?, engine.hiddenStateLane(2).?);
        try testing.expectEqual(peer, engine.winnerLane(1));
        try engine.resetLane(2);
        try testing.expectEqual(before_restore, engine.allocatedKvBytes());
        try testing.expectError(error.EmptyPrefix, engine.snapshotBytes(2));
        try engine.resetLane(3);
        try testing.expectEqual(initial, engine.allocatedKvBytes());
        try testing.expectEqual(peer, engine.winnerLane(1));
    }
}

pub fn vulkanProof() !void {
    const vk = @import("vulkan.zig");
    if (comptime !vk.enabled) return error.SkipZigTest;
    const root = std.mem.span(std.c.getenv("ZORD_VULKAN_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = testing.allocator;
    var device = try vk.Device.init();
    defer device.deinit();
    var cfg = try @import("qwen4_config.zig").Config.load(a, root);
    defer cfg.deinit();
    var hple = try Hple.openWithIo(a, testing.io, hple_path);
    defer hple.deinit();
    var engine = try @import("qwen4_vulkan.zig").Engine.init(a, &device, root, &cfg, 3, 16);
    defer engine.deinit();
    try testing.expect(engine.hiddenState() == null);
    try engine.stepLane(&hple, 0, 12, .none);
    try testing.expect(engine.hiddenState() == null);
    try engine.stepLane(&hple, 0, 34, .hidden);
    const reference = try a.dupe(f32, engine.hiddenState().?);
    defer a.free(reference);
    try hiddenIsLive(reference);
    try engine.resetLane(0);
    try testing.expect(engine.hiddenState() == null);
    try engine.prefillLane(&hple, 0, &.{ 12, 34 }, .greedy);
    try testing.expectEqual(@as(u32, 79), engine.winner());
    try testing.expectEqualSlices(f32, reference, engine.hiddenState().?);
}
