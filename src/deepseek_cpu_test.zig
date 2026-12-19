const std = @import("std");
const engine = @import("deepseek_cpu.zig").Engine;
const Kind = @import("deepseek_v41_accel.zig").Kind;
const t = std.testing;

pub fn parity(kind: Kind) !void {
    const a = t.allocator;
    const cpu = try engine.fromFixture(a, 2, 128, true);
    defer cpu.deinit(a);
    const gpu = try engine.fromFixture(a, 2, 128, true);
    defer gpu.deinit(a);
    try gpu.enableAttention(a, kind);
    const first: []const u32 = &.{ 'a', '!', '9', 5, 'x', ' ', 'b', 'c', '.', 'a', '2' };
    const second: []const u32 = &.{ 12, 31, 120, 'e', 't', 'a', 'p' };
    for ([_][]const u32{ first, second }, 0..) |ids, lane| {
        try cpu.prefill(lane, ids, .logits);
        try gpu.prefill(lane, ids, .logits);
        try equalLogits(cpu, gpu, lane);
    }
    for ([_]usize{ 1, 0, 0, 1, 0 }) |lane| {
        try cpu.step(lane, 'z', .logits);
        try gpu.step(lane, 'z', .logits);
        try equalLogits(cpu, gpu, lane);
    }
    gpu.reset(0);
    cpu.reset(0);
    try cpu.prefill(0, second, .hidden);
    try gpu.prefill(0, second, .hidden);
    for (cpu.lanes[0].hidden, gpu.lanes[0].hidden) |want, got| try t.expectApproxEqAbs(want, got, 2e-5);
}

fn equalLogits(cpu: *engine, gpu: *engine, lane: usize) !void {
    for (cpu.lanes[lane].logits, gpu.lanes[lane].logits) |want, got| {
        if (std.math.isFinite(want)) try t.expectApproxEqAbs(want, got, 6e-5) else try t.expectEqual(want, got);
    }
}

pub fn cascadeParity(kind: Kind) !void {
    const backend = @import("inference_backend.zig");
    const spec = @import("speculative.zig");
    const a = t.allocator;
    var cpu = try backend.Backend.init(t.io, a, .{
        .synthetic_deepseek = true,
        .context = 128,
        .slots = 1,
        .speculation = .cascade,
    });
    defer cpu.deinit();
    var gpu = try backend.Backend.init(t.io, a, .{
        .synthetic_deepseek = true,
        .context = 128,
        .slots = 1,
        .speculation = .cascade,
        .backend = switch (kind) {
            .metal => .metal,
            .vulkan => .vulkan,
        },
    });
    defer gpu.deinit();
    const ref = cpu.data.flash_cpu;
    const dev = gpu.data.flash_cpu;
    try t.expect(dev.runner.?.attention_executor != null and dev.proposer.?.executor != null);
    const prompt = [_]u32{ 'F', 'l', 'a', 's', 'h', ' ', '1', '2', '1', '4' };
    try ref.prefill(0, &prompt, .greedy);
    try dev.prefill(0, &prompt, .greedy);
    var worst: f32 = 0;
    const parity_steps = 12;
    var matches: usize = 0;
    var committed: [prompt.len + parity_steps]u32 = undefined;
    committed[0..prompt.len].* = prompt;
    for (committed[prompt.len..]) |*consumed| {
        const want = ref.lanes[0].greedy[0];
        try t.expectEqual(want, dev.lanes[0].greedy[0]);
        matches += 1;
        consumed.* = want;
        for (ref.lanes[0].logits, dev.lanes[0].logits) |expected, actual| {
            if (std.math.isFinite(expected)) worst = @max(worst, @abs(expected - actual)) else try t.expectEqual(expected, actual);
        }
        try ref.step(0, want, .greedy);
        try dev.step(0, want, .greedy);
    }
    try t.expect(worst < 1e-3);

    const pending = ref.lanes[0].greedy[0];
    try t.expectEqual(pending, dev.lanes[0].greedy[0]);
    var sam = try spec.Drafter.init(a, 128, 32);
    defer sam.deinit();
    try sam.start(&committed);
    const first = try sam.propose(pending, 5, &.{}, .sam);
    try t.expectEqual(@as(usize, 1), first.count); // force the real service's SAM-miss path
    const cpu_tree = try cpu.neuralPropose(0, pending, 5);
    const gpu_tree = try gpu.neuralPropose(0, pending, 5);
    try t.expect(cpu_tree.count > 1);
    try t.expectEqualSlices(spec.Node, cpu_tree.nodes(), gpu_tree.nodes());
    const cpu_verified = try cpu.verify(0, &cpu_tree, 5);
    const gpu_verified = try gpu.verify(0, &gpu_tree, 5);
    try t.expectEqualSlices(u32, cpu_verified.tokens[0..cpu_verified.count], gpu_verified.tokens[0..gpu_verified.count]);
    try t.expectEqual(cpu_verified.winner, gpu_verified.winner);
    try t.expectEqual(cpu_verified.accepted, gpu_verified.accepted);
    try sam.commit(gpu_verified.tokens[0..gpu_verified.count]);

    if (@import("builtin").mode == .fast) {
        const steps = 16;
        const cpu_ms = try warmSteps(ref, steps);
        const gpu_ms = try warmSteps(dev, steps);
        std.debug.print("deepseek flash-1214 {s}: max |logit diff|={e:.3}, greedy={d}/{d}, DSpark={d}/{d} nodes, warm CPU={d:.3} ms/token GPU={d:.3} ms/token ({d:.3}x)\n", .{
            @tagName(kind), worst, matches, matches, gpu_tree.count, cpu_tree.count, cpu_ms, gpu_ms, cpu_ms / gpu_ms,
        });
    }
}

fn warmSteps(e: *engine, steps: usize) !f64 {
    const start = std.Io.Clock.Timestamp.now(t.io, .awake);
    for (0..steps) |_| try e.step(0, e.lanes[0].greedy[0], .greedy);
    const ns: f64 = @floatFromInt(start.untilNow(t.io).raw.toNanoseconds());
    return ns / (@as(f64, @floatFromInt(steps)) * std.time.ns_per_ms);
}
