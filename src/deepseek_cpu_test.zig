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
