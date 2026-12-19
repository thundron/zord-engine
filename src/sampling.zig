const std = @import("std");

pub const Options = struct { temperature: f32 = 0, top_p: f32 = 1, top_k: usize = 0 };
pub const Candidate = struct { id: u32, weight: f64 };

pub fn validate(options: Options) !void {
    if (!std.math.isFinite(options.temperature) or options.temperature < 0 or options.temperature > 100 or
        !std.math.isFinite(options.top_p) or options.top_p <= 0 or options.top_p > 1)
        return error.InvalidSamplingParameters;
}

fn before(_: void, a: Candidate, b: Candidate) bool {
    return if (a.weight == b.weight) a.id < b.id else a.weight > b.weight;
}

pub fn pick(logits: []const f32, choices: []Candidate, options: Options, rng: std.Random) !u32 {
    var max: f32 = -std.math.inf(f32);
    var winner: u32 = 0;
    for (logits, 0..) |v, i| if (std.math.isFinite(v) and v > max) {
        max = v;
        winner = @intCast(i);
    };
    if (!std.math.isFinite(max)) return error.InvalidLogits;
    if (options.temperature == 0 or options.top_k == 1) return winner;
    for (choices, logits, 0..) |*choice, v, i| choice.* = .{
        .id = @intCast(i),
        .weight = if (std.math.isFinite(v)) @exp((@as(f64, v) - max) / options.temperature) else 0,
    };
    if (options.top_p < 1 or options.top_k != 0) std.mem.sort(Candidate, choices, {}, before);
    var kept = choices[0..if (options.top_k == 0) logits.len else @min(logits.len, options.top_k)];
    var mass: f64 = 0;
    for (kept) |c| mass += c.weight;
    if (options.top_p < 1) {
        const threshold = mass * options.top_p;
        mass = 0;
        for (kept, 1..) |c, n| {
            mass += c.weight;
            if (mass >= threshold) {
                kept = kept[0..n];
                break;
            }
        }
    }
    var mark = rng.float(f64) * mass;
    var last_positive = winner;
    for (kept) |c| if (c.weight > 0) {
        if (mark < c.weight) return c.id;
        mark -= c.weight;
        last_positive = c.id;
    };
    return last_positive;
}

test "top-k and nucleus sampling apply to the retained probability mass" {
    var rng = std.Random.DefaultPrng.init(42);
    var candidates: [5]Candidate = undefined;
    const logits: []const f32 = &.{ 0, 3, 5, 0, 5 };
    try std.testing.expectEqual(@as(u32, 2), try pick(logits, &candidates, .{}, rng.random()));
    for (0..100) |_| {
        const id = try pick(logits, &candidates, .{ .top_k = 2, .temperature = 1 }, rng.random());
        try std.testing.expect(id == 2 or id == 4);
        try std.testing.expectEqual(@as(u32, 2), try pick(logits, &candidates, .{ .top_k = 2, .temperature = 1, .top_p = 0.49 }, rng.random()));
    }
}
