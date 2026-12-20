const std = @import("std");

pub const Options = struct {
    temperature: f32 = 0,
    top_p: f32 = 1,
    top_k: usize = 0,
    min_p: f32 = 0,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    repetition_penalty: f32 = 1,

    pub fn hasPenalties(o: Options) bool {
        return o.presence_penalty != 0 or o.frequency_penalty != 0 or o.repetition_penalty != 1;
    }

    pub fn gpuGreedy(o: Options) bool {
        return (o.temperature == 0 or o.top_k == 1) and !o.hasPenalties();
    }
};

pub const Overrides = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    frequency_penalty: ?f32 = null,
    repetition_penalty: ?f32 = null,

    pub fn resolve(overrides: Overrides, defaults: Options) Options {
        var result = defaults;
        inline for (@typeInfo(Overrides).@"struct".field_names) |key| {
            if (@field(overrides, key)) |value| @field(result, key) = value;
        }
        return result;
    }
};

pub const TokenCounts = std.AutoArrayHashMapUnmanaged(u32, u32);
pub const Candidate = struct { id: u32, weight: f64 };

pub const FloatRange = struct {
    min: f64,
    max: f64,
    exclusive_min: bool = false,

    pub fn contains(r: FloatRange, n: f64) bool {
        return n <= r.max and if (r.exclusive_min) n > r.min and @as(f32, @floatCast(n)) > r.min else n >= r.min;
    }
};

pub const float_ranges = .{
    .temperature = FloatRange{ .min = 0, .max = 100 },
    .top_p = FloatRange{ .min = 0, .max = 1, .exclusive_min = true },
    .min_p = FloatRange{ .min = 0, .max = 1 },
    .presence_penalty = FloatRange{ .min = -2, .max = 2 },
    .frequency_penalty = FloatRange{ .min = -2, .max = 2 },
    .repetition_penalty = FloatRange{ .min = 0, .max = 2, .exclusive_min = true },
};

pub fn validate(options: Options) !void {
    inline for (@typeInfo(@TypeOf(float_ranges)).@"struct".field_names) |key| {
        if (!@field(float_ranges, key).contains(@field(options, key))) return error.InvalidSamplingParameters;
    }
}

/// Reuse inference-owner scratch, without writing to shared backend logits.
pub const Work = struct {
    candidates: []Candidate,
    adjusted: []f32,

    pub fn pickAdjusted(w: Work, raw: []const f32, o: Options, rng: std.Random, counts: ?*const TokenCounts, mask: ?Mask) !u32 {
        const penalized = o.hasPenalties() and counts != null and counts.?.count() != 0;
        if (!penalized and mask == null) return pick(raw, w.candidates, o, rng);
        const k = @min(raw.len, o.top_k);
        if (mask == null and o.temperature != 0 and k > 1 and k <= small_k) {
            // Small-K can seed adjusted candidates directly, with no copy of
            // the GPU buffer. Other modes share the reusable logit scratch.
            const kept = heapTopK(raw, w.candidates[0..k], o, counts);
            return sampleHeap(kept, o, rng);
        }
        const logits = w.adjusted[0..raw.len];
        @memcpy(logits, raw);
        if (penalized) for (counts.?.keys(), counts.?.values()) |id, count| {
            if (count != 0 and std.math.isFinite(logits[id])) logits[id] = penalize(logits[id], count, o);
        };
        if (mask) |m| {
            logits[m.close_think] = -std.math.inf(f32);
            for (m.eos) |id| logits[id] = -std.math.inf(f32);
        }
        return pick(logits, w.candidates, o, rng);
    }
};

pub const Mask = struct { close_think: u32, eos: []const usize };

fn penalize(v: f32, count: u32, o: Options) f32 {
    const logit: f64 = v;
    const rep = if (v > 0) logit / o.repetition_penalty else logit * o.repetition_penalty;
    const adjusted = rep - o.presence_penalty - @as(f64, o.frequency_penalty) * @as(f64, @floatFromInt(count));
    return @floatCast(std.math.clamp(adjusted, -std.math.floatMax(f32), std.math.floatMax(f32)));
}

fn before(_: void, a: Candidate, b: Candidate) bool {
    return if (a.weight == b.weight) a.id < b.id else a.weight > b.weight;
}

const small_k = 64;

const TopHeap = struct {
    items: []Candidate,
    len: usize = 0,
    threshold: f32 = -std.math.inf(f32),

    inline fn accepts(h: TopHeap, v: f32, id: u32) bool {
        return v > h.threshold or (v == h.threshold and h.len == h.items.len and id < h.items[0].id);
    }

    // Call only after checking rank and finiteness. Root is the worst item.
    fn add(h: *TopHeap, item: Candidate) void {
        const heap = h.items;
        if (h.len == heap.len) {
            var parent: usize = 0;
            while (2 * parent + 1 < h.len) {
                var child = 2 * parent + 1;
                if (child + 1 < h.len and before({}, heap[child], heap[child + 1])) child += 1;
                if (!before({}, item, heap[child])) break;
                heap[parent] = heap[child];
                parent = child;
            }
            heap[parent] = item;
        } else {
            var child = h.len;
            while (child != 0) {
                const parent = (child - 1) / 2;
                if (!before({}, heap[parent], item)) break;
                heap[child] = heap[parent];
                child = parent;
            }
            heap[child] = item;
            h.len += 1;
        }
        if (h.len == heap.len) h.threshold = @floatCast(heap[0].weight);
    }

    fn scan(h: *TopHeap, logits: []const f32, base: usize, counts: ?*const TokenCounts) void {
        for (logits, base..) |v, i| {
            const id: u32 = @intCast(i);
            if (!h.accepts(v, id) or v >= std.math.inf(f32)) continue;
            // Generated tokens were already considered with adjusted scores.
            // Look up history only if the raw logit could enter the heap.
            if (counts) |seen| if ((seen.get(id) orelse 0) != 0) continue;
            h.add(.{ .id = id, .weight = v });
        }
    }
};

fn heapTopK(logits: []const f32, heap: []Candidate, options: Options, counts: ?*const TokenCounts) []Candidate {
    var h: TopHeap = .{ .items = heap };
    if (counts) |seen| for (seen.keys(), seen.values()) |id, count| {
        if (count == 0 or !std.math.isFinite(logits[id])) continue;
        const v = penalize(logits[id], count, options);
        if (h.accepts(v, id)) h.add(.{ .id = id, .weight = v });
    };
    // Reject whole SIMD blocks with no contender. A changing heap threshold
    // can only increase, so no rejected block needs to be revisited.
    const width = 16;
    const Vec = @Vector(width, f32);
    var i: usize = 0;
    while (i + width <= logits.len) : (i += width) {
        const block = logits[i..][0..width];
        const values: Vec = block.*;
        if (@reduce(.Or, values >= @as(Vec, @splat(h.threshold)))) h.scan(block, i, counts);
    }
    h.scan(logits[i..], i, counts);
    return heap[0..h.len];
}

fn rank(c: Candidate) u64 {
    const v: f32 = @floatCast(c.weight);
    const bits: u32 = if (v == 0) 0 else @bitCast(v);
    const ordered = if (bits >> 31 != 0) ~bits else bits ^ 0x80000000;
    return (@as(u64, ordered) << 32) | ~c.id;
}

// Large K: radix-select by (logit, inverse id). Only descend into the
// partition containing the boundary, with a fixed-width worst-case bound.
fn partitionTopK(candidates: []Candidate, k: usize) void {
    var window = candidates;
    var keep = k;
    var bit: u64 = 1 << 63;
    while (keep != 0 and keep < window.len) : (bit >>= 1) {
        var i: usize = 0;
        var end = window.len;
        while (i < end) {
            if (rank(window[i]) & bit != 0) {
                i += 1;
            } else {
                end -= 1;
                std.mem.swap(Candidate, &window[i], &window[end]);
            }
        }
        if (keep < i) {
            window = window[0..i];
        } else {
            window = window[i..];
            keep -= i;
        }
    }
}

fn collect(logits: []const f32, choices: []Candidate, cutoff: f64) []Candidate {
    var n: usize = 0;
    for (logits, 0..) |v, i| if (v >= cutoff and std.math.isFinite(v)) {
        choices[n] = .{ .id = @intCast(i), .weight = v };
        n += 1;
    };
    return choices[0..n];
}

pub fn pick(logits: []const f32, choices: []Candidate, options: Options, rng: std.Random) !u32 {
    const k = @min(logits.len, options.top_k);
    const greedy = options.temperature == 0 or k == 1;
    const bounded = !greedy and k != 0;
    if (bounded and k <= small_k) return sampleHeap(heapTopK(logits, choices[0..k], options, null), options, rng);
    var kept: []Candidate = &.{};
    if (bounded) {
        kept = collect(logits, choices, -std.math.inf(f64));
        if (k < kept.len) {
            partitionTopK(kept, k);
            kept = kept[0..k];
        }
    }
    var max: f64 = -std.math.inf(f64);
    var winner: u32 = 0;
    if (bounded) {
        for (kept) |c| if (c.weight > max or (c.weight == max and c.id < winner)) {
            max = c.weight;
            winner = c.id;
        };
    } else {
        for (logits, 0..) |v, i| if (v > max and v < std.math.inf(f32)) {
            max = v;
            winner = @intCast(i);
        };
    }
    if (max == -std.math.inf(f64)) return error.InvalidLogits;
    if (greedy) return winner;

    const temp: f64 = options.temperature;
    const min_cutoff = minCutoff(max, options);
    if (!bounded) {
        // Drop the negligible tail before populating/sorting candidate scratch.
        const cutoff = if (options.top_p < 1 or options.min_p > 0) @max(min_cutoff, max - 24 * temp) else min_cutoff;
        kept = collect(logits, choices, cutoff);
    } else kept = retainAbove(kept, min_cutoff);
    if (options.top_p < 1) std.mem.sort(Candidate, kept, {}, before);
    return draw(kept, winner, max, options, rng);
}

fn minCutoff(max: f64, options: Options) f64 {
    return if (options.min_p > 0) max + @as(f64, options.temperature) * @log(@as(f64, options.min_p)) else -std.math.inf(f64);
}

fn retainAbove(kept: []Candidate, cutoff: f64) []Candidate {
    var n: usize = 0;
    for (kept) |c| if (c.weight >= cutoff) {
        kept[n] = c;
        n += 1;
    };
    return kept[0..n];
}

fn sampleHeap(kept: []Candidate, options: Options, rng: std.Random) !u32 {
    if (kept.len == 0) return error.InvalidLogits;
    std.mem.sort(Candidate, kept, {}, before);
    const first = kept[0];
    const eligible = if (options.min_p > 0) retainAbove(kept, minCutoff(first.weight, options)) else kept;
    return draw(eligible, first.id, first.weight, options, rng);
}

fn draw(candidates: []Candidate, winner: u32, max: f64, options: Options, rng: std.Random) u32 {
    var kept = candidates;
    var mass: f64 = 0;
    for (kept) |*c| {
        c.weight = @exp((c.weight - max) / options.temperature);
        mass += c.weight;
    }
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

test "top-k, min-p and nucleus sampling apply to the retained probability mass" {
    const t = std.testing;
    var rng = std.Random.DefaultPrng.init(42);
    var candidates: [5]Candidate = undefined;
    const logits: []const f32 = &.{ 0, 3, 5, 0, 5 };
    try t.expectEqual(@as(u32, 2), try pick(logits, &candidates, .{}, rng.random()));
    for (0..100) |_| {
        for ([_]Options{ .{ .top_k = 2, .temperature = 1 }, .{ .min_p = 0.2, .temperature = 1 } }) |opts| {
            const id = try pick(logits, &candidates, opts, rng.random());
            try t.expect(id == 2 or id == 4);
        }
        try t.expectEqual(@as(u32, 2), try pick(logits, &candidates, .{ .top_k = 2, .temperature = 1, .top_p = 0.49 }, rng.random()));
    }
    // min-p removes logit 3 before top-p computes its probability mass.
    for (0..100) |_| try t.expectEqual(2, try pick(logits, &candidates, .{ .top_k = 3, .temperature = 1, .min_p = 0.2, .top_p = 0.49 }, rng.random()));
}

test "penalties apply to sparse generated counts before greedy or sampled selection" {
    const t = std.testing;
    const opts: Options = .{ .presence_penalty = 0.5, .frequency_penalty = 0.25, .repetition_penalty = 2 };
    try t.expectEqual(1, penalize(4, 2, opts));
    try t.expectEqual(-9, penalize(-4, 2, opts));
    try t.expectEqual(-1, penalize(0, 2, opts));
    try t.expectEqual(1.5, penalize(0, 4, .{ .presence_penalty = -0.5, .frequency_penalty = -0.25 }));
    var counts: TokenCounts = .empty;
    defer counts.deinit(t.allocator);
    try counts.put(t.allocator, 0, 2);
    try counts.put(t.allocator, 3, 1);
    const raw = [_]f32{ 4, 2, 1.5, -std.math.inf(f32) };
    var logits: [4]f32 = undefined;
    var choices: [4]Candidate = undefined;
    const work: Work = .{ .adjusted = &logits, .candidates = &choices };
    var rng = std.Random.DefaultPrng.init(42);
    try t.expect(!opts.gpuGreedy());
    try t.expectEqual(1, try work.pickAdjusted(&raw, opts, rng.random(), &counts, null));
    try t.expectEqualSlices(f32, &.{ 1, 2, 1.5, -std.math.inf(f32) }, &logits);
    try t.expectEqual(2, try work.pickAdjusted(&raw, opts, rng.random(), &counts, .{ .close_think = 1, .eos = &.{} }));
    try t.expectEqual(0, try pick(&raw, &.{}, .{}, rng.random()));
    var sampled = opts;
    sampled.temperature = 1;
    sampled.top_k = 2;
    sampled.min_p = 0.9;
    try t.expectEqual(1, try work.pickAdjusted(&raw, sampled, rng.random(), &counts, null));
}

test "sparse small-k matches adjusted scratch without reading penalized raw logits into the heap" {
    const t = std.testing;
    var counts: TokenCounts = .empty;
    defer counts.deinit(t.allocator);
    // Deliberately put the higher ID first to exercise ties during the raw scan.
    try counts.put(t.allocator, 17, 1);
    try counts.put(t.allocator, 7, 2);
    try counts.put(t.allocator, 23, 4);
    var raw: [65]f32 = @splat(-100);
    raw[3] = 5;
    raw[5] = 5;
    raw[7] = 5;
    raw[17] = 6;
    raw[23] = 0.5;
    raw[64] = -std.math.inf(f32);
    var choices: [2]Candidate = undefined;
    var adjusted: [raw.len]f32 = undefined;
    const sparse: Work = .{ .candidates = &choices, .adjusted = &.{} };
    const scratch: Work = .{ .candidates = &choices, .adjusted = &adjusted };
    for ([_]Options{
        .{ .temperature = 1, .top_k = 2, .presence_penalty = 2, .repetition_penalty = 2 },
        .{ .temperature = 3, .top_k = 2, .presence_penalty = -2, .frequency_penalty = -1, .repetition_penalty = 0.5 },
    }) |opts| {
        var a = std.Random.DefaultPrng.init(42);
        var b = a;
        for (0..100) |_| {
            const reference = try scratch.pickAdjusted(&raw, opts, a.random(), &counts, .{ .close_think = 64, .eos = &.{} });
            try t.expectEqual(reference, try sparse.pickAdjusted(&raw, opts, b.random(), &counts, null));
        }
    }
}

test "large top-k rank selection matches a full sort across ties, zeros and negative logits" {
    const t = std.testing;
    var logits: [513]f32 = undefined;
    for (&logits, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i * 83 % 31)) - 16;
    logits[8] = -0.0;
    logits[32] = std.math.inf(f32);
    logits[33] = std.math.nan(f32);
    var actual: [logits.len]Candidate = undefined;
    var expected: [logits.len]Candidate = undefined;
    const all = collect(&logits, &expected, -std.math.inf(f64));
    std.mem.sort(Candidate, all, {}, before);
    for ([_]usize{ 65, 256, 340, 504 }) |k| {
        const got = collect(&logits, &actual, -std.math.inf(f64));
        partitionTopK(got, k);
        std.mem.sort(Candidate, got[0..k], {}, before);
        try t.expectEqualSlices(Candidate, all[0..k], got[0..k]);
    }
    var small: [small_k]Candidate = undefined;
    const kept = heapTopK(&logits, &small, .{}, null);
    std.mem.sort(Candidate, kept, {}, before);
    try t.expectEqualSlices(Candidate, all[0..small_k], kept);
}

test "248K vocabulary top-20 and nucleus tail only touch retained candidate scratch" {
    const t = std.testing;
    const logits = try t.allocator.alloc(f32, 248_320);
    defer t.allocator.free(logits);
    @memset(logits, -100);
    for (0..20) |i| logits[i * 1003] = 4;
    var work: [20]Candidate = undefined; // A full-vocab write would fail this test.
    var rng = std.Random.DefaultPrng.init(42);
    for (0..16) |_| {
        const top_k = try pick(logits, &work, .{ .temperature = 1, .top_k = 20, .top_p = 0.95 }, rng.random());
        const tail = try pick(logits, &work, .{ .temperature = 1, .top_p = 0.95 }, rng.random());
        try t.expect(top_k % 1003 == 0 and top_k < 19 * 1003);
        try t.expect(tail % 1003 == 0 and tail < 19 * 1003);
    }
}
