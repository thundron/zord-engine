const std = @import("std");
const speculative = @import("speculative.zig");
const Hple = @import("hple.zig").Hple;

pub const DraftMode = speculative.DraftMode;
pub const Drafter = speculative.Drafter;
pub const max_draft = speculative.max_nodes - 1;
pub const default_k = 4;
pub const min_match = 2;

pub const Decoded = struct {
    count: usize = 0,
    gpu: f64 = 0,
    stats: speculative.Metrics = .{},
};

/// The target begins with a completed greedy prefill, and the drafter
/// begins with the same prompt. `result` counts real outputs, not padding.
pub fn decode(drafter: *Drafter, engine: anytype, hple: *Hple, result: []u32, eos: []const usize, mode: DraftMode, k: usize) !Decoded {
    std.debug.assert(k >= 1 and k <= max_draft);
    var decoded: Decoded = .{};
    while (decoded.count < result.len) {
        const anchor = engine.winner();
        if (speculative.isEos(eos, anchor)) {
            result[decoded.count] = anchor;
            decoded.count += 1;
            break;
        }
        const budget = @min(k + 1, result.len - decoded.count);
        const tree = try drafter.propose(anchor, budget, eos, mode);
        if (tree.count > 1) {
            const step = try engine.verifyTree(hple, &tree, budget, eos);
            const retained = step.committed();
            @memcpy(result[decoded.count..][0..retained.len], retained);
            decoded.count += retained.len;
            try drafter.commit(retained);
            step.record(&decoded.stats);
            decoded.gpu += step.gpu;
            if (speculative.isEos(eos, retained[retained.len - 1])) break;
        } else {
            result[decoded.count] = anchor;
            decoded.count += 1;
            const duration = try engine.step(hple, anchor, .greedy);
            if (@TypeOf(duration) != void) decoded.gpu += duration;
            decoded.stats.recordSingle();
            try drafter.commit(&.{anchor});
        }
    }
    return decoded;
}

pub fn addMetrics(sum: *speculative.Metrics, part: speculative.Metrics) void {
    inline for (@typeInfo(speculative.Metrics).@"struct".field_names) |name| @field(sum, name) += @field(part, name);
}

pub fn report(out: *std.Io.Writer, mode: DraftMode, k: usize, stats: speculative.Metrics) !void {
    const accepted: f64 = @floatFromInt(stats.accepted);
    const drafted: f64 = @floatFromInt(stats.drafted);
    const submissions: f64 = @floatFromInt(stats.target_forward_calls);
    const verification: f64 = @floatFromInt(stats.verification_calls);
    const acceptance = if (drafted > 0) 100 * accepted / drafted else 0;
    try out.print("speculative {s} K={d}: {d}/{d} accepted drafts ({d:.2}%); {d:.3} accepted/target step, {d:.3} accepted/verification; {d} verification + {d} single submissions; {d} rows verified/advanced, {d} committed\n", .{
        @tagName(mode),                                     k,                                                    stats.accepted,           stats.drafted,                                         acceptance,
        if (submissions > 0) accepted / submissions else 0, if (verification > 0) accepted / verification else 0, stats.verification_calls, stats.target_forward_calls - stats.verification_calls, stats.target_tokens_processed,
        stats.target_tokens_committed,
    });
}
