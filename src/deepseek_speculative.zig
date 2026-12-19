//! Greedy DSpark verification bridge. A plan includes the pending target
//! anchor and proposed continuation; only target predictions authorize a
//! prefix. Committed target features never include rejected draft rows.
const std = @import("std");
const dspark = @import("deepseek_dspark.zig");
const spec = @import("speculative.zig");

pub const Plan = struct {
    resident: [spec.max_nodes]u32 = undefined,
    count: usize,
    anchor_position: usize,
    vocab: usize,
    eos: ?u32,

    /// `capacity` bounds both available target context and output budget,
    /// including the anchor. A missing proposer or terminal anchor produces
    /// an ordinary anchor-only target pass. A proposer cannot emit past EOS.
    pub fn fromWindow(window: *const dspark.Window, anchor_position: usize, anchor: u32, proposer: ?dspark.Proposer, vocab: usize, eos: ?u32, capacity: usize) !Plan {
        if (anchor >= vocab or (eos != null and eos.? >= vocab)) return error.TokenOutOfRange;
        if (capacity == 0) return error.EmptyDraftBudget;
        _ = try window.preAnchor(anchor_position);
        var self: Plan = .{ .count = 1, .anchor_position = anchor_position, .vocab = vocab, .eos = eos };
        self.resident[0] = anchor;
        if (eos != null and anchor == eos.?) return self;
        const limit = @min(capacity, self.resident.len);
        self.count += try dspark.draft(proposer, window, anchor_position, anchor, vocab, self.resident[1..limit]);
        if (eos) |end| if (std.mem.indexOfScalar(u32, self.tokens(), end)) |i| {
            self.count = i + 1;
        };
        return self;
    }

    pub fn tokens(self: *const Plan) []const u32 {
        return self.resident[0..self.count];
    }

    pub fn candidateTree(self: *const Plan) !spec.CandidateTree {
        return spec.CandidateTree.fromPaths(&.{self.tokens()});
    }

    /// `target_predictions[i]` is the target's next-token argmax *after*
    /// feeding tokens()[i] in order. The first target prediction which does
    /// not match a proposal becomes the pending token and does NOT yet have
    /// an evaluated row to commit. This also applies to the target bonus
    /// token when all draft rows match. `pending` is null only after a
    /// committed EOS.
    pub fn select(self: *const Plan, target_predictions: []const u32) !Selection {
        if (self.count == 0 or self.count > self.resident.len) return error.InvalidDSparkPlan;
        if (target_predictions.len != self.count) return error.PredictionCountMismatch;
        for (self.tokens()) |id| if (id >= self.vocab) return error.TokenOutOfRange;
        for (target_predictions) |id| if (id >= self.vocab) return error.TokenOutOfRange;
        var retained: usize = 1;
        while (true) : (retained += 1) {
            if (self.eos) |end| if (self.resident[retained - 1] == end) {
                return .{ .retained = retained, .pending = null };
            };
            const prediction = target_predictions[retained - 1];
            if (retained == self.count or self.resident[retained] != prediction)
                return .{ .retained = retained, .pending = prediction };
        }
    }

    /// Publish only the selected real-target feature prefix. Callers must
    /// coordinate the matching target KV/cache transaction separately; a
    /// verifier failure must call neither this function nor a cache commit.
    /// `block` must be the staged target forward for this exact plan.
    pub fn acceptFeatures(self: *const Plan, window: *dspark.Window, block: *const dspark.FeatureBlock, target_predictions: []const u32) !Selection {
        if (block.start != self.anchor_position or block.rows != self.count) return error.DSparkPositionMismatch;
        const selection = try self.select(target_predictions);
        try window.appendAccepted(block, selection.retained);
        return selection;
    }
};

pub const Selection = struct {
    /// Number of retained rows, including the anchor.
    retained: usize,
    pending: ?u32,

    pub fn acceptedDrafts(self: Selection) usize {
        return self.retained - 1;
    }
};

test "DSpark bridge keeps the exact authorized prefix and not the bonus token" {
    const t = std.testing;
    const taps: dspark.Taps = .{ .layer_ids = &.{0}, .layers = 1, .hidden = 1, .window_size = 3, .full_pre_anchor_window = true };
    var window = try dspark.Window.init(t.allocator, taps);
    defer window.deinit();
    const Model = struct {
        fn emit(_: *anyopaque, context: dspark.Context, anchor: u32, dest: []u32) !usize {
            try t.expectEqual(@as(usize, 0), context.anchor_position);
            try t.expectEqual(@as(u32, 1), anchor);
            const tokens = [_]u32{ 2, 3, 5, 6 };
            @memcpy(dest, tokens[0..dest.len]);
            return dest.len;
        }
    };
    const proposer: dspark.Proposer = .{ .ctx = &window, .block_size = 4, .propose = Model.emit };
    const plan = try Plan.fromWindow(&window, 0, 1, proposer, 7, 5, 8);
    try t.expectEqualSlices(u32, &.{ 1, 2, 3, 5 }, plan.tokens());
    try t.expectEqual(@as(usize, 4), (try plan.candidateTree()).count);
    try t.expectEqual(Selection{ .retained = 4, .pending = null }, try plan.select(&.{ 2, 3, 5, 6 }));
    try t.expectEqual(Selection{ .retained = 1, .pending = 0 }, try plan.select(&.{ 0, 3, 5, 6 }));
    var staged = try dspark.FeatureBlock.init(t.allocator, taps, 0, plan.count);
    defer staged.deinit();
    try t.expectError(error.IncompleteDSparkTaps, plan.acceptFeatures(&window, &staged, &.{ 2, 4, 5, 6 }));
    try t.expect(try staged.capture(0, &.{ 1, 1, 1, 1, 2, 2, 2, 2, 91, 91, 91, 91, 99, 99, 99, 99 }));
    try t.expectError(error.PredictionCountMismatch, plan.acceptFeatures(&window, &staged, &.{2}));
    try t.expectError(error.TokenOutOfRange, plan.acceptFeatures(&window, &staged, &.{ 2, 4, 5, 7 }));
    try t.expectEqual(@as(usize, 0), window.total);
    const verified = try plan.acceptFeatures(&window, &staged, &.{ 2, 4, 5, 6 });
    try t.expectEqual(Selection{ .retained = 2, .pending = 4 }, verified);
    try t.expectEqual(@as(usize, 1), verified.acceptedDrafts());
    try t.expectEqualSlices(f32, &.{ 1, 2 }, (try window.preAnchor(2)).features);
    try t.expectError(error.DSparkPositionMismatch, plan.acceptFeatures(&window, &staged, &.{ 2, 4, 5, 6 }));
    const target_only = try Plan.fromWindow(&window, 2, 4, null, 7, 5, 1);
    try t.expectEqualSlices(u32, &.{4}, target_only.tokens());
    try t.expectEqual(Selection{ .retained = 1, .pending = 5 }, try target_only.select(&.{5}));
    const terminal = try Plan.fromWindow(&window, 2, 5, proposer, 7, 5, 8);
    try t.expectEqualSlices(u32, &.{5}, terminal.tokens());
    try t.expectEqual(Selection{ .retained = 1, .pending = null }, try terminal.select(&.{0}));
}
