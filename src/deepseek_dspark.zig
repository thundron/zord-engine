//! Target-side DSpark hook for the Zord export. The neural draft graph and
//! upstream `mtp.*` checkpoint are not loaded here. A compatible externally
//! supplied proposer consumes committed, pre-anchor features; no proposer
//! means ordinary target decoding, not a purported neural draft.
const std = @import("std");
const config = @import("deepseek_config.zig");
const math = @import("deepseek_math.zig");
const Allocator = std.mem.Allocator;

pub const Taps = struct {
    /// Checkpoint projection order, not ascending target layer order.
    layer_ids: []const usize,
    layers: usize,
    hidden: usize,
    window_size: usize,

    pub fn fromConfig(cfg: *const config.ExportConfig) Taps {
        return .{ .layer_ids = cfg.dspark_target_layer_ids, .layers = cfg.num_hidden_layers, .hidden = cfg.hidden_size, .window_size = cfg.dspark_window_size };
    }

    fn width(taps: Taps) !usize {
        if (taps.layer_ids.len == 0 or taps.window_size == 0) return error.DSparkDisabled;
        for (taps.layer_ids, 0..) |id, i| {
            if (id >= taps.layers or std.mem.indexOfScalar(usize, taps.layer_ids[0..i], id) != null)
                return error.InvalidDSparkTaps;
        }
        return math.count(taps.layer_ids.len, taps.hidden);
    }
};

/// One separately staged target forward. Capture the layer input *after*
/// Engram and before MLA. Capture order is irrelevant; assembly uses the
/// configured tap order. Taps are borrowed for the lifetime of the block.
pub const FeatureBlock = struct {
    allocator: Allocator,
    taps: Taps,
    start: usize,
    rows: usize,
    features: []f32,
    seen: []bool,

    pub fn init(a: Allocator, taps: Taps, start: usize, rows: usize) !FeatureBlock {
        const width = try taps.width();
        _ = try std.math.add(usize, start, rows);
        const features = try a.alloc(f32, try math.count(rows, width));
        errdefer a.free(features);
        const seen = try a.alloc(bool, taps.layer_ids.len);
        @memset(seen, false);
        return .{ .allocator = a, .taps = taps, .start = start, .rows = rows, .features = features, .seen = seen };
    }

    pub fn deinit(self: *FeatureBlock) void {
        self.allocator.free(self.features);
        self.allocator.free(self.seen);
        self.* = undefined;
    }

    /// Returns false for a layer not requested by the draft head. For a tap,
    /// `layer_input` has shape [rows, 4, hidden]; input must not alias block.
    pub fn capture(self: *FeatureBlock, layer: usize, layer_input: []const f32) !bool {
        if (layer >= self.taps.layers) return error.InvalidDSparkTaps;
        const slot = std.mem.indexOfScalar(usize, self.taps.layer_ids, layer) orelse return false;
        if (self.seen[slot]) return error.DuplicateDSparkTap;
        const hidden = self.taps.hidden;
        const row_size = try math.count(config.streams, hidden);
        if (layer_input.len != try math.count(self.rows, row_size)) return error.InvalidShape;
        const width = self.features.len / self.rows;
        for (0..self.rows) |r| {
            const residual = layer_input[r * row_size ..][0..row_size];
            const dest = self.features[r * width + slot * hidden ..][0..hidden];
            for (dest, 0..) |*x, c| {
                var sum: f32 = 0;
                for (0..config.streams) |s| sum += residual[s * hidden + c];
                x.* = sum * 0.25;
            }
        }
        self.seen[slot] = true;
        return true;
    }
};

pub const Context = struct {
    /// Chronological suffix with shape [rows, feature_width]. No anchor row.
    features: []const f32,
    feature_width: usize,
    feature_start_position: usize,
    anchor_position: usize,
};

/// Mutable committed feature suffix for one request. Taps are borrowed for the
/// lifetime of the window. Until the target verifier succeeds, draft rows
/// live only in its FeatureBlock; accepting zero rows needs no rollback.
pub const Window = struct {
    allocator: Allocator,
    taps: Taps,
    storage: []f32,
    width: usize,
    total: usize = 0,
    len: usize = 0,

    pub fn init(a: Allocator, taps: Taps) !Window {
        const width = try taps.width();
        return .{ .allocator = a, .taps = taps, .storage = try a.alloc(f32, try math.count(taps.window_size, width)), .width = width };
    }

    pub fn deinit(self: *Window) void {
        self.allocator.free(self.storage);
        self.* = undefined;
    }

    pub fn reset(self: *Window) void {
        self.total = 0;
        self.len = 0;
    }

    /// `accepted` counts *all* verified rows to retain, including an anchor
    /// if that row was forwarded. Retain the newest suffix of this exact
    /// prefix, even when the rejected tail is larger than the window.
    pub fn appendAccepted(self: *Window, block: *const FeatureBlock, accepted: usize) !void {
        if (block.start != self.total) return error.DSparkPositionMismatch;
        if (accepted > block.rows) return error.InvalidDSparkAcceptance;
        if (self.taps.hidden != block.taps.hidden or self.taps.layers != block.taps.layers or
            self.taps.window_size != block.taps.window_size or
            !std.mem.eql(usize, self.taps.layer_ids, block.taps.layer_ids)) return error.InvalidDSparkTaps;
        if (accepted == 0) return;
        if (std.mem.indexOfScalar(bool, block.seen, false) != null) return error.IncompleteDSparkTaps;
        const cap = self.taps.window_size;
        const fresh = @min(accepted, cap);
        const previous = @min(self.len, cap - fresh);
        const keep = self.storage[(self.len - previous) * self.width ..][0 .. previous * self.width];
        std.mem.copyForwards(f32, self.storage[0..keep.len], keep);
        @memcpy(self.storage[keep.len..][0 .. fresh * self.width], block.features[(accepted - fresh) * self.width ..][0 .. fresh * self.width]);
        self.total += accepted; // Checked at FeatureBlock.init, and start == total.
        self.len = previous + fresh;
    }

    /// A valid target window must already be positioned immediately before
    /// this anchor. Clamping a stale or post-anchor state is unsound.
    pub fn preAnchor(self: *const Window, anchor_position: usize) !Context {
        if (anchor_position != self.total) return error.DSparkPositionMismatch;
        const rows = @min(self.len, self.taps.window_size - 1);
        return .{
            .features = self.storage[(self.len - rows) * self.width ..][0 .. rows * self.width],
            .feature_width = self.width,
            .feature_start_position = self.total - rows,
            .anchor_position = anchor_position,
        };
    }
};

pub const Proposer = struct {
    ctx: *anyopaque,
    block_size: usize,
    propose: *const fn (*anyopaque, Context, anchor_token: u32, dest: []u32) anyerror!usize,
};

/// Invoke a proposer without advancing target features. Returned IDs are
/// speculative candidates only; the target verifier must authorize commits.
/// No registered proposer is an explicit zero-draft fallback.
pub fn draft(proposer: ?Proposer, window: *const Window, anchor_position: usize, anchor_token: u32, vocab_size: usize, dest: []u32) !usize {
    const p = proposer orelse return 0;
    if (p.block_size == 0) return error.InvalidDSparkBlockSize;
    if (anchor_token >= vocab_size) return error.TokenOutOfRange;
    const context = try window.preAnchor(anchor_position);
    const target = dest[0..@min(dest.len, p.block_size)];
    if (target.len == 0) return 0;
    const n = try p.propose(p.ctx, context, anchor_token, target);
    if (n > target.len) return error.InvalidDSparkDraftLength;
    for (target[0..n]) |id| if (id >= vocab_size) return error.TokenOutOfRange;
    return n;
}

const t = std.testing;
test "DSpark ordered layer means, bounded pre-anchor tail and partial verification" {
    const taps: Taps = .{ .layer_ids = &.{ 3, 0 }, .layers = 4, .hidden = 1, .window_size = 3 };
    var w = try Window.init(t.allocator, taps);
    defer w.deinit();
    var initial = try FeatureBlock.init(t.allocator, taps, 0, 2);
    defer initial.deinit();
    try t.expect(!try initial.capture(2, &.{}));
    try t.expect(try initial.capture(0, &.{ 1, 3, 5, 7, 2, 4, 6, 8 }));
    try t.expectError(error.IncompleteDSparkTaps, w.appendAccepted(&initial, 2));
    try t.expect(try initial.capture(3, &.{ 10, 30, 50, 70, 20, 40, 60, 80 }));
    try t.expectError(error.DuplicateDSparkTap, initial.capture(3, &.{}));
    try w.appendAccepted(&initial, 2);
    try t.expectEqualSlices(f32, &.{ 40, 4, 50, 5 }, (try w.preAnchor(2)).features);
    try t.expectError(error.DSparkPositionMismatch, w.appendAccepted(&initial, 1));

    var proposed = try FeatureBlock.init(t.allocator, taps, 2, 4);
    defer proposed.deinit();
    try t.expect(try proposed.capture(0, &.{ 4, 6, 8, 10, 8, 8, 8, 8, 90, 90, 90, 90, 100, 100, 100, 100 }));
    try t.expect(try proposed.capture(3, &.{ 80, 60, 40, 20, 70, 70, 70, 70, 87, 87, 87, 87, 105, 105, 105, 105 }));
    try w.appendAccepted(&proposed, 0);
    try t.expectEqualSlices(f32, &.{ 40, 4, 50, 5 }, (try w.preAnchor(2)).features);
    try w.appendAccepted(&proposed, 1);
    try t.expectError(error.DSparkPositionMismatch, w.preAnchor(2));
    const c = try w.preAnchor(3);
    try t.expectEqual(@as(usize, 1), c.feature_start_position);
    try t.expectEqualSlices(f32, &.{ 50, 5, 50, 7 }, c.features);

    const Fake = struct {
        fn propose(ctx: *anyopaque, context: Context, token: u32, dest: []u32) !usize {
            const calls: *usize = @ptrCast(@alignCast(ctx));
            calls.* += 1;
            try t.expectEqual(@as(usize, 3), context.anchor_position);
            try t.expectEqualSlices(f32, &.{ 50, 5, 50, 7 }, context.features);
            try t.expectEqual(@as(usize, 1), dest.len);
            dest[0] = token + 1;
            return 1;
        }
    };
    var calls: usize = 0;
    var result: [4]u32 = undefined;
    try t.expectEqual(@as(usize, 0), try draft(null, &w, 3, 9, 10, &result));
    const p: Proposer = .{ .ctx = &calls, .block_size = 1, .propose = Fake.propose };
    try t.expectError(error.TokenOutOfRange, draft(p, &w, 3, 9, 10, &result));
    try t.expectEqual(@as(usize, 1), try draft(p, &w, 3, 8, 10, &result));
    try t.expectEqual(@as(u32, 9), result[0]);
    try t.expectEqual(@as(usize, 2), calls);
    try t.expectEqual(@as(usize, 3), w.total);
    w.reset();
    try t.expectEqual(@as(usize, 0), (try w.preAnchor(0)).features.len);
}
