//! Qwen4 text-side positional numerics, not language-decoder integration.
//! Positions are relative to the beginning of a prompt; callers own offsets,
//! cache bookkeeping, visual placeholder expansion and embedding replacement.
const std = @import("std");
const common = @import("vision_common.zig");
const Allocator = common.Allocator;
const Grid = common.Grid;

pub const Position = [3]i64; // temporal, height, width
pub const TokenIds = struct {
    start: u32 = 248053,
    image: u32 = 248056,
    video: u32 = 248057,
};

pub const Positions = struct {
    values: []Position,
    /// `logical_next - physical_length`. The next generated token's position
    /// is its physical position plus this delta (all three axes identical).
    delta: i64,

    pub fn deinit(self: *Positions, a: Allocator) void {
        a.free(self.values);
        self.* = undefined;
    }
};

/// The supplied grids are *pre-merge* and consumed in placeholder order, one
/// independent queue each for images and video. Each visual run must follow a
/// start marker. Video accepts whole runs or one run per temporal patch, with
/// fresh text offsets for each timestamp-delimited run.
pub fn positionIds(a: Allocator, tokens: []const u32, image_grids: []const Grid, video_grids: []const Grid, merge: usize, ids: TokenIds) !Positions {
    if (merge == 0) return error.InvalidVisionGrid;
    if (ids.start == ids.image or ids.start == ids.video or ids.image == ids.video) return error.InvalidVisionTokenIds;
    for (image_grids) |g| _ = try g.merged(merge);
    for (video_grids) |g| _ = try g.merged(merge);
    const physical = std.math.cast(i64, tokens.len) orelse return error.VisionSizeOverflow;
    const out = try a.alloc(Position, tokens.len);
    errdefer a.free(out);
    var image: usize = 0;
    var video: usize = 0;
    var pending_video: usize = 0;
    var pos: i64 = 0;
    var i: usize = 0;
    while (i < tokens.len) {
        const token = tokens[i];
        if (token != ids.image and token != ids.video) {
            out[i] = @splat(pos);
            pos = try std.math.add(i64, pos, 1);
            i += 1;
            continue;
        }
        if (i == 0 or tokens[i - 1] != ids.start) return error.MissingVisionStart;
        var end = i + 1;
        while (end < tokens.len and tokens[end] == token) : (end += 1) {}
        const n = end - i;
        var g: Grid = undefined;
        if (token == ids.image) {
            if (pending_video != 0) return error.InterruptedVisionVideo;
            if (image >= image_grids.len) return error.MissingVisionGrid;
            g = try image_grids[image].merged(merge);
            image += 1;
        } else {
            if (video >= video_grids.len) return error.MissingVisionGrid;
            g = try video_grids[video].merged(merge);
            if (pending_video != 0 or n == g.h * g.w) {
                pending_video = (if (pending_video == 0) g.t else pending_video) - 1;
                g.t = 1;
            }
            if (pending_video == 0) video += 1;
        }
        if (n != try g.count()) return error.VisionPlaceholderCountMismatch;
        // Each coordinate is strictly below this checked next offset.
        const bump: i64 = @intCast(@max(g.t, g.h, g.w));
        const next_pos = try std.math.add(i64, pos, bump);
        for (out[i..end], 0..) |*dst, j| {
            dst.* = .{ pos + @as(i64, @intCast(j / (g.h * g.w))), pos + @as(i64, @intCast(j / g.w % g.h)), pos + @as(i64, @intCast(j % g.w)) };
        }
        pos = next_pos;
        i = end;
    }
    if (image != image_grids.len or video != video_grids.len) return error.UnusedVisionGrid;
    return .{ .values = out, .delta = pos - physical };
}

pub const section = [3]usize{ 11, 11, 10 };
pub const rotary_dim = 64;
pub const theta: f64 = 10_000_000;
pub const Axis = enum(u2) { t, h, w };
pub const axes: [rotary_dim / 2]Axis = blk: {
    var result: [rotary_dim / 2]Axis = @splat(.t);
    for (0..section[1]) |i| result[3 * i + 1] = .h;
    for (0..section[2]) |i| result[3 * i + 2] = .w;
    break :blk result;
};

pub fn phase(position: Position) ![rotary_dim / 2]common.AxialPhase {
    for (position) |p| if (p < 0) return error.InvalidVisionPosition;
    var out: [rotary_dim / 2]common.AxialPhase = undefined;
    for (axes, &out, 0..) |axis, *p, i| {
        const f = @as(f64, @floatFromInt(position[@backingInt(axis)])) / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / rotary_dim);
        p.* = .{ .cos = @floatCast(@cos(f)), .sin = @floatCast(@sin(f)) };
    }
    return out;
}

/// Rotate the first 64 entries of one Q or K head, leaving the suffix untouched.
pub fn rotateHead(head: []f32, position: Position) !void {
    if (head.len < rotary_dim) return error.InvalidVisionRotaryShape;
    const p = try phase(position);
    common.rotate(head[0..rotary_dim], &p);
}

test "Qwen4 mRoPE text, width-fast image, and whole video" {
    const a = std.testing.allocator;
    const ids: TokenIds = .{ .start = 1, .image = 2, .video = 3 };
    const tokens = [_]u32{ 9, 1, 2, 2, 2, 2, 8, 1, 3, 3, 3, 3, 7 };
    var result = try positionIds(a, &tokens, &.{.{ .t = 1, .h = 4, .w = 4 }}, &.{.{ .t = 2, .h = 2, .w = 4 }}, 2, ids);
    defer result.deinit(a);
    try std.testing.expectEqualSlices(Position, &.{
        .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 }, .{ 2, 2, 3 }, .{ 2, 3, 2 }, .{ 2, 3, 3 }, .{ 4, 4, 4 },
        .{ 5, 5, 5 }, .{ 6, 6, 6 }, .{ 6, 6, 7 }, .{ 7, 6, 6 }, .{ 7, 6, 7 }, .{ 8, 8, 8 },
    }, result.values);
    try std.testing.expectEqual(-4, result.delta);
}

test "mRoPE timestamp-delimited video and invalid placeholders" {
    const a = std.testing.allocator;
    const ids: TokenIds = .{ .start = 1, .image = 2, .video = 3 };
    const grid: Grid = .{ .t = 2, .h = 2, .w = 4 };
    var result = try positionIds(a, &.{ 1, 3, 3, 42, 1, 3, 3 }, &.{}, &.{grid}, 2, ids);
    defer result.deinit(a);
    try std.testing.expectEqualSlices(Position, &.{ .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 1, 1, 2 }, .{ 3, 3, 3 }, .{ 4, 4, 4 }, .{ 5, 5, 5 }, .{ 5, 5, 6 } }, result.values);
    try std.testing.expectEqual(0, result.delta);
    try std.testing.expectError(error.UnusedVisionGrid, positionIds(a, &.{ 1, 3, 3 }, &.{}, &.{grid}, 2, ids));
    try std.testing.expectError(error.MissingVisionStart, positionIds(a, &.{3}, &.{}, &.{grid}, 2, ids));
    try std.testing.expectError(error.VisionPlaceholderCountMismatch, positionIds(a, &.{ 1, 3 }, &.{}, &.{grid}, 2, ids));
    try std.testing.expectError(error.MissingVisionGrid, positionIds(a, &.{ 1, 2 }, &.{}, &.{grid}, 2, ids));
    try std.testing.expectError(error.InterruptedVisionVideo, positionIds(a, &.{ 1, 3, 3, 1, 2, 2, 2, 2 }, &.{.{ .t = 1, .h = 4, .w = 4 }}, &.{grid}, 2, ids));
}

test "head rotation selects interleaved axes and leaves unrotated suffix" {
    try std.testing.expectEqual(Axis.t, axes[30]);
    try std.testing.expectEqual(Axis.h, axes[31]);
    var head: [80]f32 = @splat(1);
    try rotateHead(&head, .{ 0, 2, 3 });
    try std.testing.expectEqual(@as(f32, 1), head[0]);
    const h1 = 2 / std.math.pow(f64, theta, 2.0 / @as(f64, rotary_dim));
    const w2 = 3 / std.math.pow(f64, theta, 4.0 / @as(f64, rotary_dim));
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(h1) - @sin(h1))), head[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(w2) + @cos(w2))), head[34], 1e-6);
    try std.testing.expectEqual(@as(f32, 1), head[64]);
}
