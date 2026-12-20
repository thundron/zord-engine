//! Platform-neutral CLI/Metal shape contract for the Nano decoder.
const std = @import("std");

pub const max_prefill_chunk = 256;
pub const default_prefill_chunk = max_prefill_chunk;
pub const batch_width = 4;
pub const context_limit = 262144;

pub const VisionPrompt = struct {
    /// Per-token T/H/W coordinates computed from the expanded prompt.
    positions: []const [3]i64,
    /// Strictly increasing indices of image/video placeholders in the prompt.
    rows: []const usize,
    /// One FP32 decoder-width row per placeholder. Token IDs are unchanged
    /// for the HPLE lookup and history.
    features: []const f32,

    pub fn validate(self: VisionPrompt, count: usize, hidden: usize) !i32 {
        if (count > context_limit or self.positions.len != count or self.rows.len == 0 or self.rows.len > count or
            self.features.len != try std.math.mul(usize, self.rows.len, hidden)) return error.InvalidVisionPrompt;
        var last: usize = 0;
        for (self.rows, 0..) |row, i| {
            if (row >= count or (i != 0 and row <= last)) return error.InvalidVisionPrompt;
            last = row;
        }
        var max_position: i32 = 0;
        for (self.positions) |axes| for (axes) |p| {
            if (p < 0 or p >= context_limit) return error.InvalidVisionPosition;
            max_position = @max(max_position, @as(i32, @intCast(p)));
        };
        for (self.features) |value| if (!std.math.isFinite(value)) return error.InvalidVisionFeature;
        return max_position + 1 - @as(i32, @intCast(count));
    }
};
