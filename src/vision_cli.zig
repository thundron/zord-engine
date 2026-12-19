const std = @import("std");
const config = @import("qwen4_config.zig");
const shape = @import("qwen4_native.zig");
const family = @import("model_family.zig");
const vision = @import("vision.zig");
const Allocator = std.mem.Allocator;

pub const Attachment = union(enum) { image: []const u8, video: []const u8 };

pub const Prepared = struct {
    tokens: []u32,
    rows: []usize,
    features: vision.Features,
    positions: vision.mrope.Positions,

    pub fn deinit(self: *Prepared, a: Allocator) void {
        a.free(self.tokens);
        a.free(self.rows);
        self.features.deinit(a);
        self.positions.deinit(a);
        self.* = undefined;
    }

    pub fn prompt(self: Prepared) shape.VisionPrompt {
        return .{ .positions = self.positions.values, .rows = self.rows, .features = self.features.values };
    }
};

pub fn prepare(a: Allocator, directory: []const u8, cfg: *const config.Config, attachment: Attachment, text_ids: []const u32, limit: usize) !Prepared {
    if (!cfg.mrope_interleaved or !std.mem.eql(usize, &cfg.mrope_section, &vision.mrope.section) or cfg.rotaryDim() != vision.mrope.rotary_dim)
        return error.UnsupportedVisionRotaryLayout;
    const tokens: vision.mrope.TokenIds = .{
        .start = @intCast(cfg.vision_start_token_id orelse return error.MissingVisionTokenizerConfig),
        .image = @intCast(cfg.image_token_id orelse return error.MissingVisionTokenizerConfig),
        .video = @intCast(cfg.video_token_id orelse return error.MissingVisionTokenizerConfig),
    };
    const stop: u32 = @intCast(cfg.vision_end_token_id orelse return error.MissingVisionTokenizerConfig);
    if (stop == tokens.start or stop == tokens.image or stop == tokens.video) return error.InvalidVisionTokenIds;
    for (text_ids) |id| if (id == tokens.start or id == tokens.image or id == tokens.video or id == stop) return error.ExplicitVisionTokensNotSupported;

    var encoder = try vision.Qwen4Encoder.load(a, directory);
    defer encoder.deinit();
    var patches = try preprocess(a, encoder.config, attachment);
    defer patches.deinit(a);
    const merge = encoder.config.spatial_merge_size;
    const rows = try (try patches.grid.merged(merge)).count();
    const expanded = try expand(a, text_ids, rows, tokens.start, if (attachment == .image) tokens.image else tokens.video, stop, limit);
    errdefer a.free(expanded);
    const indices = try a.alloc(usize, rows);
    errdefer a.free(indices);
    for (indices, 1..) |*idx, i| idx.* = i;
    const grid = [_]vision.Grid{patches.grid};
    var positions = try vision.mrope.positionIds(a, expanded, if (attachment == .image) &grid else &.{}, if (attachment == .video) &grid else &.{}, merge, tokens);
    errdefer positions.deinit(a);
    var features = try encoder.encode(a, patches.values, &grid);
    errdefer features.deinit(a);
    if (features.rows != rows or features.width != cfg.hidden_size) return error.InvalidVisionFeatureShape;
    return .{ .tokens = expanded, .rows = indices, .features = features, .positions = positions };
}

/// Standalone CPU encoder. Its output is a `features` F32 safetensors
/// matrix, including DeepSeek's learned image boundary rows when applicable.
pub fn extract(a: Allocator, io: std.Io, out: *std.Io.Writer, directory: []const u8, model: family.Family, attachment: Attachment, output: []const u8) !void {
    var result: vision.Features = undefined;
    var grid: vision.Grid = undefined;
    switch (model) {
        .qwen4_moe => {
            var encoder = try vision.Qwen4Encoder.load(a, directory);
            defer encoder.deinit();
            var patches = try preprocess(a, encoder.config, attachment);
            defer patches.deinit(a);
            grid = patches.grid;
            result = try encoder.encode(a, patches.values, &.{grid});
        },
        .deepseek_v4 => {
            const path = switch (attachment) {
                .image => |source| source,
                .video => return error.DeepSeekVideoUnsupported,
            };
            var encoder = try vision.DeepSeekEncoder.load(a, directory);
            defer encoder.deinit();
            var image = try vision.image.load(a, path, .{});
            defer image.deinit(a);
            var patches = try vision.deepseek.preprocessImage(a, encoder.config, image.view());
            defer patches.deinit(a);
            grid = patches.grid;
            result = try encoder.encodeImageBlocks(a, patches.values, &.{grid});
        },
    }
    defer result.deinit(a);
    var dest = try std.Io.Dir.cwd().createFileAtomic(io, output, .{});
    defer dest.deinit(io);
    var buffer: [8192]u8 = undefined;
    var w = dest.file.writerStreaming(io, &buffer);
    var header_buffer: [192]u8 = undefined;
    const header = try std.fmt.bufPrint(&header_buffer, "{{\"features\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}", .{
        result.rows, result.width, result.values.len * @sizeOf(f32),
    });
    const padded = std.mem.alignForward(usize, header.len, 8);
    try w.interface.writeInt(u64, padded, .little);
    try w.interface.writeAll(header);
    try w.interface.splatByteAll(' ', padded - header.len);
    if (@import("builtin").cpu.arch.endian() == .little) {
        try w.interface.writeAll(std.mem.sliceAsBytes(result.values));
    } else {
        for (result.values) |value| try w.interface.writeInt(u32, @bitCast(value), .little);
    }
    try w.interface.flush();
    try dest.link(io);
    try out.print("{s} vision CPU: {d}×{d} F32 features from patch grid {d}×{d}×{d}\n", .{
        @tagName(model), result.rows, result.width, grid.t, grid.h, grid.w,
    });
}

fn expand(a: Allocator, text: []const u32, rows: usize, start: u32, placeholder: u32, stop: u32, limit: usize) ![]u32 {
    const n = try std.math.add(usize, try std.math.add(usize, text.len, rows), 2);
    if (n > limit) return error.InvalidContextLength;
    const ids = try a.alloc(u32, n);
    ids[0] = start;
    @memset(ids[1..][0..rows], placeholder);
    ids[rows + 1] = stop;
    @memcpy(ids[rows + 2 ..], text);
    return ids;
}

fn preprocess(a: Allocator, cfg: vision.qwen4.Config, attachment: Attachment) !vision.Patches {
    switch (attachment) {
        .image => |path| {
            var image = try vision.image.load(a, path, .{});
            defer image.deinit(a);
            return vision.qwen4.preprocessImage(a, cfg, image.view(), .{});
        },
        .video => |csv| {
            const max_frames = 64;
            const max_total_pixels = 16_777_216;
            var loaded: [max_frames]vision.image.Image = undefined;
            var views: [max_frames]vision.image.RgbView = undefined;
            var n: usize = 0;
            var pixels_left: usize = max_total_pixels;
            defer for (loaded[0..n]) |*image| image.deinit(a);
            var frames = std.mem.splitScalar(u8, csv, ',');
            while (frames.next()) |path| {
                if (path.len == 0) return error.InvalidArguments;
                if (n == max_frames) return error.TooManyVideoFrames;
                loaded[n] = try vision.image.load(a, path, .{ .max_pixels = pixels_left });
                views[n] = loaded[n].view();
                pixels_left -= views[n].width * views[n].height;
                n += 1;
            }
            return vision.qwen4.preprocessVideoFrames(a, cfg, views[0..n], .{});
        },
    }
}

test "one visual attachment expands before the raw text and counts every placeholder" {
    const t = std.testing;
    const expanded = try expand(t.allocator, &.{ 12, 15 }, 4, 101, 102, 103, 8);
    defer t.allocator.free(expanded);
    try t.expectEqualSlices(u32, &.{ 101, 102, 102, 102, 102, 103, 12, 15 }, expanded);
    try t.expectError(error.InvalidContextLength, expand(t.allocator, &.{ 12, 15 }, 4, 101, 102, 103, 7));
}
