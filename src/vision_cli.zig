const std = @import("std");
const config = @import("qwen4_config.zig");
const shape = @import("qwen4_native.zig");
const family = @import("model_family.zig");
const vision = @import("vision.zig");
const Allocator = std.mem.Allocator;

pub const Attachment = union(enum) { image: []const u8, video: []const u8 };
pub const Sources = union(enum) { image: []const u8, video: []const []const u8 };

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
    var paths: [64][]const u8 = undefined;
    return prepareInternal(a, directory, cfg, try splitSources(attachment, &paths), text_ids, limit, false);
}

pub fn prepareSources(a: Allocator, directory: []const u8, cfg: *const config.Config, attachment: Sources, text_ids: []const u32, limit: usize) !Prepared {
    return prepareInternal(a, directory, cfg, attachment, text_ids, limit, true);
}

fn prepareInternal(a: Allocator, directory: []const u8, cfg: *const config.Config, attachment: Sources, text_ids: []const u32, limit: usize, in_place: bool) !Prepared {
    if (!cfg.mrope_interleaved or !std.mem.eql(usize, &cfg.mrope_section, &vision.mrope.section) or cfg.rotaryDim() != vision.mrope.rotary_dim)
        return error.UnsupportedVisionRotaryLayout;
    const tokens: vision.mrope.TokenIds = .{
        .start = @intCast(cfg.vision_start_token_id orelse return error.MissingVisionTokenizerConfig),
        .image = @intCast(cfg.image_token_id orelse return error.MissingVisionTokenizerConfig),
        .video = @intCast(cfg.video_token_id orelse return error.MissingVisionTokenizerConfig),
    };
    const stop: u32 = @intCast(cfg.vision_end_token_id orelse return error.MissingVisionTokenizerConfig);
    if (stop == tokens.start or stop == tokens.image or stop == tokens.video) return error.InvalidVisionTokenIds;
    const placeholder = if (attachment == .image) tokens.image else tokens.video;
    const offset = try visualOffset(text_ids, tokens, placeholder, stop);
    if (!in_place and offset != null) return error.ExplicitVisionTokensNotSupported;
    if (in_place and offset == null) return error.InvalidVisionPlaceholder;

    var encoder = try vision.Qwen4Encoder.load(a, directory);
    defer encoder.deinit();
    var patches = try preprocess(a, encoder.config, attachment);
    defer patches.deinit(a);
    const merge = encoder.config.spatial_merge_size;
    const rows = try (try patches.grid.merged(merge)).count();
    const expanded = if (offset) |i| try expandAt(a, text_ids, rows, placeholder, i, limit) else try expand(a, text_ids, rows, tokens.start, placeholder, stop, limit);
    errdefer a.free(expanded);
    const indices = try a.alloc(usize, rows);
    errdefer a.free(indices);
    for (indices, (offset orelse 0) + 1..) |*idx, i| idx.* = i;
    const grid = [_]vision.Grid{patches.grid};
    var positions = try vision.mrope.positionIds(a, expanded, if (attachment == .image) &grid else &.{}, if (attachment == .video) &grid else &.{}, merge, tokens);
    errdefer positions.deinit(a);
    var features = try encoder.encode(a, patches.values, &grid);
    errdefer features.deinit(a);
    if (features.rows != rows or features.width != cfg.hidden_size) return error.InvalidVisionFeatureShape;
    return .{ .tokens = expanded, .rows = indices, .features = features, .positions = positions };
}

pub const FlashPrepared = struct {
    tokens: []u32,
    image_start: usize,
    features: vision.Features,

    pub fn deinit(self: *FlashPrepared, a: Allocator) void {
        a.free(self.tokens);
        self.features.deinit(a);
    }
};

pub fn prepareFlash(a: Allocator, directory: []const u8, cfg: @import("deepseek_config.zig").V41Config, attachment: Sources, ids: []const u32, limit: usize) !FlashPrepared {
    const source = switch (attachment) {
        .image => |s| s,
        .video => return error.DeepSeekVideoUnsupported,
    };
    const token = cfg.image_token_id orelse return error.MissingVisionTokenizerConfig;
    const start = std.mem.findScalar(u32, ids, token) orelse return error.InvalidVisionPlaceholder;
    if (std.mem.findScalar(u32, ids[start + 1 ..], token) != null) return error.InvalidVisionPlaceholder;
    var encoder = try vision.DeepSeekEncoder.load(a, directory);
    defer encoder.deinit();
    var pixels = try loadSource(a, source, .{});
    defer pixels.deinit(a);
    var patches = try vision.deepseek.preprocessImage(a, encoder.config, pixels.view());
    defer patches.deinit(a);
    var features = try encoder.encodeImageBlocks(a, patches.values, &.{patches.grid});
    errdefer features.deinit(a);
    if (features.width != cfg.hidden_size or features.rows == 0) return error.InvalidVisionFeatureShape;
    const count = try std.math.add(usize, ids.len - 1, features.rows);
    if (count > limit) return error.InvalidContextLength;
    const expanded = try a.alloc(u32, count);
    @memcpy(expanded[0..start], ids[0..start]);
    @memset(expanded[start..][0..features.rows], token);
    @memcpy(expanded[start + features.rows ..], ids[start + 1 ..]);
    return .{ .tokens = expanded, .image_start = start, .features = features };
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
            var paths: [64][]const u8 = undefined;
            var patches = try preprocess(a, encoder.config, try splitSources(attachment, &paths));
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

fn visualOffset(text: []const u32, tokens: vision.mrope.TokenIds, placeholder: u32, stop: u32) !?usize {
    var offset: ?usize = null;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const id = text[i];
        if (id == tokens.start and offset == null and text.len - i >= 3 and text[i + 1] == placeholder and text[i + 2] == stop) {
            offset = i;
            i += 2;
        } else if (id == tokens.start or id == tokens.image or id == tokens.video or id == stop) return error.InvalidVisionPlaceholder;
    }
    return offset;
}

fn expandAt(a: Allocator, text: []const u32, rows: usize, placeholder: u32, offset: usize, limit: usize) ![]u32 {
    const n = try std.math.add(usize, text.len - 1, rows);
    if (n > limit) return error.InvalidContextLength;
    const ids = try a.alloc(u32, n);
    @memcpy(ids[0 .. offset + 1], text[0 .. offset + 1]);
    @memset(ids[offset + 1 ..][0..rows], placeholder);
    @memcpy(ids[offset + 1 + rows ..], text[offset + 2 ..]);
    return ids;
}

fn splitSources(attachment: Attachment, paths: *[64][]const u8) !Sources {
    return switch (attachment) {
        .image => |path| .{ .image = path },
        .video => |csv| blk: {
            var frames = std.mem.splitScalar(u8, csv, ',');
            var n: usize = 0;
            while (frames.next()) |path| : (n += 1) {
                if (path.len == 0) return error.InvalidArguments;
                if (n == paths.len) return error.TooManyVideoFrames;
                paths[n] = path;
            }
            break :blk .{ .video = paths[0..n] };
        },
    };
}

fn loadSource(a: Allocator, source: []const u8, limits: vision.image.Limits) !vision.image.Image {
    if (!std.mem.startsWith(u8, source, "data:")) {
        if (std.mem.find(u8, source, "://") != null) return error.UnsupportedMediaSource;
        return vision.image.load(a, source, limits);
    }
    const comma = std.mem.findScalar(u8, source, ',') orelse return error.UnsupportedMediaSource;
    const kind = source[5..comma];
    if (!(std.mem.eql(u8, kind, "image/jpeg;base64") or std.mem.eql(u8, kind, "image/png;base64") or
        std.mem.eql(u8, kind, "image/x-portable-pixmap;base64"))) return error.UnsupportedMediaSource;
    const encoded = source[comma + 1 ..];
    const decoder = std.base64.standard.Decoder;
    const size = decoder.calcSizeForSlice(encoded) catch return error.InvalidMediaData;
    if (size == 0 or size > @min(limits.max_encoded_bytes, 16 * 1024 * 1024)) return error.InvalidMediaData;
    const raw = try a.alloc(u8, size);
    defer a.free(raw);
    decoder.decode(raw, encoded) catch return error.InvalidMediaData;
    return vision.image.decode(a, raw, limits);
}

fn preprocess(a: Allocator, cfg: vision.qwen4.Config, attachment: Sources) !vision.Patches {
    switch (attachment) {
        .image => |path| {
            var image = try loadSource(a, path, .{});
            defer image.deinit(a);
            return vision.qwen4.preprocessImage(a, cfg, image.view(), .{});
        },
        .video => |frames| {
            const max_frames = 64;
            const max_total_pixels = 16_777_216;
            if (frames.len == 0 or frames.len > max_frames) return error.InvalidVideoFrameCount;
            var loaded: [max_frames]vision.image.Image = undefined;
            var views: [max_frames]vision.image.RgbView = undefined;
            var n: usize = 0;
            var pixels_left: usize = max_total_pixels;
            defer for (loaded[0..n]) |*image| image.deinit(a);
            for (frames) |path| {
                if (path.len == 0) return error.InvalidArguments;
                loaded[n] = try loadSource(a, path, .{ .max_pixels = pixels_left });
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

test "chat vision expands one correctly typed in-place placeholder" {
    const t = std.testing;
    const tokens: vision.mrope.TokenIds = .{ .start = 101, .image = 102, .video = 104 };
    const text = &.{ 11, 12, 101, 104, 103, 15 };
    const offset = (try visualOffset(text, tokens, 104, 103)).?;
    try t.expectEqual(@as(usize, 2), offset);
    try t.expectError(error.InvalidVisionPlaceholder, visualOffset(text, tokens, 102, 103));
    const expanded = try expandAt(t.allocator, text, 3, 104, offset, 8);
    defer t.allocator.free(expanded);
    try t.expectEqualSlices(u32, &.{ 11, 12, 101, 104, 104, 104, 103, 15 }, expanded);
}

test "inline image preprocessing decodes a bounded data URI" {
    const a = std.testing.allocator;
    var result = try loadSource(a, "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=", .{});
    defer result.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, result.pixels);
    try std.testing.expectError(error.UnsupportedMediaSource, loadSource(a, "https://example.invalid/a.png", .{}));
}
