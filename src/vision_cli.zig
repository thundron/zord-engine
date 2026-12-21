const std = @import("std");
const config = @import("qwen4_config.zig");
const shape = @import("qwen4_native.zig");
const family = @import("model_family.zig");
const vision = @import("vision.zig");
const RegularFile = @import("safetensors.zig").RegularFile;
const Allocator = std.mem.Allocator;
const Hasher = std.crypto.hash.sha2.Sha256;
const max_video_frames = 64;

pub const Digest = [32]u8;

pub const Attachment = union(enum) { image: []const u8, video: []const u8 };
pub const Sources = union(enum) { image: []const u8, video: []const []const u8 };

pub const MediaSpan = struct {
    digest: Digest,
    /// Half-open expanded token range carrying feature rows (no delimiters).
    start: usize,
    end: usize,
};

const CachedMedia = struct {
    digest: Digest,
    grid: vision.Grid,
    features: vision.Features,

    fn bytes(self: CachedMedia) usize {
        return self.features.values.len * @sizeOf(f32);
    }
};

/// One owner, accessed serially. Use the same long-lived allocator for all
/// prepare calls with this cache and for deinit; Prepared never borrows it.
pub const VisualCache = struct {
    const capacity = 64;
    entries: [capacity]CachedMedia = undefined, // least to most recently used
    count: usize = 0,
    bytes: usize = 0,
    max_entries: usize = capacity,
    max_bytes: usize = 128 * 1024 * 1024,
    hits: usize = 0,
    misses: usize = 0,

    pub fn deinit(self: *VisualCache, a: Allocator) void {
        for (self.entries[0..self.count]) |*entry| entry.features.deinit(a);
        self.* = .{};
    }

    fn lookup(self: *VisualCache, digest: Digest) ?CachedMedia {
        for (self.entries[0..self.count], 0..) |entry, i| {
            if (!std.mem.eql(u8, &entry.digest, &digest)) continue;
            const last = self.count - 1;
            std.mem.copyForwards(CachedMedia, self.entries[i..last], self.entries[i + 1 .. self.count]);
            self.entries[last] = entry;
            self.hits +|= 1;
            return entry;
        }
        self.misses +|= 1;
        return null;
    }

    /// Takes ownership only on success; large entries need not evict others.
    fn remember(self: *VisualCache, a: Allocator, entry: CachedMedia) bool {
        const max_entries = @min(self.max_entries, capacity);
        const bytes = entry.bytes();
        if (max_entries == 0 or bytes > self.max_bytes) return false;
        while (self.count >= max_entries or self.bytes > self.max_bytes - bytes) {
            self.bytes -= self.entries[0].bytes();
            self.entries[0].features.deinit(a);
            self.count -= 1;
            std.mem.copyForwards(CachedMedia, self.entries[0..self.count], self.entries[1 .. self.count + 1]);
        }
        self.entries[self.count] = entry;
        self.count += 1;
        self.bytes += bytes;
        return true;
    }
};

pub const Prepared = struct {
    tokens: []u32,
    rows: []usize,
    features: vision.Features,
    positions: vision.mrope.Positions,
    media: []MediaSpan,

    pub fn deinit(self: *Prepared, a: Allocator) void {
        a.free(self.tokens);
        a.free(self.rows);
        self.features.deinit(a);
        self.positions.deinit(a);
        a.free(self.media);
        self.* = undefined;
    }

    pub fn prompt(self: Prepared) shape.VisionPrompt {
        return .{ .positions = self.positions.values, .rows = self.rows, .features = self.features.values };
    }
};

pub fn prepare(a: Allocator, directory: []const u8, cfg: *const config.Config, attachment: Attachment, text_ids: []const u32, limit: usize) !Prepared {
    var paths: [max_video_frames][]const u8 = undefined;
    return prepareInternal(a, directory, cfg, try splitSources(attachment, &paths), text_ids, limit, false);
}

pub fn prepareSources(a: Allocator, directory: []const u8, cfg: *const config.Config, attachment: Sources, text_ids: []const u32, limit: usize) !Prepared {
    return prepareInternal(a, directory, cfg, attachment, text_ids, limit, true);
}

const VisualTokens = struct {
    ids: vision.mrope.TokenIds,
    stop: u32,

    fn fromConfig(cfg: *const config.Config) !VisualTokens {
        if (!cfg.mrope_interleaved or !std.mem.eql(usize, &cfg.mrope_section, &vision.mrope.section) or cfg.rotaryDim() != vision.mrope.rotary_dim)
            return error.UnsupportedVisionRotaryLayout;
        const ids: vision.mrope.TokenIds = .{
            .start = try tokenId(cfg.vision_start_token_id),
            .image = try tokenId(cfg.image_token_id),
            .video = try tokenId(cfg.video_token_id),
        };
        const stop = try tokenId(cfg.vision_end_token_id);
        if (ids.start == ids.image or ids.start == ids.video or ids.image == ids.video or
            stop == ids.start or stop == ids.image or stop == ids.video) return error.InvalidVisionTokenIds;
        return .{ .ids = ids, .stop = stop };
    }

    fn tokenId(value: ?usize) !u32 {
        return std.math.cast(u32, value orelse return error.MissingVisionTokenizerConfig) orelse error.InvalidVisionTokenIds;
    }

    fn placeholder(self: VisualTokens, attachment: Sources) u32 {
        return if (attachment == .image) self.ids.image else self.ids.video;
    }
};

fn prepareInternal(a: Allocator, directory: []const u8, cfg: *const config.Config, attachment: Sources, text_ids: []const u32, limit: usize, in_place: bool) !Prepared {
    const tokens = try VisualTokens.fromConfig(cfg);
    const placeholder = tokens.placeholder(attachment);
    const offset = try visualOffset(text_ids, tokens.ids, placeholder, tokens.stop);
    if (!in_place and offset != null) return error.ExplicitVisionTokensNotSupported;
    if (in_place and offset == null) return error.InvalidVisionPlaceholder;
    const prefix = if (in_place) null else try expand(a, text_ids, 1, tokens.ids.start, placeholder, tokens.stop, limit);
    defer if (prefix) |ids| a.free(ids);
    var encoder = try vision.Qwen4Encoder.load(a, directory);
    defer encoder.deinit();
    return prepareMany(a, &encoder, directory, cfg.hidden_size, tokens, prefix orelse text_ids, &.{attachment}, limit, null, null);
}

/// Expand exactly one typed marker triplet for each attachment, in prompt
/// order. The returned token positions cover the full prompt, not a suffix.
pub fn prepareManyWithEncoder(a: Allocator, encoder: *vision.Qwen4Encoder, model_root: []const u8, cfg: *const config.Config, ids: []const u32, attachments: []const Sources, max_prompt: usize, cache: ?*VisualCache, cancel: ?vision.CancelToken) !Prepared {
    return prepareMany(a, encoder, model_root, cfg.hidden_size, try VisualTokens.fromConfig(cfg), ids, attachments, max_prompt, cache, cancel);
}

fn validatePlaceholders(ids: []const u32, attachments: []const Sources, tokens: VisualTokens) !void {
    var i: usize = 0;
    var n: usize = 0;
    while (i < ids.len) {
        const id = ids[i];
        if (id == tokens.ids.start) {
            if (n == attachments.len or ids.len - i < 3 or ids[i + 1] != tokens.placeholder(attachments[n]) or ids[i + 2] != tokens.stop)
                return error.InvalidVisionPlaceholder;
            n += 1;
            i += 3;
        } else {
            if (id == tokens.ids.image or id == tokens.ids.video or id == tokens.stop) return error.InvalidVisionPlaceholder;
            i += 1;
        }
    }
    if (n != attachments.len) return error.InvalidVisionPlaceholder;
}

fn prepareMany(a: Allocator, encoder: anytype, model_root: []const u8, width: usize, tokens: VisualTokens, ids: []const u32, attachments: []const Sources, max_prompt: usize, cache: ?*VisualCache, cancel: ?vision.CancelToken) !Prepared {
    try validatePlaceholders(ids, attachments, tokens);
    if (ids.len > max_prompt) return error.InvalidContextLength;
    const merge = encoder.config.spatial_merge_size;
    const media = try a.alloc(MediaSpan, attachments.len);
    errdefer a.free(media);
    const grids = try a.alloc(vision.Grid, attachments.len);
    defer a.free(grids);
    var n_images: usize = 0;
    for (attachments) |attachment| n_images += @intFromBool(attachment == .image);
    var image: usize = 0;
    var video = n_images;
    var values: std.ArrayList(f32) = .empty;
    defer values.deinit(a);
    var expanded_len = ids.len;
    var next_marker: usize = 0;
    var total_rows: usize = 0;
    for (attachments, media) |attachment, *span| {
        if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
        const marker = next_marker + std.mem.findScalar(u32, ids[next_marker..], tokens.ids.start).?;
        next_marker = marker + 3;
        const start = try std.math.add(usize, marker + 1, expanded_len - ids.len);
        const known_digest = if (cache != null) try mediaDigest(a, model_root, attachment) else null;
        const cached = if (cache) |c| c.lookup(known_digest.?) else null;
        var entry: CachedMedia = undefined;
        var owned = false;
        defer if (owned) entry.features.deinit(a);
        var rows: usize = undefined;
        if (cached) |hit| {
            entry = hit;
            rows = try (try entry.grid.merged(merge)).count();
            expanded_len = try addVisualRows(expanded_len, rows, max_prompt);
        } else {
            var digest = try mediaHasher(model_root, attachment);
            var patches = try preprocess(a, encoder.config, attachment, &digest);
            defer patches.deinit(a);
            const actual = digest.finalResult();
            // Do not cache an encoding under the key of a previous file read.
            if (known_digest) |expected| {
                if (!std.mem.eql(u8, &actual, &expected)) return error.MediaSourceChanged;
            }
            rows = try (try patches.grid.merged(merge)).count();
            expanded_len = try addVisualRows(expanded_len, rows, max_prompt);
            const EncType = switch (@typeInfo(@TypeOf(encoder))) {
                .pointer => |p| p.child,
                else => @TypeOf(encoder),
            };
            const features = if (comptime @hasDecl(EncType, "encodeWithCancel"))
                try encoder.encodeWithCancel(a, patches.values, &.{patches.grid}, cancel)
            else
                try encoder.encode(a, patches.values, &.{patches.grid});
            entry = .{ .digest = actual, .grid = patches.grid, .features = features };
            owned = true;
        }
        if (entry.features.rows != rows or entry.features.width != width or
            entry.features.values.len != try std.math.mul(usize, rows, width)) return error.InvalidVisionFeatureShape;
        // Copy before any later insertion can evict a hit in this very prompt.
        try values.appendSlice(a, entry.features.values);
        if (owned) {
            if (cache) |c| owned = !c.remember(a, entry);
        }
        span.* = .{ .digest = entry.digest, .start = start, .end = start + rows };
        if (attachment == .image) {
            grids[image] = entry.grid;
            image += 1;
        } else {
            grids[video] = entry.grid;
            video += 1;
        }
        total_rows += rows;
    }
    const expanded = try a.alloc(u32, expanded_len);
    errdefer a.free(expanded);
    const indices = try a.alloc(usize, total_rows);
    errdefer a.free(indices);
    var in: usize = 0;
    var out: usize = 0;
    var row: usize = 0;
    for (attachments, media) |attachment, span| {
        const copied = span.start - out;
        @memcpy(expanded[out..span.start], ids[in..][0..copied]);
        @memset(expanded[span.start..span.end], tokens.placeholder(attachment));
        const rows = span.end - span.start;
        for (indices[row..][0..rows], span.start..) |*idx, i| idx.* = i;
        row += rows;
        out = span.end;
        in += copied + 1;
    }
    @memcpy(expanded[out..], ids[in..]);
    var positions = try vision.mrope.positionIds(a, expanded, grids[0..n_images], grids[n_images..], merge, tokens.ids);
    errdefer positions.deinit(a);
    const features: vision.Features = .{ .width = width, .rows = total_rows, .values = try values.toOwnedSlice(a) };
    return .{ .tokens = expanded, .rows = indices, .features = features, .positions = positions, .media = media };
}

fn addVisualRows(length: usize, rows: usize, max_prompt: usize) !usize {
    const result = std.math.add(usize, length, rows - 1) catch return error.InvalidContextLength;
    if (result > max_prompt) return error.InvalidContextLength;
    return result;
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
            var paths: [max_video_frames][]const u8 = undefined;
            var patches = try preprocess(a, encoder.config, try splitSources(attachment, &paths), null);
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

fn splitSources(attachment: Attachment, paths: *[max_video_frames][]const u8) !Sources {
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

fn frameCount(attachment: Sources) !usize {
    return switch (attachment) {
        .image => 1,
        .video => |frames| if (frames.len == 0 or frames.len > max_video_frames) error.InvalidVideoFrameCount else frames.len,
    };
}

fn hashLength(hash: *Hasher, len: usize) void {
    var framed: [8]u8 = undefined;
    std.mem.writeInt(u64, &framed, len, .little);
    hash.update(&framed);
}

fn hashField(hash: *Hasher, bytes: []const u8) void {
    hashLength(hash, bytes.len);
    hash.update(bytes);
}

fn mediaHasher(model_root: []const u8, attachment: Sources) !Hasher {
    var hash = Hasher.init(.{});
    hash.update("zord/qwen-visual/v1");
    hash.update(if (attachment == .image) "i" else "v");
    hashField(&hash, model_root);
    hashLength(&hash, try frameCount(attachment));
    return hash;
}

fn mediaDigest(a: Allocator, model_root: []const u8, attachment: Sources) !Digest {
    var hash = try mediaHasher(model_root, attachment);
    switch (attachment) {
        .image => |source| try hashSource(a, &hash, source),
        .video => |frames| for (frames) |source| try hashSource(a, &hash, source),
    }
    return hash.finalResult();
}

fn hashSource(a: Allocator, hash: *Hasher, source: []const u8) !void {
    const limits: vision.image.Limits = .{};
    const bytes = try readSource(a, source, limits.max_encoded_bytes);
    defer a.free(bytes);
    hashField(hash, bytes);
}

fn readSource(a: Allocator, source: []const u8, max_bytes: usize) ![]u8 {
    if (source.len == 0) return error.InvalidArguments;
    if (!std.mem.startsWith(u8, source, "data:")) {
        if (std.mem.find(u8, source, "://") != null) return error.UnsupportedMediaSource;
        const file = try RegularFile.open(a, source);
        defer file.close();
        if (file.size > max_bytes) return error.ImageLimitExceeded;
        if (file.size == 0) return error.InvalidImage;
        const io = std.Io.Threaded.global_single_threaded.io();
        const bytes = try a.alloc(u8, file.size);
        errdefer a.free(bytes);
        var extra: [1]u8 = undefined;
        if (try file.file.readPositionalAll(io, bytes, 0) != bytes.len or
            try file.file.readPositionalAll(io, &extra, bytes.len) != 0) return error.MediaSourceChanged;
        return bytes;
    }
    const comma = std.mem.findScalar(u8, source, ',') orelse return error.UnsupportedMediaSource;
    const kind = source[5..comma];
    if (!(std.mem.eql(u8, kind, "image/jpeg;base64") or std.mem.eql(u8, kind, "image/png;base64") or
        std.mem.eql(u8, kind, "image/x-portable-pixmap;base64"))) return error.UnsupportedMediaSource;
    const encoded = source[comma + 1 ..];
    const decoder = std.base64.standard.Decoder;
    const size = decoder.calcSizeForSlice(encoded) catch return error.InvalidMediaData;
    if (size == 0 or size > @min(max_bytes, 16 * 1024 * 1024)) return error.InvalidMediaData;
    const raw = try a.alloc(u8, size);
    errdefer a.free(raw);
    decoder.decode(raw, encoded) catch return error.InvalidMediaData;
    return raw;
}

fn loadSource(a: Allocator, source: []const u8, limits: vision.image.Limits) !vision.image.Image {
    return loadSourceHashed(a, source, limits, null);
}

fn loadSourceHashed(a: Allocator, source: []const u8, limits: vision.image.Limits, hash: ?*Hasher) !vision.image.Image {
    if (hash == null and !std.mem.startsWith(u8, source, "data:")) {
        if (std.mem.find(u8, source, "://") != null) return error.UnsupportedMediaSource;
        return vision.image.load(a, source, limits);
    }
    const bytes = try readSource(a, source, limits.max_encoded_bytes);
    defer a.free(bytes);
    if (hash) |h| hashField(h, bytes);
    return vision.image.decode(a, bytes, limits);
}

fn preprocess(a: Allocator, cfg: vision.qwen4.Config, attachment: Sources, hash: ?*Hasher) !vision.Patches {
    switch (attachment) {
        .image => |path| {
            var image = try loadSourceHashed(a, path, .{}, hash);
            defer image.deinit(a);
            return vision.qwen4.preprocessImage(a, cfg, image.view(), .{});
        },
        .video => |frames| {
            const max_total_pixels = 16_777_216;
            _ = try frameCount(attachment);
            var loaded: [max_video_frames]vision.image.Image = undefined;
            var views: [max_video_frames]vision.image.RgbView = undefined;
            var n: usize = 0;
            var pixels_left: usize = max_total_pixels;
            defer for (loaded[0..n]) |*image| image.deinit(a);
            for (frames) |path| {
                if (path.len == 0) return error.InvalidArguments;
                loaded[n] = try loadSourceHashed(a, path, .{ .max_pixels = pixels_left }, hash);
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
    try validatePlaceholders(text, &.{.{ .video = &.{} }}, .{ .ids = tokens, .stop = 103 });
}

test "inline image preprocessing decodes a bounded data URI" {
    const a = std.testing.allocator;
    var result = try loadSource(a, "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=", .{});
    defer result.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, result.pixels);
    try std.testing.expectError(error.UnsupportedMediaSource, loadSource(a, "https://example.invalid/a.png", .{}));
}

const test_black = "data:image/x-portable-pixmap;base64,UDYKMiAyCjI1NQoAAAAAAAAAAAAAAAA=";
const test_white = "data:image/x-portable-pixmap;base64,UDYKMiAyCjI1NQr///////////////8=";
const test_tokens: VisualTokens = .{ .ids = .{ .start = 101, .image = 102, .video = 104 }, .stop = 103 };
const TestEncoder = struct {
    config: vision.qwen4.Config = .{
        .patch_size = 1,
        .image_min_pixels = 4,
        .video_min_pixels = 4,
        .out_hidden_size = 2,
    },
    calls: usize = 0,

    fn encode(self: *TestEncoder, a: Allocator, patches: []const f32, grids: []const vision.Grid) !vision.Features {
        try std.testing.expectEqual(1, grids.len);
        self.calls += 1;
        const rows = try (try grids[0].merged(self.config.spatial_merge_size)).count();
        const width = self.config.out_hidden_size;
        const values = try a.alloc(f32, rows * width);
        @memset(values, patches[0]);
        return .{ .values = values, .rows = rows, .width = width };
    }
};

test "mixed visual grids expand in prompt order with full multimodal RoPE" {
    const t = std.testing;
    const image = "data:image/x-portable-pixmap;base64,UDYKNCA0CjI1NQr///////////////////////////////////////////////////////////////8=";
    const frame = "data:image/x-portable-pixmap;base64,UDYKNCAyCjI1NQoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
    const ids = &.{ 9, 101, 102, 103, 7, 101, 104, 103, 101, 102, 103, 8, 101, 104, 103, 6 };
    const media: []const Sources = &.{ .{ .image = image }, .{ .video = &.{ frame, frame, frame } }, .{ .image = test_white }, .{ .video = &.{ image, image } } };
    var encoder: TestEncoder = .{};
    try t.expectError(error.InvalidVisionPlaceholder, prepareMany(t.allocator, &encoder, "model", 2, test_tokens, ids, media[0..3], 25, null, null));
    try t.expectError(error.InvalidVisionPlaceholder, prepareMany(t.allocator, &encoder, "model", 2, test_tokens, ids, &.{ media[1], media[0], media[2], media[3] }, 25, null, null));
    try t.expectError(error.InvalidVisionPlaceholder, prepareMany(t.allocator, &encoder, "model", 2, test_tokens, &.{ 101, 102, 102, 103 }, media[0..1], 25, null, null));
    try t.expectEqual(0, encoder.calls);
    try t.expectError(error.InvalidContextLength, prepareMany(t.allocator, &encoder, "model", 2, test_tokens, ids, media, 24, null, null));
    var prepared = try prepareMany(t.allocator, &encoder, "model", 2, test_tokens, ids, media, 25, null, null);
    defer prepared.deinit(t.allocator);
    try t.expectEqualSlices(u32, &.{ 9, 101, 102, 102, 102, 102, 103, 7, 101, 104, 104, 104, 104, 103, 101, 102, 103, 8, 101, 104, 104, 104, 104, 103, 6 }, prepared.tokens);
    try t.expectEqualSlices(usize, &.{ 2, 3, 4, 5, 9, 10, 11, 12, 15, 19, 20, 21, 22 }, prepared.rows);
    try t.expectEqualSlices(f32, &(@as([8]f32, @splat(1)) ++ @as([8]f32, @splat(-1)) ++ @as([10]f32, @splat(1))), prepared.features.values);
    try t.expectEqualSlices(vision.mrope.Position, &.{
        .{ 0, 0, 0 },    .{ 1, 1, 1 },    .{ 2, 2, 2 },    .{ 2, 2, 3 },    .{ 2, 3, 2 },    .{ 2, 3, 3 },    .{ 4, 4, 4 },    .{ 5, 5, 5 },    .{ 6, 6, 6 },
        .{ 7, 7, 7 },    .{ 7, 7, 8 },    .{ 8, 7, 7 },    .{ 8, 7, 8 },    .{ 9, 9, 9 },    .{ 10, 10, 10 }, .{ 11, 11, 11 }, .{ 12, 12, 12 }, .{ 13, 13, 13 },
        .{ 14, 14, 14 }, .{ 15, 15, 15 }, .{ 15, 15, 16 }, .{ 15, 16, 15 }, .{ 15, 16, 16 }, .{ 17, 17, 17 }, .{ 18, 18, 18 },
    }, prepared.positions.values);
    try t.expectEqual(-6, prepared.positions.delta);
    for (media, prepared.media, [_]usize{ 2, 9, 15, 19 }, [_]usize{ 6, 13, 16, 23 }) |attachment, span, start, end| {
        try t.expectEqual(try mediaDigest(t.allocator, "model", attachment), span.digest);
        try t.expectEqual(start, span.start);
        try t.expectEqual(end, span.end);
    }
}

test "visual cache keys exact bytes rather than path or shape, retaining independent prepared rows" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "image.ppm", .data = "P6\n2 2\n255\n" ++ @as([12]u8, @splat(0)) });
    const path = try tmp.dir.realPathFileAlloc(t.io, "image.ppm", a);
    defer a.free(path);
    var cache: VisualCache = .{ .max_bytes = 2 * @sizeOf(f32) };
    defer cache.deinit(a);
    var encoder: TestEncoder = .{};
    const ids = &.{ 101, 102, 103 };
    var first = try prepareMany(a, &encoder, "model", 2, test_tokens, ids, &.{.{ .image = path }}, 3, &cache, null);
    defer first.deinit(a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "image.ppm", .data = "P6\n2 2\n255\n" ++ @as([12]u8, @splat(255)) });
    const both = [_]Sources{ .{ .image = test_black }, .{ .image = path } };
    var mixed = try prepareMany(a, &encoder, "model", 2, test_tokens, &.{ 101, 102, 103, 101, 102, 103 }, &both, 6, &cache, null);
    defer mixed.deinit(a);
    try t.expectEqual(1, cache.hits);
    try t.expectEqual(2, cache.misses);
    try t.expectEqual(2, encoder.calls);
    try t.expectEqual(1, cache.count);
    try t.expectEqual(2 * @sizeOf(f32), cache.bytes);
    try t.expectEqual(first.media[0].digest, mixed.media[0].digest);
    try t.expect(!std.mem.eql(u8, &mixed.media[0].digest, &mixed.media[1].digest));
    try t.expectEqualSlices(f32, &.{ -1, -1 }, first.features.values);
    try t.expectEqualSlices(f32, &.{ -1, -1, 1, 1 }, mixed.features.values);
    var last = try prepareMany(a, &encoder, "model", 2, test_tokens, ids, &.{.{ .image = test_white }}, 3, &cache, null);
    defer last.deinit(a);
    try t.expectEqual(2, encoder.calls);
    try t.expectEqual(2, cache.hits);
    try t.expectEqual(mixed.media[1].digest, last.media[0].digest);
}

test "visual cache refreshes a hit before evicting the oldest entry" {
    const t = std.testing;
    var cache: VisualCache = .{ .max_entries = 2 };
    defer cache.deinit(t.allocator);
    var encoder: TestEncoder = .{};
    for ([_][]const u8{ "a", "b", "a", "c", "a", "b" }) |root| {
        var prepared = try prepareMany(t.allocator, &encoder, root, 2, test_tokens, &.{ 101, 102, 103 }, &.{.{ .image = test_black }}, 3, &cache, null);
        prepared.deinit(t.allocator);
    }
    try t.expectEqual(2, cache.count);
    try t.expectEqual(2, cache.hits);
    try t.expectEqual(4, cache.misses);
    try t.expectEqual(4, encoder.calls);
}

test "visual digest separates model roots, media types, and video frame order" {
    const t = std.testing;
    const a = t.allocator;
    const black: Sources = .{ .image = test_black };
    const single: Sources = .{ .video = &.{test_black} };
    const black_white: Sources = .{ .video = &.{ test_black, test_white } };
    const white_black: Sources = .{ .video = &.{ test_white, test_black } };
    const digest = try mediaDigest(a, "model A", black);
    const other_root = try mediaDigest(a, "model B", black);
    const other_kind = try mediaDigest(a, "model A", single);
    const first_order = try mediaDigest(a, "model A", black_white);
    const second_order = try mediaDigest(a, "model A", white_black);
    try t.expect(!std.mem.eql(u8, &digest, &other_root));
    try t.expect(!std.mem.eql(u8, &digest, &other_kind));
    try t.expect(!std.mem.eql(u8, &first_order, &second_order));
}
