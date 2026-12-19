//! Bounded RGB8 image loading and Pillow-style bicubic resampling. No codecs,
//! image frameworks, network access, or subprocesses outside this Zig code.
const std = @import("std");
const common = @import("vision_common.zig");
const st = @import("safetensors.zig");
const jpeg = @import("vision_jpeg.zig");
const Allocator = common.Allocator;
const mul = common.mul;

pub const Limits = struct {
    max_encoded_bytes: usize = 64 * 1024 * 1024,
    max_pixels: usize = 16_777_216,
    max_dimension: usize = 32768,
};

pub const RgbView = struct {
    width: usize,
    height: usize,
    /// Packed RGB, no row padding. Borrowed for the duration of a call.
    pixels: []const u8,

    pub fn validate(self: RgbView) !void {
        if (self.pixels.len != try byteCount(self.width, self.height, .{})) return error.InvalidImageShape;
    }
};

pub const Image = struct {
    width: usize,
    height: usize,
    pixels: []u8,

    pub fn view(self: Image) RgbView {
        return .{ .width = self.width, .height = self.height, .pixels = self.pixels };
    }

    pub fn deinit(self: *Image, a: Allocator) void {
        a.free(self.pixels);
        self.* = undefined;
    }
};

pub fn byteCount(w: usize, h: usize, limits: Limits) !usize {
    if (w == 0 or h == 0) return error.InvalidImageShape;
    if (w > limits.max_dimension or h > limits.max_dimension) return error.ImageLimitExceeded;
    const n = try mul(w, h);
    if (n > limits.max_pixels) return error.ImageLimitExceeded;
    return mul(n, 3);
}

/// Open a regular local file, not a URL, data URI, stream or device.
pub fn load(a: Allocator, path: []const u8, limits: Limits) !Image {
    const f = try st.RegularFile.open(a, path);
    defer f.close();
    if (f.size > limits.max_encoded_bytes) return error.ImageLimitExceeded;
    if (f.size == 0) return error.InvalidImage;
    const data = try f.map();
    defer st.RegularFile.unmap(data);
    return decode(a, data, limits);
}

const png_signature = "\x89PNG\r\n\x1a\n";

pub fn decode(a: Allocator, data: []const u8, limits: Limits) !Image {
    if (data.len > limits.max_encoded_bytes) return error.ImageLimitExceeded;
    if (std.mem.startsWith(u8, data, png_signature)) return decodePng(a, data[png_signature.len..], limits);
    if (std.mem.startsWith(u8, data, "P6") or std.mem.startsWith(u8, data, "P3")) return decodePpm(a, data, limits);
    if (std.mem.startsWith(u8, data, "\xff\xd8")) {
        const raster = try jpeg.decode(a, data, limits.max_dimension, limits.max_pixels);
        return .{ .width = raster.width, .height = raster.height, .pixels = raster.pixels };
    }
    return error.UnsupportedImageFormat;
}

fn white(b: u8) bool {
    return switch (b) {
        ' ', '\t', '\r', '\n', '\x0b', '\x0c' => true,
        else => false,
    };
}

const PpmCursor = struct {
    bytes: []const u8,
    i: usize,

    fn skip(self: *PpmCursor) void {
        while (self.i < self.bytes.len) {
            if (white(self.bytes[self.i])) {
                self.i += 1;
            } else if (self.bytes[self.i] == '#') {
                while (self.i < self.bytes.len and self.bytes[self.i] != '\n' and self.bytes[self.i] != '\r') self.i += 1;
            } else break;
        }
    }

    fn num(self: *PpmCursor) !usize {
        self.skip();
        const start = self.i;
        while (self.i < self.bytes.len and std.ascii.isDigit(self.bytes[self.i])) self.i += 1;
        if (self.i == start or (self.i < self.bytes.len and !white(self.bytes[self.i]) and self.bytes[self.i] != '#')) return error.InvalidImage;
        return std.fmt.parseInt(usize, self.bytes[start..self.i], 10) catch error.InvalidImage;
    }
};

fn decodePpm(a: Allocator, data: []const u8, limits: Limits) !Image {
    if (data.len < 3 or !white(data[2])) return error.InvalidImage;
    var c: PpmCursor = .{ .bytes = data, .i = 2 };
    const w = try c.num();
    const h = try c.num();
    const maxval = try c.num();
    if (maxval == 0 or maxval > 65535) return error.InvalidImage;
    const n = try byteCount(w, h, limits);
    const rgb = try a.alloc(u8, n);
    errdefer a.free(rgb);
    if (data[1] == '6') {
        if (c.i == data.len or !white(data[c.i])) return error.InvalidImage;
        // A single delimiter; do not strip arbitrary whitespace: the first
        // raster component is allowed to be whitespace or '#'.
        c.i += 1;
        const step: usize = if (maxval < 256) 1 else 2;
        // Accept CRLF only when the raster byte count disambiguates it.
        const size = try mul(n, step);
        if (data.len - c.i > size and c.i < data.len and data[c.i - 1] == '\r' and data[c.i] == '\n') c.i += 1;
        if (data.len - c.i != size) return error.InvalidImage;
        if (maxval == 255) {
            @memcpy(rgb, data[c.i..]);
        } else for (rgb, 0..) |*dst, i| {
            const p = c.i + i * step;
            const v: usize = if (step == 1) data[p] else std.mem.readInt(u16, data[p..][0..2], .big);
            if (v > maxval) return error.InvalidImage;
            dst.* = @intCast((v * 255 + maxval / 2) / maxval);
        }
    } else {
        for (rgb) |*dst| {
            const v = try c.num();
            if (v > maxval) return error.InvalidImage;
            dst.* = @intCast((v * 255 + maxval / 2) / maxval);
        }
        c.skip();
        if (c.i != data.len) return error.InvalidImage;
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

fn paeth(a: u8, b: u8, c: u8) u8 {
    const p = @as(i16, a) + b - c;
    const pa = @abs(p - a);
    const pb = @abs(p - b);
    const pc = @abs(p - c);
    return if (pa <= pb and pa <= pc) a else if (pb <= pc) b else c;
}

fn decodePng(a: Allocator, chunks: []const u8, limits: Limits) !Image {
    var w: usize = 0;
    var h: usize = 0;
    var color: u8 = undefined;
    var bpp: usize = undefined;
    var palette: []const u8 = &.{};
    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(a);
    var has_idat = false;
    var idat_done = false;
    var ended = false;
    var rest = chunks;
    while (rest.len >= 12) {
        const len = std.mem.readInt(u32, rest[0..4], .big);
        if (len > 0x7fff_ffff or len > rest.len - 12) return error.InvalidImage;
        const end = 8 + @as(usize, len);
        const kind = rest[4..8];
        const body = rest[8..end];
        if (std.hash.Crc32.hash(rest[4..end]) != std.mem.readInt(u32, rest[end..][0..4], .big)) return error.InvalidPngChecksum;
        if (w == 0 and !std.mem.eql(u8, kind, "IHDR")) return error.InvalidImage;
        if (has_idat and !std.mem.eql(u8, kind, "IDAT")) idat_done = true;
        rest = rest[end + 4 ..];
        if (std.mem.eql(u8, kind, "IHDR")) {
            if (w != 0 or len != 13) return error.InvalidImage;
            w = std.mem.readInt(u32, body[0..4], .big);
            h = std.mem.readInt(u32, body[4..8], .big);
            _ = try byteCount(w, h, limits);
            if (body[8] != 8 or body[10] != 0 or body[11] != 0 or body[12] != 0) return error.UnsupportedPngEncoding;
            color = body[9];
            bpp = switch (color) {
                0, 3 => 1,
                2 => 3,
                4 => 2,
                6 => 4,
                else => return error.UnsupportedPngEncoding,
            };
        } else if (std.mem.eql(u8, kind, "PLTE")) {
            if (has_idat or palette.len != 0 or len == 0 or len % 3 != 0 or len > 768 or color == 0 or color == 4) return error.InvalidImage;
            palette = body;
        } else if (std.mem.eql(u8, kind, "IDAT")) {
            if (idat_done or (color == 3 and palette.len == 0)) return error.InvalidImage;
            has_idat = true;
            try idat.appendSlice(a, body);
        } else if (std.mem.eql(u8, kind, "IEND")) {
            if (!has_idat or len != 0 or rest.len != 0) return error.InvalidImage;
            ended = true;
            break;
        } else if (std.mem.eql(u8, kind, "acTL") or std.mem.eql(u8, kind, "fcTL") or std.mem.eql(u8, kind, "fdAT") or kind[0] & 32 == 0) {
            return error.UnsupportedPngEncoding;
        }
    }
    if (!ended) return error.InvalidImage;
    const row_size = try mul(w, bpp);
    const stride = try common.add(row_size, 1);
    const filtered = try a.alloc(u8, try mul(h, stride));
    defer a.free(filtered);
    const window = try a.alloc(u8, std.compress.flate.max_window_len);
    defer a.free(window);
    var source = std.Io.Reader.fixed(idat.items);
    var zlib = std.compress.flate.Decompress.init(&source, .zlib, window);
    zlib.reader.readSliceAll(filtered) catch return error.InvalidPngDeflate;
    if (zlib.reader.takeByte()) |_| {
        return error.InvalidPngDeflate;
    } else |err| switch (err) {
        error.EndOfStream => {},
        else => return error.InvalidPngDeflate,
    }
    if (source.seek != source.end) return error.InvalidPngDeflate;

    const rgb = try a.alloc(u8, try byteCount(w, h, limits));
    errdefer a.free(rgb);
    var previous: ?[]const u8 = null;
    for (0..h) |y| {
        const p = y * stride;
        const filter = filtered[p];
        if (filter > 4) return error.InvalidImage;
        const row = filtered[p + 1 ..][0..row_size];
        for (row, 0..) |*x, j| {
            const left = if (j >= bpp) row[j - bpp] else 0;
            const up = if (previous) |prev| prev[j] else 0;
            const upper_left = if (previous != null and j >= bpp) previous.?[j - bpp] else 0;
            x.* +%= switch (filter) {
                0 => 0,
                1 => left,
                2 => up,
                3 => @intCast((@as(u16, left) + up) / 2),
                4 => paeth(left, up, upper_left),
                else => unreachable,
            };
        }
        for (0..w) |x| {
            const dst = rgb[(y * w + x) * 3 ..][0..3];
            const src = row[x * bpp ..][0..bpp];
            switch (color) {
                0, 4 => dst.* = @splat(src[0]),
                2, 6 => dst.* = src[0..3].*,
                3 => {
                    const ix = @as(usize, src[0]) * 3;
                    if (ix >= palette.len) return error.InvalidImage;
                    dst.* = palette[ix..][0..3].*;
                },
                else => unreachable,
            }
        }
        previous = row;
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

fn cubic(x: f64) f64 {
    const v = @abs(x);
    // Catmull-Rom, Pillow's cubic kernel (a = -0.5).
    if (v < 1) return ((1.5 * v - 2.5) * v) * v + 1;
    if (v < 2) return (((v - 5) * v + 8) * v - 4) * -0.5;
    return 0;
}

const frac_bits = 22;
const scale_factor = 1 << frac_bits;

fn pass(a: Allocator, src: RgbView, dst: []u8, target: usize, comptime horizontal: bool) !void {
    const old = if (horizontal) src.width else src.height;
    const other = if (horizontal) src.height else src.width;
    const ratio = @as(f64, @floatFromInt(old)) / @as(f64, @floatFromInt(target));
    const scale = @max(1.0, ratio);
    const radius = 2 * scale;
    const taps = try a.alloc(f64, old);
    defer a.free(taps);
    const coeff = try a.alloc(i32, old);
    defer a.free(coeff);
    for (0..target) |i| {
        const center = (@as(f64, @floatFromInt(i)) + 0.5) * ratio;
        const from: usize = @intFromFloat(@max(0, center - radius + 0.5));
        const to: usize = @min(old, @as(usize, @intFromFloat(center + radius + 0.5)));
        var total: f64 = 0;
        for (from..to) |j| {
            taps[j] = cubic((@as(f64, @floatFromInt(j)) - center + 0.5) / scale);
            total += taps[j];
        }
        for (taps[from..to], coeff[from..to]) |t, *k| k.* = @intFromFloat(@round(t / total * scale_factor));
        for (0..other) |line| {
            var accum: [3]i32 = @splat(scale_factor / 2);
            for (from..to, coeff[from..to]) |j, k| {
                const pixel = if (horizontal) line * old + j else j * other + line;
                inline for (0..3) |c| accum[c] += @as(i32, src.pixels[3 * pixel + c]) * k;
            }
            const dest = if (horizontal) line * target + i else i * other + line;
            inline for (0..3) |c| dst[dest * 3 + c] = @intCast(std.math.clamp(accum[c] >> frac_bits, 0, 255));
        }
    }
}

/// Separable bicubic, antialiasing when downscaling, with byte rounding between
/// passes. No colorspace conversion, orientation metadata, or alpha blending.
pub fn resize(a: Allocator, src: RgbView, width: usize, height: usize) !Image {
    try src.validate();
    const n = try byteCount(width, height, .{});
    const rgb = try a.alloc(u8, n);
    errdefer a.free(rgb);
    if (src.width == width and src.height == height) {
        @memcpy(rgb, src.pixels);
    } else if (src.height == height) {
        try pass(a, src, rgb, width, true);
    } else if (src.width == width) {
        try pass(a, src, rgb, height, false);
    } else {
        const intermediate = try a.alloc(u8, try byteCount(width, src.height, .{}));
        defer a.free(intermediate);
        try pass(a, src, intermediate, width, true);
        try pass(a, .{ .width = width, .height = src.height, .pixels = intermediate }, rgb, height, false);
    }
    return .{ .width = width, .height = height, .pixels = rgb };
}

test "PPM with comments, scaling, and binary raster whitespace" {
    const a = std.testing.allocator;
    var p6 = try decode(a, "P6\n# rgb\n1 1\n255\n\n#\xff", .{});
    defer p6.deinit(a);
    try std.testing.expectEqualSlices(u8, "\n#\xff", p6.pixels);
    var p3 = try decode(a, "P3\n1 1\n100\n0 50 100 # end", .{});
    defer p3.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 128, 255 }, p3.pixels);
    try std.testing.expectError(error.ImageLimitExceeded, decode(a, "P6\n90000 1\n255\n", .{}));
    try std.testing.expectError(error.InvalidImage, decode(a, "P6\n1 1\n255\n\x00", .{}));
}

test "PNG row filters 0-4 and contiguous split IDAT" {
    const png = "\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x02\x00\x00\x00\x05" ++
        "\x08\x02\x00\x00\x00\xe0\xd1\xaa\xcb\x00\x00\x00\x06\x49\x44\x41\x54\x78\x9c\x63\xe0\x32\x4a\x38" ++
        "\x79\x28\xcf\x00\x00\x00\x26\x49\x44\x41\x54\x39\xa1\xc1\xc0\x28\x62\x93\x6a\xf3\xe6\x2c\x93\xdc" ++
        "\xb7\xb3\x6f\x44\xb8\x98\xbd\x3f\xfe\x66\xb8\x2f\xc2\x72\xd2\xfe\xbb\xc5\xe1\x3f\x00\xd4\x38\x0e" ++
        "\x50\xa3\xab\x69\x7e\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";
    const a = std.testing.allocator;
    var rgb = try decode(a, png, .{});
    defer rgb.deinit(a);
    try std.testing.expectEqual(2, rgb.width);
    try std.testing.expectEqual(5, rgb.height);
    try std.testing.expectEqualSlices(u8, &.{ 10, 50, 100, 200, 40, 0, 20, 60, 101, 80, 40, 50, 50, 50, 50, 60, 60, 60, 100, 10, 20, 80, 2, 60, 45, 73, 11, 101, 12, 56 }, rgb.pixels);
    var corrupt = png.*;
    corrupt[45] ^= 1;
    try std.testing.expectError(error.InvalidPngChecksum, decode(a, &corrupt, .{}));
    try std.testing.expectError(error.InvalidImage, decode(a, png[0 .. png.len - 1], .{}));
}

test "baseline JPEG odd dimensions, restart and malformed scan rejection" {
    const quant: [64]u8 = @splat(1);
    const jpeg_header = "\xff\xd8\xff\xdb\x00\x43\x00" ++ quant ++
        "\xff\xc0\x00\x0b\x08\x00\x01\x00\x09\x01\x01\x11\x00" ++
        "\xff\xc4\x00\x26\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00" ++
        "\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00" ++
        "\xff\xdd\x00\x04\x00\x01\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00";
    const valid = jpeg_header ++ "\x3f\xff\xd0\x3f\xff\xd9";
    const a = std.testing.allocator;
    var rgb = try decode(a, valid, .{});
    defer rgb.deinit(a);
    try std.testing.expectEqual(9, rgb.width);
    try std.testing.expectEqual(1, rgb.height);
    for (rgb.pixels) |v| try std.testing.expectEqual(128, v);
    const bad_restart = jpeg_header ++ "\x3f\xff\xd1\x3f\xff\xd9";
    try std.testing.expectError(error.InvalidJpegRestart, decode(a, bad_restart, .{}));
    var progressive = valid.*;
    progressive[72] = 0xc2;
    try std.testing.expectError(error.UnsupportedJpegEncoding, decode(a, &progressive, .{}));
}

test "bicubic byte resampling matches Pillow at fixture probes" {
    // Python: Image.fromarray(rgb).resize((32,32), Image.Resampling.BICUBIC)
    var rgb: [64 * 64 * 3]u8 = undefined;
    for (0..64) |y| for (0..64) |x| {
        const i = (y * 64 + x) * 3;
        rgb[i] = @truncate(x * 7 + y * 13 + 3);
        rgb[i + 1] = @truncate((x * 29) ^ (y * 17));
        rgb[i + 2] = @truncate(x * y + x + 17);
    };
    const a = std.testing.allocator;
    var small = try resize(a, .{ .width = 64, .height = 64, .pixels = &rgb }, 32, 32);
    defer small.deinit(a);
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 1000, 1800, 3071 }, [_]u8{ 14, 17, 18, 27, 64, 21, 127, 50, 127 }) |ix, want| {
        try std.testing.expectEqual(want, small.pixels[ix]);
    }
}
