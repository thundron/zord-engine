//! Baseline sequential JPEG decoder. Supports one 8-bit grayscale or
//! three-channel interleaved Huffman scan (YCbCr/RGB), including subsampling
//! and restart markers. No progressive, arithmetic, lossless or CMYK/YCCK.
const std = @import("std");
const c = @import("vision_common.zig");

const zigzag = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const Huffman = struct {
    first: [16]u32,
    offsets: [16]u16,
    counts: [16]u8,
    values: []const u8,

    fn init(counts: [16]u8, values: []const u8) !Huffman {
        var out: Huffman = .{ .first = undefined, .offsets = undefined, .counts = counts, .values = values };
        var code: u32 = 0;
        var offset: u16 = 0;
        for (counts, 0..) |n, i| {
            out.first[i] = code;
            out.offsets[i] = offset;
            code += n;
            // JPEG reserves the all-ones code for marker padding.
            if (code >= @as(u32, 2) << @as(u5, @intCast(i))) return error.InvalidJpegHuffmanTable;
            code *= 2;
            offset += n;
        }
        if (offset == 0 or offset != values.len) return error.InvalidJpegHuffmanTable;
        return out;
    }

    fn read(self: Huffman, e: *Entropy) !u8 {
        var code: u32 = 0;
        for (0..16) |i| {
            code = (code << 1) | @as(u32, try e.bit());
            const rel = code -% self.first[i];
            if (rel < self.counts[i]) return self.values[self.offsets[i] + rel];
        }
        return error.InvalidJpegEntropy;
    }
};

fn marker(data: []const u8, pos: *usize) !u8 {
    if (pos.* >= data.len or data[pos.*] != 0xff) return error.InvalidJpegMarker;
    while (pos.* < data.len and data[pos.*] == 0xff) pos.* += 1;
    if (pos.* == data.len or data[pos.*] == 0) return error.InvalidJpegMarker;
    const m = data[pos.*];
    pos.* += 1;
    return m;
}

const Entropy = struct {
    data: []const u8,
    pos: usize,
    byte: u8 = 0,
    left: u4 = 0,

    fn bit(self: *Entropy) !u1 {
        if (self.left == 0) {
            if (self.pos >= self.data.len) return error.InvalidJpegEntropy;
            self.byte = self.data[self.pos];
            self.pos += 1;
            if (self.byte == 0xff) {
                if (self.pos == self.data.len or self.data[self.pos] != 0) return error.InvalidJpegEntropy;
                self.pos += 1;
            }
            self.left = 8;
        }
        self.left -= 1;
        return @truncate(self.byte >> @as(u3, @intCast(self.left)));
    }

    fn receive(self: *Entropy, length: u8) !i32 {
        if (length == 0) return 0;
        var v: i32 = 0;
        for (0..length) |_| v = (v << 1) | @as(i32, try self.bit());
        const high = @as(i32, 1) << @as(u5, @intCast(length - 1));
        return if (v >= high) v else v + 1 - 2 * high;
    }

    fn nextMarker(self: *Entropy) !u8 {
        const bits = (@as(u16, 1) << self.left) - 1;
        if (@as(u16, self.byte) & bits != bits) return error.InvalidJpegEntropy;
        self.left = 0;
        return marker(self.data, &self.pos);
    }
};

const Component = struct {
    id: u8,
    hs: usize,
    vs: usize,
    qt: usize,
    dc: usize = 0,
    ac: usize = 0,
    predictor: i32 = 0,
    pixels: []u8 = &.{},
    stride: usize = 0,
    width: usize = 0,
    height: usize = 0,

    /// Center-of-pixel bilinear upsampling. This is not libjpeg's integer
    /// chroma reconstruction, and can differ slightly at color edges.
    fn sample(self: Component, x: usize, y: usize, mx: usize, my: usize) f32 {
        if (self.hs == mx and self.vs == my) return c.fl(self.pixels[y * self.stride + x]);
        const u = std.math.clamp((c.fl(x) + 0.5) * c.fl(self.hs) / c.fl(mx) - 0.5, 0, c.fl(self.width - 1));
        const v = std.math.clamp((c.fl(y) + 0.5) * c.fl(self.vs) / c.fl(my) - 0.5, 0, c.fl(self.height - 1));
        const x0: usize = @intFromFloat(u);
        const y0: usize = @intFromFloat(v);
        const x1 = @min(x0 + 1, self.width - 1);
        const y1 = @min(y0 + 1, self.height - 1);
        const fu = u - c.fl(x0);
        const fv = v - c.fl(y0);
        const top = c.fl(self.pixels[y0 * self.stride + x0]) * (1 - fu) + c.fl(self.pixels[y0 * self.stride + x1]) * fu;
        const bottom = c.fl(self.pixels[y1 * self.stride + x0]) * (1 - fu) + c.fl(self.pixels[y1 * self.stride + x1]) * fu;
        return top * (1 - fv) + bottom * fv;
    }
};

const basis: [8][8]f32 = blk: {
    var b: [8][8]f32 = undefined;
    for (&b, 0..) |*row, k| for (row, 0..) |*dst, i| {
        const angle = @as(f64, @floatFromInt((2 * i + 1) * k)) * (std.math.pi / 16.0);
        const weight: f64 = if (k == 0) 0.5 * @sqrt(0.5) else 0.5;
        dst.* = @floatCast(weight * @cos(angle));
    };
    break :blk b;
};

fn pixel(x: f32) u8 {
    return @intFromFloat(std.math.clamp(@floor(x + 0.5), 0, 255));
}

fn decodeBlock(e: *Entropy, comp: *Component, quant: *const [64]u8, dc: Huffman, ac: Huffman, start: usize) !void {
    var coeff: [64]f32 = @splat(0);
    const size = try dc.read(e);
    if (size > 11) return error.InvalidJpegEntropy;
    comp.predictor += try e.receive(size);
    if (comp.predictor < -1024 or comp.predictor > 1023) return error.InvalidJpegEntropy;
    coeff[0] = @floatFromInt(comp.predictor * @as(i32, quant[0]));
    var seen_ac = false;
    var pos: usize = 1;
    while (pos < 64) {
        const symbol = try ac.read(e);
        const run = symbol >> 4;
        const length = symbol & 15;
        if (length == 0) {
            if (run == 0) break;
            if (run != 15 or pos + 16 > 64) return error.InvalidJpegEntropy;
            pos += 16;
        } else {
            pos += run;
            if (length > 10 or pos >= 64) return error.InvalidJpegEntropy;
            const i = zigzag[pos];
            coeff[i] = @floatFromInt((try e.receive(length)) * @as(i32, quant[i]));
            seen_ac = true;
            pos += 1;
        }
    }
    if (!seen_ac) {
        const v = pixel(coeff[0] / 8 + 128);
        for (0..8) |y| @memset(comp.pixels[start + y * comp.stride ..][0..8], v);
        return;
    }
    // Separable 8x8 inverse DCT, accumulating contributors vectorwise.
    var tmp: [8]@Vector(8, f32) = undefined;
    for (&tmp, 0..) |*row, y| {
        var acc: @Vector(8, f32) = @splat(0);
        for (0..8) |k| {
            const b: @Vector(8, f32) = basis[k];
            acc = @mulAdd(@Vector(8, f32), b, @splat(coeff[y * 8 + k]), acc);
        }
        row.* = acc;
    }
    for (0..8) |y| {
        var acc: @Vector(8, f32) = @splat(128);
        for (0..8) |k| acc = @mulAdd(@Vector(8, f32), tmp[k], @splat(basis[k][y]), acc);
        const dst = comp.pixels[start + y * comp.stride ..][0..8];
        inline for (0..8) |x| dst[x] = pixel(acc[x]);
    }
}

pub const Raster = struct { width: usize, height: usize, pixels: []u8 };

pub fn decode(a: c.Allocator, data: []const u8, max_dimension: usize, max_pixels: usize) !Raster {
    if (!std.mem.startsWith(u8, data, "\xff\xd8")) return error.InvalidImage;
    var dc: [4]?Huffman = @splat(null);
    var ac: [4]?Huffman = @splat(null);
    var quant: [4]?[64]u8 = @splat(null);
    var storage: [3]Component = undefined;
    var components: []Component = storage[0..0];
    var scan_order: [3]usize = undefined;
    var pos: usize = 2;
    var restart: usize = 0;
    var width: usize = 0;
    var height: usize = 0;
    var mx: usize = 0;
    var my: usize = 0;
    var adobe: ?u8 = null;
    var jfif = false;
    while (true) {
        const m = try marker(data, &pos);
        if (m == 0xd8 or m == 0xd9 or m == 1 or (m >= 0xd0 and m <= 0xd7)) return error.InvalidJpegMarker;
        if (data.len - pos < 2) return error.InvalidImage;
        const size = std.mem.readInt(u16, data[pos..][0..2], .big);
        if (size < 2 or size > data.len - pos) return error.InvalidImage;
        const segment = data[pos + 2 .. pos + size];
        pos += size;
        switch (m) {
            0xc0 => { // SOF0
                if (width != 0 or segment.len < 6) return error.InvalidImage;
                const n = segment[5];
                if (segment[0] != 8 or (n != 1 and n != 3)) return error.UnsupportedJpegEncoding;
                if (segment.len != 6 + @as(usize, n) * 3) return error.InvalidImage;
                height = std.mem.readInt(u16, segment[1..3], .big);
                width = std.mem.readInt(u16, segment[3..5], .big);
                if (width == 0 or height == 0) return error.InvalidImage;
                if (width > max_dimension or height > max_dimension or try c.mul(width, height) > max_pixels) return error.ImageLimitExceeded;
                components = storage[0..n];
                var blocks: usize = 0;
                for (components, 0..) |*comp, i| {
                    const spec = segment[6 + i * 3 ..][0..3];
                    for (components[0..i]) |earlier| if (earlier.id == spec[0]) return error.InvalidImage;
                    const hs = spec[1] >> 4;
                    const vs = spec[1] & 15;
                    const qt = spec[2];
                    if (hs == 0 or vs == 0 or hs > 4 or vs > 4 or qt >= 4) return error.InvalidImage;
                    if (n == 1 and (hs != 1 or vs != 1)) return error.UnsupportedJpegEncoding;
                    comp.* = .{ .id = spec[0], .hs = hs, .vs = vs, .qt = qt };
                    blocks += @as(usize, hs) * vs;
                    mx = @max(mx, hs);
                    my = @max(my, vs);
                }
                if (blocks > 10) return error.UnsupportedJpegEncoding;
            },
            0xc4 => { // DHT
                if (segment.len == 0) return error.InvalidImage;
                var i: usize = 0;
                while (i < segment.len) {
                    if (segment.len - i < 17) return error.InvalidImage;
                    const kind = segment[i] >> 4;
                    const id = segment[i] & 15;
                    if (kind > 1 or id >= 4) return error.InvalidJpegHuffmanTable;
                    const counts = segment[i + 1 ..][0..16].*;
                    i += 17;
                    var total: usize = 0;
                    for (counts) |n| total += n;
                    if (total > 256 or total > segment.len - i) return error.InvalidJpegHuffmanTable;
                    const table = try Huffman.init(counts, segment[i..][0..total]);
                    if (kind == 0) dc[id] = table else ac[id] = table;
                    i += total;
                }
            },
            0xdb => { // DQT
                if (segment.len == 0) return error.InvalidImage;
                var i: usize = 0;
                while (i < segment.len) : (i += 65) {
                    const spec = segment[i];
                    if (spec >> 4 != 0) return error.UnsupportedJpegEncoding;
                    if (spec >= 4 or segment.len - i < 65) return error.InvalidImage;
                    var table: [64]u8 = undefined;
                    for (zigzag, segment[i + 1 ..][0..64]) |j, val| {
                        if (val == 0) return error.InvalidImage;
                        table[j] = val;
                    }
                    quant[spec] = table;
                }
            },
            0xdd => {
                if (segment.len != 2) return error.InvalidImage;
                restart = std.mem.readInt(u16, segment[0..2], .big);
            },
            0xe0 => {
                if (std.mem.startsWith(u8, segment, "JFIF\x00")) jfif = true;
            },
            0xee => {
                if (std.mem.startsWith(u8, segment, "Adobe")) {
                    if (segment.len < 12 or adobe != null) return error.InvalidImage;
                    adobe = segment[11];
                }
            },
            0xda => { // SOS
                if (components.len == 0 or segment.len < 1) return error.InvalidImage;
                if (segment[0] != components.len) return error.UnsupportedJpegEncoding;
                if (segment.len != 4 + 2 * components.len) return error.InvalidImage;
                if (!std.mem.eql(u8, segment[1 + 2 * components.len ..], &.{ 0, 63, 0 })) return error.UnsupportedJpegEncoding;
                var used: [3]bool = @splat(false);
                for (0..components.len) |i| {
                    const id = segment[1 + 2 * i];
                    const selector = segment[2 + 2 * i];
                    if (selector >> 4 >= 4 or selector & 15 >= 4) return error.InvalidImage;
                    for (components, 0..) |*comp, j| {
                        if (comp.id != id) continue;
                        if (used[j]) return error.InvalidImage;
                        comp.dc = selector >> 4;
                        comp.ac = selector & 15;
                        if (dc[comp.dc] == null or ac[comp.ac] == null or quant[comp.qt] == null) return error.InvalidImage;
                        used[j] = true;
                        scan_order[i] = j;
                        break;
                    } else return error.InvalidImage;
                }
                break;
            },
            0xe1...0xed, 0xef, 0xfe => {}, // APPn and COM
            else => return error.UnsupportedJpegEncoding,
        }
    }
    if (adobe) |transform| if (transform > 1 or (jfif and transform == 0 and components.len != 1)) return error.UnsupportedJpegEncoding;
    const rgb_direct = if (adobe) |t| t == 0 else !jfif and components.len == 3 and components[0].id == 'R' and components[1].id == 'G' and components[2].id == 'B';
    const cols = c.ceilDiv(width, mx * 8);
    const rows = c.ceilDiv(height, my * 8);
    defer for (components) |comp| if (comp.pixels.len != 0) a.free(comp.pixels);
    for (components) |*comp| {
        comp.width = c.ceilDiv(width * comp.hs, mx);
        comp.height = c.ceilDiv(height * comp.vs, my);
        comp.stride = cols * comp.hs * 8;
        comp.pixels = try a.alloc(u8, try c.mul(comp.stride, rows * comp.vs * 8));
    }
    var e: Entropy = .{ .pos = pos, .data = data };
    var seq: u3 = 0;
    for (0..rows) |y| for (0..cols) |x| {
        const mcu = y * cols + x;
        if (restart != 0 and mcu != 0 and mcu % restart == 0) {
            if (try e.nextMarker() != @as(u8, 0xd0) + seq) return error.InvalidJpegRestart;
            seq +%= 1;
            for (components) |*comp| comp.predictor = 0;
        }
        for (scan_order[0..components.len]) |i| {
            const comp = &components[i];
            for (0..comp.vs) |dy| for (0..comp.hs) |dx| {
                const start = (y * comp.vs + dy) * 8 * comp.stride + (x * comp.hs + dx) * 8;
                try decodeBlock(&e, comp, &quant[comp.qt].?, dc[comp.dc].?, ac[comp.ac].?, start);
            };
        }
    };
    const finish = try e.nextMarker();
    if (finish != 0xd9 or e.pos != e.data.len) return error.UnsupportedJpegEncoding;
    const out = try a.alloc(u8, try c.mul(try c.mul(width, height), 3));
    for (0..height) |y| for (0..width) |x| {
        const dst = out[(y * width + x) * 3 ..][0..3];
        const luma = components[0].sample(x, y, mx, my);
        if (components.len == 1) {
            dst.* = @splat(pixel(luma));
        } else {
            const b = components[1].sample(x, y, mx, my);
            const r = components[2].sample(x, y, mx, my);
            if (rgb_direct) {
                dst.* = .{ pixel(luma), pixel(b), pixel(r) };
            } else {
                const cb = b - 128;
                const cr = r - 128;
                dst.* = .{ pixel(luma + 1.402 * cr), pixel(luma - 0.344136 * cb - 0.714136 * cr), pixel(luma + 1.772 * cb) };
            }
        }
    };
    return .{ .width = width, .height = height, .pixels = out };
}
