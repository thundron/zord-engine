const std = @import("std");
const builtin = @import("builtin");
const quantize = @import("quantize.zig");
const RegularFile = @import("safetensors.zig").RegularFile;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Dir = std.Io.Dir;

pub const usage =
    \\  zord-engine quantize --input F32LE --output FILE --rate 1|1.5|2|2.5|3|3.5|4|5|6
    \\                       [--backend auto|cpu|metal|vulkan]
    \\                       [--in-features K --out-features N [--hessian F32LE] [--prefix NAME]]
    \\    No dimensions: encode 256 ring-order samples per tile as ZEXL3T01.
    \\    With dimensions: encode an input-major K×N projection as safetensors.
    \\    --hessian supplies the optional K×K input Gram matrix for LDLQ.
    \\
;

const Backend = enum {
    auto,
    cpu,
    metal,
    vulkan,

    fn resolve(self: Backend) quantize.Backend {
        return switch (self) {
            .auto => if (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64) .metal else .cpu,
            .cpu => .cpu,
            .metal => .metal,
            .vulkan => .vulkan,
        };
    }
};

const Flag = enum { input, output, rate, backend, @"in-features", @"out-features", hessian, prefix };
const Options = struct {
    input: []const u8 = "",
    output: []const u8 = "",
    rate_x2: u32 = 0,
    backend: Backend = .auto,
    k: usize = 0,
    n: usize = 0,
    hessian: ?[]const u8 = null,
    prefix: []const u8 = "weight",

    fn parse(args: []const [:0]const u8) !Options {
        var self: Options = .{};
        var seen: std.EnumSet(Flag) = .empty;
        if (args.len % 2 != 0) return error.InvalidArguments;
        var i: usize = 0;
        while (i < args.len) : (i += 2) {
            if (!std.mem.startsWith(u8, args[i], "--")) return error.InvalidArguments;
            const key = std.meta.stringToEnum(Flag, args[i][2..]) orelse return error.InvalidArguments;
            const v = args[i + 1];
            if (v.len == 0 or seen.contains(key)) return error.InvalidArguments;
            seen.insert(key);
            switch (key) {
                .input => self.input = v,
                .output => self.output = v,
                .rate => {
                    const bpw = std.fmt.parseFloat(f64, v) catch return error.InvalidArguments;
                    if (!std.math.isFinite(bpw) or bpw < 1 or bpw > 6 or bpw * 2 != @floor(bpw * 2)) return error.UnsupportedRate;
                    self.rate_x2 = @intFromFloat(bpw * 2);
                    _ = try quantize.wordsPerTile(self.rate_x2);
                },
                .backend => self.backend = std.meta.stringToEnum(Backend, v) orelse return error.InvalidArguments,
                .@"in-features" => self.k = try dimension(v),
                .@"out-features" => self.n = try dimension(v),
                .hessian => self.hessian = v,
                .prefix => {
                    // Restrict the header key to plain ASCII (no escaping or injection).
                    if (v.len > 200) return error.InvalidArguments;
                    for (v) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '.' and c != '-') return error.InvalidArguments;
                    self.prefix = v;
                },
            }
        }
        if (self.input.len == 0 or self.output.len == 0 or self.rate_x2 == 0) return error.InvalidArguments;
        if ((self.k == 0) != (self.n == 0)) return error.InvalidArguments;
        if (self.k == 0 and (self.hessian != null or seen.contains(.prefix))) return error.InvalidArguments;
        return self;
    }
};

fn dimension(text: []const u8) !usize {
    for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidArguments;
    const n = std.fmt.parseInt(usize, text, 10) catch return error.InvalidArguments;
    if (n == 0 or n % 128 != 0) return error.InvalidArguments;
    return n;
}

pub fn execute(a: Allocator, io: std.Io, out: *Writer, args: []const [:0]const u8) !void {
    const opt = try Options.parse(args);
    const backend = opt.backend.resolve();
    try quantize.validateBackend(backend);
    const sample_count = if (opt.k != 0) try std.math.mul(usize, opt.k, opt.n) else null;
    const samples = try readSamples(a, opt.input, sample_count);
    defer a.free(samples);
    var dest = try Dir.cwd().createFileAtomic(io, opt.output, .{});
    defer dest.deinit(io);
    var buffer: [8192]u8 = undefined;
    var file = dest.file.writerStreaming(io, &buffer);
    if (opt.k == 0) {
        var tiles = try quantize.quantizeTiles(a, samples, opt.rate_x2, backend);
        defer tiles.deinit();
        try quantize.writeTiles(&file.interface, tiles);
        try file.interface.flush();
        try dest.link(io);
        try out.print("{s}: {d} EXL3 tiles, {d:.1} bpw, SQNR {d:.3} dB (ZEXL3T01)\n", .{ @tagName(tiles.backend), tiles.tile_count, rate(tiles.rate_x2), tiles.sqnr_db });
    } else {
        const hessian = if (opt.hessian) |path| try readSamples(a, path, try std.math.mul(usize, opt.k, opt.k)) else null;
        defer if (hessian) |h| a.free(h);
        var matrix = try quantize.quantizeMatrix(a, samples, opt.k, opt.n, .{ .rate_x2 = opt.rate_x2, .backend = backend, .hessian = hessian });
        defer matrix.deinit();
        try writeProjection(a, &file.interface, opt.prefix, matrix);
        try file.interface.flush();
        try dest.link(io);
        try out.print("{s}: {d}×{d} EXL3 projection, {d:.1} bpw, SQNR {d:.3} dB (safetensors, LDLQ={any})\n", .{ @tagName(matrix.backend), matrix.k, matrix.n, rate(matrix.rate_x2), matrix.sqnr_db, hessian != null });
    }
}

fn rate(rate_x2: u32) f64 {
    return @as(f64, @floatFromInt(rate_x2)) / 2;
}

fn readSamples(a: Allocator, path: []const u8, expect: ?usize) ![]f32 {
    // Check an input's extent before reading, and avoid holding a duplicate
    // allocation of raw bytes alongside the decoded working matrix.
    const max_input: usize = 4 * 1024 * 1024 * 1024;
    const bytes_expected = if (expect) |n| try std.math.mul(usize, n, @sizeOf(f32)) else null;
    if ((bytes_expected orelse 0) > max_input) return error.QuantizerInputTooLarge;
    const source = try RegularFile.open(a, path);
    defer source.close();
    if (source.size > max_input) return error.QuantizerInputTooLarge;
    if (bytes_expected) |n| if (source.size != n) return error.InvalidMatrixShape;
    if (source.size == 0) return error.InvalidTileShape;
    const bytes = try source.map();
    defer RegularFile.unmap(bytes);
    return quantize.readTileTargets(a, bytes);
}

/// One projection, not a model export. The tensor names and packing agree
/// with qwen4_model's individual EXL3 projection contract.
fn writeProjection(a: Allocator, writer: *Writer, prefix: []const u8, matrix: quantize.Matrix) !void {
    const t_end = matrix.trellis.len * 2;
    const u_end = t_end + matrix.suh.len * 2;
    const v_end = u_end + matrix.svh.len * 2;
    const s_end = v_end + matrix.out_scales.len * 2;
    const header = try std.fmt.allocPrint(a,
        \\{{"{s}.trellis":{{"dtype":"I16","shape":[{d},{d},{d}],"data_offsets":[0,{d}]}},
        \\"{s}.suh":{{"dtype":"F16","shape":[{d}],"data_offsets":[{d},{d}]}},
        \\"{s}.svh":{{"dtype":"F16","shape":[{d}],"data_offsets":[{d},{d}]}},
        \\"{s}.out_scales":{{"dtype":"F16","shape":[{d}],"data_offsets":[{d},{d}]}}}}
    , .{
        prefix,   matrix.k / 16, matrix.n / 16, try quantize.wordsPerTile(matrix.rate_x2), t_end,
        prefix,   matrix.k,      t_end,         u_end,                                     prefix,
        matrix.n, u_end,         v_end,         prefix,                                    matrix.n,
        v_end,    s_end,
    });
    defer a.free(header);
    const padded = std.mem.alignForward(usize, header.len, 8);
    try writer.writeInt(u64, padded, .little);
    try writer.writeAll(header);
    try writer.splatByteAll(' ', padded - header.len);
    try writeHalfwords(writer, u16, matrix.trellis);
    try writeHalfwords(writer, f16, matrix.suh);
    try writeHalfwords(writer, f16, matrix.svh);
    try writeHalfwords(writer, f16, matrix.out_scales);
}

fn writeHalfwords(writer: *Writer, comptime T: type, values: []const T) !void {
    if (builtin.cpu.arch.endian() == .little) return writer.writeAll(std.mem.sliceAsBytes(values));
    for (values) |value| try writer.writeInt(u16, @bitCast(value), .little);
}

test "quantize options require a supported rate and complete matrix dimensions" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 3), (try Options.parse(&.{ "--input", "a", "--output", "b", "--rate", "1.5" })).rate_x2);
    try t.expectError(error.UnsupportedRate, Options.parse(&.{ "--input", "a", "--output", "b", "--rate", "4.5" }));
    try t.expectError(error.InvalidArguments, Options.parse(&.{ "--input", "a", "--output", "b", "--rate", "3", "--in-features", "128" }));
    try t.expectError(error.InvalidArguments, Options.parse(&.{ "--input", "a", "--output", "b", "--rate", "3", "--hessian", "H" }));
    try t.expectError(error.InvalidArguments, Options.parse(&.{ "--input", "a", "--output", "b", "--rate", "3", "--prefix", "\"" }));
    const dims = try Options.parse(&.{ "--input", "a", "--output", "b", "--rate", "6", "--in-features", "128", "--out-features", "256", "--hessian", "H", "--prefix", "layers.0.ffn" });
    try t.expectEqual(@as(usize, 256), dims.n);
    try t.expectEqualStrings("H", dims.hessian.?);
}

test "quantizer accepts an exactly sized FP32 input and rejects wrong extents" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes: [256 * 4]u8 = @splat(0);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "samples", .data = &bytes });
    const path = try Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path, "samples" });
    defer t.allocator.free(path);
    const samples = try readSamples(t.allocator, path, 256);
    defer t.allocator.free(samples);
    try t.expectEqual(@as(usize, 256), samples.len);
    try t.expectEqual(@as(f32, 0), samples[255]);
    try t.expectError(error.InvalidMatrixShape, readSamples(t.allocator, path, 512));
}

test "projection artifact round-trips through the native safetensors mmap loader" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var words: [1024]u16 = @splat(0xdcba);
    var suh: [128]f16 = @splat(-1);
    var svh: [128]f16 = @splat(1);
    var scales: [128]f16 = @splat(0.5);
    const matrix: quantize.Matrix = .{ .allocator = t.allocator, .k = 128, .n = 128, .rate_x2 = 2, .backend = .cpu, .trellis = &words, .suh = &suh, .svh = &svh, .out_scales = &scales, .sqnr_db = 0 };
    const file = try tmp.dir.createFile(io, "projection.safetensors", .{});
    {
        defer file.close(io);
        var buffer: [1024]u8 = undefined;
        var writer = file.writerStreaming(io, &buffer);
        try writeProjection(t.allocator, &writer.interface, "layer.test", matrix);
        try writer.interface.flush();
    }
    const path = try Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path, "projection.safetensors" });
    defer t.allocator.free(path);
    var mapped = try @import("safetensors.zig").File.open(t.allocator, path);
    defer mapped.deinit();
    try t.expectEqual(@as(usize, 4), mapped.count());
    const tr = try mapped.get("layer.test.trellis");
    try t.expectEqual(.i16, tr.dtype);
    try t.expectEqualSlices(usize, &.{ 8, 8, 16 }, tr.shape);
    try t.expectEqual(@as(u16, 0xdcba), std.mem.readInt(u16, tr.bytes[0..2], .little));
    const bs = try mapped.get("layer.test.out_scales");
    try t.expectEqual(.f16, bs.dtype);
    try t.expectEqual(@as(f16, 0.5), @as(f16, @bitCast(std.mem.readInt(u16, bs.bytes[0..2], .little))));
}
