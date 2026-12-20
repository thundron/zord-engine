const std = @import("std");
const builtin = @import("builtin");
const quantize = @import("quantize.zig");
const safetensors = @import("safetensors.zig");
const RegularFile = safetensors.RegularFile;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Dir = std.Io.Dir;
const little_endian = builtin.cpu.arch.endian() == .little;
const max_prefix_len = 200;

pub const usage =
    \\  zord-engine quantize --input F32LE --output FILE --rate 1|1.5|2|2.5|3|3.5|4|5|6
    \\                       [--backend auto|cpu|metal|vulkan] [--threads N]
    \\                       [--in-features K --out-features N [--hessian F32LE] [--prefix NAME] [--fold-svh]]
    \\  zord-engine quantize-batch --manifest JOBS.jsonl [--backend auto|cpu|metal|vulkan] [--threads N]
    \\    No dimensions: encode 256 ring-order samples per tile as ZEXL3T01.
    \\    With dimensions: encode an input-major K×N projection as safetensors.
    \\    --hessian supplies the optional K×K input Gram matrix for LDLQ.
    \\    --fold-svh folds out_scales into svh and emits standard ExLlamaV3 mul1 metadata.
    \\    --threads N caps CPU projection workers (positive integer; default: CPU count).
    \\    quantize-batch reuses one GPU/CPU session and caches shared Hessians across JSONL jobs.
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

const Flag = enum { input, output, rate, backend, threads, @"in-features", @"out-features", hessian, prefix, @"fold-svh" };
const Options = struct {
    input: []const u8 = "",
    output: []const u8 = "",
    rate_x2: u32 = 0,
    backend: Backend = .auto,
    threads: usize = 0,
    k: usize = 0,
    n: usize = 0,
    hessian: ?[]const u8 = null,
    prefix: []const u8 = "weight",
    fold_svh: bool = false,

    fn parse(args: []const [:0]const u8) !Options {
        var self: Options = .{};
        var seen: std.EnumSet(Flag) = .empty;
        var i: usize = 0;
        while (i < args.len) {
            if (!std.mem.startsWith(u8, args[i], "--")) return error.InvalidArguments;
            const key = std.meta.stringToEnum(Flag, args[i][2..]) orelse return error.InvalidArguments;
            if (seen.contains(key)) return error.InvalidArguments;
            seen.insert(key);
            if (key == .@"fold-svh") {
                self.fold_svh = true;
                i += 1;
                continue;
            }
            if (i + 1 >= args.len) return error.InvalidArguments;
            const v = args[i + 1];
            if (v.len == 0) return error.InvalidArguments;
            i += 2;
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
                .threads => self.threads = try positiveInt(v),
                .@"in-features" => self.k = try dimension(v),
                .@"out-features" => self.n = try dimension(v),
                .hessian => self.hessian = v,
                .prefix => {
                    // Restrict the header key to plain ASCII (no escaping or injection).
                    if (v.len > max_prefix_len) return error.InvalidArguments;
                    for (v) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '.' and c != '-') return error.InvalidArguments;
                    self.prefix = v;
                },
                .@"fold-svh" => unreachable,
            }
        }
        if (self.input.len == 0 or self.output.len == 0 or self.rate_x2 == 0) return error.InvalidArguments;
        if ((self.k == 0) != (self.n == 0)) return error.InvalidArguments;
        if (self.k == 0 and (self.hessian != null or seen.contains(.prefix) or self.fold_svh)) return error.InvalidArguments;
        return self;
    }
};

fn positiveInt(text: []const u8) !usize {
    for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidArguments;
    const n = std.fmt.parseInt(usize, text, 10) catch return error.InvalidArguments;
    if (n == 0) return error.InvalidArguments;
    return n;
}

fn dimension(text: []const u8) !usize {
    const n = try positiveInt(text);
    if (n % 128 != 0) return error.InvalidArguments;
    return n;
}

const BatchFlag = enum { manifest, backend, threads };
const BatchOptions = struct {
    manifest: []const u8 = "",
    backend: Backend = .auto,
    threads: usize = 0,

    fn parse(args: []const [:0]const u8) !BatchOptions {
        var self: BatchOptions = .{};
        var seen: std.EnumSet(BatchFlag) = .empty;
        var i: usize = 0;
        while (i < args.len) {
            if (!std.mem.startsWith(u8, args[i], "--")) return error.InvalidArguments;
            const key = std.meta.stringToEnum(BatchFlag, args[i][2..]) orelse return error.InvalidArguments;
            if (seen.contains(key) or i + 1 >= args.len) return error.InvalidArguments;
            seen.insert(key);
            const v = args[i + 1];
            if (v.len == 0) return error.InvalidArguments;
            i += 2;
            switch (key) {
                .manifest => self.manifest = v,
                .backend => self.backend = std.meta.stringToEnum(Backend, v) orelse return error.InvalidArguments,
                .threads => self.threads = try positiveInt(v),
            }
        }
        if (self.manifest.len == 0) return error.InvalidArguments;
        return self;
    }
};

const BatchJob = struct {
    input: []u8,
    output: []u8,
    rate_x2: u32,
    k: usize,
    n: usize,
    hessian: ?[]u8 = null,
    prefix: []u8,
    fold_svh: bool = false,

    fn deinit(self: BatchJob, a: Allocator) void {
        a.free(self.input);
        a.free(self.output);
        if (self.hessian) |h| a.free(h);
        a.free(self.prefix);
    }
};

fn parseRateValue(val: std.json.Value) !u32 {
    const bpw: f64 = switch (val) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        .string => |s| std.fmt.parseFloat(f64, s) catch return error.InvalidArguments,
        else => return error.InvalidArguments,
    };
    if (!std.math.isFinite(bpw) or bpw < 1 or bpw > 6 or bpw * 2 != @floor(bpw * 2)) return error.UnsupportedRate;
    const rate_x2: u32 = @intFromFloat(bpw * 2);
    _ = try quantize.wordsPerTile(rate_x2);
    return rate_x2;
}

fn parseDimValue(val: std.json.Value) !usize {
    if (val != .integer or val.integer <= 0) return error.InvalidArguments;
    const n: usize = std.math.cast(usize, val.integer) orelse return error.InvalidArguments;
    if (n % 128 != 0) return error.InvalidArguments;
    return n;
}

fn parseBatchManifest(a: Allocator, bytes: []const u8) ![]BatchJob {
    var jobs: std.ArrayList(BatchJob) = .empty;
    errdefer {
        for (jobs.items) |job| job.deinit(a);
        jobs.deinit(a);
    }
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, line, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidArguments;
        const obj = parsed.value.object;
        const inp = obj.get("input") orelse return error.InvalidArguments;
        const outp = obj.get("output") orelse return error.InvalidArguments;
        const rate_v = obj.get("rate") orelse return error.InvalidArguments;
        const k_v = obj.get("in_features") orelse return error.InvalidArguments;
        const n_v = obj.get("out_features") orelse return error.InvalidArguments;
        if (inp != .string or outp != .string or inp.string.len == 0 or outp.string.len == 0) return error.InvalidArguments;
        const prefix_s: []const u8 = if (obj.get("prefix")) |pv| blk: {
            if (pv != .string or pv.string.len == 0 or pv.string.len > max_prefix_len) return error.InvalidArguments;
            for (pv.string) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '.' and c != '-') return error.InvalidArguments;
            break :blk pv.string;
        } else "weight";
        const hess_s: ?[]const u8 = if (obj.get("hessian")) |hv| switch (hv) {
            .null => null,
            .string => |s| if (s.len == 0) null else s,
            else => return error.InvalidArguments,
        } else null;
        const fold_svh = if (obj.get("fold_svh")) |fv| switch (fv) {
            .bool => |b| b,
            else => return error.InvalidArguments,
        } else false;

        try jobs.append(a, .{
            .input = try a.dupe(u8, inp.string),
            .output = try a.dupe(u8, outp.string),
            .rate_x2 = try parseRateValue(rate_v),
            .k = try parseDimValue(k_v),
            .n = try parseDimValue(n_v),
            .hessian = if (hess_s) |hs| try a.dupe(u8, hs) else null,
            .prefix = try a.dupe(u8, prefix_s),
            .fold_svh = fold_svh,
        });
    }
    if (jobs.items.len == 0) return error.InvalidArguments;
    return jobs.toOwnedSlice(a);
}

pub fn executeBatch(a: Allocator, io: std.Io, out: *Writer, args: []const [:0]const u8) !void {
    const opt = try BatchOptions.parse(args);
    const backend = opt.backend.resolve();
    try quantize.validateBackend(backend);

    const manifest_bytes = try Dir.cwd().readFileAlloc(io, opt.manifest, a, .limited(64 * 1024 * 1024));
    defer a.free(manifest_bytes);
    const jobs = try parseBatchManifest(a, manifest_bytes);
    defer {
        for (jobs) |job| job.deinit(a);
        a.free(jobs);
    }

    var max_tiles: usize = 1;
    for (jobs) |job| {
        const tiles: usize = if (job.hessian == null) @min(job.k * job.n / quantize.tile_values, 16384) else job.n / 16;
        if (tiles > max_tiles) max_tiles = tiles;
    }

    var session: quantize.BatchSession = undefined;
    try session.init(a, backend, opt.threads, max_tiles);
    defer session.deinit();

    var cached_h_path: ?[]u8 = null;
    var cached_h_k: usize = 0;
    var cached_h: ?Samples = null;
    defer {
        if (cached_h) |h| h.deinit(a);
        if (cached_h_path) |p| a.free(p);
    }

    for (jobs, 0..) |job, idx| {
        const sample_count = try std.math.mul(usize, job.k, job.n);
        const samples = try readSamples(a, job.input, sample_count);
        defer samples.deinit(a);

        var h_slice: ?[]const f32 = null;
        if (job.hessian) |hp| {
            const hit = cached_h != null and cached_h_path != null and cached_h_k == job.k and std.mem.eql(u8, cached_h_path.?, hp);
            if (!hit) {
                if (cached_h) |old| old.deinit(a);
                cached_h = null;
                if (cached_h_path) |old_p| a.free(old_p);
                cached_h_path = null;
                cached_h = try readSamples(a, hp, try std.math.mul(usize, job.k, job.k));
                cached_h_path = try a.dupe(u8, hp);
                cached_h_k = job.k;
            }
            h_slice = cached_h.?.values;
        }

        var matrix = try session.quantizeMatrix(samples.values, job.k, job.n, .{
            .rate_x2 = job.rate_x2,
            .backend = backend,
            .threads = opt.threads,
            .hessian = h_slice,
        });
        defer matrix.deinit();

        var dest = try Dir.cwd().createFileAtomic(io, job.output, .{ .replace = true });
        defer dest.deinit(io);
        var file = dest.file.writerStreaming(io, &.{});
        try writeProjection(a, &file.interface, job.prefix, matrix, job.fold_svh);
        try file.interface.flush();
        try dest.replace(io);
        try out.print("[{d}/{d}] {s}: {d}×{d} {d:.1} bpw SQNR {d:.3} dB (LDLQ={any})\n", .{
            idx + 1, jobs.len, job.prefix, matrix.k, matrix.n, rate(matrix.rate_x2), matrix.sqnr_db, h_slice != null,
        });
        try out.flush();
    }
}

pub fn execute(a: Allocator, io: std.Io, out: *Writer, args: []const [:0]const u8) !void {
    const opt = try Options.parse(args);
    const backend = opt.backend.resolve();
    try quantize.validateBackend(backend);
    const sample_count = if (opt.k != 0) try std.math.mul(usize, opt.k, opt.n) else null;
    const samples = try readSamples(a, opt.input, sample_count);
    defer samples.deinit(a);
    var dest = try Dir.cwd().createFileAtomic(io, opt.output, .{});
    defer dest.deinit(io);
    var buffer: [8192]u8 = undefined;
    // Projections already batch the header and payload slices; don't copy
    // small projections or trailing tensors into a second userspace buffer.
    var file = dest.file.writerStreaming(io, if (opt.k == 0) &buffer else &.{});
    if (opt.k == 0) {
        var tiles = try quantize.quantizeTiles(a, samples.values, opt.rate_x2, backend);
        defer tiles.deinit();
        try quantize.writeTiles(&file.interface, tiles);
        try file.interface.flush();
        try dest.link(io);
        try out.print("{s}: {d} EXL3 tiles, {d:.1} bpw, SQNR {d:.3} dB (ZEXL3T01)\n", .{ @tagName(tiles.backend), tiles.tile_count, rate(tiles.rate_x2), tiles.sqnr_db });
    } else {
        const hessian = if (opt.hessian) |path| try readSamples(a, path, try std.math.mul(usize, opt.k, opt.k)) else null;
        defer if (hessian) |h| h.deinit(a);
        var matrix = try quantize.quantizeMatrix(a, samples.values, opt.k, opt.n, .{
            .rate_x2 = opt.rate_x2,
            .backend = backend,
            .threads = opt.threads,
            .hessian = if (hessian) |h| h.values else null,
        });
        defer matrix.deinit();
        try writeProjection(a, &file.interface, opt.prefix, matrix, opt.fold_svh);
        try file.interface.flush();
        try dest.link(io);
        try out.print("{s}: {d}×{d} EXL3 projection, {d:.1} bpw, SQNR {d:.3} dB (safetensors, LDLQ={any})\n", .{ @tagName(matrix.backend), matrix.k, matrix.n, rate(matrix.rate_x2), matrix.sqnr_db, hessian != null });
    }
}

fn rate(rate_x2: u32) f64 {
    return @as(f64, @floatFromInt(rate_x2)) / 2;
}

const Samples = struct {
    values: []const f32,
    mapping: ?[]align(safetensors.page_min) const u8 = null,

    fn deinit(self: Samples, a: Allocator) void {
        if (self.mapping) |bytes| RegularFile.unmap(bytes) else a.free(self.values);
    }
};

fn readSamples(a: Allocator, path: []const u8, expect: ?usize) !Samples {
    // Check extents before mapping. Like other mapped inputs, the file must
    // not be modified or truncated until the returned view is released.
    const max_input: usize = 4 * 1024 * 1024 * 1024;
    const bytes_expected = if (expect) |n| try std.math.mul(usize, n, @sizeOf(f32)) else null;
    if ((bytes_expected orelse 0) > max_input) return error.QuantizerInputTooLarge;
    const source = try RegularFile.open(a, path);
    defer source.close();
    if (source.size > max_input) return error.QuantizerInputTooLarge;
    if (bytes_expected) |n| if (source.size != n) return error.InvalidMatrixShape;
    if (source.size == 0 or source.size % (quantize.tile_values * @sizeOf(f32)) != 0) return error.InvalidTileShape;
    const bytes = try source.map();
    if (little_endian) {
        errdefer RegularFile.unmap(bytes);
        const values = std.mem.bytesAsSlice(f32, bytes);
        for (values) |value| if (!std.math.isFinite(value)) return error.NonFiniteInput;
        return .{ .values = values, .mapping = bytes };
    } else {
        defer RegularFile.unmap(bytes);
        return .{ .values = try quantize.readTileTargets(a, bytes) };
    }
}

/// One projection, not a model export. With fold_svh=false, emits qwen4_model's
/// separate out_scales quartet; with fold_svh=true, folds out_scales into svh and
/// emits standard ExLlamaV3 1.7.1 (trellis, suh, svh, mul1).
fn writeProjection(a: Allocator, writer: *Writer, prefix: []const u8, matrix: quantize.Matrix, fold_svh: bool) !void {
    const t_end = matrix.trellis.len * 2;
    const u_end = t_end + matrix.suh.len * 2;
    const v_end = u_end + matrix.svh.len * 2;
    const s_end = v_end + (if (fold_svh) @as(usize, 4) else matrix.out_scales.len * 2);
    var header_bytes: [2048]u8 = undefined;
    const header = if (fold_svh) try std.mem.print(header_bytes[8..],
        \\{{"{s}.trellis":{{"dtype":"I16","shape":[{d},{d},{d}],"data_offsets":[0,{d}]}},
        \\"{s}.suh":{{"dtype":"F16","shape":[{d}],"data_offsets":[{d},{d}]}},
        \\"{s}.svh":{{"dtype":"F16","shape":[{d}],"data_offsets":[{d},{d}]}},
        \\"{s}.mul1":{{"dtype":"I32","shape":[],"data_offsets":[{d},{d}]}}}}
    , .{
        prefix,   matrix.k / 16, matrix.n / 16, try quantize.wordsPerTile(matrix.rate_x2), t_end,
        prefix,   matrix.k,      t_end,         u_end,                                     prefix,
        matrix.n, u_end,         v_end,         prefix,                                    v_end,
        s_end,
    }) else try std.mem.print(header_bytes[8..],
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
    const padded = std.mem.alignForward(usize, header.len, 8);
    std.mem.writeInt(u64, header_bytes[0..8], padded, .little);
    @memset(header_bytes[8 + header.len ..][0 .. padded - header.len], ' ');
    const framed_header = header_bytes[0 .. 8 + padded];
    var folded: ?[]f16 = null;
    defer if (folded) |buf| a.free(buf);
    var svh_slice: []const f16 = matrix.svh;
    if (fold_svh) {
        const buf = try a.alloc(f16, matrix.svh.len);
        for (buf, matrix.svh, matrix.out_scales) |*dst, v, s| dst.* = @floatCast(@as(f32, v) * @as(f32, s));
        folded = buf;
        svh_slice = buf;
    }
    var mul1_le: [4]u8 = undefined;
    std.mem.writeInt(u32, &mul1_le, 0x83dcd12d, .little);
    if (little_endian) {
        var parts = [_][]const u8{
            framed_header,
            std.mem.sliceAsBytes(matrix.trellis),
            std.mem.sliceAsBytes(matrix.suh),
            std.mem.sliceAsBytes(svh_slice),
            if (fold_svh) mul1_le[0..] else std.mem.sliceAsBytes(matrix.out_scales),
        };
        try writer.writeVecAll(&parts);
    } else {
        try writer.writeAll(framed_header);
        try writeSwappedHalfwords(writer, u16, matrix.trellis);
        try writeSwappedHalfwords(writer, f16, matrix.suh);
        try writeSwappedHalfwords(writer, f16, svh_slice);
        if (fold_svh) try writer.writeAll(&mul1_le) else try writeSwappedHalfwords(writer, f16, matrix.out_scales);
    }
}

fn writeSwappedHalfwords(writer: *Writer, comptime T: type, values: []const T) !void {
    var buffer: [512]u16 = undefined;
    var rest = values;
    while (rest.len > 0) {
        const chunk = buffer[0..@min(buffer.len, rest.len)];
        for (chunk, rest[0..chunk.len]) |*word, value| word.* = @byteSwap(@as(u16, @bitCast(value)));
        try writer.writeAll(std.mem.sliceAsBytes(chunk));
        rest = rest[chunk.len..];
    }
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

test "quantize options accept positive decimal threads and default to auto" {
    const t = std.testing;
    const args = [_][:0]const u8{ "--input", "a", "--output", "b", "--rate", "3", "--in-features", "128", "--out-features", "128" };
    try t.expectEqual(@as(usize, 0), (try Options.parse(&args)).threads);
    try t.expectEqual(@as(usize, 1), (try Options.parse(&(args ++ .{ "--threads", "1" }))).threads);
    try t.expectEqual(@as(usize, 8), (try Options.parse(&(args ++ .{ "--threads", "8" }))).threads);
    for ([_][:0]const u8{ "0", "-1", "+1", "1.5", "1_0", "auto", "", "9999999999999999999999999999999999999999" }) |value| {
        try t.expectError(error.InvalidArguments, Options.parse(&(args ++ .{ "--threads", value })));
    }
    try t.expectError(error.InvalidArguments, Options.parse(&(args ++ .{ "--threads", "1", "--threads", "2" })));
    try t.expectError(error.InvalidArguments, Options.parse(&(args ++ .{"--threads"})));
}

test "quantizer reads F32LE samples and rejects bad extents and non-finite values" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var bytes: [256 * 4]u8 = @splat(0);
    std.mem.writeInt(u32, bytes[0..4], 0xbfa00000, .little); // -1.25
    std.mem.writeInt(u32, bytes[bytes.len - 4 ..], 0x80000000, .little); // -0.0
    const path = try Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path, "samples" });
    defer t.allocator.free(path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "samples", .data = &bytes });
    {
        const samples = try readSamples(t.allocator, path, 256);
        defer samples.deinit(t.allocator);
        try t.expectEqual(@as(usize, 256), samples.values.len);
        try t.expectEqual(@as(f32, -1.25), samples.values[0]);
        try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(samples.values[255])));
        if (little_endian) try t.expectEqual(@intFromPtr(samples.mapping.?.ptr), @intFromPtr(samples.values.ptr));
    }
    try t.expectError(error.InvalidMatrixShape, readSamples(t.allocator, path, 512));
    try t.expectError(error.QuantizerInputTooLarge, readSamples(t.allocator, path, 1024 * 1024 * 1024 + 1));
    for ([_]usize{ 0, bytes.len - 1 }) |size| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = "samples", .data = bytes[0..size] });
        try t.expectError(error.InvalidTileShape, readSamples(t.allocator, path, null));
    }
    for ([_]u32{ 0x7f800000, 0x7fc00000 }) |bad| {
        std.mem.writeInt(u32, bytes[bytes.len - 4 ..], bad, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "samples", .data = &bytes });
        try t.expectError(error.NonFiniteInput, readSamples(t.allocator, path, null));
    }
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
    const suffix: [max_prefix_len - "layer.test.".len]u8 = @splat('x');
    const prefix = "layer.test." ++ suffix;
    const matrix: quantize.Matrix = .{ .allocator = t.allocator, .k = 128, .n = 128, .rate_x2 = 2, .backend = .cpu, .trellis = &words, .suh = &suh, .svh = &svh, .out_scales = &scales, .sqnr_db = 0 };
    const file = try tmp.dir.createFile(io, "projection.safetensors", .{});
    {
        defer file.close(io);
        var writer = file.writerStreaming(io, &.{});
        try writeProjection(t.allocator, &writer.interface, prefix, matrix, false);
        try writer.interface.flush();
    }
    const path = try Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path, "projection.safetensors" });
    defer t.allocator.free(path);
    var mapped = try safetensors.File.open(t.allocator, path);
    defer mapped.deinit();
    const header = "{\"" ++ prefix ++ ".trellis\":{\"dtype\":\"I16\",\"shape\":[8,8,16],\"data_offsets\":[0,2048]},\n" ++
        "\"" ++ prefix ++ ".suh\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[2048,2304]},\n" ++
        "\"" ++ prefix ++ ".svh\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[2304,2560]},\n" ++
        "\"" ++ prefix ++ ".out_scales\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[2560,2816]}}";
    const spaces: [(8 - header.len % 8) % 8]u8 = @splat(' ');
    const padded_header = header ++ spaces;
    try t.expectEqual(@as(u64, padded_header.len), std.mem.readInt(u64, mapped.mapping[0..8], .little));
    try t.expectEqualSlices(u8, padded_header, mapped.mapping[8..mapped.data_offset]);
    const expected_words: [1024][2]u8 = @splat(.{ 0xba, 0xdc });
    const expected_suh: [128][2]u8 = @splat(.{ 0x00, 0xbc });
    const expected_svh: [128][2]u8 = @splat(.{ 0x00, 0x3c });
    const expected_scales: [128][2]u8 = @splat(.{ 0x00, 0x38 });
    const payload = expected_words ++ expected_suh ++ expected_svh ++ expected_scales;
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&payload), mapped.mapping[mapped.data_offset..]);
    try t.expectEqual(@as(usize, 4), mapped.count());
    const tr = try mapped.get(prefix ++ ".trellis");
    try t.expectEqual(.i16, tr.dtype);
    try t.expectEqualSlices(usize, &.{ 8, 8, 16 }, tr.shape);
    const scales_tensor = try mapped.get(prefix ++ ".out_scales");
    try t.expectEqual(.f16, scales_tensor.dtype);
}

test "quantize-batch matches single-shot quantize bit-for-bit with shared Hessian" {
    const t = std.testing;
    const io = t.io;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const k: usize = 128;
    const n: usize = 128;
    var prng = std.Random.DefaultPrng.init(2026);
    const rng = prng.random();

    var w1: [k * n]f32 = undefined;
    var w2: [k * n]f32 = undefined;
    for (&w1) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (&w2) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;

    var h: [k * k]f32 = @splat(0);
    for (0..k) |i| h[i * k + i] = 1.0 + @as(f32, @floatFromInt(i % 7)) * 0.05;

    try tmp.dir.writeFile(io, .{ .sub_path = "w1.f32le", .data = std.mem.sliceAsBytes(&w1) });
    try tmp.dir.writeFile(io, .{ .sub_path = "w2.f32le", .data = std.mem.sliceAsBytes(&w2) });
    try tmp.dir.writeFile(io, .{ .sub_path = "H.f32le", .data = std.mem.sliceAsBytes(&h) });

    const dir_path = try Dir.path.join(a, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
    defer a.free(dir_path);
    const w1_p = try Dir.path.join(a, &.{ dir_path, "w1.f32le" });
    defer a.free(w1_p);
    const w2_p = try Dir.path.join(a, &.{ dir_path, "w2.f32le" });
    defer a.free(w2_p);
    const h_p = try Dir.path.join(a, &.{ dir_path, "H.f32le" });
    defer a.free(h_p);
    const out1_p = try Dir.path.join(a, &.{ dir_path, "out1.safetensors" });
    defer a.free(out1_p);
    const out2_p = try Dir.path.join(a, &.{ dir_path, "out2.safetensors" });
    defer a.free(out2_p);
    const ref1_p = try Dir.path.join(a, &.{ dir_path, "ref1.safetensors" });
    defer a.free(ref1_p);
    const manifest_p = try Dir.path.join(a, &.{ dir_path, "jobs.jsonl" });
    defer a.free(manifest_p);

    const manifest_data = try std.fmt.allocPrint(a,
        "{{\"input\":\"{s}\",\"output\":\"{s}\",\"rate\":\"4\",\"in_features\":128,\"out_features\":128,\"hessian\":\"{s}\",\"prefix\":\"l0.q\"}}\n" ++
            "{{\"input\":\"{s}\",\"output\":\"{s}\",\"rate\":\"3\",\"in_features\":128,\"out_features\":128,\"hessian\":\"{s}\",\"prefix\":\"l0.k\",\"fold_svh\":true}}\n",
        .{ w1_p, out1_p, h_p, w2_p, out2_p, h_p },
    );
    defer a.free(manifest_data);
    try tmp.dir.writeFile(io, .{ .sub_path = "jobs.jsonl", .data = manifest_data });

    var log: Writer.Allocating = .init(a);
    defer log.deinit();
    const manifest_z = try a.dupeSentinel(u8, manifest_p, 0);
    defer a.free(manifest_z);
    try executeBatch(a, io, &log.writer, &.{ "--manifest", manifest_z, "--backend", "cpu", "--threads", "2" });

    const w1_z = try a.dupeSentinel(u8, w1_p, 0);
    defer a.free(w1_z);
    const ref1_z = try a.dupeSentinel(u8, ref1_p, 0);
    defer a.free(ref1_z);
    const h_z = try a.dupeSentinel(u8, h_p, 0);
    defer a.free(h_z);
    try execute(a, io, &log.writer, &.{ "--input", w1_z, "--output", ref1_z, "--rate", "4", "--backend", "cpu", "--threads", "2", "--in-features", "128", "--out-features", "128", "--hessian", h_z, "--prefix", "l0.q" });

    const b1 = try tmp.dir.readFileAlloc(io, "out1.safetensors", a, .limited(1024 * 1024));
    defer a.free(b1);
    const r1 = try tmp.dir.readFileAlloc(io, "ref1.safetensors", a, .limited(1024 * 1024));
    defer a.free(r1);
    try t.expectEqualSlices(u8, r1, b1);

    var mapped2 = try safetensors.File.open(a, out2_p);
    defer mapped2.deinit();
    _ = try mapped2.get("l0.k.mul1");
}
