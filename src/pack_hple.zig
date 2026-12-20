//! Bounded-memory, CPU-only safetensors to HPLE0001 packer.
const std = @import("std");
const source = @import("pack_hple_source.zig");
const quant = @import("pack_hple_quant.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;
const Rate = quant.Rate;

pub const usage =
    \\  zord-engine pack-hple --input SHARD.safetensors --tensor PREFIX --layer N --bpw 2|2.5|3|4
    \\                        --output OUT.hple [--model-family NAME] [--chunk-rows N] [--threads N]
    \\
;

const block_size = 128;
const max_threads = 64;
const buffer_budget = 64 * 1024 * 1024;
const max_family_len = 4096;

const Flag = enum { input, tensor, layer, bpw, output, @"model-family", @"chunk-rows", threads };
const Options = struct {
    input: []const u8,
    tensor: []const u8,
    output: []const u8,
    layer: u32,
    rate: Rate,
    model_family: []const u8 = "deepseek_v41_engram",
    chunk_rows: usize = 8192,
    threads: usize = 1,

    fn parse(args: []const [:0]const u8) !Options {
        if (args.len % 2 != 0) return error.InvalidArguments;
        var opt: Options = .{
            .input = "",
            .tensor = "",
            .output = "",
            .layer = 0,
            .rate = .two,
            .threads = @min(max_threads, std.Thread.getCpuCount() catch 1),
        };
        var seen: std.EnumSet(Flag) = .empty;
        var i: usize = 0;
        while (i < args.len) : (i += 2) {
            const key = args[i];
            if (!std.mem.startsWith(u8, key, "--")) return error.InvalidArguments;
            const flag = std.meta.stringToEnum(Flag, key[2..]) orelse return error.InvalidArguments;
            const value = args[i + 1];
            if (seen.contains(flag) or value.len == 0) return error.InvalidArguments;
            seen.insert(flag);
            switch (flag) {
                .input => opt.input = value,
                .tensor => opt.tensor = value,
                .output => opt.output = value,
                .layer => opt.layer = try integer(u32, value),
                .bpw => opt.rate = if (std.mem.eql(u8, value, "2") or std.mem.eql(u8, value, "2.0")) .two else if (std.mem.eql(u8, value, "2.5")) .two_half else if (std.mem.eql(u8, value, "3") or std.mem.eql(u8, value, "3.0")) .three else if (std.mem.eql(u8, value, "4") or std.mem.eql(u8, value, "4.0")) .four else return error.InvalidArguments,
                .@"model-family" => {
                    if (value.len > max_family_len or !std.unicode.utf8ValidateSlice(value)) return error.InvalidArguments;
                    opt.model_family = value;
                },
                .@"chunk-rows" => {
                    opt.chunk_rows = try integer(usize, value);
                    if (opt.chunk_rows == 0) return error.InvalidArguments;
                },
                .threads => {
                    opt.threads = try integer(usize, value);
                    if (opt.threads == 0 or opt.threads > max_threads) return error.InvalidArguments;
                },
            }
        }
        for ([_]Flag{ .input, .tensor, .output, .layer, .bpw }) |flag| {
            if (!seen.contains(flag)) return error.InvalidArguments;
        }
        if (std.mem.eql(u8, opt.input, opt.output)) return error.InvalidArguments;
        return opt;
    }
};

fn integer(comptime T: type, text: []const u8) !T {
    for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidArguments;
    return std.fmt.parseInt(T, text, 10) catch error.InvalidArguments;
}

pub fn execute(a: Allocator, io: Io, out: *Writer, args: []const [:0]const u8) !void {
    if (args.len == 1 and std.mem.eql(u8, args[0], "--help")) return out.writeAll(usage ++
        "\nWeights: PREFIX.weight (BF16 or F8_E4M3), plus PREFIX.scale (F8_E8M0/U8) for FP8.\n" ++
        "Defaults: --model-family deepseek_v41_engram --chunk-rows 8192; threads: CPU count, up to 64.\n" ++
        "The existing output is replaced on success. Rounding follows the NumPy/Accelerate reference.\n");
    const opt = try Options.parse(args);
    const layout = try pack(a, io, opt);
    try out.print("{s}: {d} × {d}, {s} bpw (HPLE0001)\n", .{ opt.output, layout.rows, layout.dim, opt.rate.text() });
}

fn pack(a: Allocator, io: Io, opt: Options) !source.Layout {
    const cwd = Io.Dir.cwd();
    const file = try cwd.openFile(io, opt.input, .{ .allow_directory = false });
    defer file.close(io);
    const layout = try source.read(a, io, file, opt.tensor);

    // Prevent accidental replacement through an alias such as ./input.
    if (cwd.statFile(io, opt.output, .{})) |dest_stat| {
        const input_stat = try file.stat(io);
        if (dest_stat.inode == input_stat.inode and dest_stat.size == input_stat.size and
            dest_stat.mtime.nanoseconds == input_stat.mtime.nanoseconds) return error.OutputIsInput;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    const blocks = layout.dim / block_size;
    const code_bytes = blocks * opt.rate.codeBytes();
    const stride = code_bytes + blocks * 2;
    const weight_stride = std.math.mul(usize, layout.dim, if (layout.dtype == .bf16) 2 else 1) catch return error.RowTooWide;
    const scale_stride = if (layout.scale) |scale| scale.cols else 0;
    const bytes_per_row = try std.math.add(usize, weight_stride, try std.math.add(usize, stride, scale_stride));
    if (bytes_per_row > buffer_budget) return error.RowTooWide;
    // Cap the aggregate staging buffers without depending on file size. For
    // small tables, don't spawn idle threads just because the host has them.
    const requested_chunks = (layout.rows - 1) / opt.chunk_rows + 1;
    const worker_count = @min(opt.threads, requested_chunks, buffer_budget / bytes_per_row);
    const chunk_rows = @min(layout.rows, opt.chunk_rows, buffer_budget / bytes_per_row / worker_count);
    const chunk_count = (layout.rows - 1) / chunk_rows + 1;

    var header_buf: [max_family_len * 6 + 512]u8 = undefined;
    var header: Writer = .fixed(&header_buf);
    var data_offset: usize = 0;
    while (true) {
        header.end = 0;
        try writeHeader(&header, opt, layout, blocks, code_bytes, stride, data_offset);
        const aligned = std.mem.alignForward(usize, 12 + header.end, 64);
        if (aligned == data_offset) break;
        data_offset = aligned;
    }
    const file_size = try std.math.add(u64, data_offset, try std.math.mul(u64, layout.rows, stride));
    if (file_size > std.math.maxInt(i64)) return error.OutputTooLarge;

    var dest = try cwd.createFileAtomic(io, opt.output, .{ .replace = true, .make_path = true });
    defer dest.deinit(io);
    var out_buf: [8192]u8 = undefined;
    var writer = dest.file.writerStreaming(io, &out_buf);
    var prefix: [12]u8 = undefined;
    prefix[0..8].* = "HPLE0001".*;
    std.mem.writeInt(u32, prefix[8..12], @intCast(header.end), .little);
    try writer.interface.writeAll(&prefix);
    try writer.interface.writeAll(header.buffered());
    try writer.interface.splatByteAll(0, data_offset - 12 - header.end);

    const staging = try a.alloc(u8, worker_count * chunk_rows * bytes_per_row);
    defer a.free(staging);
    var slots: [max_threads]Slot = undefined;
    const work = slots[0..worker_count];
    const weight_len = chunk_rows * weight_stride;
    const scale_len = chunk_rows * scale_stride;
    for (work, 0..) |*slot, i| {
        const mem = staging[i * chunk_rows * bytes_per_row ..][0 .. chunk_rows * bytes_per_row];
        slot.* = .{ .weight = mem[0..weight_len], .scale = mem[weight_len..][0..scale_len], .output = mem[weight_len + scale_len ..] };
    }
    var job: Job = .{
        .io = io,
        .file = file,
        .layout = layout,
        .rate = opt.rate,
        .chunk_rows = chunk_rows,
        .chunk_count = chunk_count,
        .worker_count = worker_count,
        .blocks = blocks,
        .code_bytes = code_bytes,
        .stride = stride,
        .weight_stride = weight_stride,
        // Match NumPy's singleton GEMV dispatch using the requested chunk
        // geometry, independent of how the bounded staging is scheduled.
        .gemv_start = if (blocks != 1) layout.rows else if (opt.chunk_rows == 1) 0 else if ((layout.rows - 1) % opt.chunk_rows == 0) layout.rows - 1 else layout.rows,
    };
    try job.run(work, &writer.interface);
    try writer.interface.flush();
    try dest.replace(io);
    return layout;
}

fn writeHeader(w: *Writer, opt: Options, layout: source.Layout, blocks: usize, code_bytes: usize, stride: usize, data_offset: usize) !void {
    try w.writeAll("{\"model_family\":\"");
    // Match json.dumps(ensure_ascii=True), including the DEL byte.
    var parts = std.mem.splitScalar(u8, opt.model_family, 0x7f);
    try std.json.Stringify.encodeJsonStringChars(parts.first(), .{ .escape_unicode = true }, w);
    while (parts.next()) |part| {
        try w.writeAll("\\u007f");
        try std.json.Stringify.encodeJsonStringChars(part, .{ .escape_unicode = true }, w);
    }
    try w.print("\",\"layer_idx\":{d},\"num_rows\":{d},\"dim\":{d},\"block_size\":128,\"n_blocks\":{d},\"bpw\":{s}," ++
        "\"seed\":777,\"code_bytes_per_row\":{d},\"scale_bytes_per_row\":{d},\"row_bytes\":{d},\"data_offset\":{d}}}", .{
        opt.layer, layout.rows, layout.dim, blocks, opt.rate.text(), code_bytes, blocks * 2, stride, data_offset,
    });
}

const Slot = struct {
    weight: []u8,
    scale: []u8,
    output: []u8,
    // Published under the job lock. Output stays owned by the writer until
    // it clears ready, so workers cannot overwrite a buffer mid-write.
    ready: bool = false,
    failure: ?anyerror = null,
};

const Job = struct {
    io: Io,
    file: Io.File,
    layout: source.Layout,
    rate: Rate,
    chunk_rows: usize,
    chunk_count: usize,
    worker_count: usize,
    blocks: usize,
    code_bytes: usize,
    stride: usize,
    weight_stride: usize,
    gemv_start: usize,
    lock: Io.Mutex = .init,
    changed: Io.Condition = .init,
    stopped: bool = false,

    fn rows(self: *const Job, index: usize) usize {
        return @min(self.chunk_rows, self.layout.rows - index * self.chunk_rows);
    }

    fn run(self: *Job, slots: []Slot, out: *Writer) !void {
        if (slots.len == 1) {
            for (0..self.chunk_count) |index| {
                try self.process(&slots[0], index);
                try out.writeAll(slots[0].output[0 .. self.rows(index) * self.stride]);
            }
            return;
        }
        var threads: [max_threads]std.Thread = undefined;
        var started: usize = 0;
        defer {
            self.lock.lockUncancelable(self.io);
            self.stopped = true;
            self.changed.broadcast(self.io);
            self.lock.unlock(self.io);
            for (threads[0..started]) |t| t.join();
        }
        for (slots, 0..) |*slot, i| {
            threads[i] = try std.Thread.spawn(.{ .stack_size = 256 * 1024 }, worker, .{ self, slot, i });
            started += 1;
        }
        for (0..self.chunk_count) |index| {
            const slot = &slots[index % slots.len];
            self.lock.lockUncancelable(self.io);
            while (!slot.ready) self.changed.waitUncancelable(self.io, &self.lock);
            const failure = slot.failure;
            self.lock.unlock(self.io);
            if (failure) |err| return err;
            try out.writeAll(slot.output[0 .. self.rows(index) * self.stride]);
            self.lock.lockUncancelable(self.io);
            slot.ready = false;
            self.changed.broadcast(self.io);
            self.lock.unlock(self.io);
        }
    }

    fn worker(self: *Job, slot: *Slot, first: usize) void {
        var index = first;
        while (index < self.chunk_count) : (index +|= self.worker_count) {
            self.lock.lockUncancelable(self.io);
            while (slot.ready and !self.stopped) self.changed.waitUncancelable(self.io, &self.lock);
            const stopped = self.stopped;
            self.lock.unlock(self.io);
            if (stopped) return;

            const failure: ?anyerror = if (self.process(slot, index)) |_| null else |err| err;
            self.lock.lockUncancelable(self.io);
            slot.failure = failure;
            slot.ready = true;
            self.changed.broadcast(self.io);
            self.lock.unlock(self.io);
            if (failure != null) return;
        }
    }

    fn process(self: *const Job, slot: *Slot, index: usize) !void {
        const r0 = index * self.chunk_rows;
        const n = self.rows(index);
        const w = slot.weight[0 .. n * self.weight_stride];
        try readExact(self.file, self.io, w, self.layout.weight_offset + @as(u64, r0) * self.weight_stride);
        if (self.layout.scale) |scale| {
            const s0 = r0 / scale.row_group;
            const s1 = (r0 + n - 1) / scale.row_group + 1;
            try readExact(self.file, self.io, slot.scale[0 .. (s1 - s0) * scale.cols], scale.offset + @as(u64, s0) * scale.cols);
        }
        switch (self.rate) {
            inline else => |rate| switch (self.layout.dtype) {
                .bf16 => try self.quantizeChunk(rate, false, slot, r0, n),
                .fp8 => try self.quantizeChunk(rate, true, slot, r0, n),
            },
        }
    }

    fn quantizeChunk(self: *const Job, comptime rate: Rate, comptime fp8: bool, slot: *Slot, r0: usize, n: usize) !void {
        const code = comptime rate.codeBytes();
        const scale = if (fp8) self.layout.scale.? else {};
        for (0..n) |row| {
            const raw = slot.weight[row * self.weight_stride ..][0..self.weight_stride];
            const dest = slot.output[row * self.stride ..][0..self.stride];
            const grid = if (fp8) blk: {
                const s = ((r0 + row) / scale.row_group - r0 / scale.row_group) * scale.cols;
                break :blk slot.scale[s..][0..scale.cols];
            } else {};
            for (0..self.blocks) |block| {
                var values: [block_size]f32 = undefined;
                const col = block * block_size;
                if (fp8) {
                    try loadFp8(&values, raw, grid, col, scale.col_group);
                } else {
                    loadBf16(&values, raw[col * 2 ..][0 .. block_size * 2]);
                }
                try quant.encode(rate, &values, dest[block * code ..][0..code], dest[self.code_bytes + block * 2 ..][0..2], if (r0 + row >= self.gemv_start) .gemv else .gemm);
            }
        }
    }
};

fn readExact(file: Io.File, io: Io, dest: []u8, offset: u64) !void {
    if (try file.readPositionalAll(io, dest, offset) != dest.len) return error.TruncatedSafetensors;
}

fn loadBf16(values: *[block_size]f32, raw: *const [block_size * 2]u8) void {
    const U16 = @Vector(8, u16);
    const U32 = @Vector(8, u32);
    inline for (0..block_size / 8) |i| {
        const lanes: U16 = @bitCast(raw[i * 16 ..][0..16].*);
        values[i * 8 ..][0..8].* = @as(@Vector(8, f32), @bitCast(@as(U32, lanes) << @splat(16)));
    }
}

fn loadFp8(values: *[block_size]f32, raw: []const u8, grid: []const u8, col: usize, group: usize) !void {
    // 32 is Flash-1214's group size. The generic path also handles groups
    // that cross the boundary between two HPLE blocks.
    if (group == 32) {
        for (0..4) |i| {
            const exponent = grid[col / 32 + i];
            if (exponent == 255) return error.NonFiniteSourceScale;
            const scale = e8m0[exponent];
            for (values[i * 32 ..][0..32], raw[col + i * 32 ..][0..32]) |*v, b| v.* = e4m3[b] * scale;
        }
        return;
    }
    var start = col;
    var idx = col / group;
    while (start < col + block_size) : (idx += 1) {
        const exponent = grid[idx];
        if (exponent == 255) return error.NonFiniteSourceScale;
        const scale = e8m0[exponent];
        const end = @min((idx + 1) * group, col + block_size);
        for (values[start - col .. end - col], raw[start..end]) |*v, b| v.* = e4m3[b] * scale;
        start = end;
    }
}

const e4m3: [256]f32 = blk: {
    var lut: [256]f32 = undefined;
    for (&lut, 0..) |*v, b| {
        const exp: u32 = @intCast((b >> 3) & 15);
        const mantissa: u32 = @intCast(b & 7);
        const mag: f32 = if (b & 127 == 127) std.math.nan(f32) else if (exp == 0)
            @as(f32, @floatFromInt(mantissa)) * 0x1p-9
        else
            @bitCast(((exp + 120) << 23) | (mantissa << 20));
        v.* = if (b & 128 != 0) -mag else mag;
    }
    break :blk lut;
};

const e8m0: [256]f32 = blk: {
    var lut: [256]f32 = undefined;
    lut[0] = 0x1p-127;
    for (1..255) |b| lut[b] = @bitCast(@as(u32, @intCast(b)) << 23);
    lut[255] = std.math.nan(f32);
    break :blk lut;
};

fn fixture(dir: Io.Dir, name: []const u8, dtype: []const u8, weight: []const u8, rows: usize, dim: usize, scales: ?struct {
    dtype: []const u8,
    data: []const u8,
    rows: usize,
    cols: usize,
}) !void {
    const io = std.testing.io;
    var json_buf: [512]u8 = undefined;
    var json: Writer = .fixed(&json_buf);
    try json.print("{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}", .{
        dtype, rows, dim, weight.len,
    });
    if (scales) |s| try json.print(",\"layers.1.engram.embed.scale\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
        s.dtype, s.rows, s.cols, weight.len, weight.len + s.data.len,
    });
    try json.writeByte('}');
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, json.end, .little);
    const file = try dir.createFile(io, name, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, &prefix);
    try file.writeStreamingAll(io, json.buffered());
    try file.writeStreamingAll(io, weight);
    if (scales) |s| try file.writeStreamingAll(io, s.data);
}

fn testPaths(dir: Io.Dir, input: []const u8, output: []const u8) !struct { input: []u8, output: []u8 } {
    const t = std.testing;
    const root = try dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const ip = try Io.Dir.path.join(t.allocator, &.{ root, input });
    errdefer t.allocator.free(ip);
    return .{ .input = ip, .output = try Io.Dir.path.join(t.allocator, &.{ root, output }) };
}

test "pack-hple: Python five-row impulse golden and CPU row decode at all rates" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fp8: [5 * 256]u8 = @splat(0);
    var bf16: [5 * 256 * 2]u8 = @splat(0);
    for (0..5) |i| {
        fp8[i * 256] = 0x38;
        fp8[i * 256 + 128] = 0xb8;
        std.mem.writeInt(u16, bf16[i * 512 ..][0..2], 0x3f80 + @as(u16, @intCast(i)) * 0x80, .little);
        std.mem.writeInt(u16, bf16[i * 512 + 256 ..][0..2], 0xc000 + @as(u16, @intCast(i)) * 0x80, .little);
    }
    const exponent = [_]u8{ 127, 128, 128, 129, 129, 130, 130, 131, 131, 132 };
    try fixture(tmp.dir, "fp8", "F8_E4M3", &fp8, 5, 256, .{ .dtype = "F8_E8M0", .data = &exponent, .rows = 5, .cols = 2 });
    try fixture(tmp.dir, "u8", "F8_E4M3", &fp8, 5, 256, .{ .dtype = "U8", .data = &exponent, .rows = 5, .cols = 2 });
    try fixture(tmp.dir, "bf16", "BF16", &bf16, 5, 256, null);

    const order = [_]i64{ 4, 0, 3, 1, 2 };
    inline for (.{
        .{ Rate.two, "2.0", 32, 3, 0, 2, 1.5104 },
        .{ Rate.two_half, "2.5", 43, 4, 1, 0, 1.0196 },
        .{ Rate.three, "3.0", 48, 5, 2, 3, 0.7560 },
        .{ Rate.four, "4.0", 64, 11, 4, 4, 0.9423 },
    }) |row| {
        const rate, const bpw, const n, const upper, const lower, const width, const c = row;
        const stride = 2 * n + 4;
        var expected: [256 + 5 * stride]u8 = @splat(0);
        const header = std.fmt.comptimePrint("{{\"model_family\":\"deepseek_v41_engram\",\"layer_idx\":1,\"num_rows\":5,\"dim\":256," ++
            "\"block_size\":128,\"n_blocks\":2,\"bpw\":{s},\"seed\":777,\"code_bytes_per_row\":{d}," ++
            "\"scale_bytes_per_row\":4,\"row_bytes\":{d},\"data_offset\":256}}", .{ bpw, 2 * n, stride });
        expected[0..8].* = "HPLE0001".*;
        std.mem.writeInt(u32, expected[8..12], header.len, .little);
        @memcpy(expected[12..][0..header.len], header);
        const sqrt128 = @sqrt(@as(f64, 128));
        var expected_values: [5][2]f32 = undefined;
        for (0..5) |i| {
            const payload = expected[256 + i * stride ..][0..stride];
            if (width == 0) {
                @memset(payload[0..42], 172);
                payload[42] = 28;
                @memset(payload[43..85], 43);
                payload[85] = 7;
            } else {
                for (0..n * 8) |bit| {
                    const shift: u3 = @intCast(bit % width);
                    const pos: u3 = @intCast(bit % 8);
                    payload[bit / 8] |= ((@as(u8, upper) >> shift) & 1) << pos;
                    payload[n + bit / 8] |= ((@as(u8, lower) >> shift) & 1) << pos;
                }
            }
            const magnitude: f64 = @floatFromInt(@as(u32, 1) << @intCast(i));
            const gain_a: f16 = @floatCast(magnitude / (sqrt128 * c));
            const gain_b: f16 = @floatCast(magnitude * 2 / (sqrt128 * c));
            std.mem.writeInt(u16, payload[2 * n ..][0..2], @bitCast(gain_a), .little);
            std.mem.writeInt(u16, payload[2 * n + 2 ..][0..2], @bitCast(gain_b), .little);
            expected_values[i] = .{ @floatCast(@as(f64, gain_a) * (sqrt128 * c)), @floatCast(@as(f64, gain_b) * (-sqrt128 * c)) };
        }
        for ([_][]const u8{ "fp8", "u8", "bf16" }) |name| {
            const paths = try testPaths(tmp.dir, name, "out.hple");
            defer t.allocator.free(paths.input);
            defer t.allocator.free(paths.output);
            for ([_]usize{ 1, 3 }) |threads| {
                _ = try pack(t.allocator, t.io, .{
                    .input = paths.input,
                    .output = paths.output,
                    .tensor = "layers.1.engram.embed",
                    .layer = 1,
                    .rate = rate,
                    .threads = threads,
                    .chunk_rows = 2,
                });
                const bytes = try tmp.dir.readFileAlloc(t.io, "out.hple", t.allocator, .limited(expected.len + 1));
                defer t.allocator.free(bytes);
                try t.expectEqualSlices(u8, &expected, bytes);
            }
            var table = try @import("hple.zig").RowTable.open(t.allocator, t.io, paths.output);
            defer table.deinit();
            var decoded: [5 * 256]f32 = undefined;
            try table.decodeRows(&order, &decoded);
            for (order, 0..) |id, i| {
                const reference = expected_values[@intCast(id)];
                for (decoded[i * 256 ..][0..256], 0..) |v, j| switch (j) {
                    0 => try t.expectApproxEqRel(reference[0], v, 2e-6),
                    128 => try t.expectApproxEqRel(reference[1], v, 2e-6),
                    else => try t.expectApproxEqAbs(@as(f32, 0), v, 1e-6),
                };
            }
        }
    }
}

test "pack-hple: singleton reference tail uses GEMV rounding independent of worker count" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var bf16: [3 * 128 * 2]u8 = @splat(0);
    for (0..3) |r| {
        std.mem.writeInt(u16, bf16[r * 256 ..][0..2], 0x40a0, .little);
        std.mem.writeInt(u16, bf16[r * 256 + 2 ..][0..2], 0x40a0, .little);
    }
    try fixture(tmp.dir, "bf16", "BF16", &bf16, 3, 128, null);
    const paths = try testPaths(tmp.dir, "bf16", "out.hple");
    defer t.allocator.free(paths.input);
    defer t.allocator.free(paths.output);
    var first: ?[]u8 = null;
    defer if (first) |buf| t.allocator.free(buf);
    for ([_]usize{ 1, 2 }) |threads| {
        _ = try pack(t.allocator, t.io, .{
            .input = paths.input,
            .output = paths.output,
            .tensor = "layers.1.engram.embed",
            .layer = 1,
            .rate = .two,
            .threads = threads,
            .chunk_rows = 2,
        });
        const bytes = try tmp.dir.readFileAlloc(t.io, "out.hple", t.allocator, .limited(1024));
        if (first) |expected| {
            defer t.allocator.free(bytes);
            try t.expectEqualSlices(u8, expected, bytes);
        } else first = bytes;
    }
    const rows = first.?[256..];
    try t.expectEqualSlices(u8, &@as([32]u8, @splat(0xbb)), rows[0..32]);
    try t.expectEqualSlices(u8, &@as([32]u8, @splat(0x77)), rows[68..100]);
    try t.expectEqualSlices(u8, &.{ 0x4c, 0x38 }, rows[100..102]);
}

test "pack-hple: grouped scales span chunks and blocks, worker error preserves destination" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dim = 384;
    const rows = 6;
    var fp8: [rows * dim]u8 = @splat(0);
    var bf16: [rows * dim * 2]u8 = @splat(0);
    var exponent: [3 * 4]u8 = undefined;
    for (&exponent, 0..) |*e, i| e.* = @intCast(122 + i);
    for (0..rows) |r| {
        // Nonconstant codes, 2×96 scale groups cross 3-row chunks and the
        // 128-column HPLE block boundary. Powers of two match BF16 exactly.
        for (0..dim) |col| {
            if ((col + r) % 7 != 0) continue;
            fp8[r * dim + col] = if (col % 2 == 0) 0x38 else 0xb8;
            const e: u16 = exponent[(r / 2) * 4 + col / 96];
            std.mem.writeInt(u16, bf16[2 * (r * dim + col) ..][0..2], (e << 7) | (if (col % 2 == 0) @as(u16, 0) else 0x8000), .little);
        }
    }
    try fixture(tmp.dir, "fp8", "F8_E4M3", &fp8, rows, dim, .{ .dtype = "F8_E8M0", .data = &exponent, .rows = 3, .cols = 4 });
    try fixture(tmp.dir, "bf16", "BF16", &bf16, rows, dim, null);
    const paths = try testPaths(tmp.dir, "fp8", "out.hple");
    defer t.allocator.free(paths.input);
    defer t.allocator.free(paths.output);
    const bf16_paths = try testPaths(tmp.dir, "bf16", "out.hple");
    defer t.allocator.free(bf16_paths.input);
    defer t.allocator.free(bf16_paths.output);
    var opt: Options = .{
        .input = paths.input,
        .output = paths.output,
        .tensor = "layers.1.engram.embed",
        .layer = 14,
        .rate = .three,
        .threads = 2,
        .chunk_rows = 3,
        .model_family = "custom\"\n\x7f💾",
    };
    _ = try pack(t.allocator, t.io, opt);
    const expected = try tmp.dir.readFileAlloc(t.io, "out.hple", t.allocator, .limited(4096));
    defer t.allocator.free(expected);
    try t.expect(std.mem.indexOf(u8, expected, "\"model_family\":\"custom\\\"\\n\\u007f\\ud83d\\udcbe\"") != null);
    opt.input = bf16_paths.input;
    opt.threads = 1;
    _ = try pack(t.allocator, t.io, opt);
    opt.input = paths.input;
    opt.threads = 2;
    exponent[11] = 255;
    try fixture(tmp.dir, "fp8", "F8_E4M3", &fp8, rows, dim, .{ .dtype = "U8", .data = &exponent, .rows = 3, .cols = 4 });
    try t.expectError(error.NonFiniteSourceScale, pack(t.allocator, t.io, opt));
    exponent[11] = 127;
    fp8[0] = 0xff;
    try fixture(tmp.dir, "fp8", "F8_E4M3", &fp8, rows, dim, .{ .dtype = "F8_E8M0", .data = &exponent, .rows = 3, .cols = 4 });
    try t.expectError(error.NonFiniteInput, pack(t.allocator, t.io, opt));
    opt.input = bf16_paths.input;
    std.mem.writeInt(u16, bf16[0..2], 0x7f80, .little);
    try fixture(tmp.dir, "bf16", "BF16", &bf16, rows, dim, null);
    try t.expectError(error.NonFiniteInput, pack(t.allocator, t.io, opt));
    const preserved = try tmp.dir.readFileAlloc(t.io, "out.hple", t.allocator, .limited(4096));
    defer t.allocator.free(preserved);
    try t.expectEqualSlices(u8, expected, preserved);
}

test "pack-hple: parses required CLI flags and rejects invalid values" {
    const t = std.testing;
    const required = [_][:0]const u8{ "--input", "source", "--output", "dest", "--tensor", "prefix", "--layer", "0", "--bpw", "2.5" };
    const parsed = try Options.parse(&(required ++ [_][:0]const u8{ "--chunk-rows", "1", "--threads", "2" }));
    try t.expectEqual(Rate.two_half, parsed.rate);
    try t.expectEqual(@as(usize, 2), parsed.threads);
    try t.expectError(error.InvalidArguments, Options.parse(required[0..8]));
    try t.expectError(error.InvalidArguments, Options.parse(&(required ++ [_][:0]const u8{ "--threads", "0" })));
    try t.expectError(error.InvalidArguments, Options.parse(&(required ++ [_][:0]const u8{ "--layer", "2" })));
}

comptime {
    if (@import("builtin").cpu.arch.endian() != .little) @compileError("pack-hple requires little-endian BF16 loads");
}
