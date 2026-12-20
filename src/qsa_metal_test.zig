const std = @import("std");
const metal = @import("metal.zig");
const qwen4 = @import("qwen4_metal.zig");

const heads = 16;
const kv_heads = 2;
const width = 256;
const rotary = 64;
const q_stride = heads * width * @sizeOf(u16);
const kv_stride = kv_heads * width * @sizeOf(u16);
const raw_stride = 2 * (q_stride + kv_stride);

const Slab = struct {
    query: metal.Buffer,
    keys: metal.Buffer,
    values: metal.Buffer,
    context: metal.Buffer,

    fn deinit(self: Slab) void {
        self.query.deinit();
        self.keys.deinit();
        self.values.deinit();
        self.context.deinit();
    }
};

fn bindingAt(buffer: metal.Buffer, offset: usize) metal.Binding {
    return .{ .buffer = buffer, .offset = offset };
}

fn dispatch(enc: metal.Encoder, pipe: metal.Pipeline, bindings: []const metal.Binding, params: []const u32, cols: usize, rows: usize, threads: usize) void {
    enc.setPipeline(pipe);
    for (bindings, 0..) |b, i| enc.setBuffer(i, b);
    enc.setBytes(bindings.len, std.mem.sliceAsBytes(params));
    enc.dispatchGroups(.{ .width = cols, .height = rows }, .{ .width = threads });
}

fn prepareRows(enc: metal.Encoder, prepare: metal.Pipeline, raw: metal.Buffer, q_norm: metal.Buffer, k_norm: metal.Buffer, rope: metal.Buffer, slab: Slab, position: u32, row: usize, rows: usize, bits: u32) [8]u32 {
    const params = [8]u32{ heads, kv_heads, width, rotary, position, @bitCast(@as(f32, @floatFromInt(position))), @bitCast(@as(f32, 1e-6)), bits };
    const qg: metal.Binding = .{ .buffer = raw, .offset = row * raw_stride };
    const k: metal.Binding = .{ .buffer = raw, .offset = qg.offset + 2 * q_stride };
    const v: metal.Binding = .{ .buffer = raw, .offset = k.offset + kv_stride };
    const q: metal.Binding = .{ .buffer = slab.query, .offset = row * q_stride };
    dispatch(enc, prepare, &.{ qg, k, v, q_norm.binding(), k_norm.binding(), rope.binding(), q, slab.keys.binding(), slab.values.binding() }, &params, heads + kv_heads, rows, 32);
    return params;
}

fn encode(enc: metal.Encoder, prepare: metal.Pipeline, attend: metal.Pipeline, raw: metal.Buffer, q_norm: metal.Buffer, k_norm: metal.Buffer, rope: metal.Buffer, slab: Slab, position: u32, row: usize, rows: usize, bits: u32) void {
    const params = prepareRows(enc, prepare, raw, q_norm, k_norm, rope, slab, position, row, rows, bits);
    dispatch(enc, attend, &.{ bindingAt(raw, row * raw_stride), bindingAt(slab.query, row * q_stride), slab.keys.binding(), slab.values.binding(), bindingAt(slab.context, row * q_stride) }, &params, heads, rows, 128);
}

const SplitKernels = struct {
    scan: metal.Pipeline,
    combine: metal.Pipeline,

    fn init(lib: metal.Library, device: metal.Device) !SplitKernels {
        const scan = try lib.pipeline(device, "qwen4_qsa_split");
        errdefer scan.deinit();
        return .{ .scan = scan, .combine = try lib.pipeline(device, "qwen4_qsa_split_combine") };
    }

    fn deinit(self: SplitKernels) void {
        self.scan.deinit();
        self.combine.deinit();
    }

    fn encode(self: SplitKernels, enc: metal.Encoder, params: [8]u32, splits: u32, raw: metal.Binding, q: metal.Binding, k: metal.Binding, v: metal.Binding, scratch: metal.Binding, out: metal.Binding) void {
        const split_params = params ++ [1]u32{splits};
        dispatch(enc, self.scan, &.{ q, k, v, scratch }, &split_params, params[0], splits, 128);
        enc.synchronize();
        dispatch(enc, self.combine, &.{ raw, scratch, out }, &split_params, params[0], 1, 128);
    }
};

fn allocSplitScratch(device: metal.Device, n_heads: usize, splits: usize) !metal.Buffer {
    return device.newBuffer(n_heads * splits * (width + 2) * @sizeOf(f32));
}

fn allocSlab(device: metal.Device, rows: usize, capacity: usize, stride: usize) !Slab {
    const query = try device.newBuffer(rows * q_stride);
    errdefer query.deinit();
    const keys = try device.newBuffer(capacity * stride);
    errdefer keys.deinit();
    const values = try device.newBuffer(capacity * stride);
    errdefer values.deinit();
    return .{ .query = query, .keys = keys, .values = values, .context = try device.newBuffer(rows * q_stride) };
}

fn fp32(bf16: u16) f32 {
    return @bitCast(@as(u32, bf16) << 16);
}

test "qsa flash slabs cover partial tiles and positions 0 through 2048" {
    for ([_][2]usize{ .{ 0, 1 }, .{ 29, 7 }, .{ 507, 11 }, .{ 512, 1 }, .{ 513, 15 }, .{ 1793, 256 } }) |shape| {
        try compareSlab(shape[0], shape[1], 16);
    }
}

test "qsa Q8 and Q4 use the same causal cache for batched and reference decode" {
    try compareSlab(507, 37, 8);
    try compareSlab(2038, 11, 4);
}

fn compareSlab(start: usize, rows: usize, bits: u32) !void {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const prepare = try lib.pipeline(device, "qwen4_qsa_prepare");
    defer prepare.deinit();
    const attend = try lib.pipeline(device, "qwen4_qsa_online");
    defer attend.deinit();
    const tiled = try lib.pipeline(device, "qwen4_qsa_prefill");
    defer tiled.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();

    const capacity = start + rows + 1;
    const stride = if (bits == 16) kv_stride else kv_heads * (width / 16 + width * bits / 8);
    const raw = try device.newBuffer(rows * raw_stride);
    defer raw.deinit();
    const q_norm = try device.newBuffer(width * @sizeOf(u16));
    defer q_norm.deinit();
    const k_norm = try device.newBuffer(width * @sizeOf(u16));
    defer k_norm.deinit();
    const rope = try device.newBuffer(rotary / 2 * @sizeOf(f32));
    defer rope.deinit();
    var prng = std.Random.DefaultPrng.init(2897);
    const random = prng.random();
    for ([_]metal.Buffer{ raw, q_norm, k_norm }) |buf| {
        for (std.mem.bytesAsSlice(u16, buf.contents())) |*x| x.* = 0x3e00 | (random.int(u16) & 0x80ff);
    }
    for (std.mem.bytesAsSlice(f32, rope.contents())) |*x| x.* = random.float(f32);

    const flash = try allocSlab(device, rows, capacity, stride);
    defer flash.deinit();
    const reference = try allocSlab(device, rows, capacity, stride);
    defer reference.deinit();
    for ([_]metal.Buffer{ flash.keys, flash.values }, [_]metal.Buffer{ reference.keys, reference.values }) |source, target| {
        const kv = std.mem.bytesAsSlice(u16, source.contents());
        @memset(kv, 0x7fc0); // Poison all future positions, including quantized scales.
        if (bits == 16) {
            for (kv[0 .. start * stride / 2]) |*x| x.* = 0x3e00 | (random.int(u16) & 0x80ff);
        } else {
            // Valid packed cache data before this slab, with independent head
            // and channel-group scales and both positive/negative codes.
            const head_bytes = stride / kv_heads;
            for (0..start * kv_heads) |i| {
                const head = source.contents()[i * head_bytes ..][0..head_bytes];
                for (std.mem.bytesAsSlice(u16, head[0 .. width / 16])) |*scale|
                    scale.* = (if (bits == 8) @as(u16, 0x3b00) else @as(u16, 0x3c80)) | (random.int(u16) & 0x007f);
                random.bytes(head[width / 16 ..]);
            }
        }
        @memcpy(target.contents(), source.contents());
    }

    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    const use_tiled = bits == 16 and rows >= 8 and start >= 512;
    if (use_tiled) {
        const params = prepareRows(enc, prepare, raw, q_norm, k_norm, rope, flash, @intCast(start), 0, rows, bits);
        dispatch(enc, tiled, &.{ raw.binding(), flash.query.binding(), flash.keys.binding(), flash.values.binding(), flash.context.binding() }, &(params ++ [1]u32{@intCast(rows)}), heads, (rows + 7) / 8, 128);
    } else {
        encode(enc, prepare, attend, raw, q_norm, k_norm, rope, flash, @intCast(start), 0, rows, bits);
    }
    for (0..rows) |row|
        encode(enc, prepare, attend, raw, q_norm, k_norm, rope, reference, @intCast(start + row), row, 1, bits);
    enc.end();
    _ = try cmd.submitAndWait();
    try std.testing.expectEqualSlices(u8, reference.query.contents(), flash.query.contents());
    try std.testing.expectEqualSlices(u8, reference.keys.contents(), flash.keys.contents());
    try std.testing.expectEqualSlices(u8, reference.values.contents(), flash.values.contents());
    var max_abs: f32 = 0;
    for (std.mem.bytesAsSlice(u16, reference.context.contents()), std.mem.bytesAsSlice(u16, flash.context.contents())) |want, got| {
        if (!use_tiled) try std.testing.expectEqual(want, got);
        const abs = @abs(fp32(want) - fp32(got));
        try std.testing.expect(std.math.isFinite(abs));
        max_abs = @max(max_abs, abs);
    }
    if (std.c.getenv("ZORD_REPORT_ATTN_ERROR") != null)
        std.debug.print("QSA KV{d}, start {d}, rows {d}: max_abs={d:.8}\n", .{ bits, start, rows, max_abs });
    try std.testing.expect(max_abs < 1e-3);
}

fn cacheHeadBytes(bits: u32) usize {
    return if (bits == 16) width * @sizeOf(u16) else width / 16 + width * bits / 8;
}

fn bf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

fn writeFixtureHead(comptime bits: u32, row: []u8, key: bool, token: usize, position: usize, kh: usize) void {
    for (0..width / 32) |group| {
        const scale: f32 = if (key)
            @as(f32, @floatFromInt(4 + group + kh)) / 32
        else
            @as(f32, @floatFromInt(132 + group % 4 * 22 + kh * 7)) / 131072;
        if (bits != 16) std.mem.writeInt(u16, row[group * 2 ..][0..2], bf16Bits(scale / (if (bits == 8) @as(f32, 4) else 1)), .little);
        for (0..32) |channel| {
            const j = group * 32 + channel;
            const code: i32 = if (key) blk: {
                // Three competing peaks at the start, middle and final valid
                // token. Group-dependent offsets make their maxima unequal.
                const magnitude: i32 = if (token == 0)
                    6 - @as(i32, @intFromBool(group == 0))
                else if (token == position / 2)
                    6 - @as(i32, @intFromBool(group == 2 + kh))
                else if (token == position)
                    6 - @as(i32, @intFromBool(group == 7))
                else if ((token + 13 * kh) % 211 == 0)
                    4
                else
                    @as(i32, @intCast((token * 5 + token / 19 + kh) % 7)) - 5;
                break :blk if ((j + kh) % 2 == 0) magnitude else -magnitude;
            } else blk: {
                const magnitude: i32 = @intCast(1 + (token * 3 + token / 13 + (j % 3) * 2 + kh * 4) % 7);
                break :blk if ((j / 3 + kh) % 2 == 0) magnitude else -magnitude;
            };
            if (bits == 16) {
                std.mem.writeInt(u16, row[j * 2 ..][0..2], bf16Bits(scale * @as(f32, @floatFromInt(code))), .little);
            } else if (bits == 8) {
                const low: i32 = @intCast((token + j + kh) % 4);
                row[width / 16 + j] = @bitCast(@as(i8, @intCast(code * 4 + low)));
            } else {
                const nibble: u8 = @intCast(code + 8);
                const slot = &row[width / 16 + j / 2];
                if (j % 2 == 0) slot.* = nibble else slot.* |= nibble << 4;
            }
        }
    }
}

fn loadCache(comptime bits: u32, row: []const u8, j: usize) f32 {
    if (bits == 16) return fp32(std.mem.readInt(u16, row[j * 2 ..][0..2], .little));
    const codes = row[width / 16 ..];
    const code: i32 = if (bits == 8)
        @as(i8, @bitCast(codes[j]))
    else
        @as(i32, (codes[j / 2] >> @as(u3, @intCast(j % 2 * 4))) & 0xf) - 8;
    const scale = fp32(std.mem.readInt(u16, row[(j / 32) * 2 ..][0..2], .little));
    // Dequantized values enter the attention as BF16, just like unpacked KV.
    return fp32(bf16Bits(scale * @as(f32, @floatFromInt(code))));
}

fn splitCpuReference(comptime bits: u32, query: []const u16, raw: []const u16, keys: []const u8, values: []const u8, weights: []f32, out: []f32) void {
    const head_bytes = cacheHeadBytes(bits);
    for (0..heads) |h| {
        const kh = h / (heads / kv_heads);
        const q = query[h * width ..][0..width];
        var highest = -std.math.inf(f32);
        for (weights, 0..) |*score, token| {
            const key = keys[(token * kv_heads + kh) * head_bytes ..][0..head_bytes];
            var dot: f32 = 0;
            for (q, 0..) |x, j| dot += fp32(x) * loadCache(bits, key, j);
            score.* = dot / @sqrt(@as(f32, width));
            highest = @max(highest, score.*);
        }
        // Independent, full causal softmax, without split boundaries or any
        // online rescaling. Keep context and gate multiplication in FP32.
        var sum: f32 = 0;
        var context: [width]f32 = @splat(0);
        for (weights, 0..) |score, token| {
            const weight = @exp(score - highest);
            sum += weight;
            const value = values[(token * kv_heads + kh) * head_bytes ..][0..head_bytes];
            for (&context, 0..) |*acc, j| acc.* += weight * loadCache(bits, value, j);
        }
        const gate = raw[(2 * h + 1) * width ..][0..width];
        for (out[h * width ..][0..width], context, gate) |*dst, x, g|
            dst.* = (x / sum) / (1 + @exp(-fp32(g)));
    }
}

test "qsa Split-K agrees with GPU online BF16 and independent FP32 softmax for all cache formats" {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const split = try SplitKernels.init(lib, device);
    defer split.deinit();
    const online = try lib.pipeline(device, "qwen4_qsa_online");
    defer online.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();

    inline for (.{ 16, 8, 4 }) |bits| {
        for ([_]u32{ 511, 512, 513, 2048, 4096, 14611 }, [_]u32{ 4, 4, 4, 9, 17, 58 }) |position, expected_splits| {
            // Deliberately invoke the Split-K kernels once below the host
            // crossover. At and above it use the production split count.
            const splits = if (position == 511) expected_splits else qwen4.qsaDecodeSplits(position);
            try std.testing.expectEqual(expected_splits, splits);
            try compareSplit(device, queue, split, online, bits, position, splits);
        }
    }
}

fn compareSplit(device: metal.Device, queue: metal.Queue, split: SplitKernels, online: metal.Pipeline, comptime bits: u32, position: u32, splits: u32) !void {
    const head_bytes = cacheHeadBytes(bits);
    const length: usize = position + 1;
    const cache_bytes = (length + 32) * kv_heads * head_bytes;
    const keys = try device.newBuffer(cache_bytes);
    defer keys.deinit();
    const values = try device.newBuffer(cache_bytes);
    defer values.deinit();
    const query = try device.newBuffer(q_stride);
    defer query.deinit();
    const raw = try device.newBuffer(raw_stride);
    defer raw.deinit();
    const scratch = try allocSplitScratch(device, heads, splits);
    defer scratch.deinit();
    const out = try device.newBuffer(query.length);
    defer out.deinit();
    const reference = try device.newBuffer(query.length);
    defer reference.deinit();

    const q = std.mem.bytesAsSlice(u16, query.contents());
    const qg = std.mem.bytesAsSlice(u16, raw.contents());
    @memset(qg, 0x7fc0); // Raw Q is not the normalized query or the gate.
    for (0..heads) |h| for (0..width) |j| {
        const mag: f32 = if (h % 2 == 0 or j / 32 % 2 == 0) 1 else 0.75;
        q[h * width + j] = bf16Bits(if ((j + h / (heads / kv_heads)) % 2 == 0) mag else -mag);
        qg[(2 * h + 1) * width + j] = bf16Bits(@as(f32, @floatFromInt(@as(i32, @intCast((j + 3 * h) % 9)) - 4)) / 4);
    };
    // Pad the partial tile with NaN, including the BF16 scales in packed
    // cache formats. A finite result still has to include the final live row.
    const key_bytes = keys.contents();
    const value_bytes = values.contents();
    @memset(std.mem.bytesAsSlice(u16, key_bytes), 0x7fc0);
    @memset(std.mem.bytesAsSlice(u16, value_bytes), 0x7fc0);
    for (0..length) |token| for (0..kv_heads) |kh| {
        const offset = (token * kv_heads + kh) * head_bytes;
        writeFixtureHead(bits, key_bytes[offset..][0..head_bytes], true, token, position, kh);
        writeFixtureHead(bits, value_bytes[offset..][0..head_bytes], false, token, position, kh);
    };
    @memset(std.mem.bytesAsSlice(u32, scratch.contents()), 0x7fc00000);
    for ([_]metal.Buffer{ out, reference }) |buf| @memset(std.mem.bytesAsSlice(u16, buf.contents()), 0x7fc0);

    const params = [8]u32{ heads, kv_heads, width, rotary, position, 0, 0, bits };
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    split.encode(enc, params, splits, raw.binding(), query.binding(), keys.binding(), values.binding(), scratch.binding(), out.binding());
    dispatch(enc, online, &.{ raw.binding(), query.binding(), keys.binding(), values.binding(), reference.binding() }, &params, heads, 1, 128);
    enc.end();
    _ = try cmd.submitAndWait();

    var cpu: [heads * width]f32 = undefined;
    const weights = try std.testing.allocator.alloc(f32, length);
    defer std.testing.allocator.free(weights);
    splitCpuReference(bits, q, qg, key_bytes, value_bytes, weights, &cpu);
    const actual = std.mem.bytesAsSlice(u16, out.contents());
    const want = std.mem.bytesAsSlice(u16, reference.contents());
    var max_abs: f32 = 0;
    for (actual, cpu) |got, expected| {
        const abs = @abs(fp32(got) - expected);
        try std.testing.expect(std.math.isFinite(abs));
        max_abs = @max(max_abs, abs);
    }
    if (!std.mem.eql(u16, actual, want) or max_abs > 1e-4 or std.c.getenv("ZORD_REPORT_ATTN_ERROR") != null)
        std.debug.print("QSA Split-K KV{d}, position {d}, splits {d}: max CPU abs={d:.8}\n", .{ bits, position, splits, max_abs });
    try std.testing.expect(max_abs <= 1e-4);
    try std.testing.expectEqualSlices(u16, want, actual);
}

test "qsa tiled and Split-K kernels mask partial tiles at the 1M context limit" {
    // Opt in: the synthetic BF16 K/V backing buffer is 512 MiB.
    if (std.c.getenv("ZORD_QSA_1M") == null) return error.SkipZigTest;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const tiled = try lib.pipeline(device, "qwen4_qsa_prefill");
    defer tiled.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const split = try SplitKernels.init(lib, device);
    defer split.deinit();
    const length = @import("qwen4_config.zig").max_context;
    const rows = 11;
    const splits = qwen4.qsaDecodeSplits(length - 1);
    try std.testing.expectEqual(@as(u32, 64), splits);
    try std.testing.expectEqual(@as(u32, qwen4.qsa_decode_max_splits), splits);
    const scratch = try allocSplitScratch(device, 1, splits);
    defer scratch.deinit();
    const split_out = try device.newBuffer(2 * width * @sizeOf(u16));
    defer split_out.deinit();
    @memset(std.mem.bytesAsSlice(u32, scratch.contents()), 0x7fc00000);
    @memset(std.mem.bytesAsSlice(u16, split_out.contents()), 0x7fc0);
    const kv = try device.newBuffer(length * width * @sizeOf(u16));
    defer kv.deinit();
    const q = try device.newBuffer(rows * width * @sizeOf(u16));
    defer q.deinit();
    const qg = try device.newBuffer(rows * 4 * width * @sizeOf(u16));
    defer qg.deinit();
    const out = try device.newBuffer(q.length);
    defer out.deinit();
    @memset(q.contents(), 0);
    @memset(qg.contents(), 0);
    @memset(kv.contents(), 0);
    const data = std.mem.bytesAsSlice(u16, kv.contents());
    // Zero Q makes all scores zero. With a zero gate, these two spikes in V
    // contribute exactly 0.5 and 1.0 respectively after BF16 rounding.
    data[(length - rows + 2) * width] = 0x4980; // 2^20
    data[(length - 1) * width] = 0x4a00; // 2^21
    const params = [_]u32{ 1, 1, width, rotary, length - rows, 0, 0, 16, rows };
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    dispatch(enc, tiled, &.{ qg.binding(), q.binding(), kv.binding(), kv.binding(), out.binding() }, &params, 1, 2, 128);
    for ([_]u32{ length - 2, length - 1 }, 0..) |position, i| {
        const single = [8]u32{ 1, 1, width, rotary, position, 0, 0, 16 };
        split.encode(enc, single, splits, qg.binding(), q.binding(), kv.binding(), kv.binding(), scratch.binding(), bindingAt(split_out, i * width * @sizeOf(u16)));
    }
    enc.end();
    _ = try cmd.submitAndWait();
    for (std.mem.bytesAsSlice(u16, out.contents()), 0..) |got, i| {
        const want: f32 = if (i % width != 0 or i / width < 2) 0 else if (i / width < rows - 1) 0.5 else 1.5;
        try std.testing.expectEqual(want, fp32(got));
    }
    for (std.mem.bytesAsSlice(u16, split_out.contents()), 0..) |got, i| {
        const want: f32 = if (i % width != 0) 0 else if (i < width) 0.5 else 1.5;
        try std.testing.expectEqual(want, fp32(got));
    }
}

test "Metal visual M-RoPE selects each axis without changing physical KV addressing" {
    const t = std.testing;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const scalar = try lib.pipeline(device, "qwen4_qsa_prepare");
    defer scalar.deinit();
    const axial = try lib.pipeline(device, "qwen4_qsa_prepare_mrope64");
    defer axial.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const raw = try device.newBuffer(raw_stride);
    defer raw.deinit();
    const norm = try device.newBuffer(width * @sizeOf(u16));
    defer norm.deinit();
    const rope = try device.newBuffer(rotary / 2 * @sizeOf(f32));
    defer rope.deinit();
    const positions = try device.newBuffer(3 * @sizeOf(f32));
    defer positions.deinit();
    const physical = 3;
    const capacity = 6;
    const stride = q_stride + 2 * capacity * kv_stride;
    const output = try device.newBuffer(4 * stride);
    defer output.deinit();
    const coords = [_]f32{ 5, 12, 27 };
    @memcpy(positions.contents(), std.mem.asBytes(&coords));
    var prng = std.Random.DefaultPrng.init(2897);
    const rng = prng.random();
    for (std.mem.bytesAsSlice(u16, raw.contents())) |*x| x.* = 0x3e00 | (rng.int(u16) & 0x80ff);
    @memset(norm.contents(), 0);
    for (std.mem.bytesAsSlice(f32, rope.contents())) |*x| x.* = rng.float(f32);
    @memset(output.contents(), 0xfe);
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    for (0..4) |i| {
        const params = [8]u32{ heads, kv_heads, width, rotary, physical, @bitCast(if (i < 3) coords[i] else @as(f32, -1)), @bitCast(@as(f32, 1e-6)), 16 };
        const bindings = [_]metal.Binding{
            raw.binding(),                 bindingAt(raw, 2 * q_stride),             bindingAt(raw, 2 * q_stride + kv_stride),
            norm.binding(),                norm.binding(),                           rope.binding(),
            bindingAt(output, i * stride), bindingAt(output, i * stride + q_stride), bindingAt(output, i * stride + q_stride + capacity * kv_stride),
        };
        if (i < 3) {
            dispatch(enc, scalar, &bindings, &params, heads + kv_heads, 1, 32);
        } else {
            dispatch(enc, axial, &(bindings ++ [1]metal.Binding{positions.binding()}), &params, heads + kv_heads, 1, 32);
        }
    }
    enc.end();
    _ = try cmd.submitAndWait();
    const bytes = output.contents();
    const result = bytes[3 * stride ..][0..stride];
    for (0..heads) |h| for (0..width) |j| {
        const axis = if (j < rotary) j % (rotary / 2) % 3 else 0;
        const at = (h * width + j) * 2;
        try t.expectEqualSlices(u8, bytes[axis * stride + at ..][0..2], result[at..][0..2]);
    };
    for (0..capacity) |row| {
        const key = q_stride + row * kv_stride;
        const value = key + capacity * kv_stride;
        if (row == physical) {
            for (0..kv_heads) |h| for (0..width) |j| {
                const axis = if (j < rotary) j % (rotary / 2) % 3 else 0;
                const at = key + (h * width + j) * 2;
                try t.expectEqualSlices(u8, bytes[axis * stride + at ..][0..2], result[at..][0..2]);
            };
            try t.expectEqualSlices(u8, raw.contents()[2 * q_stride + kv_stride ..][0..kv_stride], result[value..][0..kv_stride]);
        } else {
            for (result[key..][0..kv_stride]) |b| try t.expectEqual(@as(u8, 0xfe), b);
            for (result[value..][0..kv_stride]) |b| try t.expectEqual(@as(u8, 0xfe), b);
        }
    }
}

test "live QSA scalar, tiled prefill and B4 match 64 greedy tokens" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var model = try @import("qwen4_model.zig").Model.open(a, device, root);
    defer model.deinit();
    var hple = try @import("hple.zig").Hple.openWithIo(a, std.testing.io, hple_path);
    defer hple.deinit();
    const suffix = 11;
    const decode = 64;
    const positions = [_]usize{ 507, 2038 };
    const last = positions[positions.len - 1];
    const Engine = qwen4.Engine;
    var engine = try Engine.init(a, device, &model, last + suffix + decode, 16);
    defer engine.deinit();
    const text = [_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 913, 29642, 321, 20480, 4581, 7465, 25, 198, 727, 73111 };
    var prompt: [last + suffix]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = text[i % text.len];

    for (positions) |start| {
        engine.reset();
        _ = try engine.prefill(&hple, prompt[0..start], .none);
        for (prompt[start..][0..suffix], 0..) |token, i| _ = try engine.step(&hple, token, if (i + 1 == suffix) .greedy else .none);
        // The v1.25.0 score/attend path emits this exact continuation at
        // both prefix lengths on the Nano-EXL3 checkpoint.
        var expected: [decode]u32 = undefined;
        for (&expected, 0..) |*token, i| {
            token.* = text[(start + suffix + i) % text.len];
            try std.testing.expectEqual(token.*, engine.winner());
            _ = try engine.step(&hple, token.*, .greedy);
        }

        engine.reset(); // KV beyond the current position may hold the old sequence.
        _ = try engine.prefill(&hple, prompt[0..start], .none);
        _ = try engine.prefill(&hple, prompt[start..][0..suffix], .greedy);
        for (expected) |token| {
            try std.testing.expectEqual(token, engine.winner());
            _ = try engine.step(&hple, token, .greedy);
        }

        var batch = try Engine.initBatch(a, device, &model, start + suffix + decode, 16, 4);
        defer batch.deinit();
        if (start != last) {
            // Grow each physical lane's KV through real prefill, not restore.
            for (0..4) |lane| {
                const before = batch.allocatedKvBytes();
                _ = try batch.prefillLane(&hple, lane, prompt[0..start], .none);
                _ = try batch.prefillLane(&hple, lane, prompt[start..][0..suffix], .greedy);
                try std.testing.expect(batch.allocatedKvBytes() > before);
            }
        } else {
            // Restore the longer prefix without replay to the other lanes.
            _ = try batch.prefillLane(&hple, 0, prompt[0..start], .none);
            _ = try batch.prefillLane(&hple, 0, prompt[start..][0..suffix], .greedy);
            var snapshot = try batch.snapshotLane(0, 128 * 1024 * 1024);
            defer snapshot.deinit();
            for (1..4) |lane| try batch.restoreLane(lane, &snapshot);
        }
        var ids: [4]u32 = undefined;
        for (&ids, 0..) |*id, lane| id.* = batch.winnerLane(lane).?;
        for (expected, 0..) |token, i| {
            try std.testing.expectEqual(@as([4]u32, @splat(token)), ids);
            if (i + 1 != expected.len) ids = (try batch.stepBatch(&hple, ids)).tokens;
        }
    }
}
