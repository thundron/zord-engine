const std = @import("std");
const metal = @import("metal.zig");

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
    const reference_scores = try lib.pipeline(device, "qwen4_qsa_scores");
    defer reference_scores.deinit();
    const reference_attend = try lib.pipeline(device, "qwen4_qsa_attend");
    defer reference_attend.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();

    const capacity = start + rows + 1;
    const stride = if (bits == 16) kv_stride else kv_heads * (width / 16 + width * bits / 8);
    const scores = try device.newBuffer(heads * capacity * @sizeOf(f32));
    defer scores.deinit();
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
    if (bits == 16 and rows >= 8 and start >= 512) {
        const params = prepareRows(enc, prepare, raw, q_norm, k_norm, rope, flash, @intCast(start), 0, rows, bits);
        dispatch(enc, tiled, &.{ raw.binding(), flash.query.binding(), flash.keys.binding(), flash.values.binding(), flash.context.binding() }, &(params ++ [1]u32{@intCast(rows)}), heads, (rows + 7) / 8, 128);
    } else {
        encode(enc, prepare, attend, raw, q_norm, k_norm, rope, flash, @intCast(start), 0, rows, bits);
    }
    for (0..rows) |row| {
        const p: u32 = @intCast(start + row);
        if (p < 512) {
            encode(enc, prepare, attend, raw, q_norm, k_norm, rope, reference, p, row, 1, bits);
        } else {
            const params = prepareRows(enc, prepare, raw, q_norm, k_norm, rope, reference, p, row, 1, bits);
            dispatch(enc, reference_scores, &.{ bindingAt(reference.query, row * q_stride), reference.keys.binding(), scores.binding() }, &params, (p + 4) / 4, heads, 128);
            dispatch(enc, reference_attend, &.{ bindingAt(raw, row * raw_stride), scores.binding(), reference.values.binding(), bindingAt(reference.context, row * q_stride) }, &params, heads, 1, 128);
        }
    }
    enc.end();
    _ = try cmd.submitAndWait();
    try std.testing.expectEqualSlices(u8, reference.query.contents(), flash.query.contents());
    try std.testing.expectEqualSlices(u8, reference.keys.contents(), flash.keys.contents());
    try std.testing.expectEqualSlices(u8, reference.values.contents(), flash.values.contents());
    var max_abs: f32 = 0;
    for (std.mem.bytesAsSlice(u16, reference.context.contents()), std.mem.bytesAsSlice(u16, flash.context.contents()), 0..) |want, got, i| {
        if (start + i / (heads * width) < 512) try std.testing.expectEqual(want, got);
        const abs = @abs(fp32(want) - fp32(got));
        try std.testing.expect(std.math.isFinite(abs));
        max_abs = @max(max_abs, abs);
    }
    if (std.c.getenv("ZORD_REPORT_ATTN_ERROR") != null)
        std.debug.print("QSA KV{d}, start {d}, rows {d}: max_abs={d:.8}\n", .{ bits, start, rows, max_abs });
    try std.testing.expect(max_abs < 1e-3);
}

test "qsa tiled kernel masks the final partial slab at the 1M context limit" {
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
    const length = @import("qwen4_config.zig").max_context;
    const rows = 11;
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
    enc.end();
    _ = try cmd.submitAndWait();
    for (std.mem.bytesAsSlice(u16, out.contents()), 0..) |got, i| {
        const want: f32 = if (i % width != 0 or i / width < 2) 0 else if (i / width < rows - 1) 0.5 else 1.5;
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

test "live QSA scalar and tiled prefill match the reference greedy decode" {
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
    const Engine = @import("qwen4_metal.zig").Engine;
    var engine = try Engine.init(a, device, &model, last + suffix + decode, 16);
    defer engine.deinit();
    const text = [_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 913, 29642, 321, 20480, 4581, 7465, 25, 198, 727, 73111 };
    var prompt: [last + suffix]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = text[i % text.len];

    for (positions) |start| {
        engine.reset();
        _ = try engine.prefill(&hple, prompt[0..start], .none);
        for (prompt[start..][0..suffix], 0..) |token, i| _ = try engine.step(&hple, token, if (i + 1 == suffix) .greedy else .none);
        var expected: [decode]u32 = undefined;
        for (&expected) |*token| {
            token.* = engine.winner();
            _ = try engine.step(&hple, token.*, .greedy);
        }

        engine.reset(); // KV beyond the current position may hold the old sequence.
        _ = try engine.prefill(&hple, prompt[0..start], .none);
        _ = try engine.prefill(&hple, prompt[start..][0..suffix], .greedy);
        for (expected) |token| {
            try std.testing.expectEqual(token, engine.winner());
            _ = try engine.step(&hple, token, .greedy);
        }

        if (start == last) {
            var batch = try Engine.initBatch(a, device, &model, last + suffix + decode, 16, 4);
            defer batch.deinit();
            _ = try batch.prefillLane(&hple, 0, prompt[0..start], .none);
            _ = try batch.prefillLane(&hple, 0, prompt[start..][0..suffix], .greedy);
            var snapshot = try batch.snapshotLane(0, 128 * 1024 * 1024);
            defer snapshot.deinit();
            for (1..4) |lane| try batch.restoreLane(lane, &snapshot);
            var ids: [4]u32 = @splat(batch.winner());
            for (expected, 0..) |token, i| {
                try std.testing.expectEqual(@as([4]u32, @splat(token)), ids);
                if (i + 1 != expected.len) ids = (try batch.stepBatch(&hple, ids)).tokens;
            }
        }
    }
}
