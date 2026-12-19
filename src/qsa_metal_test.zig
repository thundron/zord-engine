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

fn dispatch(enc: metal.Encoder, pipe: metal.Pipeline, bindings: []const metal.Binding, params: [7]u32, cols: usize, rows: usize, threads: usize) void {
    enc.setPipeline(pipe);
    for (bindings, 0..) |b, i| enc.setBuffer(i, b);
    enc.setBytes(bindings.len, std.mem.asBytes(&params));
    enc.dispatchGroups(.{ .width = cols, .height = rows }, .{ .width = threads });
}

fn encode(enc: metal.Encoder, prepare: metal.Pipeline, attend: metal.Pipeline, raw: metal.Buffer, q_norm: metal.Buffer, k_norm: metal.Buffer, rope: metal.Buffer, slab: Slab, position: u32, row: usize, rows: usize) void {
    const params = [7]u32{ heads, kv_heads, width, rotary, position, @bitCast(@as(f32, @floatFromInt(position))), @bitCast(@as(f32, 1e-6)) };
    const qg: metal.Binding = .{ .buffer = raw, .offset = row * raw_stride };
    const k: metal.Binding = .{ .buffer = raw, .offset = qg.offset + 2 * q_stride };
    const v: metal.Binding = .{ .buffer = raw, .offset = k.offset + kv_stride };
    const q: metal.Binding = .{ .buffer = slab.query, .offset = row * q_stride };
    const out: metal.Binding = .{ .buffer = slab.context, .offset = row * q_stride };
    dispatch(enc, prepare, &.{ qg, k, v, q_norm.binding(), k_norm.binding(), rope.binding(), q, slab.keys.binding(), slab.values.binding() }, params, heads + kv_heads, rows, 32);
    dispatch(enc, attend, &.{ qg, q, slab.keys.binding(), slab.values.binding(), out }, params, heads, rows, 128);
}

test "odd QSA slab matches separate causal steps bit for bit" {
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
    const queue = try device.newQueue();
    defer queue.deinit();

    const start = 29;
    const rows = 7; // Includes positions on both sides of the 32-entry tile boundary.
    const capacity = start + rows + 1;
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

    var slabs: [2]Slab = undefined;
    var initialized: usize = 0;
    defer for (slabs[0..initialized]) |slab| slab.deinit();
    for (&slabs) |*slab| {
        const query = try device.newBuffer(rows * q_stride);
        errdefer query.deinit();
        const keys = try device.newBuffer(capacity * kv_stride);
        errdefer keys.deinit();
        const values = try device.newBuffer(capacity * kv_stride);
        errdefer values.deinit();
        slab.* = .{ .query = query, .keys = keys, .values = values, .context = try device.newBuffer(rows * q_stride) };
        initialized += 1;
    }
    for ([2]metal.Buffer{ slabs[0].keys, slabs[0].values }, [2]metal.Buffer{ slabs[1].keys, slabs[1].values }) |source, target| {
        const kv = std.mem.bytesAsSlice(u16, source.contents());
        for (kv[0..][0 .. start * kv_heads * width]) |*x| x.* = 0x3e00 | (random.int(u16) & 0x80ff);
        @memset(kv[start * kv_heads * width ..], 0x7fc0); // Poison not-yet-written positions.
        @memcpy(target.contents(), source.contents());
    }

    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    encode(enc, prepare, attend, raw, q_norm, k_norm, rope, slabs[0], start, 0, rows);
    for (0..rows) |row| encode(enc, prepare, attend, raw, q_norm, k_norm, rope, slabs[1], start + @as(u32, @intCast(row)), row, 1);
    enc.end();
    _ = try cmd.submitAndWait();
    try std.testing.expectEqualSlices(u8, slabs[1].query.contents(), slabs[0].query.contents());
    try std.testing.expectEqualSlices(u8, slabs[1].keys.contents(), slabs[0].keys.contents());
    try std.testing.expectEqualSlices(u8, slabs[1].values.contents(), slabs[0].values.contents());
    try std.testing.expectEqualSlices(u8, slabs[1].context.contents(), slabs[0].context.contents());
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
        const params = [7]u32{ heads, kv_heads, width, rotary, physical, @bitCast(if (i < 3) coords[i] else @as(f32, -1)), @bitCast(@as(f32, 1e-6)) };
        const bindings = [_]metal.Binding{
            raw.binding(),                 bindingAt(raw, 2 * q_stride),             bindingAt(raw, 2 * q_stride + kv_stride),
            norm.binding(),                norm.binding(),                           rope.binding(),
            bindingAt(output, i * stride), bindingAt(output, i * stride + q_stride), bindingAt(output, i * stride + q_stride + capacity * kv_stride),
        };
        if (i < 3) {
            dispatch(enc, scalar, &bindings, params, heads + kv_heads, 1, 32);
        } else {
            dispatch(enc, axial, &(bindings ++ [1]metal.Binding{positions.binding()}), params, heads + kv_heads, 1, 32);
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

test "live QSA prefill crosses the 512-position switch in an odd slab without changing greedy" {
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
    const start = 507;
    const suffix = 11;
    const decode = 4;
    var engine = try @import("qwen4_metal.zig").Engine.init(a, device, &model, start + suffix + decode, 16);
    defer engine.deinit();
    const text = [_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 913, 29642, 321, 20480, 4581, 7465, 25, 198, 727, 73111 };
    var prompt: [start + suffix]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = text[i % text.len];

    _ = try engine.prefill(&hple, prompt[0..start], .none);
    for (prompt[start..], 0..) |token, i| _ = try engine.step(&hple, token, if (i + 1 == suffix) .greedy else .none);
    var expected: [decode]u32 = undefined;
    for (&expected) |*token| {
        token.* = engine.winner();
        _ = try engine.step(&hple, token.*, .greedy);
    }

    engine.reset(); // KV beyond the current position may hold the old sequence.
    _ = try engine.prefill(&hple, prompt[0..start], .none);
    _ = try engine.prefill(&hple, prompt[start..], .greedy);
    for (expected) |token| {
        try std.testing.expectEqual(token, engine.winner());
        _ = try engine.step(&hple, token, .greedy);
    }
}
