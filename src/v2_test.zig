const std = @import("std");
const v2 = @import("v2");
const t = std.testing;
const ir = v2.ir;

fn testSource(format: v2.source.Format) v2.source.Source {
    return .{ .arena = .init(t.allocator), .graph = .init(t.allocator), .format = format };
}

fn tensor(g: *ir.Graph, kind: ir.ValueKind, dtype: ir.DType, dims: []const u64) !ir.ValueId {
    return g.addValue(.{ .id = undefined, .shape = .fromStatic(dims), .kind = kind, .dtype = dtype });
}

fn checkForward(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const capabilities = try dev.queryCaps();
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const x = try tensor(g, .input, .f32, &.{4});
    const w0 = try tensor(g, .weight, .f32, &.{ 2, 4 });
    const w1 = try tensor(g, .weight, .f32, &.{ 2, 4 });
    const y0 = try tensor(g, .activation, .f32, &.{2});
    const y1 = try tensor(g, .activation, .f32, &.{2});
    const sum = try tensor(g, .activation, .f32, &.{2});
    const result = try tensor(g, .activation, .f32, &.{2});
    try g.graph_inputs.append(a, x);
    try g.graph_outputs.append(a, result);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, w0 }, y0);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, w1 }, y1);
    _ = try g.addNode(.{ .binary = .add }, &.{ y0, y1 }, sum);
    _ = try g.addNode(.{ .unary = .relu }, &.{sum}, result);
    const values0 = [_]f32{ 1, 2, 0, 0, -4, 0, 0, 0 };
    const values1 = [_]f32{ 0, 0, 3, 0, 0, -1, 0, 0 };
    var bindings: [7]v2.source.Binding = @splat(.none);
    bindings[w0] = .{ .inline_bytes = std.mem.sliceAsBytes(&values0) };
    bindings[w1] = .{ .inline_bytes = std.mem.sliceAsBytes(&values1) };
    s.bindings = &bindings;
    var p = try v2.compiler.compile(a, g, capabilities, .{});
    defer p.deinit();
    // Both contractions offer the same Add/Relu chain; exactly one owns it.
    try t.expectEqual(2, p.rewritten.graph.nodes.items.len);
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    var out: [2]f32 = undefined;
    try t.expectError(error.NoResult, session.download(result, std.mem.asBytes(&out)));
    try t.expectError(error.MissingInput, session.step());
    const in = [_]f32{ 1, 2, 3, 4 };
    try session.upload(x, std.mem.asBytes(&in));
    const timing = try session.step();
    if (backend != .cpu) try t.expect(timing.gpu_ns > 0);
    try session.download(result, std.mem.asBytes(&out));
    try t.expectEqualSlices(f32, &.{ 14, 0 }, &out);
}

test "fused fork/join forward runs through CPU HAL" {
    try checkForward(.cpu);
}

test "fused fork/join forward runs through Metal JIT HAL" {
    try checkForward(.metal);
}

test "fused fork/join forward runs through binary SPIR-V HAL" {
    try checkForward(.vulkan);
}

fn cache(g: *ir.Graph, position: ir.ValueId, row: ir.ValueId, slot: u32) !ir.ValueId {
    var shape = ir.Shape.fromStatic(&.{ 1, 1, 1 });
    shape.dims[1] = .{ .symbolic = 0 };
    const past = try g.addValue(.{ .id = undefined, .dtype = .f32, .kind = .state, .shape = shape });
    _ = try g.addNode(.{ .state_read = .{ .slot_id = slot } }, &.{position}, past);
    shape.dims[1] = .{ .symbolic = 1 };
    const now = try g.addValue(.{ .id = undefined, .dtype = .f32, .kind = .state, .shape = shape });
    _ = try g.addNode(.{ .state_write = .{ .slot_id = slot } }, &.{ past, row, position }, now);
    return now;
}

fn checkState(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const pos = try tensor(g, .input, .u32, &.{});
    const q = try tensor(g, .constant, .f32, &.{ 1, 1, 1 });
    const row = try tensor(g, .input, .f32, &.{ 1, 1, 1 });
    try g.graph_inputs.appendSlice(a, &.{ pos, row });
    const k = try cache(g, pos, q, 7);
    const v = try cache(g, pos, row, 9);
    const result = try tensor(g, .activation, .f32, &.{ 1, 1, 1 });
    _ = try g.addNode(.{ .sdpa = .{ .causal = false, .kv_heads = 1 } }, &.{ q, k, v }, result);
    try g.graph_outputs.append(a, result);
    const bindings = try s.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(bindings, .none);
    const zero: f32 = 0;
    bindings[q] = .{ .inline_bytes = std.mem.asBytes(&zero) };
    s.bindings = bindings;
    var p = try v2.compiler.compile(a, g, try dev.queryCaps(), .{ .context = 2 });
    defer p.deinit();
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    const out_of_order: u32 = 1;
    try t.expectError(error.NonSequentialPosition, session.upload(pos, std.mem.asBytes(&out_of_order)));
    const rows = [_]f32{ 4, 10, 20 };
    const expected = [_]f32{ 4, 7, 15 };
    for (rows, expected, 0..) |value, want, i| {
        const index: u32 = @intCast(i);
        try session.upload(pos, std.mem.asBytes(&index));
        try session.upload(row, std.mem.asBytes(&value));
        _ = try session.step();
        var out: f32 = undefined;
        try session.download(result, std.mem.asBytes(&out));
        try t.expectApproxEqAbs(want, out, 1e-5);
        try t.expectError(error.MissingInput, session.step());
    }
    session.reset();
    const index: u32 = 0;
    try session.upload(pos, std.mem.asBytes(&index));
    try session.upload(row, std.mem.asBytes(&rows[2]));
    _ = try session.step();
    var out: f32 = undefined;
    try session.download(result, std.mem.asBytes(&out));
    try t.expectApproxEqAbs(@as(f32, 20), out, 1e-5);
}

test "KV live prefix, wrap and logical reset on CPU" {
    try checkState(.cpu);
}

test "KV live prefix, wrap and logical reset on Metal" {
    try checkState(.metal);
}

test "KV live prefix, wrap and logical reset on Vulkan" {
    try checkState(.vulkan);
}

test "packed RHS unpack fuses with the contraction, not a full-size allocation" {
    const a = t.allocator;
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const x = try tensor(g, .input, .f32, &.{32});
    const codec = @backingInt(v2.quant_codec.CodecId.gguf_q4_0);
    const w = try g.addValue(.{ .id = undefined, .kind = .weight, .dtype = .packed_quant, .codec_id = codec, .shape = .fromStatic(&.{ 1, 32 }) });
    const unpacked = try tensor(g, .activation, .f32, &.{ 1, 32 });
    const dot = try tensor(g, .activation, .f32, &.{1});
    const result = try tensor(g, .activation, .f32, &.{1});
    try g.graph_inputs.append(a, x);
    try g.graph_outputs.append(a, result);
    _ = try g.addNode(.{ .codec_unpack = .{ .codec_id = codec } }, &.{w}, unpacked);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, unpacked }, dot);
    _ = try g.addNode(.{ .unary = .relu }, &.{dot}, result);
    var bytes: [18]u8 = @splat(0x99);
    std.mem.writeInt(u16, bytes[0..2], 0x3c00, .little);
    var bindings: [5]v2.source.Binding = @splat(.none);
    bindings[w] = .{ .inline_bytes = &bytes };
    s.bindings = &bindings;
    const dev = try v2.runtime.openDevice(a, .cpu);
    defer dev.deinit();
    var p = try v2.compiler.compile(a, g, try dev.queryCaps(), .{});
    defer p.deinit();
    try t.expectEqual(ir.invalid_id, p.rewritten.value_map[unpacked]);
    try t.expectEqual(1, p.rewritten.graph.nodes.items.len);
    try t.expect(p.rewritten.hooks[0].prologues[1] != null);
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    const input: [32]f32 = @splat(0.5);
    try session.upload(x, std.mem.asBytes(&input));
    _ = try session.step();
    var value: f32 = undefined;
    try session.download(result, std.mem.asBytes(&value));
    try t.expectEqual(@as(f32, 16), value);
}
