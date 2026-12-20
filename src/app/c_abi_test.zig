const std = @import("std");
const abi = @import("c_abi.zig");
const v2 = @import("v2");
const zgraph = @import("../frontends/zgraph.zig");
const ir = v2.ir;
const testing = std.testing;
const a = testing.allocator;
const ver = abi.abi_version;

fn ok(status: abi.Status) !void {
    try testing.expectEqual(abi.Status.ok, status);
}

fn payload(data: []const u8, version: u32) abi.Payload {
    return .{ .data = data.ptr, .size = data.len, .version = version };
}

fn bytes(report: *const abi.Payload) []const u8 {
    return report.data.?[0..report.size];
}

fn binary(op: ir.BinaryKind) ![]u8 {
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const shape = ir.Shape.fromStatic(&.{4});
    const x = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = shape, .kind = .input });
    const y = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = shape, .kind = .input });
    const z = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = shape });
    _ = try graph.addNode(.{ .binary = op }, &.{ x, y }, z);
    try graph.graph_inputs.appendSlice(a, &.{ y, x }); // signature is not ValueId order
    try graph.graph_outputs.appendSlice(a, &.{ z, x });
    return zgraph.encodeBinary(a, &graph);
}

fn matvec() ![]u8 {
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const x = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{3}), .kind = .input });
    const w = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{ 2, 3 }), .kind = .weight, .storage_offset = 4, .storage_bytes = 24 });
    const y = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{2}) });
    _ = try graph.addNode(.{ .matmul = .{ .transpose_b = true } }, &.{ x, w }, y);
    try graph.graph_inputs.append(a, x);
    try graph.graph_outputs.append(a, y);
    return zgraph.encodeBinary(a, &graph);
}

test "C ABI native struct layout, scalar statuses, and C calling conventions" {
    const ptr_size = @sizeOf(usize);
    const ptr_align = @alignOf(usize);
    try testing.expectEqual(@as(usize, 4), @sizeOf(abi.Status));
    try testing.expectEqual(@as(u32, 0), @backingInt(abi.Status.ok));
    try testing.expectEqual(@as(u32, 5), @backingInt(abi.Status.backend_error));
    try testing.expectEqual(@as(usize, 0), @offsetOf(abi.Payload, "data"));
    try testing.expectEqual(ptr_size, @offsetOf(abi.Payload, "size"));
    try testing.expectEqual(2 * ptr_size, @offsetOf(abi.Payload, "version"));
    try testing.expectEqual(std.mem.alignForward(usize, 2 * ptr_size + 4, ptr_align), @sizeOf(abi.Payload));
    try testing.expectEqual(ptr_align, @alignOf(abi.Payload));
    inline for (.{ abi.Input, abi.Output }) |T| {
        try testing.expectEqual(@as(usize, 0), @offsetOf(T, "data"));
        try testing.expectEqual(ptr_size, @offsetOf(T, "size"));
        try testing.expectEqual(2 * ptr_size, @sizeOf(T));
        try testing.expectEqual(ptr_align, @alignOf(T));
    }
    inline for (.{ abi.zord_probe, abi.zord_inspect, abi.zord_plan_placement, abi.zord_compile_graph, abi.zord_execute, abi.zord_free }) |f| {
        try testing.expectEqual(std.builtin.CallingConvention.c, @typeInfo(@TypeOf(f)).@"fn".attrs.@"callconv");
    }
}

test "C ABI rejects nulls and forged handles, and clears results before failing" {
    const bogus = @as(*abi.Graph, @ptrFromInt(0x1000));
    const bogus_payload = @as(*abi.Payload, @ptrFromInt(0x1000));
    var report: ?*abi.Payload = bogus_payload;
    var graph: ?*abi.Graph = bogus;
    try testing.expectEqual(abi.Status.abi_mismatch, abi.zord_probe(ver + 1, &report));
    try testing.expectEqual(@as(?*abi.Payload, null), report);
    try testing.expectEqual(abi.Status.abi_mismatch, abi.zord_probe(ver + 1, null));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_probe(ver, null));
    report = bogus_payload;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_inspect(ver, null, &report));
    try testing.expect(report == null);
    report = bogus_payload;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_plan_placement(ver, null, null, &report));
    try testing.expect(report == null);
    try testing.expectEqual(abi.Status.abi_mismatch, abi.zord_compile_graph(ver + 1, null, null, &graph));
    try testing.expect(graph == null);
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_compile_graph(ver, null, null, &graph));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, null, null, 0, null, 0));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, bogus, null, 0, null, 0));
    try testing.expectEqual(abi.Status.abi_mismatch, abi.zord_execute(ver + 1, bogus, null, 0, null, 0));
    abi.zord_free(null);
}

test "C ABI distinguishes unsupported payload versions and malformed IR" {
    var report: ?*abi.Payload = null;
    try testing.expectEqual(abi.Status.unsupported, abi.zord_inspect(ver, &payload("???", 99), &report));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_inspect(ver, &payload("ZGRF\x01", 1), &report));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_inspect(ver, &payload("ZGRF\x01", 2), &report));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_inspect(ver, &.{ .data = null, .size = 1, .version = 1 }, &report));
    const too_large = abi.Payload{ .data = @ptrFromInt(0x1000), .size = std.math.maxInt(usize), .version = 1 };
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_inspect(ver, &too_large, &report));
    try testing.expect(report == null);
}

test "C ABI rejects a serialized graph with a live unbound value" {
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const x = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{1}) });
    try graph.graph_outputs.append(a, x);
    const wire = try zgraph.encodeBinary(a, &graph);
    defer a.free(wire);
    var report: ?*abi.Payload = null;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_inspect(ver, &payload(wire, 1), &report));
    try testing.expect(report == null);
}

test "C ABI inspection publishes ordered tensor signatures with types, shapes and byte sizes" {
    const wire = try binary(.add);
    defer a.free(wire);
    var report: ?*abi.Payload = null;
    try ok(abi.zord_inspect(ver, &payload(wire, abi.graph_version), &report));
    defer abi.zord_free(report.?);
    try testing.expectEqual(@as(u32, 1), report.?.version);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes(report.?), .{});
    defer parsed.deinit();
    const inputs = parsed.value.object.get("inputs").?.array.items;
    const outputs = parsed.value.object.get("outputs").?.array.items;
    try testing.expectEqual(@as(usize, 2), inputs.len);
    try testing.expectEqual(@as(usize, 2), outputs.len);
    try testing.expectEqual(@as(i64, 1), inputs[0].object.get("value_id").?.integer);
    try testing.expectEqual(@as(i64, 0), inputs[1].object.get("value_id").?.integer);
    try testing.expectEqual(@as(i64, 2), outputs[0].object.get("value_id").?.integer);
    try testing.expectEqual(@as(i64, 0), outputs[1].object.get("value_id").?.integer);
    try testing.expectEqualStrings("f32", outputs[0].object.get("dtype").?.string);
    try testing.expectEqualStrings("row_major", outputs[0].object.get("layout").?.string);
    try testing.expectEqual(@as(i64, 4), outputs[0].object.get("shape").?.array.items[0].object.get("static").?.integer);
    try testing.expectEqual(@as(i64, 16), outputs[0].object.get("byte_size").?.integer);
}

test "C ABI frees a result using owned storage rather than exposed metadata" {
    const wire = try binary(.add);
    defer a.free(wire);
    var report: ?*abi.Payload = null;
    try ok(abi.zord_inspect(ver, &payload(wire, 1), &report));
    report.?.data = null;
    report.?.size = 0;
    abi.zord_free(report.?);
}

test "C ABI probes CPU capability provenance, plans, compiles, and executes after freeing borrowed inputs" {
    var topology: ?*abi.Payload = null;
    try ok(abi.zord_probe(ver, &topology));
    defer if (topology) |ptr| abi.zord_free(ptr);
    const parsed = try std.json.parseFromSlice(v2.caps.MachineTopology, a, bytes(topology.?), .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(u32, 1), topology.?.version);
    try testing.expect(parsed.value.host_ram_bytes.value > 0);
    try testing.expect(parsed.value.cpu_cores.value > 0);
    var cpu: ?v2.caps.DeviceCaps = null;
    for (parsed.value.devices) |device| if (device.fingerprint.backend == .cpu) {
        cpu = device;
        break;
    };
    try testing.expect(cpu != null);
    try testing.expectEqual(v2.caps.Provenance.queried, cpu.?.warp_size.provenance);
    try testing.expectEqual(@as(u32, 1), cpu.?.warp_size.value);
    // Use the CPU row explicitly so this proof does not depend on GPU drivers.
    var cpu_topology = parsed.value;
    cpu_topology.devices = &.{cpu.?};
    const cpu_json = try std.json.Stringify.valueAlloc(a, cpu_topology, .{});
    defer a.free(cpu_json);

    const wire = try binary(.add);
    var wire_live = true;
    defer if (wire_live) a.free(wire);
    var plan: ?*abi.Payload = null;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_plan_placement(ver, &payload(wire, 1), &payload("{}", 1), &plan));
    try testing.expect(plan == null);
    try ok(abi.zord_plan_placement(ver, &payload(wire, 1), &payload(cpu_json, 1), &plan));
    defer if (plan) |ptr| abi.zord_free(ptr);
    var handle: ?*abi.Graph = null;
    const other_wire = try binary(.sub);
    defer a.free(other_wire);
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_compile_graph(ver, &payload(other_wire, 1), plan, &handle));
    try testing.expect(handle == null);
    try ok(abi.zord_compile_graph(ver, &payload(wire, 1), plan, &handle));
    defer if (handle) |ptr| abi.zord_free(ptr);
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, @ptrCast(plan.?), null, 0, null, 0));
    abi.zord_free(topology.?);
    topology = null;
    abi.zord_free(plan.?);
    plan = null;
    @memset(wire, 0xFF);
    a.free(wire);
    wire_live = false;

    const x: [4]f32 = .{ 1, 2, 3, 4 };
    var y: [4]f32 = .{ 1, 4, 9, 16 };
    var actual: [4]f32 = @splat(-1);
    var passthrough: [4]f32 = undefined;
    var input = [2]abi.Input{ .{ .data = &y, .size = @sizeOf(@TypeOf(y)) }, .{ .data = &x, .size = @sizeOf(@TypeOf(x)) } };
    var output = [2]abi.Output{ .{ .data = &actual, .size = @sizeOf(@TypeOf(actual)) }, .{ .data = &passthrough, .size = @sizeOf(@TypeOf(passthrough)) } };
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 1, &output, 2));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 2, null, 2));
    input[1].data = null;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 2, &output, 2));
    input[1].data = &x;
    output[0].size -= 1;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 2, &output, 2));
    output[0].size += 1;
    output[0].data = &y;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 2, &output, 2));
    output[0].data = &passthrough;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 2, &output, 2));
    output[0].data = &output;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, handle, &input, 2, &output, 2));
    output[0].data = &actual;
    try testing.expectEqualSlices(f32, &.{ -1, -1, -1, -1 }, &actual);
    try ok(abi.zord_execute(ver, handle, &input, 2, &output, 2));
    try testing.expectEqualSlices(f32, &.{ 2, 6, 12, 20 }, &actual);
    try testing.expectEqualSlices(f32, &x, &passthrough);
    y[0] = 9;
    try ok(abi.zord_execute(ver, handle, &input, 2, &output, 2));
    try testing.expectEqualSlices(f32, &.{ 10, 6, 12, 20 }, &actual);
    const stale = handle.?;
    abi.zord_free(stale);
    handle = null;
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_execute(ver, stale, null, 0, null, 0));
}

test "C ABI inline weights are bounds-checked, consumed at compile, and work with default placement" {
    const wire = try matvec();
    defer a.free(wire);
    var handle: ?*abi.Graph = null;
    try testing.expectEqual(abi.Status.unsupported, abi.zord_compile_graph(ver, &payload(wire, 1), null, &handle));
    try testing.expect(handle == null);
    const envelope = try a.alloc(u8, 8 + wire.len + 28);
    defer a.free(envelope);
    std.mem.writeInt(u64, envelope[0..8], wire.len, .little);
    @memcpy(envelope[8..][0..wire.len], wire);
    const weights = [_]f32{ 1, 2, 3, 4, 5, 6 };
    @memcpy(envelope[8 + wire.len + 4 ..], std.mem.asBytes(&weights));
    try testing.expectEqual(abi.Status.invalid_argument, abi.zord_compile_graph(ver, &payload(envelope[0 .. envelope.len - 1], 2), null, &handle));
    try ok(abi.zord_compile_graph(ver, &payload(envelope, 2), null, &handle));
    defer abi.zord_free(handle.?);
    @memset(envelope, 0);
    const x: [3]f32 = .{ 1, 2, 3 };
    var y: [2]f32 = undefined;
    try ok(abi.zord_execute(ver, handle, &.{.{ .data = &x, .size = @sizeOf(@TypeOf(x)) }}, 1, &.{.{ .data = &y, .size = @sizeOf(@TypeOf(y)) }}, 1));
    try testing.expectEqualSlices(f32, &.{ 14, 32 }, &y);
}

test "C ABI permits null arrays with zero input and output bindings" {
    var empty = ir.Graph.init(a);
    defer empty.deinit();
    const wire = try zgraph.encodeBinary(a, &empty);
    defer a.free(wire);
    var handle: ?*abi.Graph = null;
    try ok(abi.zord_compile_graph(ver, &payload(wire, 1), null, &handle));
    defer abi.zord_free(handle.?);
    try ok(abi.zord_execute(ver, handle, null, 0, null, 0));
}
