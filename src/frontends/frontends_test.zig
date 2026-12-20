//! Frontend tests: run `zig build test-v2` from the worktree root.
//! Set ZORD_GGUF_SMALL, ZORD_GGUF_LARGE, ZORD_ONNX_FP32, ZORD_ONNX_FP16,
//! and ZORD_ONNX_INT8 to run the corresponding real-file cases.
const std = @import("std");
const v2 = @import("v2");
const ir = v2.ir;
const quant_codec = v2.quant_codec;
const gguf = @import("gguf.zig");
const zgraph = @import("zgraph.zig");
const onnx = @import("onnx.zig");
const safetensors = @import("safetensors_graph.zig");
const codegen = @import("../core/codegen/msl.zig");
const t = std.testing;

fn fixtureGraph() !ir.Graph {
    var graph = ir.Graph.init(t.allocator);
    errdefer graph.deinit();
    const input = try graph.addValue(.{
        .id = undefined,
        .shape = .{ .rank = 2, .dims = .{ .{ .symbolic = 42 }, .{ .static = 256 }, .{ .static = 1 }, .{ .static = 1 }, .{ .static = 1 }, .{ .static = 1 } } },
        .dtype = .f16,
        .kind = .input,
    });
    const weight = try graph.addValue(.{
        .id = undefined,
        .shape = .fromStatic(&.{ 64, 256 }),
        .dtype = .packed_quant,
        .kind = .weight,
        .codec_id = @backingInt(quant_codec.CodecId.gguf_q4_k),
        .storage_offset = 0xff00_ffee_0000_001f,
        .storage_bytes = 9216,
        .storage_shard = 4,
    });
    try graph.graph_inputs.append(t.allocator, input);
    var previous = input;
    // Cover every op tag and all of the active payload layout variants.
    const configurations = [_]ir.Op{
        .{ .matmul = .{ .accumulate_f32 = false } },
        .{ .grouped_matmul = .{ .transpose_b = false, .groups_axis = 2 } },
        .{ .conv_nd = .{ .pads = .{ 1, 2, 3, 4, 5, 6 }, .dilations = .{ 3, 2, 1 }, .groups = 7, .transposed = true, .output_padding = .{ 1, 2, 3 } } },
        .{ .unary = .rsqrt },
        .{ .binary = .pow },
        .{ .where = {} },
        .{ .bitop = .bit_xor },
        .{ .reduce_sum = .{ .axis = -3, .keep_dims = false } },
        .{ .reduce_max = .{ .axis = 1 } },
        .{ .scan_linear = .{ .reverse = true, .delta_rule = true } },
        .{ .fft = .{ .inverse = true, .real_input = false, .fft_len = 2048, .hop_length = 512, .window = .hann } },
        .{ .gather = .{ .axis = -2 } },
        .{ .scatter_add = .{ .axis = 3, .shared_indices = true } },
        .{ .topk = .{ .k = 7, .sorted = false } },
        .{ .pad_slice_reshape = .{ .kind = .upsample_nearest, .perm = .{ 1, 0, 2, 3, 4, 5 }, .axis = 1, .scale_factor = 3, .coordinate_mode = .half_pixel, .nearest_mode = .round_prefer_ceil } },
        .{ .sdpa = .{ .causal = false, .scale = @bitCast(@as(u32, 0x7fc0_9876)), .softcap = -0.0, .sliding_window = 512, .kv_heads = 8 } },
        .{ .orth_transform = .{ .kind = .had128, .inverse = true } },
        .{ .codec_unpack = .{ .codec_id = 24, .target_dtype = .bf16 } },
        .{ .codec_pack = .{ .codec_id = 12 } },
        .{ .state_read = .{ .slot_id = 42 } },
        .{ .state_write = .{ .slot_id = 43 } },
        .{ .loop_region = .{ .body_start = 1, .body_end = 3, .trips_sym = 42 } },
        .{ .barrier_sync = .{ .scope = .multi_device } },
    };
    for (configurations) |op| {
        const out = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{64}) });
        _ = try graph.addNode(op, &.{ previous, weight }, out);
        previous = out;
    }
    const ep = &graph.nodes.items[0].epilogue;
    try ep.append(.{ .unary = .gelu });
    try ep.append(.{ .add_bias = weight });
    try ep.append(.{ .mul_scale = weight });
    try ep.append(.{ .add_residual = input });
    try ep.append(.{ .clamp = .{ .lo = -std.math.inf(f32), .hi = 1.25 } });
    try ep.append(.{ .softcap = 12.5 });
    try ep.append(.{ .cast = .f16 });
    try ep.append(.{ .orth_transform = .fwht64 });
    try graph.nodes.items[1].epilogue.append(.{ .quant_pack = 12 });
    try graph.graph_outputs.append(t.allocator, previous);
    return graph;
}

test "zgraph binary and named JSON preserve all active IR fields" {
    const a = t.allocator;
    var graph = try fixtureGraph();
    defer graph.deinit();
    const bytes = try zgraph.encodeBinary(a, &graph);
    defer a.free(bytes);
    try t.expectEqualStrings("ZGRF\x02", bytes[0..5]);
    var binary = try zgraph.decodeBinary(a, bytes);
    defer binary.deinit();
    const text = try zgraph.encodeJson(a, &graph);
    defer a.free(text);
    try t.expect(std.mem.indexOf(u8, text, "\"bits:7fc09876\"") != null);
    var json = try zgraph.decodeJson(a, text);
    defer json.deinit();
    for ([_]*ir.Graph{ &binary, &json }) |actual| {
        try expectSsa(actual);
        try t.expectEqualDeep(graph.nodes.items[2].op, actual.nodes.items[2].op);
        try t.expectEqualDeep(graph.nodes.items[10].op, actual.nodes.items[10].op);
        try t.expectEqualDeep(graph.nodes.items[12].op, actual.nodes.items[12].op);
        try t.expectEqualDeep(graph.nodes.items[14].op, actual.nodes.items[14].op);
        try t.expectEqualDeep(graph.nodes.items[21].op, actual.nodes.items[21].op);
        // Binary equality includes all active IR fields, signed zero, NaN and
        // infinity bits without comparing undefined padding or inactive slots.
        const reconstructed = try zgraph.encodeBinary(a, actual);
        defer a.free(reconstructed);
        try t.expectEqualSlices(u8, bytes, reconstructed);
    }
}

test "zgraph bounds checks before allocation and rejects malformed input" {
    const a = t.allocator;
    var graph = try fixtureGraph();
    defer graph.deinit();
    const bytes = try zgraph.encodeBinary(a, &graph);
    defer a.free(bytes);
    for (0..bytes.len) |end| try t.expectError(error.TruncatedGraph, zgraph.decodeBinary(a, bytes[0..end]));
    try t.expectError(error.InvalidEncoding, zgraph.decodeBinary(a, "ZGRF\x01\x80\x00\x00\x00\x00"));
    try t.expectError(error.TruncatedGraph, zgraph.decodeBinary(a, "ZGRF\x01\xff\xff\xff\x07\x00\x00\x00"));
    try t.expectError(error.TrailingData, zgraph.decodeBinary(a, "ZGRF\x01\x00\x00\x00\x00\x00"));
    try t.expectError(error.UnsupportedVersion, zgraph.decodeBinary(a, "ZGRF\x03"));
    try t.expectError(error.UnsupportedVersion, zgraph.decodeJson(a, "{\"version\":3,\"values\":[],\"nodes\":[],\"inputs\":[],\"outputs\":[]}"));
    graph.nodes.items[0].input_count = ir.max_inputs + 1;
    try t.expectError(error.InvalidGraph, zgraph.encodeBinary(a, &graph));
    try t.expectError(error.InvalidGraph, zgraph.encodeJson(a, &graph));
}

test "safetensors bindings survive zgraph serialization" {
    const a = t.allocator;
    const header =
        \\{"kernel":{"dtype":"F8_E4M3","shape":[4,16],"data_offsets":[0,64]},"scale":{"dtype":"F32","shape":[],"data_offsets":[64,68]}}
    ;
    var weight_table = try safetensors.parseHeader(a, header, 8 + header.len + 68, .{ .storage_shard = 3 });
    defer weight_table.deinit();
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const ids = try weight_table.addToGraph(&graph);
    const kernel = ids.get("kernel").?;
    const scale = ids.get("scale").?;
    const dense = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{ 4, 16 }) });
    _ = try graph.addNode(.{ .codec_unpack = .{ .codec_id = @backingInt(quant_codec.CodecId.fp8_e4m3) } }, &.{ kernel, scale }, dense);
    try graph.graph_outputs.append(a, dense);
    const bytes = try zgraph.encodeBinary(a, &graph);
    defer a.free(bytes);
    var restored = try zgraph.decodeBinary(a, bytes);
    defer restored.deinit();
    try expectSsa(&restored);
    const desc = restored.values.items[kernel];
    try t.expectEqual(@as(u64, 8 + header.len), desc.storage_offset);
    try t.expectEqual(@as(u32, 3), desc.storage_shard);
    try t.expectEqual(ir.ValueKind.weight, desc.kind);
    try t.expectEqual(ir.DType.packed_quant, desc.dtype);
    try t.expectEqual(@backingInt(quant_codec.CodecId.fp8_e4m3), desc.codec_id);
    try t.expectEqualSlices(ir.ValueId, &.{ kernel, scale }, restored.nodes.items[0].inputSlice());
}

test "zgraph reads handwritten JSON and has a stable v1 byte encoding" {
    const a = t.allocator;
    var graph = try zgraph.decodeJson(a,
        \\{"version":1,"values":[{"id":0,"dtype":"u8","shape":[],"kind":"input"}],"nodes":[],"inputs":[0],"outputs":[0]}
    );
    defer graph.deinit();
    const bytes = try zgraph.encodeBinary(a, &graph);
    defer a.free(bytes);
    const golden = "ZGRF\x01" ++ "\x01\x00\x01\x01" ++ "\x00\x0b\x00\x00\x00\x00\x00\x00" ++ "\x00\x00";
    try t.expectEqualSlices(u8, golden, bytes);
    var invalid = golden.*;
    invalid[10] = 127; // unknown dtype
    try t.expectError(error.InvalidEncoding, zgraph.decodeBinary(a, &invalid));
}

test "zgraph reads legacy op payloads and still emits v1 when extensions are defaulted" {
    const a = t.allocator;
    const prefix = "ZGRF\x01" ++ "\x02\x01\x01\x01" ++ // counts
        "\x00\x00\x00\x00\x00\x00\x00\x00" ++ // scalar f32 input, ValueId 0
        "\x01\x00\x02\x00\x00\x00\x00\x00" ++ // scalar f32 activation, ValueId 1
        "\x00"; // NodeId 0
    const suffix = "\x01\x01\x00\x00" ++ "\x00\x01"; // result, operands, epilogue, graph io
    inline for (.{
        .{ "\x02\x02\x01\x01\x01\x00\x00\x00\x00\x00\x00\x01\x01\x01\x01\x01", ir.Op{ .conv_nd = .{ .transposed = true, .output_padding = @splat(0) } } },
        .{ "\x0a\x00\x01\x08", ir.Op{ .fft = .{ .fft_len = 8, .hop_length = 0, .window = .none } } },
        .{ "\x0c\xff", ir.Op{ .scatter_add = .{ .axis = -1, .shared_indices = false } } },
        .{ "\x0e\x05\x00\x01\x02\x03\x04\x05\x00\x02", ir.Op{ .pad_slice_reshape = .{ .kind = .upsample_nearest, .scale_factor = 2, .coordinate_mode = .asymmetric, .nearest_mode = .floor } } },
    }) |case| {
        const bytes = prefix ++ case[0] ++ suffix;
        var graph = try zgraph.decodeBinary(a, bytes);
        defer graph.deinit();
        try t.expectEqualDeep(case[1], graph.nodes.items[0].op);
        const text = try zgraph.encodeJson(a, &graph);
        defer a.free(text);
        try t.expect(std.mem.startsWith(u8, text, "{\"version\":1,"));
        for ([_][]const u8{ "output_padding", "hop_length", "window", "shared_indices", "coordinate_mode", "nearest_mode" }) |field|
            try t.expect(std.mem.indexOf(u8, text, field) == null);
        var restored = try zgraph.decodeJson(a, text);
        defer restored.deinit();
        const reconstructed = try zgraph.encodeBinary(a, &restored);
        defer a.free(reconstructed);
        try t.expectEqualSlices(u8, bytes, reconstructed);
    }
}

test "zgraph v2 FFT payload has stable field offsets" {
    const a = t.allocator;
    const golden = "ZGRF\x02\x02\x01\x01\x01" ++ // counts
        "\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x02\x00\x00\x00\x00\x00" ++ // values
        "\x00\x0a\x00\x01\x08\x03\x01" ++ // FFT node, forward/real, length 8, hop 3, Hann
        "\x01\x01\x00\x00\x00\x01";
    var graph = try zgraph.decodeBinary(a, golden);
    defer graph.deinit();
    try t.expectEqualDeep(ir.FftAttr{ .fft_len = 8, .hop_length = 3, .window = .hann }, graph.nodes.items[0].op.fft);
    const bytes = try zgraph.encodeBinary(a, &graph);
    defer a.free(bytes);
    try t.expectEqualSlices(u8, golden, bytes);
    const json = try zgraph.encodeJson(a, &graph);
    defer a.free(json);
    const header = "{\"version\":";
    try t.expect(std.mem.startsWith(u8, json, header ++ "2,"));
    json[header.len] = '1';
    try t.expectError(error.InvalidGraph, zgraph.decodeJson(a, json));
}

test "zgraph rejects invalid SSA on write and read, including epilogue dependencies" {
    const a = t.allocator;
    var graph = try fixtureGraph();
    defer graph.deinit();
    const first = &graph.nodes.items[0];
    const second = &graph.nodes.items[1];
    const operand = first.inputs[0];
    first.inputs[0] = second.output; // use before definition
    try t.expectError(error.InvalidGraph, zgraph.encodeBinary(a, &graph));
    first.inputs[0] = operand;
    const saved_op = first.epilogue.ops[1];
    first.epilogue.ops[1] = .{ .add_bias = second.output };
    graph.values.items[second.output].kind = .state; // a later producer is not an implicit binding
    try t.expectError(error.InvalidGraph, zgraph.encodeJson(a, &graph));
    first.epilogue.ops[1] = saved_op;
    const node_id = second.id;
    second.id = first.id; // IDs must match their array indices
    try t.expectError(error.InvalidGraph, zgraph.encodeJson(a, &graph));
    second.id = node_id;
    // Duplicate the terminal result with no resulting undefined or late use.
    _ = try graph.addNode(.{ .unary = .neg }, &.{operand}, graph.graph_outputs.items[0]);
    try t.expectError(error.InvalidGraph, zgraph.encodeBinary(a, &graph));

    try t.expectError(error.InvalidGraph, zgraph.decodeBinary(
        a,
        "ZGRF\x01\x01\x00\x00\x01" ++ "\x00\x00\x02\x00\x00\x00\x00\x00" ++ "\x00",
    ));
    try t.expectError(error.InvalidGraph, zgraph.decodeJson(a,
        \\{"version":1,"values":[{"id":0,"dtype":"f32","shape":[]}],"nodes":[],"inputs":[],"outputs":[0]}
    ));
}

/// Assert ordered SSA on frontend lowerings independently of serialization.
fn expectSsa(graph: *const ir.Graph) !void {
    try graph.validate();
    const known = try t.allocator.alloc(bool, graph.values.items.len);
    defer t.allocator.free(known);
    for (graph.values.items, 0..) |value, id| {
        try t.expectEqual(id, value.id);
        known[id] = false;
    }
    for (graph.graph_inputs.items) |id| known[id] = true;
    for (graph.nodes.items, 0..) |node, id| {
        try t.expectEqual(id, node.id);
        for (node.inputSlice()) |input| try expectDefined(graph, known, input);
        for (node.epilogue.slice()) |op| switch (op) {
            .add_bias, .mul_scale, .add_residual => |input| try expectDefined(graph, known, input),
            else => {},
        };
        try t.expect(!known[node.output]);
        known[node.output] = true;
    }
    for (graph.graph_outputs.items) |id| try expectDefined(graph, known, id);
}

fn expectDefined(graph: *const ir.Graph, known: []bool, id: ir.ValueId) !void {
    try t.expect(known[id] or switch (graph.values.items[id].kind) {
        .weight, .constant, .state => true,
        else => false,
    });
}

// Use real tensor-role spelling and packing geometry, but deliberately small
// model widths. Offsets describe logical files; there are no tensor payloads.
const FixtureTensor = struct { []const u8, enum { F16, BF16, F32, I16, I32, I64, U8, F8_E4M3 }, []const u64 };

const FixtureHeader = struct {
    json: std.Io.Writer.Allocating,
    offset: u64 = 0,

    fn init(metadata: []const u8) !FixtureHeader {
        var self: FixtureHeader = .{ .json = .init(t.allocator) };
        errdefer self.json.deinit();
        try self.json.writer.print("{{\"__metadata__\":{s}", .{metadata});
        return self;
    }

    fn deinit(self: *FixtureHeader) void {
        self.json.deinit();
    }

    fn add(self: *FixtureHeader, prefix: []const u8, tensors: []const FixtureTensor) !void {
        const w = &self.json.writer;
        for (tensors) |tensor| {
            const name, const dtype, const dims = tensor;
            try w.print(",\"{s}{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ prefix, name, @tagName(dtype) });
            var bytes: u64 = switch (dtype) {
                .U8, .F8_E4M3 => 1,
                .F16, .BF16, .I16 => 2,
                .F32, .I32 => 4,
                .I64 => 8,
            };
            for (dims, 0..) |dim, i| {
                if (i != 0) try w.writeByte(',');
                try w.print("{d}", .{dim});
                bytes *= dim;
            }
            const end = self.offset + bytes;
            try w.print("],\"data_offsets\":[{d},{d}]}}", .{ self.offset, end });
            self.offset = end;
        }
    }

    fn parse(self: *FixtureHeader, shard: u32) !safetensors.Weights {
        try self.json.writer.writeByte('}');
        const json = self.json.written();
        return safetensors.parseHeader(t.allocator, json, 8 + @as(u64, json.len) + self.offset, .{ .storage_shard = shard });
    }

    fn writeFile(self: *FixtureHeader, dir: std.Io.Dir, name: []const u8) !void {
        try self.json.writer.writeByte('}');
        const bytes = self.json.written();
        const file = try dir.createFile(t.io, name, .{});
        defer file.close(t.io);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, bytes.len, .little);
        try file.writePositionalAll(t.io, &len, 0);
        try file.writePositionalAll(t.io, bytes, len.len);
        try file.setLength(t.io, len.len + bytes.len + self.offset);
    }

    fn nvfp4(self: *FixtureHeader, stem: []const u8, n: u64, k: u64) !void {
        try self.add(stem, &.{
            .{ ".weight", .U8, &.{ n, k / 2 } },
            .{ ".weight_scale", .F8_E4M3, &.{ n, k / 16 } },
            .{ ".weight_scale_2", .F32, &.{} },
            .{ ".input_scale", .F32, &.{} },
        });
    }

    fn exl3(self: *FixtureHeader, stem: []const u8, n: u64, k: u64, words: u64) !void {
        try self.add(stem, &.{
            .{ ".trellis", .I16, &.{ k / 16, n / 16, words } },
            .{ ".suh", .F16, &.{k} },
            .{ ".svh", .F16, &.{n} },
            .{ ".out_scales", .F16, &.{n} },
            .{ ".mul1", .I32, &.{} },
        });
    }
};

fn buildStructural(graph: *ir.Graph, shards: []const *const safetensors.Weights, config_json: []const u8, quant_json: ?[]const u8, hple: ?*FixtureHple) !usize {
    const config = try std.json.parseFromSlice(std.json.Value, t.allocator, config_json, .{});
    defer config.deinit();
    const quant = if (quant_json) |json| try std.json.parseFromSlice(std.json.Value, t.allocator, json, .{}) else null;
    defer if (quant) |parsed| parsed.deinit();
    var checkpoint = safetensors.Checkpoint.init(t.allocator);
    defer checkpoint.deinit();
    for (shards) |shard| try checkpoint.addShard(shard);
    if (hple) |file| try checkpoint.setHple(file.fileIo(), FixtureHple.name, FixtureHple.shard);
    const topology = (try checkpoint.build(graph, config.value, if (quant) |parsed| parsed.value else null)) orelse return error.MissingTopology;
    return topology.layers;
}

/// Traverse SSA dependencies, including fused epilogues. The caller checks
/// SSA before using this helper. Merely emitting a disconnected op must not
/// be enough to pass any structural test.
fn structuralAncestors(graph: *const ir.Graph, value: ir.ValueId) ![]bool {
    const live = try t.allocator.alloc(bool, graph.values.items.len);
    @memset(live, false);
    live[value] = true;
    var it = std.mem.reverseIterator(graph.nodes.items);
    while (it.next()) |node| if (live[node.output]) {
        for (node.inputSlice()) |id| live[id] = true;
        for (node.epilogue.slice()) |ep| switch (ep) {
            .add_bias, .mul_scale, .add_residual => |id| live[id] = true,
            else => {},
        };
    };
    return live;
}

fn structuralLogits(graph: *const ir.Graph, vocab: u64) ![]bool {
    try expectSsa(graph);
    try t.expectEqual(@as(usize, 1), graph.graph_outputs.items.len);
    const logits = graph.values.items[graph.graph_outputs.items[0]];
    try t.expectEqual(ir.ValueKind.activation, logits.kind);
    try t.expect(logits.dtype.isFloat());
    try t.expect(logits.shape.rank > 0);
    try t.expectEqual(ir.Dim{ .static = vocab }, logits.shape.slice()[logits.shape.rank - 1]);
    const live = try structuralAncestors(graph, logits.id);
    errdefer t.allocator.free(live);
    for (graph.graph_inputs.items) |id| {
        const input = graph.values.items[id];
        if (live[id] and (input.dtype == .i32 or input.dtype == .u32)) return live;
    }
    return error.NoTokenDependency;
}

fn structuralBinding(graph: *const ir.Graph, shard: u32, offset: u64, bytes: u64) !ir.ValueId {
    for (graph.values.items) |desc| {
        if (desc.kind == .weight and desc.storage_shard == shard and desc.storage_offset == offset and desc.storage_bytes == bytes) return desc.id;
    }
    return error.MissingStorageBinding;
}

fn structuralWeight(graph: *const ir.Graph, live: []const bool, weights: *const safetensors.Weights, name: []const u8) !ir.ValueId {
    const tensor = weights.get(name) orelse return error.MissingFixtureWeight;
    const src = tensor.desc;
    const id = structuralBinding(graph, src.storage_shard, src.storage_offset, src.storage_bytes) catch |err| {
        std.debug.print("missing graph binding for {s}\n", .{name});
        return err;
    };
    if (!live[id]) {
        std.debug.print("unused graph binding for {s}\n", .{name});
        return error.DisconnectedWeight;
    }
    return id;
}

fn expectPacked(graph: *const ir.Graph, id: ir.ValueId, codec: quant_codec.CodecId, dims: []const u64, bytes: u64) !void {
    const packed_weight = graph.values.items[id];
    try t.expectEqual(ir.DType.packed_quant, packed_weight.dtype);
    try t.expectEqual(@backingInt(codec), packed_weight.codec_id);
    try t.expectEqual(ir.Shape.fromStatic(dims), packed_weight.shape);
    try t.expectEqual(bytes, packed_weight.storage_bytes);
}

fn structuralOp(graph: *const ir.Graph, live: []const bool, op: std.meta.Tag(ir.Op), dependencies: []const ir.ValueId) !*const ir.Node {
    nodes: for (graph.nodes.items) |*node| {
        if (!live[node.output] or std.meta.activeTag(node.op) != op) continue;
        const ancestors = try structuralAncestors(graph, node.output);
        defer t.allocator.free(ancestors);
        for (dependencies) |id| if (!ancestors[id]) continue :nodes;
        return node;
    }
    std.debug.print("no live {s} consuming the requested dependencies\n", .{@tagName(op)});
    return error.MissingStructuralOp;
}

test "safetensors SSM feeds a depthwise convolution into a non-delta scan" {
    var header = try FixtureHeader.init("{\"format\":\"pt\",\"lm_head.weight\":\"backbone.embeddings.weight\"}");
    defer header.deinit();
    const mixer = "backbone.layers.0.mixer.";
    try header.add("backbone.", &.{
        .{ "embeddings.weight", .F16, &.{ 48, 16 } },
        .{ "layers.0.norm.weight", .F16, &.{16} },
        .{ "norm_f.weight", .F16, &.{16} },
    });
    try header.add(mixer, &.{
        .{ "in_proj.weight", .F16, &.{ 76, 16 } },
        .{ "conv1d.weight", .F16, &.{ 40, 1, 4 } },
        .{ "conv1d.bias", .F16, &.{40} },
        .{ "A_log", .F16, &.{4} },
        .{ "D", .F16, &.{4} },
        .{ "dt_bias", .F16, &.{4} },
        .{ "norm.weight", .F16, &.{32} },
        .{ "out_proj.weight", .F16, &.{ 16, 32 } },
    });
    var weights = try header.parse(7);
    defer weights.deinit();
    var graph = ir.Graph.init(t.allocator);
    defer graph.deinit();
    const layers = try buildStructural(&graph, &.{&weights},
        \\{"model_type":"unrecognized","num_hidden_layers":1,"hidden_size":16,"vocab_size":48,
        \\ "expand":2,"num_heads":4,"head_dim":8,"state_size":4,"n_groups":1,"conv_kernel":4,
        \\ "hidden_act":"silu","rms_norm":true,"use_conv_bias":true,"tie_word_embeddings":true}
    , null, null);
    try t.expectEqual(@as(usize, 1), layers);
    const live = try structuralLogits(&graph, 48);
    defer t.allocator.free(live);
    const embed = try structuralWeight(&graph, live, &weights, "backbone.embeddings.weight");
    const in_proj = try structuralWeight(&graph, live, &weights, mixer ++ "in_proj.weight");
    const conv_weight = try structuralWeight(&graph, live, &weights, mixer ++ "conv1d.weight");
    const conv_bias = try structuralWeight(&graph, live, &weights, mixer ++ "conv1d.bias");
    const conv = try structuralOp(&graph, live, .conv_nd, &.{ embed, in_proj, conv_weight });
    try t.expectEqual(@as(u8, 1), conv.op.conv_nd.spatial_rank);
    try t.expectEqual(@as(u32, 40), conv.op.conv_nd.groups);
    const a_log = try structuralWeight(&graph, live, &weights, mixer ++ "A_log");
    const dt_bias = try structuralWeight(&graph, live, &weights, mixer ++ "dt_bias");
    const scan = try structuralOp(&graph, live, .scan_linear, &.{ conv.output, conv_bias, a_log, dt_bias });
    try t.expect(!scan.op.scan_linear.delta_rule);
    try t.expect(!scan.op.scan_linear.reverse);
    const out_proj = try structuralWeight(&graph, live, &weights, mixer ++ "out_proj.weight");
    _ = try structuralOp(&graph, live, .matmul, &.{ scan.output, out_proj });
    for (graph.nodes.items) |node| try t.expect(node.op != .sdpa);
}

test "safetensors packed ternary projection joins its other-shard scale before grouped-query attention" {
    const layer = "model.layers.0.";
    const q = layer ++ "self_attn.q_proj";
    var header = try FixtureHeader.init("{\"format\":\"pt\"}");
    defer header.deinit();
    try header.add("model.", &.{
        .{ "embed_tokens.weight", .BF16, &.{ 96, 128 } },
        .{ "norm.weight", .BF16, &.{128} },
    });
    try header.add(layer, &.{
        .{ "input_layernorm.weight", .BF16, &.{128} },
        .{ "post_attention_layernorm.weight", .BF16, &.{128} },
        .{ "self_attn.attn_sub_norm.weight", .BF16, &.{128} },
        .{ "mlp.ffn_sub_norm.weight", .BF16, &.{256} },
        .{ "self_attn.q_proj.weight", .U8, &.{ 32, 128 } },
        .{ "self_attn.k_proj.weight", .U8, &.{ 16, 128 } },
        .{ "self_attn.v_proj.weight", .U8, &.{ 16, 128 } },
        .{ "self_attn.o_proj.weight", .U8, &.{ 32, 128 } },
        .{ "mlp.gate_proj.weight", .U8, &.{ 64, 128 } },
        .{ "mlp.up_proj.weight", .U8, &.{ 64, 128 } },
        .{ "mlp.down_proj.weight", .U8, &.{ 32, 256 } },
    });
    var scales_header = try FixtureHeader.init("{\"format\":\"pt\"}");
    defer scales_header.deinit();
    try scales_header.add(layer, &.{
        .{ "self_attn.q_proj.weight_scale", .BF16, &.{1} },
        .{ "self_attn.k_proj.weight_scale", .BF16, &.{1} },
        .{ "self_attn.v_proj.weight_scale", .BF16, &.{1} },
        .{ "self_attn.o_proj.weight_scale", .BF16, &.{1} },
        .{ "mlp.gate_proj.weight_scale", .BF16, &.{1} },
        .{ "mlp.up_proj.weight_scale", .BF16, &.{1} },
        .{ "mlp.down_proj.weight_scale", .BF16, &.{1} },
    });
    var weights = try header.parse(3);
    defer weights.deinit();
    var scales = try scales_header.parse(11);
    defer scales.deinit();
    var graph = ir.Graph.init(t.allocator);
    defer graph.deinit();
    const layers = try buildStructural(&graph, &.{ &scales, &weights },
        \\{"model_type":"unrecognized","num_hidden_layers":1,"hidden_size":128,"vocab_size":96,
        \\ "num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":256,"hidden_act":"relu2",
        \\ "rms_norm_eps":0.00001,"rope_theta":500000,"tie_word_embeddings":true,
        \\ "quantization_config":{"quantization_mode":"offline"}}
    , null, null);
    try t.expectEqual(@as(usize, 1), layers);
    const live = try structuralLogits(&graph, 96);
    defer t.allocator.free(live);
    const qw = try structuralWeight(&graph, live, &weights, q ++ ".weight");
    const qs = try structuralWeight(&graph, live, &scales, q ++ ".weight_scale");
    try expectPacked(&graph, qw, .ternary_i2_s, &.{ 128, 128 }, 4096);
    try t.expectEqual(ir.Shape.fromStatic(&.{1}), graph.values.items[qs].shape);
    const kw = try structuralWeight(&graph, live, &weights, layer ++ "self_attn.k_proj.weight");
    try expectPacked(&graph, kw, .ternary_i2_s, &.{ 64, 128 }, 2048);
    const vw = try structuralWeight(&graph, live, &weights, layer ++ "self_attn.v_proj.weight");
    const sdpa = try structuralOp(&graph, live, .sdpa, &.{ qw, qs, kw, vw });
    try t.expect(sdpa.op.sdpa.causal);
    try t.expectEqual(@as(u32, 2), sdpa.op.sdpa.kv_heads);
    const down = try structuralWeight(&graph, live, &weights, layer ++ "mlp.down_proj.weight");
    const down_scale = try structuralWeight(&graph, live, &scales, layer ++ "mlp.down_proj.weight_scale");
    try expectPacked(&graph, down, .ternary_i2_s, &.{ 128, 256 }, 8192);
    _ = try structuralOp(&graph, live, .matmul, &.{ sdpa.output, down, down_scale });
}

const language = "model.language_model.";

fn addHybridLayer(header: *FixtureHeader, layer: usize, attention: bool) !void {
    var buf: [128]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, language ++ "layers.{d}.", .{layer});
    try header.add(prefix, &.{
        .{ "operator_norm.weight", .BF16, &.{32} },
        .{ "ffn_norm.weight", .BF16, &.{32} },
        .{ "post_operator_norm.weight", .BF16, &.{32} },
        .{ "post_ffn_norm.weight", .BF16, &.{32} },
    });
    if (attention) {
        try header.add(prefix, &.{
            .{ "self_attn.q_proj.weight", .BF16, &.{ 32, 32 } },
            .{ "self_attn.k_proj.weight", .BF16, &.{ 16, 32 } },
            .{ "self_attn.v_proj.weight", .BF16, &.{ 16, 32 } },
            .{ "self_attn.o_proj.weight", .BF16, &.{ 32, 32 } },
            .{ "self_attn.gate_proj.weight", .BF16, &.{ 2, 32 } },
            .{ "self_attn.q_norm.weight", .BF16, &.{16} },
            .{ "self_attn.k_norm.weight", .BF16, &.{16} },
        });
    } else {
        try header.add(prefix, &.{
            .{ "conv.conv.weight", .BF16, &.{ 32, 1, 7 } },
            .{ "conv.in_proj.weight", .BF16, &.{ 96, 32 } },
            .{ "conv.out_proj.weight", .BF16, &.{ 32, 32 } },
        });
    }
    var stem: [128]u8 = undefined;
    try header.nvfp4(try std.fmt.bufPrint(&stem, "{s}feed_forward.w1", .{prefix}), 64, 32);
    try header.nvfp4(try std.fmt.bufPrint(&stem, "{s}feed_forward.w2", .{prefix}), 32, 64);
    try header.nvfp4(try std.fmt.bufPrint(&stem, "{s}feed_forward.w3", .{prefix}), 64, 32);
}

test "safetensors NVFP4 hybrid preserves quantized FFN scales and dense conv, full and sliding attention" {
    var header = try FixtureHeader.init("{\"format\":\"pt\"}");
    defer header.deinit();
    try header.add(language, &.{
        .{ "embed_tokens.weight", .BF16, &.{ 80, 32 } },
        .{ "embedding_norm.weight", .BF16, &.{32} },
    });
    try addHybridLayer(&header, 0, false);
    try addHybridLayer(&header, 1, true);
    try addHybridLayer(&header, 2, true);
    var weights = try header.parse(4);
    defer weights.deinit();
    var graph = ir.Graph.init(t.allocator);
    defer graph.deinit();
    const layers = try buildStructural(&graph, &.{&weights},
        \\{"model_type":"unrecognized","tie_word_embeddings":true,"text_config":{
        \\ "num_hidden_layers":3,"layer_types":["conv","full_attention","sliding_attention"],
        \\ "hidden_size":32,"intermediate_size":64,"vocab_size":80,"num_attention_heads":2,"num_key_value_heads":1,
        \\ "head_dim":16,"sliding_window":8,"conv_L_cache":7,"conv_bias":false,"tie_word_embeddings":true,
        \\ "use_sandwich_norm":true,"rope_parameters":{"full_attention":{"rope_theta":1000000,"partial_rotary_factor":0.5},
        \\ "sliding_attention":{"rope_theta":10000}}}}
    ,
        \\{"quantization":{"quant_algo":"NVFP4","group_size":16,"exclude_modules":["lm_head",
        \\ "model.language_model.embed_tokens","model.language_model.layers.0.conv*",
        \\ "model.language_model.layers.1.self_attn*","model.language_model.layers.2.self_attn*"]}}
    , null);
    try t.expectEqual(@as(usize, 3), layers);
    const live = try structuralLogits(&graph, 80);
    defer t.allocator.free(live);
    const conv_weight = try structuralWeight(&graph, live, &weights, language ++ "layers.0.conv.conv.weight");
    const conv = try structuralOp(&graph, live, .conv_nd, &.{conv_weight});
    try t.expectEqual(@as(u8, 1), conv.op.conv_nd.spatial_rank);
    try t.expectEqual(@as(u32, 32), conv.op.conv_nd.groups);
    try t.expectEqual(ir.DType.bf16, graph.values.items[conv_weight].dtype);
    const w1 = language ++ "layers.0.feed_forward.w1";
    const proj = try structuralWeight(&graph, live, &weights, w1 ++ ".weight");
    const microscale = try structuralWeight(&graph, live, &weights, w1 ++ ".weight_scale");
    const outer_scale = try structuralWeight(&graph, live, &weights, w1 ++ ".weight_scale_2");
    try expectPacked(&graph, proj, .nvfp4_e2m1, &.{ 64, 32 }, 1024);
    try expectPacked(&graph, microscale, .fp8_e4m3, &.{ 64, 2 }, 128);
    try t.expectEqual(ir.Shape.fromStatic(&.{}), graph.values.items[outer_scale].shape);
    const full_q = try structuralWeight(&graph, live, &weights, language ++ "layers.1.self_attn.q_proj.weight");
    const full = try structuralOp(&graph, live, .sdpa, &.{ conv.output, proj, microscale, outer_scale, full_q });
    try t.expectEqual(ir.DType.bf16, graph.values.items[full_q].dtype);
    try t.expectEqual(@as(u32, 0), full.op.sdpa.sliding_window);
    const sliding_k = try structuralWeight(&graph, live, &weights, language ++ "layers.2.self_attn.k_proj.weight");
    const sliding = try structuralOp(&graph, live, .sdpa, &.{ full.output, sliding_k });
    try t.expect(sliding.op.sdpa.causal);
    try t.expectEqual(@as(u32, 1), sliding.op.sdpa.kv_heads);
    try t.expectEqual(@as(u32, 8), sliding.op.sdpa.sliding_window);
}

/// PAL-only synthetic HPLE0001 file. It can report a multi-GB logical table,
/// but no row payload is allocated or permitted to be read by the frontend.
const FixtureHple = struct {
    opened: bool = false,
    read_header: bool = false,
    logical_size: u64 = file_bytes,

    const name = "fixture.hple";
    const shard: u32 = 19;
    const rows = 200_000_000;
    const dim = 128;
    const stride = 50;
    const data_offset = 256;
    const file_bytes = data_offset + rows * stride;
    const json =
        \\{"bpw":3,"seed":777,"num_rows":200000000,"dim":128,"block_size":128,"n_blocks":1,
        \\ "code_bytes_per_row":48,"scale_bytes_per_row":2,"row_bytes":50,"data_offset":256}
    ;
    const wire = blk: {
        var buf: [data_offset]u8 = @splat(0);
        @memcpy(buf[0..8], "HPLE0001");
        std.mem.writeInt(u32, buf[8..12], json.len, .little);
        @memcpy(buf[12..][0..json.len], json);
        break :blk buf;
    };
    const vtable: v2.pal.FileIo.VTable = .{
        .open_read = open,
        .close = close,
        .file_size = size,
        .pread_all = pread,
        .map_read_only = map,
    };

    fn fileIo(self: *FixtureHple) v2.pal.FileIo {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn open(ctx: *anyopaque, path: []const u8) !*anyopaque {
        const self: *FixtureHple = @ptrCast(@alignCast(ctx));
        if (self.opened or !std.mem.eql(u8, path, name)) return error.UnexpectedFixtureOpen;
        self.opened = true;
        return ctx;
    }

    fn close(ctx: *anyopaque, handle: *anyopaque) void {
        const self: *FixtureHple = @ptrCast(@alignCast(ctx));
        std.debug.assert(ctx == handle and self.opened);
        self.opened = false;
    }

    fn size(ctx: *anyopaque, handle: *anyopaque) !u64 {
        const self: *FixtureHple = @ptrCast(@alignCast(ctx));
        if (ctx != handle or !self.opened) return error.UnexpectedFixtureSize;
        return self.logical_size;
    }

    fn pread(ctx: *anyopaque, handle: *anyopaque, offset: u64, dst: []u8) !void {
        const self: *FixtureHple = @ptrCast(@alignCast(ctx));
        if (ctx != handle or !self.opened) return error.UnexpectedFixtureRead;
        if (offset > wire.len or dst.len > wire.len - offset) return error.UnexpectedRowRead;
        const start: usize = @intCast(offset);
        @memcpy(dst, wire[start..][0..dst.len]);
        self.read_header = self.read_header or start + dst.len >= 12 + json.len;
    }

    fn map(_: *anyopaque, _: *anyopaque, _: usize) !v2.pal.MappedRegion {
        return error.UnexpectedFixtureMap;
    }
};

test "safetensors rejects an HPLE row span extending past its logical file" {
    var hple: FixtureHple = .{ .logical_size = FixtureHple.file_bytes - 1 };
    var checkpoint = safetensors.Checkpoint.init(t.allocator);
    defer checkpoint.deinit();
    try t.expectError(error.InvalidHpleLayout, checkpoint.setHple(hple.fileIo(), FixtureHple.name, FixtureHple.shard));
    try t.expect(hple.read_header);
    try t.expect(!hple.opened);
}

fn writeEngram(dir: std.Io.Dir, name: []const u8, layer: usize) !void {
    var header: [256]u8 = @splat(0);
    @memcpy(header[0..8], "HPLE0001");
    const data = try std.fmt.bufPrint(header[12..], "{{\"layer_idx\":{d},\"num_rows\":8,\"dim\":128,\"n_blocks\":1,\"block_size\":128,\"bpw\":3,\"seed\":777," ++
        "\"code_bytes_per_row\":48,\"scale_bytes_per_row\":2,\"row_bytes\":50,\"data_offset\":256}}", .{layer});
    std.mem.writeInt(u32, header[8..12], @intCast(data.len), .little);
    const file = try dir.createFile(t.io, name, .{});
    defer file.close(t.io);
    try file.writePositionalAll(t.io, &header, 0);
    try file.setLength(t.io, 256 + 8 * 50);
    try file.writePositionalAll(t.io, &.{0x5a}, 256);
}

// The exact native role layout is deliberately used here: shared latent KV,
// split output LoRA groups, threaded mHC, separate w1/w2/w3 trellises, and
// independently addressed HPLE row tables. No payloads need to be decoded.
test "safetensors windowed MLA and 384-expert EXL3 route through indexed HPLE mappings" {
    const t0 = v2.host.clock.nowNs();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = tmp.dir;
    var inventory = try FixtureHeader.init("{}");
    defer inventory.deinit();
    try inventory.add("", &.{ .{ "embed.weight", .BF16, &.{ 32, 32 } }, .{ "norm.weight", .BF16, &.{32} } });
    try inventory.exl3("head", 32, 32, 24);
    for (0..2) |layer| {
        var buf: [128]u8 = undefined;
        const stem = try std.fmt.bufPrint(&buf, "layers.{d}.", .{layer});
        try inventory.add(stem, &.{
            .{ "attn.q_norm.weight", .BF16, &.{16} },   .{ "attn.kv_norm.weight", .BF16, &.{16} },
            .{ "attn.attn_sink", .F32, &.{2} },         .{ "attn_norm.weight", .BF16, &.{32} },
            .{ "ffn_norm.weight", .BF16, &.{32} },      .{ "hc_attn_fn", .F32, &.{ 24, 128 } },
            .{ "hc_attn_scale", .F32, &.{3} },          .{ "hc_attn_base", .F32, &.{24} },
            .{ "hc_ffn_fn", .F32, &.{ 24, 128 } },      .{ "hc_ffn_scale", .F32, &.{3} },
            .{ "hc_ffn_base", .F32, &.{24} },           .{ "ffn.gate.weight", .BF16, &.{ 384, 32 } },
            .{ "ffn.gate.bias", .F32, &.{384} },        .{ "engram.q_weight", .BF16, &.{ 4, 32 } },
            .{ "engram.k_weight", .BF16, &.{ 4, 32 } },
        });
        var role: [192]u8 = undefined;
        for ([_]struct { []const u8, u64, u64 }{
            .{ "attn.wq_a", 16, 32 },             .{ "attn.wq_b", 32, 16 },             .{ "attn.wkv", 16, 32 },
            .{ "attn.wo_a.slice.0", 16, 16 },     .{ "attn.wo_a.slice.1", 16, 16 },     .{ "attn.wo_b", 32, 32 },
            .{ "ffn.shared_experts.w1", 16, 32 }, .{ "ffn.shared_experts.w2", 32, 16 }, .{ "ffn.shared_experts.w3", 16, 32 },
            .{ "engram.wkv", 160, 256 },
        }) |p| try inventory.exl3(try std.fmt.bufPrint(&role, "{s}{s}", .{ stem, p[0] }), p[1], p[2], 24);
        for (0..384) |expert| for ([_]struct { []const u8, u64, u64 }{
            .{ "w1", 16, 32 }, .{ "w2", 32, 16 }, .{ "w3", 16, 32 },
        }) |p| try inventory.exl3(try std.fmt.bufPrint(&role, "{s}ffn.experts.{d}.{s}", .{ stem, expert, p[0] }), p[1], p[2], if (expert % 2 == 0) 16 else 24);
    }
    try inventory.writeFile(dir, "model.safetensors");
    // Filenames deliberately sort backwards relative to semantic layer order.
    try writeEngram(dir, "a.hple", 1);
    try writeEngram(dir, "z.hple", 0);
    const config =
        \\{"text_config":{"num_hidden_layers":2,"hidden_size":32,"vocab_size":32,"q_lora_rank":16,
        \\"head_dim":16,"num_attention_heads":2,"qk_rope_head_dim":8,"o_groups":2,"o_lora_rank":16,"sliding_window":8,
        \\"compress_ratios":[0,0],"hc_mult":4,"hc_sinkhorn_iters":2,"n_routed_experts":384,"num_experts_per_tok":6,
        \\"moe_intermediate_size":16,"scoring_func":"sqrtsoftplus","swiglu_limit":8,
        \\"engram_layer_ids":[0,1],"engram_num_embeddings":[8,8],"engram_n_heads":2,"engram_head_dim":128}}
    ;
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    const path = try dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    const start = v2.host.clock.nowNs();
    var src = try v2.source.load(t.allocator, t.io, path);
    defer src.deinit();
    const ns = v2.host.clock.nowNs() -| start;
    const g = &src.graph;
    try t.expectEqual(.latent_moe, src.topology.?.kind);
    try t.expectEqual(@as(usize, 2), src.topology.?.layers);
    const live = try structuralLogits(g, 32);
    defer t.allocator.free(live);
    var mapped: usize = 0;
    var routes: usize = 0;
    var hple: usize = 0;
    var contractions: usize = 0;
    var table = try src.mapWeights(t.allocator);
    defer table.deinit();
    for (src.bindings, 0..) |binding, i| if (binding == .file_range) {
        const bytes = (try table.get(@intCast(i))).?;
        try t.expectEqual(bytes.ptr, table.regions[binding.file_range.shard].ptr + binding.file_range.offset);
        mapped += 1;
    };
    for (g.nodes.items) |node| if (live[node.output]) switch (node.op) {
        .grouped_matmul => routes += 1,
        .matmul => if (g.values.items[node.output].shape.rank == 3) {
            contractions += 1;
        },
        .gather => if (g.values.items[node.inputs[0]].codec_id == @backingInt(quant_codec.CodecId.hple_3b)) {
            const desc = g.values.items[node.inputs[0]];
            try t.expectEqual(@as(u32, if (hple == 0) 2 else 1), desc.storage_shard);
            try t.expectEqual(@as(u8, 0x5a), (try table.get(desc.id)).?[0]);
            hple += 1;
        },
        else => {},
    };
    try t.expectEqual(@as(usize, 2 * 3 * 384), routes);
    try t.expectEqual(@as(usize, 2), hple);
    try t.expectEqual(@as(usize, 8), contractions);
    const bound = try table.verifyBindings();
    try t.expectEqual(@as(usize, 11_659), mapped);
    // Opt-in timings include actual header parse and SSA verification, not
    // synthetic file generation. No benchmark time threshold is asserted.
    if (std.c.getenv("ZORD_V2_REPORT_FIXTURE") != null) std.debug.print(
        "latent_moe layers=2 nodes={d} bound_tensors={d} mapped_tensors={d} load_verify_ns={d} fixture_total_ns={d}\n",
        .{ g.nodes.items.len, bound, mapped, ns, v2.host.clock.nowNs() -| t0 },
    );
    try writeEngram(dir, "bad.hple", 0);
    try t.expectError(error.AmbiguousHple, v2.source.load(t.allocator, t.io, path));
}

fn liveMedia(path: []const u8, kind: safetensors.GraphKind, layers: usize, spatial_rank: u8) !void {
    var src = try v2.source.load(t.allocator, t.io, path);
    defer src.deinit();
    const g = &src.graph;
    try t.expectEqual(kind, src.topology.?.kind);
    try t.expectEqual(layers, src.topology.?.layers);
    try expectSsa(g);
    var table = try src.mapWeights(t.allocator);
    defer table.deinit();
    try t.expect(try table.verifyBindings() != 0);
    const live = try t.allocator.alloc(bool, g.values.items.len);
    defer t.allocator.free(live);
    @memset(live, false);
    for (g.graph_outputs.items) |id| {
        const ancestors = try structuralAncestors(g, id);
        defer t.allocator.free(ancestors);
        for (live, ancestors) |*dst, flag_| dst.* = dst.* or flag_;
    }
    var conv_count: usize = 0;
    var cross: usize = 0;
    var bidir: usize = 0;
    var resize: usize = 0;
    var causal: usize = 0;
    for (g.nodes.items) |node| if (live[node.output]) switch (node.op) {
        .conv_nd => |attr| if (attr.spatial_rank == spatial_rank) {
            conv_count += 1;
            if (attr.pads[0] > attr.pads[3]) causal += 1;
        },
        .sdpa => |attr| if (!attr.causal) {
            bidir += 1;
            const query = g.values.items[node.inputs[0]];
            const keys = g.values.items[node.inputs[1]];
            if (!query.shape.dims[1].eql(keys.shape.dims[1])) cross += 1;
        },
        .pad_slice_reshape => |attr| if (attr.kind == .upsample_nearest) {
            resize += 1;
        },
        else => {},
    };
    try t.expect(conv_count != 0 and bidir != 0);
    switch (kind) {
        .audio_encoder_decoder, .video_denoiser => try t.expect(cross != 0),
        .video_generation => try t.expect(cross != 0 and resize != 0 and causal != 0),
        .image_autoencoder => try t.expect(resize != 0),
        .video_encoder_predictor => try t.expectEqual(layers, bidir),
        else => unreachable,
    }
}

fn suiteMedia(name: []const u8, kind: safetensors.GraphKind, layers: usize, spatial_rank: u8) !void {
    const suite = std.c.getenv("ZORD_V2_MEDIA_SUITE") orelse return error.SkipZigTest;
    const path = try std.fs.path.join(t.allocator, &.{ std.mem.span(suite), name });
    defer t.allocator.free(path);
    try liveMedia(path, kind, layers, spatial_rank);
}

test "live media audio convolution and cross attention" {
    try suiteMedia("audio_asr_whisper_v3_turbo", .audio_encoder_decoder, 36, 1);
}

test "live media image VAE residual and upsample" {
    try suiteMedia("vae2d_sdxl", .image_autoencoder, 32, 2);
}

test "live media video tubelets and bidirectional encoder/predictor" {
    try suiteMedia("world_vjepa2_vitl", .video_encoder_predictor, 36, 3);
}

test "live media video DiT patchification and text conditioning" {
    try suiteMedia("video_gen_wan21_1.3b", .video_denoiser, 30, 3);
}

test "live media video DiT plus causal VAE after safetensors export" {
    const path = std.c.getenv("ZORD_V2_VIDEO_COMBINED") orelse return error.SkipZigTest;
    try liveMedia(std.mem.span(path), .video_generation, 62, 3);
}

fn addHyperConnection(header: *FixtureHeader, stem: []const u8, inject: bool) !void {
    try header.add(stem, &.{
        .{ ".hc_norm.weight", .BF16, &.{128} },
        .{ ".input_mix_weight_down.weight", .BF16, &.{ 8, 128 } },
        .{ ".input_mix_weight_up.weight", .BF16, &.{ 128, 8 } },
    });
    if (inject) try header.add(stem, &.{.{ ".block_inject_weight.weight", .BF16, &.{ 4, 128 } }});
}

fn addMoe(header: *FixtureHeader, experts: *FixtureHeader, layer: usize) !void {
    var stem: [128]u8 = undefined;
    try addHyperConnection(header, try std.fmt.bufPrint(&stem, language ++ "layers.{d}.attn_hyper_connection", .{layer}), true);
    try addHyperConnection(header, try std.fmt.bufPrint(&stem, language ++ "layers.{d}.mlp_hyper_connection", .{layer}), true);
    try header.add(try std.fmt.bufPrint(&stem, language ++ "layers.{d}.mlp", .{layer}), &.{
        .{ ".gate.weight", .BF16, &.{ 3, 32 } },
        .{ ".shared_expert_gate.weight", .BF16, &.{ 1, 32 } },
    });
    try header.exl3(try std.fmt.bufPrint(&stem, language ++ "layers.{d}.mlp.shared_expert.gate_proj", .{layer}), 16, 32, 64);
    try header.exl3(try std.fmt.bufPrint(&stem, language ++ "layers.{d}.mlp.shared_expert.up_proj", .{layer}), 16, 32, 64);
    try header.exl3(try std.fmt.bufPrint(&stem, language ++ "layers.{d}.mlp.shared_expert.down_proj", .{layer}), 32, 16, 64);
    for (0..3) |expert| {
        try experts.exl3(try std.fmt.bufPrint(&stem, "layers.{d}.experts.{d}.gate_up", .{ layer, expert }), 32, 32, if (expert == 1) 32 else 24);
        try experts.exl3(try std.fmt.bufPrint(&stem, "layers.{d}.experts.{d}.down", .{ layer, expert }), 32, 16, 32);
    }
}

test "safetensors EXL3 MoE connects HPLE and routed experts across recurrent and attention blocks" {
    const m = language ++ "layers.0.linear_attn";
    const a = language ++ "layers.1.self_attn";
    const ple = language ++ "layers.0.ple";
    var dense_header = try FixtureHeader.init("{\"format\":\"pt\",\"codebook\":\"mul1\"}");
    defer dense_header.deinit();
    var experts_header = try FixtureHeader.init("{\"format\":\"pt\",\"codebook\":\"mul1\"}");
    defer experts_header.deinit();
    try dense_header.add("", &.{
        .{ language ++ "embed_tokens.weight", .BF16, &.{ 64, 32 } },
        .{ "lm_head.weight", .BF16, &.{ 64, 32 } },
    });
    try addHyperConnection(&dense_header, language ++ "hyper_connection_mixer", false);
    try addMoe(&dense_header, &experts_header, 0);
    try addMoe(&dense_header, &experts_header, 1);
    try dense_header.add(m, &.{
        .{ ".in_proj_a.weight", .BF16, &.{ 2, 32 } },
        .{ ".in_proj_b.weight", .BF16, &.{ 2, 32 } },
        .{ ".conv1d.weight", .BF16, &.{ 96, 1, 4 } },
        .{ ".A_log", .BF16, &.{2} },
        .{ ".dt_bias", .BF16, &.{2} },
        .{ ".norm.weight", .BF16, &.{16} },
    });
    try dense_header.exl3(m ++ ".in_proj_qkv", 96, 32, 64);
    try dense_header.exl3(m ++ ".in_proj_z", 32, 32, 64);
    try dense_header.exl3(m ++ ".out_proj", 32, 32, 64);
    try dense_header.add(a, &.{
        .{ ".q_norm.weight", .BF16, &.{16} },
        .{ ".k_norm.weight", .BF16, &.{16} },
        .{ ".indexer.index_qk_proj.weight", .BF16, &.{ 80, 32 } },
        .{ ".indexer.q_layernorm.weight", .BF16, &.{16} },
        .{ ".indexer.k_layernorm.weight", .BF16, &.{16} },
    });
    try dense_header.exl3(a ++ ".q_proj", 64, 32, 64);
    try dense_header.exl3(a ++ ".k_proj", 16, 32, 64);
    try dense_header.exl3(a ++ ".v_proj", 16, 32, 64);
    try dense_header.exl3(a ++ ".o_proj", 32, 32, 64);
    try dense_header.add(ple, &.{
        .{ ".conv1d.weight", .BF16, &.{ 128, 1, 4 } },
        .{ ".key_proj.weight", .BF16, &.{ 128, 2048 } },
        .{ ".value_proj.weight", .BF16, &.{ 32, 2048 } },
        .{ ".norm_key.weight", .BF16, &.{128} },
        .{ ".norm_query.weight", .BF16, &.{128} },
        .{ ".norm_conv.weight", .BF16, &.{128} },
        .{ ".ple_embedding.layer_multipliers", .I64, &.{3} },
        .{ ".ple_embedding.ngram_heads_offsets", .I64, &.{16} },
        .{ ".ple_embedding.ngram_heads_vocab_sizes", .I64, &.{16} },
    });
    var dense = try dense_header.parse(2);
    defer dense.deinit();
    var experts = try experts_header.parse(9);
    defer experts.deinit();
    var hple: FixtureHple = .{};
    var graph = ir.Graph.init(t.allocator);
    defer graph.deinit();
    const layers = try buildStructural(&graph, &.{ &dense, &experts },
        \\{"model_type":"unrecognized","text_config":{"num_hidden_layers":2,
        \\ "layer_types":["linear_attention","full_attention"],"hidden_size":32,"vocab_size":64,"eos_token_id":2,
        \\ "hc_count":4,"hc_lowrank":8,"linear_num_key_heads":2,"linear_num_value_heads":2,
        \\ "linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"max_position_embeddings":128,
        \\ "num_experts":3,"num_experts_per_tok":2,"moe_intermediate_size":16,"shared_expert_intermediate_size":16,
        \\ "ple_layer_ids":[1],"ngram_size":3,"heads_per_ngram":8,"ple_embed_dim":2048}}
    , "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"ple_hple\":\"" ++ FixtureHple.name ++ "\"}", &hple);
    try t.expectEqual(@as(usize, 2), layers);
    try t.expect(hple.read_header);
    try t.expect(!hple.opened);
    const live = try structuralLogits(&graph, 64);
    defer t.allocator.free(live);
    const table = try structuralBinding(&graph, FixtureHple.shard, FixtureHple.data_offset, FixtureHple.rows * FixtureHple.stride);
    try expectPacked(&graph, table, .hple_3b, &.{ FixtureHple.rows, FixtureHple.dim }, FixtureHple.rows * FixtureHple.stride);
    const lookup = try structuralOp(&graph, live, .gather, &.{table});
    const ple_proj = try structuralWeight(&graph, live, &dense, ple ++ ".key_proj.weight");
    _ = try structuralOp(&graph, live, .matmul, &.{ lookup.output, ple_proj });
    const qkv = try structuralWeight(&graph, live, &dense, m ++ ".in_proj_qkv.trellis");
    const suh = try structuralWeight(&graph, live, &dense, m ++ ".in_proj_qkv.suh");
    const svh = try structuralWeight(&graph, live, &dense, m ++ ".in_proj_qkv.svh");
    try expectPacked(&graph, qkv, .exl3_mul1_r8, &.{ 96, 32 }, 1536);
    const recurrent_conv = try structuralWeight(&graph, live, &dense, m ++ ".conv1d.weight");
    const scan = try structuralOp(&graph, live, .scan_linear, &.{ qkv, suh, svh, recurrent_conv });
    try t.expect(scan.op.scan_linear.delta_rule);
    const router = try structuralWeight(&graph, live, &dense, language ++ "layers.0.mlp.gate.weight");
    const topk = try structuralOp(&graph, live, .topk, &.{router});
    try t.expectEqual(@as(u32, 2), topk.op.topk.k);
    const e0 = try structuralWeight(&graph, live, &experts, "layers.0.experts.0.gate_up.trellis");
    const e1 = try structuralWeight(&graph, live, &experts, "layers.0.experts.1.gate_up.trellis");
    try expectPacked(&graph, e0, .exl3_mul1_r3, &.{ 32, 32 }, 192);
    try expectPacked(&graph, e1, .exl3_mul1_r4, &.{ 32, 32 }, 256);
    const q = try structuralWeight(&graph, live, &dense, a ++ ".q_proj.trellis");
    const sdpa = try structuralOp(&graph, live, .sdpa, &.{ scan.output, topk.output, e0, e1, q });
    try t.expect(sdpa.op.sdpa.causal);
    try t.expectEqual(@as(u32, 1), sdpa.op.sdpa.kv_heads);
}

fn assetPath(name: []const u8) ![]u8 {
    return t.environ.getAlloc(t.allocator, name) catch |err| switch (err) {
        error.EnvironmentVariableMissing => error.SkipZigTest,
        else => return err,
    };
}

const ShapeDigest = struct {
    hash: u64 = 0xcbf29ce484222325,

    fn write(self: *ShapeDigest, bytes: []const u8) void {
        for (bytes) |b| self.hash = (self.hash ^ b) *% 0x100000001b3;
    }

    fn number(self: *ShapeDigest, n: anytype) void {
        var buf: [32]u8 = undefined;
        self.write(std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable);
    }

    fn value(self: *ShapeDigest, name: []const u8, dtype: onnx.ElementType) void {
        self.write(name);
        self.write(":");
        self.number(@backingInt(dtype));
        self.write(":");
    }
};

// Build independent, small in-memory protobuf fixtures. The model and graph
// lengths can span multiple bytes even for only one or two nodes.
fn protoVarint(comptime n: u64) []const u8 {
    if (n < 128) return &.{@intCast(n)};
    return &[_]u8{@as(u8, @truncate(n & 127)) | 128} ++ protoVarint(n >> 7);
}

fn protoMessage(comptime field: u8, comptime data: []const u8) []const u8 {
    return protoVarint(@as(u64, field) << 3 | 2) ++ protoVarint(data.len) ++ data;
}

fn protoInt(comptime field: u8, comptime n: i64) []const u8 {
    return protoVarint(@as(u64, field) << 3) ++ protoVarint(@bitCast(n));
}

fn protoAttrInt(comptime name: []const u8, comptime n: i64) []const u8 {
    return protoMessage(5, protoMessage(1, name) ++ protoInt(3, n) ++ protoInt(20, 2));
}

fn protoAttrInts(comptime name: []const u8, comptime values: []const i64) []const u8 {
    var data: []const u8 = &.{};
    for (values) |n| data = data ++ protoVarint(@bitCast(n));
    return protoMessage(5, protoMessage(1, name) ++ protoMessage(8, data) ++ protoInt(20, 7));
}

fn protoAttrString(comptime name: []const u8, comptime text: []const u8) []const u8 {
    return protoMessage(5, protoMessage(1, name) ++ protoMessage(4, text) ++ protoInt(20, 3));
}

fn protoValue(comptime field: u8, comptime name: []const u8, comptime dtype: onnx.ElementType, comptime dims: []const i64) []const u8 {
    var shape: []const u8 = &.{};
    // Zero entries are unknown dimensions rather than shape hints; exercise
    // inference and avoid supplying the answer in the output declaration.
    for (dims) |d| shape = shape ++ protoMessage(1, if (d == 0) "" else protoInt(1, d));
    const tensor = protoInt(1, @backingInt(dtype)) ++ protoMessage(2, shape);
    return protoMessage(field, protoMessage(1, name) ++ protoMessage(2, protoMessage(1, tensor)));
}

fn protoInitializer(comptime name: []const u8, comptime dtype: onnx.ElementType, comptime dims: []const i64, comptime data: []const u8) []const u8 {
    var shape: []const u8 = &.{};
    for (dims) |d| shape = shape ++ protoInt(1, d);
    return protoMessage(5, shape ++ protoInt(2, @backingInt(dtype)) ++ protoMessage(8, name) ++ protoMessage(9, data));
}

fn protoI64Initializer(comptime name: []const u8, comptime dims: []const i64, comptime values: []const i64) []const u8 {
    var data: [8 * values.len]u8 = undefined;
    for (values, 0..) |v, i| std.mem.writeInt(i64, data[8 * i ..][0..8], v, .little);
    return protoInitializer(name, .int64, dims, &data);
}

fn protoNode(comptime op: []const u8, comptime inputs: []const []const u8, comptime outputs: []const []const u8, comptime attrs: []const u8) []const u8 {
    var ports: []const u8 = &.{};
    for (inputs) |name| ports = ports ++ protoMessage(1, name);
    for (outputs) |name| ports = ports ++ protoMessage(2, name);
    return protoMessage(1, ports ++ protoMessage(4, op) ++ attrs);
}

fn protoModel(comptime opset: i64, comptime graph: []const u8) []const u8 {
    return protoInt(1, 9) ++ protoMessage(8, protoInt(2, opset)) ++ protoMessage(7, protoMessage(2, "fixture") ++ graph);
}

test "ONNX mixed packed/unpacked scalar fields and a typed Relu graph" {
    const tensor_type = comptime protoMessage(1, "\x08\x01" ++ protoMessage(2, protoMessage(1, "\x08\x02")));
    const input = comptime protoMessage(11, protoMessage(1, "x") ++ protoMessage(2, tensor_type));
    const output = comptime protoMessage(12, protoMessage(1, "y") ++ protoMessage(2, tensor_type));
    const relu = comptime protoMessage(1, protoMessage(1, "x") ++ protoMessage(2, "y") ++ protoMessage(4, "Relu"));
    const f32_tensor = comptime protoMessage(5, "\x0a\x01\x02\x10\x01" ++ protoMessage(8, "f") ++
        "\x22\x04\x00\x00\x80\x3f" ++ // packed float_data = 1
        "\x25\x00\x00\x00\xc0"); // unpacked float_data = -2
    const f64_tensor = comptime protoMessage(5, "\x08\x01\x10\x0b" ++ protoMessage(8, "d") ++
        "\x52\x08\x00\x00\x00\x00\x00\x00\xf0\x3f");
    const i64_tensor = comptime protoMessage(5, "\x08\x01\x10\x07" ++ protoMessage(8, "i") ++
        "\x3a\x0a\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01");
    const version_fields = comptime "\x08\x09" ++ protoMessage(8, "\x10\x0d");
    const model = comptime version_fields ++ protoMessage(7, relu ++ f32_tensor ++ f64_tensor ++ i64_tensor ++ input ++ output);
    var parsed = try onnx.parse(t.allocator, model);
    defer parsed.deinit();
    try t.expectEqual(@as(usize, 3), parsed.graph.initializers.len);
    try t.expectEqual(@as(f64, 1), try parsed.graph.initializers[0].floating(0));
    try t.expectEqual(@as(f64, -2), try parsed.graph.initializers[0].floating(1));
    try t.expectEqual(@as(f64, 1), try parsed.graph.initializers[1].floating(0));
    try t.expectEqual(@as(i64, -1), try parsed.graph.initializers[2].integer(0));
    const executable = comptime version_fields ++ protoMessage(7, relu ++ input ++ output);
    var lowered = try onnx.lower(t.allocator, executable);
    defer lowered.deinit();
    const graph = try lowered.nativeGraph();
    try expectSsa(graph);
    try t.expectEqual(ir.UnaryKind.relu, graph.nodes.items[0].op.unary);
    try t.expectEqual(ir.Shape.fromStatic(&.{2}), graph.values.items[graph.graph_outputs.items[0]].shape);
}

fn expectOutputShape(graph: *const ir.Graph, slot: usize, dims: []const u64) !void {
    const value = graph.values.items[graph.graph_outputs.items[slot]];
    try t.expectEqual(ir.Shape.fromStatic(dims), value.shape);
    try t.expectEqual(ir.DType.f32, value.dtype);
}

fn expectFrontendRoundTrip(graph: *const ir.Graph) !void {
    const a = t.allocator;
    const binary = try zgraph.encodeBinary(a, graph);
    defer a.free(binary);
    var from_binary = try zgraph.decodeBinary(a, binary);
    defer from_binary.deinit();
    const json = try zgraph.encodeJson(a, graph);
    defer a.free(json);
    var from_json = try zgraph.decodeJson(a, json);
    defer from_json.deinit();
    for ([_]*ir.Graph{ &from_binary, &from_json }) |restored| {
        try expectSsa(restored);
        try t.expectEqualSlices(ir.ValueId, graph.graph_inputs.items, restored.graph_inputs.items);
        try t.expectEqualSlices(ir.ValueId, graph.graph_outputs.items, restored.graph_outputs.items);
        try t.expectEqual(graph.nodes.items.len, restored.nodes.items.len);
        for (graph.nodes.items, restored.nodes.items) |before, after| {
            try t.expectEqualDeep(before.op, after.op);
            try t.expectEqualSlices(ir.ValueId, before.inputSlice(), after.inputSlice());
            try t.expectEqual(before.output, after.output);
            switch (after.op) {
                .conv_nd, .fft, .scatter_add => {},
                .pad_slice_reshape => |p| if (p.kind != .upsample_linear and p.kind != .upsample_nearest) continue,
                else => continue,
            }
            const kernel = try codegen.lowerMultimodal(restored, after.id, &.{});
            try t.expectEqual(restored.values.items[after.output].shape.staticElems().?, try kernel.spec.outputLen());
        }
        for (graph.graph_outputs.items) |id| try t.expectEqualDeep(graph.values.items[id], restored.values.items[id]);
    }
}

test "ONNX native ConvTranspose carries grouped asymmetric 1D, 2D and 3D geometry into ZGraph" {
    @setEvalBranchQuota(10000);
    inline for (1..4) |rank| {
        const x = [_]i64{ 1, 4, 4, 5, 6 };
        const w = [_]i64{ 4, 3, 3, 2, 2 };
        const output = [_]u64{ 1, 6, 9, 13, 13 };
        const head = [_]i64{ 1, 2, 0 };
        const tail = [_]i64{ 2, 1, 1 };
        const strides = [_]i64{ 2, 3, 2 };
        const dilations = [_]i64{ 2, 1, 2 };
        const extension = [_]i64{ 1, 2, 1 };
        const model = comptime protoModel(17, protoNode(
            "ConvTranspose",
            &.{ "x", "w" },
            &.{"y"},
            protoAttrInt("group", 2) ++ protoAttrInts("strides", (&strides)[0..rank]) ++
                protoAttrInts("dilations", (&dilations)[0..rank]) ++ protoAttrInts("output_padding", (&extension)[0..rank]) ++
                protoAttrInts("pads", (&head)[0..rank] ++ (&tail)[0..rank]),
        ) ++ protoValue(11, "x", .float, (&x)[0 .. rank + 2]) ++ protoValue(11, "w", .float, (&w)[0 .. rank + 2]) ++
            protoValue(12, "y", .float, &@as([rank + 2]i64, @splat(0))));
        var lowered = try onnx.lower(t.allocator, model);
        defer lowered.deinit();
        const graph = try lowered.nativeGraph();
        try t.expectEqual(@as(usize, 1), graph.nodes.items.len);
        const conv = graph.nodes.items[0].op.conv_nd;
        try t.expectEqual(@as(u8, rank), conv.spatial_rank);
        try t.expectEqual(@as(u32, 2), conv.groups);
        try t.expect(conv.transposed);
        inline for (0..3) |axis| {
            try t.expectEqual(@as(u32, if (axis < rank) strides[axis] else 1), conv.strides[axis]);
            try t.expectEqual(@as(u32, if (axis < rank) dilations[axis] else 1), conv.dilations[axis]);
            try t.expectEqual(@as(u32, if (axis < rank) extension[axis] else 0), conv.output_padding[axis]);
            try t.expectEqual(@as(u32, if (axis < rank) head[axis] else 0), conv.pads[axis]);
            try t.expectEqual(@as(u32, if (axis < rank) tail[axis] else 0), conv.pads[axis + 3]);
        }
        try expectOutputShape(graph, 0, (&output)[0 .. rank + 2]);
        try expectFrontendRoundTrip(graph);
    }
}

test "ONNX ScatterElements add stays per-element and rejects replacement reduction" {
    @setEvalBranchQuota(5000);
    const values = comptime protoValue(11, "x", .float, &.{ 2, 5 }) ++ protoValue(11, "indices", .int32, &.{ 2, 3 }) ++
        protoValue(11, "updates", .float, &.{ 2, 3 }) ++ protoValue(12, "y", .float, &.{ 0, 0 });
    const input_names = &.{ "x", "indices", "updates" };
    const additive = comptime protoModel(17, protoNode(
        "ScatterElements",
        input_names,
        &.{"y"},
        protoAttrInt("axis", -1) ++ protoAttrString("reduction", "add"),
    ) ++ values);
    var lowered = try onnx.lower(t.allocator, additive);
    defer lowered.deinit();
    const graph = try lowered.nativeGraph();
    try t.expectEqual(@as(usize, 1), graph.nodes.items.len);
    const node = graph.nodes.items[0];
    try t.expectEqual(@as(i8, 1), node.op.scatter_add.axis);
    try t.expect(!node.op.scatter_add.shared_indices);
    try t.expectEqualSlices(ir.ValueId, graph.graph_inputs.items, node.inputSlice());
    try expectOutputShape(graph, 0, &.{ 2, 5 });
    try expectFrontendRoundTrip(graph);
    const replace = comptime protoModel(17, protoNode("ScatterElements", input_names, &.{"y"}, "") ++ values);
    try t.expectError(error.UnsupportedScatterReduction, onnx.lower(t.allocator, replace));
}

test "ONNX STFT periodic Hann ignores its unused tail without copying the input" {
    @setEvalBranchQuota(5000);
    const model = comptime protoModel(17, protoNode("STFT", &.{ "signal", "step", "window", "length" }, &.{"spectrum"}, "") ++
        protoValue(11, "signal", .float, &.{ 2, 11, 1 }) ++ protoValue(12, "spectrum", .float, &.{ 0, 0, 0, 0 }) ++
        protoI64Initializer("step", &.{}, &.{3}) ++ protoI64Initializer("length", &.{}, &.{4}) ++
        protoInitializer("window", .float, &.{4}, "\x00\x00\x00\x00\x00\x00\x00\x3f\x00\x00\x80\x3f\x00\x00\x00\x3f"));
    var lowered = try onnx.lower(t.allocator, model);
    defer lowered.deinit();
    const graph = try lowered.nativeGraph();
    try t.expectEqual(@as(usize, 1), graph.nodes.items.len);
    const fft = graph.nodes.items[0];
    try t.expectEqualSlices(ir.ValueId, graph.graph_inputs.items, fft.inputSlice());
    const kernel = try codegen.lowerMultimodal(graph, fft.id, &.{});
    try t.expectEqual(@as(u32, 11), (try kernel.spec.fft.layout()).signal_len);
    try t.expectEqualDeep(ir.FftAttr{ .fft_len = 4, .hop_length = 3, .window = .hann }, fft.op.fft);
    try expectOutputShape(graph, 0, &.{ 2, 3, 3, 2 });
    try expectFrontendRoundTrip(graph);
}

test "ONNX STFT lowers a 400-sample frame to the mixed-radix kernel" {
    @setEvalBranchQuota(5000);
    const model = comptime protoModel(17, protoNode("STFT", &.{ "signal", "step", "", "length" }, &.{"spectrum"}, "") ++
        protoValue(11, "signal", .float, &.{ 2, 901, 1 }) ++ protoValue(12, "spectrum", .float, &.{ 0, 0, 0, 0 }) ++
        protoI64Initializer("step", &.{}, &.{160}) ++ protoI64Initializer("length", &.{}, &.{400}));
    var lowered = try onnx.lower(t.allocator, model);
    defer lowered.deinit();
    const graph = try lowered.nativeGraph();
    try expectOutputShape(graph, 0, &.{ 2, 4, 201, 2 });
    try expectFrontendRoundTrip(graph);
    const kernel = try codegen.lowerMultimodal(graph, 0, &.{});
    const l = try kernel.spec.fft.layout();
    try t.expectEqual(@as(u32, 16), l.radix2_len);
    try t.expectEqual(@as(u32, 25), l.odd_radix);
}

test "ONNX LayerNormalization feeds Resize and retains f32 statistics" {
    @setEvalBranchQuota(10000);
    const dims = &.{ 0, 0, 0, 0 };
    const model = comptime protoModel(17, protoNode(
        "LayerNormalization",
        &.{ "x", "scale", "bias" },
        &.{ "y", "mean", "invstd" },
        protoAttrInt("axis", -2),
    ) ++ protoNode(
        "Resize",
        &.{ "y", "", "", "sizes" },
        &.{"resized"},
        protoAttrString("mode", "nearest") ++ protoAttrString("coordinate_transformation_mode", "half_pixel") ++
            protoAttrString("nearest_mode", "round_prefer_ceil"),
    ) ++ protoI64Initializer("sizes", &.{4}, &.{ 1, 2, 6, 8 }) ++
        protoValue(11, "x", .float, &.{ 1, 2, 3, 4 }) ++ protoValue(11, "scale", .float, &.{ 3, 4 }) ++ protoValue(11, "bias", .float, &.{ 3, 4 }) ++
        protoValue(12, "y", .float, dims) ++ protoValue(12, "mean", .float, dims) ++ protoValue(12, "invstd", .float, dims) ++ protoValue(12, "resized", .float, dims));
    var lowered = try onnx.lower(t.allocator, model);
    defer lowered.deinit();
    const graph = try lowered.nativeGraph();
    try expectOutputShape(graph, 0, &.{ 1, 2, 3, 4 });
    try expectOutputShape(graph, 1, &.{ 1, 2, 1, 1 });
    try expectOutputShape(graph, 2, &.{ 1, 2, 1, 1 });
    try expectOutputShape(graph, 3, &.{ 1, 2, 6, 8 });
    for (graph.nodes.items) |node| {
        if (node.output == graph.graph_outputs.items[2]) {
            try t.expectEqual(ir.UnaryKind.rsqrt, node.op.unary);
            break;
        }
    } else return error.MissingInvStdProducer;
    const resize = graph.nodes.items[graph.nodes.items.len - 1];
    try t.expectEqual(graph.graph_outputs.items[3], resize.output);
    try t.expectEqualSlices(ir.ValueId, graph.graph_outputs.items[0..1], resize.inputSlice());
    try t.expectEqualDeep(ir.ViewAttr{
        .kind = .upsample_nearest,
        .scale_factor = 2,
        .coordinate_mode = .half_pixel,
        .nearest_mode = .round_prefer_ceil,
    }, resize.op.pad_slice_reshape);
    try expectFrontendRoundTrip(graph);
}

test "ONNX GroupNormalization uses groupwise reductions before trilinear Resize" {
    @setEvalBranchQuota(10000);
    const model = comptime protoModel(21, protoNode(
        "GroupNormalization",
        &.{ "x", "scale", "bias" },
        &.{"y"},
        protoAttrInt("num_groups", 2),
    ) ++ protoNode(
        "Resize",
        &.{ "y", "", "", "sizes" },
        &.{"resized"},
        protoAttrString("mode", "linear") ++ protoAttrString("coordinate_transformation_mode", "align_corners"),
    ) ++ protoI64Initializer("sizes", &.{5}, &.{ 2, 4, 3, 5, 9 }) ++
        protoValue(11, "x", .float, &.{ 2, 4, 2, 3, 5 }) ++ protoValue(11, "scale", .float, &.{4}) ++
        protoValue(11, "bias", .float, &.{4}) ++ protoValue(12, "resized", .float, &.{ 0, 0, 0, 0, 0 }));
    var lowered = try onnx.lower(t.allocator, model);
    defer lowered.deinit();
    const graph = try lowered.nativeGraph();
    const first = graph.nodes.items[0];
    try t.expectEqual(codegen.ir.ViewAttr{ .kind = .reshape }, first.op.pad_slice_reshape);
    try t.expectEqual(ir.Shape.fromStatic(&.{ 2, 2, 60 }), graph.values.items[first.output].shape);
    var reductions: usize = 0;
    for (graph.nodes.items) |node| if (node.op == .reduce_sum) {
        try t.expectEqual(@as(i8, 2), node.op.reduce_sum.axis);
        try t.expectEqual(ir.Shape.fromStatic(&.{ 2, 2, 1 }), graph.values.items[node.output].shape);
        reductions += 1;
    };
    try t.expectEqual(@as(usize, 2), reductions);
    try expectOutputShape(graph, 0, &.{ 2, 4, 3, 5, 9 });
    try expectFrontendRoundTrip(graph);
}

const ResNetExpected = struct {
    nodes: usize,
    initializers: usize,
    value_infos: usize,
    initializer_digest: u64,
    info_digest: u64,
    requires_extensions: bool = false,
};

fn testResNet(env: []const u8, expected: ResNetExpected) !void {
    const path = try assetPath(env);
    defer t.allocator.free(path);
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(t.io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(t.io, path, .{});
    defer file.close(t.io);
    var mapping = try file.createMemoryMap(t.io, .{
        .len = std.math.cast(usize, try file.length(t.io)) orelse return error.ModelTooLarge,
        .protection = .{ .read = true, .write = false },
        .populate = false,
    });
    defer mapping.destroy(t.io);
    var model = try onnx.lowerWithOptions(t.allocator, mapping.memory, .{
        .input_shapes = &.{.{ .name = "pixel_values", .dims = &.{ 1, 3, 224, 224 } }},
    });
    defer model.deinit();
    const parsed = &model.model.graph;
    try t.expectEqual(expected.nodes, parsed.nodes.len);
    try t.expectEqual(expected.initializers, parsed.initializers.len);
    try t.expectEqual(expected.value_infos, parsed.value_infos.len);
    try t.expectEqual(@as(usize, 1), parsed.inputs.len);
    try t.expectEqual(@as(usize, 1), parsed.outputs.len);

    // Golden digests from an independent protobuf walk of all names, dtypes
    // and dimensions, not just the input/output or classifier tensors.
    var initializers: ShapeDigest = .{};
    for (parsed.initializers) |initializer| {
        initializers.value(initializer.name, initializer.elem_type);
        for (initializer.dims, 0..) |dim, i| {
            if (i != 0) initializers.write(",");
            initializers.number(dim);
        }
        initializers.write("\n");
        const ir_id = model.valueId(initializer.name) orelse return error.MissingInitializer;
        const weight = model.graph.values.items[ir_id];
        try t.expectEqual(initializer.dims.len, weight.shape.rank);
        for (initializer.dims, weight.shape.slice()) |dim, actual| try t.expectEqual(ir.Dim{ .static = dim }, actual);
        if (initializer.raw_data) |raw| {
            try t.expectEqual(raw.len, weight.storage_bytes);
            try t.expectEqual(@intFromPtr(raw.ptr) - @intFromPtr(mapping.memory.ptr), weight.storage_offset);
        }
    }
    try t.expectEqual(expected.initializer_digest, initializers.hash);
    var annotations: ShapeDigest = .{};
    for ([_][]const onnx.ValueInfo{ parsed.inputs, parsed.outputs, parsed.value_infos }) |entries| for (entries) |entry| {
        annotations.value(entry.name, entry.elem_type);
        for (entry.shape orelse &.{}, 0..) |dim, i| {
            if (i != 0) annotations.write(",");
            switch (dim) {
                .value => |value| annotations.number(value),
                .parameter => |symbol| annotations.write(symbol),
                .unknown => {},
            }
        }
        annotations.write("\n");
    };
    try t.expectEqual(expected.info_digest, annotations.hash);
    try expectSsa(&model.graph);
    if (expected.requires_extensions) {
        try t.expectError(error.RequiresOnnxExtensions, model.nativeGraph());
    } else {
        _ = try model.nativeGraph();
    }
    const input = model.graph.values.items[model.valueId("pixel_values") orelse return error.MissingInput];
    const output = model.graph.values.items[model.valueId("logits") orelse return error.MissingOutput];
    try t.expectEqual(ir.Shape.fromStatic(&.{ 1, 3, 224, 224 }), input.shape);
    try t.expectEqual(ir.Shape.fromStatic(&.{ 1, 1000 }), output.shape);
    try t.expectEqual(ir.DType.f32, output.dtype);

    var unpinned = try onnx.lower(t.allocator, mapping.memory);
    defer unpinned.deinit();
    try expectSsa(&unpinned.graph);
    const dynamic_input = unpinned.graph.values.items[unpinned.graph.graph_inputs.items[0]].shape;
    const dynamic_output = unpinned.graph.values.items[unpinned.graph.graph_outputs.items[0]].shape;
    try t.expectEqual(@as(u8, 2), dynamic_output.rank);
    try t.expect(dynamic_output.dims[0] == .symbolic);
    try t.expectEqual(dynamic_input.dims[0], dynamic_output.dims[0]);
    try t.expectEqual(ir.Dim{ .static = 1000 }, dynamic_output.dims[1]);
}

test "live ONNX ResNet-50 f32" {
    try testResNet("ZORD_ONNX_FP32", .{ .nodes = 122, .initializers = 108, .value_infos = 122, .initializer_digest = 0x458e15f65b9382a1, .info_digest = 0x62a96d561ca25589 });
}

test "live ONNX ResNet-50 f16" {
    try testResNet("ZORD_ONNX_FP16", .{ .nodes = 124, .initializers = 108, .value_infos = 122, .initializer_digest = 0x1f260fd87707bc83, .info_digest = 0x042d58940b35db69d });
}

test "live ONNX ResNet-50 int8" {
    try testResNet("ZORD_ONNX_INT8", .{ .nodes = 441, .initializers = 269, .value_infos = 123, .initializer_digest = 0x5fe15e57249e0362, .info_digest = 0x282fd306bb21d1fa, .requires_extensions = true });
}

const GgufExpected = struct {
    tensors: usize,
    metadata: usize,
    data_offset: u64,
    classes: usize,
    embedding: u64,
    vocab: u64,
    blocks: usize,
    embedding_type: gguf.QuantType,
};

fn testGguf(env: []const u8, expected: GgufExpected) !void {
    const path = try assetPath(env);
    defer t.allocator.free(path);
    const start = std.Io.Clock.awake.now(t.io);
    var file = try gguf.parseFromHostFile(t.allocator, t.io, path);
    defer file.deinit();
    const elapsed = start.durationTo(std.Io.Clock.awake.now(t.io));
    std.debug.print("[{s} parse: {d:.3} ms] ", .{ env, @as(f64, @floatFromInt(elapsed.toNanoseconds())) / 1e6 });
    try t.expectEqual(@as(u32, 3), file.version);
    try t.expectEqual(expected.tensors, file.tensors.len);
    try t.expectEqual(expected.metadata, file.metadata.count());
    try t.expectEqual(expected.data_offset, file.data_offset);
    const embedding = file.tensor("token_embd.weight") orelse return error.MissingEmbedding;
    try t.expectEqualSlices(u64, &.{ expected.embedding, expected.vocab }, embedding.dims[0..embedding.n_dims]);
    try t.expectEqual(expected.embedding_type, embedding.qtype);
    const classes = try gguf.extractShapeClasses(t.allocator, &file);
    defer t.allocator.free(classes);
    try t.expectEqual(expected.classes, classes.len);

    var decode = try gguf.buildDecodeGraph(t.allocator, &file);
    defer decode.deinit();
    try expectSsa(&decode.graph);
    try t.expectEqualSlices(ir.ValueId, &.{ decode.token, decode.position }, decode.graph.graph_inputs.items);
    try t.expectEqualSlices(ir.ValueId, &.{decode.logits}, decode.graph.graph_outputs.items);
    try t.expectEqual(ir.Shape.fromStatic(&.{expected.vocab}), decode.graph.values.items[decode.logits].shape);
    var counts: struct { read: usize = 0, write: usize = 0, sdpa: usize = 0, rms: usize = 0 } = .{};
    for (decode.graph.nodes.items) |node| switch (node.op) {
        .state_read => counts.read += 1,
        .state_write => counts.write += 1,
        .sdpa => counts.sdpa += 1,
        .unary => |op| if (op == .rsqrt) {
            counts.rms += 1;
        },
        else => {},
    };
    try t.expectEqual(expected.blocks * 2, counts.read);
    try t.expectEqual(expected.blocks * 2, counts.write);
    try t.expectEqual(expected.blocks, counts.sdpa);
    try t.expectEqual(expected.blocks * 2 + 1, counts.rms);
    var weights: usize = 0;
    for (decode.graph.values.items) |value| if (value.kind == .weight) {
        weights += 1;
        try t.expect(value.storage_bytes > 0);
        try t.expect(value.storage_offset >= file.data_offset);
        try t.expect(value.storage_offset <= file.file_size);
        try t.expect(value.storage_bytes <= file.file_size - value.storage_offset);
    };
    try t.expectEqual(expected.tensors, weights);
}

const OptionalGguf = struct {
    const Tensor = struct { name: []const u8, dims: []const u64 };
    const top = [_]Tensor{
        .{ .name = "token_embd.weight", .dims = &.{ 6, 8 } },
        .{ .name = "output_norm.weight", .dims = &.{6} },
    };
    const common = [_]Tensor{
        .{ .name = "attn_norm.weight", .dims = &.{6} },
        .{ .name = "attn_q.weight", .dims = &.{ 6, 8 } },
        .{ .name = "attn_k.weight", .dims = &.{ 6, 4 } },
        .{ .name = "attn_v.weight", .dims = &.{ 6, 2 } },
        .{ .name = "attn_output.weight", .dims = &.{ 4, 6 } },
        .{ .name = "ffn_norm.weight", .dims = &.{6} },
        .{ .name = "ffn_gate.weight", .dims = &.{ 6, 12 } },
        .{ .name = "ffn_up.weight", .dims = &.{ 6, 12 } },
        .{ .name = "ffn_down.weight", .dims = &.{ 12, 6 } },
    };
    const optional = [_]Tensor{
        .{ .name = "attn_gate.weight", .dims = &.{ 6, 4 } },
        .{ .name = "attn_q_norm.weight", .dims = &.{4} },
        .{ .name = "attn_k_norm.weight", .dims = &.{4} },
        .{ .name = "post_attention_norm.weight", .dims = &.{6} },
        .{ .name = "post_ffw_norm.weight", .dims = &.{6} },
    };

    fn write(buf: *std.Io.Writer.Allocating) !void {
        const w = &buf.writer;
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, top.len + 2 * common.len + optional.len, .little);
        try w.writeInt(u64, 12, .little);
        try key(w, "general.architecture", .string);
        try string(w, "not_a_known_architecture");
        inline for (.{
            .{ "block_count", 2 },              .{ "embedding_length", 6 },
            .{ "attention.head_count", 2 },     .{ "attention.head_count_kv", 1 },
            .{ "attention.key_length", 4 },     .{ "attention.value_length", 2 },
            .{ "attention.sliding_window", 2 },
        }) |entry| {
            try key(w, "not_a_known_architecture." ++ entry[0], .u32);
            try w.writeInt(u32, entry[1], .little);
        }
        try key(w, "not_a_known_architecture.attention.sliding_window_pattern", .array);
        try w.writeInt(u32, @backingInt(gguf.ValueType.bool), .little);
        try w.writeInt(u64, 2, .little);
        try w.writeAll(&.{ 1, 0 });
        inline for (.{ .{ "rope.freq_base_swa", 100 }, .{ "logit_scale", 0.125 }, .{ "final_logit_softcapping", 20 } }) |entry| {
            try key(w, "not_a_known_architecture." ++ entry[0], .f32);
            try w.writeInt(u32, @bitCast(@as(f32, entry[1])), .little);
        }
        var offset: u64 = 0;
        for (top) |tensor| try header(w, tensor.name, tensor.dims, &offset);
        for (0..2) |layer| {
            for (common) |tensor| {
                var name: [80]u8 = undefined;
                try header(w, try std.fmt.bufPrint(&name, "blk.{d}.{s}", .{ layer, tensor.name }), tensor.dims, &offset);
            }
        }
        for (optional) |tensor| {
            var name: [80]u8 = undefined;
            try header(w, try std.fmt.bufPrint(&name, "blk.0.{s}", .{tensor.name}), tensor.dims, &offset);
        }
        try w.splatByteAll(0, std.mem.alignForward(usize, buf.written().len, 32) - buf.written().len + @as(usize, @intCast(offset)));
    }

    fn string(w: *std.Io.Writer, s: []const u8) !void {
        try w.writeInt(u64, s.len, .little);
        try w.writeAll(s);
    }

    fn key(w: *std.Io.Writer, s: []const u8, ty: gguf.ValueType) !void {
        try string(w, s);
        try w.writeInt(u32, @backingInt(ty), .little);
    }

    fn header(w: *std.Io.Writer, name: []const u8, dims: []const u64, offset: *u64) !void {
        try string(w, name);
        try w.writeInt(u32, @intCast(dims.len), .little);
        var bytes: u64 = 4;
        for (dims) |dim| {
            try w.writeInt(u64, dim, .little);
            bytes *= dim;
        }
        try w.writeInt(u32, @backingInt(gguf.QuantType.f32), .little);
        try w.writeInt(u64, offset.*, .little);
        offset.* = std.mem.alignForward(u64, offset.* + bytes, 32);
    }

    fn producer(g: *const ir.Graph, id: ir.ValueId) !ir.Node {
        for (g.nodes.items) |node| if (node.output == id) return node;
        return error.TestUnexpectedResult;
    }

    fn usingWeight(file: *const gguf.GgufFile, g: *const ir.Graph, name: []const u8) !ir.Node {
        const offset = (file.tensor(name) orelse return error.TestUnexpectedResult).abs_offset;
        for (g.nodes.items) |n| for (n.inputSlice()) |id| {
            const desc = g.values.items[id];
            if (desc.kind == .weight and desc.storage_offset == offset) return n;
        };
        return error.TestUnexpectedResult;
    }

    fn literal(d: *const gguf.DecodeGraph, id: ir.ValueId) ![]const f32 {
        for (d.constants) |c| if (c.value == id and c.data == .f32) return c.data.f32;
        return error.TestUnexpectedResult;
    }
};

test "GGUF generic optional tensors and metadata compose in a two-layer decode graph" {
    var buf: std.Io.Writer.Allocating = .init(t.allocator);
    defer buf.deinit();
    try OptionalGguf.write(&buf);
    var file = try gguf.parseFromSlice(t.allocator, buf.written());
    defer file.deinit();
    var decode = try gguf.buildDecodeGraph(t.allocator, &file);
    defer decode.deinit();
    const g = &decode.graph;
    try g.validate();
    var layers: usize = 0;
    for (g.nodes.items) |n| if (n.op == .sdpa) {
        try t.expectEqual(@as(u32, if (layers == 0) 2 else 0), n.op.sdpa.sliding_window);
        try t.expectEqual(1, n.op.sdpa.kv_heads);
        try t.expectEqualDeep(ir.Shape.fromStatic(&.{ 2, 1, 4 }), g.values.items[n.inputs[0]].shape);
        try t.expectEqualDeep(ir.Shape.fromStatic(&.{ 2, 1, 2 }), g.values.items[n.output].shape);
        // Trace the selected layer's RoPE from Q back to its inverse frequencies.
        const q = try OptionalGguf.producer(g, n.inputs[0]);
        const weighted = try OptionalGguf.producer(g, q.inputs[0]);
        const cos = try OptionalGguf.producer(g, weighted.inputs[1]);
        const cos_half = try OptionalGguf.producer(g, cos.inputs[0]);
        const theta = try OptionalGguf.producer(g, cos_half.inputs[0]);
        const freq = try OptionalGguf.literal(&decode, theta.inputs[1]);
        try t.expectEqual(2, freq.len);
        try t.expectEqual(@as(f32, 1), freq[0]);
        try t.expectApproxEqAbs(@as(f32, if (layers == 0) 0.1 else 0.01), freq[1], 1e-6);
        if (layers == 0) {
            const q_norm = try OptionalGguf.usingWeight(&file, g, "blk.0.attn_q_norm.weight");
            try t.expectEqual(q_norm.output, weighted.inputs[0]);
            const q_scale = try OptionalGguf.producer(g, (try OptionalGguf.producer(g, q_norm.inputs[0])).inputs[1]);
            try t.expectEqualDeep(ir.Shape.fromStatic(&.{ 2, 1, 1 }), g.values.items[q_scale.output].shape);
            const k_norm = try OptionalGguf.usingWeight(&file, g, "blk.0.attn_k_norm.weight");
            const k_cache = try OptionalGguf.producer(g, n.inputs[1]);
            const k_rope = try OptionalGguf.producer(g, k_cache.inputs[1]);
            try t.expectEqual(k_norm.output, (try OptionalGguf.producer(g, k_rope.inputs[0])).inputs[0]);

            const gate = try OptionalGguf.usingWeight(&file, g, "blk.0.attn_gate.weight");
            const query = try OptionalGguf.usingWeight(&file, g, "blk.0.attn_q.weight");
            try t.expectEqual(query.inputs[0], gate.inputs[0]);
            const project = try OptionalGguf.usingWeight(&file, g, "blk.0.attn_output.weight");
            const gated = try OptionalGguf.producer(g, project.inputs[0]);
            try t.expect(gated.op == .binary and gated.op.binary == .mul);
            try t.expectEqual(n.output, (try OptionalGguf.producer(g, gated.inputs[0])).inputs[0]);
            const sigmoid = try OptionalGguf.producer(g, gated.inputs[1]);
            try t.expect(sigmoid.op == .unary and sigmoid.op.unary == .sigmoid);
            try t.expectEqual(gate.output, sigmoid.inputs[0]);
        }
        layers += 1;
    };
    try t.expectEqual(2, layers);
    for ([_][2][]const u8{
        .{ "blk.0.post_attention_norm.weight", "blk.0.attn_output.weight" },
        .{ "blk.0.post_ffw_norm.weight", "blk.0.ffn_down.weight" },
    }) |names| {
        const post = try OptionalGguf.usingWeight(&file, g, names[0]);
        const projection = try OptionalGguf.usingWeight(&file, g, names[1]);
        const normalized = try OptionalGguf.producer(g, post.inputs[0]);
        try t.expectEqual(projection.output, normalized.inputs[0]);
        const residual = g.nodes.items[post.id + 1];
        try t.expect(residual.op == .binary and residual.op.binary == .add);
        try t.expectEqual(post.output, residual.inputs[1]);
    }
    const cap = try OptionalGguf.producer(g, decode.logits);
    const tanh = try OptionalGguf.producer(g, cap.inputs[0]);
    const div = try OptionalGguf.producer(g, tanh.inputs[0]);
    const scale = try OptionalGguf.producer(g, div.inputs[0]);
    try t.expect(cap.op == .binary and cap.op.binary == .mul);
    try t.expect(tanh.op == .unary and tanh.op.unary == .tanh);
    try t.expect(div.op == .binary and div.op.binary == .div);
    try t.expect(scale.op == .binary and scale.op.binary == .mul);
    try t.expectEqual(cap.inputs[1], div.inputs[1]);
    try t.expectEqualSlices(f32, &.{20}, try OptionalGguf.literal(&decode, cap.inputs[1]));
    try t.expectEqualSlices(f32, &.{0.125}, try OptionalGguf.literal(&decode, scale.inputs[1]));

    var overrides = try gguf.buildDecodeGraphWithOptions(t.allocator, &file, .{
        .embedding_rms_norm = true,
        .post_norm_epsilon = 1e-8,
        .rope_swa_only = true,
        .rope_layout = .split_half,
    });
    defer overrides.deinit();
    const og = &overrides.graph;
    try t.expect(og.nodes.items[0].op == .gather and og.nodes.items[1].op == .binary and og.nodes.items[1].op.binary == .mul);
    try t.expectEqual(og.nodes.items[0].output, og.nodes.items[1].inputs[0]);
    var seen: usize = 0;
    for (og.nodes.items) |n| if (n.op == .sdpa) {
        const q = try OptionalGguf.producer(og, n.inputs[0]);
        if (seen == 0) {
            const right = try OptionalGguf.producer(og, q.inputs[1]);
            const gather = try OptionalGguf.producer(og, right.inputs[0]);
            try t.expect(gather.op == .gather);
            const indices = for (overrides.constants) |c| {
                if (c.value == gather.inputs[1]) break c.data.u32;
            } else return error.TestUnexpectedResult;
            try t.expectEqualSlices(u32, &.{ 2, 3, 0, 1 }, indices);
        } else {
            try t.expect(q.op == .pad_slice_reshape and q.op.pad_slice_reshape.kind == .reshape);
        }
        seen += 1;
    };
    try t.expectEqual(2, seen);
    const post = try OptionalGguf.usingWeight(&file, og, "blk.0.post_attention_norm.weight");
    const norm = try OptionalGguf.producer(og, post.inputs[0]);
    const rsqrt = try OptionalGguf.producer(og, norm.inputs[1]);
    const eps_add = try OptionalGguf.producer(og, rsqrt.inputs[0]);
    try t.expectEqualSlices(f32, &.{1e-8}, try OptionalGguf.literal(&overrides, eps_add.inputs[1]));

    const a = file.arena.allocator();
    const pattern = "not_a_known_architecture.attention.sliding_window_pattern";
    const original = file.metadata.get(pattern).?;
    try file.metadata.put(a, pattern, .{ .array = .{ .elem_type = .bool, .items = original.array.items[0..1] } });
    try t.expectError(error.InvalidModelMetadata, gguf.buildDecodeGraph(t.allocator, &file));
    try file.metadata.put(a, pattern, .{ .array = .{ .elem_type = .u8, .items = &.{ .{ .u8 = 1 }, .{ .u8 = 0 } } } });
    try t.expectError(error.InvalidModelMetadata, gguf.buildDecodeGraph(t.allocator, &file));
    try file.metadata.put(a, pattern, .{ .u32 = 2 });
    var periodic = try gguf.buildDecodeGraph(t.allocator, &file);
    defer periodic.deinit();
    for (periodic.graph.nodes.items, g.nodes.items) |p_node, b_node| if (b_node.op == .sdpa) {
        try t.expectEqual(b_node.op.sdpa.sliding_window, p_node.op.sdpa.sliding_window);
    };
    try t.expect(file.metadata.remove(pattern));
    var default_window = try gguf.buildDecodeGraph(t.allocator, &file);
    defer default_window.deinit();
    for (default_window.graph.nodes.items) |n| if (n.op == .sdpa) {
        try t.expectEqual(2, n.op.sdpa.sliding_window);
    };
    const key_len = "not_a_known_architecture.attention.key_length";
    try file.metadata.put(a, key_len, .{ .u32 = 3 });
    try t.expectError(error.TensorShapeMismatch, gguf.buildDecodeGraph(t.allocator, &file));
    try file.metadata.put(a, key_len, .{ .u32 = 4 });
    try file.metadata.put(a, "not_a_known_architecture.attention.value_length", .{ .u32 = 3 });
    try t.expectError(error.TensorShapeMismatch, gguf.buildDecodeGraph(t.allocator, &file));
}

test "live GGUF Q4_0 stories15M" {
    try testGguf("ZORD_GGUF_SMALL", .{ .tensors = 57, .metadata = 20, .data_offset = 727136, .classes = 5, .embedding = 288, .vocab = 32000, .blocks = 6, .embedding_type = .q4_0 });
}

test "live GGUF Q4_K_M Llama-3.2-3B" {
    try testGguf("ZORD_GGUF_LARGE", .{ .tensors = 255, .metadata = 35, .data_offset = 7837984, .classes = 7, .embedding = 3072, .vocab = 128256, .blocks = 28, .embedding_type = .q6_k });
}
