//! Standalone frontend tests (Zig 0.17.1): from the worktree root run
//! zig test --dep v2 -Mroot=src/frontends/frontends_test.zig -Mv2=src/v2_root.zig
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
        .{ .conv_nd = .{ .pads = .{ 1, 2, 3, 4, 5, 6 }, .dilations = .{ 3, 2, 1 }, .groups = 7, .transposed = true } },
        .{ .unary = .rsqrt },
        .{ .binary = .pow },
        .{ .where = {} },
        .{ .bitop = .bit_xor },
        .{ .reduce_sum = .{ .axis = -3, .keep_dims = false } },
        .{ .reduce_max = .{ .axis = 1 } },
        .{ .scan_linear = .{ .reverse = true, .delta_rule = true } },
        .{ .fft = .{ .inverse = true, .real_input = false, .fft_len = 2048 } },
        .{ .gather = .{ .axis = -2 } },
        .{ .scatter_add = .{ .axis = 3 } },
        .{ .topk = .{ .k = 7, .sorted = false } },
        .{ .pad_slice_reshape = .{ .kind = .transpose, .perm = .{ 1, 0, 2, 3, 4, 5 }, .axis = 1, .scale_factor = 3 } },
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
    var binary = try zgraph.decodeBinary(a, bytes);
    defer binary.deinit();
    const text = try zgraph.encodeJson(a, &graph);
    defer a.free(text);
    try t.expect(std.mem.indexOf(u8, text, "\"bits:7fc09876\"") != null);
    var json = try zgraph.decodeJson(a, text);
    defer json.deinit();
    for ([_]*ir.Graph{ &binary, &json }) |actual| {
        try actual.validate();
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
    try t.expectError(error.UnsupportedVersion, zgraph.decodeBinary(a, "ZGRF\x02"));
    try t.expectError(error.UnsupportedVersion, zgraph.decodeJson(a, "{\"version\":2,\"values\":[],\"nodes\":[],\"inputs\":[],\"outputs\":[]}"));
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

/// Core validate is currently a reference-range check; assert topology and
/// exactly one SSA definition per produced value as well on real lowerings.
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

// Keep the fixture independent of the frontend wire decoder. These fields
// all have one-byte tags and lengths, unlike the actual model assets.
fn protoMessage(comptime field: u8, comptime data: []const u8) []const u8 {
    comptime std.debug.assert(field > 0 and field < 16 and data.len < 128);
    return &[_]u8{ field << 3 | 2, data.len } ++ data;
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

test "live GGUF Q4_0 stories15M" {
    try testGguf("ZORD_GGUF_SMALL", .{ .tensors = 57, .metadata = 20, .data_offset = 727136, .classes = 5, .embedding = 288, .vocab = 32000, .blocks = 6, .embedding_type = .q4_0 });
}

test "live GGUF Q4_K_M Llama-3.2-3B" {
    try testGguf("ZORD_GGUF_LARGE", .{ .tensors = 255, .metadata = 35, .data_offset = 7837984, .classes = 7, .embedding = 3072, .vocab = 128256, .blocks = 28, .embedding_type = .q6_k });
}
