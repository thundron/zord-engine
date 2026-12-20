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
