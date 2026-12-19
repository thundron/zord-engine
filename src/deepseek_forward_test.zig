const std = @import("std");
const f = @import("deepseek_forward.zig");
const engram = @import("deepseek_engram.zig");
const moe = @import("deepseek_moe.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;
const fixtures = @import("deepseek_fixture.zig");
const hidden = fixtures.hidden;
const vocab = fixtures.vocab;
const head_dim = fixtures.head_dim;
const tokens = fixtures.tokens;
const cfg = fixtures.cfg;
const fixture = fixtures.fixture;

// Reference hidden states for the 8-layer Flash-1214 fixture (full-prefill
// float32 forward pass across ShortAttention/FrozenIndexer, HyperConnection,
// DeepSeekMoE/DeepSeekGate/DeepSeekExpert, and Engram/hash_ids).
const oracle_hidden = [tokens.len][hidden]f32{
    .{ 0.844974935, -1.55770671, 0.285117269, -0.149856821, 1.269696 },
    .{ 0.89367342, -1.1636765, 0.612345099, 0.565767944, 1.41806734 },
    .{ 0.269075155, 0.251996279, 2.03632021, 0.231863409, 1.00444973 },
    .{ -0.723238051, -0.0107516926, 1.61260951, -1.42785442, -0.83781445 },
    .{ 1.64641976, -0.985553086, -0.544567287, 0.623299241, -0.960180223 },
    .{ 0.143623665, -1.46631157, -1.17760789, -1.08915675, 0.860462606 },
    .{ -1.10185277, -0.198019296, 1.87537277, -0.872329891, 0.485415637 },
    .{ 0.0695419461, 1.80212736, 0.923213601, -0.420569986, -0.9216609 },
    .{ 0.941264689, 1.16078484, -0.420912862, 1.3941735, -1.08050811 },
};
const oracle_logits = [tokens.len][vocab]f32{
    .{ 1.04308593, -2.50226259, -1.54094005, -0.795945764, 0.704625905, -0.595010638, 0.497160941, 1.37300396 },
    .{ 0.679107785, -1.71470964, -1.66596413, -0.567065179, 0.719165862, -0.318707734, 0.16974704, 1.70835531 },
    .{ -0.640774429, 0.598965585, -0.500945568, -1.03625488, 1.60646534, -0.239541784, -0.622341931, -0.440540284 },
    .{ -0.741058946, 0.986456871, 0.96692723, -1.49104142, 1.0382632, -0.158471063, -0.44018963, -3.16034746 },
    .{ -0.293386102, -0.492279261, -0.790271699, -0.0628529564, -1.28668714, 1.01556742, 0.67587918, 1.36160219 },
    .{ 1.7558136, -3.24879837, -0.748562396, -0.187313646, 0.0979789495, -1.02866495, 0.955719471, 1.00111675 },
    .{ -0.064338699, 0.342840463, 0.227788359, -1.32804048, 1.69133544, -0.653361559, -0.732765794, -2.25294662 },
    .{ -1.74009728, 2.49839568, 1.44366384, -0.241348639, 0.375464439, 0.359416813, -0.420725584, -1.83114827 },
    .{ -1.36254346, 2.11027932, 0.335237235, 0.971381485, -1.31462312, 1.30570793, -0.0922636986, 0.920951128 },
};
const oracle_tap = [tokens.len][hidden]f32{
    .{ -0.266003191, -1.58455443, 0.665043771, -0.897147179, 0.383466959 },
    .{ -0.559091687, -1.18230832, 0.710077167, -0.381550848, -0.057897374 },
    .{ -0.218086153, -0.638514757, 1.17685282, -0.77704078, 0.223374054 },
    .{ -0.949965656, -0.769813061, 1.70013416, -3.717067, -3.15060425 },
    .{ 1.83755922, -1.9476006, -0.346838832, 1.09081769, -1.40404606 },
    .{ -0.170051143, -1.87955654, -0.891637027, -2.04433775, 1.02461267 },
    .{ -1.01913881, -0.818552911, 0.545548558, -2.17741179, -0.34711346 },
    .{ 0.105942957, 1.50929117, 0.579364538, -1.27018166, -2.43922067 },
    .{ 1.39143014, 0.468000174, -1.13770306, 2.11965609, -1.88448405 },
};

fn expectRows(comptime width: usize, expected: *const [tokens.len][width]f32, actual: []const f32) !void {
    for (expected, 0..) |r, i| {
        for (r, actual[i * width ..][0..width]) |a, b| try t.expectApproxEqAbs(a, b, 2e-5);
    }
}

test "Flash image embedding override preserves token identity and causal history" {
    var memory = std.heap.ArenaAllocator.init(t.allocator);
    defer memory.deinit();
    const w = try fixture(memory.allocator(), cfg);
    const text = try f.Graph.init(cfg, w);
    var c = cfg;
    c.image_token_id = 5;
    const vision = try f.Graph.init(c, w);
    var expected = try text.newState(t.allocator, tokens.len, .f32);
    defer expected.deinit();
    var actual = try vision.newState(t.allocator, tokens.len, .f32);
    defer actual.deinit();
    try t.expectError(error.UnsupportedImageToken, actual.step(5, .{}));
    try t.expectError(error.InvalidVisionPlaceholder, actual.stepImage(5, &.{0}, .{}));
    try t.expectEqual(@as(usize, 0), actual.position);
    for (tokens) |token| {
        var want: [vocab]f32 = undefined;
        var got: [vocab]f32 = undefined;
        try expected.step(token, .{ .logits = &want });
        if (token == c.image_token_id) {
            var row: [hidden]f32 = undefined;
            try w.embed.read(token, &row);
            try actual.stepImage(token, &row, .{ .logits = &got });
        } else try actual.step(token, .{ .logits = &got });
        try t.expectEqualSlices(f32, &want, &got);
    }
}

test "V4.1 eight-layer host graph matches archived CPU MLX full prefill" {
    var a = std.heap.ArenaAllocator.init(t.allocator);
    defer a.deinit();
    const graph = try f.Graph.init(cfg, try fixture(a.allocator(), cfg));
    try t.expectError(error.InvalidAttentionQuantizationShape, graph.newState(t.allocator, tokens.len, .f32_attention_quantized));
    var state = try graph.newState(t.allocator, tokens.len, .f32);
    defer state.deinit();
    var h: [tokens.len * hidden]f32 = undefined;
    var logits: [tokens.len * vocab]f32 = undefined;
    var tap: [tokens.len * hidden]f32 = undefined;
    try state.forward(&tokens, .{ .hidden = &h, .logits = &logits, .taps = &.{.{ .layer = 5, .output = &tap }} });
    try expectRows(hidden, &oracle_hidden, &h);
    try expectRows(vocab, &oracle_logits, &logits);
    try expectRows(hidden, &oracle_tap, &tap);
    try t.expectEqual(tokens.len, state.position);
    try t.expectEqual(4 * head_dim, state.cache[1].raw.len);
    try t.expectEqual(4 * head_dim, state.cache[1].compressed.len);
    try t.expectEqual(9 * head_dim, state.cache[3].compressed.len);
    try t.expectEqual(0, state.cache[4].compressed.len);
    try t.expectEqual(0, state.cache[5].index_keys.len);
    try t.expectEqualSlices(usize, &.{8}, state.scratch.attention.selected[0..state.scratch.attention.selected_len]);
    try t.expectError(error.CacheFull, state.step(0, .{}));

    state.reset();
    var other = try graph.newState(t.allocator, tokens.len, .f32);
    defer other.deinit();
    var by_step: [tokens.len * vocab]f32 = undefined;
    for (tokens, 0..) |token, i| {
        try state.step(token, .{ .logits = by_step[i * vocab ..][0..vocab] });
        try other.step(tokens[tokens.len - i - 1], .{});
    }
    try t.expectEqualSlices(f32, &logits, &by_step);

    state.reset();
    try state.forward(tokens[0..3], .{ .logits = by_step[0 .. 3 * vocab] });
    try state.forward(tokens[3..], .{ .logits = by_step[3 * vocab ..] });
    try t.expectEqualSlices(f32, &logits, &by_step);
}

test "V4.1 graph attention activation round-trips match archive with quantization enabled" {
    var a = std.heap.ArenaAllocator.init(t.allocator);
    defer a.deinit();
    var c = cfg;
    c.head_dim = 32;
    c.index_head_dim = 32;
    c.qk_rope_head_dim = 8;
    const graph = try f.Graph.init(c, try fixture(a.allocator(), c));
    var float = try graph.newState(t.allocator, tokens.len, .f32_attention_quantized);
    defer float.deinit();
    var rounded = try graph.newState(t.allocator, tokens.len, .bf16_attention_quantized);
    defer rounded.deinit();

    // Same archived MLX path as above, this time retaining its quantizers
    // for raw/window, compressed, index and grouped output activations.
    const expected = [tokens.len][vocab]f32{
        .{ 0.780790627, 0.0343337618, 0.827633798, 0.071375452, -0.316580325, -0.24423632, -0.303706944, -1.91273582 },
        .{ -0.236353263, 1.04430926, 0.901241839, -0.963346243, 0.497567147, -0.00862666871, -0.654412448, -3.02171922 },
        .{ -0.357357413, 1.20586908, 0.886884868, -1.02025938, 0.613957345, 0.00965771731, -0.727117598, -3.05205297 },
        .{ -1.30300772, 1.22941065, 0.940940142, -1.52943552, 1.32426035, -0.150647044, -0.301750332, -2.63475871 },
        .{ -1.33626163, 0.949846148, 0.738396823, -1.49958265, 1.49838948, -0.275389075, -0.152510747, -2.0561626 },
        .{ -1.48818815, 1.44392991, 1.06040525, -0.300549597, -0.57289499, 0.746219873, 0.304878294, -1.11389351 },
        .{ -1.50590622, 0.775387645, 0.302357376, -0.348724157, 0.107027806, 0.40731886, 0.478708953, 0.37204811 },
        .{ -0.0873058513, -0.711084068, -1.3886205, 0.417548209, -0.662219763, 0.605031133, 0.483197361, 2.84506845 },
        .{ 0.673162282, -2.20811319, -1.34584725, 0.173547417, -0.291328877, -0.164726913, 0.949350893, 2.72055745 },
    };
    var logits: [tokens.len * vocab]f32 = undefined;
    try float.forward(&tokens, .{ .logits = &logits });
    for (expected, 0..) |r, i| for (r, logits[i * vocab ..][0..vocab]) |x, y| {
        try t.expectApproxEqAbs(x, y, 5e-5); // observed max 2.49e-5 in FP32
    };

    const rounded_expected = [tokens.len][vocab]f32{
        .{ 0.75390625, 0.07275390625, 0.82421875, 0.04296875, -0.3203125, -0.21484375, -0.31640625, -1.9453125 },
        .{ -0.255859375, 1.0625, 0.87109375, -0.99609375, 0.53125, -0.00084686279296875, -0.671875, -3.015625 },
        .{ -0.35546875, 1.1328125, 0.859375, -1.09375, 0.66015625, -0.01324462890625, -0.69921875, -3.0625 },
        .{ -1.3203125, 1.265625, 0.94921875, -1.53125, 1.28125, -0.11376953125, -0.302734375, -2.65625 },
        .{ -1.34375, 0.96875, 0.7265625, -1.4921875, 1.5, -0.26953125, -0.166015625, -2.046875 },
        .{ -1.515625, 1.75, 1.21875, -0.341796875, -0.494140625, 0.75, 0.1142578125, -1.5546875 },
        .{ -1.515625, 0.75390625, 0.484375, -0.4453125, 0.11767578125, 0.35546875, 0.52734375, 0.03662109375 },
        .{ -0.38671875, -0.3828125, -1.2265625, 0.318359375, -0.51953125, 0.63671875, 0.439453125, 2.640625 },
        .{ 0.470703125, -2, -1.265625, 0.1494140625, -0.2021484375, -0.1484375, 0.9375, 2.6875 },
    };
    try rounded.forward(&tokens, .{ .logits = &logits });
    for (rounded_expected, 0..) |r, i| try t.expectEqualSlices(f32, &r, logits[i * vocab ..][0..vocab]);
}

const FallibleRows = struct {
    base: f.Rows,
    remaining: ?usize = null,

    fn read(ptr: *const anyopaque, row: usize, output: []f32) !void {
        const self: *FallibleRows = @ptrCast(@alignCast(@constCast(ptr)));
        if (self.remaining) |*n| {
            if (n.* == 0) return error.MockReadFailed;
            n.* -= 1;
        }
        try self.base.read(row, output);
    }
};

test "V4.1 preflights whole chunks and permits retry after an Engram provider error" {
    var a = std.heap.ArenaAllocator.init(t.allocator);
    defer a.deinit();
    const w = try fixture(a.allocator(), cfg);
    const layers = @constCast(w.layers);
    var provider: FallibleRows = .{ .base = layers[5].engram.?.table, .remaining = 7 };
    layers[5].engram.?.table.storage = .{ .custom = .{ .ctx = &provider, .read = FallibleRows.read } };
    var c = cfg;
    c.image_token_id = 4;
    const graph = try f.Graph.init(c, w);
    var state = try graph.newState(t.allocator, tokens.len, .f32);
    defer state.deinit();
    try t.expectError(error.InvalidShape, state.forward(tokens[0..2], .{ .logits = &.{} }));
    try t.expectError(error.TokenOutOfRange, state.forward(&.{ 0, 123 }, .{}));
    try t.expectError(error.UnsupportedImageToken, state.forward(&.{ 0, 4 }, .{}));
    try t.expectEqual(0, state.position);
    try t.expectEqual(7, provider.remaining.?);
    var logits: [3 * vocab]f32 = undefined;
    try t.expectError(error.MockReadFailed, state.forward(tokens[0..3], .{ .logits = &logits }));
    try t.expectEqual(1, state.position);
    provider.remaining = null;
    try state.forward(tokens[1..3], .{ .logits = logits[vocab..] });
    for (oracle_logits[0..3], 0..) |expected, i| {
        for (expected, logits[i * vocab ..][0..vocab]) |x, y| try t.expectApproxEqAbs(x, y, 2e-5);
    }
}

const Projection = struct {
    base: f.Linear,
    poison: bool = false,

    fn write(ptr: *const anyopaque, first_row: usize, input: []const f32, output: []f32) void {
        const self: *const Projection = @ptrCast(@alignCast(ptr));
        if (self.poison) @memset(output, std.math.nan(f32)) else self.base.projectRows(first_row, input, output);
    }

    fn view(self: *const Projection) f.Linear {
        return .{ .rows = self.base.rows, .cols = self.base.cols, .storage = .{ .custom = .{ .ctx = self, .project = write } } };
    }
};

test "V4.1 late route failure preserves prefix after ring wrap and compressed row writes" {
    var a = std.heap.ArenaAllocator.init(t.allocator);
    defer a.deinit();
    const w = try fixture(a.allocator(), cfg);
    const layers = @constCast(w.layers);
    var router: Projection = .{ .base = layers[7].moe.router };
    const output_group: Projection = .{ .base = layers[3].attention.o_a };
    layers[7].moe.router = router.view();
    layers[3].attention.o_a = output_group.view();
    const graph = try f.Graph.init(cfg, w);
    var state = try graph.newState(t.allocator, tokens.len, .f32);
    defer state.deinit();
    const n = 5; // wrap raw ring, leave half of a ratio-2 block pending
    try state.forward(tokens[0..n], .{});
    router.poison = true;
    try t.expectError(error.InvalidRouterScore, state.step(4, .{}));
    try t.expectEqual(n, state.position);
    router.poison = false;
    var logits: [(tokens.len - n) * vocab]f32 = undefined;
    try state.forward(tokens[n..], .{ .logits = &logits });
    for (oracle_logits[n..], 0..) |expected, i| {
        for (expected, logits[i * vocab ..][0..vocab]) |x, y| try t.expectApproxEqAbs(x, y, 2e-5);
    }
}

test "V4.1 configurable softmax ignores sqrt-softplus correction and uses configured top-k" {
    var c = cfg;
    c.scoring_func = .softmax;
    c.num_experts_per_tok = 2;
    const routes = try moe.routeConfiguredV41(c, &.{ 1000, 1001, 999 }, &.{ 0, 0, 1e5 });
    try t.expectEqualSlices(u32, &.{ 1, 0 }, routes.ids[0..routes.count]);
    try t.expectApproxEqAbs(c.routed_scaling_factor, routes.weights[0] + routes.weights[1], 1e-6);
}

test "V4.1 route bias selects independent of mixture weights, with stable ties" {
    const r = try moe.routeV41(&.{ -100, 0, 4, 4 }, &.{ 3, 0, 0, 0 }, 2, true, 1.5);
    try t.expectEqualSlices(u32, &.{ 0, 2 }, r.ids[0..r.count]);
    try t.expect(r.weights[0] < 1e-20);
    try t.expectApproxEqAbs(@as(f32, 1.5), r.weights[1], 1e-6);
    const single = try moe.routeV41(&.{0}, &.{0}, 1, true, 1.5);
    try t.expectApproxEqAbs(@as(f32, 1.2488319), single.weights[0], 1e-6);
    try t.expectError(error.InvalidRouterScore, moe.routeV41(&.{std.math.inf(f32)}, &.{0}, 1, true, 1));
}

// Projection/config fields from the actual V4.1-Flash-1214 config.json;
// 40 backbone ratios plus 3 draft-only zeros are intentional.
const flash_config =
    \\{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","image_token_id":129264,
    \\ "quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"ue8m0","expert_dtype":"fp4"},
    \\ "text_config":{"model_type":"deepseek_v41_text","vocab_size":129280,"hidden_size":5120,"moe_intermediate_size":2304,
    \\ "num_hidden_layers":40,"num_attention_heads":64,"num_key_value_heads":1,"head_dim":512,"qk_rope_head_dim":64,
    \\ "q_lora_rank":1280,"o_lora_rank":1024,"o_groups":8,"hidden_act":"silu","swiglu_limit":10,"rms_norm_eps":1e-20,
    \\ "attention_bias":false,"attention_dropout":0.0,"use_cache":true,"tie_word_embeddings":false,
    \\ "max_position_embeddings":1048576,"rope_theta":10000,
    \\ "rope_scaling":{"rope_type":"yarn","factor":16,"beta_fast":32,"beta_slow":1,"original_max_position_embeddings":65536},
    \\ "n_routed_experts":384,"n_shared_experts":1,"num_experts_per_tok":6,"scoring_func":"sqrtsoftplus","topk_method":"noaux_tc",
    \\ "norm_topk_prob":true,"routed_scaling_factor":1.5,"sliding_window":128,
    \\ "compress_ratios":[0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
    \\ "compress_rope_theta":160000,"kv_source_layer_ids":[2,8,14,20],"index_source_layer_ids":[2,8,14,20,24,28,32,36],
    \\ "index_n_heads":32,"index_head_dim":128,"index_topk":512,"candidate_source_layer_id":20,"candidate_topk_blocks":2048,
    \\ "candidate_block_size":8,"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":1e-06,"engram_layer_ids":[1,14],
    \\ "engram_num_embeddings":[384006168,384016682],"engram_max_ngram_size":4,"engram_vocab_size":16000000,
    \\ "engram_n_heads":8,"engram_head_dim":256,"engram_pad_token_id":2,"engram_compressed_vocab_size":99092,"num_nextn_predict_layers":3}}
;

test "V4.1 published 1214 topology and Engram hashed rows match the checkpoint config" {
    var parsed = try f.Config.parse(t.allocator, flash_config);
    defer parsed.deinit();
    const c = parsed.value;
    try t.expectEqual(40, c.num_hidden_layers);
    try t.expectEqual(43, c.compress_ratios.len);
    try t.expectEqual(null, c.layerLayout(1).kv_source);
    try t.expectEqual(2, c.layerLayout(7).kv_source.?);
    try t.expectEqual(14, c.layerLayout(19).kv_source.?);
    try t.expect(c.layerLayout(20).emits_candidates);
    try t.expect(c.layerLayout(24).reads_candidates);
    try t.expectEqual(20, c.layerLayout(39).kv_source.?);
    try t.expectEqual(36, c.layerLayout(39).index_source.?);
    try t.expectEqual(6144, c.engram.?.width());

    // Only IDs used in this test are included; 129279 folds to 99091.
    // Goldens from archived exl3_mlx.engram.hash_layout/hash_ids using the
    // real 1214 config + local tokenizer remap (not the legacy EOS rule).
    var remap: [45]u32 = undefined;
    for (&remap, 0..) |*v, i| v.* = @intCast(i);
    remap[0] = 99091;
    const l1 = try engram.V41Hash.init(c.engram.?, 0, &remap, engram.flash1214Multipliers(1).?);
    const l14 = try engram.V41Hash.init(c.engram.?, 1, &remap, engram.flash1214Multipliers(14).?);
    var rows: [24]usize = undefined;
    try l1.rows(&.{ 9, 1, 7 }, &rows);
    try t.expectEqual([_]usize{ 4254504, 26095629, 35354081, 61422254, 76527008, 81562622, 100080690, 123562211, 134370478, 150245294, 160884486, 176600238, 192442431, 208364902, 224250012, 245495445, 263344679, 276056730, 300262163, 304364935, 333767544, 337870594, 353193476, 374805534 }, rows);
    try l14.rows(&.{ 0, 44, 13, 9 }, &rows);
    try t.expectEqual([_]usize{ 3630539, 28826933, 43579012, 62939399, 65876987, 90619447, 111741993, 115769096, 135156502, 151579176, 172991724, 179494822, 192857214, 213699193, 227493465, 247904842, 264991114, 285985564, 292716704, 307888506, 320986437, 349117128, 355337759, 373583715 }, rows);

    var broken = c;
    broken.index_source_layer_ids = &.{ 2, 8, 14, 24, 28, 32, 36 };
    try t.expectError(error.InvalidDeepSeekLayers, broken.validate());
    broken = c;
    broken.compress_ratios = broken.compress_ratios[0..41];
    try t.expectError(error.InvalidDeepSeekLayers, broken.validate());
}
