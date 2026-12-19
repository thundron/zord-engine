const std = @import("std");
const draft = @import("deepseek_draft.zig");
const dspark = @import("deepseek_dspark.zig");
const forward = @import("deepseek_forward.zig");
const verify = @import("deepseek_speculative.zig");
const checkpoint = @import("deepseek_checkpoint.zig");
const Allocator = std.mem.Allocator;
const t = std.testing;

const hidden = 5;
const heads = 4;
const dim = 32;
const q_rank = 4;
const groups = 2;
const o_rank = 3;
const mid = 4;
const experts = 4;
const vocab = 9;
const block = 5;
const prior = 7;
const window = 3;
const width = hidden * 3;
const target: forward.Config = .{
    .hidden_size = hidden,
    .vocab_size = vocab,
    .num_hidden_layers = 4,
    .num_nextn_predict_layers = 3,
    .max_position_embeddings = 24,
    .rms_norm_eps = 1e-20,
    .num_attention_heads = heads,
    .head_dim = dim,
    .qk_rope_head_dim = 8,
    .q_lora_rank = q_rank,
    .o_lora_rank = o_rank,
    .o_groups = groups,
    .sliding_window = window,
    .rope_theta = 10000,
    .compress_rope_theta = 160000,
    .rope_scaling = .{ .factor = 16, .beta_fast = 32, .beta_slow = 1, .original_max_position_embeddings = 32 },
    .compress_ratios = &.{ 0, 0, 0, 0 },
    .kv_source_layer_ids = &.{},
    .index_source_layer_ids = &.{},
    .index_n_heads = 2,
    .index_head_dim = 8,
    .index_topk = 2,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6,
    .moe_intermediate_size = mid,
    .n_routed_experts = 6, // different from draft, as in 1214
    .num_experts_per_tok = 2,
    .norm_topk_prob = true,
    .routed_scaling_factor = 1.5,
    .swiglu_limit = 0.35,
};
const cfg: dspark.HeadConfig = .{
    .taps = .{ .layer_ids = &.{ 0, 2, 3 }, .layers = 4, .hidden = hidden, .window_size = window, .full_pre_anchor_window = true },
    .stages = 3,
    .block_size = block,
    .noise_token = vocab - 1,
    .eos = 1,
    .vocab = vocab,
    .markov_rank = 3,
    .routed_experts = experts,
    .expert_top_k = 3,
    .rms_eps = 1e-20,
};

fn generate(output: []f32, tag: usize, scale: f32, shift: f32) void {
    for (output, 0..) |*x, i| {
        const q: f32 = @floatFromInt(((tag * 73 + 19) * (i + 13) * 101 + (i * i + 17 * i) * 17 + tag * tag * 37) % 211);
        x.* = ((q - 105) / 113) * scale + shift;
    }
}

fn vec(a: Allocator, n: usize, tag: usize, scale: f32, shift: f32) ![]const f32 {
    const output = try a.alloc(f32, n);
    generate(output, tag, scale, shift);
    return output;
}

fn lin(a: Allocator, rows: usize, cols: usize, tag: usize, scale: f32) !forward.Linear {
    return .dense(rows, cols, try vec(a, rows * cols, tag, scale, 0));
}

fn norm(a: Allocator, n: usize, tag: usize) ![]const f32 {
    return vec(a, n, tag, 0.27, 1);
}

fn hc(a: Allocator, tag: usize) !forward.HyperConnection {
    var base: [24]f32 = undefined;
    generate(&base, tag + 1, 0.34, 0);
    return .{ .function = try lin(a, 24, 4 * hidden, tag, 0.38), .scale = .{ 0.9, 1.3, 1.1 }, .base = base };
}

fn expert(a: Allocator, tag: usize) !forward.Expert {
    return .{
        .gate = try lin(a, mid, hidden, tag, 0.85),
        .down = try lin(a, hidden, mid, tag + 1, 0.8),
        .up = try lin(a, mid, hidden, tag + 2, 0.74),
    };
}

fn makeStages(a: Allocator) ![]draft.StageWeights {
    const stages = try a.alloc(draft.StageWeights, cfg.stages);
    for (stages, 0..) |*stage, i| {
        const tag = i * 100;
        const routed = try a.alloc(forward.Expert, experts);
        for (routed, 0..) |*e, j| e.* = try expert(a, tag + 33 + j * 3);
        const group_width = heads * dim / groups;
        const group_size = o_rank * group_width;
        const o_a = try a.alloc(f32, groups * group_size);
        for (0..groups) |g| generate(o_a[g * group_size ..][0..group_size], tag + 14 + g, 0.24, 0);
        stage.* = .{
            .attn_hc = try hc(a, tag + 1),
            .ffn_hc = try hc(a, tag + 3),
            .attn_norm = try norm(a, hidden, tag + 5),
            .ffn_norm = try norm(a, hidden, tag + 6),
            .attention = .{
                .q_a = try lin(a, q_rank, hidden, tag + 10, 0.63),
                .q_b = try lin(a, heads * dim, q_rank, tag + 11, 0.7),
                .kv = try lin(a, dim, hidden, tag + 12, 0.6),
                .o_b = try lin(a, hidden, groups * o_rank, tag + 13, 0.6),
                .o_a = .dense(groups * o_rank, group_width, o_a),
                .q_norm = try norm(a, q_rank, tag + 16),
                .kv_norm = try norm(a, dim, tag + 17),
                .sink = try vec(a, heads, tag + 18, 0.65, 0.25),
            },
            .moe = .{
                .router = try lin(a, experts, hidden, tag + 30, 0.92),
                .selection_bias = try vec(a, experts, tag + 31, 0.28, 0),
                .experts = routed,
                .shared = try expert(a, tag + 48),
            },
        };
    }
    return stages;
}

const head_file = "mtp-native.safetensors";
fn makeHeads(dir: std.Io.Dir, io: std.Io) !void {
    const header =
        \\{"mtp.0.main_proj.weight":{"dtype":"F32","shape":[5,15],"data_offsets":[0,300]},
        \\ "mtp.0.main_norm.weight":{"dtype":"F32","shape":[5],"data_offsets":[300,320]},
        \\ "mtp.2.norm.weight":{"dtype":"F32","shape":[5],"data_offsets":[320,340]},
        \\ "mtp.2.markov_head.embed.weight":{"dtype":"F32","shape":[9,3],"data_offsets":[340,448]},
        \\ "mtp.2.markov_head.head.weight":{"dtype":"F32","shape":[9,3],"data_offsets":[448,556]},
        \\ "mtp.2.confidence_head.proj.weight":{"dtype":"F32","shape":[1,8],"data_offsets":[556,588]},
        \\ "embed.weight":{"dtype":"F32","shape":[9,5],"data_offsets":[588,768]},
        \\ "head.weight":{"dtype":"F32","shape":[9,5],"data_offsets":[768,948]}}
    ;
    var values: [237]f32 = undefined;
    generate(values[0..75], 501, 0.62, 0);
    generate(values[75..80], 502, 0.27, 1);
    generate(values[80..85], 503, 0.27, 1);
    generate(values[85..112], 504, 0.71, 0);
    generate(values[112..139], 505, 1.15, 0);
    generate(values[139..147], 506, 0.72, 0);
    generate(values[147..192], 507, 0.9, 0);
    generate(values[192..237], 508, 0.68, 0);
    var bytes: [8 + header.len + 4 * values.len]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    const data = bytes[8 + header.len ..];
    for (values, 0..) |value, i| std.mem.writeInt(u32, data[4 * i ..][0..4], @bitCast(value), .little);
    try dir.writeFile(io, .{ .sub_path = head_file, .data = &bytes });
}

fn initWindow(w: *dspark.Window, taps: dspark.Taps, n: usize) !void {
    var source: [prior * width]f32 = undefined;
    generate(&source, 509, 0.93, 0);
    var staged = try dspark.FeatureBlock.init(t.allocator, taps, 0, n);
    defer staged.deinit();
    // Capture slots in reverse; projection order is from the checkpoint.
    var tapped: [prior * hidden]f32 = undefined;
    var at = taps.layer_ids.len;
    while (at > 0) {
        at -= 1;
        for (0..n) |r| @memcpy(tapped[r * hidden ..][0..hidden], source[r * width + at * hidden ..][0..hidden]);
        try t.expect(try staged.captureMean(taps.layer_ids[at], tapped[0 .. n * hidden]));
    }
    try w.appendAccepted(&staged, n);
}

fn stageInput(head: dspark.HeadWeights, context: dspark.Context, embed: checkpoint.FloatView, tokens: *[block]u32, residual: *[block * 4 * hidden]f32, main: []f32) !draft.StageInput {
    try head.cfg.blockTokens(0, tokens);
    for (tokens, 0..) |id, r| for (0..4) |s| {
        for (residual[(r * 4 + s) * hidden ..][0..hidden], 0..) |*x, j| x.* = embed.at(id * hidden + j);
    };
    try head.projectMain(context, null, main);
    return .{
        .tokens = tokens,
        .initial_residual = residual,
        .main = main,
        .main_start = context.feature_start_position,
        .anchor_position = context.anchor_position,
    };
}

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    cp: checkpoint.Checkpoint,
    stages: []draft.StageWeights,
    options: draft.HeadOptions,

    fn init(tmp: t.TmpDir) !Fixture {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        try makeHeads(tmp.dir, t.io);
        const root = try std.Io.Dir.path.join(a, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
        var cp = try checkpoint.Checkpoint.openFiles(t.allocator, root, &.{head_file});
        errdefer cp.deinit();
        const stages = try makeStages(a);
        return .{
            .arena = arena,
            .cp = cp,
            .stages = stages,
            .options = .{
                .allocator = t.allocator,
                .head = try dspark.HeadWeights.fromCheckpoint(&cp, cfg),
                .shared_embedding = try (try cp.get("embed.weight")).floats(&.{ vocab, hidden }),
                .shared_head = .{ .native = try (try cp.get("head.weight")).floats(&.{ vocab, hidden }) },
            },
        };
    }

    fn deinit(self: *Fixture) void {
        self.cp.deinit();
        self.arena.deinit();
    }
};

// Captured from the publisher's Flash-1214 inference/model.py at HF
// 1589ebaad349c28fa53ee02584ff0b48c1728522 (PyTorch 2.9.1, CPU). Use its
// DSparkBlock.forward_embed/forward/forward_head with the logical weights
// above and its rolling window: seed prefill with prior-1 rows, then pass the
// last *pre-anchor* row plus anchor ID to the decode step. Only the TileLang
// kernels were replaced: dense sink-softmax, the published Sinkhorn formula,
// and either identity or CPU E4M3FN/UE8M0 round-trip at act_quant sites. Dense
// synthetic weights bypass the published FP8/FP4 GEMMs. This is not a GPU or
// complete checkpoint oracle. The wrapped-ring and short-window cases test
// the equivalence of chronological rebuild to the reference's cached path.
const oracle_main = [window][hidden]f32{
    .{ -0.53050983, -1.74292505, -0.546447933, 1.07869661, -0.0369881988 },
    .{ 0.250760853, -1.17392755, -1.42484117, 0.900275946, -0.773807764 },
    .{ -1.1871227, -0.0331491865, 0.172368228, 1.97046578, 0.634892642 },
};
const oracle_hidden = [block][hidden]f32{
    .{ -0.520984054, -4.73465443, 4.0557518, 0.114115849, -0.928685904 },
    .{ -0.599546313, -2.26501942, 4.21173286, -2.3242507, -0.799513698 },
    .{ -0.420188308, -2.53295875, 4.40330791, -2.29280376, -0.72655952 },
    .{ -0.325152457, -2.79347134, 4.28821325, -2.08106232, -0.897805214 },
    .{ -0.172923341, -2.95076227, 4.19321442, -1.82920623, -1.28578031 },
};
const oracle_fp8 = [block][hidden]f32{
    .{ -0.466020167, -4.72245741, 4.04980564, 0.125885457, -0.983804941 },
    .{ -0.629372239, -2.22807765, 4.18462324, -2.28986144, -0.787936091 },
    .{ -0.536936224, -2.59709573, 4.42134333, -2.3305831, -0.623794496 },
    .{ -0.255933434, -2.8066926, 4.30656242, -2.00456572, -0.951577544 },
    .{ -0.140500396, -2.9416151, 4.27950954, -1.77952528, -1.28709066 },
};
const oracle_short = [block][hidden]f32{
    .{ -0.986886978, -3.90189123, 2.63558292, 1.06057787, -1.2883985 },
    .{ -1.09372771, -2.76062322, 2.23196721, 0.0809169188, -1.66231036 },
    .{ -1.09226799, -2.94831562, 2.71558022, -0.0725523308, -1.71493268 },
    .{ -0.924907506, -2.94410229, 3.21039295, -0.266245633, -1.80363631 },
    .{ -0.695020199, -2.63398266, 3.36610341, -0.282220423, -1.80465436 },
};
const oracle_ids = [block]u32{ 3, 8, 3, 8, 3 };
const oracle_confidence = [block]f32{ -0.023047924, -0.170720577, -0.60802722, -0.108950853, -0.513891697 };

fn expectRows(expected: []const [hidden]f32, actual: []const f32) !void {
    try t.expectEqual(expected.len * hidden, actual.len);
    for (expected, 0..) |r, i| {
        for (r, actual[i * hidden ..][0..hidden]) |x, y| try t.expectApproxEqAbs(x, y, 2e-5);
    }
}

test "three DSpark stages match publisher Python with wrapped and short pre-anchor windows" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(tmp);
    defer f.deinit();
    var runner = try draft.StageRunner.init(t.allocator, target, cfg, f.stages, .f32);
    defer runner.deinit();
    var fp8 = try draft.StageRunner.init(t.allocator, target, cfg, f.stages, .f32_attention_quantized);
    defer fp8.deinit();
    var w = try dspark.Window.init(t.allocator, cfg.taps);
    defer w.deinit();
    try initWindow(&w, cfg.taps, prior);
    const context = try w.preAnchor(prior);
    try t.expectEqual(prior - window, context.feature_start_position);
    var tokens: [block]u32 = undefined;
    var residual: [block * 4 * hidden]f32 = undefined;
    var main: [window * hidden]f32 = undefined;
    const input = try stageInput(f.options.head, context, f.options.shared_embedding, &tokens, &residual, &main);
    try expectRows(&oracle_main, &main);
    var out: [block * hidden]f32 = undefined;
    try runner.run(input, &out);
    try expectRows(&oracle_hidden, &out);
    var previous: u32 = tokens[0];
    for (oracle_ids, oracle_confidence, 0..) |expected, confidence, i| {
        const row = out[i * hidden ..][0..hidden];
        var normalized: [hidden]f32 = undefined;
        try f.options.head.normalizeOutput(row, &normalized);
        var logits: [vocab]f32 = undefined;
        const w_head = f.options.shared_head.native;
        for (&logits, 0..) |*x, id| {
            var sum: f32 = 0;
            for (normalized, 0..) |v, j| sum += v * w_head.at(id * hidden + j);
            x.* = sum;
        }
        const score = try f.options.head.score(previous, row, &logits);
        try t.expectEqual(expected, score.token);
        try t.expectApproxEqAbs(confidence, score.confidence_logit, 2e-5);
        previous = score.token;
    }
    try fp8.run(input, &out);
    try expectRows(&oracle_fp8, &out);

    // A changed final noise embedding affects the *first* query, proving
    // there is no causal truncation or position-by-position attention.
    var altered = residual;
    altered[(block * 4 - 4) * hidden ..].* = @splat(1.75);
    var change = input;
    change.initial_residual = &altered;
    try runner.run(change, &out);
    try t.expect(@abs(out[0] - oracle_hidden[0][0]) > 0.01);

    w.reset();
    try initWindow(&w, cfg.taps, 2);
    const short = try stageInput(f.options.head, try w.preAnchor(2), f.options.shared_embedding, &tokens, &residual, main[0 .. 2 * hidden]);
    try runner.run(short, &out);
    try expectRows(&oracle_short, &out);
    w.reset();
    try initWindow(&w, cfg.taps, prior);
    const again = try stageInput(f.options.head, try w.preAnchor(prior), f.options.shared_embedding, &tokens, &residual, &main);
    try runner.run(again, &out);
    try expectRows(&oracle_hidden, &out);
}

test "bound head proposes a full-block prefix; only the target authorizes commits" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(tmp);
    defer f.deinit();
    var runner = try draft.StageRunner.init(t.allocator, target, cfg, f.stages, .f32);
    defer runner.deinit();
    var p = try runner.bind(f.options);
    var w = try dspark.Window.init(t.allocator, cfg.taps);
    defer w.deinit();
    try initWindow(&w, cfg.taps, prior);
    var snapshot: [window * width]f32 = undefined;
    @memcpy(&snapshot, (try w.preAnchor(prior)).features);
    const candidates = try verify.Plan.fromWindow(&w, prior, 0, p.proposer(), vocab, cfg.eos, block + 1);
    try t.expectEqualSlices(u32, &([_]u32{0} ++ oracle_ids), candidates.tokens());
    try t.expectEqual(prior, w.total);
    try t.expectEqualSlices(f32, &snapshot, (try w.preAnchor(prior)).features);
    const limited = try verify.Plan.fromWindow(&w, prior, 0, p.proposer(), vocab, cfg.eos, 2);
    try t.expectEqualSlices(u32, &.{ 0, 3 }, limited.tokens());
    p.threshold = 0.4;
    const gated = try verify.Plan.fromWindow(&w, prior, 0, p.proposer(), vocab, cfg.eos, block + 1);
    try t.expectEqualSlices(u32, &.{ 0, 3, 8 }, gated.tokens());
    p.threshold = 0.5;
    const anchor_only = try verify.Plan.fromWindow(&w, prior, 0, p.proposer(), vocab, cfg.eos, block + 1);
    try t.expectEqualSlices(u32, &.{0}, anchor_only.tokens());
    try t.expectEqual(verify.Selection{ .retained = 1, .pending = 6 }, try anchor_only.select(&.{6}));

    var staged = try dspark.FeatureBlock.init(t.allocator, cfg.taps, prior, block + 1);
    defer staged.deinit();
    for (cfg.taps.layer_ids, 0..) |id, slot| {
        var means: [(block + 1) * hidden]f32 = @splat(999); // rejected suffix
        @memset(means[0..hidden], @floatFromInt(31 + slot));
        @memset(means[hidden .. 2 * hidden], @floatFromInt(41 + slot));
        try t.expect(try staged.captureMean(id, &means));
    }
    try t.expectError(error.PredictionCountMismatch, candidates.acceptFeatures(&w, &staged, &.{3}));
    try t.expectEqual(prior, w.total);
    // Neural proposes 3 then 8. The verifier authorizes only 3; its own 6
    // is the new pending anchor, and has not run or entered the feature tail.
    const selection = try candidates.acceptFeatures(&w, &staged, &.{ 3, 6, 3, 8, 3, 7 });
    try t.expectEqual(verify.Selection{ .retained = 2, .pending = 6 }, selection);
    try t.expectError(error.DSparkPositionMismatch, w.preAnchor(prior));
    const next = try w.preAnchor(prior + 2);
    try t.expectEqual(prior - 1, next.feature_start_position);
    try t.expectEqualSlices(f32, snapshot[(window - 1) * width ..], next.features[0..width]);
    for (0..cfg.taps.layer_ids.len) |slot| {
        const offset = slot * hidden;
        try t.expectEqualSlices(f32, &(@as([hidden]f32, @splat(@floatFromInt(31 + slot)))), next.features[width + offset ..][0..hidden]);
        try t.expectEqualSlices(f32, &(@as([hidden]f32, @splat(@floatFromInt(41 + slot)))), next.features[2 * width + offset ..][0..hidden]);
    }
}

test "draft runner rejects mismatched geometry, malformed block and non-pre-anchor input" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Fixture.init(tmp);
    defer f.deinit();
    var wrong = cfg;
    wrong.taps.full_pre_anchor_window = false;
    try t.expectError(error.IncompatibleDSparkConfig, draft.StageRunner.init(t.allocator, target, wrong, f.stages, .f32));
    try t.expectError(error.IncompatibleDSparkConfig, draft.StageRunner.init(t.allocator, target, cfg, f.stages[0..2], .f32));
    var wrong_target = target;
    wrong_target.head_dim = 30;
    try t.expectError(error.InvalidAttentionQuantizationShape, draft.StageRunner.init(t.allocator, wrong_target, cfg, f.stages, .f32_attention_quantized));
    const rank = f.stages[0].attention.o_a.rows;
    f.stages[0].attention.o_a.rows = 0;
    try t.expectError(error.InvalidShape, draft.StageRunner.init(t.allocator, target, cfg, f.stages, .f32));
    f.stages[0].attention.o_a.rows = rank;
    var runner = try draft.StageRunner.init(t.allocator, target, cfg, f.stages, .f32);
    defer runner.deinit();
    var opts = f.options;
    opts.head.cfg.noise_token -= 1;
    try t.expectError(error.IncompatibleDSparkConfig, runner.bind(opts));
    var w = try dspark.Window.init(t.allocator, cfg.taps);
    defer w.deinit();
    var tokens: [block]u32 = undefined;
    var residual: [block * 4 * hidden]f32 = undefined;
    const input = try stageInput(f.options.head, try w.preAnchor(0), f.options.shared_embedding, &tokens, &residual, &.{});
    var out: [block * hidden]f32 = @splat(999);
    try t.expectError(error.InvalidShape, runner.run(input, out[1..]));
    var bad = input;
    bad.tokens = tokens[0..1];
    try t.expectError(error.InvalidDSparkBlockSize, runner.run(bad, &out));
    tokens[0] = vocab;
    try t.expectError(error.TokenOutOfRange, runner.run(input, &out));
    tokens[0] = 0;
    tokens[1] = 0;
    try t.expectError(error.InvalidDSparkNoiseBlock, runner.run(input, &out));
    tokens[1] = cfg.noise_token;
    bad = input;
    bad.main_start = 1;
    try t.expectError(error.DSparkPositionMismatch, runner.run(bad, &out));
    bad = input;
    const main: [window * hidden]f32 = @splat(0.5);
    bad.anchor_position = target.max_position_embeddings - block + 1;
    bad.main_start = bad.anchor_position - window;
    bad.main = &main;
    try t.expect(!runner.supportsAnchor(bad.anchor_position));
    try t.expect(runner.supportsAnchor(bad.anchor_position - 1));
    try t.expectError(error.DSparkPositionLimit, runner.run(bad, &out));
    residual[0] = std.math.nan(f32);
    try t.expectError(error.InvalidDSparkActivation, runner.run(input, &out));
    try t.expectEqualSlices(f32, &(@as([block * hidden]f32, @splat(999))), &out);
    residual[0] = f.options.shared_embedding.at(0);
    // Empty history is the stateless extension of the block graph; unlike
    // the publisher's stateful start_pos==0 warmup, this needs no KV seeding.
    try runner.run(input, &out);
    var repeat: [block * hidden]f32 = undefined;
    try runner.run(input, &repeat);
    try t.expectEqualSlices(f32, &out, &repeat);
}
