//! Deterministic Flash-1214 fixture shared by the host oracle tests and CLI.
const std = @import("std");
const f = @import("deepseek_forward.zig");
const dspark = @import("deepseek_dspark.zig");
const draft = @import("deepseek_draft.zig");
const checkpoints = @import("deepseek_checkpoint.zig");
const Allocator = std.mem.Allocator;
pub const hidden = 5;
pub const vocab = 8;
pub const head_dim = 6;
const heads = 4;
const q_rank = 4;
const o_groups = 2;
const o_rank = 3;
const i_heads = 2;
const i_dim = 4;
const mid = 4;
const n_layers = 8;
pub const tokens = [_]u32{ 0, 5, 1, 6, 2, 7, 3, 4, 0 };
const token_map = [_]u32{ 0, 2, 1, 4, 0, 3, 2, 1 };
const multipliers = [2][4]i64{
    .{ 1518725532282926647, 95918600367724651, 712663169893792747, 1466310648685405061 },
    .{ 721422525186162097, 613397314567540173, 403632953648299873, 1306161928032807427 },
};
pub const cfg: f.Config = .{
    .hidden_size = hidden,
    .vocab_size = vocab,
    .num_hidden_layers = n_layers,
    .num_nextn_predict_layers = 3,
    .max_position_embeddings = 128,
    .rms_norm_eps = 1e-20,
    .num_attention_heads = heads,
    .head_dim = head_dim,
    .qk_rope_head_dim = 4,
    .q_lora_rank = q_rank,
    .o_lora_rank = o_rank,
    .o_groups = o_groups,
    .sliding_window = 3,
    .rope_theta = 10000,
    .compress_rope_theta = 160,
    .rope_scaling = .{ .factor = 3, .beta_fast = 4, .beta_slow = 1, .original_max_position_embeddings = 32 },
    .compress_ratios = &.{ 0, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0 },
    .kv_source_layer_ids = &.{ 1, 3 },
    .index_source_layer_ids = &.{ 1, 3, 5 },
    .index_n_heads = i_heads,
    .index_head_dim = i_dim,
    .index_topk = 2,
    .candidate_source_layer_id = 3,
    .candidate_topk_blocks = 1,
    .candidate_block_size = 2,
    .hc_sinkhorn_iters = 20,
    .hc_eps = 1e-6,
    .moe_intermediate_size = mid,
    .n_routed_experts = 3,
    .num_experts_per_tok = 2,
    .norm_topk_prob = true,
    .routed_scaling_factor = 1.5,
    .swiglu_limit = 0.35,
    .engram = .{
        .layer_ids = &.{ 1, 5 },
        .num_embeddings = &.{ 72, 204 },
        .max_ngram_size = 4,
        .vocab_size = 5,
        .n_heads = 2,
        .head_dim = 2,
        .pad_token_id = 2,
        .compressed_vocab_size = 5,
    },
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

fn lin(a: Allocator, rows: usize, cols: usize, tag: usize, scale: f32) !f.Linear {
    return f.Linear.dense(rows, cols, try vec(a, rows * cols, tag, scale, 0));
}

fn norm(a: Allocator, n: usize, tag: usize) ![]const f32 {
    return vec(a, n, tag, 0.27, 1);
}

fn hc(a: Allocator, tag: usize) !f.HyperConnection {
    var base: [24]f32 = undefined;
    generate(&base, tag + 1, 0.34, 0);
    return .{ .function = try lin(a, 24, 4 * hidden, tag, 0.38), .scale = .{ 0.9, 1.3, 1.1 }, .base = base };
}

fn expert(a: Allocator, tag: usize) !f.Expert {
    return .{
        .gate = try lin(a, mid, hidden, tag, 0.85),
        .down = try lin(a, hidden, mid, tag + 1, 0.8),
        .up = try lin(a, mid, hidden, tag + 2, 0.74),
    };
}

pub fn fixture(a: Allocator, c: f.Config) !f.WeightsView {
    const dh = c.head_dim;
    const di = c.index_head_dim;
    const layers = try a.alloc(f.LayerWeights, n_layers);
    for (layers, 0..) |*layer, i| {
        const tag = i * 100;
        const l = c.layerLayout(i);
        const experts = try a.alloc(f.Expert, c.n_routed_experts);
        for (experts, 0..) |*e, j| e.* = try expert(a, tag + 33 + j * 3);
        // Both grouped output matrices have adjacent rows in the checkpoint.
        const gwidth = heads * dh / o_groups;
        const o_a_data = try a.alloc(f32, o_groups * o_rank * gwidth);
        for (0..o_groups) |group| generate(o_a_data[group * o_rank * gwidth ..][0 .. o_rank * gwidth], tag + 14 + group, 0.72, 0);
        layer.* = .{
            .attn_hc = try hc(a, tag + 1),
            .ffn_hc = try hc(a, tag + 3),
            .attn_norm = try norm(a, hidden, tag + 5),
            .ffn_norm = try norm(a, hidden, tag + 6),
            .attention = .{
                .q_a = try lin(a, q_rank, hidden, tag + 10, 0.63),
                .q_norm = try norm(a, q_rank, tag + 16),
                .q_b = try lin(a, heads * dh, q_rank, tag + 11, 0.7),
                .kv = try lin(a, dh, hidden, tag + 12, 0.6),
                .kv_norm = try norm(a, dh, tag + 17),
                .sink = try vec(a, heads, tag + 18, 0.4, 0.25),
                .o_a = f.Linear.dense(o_groups * o_rank, gwidth, o_a_data),
                .o_b = try lin(a, hidden, o_groups * o_rank, tag + 13, 0.6),
                .compressor = if (l.kv_source == i) .{
                    .kv = try lin(a, dh, hidden, tag + 21, 0.66),
                    .gate = if (l.ratio == 2) try lin(a, dh, hidden, tag + 22, 0.9) else null,
                    .norm = try norm(a, dh, tag + 23),
                    .index_key = try lin(a, di, dh, tag + 26, 0.75),
                    .index_norm = try norm(a, di, tag + 27),
                } else null,
                .indexer = if (l.index_source == i) .{
                    .q_b = try lin(a, i_heads * di, q_rank, tag + 24, 0.77),
                    .weight = try lin(a, i_heads, hidden, tag + 25, 0.83),
                } else null,
            },
            .moe = .{
                .router = try lin(a, c.n_routed_experts, hidden, tag + 30, 0.92),
                .selection_bias = try vec(a, c.n_routed_experts, tag + 31, 0.28, 0),
                .experts = experts,
                .shared = try expert(a, tag + 42),
            },
        };
        if (l.engram_index) |e| {
            const nr = c.engram.?.num_embeddings[e];
            layer.engram = .{
                .multipliers = &multipliers[e],
                .table = f.Rows.dense(nr, 2, try vec(a, nr * 2, tag + 62, 0.62, 0)),
                .wkv = try lin(a, 5 * hidden, 12, tag + 63, 0.51),
                .q_weight = try vec(a, 4 * hidden, tag + 64, 0.52, 1),
                .k_weight = try vec(a, 4 * hidden, tag + 65, 0.52, 1),
            };
        }
    }
    const vocab_map = try a.alloc(u32, c.vocab_size);
    for (vocab_map, 0..) |*id, i| id.* = token_map[i % token_map.len];
    return .{
        .embed = f.Rows.dense(c.vocab_size, hidden, try vec(a, c.vocab_size * hidden, 801, 0.9, 0)),
        .layers = layers,
        .norm = try norm(a, hidden, 802),
        .head = try lin(a, c.vocab_size, hidden, 803, 0.89),
        .engram_token_map = vocab_map,
    };
}

/// The HTTP/CLI fixture uses the same eight-layer topology as the oracle
/// with byte input and the real 384-expert, top-six routing dimensions.
pub fn syntheticGraph(a: Allocator, capacity: usize) !f.Graph {
    var c = cfg;
    c.max_position_embeddings = capacity;
    c.vocab_size = 256;
    c.n_routed_experts = 384;
    c.num_experts_per_tok = 6;
    return f.Graph.init(c, try fixture(a, c));
}

/// DSpark's operations and dimensions are real, but these deterministic
/// tiny weights are deliberately not trained or promoted as an oracle.
/// Publisher parity is pinned separately in deepseek_draft_test.zig.
pub fn syntheticDraft(a: Allocator, graph: f.Graph) !draft.Weights {
    const c = graph.config;
    const specs: dspark.HeadConfig = .{
        .taps = .{ .layer_ids = &.{ 5, 6, 7 }, .layers = c.num_hidden_layers, .hidden = hidden, .window_size = c.sliding_window, .full_pre_anchor_window = true },
        .stages = c.num_nextn_predict_layers,
        .block_size = 5,
        .noise_token = 255,
        .eos = 1,
        .vocab = c.vocab_size,
        .markov_rank = 3,
        .routed_experts = 128,
        .expert_top_k = 3,
        .rms_eps = c.rms_norm_eps,
    };
    const stages = try a.alloc(draft.StageWeights, specs.stages);
    for (stages, 0..) |*stage, i| {
        const l = graph.weights.layers[i];
        var w = l.attention;
        w.compressor = null;
        w.indexer = null;
        stage.* = .{
            .attention = w,
            .attn_hc = l.attn_hc,
            .ffn_hc = l.ffn_hc,
            .attn_norm = l.attn_norm,
            .ffn_norm = l.ffn_norm,
            .moe = .{
                .router = try lin(a, specs.routed_experts, hidden, 862 + i, 0.62),
                .experts = l.moe.experts[0..specs.routed_experts],
                .selection_bias = try vec(a, specs.routed_experts, 866 + i, 0.28, 0),
                .shared = l.moe.shared,
            },
        };
    }
    const wv = c.vocab_size;
    const rr = specs.markov_rank;
    return .{
        .stages = stages,
        .head = .{
            .cfg = specs,
            .main = .{ .native = try fixtureFloats(a, &.{ hidden, hidden * specs.taps.layer_ids.len }, try vec(a, hidden * hidden * specs.taps.layer_ids.len, 841, 0.51, 0)) },
            .main_norm = try fixtureFloats(a, &.{hidden}, try norm(a, hidden, 842)),
            .output_norm = try fixtureFloats(a, &.{hidden}, try norm(a, hidden, 843)),
            .markov_embed = try fixtureFloats(a, &.{ wv, rr }, try vec(a, wv * rr, 844, 0.5, 0)),
            .markov_head = try fixtureFloats(a, &.{ wv, rr }, try vec(a, wv * rr, 845, 0.7, 0)),
            .confidence_proj = try fixtureFloats(a, &.{ 1, hidden + rr }, try vec(a, hidden + rr, 846, 0.6, 0)),
        },
        .shared_embedding = try fixtureFloats(a, &.{ wv, hidden }, graph.weights.embed.storage.f32),
        .shared_head = .{ .native = try fixtureFloats(a, &.{ wv, hidden }, graph.weights.head.storage.f32) },
    };
}

fn fixtureFloats(a: Allocator, dims: []const usize, values: []const f32) !checkpoints.FloatView {
    // FloatView uses only the tensor bytes for this memory-backed fixture.
    const marker: *const checkpoints.Shard = &struct {
        const shard: checkpoints.Shard = .{ .name = "generated fixture", .kind = .draft, .file = undefined };
    }.shard;
    return .{ .view = .{ .shard = marker, .tensor = .{
        .shape = try a.dupe(usize, dims),
        .dtype = .f32,
        .bytes = std.mem.sliceAsBytes(values),
        .offset = 0,
    } } };
}
