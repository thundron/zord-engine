//! File-independent scalar host graph for DeepSeek-V4.1-Flash text
//! inference. Threads four-stream mHC pre-mixes, shares compressed K/V
//! across layers, and omits a separate HC head. Optional device executors
//! preserve these activation boundaries; this graph selects no backend.
//!
//! Contract v1: Graph borrows checked logical weights (row-major [out,in]);
//! State owns single-sequence buffers and can be reset/reused independently.
//! The caller retains immutable descriptors and storage for the lifetime of
//! all states. The buffers provided to a call must not overlap. The default
//! numerical mode is a dequantized float32 reference. Optional attention
//! round-trips do not choose a checkpoint weight or linear input codec.
const std = @import("std");
const config = @import("deepseek_config.zig");
const math = @import("deepseek_math.zig");
const hc = @import("deepseek_hc.zig");
const mla = @import("deepseek_mla.zig");
const moe = @import("deepseek_moe.zig");
const engram = @import("deepseek_engram.zig");
const Allocator = std.mem.Allocator;
const streams = config.streams;

pub const Config = config.V41Config;
pub const Linear = math.Linear;
pub const Rows = math.Rows;
pub const Precision = math.Precision;
pub const Attention = mla.V41Weights;
pub const HyperConnection = hc.V41Weights;
pub const Moe = moe.V41Weights;
pub const Expert = moe.V41Expert;
pub const Engram = engram.V41Weights;

pub const Ffn = struct { hc: HyperConnection, norm: []const f32, moe: Moe };

pub const LayerWeights = struct {
    attn_hc: HyperConnection,
    ffn_hc: HyperConnection,
    attn_norm: []const f32,
    ffn_norm: []const f32,
    attention: Attention,
    moe: Moe,
    engram: ?Engram = null,
};

pub const WeightsView = struct {
    embed: Rows, // embed.weight [vocab, hidden]
    layers: []const LayerWeights,
    norm: []const f32, // norm.weight [hidden]
    head: Linear, // head.weight [vocab, hidden]
    engram_token_map: []const u32 = &.{}, // logical u32 remap by original token ID
};

pub const Graph = struct {
    config: Config,
    weights: WeightsView,

    pub fn init(c: Config, w: WeightsView) !Graph {
        try c.validate();
        if (w.layers.len != c.num_hidden_layers or w.norm.len != c.hidden_size) return error.InvalidShape;
        try w.embed.check(c.vocab_size, c.hidden_size);
        try w.head.check(c.vocab_size, c.hidden_size);
        if (c.engram) |e| {
            if (w.engram_token_map.len != c.vocab_size) return error.InvalidEngramHash;
            for (w.engram_token_map) |token| if (token >= e.compressed_vocab_size) return error.InvalidEngramHash;
        } else if (w.engram_token_map.len != 0) return error.InvalidEngramHash;
        for (w.layers, 0..) |layer, id| {
            if (layer.attn_norm.len != c.hidden_size or layer.ffn_norm.len != c.hidden_size) return error.InvalidShape;
            try layer.attn_hc.check(c.hidden_size);
            try layer.ffn_hc.check(c.hidden_size);
            try layer.attention.check(c, id);
            try layer.moe.check(c);
            const index = c.layerLayout(id).engram_index;
            if ((index != null) != (layer.engram != null)) return error.InvalidShape;
            if (layer.engram) |eg| {
                try eg.check(c.hidden_size, c.engram.?, index.?);
                _ = try engram.V41Hash.init(c.engram.?, index.?, w.engram_token_map, eg.multipliers);
            }
        }
        return .{ .config = c, .weights = w };
    }

    pub fn newState(self: Graph, allocator: Allocator, capacity: usize, precision: Precision) !State {
        if (capacity == 0 or capacity > self.config.max_position_embeddings) return error.InvalidCacheLength;
        const c = self.config;
        if (precision.quantizesAttention() and (c.head_dim % math.ActivationFormat.fp8.blockSize() != 0 or
            (c.index_source_layer_ids.len != 0 and c.index_head_dim % math.ActivationFormat.fp4_e8m0.blockSize() != 0)))
            return error.InvalidAttentionQuantizationShape;
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const layers = try a.alloc(LayerRuntime, c.num_hidden_layers);
        const cache = try a.alloc(mla.V41Cache, c.num_hidden_layers);
        for (layers, cache, self.weights.layers, 0..) |*l, *ca, w, id| {
            l.layout = c.layerLayout(id);
            ca.* = try mla.V41Cache.init(a, c, id, capacity);
            l.hash = if (w.engram) |eg| try engram.V41Hash.init(c.engram.?, l.layout.engram_index.?, self.weights.engram_token_map, eg.multipliers) else null;
        }
        const h = c.hidden_size;
        const eg_rows = if (c.engram) |e| try math.count(e.layer_ids.len, e.width()) else 0;
        const scratch: Scratch = .{
            .streams = try a.alloc(f32, streams * h),
            .input = try a.alloc(f32, h),
            .output = try a.alloc(f32, h),
            .head_logits = try a.alloc(f32, c.vocab_size),
            .engram_rows = try a.alloc(f32, eg_rows),
            .engram_kv = try a.alloc(f32, if (c.engram != null) (streams + 1) * h else 0),
            .moe = try moe.V41Weights.Scratch.init(a, c),
            .attention = try mla.V41Scratch.init(a, c, capacity),
        };
        const raw_rope = try mla.V41Rope.init(a, c, false);
        const comp_rope = try mla.V41Rope.init(a, c, true);
        return .{
            .arena = arena,
            .graph = self,
            .capacity = capacity,
            .precision = precision,
            .layers = layers,
            .cache = cache,
            .raw_rope = raw_rope,
            .comp_rope = comp_rope,
            .scratch = scratch,
        };
    }
};

const LayerRuntime = struct {
    layout: config.LayerLayout,
    hash: ?engram.V41Hash,
};

const Scratch = struct {
    streams: []f32,
    input: []f32,
    output: []f32,
    head_logits: []f32,
    engram_rows: []f32,
    engram_kv: []f32,
    moe: moe.V41Weights.Scratch,
    attention: mla.V41Scratch,
};

pub const Tap = struct {
    layer: usize,
    /// Mean of the incoming four residual streams after that layer's Engram
    /// (if present), before attention, [tokens, hidden]. Ordering is caller's.
    output: []f32,
};

pub const Greedy = struct {
    ids: []u32,
    first: u32 = 0,
    end: u32 = std.math.maxInt(u32),
    exclude: ?u32 = null,
};

pub const Output = struct {
    /// Final threaded collapse then norm, [tokens, hidden].
    hidden: ?[]f32 = null,
    /// Head projection, [tokens, vocab]. Skipped if null.
    logits: ?[]f32 = null,
    greedy: ?Greedy = null,
    taps: []const Tap = &.{},
};

pub const Executor = struct {
    projector: math.Projector,
    prepare_sublayer: *const fn (*anyopaque, HyperConnection, []const f32, hc.PreMix, []const f32, Config, Precision, []f32) anyerror!hc.Mixes,
    attention_projections: mla.V41ProjectionExecutor,
    collapse_streams: *const fn (*anyopaque, []const f32, hc.PreMix, Precision, []f32, ?[]const f32, f32) anyerror!void,
    inject_engram: *const fn (*anyopaque, Engram, []const f32, []f32, f32, Precision) anyerror!void,
    finish_layer: *const fn (*anyopaque, Ffn, Config, Precision, []f32, hc.Mixes, []const f32) anyerror!hc.PreMix,
    read_head: *const fn (*anyopaque, Linear, Precision, []const f32, u32, u32, ?u32, ?[]f32) anyerror!u32,

    pub fn projection(exec: ?Executor) ?math.Projector {
        return if (exec) |dev| dev.projector else null;
    }

    pub fn prepare(exec: ?Executor, w: HyperConnection, residual: []const f32, pre: hc.PreMix, norm: []const f32, c: Config, p: Precision, out: []f32) !hc.Mixes {
        if (exec) |dev| return dev.prepare_sublayer(dev.projector.context, w, residual, pre, norm, c, p, out);
        const mix = w.mixes(residual, c.rms_norm_eps, c.hc_eps, c.hc_sinkhorn_iters);
        hc.collapse(residual, pre, out, p);
        p.norm(out, norm, out, c.rms_norm_eps);
        return mix;
    }

    pub fn collapse(exec: ?Executor, residual: []const f32, pre: hc.PreMix, p: Precision, out: []f32) !void {
        try collapseNorm(exec, residual, pre, p, out, null, 0);
    }

    fn collapseNorm(exec: ?Executor, residual: []const f32, pre: hc.PreMix, p: Precision, out: []f32, norm: ?[]const f32, eps: f32) !void {
        if (exec) |dev| return dev.collapse_streams(dev.projector.context, residual, pre, p, out, norm, eps);
        hc.collapse(residual, pre, out, p);
        if (norm) |w| p.norm(out, w, out, eps);
    }

    pub fn finish(exec: ?Executor, ffn: Ffn, c: Config, p: Precision, residual: []f32, attn_mix: hc.Mixes, input: []f32, value: []f32, scratch: Moe.Scratch) !hc.PreMix {
        if (exec) |dev| return dev.finish_layer(dev.projector.context, ffn, c, p, residual, attn_mix, value);
        hc.combine(residual, attn_mix, value, p);
        const ffn_mix = try prepare(null, ffn.hc, residual, attn_mix.pre, ffn.norm, c, p, input);
        try ffn.moe.forward(c, p, input, value, scratch);
        hc.combine(residual, ffn_mix, value, p);
        return ffn_mix.pre;
    }
};

/// One sequence, owning scratch plus raw sliding rings, shared compressed
/// caches and the short Engram history. Do not copy/mutate fields after init.
/// Independent states may share a Graph, subject to provider thread safety.
pub const State = struct {
    arena: std.heap.ArenaAllocator,
    graph: Graph,
    capacity: usize,
    precision: Precision,
    layers: []const LayerRuntime,
    cache: []mla.V41Cache,
    raw_rope: mla.V41Rope,
    comp_rope: mla.V41Rope,
    scratch: Scratch,
    position: usize = 0,
    past: [engram.v41_max_order - 1]u32 = undefined, // newest first
    executor: ?Executor = null,

    pub fn deinit(self: *State) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Bind an optional accelerator for the shared-KV attention primitive.
    /// Callers serialize all states sharing one executor and retain its life.
    pub fn setAttentionExecutor(self: *State, executor: ?mla.V41AttentionExecutor) void {
        self.scratch.attention.executor = executor;
    }

    pub fn setExecutor(self: *State, executor: ?Executor) void {
        self.executor = executor;
        self.scratch.attention.projector = Executor.projection(executor);
        self.scratch.attention.projections = if (executor) |dev| dev.attention_projections else null;
    }

    pub fn reset(self: *State) void {
        self.position = 0;
    }

    pub fn step(self: *State, token: u32, output: Output) !void {
        try self.forward(&.{token}, output);
    }

    /// Repeated single-token causal evaluation. Shape, capacity and token-ID
    /// errors are preflighted for the whole call. On another error, position
    /// identifies exactly how many rows committed; any output for this or
    /// subsequent uncommitted tokens (including partial taps) is invalid.
    pub fn forward(self: *State, tokens: []const u32, output: Output) !void {
        const c = self.graph.config;
        try self.checkOutput(tokens.len, output);
        for (tokens) |token| {
            if (token >= c.vocab_size) return error.TokenOutOfRange;
            if (c.image_token_id == token) return error.UnsupportedImageToken;
        }
        for (tokens, 0..) |token, row| try self.stepChecked(token, output, row, null);
    }

    /// Consume an encoded image row at the configured visual placeholder.
    /// Original IDs still feed Engram and positions remain ordinary text RoPE.
    pub fn stepImage(self: *State, token: u32, embedding: []const f32, output: Output) !void {
        const c = self.graph.config;
        if (c.image_token_id != token or embedding.len != c.hidden_size) return error.InvalidVisionPlaceholder;
        for (embedding) |value| if (!std.math.isFinite(value)) return error.InvalidVisionFeature;
        try self.checkOutput(1, output);
        try self.stepChecked(token, output, 0, embedding);
    }

    fn checkOutput(self: *const State, len: usize, output: Output) !void {
        const c = self.graph.config;
        if (len == 0) return error.EmptyInput;
        if (len > self.capacity - self.position) return error.CacheFull;
        const hidden_count = try math.count(len, c.hidden_size);
        if (output.hidden) |buf| if (buf.len != hidden_count) return error.InvalidShape;
        if (output.logits) |buf| if (buf.len != try math.count(len, c.vocab_size)) return error.InvalidShape;
        if (output.greedy) |g| {
            const end = @min(g.end, c.vocab_size);
            if (g.ids.len != len or end <= g.first or (end == g.first + 1 and g.exclude == g.first))
                return error.InvalidGreedyRange;
        }
        for (output.taps, 0..) |t, i| {
            if (t.output.len != hidden_count or t.layer >= c.num_hidden_layers) return error.InvalidShape;
            for (output.taps[0..i]) |earlier| if (earlier.layer == t.layer) return error.DuplicateTap;
        }
    }

    fn stepChecked(self: *State, token: u32, output: Output, row: usize, override: ?[]const f32) !void {
        const c = self.graph.config;
        const p = self.precision;
        const w = self.graph.weights;
        const h = c.hidden_size;
        const pos = self.position;
        const s = &self.scratch;
        if (override) |media| @memcpy(s.input, media) else try w.embed.read(token, s.input);
        p.cast(s.input);
        if (c.engram) |ec| {
            var history: [engram.v41_max_order]u32 = undefined;
            const count = @min(ec.max_ngram_size - 1, pos);
            history[0] = token;
            @memcpy(history[1..][0..count], self.past[0..count]);
            for (w.layers, self.layers) |layer, *l| if (layer.engram) |eg| {
                const width = ec.width();
                const index = l.layout.engram_index.?;
                const dest = s.engram_rows[index * width ..][0..width];
                try eg.gather(&l.hash.?, history[0 .. count + 1], dest);
                p.cast(dest);
            };
        }
        for (0..streams) |i| @memcpy(s.streams[i * h ..][0..h], s.input);
        var pre = hc.initial_pre;
        s.attention.selected_len = 0;
        for (w.layers, self.layers, 0..) |layer, l, id| {
            if (layer.engram) |eg| {
                const width = c.engram.?.width();
                const index = l.layout.engram_index.?;
                const embedding = s.engram_rows[index * width ..][0..width];
                if (self.executor) |dev| {
                    try dev.inject_engram(dev.projector.context, eg, embedding, s.streams, c.rms_norm_eps, p);
                } else eg.inject(embedding, s.streams, s.engram_kv, c.rms_norm_eps, p);
            }
            for (output.taps) |t| if (t.layer == id)
                hc.collapse(s.streams, @splat(1.0 / @as(f32, @floatFromInt(streams))), t.output[row * h ..][0..h], p);
            const attn_mix = try Executor.prepare(self.executor, layer.attn_hc, s.streams, pre, layer.attn_norm, c, p, s.input);
            try mla.V41Cache.forward(self.cache, c, l.layout, id, layer.attention, pos, s.input, s.output, if (l.layout.ratio == 0) self.raw_rope else self.comp_rope, p, &s.attention);
            pre = try Executor.finish(self.executor, .{ .hc = layer.ffn_hc, .norm = layer.ffn_norm, .moe = layer.moe }, c, p, s.streams, attn_mix, s.input, s.output, s.moe);
        }
        if (output.hidden != null or output.logits != null or output.greedy != null) {
            try Executor.collapseNorm(self.executor, s.streams, pre, p, s.input, w.norm, c.rms_norm_eps);
            if (output.hidden) |buf| @memcpy(buf[row * h ..][0..h], s.input);
            const logits = if (output.logits) |buf| buf[row * c.vocab_size ..][0..c.vocab_size] else null;
            if (output.greedy) |g| {
                const end: u32 = @intCast(@min(g.end, c.vocab_size));
                if (self.executor) |dev| {
                    g.ids[row] = try dev.read_head(dev.projector.context, w.head, p, s.input, g.first, end, g.exclude, logits);
                } else {
                    const buf = logits orelse s.head_logits;
                    p.project(w.head, s.input, buf);
                    g.ids[row] = greedyArgmax(buf, g.first, end, g.exclude);
                }
            } else if (logits) |buf| try math.Projector.project(Executor.projection(self.executor), p, w.head, 0, s.input, buf);
        }
        if (c.engram) |ec| {
            const count = @min(ec.max_ngram_size - 2, pos);
            std.mem.copyBackwards(u32, self.past[1..][0..count], self.past[0..count]);
            self.past[0] = token;
        }
        self.position += 1;
    }
};

fn greedyArgmax(logits: []const f32, first: u32, end: u32, exclude: ?u32) u32 {
    var best: f32 = -std.math.inf(f32);
    var id: u32 = std.math.maxInt(u32);
    for (logits[first..end], first..) |score, token| {
        if (exclude == @as(u32, @intCast(token))) continue;
        if (score > best or (score == best and token < id)) {
            best = score;
            id = @intCast(token);
        }
    }
    return id;
}
