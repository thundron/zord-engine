//! Target-side DSpark features and V4.1-Flash-1214 draft head operations.
//! Features are committed pre-anchor state. Draft stages (attention, mHC,
//! MoE) are a separate producer of the collapsed hidden rows consumed here.
//! Scalar head math is f32 (not an FP8 activation-quantization oracle).
//! No registered proposer means ordinary target decoding.
const std = @import("std");
const config = @import("deepseek_config.zig");
const math = @import("deepseek_math.zig");
const checkpoint = @import("deepseek_checkpoint.zig");
const Allocator = std.mem.Allocator;

pub const Taps = struct {
    /// Checkpoint projection order, not ascending target layer order.
    layer_ids: []const usize,
    layers: usize,
    hidden: usize,
    window_size: usize,
    // Legacy prepared Zord bundles reserve one slot for the anchor. Official
    // 1214 reads a full window of prior committed rows *plus* the noise block.
    full_pre_anchor_window: bool = false,

    pub fn fromConfig(cfg: *const config.ExportConfig) Taps {
        return .{ .layer_ids = cfg.dspark_target_layer_ids, .layers = cfg.num_hidden_layers, .hidden = cfg.hidden_size, .window_size = cfg.dspark_window_size };
    }

    pub fn width(taps: Taps) !usize {
        if (taps.layer_ids.len == 0 or taps.window_size == 0) return error.DSparkDisabled;
        for (taps.layer_ids, 0..) |id, i| {
            if (id >= taps.layers or std.mem.indexOfScalar(usize, taps.layer_ids[0..i], id) != null)
                return error.InvalidDSparkTaps;
        }
        return math.count(taps.layer_ids.len, taps.hidden);
    }

    fn contextRows(self: Taps) usize {
        return self.window_size - @as(usize, if (self.full_pre_anchor_window) 0 else 1);
    }
};

/// One separately staged target forward. Capture the layer input *after*
/// Engram and before MLA. Capture order is irrelevant; assembly uses the
/// configured tap order. Taps are borrowed for the lifetime of the block.
pub const FeatureBlock = struct {
    allocator: Allocator,
    taps: Taps,
    start: usize,
    rows: usize,
    features: []f32,
    seen: []bool,

    pub fn init(a: Allocator, taps: Taps, start: usize, rows: usize) !FeatureBlock {
        const width = try taps.width();
        _ = try std.math.add(usize, start, rows);
        const features = try a.alloc(f32, try math.count(rows, width));
        errdefer a.free(features);
        const seen = try a.alloc(bool, taps.layer_ids.len);
        @memset(seen, false);
        return .{ .allocator = a, .taps = taps, .start = start, .rows = rows, .features = features, .seen = seen };
    }

    pub fn deinit(self: *FeatureBlock) void {
        self.allocator.free(self.features);
        self.allocator.free(self.seen);
        self.* = undefined;
    }

    /// Returns false for a layer not requested by the draft head. For a tap,
    /// `layer_input` has shape [rows, 4, hidden]; input must not alias block.
    pub fn capture(self: *FeatureBlock, layer: usize, layer_input: []const f32) !bool {
        if (layer >= self.taps.layers) return error.InvalidDSparkTaps;
        const slot = std.mem.indexOfScalar(usize, self.taps.layer_ids, layer) orelse return false;
        if (self.seen[slot]) return error.DuplicateDSparkTap;
        const hidden = self.taps.hidden;
        const row_size = try math.count(config.streams, hidden);
        if (layer_input.len != try math.count(self.rows, row_size)) return error.InvalidShape;
        const width = try self.taps.width();
        for (0..self.rows) |r| {
            const residual = layer_input[r * row_size ..][0..row_size];
            const dest = self.features[r * width + slot * hidden ..][0..hidden];
            for (dest, 0..) |*x, c| {
                var sum: f32 = 0;
                for (0..config.streams) |s| sum += residual[s * hidden + c];
                x.* = sum * 0.25;
            }
        }
        self.seen[slot] = true;
        return true;
    }

    /// Forward adapters that already reduced each token's four streams can
    /// supply [rows, hidden] directly (the native V4.1 graph tap shape).
    pub fn captureMean(self: *FeatureBlock, layer: usize, mean: []const f32) !bool {
        if (layer >= self.taps.layers) return error.InvalidDSparkTaps;
        const slot = std.mem.indexOfScalar(usize, self.taps.layer_ids, layer) orelse return false;
        if (self.seen[slot]) return error.DuplicateDSparkTap;
        const hidden = self.taps.hidden;
        if (mean.len != try math.count(self.rows, hidden)) return error.InvalidShape;
        const width = try self.taps.width();
        for (0..self.rows) |r| {
            @memcpy(self.features[r * width + slot * hidden ..][0..hidden], mean[r * hidden ..][0..hidden]);
        }
        self.seen[slot] = true;
        return true;
    }
};

pub const Context = struct {
    /// Chronological suffix with shape [rows, feature_width]. No anchor row.
    features: []const f32,
    feature_width: usize,
    feature_start_position: usize,
    anchor_position: usize,
};

/// Mutable committed feature suffix for one request. Taps are borrowed for the
/// lifetime of the window. Until the target verifier succeeds, draft rows
/// live only in its FeatureBlock; accepting zero rows needs no rollback.
pub const Window = struct {
    allocator: Allocator,
    taps: Taps,
    storage: []f32,
    width: usize,
    total: usize = 0,
    len: usize = 0,

    pub fn init(a: Allocator, taps: Taps) !Window {
        const width = try taps.width();
        return .{ .allocator = a, .taps = taps, .storage = try a.alloc(f32, try math.count(taps.window_size, width)), .width = width };
    }

    pub fn deinit(self: *Window) void {
        self.allocator.free(self.storage);
        self.* = undefined;
    }

    pub fn reset(self: *Window) void {
        self.total = 0;
        self.len = 0;
    }

    /// `accepted` counts *all* verified rows to retain, including an anchor
    /// if that row was forwarded. Retain the newest suffix of this exact
    /// prefix, even when the rejected tail is larger than the window.
    pub fn appendAccepted(self: *Window, block: *const FeatureBlock, accepted: usize) !void {
        if (block.start != self.total) return error.DSparkPositionMismatch;
        if (accepted > block.rows) return error.InvalidDSparkAcceptance;
        if (self.taps.hidden != block.taps.hidden or self.taps.layers != block.taps.layers or
            self.taps.window_size != block.taps.window_size or self.taps.full_pre_anchor_window != block.taps.full_pre_anchor_window or
            !std.mem.eql(usize, self.taps.layer_ids, block.taps.layer_ids)) return error.InvalidDSparkTaps;
        if (accepted == 0) return;
        if (std.mem.indexOfScalar(bool, block.seen, false) != null) return error.IncompleteDSparkTaps;
        const cap = self.taps.window_size;
        const fresh = @min(accepted, cap);
        const previous = @min(self.len, cap - fresh);
        const keep = self.storage[(self.len - previous) * self.width ..][0 .. previous * self.width];
        std.mem.copyForwards(f32, self.storage[0..keep.len], keep);
        @memcpy(self.storage[keep.len..][0 .. fresh * self.width], block.features[(accepted - fresh) * self.width ..][0 .. fresh * self.width]);
        self.total += accepted; // Checked at FeatureBlock.init, and start == total.
        self.len = previous + fresh;
    }

    /// A valid target window must already be positioned immediately before
    /// this anchor. Clamping a stale or post-anchor state is unsound.
    pub fn preAnchor(self: *const Window, anchor_position: usize) !Context {
        if (anchor_position != self.total) return error.DSparkPositionMismatch;
        const rows = @min(self.len, self.taps.contextRows());
        return .{
            .features = self.storage[(self.len - rows) * self.width ..][0 .. rows * self.width],
            .feature_width = self.width,
            .feature_start_position = self.total - rows,
            .anchor_position = anchor_position,
        };
    }
};

pub const Proposer = struct {
    ctx: *anyopaque,
    block_size: usize,
    propose: *const fn (*anyopaque, Context, anchor_token: u32, dest: []u32) anyerror!usize,
};

/// Invoke a proposer without advancing target features. Returned IDs are
/// speculative candidates only; the target verifier must authorize commits.
/// No registered proposer is an explicit zero-draft fallback.
pub fn draft(proposer: ?Proposer, window: *const Window, anchor_position: usize, anchor_token: u32, vocab_size: usize, dest: []u32) !usize {
    const p = proposer orelse return 0;
    if (p.block_size == 0) return error.InvalidDSparkBlockSize;
    if (anchor_token >= vocab_size) return error.TokenOutOfRange;
    const context = try window.preAnchor(anchor_position);
    const target = dest[0..@min(dest.len, p.block_size)];
    if (target.len == 0) return 0;
    const n = try p.propose(p.ctx, context, anchor_token, target);
    if (n > target.len) return error.InvalidDSparkDraftLength;
    for (target[0..n]) |id| if (id >= vocab_size) return error.TokenOutOfRange;
    return n;
}

/// The DSpark-specific config alongside the target's V4.1 config. Block size
/// counts *outputs*: input rows are [anchor, noise, ..., noise]. The official
/// graph runs the full block, even if the verifier will consider fewer IDs.
pub const HeadConfig = struct {
    taps: Taps,
    stages: usize,
    block_size: usize,
    noise_token: u32,
    eos: u32,
    vocab: usize,
    markov_rank: usize,
    routed_experts: usize,
    expert_top_k: usize,
    rms_eps: f32,

    pub const Parsed = struct {
        arena: std.heap.ArenaAllocator,
        value: HeadConfig,

        pub fn deinit(self: *Parsed) void {
            self.arena.deinit();
            self.* = undefined;
        }
    };

    pub fn parse(gpa: Allocator, json: []const u8) !Parsed {
        if (json.len > config.max_config_bytes) return error.InvalidDSparkConfig;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
        if (try config.profileFromValue(root) != .published_v41) return error.NotDeepSeekV41Config;
        const inner = if (root.object.get("text_config")) |obj| if (obj == .object) obj.object else return error.InvalidDSparkConfig else root.object;
        const tap_list = inner.get("dspark_target_layer_ids") orelse return error.InvalidDSparkConfig;
        if (tap_list != .array) return error.InvalidDSparkConfig;
        const taps = try a.alloc(usize, tap_list.array.items.len);
        for (tap_list.array.items, taps) |id, *tap| tap.* = try asUint(id);
        const eps = inner.get("rms_norm_eps") orelse return error.InvalidDSparkConfig;
        const value: HeadConfig = .{
            .taps = .{
                .layer_ids = taps,
                .layers = try keyUint(inner, "num_hidden_layers"),
                .hidden = try keyUint(inner, "hidden_size"),
                .window_size = try keyUint(inner, "sliding_window"),
                .full_pre_anchor_window = true,
            },
            .stages = try keyUint(inner, "num_nextn_predict_layers"),
            .block_size = try keyUint(inner, "dspark_block_size"),
            .noise_token = @intCast(try keyUint(inner, "dspark_noise_token_id")),
            .eos = @intCast(try asUint(inner.get("eos_token_id") orelse root.object.get("eos_token_id") orelse return error.InvalidDSparkConfig)),
            .vocab = try keyUint(inner, "vocab_size"),
            .markov_rank = try keyUint(inner, "dspark_markov_rank"),
            .routed_experts = try keyUint(inner, "dspark_n_routed_experts"),
            .expert_top_k = try keyUint(inner, "dspark_num_experts_per_tok"),
            .rms_eps = switch (eps) {
                .float => @floatCast(eps.float),
                .integer => @floatFromInt(eps.integer),
                else => return error.InvalidDSparkConfig,
            },
        };
        try value.validate();
        return .{ .arena = arena, .value = value };
    }

    pub fn validate(self: HeadConfig) !void {
        _ = try self.taps.width();
        // Upstream 1214 concatenates target taps in their execution order.
        for (self.taps.layer_ids[1..], self.taps.layer_ids[0 .. self.taps.layer_ids.len - 1]) |current, prior| {
            if (prior >= current) return error.InvalidDSparkTaps;
        }
        if (self.stages == 0 or self.block_size == 0 or self.markov_rank == 0 or self.vocab > std.math.maxInt(u32) or
            self.noise_token >= self.vocab or self.eos >= self.vocab or self.expert_top_k == 0 or
            self.expert_top_k > self.routed_experts) return error.InvalidDSparkConfig;
        _ = try std.math.add(usize, self.taps.hidden, self.markov_rank);
        try math.checkEps(self.rms_eps);
    }

    pub fn blockTokens(self: HeadConfig, anchor: u32, dest: []u32) !void {
        if (self.block_size == 0 or self.noise_token >= self.vocab) return error.InvalidDSparkConfig;
        if (anchor >= self.vocab) return error.TokenOutOfRange;
        if (dest.len != self.block_size) return error.InvalidDSparkBlockSize;
        @memset(dest, self.noise_token);
        dest[0] = anchor;
    }
};

fn asUint(v: std.json.Value) !usize {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidDSparkConfig;
    return @intCast(v.integer);
}

fn keyUint(obj: std.json.ObjectMap, name: []const u8) !usize {
    return asUint(obj.get(name) orelse return error.InvalidDSparkConfig);
}

/// The official `mtp.0.main_proj` is block-wise FP8, not `eh_proj`.
/// The publisher's planned EXL3 variant can also be represented without an
/// intermediate dequantized allocation. Packed execution is supplied by the
/// caller; absent execution capability fails rather than substituting math.
pub const MainProjection = union(enum) {
    fp8: struct { weight: checkpoint.TensorView, scale: checkpoint.TensorView },
    native: checkpoint.FloatView,
    exl3: checkpoint.EXL3Weight,
};

pub const VocabularyProjection = union(enum) {
    native: checkpoint.FloatView,
    exl3: checkpoint.EXL3Weight,

    fn check(self: VocabularyProjection, hidden: usize, vocab: usize) !void {
        switch (self) {
            .native => |w| if (!std.mem.eql(usize, w.view.tensor.shape, &.{ vocab, hidden })) return error.InvalidShape,
            .exl3 => |w| if (w.k != hidden or w.n != vocab) return error.InvalidShape,
        }
    }

    fn project(self: VocabularyProjection, exec: ?PackedProjection, src: []const f32, dest: []f32) !void {
        switch (self) {
            .native => |w| for (dest, 0..) |*x, i| {
                x.* = viewDot(w, i * src.len, src);
            },
            .exl3 => |w| {
                const op = exec orelse return error.DSparkProjectionUnavailable;
                try op.run(op.context, w, src, dest);
            },
        }
    }
};

pub const PackedProjection = struct {
    context: *anyopaque,
    run: *const fn (*anyopaque, checkpoint.EXL3Weight, []const f32, []f32) anyerror!void,
};

pub const HeadExecutor = struct {
    context: *anyopaque,
    main: *const fn (*anyopaque, MainProjection, []const f32, []f32) anyerror!void,
    score: *const fn (*anyopaque, HeadWeights, VocabularyProjection, u32, []const f32, []const f32) anyerror!HeadWeights.Score,
};

/// Weights for the input feature projection and terminal heads, not draft
/// stages. Shared target embeddings and vocabulary projection stay outside
/// this object (see checkpoint.targetEmbedding/targetHead).
pub const HeadWeights = struct {
    cfg: HeadConfig,
    main: MainProjection,
    main_norm: checkpoint.FloatView,
    output_norm: checkpoint.FloatView,
    markov_embed: checkpoint.FloatView,
    markov_head: checkpoint.FloatView,
    confidence_proj: checkpoint.FloatView,

    pub fn fromCheckpoint(cp: *const checkpoint.Checkpoint, cfg: HeadConfig) !HeadWeights {
        try cfg.validate();
        const k = try cfg.taps.width();
        const h = cfg.taps.hidden;
        const native_proj = cp.find("mtp.0.main_proj.weight");
        const scale = cp.find("mtp.0.main_proj.scale");
        const main: MainProjection = if (cp.find("mtp.0.main_proj.trellis") != null) blk: {
            if (native_proj != null or scale != null) return error.AmbiguousDSparkProjection;
            break :blk .{ .exl3 = try cp.exl3Weight("mtp.0.main_proj", k, h) };
        } else blk: {
            const w = native_proj orelse return error.TensorNotFound;
            if (w.tensor.dtype == .f8_e4m3) {
                const s = scale orelse return error.TensorNotFound;
                if (w.shard != s.shard) return error.SplitDSparkProjection;
                try w.check(.f8_e4m3, &.{ h, k });
                try s.check(.f8_e8m0, &.{ std.math.divCeil(usize, h, 32) catch unreachable, std.math.divCeil(usize, k, 32) catch unreachable });
                break :blk .{ .fp8 = .{ .weight = w, .scale = s } };
            }
            if (scale != null) return error.InvalidDSparkProjection;
            break :blk .{ .native = try w.floats(&.{ h, k }) };
        };
        const last = cfg.stages - 1;
        return .{
            .cfg = cfg,
            .main = main,
            .main_norm = try stageFloat(cp, 0, "main_norm.weight", &.{h}),
            .output_norm = try stageFloat(cp, last, "norm.weight", &.{h}),
            .markov_embed = try stageFloat(cp, last, "markov_head.embed.weight", &.{ cfg.vocab, cfg.markov_rank }),
            .markov_head = try stageFloat(cp, last, "markov_head.head.weight", &.{ cfg.vocab, cfg.markov_rank }),
            .confidence_proj = try stageFloat(cp, last, "confidence_head.proj.weight", &.{ 1, h + cfg.markov_rank }),
        };
    }

    /// Apply `main_norm(main_proj(features))` to the committed chronological
    /// suffix, with no anchor row. Output [rows, hidden] must not alias input.
    pub fn projectMain(self: HeadWeights, context: Context, exec: ?PackedProjection, dest: []f32) !void {
        try self.projectMainWith(context, exec, null, dest);
    }

    fn projectMainWith(self: HeadWeights, context: Context, exec: ?PackedProjection, device: ?HeadExecutor, dest: []f32) !void {
        const k = try self.cfg.taps.width();
        const h = self.cfg.taps.hidden;
        const rows = try contextRows(self.cfg.taps, context);
        if (dest.len != try std.math.mul(usize, rows, h)) return error.InvalidShape;
        for (0..rows) |r| {
            const src = context.features[r * k ..][0..k];
            const out = dest[r * h ..][0..h];
            if (device) |dev| {
                try dev.main(dev.context, self.main, src, out);
            } else switch (self.main) {
                .native => |w| for (out, 0..) |*x, i| {
                    x.* = viewDot(w, i * k, src);
                },
                .exl3 => |w| {
                    const op = exec orelse return error.DSparkProjectionUnavailable;
                    try op.run(op.context, w, src, out);
                },
                .fp8 => |p| {
                    const scale_cols = p.scale.tensor.shape[1];
                    for (out, 0..) |*x, i| {
                        var sum: f32 = 0;
                        for (src, 0..) |v, j| {
                            const w = decodeE4M3(p.weight.tensor.bytes[i * k + j]);
                            const s = decodeE8M0(p.scale.tensor.bytes[(i / 32) * scale_cols + j / 32]);
                            sum += v * (w * s);
                        }
                        x.* = sum;
                    }
                },
            }
            directRms(out, self.main_norm, self.cfg.rms_eps, out);
        }
    }

    /// Normalize one collapsed stage row for the *shared* target vocabulary
    /// head. `hidden` is retained unnormalized for confidence. Exact alias
    /// is permitted here, but then keep a separate input for confidence.
    pub fn normalizeOutput(self: HeadWeights, hidden: []const f32, dest: []f32) !void {
        if (hidden.len != self.cfg.taps.hidden or dest.len != hidden.len) return error.InvalidShape;
        directRms(hidden, self.output_norm, self.cfg.rms_eps, dest);
    }

    pub const Score = struct { token: u32, confidence_logit: f32 };

    /// Compute one greedy step from the target LM head's logits (before
    /// Markov bias). The Markov embedding is indexed by the previous
    /// sampled token, not this row's noise token or its new prediction.
    pub fn score(self: HeadWeights, previous: u32, hidden: []const f32, logits: []const f32) !Score {
        const cfg = self.cfg;
        if (previous >= cfg.vocab) return error.TokenOutOfRange;
        if (hidden.len != cfg.taps.hidden or logits.len != cfg.vocab) return error.InvalidShape;
        const rank = cfg.markov_rank;
        const offset = @as(usize, previous) * rank;
        var best: f32 = -std.math.inf(f32);
        var token: u32 = 0;
        for (logits, 0..) |logit, id| {
            var bias: f32 = 0;
            for (0..rank) |i| bias += self.markov_embed.at(offset + i) * self.markov_head.at(id * rank + i);
            const score_value = logit + bias;
            if (!std.math.isFinite(score_value)) return error.InvalidDSparkScore;
            if (score_value > best) {
                best = score_value;
                token = @intCast(id);
            }
        }
        var confidence = viewDot(self.confidence_proj, 0, hidden);
        for (0..rank) |i| confidence += self.markov_embed.at(offset + i) * self.confidence_proj.at(hidden.len + i);
        if (!std.math.isFinite(confidence)) return error.InvalidDSparkScore;
        return .{ .token = token, .confidence_logit = confidence };
    }

    /// Greedy Markov recurrence over precomputed full-block base logits and
    /// unnormalized collapsed rows. Confidence follows the archived Python
    /// threshold policy (optional *probability*, upstream head gives logits).
    /// A rejected row and all following rows are excluded. The EOS row is
    /// included when it passes confidence. No state persists across calls.
    pub fn greedy(self: HeadWeights, anchor: u32, hidden: []const f32, base_logits: []const f32, threshold: ?f32, dest: []u32) !usize {
        const cfg = self.cfg;
        if (anchor >= cfg.vocab) return error.TokenOutOfRange;
        if (threshold) |p| if (!(p >= 0 and p <= 1)) return error.InvalidDSparkConfidenceThreshold;
        if (hidden.len != try math.count(cfg.block_size, cfg.taps.hidden) or
            base_logits.len != try math.count(cfg.block_size, cfg.vocab)) return error.InvalidShape;
        if (anchor == cfg.eos) return 0;
        var previous = anchor;
        for (0..@min(dest.len, cfg.block_size)) |row| {
            const result = try self.score(previous, hidden[row * cfg.taps.hidden ..][0..cfg.taps.hidden], base_logits[row * cfg.vocab ..][0..cfg.vocab]);
            if (threshold) |p| if (math.sigmoid(result.confidence_logit) < p) return row;
            dest[row] = result.token;
            if (result.token == cfg.eos) return row + 1;
            previous = result.token;
        }
        return @min(dest.len, cfg.block_size);
    }
};

/// Draft-only stage input. The stage consumer must build noncausal attention
/// over all block keys plus the committed main window, use the attention's
/// pre-mix for its FFN, and return the final FFN-pre collapsed rows (not the
/// final RMS-normalized rows). No stage changes target state.
pub const StageInput = struct {
    tokens: []const u32,
    initial_residual: []const f32, // [block_size, 4, hidden]
    main: []const f32, // [prior_rows, hidden]
    main_start: usize,
    anchor_position: usize,
};

/// Adapter for a caller owning the draft stage execution. This does not
/// install a neural proposer in the engine or pretend that missing draft
/// stages/target head in a partial export can be evaluated.
pub const HeadProposer = struct {
    allocator: Allocator,
    head: HeadWeights,
    shared_embedding: checkpoint.FloatView,
    shared_head: VocabularyProjection,
    project: ?PackedProjection = null,
    executor: ?HeadExecutor = null,
    stage_context: *anyopaque,
    stages: *const fn (*anyopaque, StageInput, []f32) anyerror!void,
    threshold: ?f32 = null,

    pub fn proposer(self: *HeadProposer) Proposer {
        return .{ .ctx = self, .block_size = self.head.cfg.block_size, .propose = call };
    }

    fn call(ptr: *anyopaque, context: Context, anchor: u32, dest: []u32) !usize {
        const self: *HeadProposer = @ptrCast(@alignCast(ptr));
        const cfg = self.head.cfg;
        if (anchor >= cfg.vocab) return error.TokenOutOfRange;
        if (anchor == cfg.eos or dest.len == 0) return 0;
        if (self.threshold) |p| if (!(p >= 0 and p <= 1)) return error.InvalidDSparkConfidenceThreshold;
        const rows = try contextRows(cfg.taps, context);
        const h = cfg.taps.hidden;
        if (!std.mem.eql(usize, self.shared_embedding.view.tensor.shape, &.{ cfg.vocab, h })) return error.InvalidShape;
        try self.shared_head.check(h, cfg.vocab);
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const main = try a.alloc(f32, try std.math.mul(usize, rows, h));
        try self.head.projectMainWith(context, self.project, self.executor, main);
        const block = try a.alloc(u32, cfg.block_size);
        try cfg.blockTokens(anchor, block);
        const collapsed = try a.alloc(f32, try math.count(block.len, h));
        const residual = try a.alloc(f32, try math.count(collapsed.len, config.streams));
        for (block, 0..) |token, r| for (0..config.streams) |stream| {
            for (residual[(r * config.streams + stream) * h ..][0..h], 0..) |*x, c| {
                x.* = self.shared_embedding.at(@as(usize, token) * h + c);
            }
        };
        _ = try std.math.add(usize, context.anchor_position, block.len - 1);
        try self.stages(self.stage_context, .{
            .tokens = block,
            .initial_residual = residual,
            .main = main,
            .main_start = context.feature_start_position,
            .anchor_position = context.anchor_position,
        }, collapsed);
        const norm = try a.alloc(f32, h);
        const logits: []f32 = if (self.executor == null) try a.alloc(f32, cfg.vocab) else &.{};
        var prev = anchor;
        for (0..@min(dest.len, cfg.block_size)) |row| {
            const hidden = collapsed[row * h ..][0..h];
            try self.head.normalizeOutput(hidden, norm);
            const result = if (self.executor) |dev| try dev.score(dev.context, self.head, self.shared_head, prev, hidden, norm) else blk: {
                try self.shared_head.project(self.project, norm, logits);
                break :blk try self.head.score(prev, hidden, logits);
            };
            if (self.threshold) |p| if (math.sigmoid(result.confidence_logit) < p) return row;
            dest[row] = result.token;
            if (result.token == cfg.eos) return row + 1;
            prev = result.token;
        }
        return @min(dest.len, cfg.block_size);
    }
};

fn contextRows(taps: Taps, context: Context) !usize {
    const k = try taps.width();
    if (context.feature_width != k or context.features.len % k != 0) return error.InvalidShape;
    const rows = context.features.len / k;
    if (context.anchor_position < context.feature_start_position or
        context.anchor_position - context.feature_start_position != rows or rows != @min(context.anchor_position, taps.contextRows()))
        return error.DSparkPositionMismatch;
    return rows;
}

fn stageFloat(cp: *const checkpoint.Checkpoint, stage: usize, suffix: []const u8, shape: []const usize) !checkpoint.FloatView {
    var key: [128]u8 = undefined;
    const name = try std.fmt.bufPrint(&key, "mtp.{d}.{s}", .{ stage, suffix });
    return (try cp.get(name)).floats(shape);
}

fn viewDot(w: checkpoint.FloatView, at: usize, src: []const f32) f32 {
    var sum: f32 = 0;
    for (src, 0..) |x, i| sum += x * w.at(at + i);
    return sum;
}

// Unlike the older Zord MLA reference's offset weights, the official V4.1
// RMSNorm multiplies by the literal stored weight.
fn directRms(src: []const f32, weight: checkpoint.FloatView, eps: f32, dest: []f32) void {
    const inv = 1 / @sqrt(math.dot(src, src) / @as(f32, @floatFromInt(src.len)) + eps);
    for (src, dest, 0..) |x, *y, i| y.* = (x * inv) * weight.at(i);
}

fn decodeE4M3(bits: u8) f32 {
    const m: u8 = bits & 7;
    const e: u8 = (bits >> 3) & 15;
    const sign: f32 = if (bits & 0x80 == 0) 1 else -1;
    if (e == 15 and m == 7) return std.math.nan(f32);
    const significand: f32 = @floatFromInt(if (e == 0) m else m + 8);
    const exp: f32 = @bitCast(@as(u32, @as(u8, @max(e, 1)) + (127 - 10)) << 23);
    return sign * significand * exp;
}

fn decodeE8M0(bits: u8) f32 {
    if (bits == 255) return std.math.nan(f32);
    return @bitCast(if (bits == 0) @as(u32, 0x00400000) else @as(u32, bits) << 23);
}

const t = std.testing;
test "DSpark ordered layer means, bounded pre-anchor tail and partial verification" {
    const taps: Taps = .{ .layer_ids = &.{ 3, 0 }, .layers = 4, .hidden = 1, .window_size = 3 };
    var w = try Window.init(t.allocator, taps);
    defer w.deinit();
    var initial = try FeatureBlock.init(t.allocator, taps, 0, 2);
    defer initial.deinit();
    try t.expect(!try initial.capture(2, &.{}));
    try t.expect(try initial.capture(0, &.{ 1, 3, 5, 7, 2, 4, 6, 8 }));
    try t.expectError(error.IncompleteDSparkTaps, w.appendAccepted(&initial, 2));
    try t.expect(try initial.capture(3, &.{ 10, 30, 50, 70, 20, 40, 60, 80 }));
    try t.expectError(error.DuplicateDSparkTap, initial.capture(3, &.{}));
    try w.appendAccepted(&initial, 2);
    try t.expectEqualSlices(f32, &.{ 40, 4, 50, 5 }, (try w.preAnchor(2)).features);
    try t.expectError(error.DSparkPositionMismatch, w.appendAccepted(&initial, 1));

    var proposed = try FeatureBlock.init(t.allocator, taps, 2, 4);
    defer proposed.deinit();
    try t.expect(try proposed.capture(0, &.{ 4, 6, 8, 10, 8, 8, 8, 8, 90, 90, 90, 90, 100, 100, 100, 100 }));
    try t.expect(try proposed.capture(3, &.{ 80, 60, 40, 20, 70, 70, 70, 70, 87, 87, 87, 87, 105, 105, 105, 105 }));
    try w.appendAccepted(&proposed, 0);
    try t.expectEqualSlices(f32, &.{ 40, 4, 50, 5 }, (try w.preAnchor(2)).features);
    try w.appendAccepted(&proposed, 1);
    try t.expectError(error.DSparkPositionMismatch, w.preAnchor(2));
    const c = try w.preAnchor(3);
    try t.expectEqual(@as(usize, 1), c.feature_start_position);
    try t.expectEqualSlices(f32, &.{ 50, 5, 50, 7 }, c.features);

    const Fake = struct {
        fn propose(ctx: *anyopaque, context: Context, token: u32, dest: []u32) !usize {
            const calls: *usize = @ptrCast(@alignCast(ctx));
            calls.* += 1;
            try t.expectEqual(@as(usize, 3), context.anchor_position);
            try t.expectEqualSlices(f32, &.{ 50, 5, 50, 7 }, context.features);
            try t.expectEqual(@as(usize, 1), dest.len);
            dest[0] = token + 1;
            return 1;
        }
    };
    var calls: usize = 0;
    var result: [4]u32 = undefined;
    try t.expectEqual(@as(usize, 0), try draft(null, &w, 3, 9, 10, &result));
    const p: Proposer = .{ .ctx = &calls, .block_size = 1, .propose = Fake.propose };
    try t.expectError(error.TokenOutOfRange, draft(p, &w, 3, 9, 10, &result));
    try t.expectEqual(@as(usize, 1), try draft(p, &w, 3, 8, 10, &result));
    try t.expectEqual(@as(u32, 9), result[0]);
    try t.expectEqual(@as(usize, 2), calls);
    try t.expectEqual(@as(usize, 3), w.total);
    w.reset();
    try t.expectEqual(@as(usize, 0), (try w.preAnchor(0)).features.len);
}

const small_cfg =
    \\{"model_type":"deepseek_v41","eos_token_id":2,"text_config":{"model_type":"deepseek_v41_text",
    \\ "hidden_size":2,"num_hidden_layers":1,"sliding_window":2,"num_nextn_predict_layers":1,
    \\ "dspark_block_size":3,"dspark_noise_token_id":3,"vocab_size":4,"dspark_markov_rank":1,
    \\ "dspark_n_routed_experts":2,"dspark_num_experts_per_tok":1,"dspark_target_layer_ids":[0],"rms_norm_eps":1e-20}}
;

fn makeHeadFixture(dir: std.Io.Dir, name: []const u8) !void {
    const header =
        \\{"mtp.0.main_proj.weight":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},
        \\ "mtp.0.main_proj.scale":{"dtype":"F8_E8M0","shape":[1,1],"data_offsets":[4,5]},
        \\ "mtp.0.main_norm.weight":{"dtype":"F32","shape":[2],"data_offsets":[5,13]},
        \\ "mtp.0.norm.weight":{"dtype":"F32","shape":[2],"data_offsets":[13,21]},
        \\ "mtp.0.markov_head.embed.weight":{"dtype":"F32","shape":[4,1],"data_offsets":[21,37]},
        \\ "mtp.0.markov_head.head.weight":{"dtype":"F32","shape":[4,1],"data_offsets":[37,53]},
        \\ "mtp.0.confidence_head.proj.weight":{"dtype":"F32","shape":[1,3],"data_offsets":[53,65]},
        \\ "embed.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[65,97]},
        \\ "head.weight":{"dtype":"F32","shape":[4,2],"data_offsets":[97,129]}}
    ;
    var bytes: [8 + header.len + 129]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    const data = bytes[8 + header.len ..];
    data[0..5].* = .{ 0x38, 0, 0, 0x38, 127 };
    const f32_values = [_]f32{ 1, 2, 1, 2, 1, -1, 0, 0, 0, 3, -3, 0, 1, 0, 1, 5, 6, 0, 0, 0, 0, 7, 8, 0, 1, 0, 1, 0, 1, 0, 1 };
    for (f32_values, 0..) |v, i| std.mem.writeInt(u32, data[5 + i * 4 ..][0..4], @bitCast(v), .little);
    try dir.writeFile(t.io, .{ .sub_path = name, .data = &bytes });
}

test "literal mtp heads: FP8 main input, direct norm, Markov recurrence and confidence" {
    var parsed = try HeadConfig.parse(t.allocator, small_cfg);
    defer parsed.deinit();
    const cfg = parsed.value;
    try t.expectEqual(@as(usize, 2), cfg.taps.contextRows());
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try makeHeadFixture(tmp.dir, "mtp-native.safetensors");
    const root = try std.Io.Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
    defer t.allocator.free(root);
    var cp = try checkpoint.Checkpoint.open(t.allocator, t.io, root);
    defer cp.deinit();
    const head = try HeadWeights.fromCheckpoint(&cp, cfg);
    var w = try Window.init(t.allocator, cfg.taps);
    defer w.deinit();
    var block = try FeatureBlock.init(t.allocator, cfg.taps, 0, 3);
    defer block.deinit();
    try t.expect(try block.capture(0, &.{ 99, 99, 99, 99, 99, 99, 99, 99, 3, 4, 3, 4, 3, 4, 3, 4, 4, 3, 4, 3, 4, 3, 4, 3 }));
    try w.appendAccepted(&block, 3);
    const ctx = try w.preAnchor(3);
    try t.expectEqual(@as(usize, 1), ctx.feature_start_position);
    try t.expectEqualSlices(f32, &.{ 3, 4, 4, 3 }, ctx.features);
    var projected: [4]f32 = undefined;
    try head.projectMain(ctx, null, &projected);
    const div = @sqrt(@as(f32, 12.5));
    for (projected, [_]f32{ 3 / div, 8 / div, 4 / div, 6 / div }) |actual, expected| {
        try t.expectApproxEqAbs(expected, actual, 1e-6);
    }
    var off_by_one = ctx;
    off_by_one.anchor_position += 1;
    try t.expectError(error.DSparkPositionMismatch, head.projectMain(off_by_one, null, &projected));
    var tokens: [3]u32 = undefined;
    try cfg.blockTokens(0, &tokens);
    try t.expectEqualSlices(u32, &.{ 0, 3, 3 }, &tokens);
    try t.expectError(error.InvalidDSparkBlockSize, cfg.blockTokens(0, tokens[0..1]));
    const hidden = [_]f32{ 1, 0, 1, 0, 1, 0 };
    const logits = [_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const first = try head.score(0, hidden[0..2], logits[0..4]);
    try t.expectEqual(HeadWeights.Score{ .token = 1, .confidence_logit = 2 }, first);
    try t.expectEqual(HeadWeights.Score{ .token = 2, .confidence_logit = 0 }, try head.score(1, hidden[2..4], logits[4..8]));
    try t.expectEqual(@as(usize, 2), try head.greedy(0, &hidden, &logits, null, &tokens));
    try t.expectEqualSlices(u32, &.{ 1, 2 }, tokens[0..2]);
    try t.expectEqual(@as(usize, 1), try head.greedy(0, &hidden, &logits, 0.75, &tokens));
    try t.expectError(error.InvalidDSparkConfidenceThreshold, head.greedy(0, &hidden, &logits, std.math.nan(f32), &tokens));
    const Fake = struct {
        fn stages(_: *anyopaque, input: StageInput, collapsed: []f32) !void {
            try t.expectEqualSlices(u32, &.{ 0, 3, 3 }, input.tokens);
            try t.expectEqualSlices(f32, &.{ 5, 6, 5, 6, 5, 6, 5, 6 }, input.initial_residual[0..8]);
            try t.expectEqualSlices(f32, &.{ 7, 8, 7, 8, 7, 8, 7, 8 }, input.initial_residual[16..24]);
            try t.expectEqual(@as(usize, 1), input.main_start);
            try t.expectEqual(@as(usize, 3), input.anchor_position);
            try t.expectEqual(@as(usize, 4), input.main.len);
            @memcpy(collapsed, &[_]f32{ 1, 0, 1, 0, 1, 0 });
        }
    };
    var pro: HeadProposer = .{
        .allocator = t.allocator,
        .head = head,
        .shared_embedding = try (try cp.get("embed.weight")).floats(&.{ 4, 2 }),
        .shared_head = .{ .native = try (try cp.get("head.weight")).floats(&.{ 4, 2 }) },
        .stage_context = &w,
        .stages = Fake.stages,
    };
    try t.expectEqual(@as(usize, 1), try draft(pro.proposer(), &w, 3, 0, 4, tokens[0..1]));
    try t.expectEqual(@as(u32, 1), tokens[0]);
    try t.expectEqual(@as(usize, 3), w.total);
}

test "upstream E4M3FN and UE8M0 boundaries" {
    try t.expectEqual(@as(f32, 0x1p-9), decodeE4M3(0x01));
    try t.expectEqual(@as(f32, -1), decodeE4M3(0xb8));
    try t.expectEqual(@as(f32, 448), decodeE4M3(0x7e));
    try t.expect(std.math.isNan(decodeE4M3(0x7f)));
    try t.expectEqual(@as(f32, 0x1p-127), decodeE8M0(0));
    try t.expectEqual(@as(f32, 1), decodeE8M0(127));
    try t.expectEqual(@as(f32, 0x1p127), decodeE8M0(254));
    try t.expect(std.math.isNan(decodeE8M0(255)));
}

test "Flash-1214 native config and official MTP head views" {
    const root = std.mem.span(std.c.getenv("ZORD_DEEPSEEK_BASE_CONFIG") orelse return error.SkipZigTest);
    const path = try std.Io.Dir.path.join(t.allocator, &.{ root, "config.json" });
    defer t.allocator.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .limited(config.max_config_bytes));
    defer t.allocator.free(json);
    var parsed = try HeadConfig.parse(t.allocator, json);
    defer parsed.deinit();
    const cfg = parsed.value;
    try t.expectEqualSlices(usize, &.{ 37, 38, 39 }, cfg.taps.layer_ids);
    try t.expectEqual(@as(usize, 15360), try cfg.taps.width());
    try t.expectEqual(@as(usize, 128), cfg.taps.contextRows());
    try t.expectEqual(@as(usize, 5), cfg.block_size);
    try t.expectEqual(@as(u32, 128799), cfg.noise_token);
    try t.expectEqual(@as(usize, 3), cfg.stages);
    try t.expectEqual(@as(usize, 256), cfg.markov_rank);
    try t.expectEqual(@as(usize, 128), cfg.routed_experts);
    try t.expectEqual(@as(usize, 3), cfg.expert_top_k);
    if (std.c.getenv("ZORD_DEEPSEEK_MTP_SHARDS")) |dir| {
        var cp = try checkpoint.Checkpoint.openFiles(t.allocator, std.mem.span(dir), &.{ "model-00044-of-00048.safetensors", "model-00046-of-00048.safetensors" });
        defer cp.deinit();
        const head = try HeadWeights.fromCheckpoint(&cp, cfg);
        try t.expectEqual(@as(usize, 129280 * 256), head.markov_embed.len());
        try t.expectEqual(@as(usize, 5376), head.confidence_proj.len());
        try t.expectEqual(.fp8, std.meta.activeTag(head.main));
    }
}
