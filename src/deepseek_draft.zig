//! Portable DSpark stages for the published DeepSeek-V4.1-Flash-1214
//! `mtp.0..2` graph. This is not a causal target forward or the old Zord
//! prepared DSpark export. The caller supplies immutable logical weights;
//! checkpoint I/O, packed GEMMs and target verification live elsewhere.
const std = @import("std");
const dspark = @import("deepseek_dspark.zig");
const checkpoint = @import("deepseek_checkpoint.zig");
const forward = @import("deepseek_forward.zig");
const config = @import("deepseek_config.zig");
const math = @import("deepseek_math.zig");
const mla = @import("deepseek_mla.zig");
const hc = @import("deepseek_hc.zig");
const Allocator = std.mem.Allocator;

pub const StageInput = dspark.StageInput;
pub const StageWeights = struct {
    attn_hc: forward.HyperConnection,
    ffn_hc: forward.HyperConnection,
    attn_norm: []const f32,
    ffn_norm: []const f32,
    attention: forward.Attention, // ratio 0: compressor and indexer must be null
    moe: forward.Moe, // text bias only; draft expert bank, not the target's

    fn check(self: StageWeights, c: forward.Config) !void {
        const h = c.hidden_size;
        if (self.attn_norm.len != h or self.ffn_norm.len != h) return error.InvalidShape;
        try self.attn_hc.check(h);
        try self.ffn_hc.check(h);
        try self.moe.check(c);
        const w = self.attention;
        if (w.compressor != null or w.indexer != null) return error.UnsupportedDSparkAttention;
        const q_width = c.num_attention_heads * c.head_dim;
        const groups = c.o_groups * c.o_lora_rank;
        try w.q_a.check(c.q_lora_rank, h);
        try w.q_b.check(q_width, c.q_lora_rank);
        try w.kv.check(c.head_dim, h);
        try w.o_a.check(groups, q_width / c.o_groups);
        try w.o_b.check(h, groups);
        if (w.q_norm.len != c.q_lora_rank or w.kv_norm.len != c.head_dim or w.sink.len != c.num_attention_heads)
            return error.InvalidShape;
        try checkFinite(w.sink);
    }
};

pub const Weights = struct {
    stages: []const StageWeights,
    head: dspark.HeadWeights,
    shared_embedding: checkpoint.FloatView,
    shared_head: dspark.VocabularyProjection,
    project: ?dspark.PackedProjection = null,
};

pub const HeadOptions = struct {
    allocator: Allocator,
    head: dspark.HeadWeights,
    shared_embedding: checkpoint.FloatView,
    shared_head: dspark.VocabularyProjection,
    project: ?dspark.PackedProjection = null,
    threshold: ?f32 = null,
};

/// One caller's reusable scratch. Borrowed config and weights must outlive
/// it. Do not copy it or use it concurrently; a bound HeadProposer
/// also needs the runner at a stable address. No position or proposal KV is
/// kept across calls. No method commits target state or emits verified IDs.
/// The default reference is dequantized f32; attention-quantized precision
/// additionally round-trips post-RoPE KV and inverse-RoPE grouped output to
/// FP8. Checkpoint GEMM input codecs and the separate head's precision are
/// not selected here.
pub const StageRunner = struct {
    arena: std.heap.ArenaAllocator,
    // Shared V4.1 math geometry, with just the expert dimensions replaced.
    geometry: forward.Config,
    head_config: dspark.HeadConfig,
    stages: []const StageWeights,
    precision: forward.Precision,
    rope: mla.V41Rope,
    scratch: Scratch,
    executor: ?forward.Executor = null,
    attention_executor: ?mla.V41AttentionExecutor = null,

    const Scratch = struct {
        residual: []f32, // [block, streams, hidden]
        block_input: []f32, // [block, hidden], frozen for the attention phase
        attn_mix: []hc.Mixes,
        previous_pre: []hc.PreMix,
        kv: []f32, // [window_capacity + block, head_dim]
        qr: []f32,
        q: []f32,
        attn: []f32,
        grouped: []f32,
        out: []f32,
        moe: forward.Moe.Scratch,
    };

    pub fn init(allocator: Allocator, target: forward.Config, head: dspark.HeadConfig, stages: []const StageWeights, precision: forward.Precision) !StageRunner {
        try target.validate();
        try head.validate();
        if (!head.taps.full_pre_anchor_window or head.taps.window_size != target.sliding_window or
            head.taps.layers != target.num_hidden_layers or head.taps.hidden != target.hidden_size or
            head.vocab != target.vocab_size or head.rms_eps != target.rms_norm_eps or
            head.stages != target.num_nextn_predict_layers or head.stages != stages.len or
            head.block_size > target.max_position_embeddings) return error.IncompatibleDSparkConfig;
        if (precision.quantizesAttention() and target.head_dim % math.ActivationFormat.fp8.blockSize() != 0)
            return error.InvalidAttentionQuantizationShape;
        // Reuse V4.1's route bounds with draft rather than target expert counts.
        if (head.routed_experts > config.export_expert_limit or head.expert_top_k > config.export_top_k_limit)
            return error.UnsupportedDeepSeekRouting;
        var c = target;
        c.n_routed_experts = head.routed_experts;
        c.num_experts_per_tok = head.expert_top_k;
        for (stages) |stage| try stage.check(c);

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const h = c.hidden_size;
        const block = head.block_size;
        const cells = try math.count(block, h);
        const full = c.num_attention_heads * c.head_dim;
        const kv_rows = try std.math.add(usize, c.sliding_window, block);
        const rope = try mla.V41Rope.init(a, c, false); // plain RoPE, never compressed YaRN
        const scratch: Scratch = .{
            .residual = try a.alloc(f32, try math.count(config.streams, cells)),
            .block_input = try a.alloc(f32, cells),
            .attn_mix = try a.alloc(hc.Mixes, block),
            .previous_pre = try a.alloc(hc.PreMix, block),
            .kv = try a.alloc(f32, try math.count(kv_rows, c.head_dim)),
            .qr = try a.alloc(f32, c.q_lora_rank),
            .q = try a.alloc(f32, full),
            .attn = try a.alloc(f32, full),
            .grouped = try a.alloc(f32, c.o_groups * c.o_lora_rank),
            .out = try a.alloc(f32, h),
            .moe = try forward.Moe.Scratch.init(a, c),
        };
        return .{
            .arena = arena,
            .geometry = c,
            .head_config = head,
            .stages = stages,
            .precision = precision,
            .rope = rope,
            .scratch = scratch,
        };
    }

    pub fn deinit(self: *StageRunner) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Bind the checked, full-block stage seam to the existing proposal
    /// heads. The returned Proposer emits candidates, not output tokens.
    pub fn bind(self: *StageRunner, opts: HeadOptions) !dspark.HeadProposer {
        const a = self.head_config;
        const b = opts.head.cfg;
        if (a.taps.layers != b.taps.layers or a.taps.hidden != b.taps.hidden or
            a.taps.window_size != b.taps.window_size or a.taps.full_pre_anchor_window != b.taps.full_pre_anchor_window or
            !std.mem.eql(usize, a.taps.layer_ids, b.taps.layer_ids) or a.block_size != b.block_size or
            a.stages != b.stages or a.noise_token != b.noise_token or a.eos != b.eos or a.vocab != b.vocab or
            a.markov_rank != b.markov_rank or a.routed_experts != b.routed_experts or a.expert_top_k != b.expert_top_k or
            a.rms_eps != b.rms_eps) return error.IncompatibleDSparkConfig;
        return .{
            .allocator = opts.allocator,
            .head = opts.head,
            .shared_embedding = opts.shared_embedding,
            .shared_head = opts.shared_head,
            .project = opts.project,
            .stage_context = self,
            .stages = runOpaque,
            .threshold = opts.threshold,
        };
    }

    fn runOpaque(ptr: *anyopaque, input: StageInput, collapsed: []f32) !void {
        const self: *StageRunner = @ptrCast(@alignCast(ptr));
        try self.run(input, collapsed);
    }

    /// Full-block attention cannot truncate noise rows at the position
    /// limit. A verifier may choose target-only decoding at that boundary.
    pub fn supportsAnchor(self: *const StageRunner, position: usize) bool {
        return position <= self.geometry.max_position_embeddings - self.head_config.block_size;
    }

    /// Evaluate [anchor, noise, ..., noise]. `main` is the chronological,
    /// already projected/normalized suffix *strictly before* the anchor.
    /// All its rows and the entire noise block are visible to every query.
    /// Returns [block_size, hidden] before final norm (confidence uses these
    /// exact rows). Input/output slices must not alias runner scratch.
    pub fn run(self: *StageRunner, input: StageInput, collapsed: []f32) !void {
        const c = self.geometry;
        const cfg = self.head_config;
        const p = self.precision;
        const block = cfg.block_size;
        const h = c.hidden_size;
        const r_width = config.streams * h;
        const s = &self.scratch;
        if (input.tokens.len != block) return error.InvalidDSparkBlockSize;
        if (input.initial_residual.len != s.residual.len or collapsed.len != s.block_input.len or input.main.len % h != 0)
            return error.InvalidShape;
        if (input.tokens[0] >= cfg.vocab) return error.TokenOutOfRange;
        for (input.tokens[1..]) |id| if (id != cfg.noise_token) return error.InvalidDSparkNoiseBlock;
        const past = @min(input.anchor_position, c.sliding_window);
        if (input.main.len / h != past or input.main_start != input.anchor_position - past)
            return error.DSparkPositionMismatch;
        if (!self.supportsAnchor(input.anchor_position)) return error.DSparkPositionLimit;
        try checkFinite(input.initial_residual);
        try checkFinite(input.main);

        @memcpy(s.residual, input.initial_residual);
        p.cast(s.residual);
        @memset(s.previous_pre, hc.initial_pre);
        const kv = s.kv[0 .. (past + block) * c.head_dim];
        for (self.stages) |stage| {
            for (0..past) |r| {
                @memcpy(s.out, input.main[r * h ..][0..h]);
                p.cast(s.out);
                try self.projectKV(stage.attention, s.out, input.main_start + r, kv[r * c.head_dim ..][0..c.head_dim]);
            }
            // Prepare *all* block keys before applying attention. Nor can
            // the keys for one row consume another row's post-attention state.
            for (0..block) |r| {
                const residual = s.residual[r * r_width ..][0..r_width];
                const x = s.block_input[r * h ..][0..h];
                s.attn_mix[r] = try forward.Executor.prepare(self.executor, stage.attn_hc, residual, s.previous_pre[r], stage.attn_norm, c, p, x);
                try self.projectKV(stage.attention, x, input.anchor_position + r, kv[(past + r) * c.head_dim ..][0..c.head_dim]);
            }
            for (0..block) |r| {
                const residual = s.residual[r * r_width ..][0..r_width];
                const x = s.block_input[r * h ..][0..h];
                try self.attention(stage.attention, x, input.anchor_position + r, kv);
                const ffn: forward.Ffn = .{ .hc = stage.ffn_hc, .norm = stage.ffn_norm, .moe = stage.moe };
                s.previous_pre[r] = try forward.Executor.finish(self.executor, ffn, c, p, residual, s.attn_mix[r], x, s.out, s.moe);
            }
        }
        for (0..block) |r| {
            try forward.Executor.collapse(self.executor, s.residual[r * r_width ..][0..r_width], s.previous_pre[r], p, s.block_input[r * h ..][0..h]);
        }
        try checkFinite(s.block_input);
        @memcpy(collapsed, s.block_input);
    }

    fn projectKV(self: *const StageRunner, w: forward.Attention, x: []const f32, pos: usize, kv: []f32) !void {
        const p = self.precision;
        try math.Projector.project(forward.Executor.projection(self.executor), p, w.kv, 0, x, kv);
        p.norm(kv, w.kv_norm, kv, self.geometry.rms_norm_eps);
        self.rope.apply(kv, pos, false, p);
        if (p.quantizesAttention()) math.quantizeActivation(.fp8, kv, p);
    }

    fn attention(self: *StageRunner, w: forward.Attention, x: []const f32, pos: usize, kv: []const f32) !void {
        const c = self.geometry;
        const p = self.precision;
        const s = &self.scratch;
        const d = c.head_dim;
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(d)));
        try math.Projector.project(forward.Executor.projection(self.executor), p, w.q_a, 0, x, s.qr);
        p.norm(s.qr, w.q_norm, s.qr, c.rms_norm_eps);
        try math.Projector.project(forward.Executor.projection(self.executor), p, w.q_b, 0, s.qr, s.q); // V4.1 has no per-head Q RMS norm
        for (0..w.sink.len) |head| self.rope.apply(s.q[head * d ..][0..d], pos, false, p);
        if (self.attention_executor) |exec| {
            try exec.run(exec.context, .{
                .query = s.q,
                .raw_ring = kv,
                .raw_start = 0,
                .raw_count = kv.len / d,
                .compressed = &.{},
                .selected = &.{},
                .sink = w.sink,
                .head_dim = d,
                .scale = scale,
                .precision = p,
            }, s.attn);
        } else {
            for (w.sink, 0..) |sink, head| {
                const out = s.attn[head * d ..][0..d];
                attend(s.q[head * d ..][0..d], kv, sink, scale, out);
                p.cast(out);
            }
        }
        for (0..w.sink.len) |head| self.rope.apply(s.attn[head * d ..][0..d], pos, true, p);
        const group_width = s.attn.len / c.o_groups;
        if (p.quantizesAttention()) math.quantizeActivation(.fp8, s.attn, p);
        if (self.executor) |dev| {
            const exec = dev.attention_projections;
            try exec.output(exec.context, w, c.o_groups, c.o_lora_rank, s.attn, s.out, p);
        } else {
            for (0..c.o_groups) |group| {
                const values = s.attn[group * group_width ..][0..group_width];
                const first = group * c.o_lora_rank;
                w.o_a.projectRows(first, values, s.grouped[first..][0..c.o_lora_rank]);
            }
            p.cast(s.grouped);
            p.project(w.o_b, s.grouped, s.out);
        }
    }
};

fn attend(q: []const f32, kv: []const f32, sink: f32, scale: f32, out: []f32) void {
    @memset(out, 0);
    // Stable online softmax, initialized with the implicit zero-value sink.
    var max = sink;
    var sum: f32 = 1;
    var i: usize = 0;
    while (i < kv.len) : (i += q.len) {
        const row = kv[i..][0..q.len];
        const score = math.dot(q, row) * scale;
        const new_max = @max(max, score);
        const old = @exp(max - new_max);
        const weight = @exp(score - new_max);
        for (out, row) |*y, v| y.* = y.* * old + weight * v;
        sum = sum * old + weight;
        max = new_max;
    }
    for (out) |*y| y.* /= sum;
}

fn checkFinite(values: []const f32) !void {
    for (values) |v| if (!std.math.isFinite(v)) return error.InvalidDSparkActivation;
}
