//! Portable executor for the native Flash graph. The generated fixture
//! deliberately uses byte tokens and small matrices; it is not a checkpoint.
const std = @import("std");
const forward = @import("deepseek_forward.zig");
const fixture = @import("deepseek_fixture.zig");
const checkpoint = @import("deepseek_model.zig");
const draft = @import("deepseek_draft.zig");
const dspark = @import("deepseek_dspark.zig");
const cascade = @import("deepseek_speculative.zig");
const accel = @import("deepseek_v41_accel.zig");
const CandidateTree = @import("speculative.zig").CandidateTree;
const Allocator = std.mem.Allocator;

pub const Output = @import("inference_types.zig").Output;
pub const Lane = struct {
    state: forward.State,
    logits: []f32,
    hidden: []f32,
    greedy: [1]u32 = undefined,
    taps: ?TapState = null,
};

const TapState = struct {
    window: dspark.Window,
    block: dspark.FeatureBlock,
    views: []forward.Tap,

    fn init(a: Allocator, taps: dspark.Taps) !TapState {
        var window = try dspark.Window.init(a, taps);
        errdefer window.deinit();
        var block = try dspark.FeatureBlock.init(a, taps, 0, 1);
        errdefer block.deinit();
        const views = try a.alloc(forward.Tap, taps.layer_ids.len);
        // Forward preflights every destination then writes each tap exactly
        // once. The feature block is appended only after success.
        for (views, taps.layer_ids, block.seen, 0..) |*view, id, *seen, slot| {
            view.* = .{ .layer = id, .output = block.features[slot * taps.hidden ..][0..taps.hidden] };
            seen.* = true;
        }
        return .{ .window = window, .block = block, .views = views };
    }
    fn deinit(self: *TapState, a: Allocator) void {
        self.window.deinit();
        self.block.deinit();
        a.free(self.views);
    }
};

pub const Engine = struct {
    arena: std.heap.ArenaAllocator,
    lanes: []Lane,
    graph: forward.Graph,
    synthetic: bool,
    model: ?*checkpoint.Model = null,
    acceleration: ?*accel.Context = null,
    runner: ?draft.StageRunner = null,
    proposer: ?dspark.HeadProposer = null,

    pub fn fromFixture(a: Allocator, n: usize, context: usize, speculative: bool) !*Engine {
        var owned = std.heap.ArenaAllocator.init(a);
        errdefer owned.deinit();
        const graph = try fixture.syntheticGraph(owned.allocator(), context);
        const weights = if (speculative) try fixture.syntheticDraft(owned.allocator(), graph) else null;
        return try init(a, owned, graph, n, context, .f32, true, weights);
    }

    pub fn open(io: std.Io, a: Allocator, root: []const u8, hple_dir: ?[]const u8, n: usize, context: usize, speculative: bool) !*Engine {
        const model = try checkpoint.Model.open(io, a, root, hple_dir);
        errdefer model.close();
        const weights = if (speculative) try model.loadDraft(io, root) else null;
        const engine = try init(a, std.heap.ArenaAllocator.init(a), model.graph, n, context, .bf16_attention_quantized, false, weights);
        engine.model = model;
        return engine;
    }

    /// Transfer the weights arena only on success. Other immutable weight
    /// resources, such as a mmap checkpoint, must outlive the Engine.
    fn init(gpa: Allocator, owned: std.heap.ArenaAllocator, graph: forward.Graph, n: usize, context: usize, precision: forward.Precision, synthetic: bool, draft_weights: ?draft.Weights) !*Engine {
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{ .arena = owned, .lanes = undefined, .graph = graph, .synthetic = synthetic };
        errdefer if (self.runner) |*runner| runner.deinit();
        if (draft_weights) |w| {
            self.runner = try draft.StageRunner.init(gpa, graph.config, w.head.cfg, w.stages, precision);
            self.proposer = try self.runner.?.bind(.{ .allocator = gpa, .head = w.head, .shared_embedding = w.shared_embedding, .shared_head = w.shared_head, .project = w.project });
        }
        // ArenaAllocator is a movable handle, but allocations performed via a
        // copied handle may change its linked-list head. Return it to the
        // caller on error by using a separate arena for the per-lane buffers.
        const lanes = try gpa.alloc(Lane, n);
        errdefer gpa.free(lanes);
        var ready: usize = 0;
        errdefer for (lanes[0..ready]) |*lane| deinitLane(gpa, lane);
        for (lanes) |*lane| {
            var state = try graph.newState(gpa, context, precision);
            errdefer state.deinit();
            const logits = try gpa.alloc(f32, graph.config.vocab_size);
            errdefer gpa.free(logits);
            const hidden = try gpa.alloc(f32, graph.config.hidden_size);
            errdefer gpa.free(hidden);
            const tap_state = if (draft_weights) |w| try TapState.init(gpa, w.head.cfg.taps) else null;
            lane.* = .{ .state = state, .logits = logits, .hidden = hidden, .taps = tap_state };
            ready += 1;
        }
        self.lanes = lanes;
        return self;
    }

    pub fn deinit(self: *Engine, a: Allocator) void {
        for (self.lanes) |*lane| deinitLane(a, lane);
        a.free(self.lanes);
        if (self.runner) |*r| r.deinit();
        if (self.acceleration) |ctx| ctx.deinit();
        if (self.model) |m| m.close();
        self.arena.deinit();
        a.destroy(self);
    }

    /// Bind the native attention and graph executors together. No live lane
    /// is switched until the backend and its resident-weight plan are valid.
    pub fn enableAttention(self: *Engine, a: Allocator, kind: accel.Kind) !void {
        std.debug.assert(self.acceleration == null);
        const head = if (self.runner) |r| r.head_config else null;
        const draft_rows = if (head) |h| h.block_size else 0;
        const draft_width = if (head) |h| @max(try h.taps.width(), h.taps.hidden + h.markov_rank) else 0;
        const ctx = try accel.Context.initWithDraft(a, self.graph.config, self.lanes[0].state.capacity, kind, draft_rows);
        errdefer ctx.deinit();
        try ctx.enableCompute(self.graph.config, draft_width);
        if (self.model != null) try ctx.compute_ops.?.checkCapacity(
            self.graph,
            if (self.runner) |r| r.stages else &.{},
            if (self.proposer) |p| p.head else null,
        );
        self.acceleration = ctx;
        const executor = ctx.graphExecutor();
        for (self.lanes) |*lane| {
            lane.state.setAttentionExecutor(ctx.executor());
            lane.state.setExecutor(executor);
        }
        if (self.runner) |*runner| {
            runner.executor = executor;
            runner.attention_executor = ctx.executor();
        }
        if (self.proposer) |*proposer| proposer.executor = ctx.draftExecutor();
    }

    pub fn reset(self: *Engine, lane: usize) void {
        const slot = &self.lanes[lane];
        slot.state.reset();
        if (slot.taps) |*state| state.window.reset();
    }

    pub fn prefill(self: *Engine, lane: usize, ids: []const u32, output: Output) !void {
        if (ids.len == 0) return error.EmptyPrompt;
        if (ids.len > 1) {
            const prefix = ids[0 .. ids.len - 1];
            if (self.proposer != null) {
                for (prefix) |id| try self.step(lane, id, .none);
            } else try self.lanes[lane].state.forward(prefix, .{});
        }
        try self.step(lane, ids[ids.len - 1], output);
    }

    pub fn propose(self: *Engine, lane: usize, anchor: u32, budget: usize) !CandidateTree {
        const proposer = if (self.proposer) |*p| p else return .{};
        const slot = &self.lanes[lane];
        if (budget < 2 or slot.state.capacity - slot.state.position < proposer.head.cfg.block_size or
            !self.runner.?.supportsAnchor(slot.state.position)) return .{};
        const plan = try cascade.Plan.fromWindow(&slot.taps.?.window, slot.state.position, anchor, proposer.proposer(), self.graph.config.vocab_size, if (self.synthetic) null else proposer.head.cfg.eos, budget);
        return plan.candidateTree();
    }

    pub fn prefillImage(self: *Engine, lane: usize, ids: []const u32, start: usize, features: []const f32, output: Output) !void {
        const hidden = self.graph.config.hidden_size;
        if (features.len == 0 or features.len % hidden != 0 or start >= ids.len or features.len / hidden > ids.len - start) return error.InvalidVisionFeatureShape;
        const end = start + features.len / hidden;
        for (ids, 0..) |token, i| {
            const visuals = if (i >= start and i < end) features[(i - start) * hidden ..][0..hidden] else null;
            try self.stepInternal(lane, token, if (i + 1 == ids.len) output else .none, visuals);
        }
    }

    pub fn step(self: *Engine, lane: usize, id: u32, output: Output) !void {
        try self.stepInternal(lane, id, output, null);
    }

    fn stepInternal(self: *Engine, lane: usize, id: u32, output: Output, embed_override: ?[]const f32) !void {
        const slot = &self.lanes[lane];
        const produces_logits = output == .greedy or output == .logits;
        const position = slot.state.position;
        const dest: forward.Output = .{
            .hidden = if (output == .hidden) slot.hidden else null,
            .logits = if (produces_logits) slot.logits else null,
            .greedy = if (output == .greedy) .{
                .ids = &slot.greedy,
                .first = if (self.synthetic) 32 else 0,
                .end = if (self.synthetic) 127 else @intCast(self.graph.config.vocab_size),
                .exclude = self.graph.config.image_token_id,
            } else null,
            .taps = if (slot.taps) |taps| taps.views else &.{},
        };
        if (embed_override) |row| try slot.state.stepImage(id, row, dest) else try slot.state.step(id, dest);
        if (slot.taps) |*taps| {
            taps.block.start = position;
            try taps.window.appendAccepted(&taps.block, 1);
        }
        if (produces_logits) {
            if (self.graph.config.image_token_id) |id_| slot.logits[id_] = -std.math.inf(f32);
        }
        if (produces_logits and self.synthetic) {
            // Make the tiny byte vocabulary stream readable ASCII, not raw
            // control bytes. Every published token still comes from logits.
            @memset(slot.logits[0..32], -std.math.inf(f32));
            @memset(slot.logits[127..], -std.math.inf(f32));
        }
    }

    fn deinitLane(a: Allocator, lane: *Lane) void {
        lane.state.deinit();
        if (lane.taps) |*taps| taps.deinit(a);
        a.free(lane.logits);
        a.free(lane.hidden);
    }
};
