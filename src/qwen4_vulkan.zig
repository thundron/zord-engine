//! Nano-EXL3 text inference on Vulkan. Transformer commands operate on
//! resident buffers; immutable weights are shared by all sequence lanes.
const std = @import("std");
const vk = @import("vulkan.zig");
const safetensors = @import("safetensors.zig");
const Config = @import("qwen4_config.zig").Config;
const Hple = @import("hple.zig").Hple;
const speculative = @import("speculative.zig");
const Allocator = std.mem.Allocator;
const File = safetensors.File;
const DType = safetensors.DType;
const Id = u64;

pub const Output = @import("inference_types.zig").Output;
const hidden = 2048;
pub const hidden_size = hidden;
const vocab = 248_320;
const streams = 4;
const hc_width = streams * hidden;
const hc_rank = 256;
const layers = 40;
const experts = 256;
const top_k = 8;
const intermediate = 512;
const key_heads = 16;
const value_heads = 32;
const gdn_dim = 128;
const gdn_out = value_heads * gdn_dim;
const gdn_qkv = 2 * key_heads * gdn_dim + gdn_out;
const taps = 4;
const q_heads = 16;
const kv_heads = 2;
const head_dim = 256;
const q_width = q_heads * head_dim;
const kv_width = kv_heads * head_dim;
const rotary = 64;
const theta = 10_000_000.0;
const ple_layer = 1;
const ple_dilation = 3;
const eps: f32 = 1e-6;
const bf16 = 1; // SPIR-V activation rounding mode (resident activations use FP32 words)
const layer_prefix = "model.language_model.layers";
const final_hc = "model.language_model.hyper_connection_mixer";

pub fn validateConfig(c: *const Config) !void {
    if (c.hidden_size != hidden or c.vocab_size != vocab or c.eos_token_id != 248_044 or
        c.num_hidden_layers != layers or c.layer_types.len != layers or c.hc_count != streams or
        c.hc_lowrank != hc_rank or @as(f32, @floatCast(c.rms_norm_eps)) != eps or c.attention_bias or c.tie_word_embeddings or
        c.linear_num_key_heads != key_heads or c.linear_num_value_heads != value_heads or
        c.linear_key_head_dim != gdn_dim or c.linear_value_head_dim != gdn_dim or c.linear_conv_kernel_dim != taps or
        c.num_attention_heads != q_heads or c.num_key_value_heads != kv_heads or c.head_dim != head_dim or
        c.partial_rotary_factor != 0.25 or c.rope_theta != theta or c.num_experts != experts or
        c.num_experts_per_tok != top_k or c.moe_intermediate_size != intermediate or c.shared_expert_intermediate_size != intermediate or
        !c.norm_topk_prob or c.ple_layer_index != ple_layer or c.ple_embed_dim != hidden or
        c.ple_conv_kernel_size != taps or c.ngram_size != ple_dilation or c.ple_row_dim != 128 or
        c.heads_per_ngram != 8 or c.ngram_vocab_size_base != 10_000_000)
        return error.VulkanUnsupportedCheckpoint;
    for (c.layer_types, 0..) |kind, i| {
        if ((kind == .full_attention) != isQsa(i)) return error.VulkanUnsupportedCheckpoint;
    }
}

fn isQsa(i: usize) bool {
    return i % 4 == 3;
}

pub const QsaBindings = struct {
    qg: Id,
    key: Id,
    value: Id,
    norms: Id,
    phase: Id,
    q_rot: Id,
    k_cache: Id,
    v_cache: Id,
    out: Id,
};

/// Qwen4 Nano's actual post-projection QSA graph; bindings are resident FP32
/// words with BF16 rounding at the model's activation boundaries.
pub fn recordQsa(state: anytype, b: QsaBindings, position: u32) !void {
    try state.batchQwenNanoQsaPrepare(.{ b.qg, b.key, b.value, b.norms, b.phase, b.q_rot, b.k_cache, b.v_cache }, position);
    try state.batchBarrier();
    try state.batchQwenNanoQsaDecode(.{ b.q_rot, b.k_cache, b.v_cache, b.qg, b.out, b.phase }, position);
    try state.batchBarrier();
}

const Projection = struct { trellis: Id, suh: Id, svh: Id, scales: Id, k: u32, n: u32, rate: u32 };
const Hc = struct { norm: Id, down: Id, up: Id, inject: bool };
const Gdn = struct { qkv: Projection, z: Projection, out: Projection, a: Id, b: Id, conv: Id, params: Id, norm: Id, tail: [2]Id, recurrent: Id };
const Qsa = struct { q: Projection, k: Projection, v: Projection, out: Projection, norms: Id, k_cache: Id, v_cache: Id };
const Ple = struct { key: Id, value: Id, norm_key: Id, norm_query: Id, norm_conv: Id, conv: Id, tail: [2]Id };
const Bank = struct { gate: Id, down: Id, lut: Id };
const Layer = struct {
    attention_hc: Hc,
    attention: union(enum) { gdn: Gdn, qsa: Qsa },
    mlp_hc: Hc,
    router: Id,
    shared_gate: Projection,
    shared_up: Projection,
    shared_down: Projection,
    shared_scalar: Id,
    routed: Bank,
};

// Shape of each resident scratch slot, in FP32 words (or uint IDs).
const scratch_widths = .{
    .h = hc_width,
    .normed = hc_width,
    .hc_normed = hc_width / 2, // packed BF16, private to HC
    .mid = hc_rank,
    .mix = hidden,
    .inject = streams,
    .delta = hidden,
    .raw = gdn_qkv,
    .z = gdn_out,
    .a = value_heads,
    .b = value_heads,
    .gdn_packed = gdn_qkv + 2 * value_heads,
    .k = kv_width,
    .v = kv_width,
    .q_rot = q_width,
    .ctx = q_width,
    .gdn_y = gdn_out,
    .ple_in = hidden,
    .ple_v = hidden,
    .ple_gv = hc_width,
    .ple_nv = hc_width,
    .ple_conv = hc_width,
    .phase = rotary / 2 + 1,
    .r_logits = experts,
    .r_ids = top_k,
    .r_weights = top_k,
    .sh_gate = intermediate,
    .sh_up = intermediate,
    .sh_mid = intermediate,
    .sh_out = hidden,
    .sh_scalar = 1,
    .routed = hidden,
    .winner = 1,
};
const prefill_chunk = 8;
const TokenInput = extern struct {
    embedding: [hc_width]f32,
    ple: [hidden]f32,
    phase: [rotary / 2 + 1]f32, // RoPE angles followed by bitwise uint position
};

const scratch_names = @typeInfo(@TypeOf(scratch_widths)).@"struct".field_names;
const Scratch = @Struct(.auto, null, scratch_names, &@splat(Id), &@splat(.{}));
const PrefillMatrix = struct {
    rows: [prefill_chunk]Scratch = undefined,
    packed_x: Id,
    packed_y: Id,
    bindings: vk.BatchBindings = .{},
};
const ProjectionSlot = enum { mix, raw, z, k, v, ctx, delta, sh_gate, sh_up, sh_mid, sh_out };

pub const ProfileStage = enum {
    hc_norm,
    hc_down,
    hc_up,
    hc_residual,
    gdn_projections,
    gdn_conv,
    gdn_recurrence,
    gdn_out,
    qsa_projections,
    qsa_attention,
    qsa_out,
    moe_router,
    moe_shared,
    moe_routed,
    ple,
    final_mix,
    head,
};

const profile_marks = 40 * (2 * 4 + 3 + 4) + 3;
pub const Profile = struct {
    const stage_count = std.meta.tags(ProfileStage).len;
    timing: vk.BatchTiming,
    gpu_available: bool,
    labels: [profile_marks]ProfileStage = undefined,
    count: usize = 0,
    gpu_ms: [stage_count]f64 = @splat(0),
    occurrences: [stage_count]u32 = @splat(0),
    input_ns: i96 = 0,
    encode_ns: i96 = 0,
    submit_wait_ns: i96 = 0,
    readback_ns: i96 = 0,
    wall_ns: i96 = 0,
    dispatches: u64 = 0,
    submits: u64 = 0,
};

pub const Engine = struct {
    allocator: Allocator,
    gpu: *vk.Device,
    owned: std.ArrayList(Id) = .empty,
    capacity: u32,
    embedding: File,
    entries: *[layers]Layer,
    ple: Ple,
    final_mix: Hc,
    heads: []vk.common.ArgmaxShard,
    score_buffers: []Id,
    results: []f32,
    scratch: Scratch,
    history: []u32,
    position: u32 = 0,
    selected: u32 = 0,
    current_output: Output = .none,
    hidden_state: [hidden]f32 = undefined,
    needs_reset: bool = false,
    active_profile: ?*Profile = null,
    bindings: vk.BatchBindings = .{},
    commands: [3]vk.RecordedBatch = @splat(.{}),
    prefill_input: Id = 0,
    prefill_matrix: ?PrefillMatrix = null,
    owns_model: bool = true,
    other_lanes: []Engine = &.{},
    verification_lanes: []Engine = &.{},

    pub const reports_gpu_seconds = false;

    /// Retain the on-disk BF16 head, or quantize it to group-64 affine Q8/Q6
    /// on the GPU. A failed init does not publish partially loaded weights.
    pub fn init(a: Allocator, gpu: *vk.Device, root: []const u8, config: *const Config, capacity: usize, bits: u8) !Engine {
        if (comptime !vk.enabled) return error.VulkanDisabledAtBuildTime;
        try validateConfig(config);
        if (bits != 16 and bits != 8 and bits != 6) return error.VulkanUnsupportedHeadBits;
        if (capacity == 0 or capacity > config.max_position_embeddings or capacity > 262_144) return error.InvalidContextLength;
        if (!gpu.state.supportsIndexedMoe(true)) return error.VulkanIndexedExl3Unavailable;
        if (capacity * kv_width * @sizeOf(f32) > gpu.state.storageBufferRange()) return error.VulkanContextExceedsStorageRange;
        var self: Engine = .{
            .allocator = a,
            .gpu = gpu,
            .capacity = @intCast(capacity),
            .embedding = try openShard(a, root, "dense.safetensors", null),
            .entries = undefined,
            .ple = undefined,
            .final_mix = undefined,
            .heads = &.{},
            .score_buffers = &.{},
            .results = &.{},
            .scratch = undefined,
            .history = &.{},
        };
        errdefer self.embedding.deinit();
        errdefer self.releaseBuffers();
        self.entries = try a.create([layers]Layer);
        errdefer a.destroy(self.entries);
        self.history = try a.alloc(u32, capacity);
        errdefer a.free(self.history);
        self.results = try a.alloc(f32, vocab);
        errdefer a.free(self.results);

        _ = try typed(&self.embedding, "model.language_model.embed_tokens.weight", .bf16, &.{ vocab, hidden });
        const head = try typed(&self.embedding, "lm_head.weight", .bf16, &.{ vocab, hidden });
        self.final_mix = try self.loadHc(&self.embedding, final_hc, false);
        self.ple = try self.loadPle(&self.embedding);
        self.scratch = try self.allocateScratch(true);
        self.prefill_input = try self.mappedBuffer(prefill_chunk * (@sizeOf(TokenInput) / 4));

        // Bound both VkDescriptorBufferInfo range and staging size. Argmax
        // reduces across shards before the single winner is read back.
        const row_bytes = 2 * hidden;
        const rows_per_shard: usize = @min(8192, @as(usize, gpu.state.storageBufferRange()) / row_bytes);
        if (rows_per_shard == 0) return error.VulkanHeadExceedsStorageRange;
        const shard_count = (vocab - 1) / rows_per_shard + 1;
        self.heads = try a.alloc(vk.common.ArgmaxShard, shard_count);
        errdefer a.free(self.heads);
        self.score_buffers = try a.alloc(Id, shard_count);
        errdefer a.free(self.score_buffers);
        for (self.heads, self.score_buffers, 0..) |*part, *scores, index| {
            const first = index * rows_per_shard;
            const n = @min(rows_per_shard, vocab - first);
            part.* = try self.packHeadShard(head.bytes[first * row_bytes ..][0 .. n * row_bytes], @intCast(n), bits);
            scores.* = try self.mappedBuffer(n);
        }
        for (self.entries, 0..) |*layer, i| layer.* = try self.loadLayer(root, &self.embedding, i);
        errdefer self.bindings.deinit(gpu.state);
        errdefer if (self.prefill_matrix) |*work| work.bindings.deinit(gpu.state);
        try self.preparePrefillMatrix();
        try self.prepareBindings();
        try self.prebindPrefillMatrix();
        errdefer self.releaseCommands();
        try self.prepareCommands();
        return self;
    }

    fn packHeadShard(self: *Engine, raw: []const u8, rows: u32, bits: u8) !vk.common.ArgmaxShard {
        if (bits == 16) return .{
            .weights = try self.upload(raw),
            .scales = 0,
            .biases = 0,
            .out = rows,
            .bits = 0,
            .group = 0,
            .scale_mode = 0,
            .bias_mode = 0,
        };
        const group = vk.common.lm_head_group;
        // Each row has an even number of groups so BF16 metadata planes
        // occupy whole words, even in the final (short) row shard.
        comptime std.debug.assert(hidden % (2 * group) == 0);
        const shape = try vk.common.Qmm.shapePacked(1, rows, hidden, group, bits);
        const part: vk.common.ArgmaxShard = .{
            .weights = try self.buffer(shape.weights_bytes / 4),
            .scales = try self.buffer(shape.meta_bytes / 4),
            .biases = try self.buffer(shape.meta_bytes / 4),
            .out = rows,
            .bits = bits,
            .group = group,
            .scale_mode = 1,
            .bias_mode = 1,
        };
        // Bound the BF16 upload to a single temporary shard. If synchronization
        // fails, State keeps the in-flight allocation until device teardown.
        const source = try self.gpu.upload(raw);
        defer self.gpu.state.freeResident(source) catch {};
        try self.gpu.state.quantizeLmHead(source, hidden, part);
        return part;
    }

    pub fn initBatch(a: Allocator, gpu: *vk.Device, root: []const u8, config: *const Config, capacity: usize, bits: u8, lane_count: usize) !Engine {
        if (lane_count == 0 or lane_count > max_lanes) return error.InvalidBatchSize;
        var self = try init(a, gpu, root, config, capacity, bits);
        errdefer self.deinit();
        if (lane_count == 1) return self;
        self.other_lanes = try self.createLanes(lane_count - 1);
        return self;
    }

    pub const max_lanes = 16;

    fn createLanes(self: *const Engine, count: usize) ![]Engine {
        const lanes = try self.allocator.alloc(Engine, count);
        errdefer self.allocator.free(lanes);
        var made: usize = 0;
        errdefer for (lanes[0..made]) |*lane| lane.deinit();
        for (lanes) |*lane| {
            lane.* = try self.forkLane();
            made += 1;
        }
        return lanes;
    }

    pub fn prepareSpeculation(self: *Engine) !void {
        if (!self.owns_model or self.other_lanes.len != 0) return error.UnsupportedSpeculativeBackend;
        if (self.verification_lanes.len == 0) self.verification_lanes = try self.createLanes(speculative.max_nodes);
    }

    fn forkLane(self: *const Engine) !Engine {
        const a = self.allocator;
        const entries = try a.create([layers]Layer);
        var lane: Engine = .{
            .allocator = a,
            .gpu = self.gpu,
            .capacity = self.capacity,
            .embedding = self.embedding,
            .entries = entries,
            .ple = self.ple,
            .final_mix = self.final_mix,
            .heads = self.heads,
            .score_buffers = &.{},
            .results = &.{},
            .scratch = undefined,
            .history = &.{},
            .prefill_input = self.prefill_input,
            .owns_model = false,
        };
        errdefer lane.deinit();
        entries.* = self.entries.*;
        lane.history = try a.alloc(u32, self.capacity);
        lane.results = try a.alloc(f32, vocab);
        lane.score_buffers = try a.alloc(Id, lane.heads.len);
        for (lane.heads, lane.score_buffers) |part, *scores| scores.* = try lane.mappedBuffer(part.out);
        lane.scratch = try lane.allocateScratch(true);
        lane.ple.tail = .{ try lane.buffer(hc_width * (taps - 1) * ple_dilation), try lane.buffer(hc_width * (taps - 1) * ple_dilation) };
        for (lane.entries) |*entry| switch (entry.attention) {
            .gdn => |*g| {
                g.tail = .{ try lane.buffer(gdn_qkv * (taps - 1)), try lane.buffer(gdn_qkv * (taps - 1)) };
                g.recurrent = try lane.buffer(gdn_out * gdn_dim);
            },
            .qsa => |*q| {
                q.k_cache = try lane.buffer(@as(usize, lane.capacity) * kv_width);
                q.v_cache = try lane.buffer(@as(usize, lane.capacity) * kv_width);
            },
        };
        try lane.prepareBindings();
        return lane;
    }

    fn allocateScratch(self: *Engine, mapped_io: bool) !Scratch {
        var scratch: Scratch = undefined;
        inline for (scratch_names) |name| {
            const host = comptime std.mem.eql(u8, name, "h") or std.mem.eql(u8, name, "ple_in") or
                std.mem.eql(u8, name, "phase") or std.mem.eql(u8, name, "mix") or std.mem.eql(u8, name, "winner");
            @field(scratch, name) = if (host and mapped_io) try self.mappedBuffer(@field(scratch_widths, name)) else try self.buffer(@field(scratch_widths, name));
        }
        return scratch;
    }

    pub fn deinit(self: *Engine) void {
        self.releaseCommands();
        for (self.verification_lanes) |*lane| lane.deinit();
        self.allocator.free(self.verification_lanes);
        for (self.other_lanes) |*lane| lane.deinit();
        self.allocator.free(self.other_lanes);
        self.bindings.deinit(self.gpu.state);
        if (self.prefill_matrix) |*work| work.bindings.deinit(self.gpu.state);
        self.releaseBuffers();
        self.allocator.free(self.score_buffers);
        self.allocator.free(self.history);
        self.allocator.free(self.results);
        self.allocator.destroy(self.entries);
        if (self.owns_model) {
            self.allocator.free(self.heads);
            self.embedding.deinit();
        }
        self.* = undefined;
    }

    fn releaseCommands(self: *Engine) void {
        for (&self.commands) |*cmd| cmd.deinit(self.gpu.state);
    }

    fn releaseBuffers(self: *Engine) void {
        // If a submission could not be synchronized, State retains ownership
        // until device teardown. Never force release of in-flight buffers.
        for (self.owned.items) |id| self.gpu.state.freeResident(id) catch break;
        self.owned.deinit(self.allocator);
    }

    fn upload(self: *Engine, bytes: []const u8) !Id {
        try self.owned.ensureUnusedCapacity(self.allocator, 1);
        const id = try self.gpu.upload(bytes);
        self.owned.appendAssumeCapacity(id);
        return id;
    }

    fn buffer(self: *Engine, words: usize) !Id {
        try self.owned.ensureUnusedCapacity(self.allocator, 1);
        const id = try self.gpu.allocateUninitialized(words * @sizeOf(f32));
        self.owned.appendAssumeCapacity(id);
        return id;
    }

    fn mappedBuffer(self: *Engine, words: usize) !Id {
        try self.owned.ensureUnusedCapacity(self.allocator, 1);
        const id = try self.gpu.allocateMapped(words * @sizeOf(f32));
        self.owned.appendAssumeCapacity(id);
        return id;
    }

    pub fn reset(self: *Engine) void {
        self.resetSequence();
        for (self.other_lanes) |*lane| lane.resetSequence();
    }

    fn resetSequence(self: *Engine) void {
        // Position 0 clears GDN state in-command and ignores convolution
        // history. QSA writes index 0 and sees only the live causal prefix.
        self.position = 0;
        self.current_output = .none;
        self.needs_reset = false;
    }

    pub fn sequence(self: *Engine, index: usize) !*Engine {
        if (index == 0) return self;
        if (index > self.other_lanes.len) return error.InvalidLane;
        return &self.other_lanes[index - 1];
    }

    pub fn resetLane(self: *Engine, index: usize) !void {
        (try self.sequence(index)).resetSequence();
    }

    pub fn winner(self: *const Engine) u32 {
        std.debug.assert(self.current_output == .greedy or self.current_output == .logits);
        return self.selected;
    }

    pub fn logits(self: *const Engine) []const f32 {
        std.debug.assert(self.current_output == .logits);
        return self.results;
    }

    /// Completed LM-head input (after final HC RMSNorm and stream collapse),
    /// with the resident BF16-rounded FP32 values copied back to the host.
    /// Null after reset or a .none step; use .hidden to omit the head.
    /// Borrowed until the next advance/reset or engine deinit.
    pub fn hiddenState(self: *const Engine) ?[]const f32 {
        return if (!self.needs_reset and self.current_output != .none) &self.hidden_state else null;
    }

    pub fn prefillLane(self: *Engine, hple: *Hple, index: usize, ids: []const u32, output: Output) !void {
        return (try self.sequence(index)).prefill(hple, ids, output);
    }

    pub fn prefill(self: *Engine, hple: *Hple, ids: []const u32, output: Output) !void {
        if (ids.len == 0) return error.EmptyPrompt;
        if (self.needs_reset) return error.VulkanSequenceRequiresReset;
        if (ids.len > self.capacity - self.position) return error.InvalidContextLength;
        for (ids) |id| if (id >= vocab) return error.TokenOutOfRange;
        var first: usize = 0;
        while (first < ids.len) {
            const end = @min(first + prefill_chunk, ids.len);
            try self.prefillSlab(hple, ids[first..end], if (end == ids.len) output else .none);
            first = end;
        }
    }

    fn prefillSlab(self: *Engine, hple: *Hple, ids: []const u32, output: Output) !void {
        if (ids.len == 1) return self.step(hple, ids[0], output);
        const state = self.gpu.state;
        const start = self.position;
        var slab: [prefill_chunk]TokenInput = undefined;
        for (ids, slab[0..ids.len], 0..) |id, *input, i| try self.prepareInput(hple, id, start + @as(u32, @intCast(i)), input);
        const bytes = std.mem.sliceAsBytes(slab[0..ids.len]);
        try state.writeResident(self.prefill_input, bytes.ptr, bytes.len, 0);
        const slab_work = if (ids.len == prefill_chunk) if (self.prefill_matrix) |*work| work else null else null;
        try state.batchBeginBound(if (slab_work) |work| &work.bindings else &self.bindings);
        errdefer {
            state.batchAbort() catch {};
            self.position = start;
            self.current_output = .none;
            self.needs_reset = true;
        }
        if (slab_work) |work| {
            for (work.rows, 0..) |row, i| try self.uploadRow(row, i);
            try self.encodePrefillMatrix(work, false);
            if (output != .none) {
                try state.batchUseBindings(&self.bindings);
                try state.batchCopyResidents(&.{.{ .source = work.rows[prefill_chunk - 1].h, .target = self.scratch.h, .bytes = hc_width * 4 }});
                try self.encodeOutput(output);
            }
            self.position += prefill_chunk;
        } else for (ids, 0..) |_, i| {
            try self.uploadRow(self.scratch, i);
            try self.encode(if (i + 1 == ids.len) output else .none);
            self.position += 1;
        }
        try state.batchSubmit();
        try self.readOutput(output);
        self.current_output = output;
    }

    fn uploadRow(self: *Engine, row: Scratch, index: usize) !void {
        const offset = @sizeOf(TokenInput) * index;
        try self.gpu.state.batchCopyResidents(&.{
            .{ .source = self.prefill_input, .target = row.h, .source_offset = offset + @offsetOf(TokenInput, "embedding"), .bytes = hc_width * 4 },
            .{ .source = self.prefill_input, .target = row.ple_in, .source_offset = offset + @offsetOf(TokenInput, "ple"), .bytes = hidden * 4 },
            .{ .source = self.prefill_input, .target = row.phase, .source_offset = offset + @offsetOf(TokenInput, "phase"), .bytes = (rotary / 2 + 1) * 4 },
        });
    }

    pub fn stepLane(self: *Engine, hple: *Hple, index: usize, token: u32, output: Output) !void {
        return (try self.sequence(index)).step(hple, token, output);
    }

    pub const Advance = @import("inference_types.zig").Advance;

    /// Advance each selected sequence once and publish its result only after
    /// a shared fence. Lanes share model weights, not mutable sequence state.
    pub fn stepActive(self: *Engine, hple: *Hple, rows: []const Advance) !void {
        if (rows.len == 0) return;
        if (rows.len == 1) return self.stepLane(hple, rows[0].lane, rows[0].token, rows[0].output);
        if (rows.len > max_lanes) return error.InvalidBatchSize;
        var seen: std.bit_set.IntegerBitSet(max_lanes) = .empty;
        var targets: [max_lanes]*Engine = undefined;
        for (rows, targets[0..rows.len]) |row, *target| {
            target.* = try self.sequence(row.lane);
            if (seen.isSet(row.lane)) return error.DuplicateLane;
            seen.set(row.lane);
            try target.*.validateStep(row.token);
        }
        for (rows, targets[0..rows.len]) |row, target| try target.writeInputs(hple, row.token);
        const state = self.gpu.state;
        try state.batchBeginBound(&targets[0].bindings);
        errdefer {
            state.batchAbort() catch {};
            for (targets[0..rows.len]) |target| {
                target.current_output = .none;
                target.needs_reset = true;
            }
        }
        for (rows, targets[0..rows.len]) |row, target| {
            try state.batchUseBindings(&target.bindings);
            try state.batchBarrier();
            try target.encode(row.output);
        }
        try state.batchSubmit();
        for (rows, targets[0..rows.len]) |row, target| try target.readOutput(row.output);
        for (rows, targets[0..rows.len]) |row, target| {
            target.current_output = row.output;
            target.position += 1;
        }
    }

    /// Evaluate bounded branches in topological order within one submission.
    /// A branch starts from its parent's resident state, never from a sibling.
    /// The live graph is untouched until the greedy path has been selected.
    pub fn verifyTree(self: *Engine, hple: *Hple, tree: *const speculative.CandidateTree, limit: usize, eos: []const usize) !speculative.Verification {
        if (self.verification_lanes.len == 0) return error.UnsupportedSpeculativeBackend;
        if (self.needs_reset) return error.VulkanSequenceRequiresReset;
        if (self.current_output != .greedy) return error.SpeculativeGreedyOutputRequired;
        if (self.position == self.capacity) return error.InvalidContextLength;
        const anchor = self.selected;
        const bounded = try tree.bounded(anchor, @min(limit, self.capacity - self.position), eos);
        if (bounded.count < 2) return error.NoSpeculativeCandidates;
        for (bounded.nodes()) |node| if (node.token >= vocab) return error.TokenOutOfRange;
        const work = self.verification_lanes[0..bounded.count];
        for (bounded.nodes(), work) |node, *dst| {
            const src = if (node.parent) |parent| &work[parent] else self;
            const pos = if (node.parent != null) src.position + 1 else self.position;
            dst.position = pos;
            const first = pos -| (ple_dilation - 1);
            @memcpy(dst.history[first..pos], src.history[first..pos]);
            try dst.writeInputs(hple, node.token);
        }
        const state = self.gpu.state;
        try state.batchBeginBound(&work[0].bindings);
        errdefer state.batchAbort() catch {};
        for (bounded.nodes(), work) |node, *dst| {
            const src = if (node.parent) |parent| &work[parent] else self;
            try state.batchUseBindings(&dst.bindings);
            try dst.copyPrefixFrom(src);
            try dst.encode(.greedy);
        }
        try state.batchSubmit();

        var predictions: [speculative.max_nodes]u32 = undefined;
        for (work, predictions[0..work.len]) |*dst, *prediction| {
            try state.download(dst.scratch.winner, std.mem.asBytes(prediction).ptr, @sizeOf(u32));
            if (prediction.* >= vocab) return error.InvalidLogits;
        }
        const choice = try bounded.greedy(anchor, predictions[0..work.len], eos);
        const path = choice.path.nodes();
        const retained = &work[path[path.len - 1]];
        try state.download(retained.scratch.mix, std.mem.asBytes(&self.hidden_state).ptr, @sizeOf(@TypeOf(self.hidden_state)));
        self.adoptSequence(retained, choice.next);
        var result: speculative.Verification = .{ .retained = path.len, .processed = work.len, .next = choice.next };
        for (path, result.tokens[0..path.len]) |index, *token| token.* = bounded.nodes()[index].token;
        return result;
    }

    fn copyPrefixFrom(self: *Engine, src: *const Engine) !void {
        const state = self.gpu.state;
        if (self.position == 0) return state.batchBarrier();
        var copies: [2 * layers + 1]@TypeOf(state.*).ResidentCopy = undefined;
        const tail = 1 - self.position % 2;
        copies[0] = .{ .source = src.ple.tail[tail], .target = self.ple.tail[tail], .bytes = hc_width * (taps - 1) * ple_dilation * 4 };
        var i: usize = 1;
        for (src.entries, self.entries) |before, after| {
            switch (after.attention) {
                .gdn => |g| {
                    const prev = before.attention.gdn;
                    copies[i] = .{ .source = prev.recurrent, .target = g.recurrent, .bytes = gdn_out * gdn_dim * 4 };
                    copies[i + 1] = .{ .source = prev.tail[tail], .target = g.tail[tail], .bytes = gdn_qkv * (taps - 1) * 4 };
                },
                .qsa => |q| {
                    const prev = before.attention.qsa;
                    const bytes = @as(usize, self.position) * kv_width * 4;
                    copies[i] = .{ .source = prev.k_cache, .target = q.k_cache, .bytes = bytes };
                    copies[i + 1] = .{ .source = prev.v_cache, .target = q.v_cache, .bytes = bytes };
                },
            }
            i += 2;
        }
        try state.batchCopyResidents(&copies);
    }

    fn adoptSequence(self: *Engine, accepted: *Engine, next: u32) void {
        // All buffer owners stay alive. Switch the live graph, including its
        // pre-bound sets, without copying or walking the accepted KV prefix.
        std.mem.swap(*[layers]Layer, &self.entries, &accepted.entries);
        std.mem.swap(Scratch, &self.scratch, &accepted.scratch);
        std.mem.swap(vk.BatchBindings, &self.bindings, &accepted.bindings);
        std.mem.swap([3]vk.RecordedBatch, &self.commands, &accepted.commands);
        std.mem.swap(?PrefillMatrix, &self.prefill_matrix, &accepted.prefill_matrix);
        std.mem.swap([]Id, &self.score_buffers, &accepted.score_buffers);
        std.mem.swap([]u32, &self.history, &accepted.history);
        std.mem.swap([2]Id, &self.ple.tail, &accepted.ple.tail);
        self.position = accepted.position + 1;
        self.current_output = .greedy;
        self.selected = next;
    }

    fn preparePrefillMatrix(self: *Engine) !void {
        if (self.capacity < prefill_chunk) return;
        const state = self.gpu.state;
        self.prefill_matrix = .{
            .packed_x = try self.buffer(prefill_chunk * q_width),
            .packed_y = try self.buffer(prefill_chunk * 2 * q_width),
        };
        const work = &self.prefill_matrix.?;
        for (&work.rows) |*row| row.* = try self.allocateScratch(false);
        try state.batchBeginProbe();
        {
            errdefer state.batchAbort() catch {};
            try self.encodePrefillMatrix(work, true);
            try state.batchAbort();
        }
    }

    fn prebindPrefillMatrix(self: *Engine) !void {
        const work = if (self.prefill_matrix) |*slab_work| slab_work else return;
        const state = self.gpu.state;
        defer self.position = 0;
        for (0..3) |pos| {
            self.position = @intCast(pos);
            try state.batchBeginBound(&work.bindings);
            errdefer state.batchAbort() catch {};
            try self.encodePrefillMatrix(work, true);
            try state.batchAbort();
        }
        work.bindings.sealed = true;
    }

    fn prepareBindings(self: *Engine) !void {
        const state = self.gpu.state;
        // Provision scratch before any descriptor retains a buffer handle.
        try state.batchBeginProbe();
        {
            errdefer state.batchAbort() catch {};
            try self.encode(.greedy);
            try state.batchAbort();
        }
        // Position zero clears recurrence; later positions alternate tail buffers.
        // Position-dependent caches bind their full allocation and use push constants.
        defer self.position = 0;
        for (0..@min(self.capacity, 3)) |position| {
            self.position = @intCast(position);
            try state.batchBeginBound(&self.bindings);
            errdefer state.batchAbort() catch {};
            try self.encode(.greedy);
            try state.batchAbort();
        }
        try state.batchBeginBound(&self.bindings);
        errdefer state.batchAbort() catch {};
        try self.encode(.logits);
        try state.batchAbort();
        self.bindings.sealed = true;
    }

    fn recordGreedy(self: *Engine) !void {
        try self.encode(.greedy);
    }

    fn prepareCommands(self: *Engine) !void {
        // Only recurrence reset and convolution-tail parity affect the
        // command graph. Attention reads position from the mapped phase slot.
        defer self.position = 0;
        for (self.commands[0..@min(self.capacity, 3)], 0..) |*cmd, pos| {
            self.position = @intCast(pos);
            cmd.* = try self.gpu.state.recordBound(&self.bindings, self, recordGreedy);
        }
    }

    pub fn profileStep(self: *Engine, io: std.Io, hple: *Hple, token: u32) !Profile {
        const state = self.gpu.state;
        var report: Profile = .{ .timing = .{ .io = io }, .gpu_available = try state.prepareTimestamps(profile_marks + 1) };
        self.active_profile = &report;
        state.batch_timing = &report.timing;
        defer {
            self.active_profile = null;
            state.batch_timing = null;
        }
        const start = std.Io.Clock.Timestamp.now(io, .awake);
        const submits = state.total_submits;
        const dispatches = state.total_batched_dispatches;
        try self.step(hple, token, .greedy);
        report.wall_ns = start.untilNow(io).raw.toNanoseconds();
        report.dispatches = state.total_batched_dispatches - dispatches;
        report.submits = state.total_submits - submits;
        if (report.gpu_available) {
            var ticks: [profile_marks + 1]u64 = undefined;
            var durations: [profile_marks]f64 = undefined;
            try state.timestampIntervals(ticks[0 .. report.count + 1], durations[0..report.count]);
            for (report.labels[0..report.count], durations[0..report.count]) |stage, ms|
                report.gpu_ms[@backingInt(stage)] += ms;
        }
        return report;
    }

    fn mark(self: *Engine, stage: ProfileStage) !void {
        if (self.active_profile) |report| {
            report.occurrences[@backingInt(stage)] += 1;
            if (report.gpu_available) {
                try self.gpu.state.markTimestamp();
                report.labels[report.count] = stage;
                report.count += 1;
            }
        }
    }

    fn validateStep(self: *const Engine, token: u32) !void {
        if (self.needs_reset) return error.VulkanSequenceRequiresReset;
        if (self.position >= self.capacity) return error.InvalidContextLength;
        if (token >= vocab) return error.TokenOutOfRange;
    }

    fn prepareInput(self: *Engine, hple: *Hple, token: u32, pos: u32, input: *TokenInput) !void {
        self.history[pos] = token;
        const embedding = try self.embedding.get("model.language_model.embed_tokens.weight");
        const h = &input.embedding;
        for (h[0..hidden], 0..) |*v, col| v.* = bf16At(embedding.bytes, @as(usize, token) * hidden + col);
        for (1..streams) |i| @memcpy(h[i * hidden ..][0..hidden], h[0..hidden]);
        if (hple.outputWidth() != hidden) return error.InvalidHpleOutputWidth;
        // Only the current token and two preceding tokens contribute to HPLE.
        try hple.lookup(self.history[pos -| (ple_dilation - 1)..][0..@min(pos + 1, ple_dilation)], &input.ple);
        for (&input.ple) |*value| {
            if (!std.math.isFinite(value.*)) continue;
            const bits: u32 = @bitCast(value.*);
            value.* = @bitCast((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
        }
        for (input.phase[0 .. rotary / 2], 0..) |*angle, i| {
            const frequency: f32 = @floatCast(std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / rotary));
            angle.* = @as(f32, @floatFromInt(pos)) * frequency;
        }
        input.phase[rotary / 2] = @bitCast(pos);
    }

    fn writeInputs(self: *Engine, hple: *Hple, token: u32) !void {
        var input: TokenInput = undefined;
        try self.prepareInput(hple, token, self.position, &input);
        const state = self.gpu.state;
        try state.writeResident(self.scratch.h, std.mem.asBytes(&input.embedding).ptr, @sizeOf(@TypeOf(input.embedding)), 0);
        try state.writeResident(self.scratch.ple_in, std.mem.asBytes(&input.ple).ptr, @sizeOf(@TypeOf(input.ple)), 0);
        try state.writeResident(self.scratch.phase, std.mem.asBytes(&input.phase).ptr, @sizeOf(@TypeOf(input.phase)), 0);
    }

    pub fn step(self: *Engine, hple: *Hple, token: u32, output: Output) !void {
        try self.validateStep(token);
        const state = self.gpu.state;
        const prof = self.active_profile;
        const io = if (prof) |p| p.timing.io else undefined;
        const start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        self.current_output = .none;
        try self.writeInputs(hple, token);
        const variant = if (self.position == 0) 0 else 2 - self.position % 2;
        const command = self.commands[variant];
        if (prof == null and output == .greedy and command.command != null) {
            errdefer self.needs_reset = true;
            try state.submitRecorded(command);
            try self.readOutput(output);
            self.position += 1;
            self.current_output = output;
            return;
        }
        if (prof) |p| p.input_ns = start.untilNow(io).raw.toNanoseconds();
        const encode_start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        try state.batchBeginBound(&self.bindings);
        errdefer {
            state.batchAbort() catch {};
            // Errors after submit may have advanced some GPU state. Require
            // reset rather than allowing a retry against a corrupted prefix.
            self.needs_reset = true;
        }
        if (prof) |p| if (p.gpu_available) try state.beginTimestamps();
        try self.encode(output);
        const submit_start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        if (prof) |p| p.encode_ns = encode_start.durationTo(submit_start).raw.toNanoseconds();
        try state.batchSubmit();
        if (prof) |p| p.submit_wait_ns = submit_start.untilNow(io).raw.toNanoseconds();
        const readback_start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        try self.readOutput(output);
        self.position += 1;
        self.current_output = output;
        if (prof) |p| p.readback_ns = readback_start.untilNow(io).raw.toNanoseconds();
    }

    fn encode(self: *Engine, output: Output) !void {
        for (self.entries, 0..) |*layer, i| {
            if (i == ple_layer) {
                try self.encodePle();
                try self.mark(.ple);
            }
            try self.encodeHc(layer.attention_hc, true);
            switch (layer.attention) {
                .gdn => |g| try self.encodeGdn(g),
                .qsa => |q| try self.encodeQsa(q),
            }
            try self.residual();
            try self.mark(.hc_residual);
            try self.encodeHc(layer.mlp_hc, true);
            try self.encodeMoe(layer);
            try self.residual();
            try self.mark(.hc_residual);
        }
        try self.encodeOutput(output);
    }

    fn encodeOutput(self: *Engine, output: Output) !void {
        const s = &self.scratch;
        const state = self.gpu.state;
        if (output != .none) {
            try self.encodeHc(self.final_mix, false);
            try self.mark(.final_mix);
            if (output == .greedy) {
                try state.batchLmHeadArgmax(s.mix, s.winner, hidden, bf16, self.heads);
            } else if (output == .logits) {
                for (self.heads, self.score_buffers) |part, scores| {
                    try state.batchLmHeadLogits(s.mix, scores, hidden, bf16, part);
                }
            }
            if (output != .hidden) try self.mark(.head);
        }
    }

    fn projectRows(self: *Engine, work: *const PrefillMatrix, projection: Projection, comptime input: ProjectionSlot, comptime output: ProjectionSlot) !void {
        const state = self.gpu.state;
        var gather: [prefill_chunk]@TypeOf(state.*).ResidentCopy = undefined;
        var scatter: [prefill_chunk]@TypeOf(state.*).ResidentCopy = undefined;
        const k_bytes = @as(usize, projection.k) * 4;
        const n_bytes = @as(usize, projection.n) * 4;
        for (work.rows, &gather, &scatter, 0..) |row, *load, *store, i| {
            load.* = .{ .source = @field(row, @tagName(input)), .target = work.packed_x, .target_offset = i * k_bytes, .bytes = k_bytes };
            store.* = .{ .source = work.packed_y, .target = @field(row, @tagName(output)), .source_offset = i * n_bytes, .bytes = n_bytes };
        }
        try state.batchCopyResidents(&gather);
        try state.batchExl3(.{ work.packed_x, projection.trellis, projection.suh, projection.svh, projection.scales, 0, work.packed_y }, prefill_chunk, projection.k, projection.n, projection.rate, bf16);
        try state.batchCopyResidents(&scatter);
    }

    fn selectPrefillRow(self: *Engine, row: Scratch, pos: u32, probe: bool) void {
        self.scratch = row;
        // Prebinding needs the reset and parity variants, not a live position.
        self.position = if (probe and pos != 0) 2 - pos % 2 else pos;
    }

    /// Layer-major prompt slabs amortize packed EXL3 attention weights across
    /// rows. Causal attention, convolution and recurrence still advance in
    /// chronological order within each layer.
    fn encodePrefillMatrix(self: *Engine, work: *const PrefillMatrix, probe: bool) !void {
        const start = self.position;
        const saved = self.scratch;
        defer {
            self.position = start;
            self.scratch = saved;
        }
        for (self.entries, 0..) |*layer, l| {
            for (work.rows, 0..) |row, i| {
                self.selectPrefillRow(row, start + @as(u32, @intCast(i)), probe);
                if (l == ple_layer) try self.encodePle();
                try self.encodeHc(layer.attention_hc, false);
            }
            switch (layer.attention) {
                .gdn => |g| {
                    try self.projectRows(work, g.qkv, .mix, .raw);
                    try self.projectRows(work, g.z, .mix, .z);
                    for (work.rows, 0..) |row, i| {
                        self.selectPrefillRow(row, start + @as(u32, @intCast(i)), probe);
                        try self.encodeGdnGates(g);
                        try self.encodeGdnState(g);
                    }
                    try self.projectRows(work, g.out, .ctx, .delta);
                },
                .qsa => |q| {
                    try self.projectRows(work, q.q, .mix, .raw);
                    try self.projectRows(work, q.k, .mix, .k);
                    try self.projectRows(work, q.v, .mix, .v);
                    for (work.rows, 0..) |row, i| {
                        self.selectPrefillRow(row, start + @as(u32, @intCast(i)), probe);
                        try self.encodeQsaState(q);
                    }
                    try self.projectRows(work, q.out, .ctx, .delta);
                },
            }
            for (work.rows, 0..) |row, i| {
                self.selectPrefillRow(row, start + @as(u32, @intCast(i)), probe);
                try self.residual();
                try self.encodeHc(layer.mlp_hc, false);
            }
            try self.projectRows(work, layer.shared_gate, .mix, .sh_gate);
            try self.projectRows(work, layer.shared_up, .mix, .sh_up);
            const state = self.gpu.state;
            for (work.rows) |row| {
                try state.batchGemvRound(row.mix, layer.shared_scalar, row.sh_scalar, 1, hidden, 1, true);
                try state.batchPointwise(row.sh_gate, row.sh_up, row.sh_mid, 3, 1, intermediate, 0, 0, bf16 << 2);
            }
            try self.projectRows(work, layer.shared_down, .sh_mid, .sh_out);
            for (work.rows) |row| {
                try state.batchGemv(row.mix, layer.router, row.r_logits, 1, hidden, experts);
                try state.batchVec(.{ row.sh_out, row.sh_scalar, 0, row.sh_out }, 1, 1, hidden, 1, bf16 | bf16 << 2, 1);
            }
            try self.barrier();
            for (work.rows) |row| try state.batchRouter(.{ row.r_logits, 0, row.r_ids, row.r_weights }, 1, experts, top_k, 0, 1);
            try self.barrier();
            for (work.rows, 0..) |row, i| {
                self.selectPrefillRow(row, start + @as(u32, @intCast(i)), probe);
                try self.encodeRouted(layer.routed);
                try self.residual();
            }
        }
    }

    fn readOutput(self: *Engine, output: Output) !void {
        const s = &self.scratch;
        const state = self.gpu.state;
        if (output != .none) {
            const bytes = std.mem.asBytes(&self.hidden_state);
            try state.download(s.mix, bytes.ptr, bytes.len);
        }
        switch (output) {
            .none, .hidden => {},
            .greedy => {
                try state.download(s.winner, std.mem.asBytes(&self.selected).ptr, @sizeOf(u32));
                if (self.selected >= vocab) return error.InvalidLogits;
            },
            .logits => {
                var offset: usize = 0;
                for (self.heads, self.score_buffers) |part, scores| {
                    const dst = std.mem.sliceAsBytes(self.results[offset..][0..part.out]);
                    try state.download(scores, dst.ptr, dst.len);
                    offset += part.out;
                }
                var best: f32 = -std.math.inf(f32);
                for (self.results, 0..) |value, id| {
                    if (std.math.isFinite(value) and value > best) {
                        best = value;
                        self.selected = @intCast(id);
                    }
                }
                if (!std.math.isFinite(best)) return error.InvalidLogits;
            },
        }
    }

    fn project(self: *Engine, p: Projection, x: Id, out: Id) !void {
        try self.recordProjection(p, x, out);
        try self.barrier();
    }

    fn recordProjection(self: *Engine, p: Projection, x: Id, out: Id) !void {
        try self.gpu.state.batchExl3(.{ x, p.trellis, p.suh, p.svh, p.scales, 0, out }, 1, p.k, p.n, p.rate, bf16);
    }

    fn barrier(self: *Engine) !void {
        try self.gpu.state.batchBarrier();
    }

    fn encodeHc(self: *Engine, w: Hc, profile_blocks: bool) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        try state.batchQwenHcNorm(s.h, w.norm, s.hc_normed);
        try self.barrier();
        if (profile_blocks) try self.mark(.hc_norm);
        try state.batchQwenHcDown(s.hc_normed, w.down, s.mid, s.inject, w.inject);
        try self.barrier();
        if (profile_blocks) try self.mark(.hc_down);
        try state.batchQwenHcUp(s.hc_normed, w.up, s.mid, s.mix);
        try self.barrier();
        if (profile_blocks) try self.mark(.hc_up);
    }

    fn residual(self: *Engine) !void {
        const s = self.scratch;
        try self.gpu.state.batchQwenHcResidual(s.h, s.delta, s.inject);
        try self.barrier();
    }

    // The input projections only share the read-only HC mix and have disjoint
    // outputs. Batch their caller-visible dependency at the first consumer;
    // batchExl3 itself still synchronizes its internal scratch on fallback.
    fn recordAttentionProjection(self: *Engine, p: Projection, out: Id) !void {
        try self.recordProjection(p, self.scratch.mix, out);
    }

    fn encodeGdn(self: *Engine, w: Gdn) !void {
        const s = self.scratch;
        try self.recordAttentionProjection(w.qkv, s.raw);
        try self.recordAttentionProjection(w.z, s.z);
        try self.encodeGdnGates(w);
        try self.mark(.gdn_projections);
        try self.encodeGdnState(w);
        try self.project(w.out, s.ctx, s.delta);
        try self.mark(.gdn_out);
    }

    fn encodeGdnGates(self: *Engine, w: Gdn) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        try state.batchGemv(s.mix, w.a, s.a, 1, hidden, value_heads);
        try state.batchGemv(s.mix, w.b, s.b, 1, hidden, value_heads);
        try self.barrier();
    }

    fn encodeGdnState(self: *Engine, w: Gdn) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        const parity = self.position % 2;
        const reset_step = self.position == 0;
        try state.batchQwenNanoGdnPrepare(.{ s.raw, w.conv, w.tail[1 - parity], w.tail[parity], s.gdn_packed, s.a, s.b, w.params }, reset_step);
        try self.barrier();
        try self.mark(.gdn_conv);
        try state.batchQwenNanoGdnRecur(.{ s.gdn_packed, w.recurrent, s.gdn_y }, reset_step);
        try self.barrier();
        try state.batchQwenNanoGdnRms(.{ s.gdn_y, s.z, w.norm, s.ctx });
        try self.barrier();
        try self.mark(.gdn_recurrence);
    }

    fn encodeQsa(self: *Engine, w: Qsa) !void {
        const s = self.scratch;
        try self.recordAttentionProjection(w.q, s.raw);
        try self.recordAttentionProjection(w.k, s.k);
        try self.recordAttentionProjection(w.v, s.v);
        try self.barrier();
        try self.mark(.qsa_projections);
        try self.encodeQsaState(w);
        try self.project(w.out, s.ctx, s.delta);
        try self.mark(.qsa_out);
    }

    fn encodeQsaState(self: *Engine, w: Qsa) !void {
        const s = self.scratch;
        try recordQsa(self.gpu.state, .{
            .qg = s.raw,
            .key = s.k,
            .value = s.v,
            .norms = w.norms,
            .phase = s.phase,
            .q_rot = s.q_rot,
            .k_cache = w.k_cache,
            .v_cache = w.v_cache,
            .out = s.ctx,
        }, self.position);
        try self.mark(.qsa_attention);
    }

    fn encodePle(self: *Engine) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        const w = self.ple;
        const parity = self.position % 2;
        try state.batchGemvRound(s.ple_in, w.key, s.ple_gv, 1, hidden, hc_width, true);
        try state.batchGemvRound(s.ple_in, w.value, s.ple_v, 1, hidden, hidden, true);
        try state.batchRmsNormRound(s.h, w.norm_query, s.normed, streams, hidden, eps, 1, true, true);
        try self.barrier();
        try state.batchRmsNormRound(s.ple_gv, w.norm_key, s.ple_gv, streams, hidden, eps, 1, true, true);
        try self.barrier();
        try state.batchFeatureMixRound(.{ s.ple_gv, s.normed, s.ple_v, s.ple_nv }, streams, hidden, 1, true);
        try self.barrier();
        try state.batchRmsNormRound(s.ple_nv, w.norm_conv, s.ple_gv, streams, hidden, eps, 1, true, true);
        try self.barrier();
        try state.batchGdnConv(.{ s.ple_gv, w.conv, if (self.position == 0) 0 else w.tail[1 - parity], w.tail[parity], s.ple_conv }, hc_width, taps, bf16, ple_dilation);
        try state.batchVec(.{ s.h, s.ple_nv, 0, s.h }, 0, 1, hc_width, 1, bf16, 0);
        try self.barrier();
        try state.batchVec(.{ s.h, s.ple_conv, 0, s.h }, 0, 1, hc_width, 1, bf16, 0);
        try self.barrier();
    }

    fn encodeMoe(self: *Engine, w: *const Layer) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        try state.batchGemv(s.mix, w.router, s.r_logits, 1, hidden, experts);
        if (self.active_profile != null) {
            // Isolate the router in timestamp runs; ordinary decode overlaps
            // it with the independent shared-expert projections.
            try self.barrier();
            try state.batchRouter(.{ s.r_logits, 0, s.r_ids, s.r_weights }, 1, experts, top_k, 0, 1);
            try self.barrier();
            try self.mark(.moe_router);
        }
        try self.recordProjection(w.shared_gate, s.mix, s.sh_gate);
        try self.recordProjection(w.shared_up, s.mix, s.sh_up);
        try state.batchGemvRound(s.mix, w.shared_scalar, s.sh_scalar, 1, hidden, 1, true);
        try self.barrier();
        if (self.active_profile == null) try state.batchRouter(.{ s.r_logits, 0, s.r_ids, s.r_weights }, 1, experts, top_k, 0, 1);
        try state.batchPointwise(s.sh_gate, s.sh_up, s.sh_mid, 3, 1, intermediate, 0, 0, bf16 << 2);
        try self.barrier();
        try self.project(w.shared_down, s.sh_mid, s.sh_out);
        try state.batchVec(.{ s.sh_out, s.sh_scalar, 0, s.sh_out }, 1, 1, hidden, 1, bf16 | bf16 << 2, 1);
        try self.barrier();
        try self.mark(.moe_shared);
        try self.encodeRouted(w.routed);
    }

    fn encodeRouted(self: *Engine, bank: Bank) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        try state.batchIndexedMoe(.{ s.mix, bank.gate, bank.down, 0, bank.lut, s.r_ids, s.r_weights, s.routed, 0 }, .{
            .in = hidden,
            .out = hidden,
            .intermediate = intermediate,
            .experts = experts,
            .top_k = top_k,
            .flags = 0,
            .modes = bf16 | bf16 << 2 | bf16 << 4 | bf16 << 6 | bf16 << 10,
        }, true);
        try self.barrier();
        try state.batchVec(.{ s.routed, s.sh_out, 0, s.delta }, 0, 1, hidden, 1, bf16, 0);
        try self.barrier();
        try self.mark(.moe_routed);
    }

    fn matrix(self: *Engine, file: *const File, prefix: []const u8, suffix: []const u8, shape: []const usize) !Id {
        return self.upload((try withSuffix(file, prefix, suffix, .bf16, shape)).bytes);
    }

    fn f32Weight(self: *Engine, t: safetensors.Tensor) !Id {
        const dst = try self.allocator.alloc(f32, t.bytes.len / 2);
        defer self.allocator.free(dst);
        for (dst, 0..) |*v, i| v.* = if (t.dtype == .bf16) bf16At(t.bytes, i) else f16At(t.bytes, i);
        return self.upload(std.mem.sliceAsBytes(dst));
    }

    fn loadHc(self: *Engine, file: *const File, stem: []const u8, inject: bool) !Hc {
        const down = try withSuffix(file, stem, ".input_mix_weight_down.weight", .bf16, &.{ hc_rank, hc_width });
        const down_id = if (inject) blk: {
            const gate = try withSuffix(file, stem, ".block_inject_weight.weight", .bf16, &.{ streams, hc_width });
            const combined = try std.mem.concat(self.allocator, u8, &.{ down.bytes, gate.bytes });
            defer self.allocator.free(combined);
            break :blk try self.upload(combined);
        } else try self.upload(down.bytes);
        return .{
            .norm = try self.matrix(file, stem, ".hc_norm.weight", &.{hc_width}),
            .down = down_id,
            .up = try self.matrix(file, stem, ".input_mix_weight_up.weight", &.{ hc_width, hc_rank }),
            .inject = inject,
        };
    }

    fn transposedConv(self: *Engine, file: *const File, stem: []const u8, suffix: []const u8, width: usize) !Id {
        const weight = try withSuffix(file, stem, suffix, .bf16, &.{ width, 1, taps });
        const dst = try self.allocator.alloc(f32, width * taps);
        defer self.allocator.free(dst);
        for (0..taps) |tap| for (0..width) |col| {
            dst[tap * width + col] = bf16At(weight.bytes, col * taps + tap);
        };
        return self.upload(std.mem.sliceAsBytes(dst));
    }

    fn loadPle(self: *Engine, file: *const File) !Ple {
        const stem = std.fmt.comptimePrint(layer_prefix ++ ".{d}.ple", .{ple_layer});
        return .{
            .key = try self.matrix(file, stem, ".key_proj.weight", &.{ hc_width, hidden }),
            .value = try self.matrix(file, stem, ".value_proj.weight", &.{ hidden, hidden }),
            .norm_key = try self.f32Weight(try withSuffix(file, stem, ".norm_key.weight", .bf16, &.{hc_width})),
            .norm_query = try self.f32Weight(try withSuffix(file, stem, ".norm_query.weight", .bf16, &.{hc_width})),
            .norm_conv = try self.f32Weight(try withSuffix(file, stem, ".norm_conv.weight", .bf16, &.{hc_width})),
            .conv = try self.transposedConv(file, stem, ".conv1d.weight", hc_width),
            .tail = .{ try self.buffer(hc_width * (taps - 1) * ple_dilation), try self.buffer(hc_width * (taps - 1) * ple_dilation) },
        };
    }

    fn loadProjection(self: *Engine, file: *const File, layer: usize, comptime stem: []const u8, k: u32, n: u32) !Projection {
        var storage: [128]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&storage, layer_prefix ++ ".{d}." ++ stem, .{layer});
        const p = try readPacked(file, prefix, k, n, false);
        return .{ .trellis = try self.upload(p.trellis), .suh = try self.f32Weight(p.suh), .svh = try self.f32Weight(p.svh), .scales = try self.f32Weight(p.scales), .rate = p.rate, .k = k, .n = n };
    }

    fn loadLayer(self: *Engine, root: []const u8, file: *const File, i: usize) !Layer {
        var storage: [64]u8 = undefined;
        const layer = try std.fmt.bufPrint(&storage, layer_prefix ++ ".{d}", .{i});
        var names: [2][128]u8 = undefined;
        const ahc = try std.fmt.bufPrint(&names[0], "{s}.attn_hyper_connection", .{layer});
        const mhc = try std.fmt.bufPrint(&names[1], "{s}.mlp_hyper_connection", .{layer});
        return .{
            .attention_hc = try self.loadHc(file, ahc, true),
            .attention = if (isQsa(i)) .{ .qsa = .{
                .q = try self.loadProjection(file, i, "self_attn.q_proj", hidden, 2 * q_width),
                .k = try self.loadProjection(file, i, "self_attn.k_proj", hidden, kv_width),
                .v = try self.loadProjection(file, i, "self_attn.v_proj", hidden, kv_width),
                .out = try self.loadProjection(file, i, "self_attn.o_proj", q_width, hidden),
                .norms = try self.loadQsaNorms(file, layer),
                .k_cache = try self.buffer(@as(usize, self.capacity) * kv_width),
                .v_cache = try self.buffer(@as(usize, self.capacity) * kv_width),
            } } else .{ .gdn = .{
                .qkv = try self.loadProjection(file, i, "linear_attn.in_proj_qkv", hidden, gdn_qkv),
                .z = try self.loadProjection(file, i, "linear_attn.in_proj_z", hidden, gdn_out),
                .out = try self.loadProjection(file, i, "linear_attn.out_proj", gdn_out, hidden),
                .a = try self.matrix(file, layer, ".linear_attn.in_proj_a.weight", &.{ value_heads, hidden }),
                .b = try self.matrix(file, layer, ".linear_attn.in_proj_b.weight", &.{ value_heads, hidden }),
                .conv = try self.transposedConv(file, layer, ".linear_attn.conv1d.weight", gdn_qkv),
                .params = try self.gdnParams(file, layer),
                .norm = try self.f32Weight(try withSuffix(file, layer, ".linear_attn.norm.weight", .bf16, &.{gdn_dim})),
                .tail = .{ try self.buffer(gdn_qkv * (taps - 1)), try self.buffer(gdn_qkv * (taps - 1)) },
                .recurrent = try self.buffer(gdn_out * gdn_dim),
            } },
            .mlp_hc = try self.loadHc(file, mhc, true),
            .router = try self.matrix(file, layer, ".mlp.gate.weight", &.{ experts, hidden }),
            .shared_gate = try self.loadProjection(file, i, "mlp.shared_expert.gate_proj", hidden, intermediate),
            .shared_up = try self.loadProjection(file, i, "mlp.shared_expert.up_proj", hidden, intermediate),
            .shared_down = try self.loadProjection(file, i, "mlp.shared_expert.down_proj", intermediate, hidden),
            .shared_scalar = try self.matrix(file, layer, ".mlp.shared_expert_gate.weight", &.{ 1, hidden }),
            .routed = try self.loadBank(root, i),
        };
    }

    fn loadQsaNorms(self: *Engine, file: *const File, prefix: []const u8) !Id {
        const q = try withSuffix(file, prefix, ".self_attn.q_norm.weight", .bf16, &.{head_dim});
        const k = try withSuffix(file, prefix, ".self_attn.k_norm.weight", .bf16, &.{head_dim});
        var norms: [2 * head_dim]f32 = undefined;
        for (0..head_dim) |i| {
            norms[i] = bf16At(q.bytes, i);
            norms[head_dim + i] = bf16At(k.bytes, i);
        }
        return self.upload(std.mem.asBytes(&norms));
    }

    fn gdnParams(self: *Engine, file: *const File, prefix: []const u8) !Id {
        const log = try withSuffix(file, prefix, ".linear_attn.A_log", .bf16, &.{value_heads});
        const dt = try withSuffix(file, prefix, ".linear_attn.dt_bias", .bf16, &.{value_heads});
        var data: [2 * value_heads]f32 = undefined;
        for (0..value_heads) |i| {
            data[i] = bf16At(log.bytes, i);
            data[value_heads + i] = bf16At(dt.bytes, i);
        }
        return self.upload(std.mem.asBytes(&data));
    }

    fn loadBank(self: *Engine, root: []const u8, i: usize) !Bank {
        var name: [32]u8 = undefined;
        const filename = try std.fmt.bufPrint(&name, "routed_L{d:0>2}.safetensors", .{i});
        var file = try openShard(self.allocator, root, filename, i);
        defer file.deinit();
        const range = self.gpu.state.storageBufferRange();
        var gate: Slab = .{ .limit = range, .allocator = self.allocator };
        defer gate.bytes.deinit(self.allocator);
        var down: Slab = .{ .limit = range, .allocator = self.allocator };
        defer down.bytes.deinit(self.allocator);
        var lookup: [experts][3][8]u32 = undefined;
        for (&lookup, 0..) |*entry, expert| {
            var storage: [96]u8 = undefined;
            const gu = try std.fmt.bufPrint(&storage, "layers.{d}.experts.{d}.gate_up", .{ i, expert });
            entry[0] = try gate.append(try readPacked(&file, gu, hidden, 2 * intermediate, true));
            const dn = try std.fmt.bufPrint(&storage, "layers.{d}.experts.{d}.down", .{ i, expert });
            entry[1] = try down.append(try readPacked(&file, dn, intermediate, hidden, true));
            entry[2] = @splat(std.math.maxInt(u32));
        }
        return .{ .gate = try self.upload(gate.bytes.items), .down = try self.upload(down.bytes.items), .lut = try self.upload(std.mem.asBytes(&lookup)) };
    }
};

fn openShard(a: Allocator, root: []const u8, filename: []const u8, layer: ?usize) !File {
    const path = try std.Io.Dir.path.join(a, &.{ root, filename });
    defer a.free(path);
    var result = File.open(a, path) catch |err| {
        std.log.err("{s}: {s}", .{ path, @errorName(err) });
        return err;
    };
    errdefer result.deinit();
    if (!std.mem.eql(u8, result.metadata("quant_method") orelse "", "exl3") or
        !std.mem.eql(u8, result.metadata("codebook") orelse "", "mul1")) return error.InvalidCheckpointMetadata;
    if (layer) |i| {
        const text = result.metadata("layer") orelse return error.InvalidCheckpointMetadata;
        if ((std.fmt.parseInt(usize, text, 10) catch return error.InvalidCheckpointMetadata) != i) return error.InvalidCheckpointMetadata;
    }
    return result;
}

fn typed(file: *const File, name: []const u8, dtype: DType, shape: []const usize) !safetensors.Tensor {
    const tensor = file.get(name) catch |err| {
        std.log.err("required tensor {s}: {s}", .{ name, @errorName(err) });
        return err;
    };
    if (tensor.dtype == dtype and std.mem.eql(usize, tensor.shape, shape)) return tensor;
    std.log.err("{s}: expected {s} {any}, got {s} {any}", .{ name, @tagName(dtype), shape, @tagName(tensor.dtype), tensor.shape });
    return error.InvalidTensorShape;
}

fn withSuffix(file: *const File, prefix: []const u8, suffix: []const u8, dtype: DType, shape: []const usize) !safetensors.Tensor {
    var name: [256]u8 = undefined;
    return typed(file, try std.fmt.bufPrint(&name, "{s}{s}", .{ prefix, suffix }), dtype, shape);
}

fn bf16At(bytes: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
}

fn f16At(bytes: []const u8, i: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little))));
}

const Packed = struct { trellis: []const u8, suh: safetensors.Tensor, svh: safetensors.Tensor, scales: safetensors.Tensor, rate: u32 };
fn readPacked(file: *const File, stem: []const u8, k: u32, n: u32, routed: bool) !Packed {
    var name: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&name, "{s}.trellis", .{stem});
    const t = try file.get(key);
    if (t.dtype != .i16 or t.shape.len != 3 or t.shape[0] != k / 16 or t.shape[1] != n / 16 or
        !(if (routed) switch (t.shape[2]) {
            24, 32, 40, 48 => true,
            else => false,
        } else t.shape[2] == 64))
    {
        std.log.err("{s}: invalid Nano-EXL3 trellis {s} {any}", .{ key, @tagName(t.dtype), t.shape });
        return error.InvalidTensorShape;
    }
    return .{
        .trellis = t.bytes,
        .suh = try withSuffix(file, stem, ".suh", .f16, &.{k}),
        .svh = try withSuffix(file, stem, ".svh", .f16, &.{n}),
        .scales = try withSuffix(file, stem, ".out_scales", .f16, &.{n}),
        .rate = @intCast(t.shape[2] / 8),
    };
}

const Slab = struct {
    bytes: std.ArrayList(u8) = .empty,
    limit: usize,
    allocator: Allocator,

    fn reserve(self: *Slab, bytes: usize) !struct { offset: u32, dst: []u8 } {
        const offset = self.bytes.items.len;
        if (bytes % 4 != 0 or offset > self.limit or bytes > self.limit - offset) return error.VulkanExpertSlabExceedsStorageRange;
        return .{ .offset = @intCast(offset / 4), .dst = try self.bytes.addManyAsSlice(self.allocator, bytes) };
    }

    fn vector(self: *Slab, input: safetensors.Tensor) !u32 {
        const buf = try self.reserve(input.bytes.len * 2);
        for (0..input.bytes.len / 2) |i| {
            std.mem.writeInt(u32, buf.dst[i * 4 ..][0..4], @bitCast(f16At(input.bytes, i)), .little);
        }
        return buf.offset;
    }

    fn append(self: *Slab, p: Packed) ![8]u32 {
        const t = try self.reserve(p.trellis.len);
        @memcpy(t.dst, p.trellis);
        return .{ t.offset, try self.vector(p.suh), try self.vector(p.svh), try self.vector(p.scales), p.rate, 0xffffffff, 0xffffffff, 0 };
    }
};

test "indexed Nano slab offsets are word units and F16 vectors become FP32" {
    const Tensor = safetensors.Tensor;
    const a = std.testing.allocator;
    var slab: Slab = .{ .limit = 16, .allocator = a };
    defer slab.bytes.deinit(a);
    const scalar: Tensor = .{ .dtype = .f16, .shape = &.{1}, .bytes = &.{ 0, 0x3c }, .offset = 0 };
    const p: Packed = .{ .trellis = &.{ 1, 2, 3, 4 }, .suh = scalar, .svh = scalar, .scales = scalar, .rate = 3 };
    try std.testing.expectEqual([8]u32{ 0, 1, 2, 3, 3, 0xffffffff, 0xffffffff, 0 }, try slab.append(p));
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f }, slab.bytes.items);
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, slab.append(p));
}
