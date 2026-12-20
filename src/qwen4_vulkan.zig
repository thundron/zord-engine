//! Nano-EXL3 text and multimodal inference on Vulkan. Transformer commands
//! operate on resident buffers; immutable weights are shared by all lanes.
const std = @import("std");
const vk = @import("vulkan.zig");
const safetensors = @import("safetensors.zig");
const Config = @import("qwen4_config.zig").Config;
const Hple = @import("hple.zig").Hple;
const speculative = @import("speculative.zig");
const native_shape = @import("qwen4_native.zig");
const mrope = @import("vision_mrope.zig");
const Allocator = std.mem.Allocator;
const File = safetensors.File;
const DType = safetensors.DType;
const Id = u64;

pub const Output = @import("inference_types.zig").Output;
pub const VisionPrompt = native_shape.VisionPrompt;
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

/// Qwen4 Nano's post-projection QSA graph using the default KV cache.
pub fn recordQsa(state: anytype, b: QsaBindings, position: u32) !void {
    try recordQsaWithKv(state, b, position, .bf16);
}

/// Activations are BF16-rounded FP32 words; only the cache uses packed storage.
pub fn recordQsaWithKv(state: anytype, b: QsaBindings, position: u32, kv: vk.NanoKv) !void {
    try state.batchQwenNanoQsaPrepareRowsWithKv(.{ b.qg, b.key, b.value, b.norms, b.phase, b.q_rot, b.k_cache, b.v_cache }, position, 1, rotary / 2 + 1, kv);
    try state.batchBarrier();
    try state.batchQwenNanoQsaDecodeRowsWithKv(.{ b.q_rot, b.k_cache, b.v_cache, b.qg, b.out, b.phase }, position, 1, rotary / 2 + 1, kv);
    try state.batchBarrier();
}

fn kvCacheBytes(capacity: usize, kv: vk.NanoKv) usize {
    return capacity * kv.tokenBytes();
}

fn checkKvStorageRange(capacity: usize, kv: vk.NanoKv, range: u32) !void {
    if (kvCacheBytes(capacity, kv) > range) return error.VulkanContextExceedsStorageRange;
}

const Projection = struct { trellis: Id, suh: Id, svh: Id, scales: Id, k: u32, n: u32, rate: u32 };
const Hc = struct { norm: Id, down: Id, up: Id, inject: bool };
const Gdn = struct { qkv: Projection, z: Projection, out: Projection, ba: Id, conv: Id, params: Id, norm: Id, tail: [2]Id, recurrent: Id };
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
    .ba = 2 * value_heads,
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
    .phase = @sizeOf(Phase) / @sizeOf(f32),
    .r_logits = experts + 1,
    .r_ids = top_k,
    .r_weights = top_k,
    .sh_gate = intermediate,
    .sh_up = intermediate,
    .sh_mid = intermediate,
    .sh_out = 2 * hidden, // or two dense split-K slices awaiting the routed merge
    .winner = 1,
};
const prefill_chunk = 64;
// QSA consumes one effective angle per rotary pair, independent of how
// those angles were computed. The final word is the physical KV position.
const Phase = [rotary / 2 + 1]f32;
const TokenInput = extern struct {
    embedding: [hc_width]f32,
    ple: [hidden]f32,
    phase: Phase,
};

const VisionRow = struct { position: mrope.Position, feature: ?*const [hidden]f32 };
const VisionRows = struct {
    prompt: VisionPrompt,
    delta: i32,
    token_index: usize = 0,
    feature_index: usize = 0,

    fn init(prompt: VisionPrompt, count: usize, physical_start: u32, rope_delta: i32) !VisionRows {
        if (prompt.positions.len != count or prompt.rows.len > count or
            prompt.features.len != try std.math.mul(usize, prompt.rows.len, hidden)) return error.InvalidVisionPrompt;
        for (prompt.rows, 0..) |row, i| {
            if (row >= count or (i != 0 and row <= prompt.rows[i - 1])) return error.InvalidVisionPrompt;
        }
        // A slice may end inside a visual span, and its maximum may be
        // earlier in the prefix. Keep the highest logical next position.
        var logical_next = @as(i32, @intCast(physical_start)) + rope_delta;
        for (prompt.positions) |axes| for (axes) |p| {
            if (p < 0 or p >= native_shape.context_limit) return error.InvalidVisionPosition;
            logical_next = @max(logical_next, @as(i32, @intCast(p)) + 1);
        };
        for (prompt.features) |value| if (!std.math.isFinite(value)) return error.InvalidVisionFeature;
        return .{ .prompt = prompt, .delta = logical_next - @as(i32, @intCast(physical_start + count)) };
    }

    fn next(self: *VisionRows) VisionRow {
        const i = self.token_index;
        self.token_index += 1;
        const feature = if (self.feature_index < self.prompt.rows.len and self.prompt.rows[self.feature_index] == i) blk: {
            const offset = self.feature_index * hidden;
            self.feature_index += 1;
            break :blk self.prompt.features[offset..][0..hidden];
        } else null;
        return .{ .position = self.prompt.positions[i], .feature = feature };
    }
};

inline fn rotaryFrequency(i: usize) f32 {
    return @floatCast(std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / rotary));
}

fn scalarPhase(phase: *Phase, physical_pos: u32, delta: i32) void {
    const logical: f32 = @floatFromInt(@as(i32, @intCast(physical_pos)) + delta);
    for (phase[0 .. rotary / 2], 0..) |*angle, i| angle.* = logical * rotaryFrequency(i);
    phase[rotary / 2] = @bitCast(physical_pos);
}

/// Pack the QSA phase row used for vision prefill, including its physical KV index.
pub fn axialPhase(phase: *Phase, physical_pos: u32, position: mrope.Position) void {
    comptime std.debug.assert(rotary == mrope.rotary_dim and theta == mrope.theta);
    for (phase[0 .. rotary / 2], mrope.axes, 0..) |*angle, axis, i| {
        angle.* = @as(f32, @floatFromInt(position[@backingInt(axis)])) * rotaryFrequency(i);
    }
    phase[rotary / 2] = @bitCast(physical_pos);
}

inline fn roundBf16(value: f32) f32 {
    const bits: u32 = @bitCast(value);
    return @bitCast((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
}

fn repeatEmbedding(h: *[hc_width]f32) void {
    for (1..streams) |i| @memcpy(h[i * hidden ..][0..hidden], h[0..hidden]);
}

fn visionEmbedding(h: *[hc_width]f32, feature: *const [hidden]f32) void {
    // Match Metal's replacement at the BF16 input boundary, before HC/PLE.
    for (h[0..hidden], feature) |*v, f| v.* = roundBf16(f);
    repeatEmbedding(h);
}

const scratch_names = @typeInfo(@TypeOf(scratch_widths)).@"struct".field_names;
const Scratch = @Struct(.auto, null, scratch_names, &@splat(Id), &@splat(.{}));
const Matrix = struct {
    slab: Scratch = undefined,
    rows: [prefill_chunk]Scratch = @splat(std.mem.zeroes(Scratch)),
    bindings: vk.BatchBindings = .{},
};
const MatrixOrder = enum { sequence, independent, tree };
const MatrixRow = struct {
    lane: *Engine,
    position: u32,
    parent: ?*const Engine = null,
};
const row_fields = .{ "h", "ple_in", "phase", "ple_v", "ple_gv", "ple_nv", "ple_conv", "normed", "mix", "raw", "z", "ba", "gdn_packed", "gdn_y", "ctx", "k", "v", "q_rot" };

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
    graph_total,
};

const profile_marks = 40 * (2 * 4 + 3 + 4) + 3;
pub const Profile = struct {
    const stage_count = std.meta.tags(ProfileStage).len;
    timing: vk.BatchTiming,
    gpu_available: bool,
    stage_timestamps: bool,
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
    barriers: u32 = 0,
    submits: u64 = 0,
};

/// Exact in-memory checkpoint for any lane of its originating engine.
/// The cache owns the payload; no GPU buffers or descriptors are retained.
pub const PrefixSnapshot = struct {
    allocator: Allocator,
    owner: u64,
    data: []u8,
    position: u32,
    rope_delta: i32,
    kv: vk.NanoKv,
    output: Output,
    winner: u32,

    pub fn byteSize(self: *const PrefixSnapshot) usize {
        return self.data.len;
    }

    pub fn tokenCount(self: *const PrefixSnapshot) usize {
        return self.position;
    }

    pub fn deinit(self: *PrefixSnapshot) void {
        self.allocator.free(self.data);
        self.* = undefined;
    }
};

var next_snapshot_owner: std.atomic.Value(u64) = .init(1);

fn snapshotOwner() !u64 {
    var id = next_snapshot_owner.load(.monotonic);
    while (id != std.math.maxInt(u64)) {
        id = next_snapshot_owner.cmpxchgWeak(id, id + 1, .monotonic, .monotonic) orelse return id;
    }
    return error.SnapshotOwnerExhausted;
}

const ple_tail_words = hc_width * (taps - 1) * ple_dilation;
const gdn_tail_words = gdn_qkv * (taps - 1);
const gdn_state_words = gdn_out * gdn_dim;

const PrefixLayout = struct {
    const Region = struct { id: Id, bytes: usize };
    buffers: [1 + 2 * layers]Region,
    history_end: usize,
    hidden_end: usize,
    logits_end: usize,
    bytes: usize,

    fn init(lane: *const Engine, position: u32, output: Output) !PrefixLayout {
        const history_end = @as(usize, position) * @sizeOf(u32);
        const hidden_end = history_end + if (output != .none) hidden * @sizeOf(f32) else @as(usize, 0);
        const logits_end = hidden_end + if (output == .logits) lane.results.len * @sizeOf(f32) else @as(usize, 0);
        // Only the last written tail is live; the next token overwrites
        // the other parity before anything can read it.
        const parity = (position - 1) % 2;
        const kv_bytes = kvCacheBytes(position, lane.kv);
        var layout: PrefixLayout = .{
            .buffers = undefined,
            .history_end = history_end,
            .hidden_end = hidden_end,
            .logits_end = logits_end,
            .bytes = logits_end + ple_tail_words * @sizeOf(f32),
        };
        layout.buffers[0] = .{ .id = lane.ple.tail[parity], .bytes = ple_tail_words * @sizeOf(f32) };
        for (lane.entries, 0..) |*entry, i| {
            const pair: [2]Region = switch (entry.attention) {
                .gdn => |g| .{
                    .{ .id = g.tail[parity], .bytes = gdn_tail_words * @sizeOf(f32) },
                    .{ .id = g.recurrent, .bytes = gdn_state_words * @sizeOf(f32) },
                },
                .qsa => |q| .{
                    .{ .id = q.k_cache, .bytes = kv_bytes },
                    .{ .id = q.v_cache, .bytes = kv_bytes },
                },
            };
            layout.buffers[1 + 2 * i ..][0..2].* = pair;
            layout.bytes = try std.math.add(usize, layout.bytes, pair[0].bytes + pair[1].bytes);
        }
        return layout;
    }
};

pub const Engine = struct {
    allocator: Allocator,
    snapshot_owner: u64,
    gpu: *vk.Device,
    owned: std.ArrayList(Id) = .empty,
    capacity: u32,
    kv: vk.NanoKv, // Fixed layout shared by all sequence and verification lanes.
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
    /// Logical next M-RoPE position minus the physical token count.
    rope_delta: i32 = 0,
    selected: u32 = 0,
    current_output: Output = .none,
    hidden_state: [hidden]f32 = undefined,
    needs_reset: bool = false,
    active_profile: ?*Profile = null,
    bindings: vk.BatchBindings = .{},
    commands: [3]vk.RecordedBatch = @splat(.{}),
    prefill_input: Id = 0,
    row_matrix: ?*Matrix = null,
    owns_model: bool = true,
    other_lanes: []Engine = &.{},
    verification_lanes: []Engine = &.{},

    pub const reports_gpu_seconds = false;

    /// Retain the on-disk BF16 head, or quantize it to group-64 affine Q8/Q6
    /// on the GPU. A failed init does not publish partially loaded weights.
    pub fn init(a: Allocator, gpu: *vk.Device, root: []const u8, config: *const Config, capacity: usize, bits: u8) !Engine {
        return initWithKv(a, gpu, root, config, capacity, bits, 16);
    }

    fn initWithKv(a: Allocator, gpu: *vk.Device, root: []const u8, config: *const Config, capacity: usize, bits: u8, kv_bits: u8) !Engine {
        if (comptime !vk.enabled) return error.VulkanDisabledAtBuildTime;
        const kv = try vk.NanoKv.fromBits(kv_bits);
        try validateConfig(config);
        if (bits != 16 and bits != 8 and bits != 6) return error.VulkanUnsupportedHeadBits;
        if (capacity == 0 or capacity > config.max_position_embeddings or capacity > 262_144) return error.InvalidContextLength;
        if (!gpu.state.supportsIndexedMoe(true)) return error.VulkanIndexedExl3Unavailable;
        try checkKvStorageRange(capacity, kv, gpu.state.storageBufferRange());
        var self: Engine = .{
            .allocator = a,
            .snapshot_owner = try snapshotOwner(),
            .gpu = gpu,
            .capacity = @intCast(capacity),
            .kv = kv,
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
        self.scratch = try self.allocateScratch();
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
        errdefer self.releaseMatrix();
        try self.prepareMatrix();
        try self.prepareBindings();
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
        return initBatchWithKv(a, gpu, root, config, capacity, bits, lane_count, 16);
    }

    pub fn initBatchWithKv(a: Allocator, gpu: *vk.Device, root: []const u8, config: *const Config, capacity: usize, bits: u8, lane_count: usize, kv_bits: u8) !Engine {
        if (lane_count == 0 or lane_count > max_lanes) return error.InvalidBatchSize;
        var self = try initWithKv(a, gpu, root, config, capacity, bits, kv_bits);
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
            .snapshot_owner = self.snapshot_owner,
            .gpu = self.gpu,
            .capacity = self.capacity,
            .kv = self.kv,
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
        lane.scratch = try lane.allocateScratch();
        lane.ple.tail = .{ try lane.buffer(ple_tail_words), try lane.buffer(ple_tail_words) };
        for (lane.entries) |*entry| switch (entry.attention) {
            .gdn => |*g| {
                g.tail = .{ try lane.buffer(gdn_tail_words), try lane.buffer(gdn_tail_words) };
                g.recurrent = try lane.buffer(gdn_state_words);
            },
            .qsa => |*q| {
                q.k_cache = try lane.allocKvCache();
                q.v_cache = try lane.allocKvCache();
            },
        };
        try lane.prepareBindings();
        return lane;
    }

    fn allocateScratch(self: *Engine) !Scratch {
        var scratch: Scratch = undefined;
        inline for (scratch_names) |name| {
            const host = comptime std.mem.eql(u8, name, "h") or std.mem.eql(u8, name, "ple_in") or
                std.mem.eql(u8, name, "phase") or std.mem.eql(u8, name, "mix") or std.mem.eql(u8, name, "winner");
            @field(scratch, name) = if (host) try self.mappedBuffer(@field(scratch_widths, name)) else try self.buffer(@field(scratch_widths, name));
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
        self.releaseMatrix();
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
        var i = self.owned.items.len;
        while (i != 0) {
            i -= 1;
            self.gpu.state.freeResident(self.owned.items[i]) catch break;
        }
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

    fn allocKvCache(self: *Engine) !Id {
        return self.buffer(@divExact(kvCacheBytes(self.capacity, self.kv), @sizeOf(u32)));
    }

    fn mappedBuffer(self: *Engine, words: usize) !Id {
        try self.owned.ensureUnusedCapacity(self.allocator, 1);
        const id = try self.gpu.allocateMapped(words * @sizeOf(f32));
        self.owned.appendAssumeCapacity(id);
        return id;
    }

    fn tensorView(self: *Engine, base: Id, bytes: usize, offset: usize) !Id {
        try self.owned.ensureUnusedCapacity(self.allocator, 1);
        const id = self.gpu.next_id;
        if (id == 0) return error.VulkanHandleSpaceExhausted;
        self.gpu.next_id +%= 1;
        try self.gpu.state.createTensorView(id, base, bytes, offset);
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
        self.rope_delta = 0;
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

    pub fn snapshotBytes(self: *Engine, index: usize) !usize {
        const lane = try self.sequence(index);
        return (try lane.snapshotLayout()).bytes;
    }

    fn snapshotLayout(self: *const Engine) !PrefixLayout {
        if (self.needs_reset) return error.VulkanSequenceRequiresReset;
        if (self.position == 0) return error.EmptyPrefix;
        return PrefixLayout.init(self, self.position, self.current_output);
    }

    pub fn snapshotLane(self: *Engine, index: usize, max_bytes: usize) !PrefixSnapshot {
        return (try self.sequence(index)).capturePrefix(self.gpu.state, max_bytes);
    }

    fn capturePrefix(self: *const Engine, state: anytype, max_bytes: usize) !PrefixSnapshot {
        const layout = try self.snapshotLayout();
        if (layout.bytes > max_bytes) return error.SnapshotBudgetExceeded;
        const data = try self.allocator.alloc(u8, layout.bytes);
        errdefer self.allocator.free(data);
        @memcpy(data[0..layout.history_end], std.mem.sliceAsBytes(self.history[0..self.position]));
        if (self.current_output != .none) @memcpy(data[layout.history_end..layout.hidden_end], std.mem.asBytes(&self.hidden_state));
        if (self.current_output == .logits) @memcpy(data[layout.hidden_end..layout.logits_end], std.mem.sliceAsBytes(self.results));

        // Inference submissions are synchronous. readResident uses an
        // existing mapping when possible and stages only this range otherwise.
        var cursor = layout.logits_end;
        for (layout.buffers) |region| {
            try state.readResident(region.id, data[cursor..].ptr, region.bytes, 0);
            cursor += region.bytes;
        }
        std.debug.assert(cursor == data.len);
        return .{
            .allocator = self.allocator,
            .owner = self.snapshot_owner,
            .data = data,
            .position = self.position,
            .rope_delta = self.rope_delta,
            .kv = self.kv,
            .output = self.current_output,
            .winner = self.selected,
        };
    }

    pub fn restoreLane(self: *Engine, index: usize, snapshot: *const PrefixSnapshot) !void {
        return (try self.sequence(index)).installPrefix(self.gpu.state, snapshot);
    }

    fn installPrefix(self: *Engine, state: anytype, snapshot: *const PrefixSnapshot) !void {
        if (snapshot.owner != self.snapshot_owner or snapshot.kv != self.kv or
            snapshot.position == 0 or snapshot.position > self.capacity) return error.InvalidPrefixSnapshot;
        const layout = try PrefixLayout.init(self, snapshot.position, snapshot.output);
        if (snapshot.data.len != layout.bytes) return error.InvalidPrefixSnapshot;

        // Do not publish host state if a transfer leaves a partial restore.
        errdefer {
            self.current_output = .none;
            self.needs_reset = true;
        }
        const data = snapshot.data;
        var cursor = layout.logits_end;
        for (layout.buffers) |region| {
            try state.writeResident(region.id, data[cursor..].ptr, region.bytes, 0);
            cursor += region.bytes;
        }
        std.debug.assert(cursor == data.len);
        @memcpy(std.mem.sliceAsBytes(self.history[0..snapshot.position]), data[0..layout.history_end]);
        if (snapshot.output != .none) @memcpy(std.mem.asBytes(&self.hidden_state), data[layout.history_end..layout.hidden_end]);
        if (snapshot.output == .logits) @memcpy(std.mem.sliceAsBytes(self.results), data[layout.hidden_end..layout.logits_end]);
        self.position = snapshot.position;
        self.rope_delta = snapshot.rope_delta;
        self.current_output = snapshot.output;
        self.selected = snapshot.winner;
        self.needs_reset = false;
    }

    /// Greedy and logits entries retain the same LM-head input. Use the
    /// pre-bound head graph to switch output modes without replaying tokens.
    pub fn projectRestoredHead(self: *Engine, index: usize, output: Output) !void {
        const lane = try self.sequence(index);
        std.debug.assert(lane.current_output == .greedy or lane.current_output == .logits);
        std.debug.assert(output == .greedy or output == .logits);
        const state = self.gpu.state;
        const hidden_bytes = std.mem.asBytes(&lane.hidden_state);
        try state.writeResident(lane.scratch.mix, hidden_bytes.ptr, hidden_bytes.len, 0);
        try state.batchBeginBound(&lane.bindings);
        errdefer state.batchAbort() catch {};
        try lane.encodeHead(output);
        try state.batchSubmit();
        // readOutput can fail after modifying the host output buffers.
        lane.current_output = .none;
        try lane.readOutput(output);
        lane.current_output = output;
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
        const lane = try self.sequence(index);
        return self.prefillSequence(lane, hple, ids, output);
    }

    pub fn prefill(self: *Engine, hple: *Hple, ids: []const u32, output: Output) !void {
        return self.prefillSequence(self, hple, ids, output);
    }

    /// Append a suffix of the expanded request. Coordinates are absolute;
    /// replacement rows are relative to ids. KV, HPLE and recurrence still
    /// use physical token order and the original (placeholder) token IDs.
    pub fn prefillVisionLane(self: *Engine, hple: *Hple, index: usize, ids: []const u32, prompt: VisionPrompt, output: Output) !void {
        const lane = try self.sequence(index);
        try lane.validatePrefill(ids);
        const start = lane.position;
        var vision = try VisionRows.init(prompt, ids.len, start, lane.rope_delta);
        errdefer if (lane.position != start) {
            // Some slabs committed, but the suffix's final delta did not.
            lane.needs_reset = true;
            lane.current_output = .none;
        };
        try self.prefillValidated(lane, hple, ids, &vision, output);
        lane.rope_delta = vision.delta;
    }

    fn validatePrefill(lane: *const Engine, ids: []const u32) !void {
        if (ids.len == 0) return error.EmptyPrompt;
        if (lane.needs_reset) return error.VulkanSequenceRequiresReset;
        if (ids.len > lane.capacity - lane.position) return error.InvalidContextLength;
        for (ids) |id| if (id >= vocab) return error.TokenOutOfRange;
    }

    fn prefillSequence(self: *Engine, lane: *Engine, hple: *Hple, ids: []const u32, output: Output) !void {
        try lane.validatePrefill(ids);
        try self.prefillValidated(lane, hple, ids, null, output);
    }

    // Specialize the text path so it never allocates or walks visual rows.
    fn prefillValidated(self: *Engine, lane: *Engine, hple: *Hple, ids: []const u32, vision: anytype, output: Output) !void {
        const work = self.row_matrix orelse {
            for (ids, 1..) |id, i| try lane.advance(hple, id, nextVisionRow(vision), if (i == ids.len) output else .none);
            return;
        };
        var first: usize = 0;
        while (first < ids.len) {
            const end = @min(first + prefill_chunk, ids.len);
            try self.prefillSlab(work, lane, hple, ids[first..end], vision, if (end == ids.len) output else .none);
            first = end;
        }
    }

    inline fn nextVisionRow(vision: anytype) if (@TypeOf(vision) == @TypeOf(null)) @TypeOf(null) else VisionRow {
        return if (@TypeOf(vision) == @TypeOf(null)) null else vision.next();
    }

    fn prefillSlab(self: *Engine, work: *Matrix, lane: *Engine, hple: *Hple, ids: []const u32, vision: anytype, output: Output) !void {
        if (ids.len == 1) return lane.advance(hple, ids[0], nextVisionRow(vision), output);
        const state = self.gpu.state;
        const start = lane.position;
        var contexts: [prefill_chunk]MatrixRow = undefined;
        const rows = contexts[0..ids.len];
        const inputs = try self.allocator.alloc(TokenInput, ids.len);
        defer self.allocator.free(inputs);
        for (ids, inputs, rows, 0..) |id, *input, *row, i| {
            row.* = .{ .lane = lane, .position = start + @as(u32, @intCast(i)) };
            try lane.prepareInput(hple, id, row.position, nextVisionRow(vision), input);
        }
        try self.writeMatrixInputs(inputs);
        try state.batchBeginBound(&work.bindings);
        errdefer {
            state.batchAbort() catch {};
            lane.current_output = .none;
            lane.needs_reset = true;
        }
        try self.uploadMatrixRows(work, ids.len);
        try self.encodeMatrix(work, rows, .sequence);
        if (output != .none) {
            try state.batchUseBindings(&lane.bindings);
            try state.batchCopyResidents(&.{.{ .source = work.rows[ids.len - 1].h, .target = lane.scratch.h, .bytes = hc_width * 4 }});
            try lane.encodeOutput(output);
        }
        try state.batchSubmit();
        try lane.readOutput(output);
        lane.position += @intCast(ids.len);
        lane.current_output = output;
    }

    fn writeMatrixInputs(self: *Engine, inputs: []const TokenInput) !void {
        const bytes = std.mem.sliceAsBytes(inputs);
        try self.gpu.state.writeResident(self.prefill_input, bytes.ptr, bytes.len, 0);
    }

    fn uploadMatrixRows(self: *Engine, work: *const Matrix, count: usize) !void {
        const state = self.gpu.state;
        var copies: [3 * prefill_chunk]@TypeOf(state.*).ResidentCopy = undefined;
        for (work.rows[0..count], 0..) |row, i| {
            const offset = @sizeOf(TokenInput) * i;
            copies[3 * i ..][0..3].* = .{
                .{ .source = self.prefill_input, .target = row.h, .source_offset = offset + @offsetOf(TokenInput, "embedding"), .bytes = hc_width * 4 },
                .{ .source = self.prefill_input, .target = row.ple_in, .source_offset = offset + @offsetOf(TokenInput, "ple"), .bytes = hidden * 4 },
                .{ .source = self.prefill_input, .target = row.phase, .source_offset = offset + @offsetOf(TokenInput, "phase"), .bytes = @sizeOf(Phase) },
            };
        }
        try state.batchCopyResidents(copies[0 .. 3 * count]);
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
        const work = self.row_matrix orelse return error.InvalidBatchSize;
        var contexts: [max_lanes]MatrixRow = undefined;
        var inputs: [max_lanes]TokenInput = undefined;
        var outputs: [max_lanes]Output = undefined;
        for (rows, targets[0..rows.len], contexts[0..rows.len], inputs[0..rows.len], outputs[0..rows.len]) |row, target, *ctx, *input, *out| {
            ctx.* = .{ .lane = target, .position = target.position };
            try target.prepareInput(hple, row.token, ctx.position, null, input);
            out.* = row.output;
        }
        try self.writeMatrixInputs(inputs[0..rows.len]);
        const state = self.gpu.state;
        try state.batchBeginBound(&work.bindings);
        errdefer {
            state.batchAbort() catch {};
            for (targets[0..rows.len]) |target| {
                target.current_output = .none;
                target.needs_reset = true;
            }
        }
        try self.uploadMatrixRows(work, rows.len);
        try self.encodeMatrix(work, contexts[0..rows.len], .independent);
        try self.encodeMatrixOutput(work, contexts[0..rows.len], outputs[0..rows.len]);
        try state.batchSubmit();
        for (rows, targets[0..rows.len], 0..) |row, target, i| try target.readMatrixOutput(work, i, row.output);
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
        const work = self.row_matrix orelse return error.UnsupportedSpeculativeBackend;
        const lanes = self.verification_lanes[0..bounded.count];
        var contexts: [speculative.max_nodes]MatrixRow = undefined;
        var inputs: [speculative.max_nodes]TokenInput = undefined;
        const rows = contexts[0..lanes.len];
        for (bounded.nodes(), lanes, rows, inputs[0..lanes.len]) |node, *dst, *ctx, *input| {
            const src = if (node.parent) |parent| &lanes[parent] else self;
            const pos = if (node.parent != null) src.position + 1 else self.position;
            dst.position = pos;
            dst.rope_delta = src.rope_delta;
            ctx.* = .{ .lane = dst, .position = pos, .parent = src };
            const first = pos -| (ple_dilation - 1);
            @memcpy(dst.history[first..pos], src.history[first..pos]);
            try dst.prepareInput(hple, node.token, pos, null, input);
        }
        try self.writeMatrixInputs(inputs[0..lanes.len]);
        const state = self.gpu.state;
        try state.batchBeginBound(&work.bindings);
        errdefer state.batchAbort() catch {};
        try self.uploadMatrixRows(work, lanes.len);
        try self.encodeMatrix(work, rows, .tree);
        const outputs: [speculative.max_nodes]Output = @splat(.greedy);
        try self.encodeMatrixOutput(work, rows, outputs[0..rows.len]);
        try state.batchSubmit();

        var predictions: [speculative.max_nodes]u32 = undefined;
        const bytes = std.mem.sliceAsBytes(predictions[0..lanes.len]);
        try state.download(work.slab.winner, bytes.ptr, bytes.len);
        for (predictions[0..lanes.len]) |prediction| if (prediction >= vocab) return error.InvalidLogits;
        const choice = try bounded.greedy(anchor, predictions[0..lanes.len], eos);
        const path = choice.path.nodes();
        const last = path[path.len - 1];
        try self.readMatrixHidden(work, last);
        const start = self.position;
        self.adoptSequence(&lanes[last], choice.next);
        var result: speculative.Verification = .{ .retained = path.len, .processed = lanes.len, .next = choice.next };
        for (path, result.tokens[0..path.len]) |index, *token| token.* = bounded.nodes()[index].token;
        // Branch lanes only store the HPLE window. Keep the full committed
        // history in the live lane so a later prefix capture can copy it.
        @memcpy(self.history[start..self.position], result.tokens[0..path.len]);
        return result;
    }

    fn adoptSequence(self: *Engine, accepted: *Engine, next: u32) void {
        // All buffer owners stay alive. Switch the live graph, including its
        // pre-bound sets, without copying or walking the accepted KV prefix.
        std.mem.swap(*[layers]Layer, &self.entries, &accepted.entries);
        std.mem.swap(Scratch, &self.scratch, &accepted.scratch);
        std.mem.swap(vk.BatchBindings, &self.bindings, &accepted.bindings);
        std.mem.swap([3]vk.RecordedBatch, &self.commands, &accepted.commands);
        std.mem.swap([]Id, &self.score_buffers, &accepted.score_buffers);
        std.mem.swap([2]Id, &self.ple.tail, &accepted.ple.tail);
        self.position = accepted.position + 1;
        self.rope_delta = accepted.rope_delta;
        self.current_output = .greedy;
        self.selected = next;
    }

    fn prepareMatrix(self: *Engine) !void {
        @setEvalBranchQuota(5000);
        const state = self.gpu.state;
        const work = try self.allocator.create(Matrix);
        work.* = .{};
        self.row_matrix = work;
        const count: usize = @max(max_lanes, @min(self.capacity, prefill_chunk));
        inline for (scratch_names) |name| {
            const bytes: usize = @field(scratch_widths, name) * 4;
            const has_view = comptime blk: {
                for (row_fields) |field| if (std.mem.eql(u8, field, name)) break :blk true;
                break :blk false;
            };
            const pitch = if (has_view) std.mem.alignForward(usize, bytes, state.storageBufferAlignment()) else bytes;
            const mapped = comptime std.mem.eql(u8, name, "mix") or std.mem.eql(u8, name, "winner");
            const base = if (mapped) try self.mappedBuffer(count * pitch / 4) else try self.buffer(count * pitch / 4);
            @field(work.slab, name) = base;
            if (has_view) for (work.rows[0..count], 0..) |*row, i| {
                @field(row, name) = try self.tensorView(base, bytes, i * pitch);
            };
        }
        // Reserve before any static descriptors retain the scratch buffer.
        // Bound the widest GDN bundle with 256-wide K slices. Individual
        // split-K dots (including non-4-bpw projections), portable K rotations,
        // and the indexed route stages fit in the same rate-independent span.
        try state.reserveBatchScratch(prefill_chunk * (gdn_qkv + gdn_out) * (hidden / 256) * 4);
    }

    fn releaseMatrix(self: *Engine) void {
        if (self.row_matrix) |work| {
            work.bindings.deinit(self.gpu.state);
            self.allocator.destroy(work);
            self.row_matrix = null;
        }
    }

    fn prepareBindings(self: *Engine) !void {
        const state = self.gpu.state;
        // Probe the same loaded-rate graph used by cached greedy commands,
        // including standalone projections when the 4-bpw bundle declines.
        try state.batchBeginProbe();
        {
            errdefer state.batchAbort() catch {};
            try self.encode(.greedy, false);
            try state.batchAbort();
        }
        // Position zero clears recurrence; later positions alternate tail buffers.
        // Position-dependent caches bind their full allocation and use push constants.
        defer self.position = 0;
        for (0..@min(self.capacity, 3)) |position| {
            self.position = @intCast(position);
            try state.batchBeginBound(&self.bindings);
            errdefer state.batchAbort() catch {};
            try self.encode(.greedy, false);
            try state.batchAbort();
        }
        try state.batchBeginBound(&self.bindings);
        errdefer state.batchAbort() catch {};
        // Also seal the standalone router bindings used for timestamp replay.
        try self.encode(.logits, true);
        try state.batchAbort();
        self.bindings.sealed = true;
    }

    fn recordGreedy(self: *Engine) !void {
        try self.encode(.greedy, false);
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
        // With direct bindings MoltenVK can accumulate multiple timestamp
        // queries at the end of one Metal encoder. Only bracket the graph;
        // attributing those deferred samples to individual stages is wrong.
        const stages = !state.mvk_direct_bindings;
        if (!stages and state.timestamp_capacity == 0)
            std.debug.print("Vulkan profile: whole-graph timestamps with MoltenVK direct bindings; set MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=1 for stage timing.\n", .{});
        var report: Profile = .{
            .timing = .{ .io = io },
            .gpu_available = try state.prepareTimestamps(if (stages) profile_marks + 1 else 2),
            .stage_timestamps = stages,
        };
        self.active_profile = &report;
        state.batch_timing = &report.timing;
        defer {
            self.active_profile = null;
            state.batch_timing = null;
        }
        const start = std.Io.Clock.Timestamp.now(io, .awake);
        const submits = state.total_submits;
        const dispatches = state.total_batched_dispatches;
        const position = self.position;
        try self.step(hple, token, .greedy);
        report.wall_ns = start.untilNow(io).raw.toNanoseconds();
        report.dispatches = state.total_batched_dispatches - dispatches;
        report.submits = state.total_submits - submits;
        const recorded = self.commands[commandVariant(position)];
        std.debug.print("Vulkan position {d}: {d} dispatches, {d} pipeline barriers (profile); {d} dispatches, {d} pipeline barriers (cached greedy)\n", .{
            position, report.dispatches, report.barriers, recorded.dispatches, recorded.barriers,
        });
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
            if (!report.stage_timestamps) return;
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

    fn prepareInput(self: *Engine, hple: *Hple, token: u32, pos: u32, vision: anytype, input: *TokenInput) !void {
        self.history[pos] = token;
        const h = &input.embedding;
        const feature: ?*const [hidden]f32 = if (@TypeOf(vision) == @TypeOf(null)) null else vision.feature;
        if (feature) |row| {
            visionEmbedding(h, row);
        } else {
            const embedding = try self.embedding.get("model.language_model.embed_tokens.weight");
            for (h[0..hidden], 0..) |*v, col| v.* = bf16At(embedding.bytes, @as(usize, token) * hidden + col);
            repeatEmbedding(h);
        }
        if (hple.outputWidth() != hidden) return error.InvalidHpleOutputWidth;
        // Only the current token and two preceding tokens contribute to HPLE.
        try hple.lookup(self.history[pos -| (ple_dilation - 1)..][0..@min(pos + 1, ple_dilation)], &input.ple);
        for (&input.ple) |*value| {
            if (!std.math.isFinite(value.*)) continue;
            value.* = roundBf16(value.*);
        }
        if (@TypeOf(vision) == @TypeOf(null)) scalarPhase(&input.phase, pos, self.rope_delta) else axialPhase(&input.phase, pos, vision.position);
    }

    fn writeInputs(self: *Engine, hple: *Hple, token: u32, vision: anytype) !void {
        var input: TokenInput = undefined;
        try self.prepareInput(hple, token, self.position, vision, &input);
        const state = self.gpu.state;
        try state.writeResident(self.scratch.h, std.mem.asBytes(&input.embedding).ptr, @sizeOf(@TypeOf(input.embedding)), 0);
        try state.writeResident(self.scratch.ple_in, std.mem.asBytes(&input.ple).ptr, @sizeOf(@TypeOf(input.ple)), 0);
        try state.writeResident(self.scratch.phase, std.mem.asBytes(&input.phase).ptr, @sizeOf(@TypeOf(input.phase)), 0);
    }

    fn commandVariant(position: u32) usize {
        return if (position == 0) 0 else 2 - position % 2;
    }

    pub fn step(self: *Engine, hple: *Hple, token: u32, output: Output) !void {
        return self.advance(hple, token, null, output);
    }

    fn advance(self: *Engine, hple: *Hple, token: u32, vision: anytype, output: Output) !void {
        try self.validateStep(token);
        const state = self.gpu.state;
        const prof = self.active_profile;
        const io = if (prof) |p| p.timing.io else undefined;
        const start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        self.current_output = .none;
        try self.writeInputs(hple, token, vision);
        const command = self.commands[commandVariant(self.position)];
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
        try self.encode(output, if (prof) |p| p.stage_timestamps else false);
        if (prof) |p| if (!p.stage_timestamps) {
            p.occurrences[@backingInt(ProfileStage.graph_total)] = 1;
            if (p.gpu_available) {
                try state.markTimestamp();
                p.labels[0] = .graph_total;
                p.count = 1;
            }
        };
        const submit_start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        if (prof) |p| p.encode_ns = encode_start.durationTo(submit_start).raw.toNanoseconds();
        try state.batchSubmit();
        if (prof) |p| {
            p.submit_wait_ns = submit_start.untilNow(io).raw.toNanoseconds();
            p.barriers = state.batch_barriers;
        }
        const readback_start = if (prof != null) std.Io.Clock.Timestamp.now(io, .awake) else undefined;
        try self.readOutput(output);
        self.position += 1;
        self.current_output = output;
        if (prof) |p| p.readback_ns = readback_start.untilNow(io).raw.toNanoseconds();
    }

    fn encode(self: *Engine, output: Output, isolate_router: bool) !void {
        for (self.entries, 0..) |*layer, i| {
            if (i == ple_layer) {
                try self.encodePle();
                try self.mark(.ple);
            }
            try self.encodeHcRows(self.scratch, layer.attention_hc, 1, true, i != 0 and i != ple_layer);
            switch (layer.attention) {
                .gdn => |g| try self.encodeGdn(g),
                .qsa => |q| try self.encodeQsa(q),
            }
            try self.encodeHcRows(self.scratch, layer.mlp_hc, 1, true, true);
            try self.encodeMoeRows(self.scratch, layer, 1, isolate_router);
            if (i + 1 == layers or i + 1 == ple_layer) {
                try self.residualRows(self.scratch, 1);
                try self.mark(.hc_residual);
            }
        }
        try self.encodeOutput(output);
    }

    fn encodeOutput(self: *Engine, output: Output) !void {
        if (output == .none) return;
        try self.encodeHcRows(self.scratch, self.final_mix, 1, false, false);
        try self.mark(.final_mix);
        try self.encodeHead(output);
        if (output != .hidden) try self.mark(.head);
    }

    fn encodeHead(self: *Engine, output: Output) !void {
        const s = &self.scratch;
        const state = self.gpu.state;
        switch (output) {
            .greedy => try state.batchLmHeadArgmax(s.mix, s.winner, hidden, bf16, self.heads),
            .logits => for (self.heads, self.score_buffers) |part, scores| {
                try state.batchLmHeadLogits(s.mix, scores, hidden, bf16, part);
            },
            .none, .hidden => {},
        }
    }

    /// Execute immutable projections layer-major. Mutable state is visited
    /// in causal or topological order, independently of the projection batch.
    fn encodeMatrix(self: *Engine, work: *const Matrix, rows: []const MatrixRow, order: MatrixOrder) !void {
        const s = work.slab;
        const state = self.gpu.state;
        const m: u32 = @intCast(rows.len);
        for (self.entries, 0..) |*layer, l| {
            if (l == ple_layer) {
                try self.encodePleProjection(s, m);
                for (rows, work.rows[0..rows.len]) |row, slot| {
                    const prev = if (row.parent) |src| src.ple.tail else row.lane.ple.tail;
                    try self.encodePleRow(slot, row.lane.ple, row.position, prev);
                }
            }
            try self.encodeHcRows(s, layer.attention_hc, m, false, l != 0 and l != ple_layer);
            switch (layer.attention) {
                .gdn => |g| {
                    try self.recordGdnProjections(s, g, m);
                    try self.barrier();
                    var done: usize = 0;
                    if (order == .sequence and m >= 3) {
                        // An odd prefix writes the opposite tail buffer, so
                        // sibling heads can still read the original history.
                        const count = if (m % 2 == 0) m - 1 else m;
                        const start = rows[0].position;
                        const dst = rows[0].lane.entries[l].attention.gdn;
                        const parity = start % 2;
                        if (try state.batchQwenNanoGdnRows(.{
                            .raw = s.raw,
                            .taps = dst.conv,
                            .tail_in = dst.tail[1 - parity],
                            .tail_out = dst.tail[parity],
                            .state_in = dst.recurrent,
                            .state_out = dst.recurrent,
                            .z = s.z,
                            .ba = s.ba,
                            .params = dst.params,
                            .norm = dst.norm,
                            .out = s.ctx,
                        }, start == 0, count)) done = count;
                    }
                    var first = done;
                    for (rows[done..], work.rows[done..rows.len], done..) |row, slot, i| {
                        // Independent lanes and sibling branches can update
                        // their distinct state together. A child only waits
                        // when its parent is in the current group.
                        const ordered = switch (order) {
                            .sequence => i != 0,
                            .independent => false,
                            .tree => for (rows[first..i]) |earlier| {
                                if (row.parent == earlier.lane) break true;
                            } else false,
                        };
                        if (ordered) {
                            try self.barrier();
                            first = i;
                        }
                        const dst = row.lane.entries[l].attention.gdn;
                        const prev = if (row.parent) |src| src.entries[l].attention.gdn else dst;
                        try self.encodeGdnStateRow(slot, dst, row.position, prev);
                    }
                    try self.barrier();
                    try self.recordProjectionRows(g.out, s.ctx, s.delta, m);
                },
                .qsa => |q| {
                    try self.recordProjectionGroup(s.mix, &.{ q.q, q.k, q.v }, &.{ s.raw, s.k, s.v }, m);
                    try self.barrier();
                    if (order == .sequence) {
                        const dst = rows[0].lane.entries[l].attention.qsa;
                        const last = rows[rows.len - 1].position;
                        const phase_words: u32 = @intCast(std.mem.alignForward(usize, @sizeOf(Phase), state.storageBufferAlignment()) / @sizeOf(f32));
                        // Each row publishes disjoint KV positions. All rows
                        // can then attend in parallel against their own prefix.
                        try state.batchQwenNanoQsaPrepareRowsWithKv(.{ s.raw, s.k, s.v, dst.norms, s.phase, s.q_rot, dst.k_cache, dst.v_cache }, last, m, phase_words, self.kv);
                        try self.barrier();
                        try state.batchQwenNanoQsaDecodeRowsWithKv(.{ s.q_rot, dst.k_cache, dst.v_cache, s.raw, s.ctx, s.phase }, last, m, phase_words, self.kv);
                    } else {
                        for (rows, work.rows[0..rows.len]) |row, slot| {
                            const dst = row.lane.entries[l].attention.qsa;
                            if (row.parent) |src| if (row.position != 0) {
                                const prev = src.entries[l].attention.qsa;
                                const bytes = kvCacheBytes(row.position, self.kv);
                                try state.batchCopyResidents(&.{
                                    .{ .source = prev.k_cache, .target = dst.k_cache, .bytes = bytes },
                                    .{ .source = prev.v_cache, .target = dst.v_cache, .bytes = bytes },
                                });
                            };
                            try state.batchQwenNanoQsaPrepareRowsWithKv(.{ slot.raw, slot.k, slot.v, dst.norms, slot.phase, slot.q_rot, dst.k_cache, dst.v_cache }, row.position, 1, rotary / 2 + 1, self.kv);
                        }
                        try self.barrier();
                        for (rows, work.rows[0..rows.len]) |row, slot| {
                            const dst = row.lane.entries[l].attention.qsa;
                            try state.batchQwenNanoQsaDecodeRowsWithKv(.{ slot.q_rot, dst.k_cache, dst.v_cache, slot.raw, slot.ctx, slot.phase }, row.position, 1, rotary / 2 + 1, self.kv);
                        }
                    }
                    try self.barrier();
                    try self.recordProjectionRows(q.out, s.ctx, s.delta, m);
                },
            }
            try self.barrier();
            try self.encodeHcRows(s, layer.mlp_hc, m, false, true);
            try self.encodeMoeRows(s, layer, m, false);
            if (l + 1 == layers or l + 1 == ple_layer) try self.residualRows(s, m);
        }
    }

    fn encodeMatrixOutput(self: *Engine, work: *const Matrix, rows: []const MatrixRow, outputs: []const Output) !void {
        var needed = false;
        var greedy = false;
        for (outputs) |out| {
            needed = needed or out != .none;
            greedy = greedy or out == .greedy;
        }
        if (!needed) return;
        const state = self.gpu.state;
        const m: u32 = @intCast(rows.len);
        try self.encodeHcRows(work.slab, self.final_mix, m, false, false);
        if (greedy) try state.batchLmHeadArgmaxRows(work.slab.mix, work.slab.winner, m, hidden, bf16, self.heads);
        for (rows, outputs, work.rows[0..rows.len]) |row, out, slot| if (out == .logits) {
            for (self.heads, row.lane.score_buffers) |part, scores|
                try state.batchLmHeadLogits(slot.mix, scores, hidden, bf16, part);
        };
    }

    fn readMatrixHidden(self: *Engine, work: *const Matrix, index: usize) !void {
        const bytes = std.mem.asBytes(&self.hidden_state);
        try self.gpu.state.readResident(work.slab.mix, bytes.ptr, bytes.len, index * hidden * 4);
    }

    fn readMatrixOutput(self: *Engine, work: *const Matrix, index: usize, output: Output) !void {
        if (output != .none) try self.readMatrixHidden(work, index);
        switch (output) {
            .none, .hidden => {},
            .greedy => {
                try self.gpu.state.readResident(work.slab.winner, std.mem.asBytes(&self.selected).ptr, 4, index * 4);
                if (self.selected >= vocab) return error.InvalidLogits;
            },
            .logits => try self.readScores(),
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
            .logits => try self.readScores(),
        }
    }

    fn readScores(self: *Engine) !void {
        var offset: usize = 0;
        for (self.heads, self.score_buffers) |part, scores| {
            const dst = std.mem.sliceAsBytes(self.results[offset..][0..part.out]);
            try self.gpu.state.download(scores, dst.ptr, dst.len);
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
    }

    fn project(self: *Engine, p: Projection, x: Id, out: Id) !void {
        try self.recordProjection(p, x, out);
        try self.barrier();
    }

    fn recordProjection(self: *Engine, p: Projection, x: Id, out: Id) !void {
        try self.recordProjectionRows(p, x, out, 1);
    }

    fn recordProjectionRows(self: *Engine, p: Projection, x: Id, out: Id, m: u32) !void {
        try self.gpu.state.batchExl3(.{ x, p.trellis, p.suh, p.svh, p.scales, 0, out }, m, p.k, p.n, p.rate, bf16);
    }

    fn recordProjectionGroup(self: *Engine, x: Id, projections: []const Projection, outputs: []const Id, m: u32) !void {
        if (try self.gpu.state.batchExl3Group(x, projections, outputs, m, false)) return;
        for (projections, outputs) |p, out| try self.recordProjectionRows(p, x, out, m);
    }

    fn barrier(self: *Engine) !void {
        try self.gpu.state.batchBarrier();
    }

    fn encodeHcRows(self: *Engine, s: Scratch, w: Hc, m: u32, profile_blocks: bool, add_residual: bool) !void {
        const state = self.gpu.state;
        if (add_residual) {
            try state.batchQwenHcResidualNorm(s.h, s.delta, s.inject, w.norm, s.hc_normed, m);
        } else {
            try state.batchQwenHcNormRows(s.h, w.norm, s.hc_normed, m);
        }
        try self.barrier();
        if (profile_blocks) try self.mark(.hc_norm);
        try state.batchQwenHcDownRows(s.hc_normed, w.down, s.mid, s.inject, w.inject, m);
        try self.barrier();
        if (profile_blocks) try self.mark(.hc_down);
        try state.batchQwenHcUpRows(s.hc_normed, w.up, s.mid, s.mix, m);
        try self.barrier();
        if (profile_blocks) try self.mark(.hc_up);
    }

    fn residualRows(self: *Engine, s: Scratch, m: u32) !void {
        try self.gpu.state.batchQwenHcResidualRows(s.h, s.delta, s.inject, m);
        try self.barrier();
    }

    fn recordGdnProjections(self: *Engine, s: Scratch, w: Gdn, m: u32) !void {
        const state = self.gpu.state;
        const projections = [2]Projection{ w.qkv, w.z };
        const outputs = [2]Id{ s.raw, s.z };
        if (try state.batchExl3GroupSide(s.mix, &projections, &outputs, m, false, .{ .weight = w.ba, .out = s.ba, .cols = 2 * value_heads })) return;
        try state.batchGemv(s.mix, w.ba, s.ba, m, hidden, 2 * value_heads);
        try self.recordProjectionGroup(s.mix, &projections, &outputs, m);
    }

    fn encodeGdn(self: *Engine, w: Gdn) !void {
        const s = self.scratch;
        try self.recordGdnProjections(s, w, 1);
        try self.barrier();
        try self.mark(.gdn_projections);
        try self.encodeGdnStateRow(s, w, self.position, w);
        try self.barrier();
        try self.mark(.gdn_recurrence);
        try self.project(w.out, s.ctx, s.delta);
        try self.mark(.gdn_out);
    }

    fn encodeGdnStateRow(self: *Engine, s: Scratch, w: Gdn, position: u32, prev: Gdn) !void {
        const state = self.gpu.state;
        const parity = position % 2;
        const reset_step = position == 0;
        if (try state.batchQwenNanoGdnStep(.{
            .raw = s.raw,
            .taps = w.conv,
            .tail_in = prev.tail[1 - parity],
            .tail_out = w.tail[parity],
            .state_in = prev.recurrent,
            .state_out = w.recurrent,
            .z = s.z,
            .ba = s.ba,
            .params = w.params,
            .norm = w.norm,
            .out = s.ctx,
        }, reset_step)) return; // Profile accounts for convolution in the recurrence interval.
        try state.batchQwenNanoGdnPrepareBa(.{ s.raw, w.conv, prev.tail[1 - parity], w.tail[parity], s.gdn_packed, s.ba, w.params }, reset_step);
        try self.barrier();
        try self.mark(.gdn_conv);
        try state.batchQwenNanoGdnRecurFrom(.{ s.gdn_packed, w.recurrent, s.z, w.norm, s.ctx, s.gdn_y }, prev.recurrent, reset_step);
    }

    fn encodeQsa(self: *Engine, w: Qsa) !void {
        const s = self.scratch;
        try self.recordProjectionGroup(s.mix, &.{ w.q, w.k, w.v }, &.{ s.raw, s.k, s.v }, 1);
        try self.barrier();
        try self.mark(.qsa_projections);
        try self.encodeQsaStateRow(s, w, self.position);
        try self.project(w.out, s.ctx, s.delta);
        try self.mark(.qsa_out);
    }

    fn encodeQsaStateRow(self: *Engine, s: Scratch, w: Qsa, position: u32) !void {
        try recordQsaWithKv(self.gpu.state, .{
            .qg = s.raw,
            .key = s.k,
            .value = s.v,
            .norms = w.norms,
            .phase = s.phase,
            .q_rot = s.q_rot,
            .k_cache = w.k_cache,
            .v_cache = w.v_cache,
            .out = s.ctx,
        }, position, self.kv);
        try self.mark(.qsa_attention);
    }

    fn encodePle(self: *Engine) !void {
        try self.encodePleProjection(self.scratch, 1);
        return self.encodePleRow(self.scratch, self.ple, self.position, self.ple.tail);
    }

    fn encodePleProjection(self: *Engine, s: Scratch, m: u32) !void {
        const state = self.gpu.state;
        try state.batchGemvRound(s.ple_in, self.ple.key, s.ple_gv, m, hidden, hc_width, true);
        try state.batchGemvRound(s.ple_in, self.ple.value, s.ple_v, m, hidden, hidden, true);
        try self.barrier();
    }

    fn encodePleRow(self: *Engine, s: Scratch, w: Ple, position: u32, prev_tail: [2]Id) !void {
        const state = self.gpu.state;
        const parity = position % 2;
        try state.batchRmsNormRound(s.h, w.norm_query, s.normed, streams, hidden, eps, 1, true, true);
        try self.barrier();
        try state.batchRmsNormRound(s.ple_gv, w.norm_key, s.ple_gv, streams, hidden, eps, 1, true, true);
        try self.barrier();
        try state.batchFeatureMixRound(.{ s.ple_gv, s.normed, s.ple_v, s.ple_nv }, streams, hidden, 1, true);
        try self.barrier();
        try state.batchRmsNormRound(s.ple_nv, w.norm_conv, s.ple_gv, streams, hidden, eps, 1, true, true);
        try self.barrier();
        try state.batchGdnConv(.{ s.ple_gv, w.conv, if (position == 0) 0 else prev_tail[1 - parity], w.tail[parity], s.ple_conv }, hc_width, taps, bf16, ple_dilation);
        try state.batchVec(.{ s.h, s.ple_nv, 0, s.h }, 0, 1, hc_width, 1, bf16, 0);
        try self.barrier();
        try state.batchVec(.{ s.h, s.ple_conv, 0, s.h }, 0, 1, hc_width, 1, bf16, 0);
        try self.barrier();
    }

    fn encodeMoeRows(self: *Engine, s: Scratch, w: *const Layer, m: u32, isolate_router: bool) !void {
        const state = self.gpu.state;
        const shared_projections = [2]Projection{ w.shared_gate, w.shared_up };
        const outputs = [2]Id{ s.sh_mid, 0 };
        const paired = !isolate_router and try state.batchExl3GroupSide(s.mix, &shared_projections, &outputs, m, true, .{
            .weight = w.router,
            .out = s.r_logits,
            .cols = experts + 1,
        });
        if (!paired) {
            try state.batchGemv(s.mix, w.router, s.r_logits, m, hidden, experts + 1);
            if (isolate_router) {
                // Isolate the router in timestamp runs. Ordinary decode
                // overlaps it with the shared-expert dot groups.
                try self.barrier();
                try state.batchRouterStrided(.{ s.r_logits, 0, s.r_ids, s.r_weights }, m, experts, experts + 1, top_k, 0, 1);
                try self.barrier();
                try self.mark(.moe_router);
            }
            if (!try state.batchExl3Group(s.mix, &shared_projections, &outputs, m, true)) {
                try self.recordProjectionRows(w.shared_gate, s.mix, s.sh_gate, m);
                try self.recordProjectionRows(w.shared_up, s.mix, s.sh_up, m);
                try self.barrier();
                try state.batchPointwise(s.sh_gate, s.sh_up, s.sh_mid, 3, m, intermediate, 0, 0, bf16 << 2);
            }
        }
        if (!isolate_router) {
            // Top-k can run before shared down. The group has already ordered
            // router GEMV against it at the dot/finish boundary.
            try state.batchRouterStrided(.{ s.r_logits, 0, s.r_ids, s.r_weights }, m, experts, experts + 1, top_k, 0, 1);
        }
        try self.barrier();
        const shared_dot = try state.batchExl3SharedDownDot(s.sh_mid, w.shared_down, s.sh_out, m);
        if (shared_dot == null) try self.recordProjectionRows(w.shared_down, s.sh_mid, s.sh_out, m);
        if (isolate_router) {
            try self.barrier();
            try self.mark(.moe_shared);
        }
        const bank = w.routed;
        try state.batchIndexedExl3Shared(.{ s.mix, bank.gate, bank.down, 0, bank.lut, s.r_ids, s.r_weights, s.delta, 0 }, .{
            .in = hidden,
            .out = hidden,
            .intermediate = intermediate,
            .experts = experts,
            .top_k = top_k,
            .flags = 0,
            .modes = bf16 | bf16 << 2 | bf16 << 4 | bf16 << 6 | bf16 << 10,
        }, m, s.sh_out, s.r_logits, shared_dot);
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
            .tail = .{ try self.buffer(ple_tail_words), try self.buffer(ple_tail_words) },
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
                .k_cache = try self.allocKvCache(),
                .v_cache = try self.allocKvCache(),
            } } else .{ .gdn = .{
                .qkv = try self.loadProjection(file, i, "linear_attn.in_proj_qkv", hidden, gdn_qkv),
                .z = try self.loadProjection(file, i, "linear_attn.in_proj_z", hidden, gdn_out),
                .out = try self.loadProjection(file, i, "linear_attn.out_proj", gdn_out, hidden),
                .ba = try self.loadGdnBa(file, layer),
                .conv = try self.transposedConv(file, layer, ".linear_attn.conv1d.weight", gdn_qkv),
                .params = try self.gdnParams(file, layer),
                .norm = try self.f32Weight(try withSuffix(file, layer, ".linear_attn.norm.weight", .bf16, &.{gdn_dim})),
                .tail = .{ try self.buffer(gdn_tail_words), try self.buffer(gdn_tail_words) },
                .recurrent = try self.buffer(gdn_state_words),
            } },
            .mlp_hc = try self.loadHc(file, mhc, true),
            .router = try self.loadRouter(file, layer),
            .shared_gate = try self.loadProjection(file, i, "mlp.shared_expert.gate_proj", hidden, intermediate),
            .shared_up = try self.loadProjection(file, i, "mlp.shared_expert.up_proj", hidden, intermediate),
            .shared_down = try self.loadProjection(file, i, "mlp.shared_expert.down_proj", intermediate, hidden),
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

    fn loadGdnBa(self: *Engine, file: *const File, prefix: []const u8) !Id {
        const shape = &.{ value_heads, hidden };
        const a = try withSuffix(file, prefix, ".linear_attn.in_proj_a.weight", .bf16, shape);
        const b = try withSuffix(file, prefix, ".linear_attn.in_proj_b.weight", .bf16, shape);
        const bytes = try std.mem.concat(self.allocator, u8, &.{ a.bytes, b.bytes });
        defer self.allocator.free(bytes);
        return self.upload(bytes);
    }

    fn loadRouter(self: *Engine, file: *const File, prefix: []const u8) !Id {
        const routed = try withSuffix(file, prefix, ".mlp.gate.weight", .bf16, &.{ experts, hidden });
        const shared = try withSuffix(file, prefix, ".mlp.shared_expert_gate.weight", .bf16, &.{ 1, hidden });
        const bytes = try std.mem.concat(self.allocator, u8, &.{ routed.bytes, shared.bytes });
        defer self.allocator.free(bytes);
        return self.upload(bytes);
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
        // Check the two descriptor ranges independently, including the
        // expanded FP32 vectors, before allocating either large CPU slab.
        const packed_pairs = try self.allocator.alloc([2]Packed, experts);
        defer self.allocator.free(packed_pairs);
        var gate_bytes: usize = 0;
        var down_bytes: usize = 0;
        for (packed_pairs, 0..) |*pair, expert| {
            var storage: [96]u8 = undefined;
            const gu = try std.fmt.bufPrint(&storage, "layers.{d}.experts.{d}.gate_up", .{ i, expert });
            pair[0] = try readPacked(&file, gu, hidden, 2 * intermediate, true);
            gate_bytes = try pair[0].slabEnd(gate_bytes, range);
            const dn = try std.fmt.bufPrint(&storage, "layers.{d}.experts.{d}.down", .{ i, expert });
            pair[1] = try readPacked(&file, dn, intermediate, hidden, true);
            down_bytes = try pair[1].slabEnd(down_bytes, range);
        }
        try gate.bytes.ensureTotalCapacityPrecise(self.allocator, gate_bytes);
        try down.bytes.ensureTotalCapacityPrecise(self.allocator, down_bytes);
        var lookup: [experts][3][8]u32 = undefined;
        for (&lookup, packed_pairs) |*entry, pair| {
            entry[0] = try gate.append(pair[0]);
            entry[1] = try down.append(pair[1]);
            entry[2] = @splat(std.math.maxInt(u32));
        }
        return .{ .gate = try self.upload(gate.bytes.items), .down = try self.upload(down.bytes.items), .lut = try self.upload(std.mem.asBytes(&lookup)) };
    }
};

test "Vulkan prefix snapshots account for packed KV and preserve M-RoPE state without a GPU" {
    if (comptime !vk.enabled) return error.SkipZigTest;
    const t = std.testing;
    const Transfer = struct {
        regions: []const PrefixLayout.Region,
        count: usize = 0,
        fail_at: ?usize = null,

        fn check(self: *@This(), id: Id, bytes: usize, offset: usize) !u8 {
            if (self.fail_at == self.count) return error.TestTransferFailed;
            const region = self.regions[self.count];
            try t.expectEqual(region.id, id);
            try t.expectEqual(region.bytes, bytes);
            try t.expectEqual(@as(usize, 0), offset);
            self.count += 1;
            return @intCast(self.count);
        }

        fn readResident(self: *@This(), id: Id, out: [*]u8, bytes: usize, offset: usize) !void {
            @memset(out[0..bytes], try self.check(id, bytes, offset));
        }

        fn writeResident(self: *@This(), id: Id, in: [*]const u8, bytes: usize, offset: usize) !void {
            try t.expect(std.mem.allEqual(u8, in[0..bytes], try self.check(id, bytes, offset)));
        }
    };
    var src: Engine = undefined;
    var dst: Engine = undefined;
    var src_layers: [layers]Layer = undefined;
    var dst_layers: [layers]Layer = undefined;
    var src_ids = [_]u32{ 17, 26, 42, 99 };
    var dst_ids: [4]u32 = undefined;
    var src_scores = [_]f32{ -1, 3, 0.25 };
    var dst_scores: [3]f32 = undefined;
    for ([_]*Engine{ &src, &dst }, [_]*[layers]Layer{ &src_layers, &dst_layers }, [_][]u32{ &src_ids, &dst_ids }, [_][]f32{ &src_scores, &dst_scores }, [_]Id{ 0, 1000 }) |lane, entries, history, results, base| {
        lane.allocator = t.allocator;
        lane.snapshot_owner = 7;
        lane.capacity = @intCast(history.len);
        lane.history = history;
        lane.results = results;
        lane.entries = entries;
        lane.ple.tail = .{ base + 1, base + 2 };
        lane.other_lanes = &.{};
        for (entries, 0..) |*entry, i| {
            var q: Qsa = undefined;
            q.k_cache = base + 10 + 2 * i;
            q.v_cache = q.k_cache + 1;
            entry.attention = .{ .qsa = q };
        }
        var g: Gdn = undefined;
        g.tail = .{ base + 3, base + 4 };
        g.recurrent = base + 5;
        entries[0].attention = .{ .gdn = g };
        lane.resetSequence();
    }
    try t.expectError(error.InvalidLane, src.snapshotBytes(1));
    try t.expectError(error.EmptyPrefix, src.snapshotBytes(0));
    src.needs_reset = true;
    try t.expectError(error.VulkanSequenceRequiresReset, src.snapshotBytes(0));
    src.needs_reset = false;
    src.selected = 1;
    src.hidden_state = @splat(1.25);

    for ([_]vk.NanoKv{ .bf16, .q8, .q4 }, [_]usize{ 2048, 544, 288 }) |kv, stride| {
        src.kv = kv;
        dst.kv = kv;
        for ([_]Output{ .none, .hidden, .greedy, .logits }, [_]u32{ 1, 2, 3, 4 }) |output, position| {
            src.position = position;
            src.rope_delta = if (position == 1) 3 else -1;
            src.current_output = output;
            const layout = try src.snapshotLayout();
            const parity = (position - 1) % 2;
            const kv_bytes = @as(usize, position) * stride;
            try t.expectEqual(PrefixLayout.Region{ .id = 1 + parity, .bytes = hc_width * (taps - 1) * ple_dilation * 4 }, layout.buffers[0]);
            try t.expectEqual(PrefixLayout.Region{ .id = 3 + parity, .bytes = gdn_qkv * (taps - 1) * 4 }, layout.buffers[1]);
            try t.expectEqual(PrefixLayout.Region{ .id = 5, .bytes = gdn_out * gdn_dim * 4 }, layout.buffers[2]);
            try t.expectEqual(PrefixLayout.Region{ .id = 12, .bytes = kv_bytes }, layout.buffers[3]);
            try t.expectEqual(PrefixLayout.Region{ .id = 13, .bytes = kv_bytes }, layout.buffers[4]);
            const output_bytes: usize = switch (output) {
                .none => 0,
                .hidden, .greedy => hidden * 4,
                .logits => (hidden + src_scores.len) * 4,
            };
            const required = try src.snapshotBytes(0);
            try t.expectEqual(@as(usize, position) * 4 + output_bytes + (ple_tail_words + gdn_tail_words + gdn_state_words) * 4 + (layers - 1) * 2 * kv_bytes, required);

            var read: Transfer = .{ .regions = &layout.buffers };
            try t.expectError(error.SnapshotBudgetExceeded, src.capturePrefix(&read, required - 1));
            try t.expectEqual(@as(usize, 0), read.count);
            read.fail_at = 1;
            try t.expectError(error.TestTransferFailed, src.capturePrefix(&read, required));
            read.count = 0;
            read.fail_at = null;
            var snap = try src.capturePrefix(&read, required);
            defer snap.deinit();
            try t.expectEqual(@as(usize, position), snap.tokenCount());
            try t.expectEqual(required, snap.byteSize());
            try t.expectEqual(kv, snap.kv);
            try t.expectEqual(src.rope_delta, snap.rope_delta);
            try t.expectEqual(layout.buffers.len, read.count);

            const dest_layout = try PrefixLayout.init(&dst, position, output);
            var write: Transfer = .{ .regions = &dest_layout.buffers };
            dst.resetSequence();
            @memset(&dst_ids, 0);
            dst.snapshot_owner = 8;
            try t.expectError(error.InvalidPrefixSnapshot, dst.installPrefix(&write, &snap));
            dst.snapshot_owner = src.snapshot_owner;
            var wrong_kv = snap;
            wrong_kv.kv = if (kv == .bf16) .q8 else .bf16;
            try t.expectError(error.InvalidPrefixSnapshot, dst.installPrefix(&write, &wrong_kv));
            var truncated = snap;
            truncated.data.len -= 1;
            try t.expectError(error.InvalidPrefixSnapshot, dst.installPrefix(&write, &truncated));
            try t.expectEqual(@as(usize, 0), write.count);
            try t.expect(!dst.needs_reset);

            write.fail_at = 1;
            try t.expectError(error.TestTransferFailed, dst.installPrefix(&write, &snap));
            try t.expect(dst.needs_reset);
            try t.expectEqual(@as(u32, 0), dst.position);
            try t.expectEqual(@as(i32, 0), dst.rope_delta);
            write.count = 0;
            write.fail_at = null;
            try dst.installPrefix(&write, &snap);
            try t.expectEqual(dest_layout.buffers.len, write.count);
            try t.expectEqual(position, dst.position);
            // The next text token uses the same logical angle after the restore.
            var source_phase: Phase = undefined;
            var restored_phase: Phase = undefined;
            scalarPhase(&source_phase, src.position, src.rope_delta);
            scalarPhase(&restored_phase, dst.position, dst.rope_delta);
            try t.expectEqualSlices(f32, &source_phase, &restored_phase);
            try t.expectEqual(output, dst.current_output);
            try t.expectEqualSlices(u32, src_ids[0..position], dst_ids[0..position]);
            try t.expect(std.mem.allEqual(u32, dst_ids[position..], 0));
            try t.expect(!dst.needs_reset);
            if (output == .none) {
                try t.expectEqual(null, dst.hiddenState());
            } else {
                try t.expectEqualSlices(f32, &src.hidden_state, dst.hiddenState().?);
            }
            if (output == .greedy or output == .logits) try t.expectEqual(src.selected, dst.winner());
            if (output == .logits) try t.expectEqualSlices(f32, &src_scores, dst.logits());
        }
    }
}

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

const Packed = struct {
    trellis: []const u8,
    suh: safetensors.Tensor,
    svh: safetensors.Tensor,
    scales: safetensors.Tensor,
    rate: u32,

    fn slabEnd(p: Packed, offset: usize, limit: u32) !usize {
        return expertSlabEnd(offset, limit, p.trellis.len, .{ p.suh.bytes.len, p.svh.bytes.len, p.scales.bytes.len });
    }
};

fn packedRate(t: safetensors.Tensor, k: u32, n: u32, routed: bool) ?u32 {
    if (t.dtype != .i16 or k == 0 or n == 0 or k % 16 != 0 or n % 16 != 0 or
        t.shape.len != 3 or t.shape[0] != k / 16 or t.shape[1] != n / 16) return null;
    const words = t.shape[2];
    // A 16x16 tile stores 16 I16 words per bit/weight; shaders use rate_x2.
    switch (words) {
        16, 24, 32, 40, 56 => if (!routed) return null,
        48, 64 => {},
        80, 96 => if (routed) return null,
        else => return null,
    }
    return @intCast(words / 8);
}

fn readPacked(file: *const File, stem: []const u8, k: u32, n: u32, routed: bool) !Packed {
    var name: [256]u8 = undefined;
    const key = try std.fmt.bufPrint(&name, "{s}.trellis", .{stem});
    const t = try file.get(key);
    const rate = packedRate(t, k, n, routed) orelse {
        std.log.err("{s}: invalid EXL3 trellis {s} {any}", .{ key, @tagName(t.dtype), t.shape });
        return error.InvalidTensorShape;
    };
    return .{
        .trellis = t.bytes,
        .suh = try withSuffix(file, stem, ".suh", .f16, &.{k}),
        .svh = try withSuffix(file, stem, ".svh", .f16, &.{n}),
        .scales = try withSuffix(file, stem, ".out_scales", .f16, &.{n}),
        .rate = rate,
    };
}

fn expertSlabEnd(offset: usize, limit: u32, trellis_bytes: usize, f16_bytes: [3]usize) !usize {
    const invalid = error.VulkanExpertSlabExceedsStorageRange;
    if ((offset | trellis_bytes) % 4 != 0 or offset > limit or trellis_bytes > limit - offset) return invalid;
    var end = offset + trellis_bytes;
    for (f16_bytes) |len| {
        if (len % 2 != 0 or len > (limit - end) / 2) return invalid;
        end += len * 2;
    }
    return end;
}

const Slab = struct {
    bytes: std.ArrayList(u8) = .empty,
    limit: u32,
    allocator: Allocator,

    fn append(self: *Slab, p: Packed) ![8]u32 {
        const start = self.bytes.items.len;
        const end = try p.slabEnd(start, self.limit);
        const dst = try self.bytes.addManyAsSlice(self.allocator, end - start);
        @memcpy(dst[0..p.trellis.len], p.trellis);
        var pos = p.trellis.len;
        var entry: [8]u32 = .{ @intCast(start / 4), 0, 0, 0, p.rate, 0xffffffff, 0xffffffff, 0 };
        for ([_]safetensors.Tensor{ p.suh, p.svh, p.scales }, entry[1..4]) |input, *offset| {
            offset.* = @intCast((start + pos) / 4);
            for (0..input.bytes.len / 2) |i| {
                std.mem.writeInt(u32, dst[pos..][0..4], @bitCast(f16At(input.bytes, i)), .little);
                pos += 4;
            }
        }
        return entry;
    }
};

test "Vulkan checkpoint EXL3 trellis shape accepts exactly the routed and dense rates" {
    const expect = std.testing.expectEqual;
    var t: safetensors.Tensor = .{ .dtype = .i16, .shape = undefined, .bytes = &.{}, .offset = 0 };
    for (0..145) |words| {
        t.shape = &.{ 8, 24, words };
        const routed: ?u32 = switch (words) {
            16 => 2,
            24 => 3,
            32 => 4,
            40 => 5,
            48 => 6,
            56 => 7,
            64 => 8,
            else => null,
        };
        const dense: ?u32 = switch (words) {
            48 => 6,
            64 => 8,
            80 => 10,
            96 => 12,
            else => null,
        };
        try expect(routed, packedRate(t, 128, 384, true));
        try expect(dense, packedRate(t, 128, 384, false));
    }
    for ([_][]const usize{ &.{}, &.{8}, &.{ 8, 24 }, &.{ 8, 24, 64, 1 }, &.{ 24, 8, 64 }, &.{ 8, 23, 64 }, &.{ 9, 24, 64 } }) |shape| {
        t.shape = shape;
        try expect(null, packedRate(t, 128, 384, true));
        try expect(null, packedRate(t, 128, 384, false));
    }
    t.shape = &.{ 8, 24, 64 };
    try expect(null, packedRate(t, 129, 384, true));
    try expect(null, packedRate(t, 128, 385, false));
    t.shape = &.{ 0, 0, 64 };
    try expect(null, packedRate(t, 0, 0, true));
    t.shape = &.{ 8, 24, 64 };
    for ([_]DType{ .f16, .u16, .i32 }) |dtype| {
        t.dtype = dtype;
        try expect(null, packedRate(t, 128, 384, true));
        try expect(null, packedRate(t, 128, 384, false));
    }
}

test "Vulkan checkpoint EXL3 loads mixed routed and dense rates from safetensors" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.Io.Dir.path.join(a, &.{ std.testing.TmpDir.parent_dir_path, &tmp.sub_path, "projection" });
    defer a.free(path);
    for ([_]usize{ 16, 24, 32, 40, 48, 56, 64, 80, 96 }) |words| {
        const k = 128;
        const n = 256;
        const trellis_end = (k / 16) * (n / 16) * words * 2;
        const suh_end = trellis_end + k * 2;
        const svh_end = suh_end + n * 2;
        const end = svh_end + n * 2;
        const header = try std.fmt.allocPrint(a,
            \\{{"proj.trellis":{{"dtype":"I16","data_offsets":[0,{d}],"shape":[8,16,{d}]}},
            \\"proj.suh":{{"dtype":"F16","data_offsets":[{d},{d}],"shape":[128]}},
            \\"proj.svh":{{"dtype":"F16","data_offsets":[{d},{d}],"shape":[256]}},
            \\"proj.out_scales":{{"dtype":"F16","data_offsets":[{d},{d}],"shape":[256]}}}}
        , .{ trellis_end, words, trellis_end, suh_end, suh_end, svh_end, svh_end, end });
        defer a.free(header);
        // Odd header lengths deliberately exercise unaligned data offsets.
        const header_len = header.len | 1;
        const contents = try a.alloc(u8, 8 + header_len + end);
        defer a.free(contents);
        std.mem.writeInt(u64, contents[0..8], header_len, .little);
        @memcpy(contents[8..][0..header.len], header);
        @memset(contents[8 + header.len .. 8 + header_len], ' ');
        const data = contents[8 + header_len ..];
        @memset(data[0..trellis_end], @intCast(words));
        @memset(data[trellis_end..suh_end], 0x11);
        @memset(data[suh_end..svh_end], 0x22);
        @memset(data[svh_end..end], 0x33);
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "projection", .data = contents });
        {
            var file = try File.open(a, path);
            defer file.deinit();
            for ([_]bool{ true, false }) |routed| {
                if (if (routed) words > 64 else words < 48 or words == 56) continue;
                const p = try readPacked(&file, "proj", k, n, routed);
                try std.testing.expectEqual(words / 8, p.rate);
                try std.testing.expectEqualSlices(u8, data[0..trellis_end], p.trellis);
                try std.testing.expectEqualSlices(u8, data[trellis_end..suh_end], p.suh.bytes);
                try std.testing.expectEqualSlices(u8, data[suh_end..svh_end], p.svh.bytes);
                try std.testing.expectEqualSlices(u8, data[svh_end..end], p.scales.bytes);
            }
            try std.testing.expectError(error.TensorNotFound, readPacked(&file, "absent", k, n, true));
        }
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "projection", .data = contents[0 .. contents.len - 1] });
        try std.testing.expectError(error.InvalidOffsets, File.open(a, path));
    }
}

test "Vulkan checkpoint EXL3 expert slabs size mixed rates independently" {
    const MiB = 1024 * 1024;
    // Synthetic 2.8125 bpw Ultra-style layer. Disk payload uses FP16
    // vectors; Vulkan descriptors must fit the larger FP32 upload spans.
    var gate: usize = 0;
    var down: usize = 0;
    for (0..experts) |expert| {
        const rate: usize = if (expert < 128) 4 else if (expert < 224) 7 else 8;
        gate = try expertSlabEnd(gate, 256 * MiB, hidden * (2 * intermediate) * rate / 16, .{ 2 * hidden, 4 * intermediate, 4 * intermediate });
        down = try expertSlabEnd(down, 256 * MiB, intermediate * hidden * rate / 16, .{ 2 * intermediate, 2 * hidden, 2 * hidden });
    }
    try std.testing.expectEqual(184 * MiB, gate);
    try std.testing.expectEqual(94 * MiB + MiB / 2, down);
    try std.testing.expect(gate + down > 256 * MiB);
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(0, 128 * MiB, gate, .{ 0, 0, 0 }));
    // A bank can also contain all 4-bpw gate/up records. Even a 256-MiB
    // device range would then be too small once the FP32 vectors are added.
    const gate_4bpw = experts * hidden * (2 * intermediate) / 2;
    const gate_vectors_f16 = experts * 2 * (hidden + 4 * intermediate);
    try std.testing.expectEqual(260 * MiB, try expertSlabEnd(0, 260 * MiB, gate_4bpw, .{ gate_vectors_f16, 0, 0 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(0, 256 * MiB, gate_4bpw, .{ gate_vectors_f16, 0, 0 }));
    try std.testing.expectEqual(gate, try expertSlabEnd(0, @intCast(gate), gate - 8, .{ 2, 0, 2 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(0, @intCast(gate - 1), gate - 8, .{ 2, 0, 2 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(3, 32, 4, .{ 2, 2, 2 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(0, 32, 3, .{ 2, 2, 2 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(0, 32, 4, .{ 3, 2, 2 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(0, 32, 4, .{ std.math.maxInt(usize) - 1, 2, 2 }));
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, expertSlabEnd(36, 32, 4, .{ 2, 2, 2 }));
}

test "Vulkan QSA KV formats validate and account for storage-buffer range" {
    if (!vk.enabled) return error.SkipZigTest;
    const t = std.testing;
    for (0..256) |n| switch (n) {
        16, 8, 4 => try t.expectEqual(n, @backingInt(try vk.NanoKv.fromBits(@intCast(n)))),
        else => try t.expectError(error.InvalidKvBits, vk.NanoKv.fromBits(@intCast(n))),
    };
    for ([_]vk.NanoKv{ .bf16, .q8, .q4 }, [_]usize{ 2048, 544, 288 }) |kv, stride| {
        const bytes = 4096 * stride;
        try t.expectEqual(stride, kvCacheBytes(1, kv));
        try t.expectEqual(bytes, kvCacheBytes(4096, kv));
        try checkKvStorageRange(4096, kv, @intCast(bytes));
        try t.expectError(error.VulkanContextExceedsStorageRange, checkKvStorageRange(4096, kv, @intCast(bytes - 1)));
    }
    const range = 128 * 1024 * 1024;
    try t.expectError(error.VulkanContextExceedsStorageRange, checkKvStorageRange(131_072, .bf16, range));
    try checkKvStorageRange(131_072, .q8, range);
    try t.expectError(error.VulkanContextExceedsStorageRange, checkKvStorageRange(262_144, .q8, range));
    try checkKvStorageRange(262_144, .q4, range);
}

test "Vulkan vision packs interleaved M-RoPE angles into the existing physical QSA row" {
    const t = std.testing;
    var packed_phase: Phase = undefined;
    const coords: mrope.Position = .{ 13, 29, 47 };
    const physical: u32 = 91;
    axialPhase(&packed_phase, physical, coords);
    const ref = try mrope.phase(coords);
    for (packed_phase[0..32], ref, 0..) |angle, expected, i| {
        // Compare both the actual angles and the rotation used by the shader.
        const frequency = std.math.pow(f64, 10_000_000, -@as(f64, @floatFromInt(i)) / 32.0);
        const expected_angle: f32 = @floatCast(@as(f64, @floatFromInt(coords[i % 3])) * frequency);
        try t.expectApproxEqRel(expected_angle, angle, 2e-7);
        try t.expectApproxEqAbs(expected.cos, @cos(angle), 2e-6);
        try t.expectApproxEqAbs(expected.sin, @sin(angle), 2e-6);
    }
    try t.expectEqual(physical, @as(u32, @bitCast(packed_phase[32])));
    try t.expectEqual(33 * 4, @sizeOf(Phase));

    var scalar: Phase = undefined;
    scalarPhase(&scalar, physical, 0);
    axialPhase(&packed_phase, physical, @splat(physical));
    try t.expectEqualSlices(f32, &scalar, &packed_phase);
    for (scalar[0..32], 0..) |angle, i| {
        const old_angle = @as(f32, @floatFromInt(physical)) * @as(f32, @floatCast(std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / rotary)));
        try t.expectEqual(old_angle, angle);
    }
}

test "Vulkan vision embedding rows retain feature offsets across slabs and fill all HC streams" {
    const t = std.testing;
    const count = prefill_chunk + 2;
    const positions: [count]mrope.Position = @splat(.{ 3, 5, 6 });
    const rows = [_]usize{ 1, prefill_chunk - 1, prefill_chunk, count - 1 };
    var features: [rows.len * hidden]f32 = @splat(0);
    for (0..rows.len) |i| {
        // BF16 midpoint with odd low BF16 bit rounds up (ties to even).
        features[i * hidden] = @bitCast(@as(u32, 0x3f818000));
        features[(i + 1) * hidden - 1] = @floatFromInt(i + 2);
    }
    var it = try VisionRows.init(.{ .positions = &positions, .rows = &rows, .features = &features }, count, 10, 0);
    var n: usize = 0;
    for (0..count) |i| {
        const row = it.next();
        try t.expectEqual(positions[i], row.position);
        if (row.feature) |feature| {
            try t.expectEqual(rows[n], i);
            try t.expectEqual(&features[n * hidden], &feature[0]);
            var h: [hc_width]f32 = @splat(-1);
            visionEmbedding(&h, feature);
            try t.expectEqual(@as(u32, 0x3f820000), @as(u32, @bitCast(h[0])));
            try t.expectEqual(@as(f32, 0), h[1]);
            try t.expectEqual(@as(f32, @floatFromInt(n + 2)), h[hidden - 1]);
            for (1..streams) |s| try t.expectEqualSlices(f32, h[0..hidden], h[s * hidden ..][0..hidden]);
            n += 1;
        } else try t.expect(std.mem.indexOfScalar(usize, &rows, i) == null);
    }
    try t.expectEqual(rows.len, n);
}

test "Vulkan vision decode offset matches CPU prompt expansion across slices and clears on reset" {
    const t = std.testing;
    const tokens = [_]u32{ 9, 1, 2, 2, 2, 2, 8, 1, 3, 3, 3, 3, 7 };
    var positions = try mrope.positionIds(t.allocator, &tokens, &.{.{ .t = 1, .h = 4, .w = 4 }}, &.{.{ .t = 2, .h = 2, .w = 4 }}, 2, .{ .start = 1, .image = 2, .video = 3 });
    defer positions.deinit(t.allocator);
    const rows = [_]usize{ 2, 3, 4, 5, 8, 9, 10, 11 };
    const features: [rows.len * hidden]f32 = @splat(0);
    const prompt: VisionPrompt = .{ .positions = positions.values, .rows = &rows, .features = &features };
    const whole = try VisionRows.init(prompt, tokens.len, 0, 0);
    try t.expectEqual(positions.delta, whole.delta);
    // Split the real expanded prompt inside a video and end on text alone.
    const head = try VisionRows.init(.{ .positions = positions.values[0..9], .rows = rows[0..5], .features = features[0 .. 5 * hidden] }, 9, 0, 0);
    const body = try VisionRows.init(.{ .positions = positions.values[9..12], .rows = &.{ 0, 1, 2 }, .features = features[5 * hidden ..] }, 3, 9, head.delta);
    const tail = try VisionRows.init(.{ .positions = positions.values[12..], .rows = &.{}, .features = &.{} }, 1, 12, body.delta);
    try t.expectEqual(whole.delta, tail.delta);

    // Slice immediately after a high W coordinate, then continue with a
    // smaller current maximum: do not rewind the next logical position.
    const first = try VisionRows.init(.{ .positions = &.{.{ 2, 2, 6 }}, .rows = &.{0}, .features = features[0..hidden] }, 1, 3, 0);
    const second = try VisionRows.init(.{ .positions = &.{.{ 2, 3, 2 }}, .rows = &.{0}, .features = features[hidden..][0..hidden] }, 1, 4, first.delta);
    try t.expectEqual(@as(i32, 7), 5 + second.delta);

    var phase: Phase = undefined;
    scalarPhase(&phase, tokens.len, whole.delta);
    try t.expectEqual(@as(f32, 9), phase[0]);
    try t.expectEqual(@as(u32, tokens.len), @as(u32, @bitCast(phase[32])));
    scalarPhase(&phase, tokens.len + 1, whole.delta);
    try t.expectEqual(@as(f32, 10), phase[0]);
    var lane: Engine = undefined;
    lane.rope_delta = whole.delta;
    lane.position = tokens.len;
    lane.resetSequence();
    try t.expectEqual(@as(i32, 0), lane.rope_delta);
    try t.expectEqual(@as(u32, 0), lane.position);
}

test "Vulkan vision validates sparse slice shape before consuming rows" {
    const t = std.testing;
    var prompt: VisionPrompt = .{ .positions = &.{ .{ 1, 1, 2 }, .{ 3, 3, 3 } }, .rows = &.{1}, .features = &.{} };
    try t.expectError(error.InvalidVisionPrompt, VisionRows.init(prompt, 1, 0, 0));
    try t.expectError(error.InvalidVisionPrompt, VisionRows.init(prompt, 2, 0, 0));
    const features: [2 * hidden]f32 = @splat(0);
    prompt.features = features[0..hidden];
    prompt.rows = &.{2};
    try t.expectError(error.InvalidVisionPrompt, VisionRows.init(prompt, 2, 0, 0));
    prompt.features = &features;
    prompt.rows = &.{ 1, 1 };
    try t.expectError(error.InvalidVisionPrompt, VisionRows.init(prompt, 2, 0, 0));
    prompt.rows = &.{ 1, 0 };
    try t.expectError(error.InvalidVisionPrompt, VisionRows.init(prompt, 2, 0, 0));

    prompt.rows = &.{1};
    var nonfinite: [hidden]f32 = @splat(0);
    nonfinite[hidden - 1] = std.math.nan(f32);
    prompt.features = &nonfinite;
    try t.expectError(error.InvalidVisionFeature, VisionRows.init(prompt, 2, 0, 0));
    prompt.rows = &.{};
    prompt.features = &.{};
    _ = try VisionRows.init(prompt, 2, 0, 0); // text-only suffix of a media request
    for ([_]i64{ -1, native_shape.context_limit }) |invalid| {
        prompt.positions = &.{ .{ 1, invalid, 2 }, .{ 3, 3, 3 } };
        try t.expectError(error.InvalidVisionPosition, VisionRows.init(prompt, 2, 0, 0));
    }
}

test "Vulkan checkpoint EXL3 expert LUT stores word offsets, per-entry rates and FP32 vectors" {
    const Tensor = safetensors.Tensor;
    const a = std.testing.allocator;
    var slab: Slab = .{ .limit = 36, .allocator = a };
    defer slab.bytes.deinit(a);
    const scalar: Tensor = .{ .dtype = .f16, .shape = &.{1}, .bytes = &.{ 0, 0x3c }, .offset = 0 };
    var p: Packed = .{ .trellis = &.{ 1, 2, 3, 4 }, .suh = scalar, .svh = scalar, .scales = scalar, .rate = 3 };
    try std.testing.expectEqual([8]u32{ 0, 1, 2, 3, 3, 0xffffffff, 0xffffffff, 0 }, try slab.append(p));
    p.rate = 7;
    try std.testing.expectEqual([8]u32{ 4, 5, 6, 7, 7, 0xffffffff, 0xffffffff, 0 }, try slab.append(p));
    // The trellis alone would fit; failure must not append a partial record.
    try std.testing.expectError(error.VulkanExpertSlabExceedsStorageRange, slab.append(p));
    const one = &.{ 1, 2, 3, 4, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f };
    try std.testing.expectEqualSlices(u8, one, slab.bytes.items[0..16]);
    try std.testing.expectEqualSlices(u8, one, slab.bytes.items[16..]);
}
