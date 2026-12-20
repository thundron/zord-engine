//! Single-encoder inference graph for the Nano-EXL3 35B-A3B checkpoint.
const std = @import("std");
const metal = @import("metal.zig");
const exl3 = @import("exl3.zig");
const shape = @import("qwen4_native.zig");
const checkpoint = @import("qwen4_model.zig");
const Model = checkpoint.Model;
const config = @import("qwen4_config.zig");
const Config = config.Config;
const Hple = @import("hple.zig").Hple;
const speculative = @import("speculative.zig");
const B = metal.Binding;

test {
    _ = @import("hc_metal_test.zig");
    _ = speculative;
}

// The first native graph is for the verified Nano export. Validate its config
// and all actual tensor extents before sending any commands to the GPU.
const hidden = 2048;
const streams = 4;
const hc_width = hidden * streams;
const hc_rank = 256;
const layers = 40;
const key_heads = 16;
const value_heads = 32;
const gdn_dim = 128;
const conv_taps = 4;
const gdn_out = value_heads * gdn_dim;
const gdn_qkv = 2 * key_heads * gdn_dim + gdn_out;
const q_heads = 16;
const kv_heads = 2;
const head_dim = 256;
const q_width = q_heads * head_dim;
const kv_width = kv_heads * head_dim;
const rotary = 64;
const theta: f64 = 10_000_000;
const eps: f32 = 1e-6;
const experts = 256;
const top_k = 8;
const intermediate = 512;
const ple_layer = 1;
const ple_width = 2048;
const ple_dilation = 3;
const ple_taps = 4;
const vocab = 248320;
const ex_moe: exl3.MoeParams = .{ .k = hidden, .i = intermediate, .expert_count = experts, .flags = exl3.MoeParams.add_shared };
pub const max_prefill_chunk = 256;
pub const default_prefill_chunk = shape.default_prefill_chunk;
/// Width of the legacy fixed `stepBatch` API and the tiled head kernel.
pub const batch_width = shape.batch_width;
pub const max_lanes = 16;
pub const hidden_size = hidden;
/// Small shared slab for the short-context batch decode path. Past this
/// threshold each lane doubles independently; an idle lane never grows.
const initial_kv_capacity = 192;
const long_decode_start = 512;
pub const qsa_decode_max_splits = 64;

pub fn qsaDecodeSplits(position: u32) u32 {
    // At least 64 groups across the 16 Q heads, with about 256 keys per
    // split until the partial workspace reaches its fixed cap.
    return std.math.clamp(position / 256 + 1, 4, qsa_decode_max_splits);
}

const KvPair = struct { key: B, value: B };

fn kvTokenBytes(bits: u8) usize {
    // Q8/Q4: one BF16 scale per 32 channels, then packed signed codes.
    return if (bits == 16) kv_width * 2 else kv_width * @as(usize, bits) / 8 + kv_width / 32 * 2;
}

fn nextCapacity(current: usize, needed: usize, limit: usize) usize {
    std.debug.assert(current != 0 and needed <= limit and limit <= config.max_context);
    var result = current;
    while (result < needed) result *= 2;
    return @min(result, limit);
}

const Kernel = enum {
    qwen4_embed_bf16,
    qwen4_rows_embed,
    qwen4_replace_vision_rows,
    qwen4_rows_gemv,
    qwen4_rows_gemv_f32,
    qwen4_hc_down_matrix,
    qwen4_hc_down_matrix_finish,
    qwen4_hc_up_matrix_prep,
    qwen4_hc_up_matrix,
    qwen4_hc_up_matrix_finish,
    qwen4_rows_hc_norm,
    qwen4_rows_hc_residual_norm,
    qwen4_rows_hc_up,
    qwen4_rows_residual,
    qwen4_float_to_bf16,
    qwen4_gemv_bf16,
    qwen4_gemv_bf16_f32,
    qwen4_gemv_bf16_k8192,
    qwen4_rmsnorm,
    qwen4_hc_tiled_norm_parallel,
    qwen4_hc_residual_norm_parallel,
    qwen4_hc_up_collapse_streams,
    qwen4_hc_up_collapse_inject_streams,
    qwen4_hc_residual,
    qwen4_gdn_ba_vec,
    qwen4_gdn_conv,
    qwen4_gdn_conv_branch,
    qwen4_gdn_step_gate,
    qwen4_gdn_step_gate_branch,
    qwen4_gdn_active_conv,
    qwen4_gdn_active_step_gate,
    qwen4_gdn_rows_conv,
    qwen4_gdn_rows_params,
    qwen4_gdn_rows_state,
    qwen4_gdn_rows_post,
    qwen4_qsa_prepare,
    qwen4_qsa_prepare_mrope64,
    qwen4_qsa_prepare_active,
    qwen4_qsa_online_active,
    qwen4_qsa_split,
    qwen4_qsa_split_combine,
    qwen4_qsa_online,
    qwen4_qsa_prefill,
    qwen4_ple_gate,
    qwen4_ple_conv,
    qwen4_router_dot_vec,
    qwen4_router_topk,
    qwen4_router_fused,
    exl3_shared_decode_dot,
    exl3_shared_decode_down,
    exl3_shared_rows_dot,
    exl3_shared_rows_down,
    exl3_shared_mma_had,
    exl3_shared_mma_gate_up,
    exl3_shared_mma_act,
    exl3_shared_mma_down,
    qwen4_head_bf16,
    qwen4_head_q6_vec,
    qwen4_head_q8_vec,
    qwen4_head_argmax_bf16_vec,
    qwen4_head_argmax_q6_vec,
    qwen4_head_argmax_q8_vec,
    qwen4_head_argmax_bf16_batch4,
    qwen4_head_argmax_q8_batch4,
    qwen4_head_argmax_bf16_partial4,
    qwen4_head_argmax_q8_partial4,
    qwen4_argmax_final,
    exl3_project,
    exl3_out_dot,
    exl3_out_pair_dot,
    exl3_out_had,
    exl3_out_mma,
    exl3_out_finish,
    exl3_project_group,
    exl3_dense_input_had,
    exl3_dense_input_dot,
    exl3_dense_input_mma,
    exl3_moe_gate,
    exl3_moe_down,
    exl3_moe_rows_prepare,
    exl3_moe_rows_gate,
    exl3_moe_rows_activate,
    exl3_moe_rows_down,
    exl3_moe_mma_bucket,
    exl3_moe_mma_prepare,
    exl3_moe_mma_gate,
    exl3_moe_mma_activate,
    exl3_moe_mma_down,
    exl3_moe_merge,
};

const pipelines_len = @typeInfo(Kernel).@"enum".field_names.len;
const Hc = struct { norm: B, down: B, up: B, inject: bool };
const Proj = struct { shard: B, params: exl3.ProjectionParams };
const ProjGroup = struct { shard: B, params: exl3.ProjectionGroup };
const Gdn = struct {
    input: ProjGroup,
    ba: B,
    conv: B,
    a_log: B,
    dt_bias: B,
    norm: B,
    out: Proj,
    tail: [max_lanes]B,
    recurrent: [max_lanes]B,
};
const Qsa = struct {
    input: ProjGroup,
    out: Proj,
    q_norm: B,
    k_norm: B,
    base: KvPair,
    k_cache: [max_lanes]B,
    v_cache: [max_lanes]B,
};
const Layer = struct {
    attn_hc: Hc,
    mlp_hc: Hc,
    attention: union(enum) { gdn: Gdn, qsa: Qsa },
    router: B,
    shared_params: exl3.SharedParams,
    shared_shard: B,
    shared_scalar: B,
    expert_shard: B,
    expert_desc: B,
};
const Ple = struct { key: B, value: B, norm_key: B, norm_query: B, norm_conv: B, conv: B, tail: [max_lanes]B };
const Head = struct { bits: u8, weight: B, scales: ?B = null, biases: ?B = null };

// Scratch allocations never outlive their Engine. Compartments can alias
// between layers but not between arguments with simultaneous lifetime.
const Scratch = struct {
    embed_token: B,
    ple_in: B,
    h: [2]B,
    normed: B,
    hc_low: B,
    x: B,
    inject: B,
    attn_gate: B,
    attn_in: B,
    attn_raw: B,
    attn_delta: B,
    b: B,
    conv: B,
    gdn_y: B,
    q_norm: B,
    qsa_partial: B,
    ple_emb: B,
    ple_k: B,
    ple_q: B,
    ple_v: B,
    ple_gv: B,
    ple_gv_norm: B,
    route_logits: B,
    route_ids: B,
    route_weights: B,
    expert_dots: B,
    expert_rows: B,
    sh_out: B,
    sh_dots: B,
    sh_sigmoid: B,
    candidates: B,
    winner: B,

    // Matches exl3_sig_stride in exl3.metal, one padded row per sign.
    const sh_sigmoid_count = 2 * 2304;

    fn init(engine: *Engine) !Scratch {
        var self: Scratch = undefined;
        self.embed_token = try engine.alloc(u32, 1);
        self.ple_in = try engine.alloc(f32, ple_width);
        for (&self.h) |*h| h.* = try engine.alloc(u16, hc_width);
        self.normed = try engine.alloc(u16, hc_width);
        self.hc_low = try engine.alloc(u16, hc_rank + streams);
        self.x = try engine.alloc(u16, hidden);
        self.inject = try engine.alloc(f32, streams);
        self.attn_gate = try engine.alloc(f32, streams);
        self.attn_in = try engine.alloc(u16, hidden);
        self.attn_raw = try engine.alloc(u16, @max(gdn_qkv + gdn_out, 2 * q_width + 2 * kv_width));
        self.attn_delta = try engine.alloc(u16, hidden);
        self.b = try engine.alloc(u16, 2 * value_heads);
        self.conv = try engine.alloc(u16, gdn_qkv);
        self.gdn_y = try engine.alloc(u16, gdn_out);
        self.q_norm = try engine.alloc(u16, q_width);
        // Rows and layers reuse the same partials, in command order.
        const splits = qsaDecodeSplits(@intCast(engine.capacity - 1));
        self.qsa_partial = try engine.alloc(f32, q_heads * splits * (head_dim + 2));
        self.ple_emb = try engine.alloc(u16, ple_width);
        self.ple_k = try engine.alloc(u16, hc_width);
        self.ple_q = try engine.alloc(u16, hc_width);
        self.ple_v = try engine.alloc(u16, hidden);
        self.ple_gv = try engine.alloc(u16, hc_width);
        self.ple_gv_norm = try engine.alloc(u16, hc_width);
        self.route_logits = try engine.alloc(f32, experts);
        self.route_ids = try engine.alloc(u32, top_k);
        self.route_weights = try engine.alloc(f32, top_k);
        self.expert_dots = try engine.alloc(f32, top_k * ex_moe.parts() * 2 * intermediate);
        self.expert_rows = try engine.alloc(f32, top_k * hidden);
        self.sh_out = try engine.alloc(f32, hidden);
        self.sh_dots = try engine.alloc(f32, exl3.SharedParams.dot_count);
        self.sh_sigmoid = try engine.alloc(u16, sh_sigmoid_count);
        self.candidates = try engine.alloc(u32, div(vocab, 128) * 2 * @min(engine.lane_count, batch_width));
        self.winner = try engine.alloc(u32, engine.lane_count);
        return self;
    }
};

// Multi-row stage boundaries. A row is either the next causal position of
// the same stream (prefill), or an independent stream at its current position.
// A single projection can consume all the packed rows regardless of mode.
const Rows = struct {
    tokens: B,
    ple_in: B,
    h: [2]B,
    normed: B,
    low: B,
    x: B,
    gate: B,
    inject: B,
    raw: B,
    ba: B,
    gdn_activated: B,
    gdn_gates: B,
    gdn_y: B,
    ctx: B,
    delta: B,
    route_logits: B,
    route_ids: B,
    route_weights: B,
    expert_dots: B,
    expert_rows: B,
    shared_out: B,

    fn init(engine: *Engine) !Rows {
        const slots = @max(engine.lane_count, @min(engine.capacity, max_prefill_chunk));
        return .{
            .tokens = try engine.alloc(u32, slots),
            .ple_in = try engine.alloc(f32, slots * ple_width),
            .h = .{ try engine.alloc(u16, slots * hc_width), try engine.alloc(u16, slots * hc_width) },
            .normed = try engine.alloc(u16, slots * hc_width),
            .low = try engine.alloc(u16, slots * (hc_rank + streams)),
            .x = try engine.alloc(u16, slots * hidden),
            .gate = try engine.alloc(f32, slots * streams),
            .inject = try engine.alloc(f32, slots * streams),
            .raw = try engine.alloc(u16, slots * @max(gdn_qkv + gdn_out, 2 * q_width + 2 * kv_width)),
            .ba = try engine.alloc(u16, slots * 2 * value_heads),
            .gdn_activated = try engine.alloc(u16, slots * gdn_qkv),
            .gdn_gates = try engine.alloc(f32, slots * 2 * value_heads),
            .gdn_y = try engine.alloc(u16, slots * gdn_out),
            .ctx = try engine.alloc(u16, slots * @max(gdn_out, q_width)),
            .delta = try engine.alloc(u16, slots * hidden),
            .route_logits = try engine.alloc(f32, slots * experts),
            .route_ids = try engine.alloc(u32, slots * top_k),
            .route_weights = try engine.alloc(f32, slots * top_k),
            .expert_dots = try engine.alloc(f32, slots * top_k * ex_moe.parts() * 2 * intermediate),
            .expert_rows = try engine.alloc(f32, slots * top_k * hidden),
            .shared_out = try engine.alloc(f32, slots * hidden),
        };
    }
};

const State = struct {
    history: []u32 = &.{},
    kv_capacity: usize = 0,
    position: usize = 0,
    valid: bool = true,
    // Logical next M-RoPE position minus the physical token count.
    rope_delta: i32 = 0,
    output: Output = .none,
    winner: u32 = 0,
    logits: ?B = null,
    hidden_state: []f32 = &.{},
};

const MediaBuffers = struct { mask: B, features: B, positions: B };

pub const VisionPrompt = shape.VisionPrompt;

// Unlike VisionPrompt.validate (a standalone visual prompt), a suffix may
// contain no visual rows, and its maximum position may be in the prefix.
fn visionSuffixDelta(input: VisionPrompt, count: usize, state: *const State) !i32 {
    const end = state.position + count;
    if (end > shape.context_limit or input.positions.len != count or input.rows.len > count or
        input.features.len != try std.math.mul(usize, input.rows.len, hidden)) return error.InvalidVisionPrompt;
    var last: usize = 0;
    for (input.rows, 0..) |row, i| {
        if (row >= count or (i != 0 and row <= last)) return error.InvalidVisionPrompt;
        last = row;
    }
    var next = @as(i32, @intCast(state.position)) + state.rope_delta;
    for (input.positions) |axes| for (axes) |p| {
        if (p < 0 or p >= shape.context_limit) return error.InvalidVisionPosition;
        next = @max(next, @as(i32, @intCast(p)) + 1);
    };
    for (input.features) |value| if (!std.math.isFinite(value)) return error.InvalidVisionFeature;
    return next - @as(i32, @intCast(end));
}

const spec_ple_bytes = hc_width * (ple_taps - 1) * ple_dilation * @sizeOf(u16);
const spec_conv_bytes = gdn_qkv * (conv_taps - 1) * @sizeOf(u16);
const spec_gdn_bytes = gdn_out * gdn_dim * @sizeOf(f32);

const GdnStateBindings = struct { tail: B, recurrent: B };
const CandidateState = struct {
    ple: B,
    layers: [layers]union { gdn: GdnStateBindings, qsa: KvPair },

    fn alloc(engine: *Engine) !CandidateState {
        var size: usize = spec_ple_bytes;
        const kv_bytes = kvTokenBytes(engine.kv_bits);
        for (engine.weights) |l| size += switch (l.attention) {
            .gdn => spec_conv_bytes + spec_gdn_bytes,
            .qsa => 2 * kv_bytes,
        };
        const storage = try engine.alloc(u8, size);
        var self: CandidateState = .{ .ple = storage, .layers = undefined };
        var off: usize = spec_ple_bytes;
        for (engine.weights, &self.layers) |l, *slot| switch (l.attention) {
            .gdn => {
                slot.* = .{ .gdn = .{ .tail = sub(storage, u8, off), .recurrent = sub(storage, u8, off + spec_conv_bytes) } };
                off += spec_conv_bytes + spec_gdn_bytes;
            },
            .qsa => {
                slot.* = .{ .qsa = .{ .key = sub(storage, u8, off), .value = sub(storage, u8, off + kv_bytes) } };
                off += 2 * kv_bytes;
            },
        };
        return self;
    }
};

const SpecWorkspace = struct {
    copy: metal.Pipeline,
    nodes: [speculative.max_nodes]CandidateState = undefined,
    ready: usize = 0,
    tokens: B,
    ple_in: B,
    h: [2]B,
    normed: B,
    low: B,
    x: B,
    gate: B,
    inject: B,
    delta: B,
    ba: B,
    head_x: B,
    head_pairs: B,
    predictions: B,

    comptime {
        std.debug.assert(speculative.max_nodes % batch_width == 0 and ple_width == hidden);
        for (.{ spec_ple_bytes, spec_conv_bytes, spec_gdn_bytes, kvTokenBytes(16), kvTokenBytes(8), kvTokenBytes(4) }) |size| std.debug.assert(size % 16 == 0);
    }

    fn init(engine: *Engine) !SpecWorkspace {
        const pool = metal.Pool.init();
        defer pool.deinit();
        // Only the integer copy helper is compiled lazily. All arithmetic
        // uses the same offline-built kernels as ordinary greedy decoding.
        const lib = try engine.device.compileLibrary(@embedFile("shaders/speculative_copy.metal"));
        defer lib.deinit();
        const copy = try lib.pipeline(engine.device, "qwen4_speculative_copy");
        errdefer copy.deinit();
        const n = speculative.max_nodes;
        return .{
            .copy = copy,
            .tokens = try engine.alloc(u32, n),
            .ple_in = try engine.alloc(f32, n * ple_width),
            .h = .{ try engine.alloc(u16, n * hc_width), try engine.alloc(u16, n * hc_width) },
            .normed = try engine.alloc(u16, n * hc_width),
            .low = try engine.alloc(u16, n * (hc_rank + streams)),
            .x = try engine.alloc(u16, n * hidden),
            .gate = try engine.alloc(f32, n * streams),
            .inject = try engine.alloc(f32, n * streams),
            .delta = try engine.alloc(u16, n * hidden),
            .ba = try engine.alloc(u16, n * 2 * value_heads),
            .head_x = try engine.alloc(u16, n * hidden),
            .head_pairs = try engine.alloc(u32, batch_width * div(vocab, 128) * 2),
            .predictions = try engine.alloc(u32, n),
        };
    }

    fn copyBits(self: *const SpecWorkspace, enc: metal.Encoder, dst: B, src: B, bytes: usize) void {
        std.debug.assert(bytes % 16 == 0);
        enc.setPipeline(self.copy);
        enc.setBuffer(0, src);
        enc.setBuffer(1, dst);
        enc.setBytes(2, std.mem.asBytes(&@as(u32, @intCast(bytes / 16))));
        enc.dispatchGroups(.{ .width = div(bytes / 16, 128) }, .{ .width = 128 });
    }
};

pub const Output = @import("inference_types.zig").Output;
pub const LaneToken = @import("inference_types.zig").Advance;

pub const ActiveResult = struct {
    /// Packed in input order. Non-greedy entries are null, not token IDs.
    tokens: [max_lanes]?u32 = @splat(null),
    count: usize = 0,
    gpu: f64 = 0,
};

/// Exact, owned in-memory checkpoint. Restorable only on the originating
/// engine, even after its source lane is reused. Not a serialized format.
/// The caller owns eviction and chooses a byte budget before each capture.
pub const PrefixSnapshot = struct {
    allocator: std.mem.Allocator,
    owner: u64,
    data: []u8,
    position: usize,
    rope_delta: i32,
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

pub const Stage = enum {
    embed,
    hc_residual_norm,
    hc_down_inject,
    hc_up_collapse,
    hc_post_moe_residual,
    gdn_exl3_qkvz,
    gdn_w_ba,
    gdn_conv,
    gdn_step_gate,
    gdn_exl3_w_out,
    qsa_exl3_qkv,
    qsa_prepare,
    qsa_scores_attend,
    qsa_exl3_w_o,
    router_dot_topk,
    shared_exl3,
    routed_exl3,
    ple,
    final_hc,
    lm_head_argmax,
};

pub const Profile = struct {
    pub const Sample = struct { seconds: f64 = 0, bytes: usize = 0, calls: usize = 0 };
    stages: std.EnumArray(Stage, Sample) = .initFill(.{}),
    hple_seconds: f64 = 0,
    verify_router: bool = false,
    router_matches: usize = 0,
};

const SerialGraph = struct {
    enc: metal.Encoder,
    const profiling = false;

    inline fn stage(self: SerialGraph, name: Stage, _: usize) error{}!metal.Encoder {
        // Independent producer pairs share an epoch in the concurrent A/B.
        if (name != .embed and name != .gdn_w_ba and name != .shared_exl3) self.enc.synchronize();
        return self.enc;
    }
};

// Keep the same dispatches, bindings, and causal ordering as the production
// graph. A stage boundary submits and waits before its successor is encoded.
const ProfileGraph = struct {
    queue: metal.Queue,
    report: *Profile,
    active: ?struct { pool: metal.Pool, cmd: metal.CommandBuffer, enc: metal.Encoder, name: Stage } = null,
    const profiling = true;

    fn stage(self: *ProfileGraph, name: Stage, bytes: usize) !metal.Encoder {
        try self.flush();
        const pool = metal.Pool.init();
        errdefer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        const enc = try cmd.encoder();
        self.active = .{ .pool = pool, .cmd = cmd, .enc = enc, .name = name };
        self.report.stages.getPtr(name).bytes += bytes;
        return enc;
    }

    fn flush(self: *ProfileGraph) !void {
        const active = self.active orelse return;
        self.active = null;
        defer active.pool.deinit();
        active.enc.end();
        const sample = self.report.stages.getPtr(active.name);
        sample.seconds += try active.cmd.submitAndWait();
        sample.calls += 1;
    }
};
pub const Engine = struct {
    allocator: std.mem.Allocator,
    device: metal.Device,
    queue: metal.Queue,
    owned: std.ArrayList(metal.Buffer) = .empty,
    pipeline: [pipelines_len]metal.Pipeline = undefined,
    pipelines_ready: usize = 0,
    capacity: usize,
    lane_count: usize,
    state: [max_lanes]State = @splat(.{}),
    last_lane: ?usize = null,
    snapshot_owner: u64,
    lookahead: bool = true,
    concurrent: bool = true,
    prefill_chunk: usize = default_prefill_chunk,
    matrix_prefill: bool = true,
    fused_router: bool = false,
    kv_bits: u8, // Fixed at construction; defines the backing-buffer ABI.
    pending: ?Pending = null,
    batch_pending: ?BatchPending = null,
    spec_workspace: ?SpecWorkspace = null,
    weights: [layers]Layer = undefined,
    scratch: Scratch = undefined,
    rows: Rows = undefined,
    media: ?MediaBuffers = null,
    embed: B = undefined,
    ple: Ple = undefined,
    rope_freq: B = undefined,
    final_hc: Hc = undefined,
    head: Head = undefined,

    const Pending = struct { cmd: metal.CommandBuffer, position: usize, output: Output };
    const BatchPending = struct {
        cmd: metal.CommandBuffer,
        rows: [max_lanes]ActiveRow,
        count: usize,

        fn matches(self: *const BatchPending, rows: []const ActiveRow) bool {
            if (self.count != rows.len) return false;
            for (self.rows[0..self.count], rows) |a, b| {
                if (a.at.lane != b.at.lane or a.at.position != b.at.position or a.output != b.output) return false;
            }
            return true;
        }
    };

    /// Model mappings, including their buffers, must outlive the Engine.
    pub fn init(allocator: std.mem.Allocator, device: metal.Device, model: *Model, capacity: usize, bits: u8) !Engine {
        return initBatch(allocator, device, model, capacity, bits, 1);
    }

    pub fn initBatch(allocator: std.mem.Allocator, device: metal.Device, model: *Model, capacity: usize, bits: u8, lane_count: usize) !Engine {
        return initBatchWithKv(allocator, device, model, capacity, bits, lane_count, 16);
    }

    pub fn initBatchWithKv(allocator: std.mem.Allocator, device: metal.Device, model: *Model, capacity: usize, bits: u8, lane_count: usize, kv_bits: u8) !Engine {
        if (capacity == 0 or capacity > config.max_context) return error.InvalidContextLength;
        if (lane_count == 0 or lane_count > max_lanes) return error.UnsupportedBatchSize;
        if (kv_bits != 16 and kv_bits != 8 and kv_bits != 4) return error.InvalidKvBits;
        const pool = metal.Pool.init();
        defer pool.deinit();
        const snapshot_owner = try snapshotOwner();
        const queue = try device.newQueue();
        var self: Engine = .{
            .allocator = allocator,
            .device = device,
            .queue = queue,
            .capacity = capacity,
            .lane_count = lane_count,
            .snapshot_owner = snapshot_owner,
            .concurrent = lane_count == 1,
            .kv_bits = kv_bits,
        };
        errdefer self.deinit();
        for (self.state[0..lane_count]) |*state| {
            state.history = try allocator.alloc(u32, self.baseCapacity());
            state.hidden_state = try allocator.alloc(f32, hidden);
            state.kv_capacity = self.baseCapacity();
        }
        const library = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
        defer library.deinit();
        for (@typeInfo(Kernel).@"enum".field_names, 0..) |name, i| {
            self.pipeline[i] = try library.pipeline(device, name);
            self.pipelines_ready += 1;
        }
        self.scratch = try Scratch.init(&self);
        self.rows = try Rows.init(&self);
        self.rope_freq = try self.alloc(f32, rotary / 2);
        for (asSlice(f32, self.rope_freq), 0..) |*f, i| f.* = @floatCast(1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / rotary));
        try self.loadWeights(model, bits);
        self.reset();
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.discardPending();
        for (self.pipeline[0..self.pipelines_ready]) |p| p.deinit();
        if (self.spec_workspace) |workspace| workspace.copy.deinit();
        for (0..self.lane_count) |lane| self.releaseGrownKv(lane);
        for (self.owned.items) |b| b.deinit();
        self.owned.deinit(self.allocator);
        self.queue.deinit();
        for (self.state[0..self.lane_count]) |state| {
            self.allocator.free(state.history);
            self.allocator.free(state.hidden_state);
        }
    }

    pub fn reset(self: *Engine) void {
        for (0..self.lane_count) |lane| self.clearLane(lane);
    }

    /// Replace a completed request without invalidating the other streams.
    pub fn resetLane(self: *Engine, lane: usize) !void {
        if (lane >= self.lane_count) return error.InvalidLane;
        self.clearLane(lane);
    }

    fn clearLane(self: *Engine, lane: usize) void {
        self.discardPending();
        self.releaseGrownKv(lane);
        const state = &self.state[lane];
        if (state.history.len > self.baseCapacity())
            state.history = self.allocator.realloc(state.history, self.baseCapacity()) catch state.history;
        state.position = 0;
        state.valid = true;
        state.rope_delta = 0;
        state.output = .none;
        if (self.last_lane == lane) self.last_lane = null;
        // Speculative commit may install an offset into a branch-state slab.
        @memset(bindingBytes(self.ple.tail[lane], spec_ple_bytes), 0);
        for (self.weights) |l| switch (l.attention) {
            .gdn => |g| {
                @memset(bindingBytes(g.tail[lane], spec_conv_bytes), 0);
                @memset(bindingBytes(g.recurrent[lane], spec_gdn_bytes), 0);
            },
            // Every KV position is overwritten before being attended to.
            .qsa => {},
        };
    }

    fn alloc(self: *Engine, comptime T: type, count: usize) !B {
        const b = try self.device.newBuffer(try std.math.mul(usize, count, @sizeOf(T)));
        errdefer b.deinit();
        try self.owned.append(self.allocator, b);
        return b.binding();
    }

    fn allocLaneBuffers(self: *Engine, comptime T: type, count: usize) ![max_lanes]B {
        var bindings: [max_lanes]B = @splat(.{ .buffer = undefined });
        for (bindings[0..self.lane_count]) |*binding| binding.* = try self.alloc(T, count);
        return bindings;
    }

    fn allocLaneSlab(self: *Engine, comptime T: type, count: usize) ![max_lanes]B {
        const slab = try self.alloc(T, count * self.lane_count);
        var bindings: [max_lanes]B = @splat(.{ .buffer = undefined });
        for (bindings[0..self.lane_count], 0..) |*binding, i| binding.* = sub(slab, T, i * count);
        return bindings;
    }

    fn baseCapacity(self: *const Engine) usize {
        return @min(initial_kv_capacity, self.capacity);
    }

    fn allocKv(self: *Engine) ![max_lanes]B {
        return self.allocLaneSlab(u8, self.baseCapacity() * kvTokenBytes(self.kv_bits));
    }

    /// Bytes in persistent GPU KV buffers, not process RSS or temporary copies.
    pub fn allocatedKvBytes(self: *const Engine) usize {
        var tokens = self.baseCapacity() * self.lane_count;
        for (self.state[0..self.lane_count]) |state| {
            if (state.kv_capacity > self.baseCapacity()) tokens += state.kv_capacity;
        }
        var total: usize = 0;
        for (&self.weights) |*layer| {
            if (layer.attention == .qsa) total += 2 * tokens * kvTokenBytes(self.kv_bits);
        }
        return total;
    }

    fn releaseGrownKv(self: *Engine, lane: usize) void {
        const state = &self.state[lane];
        if (state.kv_capacity <= self.baseCapacity()) return;
        const offset = lane * self.baseCapacity() * kvTokenBytes(self.kv_bits);
        for (&self.weights) |*layer| switch (layer.attention) {
            .gdn => {},
            .qsa => |*q| {
                q.k_cache[lane].buffer.deinit();
                q.v_cache[lane].buffer.deinit();
                q.k_cache[lane] = sub(q.base.key, u8, offset);
                q.v_cache[lane] = sub(q.base.value, u8, offset);
            },
        };
        state.kv_capacity = self.baseCapacity();
    }

    /// All GPU submissions are synchronous at this boundary. Retained
    /// lookahead buffers still bind the old allocation and must be discarded.
    fn ensureKv(self: *Engine, lane: usize, needed: usize) !void {
        const state = &self.state[lane];
        if (needed <= state.kv_capacity) return;
        std.debug.assert(needed <= self.capacity);
        const pool = metal.Pool.init();
        defer pool.deinit();
        const capacity = nextCapacity(state.kv_capacity, needed, self.capacity);
        const stride = kvTokenBytes(self.kv_bits);
        const bytes = capacity * stride;
        const live = state.position * stride;
        if (state.history.len < capacity) state.history = try self.allocator.realloc(state.history, capacity);
        var replacement: [layers]?KvPair = @splat(null);
        errdefer for (replacement) |slot| {
            if (slot) |pair| {
                pair.key.buffer.deinit();
                pair.value.buffer.deinit();
            }
        };
        for (&self.weights, &replacement) |*layer, *slot| {
            if (layer.attention != .qsa) continue;
            const key = try self.device.newBuffer(bytes);
            errdefer key.deinit();
            const value = try self.device.newBuffer(bytes);
            slot.* = .{ .key = key.binding(), .value = value.binding() };
            if (live != 0) {
                @memcpy(key.contents()[0..live], bindingBytes(layer.attention.qsa.k_cache[lane], live));
                @memcpy(value.contents()[0..live], bindingBytes(layer.attention.qsa.v_cache[lane], live));
            }
        }
        self.discardPending();
        self.releaseGrownKv(lane);
        for (&self.weights, replacement) |*layer, slot| if (slot) |pair| {
            layer.attention.qsa.k_cache[lane] = pair.key;
            layer.attention.qsa.v_cache[lane] = pair.value;
        };
        state.kv_capacity = capacity;
    }

    pub fn prefill(self: *Engine, hple: *Hple, ids: []const u32, output: Output) !f64 {
        return self.prefillLane(hple, 0, ids, output);
    }

    /// Run a causal token sequence on lane 0 at full prefill throughput and
    /// invoke `on_row(ctx, pos_in_ids, logits)` for every position in `ids`.
    pub fn evalChunkLogits(
        self: *Engine,
        hple: *Hple,
        ids: []const u32,
        ctx: anytype,
        comptime on_row: fn (@TypeOf(ctx), usize, []const f32) anyerror!void,
    ) !void {
        if (ids.len == 0) return error.EmptyPrompt;
        try self.checkTokens(0, ids);
        const state = &self.state[0];
        self.discardPending();
        const batch_k: usize = 8;
        const head_buf = try self.device.newBuffer(batch_k * vocab * @sizeOf(f32));
        defer head_buf.deinit();
        const head_bind = head_buf.binding();
        const head_slice = asSlice(f32, head_bind);

        const chunk_max = std.math.clamp(self.prefill_chunk, 1, max_prefill_chunk);
        var start: usize = 0;
        while (start < ids.len) {
            const end = @min(start + chunk_max, ids.len);
            const slice = ids[start..end];
            const m: u32 = @intCast(slice.len);
            const open = state.position;
            try self.ensureKv(0, open + slice.len);
            errdefer state.valid = false;
            if (slice.len == 1) {
                try prepareRow(state, hple, slice[0], open, self.scratch.embed_token, self.scratch.ple_in, null);
                const pool = metal.Pool.init();
                defer pool.deinit();
                const cmd = try self.queue.commandBuffer();
                const enc = try cmd.encoder();
                var graph: SerialGraph = .{ .enc = enc };
                try self.encodeSingle(&graph, 0, open, .hidden, false);
                self.encodeHeadFrom(enc, self.scratch.x, .{ .logits = head_bind });
                enc.end();
                _ = try cmd.submitAndWait();
                state.position = open + 1;
                state.valid = true;
                self.last_lane = 0;
                try on_row(ctx, start, head_slice[0..vocab]);
            } else {
                for (slice, 0..) |id, slot| {
                    try prepareRow(state, hple, id, open + slot, sub(self.rows.tokens, u32, slot), sub(self.rows.ple_in, f32, slot * ple_width), null);
                }
                const plan: RowPlan = .{ .count = slice.len, .stream = 0, .start = open, .prefill = true };
                {
                    const pool = metal.Pool.init();
                    defer pool.deinit();
                    const cmd = try self.queue.commandBuffer();
                    const enc = try cmd.encoder();
                    self.encodeRows(enc, plan, .none);
                    self.encodeRowsHc(enc, m, self.final_hc, self.rows.h[layers % 2], self.rows.inject, null, false);
                    enc.end();
                    _ = try cmd.submitAndWait();
                }
                state.position = open + slice.len;
                state.valid = true;
                self.last_lane = 0;
                var row: usize = 0;
                while (row < slice.len) {
                    const count = @min(batch_k, slice.len - row);
                    {
                        const pool = metal.Pool.init();
                        defer pool.deinit();
                        const cmd = try self.queue.commandBuffer();
                        const enc = try cmd.encoder();
                        for (0..count) |j| {
                            self.encodeHeadFrom(enc, sub(self.rows.x, u16, (row + j) * hidden), .{ .logits = sub(head_bind, f32, j * vocab) });
                        }
                        enc.end();
                        _ = try cmd.submitAndWait();
                    }
                    for (0..count) |j| {
                        try on_row(ctx, start + row + j, head_slice[j * vocab ..][0..vocab]);
                    }
                    row += count;
                }
            }
            start = end;
        }
    }

    /// Prefill an individual stream, leaving the last result in winner()/logits().
    pub fn prefillLane(self: *Engine, hple: *Hple, lane: usize, ids: []const u32, output: Output) !f64 {
        if (lane >= self.lane_count) return error.InvalidLane;
        if (ids.len == 0) return error.EmptyPrompt;
        try self.checkTokens(lane, ids);
        var i: usize = 0;
        var gpu: f64 = 0;
        while (i < ids.len) {
            const end = @min(i + std.math.clamp(self.prefill_chunk, 1, max_prefill_chunk), ids.len);
            gpu += try self.advance(hple, lane, ids[i..end], if (end == ids.len) output else .none, true);
            i = end;
        }
        return gpu;
    }

    pub fn prefillVision(self: *Engine, hple: *Hple, ids: []const u32, input: VisionPrompt, output: Output) !f64 {
        return self.prefillVisionLane(hple, 0, ids, input, output);
    }

    /// Append a nonempty suffix to a fresh or restored lane. IDs, features
    /// and row indices describe only the suffix (empty rows/features are OK);
    /// M-RoPE coordinates are absolute values from the full expanded prompt.
    /// The caller must match the prefix's tokens, media and coordinates.
    /// GDN, PLE, HPLE and KV continue to use physical token order.
    pub fn prefillVisionLane(self: *Engine, hple: *Hple, lane: usize, ids: []const u32, input: VisionPrompt, output: Output) !f64 {
        if (lane >= self.lane_count) return error.InvalidLane;
        if (ids.len == 0) return error.EmptyPrompt;
        try self.checkTokens(lane, ids);
        const state = &self.state[lane];
        const base = state.position;
        const delta = try visionSuffixDelta(input, ids.len, state);
        try self.prepareOutput(lane, output);
        if (self.media == null) {
            const storage = try self.alloc(u32, max_prefill_chunk * (4 + hidden));
            self.media = .{
                .positions = storage,
                .mask = sub(storage, f32, 3 * max_prefill_chunk),
                .features = sub(storage, f32, 4 * max_prefill_chunk),
            };
        }
        self.discardPending();
        const media = self.media.?;
        const coords = asSlice(f32, media.positions);
        const mask = asSlice(u32, media.mask);
        const features = asSlice(f32, media.features);
        const chunk = std.math.clamp(self.prefill_chunk, 1, max_prefill_chunk);
        var visual: usize = 0;
        var gpu: f64 = 0;
        errdefer state.valid = false;
        var start: usize = 0;
        while (start < ids.len) {
            const end = @min(start + chunk, ids.len);
            const physical_start = base + start;
            try self.ensureKv(lane, base + end);
            @memset(mask[0 .. end - start], 0);
            for (ids[start..end], input.positions[start..end], 0..) |id, axes, row| {
                try prepareRow(state, hple, id, physical_start + row, sub(self.rows.tokens, u32, row), sub(self.rows.ple_in, f32, row * ple_width), null);
                for (coords[3 * row ..][0..3], axes) |*p, v| p.* = @floatFromInt(v);
                if (visual < input.rows.len and start + row == input.rows[visual]) {
                    mask[row] = 1;
                    @memcpy(features[row * hidden ..][0..hidden], input.features[visual * hidden ..][0..hidden]);
                    visual += 1;
                }
            }
            const pool = metal.Pool.init();
            defer pool.deinit();
            const plan: RowPlan = .{ .count = end - start, .stream = lane, .start = physical_start, .media = media };
            const cmd = try self.encodeBuffer(plan, if (end == ids.len) output else .none);
            gpu += try cmd.submitAndWait();
            state.position = base + end;
            start = end;
        }
        std.debug.assert(visual == input.rows.len);
        state.rope_delta = delta;
        self.publish(lane, output, self.scratch.x, 0);
        self.last_lane = lane;
        return gpu;
    }

    pub fn step(self: *Engine, hple: *Hple, token: u32, output: Output) !f64 {
        return self.stepLane(hple, 0, token, output);
    }

    pub fn stepLane(self: *Engine, hple: *Hple, lane: usize, token: u32, output: Output) !f64 {
        if (lane >= self.lane_count) return error.InvalidLane;
        return self.advance(hple, lane, (&token)[0..1], output, false);
    }

    pub fn supportsFusedRouter(self: *const Engine) bool {
        return self.pipeline[@backingInt(Kernel.qwen4_router_fused)].maxThreads() >= 1024;
    }

    /// Greedy output of the last single lane operation (the first input for
    /// stepActive/stepBatch). Use only after a successful .greedy operation.
    pub fn winner(self: *const Engine) u32 {
        return self.winnerLane(self.last_lane.?).?;
    }

    pub fn winnerLane(self: *const Engine, lane: usize) ?u32 {
        if (lane >= self.lane_count) return null;
        const state = &self.state[lane];
        return if (state.valid and state.output == .greedy) state.winner else null;
    }

    pub fn logits(self: *const Engine) []const f32 {
        return self.logitsLane(self.last_lane.?).?;
    }

    /// Borrowed logits remain valid until this lane is advanced, reset, or
    /// restored. Other lanes use separate output storage.
    pub fn logitsLane(self: *const Engine, lane: usize) ?[]const f32 {
        if (lane >= self.lane_count) return null;
        const state = &self.state[lane];
        return if (state.valid and state.output == .logits) asSlice(f32, state.logits.?) else null;
    }

    /// The completed LM-head input (after final HC RMSNorm and stream
    /// collapse), with BF16 values expanded exactly into FP32. Null after
    /// reset or a .none step; use .hidden to omit the head. This selects the
    /// same lane as winner()/logits() and never reads an in-flight command.
    pub fn hiddenState(self: *const Engine) ?[]const f32 {
        return self.hiddenStateLane(self.last_lane orelse return null);
    }

    /// Borrowed until this lane's next advance/reset/restore or engine deinit.
    pub fn hiddenStateLane(self: *const Engine, lane: usize) ?[]const f32 {
        if (lane >= self.lane_count) return null;
        const state = &self.state[lane];
        return if (state.valid and state.output != .none) state.hidden_state else null;
    }

    fn prepareOutput(self: *Engine, lane: usize, output: Output) !void {
        if (output == .logits and self.state[lane].logits == null)
            self.state[lane].logits = try self.alloc(f32, vocab);
    }

    fn publish(self: *Engine, lane: usize, output: Output, x: B, row: usize) void {
        const state = &self.state[lane];
        state.output = output;
        if (output == .greedy) state.winner = asSlice(u32, self.scratch.winner)[row];
        if (output != .none) {
            for (state.hidden_state, asSlice(u16, x)[0..hidden]) |*dst, src|
                dst.* = @bitCast(@as(u32, src) << 16);
        }
    }

    /// Payload bytes for the lane's current prefix, including output if
    /// present. KV beyond the committed position is never retained.
    pub fn snapshotBytes(self: *const Engine, lane: usize) !usize {
        if (lane >= self.lane_count) return error.InvalidLane;
        const state = &self.state[lane];
        if (!state.valid) return error.ResetRequired;
        if (state.position == 0) return error.EmptyPrefix;
        return self.prefixBytes(state.position, state.output);
    }

    /// Copies the exact live state, including M-RoPE continuation, HPLE token
    /// history, PLE/GDN tails, FP32 GDN recurrence and the written QSA KV.
    /// Device calls are synchronous on the engine thread; any retained
    /// lookahead command is encoded but not submitted and cannot race capture.
    pub fn snapshotLane(self: *const Engine, lane: usize, max_bytes: usize) !PrefixSnapshot {
        const bytes = try self.snapshotBytes(lane);
        if (bytes > max_bytes) return error.SnapshotBudgetExceeded;
        const state = &self.state[lane];
        const data = try self.allocator.alloc(u8, bytes);
        const segments = self.prefixSegments(lane, state.position, state.output);
        var cursor: usize = 0;
        for (segments.items()) |src| {
            @memcpy(data[cursor..][0..src.len], src);
            cursor += src.len;
        }
        std.debug.assert(cursor == bytes);
        return .{ .allocator = self.allocator, .owner = self.snapshot_owner, .data = data, .position = state.position, .rope_delta = state.rope_delta, .output = state.output, .winner = state.winner };
    }

    /// Install into any physical lane of the source engine without replay.
    /// The caller must enforce key matching (including image inputs/HPLE).
    /// Other lanes and their completed outputs are unchanged.
    pub fn restoreLane(self: *Engine, lane: usize, snapshot: *const PrefixSnapshot) !void {
        if (lane >= self.lane_count) return error.InvalidLane;
        if (snapshot.owner != self.snapshot_owner or snapshot.position == 0 or snapshot.position > self.capacity or
            snapshot.data.len != self.prefixBytes(snapshot.position, snapshot.output)) return error.InvalidPrefixSnapshot;
        try self.prepareOutput(lane, snapshot.output);
        try self.ensureKv(lane, snapshot.position);
        self.discardPending();
        const segments = self.prefixSegments(lane, snapshot.position, snapshot.output);
        var cursor: usize = 0;
        for (segments.items()) |dst| {
            @memcpy(dst, snapshot.data[cursor..][0..dst.len]);
            cursor += dst.len;
        }
        std.debug.assert(cursor == snapshot.data.len);
        const state = &self.state[lane];
        state.position = snapshot.position;
        state.rope_delta = snapshot.rope_delta;
        state.output = snapshot.output;
        state.winner = snapshot.winner;
        state.valid = true;
        self.last_lane = lane;
        if (state.output != .none) {
            // Benchmark replayHead consumes the vector scratch on the single
            // path; the public hidden result is stored separately by lane.
            for (asSlice(u16, self.scratch.x)[0..hidden], state.hidden_state) |*dst, src|
                dst.* = @truncate(@as(u32, @bitCast(src)) >> 16);
        }
    }

    /// Switch output modes immediately after restoreLane, which repopulates
    /// scratch.x with the cached LM-head input. No KV or history is replayed.
    pub fn projectRestoredHead(self: *Engine, lane: usize, output: Output) !void {
        std.debug.assert(self.last_lane == lane);
        std.debug.assert(self.state[lane].output == .greedy or self.state[lane].output == .logits);
        try self.prepareOutput(lane, output);
        const pool = metal.Pool.init();
        defer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        const enc = try cmd.encoder();
        self.encodeHeadFrom(enc, self.scratch.x, self.headOutput(lane, 0, output));
        enc.end();
        _ = try cmd.submitAndWait();
        self.publish(lane, output, self.scratch.x, 0);
    }

    fn prefixBytes(self: *const Engine, position: usize, output: Output) usize {
        var size = position * @sizeOf(u32) + spec_ple_bytes;
        if (output != .none) size += hidden * @sizeOf(f32);
        if (output == .logits) size += vocab * @sizeOf(f32);
        for (&self.weights) |*l| size += switch (l.attention) {
            .gdn => spec_conv_bytes + spec_gdn_bytes,
            .qsa => 2 * position * kvTokenBytes(self.kv_bits),
        };
        return size;
    }

    const PrefixSegments = struct {
        spans: [4 + 2 * layers][]u8 = undefined,
        len: usize = 0,

        fn add(self: *PrefixSegments, span: []u8) void {
            self.spans[self.len] = span;
            self.len += 1;
        }

        fn items(self: *const PrefixSegments) []const []u8 {
            return self.spans[0..self.len];
        }
    };

    fn prefixSegments(self: *const Engine, lane: usize, position: usize, output: Output) PrefixSegments {
        var segments: PrefixSegments = .{};
        const state = &self.state[lane];
        segments.add(std.mem.sliceAsBytes(state.history[0..position]));
        if (output != .none) segments.add(std.mem.sliceAsBytes(state.hidden_state));
        if (output == .logits) segments.add(bindingBytes(state.logits.?, vocab * @sizeOf(f32)));
        segments.add(bindingBytes(self.ple.tail[lane], spec_ple_bytes));
        for (&self.weights) |*l| switch (l.attention) {
            .gdn => |g| {
                segments.add(bindingBytes(g.tail[lane], spec_conv_bytes));
                segments.add(bindingBytes(g.recurrent[lane], spec_gdn_bytes));
            },
            .qsa => |q| {
                const bytes = position * kvTokenBytes(self.kv_bits);
                segments.add(bindingBytes(q.k_cache[lane], bytes));
                segments.add(bindingBytes(q.v_cache[lane], bytes));
            },
        };
        return segments;
    }

    fn discardPending(self: *Engine) void {
        if (self.pending) |pending| pending.cmd.releaseRetained();
        self.pending = null;
        self.discardBatchPending();
    }

    fn discardBatchPending(self: *Engine) void {
        if (self.batch_pending) |pending| pending.cmd.releaseRetained();
        self.batch_pending = null;
    }

    /// Benchmark-only full head + final argmax replay from the existing x.
    pub fn replayHead(self: *const Engine, count: usize) !f64 {
        const pool = metal.Pool.init();
        defer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        const enc = try cmd.encoder();
        for (0..count) |_| self.encodeHeadFrom(enc, self.scratch.x, .{ .greedy = self.scratch.winner });
        enc.end();
        return cmd.submitAndWait();
    }

    /// Destructive just like step: caller must restore the prefix before
    /// comparing to a single-command-buffer step at the same position.
    pub fn profileStep(self: *Engine, io: std.Io, hple: *Hple, token: u32, report: *Profile) !void {
        const state = &self.state[0];
        try self.checkTokens(0, (&token)[0..1]);
        try self.ensureKv(0, state.position + 1);
        try prepareRow(state, hple, token, state.position, self.scratch.embed_token, self.scratch.ple_in, .{ .io = io, .report = report });
        self.discardPending();
        var graph: ProfileGraph = .{ .queue = self.queue, .report = report };
        errdefer {
            if (graph.active) |active| {
                active.enc.end();
                active.pool.deinit();
            }
            state.valid = false;
        }
        try self.encodeSingle(&graph, 0, state.position, .greedy, false);
        try graph.flush();
        state.position += 1;
        self.publish(0, .greedy, self.scratch.x, 0);
        self.last_lane = 0;
    }

    const HostProfile = struct { io: std.Io, report: *Profile };
    fn checkTokens(self: *const Engine, lane: usize, ids: []const u32) !void {
        const state = &self.state[lane];
        if (!state.valid) return error.ResetRequired;
        if (ids.len > self.capacity - state.position) return error.ContextFull;
        for (ids) |id| if (id >= vocab) return error.TokenOutOfRange;
    }

    fn prepareRow(state: *State, hple: *Hple, token: u32, position: usize, token_binding: B, ple_binding: B, profiling: ?HostProfile) !void {
        state.history[position] = token;
        asSlice(u32, token_binding)[0] = token;
        const out = asSlice(f32, ple_binding)[0..ple_width];
        const before = if (profiling) |p| std.Io.Clock.Timestamp.now(p.io, .awake) else undefined;
        try hple.lookup(state.history[0 .. position + 1], out);
        if (profiling) |p| {
            const ns = before.durationTo(std.Io.Clock.Timestamp.now(p.io, .awake)).raw.toNanoseconds();
            p.report.hple_seconds += @as(f64, @floatFromInt(ns)) / 1e9;
        }
    }

    const ActiveRow = struct { at: RowLocation, output: Output };

    const RowPlan = struct {
        count: usize,
        stream: usize = 0,
        start: usize = 0,
        active: ?[]const ActiveRow = null,
        media: ?MediaBuffers = null,
        prefill: bool = false,

        fn at(self: RowPlan, slot: usize) RowLocation {
            if (self.active) |active| return active[slot].at;
            return .{ .lane = self.stream, .position = self.start + slot };
        }
    };

    fn advance(self: *Engine, hple: *Hple, lane: usize, ids: []const u32, output: Output, prefill_step: bool) !f64 {
        try self.checkTokens(lane, ids);
        try self.prepareOutput(lane, output);
        const state = &self.state[lane];
        const open = state.position;
        const end = open + ids.len;
        try self.ensureKv(lane, end);
        const plan: RowPlan = .{ .count = ids.len, .stream = lane, .start = open, .prefill = prefill_step };
        for (ids, 0..) |id, slot| {
            const token = if (ids.len == 1) self.scratch.embed_token else sub(self.rows.tokens, u32, slot);
            const raw = if (ids.len == 1) self.scratch.ple_in else sub(self.rows.ple_in, f32, slot * ple_width);
            try prepareRow(state, hple, id, open + slot, token, raw, null);
        }
        const pool = metal.Pool.init();
        defer pool.deinit();
        self.discardBatchPending();
        const prior = self.pending;
        self.pending = null;
        defer if (prior) |prepared| prepared.cmd.releaseRetained();
        const cmd = if (prior != null and !prefill_step and lane == 0 and ids.len == 1 and prior.?.position == open and prior.?.output == output)
            prior.?.cmd
        else
            try self.encodeBuffer(plan, output);
        cmd.commit();
        if (self.lookahead and self.lane_count == 1 and output != .none and end < state.kv_capacity) {
            // Resources are only *bound* while the current token is in flight.
            // The future HPLE/input-ID writes happen after wait, before commit.
            if (self.encodeBuffer(.{ .count = 1, .stream = lane, .start = end }, output)) |next| {
                next.retain();
                self.pending = .{ .cmd = next, .position = end, .output = output };
            } else |_| {} // Optional optimization; the committed step still owns the state.
        }
        const gpu = cmd.wait() catch |err| {
            self.discardPending();
            state.valid = false;
            return err;
        };
        state.position = end;
        self.publish(lane, output, self.scratch.x, 0);
        self.last_lane = lane;
        return gpu;
    }

    pub const SpeculativeResult = speculative.Verification;
    pub const reports_gpu_seconds = true;

    pub fn supportsSpeculative(self: *const Engine) bool {
        return self.lane_count == 1 and (self.head.bits == 16 or self.head.bits == 8);
    }

    /// One target submission for an anchored linear draft or branching trie.
    /// Batch embeddings, HC, projections, MoE, residuals and the BF16/Q8
    /// head. The GDN recurrence and QSA cache access stay branch-local.
    /// The greedy winner from the live prefix is the pending anchor. The
    /// emission budget includes it. Only the selected root-to-node path is
    /// committed; `next` stays pending. No draft is an explicit error, never
    /// a disguised one-token step. Q6 and independent-stream batches reject.
    pub fn verifyTree(self: *Engine, hple: *Hple, tree: *const speculative.CandidateTree, max_commit: usize, eos: []const usize) !SpeculativeResult {
        if (!self.supportsSpeculative()) return error.UnsupportedSpeculativeBackend;
        const state = &self.state[0];
        if (!state.valid) return error.ResetRequired;
        if (state.output != .greedy) return error.SpeculativeGreedyOutputRequired;
        const start = state.position;
        if (start == self.capacity) return error.ContextFull;
        const anchor = state.winner;
        const bounded = try tree.bounded(anchor, @min(self.capacity - start, max_commit), eos);
        if (bounded.count < 2) return error.NoSpeculativeCandidates;
        for (bounded.nodes()) |node| if (node.token >= vocab) return error.TokenOutOfRange;
        const linear = for (bounded.nodes()[1..], 0..) |node, i| {
            if (node.parent == null or node.parent.? != i) break false;
        } else true;
        if (self.spec_workspace == null) {
            const old_len = self.owned.items.len;
            errdefer {
                for (self.owned.items[old_len..]) |buf| buf.deinit();
                self.owned.items.len = old_len;
            }
            self.spec_workspace = try SpecWorkspace.init(self);
        }
        const work = &self.spec_workspace.?;
        while (work.ready < bounded.count) {
            work.nodes[work.ready] = try CandidateState.alloc(self);
            work.ready += 1;
        }

        var chains: [speculative.max_nodes]speculative.Path = undefined;
        var depth: usize = 0;
        // HPLE only uses the last configured n-gram (ple_dilation tokens).
        // Assemble each input from the live tail and its own ancestor chain.
        for (bounded.nodes(), 0..) |node, i| {
            chains[i] = try bounded.chain(@intCast(i));
            const chain = chains[i].nodes();
            depth = @max(depth, chain.len);
            const branch_len = @min(chain.len, ple_dilation);
            const prefix_len = @min(start, ple_dilation - branch_len);
            var context: [ple_dilation]u32 = undefined;
            @memcpy(context[0..prefix_len], state.history[start - prefix_len .. start]);
            for (chain[chain.len - branch_len ..], context[prefix_len..][0..branch_len]) |ancestor, *dst| {
                dst.* = bounded.storage[ancestor].token;
            }
            asSlice(u32, work.tokens)[i] = node.token;
            try hple.lookup(context[0 .. prefix_len + branch_len], asSlice(f32, work.ple_in)[i * ple_width ..][0..ple_width]);
        }

        try self.ensureKv(0, start + depth);
        self.discardPending();
        const pool = metal.Pool.init();
        defer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        var enc = try cmd.encoder();
        var cache: metal.BindingCache = .{};
        enc.cache = &cache;
        self.encodeSpeculativeRows(enc, work, start, &bounded, chains[0..bounded.count], linear);
        enc.end();
        const gpu = try cmd.submitAndWait();
        const predictions = asSlice(u32, work.predictions)[0..bounded.count];
        for (predictions) |prediction| if (prediction >= vocab) return error.InvalidSpeculativePrediction;
        const selection = try bounded.greedy(anchor, predictions, eos);
        const path = selection.path.nodes();
        const last = path[path.len - 1];

        // No fallible operation follows this point. Linear QSA already wrote
        // canonical slots, so advancing position alone discards its suffix.
        // Branching QSA restores the accepted path to canonical positions.
        // Swap exact PLE/GDN bindings without replay or a CPU recurrence copy.
        std.mem.swap(B, &self.ple.tail[0], &work.nodes[last].ple);
        for (&self.weights, 0..) |*layer, idx| switch (layer.attention) {
            .gdn => |*g| {
                std.mem.swap(B, &g.tail[0], &work.nodes[last].layers[idx].gdn.tail);
                std.mem.swap(B, &g.recurrent[0], &work.nodes[last].layers[idx].gdn.recurrent);
            },
            .qsa => |q| if (!linear) {
                for (path, start..) |slot, pos| {
                    const accepted = work.nodes[slot].layers[idx].qsa;
                    const stride = kvTokenBytes(self.kv_bits);
                    @memcpy(bindingBytes(sub(q.k_cache[0], u8, pos * stride), stride), bindingBytes(accepted.key, stride));
                    @memcpy(bindingBytes(sub(q.v_cache[0], u8, pos * stride), stride), bindingBytes(accepted.value, stride));
                }
            },
        };
        var result: SpeculativeResult = .{ .retained = path.len, .processed = bounded.count, .next = selection.next, .gpu = gpu };
        for (path, 0..) |slot, i| result.tokens[i] = bounded.storage[slot].token;
        @memcpy(state.history[start..][0..path.len], result.committed());
        @memcpy(asSlice(u16, self.scratch.x)[0..hidden], asSlice(u16, work.head_x)[@as(usize, last) * hidden ..][0..hidden]);
        asSlice(u32, self.scratch.winner)[0] = result.next;
        state.position += path.len;
        self.publish(0, .greedy, self.scratch.x, 0);
        self.last_lane = 0;
        return result;
    }

    fn encodeSpeculativeRows(self: *Engine, enc: metal.Encoder, work: *SpecWorkspace, start: usize, tree: *const speculative.CandidateTree, chains: []const speculative.Path, linear: bool) void {
        const graph: SerialGraph = .{ .enc = enc };
        self.launch(enc, .qwen4_rows_embed, &.{ self.embed, work.tokens, work.h[0] }, words(.{ hidden, streams, vocab }), 128, .{ .width = div(hc_width, 128), .height = tree.count });
        const rows: u32 = @intCast(tree.count);
        for (&self.weights, 0..) |*layer, idx| {
            const h = work.h[idx % 2];
            const h_next = work.h[1 - idx % 2];
            if (idx == ple_layer) {
                self.launch(enc, .qwen4_float_to_bf16, &.{ work.ple_in, work.x }, words(.{rows * ple_width}), 128, .{ .width = div(rows * ple_width, 128) });
                self.rowsGemv(enc, work.x, self.ple.key, work.normed, ple_width, hc_width, rows);
                self.rowsGemv(enc, work.x, self.ple.value, work.delta, ple_width, hidden, rows);
                for (tree.nodes(), chains, 0..) |node, chain, i| {
                    const slot = work.nodes[i].ple;
                    work.copyBits(enc, slot, if (node.parent) |parent| work.nodes[parent].ple else self.ple.tail[0], spec_ple_bytes);
                    self.encodePleTail(enc, slot, @intCast(start + chain.len - 1), sub(h, u16, i * hc_width), sub(work.normed, u16, i * hc_width), sub(work.delta, u16, i * hidden));
                }
            }
            self.encodeSpeculativeHc(enc, work, rows, layer.attn_hc, h, work.x, work.gate, null);
            const group, const project_out, const attn_width = switch (layer.attention) {
                .gdn => |g| .{ g.input, g.out, @as(usize, gdn_out) },
                .qsa => |q| .{ q.input, q.out, @as(usize, q_width) },
            };
            const r = &self.rows;
            self.projectGroup(enc, group, work.x, r.raw, rows, false);
            if (layer.attention == .gdn) self.rowsGemv(enc, work.x, layer.attention.gdn.ba, work.ba, hidden, 2 * value_heads, rows);
            var previous: []const speculative.NodeIndex = &.{};
            for (tree.nodes(), chains, 0..) |node, *chain, i| {
                const slot = &work.nodes[i];
                const parent = if (node.parent) |p| &work.nodes[p] else null;
                const ancestors = chain.nodes();
                const pos = start + ancestors.len - 1;
                const raw = sub(r.raw, u16, i * group.params.output_width);
                const ctx = sub(r.ctx, u16, i * attn_width);
                switch (layer.attention) {
                    .gdn => |g| {
                        const prior = if (parent) |p| p.layers[idx].gdn else GdnStateBindings{ .tail = g.tail[0], .recurrent = g.recurrent[0] };
                        self.encodeGdnBranchState(enc, g, prior, slot.layers[idx].gdn, raw, sub(work.ba, u16, i * 2 * value_heads), ctx);
                    },
                    .qsa => |q| {
                        // QSA arithmetic sees precisely the canonical, contiguous
                        // path. Reuse shared ancestors already staged by the
                        // preceding row; reinstall any displaced ancestors.
                        if (!linear) {
                            const prefix = ancestors[0 .. ancestors.len - 1];
                            var common: usize = 0;
                            while (common < @min(prefix.len, previous.len) and prefix[common] == previous[common]) : (common += 1) {}
                            for (prefix[common..], start + common..) |ancestor, p| {
                                const kv = work.nodes[ancestor].layers[idx].qsa;
                                const stride = kvTokenBytes(self.kv_bits);
                                work.copyBits(enc, sub(q.k_cache[0], u8, p * stride), kv.key, stride);
                                work.copyBits(enc, sub(q.v_cache[0], u8, p * stride), kv.value, stride);
                            }
                        }
                        self.encodeQsa(graph, q, 0, @intCast(pos), raw, ctx, false) catch unreachable;
                        if (!linear) {
                            const dst = slot.layers[idx].qsa;
                            const stride = kvTokenBytes(self.kv_bits);
                            work.copyBits(enc, dst.key, sub(q.k_cache[0], u8, pos * stride), stride);
                            work.copyBits(enc, dst.value, sub(q.v_cache[0], u8, pos * stride), stride);
                        }
                    },
                }
                previous = ancestors;
            }
            self.encodeRowsProjection(enc, project_out, work.delta, rows, false);
            self.encodeSpeculativeHc(enc, work, rows, layer.mlp_hc, h, work.x, work.inject, h_next);
            self.encodeRowsMoe(enc, layer, work.x, work.delta, rows, false);
            self.launch(enc, .qwen4_rows_residual, &.{ h_next, work.delta, work.inject }, words(.{ hidden, streams }), 128, .{ .width = div(hc_width, 128), .height = rows });
        }
        self.encodeSpeculativeHc(enc, work, rows, self.final_hc, work.h[layers % 2], work.head_x, work.inject, null);
        var i: usize = 0;
        while (i < tree.count) : (i += batch_width) {
            self.encodeBatchedHeadFrom(enc, sub(work.head_x, u16, i * hidden), work.head_pairs, sub(work.predictions, u32, i), @min(tree.count - i, batch_width));
        }
    }

    fn encodeSpeculativeHc(self: *const Engine, enc: metal.Encoder, work: *const SpecWorkspace, m: u32, hc: Hc, h: B, x: B, inject: B, h_next: ?B) void {
        // Unlike the matrix-prefill path, vector HC preserves the canonical
        // per-lane FMA/shuffle order, norm reduction, and BF16 boundaries.
        const params = words(.{ hidden, hidden, @as(u32, @bitCast(eps)) });
        const grid: metal.Size = .{ .width = 1, .height = streams, .depth = m };
        if (h_next) |next| {
            self.launch(enc, .qwen4_rows_hc_residual_norm, &.{ h, hc.norm, work.delta, work.gate, work.normed, next }, params, 32, grid);
        } else {
            self.launch(enc, .qwen4_rows_hc_norm, &.{ h, hc.norm, work.normed }, params, 32, grid);
        }
        const n: u32 = if (hc.inject) hc_rank + streams else hc_rank;
        self.rowsGemv(enc, work.normed, hc.down, work.low, hc_width, n, m);
        self.launch(enc, .qwen4_rows_hc_up, &.{ work.normed, work.low, hc.up, x, inject }, words(.{ hidden, streams, hc_rank, m, n }), 128, .{ .width = div(hidden, 4), .height = div(m, 4) });
    }

    pub const BatchResult = struct { tokens: [batch_width]u32, gpu: f64 };

    /// Compatibility wrapper for the original four-lane greedy API.
    pub fn stepBatch(self: *Engine, hple: *Hple, tokens: [batch_width]u32) !BatchResult {
        if (self.lane_count != batch_width) return error.UnsupportedBatchSize;
        var inputs: [batch_width]LaneToken = undefined;
        for (&inputs, tokens, 0..) |*row, token, lane| row.* = .{ .lane = lane, .token = token };
        const active = try self.stepActive(hple, &inputs);
        var result: BatchResult = .{ .tokens = undefined, .gpu = active.gpu };
        for (&result.tokens, active.tokens[0..batch_width]) |*dst, token| dst.* = token.?;
        return result;
    }

    /// Advance an arbitrary set of physical lanes in one submission. Pack only
    /// the specified rows; layer projections and experts operate on the whole
    /// slab, and the per-row recurrence, PLE and QSA use their lane bindings.
    /// A lane can appear at most once. Validation precedes all state changes.
    /// An empty input is a no-op; a singleton uses the existing vector graph.
    pub fn stepActive(self: *Engine, hple: *Hple, inputs: []const LaneToken) !ActiveResult {
        if (inputs.len > self.lane_count) return error.UnsupportedBatchSize;
        if (inputs.len == 0) return .{};
        if (inputs.len == 1) {
            const input = inputs[0];
            var result: ActiveResult = .{ .count = 1, .gpu = try self.stepLane(hple, input.lane, input.token, input.output) };
            result.tokens[0] = self.winnerLane(input.lane);
            return result;
        }
        var seen: u16 = 0;
        var table: [max_lanes]ActiveRow = undefined;
        const rows = table[0..inputs.len];
        for (inputs, rows) |in, *row| {
            if (in.lane >= self.lane_count) return error.InvalidLane;
            const bit = @as(u16, 1) << @as(u4, @intCast(in.lane));
            if (seen & bit != 0) return error.DuplicateLane;
            seen |= bit;
            try self.checkTokens(in.lane, (&in.token)[0..1]);
            row.* = .{ .at = .{ .lane = in.lane, .position = self.state[in.lane].position }, .output = in.output };
        }
        for (rows) |row| try self.ensureKv(row.at.lane, row.at.position + 1);
        for (inputs, rows, 0..) |in, row, slot| {
            try self.prepareOutput(in.lane, in.output);
            try prepareRow(&self.state[in.lane], hple, in.token, row.at.position, sub(self.rows.tokens, u32, slot), sub(self.rows.ple_in, f32, slot * ple_width), null);
        }
        const pool = metal.Pool.init();
        defer pool.deinit();
        const prior = self.batch_pending;
        self.batch_pending = null;
        defer if (prior) |prepared| prepared.cmd.releaseRetained();
        const cmd = if (prior != null and prior.?.matches(rows))
            prior.?.cmd
        else
            try self.encodeActiveBuffer(rows);
        cmd.commit();
        if (self.lookahead) {
            var next_rows = table;
            for (next_rows[0..rows.len]) |*row| {
                row.at.position += 1;
                if (row.at.position >= self.state[row.at.lane].kv_capacity) break;
            } else if (self.encodeActiveBuffer(next_rows[0..rows.len])) |next| {
                next.retain();
                self.batch_pending = .{ .cmd = next, .rows = next_rows, .count = rows.len };
            } else |_| {} // Optional; do not fail an already committed step.
        }
        const gpu = cmd.wait() catch |err| {
            self.discardBatchPending();
            for (rows) |row| self.state[row.at.lane].valid = false;
            return err;
        };
        var result: ActiveResult = .{ .count = rows.len, .gpu = gpu };
        for (rows, 0..) |row, slot| {
            const lane = row.at.lane;
            self.state[lane].position += 1;
            self.publish(lane, row.output, sub(self.rows.x, u16, slot * hidden), slot);
            result.tokens[slot] = self.winnerLane(lane);
        }
        self.last_lane = rows[0].at.lane;
        return result;
    }

    fn encodeActiveBuffer(self: *Engine, rows: []const ActiveRow) !metal.CommandBuffer {
        return self.encodeBuffer(.{ .count = rows.len, .active = rows }, .none);
    }

    fn encodeBuffer(self: *Engine, plan: RowPlan, output: Output) !metal.CommandBuffer {
        const cmd = try self.queue.commandBuffer();
        const single = plan.count == 1 and plan.media == null;
        var enc = if (single and self.concurrent) try cmd.concurrentEncoder() else try cmd.encoder();
        var cache: metal.BindingCache = .{};
        enc.cache = &cache;
        if (single) {
            try self.encodeSingle(SerialGraph{ .enc = enc }, plan.stream, plan.start, output, plan.prefill);
        } else {
            self.encodeRows(enc, plan, output);
        }
        enc.end();
        return cmd;
    }

    fn loadWeights(self: *Engine, model: *const Model, bits: u8) !void {
        self.embed = (try model.resolveDense(checkpoint.embedding_key)).binding;
        self.final_hc = .{
            .norm = (try model.resolveDense(checkpoint.final_hc_prefix ++ ".hc_norm.weight")).binding,
            .down = (try model.resolveDense(checkpoint.final_hc_prefix ++ ".input_mix_weight_down.weight")).binding,
            .up = (try model.resolveDense(checkpoint.final_hc_prefix ++ ".input_mix_weight_up.weight")).binding,
            .inject = false,
        };
        self.head = if (bits == 16)
            .{ .bits = 16, .weight = (try model.resolveDense(checkpoint.head_key)).binding }
        else head: {
            const h = model.affineHead() orelse return error.MissingAffineHead;
            if (h.bits != bits or h.group_size != 64) return error.InvalidAffineHead;
            break :head .{ .bits = h.bits, .weight = h.weights.binding, .scales = h.scales.binding, .biases = h.biases.binding };
        };
        self.ple = .{
            .key = try layerWeight(model, ple_layer, "ple.key_proj.weight"),
            .value = try layerWeight(model, ple_layer, "ple.value_proj.weight"),
            .norm_key = try layerWeight(model, ple_layer, "ple.norm_key.weight"),
            .norm_query = try layerWeight(model, ple_layer, "ple.norm_query.weight"),
            .norm_conv = try layerWeight(model, ple_layer, "ple.norm_conv.weight"),
            .conv = try layerWeight(model, ple_layer, "ple.conv1d.weight"),
            .tail = try self.allocLaneBuffers(u16, hc_width * (ple_taps - 1) * ple_dilation),
        };
        for (&self.weights, 0..) |*l, idx| {
            l.attn_hc = try layerHc(model, idx, .attention);
            l.mlp_hc = try layerHc(model, idx, .mlp);
            l.attention = switch (try checkpoint.attention(idx)) {
                .gdn => .{ .gdn = .{
                    .input = try groupProjections(&.{
                        try layerProj(model, idx, "linear_attn.in_proj_qkv", hidden, gdn_qkv),
                        try layerProj(model, idx, "linear_attn.in_proj_z", hidden, gdn_out),
                    }),
                    .ba = (try model.gdnBA(idx)).binding,
                    .conv = try layerWeight(model, idx, "linear_attn.conv1d.weight"),
                    .a_log = try layerWeight(model, idx, "linear_attn.A_log"),
                    .dt_bias = try layerWeight(model, idx, "linear_attn.dt_bias"),
                    .norm = try layerWeight(model, idx, "linear_attn.norm.weight"),
                    .out = try layerProj(model, idx, "linear_attn.out_proj", gdn_out, hidden),
                    .tail = try self.allocLaneSlab(u16, gdn_qkv * (conv_taps - 1)),
                    .recurrent = try self.allocLaneSlab(f32, gdn_out * gdn_dim),
                } },
                .qsa => qsa: {
                    const keys = try self.allocKv();
                    const values = try self.allocKv();
                    break :qsa .{ .qsa = .{
                        .input = try groupProjections(&.{
                            try layerProj(model, idx, "self_attn.q_proj", hidden, 2 * q_width),
                            try layerProj(model, idx, "self_attn.k_proj", hidden, kv_width),
                            try layerProj(model, idx, "self_attn.v_proj", hidden, kv_width),
                        }),
                        .out = try layerProj(model, idx, "self_attn.o_proj", q_width, hidden),
                        .q_norm = try layerWeight(model, idx, "self_attn.q_norm.weight"),
                        .k_norm = try layerWeight(model, idx, "self_attn.k_norm.weight"),
                        .base = .{ .key = keys[0], .value = values[0] },
                        .k_cache = keys,
                        .v_cache = values,
                    } };
                },
            };
            l.router = try layerWeight(model, idx, "mlp.gate.weight");
            const sh_gate = try layerProj(model, idx, "mlp.shared_expert.gate_proj", hidden, intermediate);
            const sh_up = try layerProj(model, idx, "mlp.shared_expert.up_proj", hidden, intermediate);
            const sh_down = try layerProj(model, idx, "mlp.shared_expert.down_proj", intermediate, hidden);
            l.shared_params = .{ .gate = sh_gate.params.matrix, .up = sh_up.params.matrix, .down = sh_down.params.matrix };
            if (!l.shared_params.gate.alignedF16Layout() or !l.shared_params.up.alignedF16Layout() or !l.shared_params.down.alignedF16Layout())
                return error.UnsupportedSharedExpertLayout;
            l.shared_shard = sh_gate.shard;
            l.shared_scalar = try layerWeight(model, idx, "mlp.shared_expert_gate.weight");
            l.expert_desc = try self.alloc(exl3.Expert, experts);
            for (asSlice(exl3.Expert, l.expert_desc), 0..) |*expert, e| {
                expert.* = .{
                    .gate_up = (try loadMatrix(model, idx, e, "gate_up", hidden, 2 * intermediate)).params.matrix,
                    .down = (try loadMatrix(model, idx, e, "down", intermediate, hidden)).params.matrix,
                };
            }
            l.expert_shard = model.routed[idx].buffer.binding();
        }
    }

    fn encodeSingle(self: *Engine, graph: anytype, lane: usize, position: usize, output: Output, flash: bool) !void {
        const s = &self.scratch;
        self.launch(try graph.stage(.embed, 0), .qwen4_embed_bf16, &.{ self.embed, s.embed_token, s.h[0] }, words(.{ hidden, streams, vocab }), 128, .{ .width = div(hc_width, 128) });
        for (&self.weights, 0..) |*layer, idx| {
            const h = s.h[idx % 2];
            const h_next = s.h[1 - idx % 2];
            if (idx == ple_layer) self.encodePle(try graph.stage(.ple, 0), self.ple.tail[lane], @intCast(position), s.ple_in, h);
            try self.encodeHc(graph, false, layer.attn_hc, h, s.attn_in, s.attn_gate, null);
            try self.encodeSingleAttention(graph, layer, .{ .lane = lane, .position = position }, s.attn_in, flash);
            try self.encodeHc(graph, false, layer.mlp_hc, h, s.x, s.inject, .{ .h_next = h_next, .gate = s.attn_gate });
            try self.encodeMoe(graph, layer, s.x, s.attn_delta);
            self.residual(try graph.stage(.hc_post_moe_residual, 0), h_next);
        }
        if (output == .none) return;
        try self.encodeHc(graph, true, self.final_hc, s.h[layers % 2], s.x, s.inject, null);
        if (output != .hidden) {
            const bits: usize = self.head.bits;
            self.encodeHeadFrom(try graph.stage(.lm_head_argmax, vocab * hidden * bits / 8 + @as(usize, if (bits == 16) 0 else vocab * hidden / 64 * 4)), s.x, self.headOutput(lane, 0, output));
        }
    }

    const RowLocation = struct { lane: usize, position: usize };

    fn encodeSingleAttention(self: *const Engine, graph: anytype, layer: *const Layer, at: RowLocation, x: B, flash: bool) !void {
        const s = &self.scratch;
        const group = switch (layer.attention) {
            .gdn => |g| g.input,
            .qsa => |q| q.input,
        };
        const input_stage: Stage = switch (layer.attention) {
            .gdn => .gdn_exl3_qkvz,
            .qsa => .qsa_exl3_qkv,
        };
        var bytes: usize = 0;
        if (isProfiling(@TypeOf(graph))) for (group.params.projections[0..group.params.count]) |p| {
            bytes += matrixBytes(p.matrix, p.k, p.n);
        };
        self.projectGroup(try graph.stage(input_stage, bytes), group, x, s.attn_raw, 1, false);
        switch (layer.attention) {
            .gdn => |g| try self.encodeGdn(graph, g, at.lane, x, s.attn_raw),
            .qsa => |q| {
                try self.encodeQsa(graph, q, at.lane, @intCast(at.position), s.attn_raw, s.gdn_y, flash);
                self.project(try graph.stage(.qsa_exl3_w_o, if (isProfiling(@TypeOf(graph))) projectionBytes(q.out.params) else 0), q.out, s.gdn_y, s.attn_delta);
            },
        }
    }

    fn encodeRows(self: *Engine, enc: metal.Encoder, plan: RowPlan, output: Output) void {
        const r = &self.rows;
        const s = &self.scratch;
        const m: u32 = @intCast(plan.count);
        const graph: SerialGraph = .{ .enc = enc };
        var lane_ids: [max_lanes]u32 = @splat(0);
        var qsa_active: QsaActive = .{ .capacity = @intCast(self.baseCapacity()), .kv_bits = self.kv_bits };
        if (plan.active) |active| for (active, 0..) |row, i| {
            lane_ids[i] = @intCast(row.at.lane);
            qsa_active.rows[i] = .{
                .lane = if (self.state[row.at.lane].kv_capacity == self.baseCapacity()) @intCast(row.at.lane) else QsaActive.detached,
                .position = @intCast(row.at.position),
                .rope_position = @floatFromInt(@as(i32, @intCast(row.at.position)) + self.state[row.at.lane].rope_delta),
            };
        };
        const embed_grid: metal.Size = .{ .width = div(hc_width, 128), .height = m };
        self.launch(enc, .qwen4_rows_embed, &.{ self.embed, r.tokens, r.h[0] }, words(.{ hidden, streams, vocab }), 128, embed_grid);
        if (plan.media) |media| {
            self.launch(enc, .qwen4_replace_vision_rows, &.{ r.h[0], media.features, media.mask }, words(.{ hidden, streams }), 128, embed_grid);
        }
        for (&self.weights, 0..) |*layer, idx| {
            const h = r.h[idx % 2];
            const h_next = r.h[1 - idx % 2];
            if (idx == ple_layer) {
                // Project the whole PLE slab before advancing the convolution
                // tail for each position. The attention buffers are dead here.
                self.launch(enc, .qwen4_float_to_bf16, &.{ r.ple_in, r.x }, words(.{m * ple_width}), 128, .{ .width = div(m * ple_width, 128) });
                self.rowsGemv(enc, r.x, self.ple.key, r.normed, ple_width, hc_width, m);
                self.rowsGemv(enc, r.x, self.ple.value, r.ctx, ple_width, hidden, m);
                for (0..m) |i| {
                    const at = plan.at(i);
                    self.encodePleTail(enc, self.ple.tail[at.lane], @intCast(at.position), sub(h, u16, i * hc_width), sub(r.normed, u16, i * hc_width), sub(r.ctx, u16, i * hidden));
                }
            }
            const causal = plan.active == null;
            self.encodeRowsHc(enc, m, layer.attn_hc, h, r.gate, null, causal);
            const group, const project_out = switch (layer.attention) {
                .gdn => |g| .{ g.input, g.out },
                .qsa => |q| .{ q.input, q.out },
            };
            self.projectGroup(enc, group, r.x, r.raw, m, causal);
            if (layer.attention == .gdn)
                self.rowsGemv(enc, r.x, layer.attention.gdn.ba, r.ba, hidden, 2 * value_heads, m);
            if (layer.attention == .gdn) {
                if (plan.active != null) {
                    self.encodeGdnActive(enc, layer.attention.gdn, m, lane_ids);
                } else {
                    // A causal slab retains stream state in registers across positions.
                    self.encodeGdnRows(enc, layer.attention.gdn, plan.stream, m);
                }
            } else if (plan.active) |active| {
                self.encodeQsaActive(enc, layer.attention.qsa, qsa_active, active);
            } else {
                const q = layer.attention.qsa;
                const params = self.qsaParams(plan.stream, @intCast(plan.start));
                const k_cache, const v_cache = .{ q.k_cache[plan.stream], q.v_cache[plan.stream] };
                const k = sub(r.raw, u16, 2 * q_width);
                const v = sub(k, u16, kv_width);
                // Write K/V for the entire slab first. The attention kernel
                // uses each row's physical position as its own causal limit.
                comptime std.debug.assert(q_width <= hc_width);
                std.debug.assert(group.params.output_width == 2 * (q_width + kv_width));
                self.prepareQsa(enc, .{ r.raw, k, v, q.q_norm, q.k_norm, self.rope_freq, r.normed, k_cache, v_cache }, params, m, if (plan.media) |media| media.positions else null);
                const bindings = [_]B{ r.raw, r.normed, k_cache, v_cache, r.ctx };
                // Both paths are batched online softmax. Matrix tiling saves
                // work on long BF16 slabs; short slabs favor finer parallelism.
                if (self.kv_bits == 16 and m >= 8 and plan.start >= long_decode_start) {
                    self.launch(enc, .qwen4_qsa_prefill, &bindings, params ++ [1]u32{m}, 128, .{ .width = q_heads, .height = div(m, 8) });
                } else {
                    self.launch(enc, .qwen4_qsa_online, &bindings, params, 128, .{ .width = q_heads, .height = m });
                }
            }
            self.encodeRowsProjection(enc, project_out, r.delta, m, causal);
            self.encodeRowsHc(enc, m, layer.mlp_hc, h, r.inject, h_next, causal);
            self.encodeRowsMoe(enc, layer, r.x, r.delta, m, causal);
            self.launch(enc, .qwen4_rows_residual, &.{ h_next, r.delta, r.inject }, words(.{ hidden, streams }), 128, .{ .width = div(hc_width, 128), .height = m });
        }
        const h = r.h[layers % 2];
        if (plan.active) |active| {
            for (active) |row| {
                if (row.output != .none) break;
            } else return;
            self.encodeRowsHc(enc, m, self.final_hc, h, r.inject, null, false);
            self.encodeActiveHead(enc, active);
        } else if (output != .none) {
            self.encodeHc(graph, true, self.final_hc, sub(h, u16, (plan.count - 1) * hc_width), s.x, s.inject, null) catch unreachable;
            if (output != .hidden) self.encodeHeadFrom(enc, s.x, self.headOutput(plan.stream, 0, output));
        }
    }

    fn encodeGdnActive(self: *const Engine, enc: metal.Encoder, g: Gdn, m: u32, lane_ids: [max_lanes]u32) void {
        comptime std.debug.assert(gdn_qkv == 8192 and gdn_out == 4096 and value_heads == 32 and gdn_dim == 128 and conv_taps == 4);
        const r = &self.rows;
        // Each shader row reads exactly one lane's disjoint offsets in the
        // persistent slabs. The single-lane/speculative graph still binds
        // individual ranges; no state is copied to or from the packed rows.
        self.launch(enc, .qwen4_gdn_active_conv, &.{ r.raw, g.conv, g.tail[0], r.gdn_activated }, lane_ids, 128, .{ .width = gdn_qkv / 128, .height = m });
        const params = words(.{ key_heads, value_heads, gdn_dim, gdn_dim, @as(u32, @bitCast(eps)) }) ++ lane_ids;
        self.launch(enc, .qwen4_gdn_active_step_gate, &.{ r.gdn_activated, r.ba, g.a_log, g.dt_bias, g.recurrent[0], r.raw, g.norm, r.ctx }, params, 512, .{ .width = value_heads, .height = m });
    }

    fn encodeGdnRows(self: *const Engine, enc: metal.Encoder, g: Gdn, lane: usize, m: u32) void {
        comptime std.debug.assert(gdn_qkv == 8192 and gdn_out == 4096 and value_heads == 32 and gdn_dim == 128);
        const r = &self.rows;
        const params = words(.{ m, @as(u32, @bitCast(eps)) });
        const grid: metal.Size = .{ .width = value_heads, .height = m };
        // HC normalization is no longer live; the similarly sized slab
        // holds Q/K for all value heads until the recurrence completes.
        self.launch(enc, .qwen4_gdn_rows_conv, &.{ r.raw, g.conv, g.tail[lane], r.gdn_activated }, params, 128, .{ .width = gdn_qkv / 128 });
        self.launch(enc, .qwen4_gdn_rows_params, &.{ r.gdn_activated, r.ba, g.a_log, g.dt_bias, r.normed, r.gdn_gates }, [0]u32{}, 32, grid);
        self.launch(enc, .qwen4_gdn_rows_state, &.{ r.gdn_activated, r.normed, r.gdn_gates, g.recurrent[lane], r.gdn_y }, params, 128, .{ .width = gdn_dim / 4, .height = value_heads });
        self.launch(enc, .qwen4_gdn_rows_post, &.{ r.gdn_y, r.raw, g.norm, r.ctx }, params, 32, grid);
    }

    fn encodeRowsProjection(self: *const Engine, enc: metal.Encoder, proj: Proj, out: B, rows: u32, causal: bool) void {
        const r = &self.rows;
        if (canSplitOutput(proj)) {
            // The routed dots slab is dead until the MoE gates below.
            const params: extern struct { proj: exl3.ProjectionParams, rows: u32 } = .{ .proj = proj.params, .rows = rows };
            if (causal and self.matrix_prefill and rows >= 4) {
                self.launch(enc, .exl3_out_had, &.{ r.ctx, proj.shard, r.expert_dots }, params, 32, .{ .width = proj.params.k / 128, .height = rows });
                self.launch(enc, .exl3_out_mma, &.{ r.expert_dots, proj.shard, out }, params, 256, .{ .width = hidden / 128, .height = div(rows, 32) });
            } else {
                self.launch(enc, .exl3_out_pair_dot, &.{ r.ctx, proj.shard, r.expert_dots }, params, 256, .{ .width = hidden / 128, .height = 4, .depth = div(rows, 2) });
                self.launch(enc, .exl3_out_finish, &.{ r.expert_dots, proj.shard, out }, proj.params, 32, .{ .width = hidden / 128, .height = rows });
            }
        } else {
            self.projectGroup(enc, groupProjections(&.{proj}) catch unreachable, r.ctx, out, rows, causal);
        }
    }

    fn encodeRowsMoe(self: *const Engine, enc: metal.Encoder, l: *const Layer, x: B, out: B, m: u32, causal: bool) void {
        const r = &self.rows;
        self.launch(enc, .qwen4_rows_gemv_f32, &.{ x, l.router, r.route_logits }, words(.{ hidden, experts, m }), 64, .{ .width = div(experts, 2), .height = div(m, 4) });
        self.launch(enc, .qwen4_router_topk, &.{ r.route_logits, r.route_ids, r.route_weights }, words(.{ experts, top_k, 1 }), 32 * div(experts, 128), .{ .width = m });

        comptime std.debug.assert(hidden == 2048 and intermediate == 512 and top_k == 8 and experts == 256 and ex_moe.parts() == 4);
        comptime std.debug.assert(top_k * 4 <= experts); // one uint4 per route in the logits slab
        const use_mma = causal and self.matrix_prefill and m >= 4;
        if (use_mma) {
            // Shared weights are identical across prompt rows: use 16x128 MMA.
            enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_mma_had)]);
            enc.setBuffer(0, x);
            enc.setBuffer(1, l.shared_shard);
            enc.setBytes(2, std.mem.asBytes(&l.shared_params));
            enc.setBuffer(3, l.shared_scalar);
            enc.setBuffer(4, r.expert_dots);
            enc.setBytes(5, std.mem.asBytes(&m));
            enc.dispatchGroups(.{ .width = hidden / 128, .height = m, .depth = 3 }, .{ .width = 32 });

            enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_mma_gate_up)]);
            enc.setBuffer(0, l.shared_shard);
            enc.setBytes(1, std.mem.asBytes(&l.shared_params));
            enc.setBuffer(2, r.expert_dots);
            enc.setBytes(3, std.mem.asBytes(&m));
            enc.dispatchGroups(.{ .width = 2 * intermediate / 128, .height = div(m, 32) }, .{ .width = 256 });

            enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_mma_act)]);
            enc.setBuffer(0, l.shared_shard);
            enc.setBytes(1, std.mem.asBytes(&l.shared_params));
            enc.setBuffer(2, r.expert_dots);
            enc.setBytes(3, std.mem.asBytes(&m));
            enc.dispatchGroups(.{ .width = m }, .{ .width = 128 });

            enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_mma_down)]);
            enc.setBuffer(0, r.expert_dots);
            enc.setBuffer(1, l.shared_shard);
            enc.setBytes(2, std.mem.asBytes(&l.shared_params));
            enc.setBuffer(3, r.shared_out);
            enc.setBytes(4, std.mem.asBytes(&m));
            enc.dispatchGroups(.{ .width = hidden / 128, .height = div(m, 32) }, .{ .width = 256 });

            // Routed MoE: bucket routes by expert into 16-row MMA tiles.
            const slots = m * top_k;
            const max_tiles = @min(slots, experts + slots / 16);
            const bucket_buf = r.route_logits;
            const inputs = r.expert_rows;
            self.launch(enc, .exl3_moe_mma_bucket, &.{ r.route_ids, bucket_buf }, slots, 256, .{ .width = 1 });
            self.launch(enc, .exl3_moe_mma_prepare, &.{ x, r.route_ids, l.expert_shard, l.expert_desc, bucket_buf, inputs }, [0]u32{}, 512, .{ .width = slots });
            self.launch(enc, .exl3_moe_mma_gate, &.{ inputs, l.expert_shard, l.expert_desc, bucket_buf, r.expert_dots }, [0]u32{}, 256, .{ .width = 2 * intermediate / 128, .height = max_tiles });
            self.launch(enc, .exl3_moe_mma_activate, &.{ r.expert_dots, r.route_ids, l.expert_shard, l.expert_desc, bucket_buf }, [0]u32{}, 128, .{ .width = slots });
            self.launch(enc, .exl3_moe_mma_down, &.{ r.expert_dots, l.expert_shard, l.expert_desc, r.route_weights, r.expert_rows, bucket_buf }, [0]u32{}, 256, .{ .width = hidden / 128, .height = max_tiles });
        } else {
            // Shared weights are identical across prompt rows and batch lanes.
            const shared_height = div(m, 4);
            enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_rows_dot)]);
            enc.setBuffer(0, x);
            enc.setBuffer(1, l.shared_shard);
            enc.setBytes(2, std.mem.asBytes(&l.shared_params));
            enc.setBuffer(3, l.shared_scalar);
            enc.setBuffer(4, r.expert_dots);
            enc.setBytes(5, std.mem.asBytes(&m));
            enc.dispatchGroups(.{ .width = exl3.SharedParams.dot_groups, .height = shared_height }, .{ .width = 128 });
            enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_rows_down)]);
            enc.setBuffer(0, r.expert_dots);
            enc.setBuffer(1, l.shared_shard);
            enc.setBytes(2, std.mem.asBytes(&l.shared_params));
            enc.setBuffer(3, r.shared_out);
            enc.setBytes(4, std.mem.asBytes(&m));
            enc.dispatchGroups(.{ .width = exl3.SharedParams.down_groups, .height = shared_height }, .{ .width = 512 });

            // The serial encoder orders the scratch reuse: logits are dead
            // after top-k, and down can overwrite the rotated gate inputs.
            const route_groups = r.route_logits;
            const inputs = r.expert_rows;
            self.launch(enc, .exl3_moe_rows_prepare, &.{ x, r.route_ids, l.expert_shard, l.expert_desc, inputs, route_groups }, m * top_k, 512, .{ .width = m * top_k });
            self.launch(enc, .exl3_moe_rows_gate, &.{ inputs, r.route_ids, l.expert_shard, l.expert_desc, route_groups, r.expert_dots }, [0]u32{}, 256, .{ .width = intermediate / 64, .height = top_k, .depth = ex_moe.parts() * m });
            self.launch(enc, .exl3_moe_rows_activate, &.{ r.expert_dots, r.route_ids, l.expert_shard, l.expert_desc }, [0]u32{}, 128, .{ .width = top_k, .height = m });
            self.launch(enc, .exl3_moe_rows_down, &.{ r.expert_dots, r.route_ids, l.expert_shard, l.expert_desc, r.route_weights, r.expert_rows, route_groups }, [0]u32{}, 256, .{ .width = hidden / 128, .height = top_k, .depth = m });
        }
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_moe_merge)]);
        enc.setBuffer(0, r.expert_rows);
        enc.setBuffer(1, r.shared_out);
        enc.setBytes(2, std.mem.asBytes(&ex_moe));
        enc.setBuffer(3, out);
        enc.dispatchGroups(.{ .width = hidden / 128, .height = m }, .{ .width = 128 });
    }

    fn rowsGemv(self: *const Engine, enc: metal.Encoder, x: B, w: B, y: B, k: u32, n: u32, m: u32) void {
        self.launch(enc, .qwen4_rows_gemv, &.{ x, w, y }, words(.{ k, n, m }), 64, .{ .width = div(n, 2), .height = div(m, 4) });
    }

    fn encodeRowsHc(self: *const Engine, enc: metal.Encoder, m: u32, hc: Hc, h: B, inject: B, h_next: ?B, causal: bool) void {
        const r = &self.rows;
        const params = words(.{ hidden, hidden, @as(u32, @bitCast(eps)) });
        const grid: metal.Size = .{ .width = 1, .height = streams, .depth = m };
        if (h_next) |next| {
            self.launch(enc, .qwen4_rows_hc_residual_norm, &.{ h, hc.norm, r.delta, r.gate, r.normed, next }, params, 32, grid);
        } else {
            self.launch(enc, .qwen4_rows_hc_norm, &.{ h, hc.norm, r.normed }, params, 32, grid);
        }
        const n: u32 = if (hc.inject) hc_rank + streams else hc_rank;
        const hc_params = words(.{ hidden, streams, hc_rank, m, n });
        // Keep decode's vector reduction order independent of the number
        // of co-scheduled lanes. The matrix HC is a causal prefill shortcut.
        if (causal and self.matrix_prefill and m >= 8 and m % 8 == 0) {
            const dims = words(.{ hc_width, n, m });
            self.launch(enc, .qwen4_hc_down_matrix, &.{ r.normed, hc.down, r.expert_dots }, dims, 128, .{ .width = div(n, 32), .height = div(m, 8), .depth = 8 });
            self.launch(enc, .qwen4_hc_down_matrix_finish, &.{ r.expert_dots, r.low }, dims, 128, .{ .width = div(n, 128), .height = m });
            // GDN intermediates and expert-dot storage are dead at this point.
            self.launch(enc, .qwen4_hc_up_matrix_prep, &.{ r.low, r.gdn_activated, inject }, hc_params, 128, .{ .width = hc_rank / 128, .height = m });
            self.launch(enc, .qwen4_hc_up_matrix, &.{ r.gdn_activated, hc.up, r.expert_dots }, hc_params, 128, .{ .width = hc_width / 32, .height = m / 8 });
            self.launch(enc, .qwen4_hc_up_matrix_finish, &.{ r.expert_dots, r.normed, r.x }, hc_params, 128, .{ .width = hidden / 128, .height = m });
        } else {
            self.rowsGemv(enc, r.normed, hc.down, r.low, hc_width, n, m);
            self.launch(enc, .qwen4_rows_hc_up, &.{ r.normed, r.low, hc.up, r.x, inject }, hc_params, 128, .{ .width = div(hidden, 4), .height = div(m, 4) });
        }
    }

    fn launch(self: *const Engine, enc: metal.Encoder, kernel: Kernel, bindings: []const B, params: anytype, width: usize, grid: metal.Size) void {
        enc.setPipeline(self.pipeline[@backingInt(kernel)]);
        for (bindings, 0..) |b, i| enc.setBuffer(i, b);
        if (@sizeOf(@TypeOf(params)) != 0) enc.setBytes(bindings.len, std.mem.asBytes(&params));
        // Serial MTLComputeCommandEncoder; dispatches are ordered, with all
        // resources hazard-tracked and intermediate writes visible to successors.
        enc.dispatchGroups(grid, .{ .width = width });
    }

    fn gemv(self: *const Engine, enc: metal.Encoder, x: B, w: B, y: B, k: u32, n: u32, fp32_out: bool) void {
        self.launch(enc, if (fp32_out) .qwen4_gemv_bf16_f32 else .qwen4_gemv_bf16, &.{ x, w, y }, words(.{ k, n }), 128, .{ .width = div(n, 4) });
    }

    fn norm(self: *const Engine, enc: metal.Encoder, kernel: Kernel, bindings: []const B, width: u32, weight_stride: u32, rows: u32) void {
        self.launch(enc, kernel, bindings, words(.{ width, weight_stride, @as(u32, @bitCast(eps)) }), 32, .{ .width = rows });
    }

    fn canSplitOutput(p: Proj) bool {
        return p.params.k == 4096 and p.params.n == hidden and p.params.matrix.alignedF16Layout();
    }

    fn project(self: *const Engine, enc: metal.Encoder, p: Proj, x: B, out: B) void {
        if (canSplitOutput(p)) {
            // No expert data is live during the attention output projection.
            const dots = self.scratch.expert_dots;
            self.launch(enc, .exl3_out_dot, &.{ x, p.shard, dots }, p.params, 256, .{ .width = hidden / 128, .height = 4 });
            enc.synchronize();
            self.launch(enc, .exl3_out_finish, &.{ dots, p.shard, out }, p.params, 32, .{ .width = hidden / 128 });
            return;
        }
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_project)]);
        enc.setBuffer(0, x);
        enc.setBuffer(1, p.shard);
        enc.setBytes(2, std.mem.asBytes(&p.params));
        enc.setBuffer(3, out);
        enc.dispatchGroups(.{ .width = p.params.n / 128 }, .{ .width = if (p.params.k >= 512) 512 else 256 });
    }

    fn projectGroup(self: *const Engine, enc: metal.Encoder, group: ProjGroup, x: B, out: B, rows: u32, causal: bool) void {
        var params = group.params;
        params.rows = rows;
        const dense = rows >= 4 and group.params.input_width == hidden and for (params.projections[0..params.count]) |p| {
            if (!(p.n == 512 or p.n == 4096 or p.n == 8192) or !p.matrix.alignedF16Layout()) break false;
        } else true;
        if (dense) {
            const rotated = self.rows.expert_dots;
            self.launch(enc, .exl3_dense_input_had, &.{ x, group.shard, rotated }, params, 32, .{ .width = hidden / 128, .height = rows, .depth = params.count });
            enc.synchronize();
            if (causal and self.matrix_prefill) {
                self.launch(enc, .exl3_dense_input_mma, &.{ rotated, group.shard, out }, params, 256, .{ .width = params.output_width / 128, .height = div(rows, 64) });
            } else {
                self.launch(enc, .exl3_dense_input_dot, &.{ rotated, group.shard, out }, params, 512, .{ .width = params.output_width / 128, .height = div(rows, 4) });
            }
            return;
        }
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_project_group)]);
        enc.setBuffer(0, x);
        enc.setBuffer(1, group.shard);
        enc.setBytes(2, std.mem.asBytes(&params));
        enc.setBuffer(3, out);
        enc.dispatchGroups(.{ .width = params.output_width / 128, .height = div(rows, 2) }, .{ .width = 512 });
    }

    const Prior = struct { h_next: B, gate: B };
    fn encodeHc(self: *const Engine, graph: anytype, comptime final: bool, hc: Hc, h: B, mix_out: B, inject_out: B, prior: ?Prior) !void {
        const s = &self.scratch;
        const n: u32 = if (hc.inject) hc_rank + streams else hc_rank;
        var enc = try graph.stage(if (final) .final_hc else .hc_residual_norm, 0);
        const norm_params = words(.{ hidden, hidden, @as(u32, @bitCast(eps)) });
        const tile_grid: metal.Size = .{ .width = div(hidden, 256), .height = streams };
        if (prior) |prev| {
            self.launch(enc, .qwen4_hc_residual_norm_parallel, &.{ h, hc.norm, s.attn_delta, prev.gate, s.normed, prev.h_next }, norm_params, 256, tile_grid);
        } else {
            self.launch(enc, .qwen4_hc_tiled_norm_parallel, &.{ h, hc.norm, s.normed }, norm_params, 256, tile_grid);
        }
        if (!final) enc = try graph.stage(.hc_down_inject, @as(usize, n) * hc_width * 2) else enc.synchronize();
        self.launch(enc, .qwen4_gemv_bf16_k8192, &.{ s.normed, hc.down, s.hc_low }, words(.{ hc_width, n }), 32, .{ .width = n });
        if (!final) enc = try graph.stage(.hc_up_collapse, 0) else enc.synchronize();
        const up_params = words(.{ hidden, streams, hc_rank });
        const up_grid: metal.Size = .{ .width = hidden / 4 };
        if (hc.inject) {
            self.launch(enc, .qwen4_hc_up_collapse_inject_streams, &.{ s.normed, s.hc_low, hc.up, mix_out, inject_out }, up_params, 128, up_grid);
        } else {
            self.launch(enc, .qwen4_hc_up_collapse_streams, &.{ s.normed, s.hc_low, hc.up, mix_out }, up_params, 128, up_grid);
        }
    }

    fn residual(self: *const Engine, enc: metal.Encoder, h: B) void {
        const s = &self.scratch;
        self.launch(enc, .qwen4_hc_residual, &.{ h, s.attn_delta, s.inject }, words(.{ hidden, streams }), 128, .{ .width = div(hc_width, 128) });
    }

    fn encodeGdn(self: *const Engine, graph: anytype, l: Gdn, lane: usize, x: B, qkv: B) !void {
        const s = &self.scratch;
        self.launch(try graph.stage(.gdn_w_ba, hidden * 2 * value_heads * 2), .qwen4_gdn_ba_vec, &.{ x, l.ba, s.b }, [0]u32{}, 32, .{ .width = 2 * value_heads });
        try self.encodeGdnState(graph, l, lane, qkv, s.b, s.gdn_y);
        self.project(try graph.stage(.gdn_exl3_w_out, if (isProfiling(@TypeOf(graph))) projectionBytes(l.out.params) else 0), l.out, s.gdn_y, s.attn_delta);
    }

    fn encodeGdnState(self: *const Engine, graph: anytype, l: Gdn, lane: usize, qkv: B, ba: B, out: B) !void {
        const s = &self.scratch;
        self.launch(try graph.stage(.gdn_conv, 0), .qwen4_gdn_conv, &.{ qkv, l.conv, l.tail[lane], s.conv }, words(.{ gdn_qkv, conv_taps }), 128, .{ .width = div(gdn_qkv, 128) });
        self.launch(try graph.stage(.gdn_step_gate, 0), .qwen4_gdn_step_gate, &.{ s.conv, sub(ba, u16, value_heads), ba, l.a_log, l.dt_bias, l.recurrent[lane], sub(qkv, u16, gdn_qkv), l.norm, out }, words(.{ key_heads, value_heads, gdn_dim, gdn_dim, @as(u32, @bitCast(eps)) }), 512, .{ .width = value_heads });
    }

    fn encodeGdnBranchState(self: *const Engine, enc: metal.Encoder, l: Gdn, prior: GdnStateBindings, next: GdnStateBindings, qkv: B, ba: B, out: B) void {
        // Siblings share the read-only parent; the two kernels direct their
        // updated tail and recurrence to the child without an extra copy.
        const conv = self.scratch.conv;
        self.launch(enc, .qwen4_gdn_conv_branch, &.{ qkv, l.conv, prior.tail, next.tail, conv }, words(.{ gdn_qkv, conv_taps }), 128, .{ .width = div(gdn_qkv, 128) });
        const params = words(.{ key_heads, value_heads, gdn_dim, gdn_dim, @as(u32, @bitCast(eps)) });
        self.launch(enc, .qwen4_gdn_step_gate_branch, &.{ conv, sub(ba, u16, value_heads), ba, l.a_log, l.dt_bias, prior.recurrent, next.recurrent, sub(qkv, u16, gdn_qkv), l.norm, out }, params, 512, .{ .width = value_heads });
    }

    const QsaActive = extern struct {
        const Row = extern struct { lane: u32, position: u32, rope_position: f32 };
        const detached = std.math.maxInt(u32);
        capacity: u32,
        kv_bits: u32,
        rows: [max_lanes]Row = @splat(.{ .lane = detached, .position = 0, .rope_position = 0 }),
    };

    fn encodeQsaActive(self: *const Engine, enc: metal.Encoder, q: Qsa, active: QsaActive, rows: []const ActiveRow) void {
        comptime std.debug.assert(q_heads == 16 and kv_heads == 2 and head_dim == 256 and rotary == 64);
        const r = &self.rows;
        var short = active;
        var has_shared_short = false;
        for (short.rows[0..rows.len]) |*row| {
            if (row.position >= long_decode_start) row.lane = QsaActive.detached;
            has_shared_short = has_shared_short or row.lane != QsaActive.detached;
        }
        if (has_shared_short) {
            self.launch(enc, .qwen4_qsa_prepare_active, &.{ r.raw, q.q_norm, q.k_norm, self.rope_freq, r.normed, q.base.key, q.base.value }, short, 32, .{ .width = q_heads + kv_heads, .height = rows.len });
            self.launch(enc, .qwen4_qsa_online_active, &.{ r.raw, r.normed, q.base.key, q.base.value, r.ctx }, short, 128, .{ .width = q_heads, .height = rows.len });
        }
        // Grown caches use per-lane bindings. Long rows always route through
        // Split-K, regardless of which cache owns the backing storage.
        const graph: SerialGraph = .{ .enc = enc };
        for (short.rows[0..rows.len], rows, 0..) |row, src, i| {
            if (row.lane == QsaActive.detached)
                self.encodeQsa(graph, q, src.at.lane, row.position, sub(r.raw, u16, i * 2 * (q_width + kv_width)), sub(r.ctx, u16, i * q_width), false) catch unreachable;
        }
    }

    const QsaParams = [8]u32;

    fn qsaParams(self: *const Engine, lane: usize, position: u32) QsaParams {
        const rope_position: f32 = @floatFromInt(@as(i32, @intCast(position)) + self.state[lane].rope_delta);
        return words(.{ q_heads, kv_heads, head_dim, rotary, position, @as(u32, @bitCast(rope_position)), @as(u32, @bitCast(eps)), self.kv_bits });
    }

    fn prepareQsa(self: *const Engine, enc: metal.Encoder, bindings: [9]B, params: QsaParams, rows: u32, positions: ?B) void {
        comptime std.debug.assert(rotary == 64);
        const grid: metal.Size = .{ .width = q_heads + kv_heads, .height = rows };
        if (positions) |p| {
            self.launch(enc, .qwen4_qsa_prepare_mrope64, &(bindings ++ [1]B{p}), params, 32, grid);
        } else {
            self.launch(enc, .qwen4_qsa_prepare, &bindings, params, 32, grid);
        }
    }

    fn encodeQsa(self: *const Engine, graph: anytype, l: Qsa, lane: usize, position: u32, q: B, out: B, flash: bool) !void {
        const s = &self.scratch;
        const k = sub(q, u16, 2 * q_width);
        const v = sub(k, u16, kv_width);
        const params = self.qsaParams(lane, position);
        const k_cache, const v_cache = .{ l.k_cache[lane], l.v_cache[lane] };
        self.prepareQsa(try graph.stage(.qsa_prepare, 0), .{ q, k, v, l.q_norm, l.k_norm, self.rope_freq, s.q_norm, k_cache, v_cache }, params, 1, null);
        const enc = try graph.stage(.qsa_scores_attend, 0);
        if (flash or position < long_decode_start) {
            self.launch(enc, .qwen4_qsa_online, &.{ q, s.q_norm, k_cache, v_cache, out }, params, 128, .{ .width = q_heads });
        } else {
            self.encodeQsaLong(enc, q, s.q_norm, k_cache, v_cache, out, params);
        }
    }

    fn encodeQsaLong(self: *const Engine, enc: metal.Encoder, q: B, normalized: B, k_cache: B, v_cache: B, out: B, params: QsaParams) void {
        const splits = qsaDecodeSplits(params[4]);
        const split_params = params ++ [1]u32{splits};
        const partial = self.scratch.qsa_partial;
        self.launch(enc, .qwen4_qsa_split, &.{ normalized, k_cache, v_cache, partial }, split_params, 128, .{ .width = q_heads, .height = splits });
        enc.synchronize();
        self.launch(enc, .qwen4_qsa_split_combine, &.{ q, partial, out }, split_params, 128, .{ .width = q_heads });
    }

    fn encodePle(self: *const Engine, enc: metal.Encoder, tail: B, position: u32, raw: B, h: B) void {
        const s = self.scratch;
        const w = self.ple;
        self.launch(enc, .qwen4_float_to_bf16, &.{ raw, s.ple_emb }, words(.{ple_width}), 128, .{ .width = div(ple_width, 128) });
        enc.synchronize();
        self.gemv(enc, s.ple_emb, w.key, s.ple_k, ple_width, hc_width, false);
        self.gemv(enc, s.ple_emb, w.value, s.ple_v, ple_width, hidden, false);
        enc.synchronize();
        self.encodePleTail(enc, tail, position, h, s.ple_k, s.ple_v);
    }

    fn encodePleTail(self: *const Engine, enc: metal.Encoder, tail: B, position: u32, h: B, k: B, v: B) void {
        const s = &self.scratch;
        const w = self.ple;
        self.norm(enc, .qwen4_rmsnorm, &.{ h, w.norm_query, s.ple_q }, hidden, hidden, streams);
        self.norm(enc, .qwen4_rmsnorm, &.{ k, w.norm_key, k }, hidden, hidden, streams);
        enc.synchronize();
        self.launch(enc, .qwen4_ple_gate, &.{ k, s.ple_q, v, s.ple_gv }, words(.{ hidden, streams }), 32, .{ .width = streams });
        enc.synchronize();
        self.norm(enc, .qwen4_rmsnorm, &.{ s.ple_gv, w.norm_conv, s.ple_gv_norm }, hidden, hidden, streams);
        enc.synchronize();
        self.launch(enc, .qwen4_ple_conv, &.{ h, s.ple_gv, s.ple_gv_norm, w.conv, tail }, words(.{ hc_width, ple_taps, ple_dilation, position }), 128, .{ .width = div(hc_width, 128) });
    }

    fn encodeMoe(self: *const Engine, graph: anytype, l: *const Layer, x: B, delta: B) !void {
        const s = self.scratch;
        var enc = try graph.stage(.router_dot_topk, hidden * experts * 2);
        if (self.fused_router) {
            self.routerFused(enc, x, l.router, s.route_ids, s.route_weights);
        } else {
            self.launch(enc, .qwen4_router_dot_vec, &.{ x, l.router, s.route_logits }, [0]u32{}, 64, .{ .width = experts / 2 });
            if (!enc.concurrent) self.routerTopk(enc, s.route_ids, s.route_weights);
        }
        if (comptime isProfiling(@TypeOf(graph))) {
            if (graph.report.verify_router) {
                try graph.flush();
                // Compare on the same live activation in an untimed buffer.
                try self.verifyRouter(l.router, x);
                graph.report.router_matches += 1;
            }
        }
        const shared_bytes = if (isProfiling(@TypeOf(graph))) matrixBytes(l.shared_params.gate, hidden, intermediate) +
            matrixBytes(l.shared_params.up, hidden, intermediate) + matrixBytes(l.shared_params.down, intermediate, hidden) + hidden * 2 else 0;
        enc = try graph.stage(.shared_exl3, shared_bytes);
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_decode_dot)]);
        enc.setBuffer(0, x);
        enc.setBuffer(1, l.shared_shard);
        enc.setBytes(2, std.mem.asBytes(&l.shared_params));
        enc.setBuffer(3, l.shared_scalar);
        enc.setBuffer(4, s.sh_dots);
        enc.setBuffer(5, s.sh_sigmoid);
        const dot_threads = 256;
        // B=1 doubles the SIMDgroups sharing a rotation. Layer 0 adds the
        // table builders; the existing shared-dot barrier also orders them.
        const table_groups: usize = if (l == &self.weights[0]) Scratch.sh_sigmoid_count / dot_threads else 0;
        enc.dispatchGroups(.{ .width = (exl3.SharedParams.dot_groups - 1) / 2 + 1 + table_groups }, .{ .width = dot_threads });
        if (enc.concurrent) {
            enc.barrier();
            if (!self.fused_router) self.routerTopk(enc, s.route_ids, s.route_weights);
        }
        const overlap = enc.concurrent;
        if (!overlap) self.encodeSharedDown(enc, l);

        enc = try graph.stage(.routed_exl3, 0);
        // Router top-k and the shared dot are complete here. The two passes
        // use disjoint scratch; overlap shared down with routed gate/up.
        if (overlap) self.encodeSharedDown(enc, l);
        if (comptime isProfiling(@TypeOf(graph))) {
            // stage() waited for the router; descriptors identify the actual
            // quantization rates of the experts selected for this input row.
            const desc = asSlice(exl3.Expert, l.expert_desc);
            for (asSlice(u32, s.route_ids)[0..top_k]) |id| if (id < desc.len) {
                graph.report.stages.getPtr(.routed_exl3).bytes += matrixBytes(desc[id].gate_up, hidden, 2 * intermediate) +
                    matrixBytes(desc[id].down, intermediate, hidden);
            };
        }
        // B=1 MoE shader SRAM and indexing are specialized for this shape.
        comptime std.debug.assert(hidden == 2048 and intermediate == 512 and top_k == 8 and ex_moe.parts() == 4);
        // Routed stage constants precede an output binding (unlike Qwen4 stages).
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_moe_gate)]);
        for ([_]B{ x, s.route_ids, l.expert_shard, l.expert_desc }, 0..) |b, i| enc.setBuffer(i, b);
        enc.setBytes(4, std.mem.asBytes(&ex_moe));
        enc.setBuffer(5, s.expert_dots);
        enc.dispatchGroups(.{ .width = intermediate / 32, .height = top_k, .depth = ex_moe.parts() }, .{ .width = 128 });
        enc.synchronize();
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_moe_down)]);
        for ([_]B{ s.expert_dots, s.route_ids, l.expert_shard, l.expert_desc }, 0..) |b, i| enc.setBuffer(i, b);
        enc.setBytes(4, std.mem.asBytes(&ex_moe));
        enc.setBuffer(5, s.route_weights);
        enc.setBuffer(6, s.expert_rows);
        enc.dispatchGroups(.{ .width = hidden / 128, .height = top_k }, .{ .width = 256 });
        enc.synchronize();
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_moe_merge)]);
        enc.setBuffer(0, s.expert_rows);
        enc.setBuffer(1, s.sh_out);
        enc.setBytes(2, std.mem.asBytes(&ex_moe));
        enc.setBuffer(3, delta);
        enc.dispatchGroups(.{ .width = hidden / 128 }, .{ .width = 128 });
    }

    fn encodeSharedDown(self: *const Engine, enc: metal.Encoder, l: *const Layer) void {
        const s = &self.scratch;
        enc.setPipeline(self.pipeline[@backingInt(Kernel.exl3_shared_decode_down)]);
        enc.setBuffer(0, s.sh_dots);
        enc.setBuffer(1, l.shared_shard);
        enc.setBytes(2, std.mem.asBytes(&l.shared_params));
        enc.setBuffer(3, s.sh_out);
        enc.setBuffer(4, s.sh_sigmoid);
        enc.dispatchGroups(.{ .width = exl3.SharedParams.down_groups }, .{ .width = 512 });
    }

    fn routerTopk(self: *const Engine, enc: metal.Encoder, ids: B, weights: B) void {
        self.launch(enc, .qwen4_router_topk, &.{ self.scratch.route_logits, ids, weights }, words(.{ experts, top_k, 1 }), 32 * div(experts, 128), .{ .width = 1 });
    }

    fn routerFused(self: *const Engine, enc: metal.Encoder, x: B, router: B, ids: B, weights: B) void {
        self.launch(enc, .qwen4_router_fused, &.{ x, router, ids, weights }, words(.{ experts, top_k, 1 }), 1024, .{ .width = 1 });
    }

    fn verifyRouter(self: *const Engine, router: B, x: B) !void {
        const s = &self.scratch;
        const r = &self.rows;
        const pool = metal.Pool.init();
        defer pool.deinit();
        const cmd = try self.queue.commandBuffer();
        const enc = try cmd.encoder();
        if (self.fused_router) {
            self.gemv(enc, x, router, s.route_logits, hidden, experts, true);
            self.routerTopk(enc, r.route_ids, r.route_weights);
        } else self.routerFused(enc, x, router, r.route_ids, r.route_weights);
        enc.end();
        _ = try cmd.submitAndWait();
        if (!std.mem.eql(u32, asSlice(u32, s.route_ids)[0..top_k], asSlice(u32, r.route_ids)[0..top_k]) or
            !std.mem.eql(u32, asSlice(u32, s.route_weights)[0..top_k], asSlice(u32, r.route_weights)[0..top_k]))
            return error.RouterReplayMismatch;
    }

    fn encodeActiveHead(self: *const Engine, enc: metal.Encoder, rows: []const ActiveRow) void {
        const s = &self.scratch;
        var i: usize = 0;
        while (i < rows.len) {
            const row = rows[i];
            const x = sub(self.rows.x, u16, i * hidden);
            if (row.output == .greedy and self.head.bits != 6) {
                var count: usize = 1;
                while (count < batch_width and i + count < rows.len and rows[i + count].output == .greedy) : (count += 1) {}
                if (count > 1) {
                    self.encodeBatchedHeadFrom(enc, x, s.candidates, sub(s.winner, u32, i), count);
                    i += count;
                    continue;
                }
            }
            if (row.output == .greedy or row.output == .logits)
                self.encodeHeadFrom(enc, x, self.headOutput(row.at.lane, i, row.output));
            i += 1;
        }
    }

    fn encodeBatchedHeadFrom(self: *const Engine, enc: metal.Encoder, x: B, pairs: B, winners: B, active: usize) void {
        const h = self.head;
        const groups = div(vocab, 128);
        const grid: metal.Size = .{ .width = groups };
        const params = words(.{ hidden, vocab, 64, 1 });
        switch (h.bits) {
            16 => if (active == batch_width)
                self.launch(enc, .qwen4_head_argmax_bf16_batch4, &.{ x, h.weight, pairs }, params, 128, grid)
            else
                self.launch(enc, .qwen4_head_argmax_bf16_partial4, &.{ x, h.weight, pairs }, params ++ words(.{active}), 128, grid),
            8 => if (active == batch_width)
                self.launch(enc, .qwen4_head_argmax_q8_batch4, &.{ x, h.weight, h.scales.?, h.biases.?, pairs }, params, 128, grid)
            else
                self.launch(enc, .qwen4_head_argmax_q8_partial4, &.{ x, h.weight, h.scales.?, h.biases.?, pairs }, params ++ words(.{active}), 128, grid),
            else => unreachable,
        }
        for (0..active) |i| self.launch(enc, .qwen4_argmax_final, &.{ sub(pairs, u32, i * groups * 2), sub(winners, u32, i) }, words(.{groups}), 128, .{ .width = 1 });
    }

    const HeadOutput = union(enum) { greedy: B, logits: B };

    fn headOutput(self: *const Engine, lane: usize, slot: usize, output: Output) HeadOutput {
        return switch (output) {
            .greedy => .{ .greedy = sub(self.scratch.winner, u32, slot) },
            .logits => .{ .logits = self.state[lane].logits.? },
            .hidden, .none => unreachable,
        };
    }

    fn encodeHeadFrom(self: *const Engine, enc: metal.Encoder, x: B, output: HeadOutput) void {
        const s = self.scratch;
        const h = self.head;
        const greedy = output == .greedy;
        const dst = if (greedy) s.candidates else output.logits;
        const grid: metal.Size = .{ .width = div(vocab, if (greedy) 128 else 4) };
        const params = words(.{ hidden, vocab, 64, 1 });
        switch (h.bits) {
            16 => self.launch(enc, if (greedy) .qwen4_head_argmax_bf16_vec else .qwen4_head_bf16, &.{ x, h.weight, dst }, params, 128, grid),
            8, 6 => self.launch(enc, if (h.bits == 8) (if (greedy) .qwen4_head_argmax_q8_vec else .qwen4_head_q8_vec) else (if (greedy) .qwen4_head_argmax_q6_vec else .qwen4_head_q6_vec), &.{ x, h.weight, h.scales.?, h.biases.?, dst }, params, 128, grid),
            else => unreachable,
        }
        if (greedy) {
            enc.synchronize();
            self.launch(enc, .qwen4_argmax_final, &.{ s.candidates, output.greedy }, words(.{div(vocab, 128)}), 128, .{ .width = 1 });
        }
    }
};

fn isProfiling(comptime T: type) bool {
    return (if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T).profiling;
}

fn projectionBytes(p: exl3.ProjectionParams) usize {
    return matrixBytes(p.matrix, p.k, p.n);
}

fn matrixBytes(m: exl3.Matrix, k: usize, n: usize) usize {
    const offsets = [_]u32{ m.suh, m.svh, m.scale, m.bias };
    var bytes = k * n * m.rate_x2 / 16;
    for (offsets, 0..) |offset, i| {
        if (offset == exl3.missing_offset) continue;
        const format = (m.formats >> @as(u5, @intCast(i * 2))) & 3;
        bytes += (if (i == 0) k else n) * @as(usize, if (format == 2) 4 else 2);
    }
    return bytes;
}

pub fn validateConfig(c: *const Config) !void {
    if (c.hidden_size != hidden or c.vocab_size != vocab or c.num_hidden_layers != layers or c.hc_count != streams or
        c.hc_lowrank != hc_rank or @as(f32, @floatCast(c.rms_norm_eps)) != eps or c.attention_bias or c.tie_word_embeddings or
        c.linear_num_key_heads != key_heads or c.linear_num_value_heads != value_heads or
        c.linear_key_head_dim != gdn_dim or c.linear_value_head_dim != gdn_dim or c.linear_conv_kernel_dim != conv_taps or
        c.num_attention_heads != q_heads or c.num_key_value_heads != kv_heads or c.head_dim != head_dim or
        c.partial_rotary_factor != 0.25 or c.rope_theta != theta or c.num_experts != experts or
        c.num_experts_per_tok != top_k or c.moe_intermediate_size != intermediate or c.shared_expert_intermediate_size != intermediate or
        !c.norm_topk_prob or c.ple_layer_index != ple_layer or c.ple_embed_dim != ple_width or
        c.ple_conv_kernel_size != ple_taps or c.ngram_size != ple_dilation) return error.UnsupportedCheckpoint;
    for (c.layer_types, 0..) |kind, i| {
        if ((kind == .full_attention) != ((try checkpoint.attention(i)) == .qsa)) return error.UnsupportedCheckpoint;
    }
}

fn layerWeight(model: *const Model, layer: usize, name: []const u8) !B {
    return (try model.resolveLayer(layer, name)).binding;
}

fn layerHc(model: *const Model, layer: usize, comptime block: checkpoint.HyperConnection) !Hc {
    const stem = comptime if (block == .attention) "attn_hyper_connection" else "mlp_hyper_connection";
    return .{
        .norm = try layerWeight(model, layer, stem ++ ".hc_norm.weight"),
        .down = (try model.hcDownInject(layer, block)).binding,
        .up = try layerWeight(model, layer, stem ++ ".input_mix_weight_up.weight"),
        .inject = true,
    };
}

fn layerProj(model: *const Model, layer: usize, comptime stem: []const u8, k: u32, n: u32) !Proj {
    return loadMatrix(model, layer, null, stem, k, n);
}

fn loadMatrix(model: *const Model, layer: usize, expert: ?usize, comptime stem: []const u8, k: u32, n: u32) !Proj {
    const parse = if (expert) |e| .{
        try model.resolveExpert(layer, e, stem ++ ".trellis"),
        try model.resolveExpert(layer, e, stem ++ ".suh"),
        try model.resolveExpert(layer, e, stem ++ ".svh"),
        try model.resolveExpert(layer, e, stem ++ ".out_scales"),
    } else .{
        try model.resolveLayer(layer, stem ++ ".trellis"),
        try model.resolveLayer(layer, stem ++ ".suh"),
        try model.resolveLayer(layer, stem ++ ".svh"),
        try model.resolveLayer(layer, stem ++ ".out_scales"),
    };
    return .{
        .shard = parse[0].binding.buffer.binding(),
        .params = .{ .k = k, .n = n, .matrix = .{
            .trellis = @intCast(parse[0].binding.offset),
            .suh = @intCast(parse[1].binding.offset),
            .svh = @intCast(parse[2].binding.offset),
            .scale = @intCast(parse[3].binding.offset),
            .rate_x2 = @intCast(parse[0].tensor.shape[2] / 8),
        } },
    };
}

fn groupProjections(projections: []const Proj) !ProjGroup {
    const first = projections[0];
    var params: exl3.ProjectionGroup = .{
        .rows = 0,
        .count = @intCast(projections.len),
        .input_width = first.params.k,
        .output_width = 0,
        .projections = std.mem.zeroes([3]exl3.ProjectionParams),
    };
    for (projections, 0..) |p, i| {
        if (p.shard.buffer.raw != first.shard.buffer.raw or p.params.k != params.input_width) return error.IncompatibleProjectionGroup;
        params.projections[i] = p.params;
        params.output_width += p.params.n;
    }
    return .{ .shard = first.shard, .params = params };
}

fn sub(binding: B, comptime T: type, elements: usize) B {
    return .{ .buffer = binding.buffer, .offset = binding.offset + elements * @sizeOf(T) };
}

fn bindingBytes(binding: B, len: usize) []u8 {
    return binding.buffer.contents()[binding.offset..][0..len];
}

fn asSlice(comptime T: type, binding: B) []T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(binding.buffer.contents()[binding.offset..])));
}

fn div(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

fn words(items: anytype) [items.len]u32 {
    var result: [items.len]u32 = undefined;
    inline for (items, 0..) |v, i| result[i] = @intCast(v);
    return result;
}

fn expectSpeculativeState(want: *const Engine, got: *const Engine) !void {
    const pos = want.state[0].position;
    try std.testing.expectEqual(pos, got.state[0].position);
    try std.testing.expectEqual(want.winner(), got.winner());
    try std.testing.expectEqualSlices(u32, want.state[0].history[0..pos], got.state[0].history[0..pos]);
    try std.testing.expectEqualSlices(u16, asSlice(u16, want.scratch.x), asSlice(u16, got.scratch.x));
    try std.testing.expect(std.mem.eql(u8, bindingBytes(want.ple.tail[0], spec_ple_bytes), bindingBytes(got.ple.tail[0], spec_ple_bytes)));
    for (want.weights, got.weights) |wl, gl| switch (wl.attention) {
        .gdn => |w| {
            const g = gl.attention.gdn;
            try std.testing.expect(std.mem.eql(u8, bindingBytes(w.tail[0], spec_conv_bytes), bindingBytes(g.tail[0], spec_conv_bytes)));
            try std.testing.expect(std.mem.eql(u8, bindingBytes(w.recurrent[0], spec_gdn_bytes), bindingBytes(g.recurrent[0], spec_gdn_bytes)));
        },
        .qsa => |w| {
            const g = gl.attention.qsa;
            const kv_len = pos * kvTokenBytes(want.kv_bits);
            try std.testing.expect(std.mem.eql(u8, bindingBytes(w.k_cache[0], kv_len), bindingBytes(g.k_cache[0], kv_len)));
            try std.testing.expect(std.mem.eql(u8, bindingBytes(w.v_cache[0], kv_len), bindingBytes(g.v_cache[0], kv_len)));
        },
    };
}

fn alternate(token: u32) u32 {
    return (token + 1) % vocab;
}

test "Metal vision prefix resume validates suffixes and retains the highest absolute position" {
    const t = std.testing;
    var state: State = .{ .position = 12, .rope_delta = -2 };
    var suffix: VisionPrompt = .{ .rows = &.{}, .features = &.{}, .positions = &.{ .{ 10, 10, 10 }, .{ 11, 11, 11 } } };
    try t.expectEqual(@as(i32, -2), try visionSuffixDelta(suffix, 2, &state));
    // For an intermediate cut within a visual grid, the prefix may already
    // have visited a higher coordinate on an earlier row of this grid.
    var features: [2 * hidden]f32 = @splat(0);
    suffix = .{ .rows = &.{ 0, 1 }, .features = &features, .positions = &.{ .{ 6, 8, 6 }, .{ 6, 8, 7 } } };
    try t.expectEqual(@as(i32, -4), try visionSuffixDelta(suffix, 2, &state));
    try t.expectError(error.InvalidVisionPrompt, visionSuffixDelta(suffix, 1, &state));
    suffix.rows = &.{ 0, 0 };
    try t.expectError(error.InvalidVisionPrompt, visionSuffixDelta(suffix, 2, &state));
    suffix.rows = &.{ 0, 12 };
    try t.expectError(error.InvalidVisionPrompt, visionSuffixDelta(suffix, 2, &state));
    suffix.rows = &.{ 0, 1 };
    features[0] = std.math.inf(f32);
    try t.expectError(error.InvalidVisionFeature, visionSuffixDelta(suffix, 2, &state));
    suffix.positions = &.{ .{ 0, 0, 0 }, .{ 0, shape.context_limit, 0 } };
    try t.expectError(error.InvalidVisionPosition, visionSuffixDelta(suffix, 2, &state));
    state.position = shape.context_limit - 1;
    try t.expectError(error.InvalidVisionPrompt, visionSuffixDelta(suffix, 2, &state));
}

fn expectVisionLanesEqual(engine: *const Engine) !void {
    var a = try engine.snapshotLane(0, std.math.maxInt(usize));
    defer a.deinit();
    var b = try engine.snapshotLane(1, a.byteSize());
    defer b.deinit();
    try std.testing.expectEqual(a.tokenCount(), b.tokenCount());
    try std.testing.expectEqual(a.rope_delta, b.rope_delta);
    try std.testing.expectEqual(a.output, b.output);
    try std.testing.expectEqual(a.winner, b.winner);
    try std.testing.expectEqualSlices(u8, a.data, b.data);
}

test "live Nano Metal vision prefix resume across visual and text suffixes" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var model = try Model.open(a, device, root);
    defer model.deinit();
    var hple = try Hple.openWithIo(a, std.testing.io, hple_path);
    defer hple.deinit();

    const mrope = @import("vision_mrope.zig");
    const media_ids: mrope.TokenIds = .{};
    const cutoff = initial_kv_capacity;
    const second_rows = 6 * 11; // The second image straddles two suffix chunks.
    const visual_end = cutoff + second_rows + 2;
    var ids: [visual_end + 3]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = (&[_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 248044 })[i % 8];
    ids[1] = media_ids.start;
    @memset(ids[2..6], media_ids.image);
    ids[cutoff - 1] = media_ids.start;
    @memset(ids[cutoff..][0..second_rows], media_ids.image);
    var rows: [4 + second_rows]usize = undefined;
    var relative: [second_rows]usize = undefined;
    rows[0..4].* = .{ 2, 3, 4, 5 };
    for (rows[4..], &relative, 0..) |*absolute_row, *relative_row, i| {
        absolute_row.* = cutoff + i;
        relative_row.* = i;
    }
    const features = try a.alloc(f32, rows.len * hidden);
    defer a.free(features);
    for (features, 0..) |*value, i| value.* = @as(f32, @floatFromInt(i % 17)) / 32.0 - 0.25;
    var positions = try mrope.positionIds(a, &ids, &.{ .{ .t = 1, .h = 4, .w = 4 }, .{ .t = 1, .h = 12, .w = 22 } }, &.{}, 2, media_ids);
    defer positions.deinit(a);
    const decode_count = 64;
    var engine = try Engine.initBatch(a, device, &model, ids.len + decode_count, 16, 2);
    defer engine.deinit();
    // The full reference and restored suffix use the same chunk boundaries
    // (64 divides cutoff = 192) to compare every state byte, not just the decoded tokens.
    engine.prefill_chunk = 64;
    _ = try engine.prefillVisionLane(&hple, 0, ids[0..visual_end], .{
        .rows = &rows,
        .features = features,
        .positions = positions.values[0..visual_end],
    }, .greedy);
    _ = try engine.prefillVisionLane(&hple, 1, ids[0..cutoff], .{
        .rows = rows[0..4],
        .features = features[0 .. 4 * hidden],
        .positions = positions.values[0..cutoff],
    }, .none);
    var prefix = try engine.snapshotLane(1, std.math.maxInt(usize));
    defer prefix.deinit();
    try std.testing.expectEqual(@as(i32, -2), prefix.rope_delta);
    try engine.resetLane(1);
    try engine.restoreLane(1, &prefix);
    try std.testing.expectEqual(cutoff, engine.state[1].kv_capacity);
    const suffix: VisionPrompt = .{
        .rows = &relative,
        .features = features[4 * hidden ..],
        .positions = positions.values[cutoff..visual_end],
    };
    var absolute_rows = suffix;
    absolute_rows.rows = rows[4..];
    try std.testing.expectError(error.InvalidVisionPrompt, engine.prefillVisionLane(&hple, 1, ids[cutoff..visual_end], absolute_rows, .greedy));
    try std.testing.expectEqual(cutoff, engine.state[1].position);
    _ = try engine.prefillVisionLane(&hple, 1, ids[cutoff..visual_end], suffix, .greedy);
    try std.testing.expect(engine.state[1].kv_capacity > cutoff);
    try std.testing.expectEqual(positions.delta, engine.state[1].rope_delta);
    try expectVisionLanesEqual(&engine);

    var complete = try engine.snapshotLane(0, std.math.maxInt(usize));
    defer complete.deinit();
    try engine.resetLane(1);
    try engine.restoreLane(1, &complete);
    try expectVisionLanesEqual(&engine);
    _ = try engine.prefillLane(&hple, 0, ids[visual_end..], .greedy);
    _ = try engine.prefillVisionLane(&hple, 1, ids[visual_end..], .{
        .rows = &.{},
        .features = &.{},
        .positions = positions.values[visual_end..],
    }, .greedy);
    try expectVisionLanesEqual(&engine);

    for (0..decode_count) |i| {
        const token = engine.winnerLane(0).?;
        try std.testing.expectEqual(token, engine.winnerLane(1).?);
        if (i + 1 < decode_count)
            _ = try engine.stepActive(&hple, &.{ .{ .lane = 0, .token = token }, .{ .lane = 1, .token = token } });
    }
    try expectVisionLanesEqual(&engine);
}

test "live Nano service active lanes, hidden output, and exact prefix restore" {
    try @import("qwen4_service_test.zig").metalProof();
}

test "live Nano service Vulkan completed hidden output" {
    try @import("qwen4_service_test.zig").vulkanProof();
}

test "live Nano speculative tree exactly commits canonical BF16/Q8/Q4 KV state" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const hple_path = std.mem.span(std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    var model = try Model.openWithOptions(a, device, root, .{ .affine_head_bits = 8, .quant_library = lib });
    defer model.deinit();
    var hple = try Hple.openWithIo(a, std.testing.io, hple_path);
    defer hple.deinit();
    const capacity = 520;
    var prefix: [511]u32 = undefined;
    for (&prefix, 0..) |*token, i| token.* = (&[_]u32{ 3812, 5444, 411, 12654, 709, 310, 884, 248044 })[i % 8];

    for ([_]u8{ 16, 8, 8 }, [_]u8{ 16, 8, 4 }, [_]usize{ 17, 511, initial_kv_capacity - 1 }) |bits, kv_bits, prefix_len| {
        var serial = try Engine.initBatchWithKv(a, device, &model, capacity, bits, 1, kv_bits);
        defer serial.deinit();
        var batched = try Engine.initBatchWithKv(a, device, &model, capacity, bits, 1, kv_bits);
        defer batched.deinit();
        const blank: speculative.CandidateTree = .{};
        try std.testing.expectError(error.SpeculativeGreedyOutputRequired, batched.verifyTree(&hple, &blank, 4, &.{}));
        _ = try serial.prefill(&hple, prefix[0..prefix_len], .greedy);
        _ = try batched.prefill(&hple, prefix[0..prefix_len], .greedy);
        try expectSpeculativeState(&serial, &batched);
        const anchor = serial.winner();
        const invalid = try speculative.CandidateTree.fromPaths(&.{&.{ anchor, vocab }});
        try std.testing.expectError(error.TokenOutOfRange, batched.verifyTree(&hple, &invalid, 4, &.{}));
        try std.testing.expectError(error.NoSpeculativeCandidates, batched.verifyTree(&hple, &invalid, 1, &.{}));
        try std.testing.expectError(error.NoSpeculativeCandidates, batched.verifyTree(&hple, &invalid, 4, &.{anchor}));
        batched.head.bits = 6;
        try std.testing.expectError(error.UnsupportedSpeculativeBackend, batched.verifyTree(&hple, &invalid, 4, &.{}));
        batched.head.bits = bits;
        try std.testing.expect(batched.spec_workspace == null);
        try expectSpeculativeState(&serial, &batched);

        var canonical: [4]u32 = undefined;
        for (&canonical) |*token| {
            token.* = serial.winner();
            _ = try serial.step(&hple, token.*, .greedy);
        }
        // Interleave nodes so QSA must reinstall ancestors of a displaced
        // sibling before subsequent rows, not just truncate the last branch.
        const tree = try speculative.CandidateTree.fromNodes(&.{
            .{ .token = anchor },
            .{ .token = alternate(canonical[1]), .parent = 0 },
            .{ .token = 25, .parent = 1 },
            .{ .token = canonical[1], .parent = 0 },
            .{ .token = 26, .parent = 1 },
            .{ .token = canonical[2], .parent = 3 },
            .{ .token = alternate(canonical[3]), .parent = 5 },
            .{ .token = canonical[3], .parent = 5 },
        });
        var metrics: speculative.Metrics = .{};
        const accepted = try batched.verifyTree(&hple, &tree, canonical.len, &.{});
        accepted.record(&metrics);
        try std.testing.expect(accepted.gpu > 0);
        try std.testing.expectEqualSlices(u32, &canonical, accepted.committed());
        try std.testing.expectEqual(serial.winner(), accepted.next);
        try expectSpeculativeState(&serial, &batched);

        const mismatch = serial.winner();
        _ = try serial.step(&hple, mismatch, .greedy);
        const reject = try speculative.CandidateTree.fromPaths(&.{&.{ mismatch, alternate(serial.winner()) }});
        const rejected = try batched.verifyTree(&hple, &reject, 2, &.{});
        rejected.record(&metrics);
        try std.testing.expectEqualSlices(u32, &.{mismatch}, rejected.committed());
        try expectSpeculativeState(&serial, &batched);
        try std.testing.expectEqual(speculative.Metrics{
            .drafted = 8,
            .accepted = 3,
            .target_forward_calls = 2,
            .target_tokens_processed = 10,
            .target_tokens_committed = 5,
            .verification_calls = 2,
        }, metrics);

        const next = serial.winner();
        _ = try serial.step(&hple, next, .greedy);
        _ = try batched.step(&hple, next, .greedy);
        try expectSpeculativeState(&serial, &batched);
        serial.reset();
        batched.reset();
        _ = try serial.prefill(&hple, &.{ 12, 34, 56 }, .greedy);
        _ = try batched.prefill(&hple, &.{ 12, 34, 56 }, .greedy);
        try expectSpeculativeState(&serial, &batched);

        if (bits == 16) {
            // Reference coding prompt: the generated function header repeats
            // an earlier n-gram, exercising the real drafter->GPU seam on a
            // nontrivial, fully accepted proposal.
            const prompt = [_]u32{
                3812,  5444, 411,   12654, 709,  310,  884, 913,   29642, 321, 20480, 4581, 7465, 25,
                198,   727,  73111, 11198, 1393, 1590, 198, 262,   20781, 283, 313,   15,   25,   220,
                15,    11,   220,   16,    25,   220,  16,  92,    198,   262, 364,   585,  303,  2020,
                7,     17,   11,    307,   478,  220,  16,  1590,  198,   285, 20781, 957,  60,   283,
                20781, 957,  471,   220,   16,   60,   478, 20781, 957,   471, 220,   17,   60,   198,
                262,   460,  20781, 7426,  60,   198,
            };
            serial.reset();
            batched.reset();
            _ = try serial.prefill(&hple, &prompt, .greedy);
            _ = try batched.prefill(&hple, &prompt, .greedy);
            var drafter = try speculative.Drafter.init(a, capacity, 2);
            defer drafter.deinit();
            try drafter.start(&prompt);
            const plan = try drafter.propose(batched.winner(), 4, &.{}, .sam);
            const verified = try batched.verifyTree(&hple, &plan, 4, &.{});
            try drafter.commit(verified.committed());
            try std.testing.expectEqualSlices(u32, &.{ 727, 73111, 11198, 1393 }, verified.committed());
            for (verified.committed()) |token| _ = try serial.step(&hple, token, .greedy);
            try expectSpeculativeState(&serial, &batched);
        }
    }
}
