//! Serial B=1 Nano-EXL3 text inference on Vulkan. All transformer math is
//! recorded against resident Vulkan buffers; only token/HPLE lookups and
//! output reads cross the host/device boundary between tokens.
const std = @import("std");
const vk = @import("vulkan.zig");
const safetensors = @import("safetensors.zig");
const Config = @import("qwen4_config.zig").Config;
const Hple = @import("hple.zig").Hple;
const Allocator = std.mem.Allocator;
const File = safetensors.File;
const DType = safetensors.DType;
const Id = u64;

pub const Output = enum { none, hidden, greedy, logits };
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

fn roundResident(state: anytype, id: Id, n: u32) !void {
    try state.batchBarrier();
    try state.batchPointwise(id, 0, id, 1, 1, n, 0, 0, bf16);
    try state.batchBarrier();
}

pub const QsaBindings = struct {
    qg: Id,
    key: Id,
    value: Id,
    q_norm: Id,
    k_norm: Id,
    phase: Id,
    q: Id,
    gate: Id,
    q_rot: Id,
    k_rot: Id,
    k_cache: Id,
    v_cache: Id,
    out: Id,
};

/// Qwen4 Nano's actual post-projection QSA graph; bindings are resident FP32
/// words with BF16 rounding at the model's activation boundaries.
pub fn recordQsa(state: anytype, b: QsaBindings, position: u32) !void {
    try state.batchPointwise(b.qg, 0, b.q, 2, q_heads, head_dim, 2 * head_dim, 0, 0);
    try state.batchPointwise(b.qg, 0, b.gate, 2, q_heads, head_dim, 2 * head_dim, head_dim, 0);
    try state.batchBarrier();
    try state.batchRmsNorm(b.q, b.q_norm, b.q, q_heads, head_dim, eps, 1, false);
    try roundResident(state, b.q, q_width);
    try state.batchRmsNorm(b.key, b.k_norm, b.key, kv_heads, head_dim, eps, 1, false);
    try roundResident(state, b.key, kv_width);
    try state.batchRope(.{ b.q, b.phase, 0, b.q_rot }, q_heads, 1, head_dim, rotary, 0);
    try state.batchRope(.{ b.key, b.phase, 0, b.k_rot }, kv_heads, 1, head_dim, rotary, 0);
    try roundResident(state, b.q_rot, q_width);
    try roundResident(state, b.k_rot, kv_width);
    try state.batchKvAppend(.{ b.k_rot, b.value, b.k_cache, b.v_cache }, kv_heads, head_dim, head_dim, position);
    try state.batchBarrier();
    try state.batchSdpa(.{ b.q_rot, b.k_cache, b.v_cache, b.out }, 1, .{
        .heads = q_heads,
        .kv_heads = kv_heads,
        .seq = position + 1,
        .width = head_dim,
        .value_width = head_dim,
        .scale = 1.0 / @sqrt(@as(f32, head_dim)),
        .token_major = 1,
    });
    try roundResident(state, b.out, q_width);
    try state.batchVec(.{ b.out, b.gate, 0, b.out }, 1, 1, q_width, 1, bf16, 0);
    try state.batchBarrier();
}

const Projection = struct { trellis: Id, suh: Id, svh: Id, scales: Id, k: u32, n: u32, rate: u32 };
const Hc = struct { norm: Id, down: Id, up: Id, inject: Id };
const Gdn = struct { qkv: Projection, z: Projection, out: Projection, a: Id, b: Id, conv: Id, params: Id, norm: Id, tail: [2]Id, recurrent: Id };
const Qsa = struct { q: Projection, k: Projection, v: Projection, out: Projection, q_norm: Id, k_norm: Id, k_cache: Id, v_cache: Id };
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
    .low = hc_rank,
    .mid = hc_rank,
    .up = hc_width,
    .mix = hidden,
    .inject = streams,
    .delta = hidden,
    .raw = gdn_qkv,
    .z = gdn_out,
    .a = value_heads,
    .b = value_heads,
    .conv = gdn_qkv,
    .q = q_width,
    .k = key_heads * gdn_dim,
    .v = gdn_out,
    .q_rot = q_width,
    .k_rot = kv_width,
    .q_gate = q_width,
    .ctx = q_width,
    .gdn_y = gdn_out,
    .ple_in = hidden,
    .ple_v = hidden,
    .ple_gv = hc_width,
    .ple_nv = hc_width,
    .ple_conv = hc_width,
    .phase = rotary / 2,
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
const scratch_names = @typeInfo(@TypeOf(scratch_widths)).@"struct".field_names;
const Scratch = @Struct(.auto, null, scratch_names, &@splat(Id), &@splat(.{}));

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

    /// The Vulkan serial graph currently supports the on-disk BF16 head only.
    /// A failed init does not publish partially loaded model weights.
    pub fn init(a: Allocator, gpu: *vk.Device, root: []const u8, config: *const Config, capacity: usize, bits: u8) !Engine {
        if (comptime !vk.enabled) return error.VulkanDisabledAtBuildTime;
        try validateConfig(config);
        if (bits != 16) return error.VulkanUnsupportedHeadBits;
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
        inline for (scratch_names) |name| @field(self.scratch, name) = try self.buffer(@field(scratch_widths, name));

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
            part.* = .{ .weights = try self.upload(head.bytes[first * row_bytes ..][0 .. n * row_bytes]), .scales = 0, .biases = 0, .out = @intCast(n), .bits = 0, .group = 0, .scale_mode = 0, .bias_mode = 0 };
            scores.* = try self.buffer(n);
        }
        for (self.entries, 0..) |*layer, i| layer.* = try self.loadLayer(root, &self.embedding, i);
        return self;
    }

    pub fn deinit(self: *Engine) void {
        self.releaseBuffers();
        self.allocator.free(self.score_buffers);
        self.allocator.free(self.heads);
        self.allocator.free(self.history);
        self.allocator.free(self.results);
        self.allocator.destroy(self.entries);
        self.embedding.deinit();
        self.* = undefined;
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

    pub fn reset(self: *Engine) void {
        // Position 0 clears GDN state in-command and ignores convolution
        // history. QSA writes index 0 and sees only the live causal prefix.
        self.position = 0;
        self.current_output = .none;
        self.needs_reset = false;
    }

    pub fn resetLane(self: *Engine, lane: usize) !void {
        if (lane != 0) return error.InvalidLane;
        self.reset();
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

    pub fn prefillLane(self: *Engine, hple: *Hple, lane: usize, ids: []const u32, output: Output) !void {
        if (lane != 0) return error.InvalidLane;
        return self.prefill(hple, ids, output);
    }

    pub fn prefill(self: *Engine, hple: *Hple, ids: []const u32, output: Output) !void {
        if (ids.len == 0) return error.EmptyPrompt;
        if (ids.len > self.capacity - self.position) return error.InvalidContextLength;
        for (ids) |id| if (id >= vocab) return error.TokenOutOfRange;
        for (ids, 0..) |id, i| try self.step(hple, id, if (i + 1 == ids.len) output else .none);
    }

    pub fn stepLane(self: *Engine, hple: *Hple, lane: usize, token: u32, output: Output) !void {
        if (lane != 0) return error.InvalidLane;
        return self.step(hple, token, output);
    }

    pub fn step(self: *Engine, hple: *Hple, token: u32, output: Output) !void {
        if (self.needs_reset) return error.VulkanSequenceRequiresReset;
        if (self.position >= self.capacity) return error.InvalidContextLength;
        if (token >= vocab) return error.TokenOutOfRange;
        const pos = self.position;
        const s = &self.scratch;
        const state = self.gpu.state;
        self.current_output = .none;
        self.history[pos] = token;
        const embedding = try self.embedding.get("model.language_model.embed_tokens.weight");
        var h: [hc_width]f32 = undefined;
        for (h[0..hidden], 0..) |*v, col| v.* = bf16At(embedding.bytes, @as(usize, token) * hidden + col);
        for (1..streams) |i| @memcpy(h[i * hidden ..][0..hidden], h[0..hidden]);
        var ple_values: [hidden]f32 = undefined;
        if (hple.outputWidth() != ple_values.len) return error.InvalidHpleOutputWidth;
        // The fixed HPLE profile only hashes the current and two prior tokens.
        try hple.lookup(self.history[pos -| (ple_dilation - 1)..][0..@min(pos + 1, ple_dilation)], &ple_values);
        var phase: [rotary / 2]f32 = undefined;
        for (&phase, 0..) |*angle, i| {
            const frequency: f32 = @floatCast(std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / rotary));
            angle.* = @as(f32, @floatFromInt(pos)) * frequency;
        }
        try state.writeResident(s.h, std.mem.asBytes(&h).ptr, @sizeOf(@TypeOf(h)), 0);
        try state.writeResident(s.ple_in, std.mem.asBytes(&ple_values).ptr, @sizeOf(@TypeOf(ple_values)), 0);
        try state.writeResident(s.phase, std.mem.asBytes(&phase).ptr, @sizeOf(@TypeOf(phase)), 0);
        try state.batchBegin();
        errdefer {
            state.batchAbort() catch {};
            // Errors after submit may have advanced some GPU state. Require
            // reset rather than allowing a retry against a corrupted prefix.
            self.needs_reset = true;
        }
        for (self.entries, 0..) |*layer, i| {
            if (i == ple_layer) try self.encodePle();
            try self.encodeHc(layer.attention_hc);
            switch (layer.attention) {
                .gdn => |g| try self.encodeGdn(g),
                .qsa => |q| try self.encodeQsa(q),
            }
            try self.residual();
            try self.encodeHc(layer.mlp_hc);
            try self.encodeMoe(layer);
            try self.residual();
        }
        if (output != .none) {
            try self.encodeHc(self.final_mix);
            if (output == .greedy) {
                try state.batchLmHeadArgmax(s.mix, s.winner, hidden, bf16, self.heads);
            } else if (output == .logits) {
                for (self.heads, self.score_buffers) |part, scores| {
                    try self.gemv(s.mix, part.weights, scores, hidden, part.out, true);
                }
            }
        }
        try state.batchSubmit();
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
        self.position += 1;
        self.current_output = output;
    }

    fn gemv(self: *Engine, x: Id, w: Id, y: Id, k: u32, n: u32, round_output: bool) !void {
        try self.gpu.state.batchGemv(x, w, y, 1, k, n);
        if (round_output) try self.round(y, n) else try self.barrier();
    }

    fn project(self: *Engine, p: Projection, x: Id, out: Id) !void {
        try self.gpu.state.batchExl3(.{ x, p.trellis, p.suh, p.svh, p.scales, 0, out }, 1, p.k, p.n, p.rate, bf16);
        try self.barrier();
    }

    fn round(self: *Engine, id: Id, n: u32) !void {
        try roundResident(self.gpu.state, id, n);
    }

    fn barrier(self: *Engine) !void {
        try self.gpu.state.batchBarrier();
    }

    fn normalize(self: *Engine, x: Id, w: Id, y: Id, rows: u32, width: u32, per_row: bool) !void {
        try self.gpu.state.batchRmsNorm(x, w, y, rows, width, eps, 1, per_row);
        try self.round(y, rows * width);
    }

    fn encodeHc(self: *Engine, w: Hc) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        try self.normalize(s.h, w.norm, s.normed, streams, hidden, true);
        try self.gemv(s.normed, w.down, s.low, hc_width, hc_rank, true);
        try state.batchVec(.{ s.low, 0, 0, s.mid }, 6, 1, hc_rank, 1, 0, streams);
        try self.barrier();
        try self.gemv(s.mid, w.up, s.up, hc_rank, hc_width, false);
        try state.batchVec(.{ s.normed, s.up, 0, s.mix }, 8, 1, hidden, 1, bf16, streams);
        if (w.inject != 0) {
            try self.gemv(s.normed, w.inject, s.inject, hc_width, streams, true);
            try state.batchVec(.{ s.inject, 0, 0, s.inject }, 7, 1, streams, 1, 0, streams);
        }
        try self.barrier();
    }

    fn residual(self: *Engine) !void {
        const s = self.scratch;
        try self.gpu.state.batchVec(.{ s.h, s.delta, s.inject, s.h }, 2, 1, hidden, streams, bf16, 0);
        try self.barrier();
    }

    fn encodeGdn(self: *Engine, w: Gdn) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        const parity = self.position % 2;
        try self.project(w.qkv, s.mix, s.raw);
        try self.project(w.z, s.mix, s.z);
        try self.gemv(s.mix, w.a, s.a, hidden, value_heads, true);
        try self.gemv(s.mix, w.b, s.b, hidden, value_heads, true);
        try state.batchGdnConv(.{ s.raw, w.conv, if (self.position == 0) 0 else w.tail[1 - parity], w.tail[parity], s.conv }, gdn_qkv, taps, bf16, 1);
        try self.barrier();
        const qk = key_heads * gdn_dim;
        try state.batchPointwise(s.conv, 0, s.q, 2, 1, qk, gdn_qkv, 0, 0);
        try state.batchPointwise(s.conv, 0, s.k, 2, 1, qk, gdn_qkv, qk, 0);
        try state.batchPointwise(s.conv, 0, s.v, 2, 1, gdn_out, gdn_qkv, 2 * qk, 0);
        if (self.position == 0) try state.batchCopy(0, w.recurrent, 1, gdn_out * gdn_dim, 0, gdn_out * gdn_dim, 0, 0);
        try self.barrier();
        try state.batchGdn(.{ s.q, s.k, s.v, s.a, s.b, w.params, w.recurrent, s.gdn_y }, 1, key_heads, value_heads, gdn_dim, gdn_dim, bf16 | bf16 << 2 | bf16 << 4);
        try self.barrier();
        try state.batchGatedRms(.{ s.gdn_y, s.z, w.norm, s.ctx }, value_heads, gdn_dim, eps);
        try self.round(s.ctx, gdn_out);
        try self.project(w.out, s.ctx, s.delta);
    }

    fn encodeQsa(self: *Engine, w: Qsa) !void {
        const s = self.scratch;
        try self.project(w.q, s.mix, s.raw);
        try self.project(w.k, s.mix, s.k);
        try self.project(w.v, s.mix, s.v);
        try recordQsa(self.gpu.state, .{
            .qg = s.raw,
            .key = s.k,
            .value = s.v,
            .q_norm = w.q_norm,
            .k_norm = w.k_norm,
            .phase = s.phase,
            .q = s.q,
            .gate = s.q_gate,
            .q_rot = s.q_rot,
            .k_rot = s.k_rot,
            .k_cache = w.k_cache,
            .v_cache = w.v_cache,
            .out = s.ctx,
        }, self.position);
        try self.project(w.out, s.ctx, s.delta);
    }

    fn encodePle(self: *Engine) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        const w = self.ple;
        const parity = self.position % 2;
        try self.round(s.ple_in, hidden);
        try self.gemv(s.ple_in, w.key, s.ple_gv, hidden, hc_width, true);
        try self.gemv(s.ple_in, w.value, s.ple_v, hidden, hidden, true);
        try self.normalize(s.ple_gv, w.norm_key, s.ple_gv, streams, hidden, true);
        try self.normalize(s.h, w.norm_query, s.normed, streams, hidden, true);
        try state.batchFeatureMix(.{ s.ple_gv, s.normed, s.ple_v, s.ple_nv }, streams, hidden, 1);
        try self.round(s.ple_nv, hc_width);
        try self.normalize(s.ple_nv, w.norm_conv, s.ple_gv, streams, hidden, true);
        try state.batchGdnConv(.{ s.ple_gv, w.conv, if (self.position == 0) 0 else w.tail[1 - parity], w.tail[parity], s.ple_conv }, hc_width, taps, bf16, ple_dilation);
        try state.batchVec(.{ s.h, s.ple_nv, 0, s.h }, 0, 1, hc_width, 1, bf16, 0);
        try self.barrier();
        try state.batchVec(.{ s.h, s.ple_conv, 0, s.h }, 0, 1, hc_width, 1, bf16, 0);
        try self.barrier();
    }

    fn encodeMoe(self: *Engine, w: *const Layer) !void {
        const state = self.gpu.state;
        const s = self.scratch;
        try self.gemv(s.mix, w.router, s.r_logits, hidden, experts, false);
        try state.batchRouter(.{ s.r_logits, 0, s.r_ids, s.r_weights }, 1, experts, top_k, 0, 1);
        try self.barrier();
        try self.project(w.shared_gate, s.mix, s.sh_gate);
        try self.project(w.shared_up, s.mix, s.sh_up);
        try state.batchPointwise(s.sh_gate, s.sh_up, s.sh_mid, 3, 1, intermediate, 0, 0, bf16 << 2);
        try self.barrier();
        try self.project(w.shared_down, s.sh_mid, s.sh_out);
        try self.gemv(s.mix, w.shared_scalar, s.sh_scalar, hidden, 1, true);
        try state.batchVec(.{ s.sh_out, s.sh_scalar, 0, s.sh_out }, 1, 1, hidden, 1, bf16 | bf16 << 2, 1);
        try self.barrier();
        const bank = w.routed;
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
        return .{
            .norm = try self.f32Weight(try withSuffix(file, stem, ".hc_norm.weight", .bf16, &.{hc_width})),
            .down = try self.matrix(file, stem, ".input_mix_weight_down.weight", &.{ hc_rank, hc_width }),
            .up = try self.matrix(file, stem, ".input_mix_weight_up.weight", &.{ hc_width, hc_rank }),
            .inject = if (inject) try self.matrix(file, stem, ".block_inject_weight.weight", &.{ streams, hc_width }) else 0,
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
                .q_norm = try self.f32Weight(try withSuffix(file, layer, ".self_attn.q_norm.weight", .bf16, &.{head_dim})),
                .k_norm = try self.f32Weight(try withSuffix(file, layer, ".self_attn.k_norm.weight", .bf16, &.{head_dim})),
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
