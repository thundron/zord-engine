//! Scalar f32 reference for the flat Zord MLA export. The cache stores only
//! RMS-normalized c_kv and a *shared*, already rotated k_pe per position.
//! Attention absorbs dense W_K into Q and applies W_V after the weighted
//! latent sum. No per-head keys/values are persisted or expanded.
//! V41Weights and V41Cache below separately implement the published
//! V4.1-Flash shared-latent, compressed/indexed attention contract.
const std = @import("std");
const math = @import("deepseek_math.zig");
const config = @import("deepseek_config.zig");
const Matrix = math.Matrix;
const Allocator = std.mem.Allocator;

pub const Dimensions = struct {
    hidden: usize,
    heads: usize,
    q_rank: usize,
    kv_rank: usize,
    no_rope: usize,
    rope: usize,
    value: usize,

    pub fn fromConfig(cfg: *const config.ExportConfig) Dimensions {
        return .{
            .hidden = cfg.hidden_size,
            .heads = cfg.num_attention_heads,
            .q_rank = cfg.q_lora_rank,
            .kv_rank = cfg.kv_lora_rank,
            .no_rope = cfg.qk_nope_head_dim,
            .rope = cfg.qk_rope_head_dim,
            .value = cfg.v_head_dim,
        };
    }
};

pub const Weights = struct {
    q_a: Matrix,
    q_norm: []const f32,
    q_b: Matrix,
    kv_a: Matrix,
    kv_norm: []const f32,
    kv_b: Matrix,
    out: Matrix,
};

/// One sequence, one layer. Cache truncation changes only the logical length;
/// subsequently appended rows overwrite discarded values. RoPE positions
/// always equal the absolute row index from sequence start.
pub const Cache = struct {
    allocator: Allocator,
    storage: []f32,
    stride: usize,
    dims: Dimensions,
    len: usize = 0,

    pub fn init(a: Allocator, dims: Dimensions, capacity: usize) !Cache {
        if (dims.rope % 2 != 0 or dims.rope == 0 or dims.kv_rank == 0 or
            dims.no_rope == 0 or dims.hidden == 0 or dims.q_rank == 0 or dims.value == 0 or dims.heads == 0)
            return error.InvalidShape;
        const stride = try std.math.add(usize, dims.kv_rank, dims.rope);
        return .{ .allocator = a, .storage = try a.alloc(f32, try math.count(capacity, stride)), .stride = stride, .dims = dims };
    }

    pub fn deinit(self: *Cache) void {
        self.allocator.free(self.storage);
        self.* = undefined;
    }

    pub fn truncate(self: *Cache, new_len: usize) !void {
        if (new_len > self.len) return error.InvalidCacheLength;
        self.len = new_len;
    }

    pub fn activeFloats(self: *const Cache) usize {
        return self.len * self.stride;
    }

    /// Low-level append when callers already computed the normalized latent
    /// and split-half rotated shared key for position `len`.
    pub fn append(self: *Cache, latent: []const f32, key_pe: []const f32) !void {
        if (latent.len != self.dims.kv_rank or key_pe.len != self.dims.rope) return error.InvalidShape;
        if (self.len == self.storage.len / self.stride) return error.CacheFull;
        const dst = self.storage[self.activeFloats()..][0..self.stride];
        @memcpy(dst[0..latent.len], latent);
        @memcpy(dst[latent.len..], key_pe);
        self.len += 1;
    }

    /// Forward one or more causal input rows (after attention HC collapse).
    /// A chunk uses the same absolute positions and cache state as serial
    /// decode. For invalid shapes/capacity/allocation failure the cache is
    /// unchanged. All activation and scratch slices must be disjoint.
    pub fn forward(self: *Cache, w: Weights, input: []const f32, output: []f32, eps: f32, theta: f32) !void {
        try math.checkEps(eps);
        if (!std.math.isFinite(theta) or theta <= 0) return error.InvalidRopeTheta;
        const d = self.dims;
        if (input.len == 0 or input.len % d.hidden != 0 or output.len != input.len) return error.InvalidShape;
        const rows = input.len / d.hidden;
        if (rows > self.storage.len / self.stride - self.len) return error.CacheFull;
        const q_head = try std.math.add(usize, d.no_rope, d.rope);
        const kv_head = try std.math.add(usize, d.no_rope, d.value);
        const q_width = try math.count(d.heads, q_head);
        const kv_width = try math.count(d.heads, kv_head);
        const attn_width = try math.count(d.heads, d.value);
        try w.q_a.check(d.q_rank, d.hidden);
        try w.q_b.check(q_width, d.q_rank);
        try w.kv_a.check(self.stride, d.hidden);
        try w.kv_b.check(kv_width, d.kv_rank);
        try w.out.check(d.hidden, attn_width);
        if (w.q_norm.len != d.q_rank or w.kv_norm.len != d.kv_rank) return error.InvalidShape;

        var scratch = std.heap.ArenaAllocator.init(self.allocator);
        defer scratch.deinit();
        const a = scratch.allocator();
        const q_a = try a.alloc(f32, d.q_rank);
        const q = try a.alloc(f32, q_width);
        const kv_a = try a.alloc(f32, self.stride);
        const attn = try a.alloc(f32, attn_width);
        const q_absorbed = try a.alloc(f32, d.kv_rank);
        const sum_latent = try a.alloc(f32, d.kv_rank);
        const inv_freq = try a.alloc(f32, d.rope / 2);
        for (inv_freq, 0..) |*inv, i|
            inv.* = std.math.pow(f32, theta, -@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(d.rope)));
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(q_head)));

        for (0..rows) |r| {
            const x = input[r * d.hidden ..][0..d.hidden];
            w.q_a.project(x, q_a);
            math.rms(q_a, w.q_norm, q_a, eps);
            w.q_b.project(q_a, q);
            w.kv_a.project(x, kv_a);
            const latent = kv_a[0..d.kv_rank];
            const key_pe = kv_a[d.kv_rank..];
            math.rms(latent, w.kv_norm, latent, eps);
            const pos = self.len;
            rotate(key_pe, pos, inv_freq);
            for (0..d.heads) |h| rotate(q[h * q_head + d.no_rope ..][0..d.rope], pos, inv_freq);
            self.append(latent, key_pe) catch unreachable; // Capacity and lengths were checked above.

            for (0..d.heads) |h| {
                const query = q[h * q_head ..][0..q_head];
                // q_nope * W_K in the shared latent space.
                @memset(q_absorbed, 0);
                for (query[0..d.no_rope], 0..) |qi, j| {
                    const wk = w.kv_b.row(h * kv_head + j);
                    for (q_absorbed, wk) |*acc, weight| acc.* += qi * weight;
                }
                self.accumulate(q_absorbed, query[d.no_rope..], scale, sum_latent);
                const out_h = attn[h * d.value ..][0..d.value];
                for (out_h, 0..) |*v, j| v.* = math.dot(sum_latent, w.kv_b.row(h * kv_head + d.no_rope + j));
            }
            w.out.project(attn, output[r * d.hidden ..][0..d.hidden]);
        }
    }

    fn accumulate(self: *const Cache, q_latent: []const f32, q_rope: []const f32, scale: f32, sum_latent: []f32) void {
        @memset(sum_latent, 0);
        var maximum: f32 = -std.math.inf(f32);
        var sum_weight: f32 = 0;
        for (0..self.len) |r| {
            const row = self.storage[r * self.stride ..][0..self.stride];
            const latent = row[0..self.dims.kv_rank];
            const score = scale * (math.dot(q_latent, latent) + math.dot(q_rope, row[self.dims.kv_rank..]));
            const next_max = @max(maximum, score);
            const prev = @exp(maximum - next_max);
            const weight = @exp(score - next_max);
            sum_weight = sum_weight * prev + weight;
            for (sum_latent, latent) |*acc, v| acc.* = acc.* * prev + weight * v;
            maximum = next_max;
        }
        for (sum_latent) |*acc| acc.* /= sum_weight;
    }
};

fn rotate(x: []f32, pos: usize, inv_freq: []const f32) void {
    const n = inv_freq.len;
    for (x[0..n], x[n..], inv_freq) |*lo, *hi, inv| {
        const phase = @as(f32, @floatFromInt(pos)) * inv;
        const c = @cos(phase);
        const s = @sin(phase);
        const old = lo.*;
        lo.* = old * c - hi.* * s;
        hi.* = hi.* * c + old * s;
    }
}

pub const V41Weights = struct {
    q_a: math.Linear, // wq_a [q_lora_rank, hidden]
    q_norm: []const f32,
    q_b: math.Linear, // wq_b [heads * head_dim, q_lora_rank]
    kv: math.Linear, // wkv [head_dim, hidden]; single latent supplies K and V
    kv_norm: []const f32,
    sink: []const f32, // [heads]; softmax denominator only
    o_a: math.Linear, // wo_a [o_groups * o_lora_rank, heads * head_dim / o_groups]
    o_b: math.Linear, // wo_b [hidden, o_groups * o_lora_rank]
    compressor: ?Compressor = null,
    indexer: ?Indexer = null,

    pub const Compressor = struct {
        kv: math.Linear, // compressor.wkv [head_dim, hidden]
        gate: ?math.Linear, // compressor.wgate, ratio 2 only
        norm: []const f32,
        index_key: math.Linear, // indexer.wk [index_head_dim, head_dim]
        index_norm: []const f32, // indexer.k_norm.weight
    };

    pub const Indexer = struct {
        q_b: math.Linear, // indexer.wq_b [index_n_heads * index_head_dim, q_lora_rank]
        weight: math.Linear, // indexer.weights_proj [index_n_heads, hidden]
    };

    pub fn check(self: V41Weights, c: config.V41Config, layer: usize) !void {
        const l = c.layerLayout(layer);
        const hidden = c.hidden_size;
        const nh = c.num_attention_heads;
        const hd = c.head_dim;
        const ih = c.index_n_heads;
        const id = c.index_head_dim;
        const full = try math.count(nh, hd);
        const grouped = try math.count(c.o_groups, c.o_lora_rank);
        try self.q_a.check(c.q_lora_rank, hidden);
        try self.q_b.check(full, c.q_lora_rank);
        try self.kv.check(hd, hidden);
        try self.o_a.check(grouped, full / c.o_groups);
        try self.o_b.check(hidden, grouped);
        if (self.q_norm.len != c.q_lora_rank or self.kv_norm.len != hd or self.sink.len != nh or
            (self.compressor != null) != (l.kv_source == layer) or
            (self.indexer != null) != (l.index_source == layer)) return error.InvalidShape;
        if (self.compressor) |comp| {
            try comp.kv.check(hd, hidden);
            try comp.index_key.check(id, hd);
            if (comp.norm.len != hd or comp.index_norm.len != id or (comp.gate != null) != (l.ratio == 2))
                return error.InvalidShape;
            if (comp.gate) |gate| try gate.check(hd, hidden);
        }
        if (self.indexer) |idx| {
            try idx.q_b.check(try math.count(ih, id), c.q_lora_rank);
            try idx.weight.check(ih, hidden);
        }
    }
};

/// The two V4.1 rotary regimes: ordinary theta for window-only layers;
/// compressed theta and YaRN when ratio != 0 (including that layer's raw
/// window). The final `rope_dim` channels use interleaved GPT-J pairs.
pub const V41Rope = struct {
    frequency: []const f32,

    pub fn init(a: Allocator, c: config.V41Config, compressed: bool) !V41Rope {
        const d: f64 = @floatFromInt(c.qk_rope_head_dim);
        const base: f64 = if (compressed) c.compress_rope_theta else c.rope_theta;
        const ys = c.rope_scaling;
        const original: f64 = @floatFromInt(ys.original_max_position_embeddings);
        const lo = if (compressed) @max(@floor(d * @log(original / (@as(f64, ys.beta_fast) * 2 * std.math.pi)) / (2 * @log(base))), 0) else 0;
        const hi = if (compressed) @min(@ceil(d * @log(original / (@as(f64, ys.beta_slow) * 2 * std.math.pi)) / (2 * @log(base))), d - 1) else 0;
        const freq = try a.alloc(f32, c.qk_rope_head_dim / 2);
        for (freq, 0..) |*v, i| {
            const ix: f64 = @floatFromInt(i);
            const standard = std.math.pow(f64, base, -2 * ix / d);
            const ramp = if (compressed) std.math.clamp((ix - lo) / @max(hi - lo, 1e-3), 0, 1) else 0;
            v.* = @floatCast(standard * (1 - ramp) + (standard / @as(f64, ys.factor)) * ramp);
        }
        return .{ .frequency = freq };
    }

    pub fn apply(self: V41Rope, x: []f32, pos: usize, inverse: bool, p: math.Precision) void {
        const tail = x[x.len - self.frequency.len * 2 ..];
        const position: f32 = @floatFromInt(pos);
        for (self.frequency, 0..) |freq, i| {
            const phase = position * freq;
            const c = @cos(phase);
            const s = if (inverse) -@sin(phase) else @sin(phase);
            const re = tail[2 * i];
            const im = tail[2 * i + 1];
            tail[2 * i] = re * c - im * s;
            tail[2 * i + 1] = im * c + re * s;
        }
        p.cast(tail);
    }
};

/// One layer's raw window and, only at configured source layers, shared
/// compressed values and index keys. Position belongs to the sequence, not
/// each cache; stale rows cannot be read after reset. The spare raw slot
/// allows replay of a failed token without losing any committed window row.
/// Borrowed arrays cover this token's query/attention sink and cache. The
/// provider must evaluate only the raw causal ring span and ordered selected
/// rows, cast the output to the requested precision, and leave RoPE alone.
pub const V41AttentionInput = struct {
    query: []const f32,
    raw_ring: []const f32,
    raw_start: usize,
    raw_count: usize,
    compressed: []const f32,
    selected: []const usize,
    sink: []const f32,
    head_dim: usize,
    scale: f32,
    precision: math.Precision,
};
/// Optional batching of the input and grouped output projections across
/// their normalization/cast boundaries. Position-dependent work stays
/// separate because target and draft use different cache visibility.
pub const V41ProjectionExecutor = struct {
    context: *anyopaque,
    input: *const fn (*anyopaque, V41Weights, []const f32, []f32, []f32, []f32, f32, math.Precision) anyerror!void,
    output: *const fn (*anyopaque, V41Weights, usize, usize, []const f32, []f32, math.Precision) anyerror!void,
};

pub const V41AttentionExecutor = struct {
    context: *anyopaque,
    run: *const fn (*anyopaque, V41AttentionInput, []f32) anyerror!void,
};

pub const V41Cache = struct {
    raw: []f32,
    compressed: []f32 = &.{},
    index_keys: []f32 = &.{},
    pending_kv: []f32 = &.{},
    pending_gate: []f32 = &.{},

    pub fn init(a: Allocator, c: config.V41Config, layer: usize, capacity: usize) !V41Cache {
        // Allocations are owned by the sequence arena.
        const l = c.layerLayout(layer);
        const raw_capacity = if (capacity > c.sliding_window) c.sliding_window + 1 else capacity;
        var cache: V41Cache = .{ .raw = try a.alloc(f32, try math.count(raw_capacity, c.head_dim)) };
        if (l.kv_source == layer) {
            cache.compressed = try a.alloc(f32, try std.math.mul(usize, capacity / l.ratio, c.head_dim));
            cache.index_keys = try a.alloc(f32, try std.math.mul(usize, capacity / l.ratio, c.index_head_dim));
            if (l.ratio == 2) {
                cache.pending_kv = try a.alloc(f32, c.head_dim);
                cache.pending_gate = try a.alloc(f32, c.head_dim);
            }
        }
        return cache;
    }

    fn rawRow(self: V41Cache, pos: usize, dim: usize) []f32 {
        return self.raw[(pos % (self.raw.len / dim)) * dim ..][0..dim];
    }

    /// Compute one causal attention row. Producer and consumer layers are
    /// visited in graph order, reusing this token's index routes (not the
    /// prior token's). Prefix length commits outside this function.
    pub fn forward(caches: []V41Cache, c: config.V41Config, layout: config.LayerLayout, layer: usize, w: V41Weights, pos: usize, x: []const f32, out: []f32, rope: V41Rope, p: math.Precision, s: *V41Scratch) !void {
        const cache = caches[layer];
        const nl = c.rms_norm_eps;
        const hd = c.head_dim;
        const raw = cache.rawRow(pos, hd);
        if (s.projections) |exec| {
            try exec.input(exec.context, w, x, s.qr, s.q, raw, nl, p);
        } else {
            try math.Projector.project(s.projector, p, w.q_a, 0, x, s.qr);
            p.norm(s.qr, w.q_norm, s.qr, nl);
            try math.Projector.project(s.projector, p, w.q_b, 0, s.qr, s.q);
            try math.Projector.project(s.projector, p, w.kv, 0, x, raw);
            p.norm(raw, w.kv_norm, raw, nl);
        }
        for (0..c.num_attention_heads) |h| rope.apply(s.q[h * hd ..][0..hd], pos, false, p);
        rope.apply(raw, pos, false, p);
        if (p.quantizesAttention()) math.quantizeActivation(.fp8, raw, p);

        if (w.compressor) |comp| {
            if (layout.ratio == 1) {
                try math.Projector.project(s.projector, p, comp.kv, 0, x, s.comp);
                try cache.compress(c, comp, s.comp, pos, pos, rope, p, s.projector);
            } else if (pos % 2 == 0) {
                try math.Projector.project(s.projector, .f32, comp.kv, 0, x, cache.pending_kv);
                try math.Projector.project(s.projector, .f32, comp.gate.?, 0, x, cache.pending_gate);
            } else {
                try math.Projector.project(s.projector, .f32, comp.kv, 0, x, s.comp);
                try math.Projector.project(s.projector, .f32, comp.gate.?, 0, x, s.comp_gate);
                for (s.comp, s.comp_gate, cache.pending_kv, cache.pending_gate) |*v, g, prev_v, prev_g| {
                    const max = @max(g, prev_g);
                    const prev = @exp(prev_g - max);
                    const current = @exp(g - max);
                    const denom = prev + current;
                    v.* = (prev / denom) * prev_v + (current / denom) * v.*;
                }
                p.cast(s.comp);
                try cache.compress(c, comp, s.comp, pos / 2, pos - 1, rope, p, s.projector);
            }
        }

        const source = if (layout.kv_source) |src| caches[src] else null;
        const visible = if (source != null) (pos + 1) / layout.ratio else 0;
        if (w.indexer) |idx| {
            s.selected_len = 0;
            if (visible > 0) try select(c, idx, layout, source.?, visible, pos, x, rope, p, s);
        }
        const selected = if (source != null) s.selected[0..s.selected_len] else &.{};
        const comp = if (source) |src| src.compressed else &.{};
        const start = pos + 1 - @min(pos + 1, c.sliding_window);
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(hd)));
        if (s.executor) |exec| {
            try exec.run(exec.context, .{
                .query = s.q,
                .raw_ring = cache.raw,
                .raw_start = start % (cache.raw.len / hd),
                .raw_count = pos + 1 - start,
                .compressed = comp,
                .selected = selected,
                .sink = w.sink,
                .head_dim = hd,
                .scale = scale,
                .precision = p,
            }, s.attn);
        } else {
            for (w.sink, 0..) |sink, h| {
                const query = s.q[h * hd ..][0..hd];
                const acc = s.attn[h * hd ..][0..hd];
                @memset(acc, 0);
                var softmax: Accumulator = .{ .maximum = sink };
                for (start..pos + 1) |i| softmax.add(acc, query, cache.rawRow(i, hd), scale);
                for (selected) |i| softmax.add(acc, query, comp[i * hd ..][0..hd], scale);
                for (acc) |*v| v.* /= softmax.sum;
                p.cast(acc);
            }
        }
        for (0..w.sink.len) |h| rope.apply(s.attn[h * hd ..][0..hd], pos, true, p);
        const group_width = s.attn.len / c.o_groups;
        if (p.quantizesAttention()) math.quantizeActivation(.fp8, s.attn, p); // groups end on 32-element boundaries
        if (s.projections) |exec| {
            try exec.output(exec.context, w, c.o_groups, c.o_lora_rank, s.attn, out, p);
        } else {
            for (0..c.o_groups) |group| {
                const first = group * c.o_lora_rank;
                w.o_a.projectRows(first, s.attn[group * group_width ..][0..group_width], s.grouped[first..][0..c.o_lora_rank]);
            }
            p.cast(s.grouped);
            p.project(w.o_b, s.grouped, out);
        }
    }

    fn compress(self: V41Cache, c: config.V41Config, w: V41Weights.Compressor, latent: []f32, row: usize, position: usize, rope: V41Rope, p: math.Precision, projector: ?math.Projector) !void {
        p.norm(latent, w.norm, latent, c.rms_norm_eps);
        // The index key is projected from the *unrotated* normalized latent.
        const key = self.index_keys[row * c.index_head_dim ..][0..c.index_head_dim];
        try math.Projector.project(projector, p, w.index_key, 0, latent, key);
        p.norm(key, w.index_norm, key, c.rms_norm_eps);
        rope.apply(key, position, false, p);
        rope.apply(latent, position, false, p);
        if (p.quantizesAttention()) {
            math.quantizeActivation(.fp4_e8m0, key, p);
            math.quantizeActivation(.fp4, latent, p);
        }
        @memcpy(self.compressed[row * c.head_dim ..][0..c.head_dim], latent);
    }
};

const Accumulator = struct {
    maximum: f32,
    sum: f32 = 1, // virtual zero-value sink row

    fn add(self: *Accumulator, acc: []f32, query: []const f32, key_value: []const f32, scale: f32) void {
        const score = math.dot(query, key_value) * scale;
        const maximum = @max(score, self.maximum);
        const prev = @exp(self.maximum - maximum);
        const w = @exp(score - maximum);
        self.sum = self.sum * prev + w;
        for (acc, key_value) |*v, x| v.* = v.* * prev + w * x;
        self.maximum = maximum;
    }
};

const Rank = struct {
    id: usize,
    score: f32,

    fn higher(_: void, a: Rank, b: Rank) bool {
        return if (a.score == b.score) a.id < b.id else a.score > b.score;
    }
};

/// Per-sequence reusable scratch. Only one token's candidate blocks and
/// top-k index IDs are live; non-source layers reuse the preceding IDs.
pub const V41Scratch = struct {
    qr: []f32,
    q: []f32,
    attn: []f32,
    grouped: []f32,
    comp: []f32,
    comp_gate: []f32,
    iq: []f32,
    iw: []f32,
    ranked: []Rank,
    block_ranked: []Rank,
    candidate: []bool,
    selected: []usize,
    selected_len: usize = 0,
    executor: ?V41AttentionExecutor = null,
    projector: ?math.Projector = null,
    projections: ?V41ProjectionExecutor = null,

    pub fn init(a: Allocator, c: config.V41Config, capacity: usize) !V41Scratch {
        // Allocations are owned by the sequence arena.
        var entries: usize = 0;
        for (c.kv_source_layer_ids) |i| entries = @max(entries, capacity / c.compress_ratios[i]);
        const blocks = if (c.candidate_source_layer_id) |src|
            try std.math.divCeil(usize, capacity / c.compress_ratios[src], c.candidate_block_size)
        else
            0;
        return .{
            .qr = try a.alloc(f32, c.q_lora_rank),
            .q = try a.alloc(f32, c.num_attention_heads * c.head_dim),
            .attn = try a.alloc(f32, c.num_attention_heads * c.head_dim),
            .grouped = try a.alloc(f32, c.o_groups * c.o_lora_rank),
            .comp = try a.alloc(f32, c.head_dim),
            .comp_gate = try a.alloc(f32, c.head_dim),
            .iq = try a.alloc(f32, c.index_n_heads * c.index_head_dim),
            .iw = try a.alloc(f32, c.index_n_heads),
            .ranked = try a.alloc(Rank, entries),
            .block_ranked = try a.alloc(Rank, blocks),
            .candidate = try a.alloc(bool, blocks),
            .selected = try a.alloc(usize, @min(entries, c.index_topk)),
        };
    }
};

fn select(c: config.V41Config, idx: V41Weights.Indexer, l: config.LayerLayout, source: V41Cache, visible: usize, pos: usize, x: []const f32, rope: V41Rope, p: math.Precision, s: *V41Scratch) !void {
    const dim = c.index_head_dim;
    const heads = c.index_n_heads;
    try math.Projector.project(s.projector, p, idx.q_b, 0, s.qr, s.iq);
    try math.Projector.project(s.projector, p, idx.weight, 0, x, s.iw);
    for (0..heads) |h| rope.apply(s.iq[h * dim ..][0..dim], pos, false, p);
    if (p.quantizesAttention()) math.quantizeActivation(.fp4_e8m0, s.iq, p);
    const dim_scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(dim)));
    const head_scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(heads)));
    var count: usize = 0;
    for (0..visible) |i| {
        if (l.reads_candidates and !s.candidate[i / c.candidate_block_size]) continue;
        const key = source.index_keys[i * dim ..][0..dim];
        var score: f32 = 0;
        for (s.iw, 0..) |w, h| {
            const sim = @max(@as(f32, 0), math.dot(key, s.iq[h * dim ..][0..dim]));
            score += (sim * dim_scale) * (w * head_scale);
        }
        s.ranked[count] = .{ .id = i, .score = score };
        count += 1;
    }
    if (l.emits_candidates) {
        const last = (visible - 1) / c.candidate_block_size;
        for (s.block_ranked[0 .. last + 1], 0..) |*r, i| r.* = .{ .id = i, .score = -std.math.inf(f32) };
        for (s.ranked[0..count]) |r| {
            const block = &s.block_ranked[r.id / c.candidate_block_size];
            block.score = @max(block.score, r.score);
        }
        // Pin the newest visible block even if it is only partially filled.
        s.block_ranked[last].score = std.math.inf(f32);
        const blocks = s.block_ranked[0 .. last + 1];
        std.mem.sort(Rank, blocks, {}, Rank.higher);
        @memset(s.candidate[0 .. last + 1], false);
        for (blocks[0..@min(blocks.len, c.candidate_topk_blocks)]) |r| s.candidate[r.id] = true;
    }
    // The candidate producer's own attention ranks *all* its visible rows.
    const rows = s.ranked[0..count];
    std.mem.sort(Rank, rows, {}, Rank.higher);
    s.selected_len = @min(count, c.index_topk);
    const selected = s.selected[0..s.selected_len];
    for (selected, rows[0..selected.len]) |*id, r| id.* = r.id;
    std.mem.sort(usize, selected, {}, std.sort.asc(usize));
}

const t = std.testing;
const fixture_dims: Dimensions = .{ .hidden = 2, .heads = 2, .q_rank = 2, .kv_rank = 2, .no_rope = 1, .rope = 4, .value = 1 };
const fixture: Weights = .{
    .q_a = .{ .rows = 2, .cols = 2, .data = &.{ 0.3, 0.2, -0.5, 0.4 } },
    .q_norm = &.{ 0.1, -0.2 },
    .q_b = .{ .rows = 10, .cols = 2, .data = &.{ 1, 0, 0, 2, -0.3, 0.2, 0.7, 0, 0.1, 0.1, -1, 2, 1, -1, 0.3, -0.5, 0.6, 0.4, -0.2, 0.1 } },
    .kv_a = .{ .rows = 6, .cols = 2, .data = &.{ 0.5, 0.2, 0.4, -0.8, 2, -1, 0.4, 0.2, -0.7, 0.8, 0.2, 0.1 } },
    .kv_norm = &.{ -0.3, 0.35 },
    .kv_b = .{ .rows = 4, .cols = 2, .data = &.{ 0.2, 0.8, 1.5, 0.5, -0.5, 0.25, 0.3, -1.3 } },
    .out = .{ .rows = 2, .cols = 2, .data = &.{ 1, 0.4, -0.5, 1 } },
};

test "MLA matches independently expanded dense causal attention (two heads and split-half RoPE)" {
    var cache = try Cache.init(t.allocator, fixture_dims, 4);
    defer cache.deinit();
    const input = [_]f32{ 1, 2, -1, 0.5, 3, 1 };
    var output: [input.len]f32 = undefined;
    try cache.forward(fixture, &input, &output, 1e-6, 10000);
    // NumPy f64 oracle: form per-head K/V = (c_kv @ kv_b.T), concatenate
    // each K with the shared split-half RoPE key, explicit lower triangle,
    // softmax over rows, multiply by expanded V then output projection.
    const expected = [_]f32{ 0.99277748, 2.10010621, 0.90880757, 2.05411231, -1.36328657, 0.48685205 };
    for (expected, output) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
    try t.expectEqual(@as(usize, input.len / 2 * (fixture_dims.kv_rank + fixture_dims.rope)), cache.activeFloats());
}

test "MLA decode matches chunked prefill, overwrites rejected rows and prechecks capacity" {
    var cache = try Cache.init(t.allocator, fixture_dims, 3);
    defer cache.deinit();
    const final = [_]f32{ 1, 2, -1, 0.5, 3, 1 };
    var expected: [6]f32 = undefined;
    try cache.forward(fixture, &final, &expected, 1e-6, 10000);
    try t.expectError(error.CacheFull, cache.forward(fixture, final[0..2], expected[0..2], 1e-6, 10000));
    try t.expectEqual(@as(usize, 3), cache.len);
    try t.expectError(error.InvalidCacheLength, cache.truncate(4));
    try cache.truncate(1);
    var rejected: [2]f32 = undefined;
    try cache.forward(fixture, &.{ -99, 2 }, &rejected, 1e-6, 10000);
    try cache.truncate(1);
    var got: [4]f32 = undefined;
    try cache.forward(fixture, final[2..4], got[0..2], 1e-6, 10000);
    try cache.forward(fixture, final[4..6], got[2..4], 1e-6, 10000);
    try t.expectEqualSlices(f32, expected[2..], &got);
}
