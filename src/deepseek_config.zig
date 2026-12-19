//! Separate configs for the flat Zord `deepseek_v4` export and published
//! V4.1-Flash. V41Config describes the published text graph, not how to
//! load its checkpoint. The legacy CLI guard still gates checkpoint forward.
const std = @import("std");
const Value = std.json.Value;
const Object = std.json.ObjectMap;
const Allocator = std.mem.Allocator;

pub const Profile = enum { other, zord_mla, published_v41 };
pub const max_config_bytes = 8 * 1024 * 1024;

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn modelType(v: Value) Profile {
    if (v != .string) return .other;
    if (eql(v.string, "deepseek_v41") or eql(v.string, "deepseek_v41_text")) return .published_v41;
    if (eql(v.string, "deepseek_v4")) return .zord_mla;
    return .other;
}

fn architecture(v: Value) Profile {
    if (v != .string) return .other;
    if (std.ascii.eqlIgnoreCase(v.string, "DeepseekV41ForCausalLM") or
        std.ascii.eqlIgnoreCase(v.string, "DeepseekV41ForConditionalGeneration")) return .published_v41;
    if (std.ascii.eqlIgnoreCase(v.string, "DeepseekV4ForCausalLM") or
        std.ascii.eqlIgnoreCase(v.string, "DeepseekV4ForConditionalGeneration")) return .zord_mla;
    return .other;
}

fn merge(a: Profile, b: Profile) Profile {
    if (a == .published_v41 or b == .published_v41) return .published_v41;
    if (a == .zord_mla or b == .zord_mla) return .zord_mla;
    return .other;
}

fn markers(obj: Object) Profile {
    var result = if (obj.get("model_type")) |v| modelType(v) else .other;
    if (obj.get("architectures")) |v| if (v == .array) {
        for (v.array.items) |item| result = merge(result, architecture(item));
    };
    return result;
}

pub fn profileFromValue(root: Value) !Profile {
    if (root != .object) return error.InvalidModelConfig;
    const outer = root.object;
    const inner = if (outer.get("text_config")) |v| if (v == .object) v.object else outer else outer;
    const profile = merge(markers(outer), markers(inner));
    if (profile == .zord_mla and (inner.contains("compress_ratios") or inner.contains("kv_source_layer_ids") or
        inner.contains("o_lora_rank") or inner.contains("hc_mult"))) return .published_v41;
    if (profile != .other) return profile;
    // The old Python loader/fixture writes an unmarked flat config. Require
    // its complete characteristic HC + MLA key set, never a path, model-name
    // substring, or merely a dimensions match. Explicit other families win.
    if (!outer.contains("model_type") and !outer.contains("architectures") and !outer.contains("text_config") and
        outer.contains("hc_count") and outer.contains("hc_lowrank") and outer.contains("q_lora_rank") and
        outer.contains("kv_lora_rank") and outer.contains("qk_nope_head_dim") and
        outer.contains("qk_rope_head_dim") and outer.contains("v_head_dim")) return .zord_mla;
    return .other;
}

pub fn detectJson(allocator: Allocator, json: []const u8) !Profile {
    const parsed = try std.json.parseFromSlice(Value, allocator, json, .{});
    defer parsed.deinit();
    return profileFromValue(parsed.value);
}

pub fn detect(allocator: Allocator, io: std.Io, model_dir: []const u8) !Profile {
    const path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_config_bytes));
    defer allocator.free(json);
    return detectJson(allocator, json);
}

/// Intended for native CLI/dispatcher use before requesting a Metal device,
/// opening a Qwen checkpoint or touching its PLE. This legacy dispatch
/// guard does not describe the capabilities of the file-independent graph.
pub fn rejectUnsupportedForward(allocator: Allocator, io: std.Io, model_dir: []const u8) !void {
    try checkForwardProfile(try detect(allocator, io, model_dir));
}

pub fn checkForwardProfile(profile: Profile) !void {
    switch (profile) {
        .other => {}, // The existing family loader still validates its own config.
        .zord_mla => return error.UnsupportedDeepSeekMetalForward,
        .published_v41 => return error.UnsupportedDeepSeekV41Checkpoint,
    }
}

/// Enforce the explicit codec contract for callers constructing packed
/// projection references. This does not inspect or authorize any shard.
pub fn requireMul1Manifest(allocator: Allocator, json: []const u8) !void {
    const parsed = try std.json.parseFromSlice(Value, allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelConfig;
    const obj = parsed.value.object;
    const method = obj.get("quant_method") orelse return error.UnsupportedDeepSeekQuantization;
    const codebook = obj.get("codebook") orelse return error.UnsupportedDeepSeekQuantization;
    if (method != .string or codebook != .string or !eql(method.string, "exl3") or !eql(codebook.string, "mul1"))
        return error.UnsupportedDeepSeekQuantization;
}

pub const Routing = enum { sigmoid, softmax };
pub const streams = 4;
pub const export_expert_limit = 384;
pub const export_top_k_limit = 8;

/// Parsed parameters of the *scalar-reference* Zord MLA/HC export, not the
/// published V4.1-Flash graph and not evidence that any shard is loadable.
pub const ExportConfig = struct {
    arena: std.heap.ArenaAllocator,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    hc_lowrank: usize,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    rope_theta: f32,
    eos_token_id: u32,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    norm_topk_prob: bool,
    routing_func: Routing,
    engram_layer_indices: []const usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    engram_row_dim: usize,
    engram_conv_kernel_size: usize,
    dspark_target_layer_ids: []const usize,
    dspark_window_size: usize,

    pub fn parse(gpa: Allocator, json: []const u8) !ExportConfig {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const root = try std.json.parseFromSliceLeaky(Value, a, json, .{ .allocate = .alloc_always });
        switch (try profileFromValue(root)) {
            .other => return error.NotDeepSeekConfig,
            .published_v41 => return error.UnsupportedDeepSeekV41Checkpoint,
            .zord_mla => {},
        }
        // The reference loader reads a *flat* export. Nested files must not
        // silently apply different defaults or turn into another architecture.
        const obj = root.object;
        if (obj.contains("text_config") or obj.contains("rope_scaling") or obj.contains("rope_parameters") or
            obj.contains("attention_bias") and try boolean(obj, "attention_bias", false))
            return error.UnsupportedDeepSeekExportLayout;
        if (try dimOr(obj, "hc_count", streams) != streams) return error.UnsupportedDeepSeekStreamCount;
        const n_layers = try dim(obj, "num_hidden_layers");
        const vocab = try dim(obj, "vocab_size");
        const eps = try positiveFloat(obj, "rms_norm_eps", 1e-6);
        const rope_dim = try dim(obj, "qk_rope_head_dim");
        if (rope_dim % 2 != 0) return error.InvalidDeepSeekDimensions;
        const routing = if (obj.get("routing_func")) |v| blk: {
            if (v != .string) return error.InvalidModelConfig;
            break :blk std.meta.stringToEnum(Routing, v.string) orelse return error.UnsupportedDeepSeekRouting;
        } else .sigmoid;
        const experts = try dimOr(obj, "num_experts", try dimOr(obj, "n_routed_experts", 256));
        const top_k = try dimOr(obj, "num_experts_per_tok", export_top_k_limit);
        if (experts > export_expert_limit or top_k > export_top_k_limit or top_k > experts)
            return error.UnsupportedDeepSeekRouting;
        var eos: Value = obj.get("eos_token_id") orelse .{ .integer = 1 };
        if (eos == .array) {
            if (eos.array.items.len == 0) return error.InvalidModelConfig;
            for (eos.array.items) |id| if (try int(id) >= vocab) return error.TokenOutOfRange;
            eos = eos.array.items[0]; // This ID also defines Engram reset.
        }
        const eos_id = try int(eos);
        if (eos_id >= vocab) return error.TokenOutOfRange;
        const window = if (obj.contains("dspark_window_size"))
            try dim(obj, "dspark_window_size")
        else
            try dimOr(obj, "sliding_window", 128);
        const ngram_size = try dimOr(obj, "ngram_size", 3);
        const heads_per_ngram = try dimOr(obj, "heads_per_ngram", 8);
        if (ngram_size < 2) return error.InvalidDeepSeekDimensions;
        const hidden = try dim(obj, "hidden_size");
        const heads = try dim(obj, "num_attention_heads");
        const no_rope = try dim(obj, "qk_nope_head_dim");
        const values = try dim(obj, "v_head_dim");
        // Bound composite sizes before taking them to any scratch allocator.
        _ = try std.math.mul(usize, streams, hidden);
        _ = try std.math.mul(usize, heads, try std.math.add(usize, no_rope, rope_dim));
        _ = try std.math.mul(usize, heads, try std.math.add(usize, no_rope, values));
        return .{
            .arena = arena,
            .vocab_size = vocab,
            .hidden_size = hidden,
            .num_hidden_layers = n_layers,
            .hc_lowrank = try dimOr(obj, "hc_lowrank", 256),
            .rms_norm_eps = eps,
            .num_attention_heads = heads,
            .q_lora_rank = try dim(obj, "q_lora_rank"),
            .kv_lora_rank = try dim(obj, "kv_lora_rank"),
            .qk_nope_head_dim = no_rope,
            .qk_rope_head_dim = rope_dim,
            .v_head_dim = values,
            .rope_theta = try positiveFloat(obj, "rope_theta", 10000),
            .eos_token_id = @intCast(eos_id),
            .num_experts = experts,
            .num_experts_per_tok = top_k,
            .moe_intermediate_size = try dimOr(obj, "moe_intermediate_size", 512),
            .shared_expert_intermediate_size = try dimOr(obj, "shared_expert_intermediate_size", 1024),
            .norm_topk_prob = try boolean(obj, "norm_topk_prob", true),
            .routing_func = routing,
            .engram_layer_indices = try layers(a, obj, "engram_layer_indices", n_layers),
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .ngram_vocab_size_base = try dimOr(obj, "ngram_vocab_size_base", 10_000_000),
            .engram_row_dim = try dimOr(obj, "engram_row_dim", 128),
            .engram_conv_kernel_size = try dimOr(obj, "engram_conv_kernel_size", 4),
            .dspark_target_layer_ids = try layers(a, obj, "dspark_target_layer_ids", n_layers),
            .dspark_window_size = window,
        };
    }

    pub fn deinit(self: *ExportConfig) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

fn int(v: Value) !usize {
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.InvalidModelConfig;
    return @intCast(v.integer);
}

fn dim(obj: Object, key: []const u8) !usize {
    const n = try int(obj.get(key) orelse return error.InvalidModelConfig);
    if (n == 0) return error.InvalidDeepSeekDimensions;
    return n;
}

fn dimOr(obj: Object, key: []const u8, default: usize) !usize {
    return if (obj.contains(key)) dim(obj, key) else default;
}

fn boolean(obj: Object, key: []const u8, default: bool) !bool {
    const v = obj.get(key) orelse return default;
    if (v != .bool) return error.InvalidModelConfig;
    return v.bool;
}

fn positiveFloat(obj: Object, key: []const u8, default: f32) !f32 {
    const v = obj.get(key) orelse return default;
    const out: f32 = switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => return error.InvalidModelConfig,
    };
    if (!std.math.isFinite(out) or out <= 0) return error.InvalidModelConfig;
    return out;
}

fn layers(a: Allocator, obj: Object, key: []const u8, count: usize) ![]const usize {
    const v = obj.get(key) orelse return &.{};
    if (v != .array or v.array.items.len > count) return error.InvalidDeepSeekLayers;
    const out = try a.alloc(usize, v.array.items.len);
    for (out, v.array.items, 0..) |*dst, item, i| {
        dst.* = try int(item);
        if (dst.* >= count or std.mem.indexOfScalar(usize, out[0..i], dst.*) != null)
            return error.InvalidDeepSeekLayers;
    }
    return out;
}

pub const Yarn = struct {
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    original_max_position_embeddings: usize,
};

pub const V41EngramConfig = struct {
    layer_ids: []const usize,
    num_embeddings: []const usize,
    max_ngram_size: usize,
    vocab_size: usize, // first prime search lower bound (not tokenizer size)
    n_heads: usize, // per n-gram order
    head_dim: usize,
    pad_token_id: u32,
    compressed_vocab_size: usize,

    pub fn width(self: V41EngramConfig) usize {
        return (self.max_ngram_size - 1) * self.n_heads * self.head_dim;
    }
};

pub const LayerLayout = struct {
    ratio: usize,
    kv_source: ?usize,
    index_source: ?usize,
    emits_candidates: bool,
    reads_candidates: bool,
    engram_index: ?usize,
};

pub const V41Scoring = enum { sqrtsoftplus, softmax };

/// The published V4.1 text-only architecture. A manually constructed config
/// borrows its slices; parse() returns an owning wrapper. No quantization or
/// tokenizer format is implicit in this type.
pub const V41Config = struct {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    num_nextn_predict_layers: usize = 0,
    max_position_embeddings: usize,
    image_token_id: ?u32 = null,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    sliding_window: usize,
    rope_theta: f32,
    compress_rope_theta: f32,
    rope_scaling: Yarn,
    compress_ratios: []const usize,
    kv_source_layer_ids: []const usize,
    index_source_layer_ids: []const usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    candidate_source_layer_id: ?usize = null,
    candidate_topk_blocks: usize = 0,
    candidate_block_size: usize = 0,
    hc_sinkhorn_iters: usize,
    hc_eps: f32,
    moe_intermediate_size: usize,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    scoring_func: V41Scoring = .sqrtsoftplus,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    swiglu_limit: f32,
    engram: ?V41EngramConfig = null,

    pub const Parsed = struct {
        arena: std.heap.ArenaAllocator,
        value: V41Config,

        pub fn deinit(self: *Parsed) void {
            self.arena.deinit();
            self.* = undefined;
        }
    };

    pub fn parse(gpa: Allocator, json: []const u8) !Parsed {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const root = try std.json.parseFromSliceLeaky(Value, a, json, .{});
        if (try profileFromValue(root) != .published_v41) return error.NotDeepSeekV41Config;
        const obj = if (root.object.get("text_config")) |text| blk: {
            if (text != .object) return error.InvalidModelConfig;
            break :blk text.object;
        } else root.object;
        if (try dim(obj, "num_key_value_heads") != 1 or try dim(obj, "hc_mult") != streams or
            try dim(obj, "n_shared_experts") != 1 or !stringIs(obj, "hidden_act", "silu") or
            try boolean(obj, "attention_bias", false) or try boolean(obj, "tie_word_embeddings", false) or
            !try boolean(obj, "use_cache", true)) return error.UnsupportedDeepSeekV41Layout;
        if (obj.get("attention_dropout")) |dropout| {
            if (try numeric(dropout) != 0) return error.UnsupportedDeepSeekV41Layout;
        }
        const scoring = if (stringIs(obj, "scoring_func", "sqrtsoftplus")) V41Scoring.sqrtsoftplus else if (stringIs(obj, "scoring_func", "softmax")) V41Scoring.softmax else return error.UnsupportedDeepSeekRouting;
        if (!stringIs(obj, "topk_method", "noaux_tc")) return error.UnsupportedDeepSeekRouting;
        const rope_scaling = obj.get("rope_scaling") orelse return error.InvalidModelConfig;
        if (rope_scaling != .object or !stringIs(rope_scaling.object, "rope_type", "yarn"))
            return error.UnsupportedDeepSeekRoPE;
        const ro = rope_scaling.object;
        const n = try dim(obj, "num_hidden_layers");
        const eg_layers = try layers(a, obj, "engram_layer_ids", n);
        const value: V41Config = .{
            .hidden_size = try dim(obj, "hidden_size"),
            .vocab_size = try dim(obj, "vocab_size"),
            .num_hidden_layers = n,
            .num_nextn_predict_layers = try int(obj.get("num_nextn_predict_layers") orelse .{ .integer = 0 }),
            .max_position_embeddings = try dim(obj, "max_position_embeddings"),
            .image_token_id = if (root.object.get("image_token_id") orelse obj.get("image_token_id")) |v| @intCast(try int(v)) else null,
            .rms_norm_eps = try requiredPositive(obj, "rms_norm_eps"),
            .num_attention_heads = try dim(obj, "num_attention_heads"),
            .head_dim = try dim(obj, "head_dim"),
            .qk_rope_head_dim = try dim(obj, "qk_rope_head_dim"),
            .q_lora_rank = try dim(obj, "q_lora_rank"),
            .o_lora_rank = try dim(obj, "o_lora_rank"),
            .o_groups = try dim(obj, "o_groups"),
            .sliding_window = try dim(obj, "sliding_window"),
            .rope_theta = try requiredPositive(obj, "rope_theta"),
            .compress_rope_theta = try requiredPositive(obj, "compress_rope_theta"),
            .rope_scaling = .{
                .factor = try requiredPositive(ro, "factor"),
                .beta_fast = try requiredPositive(ro, "beta_fast"),
                .beta_slow = try requiredPositive(ro, "beta_slow"),
                .original_max_position_embeddings = try dim(ro, "original_max_position_embeddings"),
            },
            .compress_ratios = try integers(a, obj, "compress_ratios"),
            .kv_source_layer_ids = try layers(a, obj, "kv_source_layer_ids", n),
            .index_source_layer_ids = try layers(a, obj, "index_source_layer_ids", n),
            .index_n_heads = try dim(obj, "index_n_heads"),
            .index_head_dim = try dim(obj, "index_head_dim"),
            .index_topk = try dim(obj, "index_topk"),
            .candidate_source_layer_id = if (obj.get("candidate_source_layer_id")) |v| try int(v) else null,
            .candidate_topk_blocks = try int(obj.get("candidate_topk_blocks") orelse .{ .integer = 0 }),
            .candidate_block_size = try int(obj.get("candidate_block_size") orelse .{ .integer = 0 }),
            .hc_sinkhorn_iters = try dim(obj, "hc_sinkhorn_iters"),
            .hc_eps = try requiredPositive(obj, "hc_eps"),
            .moe_intermediate_size = try dim(obj, "moe_intermediate_size"),
            .n_routed_experts = try dim(obj, "n_routed_experts"),
            .num_experts_per_tok = try dim(obj, "num_experts_per_tok"),
            .scoring_func = scoring,
            .norm_topk_prob = try boolean(obj, "norm_topk_prob", true),
            .routed_scaling_factor = try requiredPositive(obj, "routed_scaling_factor"),
            .swiglu_limit = try numeric(obj.get("swiglu_limit") orelse return error.InvalidModelConfig),
            .engram = if (eg_layers.len == 0) null else .{
                .layer_ids = eg_layers,
                .num_embeddings = try integers(a, obj, "engram_num_embeddings"),
                .max_ngram_size = try dim(obj, "engram_max_ngram_size"),
                .vocab_size = try dim(obj, "engram_vocab_size"),
                .n_heads = try dim(obj, "engram_n_heads"),
                .head_dim = try dim(obj, "engram_head_dim"),
                .pad_token_id = @intCast(try int(obj.get("engram_pad_token_id") orelse return error.InvalidModelConfig)),
                .compressed_vocab_size = try dim(obj, "engram_compressed_vocab_size"),
            },
        };
        try value.validate();
        return .{ .arena = arena, .value = value };
    }

    pub fn layerLayout(self: V41Config, layer: usize) LayerLayout {
        const ratio = self.compress_ratios[layer];
        const kv = if (ratio == 0) null else latest(self.kv_source_layer_ids, layer);
        const index = if (ratio == 0) null else latest(self.index_source_layer_ids, layer);
        return .{
            .ratio = ratio,
            .kv_source = kv,
            .index_source = index,
            .emits_candidates = self.candidate_source_layer_id == layer,
            .reads_candidates = if (self.candidate_source_layer_id) |src| index == layer and layer > src else false,
            .engram_index = if (self.engram) |eg| std.mem.indexOfScalar(usize, eg.layer_ids, layer) else null,
        };
    }

    pub fn validate(self: V41Config) !void {
        for ([_]usize{ self.vocab_size, self.hidden_size, self.num_hidden_layers, self.max_position_embeddings, self.num_attention_heads, self.head_dim, self.qk_rope_head_dim, self.q_lora_rank, self.o_lora_rank, self.o_groups, self.sliding_window, self.rope_scaling.original_max_position_embeddings, self.index_n_heads, self.index_head_dim, self.index_topk, self.hc_sinkhorn_iters, self.moe_intermediate_size, self.n_routed_experts, self.num_experts_per_tok }) |v| if (v == 0) return error.InvalidDeepSeekDimensions;
        if (self.vocab_size > std.math.maxInt(u32) or self.num_attention_heads % self.o_groups != 0 or
            self.qk_rope_head_dim % 2 != 0 or self.qk_rope_head_dim > self.head_dim or
            self.qk_rope_head_dim > self.index_head_dim) return error.InvalidDeepSeekDimensions;
        if (self.image_token_id) |id| if (id >= self.vocab_size) return error.TokenOutOfRange;
        _ = try std.math.mul(usize, streams + 1, self.hidden_size);
        _ = try std.math.mul(usize, self.num_attention_heads, self.head_dim);
        _ = try std.math.mul(usize, self.o_groups, self.o_lora_rank);
        _ = try std.math.mul(usize, self.index_n_heads, self.index_head_dim);
        for ([_]f32{ self.rms_norm_eps, self.hc_eps, self.rope_theta, self.compress_rope_theta, self.rope_scaling.factor, self.rope_scaling.beta_fast, self.rope_scaling.beta_slow, self.routed_scaling_factor }) |v| if (!std.math.isFinite(v) or v <= 0) return error.InvalidModelConfig;
        if (self.compress_rope_theta <= 1 or self.rope_scaling.factor < 1 or
            self.rope_scaling.beta_fast < self.rope_scaling.beta_slow or
            !std.math.isFinite(self.swiglu_limit) or self.swiglu_limit < 0) return error.InvalidModelConfig;
        if (self.n_routed_experts > export_expert_limit or self.num_experts_per_tok > export_top_k_limit or
            self.num_experts_per_tok > self.n_routed_experts) return error.UnsupportedDeepSeekRouting;
        const total = try std.math.add(usize, self.num_hidden_layers, self.num_nextn_predict_layers);
        if (self.compress_ratios.len != self.num_hidden_layers and self.compress_ratios.len != total)
            return error.InvalidDeepSeekLayers;
        for (self.compress_ratios[self.num_hidden_layers..]) |ratio| if (ratio != 0) return error.UnsupportedDeepSeekV41Layout;
        for ([_][]const usize{ self.kv_source_layer_ids, self.index_source_layer_ids }) |ids| {
            try validateLayerIds(ids, self.num_hidden_layers);
            for (ids) |id| if (self.compress_ratios[id] == 0) return error.InvalidDeepSeekLayers;
        }
        if (self.candidate_source_layer_id) |src| {
            if (src >= self.num_hidden_layers or
                std.mem.indexOfScalar(usize, self.index_source_layer_ids, src) == null or
                self.candidate_block_size == 0 or self.candidate_topk_blocks == 0) return error.InvalidDeepSeekLayers;
        } else if (self.candidate_block_size != 0 or self.candidate_topk_blocks != 0) return error.InvalidDeepSeekLayers;
        for (0..self.num_hidden_layers) |layer| {
            const l = self.layerLayout(layer);
            if (l.ratio == 0) continue;
            if (l.ratio > 2) return error.UnsupportedDeepSeekV41Layout;
            const kv = l.kv_source orelse return error.InvalidDeepSeekLayers;
            const index = l.index_source orelse return error.InvalidDeepSeekLayers;
            if (index < kv or self.compress_ratios[kv] != l.ratio or self.compress_ratios[index] != l.ratio)
                return error.InvalidDeepSeekLayers;
            // Candidate block IDs are absolute within the compressed
            // sequence, so their geometry only requires the same ratio.
            if (l.reads_candidates and self.compress_ratios[self.candidate_source_layer_id.?] != l.ratio)
                return error.InvalidDeepSeekLayers;
        }
        if (self.engram) |e| {
            try validateLayerIds(e.layer_ids, self.num_hidden_layers);
            if (e.layer_ids.len == 0 or e.layer_ids.len != e.num_embeddings.len or e.pad_token_id >= self.vocab_size or
                e.max_ngram_size < 2 or e.max_ngram_size > 8 or e.head_dim == 0 or e.n_heads == 0 or
                e.vocab_size < 2 or e.compressed_vocab_size == 0 or e.compressed_vocab_size > self.vocab_size)
                return error.InvalidEngramHash;
            const heads = try std.math.mul(usize, e.max_ngram_size - 1, e.n_heads);
            if (heads > 128) return error.InvalidEngramHash;
            _ = try std.math.mul(usize, heads, e.head_dim);
            for (e.num_embeddings) |rows| if (rows == 0) return error.InvalidEngramHash;
        }
    }
};

fn stringIs(obj: Object, key: []const u8, value: []const u8) bool {
    const v = obj.get(key) orelse return false;
    return v == .string and eql(v.string, value);
}

fn numeric(v: Value) !f32 {
    const out: f32 = switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => return error.InvalidModelConfig,
    };
    if (!std.math.isFinite(out)) return error.InvalidModelConfig;
    return out;
}

fn requiredPositive(obj: Object, key: []const u8) !f32 {
    return positiveFloat(obj, key, 0);
}

fn integers(a: Allocator, obj: Object, key: []const u8) ![]const usize {
    const v = obj.get(key) orelse return error.InvalidModelConfig;
    if (v != .array) return error.InvalidModelConfig;
    const out = try a.alloc(usize, v.array.items.len);
    for (out, v.array.items) |*dst, item| dst.* = try int(item);
    return out;
}

fn latest(ids: []const usize, layer: usize) ?usize {
    var result: ?usize = null;
    for (ids) |i| if (i <= layer) {
        result = @max(result orelse 0, i);
    };
    return result;
}

fn validateLayerIds(ids: []const usize, n_layers: usize) !void {
    for (ids, 0..) |id, i| if (id >= n_layers or std.mem.indexOfScalar(usize, ids[0..i], id) != null)
        return error.InvalidDeepSeekLayers;
}

const t = std.testing;
test "actual 1214 native and One-DGX-Spark layout cannot fall through to Qwen" {
    const published =
        \\{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41",
        \\ "quantization_config":{"quant_method":"exl3","codebook":"mul1"},
        \\ "text_config":{"model_type":"deepseek_v41_text","num_hidden_layers":40,"hidden_size":5120,
        \\ "head_dim":512,"o_lora_rank":1024,"o_groups":8,"hc_mult":4,"compress_ratios":[0,0,2],
        \\ "n_routed_experts":384,"num_experts_per_tok":6,"scoring_func":"sqrtsoftplus"}}
    ;
    try t.expectEqual(Profile.published_v41, try detectJson(t.allocator, published));
    try t.expectError(error.UnsupportedDeepSeekV41Checkpoint, ExportConfig.parse(t.allocator, published));
    try t.expectError(error.UnsupportedDeepSeekV41Checkpoint, checkForwardProfile(.published_v41));
    try t.expectError(error.UnsupportedDeepSeekMetalForward, checkForwardProfile(.zord_mla));
    try checkForwardProfile(.other);
    try t.expectEqual(Profile.published_v41, try detectJson(t.allocator, "{\"model_type\":\"deepseek_v4\",\"text_config\":{\"compress_ratios\":[0]}}"));
    try t.expectEqual(Profile.published_v41, try detectJson(t.allocator, "{\"text_config\":{\"model_type\":\"deepseek_v41_text\"}}"));
    try t.expectEqual(Profile.other, try detectJson(t.allocator, "{\"model_type\":\"qwen4_moe\",\"model_name\":\"DeepSeek-V4.1\"}"));
}

test "unmarked flat Python export and parent file guard use identical detection" {
    const io = t.io;
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(io, "config.json", .{});
    defer file.close(io);
    const cwd = try dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(cwd);
    const shape = "\"hc_count\":4,\"hc_lowrank\":256,\"q_lora_rank\":1280,\"kv_lora_rank\":512,\"qk_rope_head_dim\":64,\"qk_nope_head_dim\":128,\"v_head_dim\":128";
    try file.writePositionalAll(io, "{" ++ shape ++ "}", 0);
    try t.expectEqual(Profile.zord_mla, try detect(t.allocator, io, cwd));
    try t.expectError(error.UnsupportedDeepSeekMetalForward, rejectUnsupportedForward(t.allocator, io, cwd));
    try file.setLength(io, 0);
    try file.writePositionalAll(io, "{\"model_type\":\"qwen4_moe\"," ++ shape ++ "}", 0);
    try t.expectEqual(Profile.other, try detect(t.allocator, io, cwd));
    try rejectUnsupportedForward(t.allocator, io, cwd);
}

test "EXL3 requires explicit mul1 metadata" {
    try requireMul1Manifest(t.allocator, "{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}");
    try t.expectError(error.UnsupportedDeepSeekQuantization, requireMul1Manifest(t.allocator, "{\"quant_method\":\"exl3\"}"));
    try t.expectError(error.UnsupportedDeepSeekQuantization, requireMul1Manifest(t.allocator, "{\"quant_method\":\"exl3\",\"codebook\":\"foo\"}"));
    try t.expectError(error.UnsupportedDeepSeekQuantization, requireMul1Manifest(t.allocator, "{\"quant_method\":\"fp8\",\"codebook\":\"mul1\"}"));
}

const minimal_export =
    \\"model_type":"deepseek_v4","vocab_size":129280,"hidden_size":5120,"num_hidden_layers":40,
    \\"num_attention_heads":64,"q_lora_rank":1280,"kv_lora_rank":512,
    \\"qk_rope_head_dim":64,"qk_nope_head_dim":128,"v_head_dim":128
;

test "flat MLA export 384/top-8 config and ordered DSpark taps" {
    var cfg = try ExportConfig.parse(t.allocator, "{" ++ minimal_export ++
        ",\"n_routed_experts\":384,\"engram_layer_indices\":[1,14],\"dspark_target_layer_ids\":[39,37,38],\"eos_token_id\":[1,2]}");
    defer cfg.deinit();
    try t.expectEqual(@as(usize, 384), cfg.num_experts);
    try t.expectEqual(@as(usize, 8), cfg.num_experts_per_tok);
    try t.expectEqual(@as(u32, 1), cfg.eos_token_id);
    try t.expectEqualSlices(usize, &.{ 1, 14 }, cfg.engram_layer_indices);
    try t.expectEqualSlices(usize, &.{ 39, 37, 38 }, cfg.dspark_target_layer_ids);
    try t.expectError(error.InvalidDeepSeekLayers, ExportConfig.parse(t.allocator, "{" ++ minimal_export ++ ",\"dspark_target_layer_ids\":[39,39]}"));
    try t.expectError(error.InvalidDeepSeekLayers, ExportConfig.parse(t.allocator, "{" ++ minimal_export ++ ",\"engram_layer_indices\":[40]}"));
    try t.expectError(error.UnsupportedDeepSeekStreamCount, ExportConfig.parse(t.allocator, "{" ++ minimal_export ++ ",\"hc_count\":2}"));
    try t.expectError(error.UnsupportedDeepSeekRouting, ExportConfig.parse(t.allocator, "{" ++ minimal_export ++ ",\"num_experts_per_tok\":9}"));
    try t.expectError(error.UnsupportedDeepSeekExportLayout, ExportConfig.parse(t.allocator, "{" ++ minimal_export ++ ",\"rope_scaling\":{\"rope_type\":\"yarn\"}}"));
}
