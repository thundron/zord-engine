//! Native Qwen4 model and EXL3 manifest parsing. Unknown JSON fields are
//! ignored; known fields must have the expected JSON types. Returned objects
//! own their slices, and do not borrow the input JSON or an mmap.
const std = @import("std");
const safetensors = @import("safetensors.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Object = std.json.ObjectMap;

pub const max_config_len = 8 * 1024 * 1024;
pub const max_context = 1_048_576;
pub const LayerType = enum { linear_attention, full_attention };

pub const VisionConfig = struct {
    depth: usize,
    hidden_size: usize,
    intermediate_size: usize,
    out_hidden_size: usize,
    in_channels: usize,
    num_heads: usize,
    num_position_embeddings: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,

    fn parse(value: Value) !VisionConfig {
        const v = try object(value);
        var result: VisionConfig = undefined;
        inline for (@typeInfo(VisionConfig).@"struct".field_names) |key| {
            @field(result, key) = try dimension(try required(v, key));
        }
        if (result.hidden_size % result.num_heads != 0) return error.InvalidVisionDimensions;
        return result;
    }
};

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    vocab_size: usize,
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: []const LayerType,
    max_position_embeddings: usize,
    hc_count: usize,
    hc_lowrank: usize,
    rms_norm_eps: f64,
    eos_token_id: usize,
    eos_token_ids: []const usize,
    bos_token_id: ?usize,
    pad_token_id: ?usize,
    tie_word_embeddings: bool,
    attention_bias: bool,

    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    partial_rotary_factor: f64,
    rope_theta: f64,
    mrope_interleaved: bool,
    mrope_section: [3]usize,

    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    norm_topk_prob: bool,

    /// Checkpoint ple_layer_ids are one-based; native stages are zero-based.
    ple_layer_index: ?usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    ple_row_dim: usize,
    ple_conv_kernel_size: usize,
    ple_embed_dim: usize,

    vision_config: ?VisionConfig,
    vision_start_token_id: ?usize,
    vision_end_token_id: ?usize,
    image_token_id: ?usize,
    video_token_id: ?usize,

    /// Open an explicit config.json path (absolute or relative).
    pub fn open(allocator: Allocator, path: []const u8) !Config {
        return openJson(Config, allocator, path);
    }

    /// Open <directory>/config.json.
    pub fn load(allocator: Allocator, directory: []const u8) !Config {
        return loadJson(Config, allocator, directory, "config.json");
    }

    pub fn deinit(self: *Config) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn parse(allocator: Allocator, bytes: []const u8) !Config {
        const parsed = try parseJson(allocator, bytes);
        defer parsed.deinit();
        const root = try object(parsed.value);
        const text = if (root.get("text_config")) |v| try object(v) else root;
        if (root.get("model_type")) |v| {
            const name = try string(v);
            if (!eql(name, "qwen4_moe") and !eql(name, "qwen4_moe_text")) return error.UnsupportedModelType;
        }
        if (root.get("text_config") != null) {
            if (text.get("model_type")) |v| {
                if (!eql(try string(v), "qwen4_moe_text")) return error.UnsupportedModelType;
            }
        }
        const rope = if (text.get("rope_parameters")) |v| try object(v) else Object.empty;
        if (rope.get("rope_type")) |v| {
            if (!eql(try string(v), "default")) return error.UnsupportedRopeType;
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const n_layers = try dimension(try required(text, "num_hidden_layers"));
        const layers = try array(try required(text, "layer_types"));
        if (layers.len != n_layers) return error.InvalidLayerCount;
        const layer_types = try a.alloc(LayerType, layers.len);
        for (layers, layer_types) |kind, *out| {
            out.* = std.meta.stringToEnum(LayerType, try string(kind)) orelse return error.UnsupportedLayerType;
        }
        const vocab_size = try dimension(try required(text, "vocab_size"));
        const eos_ids = try parseEos(a, text.get("eos_token_id") orelse root.get("eos_token_id"), vocab_size);
        const ple_index = try pleLayer(text.get("ple_layer_ids"), n_layers);
        const ngram_size = try dimDefault(text, "ngram_size", 3);
        const heads_per_ngram = try dimDefault(text, "heads_per_ngram", 8);
        const ple_row_dim = try dimDefault(text, "ple_row_dim", 128);
        if (ple_index != null and ngram_size < 2) return error.InvalidPleDimensions;
        const ple_embed_dim = try mul(try mul(ngram_size - 1, heads_per_ngram), ple_row_dim);
        if (text.get("ple_embed_dim")) |v| {
            if (try dimension(v) != ple_embed_dim) return error.InvalidPleDimensions;
        }

        var config: Config = .{
            .arena = undefined,
            .vocab_size = vocab_size,
            .hidden_size = try dimension(try required(text, "hidden_size")),
            .num_hidden_layers = n_layers,
            .layer_types = layer_types,
            .max_position_embeddings = if (text.get("max_position_embeddings") orelse root.get("max_position_embeddings")) |v|
                try dimension(v)
            else
                max_context,
            .hc_count = try dimension(try required(text, "hc_count")),
            .hc_lowrank = try dimension(try required(text, "hc_lowrank")),
            .rms_norm_eps = if (text.get("rms_norm_eps")) |v| try positiveFloat(v) else 1e-6,
            .eos_token_id = eos_ids[0],
            .eos_token_ids = eos_ids,
            .bos_token_id = try optionalToken(text.get("bos_token_id") orelse root.get("bos_token_id"), vocab_size),
            .pad_token_id = try optionalToken(text.get("pad_token_id") orelse root.get("pad_token_id"), vocab_size),
            .tie_word_embeddings = try boolDefault(text.get("tie_word_embeddings") orelse root.get("tie_word_embeddings"), false),
            .attention_bias = try boolDefault(text.get("attention_bias"), false),
            .linear_num_key_heads = try dimension(try required(text, "linear_num_key_heads")),
            .linear_num_value_heads = try dimension(try required(text, "linear_num_value_heads")),
            .linear_key_head_dim = try dimension(try required(text, "linear_key_head_dim")),
            .linear_value_head_dim = try dimension(try required(text, "linear_value_head_dim")),
            .linear_conv_kernel_dim = try dimension(try required(text, "linear_conv_kernel_dim")),
            .num_attention_heads = try dimension(try required(text, "num_attention_heads")),
            .num_key_value_heads = try dimension(try required(text, "num_key_value_heads")),
            .head_dim = try dimension(try required(text, "head_dim")),
            .partial_rotary_factor = if (rope.get("partial_rotary_factor") orelse text.get("partial_rotary_factor")) |v| try float(v) else 0.25,
            .rope_theta = if (rope.get("rope_theta") orelse text.get("rope_theta")) |v| try positiveFloat(v) else 10_000_000,
            .mrope_interleaved = try boolDefault(rope.get("mrope_interleaved"), true),
            .mrope_section = if (rope.get("mrope_section")) |v| try mropeSection(v) else .{ 11, 11, 10 },
            .num_experts = try dimension(try required(text, "num_experts")),
            .num_experts_per_tok = try dimension(try required(text, "num_experts_per_tok")),
            .moe_intermediate_size = try dimension(try required(text, "moe_intermediate_size")),
            .shared_expert_intermediate_size = try dimension(try required(text, "shared_expert_intermediate_size")),
            .norm_topk_prob = try boolDefault(text.get("norm_topk_prob"), true),
            .ple_layer_index = ple_index,
            .ngram_size = ngram_size,
            .heads_per_ngram = heads_per_ngram,
            .ngram_vocab_size_base = try dimDefault(text, "ngram_vocab_size_base", 10_000_000),
            .ple_row_dim = ple_row_dim,
            .ple_conv_kernel_size = try dimDefault(text, "ple_conv_kernel_size", 4),
            .ple_embed_dim = ple_embed_dim,
            .vision_config = if (root.get("vision_config")) |v| try VisionConfig.parse(v) else null,
            .vision_start_token_id = try optionalToken(root.get("vision_start_token_id") orelse text.get("vision_start_token_id"), vocab_size),
            .vision_end_token_id = try optionalToken(root.get("vision_end_token_id") orelse text.get("vision_end_token_id"), vocab_size),
            .image_token_id = try optionalToken(root.get("image_token_id") orelse text.get("image_token_id"), vocab_size),
            .video_token_id = try optionalToken(root.get("video_token_id") orelse text.get("video_token_id"), vocab_size),
        };
        try config.validate();
        config.arena = arena;
        return config;
    }

    fn validate(self: *const Config) !void {
        if (self.linear_num_value_heads % self.linear_num_key_heads != 0 or
            self.num_attention_heads % self.num_key_value_heads != 0) return error.InvalidGroupedHeads;
        if (self.num_experts_per_tok > self.num_experts) return error.InvalidExpertTopK;
        if (self.vision_config) |v| {
            if (v.out_hidden_size != self.hidden_size) return error.InvalidVisionDimensions;
        }
        if (self.partial_rotary_factor < 0 or self.partial_rotary_factor > 1) return error.InvalidRotaryDimension;
        const rotary = self.rotaryDim();
        if (rotary % 2 != 0) return error.InvalidRotaryDimension;
        if (!self.mrope_interleaved and (try add(try add(self.mrope_section[0], self.mrope_section[1]), self.mrope_section[2])) != rotary / 2) {
            return error.InvalidMropeSection;
        }
        if (self.ple_layer_index != null and self.ngram_vocab_size_base < 2) return error.InvalidPleDimensions;

        // Guarantee that runtime shape helpers on a parsed Config cannot overflow.
        _ = try mul(self.hidden_size, self.hc_count);
        _ = try add(try mul(2, try mul(self.linear_key_head_dim, self.linear_num_key_heads)), try mul(self.linear_value_head_dim, self.linear_num_value_heads));
        _ = try mul(2, try mul(self.head_dim, self.num_attention_heads));
        _ = try mul(self.head_dim, self.num_key_value_heads);
        _ = try mul(2, self.moe_intermediate_size);
    }

    pub fn hcWidth(self: *const Config) usize {
        return self.hidden_size * self.hc_count;
    }
    pub fn linearKeyWidth(self: *const Config) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }
    pub fn linearValueWidth(self: *const Config) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }
    pub fn linearQkvWidth(self: *const Config) usize {
        return 2 * self.linearKeyWidth() + self.linearValueWidth();
    }
    pub fn queryWidth(self: *const Config) usize {
        return self.num_attention_heads * self.head_dim;
    }
    pub fn queryGateWidth(self: *const Config) usize {
        return 2 * self.queryWidth();
    }
    pub fn kvWidth(self: *const Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }
    pub fn rotaryDim(self: *const Config) usize {
        return @intFromFloat(@as(f64, @floatFromInt(self.head_dim)) * self.partial_rotary_factor);
    }
    pub fn expertGateUpWidth(self: *const Config) usize {
        return 2 * self.moe_intermediate_size;
    }
};

pub const QuantizationConfig = struct {
    pub const Method = enum { exl3 };
    pub const Codebook = enum { mul1 };
    pub const mul1_multiplier: u32 = 0x83DCD12D;

    pub const DenseStats = struct {
        dense_gb: f64,
        n_quant: usize,
        n_bf16: usize,
        mean_sqnr_db: f64,
    };
    pub const TensorStorage = struct {
        bits_per_weight: ?f64,
    };

    arena: std.heap.ArenaAllocator,
    quant_method: Method,
    codebook: Codebook,
    model_name: ?[]const u8,
    schedule: ?[]const u8,
    dense_bpw: ?f64,
    routed_avg_bpw: ?f64,
    ldlq_gate_up: ?bool,
    ldlq_down: ?bool,
    /// Complete quantization measurements, absent for reuse-only manifests.
    dense_stats: ?DenseStats,
    routed_total_gb: ?f64,
    ple_hple: ?[]const u8,
    vision_safetensors: ?[]const u8,
    head_bits: ?f64,
    tensor_storage: std.StringHashMapUnmanaged(TensorStorage),

    /// Open an explicit quantization_config.json path.
    pub fn open(allocator: Allocator, path: []const u8) !QuantizationConfig {
        return openJson(QuantizationConfig, allocator, path);
    }

    /// Open <directory>/quantization_config.json.
    pub fn load(allocator: Allocator, directory: []const u8) !QuantizationConfig {
        return loadJson(QuantizationConfig, allocator, directory, "quantization_config.json");
    }

    pub fn deinit(self: *QuantizationConfig) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn parse(allocator: Allocator, bytes: []const u8) !QuantizationConfig {
        const parsed = try parseJson(allocator, bytes);
        defer parsed.deinit();
        const root = try object(parsed.value);
        if (!eql(try string(try required(root, "quant_method")), "exl3")) return error.UnsupportedQuantizationMethod;
        if (root.get("codebook")) |v| {
            if (!eql(try string(v), "mul1")) return error.UnsupportedCodebook;
        }
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const dense_stats = if (root.get("dense_stats")) |v| try parseDenseStats(v) else null;
        var tensor_storage: std.StringHashMapUnmanaged(TensorStorage) = .empty;
        if (root.get("tensor_storage")) |storage| {
            const items = try object(storage);
            var entries = items.iterator();
            while (entries.next()) |entry| {
                const obj = try object(entry.value_ptr.*);
                if (obj.get("quant_format")) |v| {
                    if (!eql(try string(v), "exl3")) return error.UnsupportedQuantizationMethod;
                }
                if (obj.get("mul1_multiplier")) |v| {
                    if (try uint(v) != mul1_multiplier) return error.UnsupportedCodebook;
                }
                try tensor_storage.put(a, try a.dupe(u8, entry.key_ptr.*), .{
                    .bits_per_weight = try optionalPositiveFloat(obj, "bits_per_weight"),
                });
            }
        }
        var result: QuantizationConfig = .{
            .arena = undefined,
            .quant_method = .exl3,
            .codebook = .mul1,
            .model_name = try optionalString(a, root, "model_name"),
            .schedule = try optionalString(a, root, "schedule"),
            .dense_bpw = try optionalPositiveFloat(root, "dense_bpw"),
            .routed_avg_bpw = try optionalPositiveFloat(root, "routed_avg_bpw"),
            .ldlq_gate_up = if (root.get("ldlq_gate_up")) |v| try boolean(v) else null,
            .ldlq_down = if (root.get("ldlq_down")) |v| try boolean(v) else null,
            .dense_stats = dense_stats,
            .routed_total_gb = if (root.get("routed_total_gb")) |v| try nonNegativeFloat(v) else null,
            .ple_hple = try optionalFilename(a, root, "ple_hple", ".hple"),
            .vision_safetensors = try optionalFilename(a, root, "vision_safetensors", ".safetensors"),
            .head_bits = try optionalPositiveFloat(root, "head_bits"),
            .tensor_storage = tensor_storage,
        };
        result.arena = arena;
        return result;
    }

    fn parseDenseStats(value: Value) !?DenseStats {
        const stats = try object(value);
        const dense_gb = try nonNegativeFloat(try required(stats, "dense_gb"));
        if (stats.get("reused_from")) |v| {
            // Export-time provenance only, not a path to resolve or open.
            const source = try string(v);
            if (source.len == 0 or std.mem.indexOfScalar(u8, source, 0) != null) return error.InvalidDenseProvenance;
            if (stats.get("n_quant") == null and stats.get("n_bf16") == null and stats.get("mean_sqnr_db") == null) {
                return null;
            }
        }
        return .{
            .dense_gb = dense_gb,
            .n_quant = try uint(try required(stats, "n_quant")),
            .n_bf16 = try uint(try required(stats, "n_bf16")),
            .mean_sqnr_db = try float(try required(stats, "mean_sqnr_db")),
        };
    }
};

pub const Qwen4Config = Config;

fn openJson(comptime T: type, allocator: Allocator, path: []const u8) !T {
    const source = try safetensors.RegularFile.open(allocator, path);
    defer source.close();
    if (source.size > max_config_len) return error.ConfigTooLarge;
    const mapping = try source.map();
    defer safetensors.RegularFile.unmap(mapping);
    return T.parse(allocator, mapping);
}

fn loadJson(comptime T: type, allocator: Allocator, directory: []const u8, filename: []const u8) !T {
    const path = try std.Io.Dir.path.join(allocator, &.{ directory, filename });
    defer allocator.free(path);
    return T.open(allocator, path);
}

fn parseJson(allocator: Allocator, bytes: []const u8) !std.json.Parsed(Value) {
    if (bytes.len > max_config_len) return error.ConfigTooLarge;
    return std.json.parseFromSlice(Value, allocator, bytes, .{ .parse_numbers = false });
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}
fn object(v: Value) !Object {
    return if (v == .object) v.object else error.ExpectedObject;
}
fn array(v: Value) ![]const Value {
    return if (v == .array) v.array.items else error.ExpectedArray;
}
fn string(v: Value) ![]const u8 {
    return if (v == .string) v.string else error.ExpectedString;
}
fn boolean(v: Value) !bool {
    return if (v == .bool) v.bool else error.ExpectedBoolean;
}
fn boolDefault(v: ?Value, default: bool) !bool {
    return if (v) |field| boolean(field) else default;
}
fn required(obj: Object, key: []const u8) !Value {
    return obj.get(key) orelse error.MissingField;
}
fn uint(v: Value) !usize {
    if (v != .number_string or v.number_string[0] == '-') return error.ExpectedUnsignedInteger;
    return std.fmt.parseInt(usize, v.number_string, 10) catch return error.ExpectedUnsignedInteger;
}
fn dimension(v: Value) !usize {
    const dim = try uint(v);
    if (dim == 0 or dim > std.math.maxInt(i32)) return error.InvalidDimension;
    return dim;
}
fn dimDefault(obj: Object, key: []const u8, default: usize) !usize {
    return if (obj.get(key)) |v| dimension(v) else default;
}
fn float(v: Value) !f64 {
    if (v != .number_string) return error.ExpectedNumber;
    const result = std.fmt.parseFloat(f64, v.number_string) catch return error.ExpectedNumber;
    if (!std.math.isFinite(result)) return error.InvalidNumber;
    return result;
}
fn nonNegativeFloat(v: Value) !f64 {
    const result = try float(v);
    if (result < 0) return error.InvalidNumber;
    return result;
}
fn positiveFloat(v: Value) !f64 {
    const result = try float(v);
    if (result <= 0) return error.InvalidNumber;
    return result;
}
fn optionalPositiveFloat(obj: Object, key: []const u8) !?f64 {
    return if (obj.get(key)) |v| try positiveFloat(v) else null;
}
fn optionalString(a: Allocator, obj: Object, key: []const u8) !?[]const u8 {
    return if (obj.get(key)) |v| try a.dupe(u8, try string(v)) else null;
}
fn optionalFilename(a: Allocator, obj: Object, key: []const u8, extension: []const u8) !?[]const u8 {
    const raw = obj.get(key) orelse return null;
    const name = try string(raw);
    if (name.len <= extension.len or !std.mem.endsWith(u8, name, extension) or
        std.mem.indexOfAny(u8, name, "\x00/\\") != null) return error.InvalidAssetFilename;
    return try a.dupe(u8, name);
}
fn optionalToken(v: ?Value, vocab_size: usize) !?usize {
    const value = v orelse return null;
    if (value == .null) return null;
    const id = try uint(value);
    if (id >= vocab_size) return error.InvalidTokenId;
    return id;
}
fn parseEos(a: Allocator, v: ?Value, vocab_size: usize) ![]const usize {
    const ids = if (v) |value| blk: {
        if (value == .array) {
            if (value.array.items.len == 0) return error.InvalidTokenId;
            const result = try a.alloc(usize, value.array.items.len);
            for (value.array.items, result) |id, *out| out.* = try uint(id);
            break :blk result;
        }
        break :blk try a.dupe(usize, &.{try uint(value)});
    } else try a.dupe(usize, &.{248044});
    for (ids) |id| if (id >= vocab_size) return error.InvalidTokenId;
    return ids;
}
fn pleLayer(v: ?Value, n_layers: usize) !?usize {
    const value = v orelse return if (n_layers >= 2) 1 else null;
    const list = try array(value);
    if (list.len == 0) return null;
    if (list.len > 1) return error.UnsupportedMultiplePleLayers;
    const id = try uint(list[0]);
    if (id == 0 or id > n_layers) return error.InvalidPleLayer;
    return id - 1;
}
fn mropeSection(v: Value) ![3]usize {
    const values = try array(v);
    if (values.len != 3) return error.InvalidMropeSection;
    var result: [3]usize = undefined;
    for (&result, values) |*out, value| {
        out.* = try uint(value);
        if (out.* > std.math.maxInt(i32) / 3) return error.InvalidMropeSection;
    }
    return result;
}
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.DimensionOverflow;
}
fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch return error.DimensionOverflow;
}

const testing = std.testing;
const text_fixture =
    \\{"vocab_size":64,"hidden_size":16,"num_hidden_layers":2,
    \\"layer_types":["linear_attention","full_attention"],
    \\"eos_token_id":[2,3],"hc_count":4,"hc_lowrank":8,"pad_token_id":null,
    \\"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,
    \\"linear_value_head_dim":6,"linear_conv_kernel_dim":4,"num_attention_heads":4,
    \\"num_key_value_heads":2,"head_dim":16,"num_experts":8,"num_experts_per_tok":2,
    \\"moe_intermediate_size":6,"shared_expert_intermediate_size":12,
;

test "config parses valid flattened and nested Qwen4, deriving stage widths and PLE index" {
    const tail =
        \\"max_position_embeddings":128,"ple_layer_ids":[2],"rope_theta":123,"rope_parameters":{"rope_theta":456,
        \\"partial_rotary_factor":0.5,"mrope_interleaved":false,"mrope_section":[2,1,1]}}
    ;
    var flat = try Config.parse(testing.allocator, text_fixture ++ tail);
    defer flat.deinit();
    var nested = try Config.parse(testing.allocator, "{\"model_type\":\"qwen4_moe\",\"max_position_embeddings\":262144,\"image_token_id\":63,\"text_config\":" ++ text_fixture ++ tail ++ "}");
    defer nested.deinit();
    try testing.expectEqualSlices(LayerType, &.{ .linear_attention, .full_attention }, nested.layer_types);
    try testing.expectEqual(flat.rope_theta, nested.rope_theta);
    try testing.expectEqual(456, nested.rope_theta);
    try testing.expectEqualSlices(usize, &.{ 2, 3 }, nested.eos_token_ids);
    try testing.expectEqual(2, nested.eos_token_id);
    try testing.expectEqual(63, nested.image_token_id.?);
    try testing.expectEqual(null, nested.pad_token_id);
    try testing.expectEqual(1, nested.ple_layer_index.?);
    try testing.expectEqual(2048, nested.ple_embed_dim);
    try testing.expectEqual(128, flat.max_position_embeddings);
    try testing.expectEqual(128, nested.max_position_embeddings);
    try testing.expectEqual(64, nested.hcWidth());
    try testing.expectEqual(16, nested.linearKeyWidth());
    try testing.expectEqual(24, nested.linearValueWidth());
    try testing.expectEqual(56, nested.linearQkvWidth());
    try testing.expectEqual(64, nested.queryWidth());
    try testing.expectEqual(128, nested.queryGateWidth());
    try testing.expectEqual(32, nested.kvWidth());
    try testing.expectEqual(8, nested.rotaryDim());
    try testing.expectEqual(12, nested.expertGateUpWidth());
}

test "Qwen4 context reads nested text first, then the root, and defaults to 1M" {
    const text = text_fixture ++ "\"ple_layer_ids\":[2]}";
    var default = try Config.parse(testing.allocator, text);
    defer default.deinit();
    try testing.expectEqual(max_context, default.max_position_embeddings);
    var nested = try Config.parse(testing.allocator, "{\"max_position_embeddings\":262144,\"text_config\":" ++ text ++ "}");
    defer nested.deinit();
    try testing.expectEqual(262144, nested.max_position_embeddings);
    try testing.expectError(error.InvalidDimension, Config.parse(testing.allocator, "{\"max_position_embeddings\":0,\"text_config\":" ++ text ++ "}"));
}

test "config rejects invalid PLE ids, geometry and duplicate keys" {
    const invalid = .{
        .{ error.InvalidPleLayer, "\"ple_layer_ids\":[0]}" },
        .{ error.InvalidPleLayer, "\"ple_layer_ids\":[3]}" },
        .{ error.UnsupportedMultiplePleLayers, "\"ple_layer_ids\":[1,2]}" },
        .{ error.InvalidPleDimensions, "\"ple_layer_ids\":[2],\"ngram_size\":1}" },
        .{ error.InvalidPleDimensions, "\"ple_embed_dim\":128}" },
        .{ error.ExpectedUnsignedInteger, "\"heads_per_ngram\":1e0}" },
        .{ error.ExpectedUnsignedInteger, "\"heads_per_ngram\":true}" },
        .{ error.InvalidDimension, "\"heads_per_ngram\":0}" },
        .{ error.InvalidRotaryDimension, "\"partial_rotary_factor\":1.25}" },
        .{ error.InvalidRotaryDimension, "\"partial_rotary_factor\":0.1875}" },
        .{ error.InvalidMropeSection, "\"rope_parameters\":{\"mrope_interleaved\":false,\"mrope_section\":[1,1,1]}}" },
        .{ error.InvalidNumber, "\"rope_theta\":1e1000}" },
        .{ error.InvalidTokenId, "\"image_token_id\":64}" },
        .{ error.DuplicateField, "\"head_dim\":16}" },
    };
    inline for (invalid) |case| try testing.expectError(case[0], Config.parse(testing.allocator, text_fixture ++ case[1]));
    var disabled = try Config.parse(testing.allocator, text_fixture ++ "\"ple_layer_ids\":[]}");
    defer disabled.deinit();
    try testing.expectEqual(null, disabled.ple_layer_index);
}

test "quantization manifest owns strings and checks EXL3 declarations" {
    const example =
        \\{"quant_method":"exl3","model_name":"test model","dense_bpw":4,"routed_avg_bpw":1.8125,
        \\ "ple_hple":"layer_1_ple_3.0bpw.hple","vision_safetensors":"vision.safetensors",
        \\ "tensor_storage":{"lm_head":{"quant_format":"exl3","bits_per_weight":5,"mul1_multiplier":2212286765}}}
    ;
    const input = try testing.allocator.dupe(u8, example);
    defer testing.allocator.free(input);
    var cfg = try QuantizationConfig.parse(testing.allocator, input);
    defer cfg.deinit();
    @memset(input, 0);
    try testing.expectEqual(QuantizationConfig.Codebook.mul1, cfg.codebook);
    try testing.expectEqualStrings("test model", cfg.model_name.?);
    try testing.expectEqualStrings("layer_1_ple_3.0bpw.hple", cfg.ple_hple.?);
    try testing.expectEqual(1.8125, cfg.routed_avg_bpw.?);
    try testing.expectEqual(5, cfg.tensor_storage.get("lm_head").?.bits_per_weight.?);
    const invalid = .{
        .{ error.UnsupportedQuantizationMethod, "{\"quant_method\":\"gptq\"}" },
        .{ error.UnsupportedCodebook, "{\"quant_method\":\"exl3\",\"codebook\":\"mul3\"}" },
        .{ error.UnsupportedCodebook, "{\"quant_method\":\"exl3\",\"tensor_storage\":{\"lm_head\":{\"mul1_multiplier\":2}}}" },
        .{ error.ExpectedBoolean, "{\"quant_method\":\"exl3\",\"ldlq_down\":1}" },
        .{ error.InvalidNumber, "{\"quant_method\":\"exl3\",\"dense_bpw\":0}" },
        .{ error.InvalidAssetFilename, "{\"quant_method\":\"exl3\",\"ple_hple\":\"../outside.hple\"}" },
        .{ error.ExpectedObject, "{\"quant_method\":\"exl3\",\"tensor_storage\":[]}" },
    };
    inline for (invalid) |case| try testing.expectError(case[0], QuantizationConfig.parse(testing.allocator, case[1]));
}

test "quantization config validates measured and reused dense stats" {
    const prefix = "{\"quant_method\":\"exl3\",\"dense_stats\": ";
    const reused = "\"reused_from\":\"/exports/source/dense.safetensors\"";
    const measured = "\"n_quant\":250,\"n_bf16\":644,\"mean_sqnr_db\":22.239";
    var reuse_only = try QuantizationConfig.parse(testing.allocator, prefix ++ "{\"dense_gb\":3.547," ++ reused ++ "}}");
    defer reuse_only.deinit();
    try testing.expectEqual(null, reuse_only.dense_stats);

    inline for (.{ "", "," ++ reused }) |suffix| {
        var complete = try QuantizationConfig.parse(testing.allocator, prefix ++ "{\"dense_gb\":3.547," ++ measured ++ suffix ++ "}}");
        defer complete.deinit();
        try testing.expectEqual(QuantizationConfig.DenseStats{
            .dense_gb = 3.547,
            .n_quant = 250,
            .n_bf16 = 644,
            .mean_sqnr_db = 22.239,
        }, complete.dense_stats.?);
    }

    const invalid = .{
        .{ error.MissingField, "{\"dense_gb\":3.547}" },
        .{ error.MissingField, "{" ++ reused ++ "}" },
        .{ error.InvalidNumber, "{\"dense_gb\":-1," ++ reused ++ "}" },
        .{ error.ExpectedString, "{\"dense_gb\":3.547,\"reused_from\":true}" },
        .{ error.InvalidDenseProvenance, "{\"dense_gb\":3.547,\"reused_from\":\"\"}" },
        .{ error.InvalidDenseProvenance, "{\"dense_gb\":3.547,\"reused_from\":\"source\\u0000/dense.safetensors\"}" },
        .{ error.MissingField, "{\"dense_gb\":3.547," ++ reused ++ ",\"n_quant\":250}" },
        .{ error.MissingField, "{\"dense_gb\":3.547," ++ reused ++ ",\"n_bf16\":644}" },
        .{ error.MissingField, "{\"dense_gb\":3.547," ++ reused ++ ",\"mean_sqnr_db\":22.239}" },
        .{ error.ExpectedUnsignedInteger, "{\"dense_gb\":3.547," ++ reused ++ ",\"n_quant\":null,\"n_bf16\":644,\"mean_sqnr_db\":22.239}" },
        .{ error.InvalidNumber, "{\"dense_gb\":3.547,\"n_quant\":250,\"n_bf16\":644,\"mean_sqnr_db\":1e1000}" },
    };
    inline for (invalid) |case| try testing.expectError(case[0], QuantizationConfig.parse(testing.allocator, prefix ++ case[1] ++ "}"));
}

test "live Qwen4 config and quantization manifest" {
    const path = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    var cfg = try Config.load(testing.allocator, path);
    defer cfg.deinit();
    var quant = try QuantizationConfig.load(testing.allocator, path);
    defer quant.deinit();
    try testing.expectEqual(40, cfg.layer_types.len);
    for (cfg.layer_types, 1..) |kind, i| {
        try testing.expectEqual(if (i % 4 == 0) LayerType.full_attention else .linear_attention, kind);
    }
    try testing.expectEqual(248320, cfg.vocab_size);
    try testing.expectEqual(8192, cfg.hcWidth());
    try testing.expectEqual(8192, cfg.linearQkvWidth());
    try testing.expectEqual(8192, cfg.queryGateWidth());
    try testing.expectEqual(512, cfg.kvWidth());
    try testing.expectEqual(64, cfg.rotaryDim());
    try testing.expectEqual(1, cfg.ple_layer_index.?);
    try testing.expectEqual(256, cfg.num_experts);
    try testing.expectEqual(27, cfg.vision_config.?.depth);
    const model_prefix = "thundron/Qwen4-35B-A3B-Megazord-";
    const tier: []const u8 = tier: {
        inline for (.{ "Nano", "Mini", "Ultra" }) |name| {
            if (eql(quant.model_name.?, model_prefix ++ name ++ "-EXL3") or
                eql(quant.model_name.?, model_prefix ++ name ++ "-Abliterated-EXL3")) break :tier name;
        }
        return error.UnexpectedTestCheckpoint;
    };
    try testing.expectEqualStrings("layer_1_ple_3.0bpw.hple", quant.ple_hple.?);
    try testing.expectEqualStrings("vision.safetensors", quant.vision_safetensors.?);
    const mini = eql(tier, "Mini");
    const ultra = eql(tier, "Ultra");
    if (mini) {
        try testing.expectEqual(null, quant.dense_stats);
    } else {
        try testing.expectEqual(250, quant.dense_stats.?.n_quant);
    }
    try testing.expectEqual(@as(f64, if (ultra) 5 else 4), quant.dense_bpw.?);
    try testing.expectEqual(@as(f64, if (ultra) 2.8125 else if (mini) 2.3125 else 1.8125), quant.routed_avg_bpw.?);

    const dense_path = try std.Io.Dir.path.join(testing.allocator, &.{ path, "dense.safetensors" });
    defer testing.allocator.free(dense_path);
    var dense = try safetensors.File.open(testing.allocator, dense_path);
    defer dense.deinit();
    const prefix = "model.language_model.layers.";
    try testing.expectEqualSlices(usize, &.{ cfg.num_experts, cfg.hidden_size }, (try dense.get(prefix ++ "0.mlp.gate.weight")).shape);
    try testing.expectEqualSlices(usize, &.{ cfg.hcWidth(), cfg.ple_embed_dim }, (try dense.get(prefix ++ "1.ple.key_proj.weight")).shape);
    const tile_rate: usize = @intFromFloat(16 * quant.dense_bpw.?);
    try testing.expectEqualSlices(usize, &.{ cfg.hidden_size / 16, cfg.linearQkvWidth() / 16, tile_rate }, (try dense.get(prefix ++ "0.linear_attn.in_proj_qkv.trellis")).shape);
    try testing.expectEqualSlices(usize, &.{ cfg.hidden_size / 16, cfg.queryGateWidth() / 16, tile_rate }, (try dense.get(prefix ++ "3.self_attn.q_proj.trellis")).shape);
}
