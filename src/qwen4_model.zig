//! Native text-weight loader for Qwen4-35B-A3B-Megazord EXL3 exports.
//! Dimensions and key templates describe this model, not arbitrary Qwen4 configs.
//! Vision, tokenizer and the external HPLE table are separate from these weights.
//!
//! Dense and routed EXL3 groups use an I16 trellis [K/16,N/16,16*bpw],
//! where K is input width and N is output width. The routed names are
//! layers.{L}.experts.{E}.{gate_up|down}.{trellis|suh|svh|out_scales}.
//! Their logical [N,K] shapes are [1024,2048] and [2048,512]. The three
//! F16 vectors are [K], [N] and [N] respectively, in mul1 codebook format.
const std = @import("std");
const metal = @import("metal.zig");
const safetensors = @import("safetensors.zig");

pub const layer_count = 40;
pub const expert_count = 256;
pub const hidden_size = 2048;
pub const vocab_size = 248320;
pub const intermediate_size = 512;
pub const hc_count = 4;
pub const hc_rank = 256;
pub const hc_width = hc_count * hidden_size;
pub const gdn_gate_count = 32;
pub const ple_layer = 1; // config's ple_layer_ids are one-based
pub const layer_prefix = "model.language_model.layers";
pub const embedding_key = "model.language_model.embed_tokens.weight";
pub const head_key = "lm_head.weight";
pub const final_hc_prefix = "model.language_model.hyper_connection_mixer";

pub const DType = safetensors.DType;
pub const HyperConnection = enum { attention, mlp };
pub const Attention = enum { gdn, qsa };

pub fn attention(layer: usize) error{InvalidLayer}!Attention {
    if (layer >= layer_count) return error.InvalidLayer;
    return if (layer % 4 == 3) .qsa else .gdn;
}

/// Both fields borrow from Model and must not be released. Dense bindings
/// are aligned; their GPU offsets may differ from tensor.offset in the file.
/// Routed offsets can be unaligned: bind the whole buffer at offset zero and
/// pass the byte offset in the EXL3 ABI.
pub const Resolved = struct {
    binding: metal.Binding,
    tensor: safetensors.Tensor,
};

pub const Packed = struct {
    binding: metal.Binding,
    dtype: DType,
    shape: []const usize,
};

/// Row-major MLX affine layout: uint32 words, least-significant code bits first
/// (6-bit codes can span words). Each group of 64 uses BF16 scale and bias;
/// reconstruction is code * scale + bias. No activation/input transform.
pub const AffineHead = struct {
    weights: Packed, // [vocab_size, hidden_size * bits / 32]
    scales: Packed, // [vocab_size, hidden_size / group_size]
    biases: Packed, // [vocab_size, hidden_size / group_size]
    bits: u8,
    group_size: usize = head_group,
};

pub const Options = struct {
    /// Null preserves the on-disk BF16 head. Only 6 and 8 are supported.
    affine_head_bits: ?u8 = null,
    /// A native metallib provides a parallel GPU quantizer. Without it use
    /// exactly the same packing algorithm on the CPU.
    quant_library: ?metal.Library = null,
};

const hc_pack_shape: []const usize = &.{ hc_rank + hc_count, hc_width };
const gdn_pack_shape: []const usize = &.{ 2 * gdn_gate_count, hidden_size };
const hc_pack_bytes = (hc_rank + hc_count) * hc_width * 2;
const gdn_pack_bytes = 2 * gdn_gate_count * hidden_size * 2;
const layer_pack_bytes = 2 * hc_pack_bytes + gdn_pack_bytes;

pub const Model = struct {
    dense: Shard,
    routed: [layer_count]Shard,
    small_packs: metal.Buffer,
    owned_affine_head: ?HeadBuffer,

    /// Open and validate all 41 text shards before allocating any Metal buffers.
    pub fn open(allocator: std.mem.Allocator, device: metal.Device, root: []const u8) !Model {
        return openWithOptions(allocator, device, root, .{});
    }

    pub fn openWithOptions(allocator: std.mem.Allocator, device: metal.Device, root: []const u8, options: Options) !Model {
        if (options.affine_head_bits) |bits|
            if (bits != 6 and bits != 8) return error.InvalidAffineHeadBits;

        var model: Model = undefined;
        model.owned_affine_head = null;
        model.dense = try Shard.open(allocator, root, "dense.safetensors", null);
        errdefer model.dense.file.deinit();
        try validateDense(&model.dense);

        var opened: usize = 0;
        errdefer for (model.routed[0..opened]) |*shard| shard.file.deinit();
        for (&model.routed, 0..) |*shard, layer| {
            var filename: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&filename, "routed_L{d:0>2}.safetensors", .{layer});
            shard.* = try Shard.open(allocator, root, name, layer);
            opened += 1;
            try validateRouted(shard, layer);
        }

        try model.dense.makeBuffer(device);
        errdefer model.dense.buffer.deinit();
        var buffered: usize = 0;
        errdefer for (model.routed[0..buffered]) |*shard| shard.buffer.deinit();
        for (&model.routed) |*shard| {
            try shard.makeBuffer(device);
            buffered += 1;
        }

        model.small_packs = try device.newBuffer(layer_count * layer_pack_bytes);
        errdefer model.small_packs.deinit();
        try model.populatePacks();
        if (options.affine_head_bits) |bits| {
            const head = try model.resolveDense(head_key);
            model.owned_affine_head = if (options.quant_library) |lib|
                .{ .buffer = try quantizeGpu(device, lib, head.binding, head_groups, bits), .bits = bits }
            else
                try HeadBuffer.init(device, head.tensor.bytes, bits);
        }
        return model;
    }

    /// Finish all GPU work using these bindings before calling deinit. Release
    /// every buffer before unmapping any file (mapBuffer may be zero-copy).
    pub fn deinit(self: *Model) void {
        if (self.owned_affine_head) |*head| head.buffer.deinit();
        self.small_packs.deinit();
        self.dense.buffer.deinit();
        for (&self.routed) |*shard| shard.buffer.deinit();
        self.dense.file.deinit();
        for (&self.routed) |*shard| shard.file.deinit();
        self.* = undefined;
    }

    pub fn resolveDense(self: *const Model, name: []const u8) !Resolved {
        return self.dense.resolve(name);
    }

    pub fn resolveLayer(self: *const Model, layer: usize, suffix: []const u8) !Resolved {
        if (layer >= layer_count) return error.InvalidLayer;
        var name: [256]u8 = undefined;
        return self.resolveDense(try std.fmt.bufPrint(&name, layer_prefix ++ ".{d}.{s}", .{ layer, suffix }));
    }

    pub fn resolveRouted(self: *const Model, layer: usize, name: []const u8) !Resolved {
        if (layer >= layer_count) return error.InvalidLayer;
        return self.routed[layer].resolve(name);
    }

    pub fn resolveExpert(self: *const Model, layer: usize, expert: usize, suffix: []const u8) !Resolved {
        if (expert >= expert_count) return error.InvalidExpert;
        var name: [256]u8 = undefined;
        return self.resolveRouted(layer, try std.fmt.bufPrint(&name, "layers.{d}.experts.{d}.{s}", .{ layer, expert, suffix }));
    }

    /// BF16 [260,8192], matching the Metal HC concatenate convention: 256
    /// input_mix_weight_down rows followed by 4 block_inject_weight rows.
    /// The final HC has no inject tensor; resolve its separate weights by name.
    pub fn hcDownInject(self: *const Model, layer: usize, block: HyperConnection) !Packed {
        if (layer >= layer_count) return error.InvalidLayer;
        return .{
            .binding = .{ .buffer = self.small_packs, .offset = hcOffset(layer, block) },
            .dtype = .bf16,
            .shape = hc_pack_shape,
        };
    }

    /// BF16 [64,2048], 32 in_proj_b rows followed by 32 in_proj_a rows.
    /// Returns NotGdnLayer for a full-attention/QSA layer.
    pub fn gdnBA(self: *const Model, layer: usize) !Packed {
        if (try attention(layer) != .gdn) return error.NotGdnLayer;
        return .{
            .binding = .{ .buffer = self.small_packs, .offset = baOffset(layer) },
            .dtype = .bf16,
            .shape = gdn_pack_shape,
        };
    }

    pub fn affineHead(self: *const Model) ?AffineHead {
        return if (self.owned_affine_head) |head| head.descriptor() else null;
    }

    fn populatePacks(self: *Model) !void {
        const bytes = self.small_packs.contents();
        if (bytes.len < layer_count * layer_pack_bytes) return error.BufferTooShort;
        for (0..layer_count) |layer| {
            inline for (.{ HyperConnection.attention, HyperConnection.mlp }) |block| {
                const stem = comptime hcStem(block);
                try self.copyPair(bytes[hcOffset(layer, block)..][0..hc_pack_bytes], layer, stem ++ ".input_mix_weight_down.weight", stem ++ ".block_inject_weight.weight");
            }
            if (try attention(layer) == .gdn)
                try self.copyPair(bytes[baOffset(layer)..][0..gdn_pack_bytes], layer, "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight");
        }
    }

    fn copyPair(self: *const Model, dest: []u8, layer: usize, first: []const u8, second: []const u8) !void {
        const a = (try self.resolveLayer(layer, first)).tensor.bytes;
        const b = (try self.resolveLayer(layer, second)).tensor.bytes;
        if (a.len + b.len != dest.len) return error.InvalidTensorShape;
        @memcpy(dest[0..a.len], a);
        @memcpy(dest[a.len..], b);
    }
};

fn hcStem(block: HyperConnection) []const u8 {
    return switch (block) {
        .attention => "attn_hyper_connection",
        .mlp => "mlp_hyper_connection",
    };
}

fn hcOffset(layer: usize, block: HyperConnection) usize {
    return layer * layer_pack_bytes + @as(usize, @backingInt(block)) * hc_pack_bytes;
}

fn baOffset(layer: usize) usize {
    return layer * layer_pack_bytes + 2 * hc_pack_bytes;
}

// Keep the existing dense binding alignment for typed Metal consumers.
const dense_alignment = 8;

const Shard = struct {
    file: safetensors.File,
    buffer: metal.Buffer,
    kind: enum { dense, routed },
    // Present only if the GPU buffer had to be repacked. The file's arena owns
    // this index, and its original offsets and CPU byte views stay unchanged.
    gpu_offsets: ?std.StringHashMapUnmanaged(usize) = null,

    fn open(allocator: std.mem.Allocator, root: []const u8, name: []const u8, layer: ?usize) !Shard {
        const path = try std.Io.Dir.path.join(allocator, &.{ root, name });
        defer allocator.free(path);
        var file = safetensors.File.open(allocator, path) catch |err| {
            std.log.err("{s}: {s}", .{ path, @errorName(err) });
            return err;
        };
        errdefer file.deinit();

        if (!std.mem.eql(u8, file.metadata("quant_method") orelse "", "exl3") or
            !std.mem.eql(u8, file.metadata("codebook") orelse "", "mul1"))
        {
            std.log.err("{s}: expected EXL3 mul1 metadata", .{path});
            return error.InvalidCheckpointMetadata;
        }
        if (layer) |expected| {
            const text = file.metadata("layer") orelse return error.InvalidCheckpointMetadata;
            const actual = std.fmt.parseInt(usize, text, 10) catch return error.InvalidCheckpointMetadata;
            if (actual != expected) {
                std.log.err("{s}: expected routed shard for layer {d}, got {d}", .{ path, expected, actual });
                return error.InvalidCheckpointMetadata;
            }
        }
        return .{ .file = file, .buffer = undefined, .kind = if (layer == null) .dense else .routed };
    }

    fn makeBuffer(self: *Shard, device: metal.Device) !void {
        // Routed kernels use raw byte offsets, including odd offsets. Dense
        // kernels also bind typed weights directly and group projections from
        // the same buffer, so keep the entire dense shard in one buffer.
        if (self.kind == .dense) {
            var tensors = self.file.tensors.valueIterator();
            while (tensors.next()) |tensor| {
                if (tensor.offset % dense_alignment != 0) {
                    return self.makeAlignedDenseBuffer(device);
                }
            }
        }
        self.buffer = try device.mapBuffer(self.file.mapping);
    }

    fn makeAlignedDenseBuffer(self: *Shard, device: metal.Device) !void {
        var offsets: std.StringHashMapUnmanaged(usize) = .empty;
        const arena = self.file.arena.allocator();
        try offsets.ensureTotalCapacity(arena, self.file.tensors.count());

        var len: usize = 0;
        var tensors = self.file.tensors.iterator();
        while (tensors.next()) |entry| {
            const padding = (0 -% len) % dense_alignment;
            const offset = try std.math.add(usize, len, padding);
            offsets.putAssumeCapacityNoClobber(entry.key_ptr.*, offset);
            len = try std.math.add(usize, offset, entry.value_ptr.bytes.len);
        }

        const buffer = try device.newBuffer(len);
        const dst = buffer.contents();
        tensors = self.file.tensors.iterator();
        while (tensors.next()) |entry| {
            const bytes = entry.value_ptr.bytes;
            @memcpy(dst[offsets.get(entry.key_ptr.*).?..][0..bytes.len], bytes);
        }
        self.buffer = buffer;
        self.gpu_offsets = offsets;
    }

    fn resolve(self: *const Shard, name: []const u8) !Resolved {
        const tensor = try self.file.get(name);
        const offset = if (self.gpu_offsets) |offsets| offsets.get(name).? else tensor.offset;
        return .{ .binding = .{ .buffer = self.buffer, .offset = offset }, .tensor = tensor };
    }

    fn require(self: *const Shard, prefix: []const u8, suffix: []const u8, expected: DType, dims: []const usize) !void {
        var storage: [256]u8 = undefined;
        const name = try std.fmt.bufPrint(&storage, "{s}{s}", .{ prefix, suffix });
        const tensor = try self.requiredTensor(name);
        if (tensor.dtype != expected or !std.mem.eql(usize, tensor.shape, dims)) {
            std.log.err("{s}: expected {s} {any}, got {s} {any}", .{ name, @tagName(expected), dims, @tagName(tensor.dtype), tensor.shape });
            return error.InvalidTensorShape;
        }
    }

    fn requiredTensor(self: *const Shard, name: []const u8) !safetensors.Tensor {
        return self.file.get(name) catch |err| {
            std.log.err("required tensor {s}: {s}", .{ name, @errorName(err) });
            return err;
        };
    }
};

fn validateHC(shard: *const Shard, prefix: []const u8, inject: bool) !void {
    try shard.require(prefix, ".hc_norm.weight", .bf16, &.{hc_width});
    try shard.require(prefix, ".input_mix_weight_down.weight", .bf16, &.{ hc_rank, hc_width });
    try shard.require(prefix, ".input_mix_weight_up.weight", .bf16, &.{ hc_width, hc_rank });
    if (inject) try shard.require(prefix, ".block_inject_weight.weight", .bf16, &.{ hc_count, hc_width });
}

fn validTrellisWords(words: usize) bool {
    // The EXL3 ABI expresses the rate in half-bit steps (8 I16 words
    // per tile per step). Kernel-specific constraints belong to the backend.
    return words >= 16 and words <= 96 and words % 8 == 0;
}

fn validateExl3(shard: *const Shard, prefix: []const u8, n: usize, k: usize) !void {
    var storage: [256]u8 = undefined;
    const name = try std.fmt.bufPrint(&storage, "{s}.trellis", .{prefix});
    const t = try shard.requiredTensor(name);
    if (t.dtype != .i16 or t.shape.len != 3 or t.shape[0] != k / 16 or t.shape[1] != n / 16 or
        !validTrellisWords(t.shape[2]))
    {
        std.log.err("{s}: invalid EXL3 trellis {s} {any} for logical [{d},{d}]", .{ name, @tagName(t.dtype), t.shape, n, k });
        return error.InvalidTensorShape;
    }
    try shard.require(prefix, ".suh", .f16, &.{k});
    try shard.require(prefix, ".svh", .f16, &.{n});
    try shard.require(prefix, ".out_scales", .f16, &.{n});
}

fn validateDense(shard: *const Shard) !void {
    const bf16: DType = .bf16;
    try shard.require(embedding_key, "", bf16, &.{ vocab_size, hidden_size });
    try shard.require(head_key, "", bf16, &.{ vocab_size, hidden_size });
    try validateHC(shard, final_hc_prefix, false);
    for (0..layer_count) |layer| {
        var name: [128]u8 = undefined;
        inline for (.{ HyperConnection.attention, HyperConnection.mlp }) |block| {
            try validateHC(shard, try std.fmt.bufPrint(&name, layer_prefix ++ ".{d}." ++ hcStem(block), .{layer}), true);
        }
        const prefix = try std.fmt.bufPrint(&name, layer_prefix ++ ".{d}", .{layer});
        try shard.require(prefix, ".mlp.gate.weight", bf16, &.{ expert_count, hidden_size });
        try shard.require(prefix, ".mlp.shared_expert_gate.weight", bf16, &.{ 1, hidden_size });
        var stem: [128]u8 = undefined;
        try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.mlp.shared_expert.gate_proj", .{prefix}), intermediate_size, hidden_size);
        try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.mlp.shared_expert.up_proj", .{prefix}), intermediate_size, hidden_size);
        try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.mlp.shared_expert.down_proj", .{prefix}), hidden_size, intermediate_size);
        switch (try attention(layer)) {
            .gdn => {
                try shard.require(prefix, ".linear_attn.in_proj_b.weight", bf16, &.{ gdn_gate_count, hidden_size });
                try shard.require(prefix, ".linear_attn.in_proj_a.weight", bf16, &.{ gdn_gate_count, hidden_size });
                try shard.require(prefix, ".linear_attn.conv1d.weight", bf16, &.{ 8192, 1, 4 });
                try shard.require(prefix, ".linear_attn.dt_bias", bf16, &.{gdn_gate_count});
                try shard.require(prefix, ".linear_attn.A_log", bf16, &.{gdn_gate_count});
                try shard.require(prefix, ".linear_attn.norm.weight", bf16, &.{128});
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.linear_attn.in_proj_qkv", .{prefix}), 8192, hidden_size);
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.linear_attn.in_proj_z", .{prefix}), 4096, hidden_size);
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.linear_attn.out_proj", .{prefix}), hidden_size, 4096);
            },
            .qsa => {
                try shard.require(prefix, ".self_attn.q_norm.weight", bf16, &.{256});
                try shard.require(prefix, ".self_attn.k_norm.weight", bf16, &.{256});
                try shard.require(prefix, ".self_attn.indexer.index_qk_proj.weight", bf16, &.{ 640, hidden_size });
                try shard.require(prefix, ".self_attn.indexer.q_layernorm.weight", bf16, &.{128});
                try shard.require(prefix, ".self_attn.indexer.k_layernorm.weight", bf16, &.{128});
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.self_attn.q_proj", .{prefix}), 8192, hidden_size);
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.self_attn.k_proj", .{prefix}), 512, hidden_size);
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.self_attn.v_proj", .{prefix}), 512, hidden_size);
                try validateExl3(shard, try std.fmt.bufPrint(&stem, "{s}.self_attn.o_proj", .{prefix}), hidden_size, 4096);
            },
        }
        if (layer == ple_layer) {
            try shard.require(prefix, ".ple.conv1d.weight", bf16, &.{ hc_width, 1, 4 });
            try shard.require(prefix, ".ple.key_proj.weight", bf16, &.{ hc_width, hidden_size });
            try shard.require(prefix, ".ple.value_proj.weight", bf16, &.{ hidden_size, hidden_size });
            try shard.require(prefix, ".ple.norm_key.weight", bf16, &.{hc_width});
            try shard.require(prefix, ".ple.norm_query.weight", bf16, &.{hc_width});
            try shard.require(prefix, ".ple.norm_conv.weight", bf16, &.{hc_width});
            try shard.require(prefix, ".ple.ple_embedding.layer_multipliers", .i64, &.{3});
            try shard.require(prefix, ".ple.ple_embedding.ngram_heads_offsets", .i64, &.{16});
            try shard.require(prefix, ".ple.ple_embedding.ngram_heads_vocab_sizes", .i64, &.{16});
        }
    }
}

fn validateRouted(shard: *const Shard, layer: usize) !void {
    for (0..expert_count) |expert| {
        var name: [96]u8 = undefined;
        try validateExl3(shard, try std.fmt.bufPrint(&name, "layers.{d}.experts.{d}.gate_up", .{ layer, expert }), 2 * intermediate_size, hidden_size);
        try validateExl3(shard, try std.fmt.bufPrint(&name, "layers.{d}.experts.{d}.down", .{ layer, expert }), hidden_size, intermediate_size);
    }
}

const head_group = 64;
const head_groups = vocab_size * (hidden_size / head_group);
const head_meta_bytes = head_groups * 2;
const head_meta_shape: []const usize = &.{ vocab_size, hidden_size / head_group };

const HeadBuffer = struct {
    buffer: metal.Buffer,
    bits: u8,

    fn init(device: metal.Device, source: []const u8, bits: u8) !HeadBuffer {
        if (source.len != vocab_size * hidden_size * 2) return error.InvalidTensorShape;
        const bytes = head_groups * (2 * @as(usize, bits)) * 4;
        const buffer = try device.newBuffer(bytes + 2 * head_meta_bytes);
        errdefer buffer.deinit();
        const dest = buffer.contents();
        if (dest.len < bytes + 2 * head_meta_bytes) return error.BufferTooShort;
        if (bits == 6) {
            try quantizeHead(6, source, dest[0..bytes], dest[bytes..][0..head_meta_bytes], dest[bytes + head_meta_bytes ..][0..head_meta_bytes]);
        } else {
            try quantizeHead(8, source, dest[0..bytes], dest[bytes..][0..head_meta_bytes], dest[bytes + head_meta_bytes ..][0..head_meta_bytes]);
        }
        return .{ .buffer = buffer, .bits = bits };
    }

    fn descriptor(self: HeadBuffer) AffineHead {
        const weights_bytes = head_groups * (2 * @as(usize, self.bits)) * 4;
        return .{
            .weights = .{
                .binding = .{ .buffer = self.buffer },
                .dtype = .u32,
                .shape = if (self.bits == 6) &.{ vocab_size, hidden_size * 6 / 32 } else &.{ vocab_size, hidden_size * 8 / 32 },
            },
            .scales = .{ .binding = .{ .buffer = self.buffer, .offset = weights_bytes }, .dtype = .bf16, .shape = head_meta_shape },
            .biases = .{ .binding = .{ .buffer = self.buffer, .offset = weights_bytes + head_meta_bytes }, .dtype = .bf16, .shape = head_meta_shape },
            .bits = self.bits,
        };
    }
};

fn quantizeGpu(device: metal.Device, library: metal.Library, input: metal.Binding, groups: u32, bits: u8) !metal.Buffer {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const pipe = try library.pipeline(device, if (bits == 6) "qwen4_quantize_head_6" else "qwen4_quantize_head_8");
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const weight_bytes = @as(usize, groups) * 8 * bits;
    const scale_bytes = @as(usize, groups) * @sizeOf(u16);
    const dest = try device.newBuffer(weight_bytes + 2 * scale_bytes);
    errdefer dest.deinit();
    const invalid = try device.newBuffer(@sizeOf(u32));
    defer invalid.deinit();
    @memset(invalid.contents(), 0);
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    enc.setPipeline(pipe);
    enc.setBuffer(0, input);
    enc.setBuffer(1, dest.binding());
    enc.setBuffer(2, .{ .buffer = dest, .offset = weight_bytes });
    enc.setBuffer(3, .{ .buffer = dest, .offset = weight_bytes + scale_bytes });
    enc.setBuffer(4, invalid.binding());
    enc.setBytes(5, std.mem.asBytes(&groups));
    enc.dispatchGroups(.{ .width = (@as(usize, groups) + 3) / 4 }, .{ .width = 128 });
    enc.end();
    _ = try cmd.submitAndWait();
    if (std.mem.readInt(u32, invalid.contents()[0..4], .little) != 0) return error.NonFiniteHeadWeight;
    return dest;
}

fn quantizeHead(comptime bits: u8, source: []const u8, weights: []u8, scales: []u8, biases: []u8) !void {
    // Keep only one converted group on the CPU stack. The destination is GPU
    // memory, with no full FP32 head or intermediate code matrix.
    for (0..source.len / (2 * head_group)) |group| {
        const x = source[group * (2 * head_group) ..][0 .. 2 * head_group];
        const w = weights[group * (8 * @as(usize, bits)) ..][0 .. 8 * bits];
        try quantizeGroup(bits, x, w, scales[group * 2 ..][0..2], biases[group * 2 ..][0..2]);
    }
}

fn quantizeGroup(comptime bits: u8, source: *const [128]u8, weights: *[8 * bits]u8, scale_bytes: *[2]u8, bias_bytes: *[2]u8) !void {
    // Match the native Python/Vulkan loader's zero-anchored affine packing.
    // Codes use the FP32 scale before its BF16 rounding.
    const levels = (1 << bits) - 1;
    var values: [head_group]f32 = undefined;
    var lo: f32 = std.math.inf(f32);
    var hi: f32 = -std.math.inf(f32);
    for (&values, 0..) |*value, col| {
        const raw = std.mem.readInt(u16, source[col * 2 ..][0..2], .little);
        value.* = @bitCast(@as(u32, raw) << 16);
        if (!std.math.isFinite(value.*)) return error.NonFiniteHeadWeight;
        lo = @min(lo, value.*);
        hi = @max(hi, value.*);
    }
    const use_min = @abs(lo) > @abs(hi);
    const bias = if (use_min) lo else hi;
    var scale = @max((hi - lo) / levels, 1e-7) * (if (use_min) @as(f32, 1) else -1);
    const zero = roundEven(bias / scale);
    if (zero != 0) scale = bias / zero;
    if (!std.math.isFinite(scale)) return error.NonFiniteHeadWeight;

    var words: [2 * bits]u32 = @splat(0);
    for (values, 0..) |value, col| {
        const code: u32 = @intFromFloat(@max(0, @min(levels, roundEven((value - bias) / scale))));
        const word = col * bits / 32;
        const shift: u5 = @intCast(col * bits % 32);
        words[word] |= code << shift;
        if (@as(usize, shift) + bits > 32) words[word + 1] |= code >> @intCast(32 - @as(usize, shift));
    }
    for (words, 0..) |word, i| std.mem.writeInt(u32, weights[i * 4 ..][0..4], word, .little);
    std.mem.writeInt(u16, scale_bytes, bf16Bits(scale), .little);
    std.mem.writeInt(u16, bias_bytes, bf16Bits(bias), .little);
}

fn roundEven(value: f32) f32 {
    const floor = @floor(value);
    const frac = value - floor;
    if (frac < 0.5) return floor;
    if (frac > 0.5) return floor + 1;
    // Only the tie case needs the parity check. Use floating point because a
    // constant large-valued group can have an anchor outside integer range.
    return if (@floor(floor * 0.5) * 2 == floor) floor else floor + 1;
}

fn bf16Bits(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

test "affine groups preserve code order, word crossings and BF16 metadata" {
    inline for (.{ 6, 8 }) |bits| {
        const levels = (1 << bits) - 1;
        var input: [128]u8 = undefined;
        var output: [8 * bits]u8 = undefined;
        var scale: [2]u8 = undefined;
        var bias: [2]u8 = undefined;
        for (0..head_group) |i| {
            const value = if (i == head_group - 1) levels else i * (if (bits == 6) @as(usize, 1) else 4);
            std.mem.writeInt(u16, input[i * 2 ..][0..2], bf16Bits(@floatFromInt(value)), .little);
        }
        try quantizeGroup(bits, &input, &output, &scale, &bias);
        try std.testing.expectEqual(bf16Bits(-1), std.mem.readInt(u16, &scale, .little));
        try std.testing.expectEqual(bf16Bits(levels), std.mem.readInt(u16, &bias, .little));
        for (0..head_group) |i| {
            const pos = i * bits;
            const byte = pos / 8;
            const shift: u4 = @intCast(pos % 8);
            const high = if (byte + 1 < output.len) @as(u16, output[byte + 1]) << 8 else 0;
            const code = ((high | output[byte]) >> shift) & levels;
            const value = if (i == head_group - 1) levels else i * (if (bits == 6) @as(usize, 1) else 4);
            try std.testing.expectEqual(levels - value, code);
        }
        std.mem.writeInt(u16, input[0..2], 0x7f80, .little); // +inf
        try std.testing.expectError(error.NonFiniteHeadWeight, quantizeGroup(bits, &input, &output, &scale, &bias));
    }
}

test "GPU affine quantizer matches the CPU packer byte for byte" {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const library = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer library.deinit();
    const groups = 1024;
    const input = try device.newBuffer(groups * 128);
    defer input.deinit();
    var prng = std.Random.DefaultPrng.init(12);
    const random = prng.random();
    const raw = std.mem.bytesAsSlice(u16, input.contents());
    for (raw, 0..) |*x, i| {
        const offset: f32 = @as(f32, @floatFromInt(i / 128 % 29)) * 0.1;
        x.* = bf16Bits(random.float(f32) * 2 - 1 + offset);
    }
    @memset(raw[0..64], 0);
    @memset(raw[64..128], bf16Bits(-0.25));
    inline for (.{ 6, 8 }) |bits| {
        const dest = try quantizeGpu(device, library, input.binding(), groups, bits);
        defer dest.deinit();
        const bytes = groups * 8 * bits;
        const meta = groups * 2;
        const expect = try std.testing.allocator.alloc(u8, bytes + 2 * meta);
        defer std.testing.allocator.free(expect);
        try quantizeHead(bits, input.contents(), expect[0..bytes], expect[bytes..][0..meta], expect[bytes + meta ..]);
        try std.testing.expectEqualSlices(u8, expect, dest.contents());
    }
    raw[17] = 0x7f80;
    try std.testing.expectError(error.NonFiniteHeadWeight, quantizeGpu(device, library, input.binding(), groups, 6));
}

test "safetensors bindings align dense weights and preserve routed byte offsets" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.Io.Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
    defer t.allocator.free(path);
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();

    const header =
        \\{"__metadata__":{"quant_method":"exl3","codebook":"mul1","layer":"0"},"head":{"dtype":"BF16","shape":[16],"data_offsets":[0,32]},"odd":{"dtype":"U8","shape":[1],"data_offsets":[32,33]},"ring":{"dtype":"I16","shape":[16],"data_offsets":[33,65]}}
    ;
    const payload = "0123456789abcdef0123456789abcdef" ++ "_" ++ "zyxwvutsrqponmlkzyxwvutsrqponmlk";
    var contents: [8 + header.len + dense_alignment + payload.len]u8 = undefined;
    // Cover both an odd header and an aligned header with an odd data offset.
    for ([_]usize{ 1, 0 }) |misalignment| {
        const len = std.mem.alignForward(usize, header.len, dense_alignment) + misalignment;
        std.mem.writeInt(u64, contents[0..8], len, .little);
        @memcpy(contents[8..][0..header.len], header);
        @memset(contents[8 + header.len .. 8 + len], ' ');
        @memcpy(contents[8 + len ..][0..payload.len], payload);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "shard", .data = contents[0 .. 8 + len + payload.len] });

        var dense = try Shard.open(t.allocator, path, "shard", null);
        defer dense.file.deinit();
        try dense.makeBuffer(device);
        defer dense.buffer.deinit();
        var routed = try Shard.open(t.allocator, path, "shard", 0);
        defer routed.file.deinit();
        try routed.makeBuffer(device);
        defer routed.buffer.deinit();

        const head = try dense.resolve("head");
        const dense_ring = try dense.resolve("ring");
        const routed_ring = try routed.resolve("ring");
        try t.expectEqual(8 + len, head.tensor.offset);
        try t.expectEqual(8 + len + 33, dense_ring.tensor.offset);
        try t.expectEqualStrings(payload[0..32], head.tensor.bytes);
        try t.expectEqualStrings(payload[33..], dense_ring.tensor.bytes);
        try t.expectEqual(0, head.binding.offset % dense_alignment);
        try t.expectEqual(0, dense_ring.binding.offset % dense_alignment);
        try t.expectEqual(head.binding.buffer.raw, dense_ring.binding.buffer.raw);
        try t.expectEqual(routed_ring.tensor.offset, routed_ring.binding.offset);
        try t.expect(routed.gpu_offsets == null);
        try expectGpuReads(device, dense_ring, routed_ring);
    }
}

test "safetensors EXL3 trellis words encode rates from 1 to 6 bpw" {
    for (0..105) |words| {
        const expected = switch (words) {
            16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96 => true,
            else => false,
        };
        try std.testing.expectEqual(expected, validTrellisWords(words));
    }
}

test "live Qwen4 model resolves mmap weights and exact packed rows" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var model = try Model.open(std.testing.allocator, device, root);
    defer model.deinit();
    const head = try model.resolveDense(head_key);
    try std.testing.expectEqualSlices(usize, &.{ vocab_size, hidden_size }, head.tensor.shape);
    try std.testing.expect(model.affineHead() == null);
    for (0..layer_count) |layer| {
        const tensor = try model.resolveExpert(layer, 255, "down.trellis");
        try std.testing.expectEqual(tensor.tensor.offset, tensor.binding.offset);
        const gpu_bytes = tensor.binding.buffer.contents()[tensor.binding.offset..][0..tensor.tensor.bytes.len];
        try std.testing.expectEqualSlices(u8, tensor.tensor.bytes, gpu_bytes);
    }
    const hc = try model.hcDownInject(17, .mlp);
    const down = try model.resolveLayer(17, "mlp_hyper_connection.input_mix_weight_down.weight");
    const inject = try model.resolveLayer(17, "mlp_hyper_connection.block_inject_weight.weight");
    try expectPair(hc, down, inject);
    const ba = try model.gdnBA(38);
    const b = try model.resolveLayer(38, "linear_attn.in_proj_b.weight");
    const a = try model.resolveLayer(38, "linear_attn.in_proj_a.weight");
    try expectPair(ba, b, a);
    try std.testing.expectError(error.NotGdnLayer, model.gdnBA(39));
    try std.testing.expectError(error.InvalidLayer, model.resolveRouted(layer_count, "unused"));
    try std.testing.expectError(error.InvalidExpert, model.resolveExpert(0, expert_count, "down.suh"));
    try std.testing.expectError(error.TensorNotFound, model.resolveRouted(39, "layers.38.experts.0.down.trellis"));

    const routed = try model.resolveExpert(39, 255, "down.trellis");
    try std.testing.expectEqual(routed.tensor.offset, routed.binding.offset);
    try std.testing.expectEqual(0, head.binding.offset % dense_alignment);
    try expectGpuReads(device, head, routed);
}

fn expectPair(pack: Packed, first: Resolved, second: Resolved) !void {
    const a = first.tensor.bytes;
    const b = second.tensor.bytes;
    const bytes = pack.binding.buffer.contents()[pack.binding.offset..];
    try std.testing.expectEqualSlices(u8, a, bytes[0..a.len]);
    try std.testing.expectEqualSlices(u8, b, bytes[a.len..][0..b.len]);
}

fn expectGpuReads(device: metal.Device, dense: Resolved, routed: Resolved) !void {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const library = try device.compileLibrary(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void read_two(device const ushort *a [[buffer(0)]], device const uchar *b [[buffer(1)]],
        \\                     device ushort *out [[buffer(2)]], constant uint& off [[buffer(3)]],
        \\                     uint t [[thread_position_in_grid]]) {
        \\    out[t] = a[t];
        \\    out[t + 16] = ushort(b[off + t*2]) | (ushort(b[off + t*2 + 1]) << 8);
        \\}
    );
    defer library.deinit();
    const pipe = try library.pipeline(device, "read_two");
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const out = try device.newBuffer(64);
    defer out.deinit();
    const cmd = try queue.commandBuffer();
    const enc = try cmd.encoder();
    enc.setPipeline(pipe);
    enc.setBuffer(0, dense.binding);
    enc.setBuffer(1, routed.binding.buffer.binding());
    enc.setBuffer(2, .{ .buffer = out });
    enc.setBytes(3, std.mem.asBytes(&@as(u32, @intCast(routed.binding.offset))));
    enc.dispatchThreads(.{ .width = 16 }, .{ .width = 16 });
    enc.end();
    _ = try cmd.submitAndWait();
    try std.testing.expectEqualSlices(u8, dense.tensor.bytes[0..32], out.contents()[0..32]);
    try std.testing.expectEqualSlices(u8, routed.tensor.bytes[0..32], out.contents()[32..64]);
}
