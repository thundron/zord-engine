//! Checked Flash-1214 text-target adapter. Tensor keys, not filenames, bind
//! weights to the scalar Graph. A bare upstream FP8/FP4 checkpoint is not a
//! native-BF16/MixedBit-EXL3 export. Vision and DSpark are not executed here.
const std = @import("std");
const builtin = @import("builtin");
const checkpoint = @import("deepseek_checkpoint.zig");
const config = @import("deepseek_config.zig");
const engram = @import("deepseek_engram.zig");
const forward = @import("deepseek_forward.zig");
const hc = @import("deepseek_hc.zig");
const math = @import("deepseek_math.zig");
const safetensors = @import("safetensors.zig");
const dspark = @import("deepseek_dspark.zig");
const draft = @import("deepseek_draft.zig");
const Allocator = std.mem.Allocator;
const Dir = std.Io.Dir;
const Checkpoint = checkpoint.Checkpoint;
const Config = forward.Config;
const Linear = forward.Linear;
const Rows = forward.Rows;
const EXL3Weight = checkpoint.EXL3Weight;

pub const Model = struct {
    graph: forward.Graph,
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    parsed: Config.Parsed,
    inventory: Checkpoint,
    tables: []?HpleRows,

    /// `root` is one export inventory: all top-level .safetensors are indexed
    /// together. An optional weight_map must match the files. A text target
    /// does not require the optional vision or draft shards. A missing head
    /// (e.g. public fbdf0d0) is rejected before looking for the Engram files.
    ///
    /// Engram requires `root/engram-token-map.u32` (canonical Flash-1214
    /// packed LE tokenizer remap; callers must supply that tokenizer's IDs)
    /// and one `engram_L{layer:0>2}_*.hple` per layer from the packer.
    /// `hple_path` is their directory (default `root`).
    /// With no override, an embedded BF16 table of the exact shape may be used.
    ///
    /// All Graphs/States/borrowed views must be released before close. Do not
    /// modify mapped shards or table files. The graph exposes scalar and
    /// device-readable views of the same validated tensor payloads.
    pub fn open(io: std.Io, allocator: Allocator, root: []const u8, hple_path: ?[]const u8) !*Model {
        const self = try allocator.create(Model);
        errdefer allocator.destroy(self);
        self.allocator = allocator;
        self.arena = std.heap.ArenaAllocator.init(allocator);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();

        const cfg_path = try Dir.path.join(allocator, &.{ root, "config.json" });
        defer allocator.free(cfg_path);
        const json = try readRegular(io, allocator, cfg_path, config.max_config_bytes);
        defer allocator.free(json);
        self.parsed = try Config.parse(allocator, json);
        errdefer self.parsed.deinit();
        const c = self.parsed.value;
        if (c.engram == null and hple_path != null) return error.UnexpectedEngramPath;

        self.inventory = try openInventory(io, allocator, root);
        errdefer self.inventory.deinit();
        const b: Builder = .{ .a = a, .cp = &self.inventory };
        const head = b.projection("head", c.vocab_size, c.hidden_size, true) catch |err| switch (err) {
            error.TensorNotFound => {
                if (try b.hasPacked("head") or self.inventory.find("head.bias") != null)
                    return error.IncompleteTargetHead;
                return error.MissingTargetHead;
            },
            else => return err,
        };
        const embed = try checkpoint.targetEmbedding(b.cp, c.vocab_size, c.hidden_size);
        const norm = try b.namedFloats("norm.weight", .bf16, &.{c.hidden_size});
        const layers = try a.alloc(forward.LayerWeights, c.num_hidden_layers);
        for (layers, 0..) |*layer, id| layer.* = try b.layer(c, id);

        self.tables = try a.alloc(?HpleRows, if (c.engram) |e| e.layer_ids.len else 0);
        @memset(self.tables, null);
        errdefer self.closeTables();
        const token_map = if (c.engram) |ec| blk: {
            try checkEngramProfile(c.vocab_size, ec);
            const map = try loadTokenMap(io, a, root, c.vocab_size);
            for (ec.layer_ids, ec.num_embeddings, self.tables) |id, rows, *slot| {
                var prefix_buf: [64]u8 = undefined;
                const prefix = try std.fmt.bufPrint(&prefix_buf, "layers.{d}.engram", .{id});
                const wkv = try b.line(try key(prefix, "wkv"), (config.streams + 1) * c.hidden_size, ec.width());
                const shape = [_]usize{ config.streams, c.hidden_size };
                const qw = try b.floats(try key(prefix, "q_weight"), .bf16, &shape);
                const kw = try b.floats(try key(prefix, "k_weight"), .bf16, &shape);
                const embed_key = try key(prefix, "embed.weight");
                const native = if (hple_path == null) b.cp.find(embed_key.slice()) else null;
                const table: Rows = if (native) |v| bftable: {
                    if (v.tensor.dtype != .bf16) return error.UnsupportedNativeEngramTable;
                    if (b.cp.find((try key(prefix, "embed.scale")).slice()) != null) return error.UnsupportedNativeProjectionScale;
                    try v.check(.bf16, &.{ rows, ec.head_dim });
                    break :bftable .{ .rows = rows, .cols = ec.head_dim, .storage = .{ .bf16_le = v.tensor.bytes } };
                } else external: {
                    slot.* = try HpleRows.openLayer(io, allocator, hple_path orelse root, id, rows, ec.head_dim);
                    break :external (&slot.*.?).view();
                };
                layers[id].engram = .{
                    .multipliers = engram.flash1214Multipliers(id).?, // exact profile checked above
                    .table = table,
                    .wkv = wkv,
                    .q_weight = qw,
                    .k_weight = kw,
                };
            }
            break :blk map;
        } else &.{};

        self.graph = try forward.Graph.init(c, .{
            .embed = .{ .rows = c.vocab_size, .cols = c.hidden_size, .storage = .{ .bf16_le = embed.view.tensor.bytes } },
            .layers = layers,
            .norm = norm,
            .head = head,
            .engram_token_map = token_map,
        });
        return self;
    }

    /// Bind the native or EXL3 MTP export. Raw upstream FP8/FP4 stages
    /// remain unsupported (the main feature projection may be native FP8).
    pub fn loadDraft(self: *Model, io: std.Io, root: []const u8) !draft.Weights {
        const path = try Dir.path.join(self.allocator, &.{ root, "config.json" });
        defer self.allocator.free(path);
        const json = try readRegular(io, self.allocator, path, config.max_config_bytes);
        defer self.allocator.free(json);
        var parsed = try dspark.HeadConfig.parse(self.allocator, json);
        defer parsed.deinit();
        var head_cfg = parsed.value;
        const a = self.arena.allocator();
        head_cfg.taps.layer_ids = try a.dupe(usize, head_cfg.taps.layer_ids);
        const head = try dspark.HeadWeights.fromCheckpoint(&self.inventory, head_cfg);
        var geometry = self.graph.config;
        geometry.n_routed_experts = head_cfg.routed_experts;
        geometry.num_experts_per_tok = head_cfg.expert_top_k;
        const b: Builder = .{ .a = a, .cp = &self.inventory };
        const stages = try a.alloc(draft.StageWeights, head_cfg.stages);
        for (stages, 0..) |*stage, i| {
            var name: [32]u8 = undefined;
            const p = try std.fmt.bufPrint(&name, "mtp.{d}", .{i});
            const w = try b.layerWithName(geometry, p, null);
            stage.* = .{ .attn_hc = w.attn_hc, .ffn_hc = w.ffn_hc, .attn_norm = w.attn_norm, .ffn_norm = w.ffn_norm, .attention = w.attention, .moe = w.moe };
        }
        const vocabulary: dspark.VocabularyProjection = if (self.inventory.find("head.weight")) |view|
            .{ .native = try view.floats(&.{ head_cfg.vocab, geometry.hidden_size }) }
        else
            .{ .exl3 = try checkpoint.targetHead(&self.inventory, head_cfg.vocab, geometry.hidden_size) };
        return .{
            .head = head,
            .stages = stages,
            .shared_embedding = try checkpoint.targetEmbedding(&self.inventory, head_cfg.vocab, geometry.hidden_size),
            .shared_head = vocabulary,
            .project = .{ .context = self, .run = projectDraft },
        };
    }

    fn projectDraft(_: *anyopaque, weight: EXL3Weight, input: []const f32, output: []f32) !void {
        const matrix = try ScalarProjection.init(weight);
        matrix.linear().project(input, output);
    }

    pub fn close(self: *Model) void {
        self.closeTables();
        self.inventory.deinit();
        self.parsed.deinit();
        self.arena.deinit();
        self.allocator.destroy(self);
    }

    fn closeTables(self: *Model) void {
        for (self.tables) |*slot| if (slot.*) |*table| table.close();
    }
};

fn openInventory(io: std.Io, gpa: Allocator, root: []const u8) !Checkpoint {
    var dir = try Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    var temp = std.heap.ArenaAllocator.init(gpa);
    defer temp.deinit();
    const a = temp.allocator();
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (names.items.len >= checkpoint.max_shards) return error.TooManyShards;
        try names.append(a, try a.dupe(u8, entry.name));
    }
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    var cp = try Checkpoint.openFiles(gpa, root, names.items);
    errdefer cp.deinit();
    const path = try Dir.path.join(a, &.{ root, checkpoint.index_name });
    const index = safetensors.RegularFile.open(gpa, path) catch |err| switch (err) {
        error.FileNotFound => return cp,
        else => return err,
    };
    defer index.close();
    if (index.size == 0 or index.size > checkpoint.max_index_bytes) return error.InvalidWeightIndex;
    const raw = try index.map();
    defer safetensors.RegularFile.unmap(raw);
    try cp.validateIndex(gpa, raw);
    return cp;
}

// Own the temporary bytes by value: never return a slice into the formatter's stack.
const Key = struct {
    bytes: [256]u8,
    len: usize,

    fn slice(self: *const Key) []const u8 {
        return self.bytes[0..self.len];
    }

    fn child(self: *const Key, suffix: []const u8) !Key {
        return key(self.slice(), suffix);
    }
};

fn key(prefix: []const u8, suffix: []const u8) !Key {
    var out: Key = undefined;
    out.len = (try std.fmt.bufPrint(&out.bytes, "{s}.{s}", .{ prefix, suffix })).len;
    return out;
}

const Builder = struct {
    a: Allocator,
    cp: *const Checkpoint,

    fn floats(self: Builder, name: Key, dtype: checkpoint.DType, shape: []const usize) ![]const f32 {
        return self.namedFloats(name.slice(), dtype, shape);
    }

    fn namedFloats(self: Builder, name: []const u8, dtype: checkpoint.DType, shape: []const usize) ![]const f32 {
        const t = try self.cp.native(name, dtype, shape);
        const bytes = t.tensor.bytes;
        if (dtype == .f32 and builtin.cpu.arch.endian() == .little and std.mem.isAligned(@intFromPtr(bytes.ptr), @alignOf(f32))) {
            return std.mem.bytesAsSlice(f32, @as([]align(@alignOf(f32)) const u8, @alignCast(bytes)));
        }
        const f = try t.floats(shape);
        const dst = try self.a.alloc(f32, f.len());
        for (dst, 0..) |*v, i| v.* = f.at(i);
        return dst;
    }

    fn bfLinear(self: Builder, name: Key, n: usize, k: usize) !Linear {
        const v = try self.cp.native(name.slice(), .bf16, &.{ n, k });
        return .{ .rows = n, .cols = k, .storage = .{ .bf16_le = v.tensor.bytes } };
    }

    fn line(self: Builder, prefix: Key, n: usize, k: usize) !Linear {
        return self.projection(prefix.slice(), n, k, false);
    }

    fn hasPacked(self: Builder, prefix: []const u8) !bool {
        for ([_][]const u8{ "trellis", "mul1", "suh", "svh", "out_scales" }) |part|
            if (self.cp.find((try key(prefix, part)).slice()) != null) return true;
        return false;
    }

    fn projection(self: Builder, prefix: []const u8, n: usize, k: usize, is_head: bool) !Linear {
        const weight = try key(prefix, "weight");
        if (self.cp.find((try key(prefix, "scale")).slice()) != null) return error.UnsupportedNativeProjectionScale;
        if (self.cp.find(weight.slice()) != null) {
            if (try self.hasPacked(prefix) or self.cp.find((try key(prefix, "bias")).slice()) != null)
                return error.AmbiguousProjection;
            return self.bfLinear(weight, n, k);
        }
        const packed_weight = if (is_head) try checkpoint.targetHead(self.cp, n, k) else try self.cp.exl3Weight(prefix, k, n);
        const prepared = try self.a.create(ScalarProjection);
        prepared.* = try ScalarProjection.init(packed_weight);
        return prepared.linear();
    }

    fn mixing(self: Builder, prefix: []const u8, comptime branch: []const u8, hidden: usize) !forward.HyperConnection {
        const k = hidden * config.streams;
        return .{
            .function = Linear.dense(hc.mix_count, k, try self.floats(try key(prefix, "hc_" ++ branch ++ "_fn"), .f32, &.{ hc.mix_count, k })),
            .scale = (try self.floats(try key(prefix, "hc_" ++ branch ++ "_scale"), .f32, &.{3}))[0..3].*,
            .base = (try self.floats(try key(prefix, "hc_" ++ branch ++ "_base"), .f32, &.{hc.mix_count}))[0..hc.mix_count].*,
        };
    }

    fn outputA(self: Builder, prefix: Key, c: Config) !Linear {
        const k = c.num_attention_heads * c.head_dim / c.o_groups;
        const rank = c.o_lora_rank;
        const n = c.o_groups * rank;
        const flat = self.cp.find((try prefix.child("weight")).slice()) != null or try self.hasPacked(prefix.slice());
        const slices = try self.a.alloc(Linear, c.o_groups);
        for (slices, 0..) |*slice, group| {
            var suffix: [64]u8 = undefined;
            const part = try prefix.child(try std.fmt.bufPrint(&suffix, "slice.{d}", .{group}));
            if (flat) {
                if (self.cp.find((try part.child("weight")).slice()) != null or try self.hasPacked(part.slice()))
                    return error.AmbiguousProjection;
            } else slice.* = try self.line(part, rank, k);
        }
        if (flat) return self.line(prefix, n, k);
        const ctx = try self.a.create(GroupedProjection);
        ctx.* = .{ .groups = slices, .rank = rank };
        return .{ .rows = n, .cols = k, .storage = .{ .custom = .{ .ctx = ctx, .project = GroupedProjection.run } } };
    }

    fn expert(self: Builder, prefix: Key, c: Config) !forward.Expert {
        const h = c.hidden_size;
        const m = c.moe_intermediate_size;
        return .{
            .gate = try self.line(try prefix.child("w1"), m, h),
            .down = try self.line(try prefix.child("w2"), h, m),
            .up = try self.line(try prefix.child("w3"), m, h),
        };
    }

    fn layer(self: Builder, c: Config, id: usize) !forward.LayerWeights {
        var name_buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "layers.{d}", .{id});
        return self.layerWithName(c, name, id);
    }

    fn layerWithName(self: Builder, c: Config, name: []const u8, id: ?usize) !forward.LayerWeights {
        const attn = try key(name, "attn");
        const h = c.hidden_size;
        const q = c.q_lora_rank;
        const d = c.head_dim;
        const ix = c.index_head_dim;
        const layout = if (id) |i| c.layerLayout(i) else null;
        const attention: forward.Attention = .{
            .q_a = try self.line(try attn.child("wq_a"), q, h),
            .q_norm = try self.floats(try attn.child("q_norm.weight"), .bf16, &.{q}),
            .q_b = try self.line(try attn.child("wq_b"), c.num_attention_heads * d, q),
            .kv = try self.line(try attn.child("wkv"), d, h),
            .kv_norm = try self.floats(try attn.child("kv_norm.weight"), .bf16, &.{d}),
            .sink = try self.floats(try attn.child("attn_sink"), .f32, &.{c.num_attention_heads}),
            .o_a = try self.outputA(try attn.child("wo_a"), c),
            .o_b = try self.line(try attn.child("wo_b"), h, c.o_groups * c.o_lora_rank),
            .compressor = if (layout != null and layout.?.kv_source == id) .{
                .kv = try self.line(try attn.child("compressor.wkv"), d, h),
                .gate = if (layout.?.ratio == 2) try self.bfLinear(try attn.child("compressor.wgate.weight"), d, h) else null,
                .norm = try self.floats(try attn.child("compressor.norm.weight"), .bf16, &.{d}),
                .index_key = try self.line(try attn.child("indexer.wk"), ix, d),
                .index_norm = try self.floats(try attn.child("indexer.k_norm.weight"), .bf16, &.{ix}),
            } else null,
            .indexer = if (layout != null and layout.?.index_source == id) .{
                .q_b = try self.line(try attn.child("indexer.wq_b"), c.index_n_heads * ix, q),
                .weight = try self.bfLinear(try attn.child("indexer.weights_proj.weight"), c.index_n_heads, h),
            } else null,
        };
        const experts = try self.a.alloc(forward.Expert, c.n_routed_experts);
        for (experts, 0..) |*e, i| {
            var buf: [64]u8 = undefined;
            e.* = try self.expert(try key(name, try std.fmt.bufPrint(&buf, "ffn.experts.{d}", .{i})), c);
        }
        return .{
            .attn_hc = try self.mixing(name, "attn", h),
            .ffn_hc = try self.mixing(name, "ffn", h),
            .attn_norm = try self.floats(try key(name, "attn_norm.weight"), .bf16, &.{h}),
            .ffn_norm = try self.floats(try key(name, "ffn_norm.weight"), .bf16, &.{h}),
            .attention = attention,
            .moe = .{
                .router = try self.bfLinear(try key(name, "ffn.gate.weight"), c.n_routed_experts, h),
                .selection_bias = try self.floats(try key(name, "ffn.gate.bias"), .f32, &.{c.n_routed_experts}),
                .experts = experts,
                .shared = try self.expert(try key(name, "ffn.shared_experts"), c),
            },
        };
    }
};

const GroupedProjection = struct {
    groups: []const Linear,
    rank: usize,

    fn run(opaque_ctx: *const anyopaque, first: usize, input: []const f32, output: []f32) void {
        const self: *const GroupedProjection = @ptrCast(@alignCast(opaque_ctx));
        var row = first;
        var dest = output;
        while (dest.len != 0) {
            const within = row % self.rank;
            const len = @min(dest.len, self.rank - within);
            self.groups[row / self.rank].projectRows(within, input, dest[0..len]);
            row += len;
            dest = dest[len..];
        }
    }
};

/// Inspect loader-owned custom projections without assuming that arbitrary
/// providers of a logical Linear expose device-readable storage.
pub fn packedWeight(w: Linear) ?EXL3Weight {
    if (w.storage != .custom or w.storage.custom.project != ScalarProjection.run) return null;
    const p: *const ScalarProjection = @ptrCast(@alignCast(w.storage.custom.ctx));
    return p.w;
}

pub fn groupedWeights(w: Linear) ?[]const Linear {
    if (w.storage != .custom or w.storage.custom.project != GroupedProjection.run) return null;
    const p: *const GroupedProjection = @ptrCast(@alignCast(w.storage.custom.ctx));
    return p.groups;
}

/// Checked borrowed EXL3 matrix for CPU reference, f32 activation math with
/// exact binary16 mul1 codewords. Graph precision applies independently.
/// `init` expects a weight from Checkpoint.exl3Weight; retain its mappings
/// and keep this descriptor at a stable address when borrowing `linear()`.
/// Reads tensor-local bytes (including unaligned offsets and >4 GiB shards).
pub const ScalarProjection = struct {
    w: EXL3Weight,
    const had_width = 128;
    const max_k = 16384; // Flash-1214 DSpark input is 3 * hidden_size (15360).

    pub fn init(w: EXL3Weight) !ScalarProjection {
        if (w.k == 0 or w.k > max_k or w.k % had_width != 0 or w.n == 0 or w.n % had_width != 0)
            return error.UnsupportedProjectionShape;
        // Reconfirm the span this projector iterates. Codec, dtype, same-
        // shard and optional metadata checks are owned by Checkpoint.
        switch (w.rate_x2) {
            2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 => {},
            else => return error.UnsupportedEXL3Rate,
        }
        const tiles = try math.count(w.k / 16, w.n / 16);
        if (w.trellis.tensor.bytes.len != try math.count(tiles, @as(usize, w.rate_x2) * 16))
            return error.InvalidWeightShape;
        return .{ .w = w };
    }

    pub fn linear(self: *const ScalarProjection) Linear {
        return .{ .rows = self.w.n, .cols = self.w.k, .storage = .{ .custom = .{ .ctx = self, .project = run } } };
    }

    fn run(opaque_ctx: *const anyopaque, first: usize, input: []const f32, output: []f32) void {
        if (output.len == 0) return;
        const self: *const ScalarProjection = @ptrCast(@alignCast(opaque_ctx));
        const w = self.w;
        var scratch: [max_k]f32 = undefined;
        const x = scratch[0..w.k];
        for (x, input, 0..) |*dest, src, i| dest.* = src * w.suh.at(i);
        for (0..w.k / had_width) |b| hadamard(x[b * had_width ..][0..had_width]);

        const ring_len = @as(usize, w.rate_x2) * 16;
        const tiles_per_k = w.n / 16;
        const end = first + output.len;
        const bytes = w.trellis.tensor.bytes;
        var base = first / had_width * had_width;
        while (base < end) : (base += had_width) {
            var y: [had_width]f32 = @splat(0);
            for (0..w.k / 16) |kt| {
                const xr = x[kt * 16 ..][0..16];
                for (0..had_width / 16) |nt| {
                    const start = (kt * tiles_per_k + base / 16 + nt) * ring_len;
                    accumTile(bytes[start..][0..ring_len], w.rate_x2, xr, y[nt * 16 ..][0..16]);
                }
            }
            hadamard(&y);
            for (@max(base, first)..@min(base + had_width, end)) |i| {
                var v = y[i - base] * w.svh.at(i);
                if (w.out_scales) |s| v *= s.at(i);
                if (w.bias) |bias| v += bias.at(i);
                output[i - first] = v;
            }
        }
    }

    fn accumTile(ring: []const u8, rate_x2: u32, x: *const [16]f32, y: *[16]f32) void {
        // Low-hword-first LE u32 storage, MSB first in each logical word.
        // The last 16 bits are the first lane's wrapped history. For half
        // rates the emitted group widths alternate floor, ceil.
        var history: u16 = @truncate(std.mem.readInt(u32, ring[ring.len - 4 ..][0..4], .little));
        var bit: usize = 0;
        for (0..32) |lane| {
            const row = 2 * (lane & 3);
            const col = lane >> 2;
            for (0..8) |j| {
                const width: u5 = @intCast((rate_x2 >> 1) + (rate_x2 & j & 1));
                const byte = bit / 32 * 4;
                const word = std.mem.readInt(u32, ring[byte..][0..4], .little);
                const shift: u5 = @truncate(bit);
                var window = word << shift;
                if (@as(usize, shift) + width > 32) {
                    const next = std.mem.readInt(u32, ring[byte + 4 ..][0..4], .little);
                    window |= next >> @as(u5, @intCast(32 - @as(usize, shift)));
                }
                history = (history << @as(u4, @intCast(width))) | @as(u16, @truncate(window >> @as(u5, @intCast(32 - @as(u6, width)))));
                bit += width;
                const dest = col + j / 4 * 8;
                const src = row + (j & 1) + (j & 2) * 4;
                y[dest] = @mulAdd(f32, x[src], codebook[history], y[dest]);
            }
        }
    }

    const codebook: [1 << 16]f32 = blk: {
        @setEvalBranchQuota(1 << 21);
        var values: [1 << 16]f32 = undefined;
        for (&values, 0..) |*out, state| {
            const product = @as(u32, @intCast(state)) *% checkpoint.mul1_multiplier;
            const sum = (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + (product >> 24);
            // Exactly round ExLlama's half FMA once, with the half constants
            // 0x1eee / 0xc931 and the half bit pattern 0x6400 + sum.
            const numerator = @as(i32, @intCast(1024 + sum)) * 1774 - 1329 * 2048;
            out.* = @as(f16, @floatCast(@as(f32, @floatFromInt(numerator)) * (1.0 / 262144.0)));
        }
        break :blk values;
    };
};

fn hadamard(vec: *[128]f32) void {
    var stride: usize = 1;
    while (stride < vec.len) : (stride *= 2) {
        var base: usize = 0;
        while (base < vec.len) : (base += 2 * stride) for (0..stride) |j| {
            const a = vec[base + j];
            const b = vec[base + stride + j];
            vec[base + j] = a + b;
            vec[base + stride + j] = a - b;
        };
    }
    for (vec) |*v| v.* *= 0.08838834764831844;
}

fn checkEngramProfile(vocab_size: usize, ec: config.V41EngramConfig) !void {
    // NumPy PCG64 multipliers in the graph and the packed tokenizer map are
    // specific to this profile. Do not reuse them for another model/token map.
    if (vocab_size != 129280 or ec.compressed_vocab_size != 99092 or ec.pad_token_id != 2 or
        ec.vocab_size != 16_000_000 or ec.max_ngram_size != 4 or ec.n_heads != 8 or ec.head_dim != 256 or
        !std.mem.eql(usize, ec.layer_ids, &.{ 1, 14 }) or !std.mem.eql(usize, ec.num_embeddings, &.{ 384006168, 384016682 }))
        return error.UnsupportedEngramProfile;
}

fn readRegular(io: std.Io, a: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const source = try safetensors.RegularFile.open(a, path);
    defer source.close();
    if (source.size > max_bytes) return error.FileTooLarge;
    const data = try a.alloc(u8, source.size);
    errdefer a.free(data);
    if (try source.file.readPositionalAll(io, data, 0) != data.len) return error.TruncatedFile;
    return data;
}

fn loadTokenMap(io: std.Io, a: Allocator, root: []const u8, vocab_size: usize) ![]const u32 {
    const path = try Dir.path.join(a, &.{ root, "engram-token-map.u32" });
    defer a.free(path);
    const bytes_len = vocab_size * 4;
    const raw = readRegular(io, a, path, bytes_len) catch |err| switch (err) {
        error.FileNotFound => return error.MissingEngramTokenMap,
        error.FileTooLarge => return error.InvalidEngramTokenMap,
        else => return err,
    };
    defer a.free(raw);
    if (raw.len != bytes_len) return error.InvalidEngramTokenMap;
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(raw, &digest, .{});
    // From the stock tokenizer (c90dfa01…), with the publisher's Engram
    // token normalization and first-seen IDs, as u32 little-endian bytes.
    const canonical = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481";
    if (!std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), canonical)) return error.InvalidEngramTokenMap;
    const map = try a.alloc(u32, vocab_size);
    for (map, 0..) |*out, i| out.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    return map;
}

const FileArg = if (builtin.os.tag == .windows) usize else c_int;
// The public row-codec ABI shared with native Qwen/Engram. Do not invoke
// deepseek_engram.Hple.lookup: that type hashes with the legacy flat profile.
comptime {
    _ = @import("zord_io");
}
extern fn zord_hple_decode_rows(
    fd: FileArg,
    base: u64,
    row_bytes: usize,
    code_bytes: usize,
    n_blocks: usize,
    block_size: usize,
    bpw_code: u32,
    n_rows: u64,
    signs: [*]const f32,
    codebook: [*]const f32,
    ids: [*]const i64,
    count: usize,
    out: [*]f32,
) c_int;

/// One row-addressable HPLE0001 file for one V4.1 layer. Row IDs are already
/// hashed by Graph (bucket offsets are local to the layer); no EOS reset or
/// second hash here. File metadata checks format/layer/size, not provenance.
pub const HpleRows = struct {
    source: safetensors.RegularFile,
    format: Format,
    rows: usize,
    width: usize,
    code_bytes: usize,
    row_bytes: usize,
    base: u64,

    const family = "deepseek_v41_engram";
    const max_header = 64 * 1024;
    const block_size = 128;
    const signs = blk: {
        const positive: u128 = 0x5defba75aa0944513a4750183f52a0a3; // NumPy seed 777
        var s: [block_size]f32 = undefined;
        for (&s, 0..) |*v, i| v.* = if ((positive >> @as(u7, @intCast(i))) & 1 == 1) 1 else -1;
        break :blk s;
    };

    const Format = enum(u32) {
        b2 = 20,
        b25 = 25,
        b3 = 30,
        b4 = 40,

        fn parse(value: std.json.Value) !Format {
            const rate: f64 = switch (value) {
                .integer => |x| @floatFromInt(x),
                .float => |x| x,
                else => return error.InvalidHpleHeader,
            };
            if (rate == 2) return .b2;
            if (rate == 2.5) return .b25;
            if (rate == 3) return .b3;
            if (rate == 4) return .b4;
            return error.UnsupportedHpleBitWidth;
        }

        fn bytes(self: Format) usize {
            return switch (self) {
                .b2 => 32,
                .b25 => 43,
                .b3 => 48,
                .b4 => 64,
            };
        }

        fn centroids(self: Format) [*]const f32 {
            return switch (self) {
                .b2 => &.{ -1.5104, -0.4528, 0.4528, 1.5104 },
                .b25 => &.{ -1.8435, -1.0196, -0.3266, 0.3266, 1.0196, 1.8435 },
                .b3 => &.{ -2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519 },
                .b4 => &.{ -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326 },
            };
        }
    };

    fn openLayer(io: std.Io, a: Allocator, directory: []const u8, id: usize, rows: usize, width: usize) !HpleRows {
        const dir = Dir.cwd().openDir(io, directory, .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound => return error.MissingEngramHple,
            else => return err,
        };
        defer dir.close(io);
        var buf: [64]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "engram_L{d:0>2}_", .{id});
        var match: ?[]u8 = null;
        defer if (match) |path| a.free(path);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (!std.mem.startsWith(u8, entry.name, prefix) or !std.mem.endsWith(u8, entry.name, ".hple")) continue;
            if (match != null) return error.AmbiguousEngramHple;
            match = try Dir.path.join(a, &.{ directory, entry.name });
        }
        return open(io, a, match orelse return error.MissingEngramHple, id, rows, width);
    }

    pub fn open(io: std.Io, a: Allocator, path: []const u8, id: usize, rows: usize, width: usize) !HpleRows {
        const source = try safetensors.RegularFile.open(a, path);
        errdefer source.close();
        var first: [12]u8 = undefined;
        if (try source.file.readPositionalAll(io, &first, 0) != first.len) return error.TruncatedFile;
        if (!std.mem.eql(u8, first[0..8], "HPLE0001")) return error.InvalidHpleMagic;
        const size = std.mem.readInt(u32, first[8..12], .little);
        if (size == 0 or size > max_header) return error.InvalidHpleHeader;
        const header_end = @as(u64, first.len) + size;
        if (header_end > source.size) return error.TruncatedFile;
        const raw = try a.alloc(u8, size);
        defer a.free(raw);
        if (try source.file.readPositionalAll(io, raw, first.len) != raw.len) return error.TruncatedFile;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHpleHeader;
        const meta = parsed.value.object;
        const model = meta.get("model_family") orelse return error.InvalidHpleHeader;
        if (model != .string or !std.mem.eql(u8, model.string, family) or try field(meta, "layer_idx") != id)
            return error.WrongEngramHpleLayer;
        const format = try Format.parse(meta.get("bpw") orelse return error.InvalidHpleHeader);
        if (try field(meta, "seed") != 777) return error.UnsupportedHpleSeed;
        if (width == 0 or width % block_size != 0 or try field(meta, "block_size") != block_size)
            return error.UnsupportedHpleBlockSize;
        const blocks = width / block_size;
        const code = try std.math.mul(usize, blocks, format.bytes());
        const scale = try std.math.mul(usize, blocks, 2);
        const stride = try std.math.add(usize, code, scale);
        const base = try field(meta, "data_offset");
        if (rows == 0 or try field(meta, "dim") != width or try field(meta, "num_rows") != rows or
            try field(meta, "n_blocks") != blocks or try field(meta, "code_bytes_per_row") != code or
            try field(meta, "scale_bytes_per_row") != scale or try field(meta, "row_bytes") != stride or
            base < header_end or base % 64 != 0) return error.InvalidHpleLayout;
        const expected = try std.math.add(u64, base, try std.math.mul(u64, rows, stride));
        if (expected > std.math.maxInt(i64) or source.size > expected) return error.InvalidHpleLayout;
        if (source.size < expected) return error.TruncatedFile;
        return .{ .source = source, .format = format, .rows = rows, .width = width, .code_bytes = code, .row_bytes = stride, .base = base };
    }

    pub fn close(self: *HpleRows) void {
        self.source.close();
        self.* = undefined;
    }

    pub fn view(self: *const HpleRows) Rows {
        return .{ .rows = self.rows, .cols = self.width, .storage = .{ .custom = .{ .ctx = self, .read = read } } };
    }

    fn read(opaque_ctx: *const anyopaque, row: usize, output: []f32) !void {
        const self: *const HpleRows = @ptrCast(@alignCast(opaque_ctx));
        const file = self.source.file;
        const fd: FileArg = if (builtin.os.tag == .windows) @intFromPtr(file.handle) else file.handle;
        const ids = [_]i64{@intCast(row)};
        switch (zord_hple_decode_rows(fd, self.base, self.row_bytes, self.code_bytes, self.width / block_size, block_size, @backingInt(self.format), self.rows, &signs, self.format.centroids(), &ids, ids.len, output.ptr)) {
            0 => {},
            -1 => return error.TruncatedFile,
            -2 => return error.InvalidHpleRow,
            else => return error.HpleReadFailed,
        }
    }

    fn field(meta: std.json.ObjectMap, name: []const u8) !u64 {
        const v = meta.get(name) orelse return error.InvalidHpleHeader;
        if (v != .integer or v.integer < 0) return error.InvalidHpleHeader;
        return @intCast(v.integer);
    }
};
