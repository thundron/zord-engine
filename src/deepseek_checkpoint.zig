//! File-backed DeepSeek-V4.1-Flash-1214 shard index and weight views.
//! Opening checks safetensors structure and index consistency, not model
//! completeness: the published MixedBit-EXL3 snapshot may be incomplete.
//! Maps are read-only and borrowed views expire with their owning Checkpoint.
const std = @import("std");
const st = @import("safetensors.zig");
const exl3 = @import("exl3.zig");
const Allocator = std.mem.Allocator;

pub const DType = st.DType;
pub const mul1_multiplier: u32 = 0x83dcd12d;
pub const max_index_bytes = 64 * 1024 * 1024;
pub const index_name = "model.safetensors.index.json";
pub const max_shards = 1024;

pub const ShardKind = enum { native, dense, routed, head, vision, draft, other };

pub const FlashInventory = struct {
    const layer_mask = (@as(u64, 1) << 40) - 1;
    dense: u64 = 0,
    routed: u64 = 0,
    head: bool = false,
    dspark: bool = false,
    mtp_dense: bool = false,
    mtp_native: bool = false,

    pub fn add(self: *FlashInventory, name: []const u8) void {
        switch (shardKind(name)) {
            .dense, .routed => |kind| {
                const stem = name[0 .. name.len - ".safetensors".len];
                const i = std.fmt.parseInt(u8, stem[(if (kind == .dense) @as(usize, 6) else 7)..], 10) catch return;
                if (kind == .dense and i == 40) self.head = true;
                if (i < 40) {
                    const bit = @as(u64, 1) << @intCast(i);
                    if (kind == .dense) self.dense |= bit else self.routed |= bit;
                }
            },
            .head => self.head = true,
            .draft => {
                self.dspark = self.dspark or eql(name, "dspark.safetensors");
                self.mtp_dense = self.mtp_dense or eql(name, "mtp-dense.safetensors");
                self.mtp_native = self.mtp_native or eql(name, "mtp-native.safetensors");
            },
            else => {},
        }
    }

    /// Filename readiness for the canonical publisher split, independent
    /// of tensor-key binding (which also accepts consolidated inventories).
    pub fn check(self: FlashInventory, need_draft: bool) !void {
        if (self.missingDense() != 0 or self.missingRouted() != 0 or !self.head) return error.IncompleteDeepSeekCheckpoint;
        if (need_draft and !(self.dspark or (self.mtp_dense and self.mtp_native))) return error.MissingDeepSeekDraftCheckpoint;
    }

    pub fn missingDense(self: FlashInventory) u64 {
        return layer_mask & ~self.dense;
    }

    pub fn missingRouted(self: FlashInventory) u64 {
        return layer_mask & ~self.routed;
    }

    pub fn scan(io: std.Io, root: []const u8) !FlashInventory {
        var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
        defer dir.close(io);
        var result: FlashInventory = .{};
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .file or entry.kind == .sym_link or entry.kind == .unknown) result.add(entry.name);
        }
        return result;
    }
};

pub fn shardKind(name: []const u8) ShardKind {
    if (eql(name, "native.safetensors")) return .native;
    if (eql(name, "vision.safetensors")) return .vision;
    if (eql(name, "head.safetensors")) return .head;
    if (eql(name, "dspark.safetensors")) return .draft;
    if (!std.mem.endsWith(u8, name, ".safetensors")) return .other;
    const stem = name[0 .. name.len - ".safetensors".len];
    if (std.mem.startsWith(u8, stem, "dense-") and isDigits(stem["dense-".len..])) return .dense;
    if (std.mem.startsWith(u8, stem, "routed-") and isDigits(stem["routed-".len..])) return .routed;
    if (eql(stem, "mtp-dense") or eql(stem, "mtp-native") or
        (std.mem.startsWith(u8, stem, "mtp-adaptive") and isDigits(stem["mtp-adaptive".len..]))) return .draft;
    return .other;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn isDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

fn validBasename(s: []const u8) bool {
    const suffix = ".safetensors";
    if (s.len <= suffix.len or !std.mem.endsWith(u8, s, suffix) or s[0] == '.') return false;
    for (s) |c| if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_' and c != '-') return false;
    return true;
}

pub const Shard = struct {
    name: []const u8,
    kind: ShardKind,
    file: st.File,
};

pub const TensorView = struct {
    shard: *const Shard,
    tensor: st.Tensor,

    pub fn check(self: TensorView, dtype: DType, shape: []const usize) !void {
        if (self.tensor.dtype != dtype) return error.InvalidWeightDType;
        if (!std.mem.eql(usize, self.tensor.shape, shape)) return error.InvalidWeightShape;
    }

    pub fn floats(self: TensorView, shape: []const usize) !FloatView {
        _ = try floatFormat(self.tensor.dtype);
        if (!std.mem.eql(usize, self.tensor.shape, shape)) return error.InvalidWeightShape;
        return .{ .view = self };
    }
};

/// Validated F16/BF16/F32 tensor. Accessors decode the raw little-endian bytes
/// without requiring alignment or making an expanded copy of the tensor.
pub const FloatView = struct {
    view: TensorView,

    pub fn len(self: FloatView) usize {
        const tensor = self.view.tensor;
        return tensor.bytes.len / tensor.dtype.byteSize();
    }

    pub fn at(self: FloatView, i: usize) f32 {
        const tensor = self.view.tensor;
        std.debug.assert(i < self.len());
        return switch (tensor.dtype) {
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little)) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tensor.bytes[i * 2 ..][0..2], .little)))),
            .f32 => @bitCast(std.mem.readInt(u32, tensor.bytes[i * 4 ..][0..4], .little)),
            else => unreachable,
        };
    }
};

fn floatFormat(dtype: DType) !exl3.DType {
    return switch (dtype) {
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        else => error.InvalidWeightDType,
    };
}

/// Every part has been checked against one backing shard. Offsets in the
/// Metal descriptor are relative to that shard's full mmap, not to the start
/// of the tensor payload. Input/output order is K/N, not the native [N,K].
pub const EXL3Weight = struct {
    trellis: TensorView,
    suh: FloatView,
    svh: FloatView,
    out_scales: ?FloatView,
    bias: ?FloatView,
    k: usize,
    n: usize,
    rate_x2: u32,

    pub fn metal(self: EXL3Weight) !exl3.ProjectionParams {
        // Metadata layout is broader than any particular Metal kernel. The
        // current projection kernel tiles N by 128, K by at least 64/128.
        if (self.k % 128 != 0 or self.n % 128 != 0) return error.UnsupportedProjectionShape;
        const scale = if (self.out_scales) |f| f.view else null;
        const bias = if (self.bias) |f| f.view else null;
        return .{
            .k = std.math.cast(u32, self.k) orelse return error.UnsupportedProjectionShape,
            .n = std.math.cast(u32, self.n) orelse return error.UnsupportedProjectionShape,
            .matrix = .{
                .trellis = try metalOffset(self.trellis),
                .suh = try metalOffset(self.suh.view),
                .svh = try metalOffset(self.svh.view),
                .scale = if (scale) |v| try metalOffset(v) else exl3.missing_offset,
                .bias = if (bias) |v| try metalOffset(v) else exl3.missing_offset,
                .rate_x2 = self.rate_x2,
                .formats = exl3.format(try floatFormat(self.suh.view.tensor.dtype), try floatFormat(self.svh.view.tensor.dtype), if (scale) |v| try floatFormat(v.tensor.dtype) else .f16, if (bias) |v| try floatFormat(v.tensor.dtype) else .f16),
            },
        };
    }
};

fn metalOffset(v: TensorView) !u32 {
    const offset = v.tensor.offset;
    if (offset >= exl3.missing_offset or v.tensor.bytes.len > @as(usize, exl3.missing_offset) - offset)
        return error.WeightOffsetOverflow;
    return @intCast(offset);
}

const Location = struct { shard_id: usize, tensor: st.Tensor };

pub const Checkpoint = struct {
    arena: std.heap.ArenaAllocator,
    shards: []const Shard,
    tensors: std.StringHashMapUnmanaged(Location),

    /// Scan the named Flash export shards. If the optional index exists it
    /// must agree with the entire inventory; never repair it silently. Other
    /// files and unrelated safetensors beside the export are not considered.
    pub fn open(gpa: Allocator, io: std.Io, root: []const u8) !Checkpoint {
        var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
        defer dir.close(io);
        var names_arena = std.heap.ArenaAllocator.init(gpa);
        defer names_arena.deinit();
        const a = names_arena.allocator();
        var names: std.ArrayList([]const u8) = .empty;
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (shardKind(entry.name) == .other) continue;
            if (names.items.len >= max_shards) return error.TooManyShards;
            try names.append(a, try a.dupe(u8, entry.name));
        }
        std.mem.sortUnstable([]const u8, names.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
        var result = try openFiles(gpa, root, names.items);
        errdefer result.deinit();
        const idx_path = try std.Io.Dir.path.join(a, &.{ root, index_name });
        const index = st.RegularFile.open(gpa, idx_path) catch |err| switch (err) {
            error.FileNotFound => return result,
            else => return err,
        };
        defer index.close();
        if (index.size == 0 or index.size > max_index_bytes) return error.InvalidWeightIndex;
        const mapping = try index.map();
        defer st.RegularFile.unmap(mapping);
        try result.validateIndex(gpa, mapping);
        return result;
    }

    /// Explicit subset of files, also usable for upstream native MTP shards.
    /// No implicit index reconciliation for a subset. Entries must be local
    /// shard basenames, never paths from the JSON index.
    pub fn openFiles(gpa: Allocator, root: []const u8, names: []const []const u8) !Checkpoint {
        if (names.len == 0) return error.NoCheckpointShards;
        if (names.len > max_shards) return error.TooManyShards;
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const shards = try a.alloc(Shard, names.len);
        var opened: usize = 0;
        errdefer for (shards[0..opened]) |*shard| shard.file.deinit();
        var tensors: std.StringHashMapUnmanaged(Location) = .empty;
        var seen_names: std.StringHashMapUnmanaged(void) = .empty;
        defer seen_names.deinit(gpa);
        for (names, shards, 0..) |name, *shard, shard_id| {
            if (!validBasename(name)) return error.InvalidShardName;
            const seen = try seen_names.getOrPut(gpa, name);
            if (seen.found_existing) return error.DuplicateShard;
            const path = try std.Io.Dir.path.join(gpa, &.{ root, name });
            defer gpa.free(path);
            const owned_name = try a.dupe(u8, name);
            shard.* = .{ .name = owned_name, .kind = shardKind(name), .file = try st.File.open(gpa, path) };
            opened += 1;
            var it = shard.file.tensors.iterator();
            while (it.next()) |entry| {
                const dest = try tensors.getOrPut(a, entry.key_ptr.*);
                if (dest.found_existing) return error.DuplicateTensorAcrossShards;
                dest.value_ptr.* = .{ .shard_id = shard_id, .tensor = entry.value_ptr.* };
            }
        }
        if (tensors.count() == 0) return error.EmptyCheckpoint;
        return .{ .arena = arena, .shards = shards, .tensors = tensors };
    }

    pub fn deinit(self: *Checkpoint) void {
        for (@constCast(self.shards)) |*shard| shard.file.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn count(self: *const Checkpoint) usize {
        return self.tensors.count();
    }

    pub fn find(self: *const Checkpoint, name: []const u8) ?TensorView {
        const p = self.tensors.get(name) orelse return null;
        return .{ .shard = &self.shards[p.shard_id], .tensor = p.tensor };
    }

    pub fn get(self: *const Checkpoint, name: []const u8) !TensorView {
        return self.find(name) orelse error.TensorNotFound;
    }

    pub fn native(self: *const Checkpoint, name: []const u8, dtype: DType, shape: []const usize) !TensorView {
        const v = try self.get(name);
        try v.check(dtype, shape);
        return v;
    }

    /// Validate the index's weight_map bijection to the actual shard headers.
    /// JSON keys are duplicate-checked by parseFromSlice, including escapes.
    pub fn validateIndex(self: *const Checkpoint, gpa: Allocator, json: []const u8) !void {
        if (json.len > max_index_bytes) return error.InvalidWeightIndex;
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidWeightIndex;
        const wm = parsed.value.object.get("weight_map") orelse return error.InvalidWeightIndex;
        if (wm != .object) return error.InvalidWeightIndex;
        var it = wm.object.iterator();
        while (it.next()) |entry| {
            const name = entry.value_ptr.*;
            if (name != .string or !validBasename(name.string)) return error.InvalidShardName;
            const v = self.find(entry.key_ptr.*) orelse return error.IndexedTensorNotFound;
            if (!eql(v.shard.name, name.string)) return error.IndexedTensorShardMismatch;
        }
        if (wm.object.count() != self.count()) return error.UnindexedTensor;
    }

    fn part(self: *const Checkpoint, prefix: []const u8, suffix: []const u8) !?TensorView {
        var name: [512]u8 = undefined;
        return self.find(std.fmt.bufPrint(&name, "{s}.{s}", .{ prefix, suffix }) catch return error.WeightNameTooLong);
    }

    /// Validate against the published per-matrix `.mul1` I32 scalar, not
    /// `config.json`'s upstream FP8 quantization fields or an assumed codec.
    /// Accept mixed rates; the physical trellis determines the rate, never
    /// the shard filename or average bits in the optional export manifest.
    pub fn exl3Weight(self: *const Checkpoint, prefix: []const u8, k: usize, n: usize) !EXL3Weight {
        const tr = (try self.part(prefix, "trellis")) orelse return error.TensorNotFound;
        if (tr.tensor.dtype != .i16 and tr.tensor.dtype != .u16) return error.InvalidWeightDType;
        if (k == 0 or n == 0 or k % 16 != 0 or n % 16 != 0 or tr.tensor.shape.len != 3 or
            tr.tensor.shape[0] != k / 16 or tr.tensor.shape[1] != n / 16) return error.InvalidWeightShape;
        const lanes = tr.tensor.shape[2];
        const rate: u32 = switch (lanes) {
            16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128 => @intCast(lanes / 8),
            else => return error.UnsupportedEXL3Rate,
        };
        const mul1 = (try self.part(prefix, "mul1")) orelse return error.MissingEXL3Codebook;
        const suh = (try self.part(prefix, "suh")) orelse return error.TensorNotFound;
        const svh = (try self.part(prefix, "svh")) orelse return error.TensorNotFound;
        const scale = try self.part(prefix, "out_scales");
        const bias = try self.part(prefix, "bias");
        for ([_]?TensorView{ mul1, suh, svh, scale, bias }) |p| {
            if (p) |v| if (v.shard != tr.shard) return error.SplitEXL3Weight;
        }
        try mul1.check(.i32, &.{});
        if (std.mem.readInt(u32, mul1.tensor.bytes[0..4], .little) != mul1_multiplier)
            return error.UnsupportedEXL3Codebook;
        if (tr.shard.file.metadata("codebook")) |codec| {
            if (!eql(codec, "mul1")) return error.UnsupportedEXL3Codebook;
        }
        return .{
            .trellis = tr,
            .suh = try suh.floats(&.{k}),
            .svh = try svh.floats(&.{n}),
            .out_scales = if (scale) |v| try v.floats(&.{n}) else null,
            .bias = if (bias) |v| try v.floats(&.{n}) else null,
            .k = k,
            .n = n,
            .rate_x2 = rate,
        };
    }
};

/// Validate the public export's shared target embedding. The draft must
/// reuse this tensor rather than treating an MTP alias as its own embedding.
pub fn targetEmbedding(cp: *const Checkpoint, vocab: usize, hidden: usize) !FloatView {
    return (try cp.native("embed.weight", .bf16, &.{ vocab, hidden })).floats(&.{ vocab, hidden });
}

/// The publisher's six-bit head (`head.safetensors` or `dense-40.safetensors`).
/// Not `lm_head`, and not tied to `embed.weight`.
pub fn targetHead(cp: *const Checkpoint, vocab: usize, hidden: usize) !EXL3Weight {
    const w = try cp.exl3Weight("head", hidden, vocab);
    if (w.rate_x2 != 12) return error.InvalidTargetHeadRate;
    return w;
}

/// Helpers for the literal 1214 publisher namespace. `w1`, `w3` and `w2`
/// are independent EXL3 matrices with independent signs and rates. Do not
/// feed them to a kernel expecting Qwen's packed `gate_up` record.
pub const Expert = struct {
    gate: EXL3Weight,
    up: EXL3Weight,
    down: EXL3Weight,
};

pub fn expert(cp: *const Checkpoint, layer_prefix: []const u8, id: usize, hidden: usize, intermediate: usize) !Expert {
    var buf: [512]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}.ffn.experts.{d}.", .{ layer_prefix, id }) catch return error.WeightNameTooLong;
    if (p.len + 2 > buf.len) return error.WeightNameTooLong;
    buf[p.len..][0..2].* = "w1".*;
    const gate = try cp.exl3Weight(buf[0 .. p.len + 2], hidden, intermediate);
    buf[p.len..][0..2].* = "w3".*;
    const up = try cp.exl3Weight(buf[0 .. p.len + 2], hidden, intermediate);
    buf[p.len..][0..2].* = "w2".*;
    return .{ .gate = gate, .up = up, .down = try cp.exl3Weight(buf[0 .. p.len + 2], intermediate, hidden) };
}

pub fn outputGroup(cp: *const Checkpoint, layer_prefix: []const u8, group: usize, k: usize, n: usize) !EXL3Weight {
    var buf: [512]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}.attn.wo_a.slice.{d}", .{ layer_prefix, group }) catch return error.WeightNameTooLong;
    return cp.exl3Weight(p, k, n);
}

const t = std.testing;

test "Flash-1214 inventory rejects truncated exports and detects explicit head and DSpark shards" {
    var s: FlashInventory = .{};
    var name: [32]u8 = undefined;
    for (0..40) |i| {
        s.add(try std.fmt.bufPrint(&name, "dense-{d:0>2}.safetensors", .{i}));
        if (i != 39) s.add(try std.fmt.bufPrint(&name, "routed-{d:0>2}.safetensors", .{i}));
    }
    s.add("head.safetensors");
    try t.expectError(error.IncompleteDeepSeekCheckpoint, s.check(false));
    s.add("routed-39.safetensors");
    try s.check(false);
    try t.expectError(error.MissingDeepSeekDraftCheckpoint, s.check(true));
    s.add("dspark.safetensors");
    try s.check(true);
}

fn fixture(dir: std.Io.Dir, name: []const u8, header: []const u8, data: []const u8) !void {
    const bytes = try t.allocator.alloc(u8, 8 + header.len + data.len);
    defer t.allocator.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memcpy(bytes[8 + header.len ..], data);
    try dir.writeFile(t.io, .{ .sub_path = name, .data = bytes });
}

fn tempPath(tmp: *const t.TmpDir) ![]u8 {
    return std.Io.Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
}

test "scanned mmap, exact weight-map, duplicate and path rejection" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tempPath(&tmp);
    defer t.allocator.free(root);
    try fixture(tmp.dir, "native.safetensors",
        \\{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}
    , "\x80\x3f");
    try fixture(tmp.dir, "dense-00.safetensors",
        \\{"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}
    , "\x00\x00\x80\x3f");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "ignored.safetensors", .data = "not a shard" });
    {
        var cp = try Checkpoint.open(t.allocator, t.io, root);
        defer cp.deinit();
        try t.expectEqual(@as(usize, 2), cp.count());
        const a = try cp.native("a", .bf16, &.{1});
        try t.expectEqual(.native, a.shard.kind);
        try t.expectEqual(@as(f32, 1), (try a.floats(&.{1})).at(0));
        try t.expectEqual(@intFromPtr(a.shard.file.mapping.ptr) + a.tensor.offset, @intFromPtr(a.tensor.bytes.ptr));
        try t.expectError(error.TensorNotFound, cp.get("unknown"));
        try t.expectError(error.InvalidWeightShape, cp.native("a", .bf16, &.{ 1, 1 }));
        try t.expectError(error.InvalidWeightDType, cp.native("a", .f32, &.{1}));
        try t.expectError(error.DuplicateField, cp.validateIndex(t.allocator,
            \\{"weight_map":{"a":"native.safetensors","\u0061":"native.safetensors"}}
        ));
        try t.expectError(error.IndexedTensorNotFound, cp.validateIndex(t.allocator,
            \\{"weight_map":{"a":"native.safetensors","z":"dense-00.safetensors"}}
        ));
        try t.expectError(error.UnindexedTensor, cp.validateIndex(t.allocator,
            \\{"weight_map":{"a":"native.safetensors"}}
        ));
        try t.expectError(error.IndexedTensorShardMismatch, cp.validateIndex(t.allocator,
            \\{"weight_map":{"a":"dense-00.safetensors","b":"native.safetensors"}}
        ));
        try t.expectError(error.InvalidShardName, cp.validateIndex(t.allocator,
            \\{"weight_map":{"a":"../native.safetensors","b":"dense-00.safetensors"}}
        ));
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = index_name, .data =
        \\{"weight_map":{"a":"native.safetensors","b":"dense-00.safetensors"}}
    });
    {
        var verified = try Checkpoint.open(t.allocator, t.io, root);
        defer verified.deinit();
        try t.expectEqual(@as(usize, 2), verified.count());
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = index_name, .data = "{}" });
    try t.expectError(error.InvalidWeightIndex, Checkpoint.open(t.allocator, t.io, root));
    try fixture(tmp.dir, "routed-00.safetensors",
        \\{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}
    , "\x80\x3f");
    try t.expectError(error.DuplicateTensorAcrossShards, Checkpoint.open(t.allocator, t.io, root));
    try t.expectError(error.DuplicateShard, Checkpoint.openFiles(t.allocator, root, &.{ "native.safetensors", "native.safetensors" }));
    try t.expectError(error.InvalidShardName, Checkpoint.openFiles(t.allocator, root, &.{"../native.safetensors"}));
}

const packed_header =
    \\{"layers.0.attn.wq_a.mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]},"layers.0.attn.wq_a.suh":{"dtype":"F16","shape":[128],"data_offsets":[4,260]},"layers.0.attn.wq_a.svh":{"dtype":"BF16","shape":[128],"data_offsets":[260,516]},"layers.0.attn.wq_a.trellis":{"dtype":"I16","shape":[8,8,24],"data_offsets":[516,3588]}}
;

test "mul1 scalar, fractional rate, unaligned exact offsets and split rejection" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tempPath(&tmp);
    defer t.allocator.free(root);
    const prefix = "layers.0.attn.wq_a";
    var data: [3588]u8 = @splat(0);
    std.mem.writeInt(u32, data[0..4], mul1_multiplier, .little);
    std.mem.writeInt(u16, data[4..6], 0x3c00, .little);
    std.mem.writeInt(u16, data[260..262], 0x4000, .little);
    const pad = if (packed_header.len % 2 == 0) " " else "";
    try fixture(tmp.dir, "dense-00.safetensors", packed_header ++ pad, &data);
    {
        var cp = try Checkpoint.open(t.allocator, t.io, root);
        defer cp.deinit();
        const w = try cp.exl3Weight(prefix, 128, 128);
        try t.expectEqual(@as(u32, 3), w.rate_x2);
        try t.expectEqual(@as(f32, 1), w.suh.at(0));
        try t.expectEqual(@as(f32, 2), w.svh.at(0));
        const m = try w.metal();
        try t.expectEqual(@as(u32, 8 + packed_header.len + pad.len + 516), m.matrix.trellis);
        try t.expectEqual(@as(u32, 1), m.matrix.trellis % 2);
        try t.expectEqual(@as(u32, 4), m.matrix.formats);
        try t.expectEqual(exl3.missing_offset, m.matrix.scale);
        try t.expectError(error.InvalidWeightShape, cp.exl3Weight(prefix, 256, 128));
        try t.expectError(error.TensorNotFound, targetHead(&cp, 128, 128));
    }
    try fixture(tmp.dir, "routed-00.safetensors",
        \\{"layers.0.attn.wq_a.bias":{"dtype":"F32","shape":[128],"data_offsets":[0,512]}}
    , &(@as([512]u8, @splat(0))));
    {
        var cp = try Checkpoint.open(t.allocator, t.io, root);
        defer cp.deinit();
        try t.expectError(error.SplitEXL3Weight, cp.exl3Weight(prefix, 128, 128));
    }
    data[0] = 0;
    try fixture(tmp.dir, "dense-00.safetensors", packed_header ++ pad, &data);
    var wrong_codec = try Checkpoint.openFiles(t.allocator, root, &.{"dense-00.safetensors"});
    defer wrong_codec.deinit();
    try t.expectError(error.UnsupportedEXL3Codebook, wrong_codec.exl3Weight(prefix, 128, 128));
}

test "live Flash-1214 native projection and embedding metadata" {
    const root = std.mem.span(std.c.getenv("ZORD_DEEPSEEK_NATIVE_SHARDS") orelse return error.SkipZigTest);
    var cp = try Checkpoint.openFiles(t.allocator, root, &.{"native.safetensors"});
    defer cp.deinit();
    const embed = try targetEmbedding(&cp, 129280, 5120);
    try t.expectEqual(@as(usize, 129280 * 5120), embed.len());
    _ = try cp.native("layers.0.hc_attn_fn", .f32, &.{ 24, 20480 });
    _ = try cp.native("layers.2.attn.compressor.wgate.weight", .bf16, &.{ 512, 5120 });
}

test "live Flash-1214 public EXL3 layout for dense, routed and grouped output" {
    const root = std.mem.span(std.c.getenv("ZORD_DEEPSEEK_EXL3_SHARDS") orelse return error.SkipZigTest);
    var cp = try Checkpoint.openFiles(t.allocator, root, &.{ "dense-00.safetensors", "routed-00.safetensors" });
    defer cp.deinit();
    const q = try cp.exl3Weight("layers.0.attn.wq_a", 5120, 1280);
    try t.expectEqual(@as(u32, 10), q.rate_x2);
    _ = try q.metal();
    const o = try outputGroup(&cp, "layers.0", 7, 4096, 1024);
    try t.expectEqual(@as(u32, 10), o.rate_x2);
    const e = try expert(&cp, "layers.0", 0, 5120, 2304);
    try t.expectEqual(@as(u32, 2), e.gate.rate_x2);
    try t.expectEqual(@as(usize, 5120), e.down.n);
}
