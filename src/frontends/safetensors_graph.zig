//! Safetensors/HPLE structural ingestion. Headers describe immutable file
//! ranges; topology lowering does not decode or copy any weight payload.
const std = @import("std");
const v2 = @import("v2");
const ir = v2.ir;
const CodecId = v2.quant_codec.CodecId;
const pal = v2.pal;
const FileIo = pal.FileIo;
const Allocator = std.mem.Allocator;

pub const max_header_len = 100_000_000;

pub const Options = struct {
    storage_shard: u32 = 0,
    /// Allow a trusted checkpoint config outside this header to declare mul1.
    /// A contradictory header codebook declaration still prevents recognition.
    assume_exl3_mul1: bool = false,
    /// Exact names declared NVFP4 by the caller's checkpoint config. U8 is
    /// otherwise never inferred to mean two packed F4 values per byte.
    nvfp4_weights: []const []const u8 = &.{},
};

pub const Weight = struct {
    name: []const u8,
    /// As declared in the file; these can differ from desc's logical shape/type.
    storage_shape: ir.Shape,
    storage_dtype: ir.DType,
    /// The IR lacks i64. Preserve these wire values as little-endian pairs
    /// of u32 words (only the external HPLE address generation uses them).
    wire_i64: bool = false,
    /// id is invalid until inserted in a graph. Offsets are absolute file byte offsets.
    desc: ir.TensorDesc,
};

/// Owns tensor names, metadata and descriptors; no borrowed file/header bytes.
/// Move-only: views and bindings are valid until deinit; do not copy the owner.
pub const Weights = struct {
    arena: std.heap.ArenaAllocator,
    by_name: std.StringArrayHashMapUnmanaged(Weight) = .empty,
    metadata_entries: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn deinit(self: *Weights) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Stable JSON member order, independent of data offset order.
    pub fn entries(self: *const Weights) []const Weight {
        return self.by_name.values();
    }

    pub fn get(self: *const Weights, name: []const u8) ?*const Weight {
        return self.by_name.getPtr(name);
    }

    pub fn metadata(self: *const Weights, key: []const u8) ?[]const u8 {
        return self.metadata_entries.get(key);
    }

    /// Append weights without making them graph inputs or adding any nodes.
    /// On error no values are added. The graph owns its descriptor copies.
    pub fn addToGraph(self: *const Weights, graph: *ir.Graph) !GraphBindings {
        const first = graph.values.items.len;
        if (first > ir.invalid_id or self.entries().len > ir.invalid_id - first)
            return error.TooManyGraphValues;
        try graph.values.ensureUnusedCapacity(graph.allocator, self.entries().len);
        errdefer graph.values.items.len = first;
        for (self.entries()) |entry| _ = try graph.addValue(entry.desc);
        return .{ .weights = self, .first_id = @intCast(first) };
    }
};

/// Borrowed name-to-ID view for one insertion. Keep Weights at the same address
/// until done with this view. The graph itself can outlive it and Weights.
pub const GraphBindings = struct {
    weights: *const Weights,
    first_id: ir.ValueId,

    pub fn idAt(self: GraphBindings, index: usize) ?ir.ValueId {
        if (index >= self.weights.entries().len) return null;
        return self.first_id + @as(ir.ValueId, @intCast(index));
    }

    pub fn get(self: GraphBindings, name: []const u8) ?ir.ValueId {
        return self.idAt(self.weights.by_name.getIndex(name) orelse return null);
    }
};

/// Read the length prefix and JSON via PAL only. The handle is closed before
/// returning; offsets can refer to payloads larger than the address space.
pub fn readHeader(allocator: Allocator, io: FileIo, path: []const u8, options: Options) !Weights {
    const handle = try io.openRead(path);
    defer io.close(handle);
    const file_size = try io.fileSize(handle);
    var prefix: [8]u8 = undefined;
    if (file_size < prefix.len) return error.TruncatedHeader;
    try io.preadAll(handle, 0, &prefix);
    const len = std.mem.readInt(u64, &prefix, .little);
    _ = try dataOffset(len, file_size);
    const header = try allocator.alloc(u8, std.math.cast(usize, len) orelse return error.InvalidHeaderLength);
    defer allocator.free(header);
    try io.preadAll(handle, prefix.len, header);
    return parseHeader(allocator, header, file_size, options);
}

/// `header` is the JSON region including any space padding, not the 8-byte
/// prefix. `file_size` is the full logical shard length, not payload length.
pub fn parseHeader(allocator: Allocator, header: []const u8, file_size: u64, options: Options) !Weights {
    const data_offset = try dataOffset(header.len, file_size);
    const json = std.mem.trimEnd(u8, header, " ");
    if (json.len < 2 or json[0] != '{' or json[json.len - 1] != '}') return error.InvalidHeader;

    var scanner = std.json.Scanner.initCompleteInput(allocator, json);
    defer scanner.deinit();
    var weights: Weights = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer weights.deinit();
    const owned = weights.arena.allocator();
    try expectToken(&scanner, .object_begin);
    var seen_metadata = false;
    while (try scanner.peekNextTokenType() != .object_end) {
        const name = try nextString(&scanner, owned, .alloc_always, json.len);
        if (eql(name, "__metadata__")) {
            if (seen_metadata) return error.DuplicateField;
            seen_metadata = true;
            try expectToken(&scanner, .object_begin);
            while (try scanner.peekNextTokenType() != .object_end) {
                const key = try nextString(&scanner, owned, .alloc_always, json.len);
                const entry = try weights.metadata_entries.getOrPut(owned, key);
                if (entry.found_existing) return error.DuplicateField;
                entry.value_ptr.* = try nextString(&scanner, owned, .alloc_always, json.len);
            }
            try expectToken(&scanner, .object_end);
        } else {
            const entry = try weights.by_name.getOrPut(owned, name);
            if (entry.found_existing) return error.DuplicateTensor;
            entry.value_ptr.* = try parseTensor(&scanner, allocator, json.len, name, data_offset, file_size, options.storage_shard);
        }
    }
    try expectToken(&scanner, .object_end);
    try expectToken(&scanner, .end_of_document);
    try validateCoverage(allocator, weights.entries(), data_offset, file_size);
    try applyCodecs(allocator, &weights, options);
    return weights;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn dataOffset(header_len: u64, file_size: u64) !u64 {
    if (header_len < 2 or header_len > max_header_len) return error.InvalidHeaderLength;
    const offset = std.math.add(u64, 8, header_len) catch return error.InvalidHeaderLength;
    if (offset > file_size) return error.TruncatedHeader;
    return offset;
}

fn expectToken(scanner: *std.json.Scanner, expected: std.json.TokenType) !void {
    if (try scanner.peekNextTokenType() != expected) return error.InvalidHeader;
    _ = try scanner.next();
}

fn nextString(scanner: *std.json.Scanner, allocator: Allocator, when: std.json.AllocWhen, max_len: usize) ![]const u8 {
    if (try scanner.peekNextTokenType() != .string) return error.InvalidHeader;
    return switch (try scanner.nextAllocMax(allocator, when, max_len)) {
        .string, .allocated_string => |text| text,
        else => unreachable,
    };
}

fn nextU64(scanner: *std.json.Scanner) !u64 {
    if (try scanner.peekNextTokenType() != .number) return error.InvalidInteger;
    const text = (try scanner.next()).number; // Complete input, no partial number tokens.
    for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidInteger;
    return std.fmt.parseInt(u64, text, 10) catch return error.InvalidInteger;
}

const TensorField = enum { dtype, shape, data_offsets };
const fields = std.StaticStringMap(TensorField).initComptime(.{
    .{ "dtype", .dtype }, .{ "shape", .shape }, .{ "data_offsets", .data_offsets },
});

const WireType = enum { BOOL, U8, I8, U16, I16, U32, I32, I64, F16, BF16, F32, F8_E4M3, F8_E4M3FN, F8_E5M2, F4, F4_E2M1 };
const dtypes = std.enums.EnumFieldStruct(WireType, ir.DType, null){
    .BOOL = .bool_,
    .U8 = .u8,
    .I8 = .i8,
    .U16 = .u16,
    .I16 = .i16,
    .U32 = .u32,
    .I32 = .i32,
    .I64 = .u32,
    .F16 = .f16,
    .BF16 = .bf16,
    .F32 = .f32,
    .F8_E4M3 = .f8_e4m3,
    .F8_E4M3FN = .f8_e4m3,
    .F8_E5M2 = .f8_e5m2,
    .F4 = .f4_e2m1,
    .F4_E2M1 = .f4_e2m1,
};
const wire_types = std.StaticStringMap(WireType).initComptime(blk: {
    const tags = std.enums.values(WireType);
    var names: [tags.len]struct { []const u8, WireType } = undefined;
    for (tags, 0..) |tag, i| names[i] = .{ @tagName(tag), tag };
    break :blk names;
});

fn nextMappedString(comptime T: type, map: anytype, scanner: *std.json.Scanner, allocator: Allocator, max_len: usize) !?T {
    if (try scanner.peekNextTokenType() != .string) return error.InvalidHeader;
    return switch (try scanner.nextAllocMax(allocator, .alloc_if_needed, max_len)) {
        .string => |text| map.get(text),
        .allocated_string => |text| blk: {
            defer allocator.free(text);
            break :blk map.get(text);
        },
        else => unreachable,
    };
}

fn parseTensor(scanner: *std.json.Scanner, allocator: Allocator, header_len: usize, name: []const u8, data_offset: u64, file_size: u64, shard: u32) !Weight {
    try expectToken(scanner, .object_begin);
    var dtype: ?WireType = null;
    var shape: ?ir.Shape = null;
    var offsets: ?[2]u64 = null;
    while (try scanner.peekNextTokenType() != .object_end) {
        switch (try nextMappedString(TensorField, fields, scanner, allocator, header_len) orelse return error.UnknownTensorField) {
            .dtype => {
                if (dtype != null) return error.DuplicateField;
                dtype = try nextMappedString(WireType, wire_types, scanner, allocator, header_len) orelse return error.UnsupportedDType;
            },
            .shape => {
                if (shape != null) return error.DuplicateField;
                try expectToken(scanner, .array_begin);
                var dims: [ir.max_rank]u64 = undefined;
                var rank: usize = 0;
                while (try scanner.peekNextTokenType() != .array_end) {
                    if (rank == dims.len) return error.UnsupportedRank;
                    dims[rank] = try nextU64(scanner);
                    rank += 1;
                }
                try expectToken(scanner, .array_end);
                shape = ir.Shape.fromStatic(dims[0..rank]);
            },
            .data_offsets => {
                if (offsets != null) return error.DuplicateField;
                try expectToken(scanner, .array_begin);
                offsets = .{ try nextU64(scanner), try nextU64(scanner) };
                try expectToken(scanner, .array_end);
            },
        }
    }
    try expectToken(scanner, .object_end);
    const wire = dtype orelse return error.MissingTensorField;
    const dt: ir.DType = switch (wire) {
        inline else => |tag| @field(dtypes, @tagName(tag)),
    };
    const storage_dims = shape orelse return error.MissingTensorField;
    var dims = storage_dims;
    if (wire == .I64) {
        if (dims.rank >= ir.max_rank) return error.UnsupportedRank;
        dims.dims[dims.rank] = .{ .static = 2 };
        dims.rank += 1;
    }
    const range = offsets orelse return error.MissingTensorField;
    if (range[0] > range[1] or range[1] > file_size - data_offset) return error.InvalidOffsets;
    const bytes = range[1] - range[0];
    if (bytes != try storageBytes(dt, dims)) return error.SizeMismatch;
    return .{
        .name = name,
        .storage_shape = storage_dims,
        .storage_dtype = dt,
        .wire_i64 = wire == .I64,
        .desc = .{
            .id = ir.invalid_id,
            .dtype = dt,
            .shape = dims,
            .kind = .weight,
            .storage_offset = data_offset + range[0], // Proven <= file_size above.
            .storage_bytes = bytes,
            .storage_shard = shard,
        },
    };
}

fn storageBytes(dtype: ir.DType, shape: ir.Shape) !u64 {
    for (shape.slice()) |dim| if (dim.static == 0) return 0;
    if (dtype == .f4_e2m1) {
        // A tensor must cover whole bytes; halve one even dimension first so
        // only an overflowing byte length (not an overflowing nibble count) fails.
        var half = shape;
        for (half.dims[0..half.rank]) |*dim| {
            if (dim.static % 2 == 0) {
                dim.static /= 2;
                return half.staticElems() orelse error.ShapeOverflow;
            }
        }
        return error.UnalignedSubByteTensor;
    }
    const elems = shape.staticElems() orelse return error.ShapeOverflow;
    return std.math.mul(u64, elems, dtype.byteSize().?) catch error.ShapeOverflow;
}

const Range = struct {
    start: u64,
    len: u64,

    fn lessThan(_: void, a: Range, b: Range) bool {
        return if (a.start == b.start) a.len < b.len else a.start < b.start;
    }
};

fn validateCoverage(allocator: Allocator, entries: []const Weight, data_offset: u64, file_size: u64) !void {
    const ranges = try allocator.alloc(Range, entries.len);
    defer allocator.free(ranges);
    for (ranges, entries) |*range, entry| range.* = .{ .start = entry.desc.storage_offset, .len = entry.desc.storage_bytes };
    std.mem.sortUnstable(Range, ranges, {}, Range.lessThan);
    var end = data_offset;
    for (ranges) |range| {
        if (range.start != end) return error.DiscontinuousPayload;
        end += range.len; // Each tensor end was bounded by file_size.
    }
    if (end != file_size) return error.DiscontinuousPayload;
}

fn setCodec(entry: *Weight, codec: CodecId, logical_shape: ir.Shape) void {
    entry.desc.dtype = .packed_quant;
    entry.desc.codec_id = @backingInt(codec);
    entry.desc.shape = logical_shape;
}

fn applyCodecs(allocator: Allocator, weights: *Weights, options: Options) !void {
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(allocator);
    const codebook = weights.metadata("codebook");
    const declared_nvfp4 = eql(weights.metadata("quant_method") orelse "", "nvfp4");
    for (weights.by_name.values()) |*entry| {
        switch (entry.storage_dtype) {
            .f8_e4m3 => setCodec(entry, .fp8_e4m3, entry.storage_shape),
            .f8_e5m2 => setCodec(entry, .fp8_e5m2, entry.storage_shape),
            .f4_e2m1 => if (declared_nvfp4) try setNVFP4(entry),
            .i16, .u16 => if (codebook == null or eql(codebook.?, "mul1")) {
                try maybeEXL3(weights, entry, allocator, &scratch, codebook != null or options.assume_exl3_mul1);
            },
            else => {},
        }
    }
    for (options.nvfp4_weights) |name| {
        const entry = weights.by_name.getPtr(name) orelse return error.NVFP4WeightNotFound;
        try setNVFP4(entry);
    }
}

fn setNVFP4(entry: *Weight) !void {
    var logical = entry.storage_shape;
    if (logical.rank == 0) return error.InvalidNVFP4Shape;
    const cols = &logical.dims[logical.rank - 1].static;
    switch (entry.storage_dtype) {
        .f4_e2m1 => {},
        .u8 => cols.* = std.math.mul(u64, cols.*, 2) catch return error.ShapeOverflow,
        else => return error.InvalidNVFP4DType,
    }
    if (cols.* == 0 or cols.* % 16 != 0) return error.InvalidNVFP4Shape;
    if (logical.staticElems() == null) return error.ShapeOverflow;
    setCodec(entry, .nvfp4_e2m1, logical);
}

fn part(weights: *const Weights, allocator: Allocator, scratch: *std.ArrayList(u8), stem: []const u8, suffix: []const u8) !?*const Weight {
    scratch.clearRetainingCapacity();
    try scratch.appendSlice(allocator, stem);
    try scratch.appendSlice(allocator, suffix);
    return weights.get(scratch.items);
}

fn scaleMatches(scale: *const Weight, len: u64) bool {
    return switch (scale.storage_dtype) {
        .f32, .f16, .bf16 => scale.storage_shape.rank == 1 and scale.storage_shape.dims[0].static == len,
        else => false,
    };
}

fn maybeEXL3(weights: *const Weights, entry: *Weight, allocator: Allocator, scratch: *std.ArrayList(u8), declared_mul1: bool) !void {
    const suffix = ".trellis";
    if (!std.mem.endsWith(u8, entry.name, suffix) or entry.storage_shape.rank != 3) return;
    const dims = entry.storage_shape.dims;
    const codec: CodecId = switch (dims[2].static) {
        24 => .exl3_mul1_r3,
        32 => .exl3_mul1_r4,
        40 => .exl3_mul1_r5,
        48 => .exl3_mul1_r6,
        56 => .exl3_mul1_r7,
        64 => .exl3_mul1_r8,
        80 => .exl3_mul1_r10,
        96 => .exl3_mul1_r12,
        else => return, // Registry has no IDs for the other rates.
    };
    if (dims[0].static == 0 or dims[1].static == 0) return;
    const k = std.math.mul(u64, dims[0].static, 16) catch return error.ShapeOverflow;
    const n = std.math.mul(u64, dims[1].static, 16) catch return error.ShapeOverflow;
    const stem = entry.name[0 .. entry.name.len - suffix.len];
    if (!declared_mul1) {
        // This is a header declaration only: the scalar's actual codebook
        // multiplier must still be verified by the downstream payload consumer.
        const marker = try part(weights, allocator, scratch, stem, ".mul1") orelse return;
        if (marker.storage_dtype != .i32 or marker.storage_shape.rank != 0) return;
    }
    const suh = try part(weights, allocator, scratch, stem, ".suh") orelse return;
    const svh = try part(weights, allocator, scratch, stem, ".svh") orelse return;
    if (!scaleMatches(suh, k) or !scaleMatches(svh, n)) return;
    if (try part(weights, allocator, scratch, stem, ".out_scales")) |out|
        if (!scaleMatches(out, n)) return error.InvalidTrellisScaleShape;
    const logical = ir.Shape.fromStatic(&.{ n, k });
    if (logical.staticElems() == null) return error.ShapeOverflow;
    setCodec(entry, codec, logical);
}

/// One constant, in canonical little-endian wire order. The bytes are owned
/// by Checkpoint; the source copies them into its small inline binding arena.
pub const Literal = struct { id: ir.ValueId, bytes: []const u8 };
/// Ordered, 4-byte-aligned physical ranges backing one flat byte tensor.
/// The descriptors of the original checkpoint ranges remain unchanged.
pub const PackedBank = struct { id: ir.ValueId, pieces: []const ir.ValueId };
pub const Topology = struct { layers: usize, literals: []const Literal = &.{}, banks: []const PackedBank = &.{} };

/// Aggregate headers before recognizing codecs, so partners can live in
/// different shards. Weight IDs follow insertion order; physical ranges do not
/// change when the graph uses a different logical shape or layout.
pub const Checkpoint = struct {
    weights: Weights,
    mul1: std.StringHashMapUnmanaged(bool) = .empty,
    tied_head: ?[]const u8 = null,
    hple: ?HpleTable = null,

    pub fn init(allocator: Allocator) Checkpoint {
        return .{ .weights = .{ .arena = .init(allocator) } };
    }

    pub fn deinit(self: *Checkpoint) void {
        self.weights.deinit();
        self.* = undefined;
    }

    pub fn addShard(self: *Checkpoint, weights: *const Weights) !void {
        const a = self.weights.arena.allocator();
        if (weights.metadata("lm_head.weight")) |name| {
            if (self.tied_head) |previous| if (!eql(previous, name)) return error.ConflictingTensorAlias;
            self.tied_head = try a.dupe(u8, name);
        }
        const codebook = weights.metadata("codebook");
        for (weights.entries()) |weight| {
            if (self.weights.get(weight.name) != null) return error.DuplicateTensorAcrossShards;
            var copy = weight;
            copy.name = try a.dupe(u8, weight.name);
            try self.weights.by_name.putNoClobber(a, copy.name, copy);
            if (codebook) |mode| if (std.mem.endsWith(u8, copy.name, ".trellis"))
                try self.mul1.put(a, copy.name, eql(mode, "mul1"));
        }
    }

    pub fn setHple(self: *Checkpoint, files: FileIo, path: []const u8, shard: u32) !void {
        if (self.hple != null) return error.AmbiguousHple;
        self.hple = try HpleTable.read(self.weights.arena.child_allocator, files, path, shard);
    }

    /// A named token embedding plus its sibling layer stack opts into text
    /// lowering. An unknown inventory remains weights-only. An incomplete
    /// recognized stack fails rather than yielding a truncated executable graph.
    pub fn build(self: *Checkpoint, graph: *ir.Graph, config: ?std.json.Value, quant_config: ?std.json.Value) !?Topology {
        if (graph.values.items.len != 0 or graph.nodes.items.len != 0 or
            graph.graph_inputs.items.len != 0 or graph.graph_outputs.items.len != 0) return error.ExpectedEmptyGraph;
        errdefer {
            graph.values.clearRetainingCapacity();
            graph.nodes.clearRetainingCapacity();
            graph.graph_inputs.clearRetainingCapacity();
            graph.graph_outputs.clearRetainingCapacity();
        }
        const text_cfg = member(config, "text_config");
        const quant = quant_config orelse member(config, "quantization_config") orelse member(text_cfg, "quantization_config");
        try self.classify(member(quant, "quantization") orelse quant);
        _ = try self.weights.addToGraph(graph);
        const schema = try Schema.discover(self.weights.entries()) orelse {
            if (self.hple != null) return error.UnusedHple;
            return null;
        };
        var b: Lower = .{
            .g = graph,
            .checkpoint = self,
            .cfg = text_cfg orelse config,
            .tie_embeddings = try flag(text_cfg, "tie_word_embeddings", try flag(config, "tie_word_embeddings", false)),
        };
        const result = try b.lower(schema);
        try verifySsa(graph);
        return result;
    }

    fn classify(self: *Checkpoint, quant: ?std.json.Value) !void {
        const a = self.weights.arena.child_allocator;
        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(a);
        const declared_mul1 = eql(jsonText(quant, "codebook") orelse "", "mul1");
        const nvfp4 = eql(jsonText(quant, "quant_algo") orelse "", "NVFP4") or
            eql(jsonText(quant, "quant_method") orelse "", "nvfp4");
        const ternary = eql(jsonText(quant, "linear_class") orelse "", "autobitlinear") or
            eql(jsonText(quant, "quant_method") orelse "", "i2_s") or
            eql(jsonText(quant, "quant_method") orelse "", "ternary_158");
        for (self.weights.by_name.values()) |*w| {
            if ((w.storage_dtype == .i16 or w.storage_dtype == .u16) and std.mem.endsWith(u8, w.name, ".trellis")) {
                if (self.mul1.get(w.name)) |allowed| {
                    if (!allowed) continue;
                }
                try maybeEXL3(&self.weights, w, a, &scratch, self.mul1.get(w.name) orelse declared_mul1);
            }
            if (!std.mem.endsWith(u8, w.name, ".weight") or w.storage_shape.rank != 2) continue;
            const stem = w.name[0 .. w.name.len - ".weight".len];
            const scale = try part(&self.weights, a, &scratch, stem, ".weight_scale");
            const inv = try part(&self.weights, a, &scratch, stem, ".weight_scale_inv");
            if (w.storage_dtype == .u8 or w.storage_dtype == .f4_e2m1) {
                if (scale orelse inv) |s| {
                    if (s.storage_dtype == .f8_e4m3 or (nvfp4 and s.storage_shape.rank == 2)) {
                        try setNVFP4(w);
                        const block_shape = ir.Shape.fromStatic(&.{ sizeAt(w.desc.shape, 0), sizeAt(w.desc.shape, 1) / 16 });
                        if (!sameShape(s.storage_shape, block_shape)) return error.InvalidNVFP4ScaleShape;
                    } else if (w.storage_dtype == .u8 and scale != null and scalarScale(s) and
                        (ternary or try self.ternaryRoles(a, &scratch, stem)))
                    {
                        // Four 2-bit lanes are packed down the *output* axis,
                        // not across each input row. Keep the on-disk bytes;
                        // the scalar operand identifies this packing variant.
                        var logical = w.storage_shape;
                        logical.dims[0].static = try std.math.mul(u64, sizeAt(logical, 0), 4);
                        if (logical.staticElems() == null) return error.ShapeOverflow;
                        setCodec(w, .ternary_i2_s, logical);
                    }
                }
            }
        }
    }

    fn ternaryRoles(self: *const Checkpoint, a: Allocator, scratch: *std.ArrayList(u8), stem: []const u8) !bool {
        // A per-tensor scale by itself is not evidence that arbitrary U8
        // is row-packed ternary. Without a declaration require the matching
        // output subnorm role in this attention or feed-forward namespace.
        const dot = std.mem.lastIndexOfScalar(u8, stem, '.') orelse return false;
        return (try part(&self.weights, a, scratch, stem[0..dot], ".attn_sub_norm.weight")) != null or
            (try part(&self.weights, a, scratch, stem[0..dot], ".ffn_sub_norm.weight")) != null;
    }
};

fn scalarScale(w: *const Weight) bool {
    return switch (w.storage_dtype) {
        .f16, .bf16, .f32 => w.storage_shape.staticElems() == 1,
        else => false,
    };
}

const HpleTable = struct {
    desc: ir.TensorDesc,
    width: u64,

    fn read(a: Allocator, files: FileIo, path: []const u8, shard: u32) !HpleTable {
        const file = try files.openRead(path);
        defer files.close(file);
        const size = try files.fileSize(file);
        var prefix: [12]u8 = undefined;
        if (size < prefix.len) return error.TruncatedHple;
        try files.preadAll(file, 0, &prefix);
        if (!eql(prefix[0..8], "HPLE0001")) return error.InvalidHpleMagic;
        const len = std.mem.readInt(u32, prefix[8..12], .little);
        const end = @as(u64, prefix.len) + len;
        if (len == 0 or len > 64 * 1024 or end > size) return error.InvalidHpleHeader;
        const header = try a.alloc(u8, len);
        defer a.free(header);
        try files.preadAll(file, prefix.len, header);
        const json = try std.json.parseFromSlice(std.json.Value, a, header, .{});
        defer json.deinit();
        const h = json.value;
        const bpw = try number(h, "bpw", 0);
        const codec: CodecId, const code_bytes: u64 = if (bpw == 2) .{ .hple_2b, 32 } else if (bpw == 2.5) .{ .hple_2_5b, 43 } else if (bpw == 3) .{ .hple_3b, 48 } else if (bpw == 4) .{ .hple_4b, 64 } else return error.UnsupportedHpleRate;
        const width = try requiredInteger(h, "dim");
        const blocks = try requiredInteger(h, "n_blocks");
        const rows = try requiredInteger(h, "num_rows");
        const row_bytes = try requiredInteger(h, "row_bytes");
        const offset = try requiredInteger(h, "data_offset");
        if (try requiredInteger(h, "seed") != 777) return error.UnsupportedHpleSeed;
        if (rows == 0 or width == 0 or width % 128 != 0 or blocks != width / 128 or
            try requiredInteger(h, "block_size") != 128 or
            try requiredInteger(h, "code_bytes_per_row") != try std.math.mul(u64, blocks, code_bytes) or
            try requiredInteger(h, "scale_bytes_per_row") != try std.math.mul(u64, blocks, 2) or
            row_bytes != try std.math.mul(u64, blocks, code_bytes + 2) or
            offset < end or offset % 64 != 0 or offset > size or
            size - offset != try std.math.mul(u64, rows, row_bytes)) return error.InvalidHpleLayout;
        return .{ .width = width, .desc = .{
            .id = ir.invalid_id,
            .kind = .weight,
            .dtype = .packed_quant,
            .codec_id = @backingInt(codec),
            .shape = .fromStatic(&.{ rows, width }),
            .storage_shard = shard,
            .storage_offset = offset,
            .storage_bytes = size - offset,
        } };
    }
};

/// Validate canonical IDs, source ownership, single definition and dominance.
/// Graph.validate currently checks references but not use-before-definition.
pub fn verifySsa(g: *const ir.Graph) !void {
    try g.validate();
    const defined = try g.allocator.alloc(bool, g.values.items.len);
    defer g.allocator.free(defined);
    for (g.values.items, defined, 0..) |v, *d, i| {
        if (v.id != i) return error.NonCanonicalValueIds;
        d.* = v.kind == .weight or v.kind == .constant;
    }
    for (g.graph_inputs.items) |id| {
        if (defined[id] or g.values.items[id].kind != .input) return error.InvalidGraphInput;
        defined[id] = true;
    }
    for (g.nodes.items, 0..) |node, i| {
        if (node.id != i or defined[node.output] or g.values.items[node.output].kind != .activation)
            return error.DuplicateOutputDef;
        for (node.inputSlice()) |id| if (!defined[id]) return error.UseBeforeDefinition;
        for (node.epilogue.slice()) |ep| switch (ep) {
            .add_bias, .mul_scale, .add_residual => |id| if (id >= defined.len or !defined[id]) return error.UseBeforeDefinition,
            else => {},
        };
        defined[node.output] = true;
    }
    for (defined) |d| if (!d) return error.MissingDefinition;
}

fn member(object: ?std.json.Value, key: []const u8) ?std.json.Value {
    const value = object orelse return null;
    return if (value == .object) value.object.get(key) else null;
}

fn jsonText(object: ?std.json.Value, key: []const u8) ?[]const u8 {
    const value = member(object, key) orelse return null;
    return if (value == .string) value.string else null;
}

fn integer(object: ?std.json.Value, key: []const u8) !?u64 {
    const value = member(object, key) orelse return null;
    if (value == .null) return null;
    if (value != .integer or value.integer < 0) return error.InvalidModelMetadata;
    return @intCast(value.integer);
}

fn requiredInteger(object: ?std.json.Value, key: []const u8) !u64 {
    return try integer(object, key) orelse error.MissingModelMetadata;
}

fn number(object: ?std.json.Value, key: []const u8, default: f64) !f64 {
    const value = member(object, key) orelse return default;
    const n: f64 = switch (value) {
        .integer => |x| @floatFromInt(x),
        .float => |x| x,
        else => return error.InvalidModelMetadata,
    };
    if (!std.math.isFinite(n)) return error.InvalidModelMetadata;
    return n;
}

fn flag(object: ?std.json.Value, key: []const u8, default: bool) !bool {
    const value = member(object, key) orelse return default;
    if (value != .bool) return error.InvalidModelMetadata;
    return value.bool;
}

fn sizeAt(s: ir.Shape, i: usize) u64 {
    return if (i < s.rank and s.dims[i] == .static) s.dims[i].static else 0;
}

fn sameShape(a: ir.Shape, b: ir.Shape) bool {
    if (a.rank != b.rank) return false;
    for (a.slice(), b.slice()) |x, y| if (!x.eql(y)) return false;
    return true;
}

fn nonzero(n: u64) !u64 {
    return if (n != 0) n else error.InvalidTensorShape;
}

fn exactDiv(n: u64, d: u64) !u64 {
    if (d == 0 or n == 0 or n % d != 0) return error.InvalidTensorShape;
    return n / d;
}

const Schema = struct {
    embedding: []const u8,
    root: []const u8,
    layers: usize,

    fn discover(entries: []const Weight) !?Schema {
        var candidate: ?Schema = null;
        for (entries) |e| {
            const suffix = for ([_][]const u8{ "embed_tokens.weight", "embeddings.weight" }) |s| {
                if (std.mem.endsWith(u8, e.name, s) and (e.name.len == s.len or e.name[e.name.len - s.len - 1] == '.')) break s;
            } else continue;
            const root = e.name[0 .. e.name.len - suffix.len];
            var layers: usize = 0;
            for (entries) |w| {
                if (!std.mem.startsWith(u8, w.name, root)) continue;
                const rest = w.name[root.len..];
                if (!std.mem.startsWith(u8, rest, "layers.")) continue;
                const tail = rest["layers.".len..];
                const dot = std.mem.findScalar(u8, tail, '.') orelse continue;
                if (dot == 0 or (dot > 1 and tail[0] == '0')) continue;
                const decimal = for (tail[0..dot]) |c| {
                    if (!std.ascii.isDigit(c)) break false;
                } else true;
                if (!decimal) continue;
                const layer = std.fmt.parseInt(usize, tail[0..dot], 10) catch continue;
                if (layer >= entries.len) return error.InvalidLayerIndex;
                layers = @max(layers, layer + 1);
            }
            if (layers == 0) continue;
            if (candidate != null) return error.AmbiguousTextBackbone;
            candidate = .{ .embedding = e.name, .root = root, .layers = layers };
        }
        return candidate;
    }
};

const Id = ir.ValueId;
const seq = 0; // Shape helper sentinel for the full input sequence (symbol 0).

fn sequenceShape(dims: []const u64) ir.Shape {
    var s = ir.Shape.fromStatic(dims);
    for (s.dims[0..s.rank]) |*d| if (d.static == seq) {
        d.* = .{ .symbolic = 0 };
    };
    return s;
}

fn shapeFactors(s: ir.Shape) !struct { elements: u64, symbols: usize } {
    var elements: u64 = 1;
    var symbols: usize = 0;
    for (s.slice()) |d| switch (d) {
        .static => |n| elements = try std.math.mul(u64, elements, n),
        .symbolic => |symbol| {
            if (symbol != 0) return error.InvalidReshape;
            symbols += 1;
        },
    };
    return .{ .elements = elements, .symbols = symbols };
}

const Lower = struct {
    g: *ir.Graph,
    checkpoint: *Checkpoint,
    cfg: ?std.json.Value,
    tie_embeddings: bool,
    literals: std.ArrayList(Literal) = .empty,
    banks: std.ArrayList(PackedBank) = .empty,
    scalars: std.AutoHashMapUnmanaged(u32, Id) = .empty,
    indices: std.AutoHashMapUnmanaged(struct { u32, u32 }, Id) = .empty,
    epsilon: f32 = 1e-5,
    width: u64 = 0,
    streams: u64 = 1,
    position: ?Id = null,
    used_hple: bool = false,

    fn arena(b: *Lower) Allocator {
        return b.checkpoint.weights.arena.allocator();
    }

    fn shape(b: *const Lower, id: Id) ir.Shape {
        return b.g.values.items[id].shape;
    }

    fn find(b: *const Lower, name: []const u8) ?Id {
        const index = b.checkpoint.weights.by_name.getIndex(name) orelse return null;
        return @intCast(index);
    }

    fn input(b: *Lower) !Id {
        const id = try b.g.addValue(.{ .id = undefined, .kind = .input, .dtype = .u32, .shape = sequenceShape(&.{seq}) });
        try b.g.graph_inputs.append(b.g.allocator, id);
        return id;
    }

    fn pos(b: *Lower) !Id {
        if (b.position) |id| return id;
        const id = try b.input();
        b.position = id;
        return id;
    }

    fn literal(b: *Lower, comptime T: type, values: []const T, dims: []const u64) !Id {
        const bytes = try b.arena().alloc(u8, 4 * values.len);
        for (values, 0..) |v, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little);
        const id = try b.g.addValue(.{ .id = undefined, .kind = .constant, .dtype = if (T == u32) .u32 else .f32, .shape = .fromStatic(dims) });
        try b.literals.append(b.arena(), .{ .id = id, .bytes = bytes });
        return id;
    }

    fn scalar(b: *Lower, x: f32) !Id {
        const key: u32 = @bitCast(x);
        if (b.scalars.get(key)) |id| return id;
        const id = try b.literal(f32, &.{x}, &.{});
        try b.scalars.put(b.arena(), key, id);
        return id;
    }

    fn range(b: *Lower, start: u64, count: u64) !Id {
        // Bound generated indices independently of declared payload length.
        if (count == 0 or count > 1_048_576 or start > std.math.maxInt(u32) - count) return error.InvalidSlice;
        const key = .{ @as(u32, @intCast(start)), @as(u32, @intCast(count)) };
        if (b.indices.get(key)) |id| return id;
        const a = b.checkpoint.weights.arena.child_allocator;
        const ints = try a.alloc(u32, @intCast(count));
        defer a.free(ints);
        for (ints, 0..) |*x, i| x.* = @intCast(start + i);
        const id = try b.literal(u32, ints, &.{count});
        try b.indices.put(b.arena(), key, id);
        return id;
    }

    fn emit(b: *Lower, op: ir.Op, inputs: []const Id, dtype: ir.DType, s: ir.Shape) !Id {
        if (b.g.values.items.len >= ir.invalid_id or b.g.nodes.items.len >= ir.invalid_id) return error.TooManyGraphValues;
        const id = try b.g.addValue(.{ .id = undefined, .dtype = dtype, .shape = s });
        _ = try b.g.addNode(op, inputs, id);
        return id;
    }

    fn fop(b: *Lower, op: ir.Op, inputs: []const Id, dims: []const u64) !Id {
        return b.emit(op, inputs, .f32, sequenceShape(dims));
    }

    fn float(b: *Lower, x: Id) !Id {
        const d = b.g.values.items[x];
        if (d.dtype == .f32) return x;
        if (d.dtype == .packed_quant) return b.emit(.{ .codec_unpack = .{ .codec_id = d.codec_id } }, &.{x}, .f32, d.shape);
        return b.emit(.{ .unary = .cast }, &.{x}, .f32, d.shape);
    }

    fn u(b: *Lower, op: ir.UnaryKind, x: Id) !Id {
        return b.emit(.{ .unary = op }, &.{x}, .f32, b.shape(x));
    }

    fn roundBf16(b: *Lower, x: Id) !Id {
        const out = try b.u(.cast, x);
        try b.g.nodes.items[b.g.nodes.items.len - 1].epilogue.append(.{ .cast = .bf16 });
        return out;
    }

    // A BF16 HC stack stores stream/projection boundaries in BF16 while
    // keeping reductions, recurrence state and router probabilities in f32.
    fn bf16Streams(b: *const Lower) bool {
        return b.streams > 1 and eql(jsonText(b.cfg, "dtype") orelse jsonText(b.cfg, "torch_dtype") orelse "", "bfloat16");
    }

    fn boundary(b: *Lower, x: Id) !Id {
        return if (b.bf16Streams()) b.roundBf16(x) else x;
    }

    fn typedSoftplus(b: *Lower, x: Id) !Id {
        if (!b.bf16Streams()) return b.u(.softplus, x);
        const e = try b.roundBf16(try b.u(.exp, try b.u(.neg, try b.u(.abs, x))));
        const one = try b.scalar(1);
        const one_plus = try b.bin(.add, e, one);
        const diff = try b.bin(.sub, one_plus, one);
        const ratio = try b.bin(.div, try b.u(.log, one_plus), try b.bin(.max, diff, try b.scalar(std.math.floatEps(f32))));
        const gain = try b.emit(.{ .where = {} }, &.{ diff, ratio, one }, .f32, b.shape(e));
        const logarithm = try b.roundBf16(try b.bin(.mul, e, gain));
        return b.roundBf16(try b.bin(.add, try b.bin(.max, x, try b.scalar(0)), logarithm));
    }

    fn typedSigmoid(b: *Lower, x: Id) !Id {
        if (!b.bf16Streams()) return b.u(.sigmoid, x);
        const abs = try b.u(.abs, x);
        const e = try b.roundBf16(try b.u(.exp, abs));
        const one = try b.scalar(1);
        const denominator = try b.roundBf16(try b.bin(.add, e, one));
        const n = try b.roundBf16(try b.fop(.{ .binary = .div }, &.{ one, denominator }, &.{ seq, sizeAt(b.shape(x), 1) }));
        const half = try b.scalar(0.5);
        const sign = try b.bin(.div, x, try b.bin(.max, abs, try b.scalar(1e-30)));
        const centered = try b.fop(.{ .binary = .sub }, &.{ half, n }, &.{ seq, sizeAt(b.shape(x), 1) });
        return b.roundBf16(try b.bin(.add, try b.bin(.mul, sign, centered), half));
    }

    fn bin(b: *Lower, op: ir.BinaryKind, x: Id, y: Id) !Id {
        const lhs = b.shape(x);
        const rhs = b.shape(y);
        if (rhs.rank > lhs.rank) return error.InvalidBroadcast;
        for (lhs.slice()[lhs.rank - rhs.rank ..], rhs.slice()) |l, r|
            if (!(r == .static and r.static == 1) and !l.eql(r)) return error.InvalidBroadcast;
        return b.emit(.{ .binary = op }, &.{ x, y }, .f32, lhs);
    }

    fn reshape(b: *Lower, x: Id, dims: []const u64) !Id {
        const s = sequenceShape(dims);
        const old = b.shape(x);
        if (sameShape(s, old)) return x;
        const a = try shapeFactors(s);
        const z = try shapeFactors(old);
        if (a.elements != z.elements or a.symbols != z.symbols) return error.InvalidReshape;
        return b.emit(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{x}, b.g.values.items[x].dtype, s);
    }

    fn transpose(b: *Lower, x: Id, perm: []const u8) !Id {
        const old = b.shape(x);
        var s = old;
        var p: [ir.max_rank]u8 = .{ 0, 1, 2, 3, 4, 5 };
        for (perm, 0..) |i, j| {
            p[j] = i;
            s.dims[j] = old.dims[i];
        }
        return b.emit(.{ .pad_slice_reshape = .{ .kind = .transpose, .perm = p } }, &.{x}, b.g.values.items[x].dtype, s);
    }

    fn slice(b: *Lower, x: Id, start: u64, len: u64) !Id {
        var s = b.shape(x);
        const last = s.rank - 1;
        const width = sizeAt(s, last);
        if (start > width or len > width - start or len == 0) return error.InvalidSlice;
        if (start == 0 and len == width) return x;
        s.dims[last] = .{ .static = len };
        return b.emit(.{ .gather = .{ .axis = -1 } }, &.{ x, try b.range(start, len) }, .f32, s);
    }

    fn reduce(b: *Lower, x: Id, axis: u8, keep: bool, max: bool) !Id {
        var s = b.shape(x);
        if (keep) {
            s.dims[axis] = .{ .static = 1 };
        } else {
            for (axis..s.rank - 1) |i| s.dims[i] = s.dims[i + 1];
            s.rank -= 1;
            s.dims[s.rank] = .{ .static = 1 };
        }
        const attr: ir.ReduceAttr = .{ .axis = @intCast(axis), .keep_dims = keep };
        return b.emit(if (max) .{ .reduce_max = attr } else .{ .reduce_sum = attr }, &.{x}, .f32, s);
    }

    fn normalize(b: *Lower, x: Id, w: ?Id, add_one: bool) !Id {
        const s = b.shape(x);
        const width = try nonzero(sizeAt(s, s.rank - 1));
        const sum = try b.reduce(try b.bin(.mul, x, x), s.rank - 1, true, false);
        const mean = try b.bin(.mul, sum, try b.scalar(1 / @as(f32, @floatFromInt(width))));
        const inv = try b.u(.rsqrt, try b.bin(.add, mean, try b.scalar(b.epsilon)));
        const norm = try b.bin(.mul, x, inv);
        const weight = try b.float(w orelse return norm);
        const ws = b.shape(weight);
        if (ws.rank == 0 or sizeAt(ws, ws.rank - 1) != width) return error.InvalidNormShape;
        return b.bin(.mul, norm, if (add_one) try b.bin(.add, weight, try b.scalar(1)) else weight);
    }

    fn perStreamNorm(b: *Lower, x: Id, w: Id) !Id {
        const normalized = try b.normalize(try b.reshape(x, &.{ seq, b.streams, b.width }), try b.reshape(try b.float(w), &.{ b.streams, b.width }), true);
        return b.reshape(try b.boundary(normalized), &.{ seq, try std.math.mul(u64, b.streams, b.width) });
    }

    fn matrix(b: *Lower, x: Id, p: Projection) !Id {
        const s = b.shape(x);
        const w = b.shape(p.weight);
        const cols = try nonzero(sizeAt(w, 1));
        const rows = try nonzero(sizeAt(w, 0));
        if (w.rank != 2 or cols != sizeAt(s, s.rank - 1)) return error.InvalidProjectionShape;
        var out = s;
        out.dims[s.rank - 1] = .{ .static = rows };
        var args: Operands = .{};
        args.add(x);
        args.add(p.weight);
        p.addPartners(&args);
        const y = try b.emit(.{ .matmul = .{} }, args.slice(), .f32, out);
        if (p.bias) |id| {
            if (!sameShape(b.shape(id), .fromStatic(&.{rows}))) return error.InvalidProjectionShape;
            return b.bin(.add, y, try b.float(id));
        }
        return y;
    }

    fn depthwise(b: *Lower, x: Id, w: Id, bias: ?Id, dilation: u32) !Id {
        const s = b.shape(w);
        const channels = try nonzero(sizeAt(s, 0));
        const xs = b.shape(x);
        const taps = std.math.cast(u32, try nonzero(sizeAt(s, 2))) orelse return error.InvalidConvolutionShape;
        if (s.rank != 3 or sizeAt(s, 1) != 1 or xs.rank != 2 or sizeAt(xs, 1) != channels) return error.InvalidConvolutionShape;
        const dims = &.{ 1, channels, seq };
        const input_ncs = try b.reshape(try b.transpose(x, &.{ 1, 0 }), dims);
        const pad = try std.math.mul(u32, taps - 1, dilation);
        var args: Operands = .{};
        args.add(input_ncs);
        args.add(w);
        if (bias) |id| {
            if (!sameShape(b.shape(id), .fromStatic(&.{channels}))) return error.InvalidConvolutionShape;
            args.add(id);
        }
        const conv = try b.fop(.{ .conv_nd = .{ .spatial_rank = 1, .groups = std.math.cast(u32, channels) orelse return error.InvalidConvolutionShape, .pads = .{ pad, 0, 0, 0, 0, 0 }, .dilations = .{ dilation, 1, 1 } } }, args.slice(), dims);
        return b.transpose(try b.reshape(conv, &.{ channels, seq }), &.{ 1, 0 });
    }

    fn lower(b: *Lower, schema: Schema) !Topology {
        if (try integer(b.cfg, "num_hidden_layers")) |n| if (n != schema.layers) return error.InvalidLayerCount;
        const eps = try number(b.cfg, "rms_norm_eps", try number(b.cfg, "layer_norm_epsilon", try number(b.cfg, "norm_eps", 1e-5)));
        if (eps <= 0 or eps > 1) return error.InvalidModelMetadata;
        b.epsilon = @floatCast(eps);
        const root = Scope{ .b = b, .name = schema.root };
        const emb = b.find(schema.embedding).?;
        const es = b.shape(emb);
        if (es.rank != 2) return error.InvalidTensorShape;
        const vocab = try nonzero(sizeAt(es, 0));
        b.width = try nonzero(sizeAt(es, 1));
        if (try integer(b.cfg, "hidden_size")) |n| if (n != b.width) return error.InvalidTensorShape;
        if (try integer(b.cfg, "vocab_size")) |n| if (n != vocab) return error.InvalidTensorShape;
        const merge = try root.child("hyper_connection_mixer.");
        if (merge.get("hc_norm.weight")) |w| b.streams = try exactDiv(sizeAt(b.shape(w), 0), b.width);
        if (try integer(b.cfg, "hc_count")) |n| if (n != b.streams) return error.InvalidTensorShape;
        const token = try b.input();
        var x = try b.fop(.{ .gather = .{} }, &.{ emb, token }, &.{ seq, b.width });
        if (b.streams > 1) {
            const full_width = try std.math.mul(u64, b.width, b.streams);
            if (full_width > 1_048_576) return error.InvalidTensorShape;
            const a = b.checkpoint.weights.arena.child_allocator;
            const indices = try a.alloc(u32, @intCast(full_width));
            defer a.free(indices);
            for (indices, 0..) |*i, j| i.* = @intCast(j % b.width);
            x = try b.fop(.{ .gather = .{ .axis = -1 } }, &.{ x, try b.literal(u32, indices, &.{full_width}) }, &.{ seq, full_width });
        }
        for (0..schema.layers) |i| {
            const layer = try root.numbered("layers.", i);
            if (b.streams > 1) {
                if (layer.get("ple.key_proj.weight") != null) x = try layer.ple(x, token);
                const attn_mix = try layer.child("attn_hyper_connection.");
                const attn = try attn_mix.hyper(x, true);
                const delta = try layer.operator(attn.mixed, i);
                x = try b.inject(x, delta, attn.inject.?);
                const ff_mix = try layer.child("mlp_hyper_connection.");
                const ff = try ff_mix.hyper(x, true);
                x = try b.inject(x, try layer.feedForward(ff.mixed, i), ff.inject.?);
            } else if (layer.get("mixer.A_log") != null and layer.get("mixer.D") != null) {
                const in = try b.normalize(x, try layer.require("norm.weight"), false);
                const mixer = try layer.child("mixer.");
                x = try b.bin(.add, x, try mixer.selectiveScan(in));
            } else {
                const attn_norm = layer.get("input_layernorm.weight") orelse layer.get("operator_norm.weight") orelse return error.MissingOperatorNorm;
                var delta = try layer.operator(try b.normalize(x, attn_norm, false), i);
                if (layer.get("post_operator_norm.weight")) |w| delta = try b.normalize(delta, w, false);
                x = try b.bin(.add, x, delta);
                const ff_norm = layer.get("post_attention_layernorm.weight") orelse layer.get("ffn_norm.weight") orelse return error.MissingFeedForwardNorm;
                delta = try layer.feedForward(try b.normalize(x, ff_norm, false), i);
                if (layer.get("post_ffn_norm.weight")) |w| delta = try b.normalize(delta, w, false);
                x = try b.bin(.add, x, delta);
            }
        }
        if (b.used_hple != (b.checkpoint.hple != null)) return error.UnusedHple;
        if (b.streams > 1) {
            x = (try merge.hyper(x, false)).mixed;
        } else {
            const norm = root.get("norm.weight") orelse root.get("norm_f.weight") orelse root.get("embedding_norm.weight") orelse return error.MissingFinalNorm;
            x = try b.normalize(x, norm, false);
        }
        const head = (try Scope.from(b, "").projectionOptional("lm_head")) orelse (try root.projectionOptional("lm_head")) orelse blk: {
            const tied = if (b.checkpoint.tied_head) |name| eql(name, schema.embedding) else false;
            if (!tied and !b.tie_embeddings) return error.MissingOutputProjection;
            break :blk Projection{ .weight = emb };
        };
        if (sizeAt(b.shape(head.weight), 0) != vocab) return error.InvalidProjectionShape;
        try b.g.graph_outputs.append(b.g.allocator, try b.boundary(try b.matrix(x, head)));
        return .{ .layers = schema.layers, .literals = b.literals.items, .banks = b.banks.items };
    }

    fn inject(b: *Lower, residual: Id, delta: Id, gate: Id) !Id {
        const expanded = try b.fop(.{ .binary = .mul }, &.{ try b.reshape(delta, &.{ seq, 1, b.width }), gate }, &.{ seq, b.streams, b.width });
        return b.boundary(try b.bin(.add, residual, try b.reshape(expanded, &.{ seq, sizeAt(b.shape(residual), 1) })));
    }
};

const Operands = struct {
    items: [ir.max_inputs]Id = undefined,
    len: usize = 0,

    fn add(args: *Operands, id: Id) void {
        args.items[args.len] = id;
        args.len += 1;
    }

    fn slice(args: *const Operands) []const Id {
        return args.items[0..args.len];
    }
};

const Projection = struct {
    weight: Id,
    bias: ?Id = null,
    sidecars: [4]Id = undefined,
    n_sidecars: usize = 0,

    fn add(p: *Projection, id: ?Id) void {
        if (id) |v| {
            p.sidecars[p.n_sidecars] = v;
            p.n_sidecars += 1;
        }
    }

    fn addPartners(p: Projection, args: *Operands) void {
        for (p.sidecars[0..p.n_sidecars]) |id| args.add(id);
    }

    fn bf16Ternary(p: Projection, b: *const Lower) bool {
        const w = b.g.values.items[p.weight];
        return w.dtype == .packed_quant and w.codec_id == @backingInt(CodecId.ternary_i2_s) and
            p.n_sidecars == 1 and b.g.values.items[p.sidecars[0]].dtype == .bf16;
    }
};

/// Names are structural roles relative to the discovered embedding/layer
/// namespace. Neither a repository name nor a model_type participates.
const Scope = struct {
    b: *Lower,
    name: []const u8,

    fn from(b: *Lower, name: []const u8) Scope {
        return .{ .b = b, .name = name };
    }

    fn child(s: Scope, suffix: []const u8) !Scope {
        return from(s.b, try std.fmt.allocPrint(s.b.arena(), "{s}{s}", .{ s.name, suffix }));
    }

    fn numbered(s: Scope, prefix: []const u8, index: usize) !Scope {
        return from(s.b, try std.fmt.allocPrint(s.b.arena(), "{s}{s}{d}.", .{ s.name, prefix, index }));
    }

    fn get(s: Scope, suffix: []const u8) ?Id {
        var buf: [1024]u8 = undefined;
        return s.b.find(std.fmt.bufPrint(&buf, "{s}{s}", .{ s.name, suffix }) catch return null);
    }

    fn require(s: Scope, suffix: []const u8) !Id {
        return s.get(suffix) orelse error.MissingStructuralTensor;
    }

    fn projectionOptional(s: Scope, stem: []const u8) !?Projection {
        var buf: [512]u8 = undefined;
        const prefix = std.fmt.bufPrint(&buf, "{s}.", .{stem}) catch return error.InvalidTensorName;
        const sub = try s.child(prefix);
        if (sub.get("trellis")) |id| {
            if (s.b.g.values.items[id].dtype != .packed_quant) return error.UnsupportedTrellis;
            var p: Projection = .{ .weight = id, .bias = sub.get("bias") };
            // EXL3 operand ABI: trellis, input/output Hadamard scales,
            // optional postscale, optional codebook marker (if present).
            p.add(try sub.require("suh"));
            p.add(try sub.require("svh"));
            p.add(sub.get("out_scales"));
            p.add(sub.get("mcg") orelse sub.get("mul1"));
            return p;
        }
        const id = sub.get("weight") orelse return null;
        var p: Projection = .{ .weight = id, .bias = sub.get("bias") };
        const d = s.b.g.values.items[id];
        if (d.dtype == .packed_quant) switch (@as(CodecId, @fromBackingInt(@intCast(d.codec_id)))) {
            .ternary_i2_s => p.add(try sub.require("weight_scale")),
            .nvfp4_e2m1, .fp8_e4m3, .fp8_e5m2 => {
                p.add(sub.get("weight_scale") orelse sub.get("weight_scale_inv"));
                p.add(sub.get("weight_scale_2"));
                p.add(sub.get("input_scale"));
            },
            else => {},
        } else if (d.dtype == .u8 or d.dtype == .f4_e2m1) return error.UnsupportedProjectionPacking;
        return p;
    }

    fn projection(s: Scope, stem: []const u8) !Projection {
        return try s.projectionOptional(stem) orelse error.MissingProjection;
    }

    fn project(s: Scope, x: Id, stem: []const u8) !Id {
        return s.b.boundary(try s.b.matrix(x, try s.projection(stem)));
    }

    fn operator(layer: Scope, x: Id, i: usize) !Id {
        const conv = layer.get("conv.conv.weight");
        const delta = layer.get("linear_attn.A_log");
        const has_attn = layer.get("self_attn.q_proj.weight") != null or layer.get("self_attn.q_proj.trellis") != null;
        const forms = @as(u8, @intFromBool(conv != null)) + @intFromBool(delta != null) + @intFromBool(has_attn);
        if (forms != 1) return error.UnsupportedOperatorStructure;
        if (conv != null) return (try layer.child("conv.")).shortConv(x);
        if (delta != null) return (try layer.child("linear_attn.")).deltaScan(x);
        return (try layer.child("self_attn.")).attention(x, i);
    }

    fn shortConv(s: Scope, x: Id) !Id {
        const b = s.b;
        const n = b.width;
        const p = try s.project(x, "in_proj");
        if (sizeAt(b.shape(p), 1) != try std.math.mul(u64, n, 3)) return error.InvalidProjectionShape;
        const B = try b.slice(p, 0, n);
        const C = try b.slice(p, n, n);
        const X = try b.slice(p, n * 2, n);
        const y = try b.depthwise(try b.bin(.mul, B, X), try s.require("conv.weight"), s.get("conv.bias"), 1);
        return s.project(try b.bin(.mul, y, C), "out_proj");
    }

    fn selectiveScan(s: Scope, x: Id) !Id {
        const b = s.b;
        const w_norm = try s.require("norm.weight");
        const inner = try nonzero(sizeAt(b.shape(w_norm), 0));
        const A = try b.float(try s.require("A_log"));
        const D = try b.float(try s.require("D"));
        const dt_bias = try b.float(try s.require("dt_bias"));
        const heads = try nonzero(sizeAt(b.shape(A), 0));
        if (!sameShape(b.shape(A), .fromStatic(&.{heads})) or !sameShape(b.shape(A), b.shape(D)) or !sameShape(b.shape(A), b.shape(dt_bias))) return error.InvalidScanShape;
        const head = try exactDiv(inner, heads);
        if (try integer(b.cfg, "head_dim")) |n| if (head != n) return error.InvalidScanShape;
        if (try integer(b.cfg, "num_heads")) |n| if (heads != n) return error.InvalidScanShape;
        const w_conv = try s.require("conv1d.weight");
        const channels = sizeAt(b.shape(w_conv), 0);
        if (channels <= inner) return error.InvalidScanShape;
        const state_channels = try exactDiv(channels - inner, 2);
        const groups = try integer(b.cfg, "n_groups") orelse 1;
        const state = try exactDiv(state_channels, groups);
        _ = try exactDiv(heads, groups);
        if (try integer(b.cfg, "state_size")) |n| if (state != n) return error.InvalidScanShape;
        const p = try s.project(x, "in_proj");
        const dt_start = try std.math.add(u64, inner, channels);
        if (sizeAt(b.shape(p), 1) != try std.math.add(u64, dt_start, heads)) return error.InvalidScanShape;
        const z = try b.slice(p, 0, inner);
        const conv = try b.u(.silu, try b.depthwise(try b.slice(p, inner, channels), w_conv, s.get("conv1d.bias"), 1));
        const X = try b.reshape(try b.slice(conv, 0, inner), &.{ seq, heads, head });
        const B = try b.reshape(try b.slice(conv, inner, state_channels), &.{ seq, groups, state });
        const C = try b.reshape(try b.slice(conv, inner + state_channels, state_channels), &.{ seq, groups, state });
        var dt = try b.u(.softplus, try b.bin(.add, try b.slice(p, dt_start, heads), dt_bias));
        if (member(b.cfg, "time_step_limit")) |limits| {
            if (limits != .array or limits.array.items.len != 2) return error.InvalidModelMetadata;
            for (limits.array.items, [_]ir.BinaryKind{ .max, .min }) |limit, op| {
                const value: f32 = switch (limit) {
                    .integer => |n| @floatFromInt(n),
                    .float => |n| @floatCast(n),
                    .number_string => |n| std.fmt.parseFloat(f32, n) catch return error.InvalidModelMetadata,
                    .null => continue, // Unbounded end of an interval.
                    else => return error.InvalidModelMetadata,
                };
                if (value == (if (op == .max) -std.math.inf(f32) else std.math.inf(f32))) continue;
                if (!std.math.isFinite(value)) return error.InvalidModelMetadata;
                if (op == .max and value == 0) continue; // Softplus is nonnegative.
                dt = try b.bin(op, dt, try b.scalar(value));
            }
        }
        const decay = try b.u(.exp, try b.bin(.mul, dt, try b.u(.neg, try b.u(.exp, A))));
        // Factorized selective scan (sequence axis 0): S' = decay*S +
        // (dt*X) outer B; y = S' dot C + D*X. B/C heads are grouped.
        const y = try b.fop(.{ .scan_linear = .{ .axis = 0 } }, &.{ X, decay, dt, B, C, D }, &.{ seq, heads, head });
        const gwidth = try exactDiv(inner, groups);
        const gated = try b.bin(.mul, try b.reshape(y, &.{ seq, inner }), try b.u(.silu, z));
        const norm = try b.normalize(try b.reshape(gated, &.{ seq, groups, gwidth }), try b.reshape(try b.float(w_norm), &.{ groups, gwidth }), false);
        return s.project(try b.reshape(norm, &.{ seq, inner }), "out_proj");
    }

    fn deltaScan(s: Scope, x: Id) !Id {
        const b = s.b;
        const norm = try s.require("norm.weight");
        const dv = try nonzero(sizeAt(b.shape(norm), 0));
        const A = try b.float(try s.require("A_log"));
        const dt = try b.float(try s.require("dt_bias"));
        const vh = try nonzero(sizeAt(b.shape(A), 0));
        const zd = try std.math.mul(u64, vh, dv);
        const qkv = try s.project(x, "in_proj_qkv");
        const total = sizeAt(b.shape(qkv), 1);
        if (total <= zd or !sameShape(b.shape(A), .fromStatic(&.{vh})) or !sameShape(b.shape(A), b.shape(dt))) return error.InvalidScanShape;
        const qw = try exactDiv(total - zd, 2);
        const dk = try integer(b.cfg, "linear_key_head_dim") orelse dv;
        const kh = try exactDiv(qw, dk);
        _ = try exactDiv(vh, kh);
        if (try integer(b.cfg, "linear_num_key_heads")) |n| if (kh != n) return error.InvalidScanShape;
        if (try integer(b.cfg, "linear_num_value_heads")) |n| if (vh != n) return error.InvalidScanShape;
        if (try integer(b.cfg, "linear_value_head_dim")) |n| if (dv != n) return error.InvalidScanShape;
        const c = try b.boundary(try b.u(.silu, try b.depthwise(qkv, try s.require("conv1d.weight"), s.get("conv1d.bias"), 1)));
        const q = try b.reshape(try b.slice(c, 0, qw), &.{ seq, kh, dk });
        const k = try b.reshape(try b.slice(c, qw, qw), &.{ seq, kh, dk });
        const v = try b.reshape(try b.slice(c, 2 * qw, zd), &.{ seq, vh, dv });
        // L2 normalize Q/K and scale Q by 1/sqrt(key_dim).
        const qn = try s.l2(q, 1 / @sqrt(@as(f32, @floatFromInt(dk))));
        const kn = try s.l2(k, 1);
        const beta = try b.typedSigmoid(try s.project(x, "in_proj_b"));
        const a = try s.project(x, "in_proj_a");
        if (!sameShape(b.shape(a), sequenceShape(&.{ seq, vh })) or !sameShape(b.shape(a), b.shape(beta))) return error.InvalidScanShape;
        const decay = try b.u(.exp, try b.bin(.mul, try b.typedSoftplus(try b.boundary(try b.bin(.add, a, dt))), try b.u(.neg, try b.u(.exp, A))));
        // Delta scan: r=decay*S; S'=r + beta*K outer (V-Kᵀr); y=QᵀS'.
        const y = try b.fop(.{ .scan_linear = .{ .axis = 0, .delta_rule = true } }, &.{ qn, kn, v, decay, beta }, &.{ seq, vh, dv });
        const gate = try b.u(.sigmoid, try b.reshape(try s.project(x, "in_proj_z"), &.{ seq, vh, dv }));
        const gated = try b.boundary(try b.bin(.mul, try b.normalize(try b.boundary(y), norm, false), gate));
        return s.project(try b.reshape(gated, &.{ seq, zd }), "out_proj");
    }

    fn l2(s: Scope, x: Id, scale: f32) !Id {
        const b = s.b;
        const axis = b.shape(x).rank - 1;
        const sum = try b.reduce(try b.bin(.mul, x, x), axis, true, false);
        if (b.bf16Streams()) {
            const inv_width = 1 / @as(f32, @floatFromInt(sizeAt(b.shape(x), axis)));
            const mean = try b.bin(.mul, sum, try b.scalar(inv_width));
            const inv = try b.u(.rsqrt, try b.bin(.add, mean, try b.scalar(b.epsilon * inv_width)));
            const norm = try b.roundBf16(try b.bin(.mul, x, inv));
            const gain = if (scale == 1) @sqrt(inv_width) else inv_width;
            return b.roundBf16(try b.bin(.mul, norm, try b.roundBf16(try b.scalar(gain))));
        }
        const rsqrt = try b.u(.rsqrt, try b.bin(.add, sum, try b.scalar(b.epsilon)));
        return b.bin(.mul, x, if (scale == 1) rsqrt else try b.bin(.mul, rsqrt, try b.scalar(scale)));
    }

    fn attention(s: Scope, x: Id, layer_index: usize) !Id {
        const b = s.b;
        // Absolute position is also the append index for incremental KV state,
        // even at layers whose rotary span is empty.
        _ = try b.pos();
        const qp = try s.projection("q_proj");
        const kp = try s.projection("k_proj");
        const vp = try s.projection("v_proj");
        const q0 = try b.boundary(try b.matrix(x, qp));
        const k0 = try b.boundary(try b.matrix(x, kp));
        const v0 = try b.boundary(try b.matrix(x, vp));
        const bf16 = qp.bf16Ternary(b) and kp.bf16Ternary(b) and vp.bf16Ternary(b);
        const qnorm = s.get("q_norm.weight");
        const knorm = s.get("k_norm.weight");
        const qn_width = if (qnorm) |w| sizeAt(b.shape(w), 0) else 0;
        const qwidth = sizeAt(b.shape(q0), 1);
        const kwidth = sizeAt(b.shape(k0), 1);
        const vw = sizeAt(b.shape(v0), 1);
        const dim = try integer(b.cfg, "head_dim") orelse if (qn_width != 0) qn_width else try exactDiv(qwidth, try requiredInteger(b.cfg, "num_attention_heads"));
        const kv = try exactDiv(kwidth, dim);
        const hd = try integer(b.cfg, "num_attention_heads") orelse try exactDiv(qwidth, dim);
        if (try integer(b.cfg, "num_key_value_heads")) |n| if (kv != n) return error.InvalidAttentionShape;
        _ = try exactDiv(hd, kv);
        const value_dim = try exactDiv(vw, kv);
        const q_per_head = try exactDiv(qwidth, hd);
        const gate_proj = try s.projectionOptional("gate_proj");
        const doubled = q_per_head == try std.math.mul(u64, dim, 2);
        if ((!doubled and q_per_head != dim) or (doubled and gate_proj != null)) return error.InvalidAttentionShape;
        const qg = try b.reshape(q0, &.{ seq, hd, q_per_head });
        var q = if (doubled) try b.slice(qg, 0, dim) else qg;
        var k = try b.reshape(k0, &.{ seq, kv, dim });
        const v = try b.reshape(v0, &.{ seq, kv, value_dim });
        if (qnorm) |w| q = try b.boundary(try b.normalize(q, w, b.streams > 1));
        if (knorm) |w| k = try b.boundary(try b.normalize(k, w, b.streams > 1));
        const typ = try layerType(b.cfg, layer_index);
        const rope = try Rotary.init(b, dim, typ);
        if (rope) |r| {
            q = try r.apply(b, q, hd);
            k = try r.apply(b, k, kv);
        }
        if (bf16 or b.bf16Streams()) {
            // Offline BF16 ternary and BF16 HC projections use BF16 attention operands
            // and output, even though softmax and scratch buffers are f32.
            q = try b.roundBf16(q);
            k = try b.roundBf16(k);
        }
        const window = if (eql(typ, "sliding_attention")) try requiredInteger(b.cfg, "sliding_window") else 0;
        var ctx = try b.fop(.{ .sdpa = .{
            .kv_heads = std.math.cast(u32, kv) orelse return error.InvalidAttentionShape,
            .sliding_window = std.math.cast(u32, window) orelse return error.InvalidAttentionShape,
        } }, &.{ try b.transpose(q, &.{ 1, 0, 2 }), try b.transpose(k, &.{ 1, 0, 2 }), try b.transpose(v, &.{ 1, 0, 2 }) }, &.{ hd, seq, value_dim });
        if (bf16 or b.bf16Streams()) ctx = try b.roundBf16(ctx);
        var y = try b.transpose(ctx, &.{ 1, 0, 2 });
        if (doubled) {
            if (dim != value_dim) return error.InvalidAttentionShape;
            y = try b.boundary(try b.bin(.mul, y, try b.u(.sigmoid, try b.slice(qg, dim, dim))));
        }
        if (gate_proj) |p| {
            const gate = try b.matrix(x, p);
            if (sizeAt(b.shape(gate), 1) != hd) return error.InvalidAttentionShape;
            y = try b.bin(.mul, y, try b.reshape(try b.u(.sigmoid, gate), &.{ seq, hd, 1 }));
        }
        const flat = try b.reshape(y, &.{ seq, try std.math.mul(u64, hd, value_dim) });
        return s.project(if (s.get("attn_sub_norm.weight")) |w| try b.normalize(flat, w, false) else flat, "o_proj");
    }

    fn feedForward(layer: Scope, x: Id, i: usize) !Id {
        if (layer.get("mlp.gate.weight") != null) return layer.moe(x, i);
        if (layer.get("feed_forward.w1.weight") != null) return (try layer.child("feed_forward.")).dense(x, "w1", "w3", "w2", false);
        const mlp = try layer.child("mlp.");
        return mlp.dense(x, "gate_proj", "up_proj", "down_proj", eql(jsonText(layer.b.cfg, "hidden_act") orelse "", "relu2") or mlp.get("ffn_sub_norm.weight") != null);
    }

    fn dense(s: Scope, x: Id, gate_name: []const u8, up_name: []const u8, down_name: []const u8, relu2: bool) !Id {
        const b = s.b;
        const gate = try s.project(x, gate_name);
        var h = if (relu2) try b.u(.relu, gate) else try b.u(.silu, gate);
        if (relu2) h = try b.bin(.mul, h, h);
        if (try s.projectionOptional(up_name)) |p| {
            const up = try b.matrix(x, p);
            if (!sameShape(b.shape(up), b.shape(h))) return error.InvalidFeedForwardShape;
            h = try b.boundary(try b.bin(.mul, try b.boundary(h), up));
        } else if (!relu2) return error.MissingProjection;
        if (s.get("ffn_sub_norm.weight")) |w| h = try b.normalize(h, w, false);
        return s.project(h, down_name);
    }

    fn hyper(s: Scope, x: Id, inject: bool) !struct { mixed: Id, inject: ?Id } {
        const b = s.b;
        const norm = try b.perStreamNorm(x, try s.require("hc_norm.weight"));
        const inv = try b.scalar(1 / @as(f32, @floatFromInt(b.streams)));
        const lo = try b.u(.silu, try b.bin(.mul, try s.project(norm, "input_mix_weight_down"), inv));
        const hi = try b.u(.sigmoid, try b.matrix(lo, try s.projection("input_mix_weight_up")));
        if (!sameShape(b.shape(hi), b.shape(norm))) return error.InvalidResidualShape;
        const stream_values = try b.reshape(try b.bin(.mul, norm, hi), &.{ seq, b.streams, b.width });
        const mixed = try b.boundary(try b.bin(.mul, try b.reduce(stream_values, 1, false, false), inv));
        const weight = if (inject) try s.project(norm, "block_inject_weight") else return .{ .mixed = mixed, .inject = null };
        if (sizeAt(b.shape(weight), 1) != b.streams) return error.InvalidResidualShape;
        const gain = try b.bin(.mul, try b.u(.sigmoid, try b.bin(.mul, weight, inv)), try b.scalar(2));
        return .{ .mixed = mixed, .inject = try b.reshape(gain, &.{ seq, b.streams, 1 }) };
    }

    fn ple(layer: Scope, residual: Id, token: Id) !Id {
        const b = layer.b;
        const table = b.checkpoint.hple orelse return error.MissingHple;
        if (b.used_hple) return error.MultipleHpleConsumers;
        b.used_hple = true;
        const s = try layer.child("ple.");
        const multipliers = try s.require("ple_embedding.layer_multipliers");
        const offsets = try s.require("ple_embedding.ngram_heads_offsets");
        const moduli = try s.require("ple_embedding.ngram_heads_vocab_sizes");
        const weights = b.checkpoint.weights.entries();
        for ([_]Id{ multipliers, offsets, moduli }) |id| if (!weights[id].wire_i64 or weights[id].storage_shape.rank != 1) return error.InvalidHpleIndexShape;
        const heads = try nonzero(sizeAt(weights[offsets].storage_shape, 0));
        const order = try nonzero(sizeAt(weights[multipliers].storage_shape, 0));
        if (order < 2 or !sameShape(weights[offsets].storage_shape, weights[moduli].storage_shape)) return error.InvalidHpleIndexShape;
        if (try integer(b.cfg, "heads_per_ngram")) |n| if (heads != try std.math.mul(u64, order - 1, n)) return error.InvalidHpleIndexShape;
        const tw = try std.math.mul(u64, table.width, heads);
        const table_id = try b.g.addValue(table.desc);
        const eos = try integer(b.cfg, "eos_token_id") orelse 0;
        const pad = try b.literal(u32, &.{std.math.cast(u32, eos) orelse return error.InvalidModelMetadata}, &.{});
        // HPLE gather variant, selected by its table codec: n-gram gather
        // over the token sequence with signed (little-endian i64) multipliers,
        // offsets and moduli. EOS terminates lookback; row payloads stay mapped.
        const raw = try b.boundary(try b.fop(.{ .gather = .{} }, &.{ table_id, token, multipliers, offsets, moduli, pad }, &.{ seq, tw }));
        const key = try b.perStreamNorm(try s.project(raw, "key_proj"), try s.require("norm_key.weight"));
        const query = try b.perStreamNorm(residual, try s.require("norm_query.weight"));
        const full = try std.math.mul(u64, b.width, b.streams);
        const dot = try b.reduce(try b.reshape(try b.bin(.mul, key, query), &.{ seq, b.streams, b.width }), 2, true, false);
        const score = try b.bin(.mul, dot, try b.scalar(1 / @sqrt(@as(f32, @floatFromInt(b.width)))));
        // Sign-preserving square root with the exported floor for nonzero
        // scores. Use a safe denominator so a zero score yields exactly zero.
        const abs = try b.u(.abs, score);
        const safe_abs = try b.emit(.{ .where = {} }, &.{ abs, abs, try b.scalar(1) }, .f32, b.shape(score));
        const sign = try b.bin(.div, score, safe_abs);
        const root = try b.u(.sqrt, try b.bin(.max, abs, try b.scalar(1e-6)));
        const gain = try b.u(.sigmoid, try b.bin(.mul, sign, root));
        const val = try b.reshape(try s.project(raw, "value_proj"), &.{ seq, 1, b.width });
        const gated = try b.fop(.{ .binary = .mul }, &.{ gain, val }, &.{ seq, b.streams, b.width });
        const flat = try b.reshape(try b.boundary(gated), &.{ seq, full });
        const norm = try b.perStreamNorm(flat, try s.require("norm_conv.weight"));
        const conv = try b.depthwise(norm, try s.require("conv1d.weight"), s.get("conv1d.bias"), std.math.cast(u32, order) orelse return error.InvalidHpleIndexShape);
        return b.boundary(try b.bin(.add, try b.boundary(try b.bin(.add, residual, flat)), try b.boundary(try b.u(.silu, conv))));
    }

    fn moe(layer: Scope, x: Id, layer_index: usize) !Id {
        const b = layer.b;
        const mlp = try layer.child("mlp.");
        const logits = try b.matrix(x, try mlp.projection("gate"));
        const experts = try nonzero(sizeAt(b.shape(logits), 1));
        const used = try nonzero(try requiredInteger(b.cfg, "num_experts_per_tok"));
        if (used > experts or experts > b.checkpoint.weights.entries().len or experts > std.math.maxInt(u32)) return error.InvalidExpertCount;
        if (try integer(b.cfg, "num_experts")) |n| if (n != experts) return error.InvalidExpertCount;
        const max = try b.reduce(logits, 1, true, true);
        const exps = try b.u(.exp, try b.bin(.sub, logits, max));
        const router = try b.bin(.div, exps, try b.reduce(exps, 1, true, false));
        const ids = try b.emit(.{ .topk = .{ .k = @intCast(used) } }, &.{router}, .u32, sequenceShape(&.{ seq, used }));
        // Row-wise gather: the leading sequence dimension of ids selects
        // within the matching router row, rather than forming an outer batch.
        var scores = try b.fop(.{ .gather = .{ .axis = -1 } }, &.{ router, ids }, &.{ seq, used });
        if (try flag(b.cfg, "norm_topk_prob", true)) scores = try b.bin(.div, scores, try b.bin(.max, try b.reduce(scores, 1, true, false), try b.scalar(1e-12)));
        const routes = try b.reshape(scores, &.{ seq, used, 1 });
        const rooted = try mlp.child("experts.");
        const flat = try from(b, "").numbered("layers.", layer_index);
        const separate = try flat.child("experts.");
        const bank = if (rooted.get("0.gate_up.trellis") != null) rooted else separate;
        const first = try (try bank.numbered("", 0)).projection("gate_up");
        const ff = try exactDiv(sizeAt(b.shape(first.weight), 0), 2);
        if (try integer(b.cfg, "moe_intermediate_size")) |n| if (n != ff) return error.InvalidExpertShape;
        const fused = try bank.routed(x, "gate_up", ids, experts, used, ff * 2);
        const gate = try b.u(.silu, try b.slice(fused, 0, ff));
        const gated = try b.boundary(try b.bin(.mul, gate, try b.slice(fused, ff, ff)));
        const combined = try bank.routed(gated, "down", ids, experts, used, b.width);
        const routed_sum = try b.reduce(try b.bin(.mul, combined, routes), 1, false, false);
        if (try mlp.projectionOptional("shared_expert_gate")) |p| {
            const shared = try (try mlp.child("shared_expert.")).dense(x, "gate_proj", "up_proj", "down_proj", false);
            const strength = try b.boundary(try b.matrix(x, p));
            if (!sameShape(b.shape(strength), sequenceShape(&.{ seq, 1 }))) return error.InvalidExpertShape;
            return b.boundary(try b.bin(.add, routed_sum, try b.bin(.mul, shared, try b.u(.sigmoid, strength))));
        }
        return b.boundary(routed_sum);
    }

    fn routed(s: Scope, x: Id, name: []const u8, routes: Id, experts: u64, top_k: u64, out: u64) !Id {
        const b = s.b;
        const xs = b.shape(x);
        const width = sizeAt(xs, xs.rank - 1);
        // Keep the structural per-expert representation for shapes that do
        // not fit the packed Hadamard matrix ABI. Loading a graph does not
        // require every backend to have an executable schedule for it.
        if (width % 128 != 0 or out % 128 != 0) {
            var sum: ?Id = null;
            for (0..experts) |i| {
                const w = try (try s.numbered("", i)).projection(name);
                if (w.bias != null or !sameShape(b.shape(w.weight), .fromStatic(&.{ out, width }))) return error.InvalidExpertShape;
                var args: Operands = .{};
                args.add(x);
                args.add(w.weight);
                args.add(routes);
                args.add(try b.range(i, 1));
                w.addPartners(&args);
                const y = try b.fop(.{ .grouped_matmul = .{ .groups_axis = 1 } }, args.slice(), &.{ seq, top_k, out });
                sum = if (sum) |prior| try b.bin(.add, prior, y) else y;
            }
            return sum orelse error.InvalidExpertCount;
        }
        // Descriptor columns: trellis byte offset, rate×2, input sign offset,
        // output sign offset, optional output scale byte offset (UINT_MAX if
        // absent). Metadata vectors in this bank are little-endian FP16.
        const a = b.arena();
        const metadata = try a.alloc(u32, try std.math.mul(usize, @intCast(experts), 5));
        var pieces: std.ArrayList(Id) = .empty;
        var bytes: u32 = 0;
        for (0..experts) |i| {
            const expert = try s.numbered("", i);
            const w = try expert.projection(name);
            if (w.bias != null or !sameShape(b.shape(w.weight), .fromStatic(&.{ out, width }))) return error.InvalidExpertShape;
            const desc = b.g.values.items[w.weight];
            const codec = std.enums.fromInt(CodecId, desc.codec_id) orelse return error.UnsupportedTrellis;
            const rate = @import("../core/quant_codec.zig").exl3Rate(codec) orelse return error.UnsupportedTrellis;
            const row = metadata[i * 5 ..][0..5];
            row.* = .{ bytes, rate, 0, 0, std.math.maxInt(u32) };
            const wire = b.checkpoint.weights.entries();
            if (desc.storage_bytes % 4 != 0) return error.InvalidStorageSize;
            try pieces.append(a, w.weight);
            bytes = try std.math.add(u32, bytes, std.math.cast(u32, desc.storage_bytes) orelse return error.InvalidStorageSize);
            if (w.n_sidecars < 2) return error.InvalidExpertShape;
            for (w.sidecars[0..@min(w.n_sidecars, 3)], 0..) |id, j| {
                const partner = wire[id];
                if (j == 2 and partner.desc.dtype != .f16 and partner.name.len >= 4 and
                    (std.mem.endsWith(u8, partner.name, ".mcg") or std.mem.endsWith(u8, partner.name, ".mul1"))) break;
                const columns = if (j == 0) width else out;
                if (partner.desc.dtype != .f16 or partner.desc.storage_bytes != 2 * columns or !sameShape(partner.desc.shape, .fromStatic(&.{columns}))) return error.InvalidExpertShape;
                row[2 + j] = bytes;
                try pieces.append(a, id);
                bytes = try std.math.add(u32, bytes, std.math.cast(u32, partner.desc.storage_bytes) orelse return error.InvalidStorageSize);
            }
        }
        const bank = try b.g.addValue(.{ .id = undefined, .kind = .weight, .dtype = .u8, .shape = .fromStatic(&.{bytes}) });
        try b.banks.append(a, .{ .id = bank, .pieces = pieces.items });
        const meta = try b.literal(u32, metadata, &.{ experts, 5 });
        const rotated = try b.fop(.{ .orth_transform = .{ .kind = .had128 } }, &.{ x, bank, routes, meta }, &.{ seq, top_k, width });
        const product = try b.fop(.{ .grouped_matmul = .{ .groups_axis = 1 } }, &.{ rotated, bank, routes, meta }, &.{ seq, top_k, out });
        return b.boundary(try b.fop(.{ .orth_transform = .{ .kind = .had128, .inverse = true } }, &.{ product, bank, routes, meta }, &.{ seq, top_k, out }));
    }
};

fn layerType(config: ?std.json.Value, i: usize) ![]const u8 {
    const types = member(config, "layer_types") orelse return "full_attention";
    if (types != .array or i >= types.array.items.len or types.array.items[i] != .string) return error.InvalidModelMetadata;
    return types.array.items[i].string;
}

const Rotary = struct {
    size: u64,
    rotated: u64,
    partner: Id,
    cos: Id,
    sin: Id,

    fn init(b: *Lower, dim: u64, layer_type: []const u8) !?Rotary {
        const all = member(b.cfg, "rope_parameters");
        const specific = member(all, layer_type);
        const params = specific orelse all orelse b.cfg;
        const factor = try number(params, "partial_rotary_factor", try number(b.cfg, "partial_rotary_factor", 1));
        const base = try number(params, "rope_theta", try number(b.cfg, "rope_theta", 10_000));
        if (factor < 0 or factor > 1 or base <= 0 or dim > 65_536) return error.InvalidRope;
        if (jsonText(params, "rope_type")) |kind| if (!eql(kind, "default")) return error.UnsupportedRope;
        const active: u64 = @intFromFloat(@as(f64, @floatFromInt(dim)) * factor);
        if (active == 0) return null;
        if (active % 2 != 0 or dim % 2 != 0) return error.InvalidRope;
        // Per-layer RoPE settings use full-head half-pairs, with zero
        // frequency on the unused pairs. A global partial factor instead
        // rotates a contiguous prefix and leaves the tail unmodified.
        const span = if (specific != null) dim else active;
        const half = span / 2;
        const a = b.checkpoint.weights.arena.child_allocator;
        const freqs = try a.alloc(f32, @intCast(span));
        defer a.free(freqs);
        const signs = try a.alloc(f32, @intCast(span));
        defer a.free(signs);
        const partner = try a.alloc(u32, @intCast(span));
        defer a.free(partner);
        for (freqs, signs, partner, 0..) |*f, *sign, *p, j| {
            const bin = j % half;
            const exponent = -@as(f64, @floatFromInt(bin)) / @as(f64, @floatFromInt(half));
            f.* = if (bin >= active / 2) 0 else @floatCast(std.math.pow(f64, base, exponent));
            if (!std.math.isFinite(f.*)) return error.InvalidRope;
            sign.* = if (j < half) -1 else 1;
            p.* = @intCast((j + half) % span);
        }
        const pos = try b.reshape(try b.float(try b.pos()), &.{ seq, 1, 1 });
        const angle = try b.fop(.{ .binary = .mul }, &.{ pos, try b.literal(f32, freqs, &.{span}) }, &.{ seq, 1, span });
        return .{
            .size = dim,
            .rotated = span,
            .partner = try b.literal(u32, partner, &.{span}),
            .cos = try b.u(.cos, angle),
            .sin = try b.bin(.mul, try b.u(.sin, angle), try b.literal(f32, signs, &.{span})),
        };
    }

    fn apply(r: Rotary, b: *Lower, x: Id, heads: u64) !Id {
        const prefix = try b.slice(x, 0, r.rotated);
        const paired = try b.fop(.{ .gather = .{ .axis = -1 } }, &.{ prefix, r.partner }, &.{ seq, heads, r.rotated });
        const rotated = try b.bin(.add, try b.bin(.mul, prefix, r.cos), try b.bin(.mul, paired, r.sin));
        if (r.rotated == r.size) return rotated;
        const tail = try b.slice(x, r.rotated, r.size - r.rotated);
        return b.fop(.{ .pad_slice_reshape = .{ .kind = .concat, .axis = -1 } }, &.{ rotated, tail }, &.{ seq, heads, r.size });
    }
};

const testing = std.testing;

const MockFile = struct {
    header: []const u8,
    size: u64,
    reads: u8 = 0,
    opened: bool = false,

    const vtable: FileIo.VTable = .{
        .open_read = open,
        .close = close,
        .file_size = sizeOf,
        .pread_all = pread,
        .map_read_only = map,
    };

    fn open(ctx: *anyopaque, path: []const u8) !*anyopaque {
        const self: *MockFile = @ptrCast(@alignCast(ctx));
        if (self.opened or !eql(path, "weights")) return error.UnexpectedOpen;
        self.opened = true;
        return ctx;
    }

    fn close(ctx: *anyopaque, handle: *anyopaque) void {
        std.debug.assert(ctx == handle);
        const self: *MockFile = @ptrCast(@alignCast(ctx));
        std.debug.assert(self.opened);
        self.opened = false;
    }

    fn sizeOf(ctx: *anyopaque, handle: *anyopaque) !u64 {
        const self: *MockFile = @ptrCast(@alignCast(ctx));
        if (ctx != handle or !self.opened) return error.UnexpectedSize;
        return self.size;
    }

    fn pread(ctx: *anyopaque, handle: *anyopaque, offset: u64, dst: []u8) !void {
        const self: *MockFile = @ptrCast(@alignCast(ctx));
        if (ctx != handle or !self.opened) return error.UnexpectedRead;
        switch (self.reads) {
            0 => {
                if (offset != 0 or dst.len != 8) return error.UnexpectedRead;
                std.mem.writeInt(u64, dst[0..8], self.header.len, .little);
            },
            1 => {
                if (offset != 8 or dst.len != self.header.len) return error.UnexpectedRead;
                @memcpy(dst, self.header);
            },
            else => return error.PayloadRead,
        }
        self.reads += 1;
    }

    fn map(_: *anyopaque, _: *anyopaque, _: usize) !pal.MappedRegion {
        return error.UnexpectedMap;
    }

    fn fileIo(self: *MockFile) FileIo {
        return .{ .ctx = self, .vtable = &vtable };
    }
};

test "PAL reads only header and binds owned names at absolute 64-bit shard offsets" {
    var header = (
        \\{"s\u0063alar":{"dtype":"I16","data_offsets":[4294967296,4294967298],"shape":[]},"__metadata__":{"note":"valu\u0065"},"big":{"shape":[4294967296],"dtype":"U8","data_offsets":[0,4294967296]}}
    ).*;
    var file: MockFile = .{ .header = &header, .size = 8 + @as(u64, header.len) + 4294967298 };
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const input = try graph.addValue(.{ .id = ir.invalid_id, .dtype = .f32, .shape = .{}, .kind = .input });
    {
        var weights = try readHeader(testing.allocator, file.fileIo(), "weights", .{ .storage_shard = 4 });
        defer weights.deinit();
        @memset(&header, ' ');
        try testing.expectEqual(2, file.reads);
        try testing.expect(!file.opened);
        try testing.expectEqualStrings("value", weights.metadata("note").?);
        try testing.expectEqualStrings("scalar", weights.entries()[0].name);
        const scalar = weights.get("scalar").?.desc;
        try testing.expectEqual(ir.invalid_id, scalar.id);
        try testing.expectEqual(file.size - 2, scalar.storage_offset);
        try testing.expectEqual(2, scalar.storage_bytes);
        try testing.expectEqual(4, scalar.storage_shard);
        try testing.expectEqual(0, scalar.shape.rank);
        const ids = try weights.addToGraph(&graph);
        try testing.expectEqual(1, ids.get("scalar").?);
        try testing.expectEqual(2, ids.get("big").?);
        try testing.expectEqual(null, ids.get("absent"));
        try testing.expectEqual(null, ids.idAt(2));
        try testing.expectEqual(input + 1, ids.idAt(0).?);
        try testing.expectEqual(ir.invalid_id, weights.entries()[0].desc.id);
    }
    try testing.expectEqual(1, graph.values.items[1].id);
    try testing.expectEqual(file.size - 2, graph.values.items[1].storage_offset);
    try testing.expectEqual(.weight, graph.values.items[1].kind);
    try testing.expectEqual(0, graph.graph_inputs.items.len);
    try testing.expectEqual(0, graph.nodes.items.len);
    try graph.validate();
}

test "EXL3 mul1 codec preserves physical trellis and separate scale bindings" {
    const header =
        \\{"proj.trellis":{"dtype":"I16","shape":[2,1,24],"data_offsets":[0,96]},"proj.suh":{"dtype":"BF16","shape":[32],"data_offsets":[96,160]},"proj.svh":{"dtype":"F16","shape":[16],"data_offsets":[160,192]},"proj.mul1":{"dtype":"I32","shape":[],"data_offsets":[192,196]}}
    ;
    var weights = try parseHeader(testing.allocator, header, 8 + header.len + 196, .{});
    defer weights.deinit();
    const trellis = weights.get("proj.trellis").?;
    try testing.expectEqual(ir.DType.i16, trellis.storage_dtype);
    try testing.expectEqual(ir.Shape.fromStatic(&.{ 2, 1, 24 }), trellis.storage_shape);
    try testing.expectEqual(ir.Shape.fromStatic(&.{ 16, 32 }), trellis.desc.shape);
    try testing.expectEqual(ir.DType.packed_quant, trellis.desc.dtype);
    try testing.expectEqual(@backingInt(CodecId.exl3_mul1_r3), trellis.desc.codec_id);
    try testing.expectEqual(ir.DType.bf16, weights.get("proj.suh").?.desc.dtype);
    try testing.expectEqual(ir.DType.f16, weights.get("proj.svh").?.desc.dtype);

    const unsupported =
        \\{"__metadata__":{"codebook":"mul1"},"proj.trellis":{"dtype":"U16","shape":[1,1,16],"data_offsets":[0,32]},"proj.suh":{"dtype":"F16","shape":[16],"data_offsets":[32,64]},"proj.svh":{"dtype":"F16","shape":[16],"data_offsets":[64,96]}}
    ;
    var raw = try parseHeader(testing.allocator, unsupported, 8 + unsupported.len + 96, .{});
    defer raw.deinit();
    try testing.expectEqual(ir.DType.u16, raw.get("proj.trellis").?.desc.dtype);
}

test "FP8 and explicit NVFP4 codecs preserve raw scales and unmarked bytes" {
    const header =
        \\{"x.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[0,16]},"x.weight_scale":{"dtype":"F8_E4M3FN","shape":[2,1],"data_offsets":[16,18]},"x.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[18,22]},"raw":{"dtype":"U8","shape":[8],"data_offsets":[22,30]},"f4":{"dtype":"F4_E2M1","shape":[16],"data_offsets":[30,38]},"e5":{"dtype":"F8_E5M2","shape":[],"data_offsets":[38,39]}}
    ;
    var weights = try parseHeader(testing.allocator, header, 8 + header.len + 39, .{ .nvfp4_weights = &.{"x.weight"} });
    defer weights.deinit();
    const nv = weights.get("x.weight").?;
    try testing.expectEqual(ir.Shape.fromStatic(&.{ 2, 8 }), nv.storage_shape);
    try testing.expectEqual(ir.Shape.fromStatic(&.{ 2, 16 }), nv.desc.shape);
    try testing.expectEqual(@backingInt(CodecId.nvfp4_e2m1), nv.desc.codec_id);
    try testing.expectEqual(16, nv.desc.storage_bytes);
    const scale = weights.get("x.weight_scale").?;
    try testing.expectEqual(ir.DType.f8_e4m3, scale.storage_dtype);
    try testing.expectEqual(@backingInt(CodecId.fp8_e4m3), scale.desc.codec_id);
    try testing.expectEqual(@backingInt(CodecId.fp8_e5m2), weights.get("e5").?.desc.codec_id);
    try testing.expectEqual(ir.DType.f32, weights.get("x.weight_scale_2").?.desc.dtype);
    try testing.expectEqual(ir.DType.u8, weights.get("raw").?.desc.dtype);
    try testing.expectEqual(ir.DType.f4_e2m1, weights.get("f4").?.desc.dtype);
}

test "checkpoint recognizes cross-shard trellis scales without guessing the encoding of generic U8" {
    const trellis_header =
        \\{"__metadata__":{"codebook":"mul1"},"proj.trellis":{"dtype":"I16","shape":[1,1,32],"data_offsets":[0,64]}}
    ;
    const sidecar_header =
        \\{"proj.suh":{"dtype":"F16","shape":[16],"data_offsets":[0,32]},"proj.svh":{"dtype":"F16","shape":[16],"data_offsets":[32,64]},"ordinary.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[64,80]},"ordinary.weight_scale":{"dtype":"F32","shape":[],"data_offsets":[80,84]}}
    ;
    var a = try parseHeader(testing.allocator, trellis_header, 8 + trellis_header.len + 64, .{ .storage_shard = 3 });
    defer a.deinit();
    var b = try parseHeader(testing.allocator, sidecar_header, 8 + sidecar_header.len + 84, .{ .storage_shard = 7 });
    defer b.deinit();
    try testing.expectEqual(.i16, a.entries()[0].desc.dtype);
    var checkpoint = Checkpoint.init(testing.allocator);
    defer checkpoint.deinit();
    try checkpoint.addShard(&a);
    try checkpoint.addShard(&b);
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    try testing.expectEqual(null, try checkpoint.build(&graph, null, null));
    const values = graph.values.items;
    try testing.expectEqual(.packed_quant, values[0].dtype);
    try testing.expectEqual(ir.Shape.fromStatic(&.{ 16, 16 }), values[0].shape);
    try testing.expectEqual(@backingInt(CodecId.exl3_mul1_r4), values[0].codec_id);
    try testing.expectEqual(3, values[0].storage_shard);
    try testing.expectEqual(64, values[0].storage_bytes);
    try testing.expectEqual(7, values[1].storage_shard);
    try testing.expectEqual(.u8, values[3].dtype);
    try verifySsa(&graph);
}

test "structural SSA verification rejects a forward reference and duplicate producer" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const x = try graph.addValue(.{ .id = undefined, .kind = .input, .dtype = .f32, .shape = .{} });
    const y = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .{} });
    const z = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .{} });
    try graph.graph_inputs.append(graph.allocator, x);
    try graph.graph_outputs.append(graph.allocator, z);
    _ = try graph.addNode(.{ .unary = .neg }, &.{y}, z);
    _ = try graph.addNode(.{ .unary = .abs }, &.{x}, y);
    try testing.expectError(error.UseBeforeDefinition, verifySsa(&graph));
    std.mem.swap(ir.Node, &graph.nodes.items[0], &graph.nodes.items[1]);
    for (graph.nodes.items, 0..) |*n, i| n.id = @intCast(i);
    try verifySsa(&graph);
    _ = try graph.addNode(.{ .unary = .relu }, &.{x}, z);
    try testing.expectError(error.DuplicateOutputDef, verifySsa(&graph));
}

test "reject malformed header, overflowing or invalid spans and non-contiguous payload" {
    const cases = .{
        .{ error.InvalidHeader, " {}", 0 },
        .{ error.DuplicateTensor, "{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]},\"\\u0078\":{}}", 0 },
        .{ error.DuplicateField, "{\"x\":{\"dtype\":\"U8\",\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]}}", 1 },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[1.0],\"data_offsets\":[0,1]}}", 1 },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,18446744073709551616]}}", 1 },
        .{ error.ShapeOverflow, "{\"x\":{\"dtype\":\"I16\",\"shape\":[18446744073709551615],\"data_offsets\":[0,0]}}", 0 },
        .{ error.InvalidOffsets, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[1,0]}}", 1 },
        .{ error.InvalidOffsets, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,2]}}", 1 },
        .{ error.SizeMismatch, "{\"x\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,1]}}", 1 },
        .{ error.DiscontinuousPayload, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[1,2]}}", 2 },
        .{ error.DiscontinuousPayload, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]},\"y\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]}}", 1 },
        .{ error.DiscontinuousPayload, "{}", 1 },
        .{ error.UnsupportedRank, "{\"x\":{\"dtype\":\"U8\",\"shape\":[0,0,0,0,0,0,0],\"data_offsets\":[0,0]}}", 0 },
        .{ error.UnsupportedDType, "{\"x\":{\"dtype\":\"F8_E8M0\",\"shape\":[],\"data_offsets\":[0,1]}}", 1 },
        .{ error.UnalignedSubByteTensor, "{\"x\":{\"dtype\":\"F4\",\"shape\":[3],\"data_offsets\":[0,2]}}", 2 },
    };
    inline for (cases) |case| try testing.expectError(case[0], parseHeader(testing.allocator, case[1], 8 + case[1].len + case[2], .{}));

    var file: MockFile = .{ .header = "{}", .size = 9 };
    try testing.expectError(error.TruncatedHeader, readHeader(testing.allocator, file.fileIo(), "weights", .{}));
    try testing.expectEqual(1, file.reads);
    try testing.expect(!file.opened);
}
