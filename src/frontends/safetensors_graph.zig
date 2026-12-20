//! Header-only safetensors to ZordIR weight bindings. No payload reads, mappings,
//! model topology, or decoder setup. The caller retains access to each shard.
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

const dtypes = std.StaticStringMap(ir.DType).initComptime(.{
    .{ "BOOL", .bool_ },
    .{ "U8", .u8 },
    .{ "I8", .i8 },
    .{ "U16", .u16 },
    .{ "I16", .i16 },
    .{ "U32", .u32 },
    .{ "I32", .i32 },
    .{ "F16", .f16 },
    .{ "BF16", .bf16 },
    .{ "F32", .f32 },
    .{ "F8_E4M3", .f8_e4m3 },
    .{ "F8_E4M3FN", .f8_e4m3 },
    .{ "F8_E5M2", .f8_e5m2 },
    .{ "F4", .f4_e2m1 },
    .{ "F4_E2M1", .f4_e2m1 },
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
    var dtype: ?ir.DType = null;
    var shape: ?ir.Shape = null;
    var offsets: ?[2]u64 = null;
    while (try scanner.peekNextTokenType() != .object_end) {
        switch (try nextMappedString(TensorField, fields, scanner, allocator, header_len) orelse return error.UnknownTensorField) {
            .dtype => {
                if (dtype != null) return error.DuplicateField;
                dtype = try nextMappedString(ir.DType, dtypes, scanner, allocator, header_len) orelse return error.UnsupportedDType;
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
    const dt = dtype orelse return error.MissingTensorField;
    const dims = shape orelse return error.MissingTensorField;
    const range = offsets orelse return error.MissingTensorField;
    if (range[0] > range[1] or range[1] > file_size - data_offset) return error.InvalidOffsets;
    const bytes = range[1] - range[0];
    if (bytes != try storageBytes(dt, dims)) return error.SizeMismatch;
    return .{
        .name = name,
        .storage_shape = dims,
        .storage_dtype = dt,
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
    const logical = ir.Shape.fromStatic(&.{ n, k });
    if (logical.staticElems() == null) return error.ShapeOverflow;
    setCodec(entry, codec, logical);
}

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
