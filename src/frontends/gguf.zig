//! GGUF v2/v3 header reader and single-token ZordIR frontend. Parsing only
//! retains the header; external weight bindings are absolute file byte ranges.
const std = @import("std");
const v2 = @import("v2");
const pal = v2.pal;
const ir = v2.ir;
const quant = v2.quant_codec;
const Allocator = std.mem.Allocator;
pub const CodecId = quant.CodecId;

pub const ValueType = enum(u32) {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,

    fn minBytes(self: ValueType) u64 {
        return switch (self) {
            .u8, .i8, .bool => 1,
            .u16, .i16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64, .string => 8,
            .array => 12,
        };
    }
};

pub const Value = union(ValueType) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    string: []const u8,
    array: struct { elem_type: ValueType, items: []const Value },
    u64: u64,
    i64: i64,
    f64: f64,

    pub fn asUnsigned(self: Value) ?u64 {
        return switch (self) {
            .u8, .u16, .u32, .u64 => |v| v,
            .i8, .i16, .i32, .i64 => |v| std.math.cast(u64, v),
            else => null,
        };
    }
};

/// GGML file IDs are distinct from the stable core CodecIds. Formats without
/// an IR codec remain inspectable as GGUF tensors, not executable bindings.
pub const QuantType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    q1_0 = 41,
    q2_0 = 42,

    pub fn codecId(self: QuantType) ?CodecId {
        return switch (self) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .q4_0 => .gguf_q4_0,
            .q8_0 => .gguf_q8_0,
            .q2_k => .gguf_q2_k,
            .q3_k => .gguf_q3_k,
            .q4_k => .gguf_q4_k,
            .q5_k => .gguf_q5_k,
            .q6_k => .gguf_q6_k,
            .iq1_m => .gguf_iq1_m,
            .iq2_xxs => .gguf_iq2_xxs,
            .iq2_xs => .gguf_iq2_xs,
            .iq4_nl => .gguf_iq4_nl,
            else => null,
        };
    }

    pub fn geometry(self: QuantType) quant.BlockGeometry {
        const pair: struct { u32, u32 } = switch (self) {
            .i8 => .{ 1, 1 },
            .f16, .bf16, .i16 => .{ 1, 2 },
            .f32, .i32 => .{ 1, 4 },
            .i64, .f64 => .{ 1, 8 },
            .q4_0, .iq4_nl => .{ 32, 18 },
            .q4_1 => .{ 32, 20 },
            .q5_0 => .{ 32, 22 },
            .q5_1 => .{ 32, 24 },
            .q8_0 => .{ 32, 34 },
            .q8_1 => .{ 32, 36 },
            .q2_k => .{ 256, 84 },
            .q3_k, .iq3_s => .{ 256, 110 },
            .q4_k => .{ 256, 144 },
            .q5_k => .{ 256, 176 },
            .q6_k => .{ 256, 210 },
            .q8_k => .{ 256, 292 },
            .iq2_xxs, .tq2_0 => .{ 256, 66 },
            .iq2_xs => .{ 256, 74 },
            .iq3_xxs => .{ 256, 98 },
            .iq1_s => .{ 256, 50 },
            .iq2_s => .{ 256, 82 },
            .iq4_xs => .{ 256, 136 },
            .iq1_m => .{ 256, 56 },
            .tq1_0 => .{ 256, 54 },
            .mxfp4 => .{ 32, 17 },
            .nvfp4 => .{ 64, 36 },
            .q1_0 => .{ 128, 18 },
            .q2_0 => .{ 64, 18 },
        };
        return .{ .block_elems = pair[0], .block_bytes = pair[1] };
    }

    fn tensorBytes(self: QuantType, dims: []const u64) !u64 {
        var bytes = try self.geometry().rowBytes(dims[0]);
        for (dims[1..]) |dim| bytes = try std.math.mul(u64, bytes, dim);
        return bytes;
    }
};

pub fn codecIdFromGgml(raw: u32) ?CodecId {
    return (std.enums.fromInt(QuantType, raw) orelse return null).codecId();
}

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    /// GGML lists the contiguous axis first (e.g. [in, out, expert]).
    dims: [4]u64,
    qtype: QuantType,
    rel_offset: u64,
    abs_offset: u64,
    byte_size: u64,
};

/// Owns the metadata/table, does not retain the PAL handle or the source slice.
pub const GgufFile = struct {
    arena: std.heap.ArenaAllocator,
    version: u32,
    endian: std.builtin.Endian,
    file_size: u64,
    alignment: u64,
    data_offset: u64,
    metadata: std.StringHashMapUnmanaged(Value),
    tensors: []const TensorInfo,
    tensor_indices: std.StringHashMapUnmanaged(usize),

    pub fn deinit(self: *GgufFile) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn tensor(self: *const GgufFile, name: []const u8) ?*const TensorInfo {
        return &self.tensors[self.tensor_indices.get(name) orelse return null];
    }

    /// general.architecture is consulted only as the prefix of metadata keys.
    pub fn modelMetadata(self: *const GgufFile, suffix: []const u8) ?Value {
        const prefix = switch (self.metadata.get("general.architecture") orelse return null) {
            .string => |s| s,
            else => return null,
        };
        var iter = self.metadata.iterator();
        while (iter.next()) |entry| {
            const key = entry.key_ptr.*;
            if (key.len <= prefix.len or key[prefix.len] != '.' or !std.mem.startsWith(u8, key, prefix)) continue;
            if (std.mem.eql(u8, key[prefix.len + 1 ..], suffix)) return entry.value_ptr.*;
        }
        return null;
    }
};

/// Streaming PAL I/O with bounded read-ahead; no tensor payload is retained or
/// mapped. The final buffered read can include the first few bytes of weights.
pub fn parseFromFile(allocator: Allocator, io: pal.FileIo, path: []const u8) !GgufFile {
    const handle = try io.openRead(path);
    defer io.close(handle);
    return parse(allocator, .{ .file = .{ .io = io, .handle = handle } }, try io.fileSize(handle));
}

pub fn parseFromSlice(allocator: Allocator, bytes: []const u8) !GgufFile {
    return parse(allocator, .{ .memory = bytes }, bytes.len);
}

/// Test/host glue only. The parser and graph builder never call std.Io.File.
pub const HostFileIo = struct {
    allocator: Allocator,
    io: std.Io,

    pub fn fileIo(self: *HostFileIo) pal.FileIo {
        return .{ .ctx = self, .vtable = &.{
            .open_read = open,
            .close = close,
            .file_size = size,
            .pread_all = pread,
            .map_read_only = map,
        } };
    }

    fn open(ctx: *anyopaque, path: []const u8) !pal.FileHandle {
        const self: *HostFileIo = @ptrCast(@alignCast(ctx));
        const handle = try self.allocator.create(std.Io.File);
        errdefer self.allocator.destroy(handle);
        handle.* = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.openFileAbsolute(self.io, path, .{})
        else
            try std.Io.Dir.cwd().openFile(self.io, path, .{});
        return handle;
    }

    fn close(ctx: *anyopaque, opaque_handle: pal.FileHandle) void {
        const self: *HostFileIo = @ptrCast(@alignCast(ctx));
        const handle: *std.Io.File = @ptrCast(@alignCast(opaque_handle));
        handle.close(self.io);
        self.allocator.destroy(handle);
    }

    fn size(ctx: *anyopaque, opaque_handle: pal.FileHandle) !u64 {
        const self: *HostFileIo = @ptrCast(@alignCast(ctx));
        const handle: *std.Io.File = @ptrCast(@alignCast(opaque_handle));
        return handle.length(self.io);
    }

    fn pread(ctx: *anyopaque, opaque_handle: pal.FileHandle, offset: u64, dst: []u8) !void {
        const self: *HostFileIo = @ptrCast(@alignCast(ctx));
        const handle: *std.Io.File = @ptrCast(@alignCast(opaque_handle));
        if (try handle.readPositionalAll(self.io, dst, offset) != dst.len) return error.EndOfStream;
    }

    fn map(_: *anyopaque, _: pal.FileHandle, _: usize) !pal.MappedRegion {
        return error.MappingUnsupported;
    }
};

pub fn parseFromHostFile(allocator: Allocator, io: std.Io, path: []const u8) !GgufFile {
    var host: HostFileIo = .{ .allocator = allocator, .io = io };
    return parseFromFile(allocator, host.fileIo(), path);
}

pub fn readTensorSlice(io: pal.FileIo, path: []const u8, tensor: TensorInfo, offset: u64, dst: []u8) !void {
    if (try std.math.add(u64, offset, dst.len) > tensor.byte_size) return error.TensorSliceOutOfBounds;
    const start = try std.math.add(u64, tensor.abs_offset, offset);
    _ = try std.math.add(u64, start, dst.len);
    if (dst.len == 0) return;
    const handle = try io.openRead(path);
    defer io.close(handle);
    try io.preadAll(handle, start, dst);
}

const Source = union(enum) {
    file: struct { io: pal.FileIo, handle: pal.FileHandle },
    memory: []const u8,
};

const Cursor = struct {
    source: Source,
    file_size: u64,
    allocator: Allocator,
    pos: u64 = 0,
    endian: std.builtin.Endian = .little,
    // Arena-owned read-ahead pages let metadata strings borrow stable bytes
    // without a second copy, even after the PAL handle has been closed.
    cache: []const u8 = &.{},
    cache_start: u64 = 0,
    string_space: []u8 = &.{},

    const cache_capacity = 64 * 1024;

    inline fn check(self: *const Cursor, bytes: u64) !u64 {
        const sum = @addWithOverflow(self.pos, bytes);
        if (sum[1] != 0) return error.Overflow;
        if (sum[0] > self.file_size) return error.EndOfStream;
        return sum[0];
    }

    fn copy(self: *Cursor, dst: []u8) !void {
        return self.copyChecked(dst, try self.check(dst.len));
    }

    fn copyChecked(self: *Cursor, dst: []u8, end: u64) !void {
        switch (self.source) {
            .memory => |bytes| @memcpy(dst, bytes[@intCast(self.pos)..@intCast(end)]),
            .file => |file| {
                if (self.pos >= self.cache_start and end <= self.cache_start + self.cache.len) {
                    @memcpy(dst, self.cache[@intCast(self.pos - self.cache_start)..][0..dst.len]);
                    self.pos = end;
                    return;
                }
                var remaining = dst;
                var offset = self.pos;
                while (remaining.len != 0) {
                    const cache_end = self.cache_start + self.cache.len;
                    if (offset >= self.cache_start and offset < cache_end) {
                        const start: usize = @intCast(offset - self.cache_start);
                        const len = @min(remaining.len, self.cache.len - start);
                        @memcpy(remaining[0..len], self.cache[start..][0..len]);
                        offset += len;
                        remaining = remaining[len..];
                    } else if (remaining.len >= cache_capacity) {
                        try file.io.preadAll(file.handle, offset, remaining);
                        break;
                    } else {
                        const len: usize = @intCast(@min(cache_capacity, self.file_size - offset));
                        const page = try self.allocator.alloc(u8, len);
                        try file.io.preadAll(file.handle, offset, page);
                        self.cache_start = offset;
                        self.cache = page;
                    }
                }
            },
        }
        self.pos = end;
    }

    inline fn int(self: *Cursor, comptime T: type) !T {
        const n = @sizeOf(T);
        const start = self.pos;
        const end = try self.check(n);
        switch (self.source) {
            .memory => |bytes| {
                self.pos = end;
                return std.mem.readInt(T, bytes[@intCast(start)..][0..n], self.endian);
            },
            .file => {
                if (start >= self.cache_start and end <= self.cache_start + self.cache.len) {
                    self.pos = end;
                    return std.mem.readInt(T, self.cache[@intCast(start - self.cache_start)..][0..n], self.endian);
                }
                var bytes: [n]u8 = undefined;
                try self.copy(&bytes);
                return std.mem.readInt(T, &bytes, self.endian);
            },
        }
    }

    fn count(self: *const Cursor, n: u64, min_bytes: u64) !usize {
        _ = try self.check(try std.math.mul(u64, n, min_bytes));
        return std.math.cast(usize, n) orelse error.Overflow;
    }

    inline fn string(self: *Cursor) ![]const u8 {
        const n = try self.int(u64);
        const end = try self.check(n);
        const len = std.math.cast(usize, n) orelse return error.Overflow;
        if (self.pos >= self.cache_start and end <= self.cache_start + self.cache.len) {
            const start: usize = @intCast(self.pos - self.cache_start);
            self.pos = end;
            return self.cache[start..][0..len];
        }
        // Strings spanning read-ahead pages and memory-backed parses still
        // need copying. Keep short copies in shared, arena-owned slabs.
        const slab_size = 16 * 1024;
        const bytes = if (len >= slab_size / 2) try self.allocator.alloc(u8, len) else blk: {
            if (self.string_space.len < len) self.string_space = try self.allocator.alloc(u8, slab_size);
            const out = self.string_space[0..len];
            self.string_space = self.string_space[len..];
            break :blk out;
        };
        try self.copyChecked(bytes, end);
        return bytes;
    }

    fn valueType(self: *Cursor) !ValueType {
        return std.enums.fromInt(ValueType, try self.int(u32)) orelse error.InvalidValueType;
    }

    fn value(self: *Cursor, tag: ValueType, depth: u8) anyerror!Value {
        return switch (tag) {
            .u8 => .{ .u8 = try self.int(u8) },
            .i8 => .{ .i8 = try self.int(i8) },
            .u16 => .{ .u16 = try self.int(u16) },
            .i16 => .{ .i16 = try self.int(i16) },
            .u32 => .{ .u32 = try self.int(u32) },
            .i32 => .{ .i32 = try self.int(i32) },
            .f32 => .{ .f32 = @bitCast(try self.int(u32)) },
            .bool => .{ .bool = switch (try self.int(u8)) {
                0 => false,
                1 => true,
                else => return error.InvalidBool,
            } },
            .string => .{ .string = try self.string() },
            .array => blk: {
                if (depth == 64) return error.ArrayNestingTooDeep;
                const elem_type = try self.valueType();
                const len = try self.int(u64);
                const items = try self.allocator.alloc(Value, try self.count(len, elem_type.minBytes()));
                switch (elem_type) {
                    // Vocabulary and token-type arrays dominate the header.
                    .string => for (items) |*item| {
                        item.* = .{ .string = try self.string() };
                    },
                    .i32 => for (items) |*item| {
                        item.* = .{ .i32 = try self.int(i32) };
                    },
                    else => for (items) |*item| {
                        item.* = try self.value(elem_type, depth + 1);
                    },
                }
                break :blk .{ .array = .{ .elem_type = elem_type, .items = items } };
            },
            .u64 => .{ .u64 = try self.int(u64) },
            .i64 => .{ .i64 = try self.int(i64) },
            .f64 => .{ .f64 = @bitCast(try self.int(u64)) },
        };
    }
};

fn parse(allocator: Allocator, source: Source, file_size: u64) !GgufFile {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    var cursor: Cursor = .{ .source = source, .file_size = file_size, .allocator = arena.allocator() };
    var magic: [4]u8 = undefined;
    try cursor.copy(&magic);
    if (!std.mem.eql(u8, &magic, "GGUF")) return error.BadMagic;
    const raw_version = try cursor.int(u32);
    const version = switch (raw_version) {
        2, 3 => raw_version,
        0x03000000 => blk: {
            cursor.endian = .big;
            break :blk 3;
        },
        else => return error.UnsupportedVersion,
    };
    const tensor_count = try cursor.int(u64);
    const kv_count = try cursor.int(u64);
    _ = try cursor.check(try std.math.add(u64, try std.math.mul(u64, kv_count, 13), try std.math.mul(u64, tensor_count, 32)));

    var metadata: std.StringHashMapUnmanaged(Value) = .empty;
    for (0..try cursor.count(kv_count, 13)) |_| {
        const key = try cursor.string();
        const entry = try metadata.getOrPut(cursor.allocator, key);
        if (entry.found_existing) return error.DuplicateMetadataKey;
        entry.value_ptr.* = try cursor.value(try cursor.valueType(), 0);
    }
    const alignment = if (metadata.get("general.alignment")) |v|
        switch (v) {
            .u32 => |a| a,
            else => return error.InvalidAlignment,
        }
    else
        32;
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;

    const tensors = try cursor.allocator.alloc(TensorInfo, try cursor.count(tensor_count, 32));
    var indices: std.StringHashMapUnmanaged(usize) = .empty;
    for (tensors, 0..) |*t, i| {
        const name = try cursor.string();
        const entry = try indices.getOrPut(cursor.allocator, name);
        if (entry.found_existing) return error.DuplicateTensorName;
        entry.value_ptr.* = i;
        const n_dims = try cursor.int(u32);
        if (n_dims < 1 or n_dims > 4) return error.InvalidDimensionCount;
        var dims: [4]u64 = @splat(1);
        for (dims[0..n_dims]) |*dim| {
            dim.* = try cursor.int(u64);
            if (dim.* == 0) return error.InvalidDimension;
        }
        const qtype = std.enums.fromInt(QuantType, try cursor.int(u32)) orelse return error.UnknownQuantType;
        t.* = .{
            .name = name,
            .n_dims = n_dims,
            .dims = dims,
            .qtype = qtype,
            .rel_offset = try cursor.int(u64),
            .abs_offset = undefined,
            .byte_size = try qtype.tensorBytes(dims[0..n_dims]),
        };
        if (t.rel_offset % alignment != 0) return error.MisalignedTensorOffset;
    }
    const rem = cursor.pos % alignment;
    const data_offset = try std.math.add(u64, cursor.pos, if (rem == 0) 0 else alignment - rem);
    if (tensor_count != 0 and data_offset > file_size) return error.EndOfStream;
    for (tensors) |*t| {
        t.abs_offset = try std.math.add(u64, data_offset, t.rel_offset);
        if (try std.math.add(u64, t.abs_offset, t.byte_size) > file_size) return error.TensorOutOfBounds;
    }
    return .{
        .arena = arena,
        .version = version,
        .endian = cursor.endian,
        .file_size = file_size,
        .alignment = alignment,
        .data_offset = data_offset,
        .metadata = metadata,
        .tensors = tensors,
        .tensor_indices = indices,
    };
}

pub const ShapeClass = struct {
    qtype: QuantType,
    codec_id: ?CodecId,
    ne0: u64, // K (contiguous width)
    ne1: u64, // N (rows in one matrix)
    count: u64 = 0, // file tensors
    matrix_count: u64 = 0, // includes individual experts / batch slices
    total_bytes: u64 = 0,

    fn lessThan(_: void, a: ShapeClass, b: ShapeClass) bool {
        if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
        if (a.qtype != b.qtype) return @backingInt(a.qtype) < @backingInt(b.qtype);
        if (a.ne0 != b.ne0) return a.ne0 < b.ne0;
        return a.ne1 < b.ne1;
    }
};

/// Kernel shape classes by (K, N, CodecId), descending by byte footprint.
/// Expert and batch axes contribute multiplicity, not distinct kernel shapes.
/// Unmapped formats are kept separate by GGML type. Caller owns the result.
pub fn extractShapeClasses(allocator: Allocator, gguf: *const GgufFile) ![]ShapeClass {
    const Key = struct { k: u64, n: u64, codec_or_raw: u64 };
    var map: std.AutoHashMapUnmanaged(Key, ShapeClass) = .empty;
    defer map.deinit(allocator);
    for (gguf.tensors) |t| {
        if (t.n_dims < 2) continue;
        const codec = t.qtype.codecId();
        const entry = try map.getOrPut(allocator, .{
            .k = t.dims[0],
            .n = t.dims[1],
            .codec_or_raw = if (codec) |id| @backingInt(id) else (1 << 16) + @as(u64, @backingInt(t.qtype)),
        });
        const shape = entry.value_ptr;
        if (!entry.found_existing) shape.* = .{
            .qtype = t.qtype,
            .codec_id = codec,
            .ne0 = t.dims[0],
            .ne1 = t.dims[1],
        };
        shape.count = try std.math.add(u64, shape.count, 1);
        const multiplicity = try std.math.mul(u64, t.dims[2], t.dims[3]);
        shape.matrix_count = try std.math.add(u64, shape.matrix_count, multiplicity);
        shape.total_bytes = try std.math.add(u64, shape.total_bytes, t.byte_size);
    }
    const result = try allocator.alloc(ShapeClass, map.count());
    var iter = map.valueIterator();
    for (result) |*shape| shape.* = iter.next().?.*;
    std.mem.sortUnstable(ShapeClass, result, {}, ShapeClass.lessThan);
    return result;
}

/// The core constant descriptor does not carry bytes. These bindings supply
/// compile-time literals by ValueId, independently of external GGUF storage.
pub const Constant = struct {
    value: ir.ValueId,
    data: union(enum) { f32: []const f32, u32: []const u32 },
};

pub const DecodeGraph = struct {
    pub const past_length_symbol: u16 = 0;
    pub const active_length_symbol: u16 = 1;

    graph: ir.Graph,
    /// A zero-based token ID and absolute position, both scalar u32.
    token: ir.ValueId,
    position: ir.ValueId,
    logits: ir.ValueId,
    constants: []const Constant,
    constants_arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *DecodeGraph) void {
        self.graph.deinit();
        self.constants_arena.deinit();
        self.* = undefined;
    }
};

fn integer(file: *const GgufFile, key: []const u8) !?u64 {
    return if (file.modelMetadata(key)) |v| v.asUnsigned() orelse error.InvalidModelMetadata else null;
}

fn number(file: *const GgufFile, key: []const u8, default: f32) !f32 {
    const v = file.modelMetadata(key) orelse return default;
    const f: f32 = switch (v) {
        .f32 => |x| x,
        .f64 => |x| @floatCast(x),
        else => return error.InvalidModelMetadata,
    };
    if (!std.math.isFinite(f)) return error.InvalidModelMetadata;
    return f;
}

fn boolean(file: *const GgufFile, key: []const u8, default: bool) !bool {
    return switch (file.modelMetadata(key) orelse return default) {
        .bool => |v| v,
        else => error.InvalidModelMetadata,
    };
}

/// Explicit overrides for graph semantics some exporters leave out of GGUF.
/// None of these are inferred from the architecture name or tensor combinations.
pub const DecodeOptions = struct {
    embedding_rms_norm: bool = false,
    post_norm_epsilon: ?f32 = null,
    rope_swa_only: bool = false,
    rope_layout: enum { adjacent, split_half } = .adjacent,
};

const WindowPattern = union(enum) {
    all,
    periodic: u32,
    layers: []const Value,

    fn parse(file: *const GgufFile, blocks: u32, window: u32) !WindowPattern {
        const v = file.modelMetadata("attention.sliding_window_pattern") orelse return .all;
        if (window == 0) return error.InvalidModelMetadata;
        if (v == .array) {
            if (v.array.elem_type != .bool or v.array.items.len != blocks) return error.InvalidModelMetadata;
            return .{ .layers = v.array.items };
        }
        const period = std.math.cast(u32, v.asUnsigned() orelse return error.InvalidModelMetadata) orelse return error.InvalidModelMetadata;
        return if (period == 0) .all else .{ .periodic = period };
    }

    fn windowFor(self: WindowPattern, layer: u32, window: u32) u32 {
        const local = switch (self) {
            .all => true,
            .periodic => |n| layer % n != n - 1,
            .layers => |items| items[layer].bool,
        };
        return if (local) window else 0;
    }
};

const Params = struct {
    blocks: u32,
    embedding: u64,
    heads: u64,
    kv_heads: ?u64,
    key: ?u64,
    val: ?u64,
    ff: ?u64,
    expert_ff: ?u64,
    experts: ?u64,
    expert_used: ?u64,
    rms_epsilon: f32,
    scale: f32,
    sliding_window: u32,
    window_pattern: WindowPattern,
    softcap: f32,
    logit_scale: f32,
    final_softcap: f32,

    fn init(file: *const GgufFile, embedding: u64) !Params {
        if (file.modelMetadata("attention.layer_norm_epsilon") != null and
            file.modelMetadata("attention.layer_norm_rms_epsilon") == null) return error.UnsupportedNormalization;
        var block_count: u64 = 0;
        for (file.tensors) |t| {
            if (!std.mem.startsWith(u8, t.name, "blk.")) continue;
            const rest = t.name[4..];
            const dot = std.mem.findScalar(u8, rest, '.') orelse return error.UnsupportedTensorTopology;
            const block_index = std.fmt.parseInt(u32, rest[0..dot], 10) catch return error.UnsupportedTensorTopology;
            block_count = @max(block_count, @as(u64, block_index) + 1);
        }
        if (block_count == 0 or block_count > file.tensors.len or block_count > ir.invalid_id / 256) return error.InvalidBlockCount;
        if (try integer(file, "block_count")) |n| if (n != block_count) return error.InvalidBlockCount;
        if (try integer(file, "embedding_length")) |n| if (n != embedding) return error.TensorShapeMismatch;
        const window = std.math.cast(u32, (try integer(file, "attention.sliding_window")) orelse 0) orelse return error.InvalidModelMetadata;
        const p: Params = .{
            .blocks = @intCast(block_count),
            .embedding = embedding,
            .heads = (try integer(file, "attention.head_count")) orelse return error.MissingHeadCount,
            .kv_heads = try integer(file, "attention.head_count_kv"),
            .key = try integer(file, "attention.key_length"),
            .val = try integer(file, "attention.value_length"),
            .ff = try integer(file, "feed_forward_length"),
            .expert_ff = try integer(file, "expert_feed_forward_length"),
            .experts = try integer(file, "expert_count"),
            .expert_used = try integer(file, "expert_used_count"),
            .rms_epsilon = try number(file, "attention.layer_norm_rms_epsilon", 1e-5),
            .scale = try number(file, "attention.scale", 0),
            .sliding_window = window,
            .window_pattern = try WindowPattern.parse(file, @intCast(block_count), window),
            .softcap = try number(file, "attn_logit_softcapping", 0),
            .logit_scale = try number(file, "logit_scale", 1),
            .final_softcap = try number(file, "final_logit_softcapping", 0),
        };
        if (p.heads == 0 or p.rms_epsilon <= 0 or p.scale < 0 or p.softcap < 0 or p.final_softcap < 0) return error.InvalidModelMetadata;
        return p;
    }
};

const Builder = struct {
    file: *const GgufFile,
    g: ir.Graph,
    arena: Allocator,
    weight_ids: []ir.ValueId,
    constants: std.ArrayList(Constant) = .empty,

    fn weight(self: *Builder, index: usize) !ir.ValueId {
        const cached = self.weight_ids[index];
        if (cached != ir.invalid_id) return cached;
        const t = self.file.tensors[index];
        const codec = t.qtype.codecId() orelse return error.UnsupportedTensorCodec;
        const dtype: ir.DType = switch (codec) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            else => .packed_quant,
        };
        var dims: [4]u64 = undefined;
        for (0..t.n_dims) |i| dims[i] = t.dims[t.n_dims - 1 - i];
        const id = try self.g.addValue(.{
            .id = undefined,
            .dtype = dtype,
            .shape = .fromStatic(dims[0..t.n_dims]),
            .kind = .weight,
            .codec_id = @backingInt(codec),
            .storage_offset = t.abs_offset,
            .storage_bytes = t.byte_size,
        });
        self.weight_ids[index] = id;
        return id;
    }

    fn knownWeight(self: *Builder, index: usize, dims: []const u64) !ir.ValueId {
        const t = self.file.tensors[index];
        if (!std.mem.eql(u64, t.dims[0..t.n_dims], dims)) return error.TensorShapeMismatch;
        return self.weight(index);
    }

    fn requiredWeight(self: *Builder, name: []const u8, dims: []const u64) !ir.ValueId {
        return self.knownWeight(self.file.tensor_indices.get(name) orelse return error.MissingTensor, dims);
    }

    fn input(self: *Builder, dtype: ir.DType) !ir.ValueId {
        const id = try self.g.addValue(.{ .id = undefined, .dtype = dtype, .shape = .{}, .kind = .input });
        try self.g.graph_inputs.append(self.g.allocator, id);
        return id;
    }

    fn literal(self: *Builder, comptime T: type, data: []const T, dims: []const u64) !ir.ValueId {
        const id = try self.g.addValue(.{
            .id = undefined,
            .dtype = if (T == f32) .f32 else .u32,
            .shape = .fromStatic(dims),
            .kind = .constant,
        });
        try self.constants.append(self.arena, .{
            .value = id,
            .data = if (T == f32) .{ .f32 = data } else .{ .u32 = data },
        });
        return id;
    }

    fn scalar(self: *Builder, x: f32) !ir.ValueId {
        return self.literal(f32, try self.arena.dupe(f32, &.{x}), &.{});
    }

    fn emit(self: *Builder, op: ir.Op, inputs: []const ir.ValueId, dtype: ir.DType, shape: ir.Shape, kind: ir.ValueKind) !ir.ValueId {
        const id = try self.g.addValue(.{ .id = undefined, .dtype = dtype, .shape = shape, .kind = kind });
        _ = try self.g.addNode(op, inputs, id);
        return id;
    }

    fn f32Op(self: *Builder, op: ir.Op, inputs: []const ir.ValueId, dims: []const u64) !ir.ValueId {
        return self.emit(op, inputs, .f32, .fromStatic(dims), .activation);
    }

    fn asFloat(self: *Builder, x: ir.ValueId) !ir.ValueId {
        const t = self.g.values.items[x];
        return switch (t.dtype) {
            .f32 => x,
            .packed_quant => self.emit(.{ .codec_unpack = .{ .codec_id = t.codec_id } }, &.{x}, .f32, t.shape, .activation),
            else => self.emit(.{ .unary = .cast }, &.{x}, .f32, t.shape, .activation),
        };
    }

    fn rmsNorm(self: *Builder, x: ir.ValueId, w: ?ir.ValueId, dims: []const u64, inv_width: ir.ValueId, eps: ir.ValueId) !ir.ValueId {
        var reduced: [ir.max_rank]u64 = undefined;
        @memcpy(reduced[0..dims.len], dims);
        reduced[dims.len - 1] = 1;
        const keep_dims = dims.len > 1;
        const stats = reduced[0..if (keep_dims) dims.len else 0];
        const square = try self.f32Op(.{ .binary = .mul }, &.{ x, x }, dims);
        const sum = try self.f32Op(.{ .reduce_sum = .{ .axis = -1, .keep_dims = keep_dims } }, &.{square}, stats);
        const mean = try self.f32Op(.{ .binary = .mul }, &.{ sum, inv_width }, stats);
        const adjusted = try self.f32Op(.{ .binary = .add }, &.{ mean, eps }, stats);
        const scale = try self.f32Op(.{ .unary = .rsqrt }, &.{adjusted}, stats);
        const norm = try self.f32Op(.{ .binary = .mul }, &.{ x, scale }, dims);
        return if (w) |weight_id| self.f32Op(.{ .binary = .mul }, &.{ norm, try self.asFloat(weight_id) }, dims) else norm;
    }

    fn project(self: *Builder, x: ir.ValueId, w: ir.ValueId, bias_name: []const u8, width: u64) !ir.ValueId {
        // Matmul and gather consume packed weights directly through the input
        // TensorDesc's codec_id. Do not materialize an entire unpacked matrix.
        const y = try self.f32Op(.{ .matmul = .{} }, &.{ x, w }, &.{width});
        const bias_idx = self.file.tensor_indices.get(bias_name) orelse return y;
        const bias = try self.asFloat(try self.knownWeight(bias_idx, &.{width}));
        return self.f32Op(.{ .binary = .add }, &.{ y, bias }, &.{width});
    }
};

const Layer = struct {
    b: *Builder,
    index: u32,

    fn name(self: Layer, buf: *[96]u8, comptime suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "blk.{d}." ++ suffix, .{self.index}) catch unreachable;
    }

    fn find(self: Layer, comptime suffix: []const u8) ?usize {
        var buf: [96]u8 = undefined;
        return self.b.file.tensor_indices.get(self.name(&buf, suffix));
    }

    fn weight(self: Layer, comptime suffix: []const u8, dims: []const u64) !ir.ValueId {
        return self.b.knownWeight(self.find(suffix) orelse return error.MissingTensor, dims);
    }

    fn optionalNorm(self: Layer, comptime suffix: []const u8, x: ir.ValueId, dims: []const u64, inv_width: ir.ValueId, eps: ir.ValueId) !ir.ValueId {
        const idx = self.find(suffix) orelse return x;
        return self.b.rmsNorm(x, try self.b.knownWeight(idx, &.{dims[dims.len - 1]}), dims, inv_width, eps);
    }

    fn project(self: Layer, x: ir.ValueId, comptime stem: []const u8, in: u64, out: u64) !ir.ValueId {
        var buf: [96]u8 = undefined;
        return self.b.project(x, try self.weight(stem ++ ".weight", &.{ in, out }), self.name(&buf, stem ++ ".bias"), out);
    }
};

const Attention = struct {
    heads: u64,
    kv_heads: u64,
    key_width: u64,
    value_width: u64,
    query_size: u64,
    key_size: u64,
    value_size: u64,
    output_size: u64,

    fn fromLayer(layer: Layer, p: Params) !Attention {
        const tensors = layer.b.file.tensors;
        const q = tensors[layer.find("attn_q.weight") orelse return error.MissingTensor];
        const k = tensors[layer.find("attn_k.weight") orelse return error.MissingTensor];
        const v = tensors[layer.find("attn_v.weight") orelse return error.MissingTensor];
        if (q.n_dims != 2 or k.n_dims != 2 or v.n_dims != 2 or q.dims[1] % p.heads != 0) return error.TensorShapeMismatch;
        const key_width = q.dims[1] / p.heads;
        if (key_width == 0 or k.dims[1] % key_width != 0) return error.TensorShapeMismatch;
        const kv_heads = k.dims[1] / key_width;
        if (kv_heads == 0 or p.heads % kv_heads != 0 or kv_heads > std.math.maxInt(u32) or v.dims[1] % kv_heads != 0) return error.TensorShapeMismatch;
        const value_width = v.dims[1] / kv_heads;
        if (value_width == 0) return error.TensorShapeMismatch;
        if (p.key) |n| if (n != key_width) return error.TensorShapeMismatch;
        if (p.val) |n| if (n != value_width) return error.TensorShapeMismatch;
        if (p.kv_heads) |n| if (n != kv_heads) return error.TensorShapeMismatch;
        return .{
            .heads = p.heads,
            .kv_heads = kv_heads,
            .key_width = key_width,
            .value_width = value_width,
            .query_size = q.dims[1],
            .key_size = k.dims[1],
            .value_size = v.dims[1],
            .output_size = try std.math.mul(u64, p.heads, value_width),
        };
    }

    fn updateCache(b: *Builder, value: ir.ValueId, position: ir.ValueId, slot: u32, heads: u64, width: u64) !ir.ValueId {
        // Slot contract: read [heads, past, width], then append the current
        // [heads, 1, width] at position, producing [heads, past+1, width].
        // The returned value orders SDPA after the write and includes this token.
        var shape: ir.Shape = .fromStatic(&.{ heads, 1, width });
        shape.dims[1] = .{ .symbolic = DecodeGraph.past_length_symbol };
        const past = try b.emit(.{ .state_read = .{ .slot_id = slot } }, &.{position}, .f32, shape, .state);
        shape.dims[1] = .{ .symbolic = DecodeGraph.active_length_symbol };
        return b.emit(.{ .state_write = .{ .slot_id = slot } }, &.{ past, value, position }, .f32, shape, .state);
    }

    fn emit(a: Attention, layer: Layer, p: Params, x: ir.ValueId, position: ir.ValueId, window: u32, rope: ?Rope, rms_inv_key: ir.ValueId, rms_eps: ir.ValueId) !ir.ValueId {
        const b = layer.b;
        const q0 = try layer.project(x, "attn_q", p.embedding, a.query_size);
        const k0 = try layer.project(x, "attn_k", p.embedding, a.key_size);
        const v0 = try layer.project(x, "attn_v", p.embedding, a.value_size);
        const q_dims = &.{ a.heads, 1, a.key_width };
        const k_dims = &.{ a.kv_heads, 1, a.key_width };
        const reshape: ir.Op = .{ .pad_slice_reshape = .{ .kind = .reshape } };
        const q1 = try b.f32Op(reshape, &.{q0}, q_dims);
        const k1 = try b.f32Op(reshape, &.{k0}, k_dims);
        const v1 = try b.f32Op(reshape, &.{v0}, &.{ a.kv_heads, 1, a.value_width });
        const q2 = try layer.optionalNorm("attn_q_norm.weight", q1, q_dims, rms_inv_key, rms_eps);
        const k2 = try layer.optionalNorm("attn_k_norm.weight", k1, k_dims, rms_inv_key, rms_eps);
        const q = if (rope) |r| try r.apply(b, q2, a.heads, a.key_width) else q2;
        const k = if (rope) |r| try r.apply(b, k2, a.kv_heads, a.key_width) else k2;
        const kc = try updateCache(b, k, position, layer.index * 2, a.kv_heads, a.key_width);
        const vc = try updateCache(b, v1, position, layer.index * 2 + 1, a.kv_heads, a.value_width);
        const context = try b.f32Op(.{
            .sdpa = .{
                // Single query at the end of the active prefix: every entry is
                // visible. Do not apply a top-left multi-query causal mask.
                .causal = false,
                .kv_heads = @intCast(a.kv_heads),
                .scale = p.scale,
                .sliding_window = window,
                .softcap = p.softcap,
            },
        }, &.{ q, kc, vc }, &.{ a.heads, 1, a.value_width });
        var flat = try b.f32Op(reshape, &.{context}, &.{a.output_size});
        if (layer.find("attn_gate.weight") != null) {
            const gate = try layer.project(x, "attn_gate", p.embedding, a.output_size);
            const sigmoid = try b.f32Op(.{ .unary = .sigmoid }, &.{gate}, &.{a.output_size});
            flat = try b.f32Op(.{ .binary = .mul }, &.{ flat, sigmoid }, &.{a.output_size});
        }
        return layer.project(flat, "attn_output", a.output_size, p.embedding);
    }
};

const Rope = struct {
    width: u64,
    prefix: ?ir.ValueId,
    tail: ?ir.ValueId,
    swap: ir.ValueId,
    cos: ir.ValueId,
    signed_sin: ir.ValueId,

    fn init(b: *Builder, position: ir.ValueId, key_width: u64, base: f32, layout: @FieldType(DecodeOptions, "rope_layout")) !?Rope {
        const file = b.file;
        const width = (try integer(file, "rope.dimension_count")) orelse key_width;
        if (width > key_width or width % 2 != 0 or key_width > std.math.maxInt(u32)) return error.InvalidRopeDimension;
        if (width == 0) return null;
        if (file.modelMetadata("rope.dimension_sections") != null) return error.UnsupportedRope;
        const factor: f32 = if (file.modelMetadata("rope.scaling.type")) |v| switch (v) {
            .string => |s| if (std.mem.eql(u8, s, "linear"))
                try number(file, "rope.scaling.factor", 1)
            else if (std.mem.eql(u8, s, "none"))
                1
            else
                return error.UnsupportedRope,
            else => return error.InvalidModelMetadata,
        } else 1;
        if (base <= 0 or factor <= 0) return error.InvalidModelMetadata;

        const freqs = try b.arena.alloc(f32, @intCast(width / 2));
        for (freqs, 0..) |*freq, i| {
            const exponent = -@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(freqs.len));
            freq.* = std.math.pow(f32, base, exponent) / factor;
            if (!std.math.isFinite(freq.*)) return error.InvalidModelMetadata;
        }
        const freq_shape = &.{width / 2};
        var inv_freq = try b.literal(f32, freqs, freq_shape);
        if (file.tensor_indices.get("rope_freqs.weight")) |idx| {
            const table = try b.asFloat(try b.knownWeight(idx, freq_shape));
            inv_freq = try b.f32Op(.{ .binary = .div }, &.{ inv_freq, table }, freq_shape);
        }
        const pos = try b.asFloat(position);
        const theta = try b.f32Op(.{ .binary = .mul }, &.{ pos, inv_freq }, freq_shape);
        const cos0 = try b.f32Op(.{ .unary = .cos }, &.{theta}, freq_shape);
        const sin0 = try b.f32Op(.{ .unary = .sin }, &.{theta}, freq_shape);

        const pair_idx = try b.arena.alloc(u32, @intCast(width));
        const swap_idx = try b.arena.alloc(u32, @intCast(width));
        const signs = try b.arena.alloc(f32, @intCast(width));
        for (pair_idx, swap_idx, signs, 0..) |*pair, *swapped, *sign, i| switch (layout) {
            .adjacent => {
                pair.* = @intCast(i / 2);
                swapped.* = @intCast(i ^ 1);
                sign.* = if (i % 2 == 0) -1 else 1;
            },
            .split_half => {
                const half = freqs.len;
                pair.* = @intCast(i % half);
                swapped.* = @intCast((i + half) % (2 * half));
                sign.* = if (i < half) -1 else 1;
            },
        };
        const rot_shape = &.{width};
        const pairs = try b.literal(u32, pair_idx, rot_shape);
        const sign = try b.literal(f32, signs, rot_shape);
        const cos = try b.f32Op(.{ .gather = .{} }, &.{ cos0, pairs }, rot_shape);
        const sin = try b.f32Op(.{ .gather = .{} }, &.{ sin0, pairs }, rot_shape);
        return .{
            .width = width,
            .prefix = if (width == key_width) null else try range(b, 0, width),
            .tail = if (width == key_width) null else try range(b, width, key_width),
            .swap = try b.literal(u32, swap_idx, rot_shape),
            .cos = cos,
            .signed_sin = try b.f32Op(.{ .binary = .mul }, &.{ sin, sign }, rot_shape),
        };
    }

    fn range(b: *Builder, start: u64, end: u64) !ir.ValueId {
        const idx = try b.arena.alloc(u32, @intCast(end - start));
        for (idx, 0..) |*x, i| x.* = @intCast(start + i);
        return b.literal(u32, idx, &.{end - start});
    }

    fn apply(r: Rope, b: *Builder, x: ir.ValueId, heads: u64, key_width: u64) !ir.ValueId {
        const dims = &.{ heads, 1, r.width };
        const gather: ir.Op = .{ .gather = .{ .axis = -1 } };
        const prefix = if (r.prefix) |indices| try b.f32Op(gather, &.{ x, indices }, dims) else x;
        const swapped = try b.f32Op(gather, &.{ prefix, r.swap }, dims);
        const left = try b.f32Op(.{ .binary = .mul }, &.{ prefix, r.cos }, dims);
        const right = try b.f32Op(.{ .binary = .mul }, &.{ swapped, r.signed_sin }, dims);
        const rotated = try b.f32Op(.{ .binary = .add }, &.{ left, right }, dims);
        const tail_idx = r.tail orelse return rotated;
        const tail = try b.f32Op(gather, &.{ x, tail_idx }, &.{ heads, 1, key_width - r.width });
        return b.f32Op(.{ .pad_slice_reshape = .{ .kind = .concat, .axis = -1 } }, &.{ rotated, tail }, &.{ heads, 1, key_width });
    }
};

fn denseMlp(layer: Layer, p: Params, x: ir.ValueId) !ir.ValueId {
    const b = layer.b;
    const up_info = b.file.tensors[layer.find("ffn_up.weight") orelse return error.MissingTensor];
    const ff = up_info.dims[1];
    if (p.ff) |n| if (n != ff) return error.TensorShapeMismatch;
    const up = try layer.project(x, "ffn_up", p.embedding, ff);
    const gate = try layer.project(x, "ffn_gate", p.embedding, ff);
    const silu = try b.f32Op(.{ .unary = .silu }, &.{gate}, &.{ff});
    const gated = try b.f32Op(.{ .binary = .mul }, &.{ silu, up }, &.{ff});
    return layer.project(gated, "ffn_down", ff, p.embedding);
}

fn expertMlp(layer: Layer, p: Params, x: ir.ValueId) !ir.ValueId {
    const b = layer.b;
    const up_info = b.file.tensors[layer.find("ffn_up_exps.weight") orelse return error.MissingTensor];
    const ff = up_info.dims[1];
    const experts = up_info.dims[2];
    if (p.expert_ff orelse p.ff) |n| if (n != ff) return error.TensorShapeMismatch;
    if (p.experts) |n| if (n != experts) return error.TensorShapeMismatch;
    const used = p.expert_used orelse return error.MissingExpertUsedCount;
    if (used == 0 or used > experts or experts > std.math.maxInt(u32)) return error.InvalidExpertCount;
    if (((try integer(b.file, "expert_group_count")) orelse 0) > 1 or
        ((try integer(b.file, "expert_group_used_count")) orelse 0) > 1 or
        try number(b.file, "router_logit_softcapping", 0) != 0) return error.UnsupportedExpertGating;
    const logits = try layer.project(x, "ffn_gate_inp", p.embedding, experts);
    const router = switch ((try integer(b.file, "expert_gating_func")) orelse 1) {
        1 => blk: {
            const max = try b.f32Op(.{ .reduce_max = .{ .keep_dims = false } }, &.{logits}, &.{});
            const centered = try b.f32Op(.{ .binary = .sub }, &.{ logits, max }, &.{experts});
            const exp = try b.f32Op(.{ .unary = .exp }, &.{centered}, &.{experts});
            const sum = try b.f32Op(.{ .reduce_sum = .{ .keep_dims = false } }, &.{exp}, &.{});
            break :blk try b.f32Op(.{ .binary = .div }, &.{ exp, sum }, &.{experts});
        },
        2 => try b.f32Op(.{ .unary = .sigmoid }, &.{logits}, &.{experts}),
        else => return error.UnsupportedExpertGating,
    };
    // TopK produces expert indices; gather the corresponding router scores.
    const ids = try b.emit(.{ .topk = .{ .k = @intCast(used) } }, &.{router}, .u32, .fromStatic(&.{used}), .activation);
    var scores = try b.f32Op(.{ .gather = .{} }, &.{ router, ids }, &.{used});
    if (try boolean(b.file, "expert_weights_norm", false)) {
        const sum = try b.f32Op(.{ .reduce_sum = .{ .keep_dims = false } }, &.{scores}, &.{});
        const floor = try b.scalar(6.103515625e-5);
        const divisor = try b.f32Op(.{ .binary = .max }, &.{ sum, floor }, &.{});
        scores = try b.f32Op(.{ .binary = .div }, &.{ scores, divisor }, &.{used});
    }
    const scale = try number(b.file, "expert_weights_scale", 1);
    if (scale != 0 and scale != 1) scores = try b.f32Op(.{ .binary = .mul }, &.{ scores, try b.scalar(scale) }, &.{used});
    const routes = try b.f32Op(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{scores}, &.{ used, 1 });

    // Grouped matmul takes {activation, expert-major weight, selected IDs};
    // an ungrouped activation vector is broadcast to the selected experts.
    const grouped: ir.Op = .{ .grouped_matmul = .{} };
    const up = try b.f32Op(grouped, &.{ x, try layer.weight("ffn_up_exps.weight", &.{ p.embedding, ff, experts }), ids }, &.{ used, ff });
    const gate = try b.f32Op(grouped, &.{ x, try layer.weight("ffn_gate_exps.weight", &.{ p.embedding, ff, experts }), ids }, &.{ used, ff });
    const silu = try b.f32Op(.{ .unary = .silu }, &.{gate}, &.{ used, ff });
    const gated = try b.f32Op(.{ .binary = .mul }, &.{ silu, up }, &.{ used, ff });
    const down = try b.f32Op(grouped, &.{ gated, try layer.weight("ffn_down_exps.weight", &.{ ff, p.embedding, experts }), ids }, &.{ used, p.embedding });
    const weighted = try b.f32Op(.{ .binary = .mul }, &.{ down, routes }, &.{ used, p.embedding });
    return b.f32Op(.{ .reduce_sum = .{ .axis = 0, .keep_dims = false } }, &.{weighted}, &.{p.embedding});
}

/// Build an architecture-name-agnostic, single-token decode graph for the
/// supported tensor schema: separate Q/K/V with RoPE, RMSNorm, and gated
/// SiLU dense or routed-expert blocks. Reject unconsumed tensors
/// rather than silently dropping a model feature. The result owns all graph
/// data and survives deinitializing file; external weights still bind to it by
/// absolute byte range on storage shard 0.
pub fn buildDecodeGraph(allocator: Allocator, file: *const GgufFile) !DecodeGraph {
    return buildDecodeGraphWithOptions(allocator, file, .{});
}

pub fn buildDecodeGraphWithOptions(allocator: Allocator, file: *const GgufFile, options: DecodeOptions) !DecodeGraph {
    if (file.endian != .little) return error.UnsupportedWeightEndianness;
    const emb_index = file.tensor_indices.get("token_embd.weight") orelse return error.MissingTensor;
    const emb_info = file.tensors[emb_index];
    if (emb_info.n_dims != 2) return error.TensorShapeMismatch;
    const p = try Params.init(file, emb_info.dims[0]);
    const vocab = emb_info.dims[1];
    if (vocab > std.math.maxInt(u32)) return error.TensorShapeMismatch;
    if (try integer(file, "vocab_size")) |n| if (n != vocab) return error.TensorShapeMismatch;

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const weight_ids = try allocator.alloc(ir.ValueId, file.tensors.len);
    defer allocator.free(weight_ids);
    @memset(weight_ids, ir.invalid_id);
    var b: Builder = .{ .file = file, .g = .init(allocator), .arena = arena.allocator(), .weight_ids = weight_ids };
    errdefer b.g.deinit();
    const token = try b.input(.u32);
    const position = try b.input(.u32);
    const embedding = try b.weight(emb_index);
    var x = try b.f32Op(.{ .gather = .{} }, &.{ embedding, token }, &.{p.embedding});
    const rms_inv_width = try b.scalar(1 / @as(f32, @floatFromInt(p.embedding)));
    const rms_eps = try b.scalar(p.rms_epsilon);
    const post_eps = if (options.post_norm_epsilon) |eps| blk: {
        if (!std.math.isFinite(eps) or eps <= 0) return error.InvalidModelMetadata;
        break :blk try b.scalar(eps);
    } else rms_eps;
    if (options.embedding_rms_norm) x = try b.rmsNorm(x, null, &.{p.embedding}, rms_inv_width, rms_eps);
    const first = try Attention.fromLayer(.{ .b = &b, .index = 0 }, p);
    const rms_inv_key = try b.scalar(1 / @as(f32, @floatFromInt(first.key_width)));
    const base = try number(file, "rope.freq_base", 10000);
    const swa_base = try number(file, "rope.freq_base_swa", base);
    // Build the two coefficient sets lazily and share each across the layers
    // using it. In particular don't bind weights for an unused variant.
    var ropes: [2]struct { initialized: bool = false, rope: ?Rope = null } = @splat(.{});
    var uses_experts = false;

    for (0..p.blocks) |i| {
        const layer: Layer = .{ .b = &b, .index = @intCast(i) };
        const a = if (i == 0) first else try Attention.fromLayer(layer, p);
        if (a.key_width != first.key_width) return error.UnsupportedAttention;
        const window = p.window_pattern.windowFor(layer.index, p.sliding_window);
        const rope = if (window != 0 or !options.rope_swa_only) blk: {
            const use_swa_base = window != 0 and swa_base != base;
            const item = &ropes[@intFromBool(use_swa_base)];
            if (!item.initialized) {
                item.rope = try Rope.init(&b, position, a.key_width, if (use_swa_base) swa_base else base, options.rope_layout);
                item.initialized = true;
            }
            break :blk item.rope;
        } else null;
        const attn_norm = try b.rmsNorm(x, try layer.weight("attn_norm.weight", &.{p.embedding}), &.{p.embedding}, rms_inv_width, rms_eps);
        const attn = try a.emit(layer, p, attn_norm, position, window, rope, rms_inv_key, rms_eps);
        const attn_post = try layer.optionalNorm("post_attention_norm.weight", attn, &.{p.embedding}, rms_inv_width, post_eps);
        x = try b.f32Op(.{ .binary = .add }, &.{ x, attn_post }, &.{p.embedding});
        const ffn_norm = try b.rmsNorm(x, try layer.weight("ffn_norm.weight", &.{p.embedding}), &.{p.embedding}, rms_inv_width, rms_eps);
        const is_expert = layer.find("ffn_gate_inp.weight") != null or layer.find("ffn_up_exps.weight") != null;
        uses_experts = uses_experts or is_expert;
        const ffn = if (is_expert) try expertMlp(layer, p, ffn_norm) else try denseMlp(layer, p, ffn_norm);
        const ffn_post = try layer.optionalNorm("post_ffw_norm.weight", ffn, &.{p.embedding}, rms_inv_width, post_eps);
        x = try b.f32Op(.{ .binary = .add }, &.{ x, ffn_post }, &.{p.embedding});
    }
    if (!uses_experts and ((p.experts orelse 0) != 0 or (p.expert_used orelse 0) != 0)) return error.MissingExpertTensors;
    const norm = try b.rmsNorm(x, try b.requiredWeight("output_norm.weight", &.{p.embedding}), &.{p.embedding}, rms_inv_width, rms_eps);
    const output = if (file.tensor_indices.get("output.weight")) |idx|
        try b.knownWeight(idx, &.{ p.embedding, vocab })
    else
        embedding;
    var logits = try b.project(norm, output, "output.bias", vocab);
    if (p.logit_scale != 1) logits = try b.f32Op(.{ .binary = .mul }, &.{ logits, try b.scalar(p.logit_scale) }, &.{vocab});
    if (p.final_softcap > 0) {
        const cap = try b.scalar(p.final_softcap);
        const scaled = try b.f32Op(.{ .binary = .div }, &.{ logits, cap }, &.{vocab});
        const tanh = try b.f32Op(.{ .unary = .tanh }, &.{scaled}, &.{vocab});
        logits = try b.f32Op(.{ .binary = .mul }, &.{ tanh, cap }, &.{vocab});
    }
    for (weight_ids) |id| if (id == ir.invalid_id) return error.UnsupportedTensorTopology;
    try b.g.graph_outputs.append(allocator, logits);
    try b.g.validate();
    return .{ .graph = b.g, .token = token, .position = position, .logits = logits, .constants = b.constants.items, .constants_arena = arena };
}

const testing = std.testing;

fn putInt(w: *std.Io.Writer, comptime T: type, value: T, endian: std.builtin.Endian) !void {
    var bytes: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &bytes, value, endian);
    try w.writeAll(&bytes);
}

fn putString(w: *std.Io.Writer, value: []const u8) !void {
    try putInt(w, u64, value.len, .little);
    try w.writeAll(value);
}

fn putKey(w: *std.Io.Writer, key: []const u8, tag: ValueType) !void {
    try putString(w, key);
    try putInt(w, u32, @backingInt(tag), .little);
}

fn fixture(buf: *std.Io.Writer.Allocating, version: u32, is_moe: bool) !void {
    const w = &buf.writer;
    try w.writeAll("GGUF");
    try putInt(w, u32, version, .little);
    const Tensor = struct { []const u8, []const u64, QuantType };
    const common = [_]Tensor{
        .{ "token_embd.weight", &.{ 32, 8 }, .q4_0 },
        .{ "output_norm.weight", &.{32}, .f32 },
        .{ "rope_freqs.weight", &.{2}, .f32 },
        .{ "blk.0.attn_norm.weight", &.{32}, .f32 },
        .{ "blk.0.attn_q.weight", &.{ 32, 32 }, .q4_0 },
        .{ "blk.0.attn_k.weight", &.{ 32, 8 }, .q4_0 },
        .{ "blk.0.attn_v.weight", &.{ 32, 4 }, .q8_0 },
        .{ "blk.0.attn_output.weight", &.{ 16, 32 }, .f32 },
        .{ "blk.0.ffn_norm.weight", &.{32}, .f32 },
    };
    const dense = [_]Tensor{
        .{ "blk.0.ffn_up.weight", &.{ 32, 64 }, .q4_0 },
        .{ "blk.0.ffn_gate.weight", &.{ 32, 64 }, .q4_0 },
        .{ "blk.0.ffn_down.weight", &.{ 64, 32 }, .q4_0 },
    };
    const experts = [_]Tensor{
        .{ "blk.0.ffn_gate_inp.weight", &.{ 32, 3 }, .f32 },
        .{ "blk.0.ffn_up_exps.weight", &.{ 32, 64, 3 }, .q4_0 },
        .{ "blk.0.ffn_gate_exps.weight", &.{ 32, 64, 3 }, .q4_0 },
        .{ "blk.0.ffn_down_exps.weight", &.{ 64, 32, 3 }, .q4_0 },
    };
    const ffn: []const Tensor = if (is_moe) &experts else &dense;
    try putInt(w, u64, common.len + ffn.len, .little);
    try putInt(w, u64, if (is_moe) 11 else 8, .little);
    try putKey(w, "general.architecture", .string);
    try putString(w, "arbitrary_namespace");
    try putKey(w, "general.alignment", .u32);
    try putInt(w, u32, 64, .little);
    for ([_]struct { []const u8, u32 }{
        .{ "arbitrary_namespace.block_count", 1 },
        .{ "arbitrary_namespace.embedding_length", 32 },
        .{ "arbitrary_namespace.attention.head_count", 4 },
        .{ "arbitrary_namespace.rope.dimension_count", 4 },
        .{ "arbitrary_namespace.feed_forward_length", 64 },
        // Lookalike namespace must not affect interpretation.
        .{ "arbitrary_namespace_other.attention.head_count", 7 },
    }) |entry| {
        try putKey(w, entry[0], .u32);
        try putInt(w, u32, entry[1], .little);
    }
    if (is_moe) {
        try putKey(w, "arbitrary_namespace.expert_count", .u32);
        try putInt(w, u32, 3, .little);
        try putKey(w, "arbitrary_namespace.expert_used_count", .u32);
        try putInt(w, u32, 2, .little);
        try putKey(w, "arbitrary_namespace.expert_weights_norm", .bool);
        try putInt(w, u8, 1, .little);
    }
    var offset: u64 = 0;
    for ([_][]const Tensor{ &common, ffn }) |part| for (part) |entry| {
        try putString(w, entry[0]);
        try putInt(w, u32, @intCast(entry[1].len), .little);
        for (entry[1]) |dim| try putInt(w, u64, dim, .little);
        try putInt(w, u32, @backingInt(entry[2]), .little);
        try putInt(w, u64, offset, .little);
        offset = std.mem.alignForward(u64, offset + try entry[2].tensorBytes(entry[1]), 64);
    };
    try w.splatByteAll(0, std.mem.alignForward(usize, buf.written().len, 64) - buf.written().len);
    try w.splatByteAll(0x5a, @intCast(offset));
}

test "GGUF v2/v3 lowers dense and routed experts under an arbitrary metadata namespace" {
    const allocator = testing.allocator;
    for ([_]bool{ false, true }) |is_moe| {
        var buf: std.Io.Writer.Allocating = .init(allocator);
        defer buf.deinit();
        try fixture(&buf, if (is_moe) 3 else 2, is_moe);
        var file = try parseFromSlice(allocator, buf.written());
        defer file.deinit();
        try testing.expectEqual(64, file.alignment);
        try testing.expectEqual(@as(?CodecId, .gguf_q4_0), codecIdFromGgml(2));
        try testing.expectEqual(@as(?CodecId, null), codecIdFromGgml(3));
        const classes = try extractShapeClasses(allocator, &file);
        defer allocator.free(classes);
        try testing.expectEqual(32, classes[0].ne0);
        try testing.expectEqual(64, classes[0].ne1);
        try testing.expectEqual(if (is_moe) @as(u64, 6) else 2, classes[0].matrix_count);
        try testing.expectEqual(2, classes[0].count);
        if (is_moe) {
            var expert = file.tensor("blk.0.ffn_up_exps.weight").?.*;
            const group = expert;
            expert.n_dims = 2;
            expert.dims[2] = 1;
            expert.byte_size /= 3;
            var view = file;
            view.tensors = &.{ expert, group };
            const merged = try extractShapeClasses(allocator, &view);
            defer allocator.free(merged);
            try testing.expectEqual(1, merged.len);
            try testing.expectEqual(2, merged[0].count);
            try testing.expectEqual(4, merged[0].matrix_count);
        }

        var decode = try buildDecodeGraph(allocator, &file);
        defer decode.deinit();
        const g = &decode.graph;
        try testing.expectEqualSlices(ir.ValueId, &.{ decode.token, decode.position }, g.graph_inputs.items);
        try testing.expectEqualSlices(ir.ValueId, &.{decode.logits}, g.graph_outputs.items);
        try testing.expectEqual(8, g.values.items[decode.logits].shape.staticElems().?);
        const lookup = g.nodes.items[0];
        try testing.expect(lookup.op == .gather);
        const vocab_weight = lookup.inputs[0];
        try testing.expectEqual(vocab_weight, g.nodes.items[g.nodes.items.len - 1].inputs[1]);
        try testing.expectEqual(file.tensor("token_embd.weight").?.abs_offset, g.values.items[vocab_weight].storage_offset);
        try testing.expectEqual(@backingInt(CodecId.gguf_q4_0), g.values.items[vocab_weight].codec_id);
        try testing.expectEqual(8, g.values.items[vocab_weight].shape.dims[0].static);
        try testing.expectEqual(32, g.values.items[vocab_weight].shape.dims[1].static);

        var kv: usize = 0;
        var groups: usize = 0;
        var routes: usize = 0;
        var rope_concat: usize = 0;
        var rms: usize = 0;
        for (g.nodes.items) |node| switch (node.op) {
            .sdpa => |attr| {
                try testing.expectEqual(1, attr.kv_heads);
                try testing.expectEqual(ir.Dim{ .symbolic = DecodeGraph.active_length_symbol }, g.values.items[node.inputs[2]].shape.dims[1]);
                try testing.expectEqual(16, g.values.items[node.output].shape.staticElems().?);
            },
            .state_write => |attr| {
                try testing.expectEqual(kv, attr.slot_id);
                try testing.expectEqual(decode.position, node.inputs[2]);
                try testing.expectEqual(ir.Dim{ .symbolic = DecodeGraph.past_length_symbol }, g.values.items[node.inputs[0]].shape.dims[1]);
                kv += 1;
            },
            .grouped_matmul => {
                try testing.expectEqual(3, node.input_count);
                try testing.expectEqual(3, g.values.items[node.inputs[1]].shape.dims[0].static);
                groups += 1;
            },
            .topk => |attr| {
                try testing.expectEqual(2, attr.k);
                try testing.expectEqual(ir.DType.u32, g.values.items[node.output].dtype);
                routes += 1;
            },
            .pad_slice_reshape => |attr| {
                if (attr.kind == .concat) rope_concat += 1;
            },
            .unary => |kind| {
                if (kind == .rsqrt) rms += 1;
            },
            else => {},
        };
        try testing.expectEqual(2, kv);
        try testing.expectEqual(if (is_moe) @as(usize, 3) else 0, groups);
        try testing.expectEqual(if (is_moe) @as(usize, 1) else 0, routes);
        try testing.expectEqual(2, rope_concat);
        try testing.expectEqual(3, rms);
        for (decode.constants) |literal| {
            const desc = g.values.items[literal.value];
            try testing.expectEqual(ir.ValueKind.constant, desc.kind);
            try testing.expectEqual(desc.shape.staticElems().?, switch (literal.data) {
                .f32 => |data| data.len,
                .u32 => |data| data.len,
            });
        }
        // Metadata disagreement must not silently change a projection's width.
        try file.metadata.put(file.arena.allocator(), "arbitrary_namespace.attention.head_count_kv", .{ .u32 = 2 });
        try testing.expectError(error.TensorShapeMismatch, buildDecodeGraph(allocator, &file));
    }
}

const RecordingPal = struct {
    bytes: []const u8,
    file_size: u64,
    opened: bool = false,
    reads: usize = 0,
    max_read_end: u64 = 0,

    fn fileIo(self: *RecordingPal) pal.FileIo {
        return .{ .ctx = self, .vtable = &.{
            .open_read = open,
            .close = close,
            .file_size = size,
            .pread_all = pread,
            .map_read_only = HostFileIo.map,
        } };
    }

    fn open(ctx: *anyopaque, _: []const u8) !pal.FileHandle {
        const self: *RecordingPal = @ptrCast(@alignCast(ctx));
        if (self.opened) return error.InvalidHandle;
        self.opened = true;
        return ctx;
    }

    fn close(ctx: *anyopaque, handle: pal.FileHandle) void {
        const self: *RecordingPal = @ptrCast(@alignCast(ctx));
        std.debug.assert(ctx == handle and self.opened);
        self.opened = false;
    }

    fn size(ctx: *anyopaque, _: pal.FileHandle) !u64 {
        const self: *RecordingPal = @ptrCast(@alignCast(ctx));
        return self.file_size;
    }

    fn pread(ctx: *anyopaque, handle: pal.FileHandle, offset: u64, dst: []u8) !void {
        const self: *RecordingPal = @ptrCast(@alignCast(ctx));
        if (ctx != handle or !self.opened) return error.InvalidHandle;
        const end = try std.math.add(u64, offset, dst.len);
        if (end > self.file_size) return error.EndOfStream;
        @memset(dst, 0);
        if (offset < self.bytes.len) {
            const src = self.bytes[@intCast(offset)..@intCast(@min(self.bytes.len, end))];
            @memcpy(dst[0..src.len], src);
        }
        self.reads += 1;
        self.max_read_end = @max(self.max_read_end, end);
    }
};

test "GGUF PAL streams across buffer boundaries without mapping a multi-GiB file" {
    const allocator = testing.allocator;
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();
    const w = &buf.writer;
    try w.writeAll("GGUF");
    try putInt(w, u32, 3, .little);
    try putInt(w, u64, 1, .little);
    try putInt(w, u64, 1, .little);
    try putKey(w, "array", .array);
    try putInt(w, u32, @backingInt(ValueType.u16), .little);
    const count = 64 * 1024;
    try putInt(w, u64, count, .little);
    try w.splatByteAll(0x6a, count * 2);
    try putString(w, "matrix");
    try putInt(w, u32, 2, .little);
    try putInt(w, u64, 32, .little);
    try putInt(w, u64, 2, .little);
    try putInt(w, u32, @backingInt(QuantType.q4_0), .little);
    const offset: u64 = 5 * (1 << 30);
    try putInt(w, u64, offset, .little);
    const data_offset = std.mem.alignForward(u64, buf.written().len, 32);
    var fake: RecordingPal = .{ .bytes = buf.written(), .file_size = data_offset + offset + 36 };
    var file = try parseFromFile(allocator, fake.fileIo(), "ignored");
    defer file.deinit();
    try testing.expect(!fake.opened);
    try testing.expect(fake.reads > 1);
    try testing.expect(fake.max_read_end < data_offset + 64 * 1024);
    try testing.expectEqual(count, file.metadata.get("array").?.array.items.len);
    try testing.expectEqual(0x6a6a, file.metadata.get("array").?.array.items[count - 1].u16);
    const matrix = file.tensor("matrix").?;
    try testing.expectEqual(data_offset + offset, matrix.abs_offset);
    try testing.expectEqual(36, matrix.byte_size);
    var tensor_bytes: [4]u8 = undefined;
    try readTensorSlice(fake.fileIo(), "ignored", matrix.*, 32, &tensor_bytes);
    try testing.expectEqual(fake.file_size, fake.max_read_end);
    try testing.expect(!fake.opened);
    try testing.expectError(error.TensorSliceOutOfBounds, readTensorSlice(fake.fileIo(), "ignored", matrix.*, 33, &tensor_bytes));
    fake.file_size -= 1;
    try testing.expectError(error.TensorOutOfBounds, parseFromFile(allocator, fake.fileIo(), "ignored"));
    try testing.expect(!fake.opened);
}

test "GGUF truncation, duplicate keys and big-endian v3 headers" {
    const allocator = testing.allocator;
    var fixture_bytes: std.Io.Writer.Allocating = .init(allocator);
    defer fixture_bytes.deinit();
    try fixture(&fixture_bytes, 2, false);
    var fixture_file = try parseFromSlice(allocator, fixture_bytes.written());
    defer fixture_file.deinit();
    // Truncation before the table completes is never a successful parse.
    for (0..fixture_file.data_offset - fixture_file.alignment) |i| {
        try testing.expectError(error.EndOfStream, parseFromSlice(allocator, fixture_bytes.written()[0..i]));
    }
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();
    const w = &buf.writer;
    try w.writeAll("GGUF");
    try putInt(w, u32, 3, .big);
    try putInt(w, u64, 0, .big);
    try putInt(w, u64, 1, .big);
    try putInt(w, u64, 1, .big);
    try w.writeAll("x");
    try putInt(w, u32, @backingInt(ValueType.u16), .big);
    try putInt(w, u16, 0x1234, .big);
    var file = try parseFromSlice(allocator, buf.written());
    defer file.deinit();
    try testing.expectEqual(.big, file.endian);
    try testing.expectEqual(0x1234, file.metadata.get("x").?.u16);
    try testing.expectError(error.UnsupportedWeightEndianness, buildDecodeGraph(allocator, &file));
    std.mem.writeInt(u64, buf.written()[16..24], 2, .big);
    try putInt(w, u64, 1, .big);
    try w.writeAll("x");
    try putInt(w, u32, @backingInt(ValueType.u8), .big);
    try putInt(w, u8, 7, .big);
    try testing.expectError(error.DuplicateMetadataKey, parseFromSlice(allocator, buf.written()));
}
