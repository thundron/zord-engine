//! Header-only safetensors validation for the HPLE packer. Payload offsets are
//! absolute file positions; the caller owns the file and streams the data.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Scale = struct {
    offset: u64,
    cols: usize,
    row_group: usize,
    col_group: usize,
};

pub const Layout = struct {
    rows: usize,
    dim: usize,
    weight_offset: u64,
    dtype: enum { bf16, fp8 },
    scale: ?Scale,
};

const max_header_len = 100_000_000;
const hple_block = 128;

/// The input must remain unchanged during validation and subsequent streaming.
pub fn read(allocator: Allocator, io: std.Io, file: std.Io.File, prefix: []const u8) !Layout {
    const stat = try file.stat(io);
    if (stat.kind != .file) return error.NotRegularFile;
    var len_bytes: [8]u8 = undefined;
    if (stat.size < len_bytes.len or try file.readPositionalAll(io, &len_bytes, 0) != len_bytes.len)
        return error.TruncatedHeader;
    const len = std.mem.readInt(u64, &len_bytes, .little);
    if (len < 2 or len > max_header_len) return error.InvalidHeaderLength;
    const base = len_bytes.len + len;
    if (base > stat.size) return error.TruncatedHeader;

    const header = try allocator.alloc(u8, @intCast(len));
    defer allocator.free(header);
    if (try file.readPositionalAll(io, header, len_bytes.len) != header.len)
        return error.TruncatedHeader;
    return parse(allocator, header, stat.size - base, prefix);
}

const KeySet = std.StringHashMapUnmanaged(void);
const Range = struct {
    lo: u64,
    hi: u64,

    fn lessThan(_: void, a: Range, b: Range) bool {
        // Empty tensors precede a nonempty tensor at the same offset.
        return if (a.lo == b.lo) a.hi < b.hi else a.lo < b.lo;
    }
};

const Shape = struct {
    first_two: [2]u64 = .{ 0, 0 },
    rank: usize = 0,
    elements: ?u64 = 1,

    fn append(self: *Shape, dim: u64) void {
        if (self.rank < self.first_two.len) self.first_two[self.rank] = dim;
        self.rank += 1;
        // Scalars have one element; any zero axis makes the tensor empty,
        // even if the earlier axes' product would have overflowed.
        if (dim == 0) {
            self.elements = 0;
        } else if (self.elements) |n| {
            self.elements = std.math.mul(u64, n, dim) catch null;
        }
    }
};

const Tensor = struct {
    dtype: []const u8,
    shape: Shape,
    range: Range,
};

const byte_widths = std.StaticStringMap(u64).initComptime(.{
    .{ "BOOL", 1 },    .{ "U8", 1 },      .{ "I8", 1 },
    .{ "F8_E4M3", 1 }, .{ "F8_E5M2", 1 }, .{ "F8_E8M0", 1 },
    .{ "I16", 2 },     .{ "U16", 2 },     .{ "BF16", 2 },
    .{ "F16", 2 },     .{ "I32", 4 },     .{ "U32", 4 },
    .{ "F32", 4 },     .{ "I64", 8 },     .{ "U64", 8 },
    .{ "F64", 8 },
});

const eql = std.mem.eql;

fn parse(allocator: Allocator, header: []const u8, payload_len: u64, prefix: []const u8) !Layout {
    const base: u64 = 8 + @as(u64, @intCast(header.len));
    const json = std.mem.trimEnd(u8, header, " ");
    if (json.len < 2 or json[0] != '{' or json[json.len - 1] != '}') return error.InvalidHeader;

    var scanner = std.json.Scanner.initCompleteInput(allocator, json);
    defer scanner.deinit();
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const strings = arena.allocator();
    var names: KeySet = .empty;
    defer names.deinit(allocator);
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(allocator);
    var weight: ?Tensor = null;
    var scale: ?Tensor = null;

    try expectToken(&scanner, .object_begin);
    while (try scanner.peekNextTokenType() != .object_end) {
        const name = try nextString(&scanner, strings, json.len);
        if ((try names.getOrPut(allocator, name)).found_existing) return error.DuplicateKey;
        if (eql(u8, name, "__metadata__")) {
            try parseMetadata(&scanner, allocator, strings, json.len);
            continue;
        }
        const tensor = try parseTensor(&scanner, strings, json.len, payload_len);
        try ranges.append(allocator, tensor.range);
        if (std.mem.startsWith(u8, name, prefix)) {
            const suffix = name[prefix.len..];
            if (eql(u8, suffix, ".weight")) weight = tensor;
            if (eql(u8, suffix, ".scale")) scale = tensor;
        }
    }
    try expectToken(&scanner, .object_end);
    try expectToken(&scanner, .end_of_document);

    std.mem.sortUnstable(Range, ranges.items, {}, Range.lessThan);
    var next: u64 = 0;
    for (ranges.items) |range| {
        if (range.lo != next) return error.DiscontinuousPayload;
        next = range.hi;
    }
    if (next != payload_len) return error.DiscontinuousPayload;

    const w = weight orelse return error.MissingWeight;
    const dims = w.shape.first_two;
    if (w.shape.rank != 2 or dims[0] == 0 or dims[1] == 0 or dims[1] % hple_block != 0)
        return error.InvalidWeightGeometry;
    const rows = std.math.cast(usize, dims[0]) orelse return error.InvalidWeightGeometry;
    const dim = std.math.cast(usize, dims[1]) orelse return error.InvalidWeightGeometry;
    const weight_offset = base + w.range.lo;
    if (eql(u8, w.dtype, "BF16")) {
        if (scale != null) return error.UnexpectedScale;
        return .{ .rows = rows, .dim = dim, .weight_offset = weight_offset, .dtype = .bf16, .scale = null };
    }
    if (!eql(u8, w.dtype, "F8_E4M3")) return error.InvalidWeightDType;
    const s = scale orelse return error.MissingScale;
    if (!eql(u8, s.dtype, "F8_E8M0") and !eql(u8, s.dtype, "U8")) return error.InvalidScaleDType;
    const sd = s.shape.first_two;
    if (s.shape.rank != 2 or sd[0] == 0 or sd[1] == 0 or dims[0] % sd[0] != 0 or dims[1] % sd[1] != 0)
        return error.InvalidScaleGeometry;
    return .{
        .rows = rows,
        .dim = dim,
        .weight_offset = weight_offset,
        .dtype = .fp8,
        .scale = .{
            .offset = base + s.range.lo,
            .cols = @intCast(sd[1]),
            .row_group = @intCast(dims[0] / sd[0]),
            .col_group = @intCast(dims[1] / sd[1]),
        },
    };
}

fn expectToken(scanner: *std.json.Scanner, expected: std.json.TokenType) !void {
    if (try scanner.peekNextTokenType() != expected) return error.InvalidHeader;
    _ = try scanner.next();
}

fn nextString(scanner: *std.json.Scanner, strings: Allocator, max_len: usize) ![]const u8 {
    if (try scanner.peekNextTokenType() != .string) return error.InvalidHeader;
    return switch (try scanner.nextAllocMax(strings, .alloc_if_needed, max_len)) {
        .string, .allocated_string => |text| text,
        else => unreachable,
    };
}

fn nextInt(scanner: *std.json.Scanner) !u64 {
    if (try scanner.peekNextTokenType() != .number) return error.InvalidInteger;
    const digits = (try scanner.next()).number; // Complete input; numbers cannot span buffers.
    if (digits[0] == '-') return error.InvalidInteger;
    return std.fmt.parseInt(u64, digits, 10) catch error.InvalidInteger;
}

fn parseMetadata(scanner: *std.json.Scanner, allocator: Allocator, strings: Allocator, max_len: usize) !void {
    var keys: KeySet = .empty;
    defer keys.deinit(allocator);
    try expectToken(scanner, .object_begin);
    while (try scanner.peekNextTokenType() != .object_end) {
        const name = try nextString(scanner, strings, max_len);
        if ((try keys.getOrPut(allocator, name)).found_existing) return error.DuplicateKey;
        _ = try nextString(scanner, strings, max_len);
    }
    try expectToken(scanner, .object_end);
}

fn parseTensor(scanner: *std.json.Scanner, strings: Allocator, max_len: usize, payload_len: u64) !Tensor {
    var dtype: ?[]const u8 = null;
    var shape: ?Shape = null;
    var range: ?Range = null;
    try expectToken(scanner, .object_begin);
    while (try scanner.peekNextTokenType() != .object_end) {
        const key = try nextString(scanner, strings, max_len);
        if (eql(u8, key, "dtype")) {
            if (dtype != null) return error.DuplicateKey;
            dtype = try nextString(scanner, strings, max_len);
        } else if (eql(u8, key, "shape")) {
            if (shape != null) return error.DuplicateKey;
            try expectToken(scanner, .array_begin);
            var axes: Shape = .{};
            while (try scanner.peekNextTokenType() != .array_end) axes.append(try nextInt(scanner));
            try expectToken(scanner, .array_end);
            shape = axes;
        } else if (eql(u8, key, "data_offsets")) {
            if (range != null) return error.DuplicateKey;
            try expectToken(scanner, .array_begin);
            const lo = try nextInt(scanner);
            const hi = try nextInt(scanner);
            try expectToken(scanner, .array_end);
            range = .{ .lo = lo, .hi = hi };
        } else return error.UnknownTensorField;
    }
    try expectToken(scanner, .object_end);

    const dt = dtype orelse return error.MissingTensorField;
    const axes = shape orelse return error.MissingTensorField;
    const span = range orelse return error.MissingTensorField;
    if (span.lo > span.hi or span.hi > payload_len) return error.InvalidOffsets;
    if (dt.len == 0) return error.InvalidDType;
    const elements = axes.elements orelse return error.ShapeOverflow;
    const len = span.hi - span.lo;
    if (byte_widths.get(dt)) |width| {
        const expected = std.math.mul(u64, elements, width) catch return error.ShapeOverflow;
        if (expected != len) return error.TensorSizeMismatch;
    } else {
        // Unrelated tensors may use future or packed dtypes. Do not guess
        // their byte widths, but still validate shape, bounds and coverage.
        if ((elements == 0) != (len == 0)) return error.TensorSizeMismatch;
    }
    return .{ .dtype = dt, .shape = axes, .range = span };
}

const testing = std.testing;

fn writeLength(file: std.Io.File, len: u64) !void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, len, .little);
    try file.writePositionalAll(testing.io, &bytes, 0);
}

test "read BF16 header and absolute offset after an unrelated scalar" {
    const header =
        \\{"x.weight":{"data_offsets":[4,516],"shape":[2,128],"dtype":"BF16"},"scalar":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"empty":{"dtype":"U8","shape":[2,0],"data_offsets":[4,4]},"__metadata__":{"producer":"safetensors"}}
    ++ "   ";
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(testing.io, "weights", .{ .read = true });
    defer file.close(testing.io);
    try writeLength(file, header.len);
    try file.writePositionalAll(testing.io, header, 8);
    try file.setLength(testing.io, 8 + header.len + 516);

    const layout = try read(testing.allocator, testing.io, file, "x");
    try testing.expectEqual(.bf16, layout.dtype);
    try testing.expectEqual(2, layout.rows);
    try testing.expectEqual(128, layout.dim);
    try testing.expectEqual(8 + header.len + 4, layout.weight_offset);
    try testing.expectEqual(null, layout.scale);
    try testing.expectError(error.MissingWeight, read(testing.allocator, testing.io, file, ""));
}

test "FP8 accepts either scale tag and groups on both axes with u64 offsets" {
    for ([_][]const u8{ "F8_E8M0", "U8" }) |scale_tag| {
        const header = try std.fmt.allocPrint(testing.allocator,
            \\{{"prefix.weight":{{"dtype":"F8_E4M3","shape":[6,256],"data_offsets":[4294967308,4294968844]}},"opaque":{{"dtype":"FUTURE_PACKED","shape":[8589934592],"data_offsets":[0,4294967296]}},"prefix\u002escale":{{"dtype":"{s}","shape":[3,4],"data_offsets":[4294967296,4294967308]}}}}
        , .{scale_tag});
        defer testing.allocator.free(header);
        const layout = try parse(testing.allocator, header, 4294968844, "prefix");
        try testing.expectEqual(.fp8, layout.dtype);
        try testing.expectEqual(6, layout.rows);
        try testing.expectEqual(256, layout.dim);
        const base: u64 = 8 + @as(u64, @intCast(header.len));
        try testing.expectEqual(base + 4294967308, layout.weight_offset);
        try testing.expectEqual(Scale{
            .offset = base + 4294967296,
            .cols = 4,
            .row_group = 2,
            .col_group = 64,
        }, layout.scale.?);
    }
}

test "reject invalid header lengths and truncated header" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(testing.io, "truncated", .{ .read = true });
    defer file.close(testing.io);
    try file.setLength(testing.io, 7);
    try testing.expectError(error.TruncatedHeader, read(testing.allocator, testing.io, file, "x"));
    for ([_]u64{ 0, 1, max_header_len + 1, std.math.maxInt(u64) }) |len| {
        try writeLength(file, len);
        try testing.expectError(error.InvalidHeaderLength, read(testing.allocator, testing.io, file, "x"));
    }
    try writeLength(file, 2);
    try file.writePositionalAll(testing.io, "{", 8);
    try testing.expectError(error.TruncatedHeader, read(testing.allocator, testing.io, file, "x"));
}

test "reject malformed headers and tensor ranges including unrelated entries" {
    const cases = .{
        .{ error.InvalidHeader, " {}", 0 },
        .{ error.InvalidHeader, "{}\t", 0 },
        .{ error.SyntaxError, "{}{}", 0 },
        .{ error.InvalidHeader, "{\"__metadata__\":{\"source\":1}}", 0 },
        .{ error.DuplicateKey, "{\"__metadata__\":{},\"__metadata__\":{}}", 0 },
        .{ error.DuplicateKey, "{\"__metadata__\":{\"a\":\"b\",\"\\u0061\":\"c\"}}", 0 },
        .{ error.DuplicateKey, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]},\"\\u0078\":{}}", 1 },
        .{ error.DuplicateKey, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"\\u0073hape\":[],\"data_offsets\":[0,1]}}", 1 },
        .{ error.UnknownTensorField, "{\"x\":{\"unexpected\":[]}}", 0 },
        .{ error.MissingTensorField, "{\"x\":{\"dtype\":\"U8\",\"data_offsets\":[0,0]}}", 0 },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[-1],\"data_offsets\":[0,1]}}", 1 },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[1e0],\"data_offsets\":[0,1]}}", 1 },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,18446744073709551616]}}", 1 },
        .{ error.InvalidHeader, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1,1]}}", 1 },
        .{ error.ShapeOverflow, "{\"x\":{\"dtype\":\"F64\",\"shape\":[4294967296,4294967296],\"data_offsets\":[0,1]}}", 1 },
        .{ error.ShapeOverflow, "{\"x\":{\"dtype\":\"F64\",\"shape\":[9223372036854775808],\"data_offsets\":[0,1]}}", 1 },
        .{ error.TensorSizeMismatch, "{\"x\":{\"dtype\":\"I16\",\"shape\":[],\"data_offsets\":[0,1]}}", 1 },
        .{ error.InvalidOffsets, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[1,0]}}", 1 },
        .{ error.InvalidOffsets, "{\"x\":{\"dtype\":\"OPAQUE\",\"shape\":[],\"data_offsets\":[0,2]}}", 1 },
        .{ error.DiscontinuousPayload, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[1,2]}}", 2 },
        .{ error.DiscontinuousPayload, "{\"x.weight\":{\"dtype\":\"BF16\",\"shape\":[1,128],\"data_offsets\":[0,256]},\"other\":{\"dtype\":\"OPAQUE\",\"shape\":[],\"data_offsets\":[255,256]}}", 256 },
        .{ error.DiscontinuousPayload, "{}", 1 },
    };
    inline for (cases) |case| try testing.expectError(case[0], parse(testing.allocator, case[1], case[2], "x"));
}

test "reject unsupported weight and scale combinations and geometries" {
    const fp8 = "{\"x.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[6,128],\"data_offsets\":[0,768]}";
    const cases = .{
        .{ error.InvalidWeightGeometry, "{\"x.weight\":{\"dtype\":\"BF16\",\"shape\":[256],\"data_offsets\":[0,512]}}", 512 },
        .{ error.InvalidWeightGeometry, "{\"x.weight\":{\"dtype\":\"BF16\",\"shape\":[2,0],\"data_offsets\":[0,0]}}", 0 },
        .{ error.InvalidWeightGeometry, "{\"x.weight\":{\"dtype\":\"BF16\",\"shape\":[2,127],\"data_offsets\":[0,508]}}", 508 },
        .{ error.InvalidWeightDType, "{\"x.weight\":{\"dtype\":\"F32\",\"shape\":[1,128],\"data_offsets\":[0,512]}}", 512 },
        .{ error.UnexpectedScale, "{\"x.weight\":{\"dtype\":\"BF16\",\"shape\":[1,128],\"data_offsets\":[0,256]},\"x.scale\":{\"dtype\":\"U8\",\"shape\":[1,1],\"data_offsets\":[256,257]}}", 257 },
        .{ error.MissingScale, fp8 ++ "}", 768 },
        .{ error.InvalidScaleDType, fp8 ++ ",\"x.scale\":{\"dtype\":\"I8\",\"shape\":[1,1],\"data_offsets\":[768,769]}}", 769 },
        .{ error.InvalidScaleGeometry, fp8 ++ ",\"x.scale\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[768,769]}}", 769 },
        .{ error.InvalidScaleGeometry, fp8 ++ ",\"x.scale\":{\"dtype\":\"U8\",\"shape\":[0,1],\"data_offsets\":[768,768]}}", 768 },
        .{ error.InvalidScaleGeometry, fp8 ++ ",\"x.scale\":{\"dtype\":\"U8\",\"shape\":[1,0],\"data_offsets\":[768,768]}}", 768 },
        .{ error.InvalidScaleGeometry, fp8 ++ ",\"x.scale\":{\"dtype\":\"U8\",\"shape\":[4,4],\"data_offsets\":[768,784]}}", 784 },
        .{ error.InvalidScaleGeometry, fp8 ++ ",\"x.scale\":{\"dtype\":\"U8\",\"shape\":[3,3],\"data_offsets\":[768,777]}}", 777 },
    };
    inline for (cases) |case| try testing.expectError(case[0], parse(testing.allocator, case[1], case[2], "x"));
}
