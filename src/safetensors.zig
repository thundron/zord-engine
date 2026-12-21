//! Read-only, zero-copy safetensors on macOS, Linux and Windows. The backing file must
//! not be modified or truncated while mapped. A File has one owner; retain it
//! until every CPU view and every GPU command using the mapping is finished.
const std = @import("std");
const Allocator = std.mem.Allocator;
const posix = std.posix;
const windows = std.os.windows;
const is_windows = @import("builtin").os.tag == .windows;
const io = std.Io.Threaded.global_single_threaded.io();
const win32 = struct {
    extern "kernel32" fn CreateFileMappingW(windows.HANDLE, ?*anyopaque, u32, u32, u32, ?[*:0]const u16) callconv(.winapi) ?windows.HANDLE;
    extern "kernel32" fn MapViewOfFile(windows.HANDLE, u32, u32, u32, usize) callconv(.winapi) ?[*]align(page_min) const u8;
    extern "kernel32" fn UnmapViewOfFile(*const anyopaque) callconv(.winapi) windows.BOOL;
    extern "kernel32" fn CloseHandle(windows.HANDLE) callconv(.winapi) windows.BOOL;
};

pub const page_min = std.heap.page_size_min;
pub const max_header_len = 100_000_000;

pub const DType = enum {
    bool,
    u8,
    i8,
    f8_e4m3,
    f8_e5m2,
    f8_e8m0,
    u16,
    i16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    u64,
    i64,
    f64,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .bool, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }

    fn parse(name: []const u8) !DType {
        inline for (@typeInfo(DType).@"enum".field_names) |field| {
            const upper = comptime blk: {
                var buf: [field.len]u8 = undefined;
                _ = std.ascii.upperString(&buf, field);
                break :blk buf;
            };
            if (std.mem.eql(u8, name, &upper)) return @field(DType, field);
        }
        // In particular, do not guess the representation of sub-byte dtypes.
        return error.UnsupportedDType;
    }
};

pub const Tensor = struct {
    shape: []const usize,
    dtype: DType,
    /// A little-endian byte view. Neither the file format nor this API
    /// guarantees scalar alignment (some routed shards have odd offsets).
    bytes: []const u8,
    /// Absolute byte offset from the start of File.mapping, not the payload.
    offset: usize,
};

/// Own a file handle and its checked size. On POSIX, NONBLOCK avoids hanging
/// on a FIFO before it can be rejected by the regular-file check.
pub const RegularFile = struct {
    file: std.Io.File,
    size: usize,

    pub fn open(allocator: Allocator, path: []const u8) !RegularFile {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const file = if (is_windows) try std.Io.Dir.cwd().openFile(io, path, .{}) else try openPosix(allocator, path);
        errdefer file.close(io);
        const stat = try file.stat(io);
        if (stat.kind != .file) return error.NotRegularFile;
        const size = std.math.cast(usize, stat.size) orelse return error.FileTooLarge;
        return .{ .file = file, .size = size };
    }

    fn openPosix(allocator: Allocator, path: []const u8) !std.Io.File {
        const path_z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(path_z);
        const fd = while (true) {
            const rc = std.c.open(path_z.ptr, .{ .CLOEXEC = true, .NONBLOCK = true });
            switch (posix.errno(rc)) {
                .SUCCESS => break rc,
                .INTR => continue,
                .NOENT, .NOTDIR => return error.FileNotFound,
                .ACCES, .PERM => return error.AccessDenied,
                .NAMETOOLONG => return error.NameTooLong,
                .LOOP => return error.SymLinkLoop,
                .MFILE => return error.ProcessFdQuotaExceeded,
                .NFILE => return error.SystemFdQuotaExceeded,
                else => |err| return posix.unexpectedErrno(err),
            }
        };
        return .{ .handle = fd, .flags = .{ .nonblocking = true } };
    }

    pub fn close(self: RegularFile) void {
        self.file.close(io);
    }

    /// Map exactly the logical file bytes, excluding any end-of-page padding.
    pub fn map(self: RegularFile) ![]align(page_min) const u8 {
        if (self.size == 0) return error.EmptyFile;
        if (self.size > std.math.maxInt(isize) - std.heap.pageSize()) return error.FileTooLarge;
        if (is_windows) {
            const section = win32.CreateFileMappingW(self.file.handle, null, 0x02, 0, 0, null) orelse return error.FileMappingFailed; // PAGE_READONLY
            defer _ = win32.CloseHandle(section);
            const view = win32.MapViewOfFile(section, 0x04, 0, 0, self.size) orelse return error.FileMappingFailed; // FILE_MAP_READ
            return view[0..self.size];
        }
        return posix.mmap(null, self.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, self.file.handle, 0);
    }

    pub fn unmap(mapping: []align(page_min) const u8) void {
        if (is_windows) {
            _ = win32.UnmapViewOfFile(mapping.ptr);
        } else {
            posix.munmap(mapping);
        }
    }
};

const TensorMap = std.StringHashMapUnmanaged(Tensor);
const MetadataMap = std.StringHashMapUnmanaged([]const u8);

pub const File = struct {
    /// The complete file, including its header. `len` is the logical file
    /// size; use mappedLength() if a GPU wrapper needs a page-multiple extent.
    mapping: []align(page_min) const u8,
    data_offset: usize,
    tensors: TensorMap,
    metadata_entries: MetadataMap,
    arena: std.heap.ArenaAllocator,
    is_mapped: bool = false,

    pub fn open(allocator: Allocator, path: []const u8) !File {
        const source = try RegularFile.open(allocator, path);
        defer source.close();
        if (source.size < 8) return error.TruncatedHeader;
        const mapping = try source.map();
        errdefer RegularFile.unmap(mapping);
        var file = try parse(allocator, mapping);
        file.is_mapped = true;
        return file;
    }

    pub fn adviseSequential(self: *const File) void {
        if (!is_windows and self.is_mapped and self.mapping.len > 0) {
            posix.madvise(@constCast(self.mapping.ptr), self.mapping.len, posix.MADV.SEQUENTIAL) catch {};
        }
    }

    /// Release clean file-backed page-cache residency after copying weights into
    /// separate device buffers, preventing duplicate RAM pressure on large models.
    pub fn releasePages(self: *const File) void {
        if (!is_windows and self.is_mapped and self.mapping.len > 0) {
            posix.madvise(@constCast(self.mapping.ptr), self.mapping.len, posix.MADV.DONTNEED) catch {};
        }
    }

    pub fn deinit(self: *File) void {
        self.arena.deinit();
        RegularFile.unmap(self.mapping);
        self.* = undefined;
    }

    pub fn get(self: *const File, name: []const u8) !Tensor {
        return self.tensors.get(name) orelse error.TensorNotFound;
    }

    pub fn metadata(self: *const File, name: []const u8) ?[]const u8 {
        return self.metadata_entries.get(name);
    }

    pub fn count(self: *const File) usize {
        return self.tensors.count();
    }

    /// Full mmap page coverage, including inaccessible-to-tensors EOF padding.
    pub fn mappedLength(self: *const File) usize {
        return std.mem.alignForward(usize, self.mapping.len, std.heap.pageSize());
    }

    fn parse(allocator: Allocator, mapping: []align(page_min) const u8) !File {
        if (mapping.len < 8) return error.TruncatedHeader;
        const header_len = std.mem.readInt(u64, mapping[0..8], .little);
        if (header_len < 2 or header_len > max_header_len) return error.InvalidHeaderLength;
        if (header_len > mapping.len - 8) return error.TruncatedHeader;
        const data_offset = 8 + @as(usize, @intCast(header_len));
        // The format permits space padding, not a leading BOM/whitespace.
        const header = std.mem.trimEnd(u8, mapping[8..data_offset], " ");
        if (header.len < 2 or header[0] != '{' or header[header.len - 1] != '}') return error.InvalidHeader;
        var scanner = std.json.Scanner.initCompleteInput(allocator, header);
        defer scanner.deinit();
        try expectToken(&scanner, .object_begin);

        var file: File = .{
            .mapping = mapping,
            .data_offset = data_offset,
            .tensors = .empty,
            .metadata_entries = .empty,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer file.arena.deinit();
        const arena = file.arena.allocator();
        var dimensions: std.ArrayList(usize) = .empty;
        defer dimensions.deinit(allocator);
        var seen_metadata = false;
        while (try scanner.peekNextTokenType() != .object_end) {
            const name = try nextString(&scanner, arena, header.len);
            if (std.mem.eql(u8, name, "__metadata__")) {
                if (seen_metadata) return error.DuplicateField;
                seen_metadata = true;
                try expectToken(&scanner, .object_begin);
                while (try scanner.peekNextTokenType() != .object_end) {
                    const key = try nextString(&scanner, arena, header.len);
                    const value = try nextString(&scanner, arena, header.len);
                    const entry = try file.metadata_entries.getOrPut(arena, key);
                    if (entry.found_existing) return error.DuplicateField;
                    entry.value_ptr.* = value;
                }
                try expectToken(&scanner, .object_end);
            } else {
                const entry = try file.tensors.getOrPut(arena, name);
                if (entry.found_existing) return error.DuplicateTensor;
                entry.value_ptr.* = try parseTensor(&scanner, &dimensions, allocator, arena, header.len, mapping, data_offset);
            }
        }
        try expectToken(&scanner, .object_end);
        try expectToken(&scanner, .end_of_document);
        try validateCoverage(allocator, file);
        return file;
    }
};

fn expectToken(scanner: *std.json.Scanner, expected: std.json.TokenType) !void {
    if (try scanner.peekNextTokenType() != expected) return error.InvalidHeader;
    _ = try scanner.next();
}

fn nextString(scanner: *std.json.Scanner, allocator: Allocator, max_len: usize) ![]const u8 {
    if (try scanner.peekNextTokenType() != .string) return error.InvalidHeader;
    return switch (try scanner.nextAllocMax(allocator, .alloc_if_needed, max_len)) {
        .string, .allocated_string => |text| text,
        else => unreachable,
    };
}

fn nextSize(scanner: *std.json.Scanner, allocator: Allocator) !usize {
    if (try scanner.peekNextTokenType() != .number) return error.InvalidInteger;
    // usize cannot exceed 39 decimal digits even on a 128-bit target.
    return switch (try scanner.nextAllocMax(allocator, .alloc_if_needed, 39)) {
        .number => |text| parseSize(text),
        .allocated_number => |text| blk: {
            defer allocator.free(text);
            break :blk parseSize(text);
        },
        else => unreachable,
    };
}

fn parseSize(text: []const u8) !usize {
    if (text[0] == '-') return error.InvalidInteger;
    return std.fmt.parseInt(usize, text, 10) catch return error.InvalidInteger;
}

fn parseTensor(
    scanner: *std.json.Scanner,
    dimensions: *std.ArrayList(usize),
    allocator: Allocator,
    arena: Allocator,
    header_len: usize,
    mapping: []const u8,
    data_offset: usize,
) !Tensor {
    try expectToken(scanner, .object_begin);
    var dtype: ?DType = null;
    var offsets: ?[2]usize = null;
    var seen_shape = false;
    dimensions.clearRetainingCapacity();
    while (try scanner.peekNextTokenType() != .object_end) {
        const key = try nextString(scanner, arena, header_len);
        if (std.mem.eql(u8, key, "dtype")) {
            if (dtype != null) return error.DuplicateField;
            dtype = try DType.parse(try nextString(scanner, arena, header_len));
        } else if (std.mem.eql(u8, key, "shape")) {
            if (seen_shape) return error.DuplicateField;
            seen_shape = true;
            try expectToken(scanner, .array_begin);
            while (try scanner.peekNextTokenType() != .array_end) {
                try dimensions.append(allocator, try nextSize(scanner, allocator));
            }
            try expectToken(scanner, .array_end);
        } else if (std.mem.eql(u8, key, "data_offsets")) {
            if (offsets != null) return error.DuplicateField;
            try expectToken(scanner, .array_begin);
            const start = try nextSize(scanner, allocator);
            const end = try nextSize(scanner, allocator);
            try expectToken(scanner, .array_end);
            offsets = .{ start, end };
        } else return error.UnknownTensorField;
    }
    try expectToken(scanner, .object_end);
    const dt = dtype orelse return error.MissingTensorField;
    const range = offsets orelse return error.MissingTensorField;
    if (!seen_shape) return error.MissingTensorField;
    if (range[0] > range[1] or range[1] > mapping.len - data_offset) return error.InvalidOffsets;

    const shape = dimensions.items;
    // A zero axis makes the tensor empty regardless of other axes; an empty
    // shape instead denotes one scalar.
    var expected: usize = 0;
    if (std.mem.indexOfScalar(usize, shape, 0) == null) {
        expected = dt.byteSize();
        for (shape) |dim| expected = std.math.mul(usize, expected, dim) catch return error.ShapeOverflow;
    }
    if (expected != range[1] - range[0]) return error.SizeMismatch;
    const offset = data_offset + range[0];
    return .{
        .dtype = dt,
        .shape = try arena.dupe(usize, shape),
        .bytes = mapping[offset .. data_offset + range[1]],
        .offset = offset,
    };
}

const Range = struct {
    offset: usize,
    len: usize,

    fn lessThan(_: void, a: Range, b: Range) bool {
        // Empty tensors sort before a nonempty tensor at the same offset.
        if (a.offset == b.offset) return a.len < b.len;
        return a.offset < b.offset;
    }
};

fn validateCoverage(allocator: Allocator, file: File) !void {
    const ranges = try allocator.alloc(Range, file.count());
    defer allocator.free(ranges);
    var tensors = file.tensors.valueIterator();
    for (ranges) |*range| {
        const tensor = tensors.next().?;
        range.* = .{ .offset = tensor.offset, .len = tensor.bytes.len };
    }
    std.mem.sortUnstable(Range, ranges, {}, Range.lessThan);
    var next = file.data_offset;
    for (ranges) |range| {
        if (range.offset != next) return error.DiscontinuousPayload;
        next += range.len; // Individually proven to be within the mapping.
    }
    if (next != file.mapping.len) return error.DiscontinuousPayload;
}

const testing = std.testing;

fn fixture(header: []const u8, payload: []const u8) ![]align(page_min) u8 {
    const result = try testing.allocator.alignedAlloc(u8, .fromByteUnits(page_min), 8 + header.len + payload.len);
    std.mem.writeInt(u64, result[0..8], header.len, .little);
    @memcpy(result[8 .. 8 + header.len], header);
    @memcpy(result[8 + header.len ..], payload);
    return result;
}

test "mmap owns unaligned payload views, offsets, scalar and empty shapes" {
    const header = (
        \\{"s":{"dtype":"I16","data_offsets":[4,6],"shape":[]},"__metadata__":{"note":"valu\u0065"},"a\u0062":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]},"empty":{"dtype":"F32","shape":[2,0],"data_offsets":[4,4]}}
    ) ++ " ";
    const contents = try fixture(header, "abcdef");
    defer testing.allocator.free(contents);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "weights", .data = contents });
    const path = try std.Io.Dir.path.join(testing.allocator, &.{ testing.TmpDir.parent_dir_path, &tmp.sub_path, "weights" });
    defer testing.allocator.free(path);
    var file = try File.open(testing.allocator, path);
    defer file.deinit();
    try testing.expectEqual(contents.len, file.mapping.len);
    try testing.expectEqual(0, file.mappedLength() % std.heap.pageSize());
    try testing.expect(file.mappedLength() >= file.mapping.len);
    try testing.expectEqualStrings("value", file.metadata("note").?);
    try testing.expectEqual(3, file.count());
    const tensor = try file.get("ab");
    try testing.expectEqual(DType.bf16, tensor.dtype);
    try testing.expectEqualSlices(usize, &.{2}, tensor.shape);
    try testing.expectEqualStrings("abcd", tensor.bytes);
    try testing.expectEqual(8 + header.len, tensor.offset);
    try testing.expectEqual(@intFromPtr(file.mapping.ptr) + tensor.offset, @intFromPtr(tensor.bytes.ptr));
    try testing.expectEqual(0, (try file.get("s")).shape.len);
    try testing.expectEqualStrings("ef", (try file.get("s")).bytes);
    try testing.expectEqual(0, (try file.get("empty")).bytes.len);
    try testing.expectError(error.TensorNotFound, file.get("absent"));
    try testing.expectError(error.NotRegularFile, File.open(testing.allocator, "."));
    try testing.expectError(error.InvalidPath, File.open(testing.allocator, "bad\x00path"));
}

test "reject malformed headers, dimensions, and payload layouts" {
    const cases = .{
        .{ error.InvalidHeader, " {}", "" },
        .{ error.InvalidHeader, "{}\t", "" },
        .{ error.InvalidHeader, "{\"__metadata__\":{\"a\":1}}", "" },
        .{ error.DuplicateField, "{\"__metadata__\":{},\"__metadata__\":{}}", "" },
        .{ error.DuplicateTensor, "{\"x\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]},\"\\u0078\":{}}", "" },
        .{ error.MissingTensorField, "{\"x\":{\"dtype\":\"U8\",\"data_offsets\":[0,0]}}", "" },
        .{ error.DuplicateField, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"shape\":[],\"data_offsets\":[0,1]}}", "x" },
        .{ error.UnsupportedDType, "{\"x\":{\"dtype\":\"BAR\",\"shape\":[],\"data_offsets\":[0,1]}}", "x" },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[-1],\"data_offsets\":[0,1]}}", "x" },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[1e0],\"data_offsets\":[0,1]}}", "x" },
        .{ error.InvalidInteger, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,18446744073709551616]}}", "x" },
        .{ error.ShapeOverflow, "{\"x\":{\"dtype\":\"F64\",\"shape\":[4294967295,4294967295],\"data_offsets\":[0,0]}}", "" },
        .{ error.SizeMismatch, "{\"x\":{\"dtype\":\"I16\",\"shape\":[],\"data_offsets\":[0,1]}}", "x" },
        .{ error.InvalidOffsets, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[1,0]}}", "x" },
        .{ error.InvalidOffsets, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,2]}}", "x" },
        .{ error.DiscontinuousPayload, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[1,2]}}", "xy" },
        .{ error.DiscontinuousPayload, "{\"x\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]},\"y\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,1]}}", "x" },
        .{ error.DiscontinuousPayload, "{}", "trailing" },
    };
    inline for (cases) |case| {
        const bytes = try fixture(case[1], case[2]);
        defer testing.allocator.free(bytes);
        try testing.expectError(case[0], File.parse(testing.allocator, bytes));
    }
    const bytes = try fixture("{}", "");
    defer testing.allocator.free(bytes);
    try testing.expectError(error.TruncatedHeader, File.parse(testing.allocator, bytes[0..7]));
    try testing.expectError(error.TruncatedHeader, File.parse(testing.allocator, bytes[0..9]));
    std.mem.writeInt(u64, bytes[0..8], max_header_len + 1, .little);
    try testing.expectError(error.InvalidHeaderLength, File.parse(testing.allocator, bytes));
}

test "live Qwen4 export shard headers" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_CHECKPOINT") orelse return error.SkipZigTest);
    const allocator = testing.allocator;
    for (0..42) |i| {
        var name_buf: [64]u8 = undefined;
        const name = switch (i) {
            40 => "dense.safetensors",
            41 => "vision.safetensors",
            else => try std.fmt.bufPrint(&name_buf, "routed_L{d:0>2}.safetensors", .{i}),
        };
        const path = try std.Io.Dir.path.join(allocator, &.{ root, name });
        defer allocator.free(path);
        var file = try File.open(allocator, path);
        defer file.deinit();
        switch (i) {
            40 => {
                try testing.expectEqual(1644, file.count());
                const t = try file.get("model.language_model.embed_tokens.weight");
                try testing.expectEqual(DType.bf16, t.dtype);
                try testing.expectEqualSlices(usize, &.{ 248320, 2048 }, t.shape);
            },
            41 => {
                try testing.expectEqual(333, file.count());
                try testing.expectEqual(1, file.data_offset % 2);
                const t = try file.get("model.visual.blocks.0.attn.qkv.weight");
                try testing.expectEqual(DType.bf16, t.dtype);
                try testing.expectEqualSlices(usize, &.{ 3456, 1152 }, t.shape);
            },
            else => {
                try testing.expectEqual(2048, file.count());
                try testing.expectEqualStrings("mul1", file.metadata("codebook").?);
                const key = try std.fmt.bufPrint(&name_buf, "layers.{d}.experts.0.gate_up.trellis", .{i});
                const t = try file.get(key);
                try testing.expectEqual(DType.i16, t.dtype);
                try testing.expectEqualSlices(usize, &.{ 128, 64 }, t.shape[0..2]);
            },
        }
    }
}
