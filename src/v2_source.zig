//! Host source ingestion for the Wave 2 compiler. Bindings use frontend ValueIds,
//! before any compiler rewrite. All offsets are absolute file byte offsets.
const std = @import("std");
const v2 = @import("v2");
const ir = v2.ir;
const pal = v2.pal;
const host_os = @import("pal/host_os.zig");
const onnx = @import("frontends/onnx.zig");
const gguf = @import("frontends/gguf.zig");
const zgraph = @import("frontends/zgraph.zig");
const safetensors = @import("frontends/safetensors_graph.zig");
const Allocator = std.mem.Allocator;

pub const Binding = union(enum) {
    none,
    /// A complete tensor's bytes in little-endian wire order.
    inline_bytes: []const u8,
    /// Index into Source.paths and an absolute byte range in that file.
    file_range: struct { shard: u32, offset: u64, bytes: u64 },
};

pub const Format = enum { onnx, gguf, zgraph, safetensors };

pub const Decode = struct {
    token: ir.ValueId,
    position: ir.ValueId,
    logits: ir.ValueId,
    vocab: u32,
    context: ?u32,
};

/// Move-only. Graph arrays, bindings, paths, and inline bytes live until deinit.
/// Source files must remain accessible and unchanged while a range is in use.
pub const Source = struct {
    arena: std.heap.ArenaAllocator,
    graph: ir.Graph,
    format: Format,
    /// Indexed by the original frontend graph's ValueId.
    bindings: []const Binding = &.{},
    paths: []const []const u8 = &.{},
    decode: ?Decode = null,

    pub fn deinit(self: *Source) void {
        self.graph.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    fn init(allocator: Allocator, format: Format) Source {
        return .{ .arena = .init(allocator), .graph = .init(allocator), .format = format };
    }

    fn allocBindings(self: *Source) ![]Binding {
        const bindings = try self.arena.allocator().alloc(Binding, self.graph.values.items.len);
        @memset(bindings, .none);
        self.bindings = bindings;
        return bindings;
    }

    fn setSinglePath(self: *Source, path: []const u8) !void {
        const a = self.arena.allocator();
        self.paths = try a.dupe([]const u8, &.{try a.dupe(u8, path)});
    }
};

pub const Options = struct {
    /// Explicit specialization for symbolic ONNX inputs. No dimensions are
    /// inferred from input names or silently pinned by the source loader.
    onnx_input_shapes: []const onnx.InputShape = &.{},
    /// A caller-selected fallback for one symbolic input of matching rank.
    /// Static dimensions from the source take precedence.
    onnx_default_shape: []const u64 = &.{},
};

pub fn load(allocator: Allocator, io: std.Io, path: []const u8) !Source {
    return loadWithOptions(allocator, io, path, .{});
}

/// Directory conventions:
/// * If `model.zgraph` exists, use it with raw `shard-0.bin`, `shard-1.bin`,
///   etc. Shard IDs used by the graph must be dense from zero.
/// * Otherwise, read headers of all *.safetensors files in bytewise filename
///   order. This produces a weights-only graph, with no executable topology.
/// A standalone .zgraph is topology-only: the Wave 1 interchange format does
/// not embed weights. With externally backed values, use the directory form.
pub fn loadWithOptions(allocator: Allocator, io: std.Io, path: []const u8, options: Options) !Source {
    const kind = (try std.Io.Dir.cwd().statFile(io, path, .{})).kind;
    const files = host_os.platform().io;
    if (kind == .directory) {
        if (options.onnx_input_shapes.len != 0) return error.UnexpectedOnnxInputShapes;
        return loadDirectory(allocator, io, files, path);
    }
    if (kind != .file) return error.NotModelFile;
    const extension = std.fs.path.extension(path);
    if (std.ascii.eqlIgnoreCase(extension, ".onnx")) return loadOnnx(allocator, files, path, options);
    if (options.onnx_input_shapes.len != 0) return error.UnexpectedOnnxInputShapes;
    if (std.ascii.eqlIgnoreCase(extension, ".gguf")) return loadGguf(allocator, files, path);
    if (std.ascii.eqlIgnoreCase(extension, ".zgraph")) return loadZgraph(allocator, io, files, path, null);
    if (std.ascii.eqlIgnoreCase(extension, ".safetensors")) return loadSafetensors(allocator, files, &.{path});
    return error.UnsupportedSourceFormat;
}

fn mapFile(files: pal.FileIo, path: []const u8) !pal.MappedRegion {
    const handle = try files.openRead(path);
    defer files.close(handle);
    const len = std.math.cast(usize, try files.fileSize(handle)) orelse return error.ModelTooLarge;
    return files.mapReadOnly(handle, len);
}

fn shardSize(io: std.Io, files: pal.FileIo, path: []const u8) !u64 {
    if ((try std.Io.Dir.cwd().statFile(io, path, .{})).kind != .file) return error.NotModelFile;
    const handle = try files.openRead(path);
    defer files.close(handle);
    return files.fileSize(handle);
}

fn rangeBinding(desc: ir.TensorDesc, size: u64) !Binding {
    if (desc.storage_offset > size or desc.storage_bytes > size - desc.storage_offset)
        return error.InvalidSourceRange;
    return .{ .file_range = .{
        .shard = desc.storage_shard,
        .offset = desc.storage_offset,
        .bytes = desc.storage_bytes,
    } };
}

fn loadOnnx(allocator: Allocator, files: pal.FileIo, path: []const u8, options: Options) !Source {
    const region = try mapFile(files, path);
    defer region.deinit();
    const model = region.slice();
    var lowered = try onnx.lowerWithOptions(allocator, model, .{ .input_shapes = options.onnx_input_shapes });
    defer lowered.deinit();
    if (options.onnx_input_shapes.len == 0 and options.onnx_default_shape.len != 0 and lowered.graph.graph_inputs.items.len == 1) {
        const id = lowered.graph.graph_inputs.items[0];
        const desc = lowered.graph.values.items[id];
        if (desc.shape.rank == options.onnx_default_shape.len and desc.shape.staticElems() == null) {
            var dims: [ir.max_rank]u64 = undefined;
            for (desc.shape.slice(), options.onnx_default_shape, 0..) |d, fallback, i| dims[i] = if (d == .static) d.static else fallback;
            const shape: onnx.InputShape = .{ .name = lowered.values[id].name, .dims = dims[0..desc.shape.rank] };
            const specialized = try onnx.lowerWithOptions(allocator, model, .{ .input_shapes = &.{shape} });
            lowered.deinit();
            lowered = specialized;
        }
    }
    const graph = try lowered.nativeGraph();

    var source = Source.init(allocator, .onnx);
    errdefer source.deinit();
    // Transfer the graph arrays without retaining the frontend arenas or map.
    source.graph = graph.*;
    lowered.graph = .init(allocator);
    try source.setSinglePath(path);
    const a = source.arena.allocator();
    const bindings = try source.allocBindings();
    for (bindings, source.graph.values.items, lowered.values) |*binding, *desc, value| {
        const tensor = value.tensor orelse continue;
        if (tensor.raw_data) |raw| {
            // Some frontend-produced literals (e.g. pool indices) are not in
            // the mapped protobuf. Only use file ranges for actual sub-slices.
            const base = @intFromPtr(model.ptr);
            const addr = @intFromPtr(raw.ptr);
            if (addr >= base and addr - base <= model.len and raw.len <= model.len - (addr - base)) {
                desc.storage_offset = addr - base;
                desc.storage_bytes = raw.len;
                binding.* = try rangeBinding(desc.*, model.len);
                continue;
            }
            binding.* = .{ .inline_bytes = try a.dupe(u8, raw) };
        } else {
            binding.* = .{ .inline_bytes = try serializeOnnxTyped(a, tensor) };
        }
    }
    return source;
}

/// Convert protobuf typed fields to canonical little-endian tensor bytes,
/// preserving exact float bits. Typed sub-byte data is not supported.
fn serializeOnnxTyped(a: Allocator, tensor: onnx.Tensor) ![]const u8 {
    const dtype = tensor.elem_type.core() orelse return error.UnsupportedOnnxTypedData;
    const stride = dtype.byteSize() orelse return error.UnsupportedOnnxTypedData;
    const count = std.math.cast(usize, try tensor.elementCount()) orelse return error.ModelTooLarge;
    var it = try tensor.typedData();
    // Count and validate without first allocating an arbitrarily large tensor
    // from only its declared shape (typed fields can be truncated or absent).
    var check = it;
    for (0..count) |_| _ = (try check.next()) orelse return error.InvalidTensorDataLength;
    if (try check.next() != null) return error.InvalidTensorDataLength;
    const bytes = try a.alloc(u8, try std.math.mul(usize, count, stride));
    errdefer a.free(bytes);
    for (0..count) |i| {
        const bits = (try it.next()).?;
        const signed: i64 = @bitCast(bits);
        const start = i * stride;
        switch (dtype) {
            .f32, .u32 => std.mem.writeInt(u32, bytes[start..][0..4], std.math.cast(u32, bits) orelse return error.InvalidTensorData, .little),
            .i32 => std.mem.writeInt(i32, bytes[start..][0..4], std.math.cast(i32, signed) orelse return error.InvalidTensorData, .little),
            .f16, .bf16, .u16 => std.mem.writeInt(u16, bytes[start..][0..2], std.math.cast(u16, bits) orelse return error.InvalidTensorData, .little),
            .i16 => std.mem.writeInt(i16, bytes[start..][0..2], std.math.cast(i16, signed) orelse return error.InvalidTensorData, .little),
            .f8_e4m3, .f8_e5m2, .u8 => bytes[start] = std.math.cast(u8, bits) orelse return error.InvalidTensorData,
            .i8 => bytes[start] = @bitCast(std.math.cast(i8, signed) orelse return error.InvalidTensorData),
            .bool_ => bytes[start] = std.math.cast(u1, bits) orelse return error.InvalidTensorData,
            .f4_e2m1, .packed_quant => unreachable,
        }
    }
    return bytes;
}

fn loadGguf(allocator: Allocator, files: pal.FileIo, path: []const u8) !Source {
    var file = try gguf.parseFromFile(allocator, files, path);
    defer file.deinit();
    var decoded = try gguf.buildDecodeGraph(allocator, &file);
    defer decoded.deinit();
    const logits_shape = decoded.graph.values.items[decoded.logits].shape;
    if (logits_shape.rank != 1 or logits_shape.dims[0] != .static) return error.InvalidDecodeLogits;
    const vocab = std.math.cast(u32, logits_shape.dims[0].static) orelse return error.InvalidDecodeLogits;
    const context = if (file.modelMetadata("context_length")) |value|
        std.math.cast(u32, value.asUnsigned() orelse return error.InvalidModelMetadata) orelse return error.InvalidModelMetadata
    else
        null;

    var source = Source.init(allocator, .gguf);
    errdefer source.deinit();
    source.graph = decoded.graph;
    decoded.graph = .init(allocator);
    source.decode = .{ .token = decoded.token, .position = decoded.position, .logits = decoded.logits, .vocab = vocab, .context = context };
    try source.setSinglePath(path);
    const bindings = try source.allocBindings();
    for (source.graph.values.items, bindings) |desc, *binding| if (desc.kind == .weight) {
        if (desc.storage_shard != 0) return error.InvalidSourceShard;
        binding.* = try rangeBinding(desc, file.file_size);
    };
    const a = source.arena.allocator();
    for (decoded.constants) |constant| {
        const bytes = switch (constant.data) {
            .u32 => |items| try wordsToBytes(a, items),
            .f32 => |items| try wordsToBytes(a, items),
        };
        bindings[constant.value] = .{ .inline_bytes = bytes };
    }
    return source;
}

fn wordsToBytes(a: Allocator, words: anytype) ![]const u8 {
    const bytes = try a.alloc(u8, try std.math.mul(usize, words.len, 4));
    for (words, 0..) |word, i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(word), .little);
    return bytes;
}

fn loadZgraph(allocator: Allocator, io: std.Io, files: pal.FileIo, path: []const u8, shard_dir: ?[]const u8) !Source {
    const region = try mapFile(files, path);
    defer region.deinit();
    const payload = region.slice();
    var source = Source.init(allocator, .zgraph);
    errdefer source.deinit();
    source.graph = if (std.mem.startsWith(u8, payload, "ZGRF"))
        try zgraph.decodeBinary(allocator, payload)
    else
        try zgraph.decodeJson(allocator, payload);
    const bindings = try source.allocBindings();
    const a = source.arena.allocator();
    var shard_count: usize = 0;
    for (source.graph.values.items, 0..) |desc, id| {
        if (desc.id != id) return error.NonCanonicalValueIds;
        if (desc.kind != .constant and desc.kind != .weight) continue;
        if (desc.storage_bytes == 0) {
            if (desc.shape.staticElems() == 0) {
                bindings[id] = .{ .inline_bytes = &.{} };
                continue;
            }
            return error.MissingZgraphPayload;
        }
        if (shard_dir == null) return error.ZgraphRequiresShardDirectory;
        if (desc.storage_shard >= bindings.len) return error.InvalidSourceShard;
        shard_count = @max(shard_count, @as(usize, desc.storage_shard) + 1);
    }
    if (shard_count == 0) return source;

    const paths = try a.alloc([]const u8, shard_count);
    const sizes = try allocator.alloc(?u64, shard_count);
    defer allocator.free(sizes);
    @memset(sizes, null);
    for (source.graph.values.items, bindings) |desc, *binding| {
        if ((desc.kind != .weight and desc.kind != .constant) or desc.storage_bytes == 0) continue;
        const shard = desc.storage_shard;
        if (sizes[shard] == null) {
            const basename = try std.fmt.allocPrint(a, "shard-{d}.bin", .{shard});
            paths[shard] = try std.fs.path.join(a, &.{ shard_dir.?, basename });
            sizes[shard] = try shardSize(io, files, paths[shard]);
        }
        binding.* = try rangeBinding(desc, sizes[shard].?);
    }
    for (sizes) |size| if (size == null) return error.InvalidSourceShard;
    source.paths = paths;
    return source;
}

fn loadDirectory(allocator: Allocator, io: std.Io, files: pal.FileIo, path: []const u8) !Source {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var scratch: std.heap.ArenaAllocator = .init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const graph_stat = dir.statFile(io, "model.zgraph", .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (graph_stat) |stat| {
        if (stat.kind != .file) return error.NotModelFile;
        return loadZgraph(allocator, io, files, try std.fs.path.join(a, &.{ path, "model.zgraph" }), path);
    }

    var paths: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!std.ascii.eqlIgnoreCase(std.fs.path.extension(entry.name), ".safetensors")) continue;
        if ((try dir.statFile(io, entry.name, .{})).kind != .file) continue;
        try paths.append(a, try std.fs.path.join(a, &.{ path, entry.name }));
    }
    if (paths.items.len == 0) return error.NoSafetensorsShards;
    std.mem.sort([]const u8, paths.items, {}, pathLessThan);
    return loadSafetensors(allocator, files, paths.items);
}

fn pathLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn loadSafetensors(allocator: Allocator, files: pal.FileIo, paths: []const []const u8) !Source {
    var source = Source.init(allocator, .safetensors);
    errdefer source.deinit();
    const a = source.arena.allocator();
    const owned_paths = try a.alloc([]const u8, paths.len);
    source.paths = owned_paths;
    var scratch: std.heap.ArenaAllocator = .init(allocator);
    defer scratch.deinit();
    const temp = scratch.allocator();
    var names: std.StringHashMapUnmanaged(void) = .empty;
    for (paths, owned_paths, 0..) |path, *owned, i| {
        owned.* = try a.dupe(u8, path);
        const shard = std.math.cast(u32, i) orelse return error.InvalidSourceShard;
        var weights = try safetensors.readHeader(allocator, files, path, .{ .storage_shard = shard });
        defer weights.deinit();
        for (weights.entries()) |weight| {
            const entry = try names.getOrPut(temp, weight.name);
            if (entry.found_existing) return error.DuplicateTensorAcrossShards;
            entry.key_ptr.* = try temp.dupe(u8, weight.name);
        }
        _ = try weights.addToGraph(&source.graph);
    }
    const bindings = try source.allocBindings();
    for (source.graph.values.items, bindings) |desc, *binding| {
        // Header parser verifies byte count and file bounds for each range.
        binding.* = .{ .file_range = .{ .shard = desc.storage_shard, .offset = desc.storage_offset, .bytes = desc.storage_bytes } };
    }
    return source;
}

const t = std.testing;

fn testMessage(comptime field: u8, comptime payload: []const u8) []const u8 {
    return &[_]u8{ (field << 3) | 2, payload.len } ++ payload;
}

fn testPath(dir: std.Io.Dir, name: []const u8, out: *[std.Io.Dir.max_path_bytes]u8) ![]const u8 {
    return out[0..try dir.realPathFile(t.io, name, out)];
}

test "source ONNX retains raw ranges and exact typed payloads" {
    const raw = "\x00\x00\x80\x3f";
    const raw_tensor = comptime "\x08\x01\x10\x01" ++ testMessage(8, "raw") ++ testMessage(9, raw);
    // int8 TensorProto int32_data: -2 (sign-extended protobuf varint), 1.
    const ints = "\xfe\xff\xff\xff\xff\xff\xff\xff\xff\x01\x01";
    const typed = comptime "\x08\x02\x10\x03" ++ testMessage(8, "typed") ++ testMessage(5, ints);
    const graph = comptime testMessage(5, raw_tensor) ++ testMessage(5, typed) ++
        testMessage(12, testMessage(1, "raw")) ++ testMessage(12, testMessage(1, "typed"));
    const model = testMessage(7, graph);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "sample.ONNX", .data = model });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try testPath(tmp.dir, "sample.ONNX", &path_buf);
    var source = try load(t.allocator, t.io, path);
    defer source.deinit();
    try t.expectEqual(.onnx, source.format);
    try t.expectEqualStrings(path, source.paths[0]);
    try t.expectEqualDeep(ir.Shape.fromStatic(&.{2}), source.graph.values.items[1].shape);
    const range = source.bindings[0].file_range;
    try t.expectEqual(@as(u32, 0), range.shard);
    try t.expectEqual(@as(u64, 4), range.bytes);
    try t.expectEqualStrings(raw, model[@intCast(range.offset)..][0..4]);
    try t.expectEqualSlices(u8, &.{ 0xfe, 1 }, source.bindings[1].inline_bytes);
    try t.expectError(error.InvalidTensorDataLength, serializeOnnxTyped(t.allocator, .{
        .dims = &.{2},
        .elem_type = .float,
        .proto = testMessage(4, raw),
    }));
    const nan = "\x34\x12\xc0\x7f";
    const serialized = try serializeOnnxTyped(t.allocator, .{ .elem_type = .float, .proto = testMessage(4, nan) });
    defer t.allocator.free(serialized);
    try t.expectEqualSlices(u8, nan, serialized);
}

fn writeTestSafetensor(dir: std.Io.Dir, filename: []const u8, comptime name: []const u8) !void {
    const header = "{\"" ++ name ++ "\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const data = &[_]u8{ header.len, 0, 0, 0, 0, 0, 0, 0 } ++ header ++ "\x43";
    try dir.writeFile(t.io, .{ .sub_path = filename, .data = data });
}

test "source safetensors directory orders shards and rejects duplicate tensors" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeTestSafetensor(tmp.dir, "z.safetensors", "z");
    try writeTestSafetensor(tmp.dir, "a.safetensors", "a");
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try testPath(tmp.dir, ".", &path_buf);
    var source = try load(t.allocator, t.io, path);
    defer source.deinit();
    try t.expectEqual(.safetensors, source.format);
    try t.expectEqual(@as(usize, 0), source.graph.nodes.items.len);
    try t.expectEqual(@as(usize, 0), source.graph.graph_outputs.items.len);
    try t.expectEqual(@as(usize, 2), source.bindings.len);
    for (source.paths, source.bindings, [_][]const u8{ "a.safetensors", "z.safetensors" }, 0..) |shard, binding, filename, i| {
        try t.expectEqualStrings(filename, std.fs.path.basename(shard));
        try t.expectEqual(i, binding.file_range.shard);
        try t.expectEqual(@as(u64, 1), binding.file_range.bytes);
    }
    try writeTestSafetensor(tmp.dir, "b.safetensors", "a");
    try t.expectError(error.DuplicateTensorAcrossShards, load(t.allocator, t.io, path));
}

test "source zgraph standalone topology and directory shard conventions" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var graph = ir.Graph.init(t.allocator);
    defer graph.deinit();
    const input = try graph.addValue(.{ .id = undefined, .kind = .input, .dtype = .u8, .shape = .fromStatic(&.{1}) });
    try graph.graph_inputs.append(t.allocator, input);
    try graph.graph_outputs.append(t.allocator, input);
    const json = try zgraph.encodeJson(t.allocator, &graph);
    defer t.allocator.free(json);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "topology.zgraph", .data = json });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    {
        var source = try load(t.allocator, t.io, try testPath(tmp.dir, "topology.zgraph", &path_buf));
        defer source.deinit();
        try t.expectEqual(.zgraph, source.format);
        try t.expectEqualSlices(ir.ValueId, &.{input}, source.graph.graph_inputs.items);
        try t.expectEqual(.none, source.bindings[input]);
    }
    const weight = try graph.addValue(.{ .id = undefined, .kind = .weight, .dtype = .u8, .shape = .fromStatic(&.{2}), .storage_offset = 2, .storage_bytes = 2 });
    const binary = try zgraph.encodeBinary(t.allocator, &graph);
    defer t.allocator.free(binary);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.zgraph", .data = binary });
    try t.expectError(error.ZgraphRequiresShardDirectory, load(t.allocator, t.io, try testPath(tmp.dir, "model.zgraph", &path_buf)));
    const dir_path = try testPath(tmp.dir, ".", &path_buf);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "shard-0.bin", .data = "abc" });
    try t.expectError(error.InvalidSourceRange, load(t.allocator, t.io, dir_path));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "shard-0.bin", .data = "abcd" });
    var source = try load(t.allocator, t.io, dir_path);
    defer source.deinit();
    try t.expectEqualStrings("shard-0.bin", std.fs.path.basename(source.paths[0]));
    try t.expectEqual(@as(u64, 2), source.bindings[weight].file_range.offset);
}

fn testAsset(key: []const u8) ![]const u8 {
    return t.environ.getAlloc(t.allocator, key) catch |err| switch (err) {
        error.EnvironmentVariableMissing => error.SkipZigTest,
        else => err,
    };
}

test "source live ONNX ResNet needs specialization and binds pool indices" {
    const path = try testAsset("ZORD_ONNX_FP32");
    defer t.allocator.free(path);
    try t.expectError(error.RequiresOnnxExtensions, load(t.allocator, t.io, path));
    var source = try loadWithOptions(t.allocator, t.io, path, .{
        .onnx_input_shapes = &.{.{ .name = "pixel_values", .dims = &.{ 1, 3, 224, 224 } }},
    });
    defer source.deinit();
    for (source.graph.values.items) |value| for (value.shape.slice()) |dim| try t.expect(dim == .static);
    var gathers: usize = 0;
    var maxima: usize = 0;
    for (source.graph.nodes.items) |node| switch (node.op) {
        .gather => |attr| {
            try t.expectEqual(@as(i8, 2 + @as(i8, @intCast(gathers))), attr.axis);
            const id = node.inputSlice()[1];
            const desc = source.graph.values.items[id];
            try t.expectEqual(.i32, desc.dtype);
            try t.expectEqualDeep(ir.Shape.fromStatic(&.{ 56, 3 }), desc.shape);
            const bytes = source.bindings[id].inline_bytes;
            try t.expectEqual(@as(usize, 672), bytes.len);
            // Kernel 3, stride 2, pad 1; invalid edge samples repeat an
            // in-bounds sample from the same window, rather than adding zero.
            for (0..56) |pos| {
                const start = 2 * @as(i32, @intCast(pos)) - 1;
                for (0..3) |k| {
                    const expected = @max(0, start + @as(i32, @intCast(k)));
                    try t.expectEqual(expected, std.mem.readInt(i32, bytes[(pos * 3 + k) * 4 ..][0..4], .little));
                }
            }
            gathers += 1;
        },
        .reduce_max => |attr| {
            try t.expectEqual(@as(i8, 3 + @as(i8, @intCast(maxima))), attr.axis);
            try t.expect(!attr.keep_dims);
            maxima += 1;
        },
        else => {},
    };
    try t.expectEqual(@as(usize, 2), gathers);
    try t.expectEqual(@as(usize, 2), maxima);
}

fn testLiveGguf(key: []const u8, vocab: u32) !void {
    const path = try testAsset(key);
    defer t.allocator.free(path);
    var source = try load(t.allocator, t.io, path);
    defer source.deinit();
    try t.expectEqual(.gguf, source.format);
    const decode = source.decode orelse return error.MissingDecode;
    try t.expectEqual(vocab, decode.vocab);
    try t.expect((decode.context orelse 0) > 0);
    try t.expectEqualSlices(ir.ValueId, &.{ decode.token, decode.position }, source.graph.graph_inputs.items);
    try t.expectEqualSlices(ir.ValueId, &.{decode.logits}, source.graph.graph_outputs.items);
    var weights: usize = 0;
    var constants: usize = 0;
    for (source.graph.values.items, source.bindings) |desc, binding| switch (desc.kind) {
        .weight => {
            try t.expectEqual(@as(u32, 0), binding.file_range.shard);
            try t.expectEqual(desc.storage_offset, binding.file_range.offset);
            try t.expectEqual(desc.storage_bytes, binding.file_range.bytes);
            weights += 1;
        },
        .constant => {
            try t.expectEqual(4 * desc.shape.staticElems().?, binding.inline_bytes.len);
            constants += 1;
        },
        else => try t.expectEqual(.none, binding),
    };
    try t.expect(weights != 0 and constants != 0);
}

test "source live small GGUF decode" {
    try testLiveGguf("ZORD_GGUF_SMALL", 32000);
}

test "source live large GGUF decode" {
    try testLiveGguf("ZORD_GGUF_LARGE", 128256);
}
