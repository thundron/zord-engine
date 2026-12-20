//! Host source ingestion for the Wave 2 compiler. Bindings use frontend ValueIds,
//! before any compiler rewrite. All offsets are absolute file byte offsets.
const std = @import("std");
const v2 = @import("v2");
const ir = v2.ir;
const pal = v2.pal;

test {
    _ = @import("app/c_abi_test.zig");
    _ = @import("pal/linux_uring.zig");
    _ = @import("hal/hcq_linux.zig");
    _ = @import("hal/pci_mmio.zig");
}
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
    file_range: FileRange,
    /// A device tensor packed from disjoint whole-tensor ranges, in order.
    packed_ranges: []const FileRange,
};

pub const FileRange = struct {
    /// Index into Source.paths and an absolute byte range in that file.
    shard: u32,
    offset: u64,
    bytes: u64,

    /// Borrow bytes from the mapping of `shard`. The caller owns the mapping
    /// and must keep it alive as long as the returned slice is used.
    pub fn slice(self: FileRange, region: pal.MappedRegion) ![]const u8 {
        const offset = std.math.cast(usize, self.offset) orelse return error.InvalidSourceRange;
        const bytes = std.math.cast(usize, self.bytes) orelse return error.InvalidSourceRange;
        if (offset > region.len or bytes > region.len - offset) return error.InvalidSourceRange;
        return region.slice()[offset..][0..bytes];
    }
};

/// Move-only tensor lookup by original ValueId with owned PAL mappings. The
/// source must outlive the table (inline constants are borrowed from it).
/// Creating a table maps each shard once; lookup returns sub-slices without
/// staging payloads. Graph inspection alone never needs to create a table.
pub const TensorTable = struct {
    allocator: Allocator,
    bindings: []const Binding,
    regions: []pal.MappedRegion,

    pub fn get(self: *const TensorTable, id: ir.ValueId) !?[]const u8 {
        if (id >= self.bindings.len) return error.InvalidValueRef;
        return switch (self.bindings[id]) {
            .none => null,
            .packed_ranges => error.NonContiguousBinding,
            .inline_bytes => |bytes| bytes,
            .file_range => |range| try self.view(range),
        };
    }

    /// Validate every mapped span (including scatter/gather bank pieces)
    /// without touching payload pages; return the number of bound values.
    pub fn verifyBindings(self: *const TensorTable) !usize {
        var count: usize = 0;
        for (self.bindings) |binding| switch (binding) {
            .none => {},
            .inline_bytes => count += 1,
            .file_range => |range| {
                _ = try self.view(range);
                count += 1;
            },
            .packed_ranges => |ranges| {
                for (ranges) |range| _ = try self.view(range);
                count += 1;
            },
        };
        return count;
    }

    pub fn view(self: *const TensorTable, range: FileRange) ![]const u8 {
        if (range.shard >= self.regions.len) return error.InvalidSourceShard;
        return range.slice(self.regions[range.shard]);
    }

    pub fn deinit(self: *TensorTable) void {
        for (self.regions) |region| region.deinit();
        self.allocator.free(self.regions);
        self.* = undefined;
    }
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
    topology: ?struct { layers: usize, kind: safetensors.GraphKind = .text } = null,

    /// Optional PAL mapping, independent of Source's lifetime. Map a shard
    /// once and use FileRange.slice for its tensors; loading itself does not
    /// map or copy safetensors payloads.
    pub fn mapShard(self: *const Source, shard: u32) !pal.MappedRegion {
        if (shard >= self.paths.len) return error.InvalidSourceShard;
        return mapFile(host_os.platform().io, self.paths[shard]);
    }

    pub fn mapWeights(self: *const Source, allocator: Allocator) !TensorTable {
        const regions = try allocator.alloc(pal.MappedRegion, self.paths.len);
        errdefer allocator.free(regions);
        var mapped: usize = 0;
        errdefer for (regions[0..mapped]) |region| region.deinit();
        for (regions) |*region| {
            region.* = try self.mapShard(std.math.cast(u32, mapped) orelse return error.InvalidSourceShard);
            mapped += 1;
        }
        return .{ .allocator = allocator, .bindings = self.bindings, .regions = regions };
    }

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

pub const GgufDecodeOptions = gguf.DecodeOptions;

pub const Options = struct {
    gguf_decode: GgufDecodeOptions = .{},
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
/// * Otherwise, `model.safetensors.index.json` is authoritative when present.
///   Without an index, prefer `model.safetensors`, or scan *.safetensors.
///   Shard IDs follow bytewise filename order, followed by any .hple sidecars.
///   The checkpoint may provide topology in addition to weight descriptors.
/// A standalone .zgraph is topology-only: the Wave 1 interchange format does
/// not embed weights. With externally backed values, use the directory form.
pub fn loadWithOptions(allocator: Allocator, io: std.Io, path: []const u8, options: Options) !Source {
    const kind = (try std.Io.Dir.cwd().statFile(io, path, .{})).kind;
    const files = host_os.platform().io;
    if (!std.meta.eql(options.gguf_decode, GgufDecodeOptions{}) and
        (kind != .file or !std.ascii.eqlIgnoreCase(std.fs.path.extension(path), ".gguf"))) return error.ExpectedGgufDecode;
    if (kind == .directory) {
        if (options.onnx_input_shapes.len != 0) return error.UnexpectedOnnxInputShapes;
        return loadDirectory(allocator, io, files, path);
    }
    if (kind != .file) return error.NotModelFile;
    const extension = std.fs.path.extension(path);
    if (std.ascii.eqlIgnoreCase(extension, ".onnx")) return loadOnnx(allocator, files, path, options);
    if (options.onnx_input_shapes.len != 0) return error.UnexpectedOnnxInputShapes;
    if (std.ascii.eqlIgnoreCase(extension, ".gguf")) return loadGguf(allocator, files, path, options.gguf_decode);
    if (std.ascii.eqlIgnoreCase(extension, ".zgraph")) return loadZgraph(allocator, io, files, path, null);
    if (std.ascii.eqlIgnoreCase(extension, ".safetensors")) {
        // A named standalone shard does not implicitly load siblings or the
        // directory's index. Adjacent configs can still describe its model.
        var dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{});
        defer dir.close(io);
        var scratch: std.heap.ArenaAllocator = .init(allocator);
        defer scratch.deinit();
        const config = try SafetensorsConfig.read(scratch.allocator(), dir, io);
        return loadSafetensors(allocator, io, files, config, &.{path}, &.{}, null);
    }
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

fn loadGguf(allocator: Allocator, files: pal.FileIo, path: []const u8, options: GgufDecodeOptions) !Source {
    var file = try gguf.parseFromFile(allocator, files, path);
    defer file.deinit();
    var decoded = try gguf.buildDecodeGraphWithOptions(allocator, &file, options);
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

const index_filename = "model.safetensors.index.json";
const canonical_shard = "model.safetensors";
const max_index_bytes = 64 * 1024 * 1024;
const max_config_bytes = 4 * 1024 * 1024;

fn loadDirectory(allocator: Allocator, io: std.Io, files: pal.FileIo, path: []const u8) !Source {
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var scratch: std.heap.ArenaAllocator = .init(allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    if (try optionalStat(dir, io, "model.zgraph", .{})) |stat| {
        if (stat.kind != .file) return error.NotModelFile;
        return loadZgraph(allocator, io, files, try std.fs.path.join(a, &.{ path, "model.zgraph" }), path);
    }

    var paths: std.ArrayList([]const u8) = .empty;
    const index = if (try readOptionalJson(a, dir, io, index_filename, max_index_bytes, false)) |json|
        try appendIndexedPaths(a, path, &paths, json)
    else
        null;
    const scan_weights = if (index != null) false else blk: {
        if (try optionalStat(dir, io, canonical_shard, .{})) |stat| {
            if (stat.kind == .file) {
                try paths.append(a, try std.fs.path.join(a, &.{ path, canonical_shard }));
                break :blk false;
            }
        }
        break :blk true;
    };

    const config = try SafetensorsConfig.read(a, dir, io);
    const declared_hple = try config.hpleFilename();
    var hple: std.ArrayList([]const u8) = .empty;
    if (declared_hple) |name| try hple.append(a, try std.fs.path.join(a, &.{ path, name }));
    const indexed_engram = config.hasEngramLayers();
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const ext = std.fs.path.extension(entry.name);
        const sidecar = declared_hple == null and std.ascii.eqlIgnoreCase(ext, ".hple");
        if (!sidecar and !(scan_weights and std.ascii.eqlIgnoreCase(ext, ".safetensors"))) continue;
        if (entry.kind != .file and entry.kind != .sym_link and entry.kind != .unknown) continue;
        if ((try dir.statFile(io, entry.name, .{})).kind != .file) continue;
        const full_path = try std.fs.path.join(a, &.{ path, entry.name });
        if (sidecar) {
            if (!indexed_engram and hple.items.len != 0) return error.AmbiguousHple;
            try hple.append(a, full_path);
        } else {
            try paths.append(a, full_path);
        }
    }
    if (paths.items.len == 0) return error.NoSafetensorsShards;
    std.mem.sortUnstable([]const u8, paths.items, {}, pathLessThan);
    std.mem.sortUnstable([]const u8, hple.items, {}, pathLessThan);
    return loadSafetensors(allocator, io, files, config, paths.items, hple.items, index);
}

fn optionalStat(dir: std.Io.Dir, io: std.Io, name: []const u8, options: std.Io.Dir.StatFileOptions) !?std.Io.File.Stat {
    return dir.statFile(io, name, options) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
}

fn readOptionalJson(a: Allocator, dir: std.Io.Dir, io: std.Io, name: []const u8, max_bytes: usize, allow_infinity: bool) !?std.json.Value {
    // Do not mistake a dangling index/config symlink for an absent file.
    var stat = try optionalStat(dir, io, name, .{ .follow_symlinks = false }) orelse return null;
    if (stat.kind == .sym_link) stat = try dir.statFile(io, name, .{});
    if (stat.kind != .file) return error.NotModelFile;
    if (stat.size > max_bytes) return error.SourceJsonTooLarge;
    const bytes = dir.readFileAlloc(io, name, a, .limited(max_bytes + 1)) catch |err| switch (err) {
        error.StreamTooLong => return error.SourceJsonTooLarge,
        else => return err,
    };
    if (allow_infinity) normalizeConfigInfinity(bytes);
    return try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .duplicate_field_behavior = .@"error" });
}

/// Some checkpoint exporters use Python's nonstandard bare Infinity for
/// an unbounded interval. Rewrite whole bare tokens to valid JSON exponent
/// notation; strings and strictly parsed indices are left untouched.
fn normalizeConfigInfinity(bytes: []u8) void {
    var i: usize = 0;
    var quoted = false;
    while (i < bytes.len) : (i += 1) {
        switch (bytes[i]) {
            '"' => quoted = !quoted,
            '\\' => if (quoted and i + 1 < bytes.len) {
                i += 1;
            },
            '-', 'I' => if (!quoted) {
                const signed: usize = @intFromBool(bytes[i] == '-');
                const start = i + signed;
                const stop = start + "Infinity".len;
                if (stop > bytes.len or !std.mem.eql(u8, bytes[start..stop], "Infinity")) continue;
                if (i > 0 and std.mem.findScalar(u8, " \r\n\t[:,", bytes[i - 1]) == null) continue;
                if (stop < bytes.len and std.mem.findScalar(u8, " \r\n\t]},", bytes[stop]) == null) continue;
                @memcpy(bytes[start..stop], "1e999   ");
                i = stop - 1;
            },
            else => {},
        }
    }
}

fn readConfig(a: Allocator, dir: std.Io.Dir, io: std.Io, name: []const u8) !?std.json.Value {
    const config = try readOptionalJson(a, dir, io, name, max_config_bytes, true) orelse return null;
    if (config != .object) return error.InvalidSafetensorsConfig;
    return config;
}

const SafetensorsConfig = struct {
    model: ?std.json.Value,
    quant: ?std.json.Value,

    fn read(a: Allocator, dir: std.Io.Dir, io: std.Io) !SafetensorsConfig {
        return .{
            .model = try readConfig(a, dir, io, "config.json"),
            .quant = (try readConfig(a, dir, io, "quantize_config.json")) orelse
                (try readConfig(a, dir, io, "quantization_config.json")),
        };
    }

    fn hasEngramLayers(c: SafetensorsConfig) bool {
        const model = c.model orelse return false;
        const text = model.object.get("text_config") orelse model;
        if (text != .object) return false;
        const layers = text.object.get("engram_layer_ids") orelse return false;
        return layers == .array and layers.array.items.len > 0;
    }

    fn hpleFilename(c: SafetensorsConfig) !?[]const u8 {
        const embedded = if (c.model) |model| model.object.get("quantization_config") else null;
        const name = (if (c.quant) |quant| quant.object.get("ple_hple") else null) orelse
            (if (embedded) |q| if (q == .object) q.object.get("ple_hple") else null else null) orelse return null;
        if (name == .null) return null;
        if (name != .string or !isAssetBasename(name.string, ".hple")) return error.InvalidHpleFilename;
        return name.string;
    }
};

fn appendIndexedPaths(a: Allocator, dir_path: []const u8, paths: *std.ArrayList([]const u8), index: std.json.Value) !std.json.ObjectMap {
    if (index != .object) return error.InvalidWeightIndex;
    const map = index.object.get("weight_map") orelse return error.InvalidWeightIndex;
    if (map != .object or map.object.count() == 0) return error.InvalidWeightIndex;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(a);
    for (map.object.values()) |shard| {
        if (shard != .string or !isAssetBasename(shard.string, ".safetensors")) return error.InvalidShardName;
        const entry = try seen.getOrPut(a, shard.string);
        if (!entry.found_existing) try paths.append(a, try std.fs.path.join(a, &.{ dir_path, shard.string }));
    }
    return map.object;
}

fn isAssetBasename(name: []const u8, suffix: []const u8) bool {
    return name.len > suffix.len and
        std.ascii.eqlIgnoreCase(name[name.len - suffix.len ..], suffix) and
        std.mem.indexOfAny(u8, name, "/\\:\x00") == null;
}

fn pathLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn loadSafetensors(
    allocator: Allocator,
    io: std.Io,
    files: pal.FileIo,
    config: SafetensorsConfig,
    paths: []const []const u8,
    hple: []const []const u8,
    index: ?std.json.ObjectMap,
) !Source {
    var source = Source.init(allocator, .safetensors);
    errdefer source.deinit();
    const a = source.arena.allocator();
    const owned_paths = try a.alloc([]const u8, try std.math.add(usize, paths.len, hple.len));
    source.paths = owned_paths;

    var scratch: std.heap.ArenaAllocator = .init(allocator);
    defer scratch.deinit();
    const temp = scratch.allocator();
    const sizes = try temp.alloc(u64, owned_paths.len);
    var checkpoint = safetensors.Checkpoint.init(allocator);
    defer checkpoint.deinit();
    var indexed_count: usize = 0;
    for (paths, 0..) |path, i| {
        const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
        if (stat.kind != .file) return error.NotModelFile;
        sizes[i] = stat.size;
        owned_paths[i] = try a.dupe(u8, path);
        const shard = std.math.cast(u32, i) orelse return error.InvalidSourceShard;
        var weights = try safetensors.readHeader(allocator, files, path, .{ .storage_shard = shard });
        defer weights.deinit();
        if (index) |map| {
            for (weights.entries()) |weight| {
                const expected = map.get(weight.name) orelse return error.UnindexedTensor;
                if (!std.mem.eql(u8, expected.string, std.fs.path.basename(path))) return error.IndexedTensorShardMismatch;
                indexed_count += 1;
            }
        }
        try checkpoint.addShard(&weights);
    }
    if (index) |map| if (indexed_count != map.count()) return error.IndexedTensorNotFound;
    for (hple, paths.len..) |path, i| {
        const shard = std.math.cast(u32, i) orelse return error.InvalidSourceShard;
        owned_paths[shard] = try a.dupe(u8, path);
        sizes[shard] = try shardSize(io, files, path);
        try checkpoint.setHple(files, path, shard);
    }

    const topology = try checkpoint.build(&source.graph, config.model, config.quant);
    const bindings = try source.allocBindings();
    if (topology) |graph_info| {
        source.topology = .{ .layers = graph_info.layers, .kind = graph_info.kind };
        for (graph_info.literals) |literal| {
            bindings[literal.id] = .{ .inline_bytes = try a.dupe(u8, literal.bytes) };
        }
        for (graph_info.banks) |bank| {
            const ranges = try a.alloc(FileRange, bank.pieces.len);
            for (bank.pieces, ranges) |id, *range| {
                const desc = source.graph.values.items[id];
                if (desc.storage_shard >= sizes.len) return error.InvalidSourceShard;
                range.* = (try rangeBinding(desc, sizes[desc.storage_shard])).file_range;
            }
            bindings[bank.id] = .{ .packed_ranges = ranges };
        }
    }
    for (source.graph.values.items, bindings) |desc, *binding| {
        if (binding.* == .packed_ranges) continue;
        if (desc.kind != .weight) {
            if (desc.storage_bytes != 0) return error.UnexpectedSafetensorsPayload;
            continue;
        }
        if (desc.storage_shard >= sizes.len) return error.InvalidSourceShard;
        binding.* = try rangeBinding(desc, sizes[desc.storage_shard]);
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

test "source safetensors authoritative index ignores stale files and validates every tensor" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeTestSafetensor(tmp.dir, "a.safetensors", "a");
    try writeTestSafetensor(tmp.dir, "z.safetensors", "z");
    // Not even a valid header; discovery must not touch the stale canonical shard.
    try tmp.dir.writeFile(t.io, .{ .sub_path = canonical_shard, .data = "stale" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = index_filename, .data =
        \\{"metadata":{"total_size":2},"weight_map":{"z":"z.safetensors","a":"a.safetensors"}}
    });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try testPath(tmp.dir, ".", &path_buf);
    {
        var source = try load(t.allocator, t.io, path);
        defer source.deinit();
        try t.expectEqual(@as(usize, 2), source.paths.len);
        try t.expectEqual(@as(usize, 2), source.bindings.len);
        for (source.paths, source.bindings, [_][]const u8{ "a.safetensors", "z.safetensors" }, 0..) |shard_path, binding, filename, i| {
            try t.expectEqualStrings(filename, std.fs.path.basename(shard_path));
            try t.expectEqual(i, binding.file_range.shard);
            const map = try source.mapShard(@intCast(i));
            defer map.deinit();
            try t.expectEqualSlices(u8, &.{0x43}, try binding.file_range.slice(map));
        }
        try t.expectError(error.InvalidSourceShard, source.mapShard(2));
    }

    const cases = .{
        .{ error.InvalidWeightIndex, "{}" },
        .{ error.InvalidWeightIndex, "{\"weight_map\":{}}" },
        .{ error.DuplicateField, "{\"weight_map\":{\"a\":\"a.safetensors\",\"\\u0061\":\"z.safetensors\"}}" },
        .{ error.InvalidShardName, "{\"weight_map\":{\"a\":\"../a.safetensors\"}}" },
        .{ error.InvalidShardName, "{\"weight_map\":{\"a\":\"..\\\\a.safetensors\"}}" },
        .{ error.InvalidShardName, "{\"weight_map\":{\"a\":\"C:a.safetensors\"}}" },
        .{ error.InvalidShardName, "{\"weight_map\":{\"a\":17}}" },
        .{ error.FileNotFound, "{\"weight_map\":{\"a\":\"missing.safetensors\"}}" },
        .{ error.UnindexedTensor, "{\"weight_map\":{\"b\":\"a.safetensors\"}}" },
        .{ error.IndexedTensorNotFound, "{\"weight_map\":{\"a\":\"a.safetensors\",\"b\":\"a.safetensors\"}}" },
        .{ error.IndexedTensorShardMismatch, "{\"weight_map\":{\"a\":\"z.safetensors\",\"z\":\"a.safetensors\"}}" },
    };
    inline for (cases) |case| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = index_filename, .data = case[1] });
        try t.expectError(case[0], load(t.allocator, t.io, path));
    }
}

test "source safetensors prefers canonical file and standalone ignores discovery" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeTestSafetensor(tmp.dir, canonical_shard, "a");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "stale.safetensors", .data = "not a header" });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    {
        var source = try load(t.allocator, t.io, try testPath(tmp.dir, ".", &path_buf));
        defer source.deinit();
        try t.expectEqual(@as(usize, 1), source.paths.len);
        try t.expectEqualStrings(canonical_shard, std.fs.path.basename(source.paths[0]));
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = index_filename, .data = "invalid index" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "one.hple", .data = "not a sidecar" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "two.hple", .data = "not a sidecar" });
    var source = try load(t.allocator, t.io, try testPath(tmp.dir, canonical_shard, &path_buf));
    defer source.deinit();
    try t.expectEqual(@as(usize, 1), source.paths.len);
    try t.expectEqual(@as(usize, 1), source.bindings.len);
    try tmp.dir.deleteFile(t.io, index_filename);
    const directory = try testPath(tmp.dir, ".", &path_buf);
    try t.expectError(error.AmbiguousHple, load(t.allocator, t.io, directory));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "quantization_config.json", .data = "{\"ple_hple\":\"two.hple\"}" });
    try t.expectError(error.InvalidHpleMagic, load(t.allocator, t.io, directory));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "quantization_config.json", .data = "{\"ple_hple\":\"../two.hple\"}" });
    try t.expectError(error.InvalidHpleFilename, load(t.allocator, t.io, directory));
}

test "source safetensors config reads are bounded and object-only" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var scratch: std.heap.ArenaAllocator = .init(t.allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    try t.expect(try readConfig(a, tmp.dir, t.io, "config.json") == null);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try t.expectError(error.SourceJsonTooLarge, readOptionalJson(a, tmp.dir, t.io, "config.json", 1, false));
    try t.expect((try readOptionalJson(a, tmp.dir, t.io, "config.json", 2, false)).? == .object);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "[]" });
    try t.expectError(error.InvalidSafetensorsConfig, readConfig(a, tmp.dir, t.io, "config.json"));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"limits\":[-Infinity,Infinity],\"name\":\"Infinity\"}" });
    const parsed = (try readConfig(a, tmp.dir, t.io, "config.json")).?;
    try t.expectEqualStrings("Infinity", parsed.object.get("name").?.string);
    const limits = parsed.object.get("limits").?.array.items;
    try t.expectEqual(-std.math.inf(f32), try std.fmt.parseFloat(f32, limits[0].number_string));
    try t.expectEqual(std.math.inf(f32), try std.fmt.parseFloat(f32, limits[1].number_string));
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
    try tmp.dir.writeFile(t.io, .{ .sub_path = index_filename, .data = "ignored: model.zgraph has priority" });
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

const Structure = enum { ssm, ternary, nvfp4, exl3 };
const CodecId = v2.quant_codec.CodecId;

fn expectStructureSsa(graph: *const ir.Graph) !void {
    try graph.validate();
    const defined = try t.allocator.alloc(bool, graph.values.items.len);
    defer t.allocator.free(defined);
    for (graph.values.items, defined, 0..) |desc, *seen, id| {
        try t.expectEqual(id, desc.id);
        seen.* = false;
    }
    for (graph.graph_inputs.items) |id| {
        try t.expect(!defined[id]);
        try t.expectEqual(.input, graph.values.items[id].kind);
        defined[id] = true;
    }
    for (graph.nodes.items, 0..) |node, id| {
        try t.expectEqual(id, node.id);
        for (node.inputSlice()) |input| try expectStructureDefined(graph, defined, input);
        for (node.epilogue.slice()) |op| switch (op) {
            .add_bias, .mul_scale, .add_residual => |input| try expectStructureDefined(graph, defined, input),
            else => {},
        };
        try t.expect(!defined[node.output]);
        try t.expect(graph.values.items[node.output].kind != .weight);
        defined[node.output] = true;
    }
    for (graph.graph_outputs.items) |id| try t.expect(defined[id]);
}

fn expectStructureDefined(graph: *const ir.Graph, defined: []const bool, id: ir.ValueId) !void {
    try t.expect(id < defined.len);
    try t.expect(defined[id] or switch (graph.values.items[id].kind) {
        .weight, .constant, .state => true,
        else => false,
    });
}

fn testLiveStructure(key: []const u8, kind: Structure) !void {
    const path = try testAsset(key);
    defer t.allocator.free(path);
    const start = std.Io.Clock.awake.now(t.io);
    var source = try load(t.allocator, t.io, path);
    defer source.deinit();
    try t.expectEqual(.safetensors, source.format);
    const graph = &source.graph;
    try expectStructureSsa(graph);
    const elapsed = start.durationTo(std.Io.Clock.awake.now(t.io));
    const topology = source.topology orelse return error.MissingSafetensorsTopology;
    try t.expect(topology.layers > 0);
    try t.expect(graph.graph_inputs.items.len > 0);
    try t.expect(graph.graph_outputs.items.len > 0);

    var matmuls: usize = 0;
    var grouped: usize = 0;
    var scans: usize = 0;
    var delta: usize = 0;
    var convs: usize = 0;
    var attn: usize = 0;
    var topk: usize = 0;
    var hple: usize = 0;
    for (graph.nodes.items) |node| switch (node.op) {
        .matmul => matmuls += 1,
        .grouped_matmul => grouped += 1,
        .scan_linear => |op| {
            scans += 1;
            delta += @intFromBool(op.delta_rule);
        },
        .conv_nd => convs += 1,
        .sdpa => attn += 1,
        .topk => topk += 1,
        .gather => if (graph.values.items[node.inputs[0]].codec_id == @backingInt(CodecId.hple_3b)) {
            hple += 1;
        },
        else => {},
    };
    // Map after timing: shape inspection and mmap-backed weight access are
    // separate contracts. Looking up every tensor needn't fault in its pages.
    var mapped = try source.mapWeights(t.allocator);
    defer mapped.deinit();
    const sizes = try t.allocator.alloc(u64, source.paths.len);
    defer t.allocator.free(sizes);
    for (source.paths, sizes) |shard_path, *size| size.* = (try std.Io.Dir.cwd().statFile(t.io, shard_path, .{})).size;
    var codecs: std.AutoArrayHashMapUnmanaged(u16, usize) = .empty;
    defer codecs.deinit(t.allocator);
    var weights: usize = 0;
    var nonempty: usize = 0;
    var expected_codec: usize = 0;
    var banks: usize = 0;
    for (graph.values.items, source.bindings) |desc, binding| {
        if (desc.kind != .weight) {
            if (desc.kind == .constant) {
                try t.expectEqual(desc.shape.staticElems().? * desc.dtype.byteSize().?, binding.inline_bytes.len);
                try t.expectEqual(binding.inline_bytes.ptr, (try mapped.get(desc.id)).?.ptr);
            } else {
                try t.expectEqual(.none, binding);
                try t.expectEqual(null, try mapped.get(desc.id));
            }
            continue;
        }
        const range = switch (binding) {
            .file_range => |range| range,
            .packed_ranges => |parts| {
                try t.expectEqual(.u8, desc.dtype);
                try t.expectError(error.NonContiguousBinding, mapped.get(desc.id));
                var bytes: u64 = 0;
                for (parts) |part| {
                    const data = try part.slice(mapped.regions[part.shard]);
                    try t.expect(data.len != 0 and data.len % 4 == 0);
                    bytes += data.len;
                }
                try t.expectEqual(desc.shape.staticElems().?, bytes);
                banks += 1;
                continue;
            },
            else => return error.MissingWeightRange,
        };
        try t.expectEqual(desc.storage_shard, range.shard);
        try t.expectEqual(desc.storage_offset, range.offset);
        try t.expectEqual(desc.storage_bytes, range.bytes);
        try t.expect(range.shard < sizes.len);
        try t.expect(range.offset >= 8 and range.offset <= sizes[range.shard]);
        try t.expect(range.bytes <= sizes[range.shard] - range.offset);
        const mapped_bytes = (try mapped.get(desc.id)).?;
        try t.expectEqual(range.bytes, mapped_bytes.len);
        try t.expectEqual(@intFromPtr(mapped.regions[range.shard].slice().ptr) + range.offset, @intFromPtr(mapped_bytes.ptr));
        weights += 1;
        nonempty += @intFromBool(range.bytes != 0);
        const entry = try codecs.getOrPut(t.allocator, desc.codec_id);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        entry.value_ptr.* += 1;
        const codec: CodecId = @fromBackingInt(@intCast(desc.codec_id));
        if (switch (kind) {
            .ssm => false,
            .ternary => codec == .ternary_i2_s,
            .nvfp4 => codec == .nvfp4_e2m1,
            .exl3 => switch (codec) {
                .exl3_mul1_r3,
                .exl3_mul1_r4,
                .exl3_mul1_r5,
                .exl3_mul1_r6,
                .exl3_mul1_r7,
                .exl3_mul1_r8,
                .exl3_mul1_r10,
                .exl3_mul1_r12,
                => true,
                else => false,
            },
        }) {
            try t.expectEqual(.packed_quant, desc.dtype);
            expected_codec += 1;
        }
    }

    std.debug.print("[{s} layers={d} nodes={d} tensors={d} values={d} load+SSA={d:.3} ms; codecs:", .{
        key,                                                    topology.layers, graph.nodes.items.len, weights, graph.values.items.len,
        @as(f64, @floatFromInt(elapsed.toNanoseconds())) / 1e6,
    });
    for (codecs.keys(), codecs.values()) |codec, count| {
        if (std.enums.tagName(CodecId, @fromBackingInt(@intCast(codec)))) |name| {
            std.debug.print(" {s}={d}", .{ name, count });
        } else {
            std.debug.print(" id-{d}={d}", .{ codec, count });
        }
    }
    std.debug.print("]\n", .{});
    try t.expect(nonempty > 0);
    try t.expect(matmuls > 0);
    switch (kind) {
        .ssm => {
            try t.expectEqual(topology.layers, scans);
            try t.expectEqual(scans, convs);
            try t.expectEqual(0, delta);
        },
        .ternary => {
            try t.expectEqual(topology.layers, attn);
            try t.expect(expected_codec > 0);
        },
        .nvfp4 => {
            try t.expect(attn > 0 and convs > 0);
            try t.expectEqual(topology.layers, attn + convs);
            try t.expectEqual(expected_codec, codecs.get(@backingInt(CodecId.fp8_e4m3)).?);
        },
        .exl3 => {
            try t.expect(attn > 0 and delta > 0 and grouped > 0 and expected_codec > 0);
            try t.expectEqual(topology.layers, attn + delta);
            try t.expectEqual(topology.layers, topk);
            try t.expectEqual(2 * topology.layers, grouped);
            try t.expectEqual(grouped, banks);
            try t.expectEqual(1, hple);
        },
    }
}

test "source live safetensors SSM structure" {
    try testLiveStructure("ZORD_STRUCT_SSM", .ssm);
}

test "source live safetensors ternary structure" {
    try testLiveStructure("ZORD_STRUCT_TERNARY", .ternary);
}

test "source live safetensors NVFP4 structure" {
    try testLiveStructure("ZORD_STRUCT_NVFP4", .nvfp4);
}

test "source live safetensors EXL3 structure" {
    try testLiveStructure("ZORD_STRUCT_EXL3", .exl3);
}
