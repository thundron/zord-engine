//! Versioned ZordIR interchange. Binary starts with `ZGRF` and a version byte,
//! then four unsigned LEB128 counts (values, nodes, inputs, outputs). It stores
//! unsigned fields as LEB128, signed byte fields and booleans as one byte, and
//! f32 bits little-endian. Only active shape dimensions, inputs and epilogues
//! are serialized. Union tags are zero-based declaration ordinals; payload
//! fields are in declaration order. V2 adds ConvND output padding, FFT window
//! and hop, ScatterAdd shared indices, and Resize coordinate/rounding modes.
//! Binary and JSON writers keep emitting v1 when all v2 fields are defaults.
//! Changing Core declarations requires a wire version review. No Zig struct
//! layout, padding, allocator or weight data goes on disk.
const std = @import("std");
const ir = @import("v2").ir;
const Allocator = std.mem.Allocator;

const signature = "ZGRF";
const Version = enum(u8) { legacy = 1, extensions = 2 };
const BinError = error{ TruncatedGraph, InvalidEncoding, InvalidGraph, UnsupportedVersion, TrailingData };

// Keep the v1 omission rules in one place for both formats. These fields use
// their IR defaults when absent in old descriptors.
fn isV2Field(comptime T: type, comptime name: []const u8) bool {
    const eq = std.mem.eql;
    if (T == ir.ConvAttr) return eq(u8, name, "output_padding");
    if (T == ir.FftAttr) return eq(u8, name, "window") or eq(u8, name, "hop_length");
    if (T == @FieldType(ir.Op, "scatter_add")) return eq(u8, name, "shared_indices");
    if (T == ir.ViewAttr) return eq(u8, name, "coordinate_mode") or eq(u8, name, "nearest_mode");
    return false;
}

fn chooseVersion(graph: *const ir.Graph) Version {
    for (graph.nodes.items) |node| switch (node.op) {
        inline else => |payload| {
            const T = @TypeOf(payload);
            if (@typeInfo(T) == .@"struct") {
                const info = @typeInfo(T).@"struct";
                inline for (info.field_names, info.field_types, info.field_attrs) |name, Field, attrs| {
                    if (comptime isV2Field(T, name)) {
                        if (!std.meta.eql(@field(payload, name), attrs.defaultValue(Field).?)) return .extensions;
                    }
                }
            }
        },
    };
    return .legacy;
}

/// Stream directly to a writer; there is no intermediate graph or byte buffer.
pub fn writeBinary(graph: *const ir.Graph, writer: *std.Io.Writer) !void {
    const version = chooseVersion(graph);
    // Legacy tooling can still write an unbound topology stub. Readers and
    // all extended descriptors require every published output to be bound.
    try validate(graph, version == .legacy);
    try writer.writeAll(signature);
    try writer.writeByte(@backingInt(version));
    try put(writer, graph.values.items.len);
    try put(writer, graph.nodes.items.len);
    try put(writer, graph.graph_inputs.items.len);
    try put(writer, graph.graph_outputs.items.len);
    for (graph.values.items) |value| {
        try put(writer, value.id);
        try put(writer, value.dtype);
        try put(writer, value.kind);
        try put(writer, value.codec_id);
        try put(writer, value.storage_offset);
        try put(writer, value.storage_bytes);
        try put(writer, value.storage_shard);
        try putList(writer, value.shape.slice());
    }
    for (graph.nodes.items) |node| {
        try put(writer, node.id);
        switch (version) {
            .legacy => try put(writer, convert(WireType(ir.Op, .legacy_binary), node.op)),
            .extensions => try put(writer, node.op),
        }
        try put(writer, node.output);
        try putList(writer, node.inputSlice());
        try putList(writer, node.epilogue.slice());
    }
    for (graph.graph_inputs.items) |id| try put(writer, id);
    for (graph.graph_outputs.items) |id| try put(writer, id);
}

pub fn encodeBinary(allocator: Allocator, graph: *const ir.Graph) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    defer writer.deinit();
    try writeBinary(graph, &writer.writer);
    return writer.toOwnedSlice();
}

/// Decode directly into the four owned graph arrays. No decoded data borrows
/// `bytes`. Counts are bounded by the remaining input before allocating.
pub fn decodeBinary(allocator: Allocator, bytes: []const u8) !ir.Graph {
    var reader: Reader = .{ .rest = bytes };
    if (!std.mem.eql(u8, try reader.take(signature.len), signature)) return error.InvalidEncoding;
    const version = std.enums.fromInt(Version, try reader.byte()) orelse return error.UnsupportedVersion;
    const nv = try reader.get(usize);
    const nn = try reader.get(usize);
    const ni = try reader.get(usize);
    const no = try reader.get(usize);
    var budget = reader.rest.len;
    for ([_]usize{ nv, nn, ni, no }, [_]usize{ 8, 5, 1, 1 }) |count, minimum| {
        if (count > budget / minimum) return error.TruncatedGraph;
        budget -= count * minimum;
    }

    var graph = ir.Graph.init(allocator);
    errdefer graph.deinit();
    try graph.values.ensureTotalCapacityPrecise(allocator, nv);
    try graph.nodes.ensureTotalCapacityPrecise(allocator, nn);
    try graph.graph_inputs.ensureTotalCapacityPrecise(allocator, ni);
    try graph.graph_outputs.ensureTotalCapacityPrecise(allocator, no);
    for (0..nv) |_| {
        var value: ir.TensorDesc = .{
            .id = try reader.get(ir.ValueId),
            .dtype = try reader.get(ir.DType),
            .kind = try reader.get(ir.ValueKind),
            .codec_id = try reader.get(u16),
            .storage_offset = try reader.get(u64),
            .storage_bytes = try reader.get(u64),
            .storage_shard = try reader.get(u32),
            .shape = .{},
        };
        value.shape.rank = try reader.list(ir.Dim, &value.shape.dims);
        graph.values.appendAssumeCapacity(value);
    }
    for (0..nn) |_| {
        var node: ir.Node = .{
            .id = try reader.get(ir.NodeId),
            .op = switch (version) {
                .legacy => convert(ir.Op, try reader.get(WireType(ir.Op, .legacy_binary))),
                .extensions => try reader.get(ir.Op),
            },
            .output = try reader.get(ir.ValueId),
        };
        node.input_count = try reader.list(ir.ValueId, &node.inputs);
        node.epilogue.len = try reader.list(ir.EpilogueOp, &node.epilogue.ops);
        graph.nodes.appendAssumeCapacity(node);
    }
    for (0..ni) |_| graph.graph_inputs.appendAssumeCapacity(try reader.get(ir.ValueId));
    for (0..no) |_| graph.graph_outputs.appendAssumeCapacity(try reader.get(ir.ValueId));
    if (reader.rest.len != 0) return error.TrailingData;
    try validate(&graph, false);
    return graph;
}

fn putList(writer: *std.Io.Writer, values: anytype) std.Io.Writer.Error!void {
    try put(writer, values.len);
    for (values) |value| try put(writer, value);
}

fn put(writer: *std.Io.Writer, value: anytype) std.Io.Writer.Error!void {
    const T = @TypeOf(value);
    switch (@typeInfo(T)) {
        .void => {},
        .bool => try writer.writeByte(@intFromBool(value)),
        .int => |info| if (info.signedness == .signed) {
            comptime std.debug.assert(info.bits == 8);
            try writer.writeByte(@bitCast(value));
        } else {
            var remaining: u64 = value;
            while (remaining >= 128) : (remaining >>= 7) try writer.writeByte(@as(u8, @truncate(remaining & 127)) | 128);
            try writer.writeByte(@intCast(remaining));
        },
        .float => {
            comptime std.debug.assert(T == f32);
            try writer.writeInt(u32, @bitCast(value), .little);
        },
        .@"enum" => try put(writer, @backingInt(value)),
        .array => for (value) |item| try put(writer, item),
        .@"struct" => |info| inline for (info.field_names) |name| try put(writer, @field(value, name)),
        .@"union" => switch (value) {
            inline else => |payload, tag| {
                try put(writer, @backingInt(tag));
                try put(writer, payload);
            },
        },
        else => @compileError("unsupported ZGRF field " ++ @typeName(T)),
    }
}

const Reader = struct {
    rest: []const u8,

    fn take(self: *Reader, len: usize) BinError![]const u8 {
        if (len > self.rest.len) return error.TruncatedGraph;
        const result = self.rest[0..len];
        self.rest = self.rest[len..];
        return result;
    }

    fn byte(self: *Reader) BinError!u8 {
        return (try self.take(1))[0];
    }

    fn unsigned(self: *Reader) BinError!u64 {
        var x: u64 = 0;
        for (0..10) |i| {
            const b = try self.byte();
            if (i == 9 and b > 1) return error.InvalidEncoding;
            x |= @as(u64, b & 127) << @as(u6, @intCast(i * 7));
            if (b < 128) {
                if (b == 0 and i != 0) return error.InvalidEncoding;
                return x;
            }
        }
        return error.InvalidEncoding;
    }

    fn list(self: *Reader, comptime T: type, dest: []T) BinError!u8 {
        const len = try self.get(u8);
        if (len > dest.len) return error.InvalidGraph;
        for (dest[0..len]) |*v| v.* = try self.get(T);
        return len;
    }

    fn get(self: *Reader, comptime T: type) BinError!T {
        switch (@typeInfo(T)) {
            .void => return {},
            .bool => return switch (try self.byte()) {
                0 => false,
                1 => true,
                else => error.InvalidEncoding,
            },
            .int => |info| if (info.signedness == .signed) {
                comptime std.debug.assert(info.bits == 8);
                return @bitCast(try self.byte());
            } else {
                return std.math.cast(T, try self.unsigned()) orelse error.InvalidEncoding;
            },
            .float => {
                comptime std.debug.assert(T == f32);
                return @bitCast(std.mem.readInt(u32, (try self.take(4))[0..4], .little));
            },
            .@"enum" => |info| return std.enums.fromInt(T, try self.get(info.tag_type)) orelse error.InvalidEncoding,
            .array => |info| {
                var result: T = undefined;
                for (&result) |*item| item.* = try self.get(info.child);
                return result;
            },
            .@"struct" => |info| {
                var result: T = undefined;
                inline for (info.field_names, info.field_types) |name, Field| @field(result, name) = try self.get(Field);
                return result;
            },
            .@"union" => |info| switch (try self.get(info.tag_type.?)) {
                inline else => |tag| return @unionInit(T, @tagName(tag), try self.get(@FieldType(T, @tagName(tag)))),
            },
            else => @compileError("unsupported ZGRF field " ++ @typeName(T)),
        }
    }
};

const no_definition = std.math.maxInt(usize);

fn isDefined(graph: *const ir.Graph, definitions: []const usize, id: ir.ValueId, before: usize) bool {
    if (id >= definitions.len) return false;
    const definition = definitions[id];
    if (definition != no_definition) return definition < before;
    return switch (graph.values.items[id].kind) {
        .weight, .constant, .state => true,
        else => false,
    };
}

// Validate the ordered SSA descriptor, not any particular backend's arities
// or execution constraints. Loop payloads are preserved without interpreting
// their bounds here. Values without producers may be external bindings.
fn validate(graph: *const ir.Graph, allow_unbound_outputs: bool) error{ InvalidGraph, OutOfMemory }!void {
    const definitions = try graph.allocator.alloc(usize, graph.values.items.len);
    defer graph.allocator.free(definitions);
    @memset(definitions, no_definition);
    for (graph.values.items, 0..) |value, id| {
        if (value.id != id or value.id == ir.invalid_id or value.shape.rank > ir.max_rank) return error.InvalidGraph;
    }
    for (graph.graph_inputs.items) |id| {
        if (id >= definitions.len or definitions[id] != no_definition) return error.InvalidGraph;
        definitions[id] = 0;
    }
    for (graph.nodes.items, 0..) |node, id| {
        if (node.id != id or node.id == ir.invalid_id or node.input_count > ir.max_inputs or node.epilogue.len > ir.max_epilogue_ops)
            return error.InvalidGraph;
        if (node.output >= definitions.len or definitions[node.output] != no_definition) return error.InvalidGraph;
        definitions[node.output] = id + 1;
    }
    for (graph.nodes.items, 1..) |node, before| {
        for (node.inputSlice()) |id| if (!isDefined(graph, definitions, id, before)) return error.InvalidGraph;
        for (node.epilogue.slice()) |ep| switch (ep) {
            .add_bias, .mul_scale, .add_residual => |id| {
                if (!isDefined(graph, definitions, id, before)) return error.InvalidGraph;
            },
            else => {},
        };
    }
    for (graph.graph_outputs.items) |id| {
        if (id >= definitions.len or (!allow_unbound_outputs and !isDefined(graph, definitions, id, graph.nodes.items.len + 1))) return error.InvalidGraph;
    }
}

// JSON uses named operation tags, arrays for variable-length fields, and
// decimal strings for >53-bit integers. Finite floats are JSON numbers; other
// IEEE 754 values are strings such as "bits:7fc00000" to preserve payloads.
const JsonValue = struct {
    id: ir.ValueId,
    dtype: ir.DType,
    shape: []const ir.Dim,
    kind: ir.ValueKind = .activation,
    codec_id: u16 = 0,
    storage_offset: u64 = 0,
    storage_bytes: u64 = 0,
    storage_shard: u32 = 0,
};
const JsonEpilogueOp = WireType(ir.EpilogueOp, .json);

fn JsonNode(comptime version: Version) type {
    return struct {
        id: ir.NodeId,
        op: WireType(ir.Op, if (version == .legacy) .legacy_json else .json),
        inputs: []const ir.ValueId,
        output: ir.ValueId,
        epilogue: []const JsonEpilogueOp = &.{},
    };
}

const JsonGraph = struct {
    version: u8,
    values: []const JsonValue,
    nodes: []const JsonNode(.extensions),
    inputs: []const ir.ValueId,
    outputs: []const ir.ValueId,
};

const ExactFloat = struct {
    value: f32,

    pub fn jsonStringify(self: ExactFloat, writer: *std.json.Stringify) !void {
        if (std.math.isFinite(self.value)) return writer.write(self.value);
        const bits: u32 = @bitCast(self.value);
        return writer.print("\"bits:{x:0>8}\"", .{bits});
    }

    pub fn jsonParse(allocator: Allocator, source: anytype, options: std.json.ParseOptions) !ExactFloat {
        const token = try source.nextAllocMax(allocator, .alloc_if_needed, options.max_value_len.?);
        const text = switch (token) {
            .number, .string, .allocated_number, .allocated_string => |text| text,
            else => return error.UnexpectedToken,
        };
        defer switch (token) {
            .allocated_number, .allocated_string => allocator.free(text),
            else => {},
        };
        if (std.mem.startsWith(u8, text, "bits:")) {
            if (text.len != 13) return error.InvalidCharacter;
            return .{ .value = @bitCast(try std.fmt.parseInt(u32, text[5..], 16)) };
        }
        const value = try std.fmt.parseFloat(f32, text);
        if (!std.math.isFinite(value)) return error.InvalidCharacter;
        return .{ .value = value };
    }
};

const WireMode = enum { legacy_binary, legacy_json, json };

fn WireType(comptime T: type, comptime mode: WireMode) type {
    return switch (@typeInfo(T)) {
        .float => if (mode == .legacy_binary) T else ExactFloat,
        .@"struct" => |s| blk: {
            var names: [s.field_names.len][]const u8 = undefined;
            var types: [s.field_names.len]type = undefined;
            var attrs: [s.field_names.len]std.builtin.Type.Struct.FieldAttributes = @splat(.{});
            var len = 0;
            for (s.field_names, s.field_types, s.field_attrs) |name, Field, field_attrs| {
                const extension = isV2Field(T, name);
                if (extension and mode != .json) continue;
                names[len] = name;
                types[len] = WireType(Field, mode);
                // JSON v1 is a subset of v2. Only the extension fields may
                // be absent; existing required fields remain required.
                if (extension) attrs[len] = field_attrs;
                len += 1;
            }
            break :blk @Struct(.auto, null, names[0..len], types[0..len], attrs[0..len]);
        },
        .@"union" => |u| blk: {
            var types: [u.field_names.len]type = undefined;
            for (u.field_types, &types) |Field, *dest| dest.* = WireType(Field, mode);
            break :blk @Union(.auto, u.tag_type, u.field_names, &types, &@splat(.{}));
        },
        else => T,
    };
}

fn convert(comptime Dest: type, src: anytype) Dest {
    const Src = @TypeOf(src);
    if (Dest == Src) return src;
    if (Dest == ExactFloat) return .{ .value = src };
    if (Src == ExactFloat) return src.value;
    return switch (@typeInfo(Src)) {
        .@"struct" => blk: {
            var dest: Dest = undefined;
            const info = @typeInfo(Dest).@"struct";
            inline for (info.field_names, info.field_types, info.field_attrs) |name, Field, attrs| {
                @field(dest, name) = if (@hasField(Src, name)) convert(Field, @field(src, name)) else attrs.defaultValue(Field).?;
            }
            break :blk dest;
        },
        .@"union" => switch (src) {
            inline else => |value, tag| @unionInit(Dest, @tagName(tag), convert(@FieldType(Dest, @tagName(tag)), value)),
        },
        else => @compileError("unsupported JSON conversion"),
    };
}

pub fn writeJson(graph: *const ir.Graph, writer: *std.Io.Writer) !void {
    try validate(graph, false);
    var json: std.json.Stringify = .{ .writer = writer, .options = .{
        .emit_nonportable_numbers_as_strings = true,
        .emit_strings_as_arrays = true,
    } };
    try json.beginObject();
    const version = chooseVersion(graph);
    try json.objectField("version");
    try json.write(@backingInt(version));
    try json.objectField("values");
    try json.beginArray();
    for (graph.values.items) |*value| try json.write(JsonValue{
        .id = value.id,
        .dtype = value.dtype,
        .shape = value.shape.slice(),
        .kind = value.kind,
        .codec_id = value.codec_id,
        .storage_offset = value.storage_offset,
        .storage_bytes = value.storage_bytes,
        .storage_shard = value.storage_shard,
    });
    try json.endArray();
    try json.objectField("nodes");
    try json.beginArray();
    for (graph.nodes.items) |*node| {
        var epilogue: [ir.max_epilogue_ops]JsonEpilogueOp = undefined;
        for (node.epilogue.slice(), epilogue[0..node.epilogue.len]) |op, *out| out.* = convert(JsonEpilogueOp, op);
        switch (version) {
            inline else => |v| try json.write(JsonNode(v){
                .id = node.id,
                .op = convert(@FieldType(JsonNode(v), "op"), node.op),
                .inputs = node.inputSlice(),
                .output = node.output,
                .epilogue = epilogue[0..node.epilogue.len],
            }),
        }
    }
    try json.endArray();
    try json.objectField("inputs");
    try json.write(graph.graph_inputs.items);
    try json.objectField("outputs");
    try json.write(graph.graph_outputs.items);
    try json.endObject();
}

pub fn encodeJson(allocator: Allocator, graph: *const ir.Graph) ![]u8 {
    var writer: std.Io.Writer.Allocating = .init(allocator);
    defer writer.deinit();
    try writeJson(graph, &writer.writer);
    return writer.toOwnedSlice();
}

pub fn decodeJson(allocator: Allocator, bytes: []const u8) !ir.Graph {
    const parsed = try std.json.parseFromSlice(JsonGraph, allocator, bytes, .{});
    defer parsed.deinit();
    const data = parsed.value;
    const version = std.enums.fromInt(Version, data.version) orelse return error.UnsupportedVersion;
    var graph = ir.Graph.init(allocator);
    errdefer graph.deinit();
    try graph.values.ensureTotalCapacityPrecise(allocator, data.values.len);
    try graph.nodes.ensureTotalCapacityPrecise(allocator, data.nodes.len);
    for (data.values) |value| {
        if (value.shape.len > ir.max_rank) return error.InvalidGraph;
        var shape: ir.Shape = .{ .rank = @intCast(value.shape.len) };
        @memcpy(shape.dims[0..shape.rank], value.shape);
        graph.values.appendAssumeCapacity(.{
            .id = value.id,
            .dtype = value.dtype,
            .shape = shape,
            .kind = value.kind,
            .codec_id = value.codec_id,
            .storage_offset = value.storage_offset,
            .storage_bytes = value.storage_bytes,
            .storage_shard = value.storage_shard,
        });
    }
    for (data.nodes) |entry| {
        if (entry.inputs.len > ir.max_inputs or entry.epilogue.len > ir.max_epilogue_ops) return error.InvalidGraph;
        var node: ir.Node = .{
            .id = entry.id,
            .op = convert(ir.Op, entry.op),
            .input_count = @intCast(entry.inputs.len),
            .output = entry.output,
        };
        @memcpy(node.inputs[0..node.input_count], entry.inputs);
        for (entry.epilogue) |op| try node.epilogue.append(convert(ir.EpilogueOp, op));
        graph.nodes.appendAssumeCapacity(node);
    }
    try graph.graph_inputs.appendSlice(allocator, data.inputs);
    try graph.graph_outputs.appendSlice(allocator, data.outputs);
    if (version == .legacy and chooseVersion(&graph) != .legacy) return error.InvalidGraph;
    try validate(&graph, false);
    return graph;
}
