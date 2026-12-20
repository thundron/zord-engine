//! ONNX protobuf reader and topology-to-ZordIR frontend. No IO, protobuf runtime,
//! model-specific rewrites or weight copies. The source bytes must outlive the result.
const std = @import("std");
pub const ir = @import("v2").ir;
const Allocator = std.mem.Allocator;

const Wire = enum(u3) { varint = 0, fixed64 = 1, bytes = 2, fixed32 = 5 };
const Field = struct {
    number: u32,
    wire: Wire,
    payload: []const u8,
    number_bits: u64 = 0,

    fn bytes(self: Field) ![]const u8 {
        if (self.wire != .bytes) return error.InvalidWireType;
        return self.payload;
    }

    fn int(self: Field) !i64 {
        if (self.wire != .varint) return error.InvalidWireType;
        return @bitCast(self.number_bits);
    }

    fn float(self: Field) !f32 {
        if (self.wire != .fixed32) return error.InvalidWireType;
        return @bitCast(@as(u32, @intCast(self.number_bits)));
    }
};

const Reader = struct {
    rest: []const u8,

    fn take(self: *Reader, len: u64) error{TruncatedProtobuf}![]const u8 {
        if (len > self.rest.len) return error.TruncatedProtobuf;
        const n: usize = @intCast(len);
        const chunk = self.rest[0..n];
        self.rest = self.rest[n..];
        return chunk;
    }

    fn varint(self: *Reader) !u64 {
        var result: u64 = 0;
        for (0..10) |i| {
            const b = (try self.take(1))[0];
            if (i == 9 and b > 1) return error.InvalidVarint;
            result |= @as(u64, b & 127) << @as(u6, @intCast(i * 7));
            if (b < 128) return result;
        }
        return error.InvalidVarint;
    }

    fn bits(self: *Reader, wire: Wire) !u64 {
        return switch (wire) {
            .varint => self.varint(),
            .fixed32 => std.mem.readInt(u32, (try self.take(4))[0..4], .little),
            .fixed64 => std.mem.readInt(u64, (try self.take(8))[0..8], .little),
            .bytes => error.InvalidWireType,
        };
    }

    fn next(self: *Reader) !?Field {
        if (self.rest.len == 0) return null;
        const tag = try self.varint();
        if (tag < 8 or tag >> 3 > 0x1fffffff) return error.InvalidProtobufTag;
        const wire: Wire = switch (tag & 7) {
            0 => .varint,
            1 => .fixed64,
            2 => .bytes,
            5 => .fixed32,
            else => return error.InvalidWireType,
        };
        const number: u32 = @intCast(tag >> 3);
        if (wire == .bytes) {
            const len = try self.varint();
            return .{ .number = number, .wire = wire, .payload = try self.take(len) };
        }
        return .{ .number = number, .wire = wire, .payload = &.{}, .number_bits = try self.bits(wire) };
    }
};

/// Lazy reader of one repeated numeric protobuf field, including mixed packed
/// and unpacked representations. Each element is returned as its original bits.
pub const NumericIterator = struct {
    message: Reader,
    packed_reader: Reader = .{ .rest = &.{} },
    field: u32,
    wire: Wire,

    pub fn next(self: *NumericIterator) !?u64 {
        while (true) {
            if (self.packed_reader.rest.len != 0) return try self.packed_reader.bits(self.wire);
            const f = (try self.message.next()) orelse return null;
            if (f.number != self.field) continue;
            if (f.wire == self.wire) return f.number_bits;
            self.packed_reader.rest = try f.bytes();
        }
    }

    pub fn nextInt(self: *NumericIterator) !?i64 {
        if (self.wire != .varint) return error.InvalidWireType;
        return @bitCast((try self.next()) orelse return null);
    }

    pub fn nextFloat(self: *NumericIterator) !?f64 {
        const bits = (try self.next()) orelse return null;
        return switch (self.wire) {
            .fixed32 => @as(f32, @bitCast(@as(u32, @intCast(bits)))),
            .fixed64 => @bitCast(bits),
            else => error.InvalidWireType,
        };
    }
};

/// Borrowed repeated bytes/messages (strings, nested tensor or graph attributes).
pub const BytesIterator = struct {
    reader: Reader,
    field: u32,

    pub fn next(self: *BytesIterator) !?[]const u8 {
        while (try self.reader.next()) |f| if (f.number == self.field) return try f.bytes();
        return null;
    }
};

fn numeric(message: []const u8, field: u32, wire: Wire) NumericIterator {
    return .{ .message = .{ .rest = message }, .field = field, .wire = wire };
}

pub const ElementType = enum(i32) {
    undefined_type = 0,
    float = 1,
    uint8 = 2,
    int8 = 3,
    uint16 = 4,
    int16 = 5,
    int32 = 6,
    int64 = 7,
    string = 8,
    bool = 9,
    float16 = 10,
    double = 11,
    uint32 = 12,
    uint64 = 13,
    complex64 = 14,
    complex128 = 15,
    bfloat16 = 16,
    float8e4m3fn = 17,
    float8e4m3fnuz = 18,
    float8e5m2 = 19,
    float8e5m2fnuz = 20,
    uint4 = 21,
    int4 = 22,
    float4e2m1 = 23,
    _,

    pub fn core(self: ElementType) ?ir.DType {
        return switch (self) {
            .float => .f32,
            .uint8 => .u8,
            .int8 => .i8,
            .uint16 => .u16,
            .int16 => .i16,
            .int32 => .i32,
            .bool => .bool_,
            .float16 => .f16,
            .uint32 => .u32,
            .bfloat16 => .bf16,
            .float8e4m3fn => .f8_e4m3,
            .float8e5m2 => .f8_e5m2,
            .float4e2m1 => .f4_e2m1,
            else => null,
        };
    }

    fn elementBytes(self: ElementType) ?usize {
        return switch (self) {
            .int64, .uint64, .double, .complex64 => 8,
            .complex128 => 16,
            .float8e4m3fnuz, .float8e5m2fnuz => 1,
            else => if (self.core()) |dt| dt.byteSize() else null,
        };
    }
};

fn elemType(value: i64) !ElementType {
    return @fromBackingInt(@intCast(std.math.cast(i32, value) orelse return error.InvalidElementType));
}

pub const Dimension = union(enum) {
    value: u64,
    parameter: []const u8,
    unknown,
};

pub const ValueInfo = struct {
    name: []const u8 = "",
    elem_type: ElementType = .undefined_type,
    /// Null means omitted (unknown rank); an empty slice means scalar.
    shape: ?[]const Dimension = null,
};

pub const Tensor = struct {
    name: []const u8 = "",
    dims: []const u64 = &.{},
    elem_type: ElementType = .undefined_type,
    raw_data: ?[]const u8 = null,
    external: bool = false,
    proto: []const u8,

    /// For typed (non-raw) numeric storage. Values retain their wire bits;
    /// FLOAT16/BFLOAT16 and narrow integers are stored in int32_data.
    pub fn typedData(self: Tensor) !NumericIterator {
        return switch (self.elem_type) {
            .float, .complex64 => numeric(self.proto, 4, .fixed32),
            .double, .complex128 => numeric(self.proto, 10, .fixed64),
            .int64 => numeric(self.proto, 7, .varint),
            .uint32, .uint64 => numeric(self.proto, 11, .varint),
            .undefined_type, .string => error.UnsupportedElementType,
            else => numeric(self.proto, 5, .varint),
        };
    }

    pub fn strings(self: Tensor) BytesIterator {
        return .{ .reader = .{ .rest = self.proto }, .field = 6 };
    }

    fn readRaw(self: Tensor, comptime T: type, index: usize) !T {
        const raw = self.raw_data orelse return error.MissingTensorData;
        if (index >= raw.len / @sizeOf(T)) return error.TruncatedTensorData;
        return std.mem.readInt(T, raw[index * @sizeOf(T) ..][0..@sizeOf(T)], .little);
    }

    fn readTyped(self: Tensor, index: usize) !u64 {
        if (self.external) return error.ExternalTensorData;
        var it = try self.typedData();
        for (0..index) |_| _ = (try it.next()) orelse return error.TruncatedTensorData;
        return (try it.next()) orelse error.TruncatedTensorData;
    }

    pub fn integer(self: Tensor, index: usize) !i64 {
        if (self.raw_data == null) {
            const bits = try self.readTyped(index);
            const signed: i64 = @bitCast(bits);
            return switch (self.elem_type) {
                .int64 => signed,
                .int32 => std.math.cast(i32, signed) orelse return error.IntegerOverflow,
                .int16 => std.math.cast(i16, signed) orelse return error.IntegerOverflow,
                .int8 => std.math.cast(i8, signed) orelse return error.IntegerOverflow,
                .uint64 => std.math.cast(i64, bits) orelse return error.IntegerOverflow,
                .uint32 => std.math.cast(u32, bits) orelse return error.IntegerOverflow,
                .uint16 => std.math.cast(u16, bits) orelse return error.IntegerOverflow,
                .uint8 => std.math.cast(u8, bits) orelse return error.IntegerOverflow,
                .bool => std.math.cast(u1, bits) orelse return error.IntegerOverflow,
                else => error.UnsupportedElementType,
            };
        }
        return switch (self.elem_type) {
            .int64 => self.readRaw(i64, index),
            .int32 => try self.readRaw(i32, index),
            .int16 => try self.readRaw(i16, index),
            .int8 => try self.readRaw(i8, index),
            .uint64 => std.math.cast(i64, try self.readRaw(u64, index)) orelse error.IntegerOverflow,
            .uint32 => try self.readRaw(u32, index),
            .uint16 => try self.readRaw(u16, index),
            .uint8, .bool => try self.readRaw(u8, index),
            else => error.UnsupportedElementType,
        };
    }

    pub fn floating(self: Tensor, index: usize) !f64 {
        const is_raw = self.raw_data != null;
        return switch (self.elem_type) {
            .float => @as(f32, @bitCast(if (is_raw) try self.readRaw(u32, index) else @as(u32, @truncate(try self.readTyped(index))))),
            .double => @bitCast(if (is_raw) try self.readRaw(u64, index) else try self.readTyped(index)),
            .float16 => @as(f16, @bitCast(if (is_raw) try self.readRaw(u16, index) else @as(u16, @truncate(try self.readTyped(index))))),
            .bfloat16 => @as(f32, @bitCast(@as(u32, if (is_raw) try self.readRaw(u16, index) else @as(u16, @truncate(try self.readTyped(index)))) << 16)),
            else => error.UnsupportedElementType,
        };
    }

    pub fn elementCount(self: Tensor) !u64 {
        var count: u64 = 1;
        for (self.dims) |d| count = try std.math.mul(u64, count, d);
        return count;
    }
};

pub const Attribute = struct {
    name: []const u8 = "",
    kind: i64 = 0,
    integer: ?i64 = null,
    float: ?f32 = null,
    string: ?[]const u8 = null,
    tensor: ?Tensor = null,
    proto: []const u8,

    pub fn ints(self: Attribute) NumericIterator {
        return numeric(self.proto, 8, .varint);
    }

    pub fn floats(self: Attribute) NumericIterator {
        return numeric(self.proto, 7, .fixed32);
    }

    pub fn strings(self: Attribute) BytesIterator {
        return .{ .reader = .{ .rest = self.proto }, .field = 9 };
    }

    pub fn tensorMessages(self: Attribute) BytesIterator {
        return .{ .reader = .{ .rest = self.proto }, .field = 10 };
    }

    pub fn graphMessages(self: Attribute) BytesIterator {
        return .{ .reader = .{ .rest = self.proto }, .field = 11 };
    }
};

pub const Node = struct {
    name: []const u8 = "",
    op_type: []const u8 = "",
    domain: []const u8 = "",
    inputs: []const []const u8 = &.{},
    outputs: []const []const u8 = &.{},
    attributes: []const Attribute = &.{},

    pub fn attribute(self: Node, name: []const u8) ?Attribute {
        for (self.attributes) |at| if (eq(at.name, name)) return at;
        return null;
    }
};

pub const Graph = struct {
    name: []const u8 = "",
    nodes: []const Node = &.{},
    initializers: []const Tensor = &.{},
    inputs: []const ValueInfo = &.{},
    outputs: []const ValueInfo = &.{},
    value_infos: []const ValueInfo = &.{},
    sparse_initializer_count: usize = 0,
};

pub const Opset = struct { domain: []const u8 = "", version: i64 = 0 };

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    bytes: []const u8,
    ir_version: i64 = 0,
    opsets: []const Opset = &.{},
    graph: Graph,

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn opset(self: Model, domain: []const u8) ?i64 {
        for (self.opsets) |os| {
            if (eq(os.domain, domain) or (standardDomain(os.domain) and standardDomain(domain))) return os.version;
        }
        return null;
    }
};

fn standardDomain(domain: []const u8) bool {
    return domain.len == 0 or eq(domain, "ai.onnx");
}

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn parseDimension(bytes: []const u8) !Dimension {
    var result: Dimension = .unknown;
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => result = .{ .value = std.math.cast(u64, try f.int()) orelse return error.InvalidDimension },
        2 => {
            const name = try f.bytes();
            result = if (name.len != 0) .{ .parameter = name } else .unknown;
        },
        else => {},
    };
    return result;
}

fn parseShape(a: Allocator, bytes: []const u8) ![]const Dimension {
    var dims: std.ArrayList(Dimension) = .empty;
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| if (f.number == 1) {
        try dims.append(a, try parseDimension(try f.bytes()));
    };
    return dims.items;
}

fn parseValueInfo(a: Allocator, bytes: []const u8) !ValueInfo {
    var info: ValueInfo = .{};
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => info.name = try f.bytes(),
        2 => {
            var types: Reader = .{ .rest = try f.bytes() };
            while (try types.next()) |typ| {
                if (typ.number != 1) continue; // Only tensor types are lowered.
                var tt: Reader = .{ .rest = try typ.bytes() };
                while (try tt.next()) |t| switch (t.number) {
                    1 => info.elem_type = try elemType(try t.int()),
                    2 => info.shape = try parseShape(a, try t.bytes()),
                    else => {},
                };
            }
        },
        else => {},
    };
    if (info.name.len == 0) return error.MissingValueName;
    return info;
}

fn parseTensor(a: Allocator, bytes: []const u8) !Tensor {
    var t: Tensor = .{ .proto = bytes };
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        2 => t.elem_type = try elemType(try f.int()),
        8 => t.name = try f.bytes(),
        9 => t.raw_data = try f.bytes(),
        14 => t.external = (try f.int()) == 1,
        else => {},
    };
    var dims: std.ArrayList(u64) = .empty;
    var it = numeric(bytes, 1, .varint);
    while (try it.nextInt()) |d| try dims.append(a, std.math.cast(u64, d) orelse return error.InvalidDimension);
    t.dims = dims.items;
    if (t.raw_data) |raw| {
        const n = try t.elementCount();
        if (t.elem_type.elementBytes()) |stride| {
            if (try std.math.mul(u64, n, stride) != raw.len) return error.InvalidTensorDataLength;
        } else if (t.elem_type == .uint4 or t.elem_type == .int4 or t.elem_type == .float4e2m1) {
            if (n / 2 + n % 2 != raw.len) return error.InvalidTensorDataLength;
        }
    }
    return t;
}

fn parseAttr(a: Allocator, bytes: []const u8) !Attribute {
    var at: Attribute = .{ .proto = bytes };
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => at.name = try f.bytes(),
        2 => at.float = try f.float(),
        3 => at.integer = try f.int(),
        4 => at.string = try f.bytes(),
        5 => at.tensor = try parseTensor(a, try f.bytes()),
        20 => at.kind = try f.int(),
        else => {},
    };
    if (at.name.len == 0) return error.MissingAttributeName;
    return at;
}

fn parseNode(a: Allocator, bytes: []const u8) !Node {
    var node: Node = .{};
    var inputs: std.ArrayList([]const u8) = .empty;
    var outputs: std.ArrayList([]const u8) = .empty;
    var attrs: std.ArrayList(Attribute) = .empty;
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => try inputs.append(a, try f.bytes()),
        2 => try outputs.append(a, try f.bytes()),
        3 => node.name = try f.bytes(),
        4 => node.op_type = try f.bytes(),
        5 => try attrs.append(a, try parseAttr(a, try f.bytes())),
        7 => node.domain = try f.bytes(),
        else => {},
    };
    if (node.op_type.len == 0) return error.MissingOperator;
    node.inputs = inputs.items;
    node.outputs = outputs.items;
    node.attributes = attrs.items;
    return node;
}

fn parseGraph(a: Allocator, bytes: []const u8) !Graph {
    var graph: Graph = .{};
    var nodes: std.ArrayList(Node) = .empty;
    var initializers: std.ArrayList(Tensor) = .empty;
    var inputs: std.ArrayList(ValueInfo) = .empty;
    var outputs: std.ArrayList(ValueInfo) = .empty;
    var infos: std.ArrayList(ValueInfo) = .empty;
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => try nodes.append(a, try parseNode(a, try f.bytes())),
        2 => graph.name = try f.bytes(),
        5 => try initializers.append(a, try parseTensor(a, try f.bytes())),
        11 => try inputs.append(a, try parseValueInfo(a, try f.bytes())),
        12 => try outputs.append(a, try parseValueInfo(a, try f.bytes())),
        13 => try infos.append(a, try parseValueInfo(a, try f.bytes())),
        15 => graph.sparse_initializer_count += 1,
        else => {},
    };
    graph.nodes = nodes.items;
    graph.initializers = initializers.items;
    graph.inputs = inputs.items;
    graph.outputs = outputs.items;
    graph.value_infos = infos.items;
    return graph;
}

pub fn parse(allocator: Allocator, bytes: []const u8) !Model {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    var opsets: std.ArrayList(Opset) = .empty;
    var graph: ?Graph = null;
    var ir_version: i64 = 0;
    var r: Reader = .{ .rest = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => ir_version = try f.int(),
        7 => {
            if (graph != null) return error.DuplicateGraph;
            graph = try parseGraph(a, try f.bytes());
        },
        8 => {
            var os: Opset = .{};
            var rr: Reader = .{ .rest = try f.bytes() };
            while (try rr.next()) |o| switch (o.number) {
                1 => os.domain = try o.bytes(),
                2 => os.version = try o.int(),
                else => {},
            };
            try opsets.append(a, os);
        },
        else => {},
    };
    return .{ .arena = arena, .bytes = bytes, .ir_version = ir_version, .opsets = opsets.items, .graph = graph orelse return error.MissingGraph };
}

pub const Inspection = struct {
    model: Model,
    node_count: usize,
    initializer_count: usize,
    input_count: usize,
    output_count: usize,
    value_info_count: usize,

    pub fn deinit(self: *Inspection) void {
        self.model.deinit();
        self.* = undefined;
    }

    pub fn count(self: Inspection, op_type: []const u8) usize {
        var n: usize = 0;
        for (self.model.graph.nodes) |node| if (eq(node.op_type, op_type)) {
            n += 1;
        };
        return n;
    }
};

pub fn inspect(allocator: Allocator, bytes: []const u8) !Inspection {
    const model = try parse(allocator, bytes);
    const graph = model.graph;
    return .{
        .model = model,
        .node_count = graph.nodes.len,
        .initializer_count = graph.initializers.len + graph.sparse_initializer_count,
        .input_count = graph.inputs.len,
        .output_count = graph.outputs.len,
        .value_info_count = graph.value_infos.len,
    };
}

/// Pin selected graph inputs to concrete dimensions. Unpinned ONNX dim_param
/// names are preserved (including names of derived symbolic dimensions).
pub const InputShape = struct { name: []const u8, dims: []const u64 };
pub const Options = struct { input_shapes: []const InputShape = &.{} };

pub const ValueBinding = struct {
    name: []const u8,
    elem_type: ElementType,
    tensor: ?Tensor = null,
};

/// An instruction whose complete semantics are not encoded in core IR. The
/// source node (including attributes and input slots) and output projection
/// are part of the instruction. Quantize with three outputs has three such
/// projections; an extension backend may compute its results together.
pub const Extension = struct {
    ir_node: ir.NodeId,
    source_node: usize,
    /// A synthetic dependency token is used only when source fan-in exceeds
    /// core's input limit. It is not an output of the ONNX operator.
    output_index: usize,

    pub fn isDependencyOnly(self: Extension) bool {
        return self.output_index == std.math.maxInt(usize);
    }
};

pub const Lowered = struct {
    model: Model,
    arena: std.heap.ArenaAllocator,
    /// Structural graph; see nativeGraph before passing to a core-only backend.
    graph: ir.Graph,
    /// Indexed by IR ValueId. Contains exact ONNX dtype even if core lacks it.
    values: []const ValueBinding,
    /// Indexed by Dim.symbolic; empty names denote anonymous dimensions.
    symbols: []const []const u8,
    /// Ordered by IR NodeId. These entries override their structural IR nodes.
    extensions: []const Extension,
    has_non_core_types: bool,

    pub fn deinit(self: *Lowered) void {
        self.graph.deinit();
        self.arena.deinit();
        self.model.deinit();
        self.* = undefined;
    }

    pub fn nativeGraph(self: *const Lowered) !*const ir.Graph {
        if (self.extensions.len != 0 or self.has_non_core_types) return error.RequiresOnnxExtensions;
        return &self.graph;
    }

    /// Compile-time-only operands may have no IR value; their original
    /// declarations remain available on `model.graph`.
    pub fn valueId(self: Lowered, name: []const u8) ?ir.ValueId {
        if (name.len == 0) return null;
        for (self.values, 0..) |v, i| if (eq(v.name, name)) return @intCast(i);
        return null;
    }
};

pub fn lower(allocator: Allocator, bytes: []const u8) !Lowered {
    return lowerWithOptions(allocator, bytes, .{});
}

pub fn lowerWithOptions(allocator: Allocator, bytes: []const u8, options: Options) !Lowered {
    var model = try parse(allocator, bytes);
    errdefer model.deinit();
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    var b: Builder = .{ .a = arena.allocator(), .graph = ir.Graph.init(allocator), .model = &model };
    errdefer b.graph.deinit();
    try b.build(options);
    try b.removeFoldedOperands();
    try b.graph.validate();
    return .{
        .model = model,
        .arena = arena,
        .graph = b.graph,
        .values = b.values.items,
        .symbols = b.symbols.items,
        .extensions = b.extensions.items,
        .has_non_core_types = b.has_non_core_types,
    };
}

const Info = struct { dtype: ElementType, shape: ir.Shape };
fn SmallList(comptime T: type, comptime capacity: usize) type {
    return struct {
        len: usize = 0,
        items: [capacity]T = undefined,

        fn append(self: *@This(), value: T) !void {
            if (self.len == capacity) return error.ParameterLimitExceeded;
            self.items[self.len] = value;
            self.len += 1;
        }

        fn constSlice(self: *const @This()) []const T {
            return self.items[0..self.len];
        }
    };
}
const IrInputs = SmallList(ir.ValueId, ir.max_inputs);
const Ints = SmallList(i64, ir.max_rank * 2);
const Floats = SmallList(f64, ir.max_rank * 2);

const Builder = struct {
    a: Allocator,
    graph: ir.Graph,
    model: *const Model,
    values: std.ArrayList(ValueBinding) = .empty,
    names: std.StringHashMapUnmanaged(ir.ValueId) = .empty,
    hints: std.StringHashMapUnmanaged(ValueInfo) = .empty,
    symbols: std.ArrayList([]const u8) = .empty,
    named_symbols: std.StringHashMapUnmanaged(u16) = .empty,
    static_symbols: std.StringHashMapUnmanaged(u64) = .empty,
    extensions: std.ArrayList(Extension) = .empty,
    folded_operands: std.AutoHashMapUnmanaged(ir.ValueId, void) = .empty,
    has_non_core_types: bool = false,

    fn intern(self: *Builder, name: []const u8) !ir.Dim {
        if (name.len != 0) {
            if (self.static_symbols.get(name)) |v| return .{ .static = v };
            if (self.named_symbols.get(name)) |v| return .{ .symbolic = v };
        }
        const index = std.math.cast(u16, self.symbols.items.len) orelse return error.TooManySymbols;
        try self.symbols.append(self.a, name);
        if (name.len != 0) try self.named_symbols.put(self.a, name, index);
        return .{ .symbolic = index };
    }

    fn shape(self: *Builder, dims: []const Dimension) !ir.Shape {
        if (dims.len > ir.max_rank) return error.RankTooLarge;
        var out: ir.Shape = .{ .rank = @intCast(dims.len) };
        for (dims, 0..) |d, i| out.dims[i] = switch (d) {
            .value => |value| .{ .static = value },
            .parameter => |name| try self.intern(name),
            .unknown => try self.intern(""),
        };
        return out;
    }

    fn applyHint(self: *Builder, name: []const u8, inferred: Info) !Info {
        const hint = self.hints.get(name) orelse return inferred;
        var out = inferred;
        if (hint.elem_type != .undefined_type) {
            if (out.dtype != .undefined_type and out.dtype != hint.elem_type) return error.ElementTypeMismatch;
            out.dtype = hint.elem_type;
        }
        if (hint.shape) |dims| {
            if (dims.len != out.shape.rank) return error.ShapeMismatch;
            for (dims, 0..) |d, j| {
                const hinted: ir.Dim = switch (d) {
                    .value => |v| .{ .static = v },
                    .parameter => |p| try self.intern(p),
                    .unknown => continue,
                };
                switch (out.shape.dims[j]) {
                    .static => |v| if (hinted == .static and hinted.static != v) return error.ShapeMismatch,
                    .symbolic => out.shape.dims[j] = hinted,
                }
            }
        }
        return out;
    }

    fn hintShape(self: *Builder, name: []const u8) !ir.Shape {
        const hint = self.hints.get(name) orelse return error.DynamicShapeRequiresValueInfo;
        return self.shape(hint.shape orelse return error.DynamicShapeRequiresValueInfo);
    }

    fn desc(self: Builder, id: ir.ValueId) Info {
        return .{ .dtype = self.values.items[id].elem_type, .shape = self.graph.values.items[id].shape };
    }

    fn add(self: *Builder, name: []const u8, ty: Info, kind: ir.ValueKind, tensor: ?Tensor) !ir.ValueId {
        if (ty.dtype == .undefined_type) return error.MissingElementType;
        if (name.len != 0 and self.names.contains(name)) return error.DuplicateValue;
        if (self.values.items.len >= ir.invalid_id) return error.TooManyValues;
        const native = ty.dtype.core();
        if (native == null) self.has_non_core_types = true;
        // A non-core dtype is a structural placeholder. Exact element type
        // and raw byte ranges are retained for extension-aware consumers.
        const dtype = native orelse switch (ty.dtype) {
            .double, .complex64, .complex128 => ir.DType.f32,
            .uint64 => ir.DType.u32,
            else => ir.DType.i32,
        };
        var vd: ir.TensorDesc = .{ .id = undefined, .dtype = dtype, .shape = ty.shape, .kind = kind };
        if (tensor) |t| {
            if (t.raw_data) |raw| {
                vd.storage_bytes = raw.len;
                const start = @intFromPtr(self.model.bytes.ptr);
                const addr = @intFromPtr(raw.ptr);
                if (addr >= start and addr - start <= self.model.bytes.len and raw.len <= self.model.bytes.len - (addr - start)) {
                    vd.storage_offset = addr - start;
                } else {
                    // Independently allocated synthesized payload; use binding.
                    vd.storage_bytes = 0;
                }
            }
        }
        const id = try self.graph.addValue(vd);
        try self.values.append(self.a, .{ .name = name, .elem_type = ty.dtype, .tensor = tensor });
        if (name.len != 0) try self.names.put(self.a, name, id);
        return id;
    }

    fn addTensor(self: *Builder, name: []const u8, tensor: Tensor, kind: ir.ValueKind) !ir.ValueId {
        if (tensor.dims.len > ir.max_rank) return error.RankTooLarge;
        if (tensor.external) return error.ExternalTensorData;
        const ty = try self.applyHint(name, .{ .dtype = tensor.elem_type, .shape = ir.Shape.fromStatic(tensor.dims) });
        return self.add(name, ty, kind, tensor);
    }

    fn emit(self: *Builder, name: []const u8, ty: Info, op: ir.Op, inputs: []const ir.ValueId) !ir.ValueId {
        if (self.graph.nodes.items.len >= ir.invalid_id) return error.TooManyNodes;
        const id = try self.add(name, try self.applyHint(name, ty), .activation, null);
        _ = try self.graph.addNode(op, inputs, id);
        return id;
    }

    fn extended(self: *Builder, source: usize, projection: usize, ty: Info, structural_op: ir.Op) !ir.ValueId {
        const node = self.model.graph.nodes[source];
        var ins: IrInputs = .{};
        for (node.inputs) |name| {
            if (name.len == 0) continue;
            if (ins.len == ir.max_inputs) {
                // Preserve topology when, e.g., QLinearConv has nine inputs.
                // The exact argument list is always the retained source node.
                const dependencies = try self.emit("", .{ .dtype = .bool, .shape = .{} }, extension_marker, ins.constSlice());
                try self.extensions.append(self.a, .{
                    .ir_node = @intCast(self.graph.nodes.items.len - 1),
                    .source_node = source,
                    .output_index = std.math.maxInt(usize),
                });
                ins = .{};
                try ins.append(dependencies);
            }
            try ins.append(self.names.get(name) orelse return error.MissingInput);
        }
        const id = try self.emit(node.outputs[projection], ty, structural_op, ins.constSlice());
        try self.extensions.append(self.a, .{
            .ir_node = @intCast(self.graph.nodes.items.len - 1),
            .source_node = source,
            .output_index = projection,
        });
        return id;
    }

    fn compactInputs(self: Builder, node: Node) !IrInputs {
        var inputs: IrInputs = .{};
        for (node.inputs) |name| if (name.len != 0) {
            try inputs.append(self.names.get(name) orelse return error.MissingInput);
        };
        return inputs;
    }

    fn operand(self: Builder, node: Node, slot: usize) ?ir.ValueId {
        if (slot >= node.inputs.len) return null;
        return self.names.get(node.inputs[slot]);
    }

    fn required(self: Builder, node: Node, slot: usize) !ir.ValueId {
        return self.operand(node, slot) orelse error.MissingInput;
    }

    fn inputTensor(self: Builder, node: Node, slot: usize) ?Tensor {
        const id = self.operand(node, slot) orelse return null;
        return self.values.items[id].tensor;
    }

    fn foldOperand(self: *Builder, node: Node, slot: usize) !Tensor {
        const id = try self.required(node, slot);
        const t = self.values.items[id].tensor orelse return error.UnsupportedDynamicParameter;
        // Since IR v4, a graph input sharing an initializer may be overridden.
        if (self.model.ir_version >= 4) {
            for (self.model.graph.inputs) |input| if (eq(input.name, node.inputs[slot])) return error.UnsupportedDynamicParameter;
        }
        try self.folded_operands.put(self.a, id, {});
        return t;
    }

    fn removeFoldedOperands(self: *Builder) !void {
        if (self.folded_operands.count() == 0) return;
        // A folded literal may still be a graph output or used by another IR
        // instruction. Preserve it in those cases, including epilogue uses.
        for (self.graph.graph_inputs.items) |id| _ = self.folded_operands.remove(id);
        for (self.graph.graph_outputs.items) |id| _ = self.folded_operands.remove(id);
        for (self.graph.nodes.items) |*node| {
            for (node.inputSlice()) |id| _ = self.folded_operands.remove(id);
            for (node.epilogue.slice()) |op| switch (op) {
                .add_bias, .add_residual, .mul_scale => |id| _ = self.folded_operands.remove(id),
                else => {},
            };
        }
        if (self.folded_operands.count() == 0) return;
        const remap = try self.a.alloc(ir.ValueId, self.values.items.len);
        var len: usize = 0;
        self.has_non_core_types = false;
        for (self.graph.values.items, self.values.items, 0..) |descriptor, binding, i| {
            if (self.folded_operands.contains(@intCast(i))) {
                remap[i] = ir.invalid_id;
                continue;
            }
            remap[i] = @intCast(len);
            self.values.items[len] = binding;
            self.graph.values.items[len] = descriptor;
            self.graph.values.items[len].id = remap[i];
            self.has_non_core_types = self.has_non_core_types or binding.elem_type.core() == null;
            len += 1;
        }
        self.values.items.len = len;
        self.graph.values.items.len = len;
        for (self.graph.graph_inputs.items) |*id| id.* = remap[id.*];
        for (self.graph.graph_outputs.items) |*id| id.* = remap[id.*];
        for (self.graph.nodes.items) |*node| {
            node.output = remap[node.output];
            for (node.inputs[0..node.input_count]) |*id| id.* = remap[id.*];
            for (node.epilogue.ops[0..node.epilogue.len]) |*op| switch (op.*) {
                .add_bias, .add_residual, .mul_scale => |*id| id.* = remap[id.*],
                else => {},
            };
        }
    }

    fn bindInputShapes(self: *Builder, options: Options) !void {
        for (options.input_shapes, 0..) |spec, k| {
            for (options.input_shapes[0..k]) |earlier| if (eq(earlier.name, spec.name)) return error.DuplicateInputShape;
            const hint = for (self.model.graph.inputs) |v| {
                if (eq(v.name, spec.name)) break v;
            } else return error.UnknownGraphInput;
            if (hint.shape) |dims| {
                if (dims.len != spec.dims.len) return error.ShapeMismatch;
                for (dims, spec.dims) |d, sz| switch (d) {
                    .value => |expected| if (expected != sz) return error.ShapeMismatch,
                    .parameter => |symbol| {
                        const entry = try self.static_symbols.getOrPut(self.a, symbol);
                        if (entry.found_existing and entry.value_ptr.* != sz) return error.ShapeMismatch;
                        entry.value_ptr.* = sz;
                    },
                    .unknown => {},
                };
            }
        }
    }

    fn graphInput(self: *Builder, v: ValueInfo, options: Options) !void {
        if (self.names.contains(v.name)) return; // ONNX <=3 lists initializers as inputs.
        for (options.input_shapes) |spec| if (eq(v.name, spec.name)) {
            if (spec.dims.len > ir.max_rank) return error.RankTooLarge;
            const id = try self.add(v.name, .{ .dtype = v.elem_type, .shape = ir.Shape.fromStatic(spec.dims) }, .input, null);
            try self.graph.graph_inputs.append(self.graph.allocator, id);
            return;
        };
        const id = try self.add(v.name, .{
            .dtype = v.elem_type,
            .shape = try self.shape(v.shape orelse return error.UnknownInputRank),
        }, .input, null);
        try self.graph.graph_inputs.append(self.graph.allocator, id);
    }

    fn build(self: *Builder, options: Options) !void {
        const g = self.model.graph;
        if (g.sparse_initializer_count != 0) return error.UnsupportedSparseInitializer;
        for (g.value_infos) |v| try self.hints.put(self.a, v.name, v);
        for (g.outputs) |v| try self.hints.put(self.a, v.name, v);
        for (g.inputs) |v| try self.hints.put(self.a, v.name, v);
        try self.bindInputShapes(options);
        var definitions: std.StringHashMapUnmanaged(?usize) = .empty;
        for (g.initializers) |t| {
            if (t.name.len == 0) return error.MissingValueName;
            const entry = try definitions.getOrPut(self.a, t.name);
            if (entry.found_existing) return error.DuplicateValue;
            entry.value_ptr.* = null;
            _ = try self.addTensor(t.name, t, .weight);
        }
        var seen_inputs: std.StringHashMapUnmanaged(void) = .empty;
        for (g.inputs) |v| {
            const entry = try seen_inputs.getOrPut(self.a, v.name);
            if (entry.found_existing) return error.DuplicateValue;
            try definitions.put(self.a, v.name, null);
            try self.graphInput(v, options);
        }
        for (g.nodes, 0..) |node, i| for (node.outputs) |name| if (name.len != 0) {
            const entry = try definitions.getOrPut(self.a, name);
            if (entry.found_existing) return error.DuplicateValue;
            entry.value_ptr.* = i;
        };

        // Kahn's algorithm also detects cycles and accepts unsorted exporters.
        const waiting = try self.a.alloc(usize, g.nodes.len);
        @memset(waiting, 0);
        const readers = try self.a.alloc(std.ArrayList(usize), g.nodes.len);
        @memset(readers, .empty);
        for (g.nodes, 0..) |node, i| for (node.inputs) |name| {
            if (name.len == 0) continue;
            if (definitions.get(name) orelse return error.UnknownValueReference) |src| {
                waiting[i] += 1;
                try readers[src].append(self.a, i);
            }
        };
        var ready: std.ArrayList(usize) = .empty;
        for (waiting, 0..) |n, i| if (n == 0) try ready.append(self.a, i);
        var cursor: usize = 0;
        while (cursor < ready.items.len) : (cursor += 1) {
            const i = ready.items[cursor];
            try self.lowerNode(i);
            for (readers[i].items) |consumer| {
                waiting[consumer] -= 1;
                if (waiting[consumer] == 0) try ready.append(self.a, consumer);
            }
        }
        if (cursor != g.nodes.len) return error.GraphCycle;
        var seen_outputs: std.StringHashMapUnmanaged(void) = .empty;
        for (g.outputs) |v| {
            const entry = try seen_outputs.getOrPut(self.a, v.name);
            if (entry.found_existing) return error.DuplicateGraphOutput;
            const id = self.names.get(v.name) orelse return error.UnknownValueReference;
            const checked = try self.applyHint(v.name, self.desc(id));
            self.graph.values.items[id].shape = checked.shape;
            try self.graph.graph_outputs.append(self.graph.allocator, id);
        }
    }

    fn f32Scalar(self: *Builder, value: f32) !ir.ValueId {
        const bytes = try self.a.alloc(u8, 4);
        std.mem.writeInt(u32, bytes[0..4], @bitCast(value), .little);
        return self.addTensor("", .{ .elem_type = .float, .raw_data = bytes, .proto = &.{} }, .constant);
    }

    fn lowerNode(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        if (!standardDomain(n.domain) and !eq(n.domain, "com.microsoft")) return error.UnsupportedDomain;
        if (n.outputs.len == 0 or n.outputs[0].len == 0) return error.MissingOutput;
        const op = n.op_type;
        if (eq(op, "DynamicQuantizeLinear") and standardDomain(n.domain)) return self.dynamicQuantize(source);
        if (eq(op, "MaxPool") and standardDomain(n.domain)) return self.pool(source, .max);
        if (eq(op, "LayerNormalization") and standardDomain(n.domain)) return self.layerNorm(source);
        if (eq(op, "BatchNormalization") and standardDomain(n.domain)) return self.batchNorm(source);
        // An arbitrary ONNX Loop body and condition do not describe the
        // core's fixed, counted elementwise loop region.
        if (eq(op, "Loop") and standardDomain(n.domain)) return error.UnsupportedOperator;
        if (n.outputs.len != 1) return error.UnsupportedOutputArity;
        const name = n.outputs[0];
        if (!standardDomain(n.domain)) {
            if (eq(op, "Gelu")) return self.lowerUnary(n, .gelu);
            if (eq(op, "FastGelu") or eq(op, "BiasGelu")) return self.fusedGelu(source);
            return error.UnsupportedOperator;
        }
        if (eq(op, "Constant")) return self.constant(n);
        if (eq(op, "Conv") or eq(op, "ConvInteger") or eq(op, "ConvTranspose")) {
            return self.convolution(source, eq(op, "ConvInteger"), eq(op, "ConvTranspose"));
        }
        if (eq(op, "GroupNormalization")) return self.groupNorm(n);
        if (eq(op, "ScatterElements")) return self.scatterElements(n);
        if (eq(op, "STFT")) return self.stft(n);
        if (eq(op, "MatMul") or eq(op, "Gemm") or eq(op, "MatMulInteger")) return self.lowerMatMul(source, eq(op, "Gemm"), eq(op, "MatMulInteger"));
        if (eq(op, "AveragePool")) return self.pool(source, .average);
        if (eq(op, "GlobalAveragePool")) return self.pool(source, .global_average);
        if (eq(op, "Clip")) return self.clip(n);
        if (eq(op, "Softmax")) return self.softmax(source);
        if (eq(op, "QuantizeLinear") or eq(op, "DequantizeLinear")) return self.quantize(source, eq(op, "DequantizeLinear"));
        if (eq(op, "QLinearConv")) return self.qlinear(source, true);
        if (eq(op, "QLinearMatMul")) return self.qlinear(source, false);
        if (eq(op, "Gather")) return self.gather(n);
        if (eq(op, "Cast")) {
            const x = try self.required(n, 0);
            const dt = try elemType(try iattr(n, "to", 0));
            // Float8 and float4 Cast have format-specific rounding/saturation.
            if (dt.core() == null or self.desc(x).dtype.core() == null or @backingInt(dt) >= 17) {
                _ = try self.extended(source, 0, .{ .dtype = dt, .shape = self.desc(x).shape }, .{ .unary = .cast });
            } else {
                _ = try self.emit(name, .{ .dtype = dt, .shape = self.desc(x).shape }, .{ .unary = .cast }, &.{x});
            }
            return;
        }
        if (eq(op, "Reshape") or eq(op, "Flatten") or eq(op, "Squeeze") or eq(op, "Unsqueeze") or eq(op, "Identity")) return self.reshape(source);
        if (eq(op, "Transpose")) return self.transpose(n);
        if (eq(op, "Concat")) return self.concat(n);
        if (eq(op, "Slice")) return self.sliceOp(source);
        if (eq(op, "Pad")) return self.padOp(source);
        if (eq(op, "Resize") or eq(op, "Upsample")) return self.resize(source);
        if (eq(op, "Shape") or eq(op, "Size")) return self.shapeOf(source);
        if (eq(op, "Gelu") and !eq(try sattr(n, "approximate", "none"), "none")) return self.fusedGelu(source);
        if (eq(op, "Swish") and try fattr(n, "alpha", 1) != 1) {
            _ = try self.extended(source, 0, self.desc(try self.required(n, 0)), .{ .unary = .silu });
            return;
        }
        inline for (.{
            .{ "Relu", ir.UnaryKind.relu },         .{ "Sigmoid", ir.UnaryKind.sigmoid }, .{ "Tanh", ir.UnaryKind.tanh },
            .{ "SiLU", ir.UnaryKind.silu },         .{ "Silu", ir.UnaryKind.silu },       .{ "Swish", ir.UnaryKind.silu },
            .{ "Gelu", ir.UnaryKind.gelu },         .{ "Erf", ir.UnaryKind.erf },         .{ "Neg", ir.UnaryKind.neg },
            .{ "Abs", ir.UnaryKind.abs },           .{ "Exp", ir.UnaryKind.exp },         .{ "Log", ir.UnaryKind.log },
            .{ "Sqrt", ir.UnaryKind.sqrt },         .{ "Sin", ir.UnaryKind.sin },         .{ "Cos", ir.UnaryKind.cos },
            .{ "Softplus", ir.UnaryKind.softplus },
        }) |mapping| {
            if (eq(op, mapping[0])) return self.lowerUnary(n, mapping[1]);
        }
        inline for (.{
            .{ "Add", ir.BinaryKind.add }, .{ "Sub", ir.BinaryKind.sub }, .{ "Mul", ir.BinaryKind.mul },
            .{ "Div", ir.BinaryKind.div }, .{ "Max", ir.BinaryKind.max }, .{ "Min", ir.BinaryKind.min },
            .{ "Pow", ir.BinaryKind.pow },
        }) |mapping| {
            if (eq(op, mapping[0])) return self.lowerBinary(n, mapping[1]);
        }
        return error.UnsupportedOperator;
    }

    fn lowerUnary(self: *Builder, n: Node, kind: ir.UnaryKind) !void {
        const x = try self.required(n, 0);
        if (n.inputs.len != 1) return error.UnsupportedInputArity;
        _ = try self.emit(n.outputs[0], self.desc(x), .{ .unary = kind }, &.{x});
    }

    fn binary(self: *Builder, name: []const u8, a: ir.ValueId, b: ir.ValueId, kind: ir.BinaryKind) !ir.ValueId {
        const ax = self.desc(a);
        const bx = self.desc(b);
        if (ax.dtype != bx.dtype and kind != .pow) return error.ElementTypeMismatch;
        const out = try broadcast(self, ax.shape, bx.shape);
        return self.emit(name, .{ .dtype = ax.dtype, .shape = out }, .{ .binary = kind }, &.{ a, b });
    }

    fn lowerBinary(self: *Builder, n: Node, kind: ir.BinaryKind) !void {
        if (n.inputs.len != 2 and kind != .max and kind != .min) return error.UnsupportedInputArity;
        var acc = try self.required(n, 0);
        if (n.inputs.len == 1) {
            _ = try self.emit(n.outputs[0], self.desc(acc), reshape_op, &.{acc});
            return;
        }
        for (1..n.inputs.len) |i| acc = try self.binary(if (i + 1 == n.inputs.len) n.outputs[0] else "", acc, try self.required(n, i), kind);
    }

    fn fusedGelu(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        var info = self.desc(try self.required(n, 0));
        if (self.operand(n, 1)) |bias| info.shape = try broadcast(self, info.shape, self.desc(bias).shape);
        _ = try self.extended(source, 0, info, .{ .unary = .gelu });
    }

    fn constant(self: *Builder, n: Node) !void {
        if (n.inputs.len != 0) return error.UnsupportedInputArity;
        if (n.attribute("value")) |attr| {
            _ = try self.addTensor(n.outputs[0], attr.tensor orelse return error.InvalidAttribute, .constant);
            return;
        }
        if (n.attribute("value_float")) |attr| {
            const raw = try self.a.alloc(u8, 4);
            std.mem.writeInt(u32, raw[0..4], @bitCast(attr.float orelse return error.InvalidAttribute), .little);
            _ = try self.addTensor(n.outputs[0], .{ .elem_type = .float, .raw_data = raw, .proto = &.{} }, .constant);
            return;
        }
        if (n.attribute("value_int")) |attr| return self.integerConstant(n.outputs[0], &.{}, &.{attr.integer orelse return error.InvalidAttribute});
        if (n.attribute("value_ints")) |attr| {
            var it = attr.ints();
            var list: std.ArrayList(i64) = .empty;
            while (try it.nextInt()) |v| try list.append(self.a, v);
            return self.integerConstant(n.outputs[0], &.{list.items.len}, list.items);
        }
        if (n.attribute("value_floats")) |attr| {
            var it = attr.floats();
            var list: std.ArrayList(u8) = .empty;
            while (try it.next()) |bits| {
                var raw: [4]u8 = undefined;
                std.mem.writeInt(u32, &raw, @intCast(bits), .little);
                try list.appendSlice(self.a, &raw);
            }
            const dims = try self.a.dupe(u64, &.{list.items.len / 4});
            _ = try self.addTensor(n.outputs[0], .{ .dims = dims, .elem_type = .float, .raw_data = list.items, .proto = &.{} }, .constant);
            return;
        }
        return error.UnsupportedConstant;
    }

    fn integerConstant(self: *Builder, name: []const u8, dims: []const u64, values_: []const i64) !void {
        const raw = try self.a.alloc(u8, try std.math.mul(usize, values_.len, 8));
        for (values_, 0..) |v, i| std.mem.writeInt(i64, raw[i * 8 ..][0..8], v, .little);
        _ = try self.addTensor(name, .{ .dims = try self.a.dupe(u64, dims), .elem_type = .int64, .raw_data = raw, .proto = &.{} }, .constant);
    }

    fn convolution(self: *Builder, source: usize, integer: bool, transposed: bool) !void {
        const n = self.model.graph.nodes[source];
        if (n.inputs.len < 2 or n.inputs.len > @as(usize, if (integer) 4 else 3)) return error.UnsupportedInputArity;
        try onlyAttrs(n, if (transposed)
            &.{ "kernel_shape", "strides", "dilations", "pads", "auto_pad", "group", "output_padding", "output_shape" }
        else
            &.{ "kernel_shape", "strides", "dilations", "pads", "auto_pad", "group" });
        const x = try self.required(n, 0);
        const w = try self.required(n, 1);
        const xi = self.desc(x);
        const wi = self.desc(w);
        const win = try window(self, n, xi.shape, wi.shape, false, transposed);
        const ty: Info = .{ .dtype = if (integer) .int32 else xi.dtype, .shape = win.shape };
        if (integer) {
            const x_zero = self.operand(n, 2);
            const w_zero = self.operand(n, 3);
            if (win.needs_extension or !self.canCenter(x, x_zero, null) or !self.canCenter(w, w_zero, 0)) {
                _ = try self.extended(source, 0, ty, .{ .conv_nd = win.conv });
                return;
            }
            const cx = try self.center(x, x_zero, null);
            const cw = try self.center(w, w_zero, 0);
            _ = try self.emit(n.outputs[0], ty, .{ .conv_nd = win.conv }, &.{ cx, cw });
            return;
        }
        if (xi.dtype != wi.dtype) return error.ElementTypeMismatch;
        if (!isF32Computable(xi.dtype) and xi.dtype != .double) return error.UnsupportedElementType;
        const bias = self.operand(n, 2);
        if (bias) |v| {
            const bi = self.desc(v);
            if (bi.dtype != xi.dtype) return error.ElementTypeMismatch;
            if (bi.shape.rank != 1) return error.ShapeMismatch;
            try sameDim(bi.shape.dims[0], ty.shape.dims[1]);
        }
        if (win.needs_extension or !isF32Computable(xi.dtype)) {
            _ = try self.extended(source, 0, ty, .{ .conv_nd = win.conv });
            return;
        }
        _ = try self.emit(n.outputs[0], ty, .{ .conv_nd = win.conv }, &.{ x, w });
        if (bias) |v| try self.graph.nodes.items[self.graph.nodes.items.len - 1].epilogue.append(.{ .add_bias = v });
    }

    fn lowerMatMul(self: *Builder, source: usize, gemm: bool, integer: bool) !void {
        const n = self.model.graph.nodes[source];
        var a = try self.required(n, 0);
        const b = try self.required(n, 1);
        const ai = self.desc(a);
        const bi = self.desc(b);
        const trans_a = gemm and try iattr(n, "transA", 0) != 0;
        const trans_b = gemm and try iattr(n, "transB", 0) != 0;
        if (gemm and (ai.shape.rank != 2 or bi.shape.rank != 2)) return error.ShapeMismatch;
        const a_shape = if (trans_a) swap2(ai.shape) else ai.shape;
        const b_shape = if (trans_b) swap2(bi.shape) else bi.shape;
        const ty: Info = .{ .dtype = if (integer) .int32 else ai.dtype, .shape = try matmulShape(self, a_shape, b_shape) };
        const op: ir.Op = .{ .matmul = .{ .transpose_b = trans_b, .accumulate_f32 = !integer } };
        if (integer) {
            const a_zero = self.operand(n, 2);
            const b_zero = self.operand(n, 3);
            const a_axis: ?usize = if (ai.shape.rank == 2) 0 else null;
            const b_axis: ?usize = if (bi.shape.rank == 2) 1 else null;
            if (!self.canCenter(a, a_zero, a_axis) or !self.canCenter(b, b_zero, b_axis)) {
                _ = try self.extended(source, 0, ty, op);
                return;
            }
            const ca = try self.center(a, a_zero, a_axis);
            const cb = try self.center(b, b_zero, b_axis);
            _ = try self.emit(n.outputs[0], ty, op, &.{ ca, cb });
            return;
        }
        if (ai.dtype != bi.dtype) return error.ElementTypeMismatch;
        const alpha = if (gemm) try fattr(n, "alpha", 1) else 1;
        const beta = if (gemm) try fattr(n, "beta", 1) else 1;
        const c = if (gemm and beta != 0) self.operand(n, 2) else null;
        if ((alpha != 1 or (c != null and beta != 1)) and ai.dtype != .float) {
            _ = try self.extended(source, 0, ty, op);
            return;
        }
        if (trans_a) a = try self.emit("", .{ .dtype = ai.dtype, .shape = a_shape }, .{ .pad_slice_reshape = .{ .kind = .transpose, .perm = .{ 1, 0, 2, 3, 4, 5 } } }, &.{a});
        if (c) |id| {
            const ci = self.desc(id);
            if (ci.dtype != ai.dtype) return error.ElementTypeMismatch;
            try checkUnidirectionalBroadcast(ci.shape, ty.shape);
        }
        const name = n.outputs[0];
        if (alpha == 1 and (c == null or beta == 1)) {
            if (c) |id| {
                // The contraction's bias epilogue is column-wise. A scalar,
                // row-wise, or full Gemm C has ordinary broadcast semantics.
                const bias_shape = self.desc(id).shape;
                const column_bias = (bias_shape.rank == 1 or (bias_shape.rank == 2 and isOne(bias_shape.dims[0]))) and
                    bias_shape.dims[bias_shape.rank - 1].eql(ty.shape.dims[1]);
                const product = try self.emit(if (column_bias) name else "", ty, op, &.{ a, b });
                if (column_bias) {
                    try self.graph.nodes.items[self.graph.nodes.items.len - 1].epilogue.append(.{ .add_bias = id });
                } else _ = try self.binary(name, product, id, .add);
            } else _ = try self.emit(name, ty, op, &.{ a, b });
            return;
        }
        var product = try self.emit("", ty, op, &.{ a, b });
        if (alpha != 1) product = try self.binary(if (c == null) name else "", product, try self.f32Scalar(alpha), .mul);
        if (c) |id| {
            const adjusted = if (beta == 1) id else try self.binary("", id, try self.f32Scalar(beta), .mul);
            _ = try self.binary(name, product, adjusted, .add);
        }
    }

    fn canCenter(self: Builder, data: ir.ValueId, zero: ?ir.ValueId, channel_axis: ?usize) bool {
        const x = self.desc(data);
        if (x.dtype != .int8 and x.dtype != .uint8) return false;
        const zp = self.desc(zero orelse return true);
        if (zp.dtype != x.dtype) return false;
        if (zp.shape.rank == 0) return true;
        if (zp.shape.rank != 1 or x.shape.rank == 0) return false;
        if (isOne(zp.shape.dims[0])) return true;
        const axis = channel_axis orelse return false;
        sameDim(x.shape.dims[axis], zp.shape.dims[0]) catch return false;
        return true;
    }

    fn castValue(self: *Builder, id: ir.ValueId, dtype: ElementType) !ir.ValueId {
        const src = self.desc(id);
        if (src.dtype == dtype) return id;
        return self.emit("", .{ .dtype = dtype, .shape = src.shape }, .{ .unary = .cast }, &.{id});
    }

    fn channelView(self: *Builder, id: ir.ValueId, rank: u8, axis: usize) !ir.ValueId {
        const src = self.desc(id);
        if (src.shape.rank == 0 or axis == rank - 1) return id;
        var out: ir.Shape = .{ .rank = rank };
        out.dims[axis] = src.shape.dims[0];
        return self.emit("", .{ .dtype = src.dtype, .shape = out }, reshape_op, &.{id});
    }

    fn center(self: *Builder, data: ir.ValueId, zero: ?ir.ValueId, channel_axis: ?usize) !ir.ValueId {
        const wide_data = try self.castValue(data, .int32);
        const zero_id = zero orelse return wide_data;
        if (self.values.items[zero_id].tensor) |t| {
            // Avoid materializing a broadcast and subtracting an all-zero
            // scalar or channel vector, irrespective of how it was encoded.
            if (try zeroPointIsZero(t)) return wide_data;
        }
        var zp = try self.castValue(zero_id, .int32);
        const zp_shape = self.desc(zp).shape;
        if (zp_shape.rank == 1 and !isOne(zp_shape.dims[0])) {
            zp = try self.channelView(zp, self.desc(wide_data).shape.rank, channel_axis.?);
        }
        return self.binary("", wide_data, zp, .sub);
    }

    fn pool(self: *Builder, source: usize, kind: enum { max, average, global_average }) !void {
        const n = self.model.graph.nodes[source];
        const x = try self.required(n, 0);
        const xi = self.desc(x);
        if (xi.shape.rank < 3 or xi.shape.rank > 5) return error.ShapeMismatch;
        if (kind == .global_average) {
            var ty = xi;
            for (ty.shape.dims[2..ty.shape.rank]) |*d| d.* = .{ .static = 1 };
            const spatial = try mulDims(self, xi.shape.dims[2..xi.shape.rank]);
            if (spatial == .static and spatial.static > 0 and isF32Computable(xi.dtype)) {
                var accum = try self.toF32(x);
                for (2..xi.shape.rank) |ax| accum = try self.reduce(accum, ax, false);
                const averaged = try self.binary(if (xi.dtype == .float) n.outputs[0] else "", accum, try self.f32Scalar(@floatFromInt(spatial.static)), .div);
                if (xi.dtype != .float) _ = try self.emit(n.outputs[0], ty, .{ .unary = .cast }, &.{averaged});
            } else {
                _ = try self.extended(source, 0, ty, extension_marker);
            }
            return;
        }
        if (n.outputs.len > 2) return error.UnsupportedOutputArity;
        const win = try window(self, n, xi.shape, null, try iattr(n, "ceil_mode", 0) != 0, false);
        const has_indices = n.outputs.len == 2 and n.outputs[1].len != 0;
        if (!has_indices and try self.staticPool(n.outputs[0], x, xi, win, kind == .max)) return;
        _ = try self.extended(source, 0, .{ .dtype = xi.dtype, .shape = win.shape }, extension_marker);
        if (kind == .max and has_indices) _ = try self.extended(source, 1, .{ .dtype = .int64, .shape = win.shape }, extension_marker);
    }

    /// Separable pool: each gather expands one spatial extent to [OUT, K],
    /// then the corresponding reduction contracts K. For a max window, fill
    /// invalid positions by repeating an actual sample from that same window.
    /// This does not change the maximum, even for dilated windows. For padded
    /// averages (divisors and pad semantics), keep the complete ONNX op instead.
    fn staticPool(self: *Builder, name: []const u8, x: ir.ValueId, xi: Info, win: Window, max: bool) !bool {
        if (if (max) xi.dtype.core() == null else !isF32Computable(xi.dtype)) return false;
        const pool_index_limit = 1 << 20; // bounded host metadata, not an activation-size allocation
        var denominator: u64 = 1;
        for (0..win.conv.spatial_rank) |i| {
            const in_dim = xi.shape.dims[2 + i];
            const out_dim = win.shape.dims[2 + i];
            const kernel = win.kernel[i];
            if (in_dim != .static or out_dim != .static or in_dim.static == 0 or out_dim.static == 0) return false;
            if (in_dim.static > std.math.maxInt(i32) or @as(u128, kernel) * out_dim.static > pool_index_limit) return false;
            const first = -@as(i128, win.conv.pads[i]);
            const stride = win.conv.strides[i];
            const dilation = win.conv.dilations[i];
            const last = first + @as(i128, out_dim.static - 1) * stride + @as(i128, kernel - 1) * dilation;
            if (!max and (first < 0 or last >= in_dim.static)) return false;
            for (0..@intCast(out_dim.static)) |pos| {
                const start = first + @as(i128, pos) * stride;
                const first_valid = @max(0, -@divFloor(start, dilation));
                if (first_valid >= kernel or start + first_valid * dilation >= in_dim.static) return false;
            }
            if (!max) denominator = try std.math.mul(u64, denominator, kernel);
        }
        var acc = if (max) x else try self.toF32(x);
        for (0..win.conv.spatial_rank) |i| {
            const axis = i + 2;
            const in_dim = xi.shape.dims[axis].static;
            const out_dim = win.shape.dims[axis].static;
            const kernel = win.kernel[i];
            const raw = try self.a.alloc(u8, @intCast(out_dim * kernel * 4));
            const dims = try self.a.dupe(u64, &.{ out_dim, kernel });
            for (0..@intCast(out_dim)) |pos| {
                const start = @as(i128, pos) * win.conv.strides[i] - win.conv.pads[i];
                const dilation = win.conv.dilations[i];
                const fill = start + @max(0, -@divFloor(start, dilation)) * dilation;
                for (0..@intCast(kernel)) |k| {
                    const index = start + @as(i128, k) * dilation;
                    const at = pos * @as(usize, @intCast(kernel)) + k;
                    std.mem.writeInt(i32, raw[4 * at ..][0..4], @intCast(if (index < 0 or index >= in_dim) fill else index), .little);
                }
            }
            const indices = try self.addTensor("", .{ .dims = dims, .elem_type = .int32, .raw_data = raw, .proto = &.{} }, .constant);
            var info = self.desc(acc);
            var gathered: ir.Shape = .{};
            for (info.shape.slice(), 0..) |d, j| if (j == axis) {
                try pushDim(&gathered, .{ .static = out_dim });
                try pushDim(&gathered, .{ .static = kernel });
            } else try pushDim(&gathered, d);
            acc = try self.emit("", .{ .dtype = info.dtype, .shape = gathered }, .{ .gather = .{ .axis = @intCast(axis) } }, &.{ acc, indices });
            info.shape.dims[axis] = .{ .static = out_dim };
            const attr: ir.ReduceAttr = .{ .axis = @intCast(axis + 1), .keep_dims = false };
            acc = try self.emit(if (max and i + 1 == win.conv.spatial_rank) name else "", info, if (max) .{ .reduce_max = attr } else .{ .reduce_sum = attr }, &.{acc});
        }
        if (!max) {
            const averaged = try self.binary(if (xi.dtype == .float) name else "", acc, try self.f32Scalar(@floatFromInt(denominator)), .div);
            if (xi.dtype != .float) _ = try self.emit(name, .{ .dtype = xi.dtype, .shape = win.shape }, .{ .unary = .cast }, &.{averaged});
        }
        return true;
    }

    fn batchNorm(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        const x = try self.required(n, 0);
        const info = self.desc(x);
        if (info.shape.rank < 2) return error.ShapeMismatch;
        const name = n.outputs[0];
        var params: [4]ir.ValueId = undefined;
        for (&params, 1..) |*p, slot| {
            p.* = try self.required(n, slot);
            const ps = self.desc(p.*).shape;
            if (ps.rank != 1) return error.ShapeMismatch;
            try sameDim(ps.dims[0], info.shape.dims[1]);
        }
        const training = try iattr(n, "training_mode", 0) != 0 or n.outputs.len > 1;
        if (training or !isF32Computable(info.dtype)) {
            if (n.outputs.len > 5) return error.UnsupportedOutputArity;
            _ = try self.extended(source, 0, info, extension_marker);
            for (n.outputs[1..], 1..) |out, i| {
                if (out.len != 0) _ = try self.extended(source, i, self.desc(params[2 + (i - 1) % 2]), extension_marker);
            }
            return;
        }
        const eps = try self.f32Scalar(try fattr(n, "epsilon", 0.00001));
        const x32 = try self.toF32(x);
        var channel: ir.Shape = .{ .rank = info.shape.rank };
        channel.dims[1] = info.shape.dims[1];
        for (&params) |*p| p.* = try self.emit("", .{ .dtype = .float, .shape = channel }, reshape_op, &.{try self.toF32(p.*)});
        const adjusted_var = try self.binary("", params[3], eps, .add);
        const stdev = try self.emit("", self.desc(adjusted_var), .{ .unary = .sqrt }, &.{adjusted_var});
        const centered = try self.binary("", x32, params[2], .sub);
        const norm = try self.binary("", centered, stdev, .div);
        const scaled = try self.binary("", norm, params[0], .mul);
        const shifted = try self.binary(if (info.dtype == .float) name else "", scaled, params[1], .add);
        if (info.dtype != .float) _ = try self.emit(name, info, .{ .unary = .cast }, &.{shifted});
    }

    fn toF32(self: *Builder, x: ir.ValueId) !ir.ValueId {
        const original = self.desc(x);
        if (original.dtype == .float) return x;
        if (!isF32Computable(original.dtype)) return error.UnsupportedElementType;
        return self.emit("", .{ .dtype = .float, .shape = original.shape }, .{ .unary = .cast }, &.{x});
    }

    fn clip(self: *Builder, n: Node) !void {
        const x = try self.required(n, 0);
        const ty = self.desc(x);
        const lo = self.operand(n, 1);
        const hi = self.operand(n, 2);
        if (lo == null and hi == null) {
            _ = try self.emit(n.outputs[0], ty, reshape_op, &.{x});
            if (n.attribute("min") != null or n.attribute("max") != null) {
                try self.graph.nodes.items[self.graph.nodes.items.len - 1].epilogue.append(.{ .clamp = .{
                    .lo = try fattr(n, "min", -std.math.inf(f32)),
                    .hi = try fattr(n, "max", std.math.inf(f32)),
                } });
            }
            return;
        }
        var result = x;
        if (lo) |v| {
            if (self.desc(v).shape.rank != 0) return error.ShapeMismatch;
            result = try self.binary(if (hi == null) n.outputs[0] else "", result, v, .max);
        }
        if (hi) |v| {
            if (self.desc(v).shape.rank != 0) return error.ShapeMismatch;
            _ = try self.binary(n.outputs[0], result, v, .min);
        }
    }

    fn reduce(self: *Builder, x: ir.ValueId, axis: usize, max: bool) !ir.ValueId {
        var ty = self.desc(x);
        ty.shape.dims[axis] = .{ .static = 1 };
        const attr: ir.ReduceAttr = .{ .axis = @intCast(axis), .keep_dims = true };
        return self.emit("", ty, if (max) .{ .reduce_max = attr } else .{ .reduce_sum = attr }, &.{x});
    }

    fn softmax(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        const original = try self.required(n, 0);
        const ty = self.desc(original);
        const legacy = (self.model.opset(n.domain) orelse 13) < 13;
        var axis = try axisIndex(try iattr(n, "axis", if (legacy) 1 else -1), ty.shape.rank);
        var x = original;
        if (legacy) {
            const flat = try flattenShape(self, ty.shape, axis);
            if (hasUnboundSymbol(flat, ty.shape)) {
                _ = try self.extended(source, 0, ty, extension_marker);
                return;
            }
            x = try self.emit("", .{ .dtype = ty.dtype, .shape = flat }, reshape_op, &.{x});
            axis = 1;
        }
        const max = try self.reduce(x, axis, true);
        const shifted = try self.binary("", x, max, .sub);
        const exp = try self.emit("", self.desc(shifted), .{ .unary = .exp }, &.{shifted});
        const sum = try self.reduce(exp, axis, false);
        const scaled = try self.binary(if (legacy) "" else n.outputs[0], exp, sum, .div);
        if (legacy) _ = try self.emit(n.outputs[0], ty, reshape_op, &.{scaled});
    }

    fn layerNorm(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        if (n.inputs.len < 2 or n.inputs.len > 3) return error.UnsupportedInputArity;
        if (n.outputs.len > 3) return error.UnsupportedOutputArity;
        try onlyAttrs(n, &.{ "axis", "stash_type", "epsilon" });
        const input = try self.required(n, 0);
        const ty = self.desc(input);
        const scale = try self.required(n, 1);
        const bias = self.operand(n, 2);
        const axis = try axisIndex(try iattr(n, "axis", -1), ty.shape.rank);
        const stash = try elemType(try iattr(n, "stash_type", 1));
        const epsilon = try normEpsilon(n);
        if (self.desc(scale).dtype != ty.dtype) return error.ElementTypeMismatch;
        try checkUnidirectionalBroadcast(self.desc(scale).shape, ty.shape);
        if (bias) |b| {
            if (self.desc(b).dtype != ty.dtype) return error.ElementTypeMismatch;
            try checkUnidirectionalBroadcast(self.desc(b).shape, ty.shape);
        }
        var stat: Info = .{ .dtype = stash, .shape = ty.shape };
        for (stat.shape.dims[axis..stat.shape.rank]) |*d| d.* = .{ .static = 1 };
        const count = try mulDims(self, ty.shape.dims[axis..ty.shape.rank]);
        if (count != .static or count.static == 0 or stash != .float or !isF32Computable(ty.dtype)) {
            _ = try self.extended(source, 0, ty, extension_marker);
            for (n.outputs[1..], 1..) |name, j| if (name.len != 0) {
                _ = try self.extended(source, j, stat, extension_marker);
            };
            return;
        }
        const mean_name = if (n.outputs.len >= 2) n.outputs[1] else "";
        const invstd_name = if (n.outputs.len == 3) n.outputs[2] else "";
        const normalized = try self.normalize(input, axis, count.static, epsilon, mean_name, invstd_name);
        const scaled = try self.binary(if (bias == null) n.outputs[0] else "", normalized, scale, .mul);
        if (bias) |b| _ = try self.binary(n.outputs[0], scaled, b, .add);
    }

    fn normalize(self: *Builder, input: ir.ValueId, axis: usize, count: u64, epsilon: f32, mean_name: []const u8, invstd_name: []const u8) !ir.ValueId {
        const ty = self.desc(input);
        const x = try self.toF32(input);
        const count_value = try self.f32Scalar(@floatFromInt(count));
        var sum = x;
        for (axis..ty.shape.rank) |ax| sum = try self.reduce(sum, ax, false);
        const mean = try self.binary(mean_name, sum, count_value, .div);
        const delta = try self.binary("", x, mean, .sub);
        var squares = try self.binary("", delta, delta, .mul);
        for (axis..ty.shape.rank) |ax| squares = try self.reduce(squares, ax, false);
        const variance = try self.binary("", squares, count_value, .div);
        const adjusted = try self.binary("", variance, try self.f32Scalar(epsilon), .add);
        const invstd = try self.emit(invstd_name, self.desc(adjusted), .{ .unary = .rsqrt }, &.{adjusted});
        const normalized = try self.binary("", delta, invstd, .mul);
        return self.castValue(normalized, ty.dtype);
    }

    fn groupNorm(self: *Builder, n: Node) !void {
        if (n.inputs.len != 3) return error.UnsupportedInputArity;
        const opset = self.model.opset(n.domain) orelse 21;
        if (opset < 18) return error.UnsupportedOpset;
        const per_group = opset < 21;
        try onlyAttrs(n, if (per_group) &.{ "num_groups", "epsilon" } else &.{ "num_groups", "epsilon", "stash_type" });
        const x = try self.required(n, 0);
        const ty = self.desc(x);
        if (ty.shape.rank < 2) return error.ShapeMismatch;
        // Opset 18 has no stash type (its statistics use input precision).
        if (!isF32Computable(ty.dtype) or (per_group and ty.dtype != .float) or try iattr(n, "stash_type", 1) != 1) return error.UnsupportedNormalizationPrecision;
        const groups = try positiveU32(try iattr(n, "num_groups", 0));
        const c = ty.shape.dims[1];
        if (c != .static) return error.UnsupportedDynamicParameter;
        if (c.static == 0 or c.static % groups != 0) return error.ShapeMismatch;
        var scale = try self.required(n, 1);
        var bias = try self.required(n, 2);
        for ([_]ir.ValueId{ scale, bias }) |p| {
            const pi = self.desc(p);
            if (pi.dtype != ty.dtype) return error.ElementTypeMismatch;
            if (pi.shape.rank != 1) return error.ShapeMismatch;
            try sameDim(pi.shape.dims[0], .{ .static = if (per_group) groups else c.static });
        }
        const spatial = try mulDims(self, ty.shape.dims[2..ty.shape.rank]);
        if (spatial != .static or spatial.static == 0) return error.UnsupportedNormalizationShape;
        const elements = try std.math.mul(u64, spatial.static, c.static / groups);
        var grouped: ir.Shape = .{ .rank = 3 };
        grouped.dims[0] = ty.shape.dims[0];
        grouped.dims[1] = .{ .static = groups };
        grouped.dims[2] = .{ .static = elements };
        const split = try self.emit("", .{ .dtype = ty.dtype, .shape = grouped }, reshape_op, &.{x});
        var normalized = try self.normalize(split, 2, elements, try normEpsilon(n), "", "");
        if (!per_group) normalized = try self.emit("", ty, reshape_op, &.{normalized});
        const rank = self.desc(normalized).shape.rank;
        // Canonicalize the static channel/group extent in the affine views.
        var affine: ir.Shape = .{ .rank = rank };
        affine.dims[1] = .{ .static = if (per_group) groups else c.static };
        scale = try self.emit("", .{ .dtype = ty.dtype, .shape = affine }, reshape_op, &.{scale});
        bias = try self.emit("", .{ .dtype = ty.dtype, .shape = affine }, reshape_op, &.{bias});
        const scaled = try self.binary("", normalized, scale, .mul);
        const shifted = try self.binary(if (per_group) "" else n.outputs[0], scaled, bias, .add);
        if (per_group) _ = try self.emit(n.outputs[0], ty, reshape_op, &.{shifted});
    }

    fn dynamicQuantize(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        if (n.outputs.len != 3 or n.outputs[1].len == 0 or n.outputs[2].len == 0) return error.UnsupportedOutputArity;
        const x = self.desc(try self.required(n, 0));
        if (x.dtype != .float) return error.ElementTypeMismatch;
        _ = try self.extended(source, 0, .{ .dtype = .uint8, .shape = x.shape }, extension_marker);
        _ = try self.extended(source, 1, .{ .dtype = .float, .shape = .{} }, extension_marker);
        _ = try self.extended(source, 2, .{ .dtype = .uint8, .shape = .{} }, extension_marker);
    }

    fn quantize(self: *Builder, source: usize, dequant: bool) !void {
        const n = self.model.graph.nodes[source];
        const data = try self.required(n, 0);
        const scale_id = try self.required(n, 1);
        const x = self.desc(data);
        const scale = self.desc(scale_id);
        const zero = self.operand(n, 2);
        const explicit = try elemType(try iattr(n, "output_dtype", 0));
        const dt = if (explicit != .undefined_type) explicit else if (dequant) scale.dtype else if (zero) |z| self.desc(z).dtype else .uint8;
        if (dequant and dt == .float and scale.dtype == .float and scale.shape.rank <= 1 and try iattr(n, "block_size", 0) == 0) {
            const scalar_scale = scale.shape.rank == 0 or isOne(scale.shape.dims[0]);
            const ax: ?usize = if (scalar_scale) null else try axisIndex(try iattr(n, "axis", 1), x.shape.rank);
            if (ax) |axis| try sameDim(scale.shape.dims[0], x.shape.dims[axis]);
            if (self.canCenter(data, zero, ax)) {
                const centered = try self.center(data, zero, ax);
                const float_ = try self.castValue(centered, .float);
                const factor = if (ax) |axis| try self.channelView(scale_id, x.shape.rank, axis) else if (scalar_scale and scale.shape.rank != 0)
                    try self.emit("", .{ .dtype = scale.dtype, .shape = .{} }, reshape_op, &.{scale_id})
                else
                    scale_id;
                _ = try self.binary(n.outputs[0], float_, factor, .mul);
                return;
            }
        }
        _ = try self.extended(source, 0, .{ .dtype = dt, .shape = x.shape }, extension_marker);
    }

    fn qlinear(self: *Builder, source: usize, conv: bool) !void {
        const n = self.model.graph.nodes[source];
        const a = self.desc(try self.required(n, 0));
        const b = self.desc(try self.required(n, 3));
        const dtype = self.desc(try self.required(n, 7)).dtype;
        if (conv) {
            const win = try window(self, n, a.shape, b.shape, false, false);
            _ = try self.extended(source, 0, .{ .dtype = dtype, .shape = win.shape }, .{ .conv_nd = win.conv });
        } else {
            const out = try matmulShape(self, a.shape, b.shape);
            _ = try self.extended(source, 0, .{ .dtype = dtype, .shape = out }, .{ .matmul = .{ .transpose_b = false, .accumulate_f32 = false } });
        }
    }

    fn gather(self: *Builder, n: Node) !void {
        const x = try self.required(n, 0);
        const indices = try self.required(n, 1);
        const data = self.desc(x);
        const ids = self.desc(indices);
        const axis = try axisIndex(try iattr(n, "axis", 0), data.shape.rank);
        if (ids.dtype != .int32 and ids.dtype != .int64) return error.ElementTypeMismatch;
        var out: ir.Shape = .{};
        for (data.shape.dims[0..axis]) |d| try pushDim(&out, d);
        for (ids.shape.slice()) |d| try pushDim(&out, d);
        for (data.shape.dims[axis + 1 .. data.shape.rank]) |d| try pushDim(&out, d);
        _ = try self.emit(n.outputs[0], .{ .dtype = data.dtype, .shape = out }, .{ .gather = .{ .axis = @intCast(axis) } }, &.{ x, indices });
    }

    fn scatterElements(self: *Builder, n: Node) !void {
        if (n.inputs.len != 3) return error.UnsupportedInputArity;
        try onlyAttrs(n, &.{ "axis", "reduction" });
        if (!eq(try sattr(n, "reduction", "none"), "add")) return error.UnsupportedScatterReduction;
        if ((self.model.opset(n.domain) orelse 16) < 16) return error.UnsupportedOpset;
        const x = try self.required(n, 0);
        var indices = try self.required(n, 1);
        const updates = try self.required(n, 2);
        const data = self.desc(x);
        const idx = self.desc(indices);
        const upd = self.desc(updates);
        if (data.dtype != upd.dtype) return error.ElementTypeMismatch;
        if (data.dtype != .float) return error.UnsupportedElementType;
        const axis = try axisIndex(try iattr(n, "axis", 0), data.shape.rank);
        if (idx.shape.rank != data.shape.rank or upd.shape.rank != data.shape.rank) return error.ShapeMismatch;
        for (0..data.shape.rank) |i| {
            if (!idx.shape.dims[i].eql(upd.shape.dims[i])) return error.ShapeMismatch;
            // Core scatter addresses rectangular updates with unchanged dense
            // non-axis dimensions. ONNX also allows smaller non-axis extents.
            if (i != axis and !idx.shape.dims[i].eql(data.shape.dims[i])) return error.UnsupportedScatterShape;
        }
        const width = data.shape.dims[axis];
        if (width == .static and width.static > std.math.maxInt(i32)) return error.UnsupportedScatterShape;
        for (data.shape.slice(), idx.shape.slice()) |base, update| {
            if ((base == .static and base.static == 0) or (update == .static and update.static == 0)) return error.UnsupportedScatterShape;
        }
        switch (idx.dtype) {
            .int32 => {},
            .int64 => {
                // No lossy casts of runtime indices. Convert only a literal
                // whose every value is representable, including negatives.
                const t = try self.foldOperand(n, 1);
                const count = try t.elementCount();
                if (count > 1 << 20) return error.ParameterLimitExceeded;
                const raw = try self.a.alloc(u8, @intCast(count * 4));
                var it = try t.typedData();
                for (0..@intCast(count)) |i| {
                    const value: i64 = if (t.raw_data != null) try t.integer(i) else @bitCast((try it.next()) orelse return error.TruncatedTensorData);
                    if (width == .static and (value < -@as(i64, @intCast(width.static)) or value >= @as(i64, @intCast(width.static)))) return error.InvalidScatterIndex;
                    std.mem.writeInt(i32, raw[4 * i ..][0..4], std.math.cast(i32, value) orelse return error.InvalidScatterIndex, .little);
                }
                if (t.raw_data == null and try it.next() != null) return error.InvalidTensorDataLength;
                indices = try self.addTensor("", .{ .dims = t.dims, .elem_type = .int32, .raw_data = raw, .proto = &.{} }, .constant);
            },
            else => return error.ElementTypeMismatch,
        }
        // IR input order follows ONNX: base, indices, updates.
        _ = try self.emit(n.outputs[0], data, .{ .scatter_add = .{ .axis = @intCast(axis), .shared_indices = false } }, &.{ x, indices, updates });
    }

    fn scalarLength(self: *Builder, n: Node, slot: usize) !u32 {
        const t = try self.foldOperand(n, slot);
        if (t.dims.len != 0 or (t.elem_type != .int64 and t.elem_type != .int32)) return error.InvalidStftParameter;
        const v = try t.integer(0);
        if (t.raw_data == null) {
            var it = try t.typedData();
            _ = try it.next();
            if (try it.next() != null) return error.InvalidTensorDataLength;
        }
        return positiveU32(v);
    }

    fn stft(self: *Builder, n: Node) !void {
        if (n.inputs.len < 2 or n.inputs.len > 4) return error.UnsupportedInputArity;
        if ((self.model.opset(n.domain) orelse 17) < 17) return error.UnsupportedOpset;
        try onlyAttrs(n, &.{"onesided"});
        const x = try self.required(n, 0);
        const info = self.desc(x);
        if (info.dtype != .float) return error.UnsupportedElementType;
        if (info.shape.rank != 3) return error.ShapeMismatch;
        const time = info.shape.dims[1];
        const components = info.shape.dims[2];
        if (time != .static or components != .static) return error.UnsupportedStftSignalShape;
        const onesided = try iattr(n, "onesided", 1);
        if (onesided != 0 and onesided != 1) return error.InvalidAttribute;
        if (components.static != (if (onesided == 1) @as(u64, 1) else 2)) return error.UnsupportedStftSignalShape;
        const hop = try self.scalarLength(n, 1);
        const window_tensor = if (self.operand(n, 2) != null) try self.foldOperand(n, 2) else null;
        if (window_tensor) |w| if (w.dims.len != 1 or w.elem_type != info.dtype) return error.InvalidStftParameter;
        const length = if (self.operand(n, 3) != null) try self.scalarLength(n, 3) else std.math.cast(u32, if (window_tensor) |w| w.dims[0] else time.static) orelse return error.InvalidStftParameter;
        if (length == 0 or length > time.static) return error.InvalidStftParameter;
        if (!ir.FftAttr.supportsLength(length)) return error.UnsupportedFftLength;
        var attr: ir.FftAttr = .{ .fft_len = length, .hop_length = hop, .real_input = onesided == 1 };
        if (window_tensor) |w| {
            if (w.dims[0] != length) return error.InvalidStftParameter;
            var rectangular = true;
            // Length-one transforms use a rectangular window; an all-zero
            // literal is not equivalent to that special case.
            var periodic_hann = length > 1;
            var it = try w.typedData();
            for (0..length) |i| {
                const weight = if (w.raw_data != null) @as(f32, @floatCast(try w.floating(i))) else @as(f32, @bitCast(@as(u32, @intCast((try it.next()) orelse return error.TruncatedTensorData))));
                const angle = 2 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(length));
                // Do not approximate other windows by a named kernel window.
                const hann64: f32 = @floatCast(0.5 - 0.5 * @cos(angle));
                const hann32: f32 = 0.5 - 0.5 * @cos(@as(f32, @floatCast(angle)));
                rectangular = rectangular and weight == 1;
                periodic_hann = periodic_hann and (weight == hann64 or weight == hann32);
            }
            if (w.raw_data == null and try it.next() != null) return error.InvalidTensorDataLength;
            if (!rectangular and !periodic_hann) return error.UnsupportedStftWindow;
            attr.window = if (rectangular) .none else .hann;
        }
        const frames = (time.static - length) / hop + 1;
        // Pass the full signal so the kernel has the correct batch stride;
        // only the prefix covered by complete frames is transformed.
        var out: ir.Shape = .{ .rank = 4 };
        out.dims[0] = info.shape.dims[0];
        out.dims[1] = .{ .static = frames };
        out.dims[2] = .{ .static = if (attr.real_input) length / 2 + 1 else length };
        out.dims[3] = .{ .static = 2 };
        _ = try self.emit(n.outputs[0], .{ .dtype = info.dtype, .shape = out }, .{ .fft = attr }, &.{x});
    }

    fn inputInts(self: Builder, n: Node, slot: usize, key: []const u8) !?Ints {
        if (self.operand(n, slot) != null) {
            const t = self.inputTensor(n, slot) orelse return null;
            return try tensorInts(t);
        }
        return intsAttr(n, key);
    }

    fn reshape(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        const x = try self.required(n, 0);
        var info = self.desc(x);
        if (eq(n.op_type, "Flatten")) {
            const raw_axis = try iattr(n, "axis", 1);
            const rank: i64 = info.shape.rank;
            const ax = if (raw_axis < 0) raw_axis + rank else raw_axis;
            if (ax < 0 or ax > rank) return error.InvalidAxis;
            info.shape = try flattenShape(self, info.shape, @intCast(ax));
        } else if (eq(n.op_type, "Reshape")) {
            if (try self.inputInts(n, 1, "shape")) |requested| {
                info.shape = try inferReshape(self, info.shape, requested.constSlice(), try iattr(n, "allowzero", 0) != 0);
            } else {
                if (self.operand(n, 1) == null) return error.MissingInput;
                const target_shape = self.desc(try self.required(n, 1)).shape;
                info.shape = if (target_shape.rank == 1 and target_shape.dims[0] == .static)
                    try self.unknownShape(target_shape.dims[0].static)
                else
                    try self.hintShape(n.outputs[0]);
                _ = try self.extended(source, 0, info, reshape_op);
                return;
            }
        } else if (eq(n.op_type, "Squeeze") or eq(n.op_type, "Unsqueeze")) {
            const unsqueeze = eq(n.op_type, "Unsqueeze");
            const axes = try self.inputInts(n, 1, "axes");
            if (axes == null and self.operand(n, 1) != null) {
                info.shape = try self.hintShape(n.outputs[0]);
                _ = try self.extended(source, 0, info, reshape_op);
                return;
            }
            var out: ir.Shape = .{};
            if (unsqueeze) {
                const selected = axes orelse return error.MissingInput;
                const rank = info.shape.rank + selected.len;
                if (rank > ir.max_rank) return error.RankTooLarge;
                const mask = try axesMask(selected.constSlice(), rank);
                var i: usize = 0;
                for (0..rank) |ax| {
                    if (mask[ax]) {
                        try pushDim(&out, .{ .static = 1 });
                    } else {
                        try pushDim(&out, info.shape.dims[i]);
                        i += 1;
                    }
                }
            } else if (axes) |selected| {
                const mask = try axesMask(selected.constSlice(), info.shape.rank);
                for (info.shape.slice(), 0..) |d, i| {
                    if (mask[i]) {
                        try sameDim(d, .{ .static = 1 });
                    } else try pushDim(&out, d);
                }
            } else {
                for (info.shape.slice()) |d| {
                    if (d == .symbolic) {
                        info.shape = try self.hintShape(n.outputs[0]);
                        _ = try self.extended(source, 0, info, reshape_op);
                        return;
                    }
                    if (!isOne(d)) try pushDim(&out, d);
                }
            }
            info.shape = out;
        }
        if (hasUnboundSymbol(info.shape, self.desc(x).shape)) {
            _ = try self.extended(source, 0, info, reshape_op);
        } else {
            _ = try self.emit(n.outputs[0], info, reshape_op, &.{x});
        }
    }

    fn unknownShape(self: *Builder, rank: u64) !ir.Shape {
        if (rank > ir.max_rank) return error.RankTooLarge;
        var out: ir.Shape = .{ .rank = @intCast(rank) };
        for (out.dims[0..out.rank]) |*d| d.* = try self.intern("");
        return out;
    }

    fn transpose(self: *Builder, n: Node) !void {
        const x = try self.required(n, 0);
        var info = self.desc(x);
        const original = info.shape;
        var view: ir.ViewAttr = .{ .kind = .transpose };
        if (try intsAttr(n, "perm")) |given| {
            if (given.len != original.rank) return error.ShapeMismatch;
            _ = try axesMask(given.constSlice(), original.rank);
            for (given.constSlice(), 0..) |v, i| {
                if (v < 0) return error.InvalidAxis;
                view.perm[i] = @intCast(v);
            }
        } else {
            for (0..original.rank) |i| view.perm[i] = @intCast(original.rank - 1 - i);
        }
        for (0..original.rank) |i| info.shape.dims[i] = original.dims[view.perm[i]];
        _ = try self.emit(n.outputs[0], info, .{ .pad_slice_reshape = view }, &.{x});
    }

    fn concat(self: *Builder, n: Node) !void {
        const first = try self.required(n, 0);
        var ty = self.desc(first);
        const axis = try axisIndex(try iattr(n, "axis", std.math.maxInt(i64)), ty.shape.rank);
        const op: ir.Op = .{ .pad_slice_reshape = .{ .kind = .concat, .axis = @intCast(axis) } };
        if (n.inputs.len <= ir.max_inputs) {
            const inputs = try self.compactInputs(n);
            if (inputs.len != n.inputs.len) return error.MissingInput;
            for (inputs.constSlice()[1..]) |id| ty = try self.concatInfo(ty, self.desc(id), axis);
            _ = try self.emit(n.outputs[0], ty, op, inputs.constSlice());
            return;
        }
        var acc = first;
        for (1..n.inputs.len) |i| {
            const next = try self.required(n, i);
            ty = try self.concatInfo(ty, self.desc(next), axis);
            acc = try self.emit(if (i + 1 == n.inputs.len) n.outputs[0] else "", ty, op, &.{ acc, next });
        }
    }

    fn concatInfo(self: *Builder, a: Info, b: Info, axis: usize) !Info {
        if (a.dtype != b.dtype) return error.ElementTypeMismatch;
        if (a.shape.rank != b.shape.rank) return error.ShapeMismatch;
        var out = a;
        for (a.shape.slice(), b.shape.slice(), 0..) |p, q, i| {
            if (i == axis) {
                out.shape.dims[i] = if (p == .static and q == .static) .{ .static = try std.math.add(u64, p.static, q.static) } else try self.intern("");
            } else {
                try sameDim(p, q);
                if (q == .static) out.shape.dims[i] = q;
            }
        }
        return out;
    }

    fn sliceOp(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        const x = try self.required(n, 0);
        var ty = self.desc(x);
        const starts = try self.inputInts(n, 1, "starts");
        const ends = try self.inputInts(n, 2, "ends");
        const axes = try self.inputInts(n, 3, "axes");
        const steps = try self.inputInts(n, 4, "steps");
        if (starts == null or ends == null or (axes == null and self.operand(n, 3) != null) or (steps == null and self.operand(n, 4) != null)) {
            ty.shape = try self.unknownShape(ty.shape.rank);
        } else {
            if (starts.?.len != ends.?.len or starts.?.len > ty.shape.rank) return error.ShapeMismatch;
            if (axes) |arr| if (arr.len != starts.?.len) return error.ShapeMismatch;
            if (steps) |arr| if (arr.len != starts.?.len) return error.ShapeMismatch;
            var seen: [ir.max_rank]bool = @splat(false);
            const Range = struct { first: i128, step: i64, size: u64, axis: usize };
            var ranges: SmallList(Range, ir.max_rank) = .{};
            var can_gather = true;
            const a = starts.?;
            const b = ends.?;
            for (a.constSlice(), b.constSlice(), 0..) |start, end, j| {
                const ax = if (axes) |arr| try axisIndex(arr.items[j], ty.shape.rank) else j;
                if (seen[ax]) return error.DuplicateAxis;
                seen[ax] = true;
                const step = if (steps) |arr| arr.items[j] else 1;
                if (step == 0) return error.InvalidSliceStep;
                const dim = ty.shape.dims[ax];
                if (dim == .static) {
                    const size = sliceLength(dim.static, start, end, step);
                    ty.shape.dims[ax] = .{ .static = size };
                    if (start == 0 and step == 1 and size == dim.static) continue;
                    if (dim.static > std.math.maxInt(i32) or size > 1 << 20) {
                        can_gather = false;
                    } else {
                        try ranges.append(.{ .first = sliceStart(dim.static, start, step), .step = step, .size = size, .axis = ax });
                    }
                } else if (start != 0 or end != std.math.maxInt(i64) or step != 1) {
                    ty.shape.dims[ax] = try self.intern("");
                    can_gather = false;
                }
            }
            if (can_gather) {
                var value = x;
                if (ranges.len == 0) _ = try self.emit(n.outputs[0], ty, reshape_op, &.{x});
                for (ranges.constSlice(), 0..) |range, j| {
                    const raw = try self.a.alloc(u8, @intCast(range.size * 4));
                    for (0..@intCast(range.size)) |k| {
                        const index = range.first + @as(i128, k) * range.step;
                        std.mem.writeInt(i32, raw[k * 4 ..][0..4], @intCast(index), .little);
                    }
                    const dims = try self.a.dupe(u64, &.{range.size});
                    const indices = try self.addTensor("", .{ .dims = dims, .elem_type = .int32, .raw_data = raw, .proto = &.{} }, .constant);
                    var info = self.desc(value);
                    info.shape.dims[range.axis] = .{ .static = range.size };
                    value = try self.emit(if (j + 1 == ranges.len) n.outputs[0] else "", info, .{ .gather = .{ .axis = @intCast(range.axis) } }, &.{ value, indices });
                }
                return;
            }
        }
        _ = try self.extended(source, 0, ty, .{ .pad_slice_reshape = .{ .kind = .slice } });
    }

    fn padOp(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        var ty = self.desc(try self.required(n, 0));
        const pads = try self.inputInts(n, 1, "pads");
        const axes = try self.inputInts(n, 3, "axes");
        if (pads == null or (axes == null and self.operand(n, 3) != null)) {
            ty.shape = try self.unknownShape(ty.shape.rank);
        } else {
            const p = pads.?;
            const num_axes = if (axes) |list| list.len else ty.shape.rank;
            if (p.len != 2 * num_axes) return error.ShapeMismatch;
            var seen: [ir.max_rank]bool = @splat(false);
            for (0..num_axes) |i| {
                const ax = if (axes) |arr| try axisIndex(arr.items[i], ty.shape.rank) else i;
                if (seen[ax]) return error.DuplicateAxis;
                seen[ax] = true;
                const delta = @as(i128, p.items[i]) + p.items[num_axes + i];
                if (delta == 0) continue;
                ty.shape.dims[ax] = switch (ty.shape.dims[ax]) {
                    .static => |d| .{ .static = std.math.cast(u64, @as(i128, d) + delta) orelse return error.InvalidDimension },
                    .symbolic => try self.intern(""),
                };
            }
        }
        _ = try self.extended(source, 0, ty, .{ .pad_slice_reshape = .{ .kind = .pad } });
    }

    fn resize(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        const x = try self.required(n, 0);
        const src = self.desc(x);
        const opset = self.model.opset(n.domain) orelse 13;
        const upsample = eq(n.op_type, "Upsample");
        const legacy = opset <= 10 or upsample;
        const scales_attr = upsample and opset < 9;
        if (!upsample and opset < 10) return error.UnsupportedOpset;
        if (n.inputs.len > @as(usize, if (scales_attr) 1 else if (legacy) 2 else 4)) return error.UnsupportedInputArity;
        if (legacy) {
            try onlyAttrs(n, if (scales_attr) &.{ "mode", "scales" } else &.{"mode"});
        } else {
            try onlyAttrs(n, &.{ "mode", "coordinate_transformation_mode", "nearest_mode", "axes", "antialias", "keep_aspect_ratio_policy", "exclude_outside", "cubic_coeff_a", "extrapolation_value" });
        }
        if (src.shape.rank != 4 and src.shape.rank != 5) return error.UnsupportedResizeShape;
        if (src.dtype != .float) return error.UnsupportedElementType;
        const mode = try sattr(n, "mode", "nearest");
        var view: ir.ViewAttr = .{ .kind = if (eq(mode, "nearest")) .upsample_nearest else if (eq(mode, "linear")) .upsample_linear else return error.UnsupportedResizeMode };
        const coordinates = try sattr(n, "coordinate_transformation_mode", if (legacy) "asymmetric" else "half_pixel");
        view.coordinate_mode = if (eq(coordinates, "asymmetric")) .asymmetric else if (eq(coordinates, "half_pixel")) .half_pixel else if (eq(coordinates, "align_corners")) .align_corners else return error.UnsupportedResizeMode;
        const rounding = try sattr(n, "nearest_mode", if (legacy) "floor" else "round_prefer_floor");
        view.nearest_mode = if (eq(rounding, "floor")) .floor else if (eq(rounding, "ceil")) .ceil else if (eq(rounding, "round_prefer_floor")) .round_prefer_floor else if (eq(rounding, "round_prefer_ceil")) .round_prefer_ceil else return error.UnsupportedResizeMode;
        if (try iattr(n, "antialias", 0) != 0 or try iattr(n, "exclude_outside", 0) != 0 or
            !eq(try sattr(n, "keep_aspect_ratio_policy", "stretch"), "stretch")) return error.UnsupportedResizeMode;
        if (opset < 18 and n.attribute("axes") != null) return error.UnsupportedOpset;
        const axes = try intsAttr(n, "axes");
        const count = if (axes) |arr| arr.len else src.shape.rank;
        const scales_slot: usize = if (legacy) 1 else 2;
        const scales: Floats = if (scales_attr) blk: {
            var it = (n.attribute("scales") orelse return error.MissingInput).floats();
            var out: Floats = .{};
            while (try it.nextFloat()) |v| try out.append(v);
            break :blk out;
        } else if (self.operand(n, scales_slot) != null) blk: {
            const t = try self.foldOperand(n, scales_slot);
            if (t.dims.len != 1 or t.elem_type != .float) return error.InvalidResizeParameters;
            break :blk try tensorFloats(t);
        } else .{};
        const sizes: Ints = if (self.operand(n, 3) != null) blk: {
            const t = try self.foldOperand(n, 3);
            if (t.dims.len != 1 or t.elem_type != .int64) return error.InvalidResizeParameters;
            break :blk try tensorInts(t);
        } else .{};
        // ROI does not participate in any supported coordinate transform.
        if (!legacy and self.inputTensor(n, 1) != null) _ = try self.foldOperand(n, 1);
        const use_sizes = sizes.len != 0;
        if (use_sizes == (scales.len != 0)) return error.InvalidResizeParameters;
        if (count == 0 or (if (use_sizes) sizes.len else scales.len) != count) return error.ShapeMismatch;
        var ty = src;
        var seen: [ir.max_rank]bool = @splat(false);
        for (0..count) |j| {
            const ax = if (axes) |arr| try axisIndex(arr.items[j], src.shape.rank) else j;
            if (seen[ax]) return error.DuplicateAxis;
            seen[ax] = true;
            const dim = src.shape.dims[ax];
            if (!use_sizes and ax < 2) {
                if (scales.items[j] != 1) return error.UnsupportedResizeShape;
                continue;
            }
            const size = if (use_sizes) std.math.cast(u64, sizes.items[j]) orelse return error.InvalidDimension else blk: {
                const scale = scales.items[j];
                if (!std.math.isFinite(scale) or scale <= 0) return error.InvalidResizeParameters;
                if (dim != .static) return error.UnsupportedResizeShape;
                const target = @as(f64, @floatFromInt(dim.static)) * scale;
                if (!std.math.isFinite(target) or target < 1 or target > 1 << 22) return error.InvalidDimension;
                // The IR reconstructs scales from shapes, and has no field
                // for a fractional target extent. Only align_corners ignores
                // the declared scale after rounding the output extent.
                if (view.coordinate_mode != .align_corners and target != @floor(target)) return error.UnsupportedResizeScale;
                break :blk @as(u64, @intFromFloat(target));
            };
            if (size == 0 or size > 1 << 22) return error.InvalidDimension;
            if (ax < 2 and (dim != .static or dim.static != size)) return error.UnsupportedResizeShape;
            ty.shape.dims[ax] = .{ .static = size };
        }
        var uniform: ?u16 = null;
        var same_factor = true;
        for (src.shape.slice()[2..], ty.shape.slice()[2..]) |input, output| {
            if (input != .static or input.static == 0 or input.static > 1 << 22) return error.UnsupportedResizeShape;
            if (output.static % input.static != 0) {
                same_factor = false;
                continue;
            }
            const factor = std.math.cast(u16, output.static / input.static) orelse {
                same_factor = false;
                continue;
            };
            if (uniform) |prior| same_factor = same_factor and prior == factor else uniform = factor;
        }
        if (same_factor) view.scale_factor = uniform orelse 1;
        _ = try self.emit(n.outputs[0], ty, .{ .pad_slice_reshape = view }, &.{x});
    }

    fn shapeOf(self: *Builder, source: usize) !void {
        const n = self.model.graph.nodes[source];
        const shape_ = self.desc(try self.required(n, 0)).shape;
        if (eq(n.op_type, "Size")) {
            if (shape_.staticElems()) |count| return self.integerConstant(n.outputs[0], &.{}, &.{std.math.cast(i64, count) orelse return error.IntegerOverflow});
            _ = try self.extended(source, 0, .{ .dtype = .int64, .shape = .{} }, extension_marker);
            return;
        }
        const rank: i64 = shape_.rank;
        const start = try iattr(n, "start", 0);
        const end = try iattr(n, "end", rank);
        const first = std.math.clamp(if (start < 0) start + rank else start, 0, rank);
        const last = @max(first, std.math.clamp(if (end < 0) end + rank else end, 0, rank));
        var dims: Ints = .{};
        for (shape_.dims[@intCast(first)..@intCast(last)]) |d| {
            if (d != .static) {
                _ = try self.extended(source, 0, .{ .dtype = .int64, .shape = ir.Shape.fromStatic(&.{@intCast(last - first)}) }, extension_marker);
                return;
            }
            try dims.append(std.math.cast(i64, d.static) orelse return error.IntegerOverflow);
        }
        try self.integerConstant(n.outputs[0], &.{dims.len}, dims.constSlice());
    }
};

fn onlyAttrs(node: Node, accepted: []const []const u8) !void {
    for (node.attributes, 0..) |attr, i| {
        for (node.attributes[0..i]) |earlier| if (eq(earlier.name, attr.name)) return error.InvalidAttribute;
        for (accepted) |key| {
            if (eq(attr.name, key)) break;
        } else return error.UnsupportedAttribute;
    }
}

fn iattr(node: Node, key: []const u8, default: i64) !i64 {
    const at = node.attribute(key) orelse return default;
    return at.integer orelse error.InvalidAttribute;
}

fn fattr(node: Node, key: []const u8, default: f32) !f32 {
    const at = node.attribute(key) orelse return default;
    return at.float orelse error.InvalidAttribute;
}

fn normEpsilon(node: Node) !f32 {
    const epsilon = try fattr(node, "epsilon", 0.00001);
    if (!std.math.isFinite(epsilon) or epsilon < 0) return error.InvalidAttribute;
    return epsilon;
}

fn sattr(node: Node, key: []const u8, default: []const u8) ![]const u8 {
    const at = node.attribute(key) orelse return default;
    return at.string orelse error.InvalidAttribute;
}

fn intsAttr(node: Node, key: []const u8) !?Ints {
    const at = node.attribute(key) orelse return null;
    var it = at.ints();
    var vals: Ints = .{};
    while (try it.nextInt()) |v| try vals.append(v);
    return vals;
}

fn tensorInts(t: Tensor) !Ints {
    const count = try t.elementCount();
    if (count > ir.max_rank * 2) return error.ShapeParameterTooLong;
    var vals: Ints = .{};
    for (0..@intCast(count)) |i| try vals.append(try t.integer(i));
    return vals;
}

fn tensorFloats(t: Tensor) !Floats {
    const count = try t.elementCount();
    if (count > ir.max_rank * 2) return error.ShapeParameterTooLong;
    var vals: Floats = .{};
    for (0..@intCast(count)) |i| try vals.append(try t.floating(i));
    return vals;
}

fn axisIndex(given: i64, rank: usize) !usize {
    const r: i64 = @intCast(rank);
    const axis = if (given < 0) given + r else given;
    if (axis < 0 or axis >= r) return error.InvalidAxis;
    return @intCast(axis);
}

fn sameDim(a: ir.Dim, b: ir.Dim) !void {
    if (a == .static and b == .static and a.static != b.static) return error.ShapeMismatch;
}

fn isOne(dim: ir.Dim) bool {
    return dim == .static and dim.static == 1;
}

fn mulDims(b: *Builder, dims: []const ir.Dim) !ir.Dim {
    var count: u64 = 1;
    var symbol: ?ir.Dim = null;
    var n_symbols: usize = 0;
    for (dims) |d| switch (d) {
        .static => |v| {
            if (v == 0) return .{ .static = 0 };
            count = try std.math.mul(u64, count, v);
        },
        .symbolic => {
            symbol = d;
            n_symbols += 1;
        },
    };
    return switch (n_symbols) {
        0 => .{ .static = count },
        1 => if (count == 1) symbol.? else try b.intern(""),
        else => b.intern(""),
    };
}

fn broadcast(b: *Builder, a: ir.Shape, c: ir.Shape) !ir.Shape {
    var out: ir.Shape = .{ .rank = @max(a.rank, c.rank) };
    for (0..out.rank) |offset| {
        const da: ir.Dim = if (offset < a.rank) a.dims[a.rank - 1 - offset] else .{ .static = 1 };
        const dc: ir.Dim = if (offset < c.rank) c.dims[c.rank - 1 - offset] else .{ .static = 1 };
        out.dims[out.rank - 1 - offset] = if (ir.Dim.eql(da, dc) or isOne(dc)) da else if (isOne(da)) dc else blk: {
            try sameDim(da, dc);
            break :blk if (da == .static) da else if (dc == .static) dc else try b.intern("");
        };
    }
    return out;
}

fn pushDim(s: *ir.Shape, d: ir.Dim) !void {
    if (s.rank == ir.max_rank) return error.RankTooLarge;
    s.dims[s.rank] = d;
    s.rank += 1;
}

fn zeroPointIsZero(t: Tensor) !bool {
    if (t.raw_data) |raw| return std.mem.allEqual(u8, raw, 0);
    const count = try t.elementCount();
    var it = try t.typedData();
    var found: u64 = 0;
    while (try it.next()) |bits| {
        if (bits != 0) return false;
        found += 1;
    }
    if (found != count) return error.InvalidTensorDataLength;
    return true;
}

fn isF32Computable(t: ElementType) bool {
    return t == .float or t == .float16 or t == .bfloat16;
}

fn hasUnboundSymbol(out: ir.Shape, src: ir.Shape) bool {
    outer: for (out.slice()) |d| {
        if (d == .static) continue;
        for (src.slice()) |s| if (ir.Dim.eql(s, d)) continue :outer;
        return true;
    }
    return false;
}

fn swap2(shape_: ir.Shape) ir.Shape {
    var s = shape_;
    std.mem.swap(ir.Dim, &s.dims[0], &s.dims[1]);
    return s;
}

fn checkUnidirectionalBroadcast(src: ir.Shape, dst: ir.Shape) !void {
    if (src.rank > dst.rank) return error.ShapeMismatch;
    for (src.slice(), 0..) |d, i| if (!isOne(d)) try sameDim(d, dst.dims[dst.rank - src.rank + i]);
}

fn matmulShape(b: *Builder, lhs: ir.Shape, rhs: ir.Shape) !ir.Shape {
    if (lhs.rank == 0 or rhs.rank == 0) return error.ShapeMismatch;
    const left_vec = lhs.rank == 1;
    const right_vec = rhs.rank == 1;
    try sameDim(lhs.dims[lhs.rank - 1], rhs.dims[if (right_vec) 0 else rhs.rank - 2]);
    var left_batch = lhs;
    var right_batch = rhs;
    left_batch.rank -|= 2;
    right_batch.rank -|= 2;
    var out = try broadcast(b, left_batch, right_batch);
    if (!left_vec) try pushDim(&out, lhs.dims[lhs.rank - 2]);
    if (!right_vec) try pushDim(&out, rhs.dims[rhs.rank - 1]);
    return out;
}

fn flattenShape(b: *Builder, src: ir.Shape, axis: usize) !ir.Shape {
    var out: ir.Shape = .{ .rank = 2 };
    out.dims[0] = try mulDims(b, src.dims[0..axis]);
    out.dims[1] = try mulDims(b, src.dims[axis..src.rank]);
    return out;
}

fn inferReshape(b: *Builder, src: ir.Shape, requested: []const i64, allow_zero: bool) !ir.Shape {
    if (requested.len > ir.max_rank) return error.RankTooLarge;
    var out: ir.Shape = .{ .rank = @intCast(requested.len) };
    var infer: ?usize = null;
    var copied: [ir.max_rank]bool = @splat(false);
    var fixed: u64 = 1;
    for (requested, 0..) |d, i| {
        switch (d) {
            -1 => {
                if (infer != null) return error.InvalidReshape;
                infer = i;
            },
            0 => {
                if (allow_zero) {
                    fixed = 0;
                    out.dims[i] = .{ .static = 0 };
                } else {
                    if (i >= src.rank) return error.InvalidReshape;
                    copied[i] = true;
                    if (src.dims[i] == .static and src.dims[i].static == 0 and std.mem.indexOfScalar(i64, requested, -1) != null) return error.InvalidReshape;
                    out.dims[i] = src.dims[i];
                }
            },
            else => {
                const sz = std.math.cast(u64, d) orelse return error.InvalidReshape;
                fixed = try std.math.mul(u64, fixed, sz);
                out.dims[i] = .{ .static = sz };
            },
        }
    }
    var remain: ir.Shape = .{};
    for (src.slice(), 0..) |d, i| if (!copied[i]) try pushDim(&remain, d);
    const count = try mulDims(b, remain.slice());
    if (infer) |idx| {
        if (fixed == 0) return error.InvalidReshape;
        out.dims[idx] = if (count == .static) blk: {
            if (count.static % fixed != 0) return error.InvalidReshape;
            break :blk .{ .static = count.static / fixed };
        } else if (fixed == 1) count else try b.intern("");
    } else if (count == .static and fixed != count.static) return error.InvalidReshape;
    return out;
}

fn axesMask(axes: []const i64, rank: usize) ![ir.max_rank]bool {
    var mask: [ir.max_rank]bool = @splat(false);
    for (axes) |ax| {
        const i = try axisIndex(ax, rank);
        if (mask[i]) return error.DuplicateAxis;
        mask[i] = true;
    }
    return mask;
}

fn sliceStart(size: u64, start: i64, step: i64) i128 {
    if (size == 0) return 0;
    const dim: i128 = size;
    const raw: i128 = if (start < 0) dim + start else start;
    return std.math.clamp(raw, 0, if (step > 0) dim else dim - 1);
}

fn sliceLength(size: u64, start: i64, end: i64, step: i64) u64 {
    if (size == 0) return 0;
    const dim: i128 = size;
    const a = sliceStart(size, start, step);
    const raw_end: i128 = if (end < 0) dim + end else end;
    if (step > 0) {
        const z = std.math.clamp(raw_end, 0, dim);
        const stride: i128 = step;
        return @intCast(@divFloor(@max(@as(i128, 0), z - a) + stride - 1, stride));
    }
    const z = std.math.clamp(raw_end, -1, dim - 1);
    const stride = -@as(i128, step);
    return @intCast(@divFloor(@max(@as(i128, 0), a - z) + stride - 1, stride));
}

const Window = struct { conv: ir.ConvAttr, kernel: [3]u64, shape: ir.Shape, needs_extension: bool };

fn window(b: *Builder, node: Node, x: ir.Shape, weights: ?ir.Shape, ceil: bool, transposed: bool) !Window {
    if (x.rank < 3 or x.rank > 5) return error.ShapeMismatch;
    if (weights) |w| if (w.rank != x.rank) return error.ShapeMismatch;
    const spatial = x.rank - 2;
    const kernel = try intsAttr(node, "kernel_shape");
    const strides = try intsAttr(node, "strides");
    const dilations = try intsAttr(node, "dilations");
    const output_shape = if (transposed) try intsAttr(node, "output_shape") else null;
    const output_padding = if (transposed) try intsAttr(node, "output_padding") else null;
    // When output_shape is supplied ONNX ignores explicit pads entirely.
    const pads = if (output_shape == null) try intsAttr(node, "pads") else null;
    for ([_]?Ints{ kernel, strides, dilations, output_shape, output_padding }) |list| if (list) |p| {
        if (p.len != spatial) return error.ShapeMismatch;
    };
    if (pads) |p| if (p.len != spatial * 2) return error.ShapeMismatch;
    if (weights == null and kernel == null) return error.MissingKernelShape;
    var conv: ir.ConvAttr = .{
        .spatial_rank = spatial,
        .groups = try positiveU32(try iattr(node, "group", 1)),
        .transposed = transposed,
    };
    var out = x;
    if (weights) |w| {
        const c = x.dims[1];
        const w0 = w.dims[0];
        const w1 = w.dims[1];
        if (c == .static and (c.static == 0 or c.static % conv.groups != 0)) return error.ShapeMismatch;
        if (w0 == .static and (w0.static == 0 or w0.static % conv.groups != 0)) return error.ShapeMismatch;
        if (w1 == .static and w1.static == 0) return error.ShapeMismatch;
        if (transposed) {
            try sameDim(c, w0);
            out.dims[1] = if (w1 == .static)
                .{ .static = try std.math.mul(u64, w1.static, conv.groups) }
            else if (conv.groups == 1) w1 else try b.intern("");
        } else {
            out.dims[1] = w0;
            if (w1 == .static) try sameDim(c, .{ .static = try std.math.mul(u64, w1.static, conv.groups) });
        }
    }
    const auto_pad = try sattr(node, "auto_pad", "NOTSET");
    const same_upper = eq(auto_pad, "SAME_UPPER");
    const same_lower = eq(auto_pad, "SAME_LOWER");
    const valid = eq(auto_pad, "VALID");
    if (!same_upper and !same_lower and !valid and !eq(auto_pad, "NOTSET")) return error.InvalidAutoPad;
    if (pads != null and (valid or same_upper or same_lower)) return error.InvalidAutoPad;
    var ext = false;
    var kernel_dims: [3]u64 = @splat(1);
    for (0..spatial) |i| {
        const d = x.dims[2 + i];
        if (weights != null and d == .static and d.static == 0) return error.InvalidDimension;
        const width: u64 = if (kernel) |k| try positiveU32(k.items[i]) else blk: {
            const kd = weights.?.dims[i + 2];
            if (kd != .static or kd.static == 0) return error.DynamicKernelShape;
            break :blk kd.static;
        };
        kernel_dims[i] = width;
        if (weights) |w| try sameDim(w.dims[i + 2], .{ .static = width });
        const stride = if (strides) |s| try positiveU32(s.items[i]) else 1;
        const dilation = if (dilations) |di| try positiveU32(di.items[i]) else 1;
        const effective: i128 = (@as(i128, width) - 1) * dilation + 1;
        var p0: u32 = if (pads) |p| std.math.cast(u32, p.items[i]) orelse return error.InvalidPadding else 0;
        var p1: u32 = if (pads) |p| std.math.cast(u32, p.items[i + spatial]) orelse return error.InvalidPadding else 0;
        conv.strides[i] = stride;
        conv.dilations[i] = dilation;
        if (transposed) {
            const extra = if (output_padding) |p| std.math.cast(u32, p.items[i]) orelse return error.InvalidPadding else 0;
            if (extra >= @max(stride, dilation)) return error.InvalidPadding;
            conv.output_padding[i] = extra;
            const tail = effective + extra;
            if (output_shape != null or same_upper or same_lower) {
                // SAME produces input * stride. When output_shape is explicit,
                // any mode other than SAME_UPPER puts an odd pad at the start.
                const total = if (output_shape) |target| blk: {
                    const size = std.math.cast(u64, target.items[i]) orelse return error.InvalidDimension;
                    if (size == 0) return error.InvalidDimension;
                    if (d != .static) return error.DynamicConvTransposeOutputShape;
                    out.dims[i + 2] = .{ .static = size };
                    break :blk @as(i128, stride) * (d.static - 1) + tail - size;
                } else blk: {
                    if (d == .static) {
                        out.dims[i + 2] = .{ .static = try std.math.mul(u64, d.static, stride) };
                    } else if (stride != 1) {
                        out.dims[i + 2] = try b.intern("");
                    }
                    break :blk tail - stride;
                };
                // Negative padding (extending the implicit output) is not
                // representable in ConvAttr; do not silently clamp it.
                if (total < 0) return error.InvalidPadding;
                const low = @divFloor(total, 2);
                p0 = std.math.cast(u32, if (same_upper) low else total - low) orelse return error.InvalidPadding;
                p1 = std.math.cast(u32, total - p0) orelse return error.InvalidPadding;
            } else if (d == .static) {
                const size = @as(i128, stride) * (d.static - 1) + tail - p0 - p1;
                if (size <= 0) return error.InvalidDimension;
                out.dims[i + 2] = .{ .static = std.math.cast(u64, size) orelse return error.InvalidDimension };
            } else if (stride != 1 or tail != @as(i128, p0) + p1 + 1) {
                out.dims[i + 2] = try b.intern("");
            }
        } else if (same_upper or same_lower) {
            var total: i128 = 0;
            if (d == .static) {
                const dim: i128 = d.static;
                const size = @divFloor(dim + stride - 1, stride);
                out.dims[i + 2] = .{ .static = @intCast(size) };
                if (size > 0) total = @max(0, (size - 1) * stride + effective - dim);
            } else if (stride == 1) {
                total = effective - 1;
            } else {
                ext = true;
                out.dims[i + 2] = try b.intern("");
            }
            const head = @divFloor(total + @as(i128, @intFromBool(same_lower)), 2);
            p0 = std.math.cast(u32, head) orelse return error.InvalidPadding;
            p1 = std.math.cast(u32, total - head) orelse return error.InvalidPadding;
        } else if (d == .static) {
            const input: i128 = d.static;
            const numerator = input + p0 + p1 - effective;
            var size = @divFloor(numerator + (if (ceil) @as(i128, stride) - 1 else 0), stride) + 1;
            if (ceil and size > 0 and (size - 1) * stride >= input + p0) size -= 1;
            if (weights != null and size <= 0) return error.InvalidDimension;
            out.dims[i + 2] = .{ .static = std.math.cast(u64, @max(0, size)) orelse return error.InvalidDimension };
        } else if (stride != 1 or @as(i128, p0) + p1 != effective - 1 or ceil) {
            out.dims[i + 2] = try b.intern("");
        }
        conv.pads[i] = p0;
        conv.pads[3 + i] = p1;
    }
    return .{ .conv = conv, .kernel = kernel_dims, .shape = out, .needs_extension = ext };
}

fn positiveU32(n: i64) !u32 {
    if (n <= 0) return error.InvalidAttribute;
    return std.math.cast(u32, n) orelse error.InvalidAttribute;
}

const extension_marker: ir.Op = .{ .barrier_sync = .{} };
const reshape_op: ir.Op = .{ .pad_slice_reshape = .{ .kind = .reshape } };

// Tests use local wire fixtures and optional caller-supplied read-only real models.
const testing = std.testing;

fn testMessage(comptime field: u8, comptime data: []const u8) []const u8 {
    comptime std.debug.assert(field > 0 and field < 16 and data.len < 128);
    return &[_]u8{ field << 3 | 2, data.len } ++ data;
}

fn testValue(comptime field: u8, comptime name: []const u8, comptime shape_proto: []const u8) []const u8 {
    return testTypedValue(field, name, 1, shape_proto);
}

fn testTypedValue(comptime field: u8, comptime name: []const u8, comptime dt: u8, comptime shape_proto: []const u8) []const u8 {
    return testMessage(field, testMessage(1, name) ++ testMessage(2, testMessage(1, &[_]u8{ 8, dt } ++ testMessage(2, shape_proto))));
}

test "ONNX rejects invalid wire, missing producers, and cyclic graphs" {
    try testing.expectError(error.TruncatedProtobuf, parse(testing.allocator, "\x3a\x04\x00"));
    try testing.expectError(error.InvalidVarint, parse(testing.allocator, "\x08\x80\x80\x80\x80\x80\x80\x80\x80\x80\x02"));
    const producer = comptime testMessage(1, testMessage(1, "a") ++ testMessage(2, "b") ++ testMessage(4, "Relu"));
    const consumer = comptime testMessage(1, testMessage(1, "b") ++ testMessage(2, "a") ++ testMessage(4, "Sigmoid"));
    try testing.expectError(error.UnknownValueReference, lower(testing.allocator, comptime testMessage(7, producer)));
    try testing.expectError(error.GraphCycle, lower(testing.allocator, comptime testMessage(7, consumer ++ producer)));
}

test "ONNX lowers unsorted nodes in producer order" {
    const dim = comptime testMessage(1, "\x08\x04");
    const input = comptime testValue(11, "x", dim);
    const output = comptime testValue(12, "y", dim);
    const producer = comptime testMessage(1, testMessage(1, "x") ++ testMessage(2, "a") ++ testMessage(4, "Relu"));
    const consumer = comptime testMessage(1, testMessage(1, "a") ++ testMessage(2, "y") ++ testMessage(4, "Sigmoid"));
    var result = try lower(testing.allocator, comptime testMessage(7, consumer ++ producer ++ input ++ output));
    defer result.deinit();
    const graph = try result.nativeGraph();
    try testing.expectEqual(@as(usize, 2), graph.nodes.items.len);
    try testing.expectEqual(ir.UnaryKind.relu, graph.nodes.items[0].op.unary);
    try testing.expectEqual(ir.UnaryKind.sigmoid, graph.nodes.items[1].op.unary);
    try testing.expectEqual(graph.nodes.items[0].output, graph.nodes.items[1].inputs[0]);
}

test "ONNX dilated MaxPool excludes pad samples from its maxima" {
    const dim_one = comptime testMessage(1, "\x08\x01");
    const input = comptime testValue(11, "x", dim_one ++ dim_one ++ testMessage(1, "\x08\x05"));
    const output = comptime testValue(12, "y", dim_one ++ dim_one ++ testMessage(1, "\x08\x03"));
    const op = comptime testMessage(1, testMessage(1, "x") ++ testMessage(2, "y") ++ testMessage(4, "MaxPool") ++
        testMessage(5, testMessage(1, "kernel_shape") ++ "\x40\x03") ++
        testMessage(5, testMessage(1, "pads") ++ "\x42\x02\x02\x02") ++
        testMessage(5, testMessage(1, "strides") ++ "\x40\x02") ++
        testMessage(5, testMessage(1, "dilations") ++ "\x40\x02"));
    var result = try lower(testing.allocator, comptime testMessage(7, input ++ op ++ output));
    defer result.deinit();
    const graph = try result.nativeGraph();
    try testing.expectEqual(@as(usize, 2), graph.nodes.items.len);
    const indices = result.values[graph.nodes.items[0].inputs[1]].tensor orelse return error.MissingTensorData;
    try testing.expectEqualSlices(u64, &.{ 3, 3 }, indices.dims);
    for ([_]i64{ 0, 0, 2, 0, 2, 4, 2, 4, 2 }, 0..) |index, i| try testing.expectEqual(index, try indices.integer(i));
    try testing.expectEqualDeep(ir.Shape.fromStatic(&.{ 1, 1, 3 }), graph.values.items[graph.graph_outputs.items[0]].shape);
}

test "ONNX dequantizes narrow integers natively and retains QuantizeLinear rounding" {
    const dim = comptime testMessage(1, "\x08\x02");
    const scale = comptime testMessage(5, "\x10\x01" ++ testMessage(8, "s") ++ testMessage(9, "\x00\x00\x00\x3f"));
    const zero = comptime testMessage(5, "\x10\x02" ++ testMessage(8, "z") ++ testMessage(9, "\x80"));
    const inputs_outputs = comptime testMessage(1, "x") ++ testMessage(1, "s") ++ testMessage(1, "z") ++ testMessage(2, "y");
    const dequant = comptime testMessage(1, inputs_outputs ++ testMessage(4, "DequantizeLinear"));
    const quant = comptime testMessage(1, inputs_outputs ++ testMessage(4, "QuantizeLinear"));
    var dequantized = try lower(testing.allocator, comptime testMessage(7, dequant ++ scale ++ zero ++ testTypedValue(11, "x", 2, dim) ++ testValue(12, "y", dim)));
    defer dequantized.deinit();
    const graph = try dequantized.nativeGraph();
    try testing.expectEqual(@as(usize, 5), graph.nodes.items.len);
    try testing.expectEqual(ir.BinaryKind.sub, graph.nodes.items[2].op.binary);
    try testing.expectEqual(ir.BinaryKind.mul, graph.nodes.items[4].op.binary);
    try testing.expectEqual(ir.DType.f32, graph.values.items[graph.graph_outputs.items[0]].dtype);

    var quantized = try lower(testing.allocator, comptime testMessage(7, quant ++ scale ++ zero ++ testValue(11, "x", dim) ++ testTypedValue(12, "y", 2, dim)));
    defer quantized.deinit();
    try testing.expectError(error.RequiresOnnxExtensions, quantized.nativeGraph());
    try testing.expectEqual(@as(usize, 1), quantized.extensions.len);
    try testing.expectEqual(ir.DType.u8, quantized.graph.values.items[quantized.graph.graph_outputs.items[0]].dtype);
}

fn proveLiveAsset(env: []const u8, quantized: bool, expected_source: usize, expected_ir: usize, expected_values: usize) !void {
    const a = testing.allocator;
    const path = testing.environ.getAlloc(a, env) catch |err| switch (err) {
        error.EnvironmentVariableMissing => return error.SkipZigTest,
        else => return err,
    };
    defer a.free(path);
    const file = try std.Io.Dir.cwd().openFile(testing.io, path, .{});
    defer file.close(testing.io);
    var mapping = try file.createMemoryMap(testing.io, .{
        .len = std.math.cast(usize, try file.length(testing.io)) orelse return error.ModelTooLarge,
        .protection = .{ .read = true, .write = false },
    });
    defer mapping.destroy(testing.io);

    var inspection = try inspect(a, mapping.memory);
    defer inspection.deinit();
    try testing.expectEqual(expected_source, inspection.node_count);
    try testing.expectEqual(@as(usize, 53), inspection.count(if (quantized) "ConvInteger" else "Conv"));

    var generic = try lower(a, mapping.memory);
    defer generic.deinit();
    const input = generic.graph.values.items[generic.graph.graph_inputs.items[0]].shape;
    const output = generic.graph.values.items[generic.graph.graph_outputs.items[0]].shape;
    try testing.expectEqualStrings("batch_size", generic.symbols[input.dims[0].symbolic]);
    try testing.expectEqualStrings("num_channels", generic.symbols[input.dims[1].symbolic]);
    try testing.expectEqualStrings("height", generic.symbols[input.dims[2].symbolic]);
    try testing.expectEqualStrings("width", generic.symbols[input.dims[3].symbolic]);
    try testing.expectEqual(input.dims[0], output.dims[0]);
    try testing.expectEqual(ir.Dim{ .static = 1000 }, output.dims[1]);

    var concrete = try lowerWithOptions(a, mapping.memory, .{
        .input_shapes = &.{.{ .name = "pixel_values", .dims = &.{ 1, 3, 224, 224 } }},
    });
    defer concrete.deinit();
    try testing.expectEqual(expected_ir, concrete.graph.nodes.items.len);
    try testing.expectEqual(expected_values, concrete.graph.values.items.len);
    try testing.expectEqual(@as(usize, if (quantized) 150 else 0), concrete.extensions.len);
    if (quantized) {
        try testing.expectError(error.RequiresOnnxExtensions, concrete.nativeGraph());
        const dtypes = [_]ElementType{ .uint8, .float, .uint8 };
        for (concrete.extensions) |ext| {
            const source = concrete.model.graph.nodes[ext.source_node];
            try testing.expectEqualStrings("DynamicQuantizeLinear", source.op_type);
            const value = concrete.graph.nodes.items[ext.ir_node].output;
            const binding = concrete.values[value];
            try testing.expectEqualStrings(source.outputs[ext.output_index], binding.name);
            try testing.expectEqual(dtypes[ext.output_index], binding.elem_type);
            if (ext.output_index > 0) try testing.expectEqual(@as(u8, 0), concrete.graph.values.items[value].shape.rank);
        }
    } else _ = try concrete.nativeGraph();

    const stages = [_]struct { op: []const u8, dims: []const u64 }{
        .{ .op = if (quantized) "ConvInteger" else "Conv", .dims = &.{ 1, 64, 112, 112 } },
        .{ .op = "MaxPool", .dims = &.{ 1, 64, 56, 56 } },
        .{ .op = "GlobalAveragePool", .dims = &.{ 1, 2048, 1, 1 } },
        .{ .op = "Flatten", .dims = &.{ 1, 2048 } },
    };
    for (stages) |stage| {
        const name = for (concrete.model.graph.nodes) |node| {
            if (eq(node.op_type, stage.op)) break node.outputs[0];
        } else return error.MissingOperator;
        const id = concrete.valueId(name) orelse return error.MissingValueName;
        try testing.expectEqualDeep(ir.Shape.fromStatic(stage.dims), concrete.graph.values.items[id].shape);
    }
}

test "ONNX ResNet FP32 native IR and symbolic shape proof" {
    try proveLiveAsset("ZORD_ONNX_FP32", false, 122, 127, 239);
}

test "ONNX ResNet FP16 native IR and symbolic shape proof" {
    try proveLiveAsset("ZORD_ONNX_FP16", false, 124, 131, 243);
}

test "ONNX ResNet INT8 extension and symbolic shape proof" {
    try proveLiveAsset("ZORD_ONNX_INT8", true, 441, 762, 1035);
}
