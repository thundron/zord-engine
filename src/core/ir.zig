//! Freestanding Core ZordIR (~22 universal tensor primitives + composable epilogues).
//! Zero OS imports, zero libc, zero model-architecture names, zero GPU SKU strings.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const NodeId = u32;
pub const ValueId = u32;
pub const invalid_id: u32 = std.math.maxInt(u32);
pub const max_rank: usize = 6;
pub const max_inputs: usize = 8;
pub const max_epilogue_ops: usize = 8;

pub const DType = enum(u8) {
    f32,
    f16,
    bf16,
    f8_e4m3,
    f8_e5m2,
    f4_e2m1,
    i32,
    u32,
    i16,
    u16,
    i8,
    u8,
    bool_,
    /// Quantized packed payload described by TensorDesc.codec_id.
    packed_quant,

    pub fn byteSize(self: DType) ?usize {
        return switch (self) {
            .f32, .i32, .u32 => 4,
            .f16, .bf16, .i16, .u16 => 2,
            .f8_e4m3, .f8_e5m2, .i8, .u8, .bool_ => 1,
            .f4_e2m1, .packed_quant => null,
        };
    }

    pub fn isFloat(self: DType) bool {
        return switch (self) {
            .f32, .f16, .bf16, .f8_e4m3, .f8_e5m2, .f4_e2m1 => true,
            else => false,
        };
    }
};

pub const Dim = union(enum) {
    static: u64,
    /// Named symbolic dimension index (e.g. batch=0, seq=1, kv_len=2).
    symbolic: u16,

    pub fn eql(a: Dim, b: Dim) bool {
        return switch (a) {
            .static => |va| switch (b) {
                .static => |vb| va == vb,
                .symbolic => false,
            },
            .symbolic => |sa| switch (b) {
                .static => false,
                .symbolic => |sb| sa == sb,
            },
        };
    }
};

pub const Shape = struct {
    rank: u8 = 0,
    dims: [max_rank]Dim = @splat(.{ .static = 1 }),

    pub fn fromStatic(static_dims: []const u64) Shape {
        std.debug.assert(static_dims.len <= max_rank);
        var s: Shape = .{ .rank = @intCast(static_dims.len) };
        for (static_dims, 0..) |d, i| s.dims[i] = .{ .static = d };
        return s;
    }

    pub fn staticElems(self: Shape) ?u64 {
        var total: u64 = 1;
        for (self.dims[0..self.rank]) |d| {
            switch (d) {
                .static => |v| total = std.math.mul(u64, total, v) catch return null,
                .symbolic => return null,
            }
        }
        return total;
    }

    pub fn slice(self: *const Shape) []const Dim {
        return self.dims[0..self.rank];
    }
};

pub const UnaryKind = enum(u8) {
    neg,
    abs,
    exp,
    log,
    sqrt,
    rsqrt,
    sin,
    cos,
    tanh,
    sigmoid,
    silu,
    gelu,
    relu,
    erf,
    softplus,
    cast,
};

pub const BinaryKind = enum(u8) {
    add,
    sub,
    mul,
    div,
    max,
    min,
    pow,
};

pub const BitOpKind = enum(u8) {
    shr,
    shl,
    bit_and,
    bit_or,
    bit_xor,
};

pub const OrthTransformKind = enum(u8) {
    none,
    fwht64,
    had128,
    folded_block,
};

pub const EpilogueOp = union(enum) {
    unary: UnaryKind,
    add_bias: ValueId,
    mul_scale: ValueId,
    add_residual: ValueId,
    clamp: struct { lo: f32, hi: f32 },
    softcap: f32,
    cast: DType,
    orth_transform: OrthTransformKind,
    quant_pack: u16, // CodecId as u16
};

pub const EpilogueChain = struct {
    len: u8 = 0,
    ops: [max_epilogue_ops]EpilogueOp = undefined,

    pub fn append(self: *EpilogueChain, op: EpilogueOp) error{EpilogueFull}!void {
        if (self.len >= max_epilogue_ops) return error.EpilogueFull;
        self.ops[self.len] = op;
        self.len += 1;
    }

    pub fn slice(self: *const EpilogueChain) []const EpilogueOp {
        return self.ops[0..self.len];
    }

    /// Canonical hash; empty chain always hashes to 0.
    pub fn hash(self: *const EpilogueChain) u64 {
        if (self.len == 0) return 0;
        var h: u64 = 0xcbf29ce484222325;
        for (self.ops[0..self.len]) |op| {
            const bytes = std.mem.asBytes(&op);
            for (bytes) |b| {
                h ^= b;
                h *%= 0x100000001b3;
            }
        }
        return if (h == 0) 1 else h;
    }
};

pub const ConvAttr = struct {
    spatial_rank: u8 = 2, // 1, 2, or 3
    strides: [3]u32 = .{ 1, 1, 1 },
    pads: [6]u32 = .{ 0, 0, 0, 0, 0, 0 }, // begin[3], end[3]
    dilations: [3]u32 = .{ 1, 1, 1 },
    groups: u32 = 1,
    transposed: bool = false,
    output_padding: [3]u32 = @splat(0), // ConvTranspose tail extension
};

pub const SdpaAttr = struct {
    causal: bool = true,
    scale: f32 = 0.0, // 0 => 1/sqrt(head_dim)
    sliding_window: u32 = 0, // 0 => full
    softcap: f32 = 0.0,
    kv_heads: u32 = 0,
};

pub const ReduceAttr = struct {
    axis: i8 = -1,
    keep_dims: bool = true,
};

pub const TopKAttr = struct {
    k: u32 = 1,
    axis: i8 = -1,
    largest: bool = true,
    sorted: bool = true,
};

pub const ScanAttr = struct {
    axis: i8 = 1,
    reverse: bool = false,
    delta_rule: bool = false,
};

pub const FftAttr = struct {
    pub const max_len = 4096;

    /// Radix-2 transforms, plus short odd-radix joins of radix-2 blocks.
    /// A mixed decomposition requires at least a four-point radix-2 block.
    pub fn supportsLength(n: u32) bool {
        if (n == 0 or n > max_len) return false;
        return std.math.isPowerOfTwo(n) or (n % 4 == 0 and (n >> @as(u5, @intCast(@ctz(n)))) <= 25);
    }

    inverse: bool = false,
    /// Real time-domain signal in either direction; a real transform stores
    /// only the non-negative frequencies, with interleaved complex pairs.
    real_input: bool = true,
    fft_len: u32 = 0,
    hop_length: u32 = 0, // default = fft_len
    window: enum(u8) { none, hann } = .none, // periodic Hann
};

pub const ViewAttr = struct {
    kind: enum(u8) { reshape, transpose, slice, pad, concat, upsample_nearest, upsample_linear },
    perm: [max_rank]u8 = .{ 0, 1, 2, 3, 4, 5 },
    axis: i8 = 0,
    scale_factor: u16 = 1,
    coordinate_mode: enum(u8) { asymmetric, half_pixel, align_corners } = .asymmetric,
    nearest_mode: enum(u8) { floor, ceil, round_prefer_floor, round_prefer_ceil } = .floor,
};

/// The 22 core universal ZordIR operations.
pub const Op = union(enum) {
    // 1. Linear & Tensor Contraction (3)
    matmul: struct { transpose_b: bool = true, accumulate_f32: bool = true },
    grouped_matmul: struct { transpose_b: bool = true, groups_axis: u8 = 0 },
    conv_nd: ConvAttr,

    // 2. Elementwise (4)
    unary: UnaryKind,
    binary: BinaryKind,
    where: void,
    bitop: BitOpKind,

    // 3. Reductions & Scans (4)
    reduce_sum: ReduceAttr,
    reduce_max: ReduceAttr,
    scan_linear: ScanAttr,
    fft: FftAttr,

    // 4. Indexing & Sparse Dynamics (4)
    gather: struct { axis: i8 = 0 },
    scatter_add: struct { axis: i8 = 0, shared_indices: bool = false },
    topk: TopKAttr,
    pad_slice_reshape: ViewAttr,

    // 5. Fused Attention Macro (1)
    sdpa: SdpaAttr,

    // 6. Transforms & QuantCodec Hooks (2)
    orth_transform: struct { kind: OrthTransformKind, inverse: bool = false },
    codec_unpack: struct { codec_id: u16, target_dtype: DType = .f32 },
    codec_pack: struct { codec_id: u16 },

    // 7. Control & Persistent State (4)
    state_read: struct { slot_id: u32 },
    state_write: struct { slot_id: u32 },
    /// Body bounds are half-open. The elementwise subset's body precedes the
    /// region, starts with input 0 as the initial carry, and each step uses
    /// the prior result as its first input. Extra inputs are invariant captures.
    loop_region: struct { body_start: NodeId, body_end: NodeId, trips_sym: u16 },
    barrier_sync: struct { scope: enum(u8) { workgroup, device, multi_device } = .device },
};

pub const ValueKind = enum(u8) {
    input,
    weight,
    activation,
    state,
    constant,
};

pub const TensorDesc = struct {
    id: ValueId,
    dtype: DType,
    shape: Shape,
    kind: ValueKind = .activation,
    /// QuantCodec registry ID when dtype == .packed_quant.
    codec_id: u16 = 0,
    /// Optional byte offset in external weight storage (checked u64 for >4 GB files).
    storage_offset: u64 = 0,
    storage_bytes: u64 = 0,
    storage_shard: u32 = 0,
};

pub const Node = struct {
    id: NodeId,
    op: Op,
    input_count: u8 = 0,
    inputs: [max_inputs]ValueId = @splat(invalid_id),
    output: ValueId,
    epilogue: EpilogueChain = .{},

    pub fn inputSlice(self: *const Node) []const ValueId {
        return self.inputs[0..self.input_count];
    }
};

pub const Graph = struct {
    allocator: Allocator,
    values: std.ArrayList(TensorDesc),
    nodes: std.ArrayList(Node),
    graph_inputs: std.ArrayList(ValueId),
    graph_outputs: std.ArrayList(ValueId),

    pub fn init(allocator: Allocator) Graph {
        return .{
            .allocator = allocator,
            .values = .empty,
            .nodes = .empty,
            .graph_inputs = .empty,
            .graph_outputs = .empty,
        };
    }

    pub fn deinit(self: *Graph) void {
        self.values.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
        self.graph_inputs.deinit(self.allocator);
        self.graph_outputs.deinit(self.allocator);
    }

    pub fn addValue(self: *Graph, desc: TensorDesc) !ValueId {
        const id: ValueId = @intCast(self.values.items.len);
        var v = desc;
        v.id = id;
        try self.values.append(self.allocator, v);
        return id;
    }

    pub fn addNode(self: *Graph, op: Op, inputs: []const ValueId, output: ValueId) !NodeId {
        if (inputs.len > max_inputs) return error.TooManyInputs;
        const id: NodeId = @intCast(self.nodes.items.len);
        var node: Node = .{
            .id = id,
            .op = op,
            .input_count = @intCast(inputs.len),
            .output = output,
        };
        for (inputs, 0..) |inp, i| node.inputs[i] = inp;
        try self.nodes.append(self.allocator, node);
        return id;
    }

    pub fn validate(self: *const Graph) error{ InvalidValueRef, DuplicateOutputDef, SelfCycle }!void {
        const n_vals = self.values.items.len;
        for (self.nodes.items) |node| {
            if (node.output >= n_vals) return error.InvalidValueRef;
            for (node.inputSlice()) |inp| {
                if (inp >= n_vals) return error.InvalidValueRef;
                if (inp == node.output) return error.SelfCycle;
            }
        }
        for (self.graph_inputs.items) |v| if (v >= n_vals) return error.InvalidValueRef;
        for (self.graph_outputs.items) |v| if (v >= n_vals) return error.InvalidValueRef;
    }
};
