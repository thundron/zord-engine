//! Lowered kernel contract and in-memory Metal source emission. The standalone
//! codegen module depends on `zord_core` (src/v2_root.zig).
const std = @import("std");
const core = @import("zord_core");
pub const ir = core.ir;
pub const CodecId = core.quant_codec.CodecId;
pub const EpilogueChain = ir.EpilogueChain;

pub const Error = error{ InvalidShape, InvalidEpilogue, UnsupportedCodec, UnsupportedKernel };
pub const Matvec = struct {
    k: u32,
    n: u32,
    codec_id: CodecId,
    rows_per_wg: u32 = 1,
    split_k: u32 = 1,
    epilogue: EpilogueChain = .{},
};
pub const Matmul = struct {
    m: u32,
    k: u32,
    n: u32,
    codec_id: CodecId,
    tile_m: u32 = 4,
    tile_n: u32 = 8,
    tile_k: u32 = 32,
    epilogue: EpilogueChain = .{},
};
/// NCHW activations, OIHW weights (I is in_c/groups); symmetric zero padding.
pub const Conv2d = struct {
    in_c: u32,
    out_c: u32,
    kh: u32,
    kw: u32,
    stride: [2]u32 = .{ 1, 1 },
    pad: [2]u32 = .{ 0, 0 },
    groups: u32 = 1,
    in_h: u32,
    in_w: u32,
    batch: u32 = 1,
    epilogue: EpilogueChain = .{},

    pub fn outShape(self: Conv2d) Error![2]u32 {
        return .{ try outDim(self.in_h, self.kh, self.stride[0], self.pad[0]), try outDim(self.in_w, self.kw, self.stride[1], self.pad[1]) };
    }
};
pub const ElementOp = union(enum) {
    unary: ir.UnaryKind,
    binary: ir.BinaryKind,
    /// Interleaved rotary pairs. RHS contains (cos, sin) pairs, repeated per width.
    rope: u32,
    /// silu(input) * rhs, without broadcast.
    swiglu,
};
pub const Elementwise = struct {
    op: ElementOp,
    count: u32,
    /// Binary RHS cycles every rhs_period elements; 0 means no broadcasting.
    rhs_period: u32 = 0,
    /// Number of periodic channels for epilogue bias/scale; 0 means count.
    channels: u32 = 0,
    epilogue: EpilogueChain = .{},
};
pub const ReduceKind = enum { rmsnorm, layernorm, softmax, global_avg_pool, max_pool2d, argmax };
pub const Pool2d = struct {
    in_h: u32,
    in_w: u32,
    kh: u32,
    kw: u32,
    stride: [2]u32 = .{ 1, 1 },
    pad: [2]u32 = .{ 0, 0 },

    pub fn outShape(self: Pool2d) Error![2]u32 {
        return .{ try outDim(self.in_h, self.kh, self.stride[0], self.pad[0]), try outDim(self.in_w, self.kw, self.stride[1], self.pad[1]) };
    }
};
pub const Reduce = struct {
    kind: ReduceKind,
    width: u32,
    rows: u32 = 1,
    eps: f32 = 1e-5,
    /// For max pooling, each row is an NCHW plane of in_h*in_w values.
    pool: ?Pool2d = null,
};
/// One query token, contiguous Q[head,dim] and K/V[token,head,dim].
pub const Sdpa = struct {
    head_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    causal: bool = true,
    scale: f32 = 0,
    tokens: u32,
    /// Number of keys visible to the query, including itself. Null means tokens.
    visible: ?u32 = null,
    /// Causal-only: use `min(runtime_keys, keyCount())` keys. Metal reads one
    /// u32 from slot 4; SPIR-V uses a u32 push constant at offset 0. Zero keys
    /// produce a zero vector. Other kernels do not need runtime parameters.
    runtime_visible: bool = false,

    pub fn keyCount(self: Sdpa) u32 {
        return if (self.causal) self.visible orelse self.tokens else self.tokens;
    }
    pub fn factor(self: Sdpa) f32 {
        return if (self.scale == 0) 1 / @sqrt(@as(f32, @floatFromInt(self.head_dim))) else self.scale;
    }
};
pub const Gather = struct { rows: u32, width: u32, count: u32 };
pub const ProbeFma = struct { count: u32, iterations: u32 = 128 };

/// Tensor buffers are row-major, dense, and zero-based. GPU slot 0 is output
/// (u32 for argmax, otherwise f32), 1 is f32 input, 2 is RHS / K / weights, and
/// 3 is V or u32 gather indices. Linear weight rows are [N,K] and little-endian;
/// for SPIR-V, pad only the *end of the weight buffer* to a multiple of four
/// bytes. Align Metal weight bindings to at least 8 bytes for half4 loads.
/// Slots 4+ are f32 epilogue tensors, in first-use order by IR ValueId (except
/// the optional SDPA parameter, which has its own ABI). Bias and scale use the
/// output channel (N for linear, C for convolution, periodic for elementwise);
/// residual uses the flat output index. Argmax takes the first tie.
/// GPU callers bind all buffers declared by the template and use the backend's
/// dispatch geometry. No output may alias an input.
pub const KernelSpec = union(enum) {
    matvec_quant: Matvec,
    matmul_tiled: Matmul,
    conv2d_direct: Conv2d,
    elementwise: Elementwise,
    reduce_norm: Reduce,
    sdpa_decode: Sdpa,
    gather: Gather,
    probe_bandwidth: u32,
    probe_fma: ProbeFma,

    pub fn epilogue(self: KernelSpec) EpilogueChain {
        return switch (self) {
            .matvec_quant => |p| p.epilogue,
            .matmul_tiled => |p| p.epilogue,
            .conv2d_direct => |p| p.epilogue,
            .elementwise => |p| p.epilogue,
            else => .{},
        };
    }

    /// Logical output elements, after validating all indexing and codec limits.
    pub fn outputLen(self: KernelSpec) Error!u32 {
        try validateEpilogue(self.epilogue());
        return switch (self) {
            .matvec_quant => |p| blk: {
                try weightsFit(p.codec_id, p.k, p.n);
                if (p.rows_per_wg == 0 or p.rows_per_wg > 16 or p.split_k == 0 or p.split_k > p.k) return error.InvalidShape;
                break :blk p.n;
            },
            .matmul_tiled => |p| blk: {
                try weightsFit(p.codec_id, p.k, p.n);
                _ = try product(&.{ p.m, p.k });
                const tile = try product(&.{ p.tile_m, p.tile_n });
                if (tile > 512 or p.tile_k == 0 or p.tile_k > 1024) return error.InvalidShape;
                break :blk try product(&.{ p.m, p.n });
            },
            .conv2d_direct => |p| blk: {
                if (p.groups == 0 or p.in_c % p.groups != 0 or p.out_c % p.groups != 0) return error.InvalidShape;
                _ = try product(&.{ p.batch, p.in_c, p.in_h, p.in_w });
                _ = try product(&.{ p.out_c, p.in_c / p.groups, p.kh, p.kw });
                const hw = try p.outShape();
                break :blk try product(&.{ p.batch, p.out_c, hw[0], hw[1] });
            },
            .elementwise => |p| blk: {
                _ = try product(&.{p.count});
                if (p.channels > p.count or p.rhs_period > p.count) return error.InvalidShape;
                switch (p.op) {
                    .rope => |width| if (width == 0 or width % 2 != 0 or p.count % width != 0 or p.rhs_period != 0) return error.InvalidShape,
                    .binary => {},
                    else => if (p.rhs_period != 0) return error.InvalidShape,
                }
                break :blk p.count;
            },
            .reduce_norm => |p| blk: {
                const len = try product(&.{ p.rows, p.width });
                if (!std.math.isFinite(p.eps) or p.eps < 0 or ((p.kind == .rmsnorm or p.kind == .layernorm) and p.eps == 0)) return error.InvalidShape;
                if (p.pool != null and p.kind != .max_pool2d) return error.InvalidShape;
                break :blk switch (p.kind) {
                    .global_avg_pool, .argmax => p.rows,
                    .max_pool2d => sub: {
                        const pool = p.pool orelse return error.InvalidShape;
                        if (try product(&.{ pool.in_h, pool.in_w }) != p.width) return error.InvalidShape;
                        _ = try product(&.{ pool.kh, pool.kw });
                        const hw = try pool.outShape();
                        break :sub try product(&.{ p.rows, hw[0], hw[1] });
                    },
                    else => len,
                };
            },
            .sdpa_decode => |p| blk: {
                _ = try product(&.{ p.tokens, p.kv_heads, p.head_dim });
                if (p.q_heads % p.kv_heads != 0 or p.keyCount() == 0 or p.keyCount() > p.tokens or
                    (!p.causal and p.runtime_visible) or !std.math.isFinite(p.scale)) return error.InvalidShape;
                break :blk try product(&.{ p.q_heads, p.head_dim });
            },
            .gather => |p| blk: {
                _ = try product(&.{ p.rows, p.width });
                break :blk try product(&.{ p.count, p.width });
            },
            .probe_bandwidth => |n| try product(&.{n}),
            .probe_fma => |p| blk: {
                _ = try product(&.{p.iterations});
                break :blk try product(&.{p.count});
            },
        };
    }
};

fn outDim(input: u32, kernel: u32, stride: u32, pad: u32) Error!u32 {
    const padded = @as(u64, input) + 2 * @as(u64, pad);
    if (input == 0 or kernel == 0 or stride == 0 or kernel > padded or padded > std.math.maxInt(u32)) return error.InvalidShape;
    return @intCast((padded - kernel) / stride + 1);
}

/// Reserve the all-ones index so rounded dispatches and loop tails don't wrap.
fn product(values: []const u32) Error!u32 {
    var result: u32 = 1;
    for (values) |v| {
        if (v == 0) return error.InvalidShape;
        result = std.math.mul(u32, result, v) catch return error.InvalidShape;
    }
    if (result == std.math.maxInt(u32)) return error.InvalidShape;
    return result;
}

pub fn geometry(codec: CodecId) Error!core.quant_codec.BlockGeometry {
    const elems: u32, const bytes: u32 = switch (codec) {
        .f32 => .{ 1, 4 },
        .f16, .bf16 => .{ 1, 2 },
        .gguf_q4_0 => .{ 32, 18 },
        .gguf_q8_0 => .{ 32, 34 },
        .gguf_q4_k => .{ 256, 144 },
        .gguf_q6_k => .{ 256, 210 },
        else => return error.UnsupportedCodec,
    };
    return .{ .block_elems = elems, .block_bytes = bytes };
}

fn weightsFit(codec: CodecId, k: u32, n: u32) Error!void {
    const row = (try geometry(codec)).rowBytes(k) catch return error.InvalidShape;
    _ = try product(&.{ k, n });
    if (row * n > std.math.maxInt(u32) - 3) return error.InvalidShape;
}

pub fn bindingValue(op: ir.EpilogueOp) ?ir.ValueId {
    return switch (op) {
        .add_bias, .mul_scale, .add_residual => |id| id,
        else => null,
    };
}

pub const Bindings = struct {
    ids: [ir.max_epilogue_ops]ir.ValueId = undefined,
    len: u8 = 0,

    pub fn index(self: Bindings, id: ir.ValueId) ?u32 {
        for (self.ids[0..self.len], 0..) |v, i| if (v == id) return @intCast(i);
        return null;
    }
};

pub fn epilogueBindings(ep: EpilogueChain) Error!Bindings {
    try validateEpilogue(ep);
    var b: Bindings = .{};
    for (ep.slice()) |op| if (bindingValue(op)) |id| {
        if (b.index(id) == null) {
            b.ids[b.len] = id;
            b.len += 1;
        }
    };
    return b;
}

fn validateEpilogue(ep: EpilogueChain) Error!void {
    if (ep.len > ir.max_epilogue_ops) return error.InvalidEpilogue;
    for (ep.slice()) |op| {
        switch (op) {
            .add_bias, .mul_scale, .add_residual => |id| if (id == ir.invalid_id) return error.InvalidEpilogue,
            .unary => {},
            .clamp => |p| if (!std.math.isFinite(p.lo) or !std.math.isFinite(p.hi) or p.lo > p.hi) return error.InvalidEpilogue,
            .softcap => |s| if (!std.math.isFinite(s) or s <= 0) return error.InvalidEpilogue,
            // Casts round to the named precision but keep the f32 output ABI.
            .cast => |dtype| if (dtype != .f32 and dtype != .f16 and dtype != .bf16) return error.InvalidEpilogue,
            .orth_transform => |kind| if (kind != .none) return error.InvalidEpilogue,
            // Packed/collective outputs are separate lowering operations.
            .quant_pack => return error.InvalidEpilogue,
        }
    }
}

pub const entry_point = "zord_kernel";
pub const Dispatch = struct { groups: [3]u32, local: [3]u32 };

fn ceilDiv(x: u32, y: u32) u32 {
    return x / y + @intFromBool(x % y != 0);
}

/// Use dispatchThreadgroups (full groups), not a non-uniform dispatchThreads.
/// simd_width is the pipeline's threadExecutionWidth; check local size against
/// maxTotalThreadsPerThreadgroup before launching an autotuning candidate.
pub fn dispatch(spec: KernelSpec, simd_width: u32) Error!Dispatch {
    const n = try spec.outputLen();
    if (simd_width != 32 and simd_width != 64) return error.InvalidShape;
    switch (spec) {
        .matvec_quant => |p| {
            const threads = @as(u64, p.rows_per_wg) * p.split_k * simd_width;
            if (threads > 1024) return error.InvalidShape;
            return .{ .groups = .{ ceilDiv(p.n, p.rows_per_wg), 1, 1 }, .local = .{ @intCast(threads), 1, 1 } };
        },
        .matmul_tiled => |p| {
            if (p.tile_k * (p.tile_m + p.tile_n) > 8192) return error.InvalidShape;
            const gx = ceilDiv(p.n, p.tile_n);
            const gy = ceilDiv(p.m, p.tile_m);
            if (@as(u64, gx) * p.tile_n > 1 << 32 or @as(u64, gy) * p.tile_m > 1 << 32) return error.InvalidShape;
            return .{ .groups = .{ gx, gy, 1 }, .local = .{ p.tile_n, p.tile_m, 1 } };
        },
        .reduce_norm => |p| if (p.kind != .max_pool2d) return .{ .groups = .{ p.rows, 1, 1 }, .local = .{ simd_width, 1, 1 } },
        .sdpa_decode => |p| {
            if (p.head_dim > 1024) return error.InvalidShape;
            return .{ .groups = .{ p.q_heads, 1, 1 }, .local = .{ simd_width, 1, 1 } };
        },
        .probe_bandwidth => return .{ .groups = .{ ceilDiv(ceilDiv(n, 4), simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } },
        else => {},
    }
    return .{ .groups = .{ ceilDiv(n, simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } };
}

const Source = struct {
    allocator: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,

    fn write(s: *Source, text: []const u8) !void {
        try s.bytes.appendSlice(s.allocator, text);
    }
    fn print(s: *Source, comptime fmt: []const u8, args: anytype) !void {
        try s.bytes.print(s.allocator, fmt, args);
    }
    fn constant(s: *Source, name: []const u8, value: u32) !void {
        try s.print("constant uint {s} = {d}u;\n", .{ name, value });
    }
};

/// The returned source is owned by the caller. No subprocess or device is used.
pub fn emit(allocator: std.mem.Allocator, spec: KernelSpec) (Error || std.mem.Allocator.Error)![]u8 {
    _ = try dispatch(spec, 32);
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\inline float zord_erf(float x) {
        \\    if (x == 0.0f) return x;
        \\    float t = 1.0f / (1.0f + 0.3275911f * abs(x));
        \\    float p = ((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;
        \\    return copysign(1.0f - p*exp(-x*x), x);
        \\}
        \\inline float zord_softplus(float x) {
        \\    float z = exp(-abs(x));
        \\    return max(x, 0.0f) + (z < 1e-4f ? z : log(1.0f + z));
        \\}
        \\
    );
    switch (spec) {
        .matvec_quant => |p| try emitMatvec(&s, p),
        .matmul_tiled => |p| try emitMatmul(&s, p),
        .conv2d_direct => |p| try emitConv(&s, p),
        .elementwise => |p| try emitElementwise(&s, p),
        .reduce_norm => |p| try emitReduce(&s, p),
        .sdpa_decode => |p| try emitSdpa(&s, p),
        .gather => |p| {
            try s.constant("WIDTH", p.width);
            try s.constant("ROWS", p.rows);
            try s.constant("COUNT", p.count * p.width);
            try s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        device const uint* indices [[buffer(3)]], uint i [[thread_position_in_grid]]) {
                \\    if (i >= COUNT) return;
                \\    uint row = indices[i / WIDTH];
                \\    out[i] = row < ROWS ? x[row * WIDTH + i % WIDTH] : 0.0f;
                \\}
                \\
            );
        },
        .probe_bandwidth => |n| {
            try s.constant("COUNT", n);
            try s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        uint i [[thread_position_in_grid]]) {
                \\    if (i < COUNT / 4u) {
                \\        ((device packed_float4*)out)[i] = ((device const packed_float4*)x)[i];
                \\    } else if (i == COUNT / 4u) {
                \\        for (uint j = i * 4u; j < COUNT; ++j) out[j] = x[j];
                \\    }
                \\}
                \\
            );
        },
        .probe_fma => |p| {
            try s.constant("COUNT", p.count);
            try s.constant("ITERATIONS", p.iterations);
            try s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        uint i [[thread_position_in_grid]]) {
                \\    if (i >= COUNT) return;
                \\    float v = x[i];
                \\    for (uint j = 0; j < ITERATIONS; ++j) v = fma(v, 0.99991f, 0.00017f);
                \\    out[i] = v;
                \\}
                \\
            );
        },
    }
    return s.bytes.toOwnedSlice(allocator);
}

fn unaryExpr(s: *Source, kind: ir.UnaryKind, v: []const u8) !void {
    const function: []const u8 = switch (kind) {
        .neg => return s.print("(-{s})", .{v}),
        .abs => "abs",
        .exp => "exp",
        .log => "log",
        .sqrt => "sqrt",
        .rsqrt => "rsqrt",
        .sin => "sin",
        .cos => "cos",
        .tanh => "tanh",
        .sigmoid => return s.print("(1.0f / (1.0f + exp(-{s})))", .{v}),
        .silu => return s.print("({s} / (1.0f + exp(-{s})))", .{ v, v }),
        .gelu => return s.print("(0.5f * {s} * (1.0f + zord_erf({s} * 0.7071067812f)))", .{ v, v }),
        .relu => return s.print("max({s}, 0.0f)", .{v}),
        .erf => "zord_erf",
        .softplus => "zord_softplus",
        .cast => return s.write(v),
    };
    try s.print("{s}({s})", .{ function, v });
}

fn epiArguments(s: *Source, bindings: Bindings) !void {
    for (0..bindings.len) |i| try s.print(", device const float* e{d} [[buffer({d})]]", .{ i, i + 4 });
}

fn finish(s: *Source, ep: EpilogueChain, b: Bindings, index: []const u8, channel: []const u8) !void {
    for (ep.slice()) |op| switch (op) {
        .unary => |kind| {
            try s.write("    v = ");
            try unaryExpr(s, kind, "v");
            try s.write(";\n");
        },
        .add_bias => |id| try s.print("    v += e{d}[{s}];\n", .{ b.index(id).?, channel }),
        .mul_scale => |id| try s.print("    v *= e{d}[{s}];\n", .{ b.index(id).?, channel }),
        .add_residual => |id| try s.print("    v += e{d}[{s}];\n", .{ b.index(id).?, index }),
        .clamp => |p| try s.print("    v = clamp(v, {e}f, {e}f);\n", .{ p.lo, p.hi }),
        .softcap => |f| try s.print("    v = {e}f * tanh(v / {e}f);\n", .{ f, f }),
        .cast => |dtype| switch (dtype) {
            .f16 => try s.write("    v = float(half(v));\n"),
            .bf16 => try s.write(
                \\    {
                \\        uint bits = as_type<uint>(v), mag = bits & 0x7fffffffu;
                \\        bits = mag > 0x7f800000u ? (bits | 0x00400000u) : bits + 0x7fffu + ((bits >> 16u) & 1u);
                \\        v = as_type<float>(bits & 0xffff0000u);
                \\    }
                \\
            ),
            .f32 => {},
            else => unreachable,
        },
        .orth_transform => {},
        .quant_pack => unreachable,
    };
    try s.print("    out[{s}] = v;\n}}\n", .{index});
}

fn weightType(codec: CodecId) []const u8 {
    return switch (codec) {
        .f32 => "float",
        .f16 => "half",
        .bf16 => "ushort",
        else => "uchar",
    };
}

fn emitWeight(s: *Source, codec: CodecId, k: u32) !void {
    try s.constant("K", k);
    switch (codec) {
        .f32 => try s.write("inline float weight(device const float* w, uint row, uint j) { return w[row*K+j]; }\n"),
        .f16 => try s.write("inline float weight(device const half* w, uint row, uint j) { return float(w[row*K+j]); }\n"),
        .bf16 => try s.write("inline float weight(device const ushort* w, uint row, uint j) { return as_type<float>(uint(w[row*K+j]) << 16u); }\n"),
        else => {
            const g = try geometry(codec);
            try s.constant("ROW_BYTES", @intCast(g.rowBytes(k) catch unreachable));
            try s.constant("BLOCK_BYTES", g.block_bytes);
            try s.constant("BLOCK_ELEMS", g.block_elems);
            try s.write(
                \\inline float half_le(device const uchar* p) {
                \\    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8u))));
                \\}
                \\inline float weight(device const uchar* w, uint row, uint j) {
                \\    device const uchar* b = w + row*ROW_BYTES + (j/BLOCK_ELEMS)*BLOCK_BYTES;
                \\    uint i = j % BLOCK_ELEMS;
                \\
            );
            try s.write(switch (codec) {
                .gguf_q4_0 =>
                \\    uint q = (uint(b[2u+i%16u]) >> (4u*(i/16u))) & 15u;
                \\    return half_le(b) * float(int(q)-8);
                \\
                ,
                .gguf_q8_0 =>
                \\    return half_le(b) * float(as_type<char>(b[2u+i]));
                \\
                ,
                .gguf_q4_k =>
                \\    uint g = i/32u;
                \\    uint lo = b[4u+g%4u], hi = b[8u+g%4u];
                \\    uint mid = b[12u+g%4u];
                \\    uint sc = g < 4u ? lo & 63u : (mid & 15u) | ((lo >> 6u) << 4u);
                \\    uint mn = g < 4u ? hi & 63u : (mid >> 4u) | ((hi >> 6u) << 4u);
                \\    uint q = (uint(b[16u+(g/2u)*32u+i%32u]) >> (4u*(g%2u))) & 15u;
                \\    return (half_le(b)*float(sc))*float(q) - half_le(b+2u)*float(mn);
                \\
                ,
                .gguf_q6_k =>
                \\    uint h = i/128u, g = (i%128u)/32u, l = i%32u;
                \\    uint ql = (uint(b[h*64u+(g%2u)*32u+l]) >> (4u*(g/2u))) & 15u;
                \\    uint qh = (uint(b[128u+h*32u+l]) >> (2u*g)) & 3u;
                \\    int sc = as_type<char>(b[192u+h*8u+g*2u+l/16u]);
                \\    return (half_le(b+208u)*float(sc))*float(int(ql|(qh<<4u))-32);
                \\
                ,
                else => unreachable,
            });
            try s.write("}\n");
        },
    }
}

fn emitMatvec(s: *Source, p: Matvec) !void {
    try emitWeight(s, p.codec_id, p.k);
    try s.constant("N", p.n);
    try s.constant("ROWS", p.rows_per_wg);
    try s.constant("SPLIT", p.split_k);
    const vector = (p.codec_id == .f32 or p.codec_id == .f16) and p.k % 4 == 0 and p.split_k <= p.k / 4;
    try s.write(if (vector) "constant uint UNITS = K / 4u;\n" else "constant uint UNITS = K;\n");
    const b = try epilogueBindings(p.epilogue);
    try s.print("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const {s}* w [[buffer(2)]]", .{weightType(p.codec_id)});
    try epiArguments(s, b);
    try s.write(
        \\, uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        \\                  uint simd [[simdgroup_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\    uint row = group * ROWS + simd / SPLIT;
        \\    uint split = simd % SPLIT;
        \\    uint size = UNITS / SPLIT, extra = UNITS % SPLIT;
        \\    uint begin = split * size + min(split, extra);
        \\    uint end = begin + size + uint(split < extra);
        \\    float total = 0.0f;
        \\    if (row < N && lane < end - begin) {
        \\
    );
    if (vector) {
        const vtype = if (p.codec_id == .f32) "packed_float4" else "half4";
        try s.print(
            \\        device const {s}* row4 = (device const {s}*)w + row * UNITS;
            \\        device const packed_float4* x4 = (device const packed_float4*)x;
            \\        for (uint j = begin + lane; j < end;) {{
            \\            total += dot(float4(row4[j]), float4(x4[j]));
            \\            if (end - j <= lanes) break;
            \\            j += lanes;
            \\        }}
            \\
        , .{ vtype, vtype });
    } else try s.write(
        \\        for (uint j = begin + lane; j < end;) {
        \\            total = fma(weight(w, row, j), x[j], total);
        \\            if (end - j <= lanes) break;
        \\            j += lanes;
        \\        }
        \\
    );
    try s.write("    }\n    total = simd_sum(total);\n");
    if (p.split_k > 1) try s.write(
        \\    threadgroup float partial[ROWS*SPLIT];
        \\    if (lane == 0u) partial[simd] = total;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (split != 0u || lane != 0u || row >= N) return;
        \\    float v = total;
        \\    for (uint j = 1u; j < SPLIT; ++j) v += partial[simd+j];
        \\
    ) else try s.write("    if (lane != 0u || row >= N) return;\n    float v = total;\n");
    try finish(s, p.epilogue, b, "row", "row");
}

fn emitMatmul(s: *Source, p: Matmul) !void {
    try emitWeight(s, p.codec_id, p.k);
    try s.constant("M", p.m);
    try s.constant("N", p.n);
    try s.constant("TM", p.tile_m);
    try s.constant("TN", p.tile_n);
    try s.constant("TK", p.tile_k);
    const b = try epilogueBindings(p.epilogue);
    try s.print("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const {s}* w [[buffer(2)]]", .{weightType(p.codec_id)});
    try epiArguments(s, b);
    try s.write(
        \\, uint2 group [[threadgroup_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]) {
        \\    threadgroup float a[TM*TK], b[TK*TN];
        \\    uint m = group.y*TM + lid.y, n = group.x*TN + lid.x;
        \\    uint tid = lid.y*TN + lid.x;
        \\    float v = 0.0f;
        \\    for (uint base = 0u; base < K;) {
        \\        uint span = min(TK, K-base);
        \\        for (uint i = tid; i < TM*TK; i += TM*TN) {
        \\            uint row = group.y*TM+i/TK, k = i%TK;
        \\            a[i] = (row < M && k < span) ? x[row*K+base+k] : 0.0f;
        \\        }
        \\        for (uint i = tid; i < TK*TN; i += TM*TN) {
        \\            uint col = group.x*TN+i%TN, k = i/TN;
        \\            b[i] = (col < N && k < span) ? weight(w, col, base+k) : 0.0f;
        \\        }
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        for (uint k = 0u; k < span; ++k) v = fma(a[lid.y*TK+k], b[k*TN+lid.x], v);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        base += span;
        \\    }
        \\    if (m >= M || n >= N) return;
        \\    uint i = m*N+n;
        \\
    );
    try finish(s, p.epilogue, b, "i", "n");
}

fn spatialConstants(s: *Source, ih: u32, iw: u32, kh: u32, kw: u32, stride: [2]u32, pad: [2]u32, out: [2]u32) !void {
    try s.constant("IH", ih);
    try s.constant("IW", iw);
    try s.constant("KH", kh);
    try s.constant("KW", kw);
    try s.constant("SH", stride[0]);
    try s.constant("SW", stride[1]);
    try s.constant("PH", pad[0]);
    try s.constant("PW", pad[1]);
    try s.constant("OH", out[0]);
    try s.constant("OW", out[1]);
}

fn emitConv(s: *Source, p: Conv2d) !void {
    const hw = try p.outShape();
    try spatialConstants(s, p.in_h, p.in_w, p.kh, p.kw, p.stride, p.pad, hw);
    try s.constant("IC", p.in_c);
    try s.constant("OC", p.out_c);
    try s.constant("ICG", p.in_c / p.groups);
    try s.constant("OCG", p.out_c / p.groups);
    try s.constant("COUNT", p.batch * p.out_c * hw[0] * hw[1]);
    const b = try epilogueBindings(p.epilogue);
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]]");
    try epiArguments(s, b);
    try s.write(
        \\, uint i [[thread_position_in_grid]]) {
        \\    if (i >= COUNT) return;
        \\    uint ox = i % OW, oy = (i / OW) % OH, oc = (i / (OH*OW)) % OC;
        \\    uint batch = i / (OC*OH*OW), cbase = (oc / OCG) * ICG;
        \\    float v = 0.0f;
        \\    for (uint c = 0u; c < ICG; ++c) {
        \\        for (uint y = 0u; y < KH; ++y) {
        \\            uint py = oy*SH + y;
        \\            if (py < PH || py-PH >= IH) continue;
        \\            for (uint z = 0u; z < KW; ++z) {
        \\                uint px = ox*SW + z;
        \\                if (px < PW || px-PW >= IW) continue;
        \\                uint xi = ((batch*IC+cbase+c)*IH + py-PH)*IW + px-PW;
        \\                uint wi = ((oc*ICG+c)*KH+y)*KW+z;
        \\                v = fma(x[xi], w[wi], v);
        \\            }
        \\        }
        \\    }
        \\
    );
    try finish(s, p.epilogue, b, "i", "oc");
}

fn emitElementwise(s: *Source, p: Elementwise) !void {
    const b = try epilogueBindings(p.epilogue);
    try s.constant("COUNT", p.count);
    for (p.epilogue.slice()) |op| {
        if (op == .add_bias or op == .mul_scale) {
            try s.constant("CHANNELS", if (p.channels == 0) p.count else p.channels);
            break;
        }
    }
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]]");
    if (p.op != .unary) try s.write(", device const float* rhs [[buffer(2)]]");
    try epiArguments(s, b);
    try s.write(", uint i [[thread_position_in_grid]]) {\n    if (i >= COUNT) return;\n    float a = x[i];\n");
    switch (p.op) {
        .unary => |kind| {
            try s.write("    float v = ");
            try unaryExpr(s, kind, "a");
            try s.write(";\n");
        },
        .binary => |op| {
            if (p.rhs_period == 0) try s.write("    float b = rhs[i];\n") else try s.print("    float b = rhs[i % {d}u];\n", .{p.rhs_period});
            try s.print("    float v = {s};\n", .{switch (op) {
                .add => "a + b",
                .sub => "a - b",
                .mul => "a * b",
                .div => "a / b",
                .max => "max(a, b)",
                .min => "min(a, b)",
                .pow => "pow(a, b)",
            }});
        },
        .rope => |width| try s.print(
            \\    uint r = (i % {d}u) & ~1u;
            \\    float v = a * rhs[r] + ((i & 1u) ? x[i-1u] : -x[i+1u]) * rhs[r+1u];
            \\
        , .{width}),
        .swiglu => try s.write("    float v = (a / (1.0f + exp(-a))) * rhs[i];\n"),
    }
    try finish(s, p.epilogue, b, "i", "i % CHANNELS");
}

fn emitReduce(s: *Source, p: Reduce) !void {
    try s.constant("WIDTH", p.width);
    if (p.kind == .max_pool2d) {
        const pool = p.pool.?;
        const hw = try pool.outShape();
        try spatialConstants(s, pool.in_h, pool.in_w, pool.kh, pool.kw, pool.stride, pool.pad, hw);
        try s.constant("COUNT", p.rows * hw[0] * hw[1]);
        try s.write(
            \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
            \\                        uint i [[thread_position_in_grid]]) {
            \\    if (i >= COUNT) return;
            \\    uint ox = i % OW, oy = (i / OW) % OH, base = (i / (OH*OW))*WIDTH;
            \\    float v = -INFINITY;
            \\    for (uint y = 0u; y < KH; ++y) {
            \\        uint py = oy*SH+y;
            \\        if (py < PH || py-PH >= IH) continue;
            \\        for (uint z = 0u; z < KW; ++z) {
            \\            uint px = ox*SW+z;
            \\            if (px >= PW && px-PW < IW) v = max(v, x[base + (py-PH)*IW + px-PW]);
            \\        }
            \\    }
            \\    out[i] = v;
            \\}
            \\
        );
        return;
    }
    try s.print("kernel void zord_kernel(device {s}* out [[buffer(0)]], device const float* x [[buffer(1)]],\n", .{if (p.kind == .argmax) "uint" else "float"});
    try s.write(
        \\    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\    uint base = row * WIDTH;
        \\
    );
    switch (p.kind) {
        .rmsnorm, .layernorm => {
            if (p.kind == .layernorm) try s.write(
                \\    float mean = 0.0f;
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) mean += x[base+j];
                \\    mean = simd_sum(mean) / float(WIDTH);
                \\
            ) else try s.write("    float mean = 0.0f;\n");
            try s.print(
                \\    float s2 = 0.0f;
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) {{
                \\        float d = x[base+j] - mean;
                \\        s2 = fma(d, d, s2);
                \\    }}
                \\    float factor = rsqrt(simd_sum(s2) / float(WIDTH) + {e}f);
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) out[base+j] = (x[base+j]-mean)*factor;
                \\
            , .{p.eps});
        },
        .global_avg_pool => try s.write(
            \\    float sum = 0.0f;
            \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) sum += x[base+j];
            \\    sum = simd_sum(sum);
            \\    if (lane == 0u) out[row] = sum / float(WIDTH);
            \\
        ),
        .softmax, .argmax => {
            try s.write(
                \\    float top = -INFINITY;
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) top = max(top, x[base+j]);
                \\    top = simd_max(top);
                \\
            );
            if (p.kind == .softmax) try s.write(
                \\    float sum = 0.0f;
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) sum += exp(x[base+j]-top);
                \\    sum = simd_sum(sum);
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) out[base+j] = exp(x[base+j]-top)/sum;
                \\
            ) else try s.write(
                \\    uint first = WIDTH;
                \\    for (uint j = lane; j < WIDTH; j += min(lanes, WIDTH-j)) if (x[base+j] == top) first = min(first, j);
                \\    first = simd_min(first);
                \\    if (lane == 0u) out[row] = first == WIDTH ? 0u : first;
                \\
            );
        },
        .max_pool2d => unreachable,
    }
    try s.write("}\n");
}

fn emitSdpa(s: *Source, p: Sdpa) !void {
    try s.constant("D", p.head_dim);
    try s.constant("KV", p.kv_heads);
    try s.constant("GQA", p.q_heads / p.kv_heads);
    try s.constant("KEYS", p.keyCount());
    try s.constant("CHUNKS", ceilDiv(p.head_dim, 32));
    try s.print("constant float SCALE = {e}f;\n", .{p.factor()});
    try s.write(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* q [[buffer(1)]],
        \\    device const float* k [[buffer(2)]], device const float* v [[buffer(3)]],
        \\
    );
    if (p.runtime_visible) try s.write("    constant uint& runtime_keys [[buffer(4)]],\n");
    try s.write(
        \\    uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\
    );
    try s.write(if (p.runtime_visible) "    uint keys = min(runtime_keys, KEYS);\n" else "    uint keys = KEYS;\n");
    try s.write(
        \\    uint h = head / GQA, qb = head*D;
        \\    float acc[CHUNKS] = {};
        \\    float query[CHUNKS] = {};
        \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) query[c] = q[qb+d];
        \\    float top = -INFINITY, den = 0.0f;
        \\    for (uint t = 0u; t < keys; ++t) {
        \\        uint kb = (t*KV+h)*D;
        \\        float dot = 0.0f;
        \\        for (uint d = lane, c = 0u; d < D; d += lanes, ++c) dot = fma(query[c], k[kb+d], dot);
        \\        float a = simd_sum(dot)*SCALE;
        \\        float next = max(top, a), old = t == 0u ? 0.0f : exp(top-next), w = exp(a-next);
        \\        den = fma(den, old, w);
        \\        for (uint d = lane, c = 0u; d < D; d += lanes, ++c) acc[c] = fma(w, v[kb+d], acc[c]*old);
        \\        top = next;
        \\    }
        \\    if (keys == 0u) den = 1.0f;
        \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) out[qb+d] = acc[c]/den;
        \\}
        \\
    );
}
