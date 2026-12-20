//! Freestanding host kernels for the lowered codegen ABI. No scratch allocator
//! is required; outputs and inputs must not alias (see KernelSpec).
const std = @import("std");
const contract = @import("msl.zig");
const core = @import("zord_core");
const quant = core.quant_codec;
const lbf11 = quant.lbf11;
pub const KernelSpec = contract.KernelSpec;
pub const CodegenSpec = contract.CodegenSpec;
pub const CodecId = contract.CodecId;
const ir = contract.ir;
const Vec = @Vector(8, f32);
const lanes = @typeInfo(Vec).vector.len;

pub const Error = contract.Error || error{InvalidBufferSize};

pub const Buffers = struct {
    out: []f32 = &.{},
    out_indices: []u32 = &.{},
    input: []const f32 = &.{},
    /// Slot-1 words for tensor u32_to_f32 or a u32 tensor copy (to out_indices).
    input_u32: []const u32 = &.{},
    rhs: []const f32 = &.{},
    values: []const f32 = &.{},
    /// Packed weights, including slot-1 tensor decode and non-f32 gather_rows.
    weights: []const u8 = &.{},
    /// Packed output backing for a compact cache_append.
    packed_out: []u8 = &.{},
    /// SDPA K/V [token,kv_head,dim], packed little-endian. For f32
    /// sdpa_decode continues to take rhs and values as native f32 slices.
    packed_k: []const u8 = &.{},
    packed_v: []const u8 = &.{},
    /// Gather/expert indices, raw i32 scatter indices, or a cache position.
    indices: []const u32 = &.{},
    /// Runtime key count for a kernel compiled with Sdpa.runtime_visible.
    visible: ?u32 = null,
    /// Packed by epilogueBindings (not by ValueId). See KernelSpec.
    epilogue: []const []const f32 = &.{},
};

fn broadcast(x: f32) Vec {
    return @splat(x);
}
fn load(x: []const f32, start: usize) Vec {
    return x[start..][0..lanes].*;
}
fn store(x: []f32, start: usize, v: Vec) void {
    x[start..][0..lanes].* = v;
}
fn float(x: usize) f32 {
    return @floatFromInt(x);
}
fn half(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}
fn little16(x: []const u8, offset: usize) u16 {
    return std.mem.readInt(u16, x[offset..][0..2], .little);
}
fn signed(x: u8) f32 {
    return @floatFromInt(@as(i8, @bitCast(x)));
}

const Decoder = *const fn ([]const u8, []f32) error{InvalidBufferSize}!void;

fn referenceDecoder(codec: CodecId) Error!Decoder {
    const descriptor = quant.lookup(codec) orelse return error.UnsupportedCodec;
    return descriptor.dequant_row orelse return error.UnsupportedCodec;
}

/// The ABI stores whole little-endian blocks without padding between blocks or
/// rows. EXL3 accepts a stream of complete tiles here; use Tensor.decode to
/// convert a whole EXL3 matrix into logical [N,K] rows.
pub fn decodeRow(codec: CodecId, packed_bytes: []const u8, dst: []f32) Error!void {
    if (codec == .lbf11) return lbf11.dequantRow(packed_bytes, dst);
    const row_bytes = try packedRowBytes(codec, dst.len);
    if (packed_bytes.len < row_bytes) return error.InvalidBufferSize;
    switch (codec) {
        inline .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k => |c| {
            for (dst, 0..) |*x, j| x.* = weight(c, packed_bytes, j);
        },
        else => try (try referenceDecoder(codec))(packed_bytes[0..row_bytes], dst),
    }
}

fn packedRowBytes(codec: CodecId, width: usize) Error!usize {
    const bytes = (try contract.geometry(codec)).rowBytes(width) catch return error.InvalidShape;
    return std.math.cast(usize, bytes) orelse return error.InvalidShape;
}

fn bufferProduct(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.InvalidBufferSize;
}

fn weight(comptime codec: CodecId, row: []const u8, j: usize) f32 {
    switch (codec) {
        .f32 => return @bitCast(std.mem.readInt(u32, row[(4 * j)..][0..4], .little)),
        .f16 => return half(little16(row, 2 * j)),
        .bf16 => return @bitCast(@as(u32, little16(row, 2 * j)) << 16),
        .gguf_q4_0 => {
            const b = row[(j / 32 * 18)..];
            const i = j % 32;
            const q = (b[2 + i % 16] >> @as(u3, @intCast(4 * (i / 16)))) & 15;
            return half(little16(b, 0)) * (float(q) - 8);
        },
        .gguf_q8_0 => {
            const b = row[(j / 32 * 34)..];
            return half(little16(b, 0)) * signed(b[2 + j % 32]);
        },
        .gguf_q4_k => {
            const b = row[(j / 256 * 144)..];
            const i = j % 256;
            const g = i / 32;
            const lo = b[4 + g % 4];
            const hi = b[8 + g % 4];
            const mid = b[12 + g % 4];
            const sc = if (g < 4) lo & 63 else (mid & 15) | ((lo >> 6) << 4);
            const mn = if (g < 4) hi & 63 else (mid >> 4) | ((hi >> 6) << 4);
            const q = (b[16 + (g / 2) * 32 + i % 32] >> @as(u3, @intCast(4 * (g % 2)))) & 15;
            return (half(little16(b, 0)) * float(sc)) * float(q) - half(little16(b, 2)) * float(mn);
        },
        .gguf_q6_k => {
            const b = row[(j / 256 * 210)..];
            const i = j % 256;
            const h = i / 128;
            const g = (i % 128) / 32;
            const l = i % 32;
            const ql = (b[h * 64 + (g % 2) * 32 + l] >> @as(u3, @intCast(4 * (g / 2)))) & 15;
            const qh = (b[128 + h * 32 + l] >> @as(u3, @intCast(2 * g))) & 3;
            const sc = signed(b[192 + h * 8 + g * 2 + l / 16]);
            return (half(little16(b, 208)) * sc) * (float(ql | (qh << 4)) - 32);
        },
        else => unreachable,
    }
}

// Polynomial approximation with <1.5e-7 absolute error for finite arguments.
fn erf(x: f32) f32 {
    if (x == 0) return x;
    const t = 1 / (1 + 0.3275911 * @abs(x));
    const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return std.math.copysign(1 - poly * @exp(-x * x), x);
}

pub fn unary(kind: ir.UnaryKind, x: f32) f32 {
    return switch (kind) {
        .neg => -x,
        .abs => @abs(x),
        .exp => @exp(x),
        .log => @log(x),
        .sqrt => @sqrt(x),
        .rsqrt => 1 / @sqrt(x),
        .sin => @sin(x),
        .cos => @cos(x),
        .tanh => std.math.tanh(x),
        .sigmoid => 1 / (1 + @exp(-x)),
        .silu => x / (1 + @exp(-x)),
        .gelu => 0.5 * x * (1 + erf(x * 0.7071067812)),
        .relu => @max(0, x),
        .erf => erf(x),
        .softplus => @max(x, 0) + std.math.log1p(@exp(-@abs(x))),
        .cast => x,
    };
}

fn unaryVec(kind: ir.UnaryKind, v: Vec) Vec {
    return switch (kind) {
        .neg => -v,
        .abs => @abs(v),
        .exp => @exp(v),
        .log => @log(v),
        .sqrt => @sqrt(v),
        .rsqrt => broadcast(1) / @sqrt(v),
        .sin => @sin(v),
        .cos => @cos(v),
        .sigmoid => broadcast(1) / (broadcast(1) + @exp(-v)),
        .silu => v / (broadcast(1) + @exp(-v)),
        .relu => @max(broadcast(0), v),
        .cast => v,
        .tanh, .gelu, .erf, .softplus => blk: {
            var out: Vec = undefined;
            inline for (0..lanes) |j| out[j] = unary(kind, v[j]);
            break :blk out;
        },
    };
}

fn binary(kind: ir.BinaryKind, a: f32, b: f32) f32 {
    return switch (kind) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b,
        .max => @max(a, b),
        .min => @min(a, b),
        .pow => std.math.pow(f32, a, b),
    };
}

fn binaryVec(kind: ir.BinaryKind, a: Vec, b: Vec) Vec {
    return switch (kind) {
        .add => a + b,
        .sub => a - b,
        .mul => a * b,
        .div => a / b,
        .max => @max(a, b),
        .min => @min(a, b),
        .pow => blk: {
            var out: Vec = undefined;
            inline for (0..lanes) |j| out[j] = binary(kind, a[j], b[j]);
            break :blk out;
        },
    };
}

fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const rounded = if (bits & 0x7fffffff > 0x7f800000)
        bits | 0x00400000
    else
        bits +% (0x7fff + ((bits >> 16) & 1));
    return @bitCast(rounded & 0xffff0000);
}

const Epilogue = struct {
    chain: contract.EpilogueChain,
    bindings: contract.Bindings,
    buffers: []const []const f32,

    fn init(spec: CodegenSpec, buffers: Buffers, output_count: usize, channels: usize) Error!Epilogue {
        const chain = spec.epilogue();
        const bindings = try contract.epilogueBindings(chain);
        if (buffers.epilogue.len < bindings.len) return error.InvalidBufferSize;
        for (chain.slice()) |op| {
            const id = contract.bindingValue(op) orelse continue;
            const count = if (op == .add_residual) output_count else channels;
            if (buffers.epilogue[bindings.index(id).?].len < count) return error.InvalidBufferSize;
        }
        return .{ .chain = chain, .bindings = bindings, .buffers = buffers.epilogue };
    }

    fn apply(ep: Epilogue, value: f32, i: usize, ch: usize) f32 {
        var v = value;
        for (ep.chain.slice()) |op| {
            v = switch (op) {
                .unary => |kind| unary(kind, v),
                .add_bias => |id| v + ep.buffers[ep.bindings.index(id).?][ch],
                .mul_scale => |id| v * ep.buffers[ep.bindings.index(id).?][ch],
                .add_residual => |id| v + ep.buffers[ep.bindings.index(id).?][i],
                .clamp => |p| @min(@max(v, p.lo), p.hi),
                .softcap => |f| f * std.math.tanh(v / f),
                .cast => |dtype| switch (dtype) {
                    .f32 => v,
                    .f16 => @floatCast(@as(f16, @floatCast(v))),
                    .bf16 => roundBf16(v),
                    else => unreachable,
                },
                .orth_transform => v,
                .quant_pack => unreachable,
            };
        }
        return v;
    }
};

const dag = contract.fused_dag;

/// Positional byte buffers (outputs first), with the same non-aliasing ABI
/// as the GPU emitter. Validate every buffer before writing any output.
pub fn runDag(p: *const dag.Dag, buffers: []const []u8) Error!void {
    const layout = try p.layout();
    if (buffers.len != p.binding_count) return error.InvalidBufferSize;
    for (buffers, layout.sizes[0..p.binding_count]) |buf, size| if (buf.len < size) return error.InvalidBufferSize;
    var e: DagSimd = .{ .buffers = buffers };
    var walker: dag.Evaluate(DagSimd) = .{ .emitter = &e, .dag = p };
    for (p.roots(), buffers[0..p.output_count]) |root, output| {
        const n: usize = p.instructions[root].len;
        var first: usize = 0;
        while (first < n) : (first += lanes) {
            var indices: DagSimd.Index = undefined;
            inline for (0..lanes) |j| indices[j] = @intCast(@min(first + j, n - 1));
            walker.used = 0;
            const v: [lanes]f32 = walker.eval(root, indices) catch unreachable; // validated expansion and infallible vector operations
            for (0..@min(n - first, lanes)) |j| std.mem.writeInt(u32, output[(first + j) * 4 ..][0..4], @bitCast(v[j]), .little);
        }
    }
}

const DagSimd = struct {
    pub const Index = @Vector(lanes, u32);
    pub const Float = Vec;
    pub const symbolic = false;
    const Pred = @Vector(lanes, bool);
    buffers: []const []u8,

    pub fn index(_: *DagSimd, n: u32) error{}!Index {
        return @splat(n);
    }
    pub fn imm(e: *DagSimd, op: dag.IndexOp, x: Index, k: u32) error{}!Index {
        return e.ix(op, x, @splat(k));
    }
    pub fn ix(_: *DagSimd, op: dag.IndexOp, x: Index, y: Index) error{}!Index {
        return switch (op) {
            .add => x +% y,
            .sub => x -% y,
            .mul => x *% y,
            .div => x / y,
            .mod => x % y,
        };
    }
    pub fn lt(_: *DagSimd, x: Index, k: u32) error{}!Pred {
        return x < @as(Index, @splat(k));
    }
    pub fn chooseIndex(_: *DagSimd, p: Pred, yes: Index, no: Index) error{}!Index {
        return @select(u32, p, yes, no);
    }
    pub fn chooseFloat(_: *DagSimd, p: Pred, yes: Vec, no: Vec) error{}!Vec {
        return @select(f32, p, yes, no);
    }
    pub fn loadIndex(e: *DagSimd, slot: u8, at: Index) error{}!Index {
        var v: Index = undefined;
        inline for (0..lanes) |j| v[j] = std.mem.readInt(u32, e.buffers[slot][@as(usize, at[j]) * 4 ..][0..4], .little);
        return v;
    }
    pub fn load(e: *DagSimd, slot: u8, ty: dag.LoadType, at: Index) error{}!Vec {
        return switch (ty) {
            .f32 => @bitCast(try e.loadIndex(slot, at)),
            .u32 => @floatFromInt(try e.loadIndex(slot, at)),
            .f16, .bf16 => blk: {
                var v: Vec = undefined;
                inline for (0..lanes) |j| {
                    const h = little16(e.buffers[slot], @as(usize, at[j]) * 2);
                    v[j] = if (ty == .f16) half(h) else @bitCast(@as(u32, h) << 16);
                }
                break :blk v;
            },
        };
    }
    pub fn literal(_: *DagSimd, x: f32) error{}!Vec {
        return @splat(x);
    }
    pub fn unaryOp(_: *DagSimd, op: ir.UnaryKind, x: Vec) error{}!Vec {
        return unaryVec(op, x);
    }
    pub fn binaryOp(_: *DagSimd, op: ir.BinaryKind, x: Vec, y: Vec) error{}!Vec {
        return binaryVec(op, x, y);
    }
    pub fn castOp(_: *DagSimd, ty: ir.DType, x: Vec) error{}!Vec {
        return switch (ty) {
            .f32 => x,
            .f16 => @floatCast(@as(@Vector(lanes, f16), @floatCast(x))),
            .bf16 => blk: {
                var r: Vec = undefined;
                inline for (0..lanes) |j| r[j] = roundBf16(x[j]);
                break :blk r;
            },
            else => unreachable,
        };
    }
    pub fn where(e: *DagSimd, cond: Vec, yes: Vec, no: Vec) error{}!Vec {
        return e.chooseFloat(cond != @as(Vec, @splat(0)), yes, no);
    }
};

/// Execute one validated kernel into caller-owned slices. Short buffers or
/// unsupported lowering operations are rejected before any output is written.
pub fn run(spec: KernelSpec, b: Buffers) Error!void {
    return runCodegen(spec.codegen(), b);
}

/// Execute the full operator contract with caller-owned buffers.
pub fn runCodegen(spec: CodegenSpec, b: Buffers) Error!void {
    const n: usize = try spec.outputLen();
    if (spec == .tensor) return tensor(spec.tensor, b, n);
    if (spec == .reduce_norm and spec.reduce_norm.kind == .argmax) {
        if (b.out_indices.len < n) return error.InvalidBufferSize;
    } else if (b.out.len < n) return error.InvalidBufferSize;
    const ch: usize = switch (spec) {
        .matvec_quant => |p| p.n,
        .matmul_tiled => |p| p.n,
        .conv2d_direct => |p| p.out_c,
        .conv_nd => |p| p.out_c,
        .elementwise => |p| if (p.channels == 0) p.count else p.channels,
        else => 0,
    };
    const ep = try Epilogue.init(spec, b, n, ch);
    switch (spec) {
        .matvec_quant => |p| {
            if (p.codec_id == .lbf11) return projectLbf11(1, p.k, p.n, b, ep);
            const layout = try MatrixLayout.init(p.codec_id, p.k, p.n);
            if (b.weights.len < layout.bytes or b.input.len < p.k) return error.InvalidBufferSize;
            if (layout.exl3) |tiles| {
                tiles.project(1, b.weights, b.input, b.out, ep, null);
            } else switch (p.codec_id) {
                inline .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k, .ternary_i2_s, .ternary_tq1_0, .ternary_tq2_0, .fp8_e4m3, .fp8_e5m2, .nvfp4_e2m1, .mxfp4_e2m1 => |c| matvec(c, p, layout.row_bytes, b, ep),
                else => return error.UnsupportedCodec,
            }
        },
        .matmul_tiled => |p| {
            if (p.codec_id == .lbf11) return projectLbf11(p.m, p.k, p.n, b, ep);
            const layout = try MatrixLayout.init(p.codec_id, p.k, p.n);
            if (b.weights.len < layout.bytes or b.input.len < try bufferProduct(p.m, p.k)) return error.InvalidBufferSize;
            if (layout.exl3) |tiles| {
                tiles.project(p.m, b.weights, b.input, b.out, ep, null);
            } else switch (p.codec_id) {
                inline .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k, .ternary_i2_s, .ternary_tq1_0, .ternary_tq2_0, .fp8_e4m3, .fp8_e5m2, .nvfp4_e2m1, .mxfp4_e2m1 => |c| matmul(c, p, layout.row_bytes, b, ep),
                else => return error.UnsupportedCodec,
            }
        },
        .grouped_matmul => |p| try groupedMatmul(p, b),
        .orth_transform => |p| {
            if (b.input.len < n) return error.InvalidBufferSize;
            orthTransform(p, b);
        },
        .scan_linear => |p| try scan(p, b, n),
        .sdpa => |p| try attention(p, b),
        .conv2d_direct => |p| {
            if (b.input.len < @as(usize, p.batch) * p.in_c * p.in_h * p.in_w or
                b.rhs.len < @as(usize, p.out_c) * (p.in_c / p.groups) * p.kh * p.kw) return error.InvalidBufferSize;
            conv(p, b, ep);
        },
        .conv_nd => |p| {
            const l = try p.layout();
            if (b.input.len < l.input_len or b.rhs.len < l.weight_len) return error.InvalidBufferSize;
            if (p.attr.transposed) convNd(true, p, l, b, ep) else convNd(false, p, l, b, ep);
        },
        .fft => |p| {
            const l = try p.layout();
            if (b.input.len < l.input_len) return error.InvalidBufferSize;
            fft(p, l, b);
        },
        .scatter_add => |p| try scatterAdd(p, b),
        .loop_region => |p| try loopRegion(p, b, n),
        .upsample_nd => |p| {
            const l = try p.layout();
            if (b.input.len < l.input_len) return error.InvalidBufferSize;
            upsampleNd(p, l, b);
        },
        .elementwise => |p| {
            const rhs_len = switch (p.op) {
                .unary => 0,
                .binary => p.rhsBroadcast().inputLen(p.count),
                .rope => |width| width,
                .swiglu => p.count,
            };
            if (b.input.len < p.lhsBroadcast().inputLen(p.count) or b.rhs.len < rhs_len) return error.InvalidBufferSize;
            elementwise(p, b, ep, ch);
        },
        .reduce_norm => |p| {
            if (b.input.len < @as(usize, p.rows) * p.width) return error.InvalidBufferSize;
            reduce(p, b);
        },
        .sdpa_decode => |p| {
            const keys = if (p.position_slot) blk: {
                if (b.indices.len == 0) return error.InvalidBufferSize;
                break :blk @min(b.indices[0], p.tokens - 1) + 1;
            } else if (p.runtime_visible) @min(p.keyCount(), b.visible orelse return error.InvalidShape) else p.keyCount();
            const kv_rows = @as(usize, keys) * p.kv_heads;
            if (b.input.len < @as(usize, p.q_heads) * p.head_dim) return error.InvalidBufferSize;
            if (p.kv_dtype == .f32) {
                if (b.rhs.len < kv_rows * p.head_dim or b.values.len < kv_rows * p.valueWidth()) return error.InvalidBufferSize;
                sdpa(null, p, b, keys);
            } else {
                if (b.packed_k.len < kv_rows * p.head_dim * 2 or b.packed_v.len < kv_rows * p.valueWidth() * 2) return error.InvalidBufferSize;
                if (p.kv_dtype == .f16) sdpa(.f16, p, b, keys) else sdpa(.bf16, p, b, keys);
            }
        },
        .gather => |p| {
            if (b.input.len < @as(usize, p.rows) * p.width or b.indices.len < p.count) return error.InvalidBufferSize;
            for (b.indices[0..p.count], 0..) |index, i| {
                const dst = b.out[i * p.width ..][0..p.width];
                if (index >= p.rows) @memset(dst, 0) else @memcpy(dst, b.input[@as(usize, index) * p.width ..][0..p.width]);
            }
        },
        .tensor => unreachable,
        .probe_bandwidth => {
            if (b.input.len < n) return error.InvalidBufferSize;
            @memcpy(b.out[0..n], b.input[0..n]);
        },
        .probe_fma => |p| {
            if (b.input.len < n) return error.InvalidBufferSize;
            var i: usize = 0;
            while (n - i >= lanes) : (i += lanes) {
                var v = load(b.input, i);
                for (0..p.iterations) |_| v = @mulAdd(Vec, v, broadcast(0.99991), broadcast(0.00017));
                store(b.out, i, v);
            }
            for (i..n) |j| {
                var v = b.input[j];
                for (0..p.iterations) |_| v = @mulAdd(f32, v, 0.99991, 0.00017);
                b.out[j] = v;
            }
        },
    }
}

fn tensor(t: contract.Tensor, b: Buffers, n: usize) Error!void {
    if (t == .copy and b.input_u32.len != 0) {
        if (b.input_u32.len < n or b.out_indices.len < n) return error.InvalidBufferSize;
        @memcpy(b.out_indices[0..n], b.input_u32[0..n]);
        return;
    }
    if (t == .cache_append and t.cache_append.dtype != .f32) {
        const p = t.cache_append;
        if (b.packed_out.len < n * 2 or b.input.len < try p.inputLen() or b.indices.len == 0) return error.InvalidBufferSize;
        const first: usize = b.indices[0] % p.capacity;
        for (0..p.rows) |row| {
            const base = (first + row) % p.capacity * p.width * 2;
            for (b.input[row * p.input_stride ..][0..p.width], 0..) |x, i| {
                const bits: u16 = if (p.dtype == .f16) @bitCast(@as(f16, @floatCast(x))) else @truncate(@as(u32, @bitCast(roundBf16(x))) >> 16);
                std.mem.writeInt(u16, b.packed_out[base + 2 * i ..][0..2], bits, .little);
            }
        }
        return;
    }
    if (b.out.len < n) return error.InvalidBufferSize;
    switch (t) {
        .copy => {
            if (b.input.len < n) return error.InvalidBufferSize;
            @memcpy(b.out[0..n], b.input[0..n]);
        },
        .u32_to_f32 => {
            if (b.input_u32.len < n) return error.InvalidBufferSize;
            var i: usize = 0;
            while (n - i >= lanes) : (i += lanes) {
                const words: @Vector(lanes, u32) = b.input_u32[i..][0..lanes].*;
                store(b.out, i, @floatFromInt(words));
            }
            for (i..n) |j| b.out[j] = @floatFromInt(b.input_u32[j]);
        },
        .decode => |p| {
            if (p.codec_id == .lbf11) return lbf11.dequantRow(b.weights, b.out[0..n]);
            const layout = try MatrixLayout.init(p.codec_id, p.width, p.rows);
            if (b.weights.len < layout.bytes) return error.InvalidBufferSize;
            if (layout.exl3) |tiles| {
                tiles.decodeMatrix(b.weights, b.out);
            } else for (0..p.rows) |i| {
                try decodeRow(p.codec_id, b.weights[i * layout.row_bytes ..][0..layout.row_bytes], b.out[i * p.width ..][0..p.width]);
            }
        },
        .gather_rows => |p| {
            if (b.indices.len < p.count) return error.InvalidBufferSize;
            const dense = p.codec_id == .f32;
            const stream = if (p.codec_id == .lbf11) try lbf11.Stream.init(b.weights, @as(usize, p.rows) * p.width) else null;
            const layout = if (dense or stream != null) null else try MatrixLayout.init(p.codec_id, p.width, p.rows);
            if (dense) {
                if (b.input.len < try bufferProduct(p.rows, p.width)) return error.InvalidBufferSize;
            } else if (layout) |l| {
                if (b.weights.len < l.bytes) return error.InvalidBufferSize;
            }
            for (b.indices[0..p.count], 0..) |row, i| {
                const dst = b.out[i * p.width ..][0..p.width];
                if (row >= p.rows) {
                    @memset(dst, 0);
                } else if (dense) {
                    @memcpy(dst, b.input[@as(usize, row) * p.width ..][0..p.width]);
                } else if (stream) |s| {
                    const blocks = p.width / lbf11.block_elems;
                    for (0..blocks) |j| lbf11.unpackBlock(s.block(@as(usize, row) * blocks + j), dst[j * lbf11.block_elems ..]);
                } else if (layout.?.exl3) |tiles| {
                    tiles.decodeLogicalRow(b.weights, row, dst);
                } else {
                    const row_bytes = layout.?.row_bytes;
                    try decodeRow(p.codec_id, b.weights[@as(usize, row) * row_bytes ..][0..row_bytes], dst);
                }
            }
        },
        .gather_last => |p| {
            const input_stride = @as(usize, p.width) * p.inner;
            const output_stride = @as(usize, p.count) * p.inner;
            if (b.input.len < p.rows * input_stride or b.indices.len < p.count) return error.InvalidBufferSize;
            for (0..p.rows) |row| {
                const src = b.input[row * input_stride ..][0..input_stride];
                const dst = b.out[row * output_stride ..][0..output_stride];
                for (b.indices[0..p.count], 0..) |raw, i| {
                    const col = if (p.signed and raw & 0x80000000 != 0) raw +% p.width else raw;
                    const lane = dst[i * p.inner ..][0..p.inner];
                    if (col < p.width) @memcpy(lane, src[@as(usize, col) * p.inner ..][0..p.inner]) else @memset(lane, 0);
                }
            }
        },
        .concat_last => |p| {
            if (b.input.len < @as(usize, p.rows) * p.left or b.rhs.len < @as(usize, p.rows) * p.right) return error.InvalidBufferSize;
            const width = p.left + p.right;
            for (0..p.rows) |row| {
                const dst = b.out[row * width ..][0..width];
                @memcpy(dst[0..p.left], b.input[row * p.left ..][0..p.left]);
                @memcpy(dst[p.left..], b.rhs[row * p.right ..][0..p.right]);
            }
        },
        inline .reduce_sum, .reduce_max => |p, op| {
            if (b.input.len < @as(usize, p.outer) * p.width * p.inner) return error.InvalidBufferSize;
            tensorReduce(p, b, op == .reduce_max);
        },
        .cache_append => |p| {
            if (b.input.len < try p.inputLen() or b.indices.len == 0) return error.InvalidBufferSize;
            const first: usize = b.indices[0] % p.capacity;
            for (0..p.rows) |row| {
                const base = (first + row) % p.capacity * p.width;
                @memcpy(b.out[base..][0..p.width], b.input[row * p.input_stride ..][0..p.width]);
            }
        },
    }
}

fn tensorReduce(p: contract.TensorReduce, b: Buffers, comptime maximum: bool) void {
    const init = if (maximum) -std.math.inf(f32) else 0;
    const stride: usize = p.inner;
    for (0..p.outer) |row| {
        const x = b.input[row * p.width * stride ..][0 .. p.width * stride];
        const dst = b.out[row * stride ..][0..stride];
        if (stride == 1) {
            dst[0] = if (maximum) peak(x) else total(x, false, 0);
            continue;
        }
        var j: usize = 0;
        while (stride - j >= lanes) : (j += lanes) {
            var acc = broadcast(init);
            for (0..p.width) |col| {
                const value = load(x, col * stride + j);
                acc = if (maximum) @max(acc, value) else acc + value;
            }
            store(dst, j, acc);
        }
        for (j..stride) |i| {
            var acc: f32 = init;
            for (0..p.width) |col| {
                const value = x[col * stride + i];
                acc = if (maximum) @max(acc, value) else acc + value;
            }
            dst[i] = acc;
        }
    }
}

const MatrixLayout = struct {
    bytes: usize,
    row_bytes: usize = 0,
    exl3: ?Exl3 = null,

    fn init(codec: CodecId, k: u32, n: u32) Error!MatrixLayout {
        const bytes = try contract.matrixBytes(codec, k, n);
        if (quant.exl3Rate(codec)) |rate| {
            return .{ .bytes = bytes, .exl3 = .{
                .k = k,
                .n = n,
                .tile_bytes = Exl3.side * @as(usize, rate),
                .decode = try referenceDecoder(codec),
            } };
        }
        return .{ .bytes = bytes, .row_bytes = bytes / n };
    }
};

const Exl3 = struct {
    const side = 16;
    const Tile = [side * side]f32;

    k: usize,
    n: usize,
    tile_bytes: usize,
    decode: Decoder,

    fn readTile(s: Exl3, packed_bytes: []const u8, kb: usize, nb: usize, tile: *Tile) void {
        const offset = (kb * (s.n / side) + nb) * s.tile_bytes;
        s.decode(packed_bytes[offset..][0..s.tile_bytes], tile) catch unreachable;
    }

    fn decodeMatrix(s: Exl3, packed_bytes: []const u8, dst: []f32) void {
        var tile: Tile = undefined;
        for (0..s.k / side) |kb| for (0..s.n / side) |nb| {
            s.readTile(packed_bytes, kb, nb, &tile);
            for (0..side) |n| for (0..side) |k| {
                dst[(nb * side + n) * s.k + kb * side + k] = tile[k * side + n];
            };
        };
    }

    fn decodeLogicalRow(s: Exl3, packed_bytes: []const u8, row: usize, dst: []f32) void {
        var tile: Tile = undefined;
        for (0..s.k / side) |kb| {
            s.readTile(packed_bytes, kb, row / side, &tile);
            for (0..side) |k| dst[kb * side + k] = tile[k * side + row % side];
        }
    }

    fn project(s: Exl3, m: usize, packed_bytes: []const u8, input: []const f32, out: []f32, ep: ?Epilogue, route: ?f32) void {
        // Decode one [K=16,N=16] tile at a time, reusing it for up to four
        // activation rows. SIMD lanes are contiguous output channels.
        const batch_rows = 4;
        const vectors = side / lanes;
        var tile: Tile = undefined;
        var mb: usize = 0;
        while (mb < m) : (mb += @min(batch_rows, m - mb)) {
            const rows = @min(batch_rows, m - mb);
            for (0..s.n / side) |nb| {
                var acc: [batch_rows][vectors]Vec = @splat(@splat(broadcast(0)));
                for (0..s.k / side) |kb| {
                    s.readTile(packed_bytes, kb, nb, &tile);
                    for (0..side) |k| {
                        inline for (0..vectors) |v| {
                            const w = load(&tile, k * side + v * lanes);
                            for (0..rows) |r| {
                                const x = input[(mb + r) * s.k + kb * side + k];
                                acc[r][v] = @mulAdd(Vec, broadcast(x), w, acc[r][v]);
                            }
                        }
                    }
                }
                for (0..rows) |r| {
                    inline for (0..vectors) |v| {
                        const ch = nb * side + v * lanes;
                        const i = (mb + r) * s.n + ch;
                        if (route) |a| {
                            store(out, i, @mulAdd(Vec, broadcast(a), acc[r][v], load(out, i)));
                        } else if (ep != null and ep.?.chain.len != 0) {
                            inline for (0..lanes) |l| out[i + l] = ep.?.apply(acc[r][v][l], i + l, ch + l);
                        } else store(out, i, acc[r][v]);
                    }
                }
            }
        }
    }
};

fn groupedMatmul(p: contract.GroupedMatmul, b: Buffers) Error!void {
    const layout = try MatrixLayout.init(p.codec_id, p.k, p.n);
    const routes = try bufferProduct(p.tokens, p.top_k);
    if (b.input.len < try bufferProduct(p.tokens, p.k) or b.weights.len < try bufferProduct(p.experts, layout.bytes) or
        b.indices.len < routes or (p.weighted_reduce and b.rhs.len < routes)) return error.InvalidBufferSize;
    if (layout.exl3 != null) {
        grouped(null, p, layout, b);
    } else switch (p.codec_id) {
        inline .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k, .ternary_i2_s, .ternary_tq1_0, .ternary_tq2_0, .fp8_e4m3, .fp8_e5m2, .nvfp4_e2m1, .mxfp4_e2m1 => |c| grouped(c, p, layout, b),
        else => return error.UnsupportedCodec,
    }
}

fn grouped(comptime c: ?CodecId, p: contract.GroupedMatmul, layout: MatrixLayout, b: Buffers) void {
    for (0..p.tokens) |t| {
        const x = b.input[t * p.k ..][0..p.k];
        if (p.weighted_reduce) @memset(b.out[t * p.n ..][0..p.n], 0);
        for (0..p.top_k) |r| {
            const i = t * p.top_k + r;
            const dst = b.out[(if (p.weighted_reduce) t else i) * p.n ..][0..p.n];
            const expert = b.indices[i];
            if (expert >= p.experts) {
                if (!p.weighted_reduce) @memset(dst, 0);
                continue;
            }
            const route = if (p.weighted_reduce) b.rhs[i] else null;
            const packed_bytes = b.weights[@as(usize, expert) * layout.bytes ..][0..layout.bytes];
            if (c) |codec| {
                for (dst, 0..) |*y, n| {
                    const w = packed_bytes[n * layout.row_bytes ..][0..layout.row_bytes];
                    const v = weightDot(codec, x, w, 0, p.k);
                    y.* = if (route) |a| @mulAdd(f32, a, v, y.*) else v;
                }
            } else layout.exl3.?.project(1, packed_bytes, x, dst, null, route);
        }
    }
}

fn referenceBlocks(comptime c: CodecId) bool {
    return switch (c) {
        .ternary_i2_s, .ternary_tq1_0, .ternary_tq2_0, .fp8_e4m3, .fp8_e5m2, .nvfp4_e2m1, .mxfp4_e2m1 => true,
        else => false,
    };
}

fn weightVec(comptime c: CodecId, w: []const u8, j: usize) Vec {
    var q: Vec = undefined;
    inline for (0..lanes) |l| q[l] = weight(c, w, j + l);
    return q;
}

fn weightDot(comptime c: CodecId, x: []const f32, w: []const u8, begin: usize, end: usize) f32 {
    if (comptime referenceBlocks(c)) {
        const desc = comptime quant.lookup(c).?;
        const elems = desc.geometry.block_elems;
        const bytes = desc.geometry.block_bytes;
        const chunk = ((lanes + elems - 1) / elems) * elems;
        var decoded: [chunk]f32 = undefined;
        var sum: f32 = 0;
        var j = begin;
        while (j < end) {
            const block = j / elems * bytes;
            const offset = j % elems;
            const span = @min(end - j, chunk - offset);
            const blocks = (offset + span + elems - 1) / elems;
            desc.dequant_row.?(w[block..][0 .. blocks * bytes], decoded[0 .. blocks * elems]) catch unreachable;
            sum += dot(x[j..][0..span], decoded[offset..][0..span]);
            j += span;
        }
        return sum;
    }
    var accum = broadcast(0);
    var j = begin;
    while (end - j >= lanes) : (j += lanes) accum = @mulAdd(Vec, load(x, j), weightVec(c, w, j), accum);
    var sum = @reduce(.Add, accum);
    while (j < end) : (j += 1) sum = @mulAdd(f32, x[j], weight(c, w, j), sum);
    return sum;
}

fn projectLbf11(m: usize, k: usize, n: usize, b: Buffers, ep: Epilogue) Error!void {
    if (b.input.len < try bufferProduct(m, k)) return error.InvalidBufferSize;
    const s = try lbf11.Stream.init(b.weights, k * n);
    const blocks = k / lbf11.block_elems;
    // Reuse each small decoded block across up to four activation rows. SIMD
    // lanes contract K; no temporary whole weight row or matrix is allocated.
    var decoded: [lbf11.block_elems]f32 = undefined;
    var mb: usize = 0;
    while (mb < m) {
        const rows = @min(4, m - mb);
        for (0..n) |ch| {
            var acc: [4]Vec = @splat(broadcast(0));
            for (0..blocks) |j| {
                lbf11.unpackBlock(s.block(ch * blocks + j), &decoded);
                inline for (0..lbf11.block_elems / lanes) |v| {
                    const w = load(&decoded, v * lanes);
                    for (0..rows) |r| {
                        const x = load(b.input, (mb + r) * k + j * lbf11.block_elems + v * lanes);
                        acc[r] = @mulAdd(Vec, x, w, acc[r]);
                    }
                }
            }
            for (0..rows) |r| {
                const i = (mb + r) * n + ch;
                b.out[i] = ep.apply(@reduce(.Add, acc[r]), i, ch);
            }
        }
        mb += rows;
    }
}

fn matvec(comptime c: CodecId, p: contract.Matvec, row_bytes: usize, b: Buffers, ep: Epilogue) void {
    for (0..p.n) |i| {
        const row = b.weights[i * row_bytes ..][0..row_bytes];
        // Split-K is a GPU schedule, not a change to the host contraction.
        b.out[i] = ep.apply(weightDot(c, b.input, row, 0, p.k), i, i);
    }
}

fn matmul(comptime c: CodecId, p: contract.Matmul, row_bytes: usize, b: Buffers, ep: Epilogue) void {
    // Reference decoding works on whole blocks. Avoid repeatedly decoding
    // a block when the supplied GPU tile_k is smaller than the block.
    if (comptime referenceBlocks(c)) {
        for (0..p.m) |m| for (0..p.n) |n| {
            const x = b.input[m * p.k ..][0..p.k];
            const w = b.weights[n * row_bytes ..][0..row_bytes];
            const i = m * p.n + n;
            b.out[i] = ep.apply(weightDot(c, x, w, 0, p.k), i, n);
        };
        return;
    }
    var mb: usize = 0;
    while (mb < p.m) {
        const me = mb + @min(p.tile_m, p.m - mb);
        var nb: usize = 0;
        while (nb < p.n) {
            const ne = nb + @min(p.tile_n, p.n - nb);
            for (mb..me) |m| @memset(b.out[m * p.n + nb .. m * p.n + ne], 0);
            var kb: usize = 0;
            while (kb < p.k) {
                const ke = kb + @min(p.tile_k, p.k - kb);
                for (nb..ne) |n| {
                    const w = b.weights[n * row_bytes ..][0..row_bytes];
                    for (mb..me) |m| b.out[m * p.n + n] += weightDot(c, b.input[m * p.k ..][0..p.k], w, kb, ke);
                }
                kb = ke;
            }
            for (mb..me) |m| for (nb..ne) |n| {
                const i = m * p.n + n;
                b.out[i] = ep.apply(b.out[i], i, n);
            };
            nb = ne;
        }
        mb = me;
    }
}

fn conv(p: contract.Conv2d, b: Buffers, ep: Epilogue) void {
    const oh, const ow = p.outShape() catch unreachable;
    const icg = p.in_c / p.groups;
    const ocg = p.out_c / p.groups;
    for (0..p.batch) |batch| for (0..p.out_c) |oc| for (0..oh) |oy| for (0..ow) |ox| {
        var acc = broadcast(0);
        var tail: f32 = 0;
        const x0 = ox * p.stride[1];
        const z0 = p.pad[1] -| x0;
        const z1 = @min(p.kw, (@as(usize, p.in_w) + p.pad[1]) -| x0);
        for (0..icg) |c| for (0..p.kh) |y| {
            const py = oy * p.stride[0] + y;
            if (py < p.pad[0] or py - p.pad[0] >= p.in_h or z0 >= z1) continue;
            const xi = ((batch * p.in_c + oc / ocg * icg + c) * p.in_h + (py - p.pad[0])) * p.in_w + (x0 + z0 - p.pad[1]);
            const wi = ((oc * icg + c) * p.kh + y) * p.kw + z0;
            const span = z1 - z0;
            var j: usize = 0;
            while (span - j >= lanes) : (j += lanes) acc = @mulAdd(Vec, load(b.input, xi + j), load(b.rhs, wi + j), acc);
            while (j < span) : (j += 1) tail = @mulAdd(f32, b.input[xi + j], b.rhs[wi + j], tail);
        };
        const i = ((batch * p.out_c + oc) * oh + oy) * ow + ox;
        b.out[i] = ep.apply(@reduce(.Add, acc) + tail, i, oc);
    };
}

// Map an output coordinate and filter tap to an input coordinate. A
// transposed convolution gathers only positions that land on the stride grid.
fn convNdCoord(comptime transposed: bool, out: usize, tap: usize, stride: usize, pad: usize, input: usize) ?usize {
    const pos = if (transposed) out + pad else out * stride + tap;
    const base = if (transposed) tap else pad;
    if (pos < base) return null;
    const offset = pos - base;
    if (transposed and offset % stride != 0) return null;
    const x = if (transposed) offset / stride else offset;
    return if (x < input) x else null;
}

fn convNdRow(comptime transposed: bool, dst: []f32, src: []const f32, w: f32, tap: usize, stride: usize, pad: usize) void {
    if (stride == 1) {
        // Both directions have a contiguous valid span at unit stride, even
        // for a dilated filter. Never multiply a padded zero by the weight.
        const plus = if (transposed) pad else tap;
        const minus = if (transposed) tap else pad;
        const sx = plus -| minus;
        const dx = minus -| plus;
        const count = @min(src.len -| sx, dst.len -| dx);
        var j: usize = 0;
        while (count - j >= lanes) : (j += lanes) {
            store(dst, dx + j, @mulAdd(Vec, load(src, sx + j), broadcast(w), load(dst, dx + j)));
        }
        for (j..count) |x| dst[dx + x] = @mulAdd(f32, src[sx + x], w, dst[dx + x]);
    } else {
        for (dst, 0..) |*y, x| {
            const ix = convNdCoord(transposed, x, tap, stride, pad, src.len) orelse continue;
            y.* = @mulAdd(f32, src[ix], w, y.*);
        }
    }
}

fn convNd(comptime transposed: bool, p: contract.ConvNd, l: contract.ConvNd.Layout, b: Buffers, ep: Epilogue) void {
    const icg = p.in_c / p.attr.groups;
    const ocg = p.out_c / p.attr.groups;
    const last = p.attr.spatial_rank - 1;
    const iw = l.in_spatial[last];
    const ow = l.out_spatial[last];
    const kw = l.kernel[last];
    @memset(b.out[0..l.output_len], 0);
    for (0..p.batch) |batch| for (0..p.out_c) |oc| {
        const out_base = (batch * p.out_c + oc) * l.out_plane;
        const dst = b.out[out_base..][0..l.out_plane];
        for (0..icg) |c| {
            const ic = oc / ocg * icg + c;
            const in_base = (batch * p.in_c + ic) * l.in_plane;
            const filter = if (transposed) ic * ocg + oc % ocg else oc * icg + c;
            const w_base = filter * l.kernel_plane;
            for (0..l.kernel_plane / kw) |kr| {
                rows: for (0..l.out_plane / ow) |row| {
                    var out_coords = row;
                    var kernel_coords = kr;
                    var input_row: usize = 0;
                    var input_stride: usize = iw;
                    var axis = last;
                    while (axis > 0) {
                        axis -= 1;
                        const x = out_coords % l.out_spatial[axis];
                        const tap = (kernel_coords % l.kernel[axis]) * p.attr.dilations[axis];
                        const ix = convNdCoord(transposed, x, tap, p.attr.strides[axis], p.attr.pads[axis], l.in_spatial[axis]) orelse continue :rows;
                        input_row += ix * input_stride;
                        input_stride *= l.in_spatial[axis];
                        out_coords /= l.out_spatial[axis];
                        kernel_coords /= l.kernel[axis];
                    }
                    const src = b.input[in_base + input_row ..][0..iw];
                    for (0..kw) |kx| {
                        convNdRow(transposed, dst[row * ow ..][0..ow], src, b.rhs[w_base + kr * kw + kx], kx * p.attr.dilations[last], p.attr.strides[last], p.attr.pads[last]);
                    }
                }
            }
        }
        if (ep.chain.len != 0) for (dst, 0..) |*y, i| {
            y.* = ep.apply(y.*, out_base + i, oc);
        };
    };
}

const Complex = struct { re: f32, im: f32 };

// Reduce 2*pi*k/n by integer quadrants, then evaluate on [0, pi/2).
// The Taylor remainders are well below f32 rounding error on that interval;
// unlike compiler trig intrinsics, this needs no external libm symbols.
fn fftPhase(k: usize, n: usize) struct { sin: f64, cos: f64 } {
    const turns = 4 * k;
    const x = (std.math.pi / 2.0) * @as(f64, @floatFromInt(turns % n)) / @as(f64, @floatFromInt(n));
    const z = x * x;
    const s = [8]f64{ 1.0 / 355687428096000.0, -1.0 / 1307674368000.0, 1.0 / 6227020800.0, -1.0 / 39916800.0, 1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0 };
    const c = [8]f64{ 1.0 / 20922789888000.0, -1.0 / 87178291200.0, 1.0 / 479001600.0, -1.0 / 3628800.0, 1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -1.0 / 2.0 };
    var s_poly: f64 = 0;
    var c_poly: f64 = 0;
    inline for (s, c) |sc, cc| {
        s_poly = z * s_poly + sc;
        c_poly = z * c_poly + cc;
    }
    const sin = x * (1 + z * s_poly);
    const cos = 1 + z * c_poly;
    return switch (turns / n) {
        0 => .{ .sin = sin, .cos = cos },
        1 => .{ .sin = cos, .cos = -sin },
        2 => .{ .sin = -sin, .cos = -cos },
        3 => .{ .sin = -cos, .cos = sin },
        else => unreachable,
    };
}

// Iterative decimation in time. Input is loaded in bit-reversed order, and
// each butterfly overwrites its two operands; output is in natural order.
fn fftButterflies(data: []Complex, twiddles: []const Complex, n: usize) void {
    var half_size: usize = 1;
    while (half_size < data.len) : (half_size *= 2) {
        const size = 2 * half_size;
        // Sample the N-point phase table at the stride for this stage.
        const phase_step = n / size;
        var base: usize = 0;
        while (base < data.len) : (base += size) {
            for (0..half_size) |j| {
                const w = twiddles[j * phase_step];
                const a = data[base + j];
                const b = data[base + j + half_size];
                const re = b.re * w.re - b.im * w.im;
                const im = b.re * w.im + b.im * w.re;
                data[base + j] = .{ .re = a.re + re, .im = a.im + im };
                data[base + j + half_size] = .{ .re = a.re - re, .im = a.im - im };
            }
        }
    }
}

// Join the short odd-radix set of partial DFTs for one natural-order bin.
// A half-turn negates the phase, so the butterflies and join can share the
// same half-size table without extra scratch space or per-frame trig.
fn fftBin(data: []const Complex, twiddles: []const Complex, k: usize, r: usize, q: usize) Complex {
    if (q == 1) return data[k];
    const offset = k % r;
    var sum = data[offset];
    for (1..q) |o| {
        const v = data[o * r + offset];
        const phase = o * k % data.len;
        const second_half = phase >= twiddles.len;
        const w = twiddles[if (second_half) phase - twiddles.len else phase];
        const re = v.re * w.re - v.im * w.im;
        const im = v.re * w.im + v.im * w.re;
        if (!second_half) {
            sum.re += re;
            sum.im += im;
        } else {
            sum.re -= re;
            sum.im -= im;
        }
    }
    return sum;
}

fn fft(p: contract.Fft, l: contract.Fft.Layout, b: Buffers) void {
    const n: usize = l.n;
    var window_buf: [contract.Fft.max_len]f32 = undefined;
    const window = window_buf[0..n];
    if (p.attr.window == .hann and n > 1) {
        for (window, 0..) |*w, i| {
            // sin(pi*i/N)^2 is the periodic Hann, without cancellation at 0.
            const s = fftPhase(i, 2 * n).sin;
            w.* = @floatCast(s * s);
        }
    } else @memset(window, 1);
    var twiddle_buf: [contract.Fft.max_len / 2]Complex = undefined;
    const twiddles = twiddle_buf[0 .. n / 2];
    for (twiddles, 0..) |*w, k| {
        const phase = fftPhase(k, n);
        w.* = .{ .re = @floatCast(phase.cos), .im = @floatCast(if (p.attr.inverse) phase.sin else -phase.sin) };
    }
    if (p.attr.inverse) {
        fftFrames(true, p, l, b, window, twiddles);
    } else fftFrames(false, p, l, b, window, twiddles);
}

fn fftFrames(comptime inverse: bool, p: contract.Fft, l: contract.Fft.Layout, b: Buffers, window: []const f32, twiddles: []const Complex) void {
    const n: usize = l.n;
    const r: usize = l.radix2_len;
    const q: usize = l.odd_radix;
    const components: usize = l.components;
    const time_words = @as(usize, l.signal_len) * components;
    const freq_words = 2 * @as(usize, l.bins);
    const reverse_shift: u5 = if (r == 1) 0 else @intCast(@clz(l.radix2_len - 1));
    var frame_buf: [contract.Fft.max_len]Complex = undefined;
    const data = frame_buf[0..n];
    // Inverse normalization is a rolling ring: once no future frame can
    // reach a sample, divide by the window-square sum and free its slot.
    var square_buf: [if (inverse) contract.Fft.max_len else 0]f32 = undefined;
    for (0..p.batch) |batch| {
        const time_base = batch * time_words;
        if (inverse) {
            @memset(b.out[time_base..][0..time_words], 0);
            @memset(square_buf[0..n], 0);
        }
        for (0..p.frames) |frame| {
            const start = frame * l.hop;
            const freq_base = (batch * p.frames + frame) * freq_words;
            // Split by residue modulo Q, bit-reversing within each R-point block.
            for (0..n) |i| {
                const group = if (q == 1) 0 else i % q;
                const index: u32 = @intCast(if (q == 1) i else i / q);
                const j = group * r + (@bitReverse(index) >> reverse_shift);
                if (inverse) {
                    const mirror = i >= l.bins;
                    const bin = if (mirror) n - i else i;
                    const k = freq_base + 2 * bin;
                    const im = if (components == 1 and (i == 0 or i == n / 2)) 0 else b.input[k + 1];
                    data[j] = .{ .re = b.input[k], .im = if (mirror) -im else im };
                } else {
                    const k = time_base + (start + i) * components;
                    data[j] = .{ .re = b.input[k] * window[i], .im = if (components == 1) 0 else b.input[k + 1] * window[i] };
                }
            }
            for (0..q) |o| fftButterflies(data[o * r ..][0..r], twiddles, n);
            if (inverse) {
                const scale = 1 / float(n);
                for (window, 0..) |w, i| {
                    const v = fftBin(data, twiddles, i, r, q);
                    const k = time_base + (start + i) * components;
                    b.out[k] += v.re * scale * w;
                    if (components == 2) b.out[k + 1] += v.im * scale * w;
                    const slot = if (q == 1) (start + i) & (n - 1) else (start + i) % n;
                    square_buf[slot] += w * w;
                }
                const done = if (frame + 1 == p.frames) n else @min(l.hop, l.n);
                for (start..start + done) |i| {
                    const slot = if (q == 1) i & (n - 1) else i % n;
                    const norm = square_buf[slot];
                    square_buf[slot] = 0;
                    const k = time_base + i * components;
                    b.out[k] = if (norm == 0) 0 else b.out[k] / norm;
                    if (components == 2) b.out[k + 1] = if (norm == 0) 0 else b.out[k + 1] / norm;
                }
            } else {
                for (0..l.bins) |i| {
                    const v = fftBin(data, twiddles, i, r, q);
                    b.out[freq_base + 2 * i] = v.re;
                    b.out[freq_base + 2 * i + 1] = v.im;
                }
            }
        }
    }
}

fn scatterIndex(raw: u32, width: u32) ?usize {
    const wrapped = if (raw & 0x80000000 != 0) raw +% width else raw;
    return if (wrapped < width) wrapped else null;
}

fn scatterAdd(p: contract.ScatterAdd, b: Buffers) Error!void {
    const base_len, const update_len, const index_len = try p.inputLengths();
    if (b.input.len < base_len or b.rhs.len < update_len or b.indices.len < index_len) return error.InvalidBufferSize;
    @memcpy(b.out[0..base_len], b.input[0..base_len]);
    // Increasing update order preserves the exact addition sequence for each
    // destination. Vectorize only across independent inner lanes.
    for (0..p.outer) |outer| for (0..p.updates) |u| {
        const row = outer * p.updates + u;
        const update = row * p.inner;
        const dst = outer * p.width * p.inner;
        if (p.shared_indices) {
            const col = scatterIndex(b.indices[row], p.width) orelse continue;
            const base = dst + col * p.inner;
            var j: usize = 0;
            while (p.inner - j >= lanes) : (j += lanes) {
                store(b.out, base + j, load(b.out, base + j) + load(b.rhs, update + j));
            }
            for (j..p.inner) |i| b.out[base + i] += b.rhs[update + i];
        } else {
            for (0..p.inner) |i| {
                const col = scatterIndex(b.indices[update + i], p.width) orelse continue;
                b.out[dst + col * p.inner + i] += b.rhs[update + i];
            }
        }
    };
}

fn loopRegionChunk(comptime T: type, p: contract.LoopRegion, b: Buffers, i: usize) T {
    var carry = if (T == Vec) load(b.input, i) else b.input[i];
    var operands: [contract.LoopRegion.max_steps]T = undefined;
    var offset: usize = 0;
    for (p.steps[0..p.step_count], 0..) |step, j| if (step == .binary) {
        operands[j] = if (T == Vec) load(b.rhs, offset + i) else b.rhs[offset + i];
        offset += p.width;
    };
    const zero: T = if (T == Vec) broadcast(0) else 0;
    for (0..p.trips) |_| for (p.steps[0..p.step_count], 0..) |step, j| {
        carry = switch (step) {
            .unary => |op| switch (op) {
                .neg => -carry,
                .abs => @abs(carry),
                .relu => @max(carry, zero),
                else => unreachable,
            },
            .binary => |op| switch (op) {
                .add => carry + operands[j],
                .sub => carry - operands[j],
                .mul => carry * operands[j],
                .div => carry / operands[j],
                .max => @max(carry, operands[j]),
                .min => @min(carry, operands[j]),
                .pow => unreachable,
            },
        };
    };
    return carry;
}

fn loopRegion(p: contract.LoopRegion, b: Buffers, n: usize) Error!void {
    if (b.input.len < n or b.rhs.len < try bufferProduct(n, p.invariantCount())) return error.InvalidBufferSize;
    if (p.trips == 0) {
        @memcpy(b.out[0..n], b.input[0..n]);
        return;
    }
    var i: usize = 0;
    while (n - i >= lanes) : (i += lanes) store(b.out, i, loopRegionChunk(Vec, p, b, i));
    for (i..n) |j| b.out[j] = loopRegionChunk(f32, p, b, j);
}

const SampleAxis = struct {
    lo: usize,
    hi: usize,
    fraction: f32 = 0,

    fn nearest(attr: ir.ViewAttr, j: u32, i: u32, o: u32) SampleAxis {
        // Layout bounds 2*I*O to i32 max; no intermediate needs a wider integer.
        const num, const den = switch (attr.coordinate_mode) {
            .asymmetric => .{ j * i, o },
            .half_pixel => .{ ((2 * j + 1) * i) -| o, 2 * o },
            .align_corners => .{ j * (i - 1), @max(1, o - 1) },
        };
        const q = num / den;
        const r = num % den;
        const round_up = switch (attr.nearest_mode) {
            .floor => false,
            .ceil => r != 0,
            .round_prefer_floor => r > den - r,
            .round_prefer_ceil => r >= den - r,
        };
        const index = @min(q + @intFromBool(round_up), i - 1);
        return .{ .lo = index, .hi = index };
    }

    fn at(attr: ir.ViewAttr, x: usize, input: u32, output: u32) SampleAxis {
        if (attr.kind == .upsample_nearest) return nearest(attr, @intCast(x), input, output);
        const i: u64 = input;
        const o: u64 = output;
        const pos: u64 = x;
        const num, const den = switch (attr.coordinate_mode) {
            .asymmetric => .{ pos * i, o },
            .half_pixel => .{ ((2 * pos + 1) * i) -| o, 2 * o },
            .align_corners => .{ pos * (i - 1), @max(1, o - 1) },
        };
        const clamped = @min(num, (i - 1) * den);
        const lo: usize = @intCast(clamped / den);
        const rem = clamped % den;
        return .{ .lo = lo, .hi = lo + @intFromBool(rem != 0), .fraction = float(@intCast(rem)) / float(@intCast(den)) };
    }

    fn blend(s: SampleAxis, lo: f32, hi: f32) f32 {
        return (1 - s.fraction) * lo + s.fraction * hi;
    }
};

fn sampleLine(src: []const f32, z: SampleAxis) f32 {
    const lo = src[z.lo];
    return if (z.lo == z.hi) lo else z.blend(lo, src[z.hi]);
}

fn samplePlane(src: []const f32, pitch: usize, y: SampleAxis, z: SampleAxis) f32 {
    const lo = sampleLine(src[y.lo * pitch ..], z);
    return if (y.lo == y.hi) lo else y.blend(lo, sampleLine(src[y.hi * pitch ..], z));
}

fn upsampleNd(p: contract.UpsampleNd, l: contract.UpsampleNd.Layout, b: Buffers) void {
    const pitch: usize = l.input[2];
    const slab = @as(usize, l.input[1]) * pitch;
    for (0..p.planes) |plane| {
        const src = b.input[plane * l.in_plane ..][0..l.in_plane];
        const dst = b.out[plane * l.out_plane ..][0..l.out_plane];
        var i: usize = 0;
        for (0..l.output[0]) |x| {
            const a = SampleAxis.at(p.attr, x, l.input[0], l.output[0]);
            for (0..l.output[1]) |y| {
                const m = SampleAxis.at(p.attr, y, l.input[1], l.output[1]);
                for (0..l.output[2]) |z| {
                    const c = SampleAxis.at(p.attr, z, l.input[2], l.output[2]);
                    const lo = samplePlane(src[a.lo * slab ..], pitch, m, c);
                    dst[i] = if (a.lo == a.hi) lo else a.blend(lo, samplePlane(src[a.hi * slab ..], pitch, m, c));
                    i += 1;
                }
            }
        }
    }
}

fn orthTransform(p: contract.OrthTransform, b: Buffers) void {
    const width: usize = p.width();
    const norm = broadcast(1 / @sqrt(float(width)));
    // Normalized Walsh-Hadamard is its own inverse, in natural order.
    for (0..p.rows) |r| {
        const x = b.input[r * width ..][0..width];
        const y = b.out[r * width ..][0..width];
        var j: usize = 0;
        while (j < width) : (j += lanes) {
            var v = load(x, j);
            inline for (0..comptime std.math.log2_int(usize, lanes)) |stage| {
                const stride = 1 << stage;
                const shuffle, const upper = comptime blk: {
                    var mask: @Vector(lanes, i32) = undefined;
                    var select: @Vector(lanes, bool) = undefined;
                    for (0..lanes) |l| {
                        mask[l] = @intCast(l ^ stride);
                        select[l] = l & stride != 0;
                    }
                    break :blk .{ mask, select };
                };
                const other = @shuffle(f32, v, undefined, shuffle);
                v = @select(f32, upper, other - v, v + other);
            }
            store(y, j, v);
        }
        var stride: usize = lanes;
        while (stride < width) : (stride *= 2) {
            const f = if (stride * 2 == width) norm else broadcast(1);
            var base: usize = 0;
            while (base < width) : (base += 2 * stride) {
                j = base;
                while (j < base + stride) : (j += lanes) {
                    const a = load(y, j);
                    const z = load(y, j + stride);
                    store(y, j, (a + z) * f);
                    store(y, j + stride, (a - z) * f);
                }
            }
        }
    }
}

fn scan(p: contract.ScanLinear, b: Buffers, output_count: usize) Error!void {
    if (p.delta_rule) {
        if (b.input.len < try bufferProduct(p.steps, p.state_width) or b.rhs.len < output_count or b.values.len < p.steps)
            return error.InvalidBufferSize;
        scanImpl(p, b, true);
    } else {
        const coefficients = try bufferProduct(try bufferProduct(output_count, p.state_width), 3);
        if (b.input.len < output_count or b.rhs.len < coefficients or b.values.len < p.channels)
            return error.InvalidBufferSize;
        scanImpl(p, b, false);
    }
}

fn scanImpl(p: contract.ScanLinear, b: Buffers, comptime delta_rule: bool) void {
    const width: usize = p.state_width;
    for (0..p.channels) |c| {
        var state_buf: [contract.ScanLinear.max_state_width]f32 = undefined;
        const state = state_buf[0..width];
        @memset(state, 0);
        for (0..p.steps) |time| {
            const t = if (p.reverse) p.steps - 1 - time else time;
            const cell = t * p.channels + c;
            b.out[cell] = if (delta_rule)
                scanDelta(state, b.input[t * width ..][0..width], b.rhs[cell], b.values[t])
            else
                scanDiagonal(state, b.input[cell], b.rhs[cell * width * 3 ..][0 .. width * 3], b.values[c]);
        }
    }
}

fn scanDelta(state: []f32, k: []const f32, value: f32, decay: f32) f32 {
    const err = value - dot(state, k);
    var acc = broadcast(0);
    var i: usize = 0;
    while (state.len - i >= lanes) : (i += lanes) {
        const key = load(k, i);
        const h = @mulAdd(Vec, load(state, i), broadcast(decay), key * broadcast(err));
        store(state, i, h);
        acc = @mulAdd(Vec, h, key, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < state.len) : (i += 1) {
        const h = @mulAdd(f32, state[i], decay, k[i] * err);
        state[i] = h;
        sum = @mulAdd(f32, h, k[i], sum);
    }
    return sum;
}

fn scanDiagonal(state: []f32, x: f32, coeff: []const f32, d: f32) f32 {
    var acc = broadcast(0);
    var i: usize = 0;
    while (state.len - i >= lanes) : (i += lanes) {
        var a: Vec = undefined;
        var b: Vec = undefined;
        var c: Vec = undefined;
        inline for (0..lanes) |j| {
            a[j] = coeff[(i + j) * 3];
            b[j] = coeff[(i + j) * 3 + 1];
            c[j] = coeff[(i + j) * 3 + 2];
        }
        const h = @mulAdd(Vec, a, load(state, i), b * broadcast(x));
        store(state, i, h);
        acc = @mulAdd(Vec, c, h, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < state.len) : (i += 1) {
        const h = @mulAdd(f32, coeff[i * 3], state[i], coeff[i * 3 + 1] * x);
        state[i] = h;
        sum = @mulAdd(f32, coeff[i * 3 + 2], h, sum);
    }
    return @mulAdd(f32, d, x, sum);
}

fn loadBroadcast(x: []const f32, i: usize, shape: contract.Elementwise.Broadcast, count: u32) Vec {
    if (shape.period == 1) return broadcast(x[0]);
    if (shape.repeat == 1 and shape.period == count) return load(x, i);
    var v: Vec = undefined;
    inline for (0..lanes) |l| v[l] = x[shape.index(i + l)];
    return v;
}

fn elementwise(p: contract.Elementwise, b: Buffers, ep: Epilogue, channels: usize) void {
    const lhs = p.lhsBroadcast();
    const rhs = p.rhsBroadcast();
    var i: usize = 0;
    while (p.count - i >= lanes) : (i += lanes) {
        const x = loadBroadcast(b.input, i, lhs, p.count);
        const value = switch (p.op) {
            .unary => |op| unaryVec(op, x),
            .binary => |op| binaryVec(op, x, loadBroadcast(b.rhs, i, rhs, p.count)),
            .swiglu => unaryVec(.silu, x) * load(b.rhs, i),
            .rope => |width| blk: {
                var cos: Vec = undefined;
                var sine: Vec = undefined;
                var other: Vec = undefined;
                inline for (0..lanes) |l| {
                    const r = (i + l) % width & ~@as(usize, 1);
                    cos[l] = b.rhs[r];
                    sine[l] = b.rhs[r + 1];
                    other[l] = if (l % 2 == 0) -x[l + 1] else x[l - 1];
                }
                break :blk x * cos + other * sine;
            },
        };
        if (ep.chain.len == 0) store(b.out, i, value) else {
            inline for (0..lanes) |l| b.out[i + l] = ep.apply(value[l], i + l, (i + l) % channels);
        }
    }
    while (i < p.count) : (i += 1) {
        const x = b.input[lhs.index(i)];
        const value = switch (p.op) {
            .unary => |op| unary(op, x),
            .binary => |op| binary(op, x, b.rhs[rhs.index(i)]),
            .swiglu => unary(.silu, x) * b.rhs[i],
            .rope => |width| blk: {
                const r = i % width & ~@as(usize, 1);
                const other = if (i % 2 == 0) -b.input[i + 1] else b.input[i - 1];
                break :blk x * b.rhs[r] + other * b.rhs[r + 1];
            },
        };
        b.out[i] = ep.apply(value, i, i % channels);
    }
}

fn total(x: []const f32, comptime squared: bool, center: f32) f32 {
    var acc = broadcast(0);
    var i: usize = 0;
    while (x.len - i >= lanes) : (i += lanes) {
        const v = load(x, i) - broadcast(center);
        acc = if (squared) @mulAdd(Vec, v, v, acc) else acc + v;
    }
    var sum = @reduce(.Add, acc);
    for (x[i..]) |a| {
        const v = a - center;
        sum = if (squared) @mulAdd(f32, v, v, sum) else sum + v;
    }
    return sum;
}

fn peak(x: []const f32) f32 {
    var acc = broadcast(-std.math.inf(f32));
    var i: usize = 0;
    while (x.len - i >= lanes) : (i += lanes) acc = @max(acc, load(x, i));
    var top = @reduce(.Max, acc);
    for (x[i..]) |v| top = @max(top, v);
    return top;
}

fn reduce(p: contract.Reduce, b: Buffers) void {
    if (p.kind == .max_pool2d) {
        maxPool(p, b);
        return;
    }
    for (0..p.rows) |row| {
        const x = b.input[row * p.width ..][0..p.width];
        switch (p.kind) {
            .rmsnorm, .layernorm => {
                const y = b.out[row * p.width ..][0..p.width];
                const mean = if (p.kind == .layernorm) total(x, false, 0) / float(x.len) else 0;
                const f = 1 / @sqrt(total(x, true, mean) / float(x.len) + p.eps);
                var i: usize = 0;
                while (x.len - i >= lanes) : (i += lanes) store(y, i, (load(x, i) - broadcast(mean)) * broadcast(f));
                while (i < x.len) : (i += 1) y[i] = (x[i] - mean) * f;
            },
            .softmax => {
                const y = b.out[row * p.width ..][0..p.width];
                const top = peak(x);
                var acc = broadcast(0);
                var i: usize = 0;
                while (x.len - i >= lanes) : (i += lanes) {
                    const v = @exp(load(x, i) - broadcast(top));
                    store(y, i, v);
                    acc += v;
                }
                var sum = @reduce(.Add, acc);
                for (i..x.len) |j| {
                    y[j] = @exp(x[j] - top);
                    sum += y[j];
                }
                i = 0;
                while (x.len - i >= lanes) : (i += lanes) store(y, i, load(y, i) / broadcast(sum));
                while (i < x.len) : (i += 1) y[i] /= sum;
            },
            .global_avg_pool => b.out[row] = total(x, false, 0) / float(x.len),
            .argmax => {
                const top = peak(x);
                b.out_indices[row] = 0;
                for (x, 0..) |v, i| if (v == top) {
                    b.out_indices[row] = @intCast(i);
                    break;
                };
            },
            .max_pool2d => unreachable,
        }
    }
}

fn maxPool(p: contract.Reduce, b: Buffers) void {
    const s = p.pool.?;
    const oh, const ow = s.outShape() catch unreachable;
    for (0..p.rows) |row| for (0..oh) |oy| for (0..ow) |ox| {
        const x0 = ox * s.stride[1];
        const z0 = s.pad[1] -| x0;
        const z1 = @min(s.kw, (@as(usize, s.in_w) + s.pad[1]) -| x0);
        var best = -std.math.inf(f32);
        if (z0 < z1) for (0..s.kh) |y| {
            const py = oy * s.stride[0] + y;
            if (py < s.pad[0] or py - s.pad[0] >= s.in_h) continue;
            const start = row * p.width + (py - s.pad[0]) * s.in_w + (x0 + z0 - s.pad[1]);
            best = @max(best, peak(b.input[start..][0 .. z1 - z0]));
        };
        b.out[(row * oh + oy) * ow + ox] = best;
    };
}

fn dot(x: []const f32, y: []const f32) f32 {
    var acc = broadcast(0);
    var i: usize = 0;
    while (x.len - i >= lanes) : (i += lanes) acc = @mulAdd(Vec, load(x, i), load(y, i), acc);
    var sum = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) sum = @mulAdd(f32, x[i], y[i], sum);
    return sum;
}

const SoftmaxState = struct {
    m: f32 = -std.math.inf(f32),
    l: f32 = 0,

    fn shiftedExp(score: f32, top: f32) f32 {
        return if (score == top) 1 else @exp(score - top);
    }

    /// Empty states are skipped by the caller.
    fn merge(s: *SoftmaxState, local_m: f32, local_l: f32) struct { f32, f32 } {
        const next = @max(s.m, local_m);
        const old = if (s.l == 0) 0 else shiftedExp(s.m, next);
        const w = shiftedExp(local_m, next);
        s.l = @mulAdd(f32, s.l, old, local_l * w);
        s.m = next;
        return .{ old, w };
    }

    fn normalize(s: SoftmaxState, acc: []f32) void {
        if (s.l == 0) return;
        var j: usize = 0;
        while (acc.len - j >= lanes) : (j += lanes) store(acc, j, load(acc, j) / broadcast(s.l));
        while (j < acc.len) : (j += 1) acc[j] /= s.l;
    }
};

fn attentionAccumulate(comptime codec: ?CodecId, acc: []f32, v: anytype, old: f32, w: f32) void {
    var j: usize = 0;
    while (acc.len - j >= lanes) : (j += lanes) {
        const next = if (codec) |c| weightVec(c, v, j) else load(v, j);
        store(acc, j, @mulAdd(Vec, broadcast(w), next, load(acc, j) * broadcast(old)));
    }
    while (j < acc.len) : (j += 1) {
        const next = if (codec) |c| weight(c, v, j) else v[j];
        acc[j] = @mulAdd(f32, w, next, acc[j] * old);
    }
}

fn attention(p: contract.Attention, b: Buffers) Error!void {
    const heads = try bufferProduct(p.queries, p.q_heads);
    const dim: usize = p.head_dim;
    if (p.pass == .combine) {
        const partial_len = try bufferProduct(try bufferProduct(heads, p.splits), dim + 2);
        if (b.input.len < partial_len) return error.InvalidBufferSize;
        attentionCombine(p, b, heads);
        return;
    }
    const row_bytes = try packedRowBytes(p.kv_codec, dim);
    const cache_bytes = try bufferProduct(try bufferProduct(p.tokens, p.kv_heads), row_bytes);
    if (b.input.len < try bufferProduct(heads, dim) or b.packed_k.len < cache_bytes or b.packed_v.len < cache_bytes)
        return error.InvalidBufferSize;
    switch (p.kv_codec) {
        inline .f32, .bf16, .gguf_q4_0, .gguf_q8_0 => |c| attentionStream(c, p, b, row_bytes),
        else => return error.UnsupportedCodec,
    }
}

fn attentionStream(comptime codec: CodecId, p: contract.Attention, b: Buffers, row_bytes: usize) void {
    const dim: usize = p.head_dim;
    const scale = p.factor();
    const heads_per_kv = p.q_heads / p.kv_heads;
    const partial = p.pass == .partial;
    const split_size = p.tokens / p.splits;
    const extra = p.tokens % p.splits;
    for (0..p.queries) |q| {
        const visible: usize = if (p.causal) @intCast(@min(p.tokens, @as(u64, p.query_base) + q + 1)) else p.tokens;
        for (0..p.q_heads) |h| {
            const head = q * p.q_heads + h;
            const query = b.input[head * dim ..][0..dim];
            for (0..p.splits) |s| {
                const start = s * split_size + @min(s, extra);
                const end = @min(visible, start + split_size + @intFromBool(s < extra));
                const dst = if (partial) b.out[(head * p.splits + s) * (dim + 2) ..][0 .. dim + 2] else b.out[head * dim ..][0..dim];
                const acc = dst[0..dim];
                @memset(acc, 0);
                var state: SoftmaxState = .{};
                const kv_head = h / heads_per_kv;
                var t = start;
                while (t < end) {
                    var logits: [8]f32 = undefined;
                    const span = @min(logits.len, end - t);
                    var top = state.m;
                    for (logits[0..span], 0..) |*score, j| {
                        const base = ((t + j) * p.kv_heads + kv_head) * row_bytes;
                        score.* = weightDot(codec, query, b.packed_k[base..][0..row_bytes], 0, dim) * scale;
                        top = @max(top, score.*);
                    }
                    const old = if (state.l == 0) 0 else SoftmaxState.shiftedExp(state.m, top);
                    state.m = top;
                    state.l *= old;
                    for (logits[0..span], 0..) |score, j| {
                        const w = SoftmaxState.shiftedExp(score, top);
                        const base = ((t + j) * p.kv_heads + kv_head) * row_bytes;
                        state.l += w;
                        attentionAccumulate(codec, acc, b.packed_v[base..][0..row_bytes], if (j == 0) old else 1, w);
                    }
                    t += span;
                }
                if (partial) {
                    dst[dim] = state.m;
                    dst[dim + 1] = state.l;
                } else state.normalize(acc);
            }
        }
    }
}

fn attentionCombine(p: contract.Attention, b: Buffers, heads: usize) void {
    const dim: usize = p.head_dim;
    const stride = dim + 2;
    for (0..heads) |head| {
        const acc = b.out[head * dim ..][0..dim];
        @memset(acc, 0);
        var state: SoftmaxState = .{};
        for (0..p.splits) |s| {
            const part = b.input[(head * p.splits + s) * stride ..][0..stride];
            if (part[dim + 1] == 0) continue;
            const old, const w = state.merge(part[dim], part[dim + 1]);
            attentionAccumulate(null, acc, part, old, w);
        }
        state.normalize(acc);
    }
}

fn sdpa(comptime codec: ?CodecId, p: contract.Sdpa, b: Buffers, keys: u32) void {
    if (keys == 0) {
        @memset(b.out[0 .. @as(usize, p.q_heads) * p.valueWidth()], 0);
        return;
    }
    const scale = p.factor();
    const heads_per_kv = p.q_heads / p.kv_heads;
    const dim: usize = p.head_dim;
    const dv: usize = p.valueWidth();
    const first = if (p.sliding_window == 0) 0 else keys -| p.sliding_window;
    for (0..p.q_heads) |h| {
        const q = b.input[h * dim ..][0..dim];
        const acc = b.out[h * dv ..][0..dv];
        @memset(acc, 0);
        var den: f32 = 0;
        var top = -std.math.inf(f32);
        for (first..keys) |t| {
            const row = t * p.kv_heads + h / heads_per_kv;
            const score = scale * if (codec) |c|
                weightDot(c, q, b.packed_k[row * dim * 2 ..][0 .. dim * 2], 0, dim)
            else
                dot(q, b.rhs[row * dim ..][0..dim]);
            const next = @max(top, score);
            const old = if (t == first) 0 else @exp(top - next);
            const w = @exp(score - next);
            den = @mulAdd(f32, den, old, w);
            const v = if (codec != null) b.packed_v[row * dv * 2 ..][0 .. dv * 2] else b.values[row * dv ..][0..dv];
            attentionAccumulate(codec, acc, v, old, w);
            top = next;
        }
        var j: usize = 0;
        while (dv - j >= lanes) : (j += lanes) store(acc, j, load(acc, j) / broadcast(den));
        while (j < dv) : (j += 1) acc[j] /= den;
    }
}
