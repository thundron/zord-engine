//! Lowered kernel contract and in-memory Metal source emission. The standalone
//! codegen module depends on `zord_core` (src/v2_root.zig).
const std = @import("std");
const core = @import("zord_core");
pub const ir = core.ir;
pub const fused_dag = @import("fused_dag.zig");
const metal_abi = @import("metal_abi.zig");
pub const CodecId = core.quant_codec.CodecId;
const lbf11 = core.quant_codec.lbf11;

// Emitted shaders specialize these wire constants (including the other
// backends importing this contract). Make layout changes fail conspicuously.
comptime {
    if (lbf11.block_elems != 32 or lbf11.offset_bytes != 4 or lbf11.raw_bytes != 64 or
        lbf11.base_offset != 12 or lbf11.field_offset != 13 or lbf11.escape_offset != 45 or lbf11.max_base != 249)
        @compileError("update all LBF11 shader pack and weight templates for the new layout");
}

pub const EpilogueChain = ir.EpilogueChain;

pub const Error = error{ InvalidShape, InvalidEpilogue, UnsupportedCodec, UnsupportedKernel };
pub const Matvec = struct {
    k: u32,
    n: u32,
    codec_id: CodecId,
    rows_per_wg: u32 = 1,
    split_k: u32 = 1,
    /// Packed Q4_K Metal schedule. Zero uses the backend's default.
    q4k_rows_per_simdgroup: u8 = 0,
    q4k_lanes: Q4KLanes = .strips,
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
    /// Metal only: true uses native 8x8 matrix tiles, false uses scalar
    /// tiles. Null preserves the existing Metal schedule selection.
    use_mma: ?bool = null,
    /// Packed, token-major inference slab; allows narrowing supported MMA
    /// inputs to FP16 while retaining FP32 accumulation and output.
    prefill: bool = false,
    epilogue: EpilogueChain = .{},

    pub fn withCooperativeCaps(p: Matmul, features: core.caps.CooperativeCaps) Matmul {
        var result = p;
        result.use_mma = features.allowsSimdgroupMma();
        return result;
    }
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
/// Dense N,C,spatial tensors, with spatial axes ordered slow to fast.
/// Forward weights are [out_c,in_c/groups,k...]; transposed weights are
/// [in_c,out_c/groups,k...]. Only the first spatial_rank entries are active.
/// Pads follow ConvAttr's fixed [begin0,begin1,begin2,end0,end1,end2] layout.
pub const ConvNd = struct {
    attr: ir.ConvAttr,
    batch: u32 = 1,
    in_c: u32,
    out_c: u32,
    input: [3]u32,
    kernel: [3]u32,
    epilogue: EpilogueChain = .{},

    pub const Layout = struct {
        in_spatial: [3]u32,
        kernel: [3]u32,
        out_spatial: [3]u32,
        in_plane: u32,
        kernel_plane: u32,
        out_plane: u32,
        input_len: u32,
        weight_len: u32,
        output_len: u32,
    };

    pub fn layout(p: ConvNd) Error!Layout {
        const rank = p.attr.spatial_rank;
        const groups = p.attr.groups;
        if (rank == 0 or rank > 3 or groups == 0 or p.in_c % groups != 0 or p.out_c % groups != 0) return error.InvalidShape;
        var input: [3]u32 = @splat(1);
        var kernel: [3]u32 = @splat(1);
        var output: [3]u32 = @splat(1);
        for (0..rank) |d| {
            input[d] = p.input[d];
            kernel[d] = p.kernel[d];
            const stride = p.attr.strides[d];
            const dilation = p.attr.dilations[d];
            const extension = p.attr.output_padding[d];
            if (input[d] == 0 or kernel[d] == 0 or stride == 0 or dilation == 0) return error.InvalidShape;
            const extent = 1 + @as(u64, kernel[d] - 1) * dilation;
            const padding = @as(u64, p.attr.pads[d]) + p.attr.pads[d + 3];
            // Bound every intermediate coordinate used by the i32 shader
            // indexing, not only the final output size.
            const limit = std.math.maxInt(i32);
            if (extent > limit or padding > limit or input[d] > limit or stride > limit or dilation > limit) return error.InvalidShape;
            const size = if (p.attr.transposed) blk: {
                if (extension >= @max(stride, dilation)) return error.InvalidShape;
                const full = @as(u64, input[d] - 1) * stride + extent + extension;
                if (full > limit or full <= padding) return error.InvalidShape;
                break :blk full - padding;
            } else blk: {
                const full = @as(u64, input[d]) + padding;
                if (extension != 0 or full < extent or full > limit) return error.InvalidShape;
                break :blk (full - extent) / stride + 1;
            };
            output[d] = @intCast(size);
        }
        const in_plane = try product(&input);
        const kernel_plane = try product(&kernel);
        const out_plane = try product(&output);
        return .{
            .in_spatial = input,
            .kernel = kernel,
            .out_spatial = output,
            .in_plane = in_plane,
            .kernel_plane = kernel_plane,
            .out_plane = out_plane,
            .input_len = try product(&.{ p.batch, p.in_c, in_plane }),
            .weight_len = try product(&.{ p.out_c, p.in_c / groups, kernel_plane }),
            .output_len = try product(&.{ p.batch, p.out_c, out_plane }),
        };
    }
};

/// Valid (not centered) STFT frames of length N, spaced by hop. The signal
/// length is N+(frames-1)*hop unless the forward input has a partial tail.
/// Complex data are interleaved pairs.
/// Inverse reconstructs the omitted conjugate bins for real signals, scales
/// by 1/N and normalizes windowed overlap-add (zero if uncovered).
pub const Fft = struct {
    pub const max_len = ir.FftAttr.max_len;
    attr: ir.FftAttr,
    batch: u32 = 1,
    frames: u32 = 1,
    signal_len: u32 = 0, // default = full frames' span

    pub const Layout = struct {
        n: u32,
        radix2_len: u32, // contiguous transform size per residue of odd_radix
        odd_radix: u32,
        hop: u32,
        signal_len: u32, // samples, not words
        bins: u32,
        components: u32, // words per time-domain sample
        input_len: u32,
        output_len: u32,
        work_items: u32,
    };

    pub fn layout(p: Fft) Error!Layout {
        const n = p.attr.fft_len;
        const hop = if (p.attr.hop_length == 0) n else p.attr.hop_length;
        if (!ir.FftAttr.supportsLength(n) or p.frames == 0) return error.InvalidShape;
        const radix2_len = @as(u32, 1) << @as(u5, @intCast(@ctz(n)));
        const span = @as(u64, p.frames - 1) * hop + n;
        if (span >= std.math.maxInt(u32)) return error.InvalidShape;
        const signal_len: u32 = if (p.signal_len == 0) @intCast(span) else p.signal_len;
        if (signal_len < span or (p.attr.inverse and signal_len != span) or signal_len - span >= hop) return error.InvalidShape;
        const bins = if (p.attr.real_input) n / 2 + 1 else n;
        const components: u32 = if (p.attr.real_input) 1 else 2;
        const frame_items = try product(&.{ p.batch, p.frames });
        const time_words = try product(&.{ p.batch, signal_len, components });
        const frequency_words = try product(&.{ frame_items, bins, 2 });
        return .{
            .n = n,
            .radix2_len = radix2_len,
            .odd_radix = n / radix2_len,
            .hop = hop,
            .signal_len = signal_len,
            .bins = bins,
            .components = components,
            .input_len = if (p.attr.inverse) frequency_words else time_words,
            .output_len = if (p.attr.inverse) time_words else frequency_words,
            .work_items = if (p.attr.inverse) p.batch else frame_items,
        };
    }
};

/// Base [outer,width,inner] in slot 1, updates [outer,updates,inner] in
/// slot 2, i32 indices in slot 3. Shared indices have shape [outer,updates];
/// otherwise they match updates. Negative indices wrap once; other invalid
/// indices contribute nothing. Fold in increasing update order per output.
pub const ScatterAdd = struct {
    outer: u32 = 1,
    width: u32,
    inner: u32 = 1,
    updates: u32,
    shared_indices: bool = false,

    pub fn inputLengths(p: ScatterAdd) Error![3]u32 {
        if (p.width > std.math.maxInt(i32)) return error.InvalidShape;
        return .{
            try product(&.{ p.outer, p.width, p.inner }),
            try product(&.{ p.outer, p.updates, p.inner }),
            try product(&.{ p.outer, p.updates, if (p.shared_indices) 1 else p.inner }),
        };
    }
};

pub const LoopStep = union(enum) { unary: ir.UnaryKind, binary: ir.BinaryKind };
/// Counted, single-carry, elementwise region. Slot 1 is the initial carry;
/// slot 2 packs one dense invariant per binary step in body order. A zero
/// trip count copies the initial carry. Work items are independent lanes.
pub const LoopRegion = struct {
    pub const max_steps = 8;
    width: u32,
    trips: u32,
    step_count: u8,
    steps: [max_steps]LoopStep = @splat(.{ .unary = .neg }),

    pub fn invariantCount(p: LoopRegion) u32 {
        var count: u32 = 0;
        for (p.steps[0..p.step_count]) |step| count += @intFromBool(step == .binary);
        return count;
    }

    pub fn outputLen(p: LoopRegion) Error!u32 {
        if (p.step_count == 0 or p.step_count > max_steps or p.trips == std.math.maxInt(u32)) return error.InvalidShape;
        for (p.steps[0..p.step_count]) |step| switch (step) {
            .unary => |op| switch (op) {
                .neg, .abs, .relu => {},
                else => return error.UnsupportedKernel,
            },
            .binary => |op| if (op == .pow) return error.UnsupportedKernel,
        };
        _ = try product(&.{ p.width, @max(1, p.invariantCount()) });
        return p.width;
    }
};

/// Dense nearest or separable linear spatial resampling. Leading dimensions
/// (e.g. batch and channel) are folded into independent contiguous planes.
pub const UpsampleNd = struct {
    attr: ir.ViewAttr,
    spatial_rank: u8,
    planes: u32,
    input: [3]u32,
    output: [3]u32,

    pub const Layout = struct {
        input: [3]u32,
        output: [3]u32,
        in_plane: u32,
        out_plane: u32,
        input_len: u32,
        output_len: u32,
    };

    pub fn layout(p: UpsampleNd) Error!Layout {
        if ((p.attr.kind != .upsample_nearest and p.attr.kind != .upsample_linear) or p.spatial_rank < 2 or p.spatial_rank > 3) return error.InvalidShape;
        var input: [3]u32 = @splat(1);
        var output: [3]u32 = @splat(1);
        for (0..p.spatial_rank) |d| {
            // Bound f32 interpolation coordinates; nearest uses a rational
            // numerator and denominator to preserve ties on every backend.
            if (p.input[d] > 1 << 22 or p.output[d] > 1 << 22 or
                (p.attr.kind == .upsample_nearest and 2 * @as(u64, p.input[d]) * p.output[d] > std.math.maxInt(i32))) return error.InvalidShape;
            input[d] = p.input[d];
            output[d] = p.output[d];
        }
        const in_plane = try product(&input);
        const out_plane = try product(&output);
        return .{
            .input = input,
            .output = output,
            .in_plane = in_plane,
            .out_plane = out_plane,
            .input_len = try product(&.{ p.planes, in_plane }),
            .output_len = try product(&.{ p.planes, out_plane }),
        };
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
    /// Operand indexing is (i / repeat) % period, with period=0 meaning count.
    lhs_period: u32 = 0,
    rhs_period: u32 = 0,
    lhs_repeat: u32 = 1,
    rhs_repeat: u32 = 1,
    /// Number of periodic channels for epilogue bias/scale; 0 means count.
    channels: u32 = 0,
    epilogue: EpilogueChain = .{},

    pub const Broadcast = struct {
        period: u32,
        repeat: u32,

        pub fn index(self: Broadcast, i: usize) usize {
            return (i / self.repeat) % self.period;
        }

        pub fn inputLen(self: Broadcast, count: u32) u32 {
            return @min(self.period, ceilDiv(count, self.repeat));
        }
    };

    pub fn lhsBroadcast(self: Elementwise) Broadcast {
        return .{ .period = if (self.lhs_period == 0) self.count else self.lhs_period, .repeat = self.lhs_repeat };
    }

    pub fn rhsBroadcast(self: Elementwise) Broadcast {
        return .{ .period = if (self.rhs_period == 0) self.count else self.rhs_period, .repeat = self.rhs_repeat };
    }
};
/// Straight-line, per-element SSA. Load indices refer to the final output
/// coordinate, so this contract does not move reductions across broadcasts.
pub const Pointwise = struct {
    pub const capacity = 24;
    pub const Instruction = union(enum) {
        load: struct { binding: u8, map: Elementwise.Broadcast },
        unary: struct { op: ir.UnaryKind, x: u8 },
        binary: struct { op: ir.BinaryKind, x: u8, y: u8 },
        cast: struct { dtype: ir.DType, x: u8 },
        select: struct { cond: u8, yes: u8, no: u8 },
    };

    count: u32,
    len: u8 = 0,
    inputs: u8 = 0,
    instructions: [capacity]Instruction = @splat(.{ .unary = .{ .op = .cast, .x = 0 } }),

    pub fn bindingBytes(p: Pointwise) Error![8]usize {
        if (p.count == 0 or p.inputs == 0 or p.inputs >= 8 or p.len == 0 or p.len > capacity) return error.InvalidShape;
        var sizes: [8]usize = @splat(0);
        sizes[0] = @as(usize, p.count) * 4;
        for (p.instructions[0..p.len], 0..) |op, i| switch (op) {
            .load => |l| {
                if (l.binding == 0 or l.binding > p.inputs or l.map.period == 0 or l.map.repeat == 0) return error.InvalidShape;
                sizes[l.binding] = @max(sizes[l.binding], @as(usize, l.map.inputLen(p.count)) * 4);
            },
            .unary => |v| if (v.x >= i) return error.InvalidShape,
            .binary => |v| if (v.x >= i or v.y >= i) return error.InvalidShape,
            .cast => |v| if (v.x >= i or (v.dtype != .bf16 and v.dtype != .f16 and v.dtype != .f32)) return error.InvalidShape,
            .select => |v| if (v.cond >= i or v.yes >= i or v.no >= i) return error.InvalidShape,
        };
        for (sizes[1 .. p.inputs + 1]) |size| if (size == 0) return error.InvalidShape;
        return sizes;
    }
};
/// Last-axis RMS scaling over dense F32, with runtime inverse width and
/// epsilon. Gain (if present) tiles periodically across whole output rows.
pub const WeightedRms = struct {
    rows: u32,
    width: u32,
    gain_period: u32,
    stable_rsqrt: bool = false,
    residual: enum { none, lhs, rhs } = .none,

    pub fn bindingBytes(p: WeightedRms) Error![8]usize {
        const n = try product(&.{ p.rows, p.width });
        if (p.gain_period > n or p.gain_period % p.width != 0) return error.InvalidShape;
        return .{ @as(usize, n) * 4, @as(usize, n) * 4, @as(usize, p.gain_period) * 4, 4, 4, if (p.residual != .none) @as(usize, n) * 4 else 0, 0, 0 };
    }
};

/// One head of a hashed embedding lookup. Each dispatch binds only the
/// head's row range, followed by token, position, ring history and metadata.
/// Metadata is [modulus, lag, pad, writes_history, reciprocal_lo_hi,
/// multiplier_lo_hi...]. Modulus is in [1, 2^31].
pub const HpleLookup = struct {
    width: u32,
    order: u32,
    codec: CodecId,

    pub const signs: u128 = 0x5defba75aa0944513a4750183f52a0a3;

    pub fn codeBytes(codec: CodecId) ?u32 {
        return switch (codec) {
            .hple_2b => 32,
            .hple_2_5b => 43,
            .hple_3b => 48,
            .hple_4b => 64,
            else => null,
        };
    }

    pub fn centroids(codec: CodecId) []const f32 {
        return switch (codec) {
            .hple_2b => &.{ -1.5104, -0.4528, 0.4528, 1.5104 },
            .hple_2_5b => &.{ -1.8435, -1.0196, -0.3266, 0.3266, 1.0196, 1.8435 },
            .hple_3b => &.{ -2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519 },
            .hple_4b => &.{ -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326 },
            else => &.{},
        };
    }

    pub fn validate(p: HpleLookup) Error!void {
        if (p.width == 0 or p.width % 128 != 0 or p.order < 2 or p.order > 64 or codeBytes(p.codec) == null) return error.InvalidShape;
    }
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
/// One query token. Q is head-major, K/V are token-major, and scores use
/// head_dim even when values and output have a different width.
/// Backing storage of position-indexed K/V. Softmax and dot products
/// remain FP32. BF16 is stored as raw bits for portability.
pub const KvDType = enum {
    f32,
    f16,
    bf16,

    pub fn bytes(t: KvDType) u32 {
        return if (t == .f32) 4 else 2;
    }

    pub fn mslRead(t: KvDType) []const u8 {
        return switch (t) {
            .f32 => "typedef float Kv; inline float kv_read(Kv v) { return v; }\n",
            .f16 => "typedef half Kv; inline float kv_read(Kv v) { return float(v); }\n",
            .bf16 => "typedef ushort Kv; inline float kv_read(Kv v) { return as_type<float>(uint(v) << 16u); }\n",
        };
    }
};

pub const Sdpa = struct {
    head_dim: u32,
    kv_dtype: KvDType = .f32,
    /// Value/output width, or head_dim if omitted.
    value_dim: ?u32 = null,
    /// Attend to the last N visible tokens (current token included). Zero is full.
    sliding_window: u32 = 0,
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
    /// Read a u32 token position from storage buffer slot 4; use
    /// min(position + 1, tokens) keys without unsigned wraparound. Mutually
    /// exclusive with runtime_visible; the static visible cap is not used.
    position_slot: bool = false,

    pub fn keyCount(self: Sdpa) u32 {
        return if (self.causal and !self.position_slot) self.visible orelse self.tokens else self.tokens;
    }
    pub fn valueWidth(self: Sdpa) u32 {
        return self.value_dim orelse self.head_dim;
    }
    pub fn factor(self: Sdpa) f32 {
        return if (self.scale == 0) 1 / @sqrt(@as(f32, @floatFromInt(self.head_dim))) else self.scale;
    }
};
/// X[tokens,K], indices[tokens,top_k], and (if weighted) route weights
/// [tokens,top_k]. Bank is [experts,N,K] in the codec's matrix layout.
/// Slots 1/2/3/4 respectively bind X/bank/indices/route weights.
/// Invalid expert indices contribute zero. Repeated experts are additive.
pub const GroupedMatmul = struct {
    tokens: u32 = 1,
    n: u32,
    k: u32,
    experts: u32,
    top_k: u32,
    codec_id: CodecId,
    /// true: weighted sum [tokens,N]; false: raw [tokens,top_k,N].
    weighted_reduce: bool = true,
};

pub const OrthTransform = struct {
    kind: ir.OrthTransformKind,
    rows: u32,
    /// The normalized natural-order transform is its own inverse.
    inverse: bool = false,
    // Dense F32 input and output; optional immutable broadcast gains in
    // slots 2 onward (before, then after, in arithmetic order).
    gains: [3]?Gain = @splat(null),
    round_to: ir.DType = .f32,

    pub const Gain = struct { period: u32, dtype: ir.DType };

    pub fn width(self: OrthTransform) u32 {
        return switch (self.kind) {
            .had128 => 128,
            .fwht64 => 64,
            else => 0,
        };
    }
};

/// Lowered contiguous time-major scan. State starts at zero; reverse scans
/// traverse the steps backwards without changing the output layout [steps,C].
/// Diagonal blocks (one per channel): slots 1/2/3 = X[t,c], ABC[t,c,j,3], D[c].
/// Delta: slots 1/2/3 = K[t,j], V[t,c], decay[t]. The update predicts V from
/// the prior state, applies decay and the rank-one correction, and outputs
/// the updated state projected against K. State columns belong to channels.
pub const ScanLinear = struct {
    pub const max_state_width = 256;
    steps: u32,
    channels: u32,
    state_width: u32,
    delta_rule: bool = false,
    reverse: bool = false,
};

/// Q[query,head,dim] at slot 1 and packed K/V[token,kv_head,dim] at slots
/// 2/3. Causal query q sees keys through query_base+q, inclusive.
/// Complete emits [query,head,dim]. For Split-K, dispatch partial, then
/// bind its output to slot 1 and dispatch combine (with a device barrier
/// between passes). The scratch ABI is [query,head,split,dim+2] containing
/// unnormalized numerators, max logit, and exponential sum, in that order.
/// For an empty split these are respectively zero, -infinity, and zero.
pub const Attention = struct {
    head_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    queries: u32 = 1,
    tokens: u32,
    query_base: u32 = 0,
    causal: bool = true,
    scale: f32 = 0,
    kv_codec: CodecId = .bf16,
    splits: u32 = 1,
    pass: enum { complete, partial, combine } = .complete,

    pub fn factor(self: Attention) f32 {
        return if (self.scale == 0) 1 / @sqrt(@as(f32, @floatFromInt(self.head_dim))) else self.scale;
    }
};

pub const Gather = struct { rows: u32, width: u32, count: u32 };
pub const TensorReduce = struct { outer: u32, width: u32, inner: u32 };

pub const CacheAppend = struct {
    capacity: u32,
    width: u32,
    dtype: KvDType = .f32,
    /// A slab publishes consecutive positions beginning at indices[0].
    /// This keeps distinct writers even when the cache index wraps.
    rows: u32 = 1,
    input_stride: u32 = 0,

    pub fn inputLen(p: CacheAppend) Error!u32 {
        if (p.rows == 0 or p.rows > p.capacity or (p.rows > 1 and p.input_stride < p.width)) return error.InvalidShape;
        return std.math.add(u32, std.math.mul(u32, p.rows - 1, p.input_stride) catch return error.InvalidShape, p.width) catch error.InvalidShape;
    }

    pub fn wordsPerRow(p: CacheAppend) u32 {
        return p.width / @as(u32, if (p.dtype == .f32) 1 else 2);
    }
};

/// Shared dense tensor primitives. Out-of-range gathers produce zero. Packed
/// slot-1 inputs use the same row layout and SPIR-V tail padding as weights.
/// Cache append preserves all cache entries except the selected token row.
pub const Tensor = union(enum) {
    copy: u32,
    u32_to_f32: u32,
    decode: struct { codec_id: CodecId, width: u32, rows: u32 },
    gather_rows: struct { codec_id: CodecId, rows: u32, width: u32, count: u32 },
    gather_last: struct { rows: u32, width: u32, count: u32, inner: u32 = 1, signed: bool = false },
    concat_last: struct { rows: u32, left: u32, right: u32 },
    reduce_sum: TensorReduce,
    reduce_max: TensorReduce,
    cache_append: CacheAppend,

    pub fn outputLen(self: Tensor) Error!u32 {
        return switch (self) {
            .copy, .u32_to_f32 => |n| try product(&.{n}),
            .decode => |p| blk: {
                try weightsFit(p.codec_id, p.width, p.rows);
                break :blk p.width * p.rows;
            },
            .gather_rows => |p| blk: {
                if (p.codec_id == .f32) {
                    _ = try product(&.{ p.rows, p.width });
                } else try weightsFit(p.codec_id, p.width, p.rows);
                break :blk try product(&.{ p.count, p.width });
            },
            .gather_last => |p| blk: {
                _ = try product(&.{ p.rows, p.width, p.inner });
                break :blk try product(&.{ p.rows, p.count, p.inner });
            },
            .concat_last => |p| blk: {
                if (p.left == 0 or p.right == 0) return error.InvalidShape;
                const width = std.math.add(u32, p.left, p.right) catch return error.InvalidShape;
                break :blk try product(&.{ p.rows, width });
            },
            .reduce_sum, .reduce_max => |p| blk: {
                _ = try product(&.{ p.outer, p.width, p.inner });
                break :blk p.outer * p.inner;
            },
            .cache_append => |p| blk: {
                // Compact rows start at a word boundary. Each invocation
                // writes a whole word, so parallel appends never share one.
                if (p.dtype != .f32 and (p.width % 2 != 0 or p.input_stride % 2 != 0)) return error.InvalidShape;
                _ = try p.inputLen();
                break :blk try product(&.{ p.capacity, p.width });
            },
        };
    }

    /// Dispatch length given an already validated output size.
    pub fn workItems(self: Tensor, output_len: u32) u32 {
        return if (self == .cache_append) self.cache_append.rows * self.cache_append.wordsPerRow() else output_len;
    }
};
pub const ProbeFma = struct { count: u32, iterations: u32 = 128 };

/// Stable runtime/tuner launch contract. Those consumers switch over the
/// complete tag set and serialize it in CPU launch parameters. Extend it
/// explicitly at the codegen boundary instead of changing that ABI.
pub const KernelSpec = union(enum) {
    matvec_quant: Matvec,
    matmul_tiled: Matmul,
    conv2d_direct: Conv2d,
    elementwise: Elementwise,
    reduce_norm: Reduce,
    sdpa_decode: Sdpa,
    gather: Gather,
    tensor: Tensor,
    probe_bandwidth: u32,
    probe_fma: ProbeFma,

    pub fn codegen(self: KernelSpec) CodegenSpec {
        return switch (self) {
            inline else => |p, tag| @unionInit(CodegenSpec, @tagName(tag), p),
        };
    }

    pub fn epilogue(self: KernelSpec) EpilogueChain {
        return self.codegen().epilogue();
    }

    pub fn outputLen(self: KernelSpec) Error!u32 {
        return self.codegen().outputLen();
    }
};

/// Tensor buffers are row-major, dense, and zero-based. GPU slot 0 is output
/// (usually f32), 1 is input, 2 is RHS / K / weights, and 3 is V or u32
/// indices. Argmax outputs u32; copy treats input/output as raw 32-bit words.
/// Linear weight rows are [N,K] and little-endian (LBF11 uses one indexed
/// stream per matrix, produced by quant_codec.lbf11.encode);
/// for SPIR-V, pad only the *end of the weight buffer* to a multiple of four
/// bytes. Align Metal weight bindings to at least 8 bytes for half4 loads.
/// Slots 4+ are f32 epilogue tensors, in first-use order by IR ValueId (except
/// the optional SDPA parameter, which has its own ABI). Bias and scale use the
/// output channel (N for linear, C for convolution, periodic for elementwise);
/// residual uses the flat output index. Argmax takes the first tie.
/// GPU callers bind all buffers declared by the template and use the backend's
/// dispatch geometry. No output may alias an input.
pub const CodegenSpec = union(enum) {
    matvec_quant: Matvec,
    matmul_tiled: Matmul,
    conv2d_direct: Conv2d,
    elementwise: Elementwise,
    reduce_norm: Reduce,
    sdpa_decode: Sdpa,
    grouped_matmul: GroupedMatmul,
    scan_linear: ScanLinear,
    orth_transform: OrthTransform,
    sdpa: Attention,
    conv_nd: ConvNd,
    fft: Fft,
    scatter_add: ScatterAdd,
    loop_region: LoopRegion,
    upsample_nd: UpsampleNd,
    gather: Gather,
    tensor: Tensor,
    probe_bandwidth: u32,
    probe_fma: ProbeFma,

    pub fn epilogue(self: CodegenSpec) EpilogueChain {
        return switch (self) {
            .matvec_quant => |p| p.epilogue,
            .matmul_tiled => |p| p.epilogue,
            .conv2d_direct => |p| p.epilogue,
            .conv_nd => |p| p.epilogue,
            .elementwise => |p| p.epilogue,
            else => .{},
        };
    }

    /// Logical output elements, after validating all indexing and codec limits.
    pub fn outputLen(self: CodegenSpec) Error!u32 {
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
                if (p.channels > p.count or p.rhs_period > p.count or p.lhs_period > p.count or
                    p.lhs_repeat == 0 or p.rhs_repeat == 0) return error.InvalidShape;
                const lhs_broadcast = p.lhs_period != 0 or p.lhs_repeat != 1;
                const rhs_broadcast = p.rhs_period != 0 or p.rhs_repeat != 1;
                switch (p.op) {
                    .rope => |width| if (width == 0 or width % 2 != 0 or p.count % width != 0 or lhs_broadcast or rhs_broadcast) return error.InvalidShape,
                    .swiglu => if (lhs_broadcast or rhs_broadcast) return error.InvalidShape,
                    .unary => if (rhs_broadcast) return error.InvalidShape,
                    .binary => {},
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
                _ = try product(&.{ p.tokens, p.kv_heads, p.valueWidth() });
                _ = try product(&.{ p.q_heads, p.head_dim });
                if (p.q_heads % p.kv_heads != 0 or p.keyCount() == 0 or p.keyCount() > p.tokens or
                    (p.sliding_window != 0 and !p.causal) or
                    (p.runtime_visible and (!p.causal or p.position_slot)) or !std.math.isFinite(p.scale)) return error.InvalidShape;
                break :blk try product(&.{ p.q_heads, p.valueWidth() });
            },
            .grouped_matmul => |p| blk: {
                _ = try product(&.{ p.tokens, p.k });
                _ = try product(&.{ p.tokens, p.top_k });
                const bank_bytes = try matrixBytes(p.codec_id, p.k, p.n);
                if (p.experts == 0 or @as(u64, bank_bytes) * p.experts > std.math.maxInt(u32) - 3) return error.InvalidShape;
                _ = try product(&.{ p.experts, p.n, p.k });
                break :blk try product(&.{ p.tokens, if (p.weighted_reduce) 1 else p.top_k, p.n });
            },
            .scan_linear => |p| blk: {
                if (p.state_width == 0 or p.state_width > ScanLinear.max_state_width) return error.InvalidShape;
                if (p.delta_rule) {
                    _ = try product(&.{ p.steps, p.state_width });
                } else {
                    _ = try product(&.{ p.steps, p.channels, p.state_width, 3 });
                }
                break :blk try product(&.{ p.steps, p.channels });
            },
            .orth_transform => |p| blk: {
                const n = try product(&.{ p.rows, p.width() });
                for (p.gains) |maybe| if (maybe) |g| {
                    if (g.period == 0 or n % g.period != 0 or (g.dtype != .f32 and g.dtype != .f16 and g.dtype != .bf16)) return error.InvalidShape;
                };
                if (p.round_to != .f32 and p.round_to != .bf16 and p.round_to != .f16) return error.InvalidShape;
                break :blk n;
            },
            .sdpa => |p| blk: {
                const rows = try product(&.{ p.tokens, p.kv_heads });
                if (p.q_heads % p.kv_heads != 0 or p.head_dim > 1024 or !std.math.isFinite(p.scale) or
                    (p.causal and @as(u64, p.query_base) + p.queries > p.tokens) or
                    p.splits == 0 or p.splits > p.tokens or (p.pass == .complete and p.splits != 1)) return error.InvalidShape;
                switch (p.kv_codec) {
                    .f32, .bf16, .gguf_q4_0, .gguf_q8_0 => try weightsFit(p.kv_codec, p.head_dim, rows),
                    else => return error.UnsupportedCodec,
                }
                const len = try product(&.{ p.queries, p.q_heads, p.head_dim });
                if (p.pass != .complete) {
                    const scratch = try product(&.{ p.queries, p.q_heads, p.splits, p.head_dim + 2 });
                    if (p.pass == .partial) break :blk scratch;
                }
                break :blk len;
            },
            .gather => |p| blk: {
                _ = try product(&.{ p.rows, p.width });
                break :blk try product(&.{ p.count, p.width });
            },
            .conv_nd => |p| (try p.layout()).output_len,
            .fft => |p| (try p.layout()).output_len,
            .scatter_add => |p| (try p.inputLengths())[0],
            .loop_region => |p| try p.outputLen(),
            .upsample_nd => |p| (try p.layout()).output_len,
            .tensor => |p| try p.outputLen(),
            .probe_bandwidth => |n| try product(&.{n}),
            .probe_fma => |p| blk: {
                _ = try product(&.{p.iterations});
                break :blk try product(&.{p.count});
            },
        };
    }
};

/// Map a multimodal IR node to the backend-independent launch contract.
/// Values that need packing (loop invariants) and convolution epilogue values
/// are not implicit aliases: the caller materializes/binds them before launch.
/// This does not change the stable KernelSpec used by the legacy runtime.
pub const Multimodal = struct {
    spec: CodegenSpec,
    /// Value bound to each of slots 1..3, or invalid_id for an unused slot.
    inputs: [3]ir.ValueId = @splat(ir.invalid_id),
    /// For loops only, concatenate these values into slot 2 in body order.
    invariants: [LoopRegion.max_steps]ir.ValueId = @splat(ir.invalid_id),
    /// A loop dispatch includes its body; these nodes aren't dispatched separately.
    body: ?struct { start: ir.NodeId, end: ir.NodeId } = null,
};

const StaticShape = struct {
    rank: u8,
    dims: [ir.max_rank]u32 = @splat(1),

    fn slice(s: *const StaticShape) []const u32 {
        return s.dims[0..s.rank];
    }

    fn eql(a: *const StaticShape, b: *const StaticShape) bool {
        return std.mem.eql(u32, a.slice(), b.slice());
    }
};

fn dimValue(d: ir.Dim, symbols: []const u64) Error!u32 {
    const n = switch (d) {
        .static => |x| x,
        .symbolic => |x| if (x < symbols.len) symbols[x] else return error.InvalidShape,
    };
    return std.math.cast(u32, n) orelse error.InvalidShape;
}

fn getShape(g: *const ir.Graph, id: ir.ValueId, symbols: []const u64, dtype: ir.DType) Error!StaticShape {
    if (id >= g.values.items.len) return error.InvalidShape;
    const t = g.values.items[id];
    if (t.dtype != dtype) return error.UnsupportedKernel;
    if (t.shape.rank > ir.max_rank) return error.InvalidShape;
    var result: StaticShape = .{ .rank = t.shape.rank };
    for (t.shape.slice(), 0..) |d, i| result.dims[i] = try dimValue(d, symbols);
    _ = try product(result.slice());
    return result;
}

fn spatial3(dims: []const u32) [3]u32 {
    var r: [3]u32 = @splat(1);
    @memcpy(r[0..dims.len], dims);
    return r;
}

pub fn lowerMultimodal(g: *const ir.Graph, id: ir.NodeId, symbols: []const u64) Error!Multimodal {
    if (id >= g.nodes.items.len) return error.InvalidShape;
    const node = g.nodes.items[id];
    if (node.id != id or node.input_count == 0 or node.input_count > ir.max_inputs) return error.InvalidShape;
    for (node.inputSlice()) |input| if (input >= g.values.items.len or input == node.output) return error.InvalidShape;
    const src = try getShape(g, node.inputs[0], symbols, .f32);
    const dst = try getShape(g, node.output, symbols, .f32);
    if (node.op != .conv_nd and node.epilogue.len != 0) return error.UnsupportedKernel;
    var lowered: Multimodal = .{ .spec = undefined };
    lowered.inputs[0] = node.inputs[0];
    lowered.spec = switch (node.op) {
        .conv_nd => |attr| blk: {
            if (node.input_count != 2 or attr.spatial_rank < 1 or attr.spatial_rank > 3 or attr.groups == 0) return error.InvalidShape;
            const w = try getShape(g, node.inputs[1], symbols, .f32);
            if (src.rank != attr.spatial_rank + 2 or dst.rank != src.rank or w.rank != src.rank or src.dims[0] != dst.dims[0]) return error.InvalidShape;
            const p: ConvNd = .{
                .attr = attr,
                .batch = src.dims[0],
                .in_c = src.dims[1],
                .out_c = dst.dims[1],
                .input = spatial3(src.slice()[2..]),
                .kernel = spatial3(w.slice()[2..]),
                .epilogue = node.epilogue,
            };
            const oc = dst.dims[1];
            const ic = src.dims[1];
            const w0 = if (attr.transposed) ic else oc;
            const w1 = if (attr.transposed) oc / attr.groups else ic / attr.groups;
            const l = try p.layout();
            if (w.dims[0] != w0 or w.dims[1] != w1 or !std.mem.eql(u32, dst.slice()[2..], l.out_spatial[0..attr.spatial_rank])) return error.InvalidShape;
            try validateEpilogue(node.epilogue);
            for (node.epilogue.slice()) |op| {
                const value = bindingValue(op) orelse continue;
                if (value == node.output) return error.InvalidShape;
                const s = try getShape(g, value, symbols, .f32);
                if (try product(s.slice()) != (if (op == .add_residual) l.output_len else oc)) return error.InvalidShape;
            }
            lowered.inputs[1] = node.inputs[1];
            break :blk .{ .conv_nd = p };
        },
        .fft => |attr| blk: {
            if (node.input_count != 1) return error.InvalidShape;
            const time = if (attr.inverse) dst else src;
            const freq = if (attr.inverse) src else dst;
            // [B,L] (also [B,L,1]) for real, [B,L,2] for complex; spectrum
            // is always [B,frames,bins,2].
            if (freq.rank != 4 or freq.dims[3] != 2 or time.rank < 2 or time.rank > 3 or time.dims[0] != freq.dims[0] or
                time.dims[2] != @as(u32, if (attr.real_input) 1 else 2)) return error.InvalidShape;
            const p: Fft = .{ .attr = attr, .batch = time.dims[0], .frames = freq.dims[1], .signal_len = time.dims[1] };
            if ((try p.layout()).bins != freq.dims[2]) return error.InvalidShape;
            break :blk .{ .fft = p };
        },
        .scatter_add => |attr| blk: {
            if (node.input_count != 3 or !src.eql(&dst)) return error.InvalidShape;
            const axis = if (attr.axis < 0) @as(i16, src.rank) + attr.axis else attr.axis;
            if (axis < 0 or axis >= src.rank) return error.InvalidShape;
            const d: usize = @intCast(axis);
            // IR/ONNX argument order is base, indices, updates.
            const idx = try getShape(g, node.inputs[1], symbols, .i32);
            const updates = try getShape(g, node.inputs[2], symbols, .f32);
            if (updates.rank != src.rank or !std.mem.eql(u32, updates.slice()[0..d], src.slice()[0..d]) or
                !std.mem.eql(u32, updates.slice()[d + 1 ..], src.slice()[d + 1 ..])) return error.InvalidShape;
            const p: ScatterAdd = .{
                .outer = try product(src.slice()[0..d]),
                .width = src.dims[d],
                .inner = try product(src.slice()[d + 1 ..]),
                .updates = updates.dims[d],
                .shared_indices = attr.shared_indices,
            };
            const lengths = try p.inputLengths();
            if (attr.shared_indices) {
                if (try product(idx.slice()) != lengths[2]) return error.InvalidShape;
            } else if (!idx.eql(&updates)) return error.InvalidShape;
            lowered.inputs[1] = node.inputs[2];
            lowered.inputs[2] = node.inputs[1];
            break :blk .{ .scatter_add = p };
        },
        .pad_slice_reshape => |attr| blk: {
            if (attr.kind != .upsample_nearest and attr.kind != .upsample_linear) return error.UnsupportedKernel;
            if (node.input_count != 1 or (src.rank != 4 and src.rank != 5) or src.rank != dst.rank or
                !std.mem.eql(u32, src.slice()[0..2], dst.slice()[0..2])) return error.InvalidShape;
            break :blk .{ .upsample_nd = .{
                .attr = attr,
                .spatial_rank = src.rank - 2,
                .planes = try product(src.slice()[0..2]),
                .input = spatial3(src.slice()[2..]),
                .output = spatial3(dst.slice()[2..]),
            } };
        },
        .loop_region => |attr| blk: {
            if (!src.eql(&dst) or attr.trips_sym >= symbols.len or attr.body_end > id or
                attr.body_start >= attr.body_end or attr.body_end - attr.body_start > LoopRegion.max_steps) return error.InvalidShape;
            const body = g.nodes.items[attr.body_start..attr.body_end];
            var p: LoopRegion = .{
                .width = try product(src.slice()),
                .trips = std.math.cast(u32, symbols[attr.trips_sym]) orelse return error.InvalidShape,
                .step_count = @intCast(body.len),
            };
            var carry = node.inputs[0];
            var ordinal: usize = 0;
            for (body, attr.body_start.., 0..) |step, step_id, i| {
                if (step.id != step_id or step.inputs[0] != carry or step.output == carry or step.output == node.output or step.epilogue.len != 0) return error.InvalidShape;
                const next = try getShape(g, step.output, symbols, .f32);
                if (!next.eql(&src) or std.mem.findScalar(ir.ValueId, node.inputSlice(), step.output) != null) return error.InvalidShape;
                // No escapes or other definitions: the value is only the
                // carry input of the next node (or the region's final carry).
                for (g.nodes.items, 0..) |consumer, consumer_id| {
                    if (consumer_id == step_id) continue;
                    if (consumer.output == step.output or consumer.input_count > ir.max_inputs) return error.InvalidShape;
                    for (consumer.inputSlice(), 0..) |v, j| if (v == step.output and
                        !(consumer_id == step_id + 1 and consumer_id < attr.body_end and j == 0)) return error.InvalidShape;
                }
                if (std.mem.findScalar(ir.ValueId, g.graph_outputs.items, step.output) != null or
                    std.mem.findScalar(ir.ValueId, g.graph_inputs.items, step.output) != null) return error.InvalidShape;
                p.steps[i] = switch (step.op) {
                    .unary => |op| if (step.input_count == 1) .{ .unary = op } else return error.InvalidShape,
                    .binary => |op| binary: {
                        if (step.input_count != 2 or std.mem.findScalar(ir.ValueId, node.inputSlice()[1..], step.inputs[1]) == null) return error.InvalidShape;
                        const invariant = try getShape(g, step.inputs[1], symbols, .f32);
                        if (!invariant.eql(&src)) return error.InvalidShape;
                        lowered.invariants[ordinal] = step.inputs[1];
                        ordinal += 1;
                        break :binary .{ .binary = op };
                    },
                    else => return error.UnsupportedKernel,
                };
                carry = step.output;
            }
            // Captures must be available before entering the body; inner
            // nodes (or later nodes) cannot produce the initial carry/RHS.
            for (g.nodes.items[attr.body_start..]) |producer| {
                if (std.mem.findScalar(ir.ValueId, node.inputSlice(), producer.output) != null) return error.InvalidShape;
            }
            lowered.body = .{ .start = attr.body_start, .end = attr.body_end };
            break :blk .{ .loop_region = p };
        },
        else => return error.UnsupportedKernel,
    };
    _ = try lowered.spec.outputLen();
    return lowered;
}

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
    // A reference descriptor need not have executable lowerings (for
    // example, a format whose auxiliary table must be supplied externally).
    switch (codec) {
        .f32,
        .f16,
        .bf16,
        .lbf11,
        .gguf_q4_0,
        .gguf_q8_0,
        .gguf_q4_k,
        .gguf_q6_k,
        .fp8_e4m3,
        .fp8_e5m2,
        .nvfp4_e2m1,
        .mxfp4_e2m1,
        .ternary_i2_s,
        .ternary_tq1_0,
        .ternary_tq2_0,
        => {},
        else => if (core.quant_codec.exl3Rate(codec) == null) return error.UnsupportedCodec,
    }
    return (core.quant_codec.lookup(codec) orelse return error.UnsupportedCodec).geometry;
}

/// Exact byte count for a fixed-size [N,K] weight representation. LBF11
/// callers use the returned encoded slice length or lbf11.maxEncodedSize
/// for an allocation bound (there is no fixed row stride). Trellis codecs
/// are laid out in [K/16,N/16] tiles. For SPIR-V, reserve up to three bytes
/// at the end for an aligned word load.
pub fn matrixBytes(codec: CodecId, k: u32, n: u32) Error!u32 {
    const g = try geometry(codec);
    if (g.variable_size) return error.UnsupportedCodec;
    const elements = try product(&.{ k, n });
    const bytes = if (core.quant_codec.exl3Rate(codec) != null) blk: {
        if (k % 16 != 0 or n % 16 != 0) return error.InvalidShape;
        break :blk g.rowBytes(elements) catch return error.InvalidShape;
    } else (g.rowBytes(k) catch return error.InvalidShape) * n;
    if (bytes > std.math.maxInt(u32) - 3) return error.InvalidShape;
    return @intCast(bytes);
}

/// Upper bound for validating a matrix specialization before its payload is
/// bound. Variable-length streams must be validated on the host as well.
pub fn matrixAllocationBound(codec: CodecId, k: u32, n: u32) Error!u32 {
    if (codec != .lbf11) return matrixBytes(codec, k, n);
    if (k % lbf11.block_elems != 0) return error.InvalidShape;
    const bytes = lbf11.maxEncodedSize(try product(&.{ k, n })) catch return error.InvalidShape;
    return @intCast(bytes);
}

fn weightsFit(codec: CodecId, k: u32, n: u32) Error!void {
    _ = try matrixAllocationBound(codec, k, n);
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

fn matrixTileRows(p: Matmul) ?u32 {
    if (p.use_mma) |enabled| return if (enabled) 8 else null;
    // Preserve the established implicit schedules, including the four-row
    // runtime schedule, padded to the native extent.
    if (p.tile_n == 8 and ((p.tile_m == 8 and p.tile_k == 8) or
        (p.m >= 4 and p.tile_m == 4 and p.tile_k == 32))) return p.tile_m;
    return null;
}

/// Use dispatchThreadgroups (full groups), not a non-uniform dispatchThreads.
/// simd_width is the pipeline's threadExecutionWidth; check local size against
/// maxTotalThreadsPerThreadgroup before launching an autotuning candidate.
pub fn dispatch(spec: KernelSpec, simd_width: u32) Error!Dispatch {
    return dispatchCodegen(spec.codegen(), simd_width);
}

pub fn dispatchCodegen(spec: CodegenSpec, simd_width: u32) Error!Dispatch {
    const n = try spec.outputLen();
    if (simd_width != 32 and simd_width != 64) return error.InvalidShape;
    switch (spec) {
        .matvec_quant => |p| {
            const threads = @as(u64, p.rows_per_wg) * p.split_k * simd_width;
            if (threads > 1024) return error.InvalidShape;
            return .{ .groups = .{ ceilDiv(p.n, p.rows_per_wg), 1, 1 }, .local = .{ @intCast(threads), 1, 1 } };
        },
        .matmul_tiled => |p| {
            const mma_rows = matrixTileRows(p);
            const tm = mma_rows orelse p.tile_m;
            const tn = if (mma_rows != null) 8 else p.tile_n;
            if (mma_rows == null and p.tile_k * (tm + tn) > 8192) return error.InvalidShape;
            const gx = ceilDiv(p.n, tn);
            const gy = ceilDiv(p.m, tm);
            if (@as(u64, gx) * tn > 1 << 32 or @as(u64, gy) * tm > 1 << 32) return error.InvalidShape;
            return .{ .groups = .{ gx, gy, 1 }, .local = if (mma_rows != null) .{ simd_width, 1, 1 } else .{ tn, tm, 1 } };
        },
        .reduce_norm => |p| if (p.kind != .max_pool2d) return .{ .groups = .{ p.rows, 1, 1 }, .local = .{ simd_width * @as(u32, if (p.kind == .argmax and p.width >= 4096) 4 else 1), 1, 1 } },
        .sdpa_decode => |p| {
            if (p.head_dim > 1024 or p.valueWidth() > 1024) return error.InvalidShape;
            return .{ .groups = .{ p.q_heads, 1, 1 }, .local = .{ simd_width, 1, 1 } };
        },
        .grouped_matmul => |p| return .{ .groups = .{ if (core.quant_codec.exl3Rate(p.codec_id) != null) n / 16 else n, 1, 1 }, .local = .{ simd_width, 1, 1 } },
        .scan_linear => |p| return .{ .groups = .{ p.channels, 1, 1 }, .local = .{ simd_width, 1, 1 } },
        .orth_transform => |p| return .{ .groups = .{ p.rows, 1, 1 }, .local = .{ if (simd_width == 32) 32 else p.width(), 1, 1 } },
        .sdpa => |p| return .{
            .groups = .{ p.queries * p.q_heads, if (p.pass == .partial) p.splits else 1, 1 },
            .local = .{ simd_width, 1, 1 },
        },
        .fft => |p| return .{ .groups = .{ ceilDiv((try p.layout()).work_items, simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } },
        .probe_bandwidth => return .{ .groups = .{ ceilDiv(ceilDiv(n, 4), simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } },
        .tensor => |p| return .{ .groups = .{ ceilDiv(p.workItems(n), simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } },
        else => {},
    }
    return .{ .groups = .{ ceilDiv(n, simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } };
}

/// Standalone parallel pack job, deliberately not a runtime CodegenSpec tag.
/// Slot 1 contains raw little-endian BF16, slot 0 receives one aligned
/// lbf11.record_bytes scratch record per block. Finalize with compactRecords.
pub const Lbf11Pack = struct {
    elements: u32,

    pub fn blocks(p: Lbf11Pack) Error!u32 {
        if (p.elements == 0) return error.InvalidShape;
        const bytes = lbf11.maxEncodedSize(p.elements) catch return error.InvalidShape;
        return @intCast((bytes - lbf11.offset_bytes) / lbf11.record_bytes);
    }
};

pub fn dispatchLbf11Pack(p: Lbf11Pack, simd_width: u32) Error!Dispatch {
    if (simd_width != 32 and simd_width != 64) return error.InvalidShape;
    return .{ .groups = .{ ceilDiv(try p.blocks(), simd_width), 1, 1 }, .local = .{ simd_width, 1, 1 } };
}

/// Encode independent blocks in parallel; the host compacts the variable
/// payloads afterwards. Every store is within the invocation's own record.
pub fn emitLbf11Pack(allocator: std.mem.Allocator, p: Lbf11Pack) (Error || std.mem.Allocator.Error)![]u8 {
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write("#include <metal_stdlib>\nusing namespace metal;\n");
    try s.constant("BLOCKS", try p.blocks());
    try s.write(
        \\kernel void zord_kernel(device uint* out [[buffer(0)]], device const ushort* src [[buffer(1)]],
        \\                        uint i [[thread_position_in_grid]]) {
        \\    if (i >= BLOCKS) return;
        \\    src += i*32u;
        \\    out += i*17u;
        \\    device uchar* payload = (device uchar*)(out+1u);
        \\    uint lo=255u, hi=0u;
        \\    ushort bits[32];
        \\    for (uint j=0u; j<32u; ++j) {
        \\        bits[j]=src[j];
        \\        uint e=(bits[j]>>7u)&255u;
        \\        lo=min(lo,e); hi=max(hi,e);
        \\    }
        \\    uint base=min(lo,249u), hits=32u;
        \\    if (hi-lo>6u) {
        \\        uchar hist[256]={0};
        \\        for (uint j=0u; j<32u; ++j) ++hist[(bits[j]>>7u)&255u];
        \\        uint window=0u;
        \\        for (uint j=0u; j<7u; ++j) window+=hist[lo+j];
        \\        hits=window;
        \\        for (uint j=lo+1u; j<=min(hi,249u); ++j) {
        \\            window=window-hist[j-1u]+hist[j+6u];
        \\            if (window>hits) { base=j; hits=window; }
        \\        }
        \\    }
        \\    if (77u-hits>=64u) {
        \\        out[0]=64u;
        \\        for (uint j=0u; j<16u; ++j) out[j+1u]=uint(bits[2u*j])|(uint(bits[2u*j+1u])<<16u);
        \\        return;
        \\    }
        \\    out[0]=77u-hits;
        \\    payload[12]=uchar(base);
        \\    uint3 planes=uint3(0u);
        \\    uint tail=45u;
        \\    for (uint j=0u; j<32u; ++j) {
        \\        uint b=bits[j], e=(b>>7u)&255u, code=e-base;
        \\        if (code>6u) { payload[tail++]=uchar(e); code=7u; }
        \\        payload[13u+j]=uchar(((b>>8u)&128u)|(b&127u));
        \\        planes |= ((uint3(code)>>uint3(0u,1u,2u))&1u)<<j;
        \\    }
        \\    out[1]=planes.x; out[2]=planes.y; out[3]=planes.z;
        \\}
        \\
    );
    return s.bytes.toOwnedSlice(allocator);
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
    return emitCodegen(allocator, spec.codegen());
}

const prelude =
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
;

/// In-memory emission for the full lowered operator contract.
pub fn emitCodegen(allocator: std.mem.Allocator, spec: CodegenSpec) (Error || std.mem.Allocator.Error)![]u8 {
    _ = try dispatchCodegen(spec, 32);
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    switch (spec) {
        .matvec_quant => |p| try emitMatvec(&s, p),
        .matmul_tiled => |p| try emitMatmul(&s, p),
        .conv2d_direct => |p| try emitConv(&s, p),
        .elementwise => |p| try emitElementwise(&s, p),
        .reduce_norm => |p| try emitReduce(&s, p),
        .sdpa_decode => |p| try emitSdpa(&s, p),
        .grouped_matmul => |p| try emitGroupedMatmul(&s, p),
        .scan_linear => |p| try emitScan(&s, p),
        .orth_transform => |p| try emitOrth(&s, p),
        .sdpa => |p| try emitAttention(&s, p),
        .conv_nd => |p| try emitConvNd(&s, p),
        .fft => |p| try emitFft(&s, p),
        .scatter_add => |p| try emitScatterAdd(&s, p),
        .loop_region => |p| try emitLoopRegion(&s, p),
        .upsample_nd => |p| try emitUpsampleNd(&s, p),
        .tensor => |p| try emitTensor(&s, p),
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

pub const stable_rsqrt_seed = 0x5f375a86;
pub const stable_rsqrt_iterations = 4;
pub const stable_rsqrt_msl = std.fmt.comptimePrint(
    \\inline float zord_stable_rsqrt(float x) {{
    \\    #pragma clang fp contract(off)
    \\    uint bits = as_type<uint>(x);
    \\    if (bits < 0x00800000u || bits >= 0x7f800000u) return rsqrt(x);
    \\    float y = as_type<float>({d}u - (bits >> 1u));
    \\    #pragma unroll
    \\    for (uint j = 0u; j < {d}u; ++j) {{
    \\        float err = fma(-x * y, y, 1.0f);
    \\        y = fma(0.5f * y, err, y);
    \\    }}
    \\    return y;
    \\}}
    \\
, .{ stable_rsqrt_seed, stable_rsqrt_iterations });

pub fn emitWeightedRms(allocator: std.mem.Allocator, p: WeightedRms) (Error || std.mem.Allocator.Error)![]u8 {
    _ = try p.bindingBytes();
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    try s.constant("WIDTH", p.width);
    try s.constant("GAIN", p.gain_period);
    if (p.stable_rsqrt) try s.write(stable_rsqrt_msl);
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]]");
    if (p.gain_period != 0) try s.write(", device const float* gain [[buffer(2)]]");
    try s.write(", device const float* inv_width [[buffer(3)]], device const float* eps [[buffer(4)]]");
    if (p.residual != .none) try s.write(", device const float* residual [[buffer(5)]]");
    try s.write(
        \\, uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        \\    #pragma clang fp contract(off)
        \\    const uint base = row*WIDTH;
        \\    float sum = 0.0f;
        \\    for (uint j=lane; j<WIDTH; j+=32u) { const float v=x[base+j]; sum += v*v; }
        \\
    );
    try s.print("    const float scale = {s}(simd_sum(sum)*inv_width[0] + eps[0]);\n", .{if (p.stable_rsqrt) "zord_stable_rsqrt" else "rsqrt"});
    try s.write(
        \\    for (uint j=lane; j<WIDTH; j+=32u) {
        \\        const uint i=base+j;
        \\        const float y=x[i]*scale;
        \\
    );
    const term = if (p.gain_period == 0) "y" else "(y*gain[i%GAIN])";
    switch (p.residual) {
        .none => try s.print("        out[i]={s};\n", .{term}),
        .lhs => try s.print("        out[i]=residual[i]+{s};\n", .{term}),
        .rhs => try s.print("        out[i]={s}+residual[i];\n", .{term}),
    }
    try s.write("    }\n}\n");
    return s.bytes.toOwnedSlice(allocator);
}

pub fn emitHpleLookup(allocator: std.mem.Allocator, p: HpleLookup) (Error || std.mem.Allocator.Error)![]u8 {
    try p.validate();
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    const code_bytes = HpleLookup.codeBytes(p.codec).?;
    try s.constant("BLOCKS", p.width / 128);
    try s.constant("ROW_BYTES", p.width / 128 * (code_bytes + 2));
    try s.constant("CODE_BYTES", code_bytes);
    try s.constant("ORDER", p.order);
    try s.write("constant uint SIGNS[4] = {");
    for (0..4) |i| try s.print("0x{x}u,", .{@as(u32, @truncate(HpleLookup.signs >> @as(u7, @intCast(32 * i))))});
    try s.write("};\nconstant float CENTERS[] = {");
    for (HpleLookup.centroids(p.codec)) |v| try s.print("{e}f,", .{v});
    try s.write("};\ninline uint code(device const uchar* b, uint i) {\n");
    try s.write(switch (p.codec) {
        .hple_2b => "    return (uint(b[i/4u]) >> ((i%4u)*2u)) & 3u;\n",
        .hple_2_5b => "    return (min(uint(b[i/3u]), 215u) / (i%3u==0u ? 1u : i%3u==1u ? 6u : 36u)) % 6u;\n",
        .hple_3b => "    uint a=(i/8u)*3u; return ((uint(b[a]) | (uint(b[a+1u])<<8u) | (uint(b[a+2u])<<16u)) >> ((i%8u)*3u)) & 7u;\n",
        .hple_4b => "    return (uint(b[i/2u]) >> ((i%2u)*4u)) & 15u;\n",
        else => unreachable,
    });
    try s.write(
        \\}
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const uchar* table [[buffer(1)]],
        \\    device const uint* token [[buffer(2)]], device const uint* position [[buffer(3)]],
        \\    device uint* history [[buffer(4)]], device const uint* meta [[buffer(5)]],
        \\    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        \\    const uint t = token[0], pos = position[0], pad = meta[2];
        \\    ulong mixed = ulong(t) * (ulong(meta[6]) | (ulong(meta[7]) << 32u));
        \\    bool stopped = false;
        \\    for (uint lag=1u; lag<=meta[1]; ++lag) {
        \\        const uint prior = pos >= lag ? history[(pos-lag)%ORDER] : pad;
        \\        stopped = stopped || prior == pad;
        \\        mixed ^= ulong(stopped ? pad : prior) * (ulong(meta[6u+2u*lag]) | (ulong(meta[7u+2u*lag]) << 32u));
        \\    }
        \\    if (meta[3] && g==0u && lane==0u) history[pos%ORDER] = t;
        \\    const long m = long(meta[0]), rem = as_type<long>(mixed) % m;
        \\    const uint row = uint(rem < 0 ? rem + m : rem);
        \\    device const uchar* data = table + row*ROW_BYTES;
        \\    device const uchar* packed = data + g*CODE_BYTES;
        \\    device const uchar* scale_at = data + BLOCKS*CODE_BYTES + 2u*g;
        \\    const float scale = float(as_type<half>(ushort(uint(scale_at[0]) | (uint(scale_at[1]) << 8u))));
        \\    float4 v(CENTERS[code(packed,lane)],CENTERS[code(packed,lane+32u)],CENTERS[code(packed,lane+64u)],CENTERS[code(packed,lane+96u)]);
        \\    #pragma unroll
        \\    for (uint span=1u; span<32u; span*=2u) {
        \\        float4 peer = simd_shuffle_xor(v,span);
        \\        v = (lane&span)==0u ? v+peer : peer-v;
        \\    }
        \\    const float4 d(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
        \\    v=float4(d.xy+d.zw,d.xy-d.zw)*0.08838834764831844f;
        \\    #pragma unroll
        \\    for (uint part=0; part<4u; ++part) {
        \\        const float sign = ((SIGNS[part]>>lane)&1u) ? 1.0f : -1.0f;
        \\        out[g*128u+part*32u+lane] = (v[part]*sign)*scale;
        \\    }
        \\}
        \\
    );
    return s.bytes.toOwnedSlice(allocator);
}

pub fn dispatchDag(p: *const fused_dag.Dag) Error!Dispatch {
    return dispatchDagBatch(p, .{});
}

pub fn dispatchDagBatch(p: *const fused_dag.Dag, batch: fused_dag.Batch) Error!Dispatch {
    const n = try batch.validate(p, try p.layout());
    const groups = ceilDiv(n, 64);
    if (groups > std.math.maxInt(u32) / 64) return error.InvalidShape;
    return .{ .groups = .{ groups, 1, 1 }, .local = .{ 64, 1, 1 } };
}

pub fn emitDag(allocator: std.mem.Allocator, p: *const fused_dag.Dag) (Error || std.mem.Allocator.Error)![]u8 {
    return emitDagBatch(allocator, p, .{});
}

pub fn emitDagBatch(allocator: std.mem.Allocator, p: *const fused_dag.Dag, batch: fused_dag.Batch) (Error || std.mem.Allocator.Error)![]u8 {
    const layout = try p.layout();
    const work = try batch.validate(p, layout);
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude ++ "inline float dag_bf16(float v) {\n" ++
        "    uint b = as_type<uint>(v), m = b & 0x7fffffffu;\n" ++
        "    b = m > 0x7f800000u ? (b | 0x00400000u) : b + 0x7fffu + ((b >> 16u) & 1u);\n" ++
        "    return as_type<float>(b & 0xffff0000u);\n}\n" ++
        "kernel void zord_kernel(");
    for (layout.types[0..p.binding_count], 0..) |ty, i| {
        const name = switch (ty) {
            .f32 => "float",
            .bf16 => "ushort",
            .f16 => "half",
            .u32 => "uint",
        };
        try s.print("device {s}{s}* a{d} [[buffer({d})]], ", .{ if (i < p.output_count) "" else "const ", name, i, metal_abi.storageIndex(i) });
    }
    try s.write("uint gid [[thread_position_in_grid]]) {\n    #pragma clang fp contract(off)\n    #pragma clang fp reassociate(off)\n");
    if (batch.rows > 1) {
        try s.print("    if (gid >= {d}u) return;\n    const uint row = gid / {d}u, u0 = gid % {d}u;\n", .{ work, p.workItems(), p.workItems() });
        for (batch.strides[0..p.binding_count], 0..) |stride, slot| if (stride != 0) {
            try s.print("    a{d} += row * {d}u;\n", .{ slot, stride });
        };
    } else try s.write("    const uint u0 = gid;\n");
    var e: DagSource = .{ .s = &s };
    var walker: fused_dag.Evaluate(DagSource) = .{ .emitter = &e, .dag = p };
    var begin: usize = 0;
    while (begin < p.output_count) {
        const n = p.instructions[p.outputs[begin]].len;
        try s.print("    if (u0 < {d}u) {{\n", .{n});
        walker.used = 0;
        while (begin < p.output_count and p.instructions[p.outputs[begin]].len == n) : (begin += 1) {
            const v = try walker.eval(p.outputs[begin], 0);
            try s.print("    a{d}[u0] = v{d};\n", .{ begin, v });
        }
        try s.write("    }\n");
    }
    try s.write("}\n");
    return s.bytes.toOwnedSlice(allocator);
}

const DagSource = struct {
    pub const Index = u32;
    pub const Float = u32;
    pub const symbolic = true;
    const Loop = struct { index: Index, acc: Float };
    s: *Source,
    next: u32 = 1,

    fn temp(e: *DagSource) u32 {
        defer e.next += 1;
        return e.next;
    }

    pub fn index(e: *DagSource, n: u32) !Index {
        const v = e.temp();
        try e.s.print("    const uint u{d} = {d}u;\n", .{ v, n });
        return v;
    }

    fn symbol(op: fused_dag.IndexOp) u8 {
        return switch (op) {
            .add => '+',
            .sub => '-',
            .mul => '*',
            .div => '/',
            .mod => '%',
        };
    }

    pub fn imm(e: *DagSource, op: fused_dag.IndexOp, x: Index, k: u32) !Index {
        const v = e.temp();
        try e.s.print("    const uint u{d} = u{d} {c} {d}u;\n", .{ v, x, symbol(op), k });
        return v;
    }

    pub fn ix(e: *DagSource, op: fused_dag.IndexOp, x: Index, y: Index) !Index {
        const v = e.temp();
        try e.s.print("    const uint u{d} = u{d} {c} u{d};\n", .{ v, x, symbol(op), y });
        return v;
    }

    pub fn lt(e: *DagSource, x: Index, k: u32) !u32 {
        const v = e.temp();
        try e.s.print("    const bool p{d} = u{d} < {d}u;\n", .{ v, x, k });
        return v;
    }

    pub fn chooseIndex(e: *DagSource, p: u32, yes: Index, no: Index) !Index {
        const v = e.temp();
        try e.s.print("    const uint u{d} = p{d} ? u{d} : u{d};\n", .{ v, p, yes, no });
        return v;
    }

    pub fn chooseFloat(e: *DagSource, p: u32, yes: Float, no: Float) !Float {
        const v = e.temp();
        try e.s.print("    const float v{d} = p{d} ? v{d} : v{d};\n", .{ v, p, yes, no });
        return v;
    }

    pub fn loadIndex(e: *DagSource, slot: u8, i: Index) !Index {
        const v = e.temp();
        try e.s.print("    const uint u{d} = a{d}[u{d}];\n", .{ v, slot, i });
        return v;
    }

    pub fn load(e: *DagSource, slot: u8, ty: fused_dag.LoadType, i: Index) !Float {
        const v = e.temp();
        if (ty == .bf16) try e.s.print("    const float v{d} = as_type<float>(uint(a{d}[u{d}]) << 16u);\n", .{ v, slot, i }) else try e.s.print("    const float v{d} = float(a{d}[u{d}]);\n", .{ v, slot, i });
        return v;
    }

    pub fn literal(e: *DagSource, x: f32) !Float {
        const v = e.temp();
        try e.s.print("    const float v{d} = as_type<float>(0x{x}u);\n", .{ v, @as(u32, @bitCast(x)) });
        return v;
    }

    pub fn unaryOp(e: *DagSource, op: ir.UnaryKind, x: Float) !Float {
        const v = e.temp();
        var name: [16]u8 = undefined;
        try e.s.print("    const float v{d} = ", .{v});
        try unaryExpr(e.s, op, std.fmt.bufPrint(&name, "v{d}", .{x}) catch unreachable);
        try e.s.write(";\n");
        return v;
    }

    pub fn binaryOp(e: *DagSource, op: ir.BinaryKind, x: Float, y: Float) !Float {
        const v = e.temp();
        switch (op) {
            .min, .max, .pow => try e.s.print("    const float v{d} = {s}(v{d}, v{d});\n", .{ v, @tagName(op), x, y }),
            .add, .sub, .mul, .div => try e.s.print("    const float v{d} = v{d} {c} v{d};\n", .{ v, x, symbol(switch (op) {
                .add => .add,
                .sub => .sub,
                .mul => .mul,
                .div => .div,
                else => unreachable,
            }), y }),
        }
        return v;
    }

    pub fn castOp(e: *DagSource, ty: ir.DType, x: Float) !Float {
        if (ty == .f32) return x;
        const v = e.temp();
        try e.s.print("    const float v{d} = {s}(v{d}){s};\n", .{ v, if (ty == .bf16) "dag_bf16" else "float(half", x, if (ty == .f16) ")" else "" });
        return v;
    }

    pub fn where(e: *DagSource, cond: Float, yes: Float, no: Float) !Float {
        const v = e.temp();
        try e.s.print("    const float v{d} = v{d} != 0.0f ? v{d} : v{d};\n", .{ v, cond, yes, no });
        return v;
    }

    pub fn loopBegin(e: *DagSource, width: u32, initial: Float) !Loop {
        const at, const acc = .{ e.temp(), e.temp() };
        try e.s.print("    float v{d} = v{d};\n    for (uint u{d} = 0u; u{d} < {d}u; ++u{d}) {{\n", .{ acc, initial, at, at, width, at });
        return .{ .index = at, .acc = acc };
    }

    pub fn loopEnd(e: *DagSource, loop: Loop, value: Float) !void {
        try e.s.print("    v{d} = v{d};\n    }}\n", .{ loop.acc, value });
    }
};

pub fn emitPointwise(allocator: std.mem.Allocator, p: Pointwise) (Error || std.mem.Allocator.Error)![]u8 {
    _ = try p.bindingBytes();
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    try s.write("inline float bf16_round(float v) {\n" ++
        "    uint b = as_type<uint>(v), m = b & 0x7fffffffu;\n" ++
        "    b = m > 0x7f800000u ? (b | 0x00400000u) : b + 0x7fffu + ((b >> 16u) & 1u);\n" ++
        "    return as_type<float>(b & 0xffff0000u);\n}\n");
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]]");
    for (1..p.inputs + 1) |i| try s.print(", device const float* a{d} [[buffer({d})]]", .{ i, i });
    try s.print(", uint i [[thread_position_in_grid]]) {{\n    #pragma clang fp contract(off)\n    if (i >= {d}u) return;\n", .{p.count});
    for (p.instructions[0..p.len], 0..) |op, i| {
        try s.print("    float v{d} = ", .{i});
        switch (op) {
            .load => |l| if (l.map.period == 1)
                try s.print("a{d}[0]", .{l.binding})
            else if (l.map.repeat == 1 and l.map.period >= p.count)
                try s.print("a{d}[i]", .{l.binding})
            else
                try s.print("a{d}[(i / {d}u) % {d}u]", .{ l.binding, l.map.repeat, l.map.period }),
            .unary => |v| {
                var buf: [8]u8 = undefined;
                try unaryExpr(&s, v.op, std.fmt.bufPrint(&buf, "v{d}", .{v.x}) catch unreachable);
            },
            .binary => |v| switch (v.op) {
                .min, .max, .pow => try s.print("{s}(v{d}, v{d})", .{ @tagName(v.op), v.x, v.y }),
                else => try s.print("v{d} {c} v{d}", .{ v.x, @as(u8, switch (v.op) {
                    .add => '+',
                    .sub => '-',
                    .mul => '*',
                    .div => '/',
                    else => unreachable,
                }), v.y }),
            },
            .cast => |v| switch (v.dtype) {
                .bf16 => try s.print("bf16_round(v{d})", .{v.x}),
                .f16 => try s.print("float(half(v{d}))", .{v.x}),
                .f32 => try s.print("v{d}", .{v.x}),
                else => unreachable,
            },
            .select => |v| try s.print("v{d} != 0.0f ? v{d} : v{d}", .{ v.cond, v.yes, v.no }),
        }
        try s.write(";\n");
    }
    try s.print("    out[i] = v{d};\n}}\n", .{p.len - 1});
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

fn emitWeight(s: *Source, codec: CodecId, k: u32, n: u32) !void {
    try s.constant("K", k);
    if (core.quant_codec.exl3Rate(codec)) |rate| {
        try s.constant("TILE_COLS", n / 16);
        try s.constant("RATE", rate);
        try s.write(
            \\inline uint word_le(device const uchar* p) {
            \\    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
            \\}
            \\inline float weight(device const uchar* w, uint row, uint j) {
            \\    uint nt = row / 16u, n = row % 16u, k = j % 16u;
            \\    uint tile = (nt / TILE_COLS) * (K / 16u) * TILE_COLS + (j/16u)*TILE_COLS + nt%TILE_COLS;
            \\    device const uchar* b = w + tile * (16u*RATE);
            \\    uint lane = (n % 8u)*4u + (k/2u)%4u;
            \\    uint elem = (n/8u)*4u + (k/8u)*2u + k%2u;
            \\    uint start = (lane*4u*RATE + (elem+1u)*RATE/2u + 128u*RATE - 16u) % (128u*RATE);
            \\    uint index = start/32u, shift = start%32u;
            \\    uint a = word_le(b + 4u*index), z = word_le(b + 4u*((index+1u)%(4u*RATE)));
            \\    uint state = ((a << shift) | select(z >> ((32u-shift)&31u), 0u, shift==0u)) >> 16u;
            \\    uint x = state * 0x83dcd12du;
            \\    uint sum = (x&255u) + ((x>>8u)&255u) + ((x>>16u)&255u) + (x>>24u);
            \\    int numerator = int(1024u+sum)*1774 - 1329*2048;
            \\    return float(half(float(numerator)*0x1p-18f));
            \\}
            \\
        );
        return;
    }
    if (codec == .fp8_e4m3 or codec == .nvfp4_e2m1) try s.write(
        \\inline float e4m3(uint byte) {
        \\    uint e = (byte >> 3u) & 15u, m = byte & 7u;
        \\    uint normal = ((e+120u) << 23u) | (m << 20u);
        \\    uint bits = select(normal, as_type<uint>(float(m)*0x1p-9f), e==0u);
        \\    bits = select(bits, 0x7fc00000u, (byte&127u)==127u);
        \\    return as_type<float>(bits | ((byte&128u)<<24u));
        \\}
        \\
    );
    if (codec == .nvfp4_e2m1 or codec == .mxfp4_e2m1) try s.write(
        \\constant uint E2M1[8] = {0u, 0x3f000000u, 0x3f800000u, 0x3fc00000u,
        \\    0x40000000u, 0x40400000u, 0x40800000u, 0x40c00000u};
        \\inline float e2m1(uint nibble) {
        \\    return as_type<float>(E2M1[nibble&7u] | ((nibble&8u)<<28u));
        \\}
        \\
    );
    if (codec == .ternary_tq1_0) try s.write("constant uint POW3[5] = {1u, 3u, 9u, 27u, 81u};\n");
    switch (codec) {
        .f32 => try s.write("inline float weight(device const float* w, uint row, uint j) { return w[row*K+j]; }\n"),
        .f16 => try s.write("inline float weight(device const half* w, uint row, uint j) { return float(w[row*K+j]); }\n"),
        .bf16 => try s.write("inline float weight(device const ushort* w, uint row, uint j) { return as_type<float>(uint(w[row*K+j]) << 16u); }\n"),
        .lbf11 => try s.write(
            \\inline uint lbf_word(device const uchar* p) {
            \\    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
            \\}
            \\inline float weight(device const uchar* w, uint row, uint j) {
            \\    uint block = (row*K+j)/32u, i = j%32u;
            \\    device const uint* offsets = (device const uint*)w;
            \\    uint begin = offsets[block], size = offsets[block+1u] - begin;
            \\    device const uchar* b = w + begin;
            \\    if (size == 64u) return as_type<float>((uint(b[2u*i]) | (uint(b[2u*i+1u]) << 8u)) << 16u);
            \\    uint p = lbf_word(b), q = lbf_word(b+4u), r = lbf_word(b+8u);
            \\    uint code = ((p>>i)&1u) | (((q>>i)&1u)<<1u) | (((r>>i)&1u)<<2u);
            \\    uint e = code != 7u ? uint(b[12])+code : uint(b[45u+popcount(p&q&r&((1u<<i)-1u))]);
            \\    uint sm = b[13u+i];
            \\    return as_type<float>(((sm&128u)<<24u) | (e<<23u) | ((sm&127u)<<16u));
            \\}
            \\
        ),
        else => {
            const g = try geometry(codec);
            try s.constant("BLOCK_BYTES", g.block_bytes);
            try s.constant("BLOCK_ELEMS", g.block_elems);
            try s.write("constant uint ROW_BYTES = (K/BLOCK_ELEMS)*BLOCK_BYTES;\n");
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
                .fp8_e4m3 => "    return e4m3(b[i]);\n",
                .fp8_e5m2 => "    return float(as_type<half>(ushort(uint(b[i])<<8u)));\n",
                .nvfp4_e2m1 =>
                \\    uint q = uint(b[1u+i/2u]) >> (4u*(i%2u));
                \\    return e4m3(b[0]) * e2m1(q);
                \\
                ,
                .mxfp4_e2m1 =>
                \\    uint e = b[0], q = uint(b[1u+i%16u]) >> (4u*(i/16u));
                \\    uint bits = select((e-1u)<<23u, 0x00200000u << (e&1u), e<2u);
                \\    float value = (as_type<float>(bits)*2.0f)*e2m1(q);
                \\    return select(value, as_type<float>(0x7fc00000u), e==255u);
                \\
                ,
                .ternary_i2_s =>
                \\    uint q = (uint(b[i%32u]) >> (6u-2u*(i/32u))) & 3u;
                \\    return select(float(int(q)-1), as_type<float>(0x7fc00000u), q==3u);
                \\
                ,
                .ternary_tq1_0 =>
                \\    uint offset = select(i, i-160u, i>=160u);
                \\    uint digit = select(offset/32u, offset/16u, i>=160u);
                \\    uint pos = select(i%32u, 32u+offset%16u, i>=160u);
                \\    digit = select(digit, (i-240u)/4u, i>=240u);
                \\    pos = select(pos, 48u+i%4u, i>=240u);
                \\    uint q = (uint(b[pos])*POW3[digit]) & 255u;
                \\    return half_le(b+52u)*float(int((q*3u)>>8u)-1);
                \\
                ,
                .ternary_tq2_0 =>
                \\    uint q = (uint(b[(i/128u)*32u+i%32u]) >> (2u*((i/32u)%4u))) & 3u;
                \\    return half_le(b+64u)*float(int(q)-1);
                \\
                ,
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
    try emitWeight(s, p.codec_id, p.k, p.n);
    try s.constant("N", p.n);
    try s.constant("ROWS", p.rows_per_wg);
    try s.constant("SPLIT", p.split_k);
    const vector = (p.codec_id == .f32 or p.codec_id == .f16 or p.codec_id == .bf16) and p.k % 4 == 0 and p.split_k <= p.k / 4;
    const q4k_vector = p.codec_id == .gguf_q4_k and p.split_k <= p.k / 16;
    try s.constant("UNITS", p.k / @as(u32, if (vector) 4 else if (q4k_vector) 16 else 1));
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
        const vtype, const load4 = switch (p.codec_id) {
            .f32 => .{ "packed_float4", "float4(row4[j])" },
            .f16 => .{ "half4", "float4(row4[j])" },
            .bf16 => .{ "ushort4", "as_type<float4>(uint4(row4[j]) << 16u)" },
            else => unreachable,
        };
        try s.print(
            \\        device const {s}* row4 = (device const {s}*)w + row * UNITS;
            \\        device const packed_float4* x4 = (device const packed_float4*)x;
            \\        for (uint j = begin + lane; j < end;) {{
            \\            total += dot({s}, float4(x4[j]));
            \\            if (end - j <= lanes) break;
            \\            j += lanes;
            \\        }}
            \\
        , .{ vtype, vtype, load4 });
    } else if (q4k_vector) try s.write(
        \\        device const packed_float4* x4 = (device const packed_float4*)x;
        \\        for (uint j = begin + lane; j < end;) {
        \\            device const uchar* b = w + row*ROW_BYTES + (j/16u)*BLOCK_BYTES;
        \\            uint i = j%16u, g = i/2u, qshift = 4u*(g%2u);
        \\            uint lo = b[4u+g%4u], hi = b[8u+g%4u], mid = b[12u+g%4u];
        \\            uint sc = g < 4u ? lo & 63u : (mid & 15u) | ((lo >> 6u) << 4u);
        \\            uint mn = g < 4u ? hi & 63u : (mid >> 4u) | ((hi >> 6u) << 4u);
        \\            float d = half_le(b)*float(sc), m = half_le(b+2u)*float(mn);
        \\            uint4 bits = uint4(*((device const packed_uint4*)(b+16u+(g/2u)*32u+(i%2u)*16u)));
        \\            for (uint u = 0u; u < 4u; ++u) {
        \\                float4 q = float4((uint4(bits[u]) >> (uint4(0u,8u,16u,24u)+qshift)) & 15u);
        \\                total += dot(d*q-m, float4(x4[4u*j+u]));
        \\            }
        \\            if (end - j <= lanes) break;
        \\            j += lanes;
        \\        }
        \\
    ) else try s.write(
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
    if (matrixTileRows(p)) |rows| return emitCooperativeMatmul(s, p, rows);
    try emitWeight(s, p.codec_id, p.k, p.n);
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

/// The strip schedule pipelines four blocks in parallel; the block schedule
/// maps a whole 256-weight block to 32 adjacent lanes (one word per lane).
/// Both reuse their activation vectors across adjacent output channels.
pub fn emitQ4KMatvec(allocator: std.mem.Allocator, p: Matvec, rows: u32) (Error || std.mem.Allocator.Error)![]u8 {
    return emitQ4KMatvecScheduled(allocator, p, rows, .strips);
}

pub const Q4KLanes = enum { strips, block };

/// Horizontal projection fusion. Outputs are independent, with a single
/// activation shared by all participants: [out..., x, weight...].
pub const Q4KSiblings = struct {
    pub const capacity = 4;
    count: u8,
    k: u32,
    n: [capacity]u32 = @splat(0),
    activations: [capacity]?ir.UnaryKind = @splat(null),
    groups: u32,
    rows: u32,

    pub fn maxColumns(p: Q4KSiblings) u32 {
        return @reduce(.Max, @as(@Vector(capacity, u32), p.n));
    }

    pub fn dispatch(p: Q4KSiblings) Error!Dispatch {
        if (p.count < 2 or p.count > capacity or p.k == 0 or p.k % 256 != 0 or
            p.groups == 0 or p.groups > 32 or p.rows == 0 or p.rows > 8) return error.InvalidShape;
        var total: u32 = 0;
        for (p.n[0..p.count]) |n| {
            _ = try (CodegenSpec{ .matvec_quant = .{ .k = p.k, .n = n, .codec_id = .gguf_q4_k } }).outputLen();
            total = std.math.add(u32, total, ceilDiv(n, p.groups * p.rows)) catch return error.InvalidShape;
        }
        _ = std.math.mul(u32, total, p.groups * 32) catch return error.InvalidShape;
        return .{ .groups = .{ total, 1, 1 }, .local = .{ p.groups * 32, 1, 1 } };
    }

    pub fn hasActivations(p: Q4KSiblings) bool {
        for (p.activations[0..p.count]) |op| if (op != null) return true;
        return false;
    }

    pub fn bindingBytes(p: Q4KSiblings) Error![fused_dag.bindings]usize {
        _ = try p.dispatch();
        var sizes: [fused_dag.bindings]usize = @splat(0);
        sizes[p.count] = @as(usize, p.k) * 4;
        for (p.n[0..p.count], 0..) |n, i| {
            sizes[i] = @as(usize, n) * 4;
            sizes[p.count + 1 + i] = std.math.cast(usize, try matrixAllocationBound(.gguf_q4_k, p.k, n)) orelse return error.InvalidShape;
        }
        return sizes;
    }

    pub fn emit(allocator: std.mem.Allocator, p: Q4KSiblings) (Error || std.mem.Allocator.Error)![]u8 {
        _ = try p.dispatch();
        return emitQ4KMatvecBody(allocator, .{ .k = p.k, .n = p.n[0], .rows_per_wg = p.groups, .codec_id = .gguf_q4_k }, p.rows, .strips, p, false);
    }

    fn arguments(p: Q4KSiblings, s: *Source, weight_type: []const u8) !void {
        try s.write("kernel void zord_kernel(");
        for (0..p.count) |j| try s.print("device float* out{d} [[buffer({d})]], ", .{ j, j });
        try s.print("device const float* x [[buffer({d})]]", .{p.count});
        for (0..p.count) |j| try s.print(", device const {s}* w{d} [[buffer({d})]]", .{ weight_type, j, metal_abi.storageIndex(p.count + 1 + j) });
    }

    fn selectGroup(p: Q4KSiblings, s: *Source, coord: []const u8, tile_n: u32, weight_type: []const u8) !void {
        try s.print("    const uint group_id = {s};\n    uint N, gx; device float* out; device const {s}* w;\n", .{ coord, weight_type });
        const activation = p.hasActivations();
        if (activation) try s.write("    uint projection;\n");
        var begin: u32 = 0;
        for (p.n[0..p.count], 0..) |n, j| {
            const end = begin + ceilDiv(n, tile_n);
            if (j != 0) try s.write(" else ");
            if (j + 1 < p.count) try s.print("if (group_id < {d}u) ", .{end});
            try s.print("{{ N = {d}u; gx = group_id - {d}u; out = out{d}; w = w{d};", .{ n, begin, j, j });
            if (activation) try s.print(" projection = {d}u;", .{j});
            try s.write(" }");
            begin = end;
        }
        try s.write("\n");
    }
};

/// Two equal projections write only silu(gate) * up. ABI: [out,x,gate,up].
pub const Q4KSwiGlu = struct {
    k: u32,
    n: u32,
    groups: u32,
    rows: u32,

    fn matvec(p: Q4KSwiGlu) Matvec {
        return .{ .k = p.k, .n = p.n, .rows_per_wg = p.groups, .codec_id = .gguf_q4_k };
    }

    pub fn dispatch(p: Q4KSwiGlu) Error!Dispatch {
        _ = try (CodegenSpec{ .matvec_quant = p.matvec() }).outputLen();
        if (p.groups < 2 or p.groups > 32 or p.groups % 2 != 0 or p.rows == 0 or p.rows > 8) return error.InvalidShape;
        return .{ .groups = .{ ceilDiv(p.n, (p.groups / 2) * p.rows), 1, 1 }, .local = .{ 32 * p.groups, 1, 1 } };
    }

    pub fn bindingBytes(p: Q4KSwiGlu) Error![8]usize {
        _ = try p.dispatch();
        const weights = try matrixAllocationBound(.gguf_q4_k, p.k, p.n);
        return .{ @as(usize, p.n) * 4, @as(usize, p.k) * 4, weights, weights, 0, 0, 0, 0 };
    }

    pub fn emit(allocator: std.mem.Allocator, p: Q4KSwiGlu) (Error || std.mem.Allocator.Error)![]u8 {
        _ = try p.dispatch();
        return emitQ4KMatvecBody(allocator, p.matvec(), p.rows, .strips, null, true);
    }
};

pub fn emitQ4KMatvecScheduled(allocator: std.mem.Allocator, p: Matvec, rows: u32, lanes: Q4KLanes) (Error || std.mem.Allocator.Error)![]u8 {
    return emitQ4KMatvecBody(allocator, p, rows, lanes, null, false);
}

fn emitQ4KMatvecBody(allocator: std.mem.Allocator, p: Matvec, rows: u32, lanes: Q4KLanes, siblings: ?Q4KSiblings, swiglu: bool) (Error || std.mem.Allocator.Error)![]u8 {
    _ = (CodegenSpec{ .matvec_quant = p }).outputLen() catch return error.InvalidShape;
    if (p.codec_id != .gguf_q4_k or p.split_k != 1 or rows == 0 or rows > 8) return error.UnsupportedKernel;
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    if (siblings == null) try s.constant("N", p.n);
    try s.constant("BLOCKS", p.k / 256);
    try s.constant("ROWS", rows);
    try s.constant("GROUPS", p.rows_per_wg);
    const bindings = try epilogueBindings(p.epilogue);
    if (siblings) |pack| try pack.arguments(&s, "uint") else {
        try s.write(
            \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const uint* w [[buffer(2)]]
        );
        if (swiglu) try s.write(", device const uint* up [[buffer(3)]]");
        try epiArguments(&s, bindings);
    }
    try s.write(
        \\, uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
        \\
    );
    if (siblings) |pack| try pack.selectGroup(&s, "group", p.rows_per_wg * rows, "uint") else try s.write("    const uint gx = group;\n");
    if (swiglu) try s.write(
        \\    const uint row = (gx*(GROUPS/2u) + sg/2u)*ROWS;
        \\    const uint live = row < N ? min(ROWS, N-row) : 0u;
        \\    const device uint* weight = (sg&1u)==0u ? w : up;
        \\    threadgroup float partial[GROUPS*ROWS];
        \\
    ) else try s.write(
        \\    const uint row = (gx*GROUPS + sg)*ROWS;
        \\    if (row >= N) return;
        \\    const uint live = N%ROWS == 0u ? ROWS : min(ROWS, N-row);
        \\    const device uint* weight = w;
        \\
    );
    try s.write("    float acc[ROWS] = {};\n");
    try s.write(if (lanes == .block) q4k_matvec_block else
        \\    const uint word = (lane%4u)*2u, pair = (lane/4u)%2u;
        \\    for (uint block = lane/8u; block < BLOCKS; block += 4u) {
        \\        const device packed_float4* xp = reinterpret_cast<const device packed_float4*>(x + block*256u) + pair*16u + word;
        \\        float4 low[2][2], high[2][2];
        \\        float2 xs[2];
        \\        #pragma unroll
        \\        for (uint stripe = 0u; stripe < 2u; ++stripe) {
        \\            low[stripe][0] = xp[stripe*32u];
        \\            low[stripe][1] = xp[stripe*32u+1u];
        \\            high[stripe][0] = xp[stripe*32u+8u];
        \\            high[stripe][1] = xp[stripe*32u+9u];
        \\            xs[stripe] = float2(dot(low[stripe][0]+low[stripe][1], float4(1)), dot(high[stripe][0]+high[stripe][1], float4(1)));
        \\        }
        \\        #pragma unroll
        \\        for (uint r = 0u; r < ROWS; ++r) {
        \\            if (r >= live) break;
        \\            const device uint* b = weight + ((row+r)*BLOCKS+block)*36u;
        \\            const uint4 h = *(reinterpret_cast<const device uint4*>(b));
        \\            float2 dx = float2(as_type<half2>(h.x));
        \\            float2 sum = 0.0f;
        \\            const uint sh = pair*16u;
        \\            const uint2 header = uint2(h.y, h.z) >> sh;
        \\            const uint mix = h.w >> sh;
        \\            #pragma unroll
        \\            for (uint stripe = 0u; stripe < 2u; ++stripe) {
        \\                const uint2 stats = stripe == 0u ? header & 0x3f3fu : ((header >> 2u) & 0x3030u) | (uint2(mix, mix >> 4u) & 0x0f0fu);
        \\                const uint2 packed = *reinterpret_cast<device const uint2*>(b+4u+(pair+stripe*2u)*8u+word);
        \\                // Leave each nibble in place until the FP32 dot. Powers
        \\                // of two restore its value without extra integer shifts.
        \\                float4 pl = 0.0f, ph = 0.0f;
        \\                #pragma unroll
        \\                for (uint j = 0; j < 2; ++j) {
        \\                    const ushort2 q = as_type<ushort2>(packed[j]);
        \\                    const float4 a = low[stripe][j], b = high[stripe][j];
        \\                    pl = fma(float4(float2(q & 0x000fu), float2(q & 0x0f00u)), float4(a.xz, a.yw), pl);
        \\                    ph = fma(float4(float2(q & 0x00f0u), float2(q & 0xf000u)), float4(b.xz, b.yw), ph);
        \\                }
        \\                const float2 xy = float2(dot(pl, float4(1, 1, 1.f/256, 1.f/256)), dot(ph, float4(1.f/16, 1.f/16, 1.f/4096, 1.f/4096)));
        \\                sum += float2(dot(float2(stats.x & 63u, stats.x >> 8u), xy), dot(float2(stats.y & 63u, stats.y >> 8u), xs[stripe]));
        \\            }
        \\            acc[r] += dx.x*sum.x - dx.y*sum.y;
        \\        }
        \\    }
        \\
    );
    if (swiglu) {
        try s.write(
            \\    #pragma unroll
            \\    for (uint r = 0u; r < ROWS; ++r) {
            \\        if (r >= live) break;
            \\        float v = simd_sum(acc[r]);
            \\        if (lane == 0u) partial[sg*ROWS + r] = v;
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    if ((sg&1u) != 0u || lane != 0u) return;
            \\    #pragma unroll
            \\    for (uint r = 0u; r < ROWS; ++r) {
            \\        if (r >= live) break;
            \\        float gate = partial[sg*ROWS+r];
            \\        out[row+r] = (gate / (1.0f + exp(-gate))) * partial[(sg+1u)*ROWS+r];
            \\    }
            \\
        );
    } else {
        try s.write(
            \\    #pragma unroll
            \\    for (uint r = 0u; r < ROWS; ++r) {
            \\        if (r >= live) break;
            \\        float v = simd_sum(acc[r]);
            \\        if (lane != 0u) continue;
            \\        const uint j = row+r;
            \\
        );
        if (siblings) |pack| {
            for (pack.activations[0..pack.count], 0..) |op, j| if (op) |kind| {
                try s.print("        if (projection=={d}u) v = ", .{j});
                try unaryExpr(&s, kind, "v");
                try s.write(";\n");
            };
        }
        try finish(&s, p.epilogue, bindings, "j", "j");
    }
    try s.write("}\n");
    return s.bytes.toOwnedSlice(allocator);
}

const q4k_matvec_block =
    \\    const uint strip = lane / 8u, shift = (strip % 2u) * 16u;
    \\    const uint xoff = strip * 16u + lane % 8u;
    \\    for (uint block = 0u; block < BLOCKS; ++block) {
    \\        const device packed_float4* xp = reinterpret_cast<const device packed_float4*>(x + block*256u) + xoff;
    \\        const float4 lo = xp[0], hi = xp[8];
    \\        const float4 l = float4(lo.xz, lo.yw*(1.f/256)), hsc = float4(hi.xz*(1.f/16), hi.yw*(1.f/4096));
    \\        const float2 xs = float2(dot(lo, float4(1)), dot(hi, float4(1)));
    \\        #pragma unroll
    \\        for (uint r = 0u; r < ROWS; ++r) {
    \\            if (r >= live) break;
    \\            const device uint* b = weight + ((row+r)*BLOCKS+block)*36u;
    \\            const uint4 h = *(reinterpret_cast<const device uint4*>(b));
    \\            const float2 dx = float2(as_type<half2>(h.x));
    \\            const uint2 header = uint2(h.y, h.z) >> shift;
    \\            const uint mix = h.w >> shift;
    \\            const uint2 stats = strip < 2u ? header & 0x3f3fu : ((header >> 2u) & 0x3030u) | (uint2(mix, mix >> 4u) & 0x0f0fu);
    \\            const ushort2 q = as_type<ushort2>(b[4u+lane]);
    \\            const float2 xy = float2(dot(l, float4(float2(q & 0x000fu), float2(q & 0x0f00u))),
    \\                                     dot(hsc, float4(float2(q & 0x00f0u), float2(q & 0xf000u))));
    \\            const float2 sc = float2(stats.x & 63u, stats.x >> 8u);
    \\            const float2 mn = float2(stats.y & 63u, stats.y >> 8u);
    \\            acc[r] = fma(dx.x, dot(sc, xy), fma(-dx.y, dot(mn, xs), acc[r]));
    \\        }
    \\    }
    \\
;

/// Cooperative matrix tiles. Each packed weight is decoded once per slab;
/// FP32 accumulators stay in registers across the entire contraction.
pub const WideMatmul = struct {
    const Tile = struct {
        m: u32,
        n: u32,
        k: u32 = 32,
        threads: u32 = 128,
        groups_n: u32 = 2,
        pingpong: bool = false,
    };

    fn tile(p: Matmul) Tile {
        if (p.codec_id == .gguf_q4_k and p.k % 64 == 0) {
            // Decode the low/high nibble planes into one depth-64 stage.
            // Use wider output tiles only with enough independent columns.
            if (p.m >= 48 and p.n >= 64 * 256) return .{ .m = 64, .n = 64, .k = 64, .threads = 256, .groups_n = 4, .pingpong = true };
            if (p.m >= 32 and p.n <= 32 * 256 and p.k >= p.n) return .{ .m = 32, .n = 32, .k = 64, .pingpong = true };
            if (p.m >= 48) return .{ .m = 64, .n = 32, .k = 64, .pingpong = true };
        }
        return if (p.m >= 48) .{ .m = 64, .n = 32 } else .{ .m = 32, .n = 64 };
    }

    fn stageType(p: Matmul) []const u8 {
        return if (p.codec_id == .bf16) "float" else "half";
    }

    pub fn sharedBytes(p: Matmul) u32 {
        // Tail/epilogue output aliases the two operand tiles. The allocation
        // is large enough for a full FP32 result tile in either case.
        return scratchBytes(p, tile(p), 1);
    }

    fn scratchBytes(p: Matmul, t: Tile, projections: u32) u32 {
        const stages: u32 = if (t.pingpong) 2 else 1;
        return @max(stages * (t.m + projections * t.n) * t.k * @as(u32, if (p.codec_id == .bf16) 4 else 2), projections * t.m * t.n * 4);
    }

    fn pairTile(p: Matmul) Tile {
        if (p.m >= 48 and p.n >= 64 * 256) return .{ .m = 64, .n = 64, .k = 64, .threads = 256, .groups_n = 4 };
        return .{ .m = 32, .n = 32, .k = 64, .pingpong = true };
    }

    pub fn swigluSharedBytes(p: Matmul) u32 {
        return scratchBytes(p, pairTile(p), 2);
    }

    pub fn dispatchSwiGlu(p: Matmul) ?Dispatch {
        _ = WideMatmul.dispatch(p) orelse return null;
        const t = pairTile(p);
        if (p.codec_id != .gguf_q4_k or p.epilogue.len != 0 or p.k % t.k != 0) return null;
        return .{ .groups = .{ ceilDiv(p.n, t.n), ceilDiv(p.m, t.m), 1 }, .local = .{ t.threads, 1, 1 } };
    }

    pub fn dispatch(p: Matmul) ?Dispatch {
        const t = tile(p);
        if (!p.prefill or p.m < 16 or p.k % t.k != 0 or p.n < 64 or p.use_mma != true) return null;
        switch (p.codec_id) {
            .gguf_q4_k, .gguf_q6_k, .gguf_q4_0, .f16, .bf16 => {},
            else => return null,
        }
        _ = (CodegenSpec{ .matmul_tiled = p }).outputLen() catch return null;
        return .{ .groups = .{ ceilDiv(p.n, t.n), ceilDiv(p.m, t.m), 1 }, .local = .{ t.threads, 1, 1 } };
    }

    pub fn dispatchSiblings(p: Matmul, pack: Q4KSiblings) ?Dispatch {
        _ = pack.dispatch() catch return null;
        if (pack.hasActivations() or p.n != pack.maxColumns() or p.k != pack.k or p.codec_id != .gguf_q4_k or p.epilogue.len != 0) return null;
        var d = WideMatmul.dispatch(p) orelse return null;
        const t = tile(p);
        d.groups[0] = 0;
        for (pack.n[0..pack.count]) |width| d.groups[0] += ceilDiv(width, t.n);
        _ = std.math.mul(u32, d.groups[0], d.local[0]) catch return null;
        return d;
    }

    pub fn emit(allocator: std.mem.Allocator, p: Matmul) (Error || std.mem.Allocator.Error)![]u8 {
        return emitBody(allocator, p, null, false);
    }

    pub fn emitSwiGlu(allocator: std.mem.Allocator, p: Matmul) (Error || std.mem.Allocator.Error)![]u8 {
        _ = dispatchSwiGlu(p) orelse return error.UnsupportedKernel;
        return emitBody(allocator, p, null, true);
    }

    pub fn emitSiblings(allocator: std.mem.Allocator, p: Matmul, pack: Q4KSiblings) (Error || std.mem.Allocator.Error)![]u8 {
        _ = dispatchSiblings(p, pack) orelse return error.UnsupportedKernel;
        return emitBody(allocator, p, pack, false);
    }

    fn emitBody(allocator: std.mem.Allocator, p: Matmul, siblings: ?Q4KSiblings, swiglu: bool) (Error || std.mem.Allocator.Error)![]u8 {
        _ = WideMatmul.dispatch(p) orelse return error.UnsupportedKernel;
        var s: Source = .{ .allocator = allocator };
        defer s.bytes.deinit(allocator);
        try s.write(prelude ++ "#include <metal_simdgroup_matrix>\n");
        const ty = stageType(p);
        try s.print("typedef {s} Stage;\ntypedef {s}4 Stage4;\ntypedef simdgroup_{s}8x8 Matrix;\n", .{ ty, ty, ty });
        try s.constant("M", p.m);
        if (siblings == null) try s.constant("N", p.n);
        const t = if (swiglu) pairTile(p) else tile(p);
        const projections: u32 = if (swiglu) 2 else 1;
        try s.constant("PROJECTIONS", projections);
        try s.write(if (swiglu) "#define WEIGHTS(q) ((q)==0u ? w : up)\n" else "#define WEIGHTS(q) w\n");
        try s.constant("TM", t.m);
        try s.constant("TN", t.n);
        try s.constant("TK", t.k);
        try s.constant("THREADS", t.threads);
        try s.constant("GROUPS_N", t.groups_n);
        try s.constant("PINGPONG", @intFromBool(t.pingpong));
        try s.constant("CHECK_M", @intFromBool(p.m % t.m != 0));
        const tail_n = if (siblings) |pack| blk: {
            for (pack.n[0..pack.count]) |n| if (n % t.n != 0) break :blk true;
            break :blk false;
        } else p.n % t.n != 0;
        try s.constant("CHECK_N", @intFromBool(tail_n));
        try s.constant("SCRATCH_FLOATS", scratchBytes(p, t, projections) / 4);
        if (p.codec_id == .gguf_q4_k or p.codec_id == .gguf_q6_k or p.codec_id == .gguf_q4_0) {
            const g = try geometry(p.codec_id);
            try s.constant("K", p.k);
            try s.constant("BLOCK_BYTES", g.block_bytes);
            try s.constant("BLOCK_ELEMS", g.block_elems);
            try s.write(wide_packed_header);
            try s.write(switch (p.codec_id) {
                .gguf_q4_k => if (t.k == 64) wide_packed_q4k_pair else wide_packed_q4k,
                .gguf_q6_k => wide_packed_q6k,
                .gguf_q4_0 => wide_packed_q4_0,
                else => unreachable,
            });
        } else {
            try emitWeight(&s, p.codec_id, p.k, p.n);
            try s.print(
                \\inline void unpack16(device const {s}* w, uint row, uint k, threadgroup Stage* dst) {{
                \\    #pragma unroll
                \\    for (uint j = 0u; j < 16u; ++j) dst[(j/8u)*TN*8u + (j%8u)*8u] = Stage(weight(w, row, k+j));
                \\}}
                \\
            , .{weightType(p.codec_id)});
        }
        const bindings = try epilogueBindings(p.epilogue);
        if (siblings) |pack| try pack.arguments(&s, weightType(p.codec_id)) else {
            try s.print("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const {s}* w [[buffer(2)]]", .{weightType(p.codec_id)});
            if (swiglu) try s.print(", device const {s}* up [[buffer(3)]]", .{weightType(p.codec_id)});
            try epiArguments(&s, bindings);
        }
        try s.write(
            \\, uint2 group [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
            \\
        );
        if (siblings) |pack| try pack.selectGroup(&s, "group.x", t.n, weightType(p.codec_id)) else try s.write("    const uint gx = group.x;\n");
        try s.write(
            \\    // Keep every lane active for both barriers, even on a partial slab.
            \\    const uint row = group.y*TM, col = gx*TN;
            \\    constexpr uint RM = TM/(8u*(THREADS/32u/GROUPS_N)), RN = TN/(8u*GROUPS_N);
            \\    const uint sm = (sg/GROUPS_N)*RM*8u, sn = (sg%GROUPS_N)*RN*8u;
            \\    threadgroup float scratch[SCRATCH_FLOATS];
            \\    simdgroup_float8x8 c[PROJECTIONS][RM][RN];
            \\    #pragma unroll
            \\    for (uint q = 0; q < PROJECTIONS; ++q) {
            \\        #pragma unroll
            \\        for (uint i = 0; i < RM; ++i) {
            \\            #pragma unroll
            \\            for (uint j = 0; j < RN; ++j) c[q][i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            \\        }
            \\    }
            \\    for (uint k = 0u; k < K; k += TK) {
            \\        const uint stage = PINGPONG ? ((k/TK)%2u)*(TM+PROJECTIONS*TN)*TK : 0u;
            \\        threadgroup Stage* at = reinterpret_cast<threadgroup Stage*>(scratch) + stage;
            \\        threadgroup Stage* bt = at + TM*TK;
            \\        // Stage disjoint 8x8 matrix fragments. Each activation fragment
            \\        // is loaded once and shared across all N fragments in the slab.
            \\        #pragma unroll
            \\        for (uint ai = t; ai < TM*TK/8u; ai += THREADS) {
            \\            const uint ar = ai/(TK/8u), mx = (ai%(TK/8u))*8u, mr = row + ar;
            \\            threadgroup Stage4* av = reinterpret_cast<threadgroup Stage4*>(at + ((mx/8u)*TM + ar)*8u);
            \\            if (!CHECK_M || mr < M) {
            \\                device const packed_float4* src = reinterpret_cast<device const packed_float4*>(x + mr*K + k + mx);
            \\                av[0] = Stage4(src[0]);
            \\                av[1] = Stage4(src[1]);
            \\            } else {
            \\                av[0] = Stage4(0);
            \\                av[1] = Stage4(0);
            \\            }
            \\        }
            \\        #pragma unroll
            \\        for (uint wi = t; wi < PROJECTIONS*TN*2u; wi += THREADS) {
            \\            const uint q = wi/(TN*2u), nr = (wi/2u)%TN, wx = (wi%2u)*16u, nc = col + nr;
            \\            threadgroup Stage* weight_dst = bt + q*TN*TK + (wx/8u)*TN*8u + (nr/8u)*64u + nr%8u;
            \\            if (!CHECK_N || nc < N) unpack16(WEIGHTS(q), nc, k + wx, weight_dst);
            \\            else {
            \\                #pragma unroll
            \\                for (uint j = 0; j < 16; ++j) {
            \\                    const uint addr = (j/8u)*TN*8u + (j%8u)*8u;
            \\                    weight_dst[addr] = Stage(0);
            \\                    if (TK == 64u) weight_dst[addr+TN*32u] = Stage(0);
            \\                }
            \\            }
            \\        }
            \\        threadgroup_barrier(mem_flags::mem_threadgroup);
            \\        #pragma unroll
            \\        for (uint step = 0u; step < TK; step += 8u) {
            \\            Matrix a[RM], b[RN];
            \\            #pragma unroll
            \\            for (uint i = 0; i < RM; ++i) simdgroup_load(a[i], at + ((step/8u)*TM + sm + i*8u)*8u, 8u);
            \\            #pragma unroll
            \\            for (uint q = 0; q < PROJECTIONS; ++q) {
            \\                #pragma unroll
            \\                for (uint j = 0; j < RN; ++j) simdgroup_load(b[j], bt + q*TN*TK + ((step/8u)*TN + sn + j*8u)*8u, 8u);
            \\                #pragma unroll
            \\                for (uint i = 0; i < RM; ++i) {
            \\                    #pragma unroll
            \\                    for (uint j = 0; j < RN; ++j) simdgroup_multiply_accumulate(c[q][i][j], a[i], b[j], c[q][i][j]);
            \\                }
            \\            }
            \\        }
            \\        // The next stage can be uploaded before the other groups finish
            \\        // their MMAs only when it uses a disjoint buffer.
            \\        if (!PINGPONG) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    }
            \\
        );
        if (!swiglu and p.epilogue.len == 0 and p.m % t.m == 0 and !tail_n) {
            try s.write(
                \\    #pragma unroll
                \\    for (uint i = 0; i < RM; ++i) {
                \\        #pragma unroll
                \\        for (uint j = 0; j < RN; ++j) simdgroup_store(c[0][i][j], out + (row+sm+i*8u)*N + col+sn+j*8u, N);
                \\    }
                \\}
                \\
            );
        } else {
            try s.write(
                \\    // Tail/epilogue output aliases the operand stage allocation.
                \\    if (PINGPONG) threadgroup_barrier(mem_flags::mem_threadgroup);
                \\    #pragma unroll
                \\    for (uint q = 0; q < PROJECTIONS; ++q) {
                \\        #pragma unroll
                \\        for (uint i = 0; i < RM; ++i) {
                \\            #pragma unroll
                \\            for (uint j = 0; j < RN; ++j) simdgroup_store(c[q][i][j], scratch + q*TM*TN + (sm+i*8u)*TN + sn+j*8u, TN);
                \\        }
                \\    }
                \\    threadgroup_barrier(mem_flags::mem_threadgroup);
                \\    for (uint entry = t; entry < TM*TN; entry += THREADS) {
                \\        const uint m = row + entry/TN, n = col + entry%TN;
                \\        if (m >= M || n >= N) continue;
                \\        const uint i = m*N + n;
                \\        float v = scratch[entry];
                \\
            );
            if (swiglu) try s.write("        v = (v / (1.0f + exp(-v))) * scratch[TM*TN+entry];\n");
            try finish(&s, p.epilogue, bindings, "i", "n");
            try s.write("}\n");
        }
        return s.bytes.toOwnedSlice(allocator);
    }
};

const wide_packed_header =
    \\inline float hload(device const uchar* p) {
    \\    return float(*(device const half*)p);
    \\}
    \\inline void write_transposed4(threadgroup Stage* dst, uint j, Stage4 v) {
    \\    dst += (j/2u)*TN*8u + (j%2u)*32u;
    \\    #pragma unroll
    \\    for (uint i = 0u; i < 4u; ++i) dst[i*8u] = v[i];
    \\}
    \\inline device const uchar* block_at(device const uchar* w, uint row, uint k) {
    \\    return w + (row*(K/BLOCK_ELEMS) + k/BLOCK_ELEMS)*BLOCK_BYTES;
    \\}
    \\
;

const wide_packed_q4k =
    \\inline void unpack16(device const uchar* w, uint row, uint k, threadgroup Stage* dst) {
    \\    device const uchar* b = block_at(w, row, k);
    \\    const uint g = (k/32u)%8u;
    \\    const uint lo = b[4u+g%4u], hi = b[8u+g%4u], mid = b[12u+g%4u];
    \\    const uint sc = g < 4u ? lo & 63u : (mid & 15u) | ((lo >> 6u) << 4u);
    \\    const uint mn = g < 4u ? hi & 63u : (mid >> 4u) | ((hi >> 6u) << 4u);
    \\    const float d = hload(b)*float(sc), m = hload(b+2u)*float(mn);
    \\    const uint4 q = *(device const uint4*)(b+16u+(g/2u)*32u+k%32u);
    \\    #pragma unroll
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const uint4 bits = uint4(as_type<uchar4>(q[j]));
    \\        write_transposed4(dst, j, Stage4(d*float4((bits >> ((g%2u)*4u)) & 15u)-m));
    \\    }
    \\}
    \\
;

const wide_packed_q4k_pair =
    \\inline void unpack16(device const uchar* w, uint row, uint k, threadgroup Stage* dst) {
    \\    device const uchar* b = block_at(w, row, k);
    \\    const uint pair = (k/64u)%4u, shift = (pair%2u)*16u;
    \\    const uint4 h = *(device const uint4*)b;
    \\    const uint2 lo = h.yz >> shift;
    \\    const uint mid = h.w >> shift;
    \\    const uint2 bits = pair < 2u ? lo & 0x3f3fu : ((lo >> 2u) & 0x3030u) | (uint2(mid, mid >> 4u) & 0x0f0fu);
    \\    const float2 dm = float2(as_type<half2>(h.x));
    \\    const float2 d = dm.x*float2(bits.x & 63u, bits.x >> 8u), m = dm.y*float2(bits.y & 63u, bits.y >> 8u);
    \\    const uint4 q = *(device const uint4*)(b + 16u + pair*32u + k%32u);
    \\    #pragma unroll
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const uint4 code = uint4(as_type<uchar4>(q[j]));
    \\        write_transposed4(dst, j, Stage4(d.x*float4(code & 15u)-m.x));
    \\        write_transposed4(dst+TN*32u, j, Stage4(d.y*float4(code >> 4u)-m.y));
    \\    }
    \\}
    \\
;

const wide_packed_q6k =
    \\inline void unpack16(device const uchar* w, uint row, uint k, threadgroup Stage* dst) {
    \\    device const uchar* b = block_at(w, row, k);
    \\    const uint tile = (k/128u)%2u, plane = (k/32u)%4u, i = k%32u;
    \\    const float d = hload(b+208u)*float(as_type<char>(b[192u+tile*8u+plane*2u+i/16u]));
    \\    device const uchar* lo = b+tile*64u+(plane%2u)*32u+i;
    \\    device const uchar* hi = b+128u+tile*32u+i;
    \\    #pragma unroll
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const uint4 low = uint4(*(device const packed_uchar4*)(lo+j*4u));
    \\        const uint4 high = uint4(*(device const packed_uchar4*)(hi+j*4u));
    \\        const uint4 q = ((low >> (4u*(plane/2u))) & 15u) | (((high >> (2u*plane)) & 3u) << 4u);
    \\        write_transposed4(dst, j, Stage4(d*(float4(q)-32.0f)));
    \\    }
    \\}
    \\
;

const wide_packed_q4_0 =
    \\inline void unpack16(device const uchar* w, uint row, uint k, threadgroup Stage* dst) {
    \\    device const uchar* b = block_at(w, row, k);
    \\    const uint shift = (k%32u)/4u;
    \\    const float d = hload(b);
    \\    #pragma unroll
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const uint4 q = uint4(*(device const packed_uchar4*)(b+2u+j*4u));
    \\        write_transposed4(dst, j, Stage4(d*(float4((q >> shift) & 15u)-8.0f)));
    \\    }
    \\}
    \\
;

fn emitCooperativeMatmul(s: *Source, p: Matmul, rows: u32) !void {
    try s.write("#include <metal_simdgroup_matrix>\n");
    try emitWeight(s, p.codec_id, p.k, p.n);
    try s.constant("M", p.m);
    try s.constant("N", p.n);
    try s.constant("TM", rows);
    const b = try epilogueBindings(p.epilogue);
    try s.print("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const {s}* w [[buffer(2)]]", .{weightType(p.codec_id)});
    try epiArguments(s, b);
    try s.write(
        \\, uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\    threadgroup float a[8*9], b[8*9];
        \\    simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        \\    for (uint k = 0u; k < K;) {
        \\        uint span = min(8u, K-k);
        \\        for (uint t = lane; t < 64u; t += lanes) {
        \\            uint major = t/8u, minor = t%8u;
        \\            uint m = group.y*TM+major, n = group.x*8u+major;
        \\            a[major*9u+minor] = major < TM && m < M && minor < span ? x[m*K+k+minor] : 0.0f;
        \\            b[major*9u+minor] = n < N && minor < span ? weight(w, n, k+minor) : 0.0f;
        \\        }
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        simdgroup_float8x8 lhs, rhs;
        \\        simdgroup_load(lhs, a, 9u);
        \\        simdgroup_load(rhs, b, 9u, ulong2(0), true);
        \\        simdgroup_multiply_accumulate(sum, lhs, rhs, sum);
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        k += span;
        \\    }
        \\    simdgroup_store(sum, a, 9u);
        \\    simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint t = lane; t < 8u*TM; t += lanes) {
        \\        uint m = group.y*TM+t/8u, n = group.x*8u+t%8u;
        \\        if (m >= M || n >= N) continue;
        \\        uint i = m*N+n;
        \\        float v = a[t/8u*9u+t%8u];
        \\
    );
    try finish(s, p.epilogue, b, "i", "n");
    try s.write("}\n");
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

fn emitConvNd(s: *Source, p: ConvNd) !void {
    const l = try p.layout();
    const b = try epilogueBindings(p.epilogue);
    try s.write(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\                        device const float* w [[buffer(2)]], uint i [[thread_position_in_grid]]
    );
    // The comma after the grid builtin is added by epiArguments if needed.
    try epiArguments(s, b);
    try s.print(
        \\) {{
        \\    if (i >= {d}u) return;
        \\    const uint oc = i / {d}u % {d}u, n = i / {d}u;
        \\    const uint first = (oc / {d}u) * {d}u;
        \\    uint pos = i % {d}u;
        \\
    , .{ l.output_len, l.out_plane, p.out_c, l.out_plane * p.out_c, p.out_c / p.attr.groups, p.in_c / p.attr.groups, l.out_plane });
    var axis = p.attr.spatial_rank;
    while (axis > 0) {
        axis -= 1;
        try s.print("    const int o{d} = int(pos % {d}u); pos /= {d}u;\n", .{ axis, l.out_spatial[axis], l.out_spatial[axis] });
    }
    try s.print(
        \\    float v = 0.0f;
        \\    for (uint c = 0; c < {d}u; ++c) {{
        \\        const uint ic = first + c;
        \\        for (uint k = 0; k < {d}u; ++k) {{
        \\            uint kp = k;
        \\
    , .{ p.in_c / p.attr.groups, l.kernel_plane });
    axis = p.attr.spatial_rank;
    while (axis > 0) {
        axis -= 1;
        try s.print("            const int k{d} = int(kp % {d}u); kp /= {d}u;\n", .{ axis, l.kernel[axis], l.kernel[axis] });
        if (p.attr.transposed) {
            try s.print("            int x{d} = o{d} + {d} - k{d} * {d};\n", .{ axis, axis, p.attr.pads[axis], axis, p.attr.dilations[axis] });
            try s.print("            if (x{d} < 0 || x{d} % {d} != 0) continue;\n            x{d} /= {d};\n", .{ axis, axis, p.attr.strides[axis], axis, p.attr.strides[axis] });
        } else {
            try s.print("            const int x{d} = o{d} * {d} + k{d} * {d} - {d};\n            if (x{d} < 0) continue;\n", .{ axis, axis, p.attr.strides[axis], axis, p.attr.dilations[axis], p.attr.pads[axis], axis });
        }
        try s.print("            if (uint(x{d}) >= {d}u) continue;\n", .{ axis, l.in_spatial[axis] });
    }
    try s.print("            uint xi = n * {d}u + ic;\n", .{p.in_c});
    for (0..p.attr.spatial_rank) |d| try s.print("            xi = xi * {d}u + uint(x{d});\n", .{ l.in_spatial[d], d });
    if (p.attr.transposed) {
        const channels = p.out_c / p.attr.groups;
        try s.print("            const uint wi = (ic * {d}u + oc % {d}u) * {d}u + k;\n", .{ channels, channels, l.kernel_plane });
    } else {
        try s.print("            const uint wi = (oc * {d}u + c) * {d}u + k;\n", .{ p.in_c / p.attr.groups, l.kernel_plane });
    }
    try s.write("            v = fma(x[xi], w[wi], v);\n        }\n    }\n");
    try finish(s, p.epilogue, b, "i", "oc");
}

fn emitFft(s: *Source, p: Fft) !void {
    const l = try p.layout();
    try s.constant("N", l.n);
    try s.constant("HOP", l.hop);
    try s.constant("SIGNAL", l.signal_len);
    try s.constant("FRAMES", p.frames);
    try s.constant("BINS", l.bins);
    try s.constant("COMPS", l.components);
    try s.constant("ITEMS", l.work_items);
    try s.constant("RADIX2", l.radix2_len);
    if (l.radix2_len != 1) try s.constant("LOG_R", @ctz(l.radix2_len));
    try s.write("constant float TAU = 6.283185307179586f;\n");
    const sign = if (p.attr.inverse) "" else "-";
    if (l.odd_radix != 1) {
        try s.constant("ODD", l.odd_radix);
        try s.print(
            \\inline float2 fft_bin(thread const float2* a, uint k) {{
            \\    float2 sum = a[k % RADIX2];
            \\    for (uint o = 1u; o < ODD; ++o) {{
            \\        float angle = {s}TAU * float((o*k) % N) / float(N);
            \\        float re = cos(angle), im = sin(angle);
            \\        float2 x = a[o*RADIX2 + k%RADIX2];
            \\        sum += float2(x.x*re-x.y*im, x.x*im+x.y*re);
            \\    }}
            \\    return sum;
            \\}}
            \\
        , .{sign});
    }
    if (p.attr.window == .hann and l.n > 1) {
        // sin² is the periodic Hann window and stays well-conditioned near
        // the endpoints (1-cos loses significant bits when N is large).
        try s.write("inline float win(uint j) { float u = sin((0.5f*TAU / float(N))*float(min(j,N-j))); return u*u; }\n");
    } else try s.write("inline float win(uint) { return 1.0f; }\n");
    try s.print(
        \\inline void butterflies(thread float2* a) {{
        \\    for (uint half_width = 1u; half_width < RADIX2; half_width <<= 1u) {{
        \\        for (uint j = 0; j < N/2u; ++j) {{
        \\            uint k = j % half_width, u = 2u*(j-k) + k, v = u + half_width;
        \\            float angle = {s}TAU * float(k) / float(2u*half_width);
        \\            float re = cos(angle), im = sin(angle);
        \\            float2 b = a[v], t = float2(b.x*re-b.y*im, b.x*im+b.y*re), x = a[u];
        \\            a[u] = x + t;
        \\            a[v] = x - t;
        \\        }}
        \\    }}
        \\}}
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\                        uint i [[thread_position_in_grid]]) {{
        \\    if (i >= ITEMS) return;
        \\    thread float2 a[{d}];
        \\
    , .{ sign, l.n });
    const reverse = if (l.odd_radix != 1)
        "(j%ODD)*RADIX2 + (reverse_bits(j/ODD) >> (32u-LOG_R))"
    else if (l.n == 1) "j" else "reverse_bits(j) >> (32u-LOG_R)";
    const result = if (l.odd_radix == 1) "a[j]" else "fft_bin(a, j)";
    if (!p.attr.inverse) {
        try s.print(
            \\    uint offset = (i / FRAMES)*SIGNAL + (i % FRAMES)*HOP;
            \\    for (uint j = 0; j < N; ++j) {{
            \\        uint src = (offset + j)*COMPS;
            \\        a[{s}] = float2(x[src], {s}) * win(j);
            \\    }}
            \\    butterflies(a);
            \\    for (uint j = 0; j < BINS; ++j) {{
            \\        uint dest = 2u*(i*BINS + j);
            \\        float2 v = {s};
            \\        out[dest] = v.x; out[dest+1u] = v.y;
            \\    }}
            \\}}
            \\
        , .{ reverse, if (p.attr.real_input) "0.0f" else "x[src+1u]", result });
        return;
    }
    try s.print(
        \\    uint start = i * SIGNAL * COMPS;
        \\    for (uint j = 0; j < SIGNAL*COMPS; ++j) out[start+j] = 0.0f;
        \\    for (uint frame = 0; frame < FRAMES; ++frame) {{
        \\        for (uint j = 0; j < N; ++j) {{
        \\            bool mirror = j >= BINS;
        \\            uint src = 2u*((i*FRAMES + frame)*BINS + (mirror ? N-j : j));
        \\            float im = {s};
        \\            a[{s}] = float2(x[src], mirror ? -im : im);
        \\        }}
        \\        butterflies(a);
        \\        for (uint j = 0; j < N; ++j) {{
        \\            uint dest = start + (frame*HOP + j)*COMPS;
        \\            float2 v = {s} * (win(j) / float(N));
        \\            out[dest] += v.x;
        \\
    , .{ if (p.attr.real_input) "(j == 0u || j == N/2u) ? 0.0f : x[src+1u]" else "x[src+1u]", reverse, result });
    if (!p.attr.real_input) try s.write("            out[dest+1u] += v.y;\n");
    try s.write(
        \\        }
        \\    }
        \\    for (uint j = 0; j < SIGNAL; ++j) {
        \\        uint first = j < N ? 0u : (j-N)/HOP + 1u;
        \\        uint last = min(FRAMES-1u, j/HOP);
        \\        float norm = 0.0f;
        \\        for (uint frame = first; frame <= last; ++frame) {
        \\            float a = win(j-frame*HOP); norm += a*a;
        \\        }
        \\        if (norm != 0.0f) {
        \\            uint dest = start + j*COMPS;
        \\            for (uint c = 0; c < COMPS; ++c) out[dest+c] /= norm;
        \\        }
        \\    }
        \\}
        \\
    );
}

fn emitScatterAdd(s: *Source, p: ScatterAdd) !void {
    try s.constant("COUNT", (try p.inputLengths())[0]);
    try s.constant("WIDTH", p.width);
    try s.constant("INNER", p.inner);
    try s.constant("UPDATES", p.updates);
    try s.print(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\                        device const float* updates [[buffer(2)]], device const int* ids [[buffer(3)]],
        \\                        uint i [[thread_position_in_grid]]) {{
        \\    if (i >= COUNT) return;
        \\    uint row = i / (WIDTH*INNER), lane = i % INNER;
        \\    int slot = int(i / INNER % WIDTH);
        \\    float v = x[i];
        \\    for (uint j = row*UPDATES; j < (row+1u)*UPDATES; ++j) {{
        \\        uint k = j*INNER + lane;
        \\        int idx = ids[{s}];
        \\        if (idx < 0) idx += int(WIDTH);
        \\        if (idx == slot) v += updates[k];
        \\    }}
        \\    out[i] = v;
        \\}}
        \\
    , .{if (p.shared_indices) "j" else "k"});
}

fn emitLoopRegion(s: *Source, p: LoopRegion) !void {
    try s.constant("WIDTH", p.width);
    try s.constant("TRIPS", p.trips);
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]]");
    if (p.invariantCount() != 0) try s.write(", device const float* y [[buffer(2)]]");
    try s.write(
        \\, uint i [[thread_position_in_grid]]) {
        \\    if (i >= WIDTH) return;
        \\    float v = x[i];
        \\    for (uint t = 0; t < TRIPS; ++t) {
        \\
    );
    var ordinal: u32 = 0;
    for (p.steps[0..p.step_count]) |step| switch (step) {
        .unary => |op| {
            try s.write("        v = ");
            try unaryExpr(s, op, "v");
            try s.write(";\n");
        },
        .binary => |op| {
            const base = ordinal * p.width;
            ordinal += 1;
            switch (op) {
                .min, .max => try s.print("        v = {s}(v, y[{d}u+i]);\n", .{ @tagName(op), base }),
                .add, .sub, .mul, .div => {
                    const symbol: u8 = switch (op) {
                        .add => '+',
                        .sub => '-',
                        .mul => '*',
                        .div => '/',
                        else => unreachable,
                    };
                    try s.print("        v {c}= y[{d}u+i];\n", .{ symbol, base });
                },
                .pow => unreachable,
            }
        },
    };
    try s.write("    }\n    out[i] = v;\n}\n");
}

fn emitUpsampleNd(s: *Source, p: UpsampleNd) !void {
    const l = try p.layout();
    try s.constant("COUNT", l.output_len);
    try s.constant("OUT_PLANE", l.out_plane);
    try s.constant("IN_PLANE", l.in_plane);
    const linear = p.attr.kind == .upsample_linear;
    if (linear) {
        const expr: []const u8 = switch (p.attr.coordinate_mode) {
            .asymmetric => "float(j) * (float(in_n) / float(out_n))",
            .half_pixel => "(float(j) + 0.5f) * (float(in_n) / float(out_n)) - 0.5f",
            .align_corners => "out_n <= 1u ? 0.0f : float(j) * (float(in_n-1u) / float(out_n-1u))",
        };
        try s.print("inline float zord_coord(uint j, uint in_n, uint out_n) {{ return clamp({s}, 0.0f, float(in_n-1u)); }}\n", .{expr});
    } else {
        try s.write("inline uint zord_nearest(uint j, uint in_n, uint out_n) {\n");
        try s.write(switch (p.attr.coordinate_mode) {
            .asymmetric => "    uint num = j*in_n, den = out_n;\n",
            .half_pixel => "    uint num = uint(max(0, int((2u*j+1u)*in_n)-int(out_n))), den = 2u*out_n;\n",
            .align_corners => "    uint num = j*(in_n-1u), den = max(1u, out_n-1u);\n",
        });
        try s.write("    uint q = num/den;\n");
        if (p.attr.nearest_mode != .floor) {
            try s.write("    uint r = num%den;\n");
            try s.write(switch (p.attr.nearest_mode) {
                .floor => unreachable,
                .ceil => "    q += uint(r != 0u);\n",
                .round_prefer_floor => "    q += uint(r > den-r);\n",
                .round_prefer_ceil => "    q += uint(r >= den-r);\n",
            });
        }
        try s.write("    return min(q, in_n-1u);\n}\n");
    }
    try s.write(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\                        uint i [[thread_position_in_grid]]) {
        \\    if (i >= COUNT) return;
        \\    uint pos = i % OUT_PLANE, base = (i / OUT_PLANE)*IN_PLANE;
        \\
    );
    var axis = p.spatial_rank;
    while (axis > 0) {
        axis -= 1;
        if (linear) {
            try s.print("    float f{d} = zord_coord(pos % {d}u, {d}u, {d}u); pos /= {d}u;\n", .{ axis, l.output[axis], l.input[axis], l.output[axis], l.output[axis] });
            try s.print("    uint a{d} = uint(f{d}), b{d} = min(a{d}+1u, {d}u); float t{d} = f{d}-float(a{d});\n", .{ axis, axis, axis, axis, l.input[axis] - 1, axis, axis, axis });
        } else try s.print("    uint a{d} = zord_nearest(pos % {d}u, {d}u, {d}u); pos /= {d}u;\n", .{ axis, l.output[axis], l.input[axis], l.output[axis], l.output[axis] });
    }
    if (!linear) {
        try s.write("    uint src = 0u;\n");
        for (0..p.spatial_rank) |d| try s.print("    src = src * {d}u + a{d};\n", .{ l.input[d], d });
        try s.write("    out[i] = x[base+src];\n}\n");
        return;
    }
    try s.write("    float value = 0.0f;\n");
    for (0..@as(u32, 1) << @as(u5, @intCast(p.spatial_rank))) |corner| {
        try s.write("    { uint src = 0u; float weight = 1.0f;\n");
        for (0..p.spatial_rank) |d| {
            const high = corner & (@as(usize, 1) << @as(u3, @intCast(d))) != 0;
            try s.print("      src = src * {d}u + {c}{d}; weight *= {s}t{d};\n", .{ l.input[d], @as(u8, if (high) 'b' else 'a'), d, if (high) "" else "1.0f-", d });
        }
        try s.write("      if (weight != 0.0f) value += weight*x[base+src]; }\n");
    }
    try s.write("    out[i] = value;\n}\n");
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
    try s.write(", uint i [[thread_position_in_grid]]) {\n    if (i >= COUNT) return;\n");
    try emitOperand(s, "a", "x", p.lhsBroadcast(), p.count);
    switch (p.op) {
        .unary => |kind| {
            try s.write("    float v = ");
            try unaryExpr(s, kind, "a");
            try s.write(";\n");
        },
        .binary => |op| {
            try emitOperand(s, "b", "rhs", p.rhsBroadcast(), p.count);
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

fn emitTensor(s: *Source, t: Tensor) !void {
    try s.constant("COUNT", t.workItems(try t.outputLen()));
    switch (t) {
        .copy, .u32_to_f32 => {
            try s.print(
                \\kernel void zord_kernel(device {s}* out [[buffer(0)]], device const uint* x [[buffer(1)]],
                \\                        uint i [[thread_position_in_grid]]) {{
                \\    if (i < COUNT) out[i] = {s};
                \\}}
                \\
            , .{ if (t == .copy) "uint" else "float", if (t == .copy) "x[i]" else "float(x[i])" });
        },
        .decode, .gather_rows => {
            const codec = if (t == .decode) t.decode.codec_id else t.gather_rows.codec_id;
            const width = if (t == .decode) t.decode.width else t.gather_rows.width;
            try emitWeight(s, codec, width, if (t == .decode) t.decode.rows else t.gather_rows.rows);
            if (t == .gather_rows) try s.constant("ROWS", t.gather_rows.rows);
            try s.print("kernel void zord_kernel(device float* out [[buffer(0)]], device const {s}* x [[buffer(1)]],\n", .{weightType(codec)});
            if (t == .gather_rows) try s.write("                        device const uint* indices [[buffer(3)]],\n");
            try s.write("                        uint i [[thread_position_in_grid]]) {\n    if (i >= COUNT) return;\n");
            try s.write(if (t == .decode)
                "    out[i] = weight(x, i / K, i % K);\n}\n"
            else
                "    uint row = indices[i / K];\n    out[i] = row < ROWS ? weight(x, row, i % K) : 0.0f;\n}\n");
        },
        .gather_last => |p| {
            try s.constant("WIDTH", p.width);
            try s.constant("COLS", p.count);
            try s.constant("INNER", p.inner);
            try s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        device const uint* indices [[buffer(3)]], uint i [[thread_position_in_grid]]) {
                \\    if (i >= COUNT) return;
                \\    uint index = i / INNER;
                \\    uint col = indices[index % COLS];
                \\
            );
            if (p.signed) try s.write("    if ((col & 0x80000000u) != 0u) col += WIDTH;\n");
            try s.write("    out[i] = col < WIDTH ? x[((index / COLS) * WIDTH + col) * INNER + i % INNER] : 0.0f;\n}\n");
        },
        .concat_last => |p| {
            try s.constant("LEFT", p.left);
            try s.constant("RIGHT", p.right);
            try s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        device const float* rhs [[buffer(2)]], uint i [[thread_position_in_grid]]) {
                \\    if (i >= COUNT) return;
                \\    uint row = i / (LEFT + RIGHT), col = i % (LEFT + RIGHT);
                \\    out[i] = col < LEFT ? x[row * LEFT + col] : rhs[row * RIGHT + (col - LEFT)];
                \\}
                \\
            );
        },
        .reduce_sum, .reduce_max => |p| {
            try s.constant("WIDTH", p.width);
            try s.constant("INNER", p.inner);
            try s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        uint i [[thread_position_in_grid]]) {
                \\    if (i >= COUNT) return;
                \\    uint base = (i / INNER) * WIDTH * INNER + i % INNER;
                \\
            );
            try s.write(if (t == .reduce_sum)
                "    float v = 0.0f;\n    for (uint j = 0u; j < WIDTH; ++j) v += x[base + j * INNER];\n"
            else
                "    float v = -INFINITY;\n    for (uint j = 0u; j < WIDTH; ++j) v = max(v, x[base + j * INNER]);\n");
            try s.write("    out[i] = v;\n}\n");
        },
        .cache_append => |p| {
            try s.constant("CAPACITY", p.capacity);
            try s.constant("ROW_WORDS", p.wordsPerRow());
            try s.constant("SRC_STRIDE", p.input_stride / @as(u32, if (p.dtype == .f32) 1 else 2));
            try s.write(
                \\inline uint state_index(uint position, uint i) {
                \\    uint first = position % CAPACITY, row = i / ROW_WORDS;
                \\    uint slots_left = CAPACITY - first;
                \\    return (row < slots_left ? first + row : row - slots_left) * ROW_WORDS + i % ROW_WORDS;
                \\}
                \\inline uint src_index(uint i) { return (i / ROW_WORDS) * SRC_STRIDE + i % ROW_WORDS; }
                \\
            );
            if (p.dtype == .f32) return s.write(
                \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                \\                        device const uint* indices [[buffer(3)]], uint i [[thread_position_in_grid]]) {
                \\    if (i < COUNT) out[state_index(indices[0], i)] = x[src_index(i)];
                \\}
                \\
            );
            switch (p.dtype) {
                .f16 => try s.write("inline uint pack_kv(float2 x) { return as_type<uint>(half2(x)); }\n"),
                .bf16 => try s.write(
                    \\inline uint pack_kv(float2 x) {
                    \\    const uint2 b = as_type<uint2>(x);
                    \\    const uint2 r = select(b + 0x7fffu + ((b >> 16u) & 1u), b | 0x00400000u, (b & 0x7fffffffu) > 0x7f800000u);
                    \\    return (r.x >> 16u) | (r.y & 0xffff0000u);
                    \\}
                    \\
                ),
                .f32 => unreachable,
            }
            try s.write(
                \\kernel void zord_kernel(device uint* out [[buffer(0)]], device const float2* x [[buffer(1)]],
                \\                        device const uint* indices [[buffer(3)]], uint i [[thread_position_in_grid]]) {
                \\    if (i < COUNT) out[state_index(indices[0], i)] = pack_kv(x[src_index(i)]);
                \\}
                \\
            );
        },
    }
}

fn emitOperand(s: *Source, v: []const u8, buffer: []const u8, broadcast: Elementwise.Broadcast, count: u32) !void {
    try s.print("    float {s} = {s}[i", .{ v, buffer });
    if (broadcast.repeat != 1) try s.print(" / {d}u", .{broadcast.repeat});
    if (broadcast.period < ceilDiv(count, broadcast.repeat)) try s.print(" % {d}u", .{broadcast.period});
    try s.write("];\n");
}

fn emitReduce(s: *Source, p: Reduce) !void {
    try s.constant("WIDTH", p.width);
    if (p.kind == .argmax and p.width >= 4096) {
        return s.write(
            \\kernel void zord_kernel(device uint* out [[buffer(0)]], device const float* x [[buffer(1)]],
            \\    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
            \\    uint sg [[simdgroup_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
            \\    const uint base = row*WIDTH;
            \\    float top = -INFINITY;
            \\    uint first = WIDTH;
            \\    for (uint j=sg*lanes+lane; j<WIDTH; j+=min(lanes*4u,WIDTH-j)) {
            \\        const float v=x[base+j];
            \\        if (v>top || (first==WIDTH && v==top)) { top=v; first=j; }
            \\    }
            \\    const float max_value=simd_max(top);
            \\    first=simd_min(top==max_value ? first : WIDTH);
            \\    threadgroup float values[4];
            \\    threadgroup uint indices[4];
            \\    if (lane==0u) { values[sg]=max_value; indices[sg]=first; }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    if (sg==0u && lane==0u) {
            \\        top=values[0]; first=indices[0];
            \\        for(uint g=1u; g<4u; ++g) {
            \\            if(values[g]>top || (values[g]==top && indices[g]<first)) { top=values[g]; first=indices[g]; }
            \\        }
            \\        out[row]=first==WIDTH ? 0u : first;
            \\    }
            \\}
            \\
        );
    }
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

// One SIMD group consumes a 16x16 native trellis tile. For each lane,
// decode its consecutive windows from at most three wrapped words, then
// accumulate the two output columns (four input samples each).
pub const exl3_tile_msl =
    \\template <uint Rate, uint K, uint N, uint M>
    \\inline void project_rows(device const uint* tiles, device const float* x, uint n, uint lane, uint start, uint end, thread float2 (&acc)[M]) {
    \\    constexpr uint R=4u*Rate;
    \\    const uint k0=(lane&3u)*2u;
    \\    const uint first=lane*R+32u*R-16u, off=first&31u, a=(first>>5u)%R;
    \\    const uint b=(a+1u)%R, c=(a+2u)%R;
    \\    #pragma unroll
    \\    for(uint m=0; m<M; ++m) acc[m]=float2(0.0f);
    \\    for(uint kt=start; kt<end; ++kt) {
    \\        const device uint* tile=tiles+(kt*(N/16u)+n)*R;
    \\        uint hi, lo, ex=0u;
    \\        if (Rate==8u) {
    \\            // One coalesced word per lane; the previous lane holds the
    \\            // wrapped 16-bit history of this lane's first four samples.
    \\            const uint wc=tile[lane], wa=simd_shuffle(wc,(lane+31u)&31u);
    \\            hi=(wa<<16u)|(wc>>16u); lo=wc<<16u;
    \\        } else {
    \\            const uint wa=tile[a], wb=tile[b];
    \\            const uint wc=off+16u+R>64u ? tile[c] : 0u;
    \\            hi=(wa<<off)|((wb>>1u)>>(31u-off));
    \\            lo=(wb<<off)|((wc>>1u)>>(31u-off));
    \\            ex=wc<<off;
    \\        }
    \\        float4 v[M];
    \\        #pragma unroll
    \\        for(uint m=0; m<M; ++m) {
    \\            const device packed_float2* activation=(device const packed_float2*)(x+m*K+kt*16u+k0);
    \\            v[m]=float4(float2(activation[0]),float2(activation[4]));
    \\        }
    \\        #pragma unroll
    \\        for(uint e=0; e<8u; ++e) {
    \\            const uint s=(e+1u)*Rate/2u;
    \\            const uint bits=s<=16u ? hi>>(16u-s) : s<48u ? (hi<<(s-16u))|(lo>>(48u-s)) : lo;
    \\            const uint xbits=((s>48u ? (lo<<(s-48u))|(ex>>(80u-s)) : bits)&65535u)*0x83dcd12du;
    \\            const uint pairs=(xbits&0xff00ffu)+((xbits>>8u)&0xff00ffu);
    \\            const half sample=as_type<half>(ushort(0x6400u+(pairs&65535u)+(pairs>>16u)));
    \\            const float w=float(fma(sample,as_type<half>(ushort(0x1eeeu)),as_type<half>(ushort(0xc931u))));
    \\            #pragma unroll
    \\            for(uint m=0; m<M; ++m) acc[m][e/4u]=fma(v[m][e%4u],w,acc[m][e/4u]);
    \\        }
    \\    }
    \\    #pragma unroll
    \\    for(uint m=0; m<M; ++m) {
    \\        acc[m]+=simd_shuffle_xor(acc[m],1u);
    \\        acc[m]+=simd_shuffle_xor(acc[m],2u);
    \\    }
    \\}
    \\template <uint Rate, uint K, uint N>
    \\inline float2 project(device const uint* tiles, device const float* x, uint n, uint lane, uint start, uint end) {
    \\    float2 acc[1];
    \\    project_rows<Rate,K,N,1u>(tiles,x,n,lane,start,end,acc);
    \\    return acc[0];
    \\}
    \\
;

fn emitGroupedMatmul(s: *Source, p: GroupedMatmul) !void {
    if (core.quant_codec.exl3Rate(p.codec_id)) |rate| return emitGroupedTrellis(s, p, rate);
    try emitWeight(s, p.codec_id, p.k, p.n);
    try s.constant("N", p.n);
    try s.constant("EXPERTS", p.experts);
    try s.constant("TOP_K", p.top_k);
    try s.print("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const {s}* bank [[buffer(2)]], device const uint* indices [[buffer(3)]],\n", .{weightType(p.codec_id)});
    if (p.weighted_reduce) try s.write("    device const float* weights [[buffer(4)]],\n");
    try s.write(
        \\    uint i [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\    uint row = i % N;
        \\
    );
    if (p.weighted_reduce) try s.write(
        \\    uint token = i / N;
        \\    uint first = token * TOP_K, last = first + TOP_K;
        \\
    ) else try s.write(
        \\    uint first = i / N, last = first + 1u;
        \\    uint token = first / TOP_K;
        \\
    );
    try s.write(
        \\    float sum = 0.0f;
        \\    for (uint route = first; route < last; ++route) {
        \\        uint expert = indices[route];
        \\        if (expert >= EXPERTS) continue;
        \\        float partial = 0.0f;
        \\        for (uint j = lane; j < K; j += min(lanes, K-j))
        \\            partial = fma(x[token*K+j], weight(bank, expert*N+row, j), partial);
        \\        float dot = simd_sum(partial);
        \\
    );
    try s.write(if (p.weighted_reduce) "        sum = fma(dot, weights[route], sum);\n" else "        sum = dot;\n");
    try s.write("    }\n    if (lane == 0u) out[i] = sum;\n}\n");
}

fn emitGroupedTrellis(s: *Source, p: GroupedMatmul, rate: u32) !void {
    try emitWeight(s, p.codec_id, p.k, p.n);
    try s.write(exl3_tile_msl);
    try s.constant("N", p.n);
    try s.constant("EXPERTS", p.experts);
    try s.constant("TOP_K", p.top_k);
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]], device const uchar* bank [[buffer(2)]], device const uint* indices [[buffer(3)]],\n");
    if (p.weighted_reduce) try s.write("    device const float* weights [[buffer(4)]],\n");
    try s.write(
        \\    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\    const uint tile=g%TILE_COLS, row=g/TILE_COLS;
        \\
    );
    if (p.weighted_reduce)
        try s.write("    const uint token=row, first=row*TOP_K, last=first+TOP_K;\n")
    else
        try s.write("    const uint token=row/TOP_K, first=row, last=row+1u;\n");
    try s.print(
        \\    constexpr uint R={d}u;
        \\    if (lanes==32u) {{
        \\        float2 sum(0.0f);
        \\        for (uint r=first; r<last; ++r) {{
        \\            const uint e=indices[r];
        \\            if (e>=EXPERTS) continue;
        \\            device const uint* matrix=(device const uint*)bank + e*(K/16u)*TILE_COLS*(4u*R);
        \\            const float2 v=project<R,K,N>(matrix,x+token*K,tile,lane,0u,K/16u);
        \\
    , .{rate});
    try s.write(if (p.weighted_reduce) "            sum=fma(v,float2(weights[r]),sum);\n" else "            sum=v;\n");
    try s.write(
        \\        }
        \\        if ((lane&3u)==0u) {
        \\            const uint i=g*16u+lane/4u;
        \\            out[i]=sum.x; out[i+8u]=sum.y;
        \\        }
        \\        return;
        \\    }
        \\    if (lane>=16u) return;
        \\    float sum=0.0f;
        \\    for (uint r=first; r<last; ++r) {
        \\        const uint e=indices[r];
        \\        if (e>=EXPERTS) continue;
        \\        float value=0.0f;
        \\        for (uint j=0u; j<K; ++j) value=fma(x[token*K+j],weight(bank,e*N+tile*16u+lane,j),value);
        \\
    );
    try s.write(if (p.weighted_reduce) "        sum=fma(value,weights[r],sum);\n" else "        sum=value;\n");
    try s.write("    }\n    out[g*16u+lane]=sum;\n}\n");
}

fn emitOrth(s: *Source, p: OrthTransform) !void {
    try s.constant("WIDTH", p.width());
    try s.print("constant float NORMALIZE = {e}f;\n", .{1 / @sqrt(@as(f32, @floatFromInt(p.width())))});
    for (p.gains, 0..) |maybe, j| if (maybe) |g| {
        if (g.dtype == .bf16) {
            try s.print("#define G{d}(i) as_type<float>(uint(g{d}[(i)%{d}u])<<16u)\n", .{ j, j, g.period });
        } else {
            try s.print("#define G{d}(i) float(g{d}[(i)%{d}u])\n", .{ j, j, g.period });
        }
    };
    if (p.round_to == .bf16) try s.write(
        \\inline float orth_round(float v) {
        \\    uint b = as_type<uint>(v), m = b & 0x7fffffffu;
        \\    b = m > 0x7f800000u ? (b | 0x00400000u) : b + 0x7fffu + ((b >> 16u) & 1u);
        \\    return as_type<float>(b & 0xffff0000u);
        \\}
        \\
    );
    try s.print("#define IN(i) (x[i]{s})\n#define OUT(i,v) out[i] = {s}((v){s}{s}){s}\n", .{
        if (p.gains[0] != null) "*G0(i)" else "",
        switch (p.round_to) {
            .bf16 => "orth_round",
            .f16 => "float(half",
            else => "",
        },
        if (p.gains[1] != null) "*G1(i)" else "",
        if (p.gains[2] != null) "*G2(i)" else "",
        if (p.round_to == .f16) ")" else "",
    });
    try s.write("kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]]");
    var slot: usize = 2;
    for (p.gains, 0..) |maybe, j| if (maybe) |g| {
        const ty = switch (g.dtype) {
            .bf16 => "ushort",
            .f16 => "half",
            else => "float",
        };
        try s.print(", device const {s}* g{d} [[buffer({d})]]", .{ ty, j, slot });
        slot += 1;
    };
    try s.write(
        \\    , uint row [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
        \\    uint lanes [[threads_per_simdgroup]]) {
        \\    #pragma clang fp contract(off)
        \\    // One SIMD group holds a whole transform in registers. Retain the
        \\    // shared fallback for any other SIMD width.
        \\    if (lanes == 32u && (WIDTH == 64u || WIDTH == 128u)) {
        \\        if (j >= 32u) return;
        \\        uint base = row*WIDTH+j;
        \\        float4 v(IN(base), IN(base+32u), 0.0f, 0.0f);
        \\        if (WIDTH == 128u) { v.z=IN(base+64u); v.w=IN(base+96u); }
        \\        #pragma unroll
        \\        for (uint stride=1u; stride<32u; stride*=2u) {
        \\            const float4 peer = simd_shuffle_xor(v, stride);
        \\            v = (j&stride)==0u ? v+peer : peer-v;
        \\        }
        \\        const float4 d(v.x+v.y,v.x-v.y,v.z+v.w,v.z-v.w);
        \\        if (WIDTH == 128u) {
        \\            const float4 y = float4(d.xy+d.zw,d.xy-d.zw)*NORMALIZE;
        \\            OUT(base,y.x); OUT(base+32u,y.y); OUT(base+64u,y.z); OUT(base+96u,y.w);
        \\        } else {
        \\            OUT(base,d.x*NORMALIZE); OUT(base+32u,d.y*NORMALIZE);
        \\        }
        \\        return;
        \\    }
        \\    threadgroup float stage[WIDTH];
        \\    uint i = row*WIDTH+j;
        \\    float v = IN(i);
        \\    stage[j] = v;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint stride = 1u; stride < WIDTH; stride *= 2u) {
        \\        float other = stage[j ^ stride];
        \\        v = (j & stride) ? other-v : v+other;
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        stage[j] = v;
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }
        \\    OUT(i,v*NORMALIZE);
        \\}
        \\
    );
}

fn emitScan(s: *Source, p: ScanLinear) !void {
    try s.constant("STEPS", p.steps);
    try s.constant("CHANNELS", p.channels);
    try s.constant("WIDTH", p.state_width);
    try s.constant("CHUNKS", ceilDiv(p.state_width, 32));
    try s.write(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
        \\    device const float* rhs [[buffer(2)]], device const float* coeff [[buffer(3)]],
        \\    uint channel [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\    float state[CHUNKS] = {};
        \\    for (uint i = 0u; i < STEPS; ++i) {
        \\
    );
    try s.write(if (p.reverse) "        uint t = STEPS-1u-i;\n" else "        uint t = i;\n");
    try s.write("        uint base = t*CHANNELS+channel;\n        float y = 0.0f;\n");
    if (p.delta_rule) try s.write(
        \\        float predicted = 0.0f;
        \\        for (uint j = lane, c = 0u; j < WIDTH; j += lanes, ++c)
        \\            predicted = fma(state[c], x[t*WIDTH+j], predicted);
        \\        float delta = rhs[base] - simd_sum(predicted);
        \\        for (uint j = lane, c = 0u; j < WIDTH; j += lanes, ++c) {
        \\            float k = x[t*WIDTH+j];
        \\            state[c] = fma(k, delta, coeff[t]*state[c]);
        \\            y = fma(state[c], k, y);
        \\        }
        \\        y = simd_sum(y);
        \\
    ) else try s.write(
        \\        float input = x[base];
        \\        for (uint j = lane, c = 0u; j < WIDTH; j += lanes, ++c) {
        \\            uint iabc = (base*WIDTH+j)*3u;
        \\            state[c] = fma(rhs[iabc], state[c], rhs[iabc+1u]*input);
        \\            y = fma(rhs[iabc+2u], state[c], y);
        \\        }
        \\        y = fma(coeff[channel], input, simd_sum(y));
        \\
    );
    try s.write("        if (lane == 0u) out[base] = y;\n    }\n}\n");
}

/// Partitions one causal decode query per head. Heads sharing a KV head are
/// tiled together so each packed half4 load serves all their FP32 softmaxes.
/// The result uses the portable Attention.combine partials ABI.
pub fn emitSplitDecodeF16(allocator: std.mem.Allocator, p: Sdpa, splits: u32, heads_per_group: u32) (Error || std.mem.Allocator.Error)![]u8 {
    _ = try (CodegenSpec{ .sdpa_decode = p }).outputLen();
    if (!p.position_slot or p.kv_dtype != .f16 or p.head_dim % 128 != 0 or p.head_dim > 256 or p.valueWidth() != p.head_dim or
        splits < 2 or splits > 128 or heads_per_group == 0 or heads_per_group > 4 or p.q_heads / p.kv_heads % heads_per_group != 0 or
        @as(u64, p.q_heads) * splits * (p.head_dim + 2) > std.math.maxInt(u32)) return error.InvalidShape;
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    try s.constant("D", p.head_dim);
    try s.constant("KEYS", p.tokens);
    try s.constant("KV", p.kv_heads);
    try s.constant("GQA", p.q_heads / p.kv_heads);
    try s.constant("HEADS", heads_per_group);
    try s.constant("WINDOW", p.sliding_window);
    try s.constant("SPLITS", splits);
    try s.print("constant float SCALE = {e}f;\n", .{p.factor()});
    try s.write(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float4* q [[buffer(1)]],
        \\                        device const half4* k [[buffer(2)]], device const half4* v [[buffer(3)]],
        \\                        device const uint* pos [[buffer(4)]],
        \\                        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
        \\    constexpr uint C = D/128u, STRIDE = KV*D/4u;
        \\    const uint head = group.x*HEADS, kv = head/GQA;
        \\    const uint prefix = min(pos[0], KEYS-1u)+1u;
        \\    const uint visible = WINDOW == 0u ? prefix : min(prefix, WINDOW);
        \\    const uint span = max(32u, ((visible+4u*SPLITS-1u)/(4u*SPLITS))*4u);
        \\    const uint start = min(visible, group.y*span);
        \\    const uint len = min(span, visible-start);
        \\    const uint dst = (head*SPLITS+group.y)*(D+2u);
        \\    if (len == 0u) {
        \\        if (lane == 0u) for (uint h = 0u; h < HEADS; ++h) {
        \\            out[dst+h*SPLITS*(D+2u)+D] = -INFINITY;
        \\            out[dst+h*SPLITS*(D+2u)+D+1u] = 0.f;
        \\        }
        \\        return;
        \\    }
        \\    float4 query[HEADS][C], acc[HEADS][C] = {};
        \\    float top[HEADS], den[HEADS] = {};
        \\    #pragma unroll
        \\    for (uint h = 0u; h < HEADS; ++h) {
        \\        top[h] = -INFINITY;
        \\        #pragma unroll
        \\        for (uint c = 0u; c < C; ++c) query[h][c] = q[(head+h)*D/4u+c*32u+lane];
        \\    }
        \\    const uint base = (prefix-visible+start)*STRIDE + kv*D/4u+lane;
        \\    for (uint t = 0u; t < len; t += 4u) {
        \\        const uint live = min(4u, len-t), i = base+t*STRIDE;
        \\        float4 dots[HEADS] = {};
        \\        #pragma unroll
        \\        for (uint c = 0u; c < C; ++c) {
        \\            const uint j = i+c*32u;
        \\            const float4 k0 = float4(k[j]);
        \\            const float4 k1 = float4(k[j+(live > 1u ? STRIDE : 0u)]);
        \\            const float4 k2 = float4(k[j+(live > 2u ? 2u*STRIDE : 0u)]);
        \\            const float4 k3 = float4(k[j+(live > 3u ? 3u*STRIDE : 0u)]);
        \\            #pragma unroll
        \\            for (uint h = 0u; h < HEADS; ++h) {
        \\                const float4 x = query[h][c];
        \\                dots[h] += float4(dot(x,k0), dot(x,k1), dot(x,k2), dot(x,k3));
        \\            }
        \\        }
        \\        float4 weights[HEADS];
        \\        float decay[HEADS];
        \\        #pragma unroll
        \\        for (uint h = 0u; h < HEADS; ++h) {
        \\            const float4 d = dots[h];
        \\            const float4 score = float4(simd_sum(d.x), simd_sum(d.y), simd_sum(d.z), simd_sum(d.w))*SCALE;
        \\            // Inactive scores duplicate a live score, so cannot change max.
        \\            const float next = max(top[h], max(max(score.x,score.y),max(score.z,score.w)));
        \\            decay[h] = t == 0u ? 0.f : exp(top[h]-next);
        \\            weights[h] = select(float4(0.f), exp(score-next), uint4(0,1,2,3) < live);
        \\            den[h] = fma(den[h], decay[h], dot(weights[h], float4(1.f)));
        \\            top[h] = next;
        \\        }
        \\        #pragma unroll
        \\        for (uint c = 0u; c < C; ++c) {
        \\            const uint j = i+c*32u;
        \\            const float4 v0 = float4(v[j]);
        \\            const float4 v1 = float4(v[j+(live > 1u ? STRIDE : 0u)]);
        \\            const float4 v2 = float4(v[j+(live > 2u ? 2u*STRIDE : 0u)]);
        \\            const float4 v3 = float4(v[j+(live > 3u ? 3u*STRIDE : 0u)]);
        \\            #pragma unroll
        \\            for (uint h = 0u; h < HEADS; ++h) {
        \\                const float4 w = weights[h];
        \\                acc[h][c] = fma(w.w, v3, fma(w.z, v2, fma(w.y, v1, fma(w.x, v0, decay[h]*acc[h][c]))));
        \\            }
        \\        }
        \\    }
        \\    #pragma unroll
        \\    for (uint h = 0u; h < HEADS; ++h) {
        \\        device float* part = out+dst+h*SPLITS*(D+2u);
        \\        #pragma unroll
        \\        for (uint c = 0u; c < C; ++c) reinterpret_cast<device packed_float4*>(part)[c*32u+lane] = acc[h][c];
        \\        if (lane == 0u) { part[D] = top[h]; part[D+1u] = den[h]; }
        \\    }
        \\}
        \\
    );
    return s.bytes.toOwnedSlice(allocator);
}

/// SIMDgroups merge disjoint subsets of the partial rows in parallel. Each
/// lane loads one subset statistic, exposing the memory-level parallelism
/// that the portable single-SIMDgroup combine lacks.
pub fn emitSplitDecodeCombine(allocator: std.mem.Allocator, p: Attention, groups: u32) (Error || std.mem.Allocator.Error)![]u8 {
    _ = try (CodegenSpec{ .sdpa = p }).outputLen();
    if (p.pass != .combine or p.head_dim % 128 != 0 or p.head_dim > 256 or groups == 0 or groups > 8 or
        p.splits % groups != 0 or p.splits / groups > 32) return error.InvalidShape;
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.write(prelude);
    try s.constant("D", p.head_dim);
    try s.constant("SPLITS", p.splits);
    try s.constant("GROUPS", groups);
    try s.write(
        \\inline float zord_shifted_exp(float x, float top) { return exp(x == top ? 0.f : x-top); }
        \\kernel void zord_kernel(device float4* out [[buffer(0)]], device const float* parts [[buffer(1)]],
        \\                        uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        \\                        uint sg [[simdgroup_index_in_threadgroup]]) {
        \\    constexpr uint P = SPLITS/GROUPS, C = D/128u;
        \\    threadgroup float tops[GROUPS], dens[GROUPS];
        \\    threadgroup float4 partial[GROUPS][C*32u];
        \\    const device float* p = parts+(head*SPLITS+sg*P)*(D+2u);
        \\    const uint m = min(lane,P-1u)*(D+2u)+D;
        \\    const float l = lane < P ? p[m+1u] : 0.f;
        \\    const float top = simd_max(l > 0.f ? p[m] : -INFINITY);
        \\    const float factor = l > 0.f ? zord_shifted_exp(p[m],top) : 0.f;
        \\    const float den = simd_sum(factor*l);
        \\    float4 val[C] = {};
        \\    #pragma unroll
        \\    for (uint i = 0u; i < P; ++i) {
        \\        const float w = simd_shuffle(factor, ushort(i));
        \\        if (w > 0.f) {
        \\            const device packed_float4* row = (device const packed_float4*)(p+i*(D+2u));
        \\            #pragma unroll
        \\            for (uint c = 0u; c < C; ++c) val[c] = fma(float4(row[c*32u+lane]), w, val[c]);
        \\        }
        \\    }
        \\    #pragma unroll
        \\    for (uint c = 0u; c < C; ++c) partial[sg][c*32u+lane] = val[c];
        \\    if (lane == 0u) { tops[sg] = top; dens[sg] = den; }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (sg != 0u) return;
        \\    const float local_top = lane < GROUPS ? tops[lane] : -INFINITY;
        \\    const float global_top = simd_max(local_top);
        \\    const float local_den = lane < GROUPS ? dens[lane] : 0.f;
        \\    const float a = local_den > 0.f ? zord_shifted_exp(local_top, global_top) : 0.f;
        \\    const float total = simd_sum(local_den*a);
        \\    #pragma unroll
        \\    for (uint c = 0u; c < C; ++c) {
        \\        float4 result = 0.f;
        \\        #pragma unroll
        \\        for (uint i = 0u; i < GROUPS; ++i) result = fma(partial[i][c*32u+lane], simd_shuffle(a, ushort(i)), result);
        \\        out[(head*C+c)*32u+lane] = total > 0.f ? result/total : float4(0.f);
        \\    }
        \\}
        \\
    );
    return s.bytes.toOwnedSlice(allocator);
}

fn emitAttention(s: *Source, p: Attention) !void {
    try s.constant("D", p.head_dim);
    try s.constant("SPLITS", p.splits);
    try s.write("inline float shifted_exp(float score, float top) { return exp(score == top ? 0.0f : score-top); }\n");
    if (p.pass == .combine) {
        try s.write(
            \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* partials [[buffer(1)]],
            \\    uint qh [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
            \\    uint base = qh*SPLITS*(D+2u);
            \\    float top = -INFINITY;
            \\    for (uint s = 0u; s < SPLITS; ++s) {
            \\        uint b = base+s*(D+2u);
            \\        if (partials[b+D+1u] > 0.0f) top = max(top, partials[b+D]);
            \\    }
            \\    float acc[(D+31u)/32u] = {}, den = 0.0f;
            \\    for (uint s = 0u; s < SPLITS; ++s) {
            \\        uint b = base+s*(D+2u);
            \\        float l = partials[b+D+1u];
            \\        if (l > 0.0f) {
            \\            float factor = shifted_exp(partials[b+D], top);
            \\            den = fma(l, factor, den);
            \\            for (uint d = lane, c = 0u; d < D; d += lanes, ++c)
            \\                acc[c] = fma(partials[b+d], factor, acc[c]);
            \\        }
            \\    }
            \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) out[qh*D+d] = den > 0.0f ? acc[c]/den : 0.0f;
            \\}
            \\
        );
        return;
    }
    try emitWeight(s, p.kv_codec, p.head_dim, p.tokens * p.kv_heads);
    try s.constant("QH", p.q_heads);
    try s.constant("KV", p.kv_heads);
    try s.constant("KEYS", p.tokens);
    try s.constant("CHUNKS", ceilDiv(p.head_dim, 32));
    if (p.causal) try s.constant("QUERY_BASE", p.query_base);
    try s.print("constant float SCALE = {e}f;\n", .{p.factor()});
    try s.print(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* q [[buffer(1)]],
        \\    device const {s}* k [[buffer(2)]], device const {s}* v [[buffer(3)]],
        \\    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {{
        \\    uint qh = group.x, split = group.y, kvh = (qh % QH)/(QH/KV);
        \\    uint size = KEYS/SPLITS, extra = KEYS%SPLITS;
        \\    uint begin = split*size + min(split, extra);
        \\    uint end = begin + size + uint(split < extra);
        \\
    , .{ weightType(p.kv_codec), weightType(p.kv_codec) });
    if (p.causal) try s.write("    end = min(end, QUERY_BASE + qh/QH + 1u);\n");
    try s.write(
        \\    float acc[CHUNKS] = {}, query[CHUNKS] = {};
        \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) query[c] = q[qh*D+d];
        \\    float top = -INFINITY, den = 0.0f;
        \\    for (uint t = begin; t < end;) {
        \\        uint steps = min(8u, end-t);
        \\        float logits[8], next = top;
        \\        for (uint i = 0u; i < steps; ++i) {
        \\            uint key = (t+i)*KV+kvh;
        \\            float dot = 0.0f;
        \\            for (uint d = lane, c = 0u; d < D; d += lanes, ++c)
        \\                dot = fma(query[c], weight(k, key, d), dot);
        \\            logits[i] = simd_sum(dot)*SCALE;
        \\            next = max(next, logits[i]);
        \\        }
        \\        float old = t == begin ? 0.0f : shifted_exp(top, next);
        \\        den *= old;
        \\        for (uint d = lane, c = 0u; d < D; d += lanes, ++c) acc[c] *= old;
        \\        for (uint i = 0u; i < steps; ++i) {
        \\            float w = shifted_exp(logits[i], next);
        \\            den += w;
        \\            uint key = (t+i)*KV+kvh;
        \\            for (uint d = lane, c = 0u; d < D; d += lanes, ++c)
        \\                acc[c] = fma(w, weight(v, key, d), acc[c]);
        \\        }
        \\        top = next;
        \\        t += steps;
        \\    }
        \\
    );
    if (p.pass == .partial) try s.write(
        \\    uint base = (qh*SPLITS+split)*(D+2u);
        \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) out[base+d] = acc[c];
        \\    if (lane == 0u) { out[base+D] = top; out[base+D+1u] = den; }
        \\
    ) else try s.write(
        \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) out[qh*D+d] = den > 0.0f ? acc[c]/den : 0.0f;
        \\
    );
    try s.write("}\n");
}

fn emitSdpa(s: *Source, p: Sdpa) !void {
    try s.constant("D", p.head_dim);
    try s.constant("KV", p.kv_heads);
    try s.constant("GQA", p.q_heads / p.kv_heads);
    try s.constant("KEYS", p.keyCount());
    try s.constant("DV", p.valueWidth());
    try s.constant("CHUNKS", ceilDiv(p.head_dim, 32));
    try s.constant("VCHUNKS", ceilDiv(p.valueWidth(), 32));
    try s.print("constant float SCALE = {e}f;\n", .{p.factor()});
    try s.write(p.kv_dtype.mslRead());
    try s.write(
        \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* q [[buffer(1)]],
        \\    device const Kv* k [[buffer(2)]], device const Kv* v [[buffer(3)]],
        \\
    );
    if (p.runtime_visible) try s.write("    constant uint& runtime_keys [[buffer(4)]],\n");
    if (p.position_slot) try s.write("    device const uint* position [[buffer(4)]],\n");
    try s.write(
        \\    uint head [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
        \\
    );
    try s.write(if (p.position_slot)
        "    uint keys = min(position[0], KEYS - 1u) + 1u;\n"
    else if (p.runtime_visible)
        "    uint keys = min(runtime_keys, KEYS);\n"
    else
        "    uint keys = KEYS;\n");
    if (p.sliding_window == 0) try s.write("    uint first = 0u;\n") else try s.print("    uint first = keys - min(keys, {d}u);\n", .{p.sliding_window});
    try s.write(
        \\    uint h = head / GQA, qb = head*D;
        \\    float acc[VCHUNKS] = {};
        \\    float query[CHUNKS] = {};
        \\    for (uint d = lane, c = 0u; d < D; d += lanes, ++c) query[c] = q[qb+d];
        \\    float top = -INFINITY, den = 0.0f;
        \\    for (uint t = first; t < keys; ++t) {
        \\        uint row = t*KV+h, kb = row*D, vb = row*DV;
        \\        float dot = 0.0f;
        \\        for (uint d = lane, c = 0u; d < D; d += lanes, ++c) dot = fma(query[c], kv_read(k[kb+d]), dot);
        \\        float a = simd_sum(dot)*SCALE;
        \\        float next = max(top, a), old = t == first ? 0.0f : exp(top-next), w = exp(a-next);
        \\        den = fma(den, old, w);
        \\        for (uint d = lane, c = 0u; d < DV; d += lanes, ++c) acc[c] = fma(w, kv_read(v[vb+d]), acc[c]*old);
        \\        top = next;
        \\    }
        \\    if (keys == 0u) den = 1.0f;
        \\    for (uint d = lane, c = 0u; d < DV; d += lanes, ++c) out[head*DV+d] = acc[c]/den;
        \\}
        \\
    );
}
