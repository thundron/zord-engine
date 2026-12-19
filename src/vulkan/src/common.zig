const std = @import("std");

pub const allocator = std.heap.c_allocator;
// No async I/O workers are needed. The futex operations still permit callers
// on multiple foreign threads to serialize access to our Vulkan context.
pub const io = std.Io.Threaded.global_single_threaded.io();
pub const Failure = error{OperationFailed};
pub const lanes = 64;
pub const max_bindings = 14;
pub const required_bindings = 5; // HC's extra bindings are only needed on demand.

threadlocal var last_error: [1023:0]u8 = @splat(0);

pub fn lastError() [*:0]const u8 {
    return &last_error;
}

pub fn clearError() void {
    last_error[0] = 0;
}

fn setError(comptime format: []const u8, args: anytype) void {
    @memset(&last_error, 0);
    _ = std.fmt.bufPrint(&last_error, format, args) catch return;
}

pub fn report(comptime format: []const u8, args: anytype) Failure {
    setError(format, args);
    return error.OperationFailed;
}

pub fn ensureError(err: anyerror) void {
    if (last_error[0] == 0) setError("{s}", .{@errorName(err)});
}

pub fn positive(value: i32) Failure!u32 {
    if (value <= 0) return report("Tensor dimensions must be positive", .{});
    return @intCast(value);
}

pub fn wordBytes(words: u64) Failure!usize {
    // The shaders use uint32 indices; also keep host byte arithmetic checked.
    if (words > std.math.maxInt(u32) or words > std.math.maxInt(usize) / 4)
        return report("Tensor size overflow", .{});
    return @as(usize, @intCast(words)) * 4;
}

pub fn readSpan(ptr: ?[*]const u8, len: usize) Failure![]const u8 {
    const data = ptr orelse return report("Tensor pointer is null", .{});
    if (len > std.math.maxInt(usize) - @intFromPtr(data)) return report("Byte span overflows address space", .{});
    return data[0..len];
}

pub fn writeSpan(ptr: ?[*]u8, len: usize) Failure![]u8 {
    return @constCast(try readSpan(ptr, len));
}

pub const RmsPush = extern struct { width: u32, eps: f32 };
pub const RmsNormPush = extern struct { width: u32, eps: f32, add_one: u32, weight_stride: u32 = 0, round_bf16: u32 = 0 };
pub const RopePush = extern struct { seq: u32, width: u32, rot_dim: u32, three_axes: u32, offset: u32 = 0 };
pub const SdpaPush = extern struct {
    heads: u32,
    kv_heads: u32,
    seq: u32,
    width: u32,
    value_width: u32,
    scale: f32,
    token_major: u32 = 0,
    bf16: u32 = 0,
};

pub const SdpaStreamPush = extern struct { sdpa: SdpaPush, first: u32, last: u32, value_pass: u32 };

pub fn tensorBytes(dims: []const u32) Failure!usize {
    var words: u64 = 1;
    for (dims) |d| {
        words *= d;
        if (words > std.math.maxInt(u32)) return report("Tensor size overflow", .{});
    }
    return wordBytes(words);
}
pub const lm_head_group = 64;
pub const argmax_tile = 128;
pub const argmax_vector_tile = 16;
pub const argmax_vector_threads = 128;
pub const ArgmaxPush = extern struct {
    out: u32,
    in: u32,
    bits: u32 = 0,
    group: u32 = 0,
    scale_mode: u32 = 0,
    bias_mode: u32 = 0,
    rounding: u32 = 0,
    token_offset: u32 = 0,
    pair_offset: u32 = 0,

    pub fn shape(p: ArgmaxPush) Failure!?Qmm {
        if (p.in == 0 or p.in > std.math.maxInt(i32) or p.out == 0 or p.out > std.math.maxInt(i32) or p.rounding > 2)
            return report("Invalid lm_head argmax dimensions or rounding", .{});
        if (p.bits == 0) return null;
        if (p.bits != 4 and p.bits != 6 and p.bits != 8)
            return report("lm_head argmax affine bits must be 4, 6 or 8", .{});
        return try Qmm.shapePacked(1, p.out, p.in, p.group, p.bits);
    }

    pub fn groups(p: ArgmaxPush, vectorized: bool) u32 {
        return (p.out - 1) / (if (vectorized) @as(u32, argmax_vector_tile) else argmax_tile) + 1;
    }
};
pub const ArgmaxShard = extern struct {
    weights: u64,
    scales: u64,
    biases: u64,
    out: u32,
    bits: u32,
    group: u32,
    scale_mode: u32,
    bias_mode: u32,
};

pub const GemvPush = extern struct { out: u32, in: u32, scalar_weights: u32 = 0, round_bf16: u32 = 0 };
pub const QmmPush = extern struct { out: u32, in: u32, group: u32, bits: u32 };
pub const DensePush = extern struct { qmm: QmmPush, scale_mode: u32, bias_mode: u32, scalar_weights: u32 = 0 };

pub fn scalarWeightLoads(offset: u64) u32 {
    // A weight slab view can have a valid but less-than-uvec4-aligned base.
    return @intFromBool(offset % 16 != 0);
}

pub const rms_tile = 4;
pub const rms_max_width = 4096;
pub const RmsGemvPush = extern struct {
    out: u32,
    in: u32,
    eps: f32,
    add_one: u32,
    round_mode: u32,
};
pub const RmsQmmPush = extern struct {
    rms: RmsGemvPush,
    group: u32,
    bits: u32,
    scale_mode: u32,
    bias_mode: u32,
};

pub const ExpertAffine = extern struct { bits: u32, group: u32, scale_mode: u32, bias_mode: u32 };
pub const ExpertPush = extern struct {
    in: u32,
    intermediate: u32,
    out: u32,
    gu: ExpertAffine,
    dn: ExpertAffine,
    flags: u32,
    modes: u32,
    rank: u32,

    pub const rotate = 1;
    pub const weighted = 2;
    pub const accumulate = 4;

    pub fn shapes(p: ExpertPush) Failure![2]Qmm {
        if (p.in == 0 or p.out == 0 or p.intermediate == 0 or p.intermediate > 2048)
            return report("Expert dimensions must be positive with intermediate <= 2048", .{});
        if (p.flags > 7 or p.modes >= 1024 or (p.flags & rotate != 0 and p.intermediate % 64 != 0))
            return report("Invalid expert flags, modes, or signed FWHT width", .{});
        var modes = p.modes;
        while (modes != 0) : (modes >>= 2) if (modes & 3 == 3) return report("Invalid expert rounding mode", .{});
        for ([_]ExpertAffine{ p.gu, p.dn }) |fmt| {
            if (fmt.bits != 2 and fmt.bits != 3 and fmt.bits != 4 and fmt.bits != 6 and fmt.bits != 8)
                return report("Expert bits must be 2, 3, 4, 6 or 8", .{});
            if (fmt.scale_mode > 3 or fmt.bias_mode > 3)
                return report("Invalid expert metadata mode", .{});
        }
        return .{ try Qmm.shapePacked(1, 2 * p.intermediate, p.in, p.gu.group, p.gu.bits), try Qmm.shapePacked(1, p.out, p.intermediate, p.dn.group, p.dn.bits) };
    }
};

pub const IndexedMoePush = extern struct {
    in: u32,
    intermediate: u32,
    out: u32,
    experts: u32,
    top_k: u32,
    flags: u32,
    modes: u32,
    rank: u32 = 0, // filled by the recorder, never supplied by the router

    pub const split = 1;
    pub const rotate = 2;
    pub const max_width = 65536;
    pub const max_experts = 65536;
    pub const lut_words = 3 * 8;

    pub fn validate(p: IndexedMoePush, exl3: bool) Failure!void {
        if (p.in == 0 or p.in > max_width or p.out == 0 or p.out > max_width or p.intermediate == 0 or p.intermediate > 2048 or
            p.experts == 0 or p.experts > max_experts or p.top_k == 0 or p.top_k > @min(64, p.experts))
            return report("Invalid indexed MoE dimensions or top-k", .{});
        if (p.flags > (if (exl3) @as(u32, split) else split | rotate) or p.modes > 0xffff or p.rank != 0 or
            (p.flags & rotate != 0 and p.intermediate % 64 != 0) or
            (exl3 and (p.in % exl3_block != 0 or p.intermediate % exl3_block != 0 or p.out % exl3_block != 0)))
            return report("Invalid indexed MoE flags, modes, or transform dimensions", .{});
        var modes = p.modes;
        while (modes != 0) : (modes >>= 2) if (modes & 3 == 3) return report("Invalid indexed MoE rounding mode", .{});
    }
};

pub fn validateRmsProjection(k: u32, eps: f32, add_one: u32, round_mode: u32) Failure!void {
    if (k == 0 or k > rms_max_width) return report("Fused RMS width must be in 1..4096", .{});
    if (!std.math.isFinite(eps) or eps < 0 or add_one > 1 or round_mode > 2)
        return report("Invalid fused RMS epsilon, add_one or rounding mode", .{});
}
pub const HcPush = extern struct {
    hidden: u32,
    rank: u32,
    norm_stride: u32,
    with_inject: u32,
    input_mode: u32,
    down_mode: u32,
    inject_mode: u32,
    eps: f32,
};

pub const HcBatchPush = extern struct { hc: HcPush, copy_prev: u32 };

pub const Qmm = struct {
    x_bytes: usize,
    weights_bytes: usize,
    meta_bytes: usize,
    padded_meta_bytes: usize,
    out_bytes: usize,
    push: QmmPush,

    pub fn shape(m: u32, n: u32, k: u32, group: u32, bits: u32) Failure!Qmm {
        if (bits < 2 or bits > 4) return report("QMM bits must be 2, 3 or 4", .{});
        return shapePacked(m, n, k, group, bits);
    }

    pub fn shapePacked(m: u32, n: u32, k: u32, group: u32, bits: u32) Failure!Qmm {
        if (group != 32 and group != 64) return report("QMM group_size must be 32 or 64", .{});
        if (k % group != 0) return report("QMM In must be divisible by group_size", .{});
        const row_bits = @as(u64, k) * bits;
        if (row_bits % 32 != 0 or row_bits > std.math.maxInt(u32))
            return report("QMM packed row must contain whole words and fit a 32-bit bit offset", .{});
        const meta = @as(u64, n) * (k / group);
        if (meta > std.math.maxInt(u32) or meta > std.math.maxInt(usize) / 2)
            return report("QMM metadata index overflow", .{});
        return .{
            .x_bytes = try wordBytes(@as(u64, m) * k),
            .weights_bytes = try wordBytes(@as(u64, n) * (row_bits / 32)),
            .meta_bytes = @as(usize, @intCast(meta)) * 2,
            .padded_meta_bytes = try wordBytes((meta + 1) / 2),
            .out_bytes = try wordBytes(@as(u64, m) * n),
            .push = .{ .out = n, .in = k, .group = group, .bits = bits },
        };
    }
};

pub const exl3_block = 128;
pub const Exl3Push = extern struct { out: u32, in: u32, rate_x2: u32, use_out_scales: u32 };
pub const Exl3 = struct {
    x_bytes: usize,
    out_bytes: usize,
    // In order: trellis, suh, svh, optional out_scales (same shape as svh).
    weights_bytes: [4]usize,
    push: Exl3Push,

    pub fn shape(m: u32, n: u32, k: u32, rate_x2: u32, scales: bool) Failure!Exl3 {
        switch (rate_x2) {
            2...8, 10, 12, 14, 16 => {},
            else => return report("Unsupported EXL3 mul1 bitrate (rate_x2={d})", .{rate_x2}),
        }
        if (k % exl3_block != 0 or n % exl3_block != 0)
            return report("EXL3 In and Out must be multiples of 128", .{});
        const out_vec = try wordBytes(n);
        return .{
            .x_bytes = try wordBytes(@as(u64, m) * k),
            .out_bytes = try wordBytes(@as(u64, m) * n),
            .weights_bytes = .{
                try wordBytes(@as(u64, k / 16) * (n / 16) * (rate_x2 * 4)),
                try wordBytes(k),
                out_vec,
                if (scales) out_vec else 0,
            },
            .push = .{ .out = n, .in = k, .rate_x2 = rate_x2, .use_out_scales = @intFromBool(scales) },
        };
    }
};

pub const Exl3ExpertPush = extern struct {
    in: u32,
    intermediate: u32,
    out: u32,
    gu_rate: u32,
    up_rate: u32,
    dn_rate: u32,
    flags: u32,
    modes: u32,
    rank: u32,

    pub const gu_scaled = 1;
    pub const dn_scaled = 2;
    pub const split = 4;
    pub const up_scaled = 8;
    pub const weighted = 16;
    pub const accumulate = 32;

    pub fn shapes(p: Exl3ExpertPush) Failure!struct { gu: Exl3, dn: Exl3, up: ?Exl3 } {
        if (p.in == 0 or p.out == 0 or p.intermediate == 0 or p.intermediate > 2048 or p.flags > 63 or p.modes > 255)
            return report("Invalid EXL3 expert dimensions, flags, or rounding", .{});
        var modes = p.modes;
        while (modes != 0) : (modes >>= 2) if (modes & 3 == 3) return report("Invalid EXL3 expert rounding mode", .{});
        const separate = p.flags & split != 0;
        if (!separate and p.flags & up_scaled != 0) return report("Separate up scales require a split EXL3 expert", .{});
        return .{
            .gu = try Exl3.shape(1, if (separate) p.intermediate else 2 * p.intermediate, p.in, p.gu_rate, p.flags & gu_scaled != 0),
            .dn = try Exl3.shape(1, p.out, p.intermediate, p.dn_rate, p.flags & dn_scaled != 0),
            .up = if (separate) try Exl3.shape(1, p.intermediate, p.in, p.up_rate, p.flags & up_scaled != 0) else null,
        };
    }
};

pub fn swigluGroups(width: u32) u32 {
    return (width - 1) / (4 * lanes) + 1;
}
