//! Codegen fixture inventory and numerical oracles for the test-v2 suite.
const std = @import("std");
const builtin = @import("builtin");
const metal = @import("msl.zig");
const cpu = @import("cpu_simd.zig");
const spirv = @import("spirv.zig");
const ir = metal.ir;
const Spec = metal.KernelSpec;
const CodegenSpec = metal.CodegenSpec;
const gpa = std.testing.allocator;

const codecs = [_]metal.CodecId{ .f32, .f16, .bf16, .gguf_q4_0, .gguf_q8_0, .gguf_q4_k, .gguf_q6_k };

fn pipelineEpilogue() !ir.EpilogueChain {
    var ep: ir.EpilogueChain = .{};
    try ep.append(.{ .add_bias = 31 });
    try ep.append(.{ .unary = .relu });
    try ep.append(.{ .add_residual = 27 });
    try ep.append(.{ .mul_scale = 49 });
    try ep.append(.{ .clamp = .{ .lo = -2.5, .hi = 4 } });
    try ep.append(.{ .softcap = 3 });
    try ep.append(.{ .cast = .f16 });
    try ep.append(.{ .cast = .bf16 });
    return ep;
}

const conv_shape: metal.Conv2d = .{ .in_c = 4, .out_c = 6, .in_h = 4, .in_w = 11, .kh = 3, .kw = 8, .stride = .{ 2, 1 }, .pad = .{ 1, 2 }, .groups = 2, .batch = 2 };
const pool_shape: metal.Pool2d = .{ .in_h = 4, .in_w = 11, .kh = 2, .kw = 9, .stride = .{ 1, 2 }, .pad = .{ 1, 2 } };

const trellis_codecs = [_]metal.CodecId{
    .exl3_mul1_r2, .exl3_mul1_r3, .exl3_mul1_r4,  .exl3_mul1_r5,  .exl3_mul1_r6,
    .exl3_mul1_r7, .exl3_mul1_r8, .exl3_mul1_r10, .exl3_mul1_r12,
};
const narrow_codecs = [_]metal.CodecId{
    .ternary_i2_s, .ternary_tq1_0, .ternary_tq2_0,
    .fp8_e4m3,     .fp8_e5m2,      .nvfp4_e2m1,
    .mxfp4_e2m1,
};
const cache_codecs = [_]metal.CodecId{ .f32, .bf16, .gguf_q8_0, .gguf_q4_0 };

const modality_convs = [_]struct { name: []const u8, p: metal.ConvNd, out: [3]u32 }{
    .{ .name = "conv_1d", .p = .{ .attr = .{ .spatial_rank = 1, .strides = .{ 2, 1, 1 }, .pads = .{ 1, 0, 0, 2, 0, 0 }, .dilations = .{ 2, 1, 1 } }, .batch = 2, .in_c = 3, .out_c = 5, .input = .{ 7, 1, 1 }, .kernel = .{ 3, 1, 1 } }, .out = .{ 3, 1, 1 } },
    .{ .name = "conv_2d_grouped", .p = .{ .attr = .{ .groups = 2, .strides = .{ 1, 2, 1 }, .pads = .{ 1, 0, 0, 0, 2, 0 }, .dilations = .{ 2, 1, 1 } }, .batch = 2, .in_c = 4, .out_c = 6, .input = .{ 5, 4, 1 }, .kernel = .{ 2, 3, 1 } }, .out = .{ 4, 2, 1 } },
    .{ .name = "conv_3d_causal_depthwise", .p = .{ .attr = .{ .spatial_rank = 3, .groups = 2, .strides = .{ 1, 2, 2 }, .pads = .{ 4, 0, 1, 0, 1, 0 }, .dilations = .{ 2, 1, 2 } }, .batch = 2, .in_c = 2, .out_c = 4, .input = .{ 4, 3, 5 }, .kernel = .{ 3, 2, 2 } }, .out = .{ 4, 2, 2 } },
    .{ .name = "conv_transpose_1d", .p = .{ .attr = .{ .spatial_rank = 1, .transposed = true, .groups = 2, .strides = .{ 2, 1, 1 }, .pads = .{ 2, 0, 0, 1, 0, 0 }, .dilations = .{ 2, 1, 1 }, .output_padding = .{ 1, 0, 0 } }, .batch = 2, .in_c = 4, .out_c = 6, .input = .{ 4, 1, 1 }, .kernel = .{ 3, 1, 1 } }, .out = .{ 9, 1, 1 } },
    .{ .name = "conv_transpose_2d", .p = .{ .attr = .{ .transposed = true, .groups = 2, .strides = .{ 3, 2, 1 }, .pads = .{ 0, 2, 0, 1, 0, 0 }, .dilations = .{ 1, 2, 1 }, .output_padding = .{ 2, 1, 0 } }, .batch = 2, .in_c = 6, .out_c = 4, .input = .{ 2, 3, 1 }, .kernel = .{ 2, 3, 1 } }, .out = .{ 6, 8, 1 } },
    .{ .name = "conv_transpose_3d", .p = .{ .attr = .{ .spatial_rank = 3, .transposed = true, .strides = .{ 2, 1, 2 }, .pads = .{ 1, 1, 0, 0, 1, 1 }, .dilations = .{ 1, 2, 1 }, .output_padding = .{ 1, 1, 0 } }, .in_c = 2, .out_c = 3, .input = .{ 2, 2, 3 }, .kernel = .{ 2, 2, 2 } }, .out = .{ 4, 3, 5 } },
};

const modality_ffts = [_]struct { name: []const u8, p: metal.Fft }{
    .{ .name = "fft_real_hann", .p = .{ .attr = .{ .fft_len = 16, .hop_length = 5, .window = .hann }, .batch = 3, .frames = 4, .signal_len = 33 } },
    .{ .name = "ifft_real_hann", .p = .{ .attr = .{ .inverse = true, .fft_len = 16, .hop_length = 5, .window = .hann }, .batch = 2, .frames = 4 } },
    .{ .name = "fft_complex", .p = .{ .attr = .{ .real_input = false, .fft_len = 8 }, .batch = 2, .frames = 2 } },
    .{ .name = "ifft_complex_gapped", .p = .{ .attr = .{ .inverse = true, .real_input = false, .fft_len = 8, .hop_length = 11 }, .batch = 3, .frames = 3 } },
    .{ .name = "ifft_complex_hann", .p = .{ .attr = .{ .inverse = true, .real_input = false, .fft_len = 16, .hop_length = 3, .window = .hann }, .batch = 2, .frames = 3 } },
    .{ .name = "fft_length_one", .p = .{ .attr = .{ .fft_len = 1, .window = .hann }, .frames = 3 } },
    .{ .name = "fft_400_hann", .p = .{ .attr = .{ .fft_len = 400, .hop_length = 160, .window = .hann }, .batch = 2, .frames = 3, .signal_len = 721 } },
    .{ .name = "ifft_400_hann", .p = .{ .attr = .{ .inverse = true, .fft_len = 400, .hop_length = 160, .window = .hann }, .frames = 3 } },
    .{ .name = "fft_1024", .p = .{ .attr = .{ .fft_len = 1024, .window = .hann }, .batch = 2 } },
};

const modality_resize = [_]struct { name: []const u8, p: metal.UpsampleNd }{
    .{ .name = "nearest_2d_floor", .p = .{ .attr = .{ .kind = .upsample_nearest, .coordinate_mode = .half_pixel }, .spatial_rank = 2, .planes = 2, .input = .{ 3, 4, 1 }, .output = .{ 37, 8, 1 } } },
    .{ .name = "nearest_3d_ceil", .p = .{ .attr = .{ .kind = .upsample_nearest, .nearest_mode = .ceil, .coordinate_mode = .half_pixel }, .spatial_rank = 3, .planes = 2, .input = .{ 3, 2, 2 }, .output = .{ 21, 4, 5 } } },
    .{ .name = "nearest_2d_ties_floor", .p = .{ .attr = .{ .kind = .upsample_nearest, .nearest_mode = .round_prefer_floor, .coordinate_mode = .half_pixel }, .spatial_rank = 2, .planes = 1, .input = .{ 1, 4, 1 }, .output = .{ 2, 14, 1 } } },
    .{ .name = "nearest_2d_ties_ceil", .p = .{ .attr = .{ .kind = .upsample_nearest, .nearest_mode = .round_prefer_ceil, .coordinate_mode = .half_pixel }, .spatial_rank = 2, .planes = 1, .input = .{ 1, 2, 1 }, .output = .{ 2, 41, 1 } } },
    .{ .name = "bilinear_half_pixel", .p = .{ .attr = .{ .kind = .upsample_linear, .coordinate_mode = .half_pixel }, .spatial_rank = 2, .planes = 2, .input = .{ 3, 4, 1 }, .output = .{ 5, 8, 1 } } },
    .{ .name = "trilinear_align_corners", .p = .{ .attr = .{ .kind = .upsample_linear, .coordinate_mode = .align_corners }, .spatial_rank = 3, .planes = 2, .input = .{ 2, 3, 4 }, .output = .{ 1, 4, 7 } } },
};

const modality_loop: metal.LoopRegion = .{
    .width = 95,
    .trips = 7,
    .step_count = 4,
    .steps = .{ .{ .binary = .mul }, .{ .binary = .add }, .{ .unary = .neg }, .{ .unary = .abs }, .{ .unary = .neg }, .{ .unary = .neg }, .{ .unary = .neg }, .{ .unary = .neg } },
};

fn modalityConv(fixture: usize) !metal.ConvNd {
    var p = modality_convs[fixture].p;
    if (fixture == 1) {
        try p.epilogue.append(.{ .add_bias = 13 });
        try p.epilogue.append(.{ .unary = .relu });
    }
    return p;
}

/// The same fixture inventory is used by freestanding tests and host-side
/// compiler/validator drivers. The core suite itself launches no tools.
pub fn validationSuite(validate: fn (CodegenSpec) anyerror!void) !void {
    const ep = try pipelineEpilogue();
    for (codecs) |codec| {
        const block = (try metal.geometry(codec)).block_elems;
        const k = @max(block * 2, 20);
        try validate(.{ .matvec_quant = .{ .codec_id = codec, .k = k, .n = 7, .rows_per_wg = 2, .split_k = 3, .epilogue = ep } });
        try validate(.{ .matmul_tiled = .{ .codec_id = codec, .m = 5, .k = k, .n = 7, .tile_m = 2, .tile_n = 3, .tile_k = 17, .epilogue = ep } });
        const width = @max(block, 3);
        try validate(.{ .tensor = .{ .decode = .{ .codec_id = codec, .width = width, .rows = 3 } } });
        try validate(.{ .tensor = .{ .gather_rows = .{ .codec_id = codec, .width = width, .rows = 3, .count = 7 } } });
    }
    for (narrow_codecs ++ trellis_codecs ++ .{metal.CodecId.lbf11}) |codec| {
        const trellis = isTrellis(codec);
        const n: u32 = if (trellis) 32 else 7;
        const k: u32 = if (trellis) 32 else @max(32, (try metal.geometry(codec)).block_elems);
        try validate(.{ .matvec_quant = .{ .codec_id = codec, .k = k, .n = n, .rows_per_wg = 2, .split_k = 3 } });
        try validate(.{ .matmul_tiled = .{ .codec_id = codec, .m = 5, .k = k, .n = n, .tile_m = 2, .tile_n = 3, .tile_k = 17 } });
        try validate(.{ .tensor = .{ .decode = .{ .codec_id = codec, .width = k, .rows = n } } });
        try validate(.{ .tensor = .{ .gather_rows = .{ .codec_id = codec, .width = k, .rows = n, .count = 7 } } });
    }
    for ([_]metal.CodecId{ .f16, .bf16, .gguf_q4_k, .nvfp4_e2m1, .exl3_mul1_r2, .ternary_i2_s, .ternary_tq1_0, .ternary_tq2_0 }) |codec| {
        const k: u32 = if (isTrellis(codec)) 32 else @max(16, (try metal.geometry(codec)).block_elems);
        for ([_]bool{ false, true }) |weighted| try validate(.{ .grouped_matmul = .{
            .codec_id = codec,
            .k = k,
            .n = 16,
            .tokens = 3,
            .experts = 5,
            .top_k = 4,
            .weighted_reduce = weighted,
        } });
    }
    for ([_]metal.CodecId{ .f32, .f16, .bf16, .gguf_q4_k, .exl3_mul1_r6 }) |codec| {
        try validate(.{ .matmul_tiled = .{
            .codec_id = codec,
            .k = if (isTrellis(codec)) 32 else if (codec == .gguf_q4_k) 256 else 19,
            .m = 13,
            .n = if (isTrellis(codec)) 16 else 27,
            .tile_m = 8,
            .tile_n = 8,
            .tile_k = 8,
            .epilogue = ep,
        } });
    }
    try validate(.{ .matmul_tiled = .{ .codec_id = .lbf11, .m = 13, .k = 96, .n = 27, .use_mma = true, .epilogue = ep } });
    try validate(.{ .matmul_tiled = .{ .codec_id = .f32, .m = 13, .k = 19, .n = 27, .use_mma = true, .epilogue = ep } });
    for ([_]metal.CodecId{ .f16, .bf16, .gguf_q4_k }) |codec| {
        try validate(.{ .matmul_tiled = .{ .codec_id = codec, .k = if (codec == .gguf_q4_k) 256 else 19, .m = 13, .n = 27 } });
    }
    try validate(.{ .matvec_quant = .{ .codec_id = .gguf_q4_k, .k = 256, .n = 3, .split_k = 17 } });
    for ([_]ir.OrthTransformKind{ .fwht64, .had128 }) |kind| try validate(.{ .orth_transform = .{ .kind = kind, .rows = 3 } });
    for ([_]bool{ false, true }) |delta| for ([_]bool{ false, true }) |reverse| try validate(.{ .scan_linear = .{
        .steps = 7,
        .channels = 9,
        .state_width = 37,
        .delta_rule = delta,
        .reverse = reverse,
    } });
    for (cache_codecs) |codec| {
        var attention: metal.Attention = .{ .head_dim = 64, .q_heads = 4, .kv_heads = 2, .queries = 9, .tokens = 64, .kv_codec = codec };
        try validate(.{ .sdpa = attention });
        attention.query_base = 10;
        attention.splits = 7;
        attention.pass = .partial;
        try validate(.{ .sdpa = attention });
        attention.pass = .combine;
        try validate(.{ .sdpa = attention });
    }
    try validate(.{ .sdpa = .{ .head_dim = 37, .q_heads = 4, .kv_heads = 2, .queries = 3, .tokens = 64, .causal = false } });
    try validate(.{ .matvec_quant = .{ .codec_id = .f16, .k = 9, .n = 7 } });
    try validate(.{ .matvec_quant = .{ .codec_id = .f32, .k = 9, .n = 7 } });
    var conv = conv_shape;
    conv.epilogue = ep;
    try validate(.{ .conv2d_direct = conv });
    for (std.enums.values(ir.UnaryKind)) |u| {
        var own_ep: ir.EpilogueChain = .{};
        try own_ep.append(.{ .unary = u });
        try validate(.{ .elementwise = .{ .op = .{ .unary = u }, .count = 11, .epilogue = own_ep } });
    }
    for (std.enums.values(ir.BinaryKind)) |op| {
        try validate(.{ .elementwise = .{ .op = .{ .binary = op }, .count = 51, .rhs_period = 3, .channels = 3, .epilogue = ep } });
    }
    try validate(.{ .elementwise = .{ .op = .{ .binary = .sub }, .count = 51, .lhs_period = 2, .lhs_repeat = 5, .rhs_period = 3, .rhs_repeat = 4, .channels = 3, .epilogue = ep } });
    try validate(.{ .elementwise = .{ .op = .{ .rope = 10 }, .count = 30 } });
    try validate(.{ .elementwise = .{ .op = .swiglu, .count = 21 } });
    for (std.enums.values(metal.ReduceKind)) |kind| {
        try validate(.{ .reduce_norm = .{ .kind = kind, .rows = 3, .width = if (kind == .max_pool2d) 44 else 33, .pool = if (kind == .max_pool2d) pool_shape else null } });
    }
    try validate(.{ .sdpa_decode = .{ .head_dim = 33, .q_heads = 4, .kv_heads = 2, .tokens = 7, .visible = 5, .runtime_visible = true } });
    try validate(.{ .sdpa_decode = .{ .head_dim = 16, .q_heads = 4, .kv_heads = 1, .tokens = 2, .causal = false, .scale = 0.5 } });
    try validate(.{ .sdpa_decode = .{ .head_dim = 33, .q_heads = 4, .kv_heads = 2, .tokens = 7, .position_slot = true } });
    try validate(.{ .gather = .{ .rows = 7, .width = 13, .count = 5 } });
    try validate(.{ .tensor = .{ .copy = 17 } });
    try validate(.{ .tensor = .{ .u32_to_f32 = 17 } });
    try validate(.{ .tensor = .{ .gather_last = .{ .rows = 7, .width = 13, .count = 5 } } });
    try validate(.{ .tensor = .{ .concat_last = .{ .rows = 7, .left = 13, .right = 5 } } });
    try validate(.{ .tensor = .{ .reduce_sum = .{ .outer = 7, .width = 13, .inner = 5 } } });
    try validate(.{ .tensor = .{ .reduce_max = .{ .outer = 7, .width = 13, .inner = 5 } } });
    try validate(.{ .tensor = .{ .cache_append = .{ .capacity = 7, .width = 13 } } });
    try validate(.{ .matvec_quant = .{ .codec_id = .f32, .k = 1, .n = 65535 * 64 + 1 } });
    try validate(.{ .probe_bandwidth = 1 });
    try validate(.{ .probe_bandwidth = 256 });
    try validate(.{ .probe_bandwidth = 259 });
    try validate(.{ .probe_fma = .{ .count = 67 } });
    for (modality_convs, 0..) |_, i| try validate(.{ .conv_nd = try modalityConv(i) });
    for (modality_ffts) |f| try validate(.{ .fft = f.p });
    try validate(.{ .fft = .{ .attr = .{ .inverse = true, .fft_len = 4096, .hop_length = 512, .window = .hann }, .frames = 2 } });
    for ([_]bool{ false, true }) |shared| try validate(.{ .scatter_add = .{ .outer = 2, .width = 5, .inner = 13, .updates = 9, .shared_indices = shared } });
    try validate(.{ .loop_region = modality_loop });
    try validate(.{ .loop_region = .{ .width = 37, .trips = 0, .step_count = 1 } });
    for (modality_resize) |f| try validate(.{ .upsample_nd = f.p });
}

test "all Metal fixtures emit an in-memory kernel" {
    try validationSuite(struct {
        fn validate(spec: CodegenSpec) !void {
            const source = try metal.emitCodegen(gpa, spec);
            defer gpa.free(source);
            try std.testing.expect(std.mem.find(u8, source, "kernel void " ++ metal.entry_point) != null);
        }
    }.validate);
}

test "all SPIR-V fixtures emit a binary 1.3 module" {
    try validationSuite(struct {
        fn validate(spec: CodegenSpec) !void {
            const words = try spirv.emitCodegen(gpa, spec);
            defer gpa.free(words);
            try std.testing.expectEqualSlices(u32, &.{ 0x07230203, 0x00010300 }, words[0..2]);
        }
    }.validate);
}

pub const lbf11 = @import("zord_core").quant_codec.lbf11;

/// Shared deterministic weight data for freestanding and live hardware oracles.
pub fn gaussianBf16(bits: []u16) void {
    var prng = std.Random.DefaultPrng.init(0x513a_12bf);
    const rng = prng.random();
    for (bits) |*w| {
        const x: u32 = @bitCast(rng.floatNorm(f32) * 0.02);
        w.* = @truncate((x +% (0x7fff + ((x >> 16) & 1))) >> 16);
    }
}

/// Compact blocks (including escapes and both ends of bitplanes), raw blocks,
/// and compact blocks at every byte alignment, with special BF16 values.
pub fn edgeBf16(bits: []u16) void {
    for (bits, 0..) |*w, i| {
        const lane = i % 32;
        const block = i / 32;
        if (block % 5 == 4) {
            w.* = @truncate(i *% 40503);
        } else {
            const sign: u16 = if (lane % 2 == 0) 0 else 0x8000;
            const close: u16 = @intCast(119 + lane % 7);
            w.* = sign | (close << 7) | @as(u16, @truncate(i & 127));
            // Vary the escape count so the next block can be unaligned.
            if (lane < block % 5) w.* = ([_]u16{ 0x0000, 0x7f81, 0x8000, 0xff80 })[lane];
            if (lane == 31) w.* = ([_]u16{ 0x8001, 0x7fc5, 0x7f80, 0xffa9 })[block % 5];
        }
    }
}

test "LBF11 reconstructs every BF16 bit pattern in raw and compact blocks" {
    const codec = @import("zord_core").quant_codec.lookup(.lbf11).?;
    const t = std.testing;
    const count = 65536;
    const src = try gpa.alloc(u16, count);
    defer gpa.free(src);
    const dst = try gpa.alloc(u16, count);
    defer gpa.free(dst);
    const bytes = try gpa.alloc(u8, (try lbf11.maxEncodedSize(count)) + 1);
    defer gpa.free(bytes);
    const f32s = try gpa.alloc(f32, count);
    defer gpa.free(f32s);
    for ([_]u16{ 1, 40503 }) |stride| {
        for (src, 0..) |*w, i| w.* = @as(u16, @intCast(i)) *% stride;
        const stream = try codec.encode_bf16.?(src, bytes[1..]); // deliberately unaligned
        const s = try lbf11.Stream.init(stream, count);
        for (0..count / lbf11.block_elems) |i| try t.expectEqual(@as(usize, if (stride == 1) lbf11.escape_offset else lbf11.raw_bytes), s.block(i).len);
        try lbf11.decode(stream, dst);
        try t.expectEqualSlices(u16, src, dst);
        try cpu.decodeRow(.lbf11, stream, f32s);
        for (src, f32s) |w, v| try t.expectEqual(@as(u32, w) << 16, @as(u32, @bitCast(v)));
    }
    edgeBf16(src);
    const stream = try lbf11.encode(src, bytes);
    try lbf11.decode(stream, dst);
    try t.expectEqualSlices(u16, src, dst);
    @memset(dst, 0xdead);
    try t.expectError(error.InvalidBufferSize, lbf11.decode(stream[0 .. stream.len - 1], dst));
    stream[0] ^= 1;
    try t.expectError(error.InvalidBufferSize, lbf11.decode(stream, dst));
    stream[0] ^= 1;
    stream[4] ^= 1;
    try t.expectError(error.InvalidBufferSize, lbf11.decode(stream, dst));
    for (dst) |x| try t.expectEqual(@as(u16, 0xdead), x);
}

test "LBF11 compresses Gaussian BF16 and fuses with SIMD matvec and tiled matmul" {
    const count = 1 << 18;
    const src = try gpa.alloc(u16, count);
    defer gpa.free(src);
    gaussianBf16(src);
    const bytes = try gpa.alloc(u8, try lbf11.maxEncodedSize(count));
    defer gpa.free(bytes);
    const stream = try lbf11.encode(src, bytes);
    try std.testing.expect(stream.len * 100 >= 70 * 2 * count and stream.len * 100 <= 80 * 2 * count);
    const restored = try gpa.alloc(u16, count);
    defer gpa.free(restored);
    try lbf11.decode(stream, restored);
    try std.testing.expectEqualSlices(u16, src, restored);

    const m = 5;
    const k = 96;
    const n = 7;
    const small = try lbf11.encode(src[0 .. k * n], bytes);
    var x: [m * k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 41)) / 54 - 0.3;
    var out: [m * n]f32 = undefined;
    var ep: ir.EpilogueChain = .{};
    try ep.append(.{ .add_bias = 13 });
    const bias: [n]f32 = .{ 0.01, 0.03, -0.02, 0, 0.02, 0.05, 0.09 };
    const buffers: cpu.Buffers = .{ .weights = small, .input = &x, .out = &out, .epilogue = &.{&bias} };
    try cpu.run(.{ .matvec_quant = .{ .codec_id = .lbf11, .k = k, .n = n, .split_k = 3, .epilogue = ep } }, buffers);
    const first: [n]f32 = out[0..n].*;
    try cpu.run(.{ .matmul_tiled = .{ .codec_id = .lbf11, .m = m, .k = k, .n = n, .tile_k = 17, .epilogue = ep } }, buffers);
    for (0..m) |i| for (0..n) |j| {
        var expected: f32 = 0;
        for (0..k) |q| expected = @mulAdd(f32, x[i * k + q], lbf11.expand(src[j * k + q]), expected);
        try std.testing.expectApproxEqAbs(expected + bias[j], out[i * n + j], 1e-5);
    };
    try std.testing.expectEqualSlices(f32, &first, out[0..n]);
    @memset(&out, -9);
    var short = buffers;
    short.weights = small[0 .. small.len - 1];
    try std.testing.expectError(error.InvalidBufferSize, cpu.run(.{ .matvec_quant = .{ .codec_id = .lbf11, .k = k, .n = n } }, short));
    for (out) |v| try std.testing.expectEqual(@as(f32, -9), v);
}

test "LBF11 pack launch owns aligned records without extending CodegenSpec" {
    const t = std.testing;
    const p: metal.Lbf11Pack = .{ .elements = 32 * 67 };
    try t.expectEqual(metal.Dispatch{ .groups = .{ 3, 1, 1 }, .local = .{ 32, 1, 1 } }, try metal.dispatchLbf11Pack(p, 32));
    const msl = try metal.emitLbf11Pack(gpa, p);
    defer gpa.free(msl);
    try t.expect(std.mem.find(u8, msl, "i*17u") != null);
    const words = try spirv.emitLbf11Pack(gpa, p);
    defer gpa.free(words);
    try t.expectEqualSlices(u32, &.{ 0x07230203, 0x00010300 }, words[0..2]);
    try t.expectError(error.InvalidShape, metal.emitLbf11Pack(gpa, .{ .elements = 33 }));
    try t.expectError(error.InvalidShape, spirv.emitLbf11Pack(gpa, .{ .elements = 0 }));
}

test "explicit Metal MMA changes only the Metal schedule and uses native boundary tiles" {
    const t = std.testing;
    var p: metal.Matmul = .{ .codec_id = .lbf11, .m = 13, .k = 96, .n = 27, .tile_m = 2, .tile_n = 3, .tile_k = 17, .use_mma = false };
    const scalar = try metal.dispatch(.{ .matmul_tiled = p }, 32);
    try t.expectEqual(metal.Dispatch{ .groups = .{ 9, 7, 1 }, .local = .{ 3, 2, 1 } }, scalar);
    const vk = try spirv.dispatch(.{ .matmul_tiled = p });
    const no_mma = p.withCooperativeCaps(.{});
    try t.expectEqual(scalar, try metal.dispatch(.{ .matmul_tiled = no_mma }, 32));
    p = p.withCooperativeCaps(.{ .has_simdgroup_mma = .init(true, .queried) });
    try t.expectEqual(metal.Dispatch{ .groups = .{ 4, 2, 1 }, .local = .{ 32, 1, 1 } }, try metal.dispatch(.{ .matmul_tiled = p }, 32));
    try t.expectEqual(vk, try spirv.dispatch(.{ .matmul_tiled = p }));
    const source = try metal.emit(gpa, .{ .matmul_tiled = p });
    defer gpa.free(source);
    try t.expect(std.mem.find(u8, source, "simdgroup_multiply_accumulate(sum, lhs, rhs, sum)") != null);
}

fn isTrellis(codec: metal.CodecId) bool {
    return std.mem.findScalar(metal.CodecId, &trellis_codecs, codec) != null;
}

test "CPU smoke" {
    var dst: [11]f32 = undefined;
    const x: [11]f32 = @splat(1);
    try cpu.run(.{ .elementwise = .{ .count = 11, .op = .{ .unary = .neg } } }, .{ .input = &x, .out = &dst });
    try std.testing.expectEqual(@as([11]f32, @splat(-1)), dst);
}

fn fromInt(x: anytype) f64 {
    return @floatFromInt(x);
}

fn expectNear(expected: []const f64, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var max_abs: f64 = 0;
    for (expected, actual, 0..) |e, a, i| {
        if (std.math.isInf(e) and e == a) continue;
        const err = @abs(e - @as(f64, a));
        if (!(err < 1e-5)) {
            std.debug.print("output {d}: expected {d}, got {d}; |error| = {d}\n", .{ i, e, a, err });
            return error.NumericalMismatch;
        }
        max_abs = @max(max_abs, err);
    }
    try std.testing.expect(max_abs < 1e-5);
}

fn writeHalf(dst: []u8, value: f32) void {
    const bits: u16 = @bitCast(@as(f16, @floatCast(value)));
    std.mem.writeInt(u16, dst[0..2], bits, .little);
}

/// Construct blocks from logical quantized values, using a distinct lane/group
/// packer rather than the CPU kernel's per-element decoder.
fn packOracle(codec: metal.CodecId, bytes: []u8, logical: []f64, row: usize) !void {
    const geo = try metal.geometry(codec);
    const blocks = logical.len / geo.block_elems;
    for (0..blocks) |block| {
        const dest = bytes[block * geo.block_bytes ..][0..geo.block_bytes];
        const dst = logical[block * geo.block_elems ..][0..geo.block_elems];
        const seed = block + 3 * row;
        @memset(dest, 0);
        switch (codec) {
            .f32, .f16, .bf16 => {
                const value: f32 = @floatCast((fromInt((seed * 11) % 29) - 14) / 32);
                dst[0] = value;
                switch (codec) {
                    .f32 => std.mem.writeInt(u32, dest[0..4], @bitCast(value), .little),
                    .f16 => writeHalf(dest, value),
                    .bf16 => {
                        const bits: u32 = @bitCast(value);
                        std.mem.writeInt(u16, dest[0..2], @intCast(bits >> 16), .little);
                    },
                    else => unreachable,
                }
            },
            .gguf_q4_0 => {
                const d = fromInt(seed % 4 + 1) / 32;
                writeHalf(dest, @floatCast(d));
                for (0..16) |l| {
                    const q0: u8 = @intCast((l + seed) % 16);
                    const q1: u8 = @intCast((3 * l + 5 * seed) % 16);
                    dest[2 + l] = (q1 << 4) | q0;
                    dst[l] = d * (fromInt(q0) - 8);
                    dst[16 + l] = d * (fromInt(q1) - 8);
                }
            },
            .gguf_q8_0 => {
                const d = fromInt(seed % 4 + 1) / 512;
                writeHalf(dest, @floatCast(d));
                for (0..32) |l| {
                    const q: u8 = @truncate(l * 43 + seed * 53);
                    dest[2 + l] = q;
                    dst[l] = d * fromInt(@as(i8, @bitCast(q)));
                }
            },
            .gguf_q4_k => {
                const d = fromInt(seed % 4 + 1) / 4096;
                const dm = fromInt(seed % 3 + 1) / 1024;
                writeHalf(dest, @floatCast(d));
                writeHalf(dest[2..], @floatCast(dm));
                for (0..8) |g| {
                    const scale: u8 = @intCast((seed * 9 + g * 17) % 64);
                    const min: u8 = @intCast((seed * 13 + g * 29) % 64);
                    if (g < 4) {
                        dest[4 + g] = scale;
                        dest[8 + g] = min;
                    } else {
                        dest[g] |= (scale >> 4) << 6;
                        dest[4 + g] |= (min >> 4) << 6;
                        dest[8 + g] = ((min & 15) << 4) | (scale & 15);
                    }
                    const shift: u3 = if (g % 2 == 0) 0 else 4;
                    for (0..32) |l| {
                        const q: u8 = @intCast((l * (3 + g) + seed + g) % 16);
                        dest[16 + (g / 2) * 32 + l] |= q << shift;
                        dst[g * 32 + l] = d * fromInt(scale) * fromInt(q) - dm * fromInt(min);
                    }
                }
            },
            .gguf_q6_k => {
                const d = fromInt(seed % 4 + 1) / 16384;
                writeHalf(dest[208..], @floatCast(d));
                for (0..16) |group| {
                    const sc: u8 = @truncate(group * 73 + seed * 17);
                    dest[192 + group] = sc;
                }
                for (0..2) |half| for (0..32) |l| {
                    var q: [4]u8 = undefined;
                    for (&q, 0..) |*x, g| {
                        x.* = @intCast((l * 19 + seed * 7 + g * 41 + half * 27) % 64);
                        const sc: i8 = @bitCast(dest[192 + half * 8 + g * 2 + l / 16]);
                        dst[half * 128 + g * 32 + l] = d * fromInt(sc) * (fromInt(x.*) - 32);
                    }
                    dest[half * 64 + l] = (q[0] & 15) | ((q[2] & 15) << 4);
                    dest[half * 64 + l + 32] = (q[1] & 15) | ((q[3] & 15) << 4);
                    dest[128 + half * 32 + l] = (q[0] >> 4) | ((q[1] >> 4) << 2) | ((q[2] >> 4) << 4) | ((q[3] >> 4) << 6);
                };
            },
            else => unreachable,
        }
    }
}

test "all seven codecs: block decoding, SIMD matvec and tiled matmul vs scalar dots" {
    const n = 5;
    const m = 3;
    const max_k = 512;
    var bytes: [n * max_k * 4 + 1]u8 = undefined;
    var logical: [n][max_k]f64 = undefined;
    var decoded: [max_k]f32 = undefined;
    var input: [m * max_k]f32 = undefined;
    var matvec: [n]f32 = undefined;
    var matmul: [m * n]f32 = undefined;
    var expected: [m * n]f64 = undefined;
    for (codecs) |codec| {
        const g = try metal.geometry(codec);
        const k = @max(2 * g.block_elems, 19);
        const row_bytes: usize = @intCast(try g.rowBytes(k));
        const w = bytes[1..][0 .. n * row_bytes]; // deliberately unaligned
        for (0..n) |row| {
            const packed_row = w[row * row_bytes ..][0..row_bytes];
            try packOracle(codec, packed_row, logical[row][0..k], row);
            try cpu.decodeRow(codec, packed_row, decoded[0..k]);
            try expectNear(logical[row][0..k], decoded[0..k]);
        }
        for (input[0 .. m * k], 0..) |*x, i| x.* = @floatCast((fromInt(i * 17 % 31) - 15) / 64);
        for (0..m) |i| for (0..n) |j| {
            var sum: f64 = 0;
            for (0..k) |r| sum += @as(f64, input[i * k + r]) * logical[j][r];
            expected[i * n + j] = sum;
        };
        try cpu.run(.{ .matvec_quant = .{ .n = n, .k = k, .codec_id = codec, .split_k = 3, .rows_per_wg = 2 } }, .{ .out = &matvec, .input = input[0..k], .weights = w });
        try expectNear(expected[0..n], &matvec);
        try cpu.run(.{ .matmul_tiled = .{ .m = m, .n = n, .k = k, .codec_id = codec, .tile_m = 2, .tile_n = 3, .tile_k = 19 } }, .{ .out = &matmul, .input = input[0 .. m * k], .weights = w });
        try expectNear(&expected, &matmul);
    }
}

fn expectF32(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |a, b, i| {
        if (!(@abs(a - b) <= 1e-4)) {
            std.debug.print("output {d}: want {d}, got {d}; |error| = {d}\n", .{ i, a, b, @abs(a - b) });
            return error.NumericalMismatch;
        }
    }
}

fn sample(i: usize, seed: usize) f32 {
    return @as(f32, @floatFromInt((i * 73 + i / 7 * 43 + seed * 31) % 509)) / 256 - 1;
}

fn dotReference(a: []const f32, b: []const f32) f32 {
    var v: f32 = 0;
    for (a, b) |x, y| v = @mulAdd(f32, x, y, v);
    return v;
}

fn fp8Oracle(byte: u8, comptime frac_bits: u3) f32 {
    const high = @as(u8, 1) << frac_bits;
    const exp = (byte & 127) / high;
    const frac = byte % high;
    const max_exp = 127 / high;
    const bias = max_exp / 2;
    const value = if (exp == max_exp and (if (frac_bits == 3) frac == high - 1 else frac != 0))
        std.math.nan(f32)
    else if (frac_bits == 2 and exp == max_exp)
        std.math.inf(f32)
    else
        std.math.ldexp(@as(f32, @floatFromInt(frac + if (exp == 0) @as(u8, 0) else high)), @as(i32, @max(exp, 1)) - bias - frac_bits);
    return if (byte < 128) value else -value;
}

fn trit(i: usize, seed: usize) u8 {
    return @intCast((i * 11 + i / 5 + seed) % 3);
}

/// Construct packed bytes from the logical weight order, including full scale
/// planes and both zero signs. Simulation never uses the production decoder.
fn packNarrow(codec: metal.CodecId, bytes: []u8, expected: []f32, seed: usize) !void {
    const geo = try metal.geometry(codec);
    const fp4 = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    for (0..expected.len / geo.block_elems) |blk| {
        const b = bytes[blk * geo.block_bytes ..][0..geo.block_bytes];
        const w = expected[blk * geo.block_elems ..][0..geo.block_elems];
        const qseed = seed * 7 + blk;
        @memset(b, 0);
        switch (codec) {
            .fp8_e4m3, .fp8_e5m2 => {
                // Limit the contraction's dynamic range; all encodings are
                // checked independently by the exhaustive unpack fixture.
                b[0] = @intCast((qseed % 2) * 128 + (qseed * 11 % (if (codec == .fp8_e4m3) @as(usize, 62) else 60)));
                w[0] = if (codec == .fp8_e4m3) fp8Oracle(b[0], 3) else fp8Oracle(b[0], 2);
            },
            .nvfp4_e2m1, .mxfp4_e2m1 => {
                const nv = codec == .nvfp4_e2m1;
                b[0] = if (nv) @intCast(8 + qseed % 40) else @intCast(122 + qseed % 4);
                const scale = if (nv) fp8Oracle(b[0], 3) else std.math.ldexp(@as(f32, 1), @as(i32, b[0]) - 127);
                for (b[1..], 0..) |*p, j| {
                    const u = (qseed + j) % 16;
                    const v = (qseed + j + 8) % 16;
                    p.* = @intCast(u + 16 * v);
                    w[if (nv) j * 2 else j] = fp4[u] * scale;
                    w[if (nv) j * 2 + 1 else j + 16] = fp4[v] * scale;
                }
            },
            .ternary_i2_s => {
                for (w, 0..) |*x, j| {
                    const q = trit(j, qseed);
                    b[j % 32] |= q << @as(u3, @intCast(6 - 2 * (j / 32)));
                    x.* = @as(f32, @floatFromInt(q)) - 1;
                }
            },
            .ternary_tq1_0 => {
                const scale: f32 = @as(f32, @floatFromInt(qseed % 4 + 1)) / 16;
                for ([_]usize{ 32, 16, 4 }, [_]usize{ 5, 5, 4 }, [_]usize{ 0, 32, 48 }, [_]usize{ 0, 160, 240 }) |lanes, planes, offset, base| {
                    for (0..lanes) |j| {
                        var code: u16 = 0;
                        for (0..planes) |plane| {
                            const i = base + plane * lanes + j;
                            const q = trit(i, qseed);
                            code = code * 3 + q;
                            w[i] = (@as(f32, @floatFromInt(q)) - 1) * scale;
                        }
                        if (planes == 4) code *= 3;
                        b[offset + j] = @intCast((code * 256 + 242) / 243);
                    }
                }
                writeHalf(b[52..], scale);
            },
            .ternary_tq2_0 => {
                const scale: f32 = @as(f32, @floatFromInt(qseed % 4 + 1)) / 16;
                for (w, 0..) |*x, j| {
                    const q = trit(j, qseed);
                    const p = (j / 128) * 32 + j % 32;
                    b[p] |= q << @as(u3, @intCast(2 * ((j / 32) % 4)));
                    x.* = (@as(f32, @floatFromInt(q)) - 1) * scale;
                }
                writeHalf(b[64..], scale);
            },
            else => unreachable,
        }
    }
}

fn trellisBit(tile: []const u8, i: usize) u16 {
    const word = i / 32;
    const shift: u5 = @intCast(31 - i % 32);
    return @truncate((std.mem.readInt(u32, tile[4 * word ..][0..4], .little) >> shift) & 1);
}

fn trellisOracle(codec: metal.CodecId, bytes: []u8, weights: []f32, n: usize, k: usize, seed: usize) void {
    // Stream from the last 16 bits, shifting in 1..6 bits per symbol.
    // This does not derive/extract random-access windows like the emitters.
    const rates = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12 };
    const rate = rates[std.mem.findScalar(metal.CodecId, &trellis_codecs, codec).?];
    const tile_bytes = 16 * rate;
    for (bytes, 0..) |*b, i| b.* = @truncate(i * 73 + i / 7 * 91 + (i / tile_bytes) * 103 + seed * 83);
    for (0..k / 16) |tk| for (0..n / 16) |tn| {
        const tile = bytes[(tk * (n / 16) + tn) * tile_bytes ..][0..tile_bytes];
        var state: u16 = 0;
        for (tile.len * 8 - 16..tile.len * 8) |i| state = (state << 1) | trellisBit(tile, i);
        var bit: usize = 0;
        for (0..256) |i| {
            const width = (rate / 2) + (rate & 1 & @as(u32, @intCast(i)));
            for (0..width) |_| {
                state = (state << 1) | trellisBit(tile, bit);
                bit += 1;
            }
            const word = @as(u32, state) *% 0x83dcd12d;
            var sum: u16 = 1024;
            for (std.mem.toBytes(word)) |byte| sum += byte;
            const slope: f16 = @bitCast(@as(u16, 0x1eee));
            const bias: f16 = @bitCast(@as(u16, 0xc931));
            const val: f16 = @floatCast(@as(f64, @floatFromInt(sum)) * @as(f64, slope) + @as(f64, bias));
            const lane = i / 8;
            const elem = i % 8;
            const row = tn * 16 + lane / 4 + (elem / 4) * 8;
            const col = tk * 16 + (lane % 4) * 2 + (elem & 2) * 4 + elem % 2;
            weights[row * k + col] = val;
        }
    };
}

fn expectBits(expected: []const f32, decoded: []const f32) !void {
    for (expected, decoded) |w, d| {
        if (std.math.isNan(w)) {
            try std.testing.expect(std.math.isNan(d));
        } else {
            try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(d)));
        }
    }
}

test "v2.1 microscaling and ternary decode exactly, and fuse into SIMD contractions" {
    var encodings: [256]u8 = undefined;
    var decoded: [512]f32 = undefined;
    var expected: [512]f32 = undefined;
    for (&encodings, 0..) |*b, i| b.* = @intCast(i);
    for ([_]metal.CodecId{ .fp8_e4m3, .fp8_e5m2 }) |codec| {
        for (encodings, 0..) |b, i| expected[i] = if (codec == .fp8_e4m3) fp8Oracle(b, 3) else fp8Oracle(b, 2);
        try cpu.decodeRow(codec, &encodings, decoded[0..256]);
        try expectBits(expected[0..256], decoded[0..256]);
    }
    var bytes: [3 * 512 + 1]u8 = undefined;
    var weights: [3][512]f32 = undefined;
    var x: [2 * 512]f32 = undefined;
    for (narrow_codecs) |codec| {
        const geom = try metal.geometry(codec);
        const k = @max(2 * geom.block_elems, 33);
        const width = if (k % geom.block_elems == 0) k else geom.block_elems * 3;
        const rb: usize = @intCast(try geom.rowBytes(width));
        for (&weights, 0..) |*row, i| {
            const packed_row = bytes[1 + i * rb ..][0..rb];
            try packNarrow(codec, packed_row, row[0..width], i + 5);
            try cpu.decodeRow(codec, packed_row, decoded[0..width]);
            try expectBits(row[0..width], decoded[0..width]);
        }
        const f = x[0 .. 2 * width];
        for (f, 0..) |*v, i| v.* = sample(i, 1) / 16;
        var want: [6]f32 = undefined;
        for (0..2) |m| for (&weights, 0..) |row, n| {
            want[m * 3 + n] = dotReference(f[m * width ..][0..width], row[0..width]);
        };
        var got: [6]f32 = undefined;
        try cpu.run(.{ .matvec_quant = .{ .k = width, .n = 3, .codec_id = codec } }, .{ .input = f[0..width], .out = got[0..3], .weights = bytes[1..][0 .. 3 * rb] });
        try expectF32(want[0..3], got[0..3]);
        try cpu.run(.{ .matmul_tiled = .{ .m = 2, .k = width, .n = 3, .codec_id = codec } }, .{ .input = f[0 .. 2 * width], .out = &got, .weights = bytes[1..][0 .. 3 * rb] });
        try expectF32(&want, &got);
    }
}

test "mul1 trellis geometry, SIMD matmul, matvec and gather across 1 to 6 bpw" {
    const k = 48;
    const n = 32;
    var bytes: [n * k + 1]u8 = undefined;
    var weights: [n * k]f32 = undefined;
    var raw: [n * k]f32 = undefined;
    var x: [3 * k]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = sample(i, 7) / 16;
    for (trellis_codecs) |codec| {
        const packed_matrix = bytes[1..][0..try metal.matrixBytes(codec, k, n)];
        trellisOracle(codec, packed_matrix, &weights, n, k, 1);
        try cpu.run(.{ .tensor = .{ .decode = .{ .codec_id = codec, .width = k, .rows = n } } }, .{ .out = &raw, .weights = packed_matrix });
        try expectBits(&weights, &raw);
        try cpu.run(.{ .tensor = .{ .gather_rows = .{ .codec_id = codec, .width = k, .rows = n, .count = 3 } } }, .{
            .out = raw[0 .. 3 * k],
            .weights = packed_matrix,
            .indices = &.{ 19, 3, n },
        });
        try expectBits(weights[19 * k ..][0..k], raw[0..k]);
        try expectBits(weights[3 * k ..][0..k], raw[k..][0..k]);
        try expectBits(&@as([k]f32, @splat(0)), raw[2 * k ..][0..k]);
        var want: [3 * n]f32 = undefined;
        for (0..3) |m| for (0..n) |r| {
            want[m * n + r] = dotReference(x[m * k ..][0..k], weights[r * k ..][0..k]);
        };
        try cpu.run(.{ .matvec_quant = .{ .codec_id = codec, .k = k, .n = n, .split_k = 3 } }, .{ .input = x[0..k], .weights = packed_matrix, .out = raw[0..n] });
        try expectF32(want[0..n], raw[0..n]);
        try cpu.run(.{ .matmul_tiled = .{ .codec_id = codec, .k = k, .n = n, .m = 3 } }, .{ .input = &x, .weights = packed_matrix, .out = raw[0 .. 3 * n] });
        try expectF32(&want, raw[0 .. 3 * n]);
    }
}

test "routed contraction handles duplicate and invalid routes, raw and weighted output" {
    const n = 16;
    const experts = 3;
    const tokens = 2;
    const top_k = 4;
    const indices = [_]u32{ 2, 1, 2, experts, 0, experts + 7, 1, 0 };
    const route = [_]f32{ 0.125, -0.5, 0.25, 100, -0.5, 50, 0, 0.75 };
    var x: [tokens * 256]f32 = undefined;
    var bank: [experts * n * 256 * 4 + 1]u8 = undefined;
    var logical: [experts * n * 256]f32 = undefined;
    var tmp: [256]f64 = undefined;
    var expected: [tokens * top_k * n]f32 = undefined;
    var reduced: [tokens * n]f32 = undefined;
    var got: [tokens * top_k * n]f32 = undefined;
    for ([_]metal.CodecId{ .f16, .bf16, .gguf_q4_k } ++ narrow_codecs ++ trellis_codecs) |codec| {
        const k: u32 = if (isTrellis(codec)) 48 else @max(32, (try metal.geometry(codec)).block_elems);
        const expert_bytes = try metal.matrixBytes(codec, k, n);
        for (0..experts) |expert| {
            const packed_matrix = bank[1 + expert * expert_bytes ..][0..expert_bytes];
            const matrix = logical[expert * n * k ..][0 .. n * k];
            if (isTrellis(codec)) {
                trellisOracle(codec, packed_matrix, matrix, n, k, expert);
            } else {
                const rb = expert_bytes / n;
                for (0..n) |r| {
                    const row = matrix[r * k ..][0..k];
                    const encoded = packed_matrix[r * rb ..][0..rb];
                    const seed = expert * 23 + r;
                    if (std.mem.findScalar(metal.CodecId, &narrow_codecs, codec) != null) {
                        try packNarrow(codec, encoded, row, seed);
                    } else {
                        try packOracle(codec, encoded, tmp[0..k], seed);
                        for (row, tmp[0..k]) |*v, want| v.* = @floatCast(want);
                    }
                }
            }
        }
        for (x[0 .. tokens * k], 0..) |*v, i| v.* = sample(i, 2) / 16;
        @memset(&reduced, 0);
        for (indices, route, 0..) |expert, weight, slot| for (0..n) |r| {
            const token = slot / top_k;
            const dot = if (expert < experts) dotReference(x[token * k ..][0..k], logical[(expert * n + r) * k ..][0..k]) else 0;
            expected[slot * n + r] = dot;
            reduced[token * n + r] = @mulAdd(f32, dot, weight, reduced[token * n + r]);
        };
        var spec: CodegenSpec = .{ .grouped_matmul = .{ .codec_id = codec, .k = k, .n = n, .tokens = tokens, .experts = experts, .top_k = top_k, .weighted_reduce = false } };
        var buffers: cpu.Buffers = .{ .input = x[0 .. tokens * k], .weights = bank[1..][0 .. experts * expert_bytes], .indices = &indices, .out = &got };
        try cpu.runCodegen(spec, buffers);
        try expectF32(&expected, &got);
        spec.grouped_matmul.weighted_reduce = true;
        buffers.out = got[0 .. tokens * n];
        buffers.rhs = &route;
        try cpu.runCodegen(spec, buffers);
        try expectF32(&reduced, buffers.out);
    }
}

test "normalized Walsh-Hadamard against the explicit matrix and inverse" {
    var x: [3 * 128]f32 = undefined;
    var y: [3 * 128]f32 = undefined;
    var expected: [3 * 128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = sample(i, 13);
    for ([_]ir.OrthTransformKind{ .fwht64, .had128 }) |kind| {
        var spec: CodegenSpec = .{ .orth_transform = .{ .kind = kind, .rows = 3 } };
        const width = spec.orth_transform.width();
        const len = 3 * width;
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(width)));
        for (expected[0..len], 0..) |*want, i| {
            const input = x[(i / width) * width ..][0..width];
            var sum: f32 = 0;
            for (input, 0..) |value, j| sum += if (@popCount(i % width & j) % 2 == 0) value else -value;
            want.* = sum * scale;
        }
        try cpu.runCodegen(spec, .{ .input = x[0..len], .out = y[0..len] });
        try expectF32(expected[0..len], y[0..len]);
        spec.orth_transform.inverse = true;
        try cpu.runCodegen(spec, .{ .input = y[0..len], .out = expected[0..len] });
        try expectF32(x[0..len], expected[0..len]);
    }
}

test "linear scans with diagonal state blocks and delta updates in either time direction" {
    const steps = 41;
    const channels = 11;
    const width = 19;
    var keys: [steps * width]f32 = undefined;
    var values: [steps * channels]f32 = undefined;
    var decay: [steps]f32 = undefined;
    var abc: [steps * channels * width * 3]f32 = undefined;
    var skip: [channels]f32 = undefined;
    var expected: [steps * channels]f32 = undefined;
    var actual: [steps * channels]f32 = undefined;
    for (&keys, 0..) |*e, i| e.* = sample(i, 14) / 8;
    for (&values, 0..) |*e, i| e.* = sample(i, 7);
    for (&decay, 0..) |*e, i| e.* = 0.75 + sample(i, 3) / 8;
    for (&abc, 0..) |*e, i| e.* = if (i % 3 == 0) 0.75 + sample(i, 2) / 8 else sample(i, 10) / 4;
    for (&skip, 0..) |*e, i| e.* = sample(i, 17) / 4;
    for ([_]bool{ false, true }) |reverse| for ([_]bool{ false, true }) |delta| {
        var h: [width][channels]f32 = @splat(@splat(0));
        for (0..steps) |i| {
            const t = if (reverse) steps - 1 - i else i;
            if (delta) {
                var residual = values[t * channels ..][0..channels].*;
                for (&h, keys[t * width ..][0..width]) |state, key| for (&residual, state) |*r, z| {
                    r.* -= key * z;
                };
                @memset(expected[t * channels ..][0..channels], 0);
                for (&h, keys[t * width ..][0..width]) |*state, key| for (state, residual, expected[t * channels ..][0..channels]) |*z, r, *y| {
                    z.* = decay[t] * z.* + key * r;
                    y.* += key * z.*;
                };
            } else {
                for (0..channels) |c| {
                    const tc = t * channels + c;
                    var y = skip[c] * values[tc];
                    for (&h, 0..) |*state, j| {
                        const coeff = abc[(tc * width + j) * 3 ..][0..3];
                        state[c] = coeff[0] * state[c] + coeff[1] * values[tc];
                        y += coeff[2] * state[c];
                    }
                    expected[tc] = y;
                }
            }
        }
        try cpu.runCodegen(.{ .scan_linear = .{ .steps = steps, .channels = channels, .state_width = width, .reverse = reverse, .delta_rule = delta } }, .{
            .input = if (delta) &keys else &values,
            .rhs = if (delta) &values else &abc,
            .values = if (delta) &decay else &skip,
            .out = &actual,
        });
        try expectF32(&expected, &actual);
    };
}

fn cacheFixture(codec: metal.CodecId, dst: []u8, logical: []f32, d: u32, seed: usize) !void {
    const row_bytes = try metal.matrixBytes(codec, d, 1);
    var scratch: [64]f64 = undefined;
    for (0..logical.len / d) |r| {
        try packOracle(codec, dst[r * row_bytes ..][0..row_bytes], scratch[0..d], seed + r * 13 + r / 7);
        for (logical[r * d ..][0..d], scratch[0..d]) |*x, want| x.* = @floatCast(want);
    }
}

fn attentionOracle(p: metal.Attention, q: []const f32, k: []const f32, v: []const f32, out: []f32, logits: []f32) void {
    const d = p.head_dim;
    for (0..p.queries * p.q_heads) |qh| {
        const query = qh / p.q_heads;
        const kv_head = (qh % p.q_heads) / (p.q_heads / p.kv_heads);
        const query_vec = q[qh * d ..][0..d];
        const keys = if (p.causal) @min(p.tokens, p.query_base + query + 1) else p.tokens;
        var max_logit = -std.math.inf(f32);
        for (logits[0..keys], 0..) |*l, t| {
            const kr = t * p.kv_heads + kv_head;
            l.* = dotReference(query_vec, k[kr * d ..][0..d]) * p.factor();
            max_logit = @max(max_logit, l.*);
        }
        const o = out[qh * d ..][0..d];
        @memset(o, 0);
        var sum: f32 = 0;
        for (logits[0..keys], 0..) |l, t| {
            const w = @exp(l - max_logit);
            sum += w;
            const vr = t * p.kv_heads + kv_head;
            for (o, v[vr * d ..][0..d]) |*y, x| y.* = @mulAdd(f32, w, x, y.*);
        }
        for (o) |*y| y.* /= sum;
    }
}

test "causal prefill and Split-K with BF16, Q8 and Q4 KV up to 16384 keys" {
    const d = 32;
    const nq = 4;
    const nkv = 2;
    const queries = 2;
    const splits = 9;
    var q: [queries * nq * d]f32 = undefined;
    for (&q, 0..) |*x, j| x.* = 3 * sample(j, 22);
    var out: [q.len]f32 = undefined;
    var ref: [q.len]f32 = undefined;
    var partials: [queries * nq * splits * (d + 2)]f32 = undefined;
    for ([_]u32{ 64, 512, 2048, 16384 }) |tokens| {
        const k = try gpa.alloc(f32, tokens * nkv * d);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, k.len);
        defer gpa.free(v);
        const scores = try gpa.alloc(f32, tokens);
        defer gpa.free(scores);
        for (cache_codecs) |codec| {
            const packed_len = try metal.matrixBytes(codec, d, tokens * nkv);
            const pk = try gpa.alloc(u8, packed_len);
            defer gpa.free(pk);
            const pv = try gpa.alloc(u8, packed_len);
            defer gpa.free(pv);
            try cacheFixture(codec, pk, k, d, 5);
            try cacheFixture(codec, pv, v, d, 47);
            // Early queries force empty splits; the final pair exercises the
            // full cache and a causal mask in the last, uneven split.
            for ([_]u32{ 0, tokens - queries }) |base| {
                var p: metal.Attention = .{ .head_dim = d, .q_heads = nq, .kv_heads = nkv, .queries = queries, .tokens = tokens, .query_base = base, .kv_codec = codec };
                attentionOracle(p, &q, k, v, &ref, scores);
                var b: cpu.Buffers = .{ .input = &q, .packed_k = pk, .packed_v = pv, .out = &out };
                try cpu.runCodegen(.{ .sdpa = p }, b);
                try expectF32(&ref, &out);
                p.splits = splits;
                p.pass = .partial;
                b.out = &partials;
                try cpu.runCodegen(.{ .sdpa = p }, b);
                if (base == 0) {
                    const empty = partials[d + 2 ..][0 .. d + 2];
                    try expectBits(&@as([d]f32, @splat(0)), empty[0..d]);
                    try std.testing.expectEqual(-std.math.inf(f32), empty[d]);
                    try std.testing.expectEqual(@as(f32, 0), empty[d + 1]);
                }
                p.pass = .combine;
                try cpu.runCodegen(.{ .sdpa = p }, .{ .input = &partials, .out = &out });
                try expectF32(&ref, &out);
            }
        }
    }
}

test "grouped batched padded Conv2D and ordered bias, ReLU, residual, scale, SiLU" {
    var p = conv_shape;
    const oh, const ow = try p.outShape();
    const count = p.batch * p.out_c * oh * ow;
    const icg = p.in_c / p.groups;
    const ocg = p.out_c / p.groups;
    const x = try gpa.alloc(f32, p.batch * p.in_c * p.in_h * p.in_w);
    defer gpa.free(x);
    const w = try gpa.alloc(f32, p.out_c * icg * p.kh * p.kw);
    defer gpa.free(w);
    const res = try gpa.alloc(f32, count);
    defer gpa.free(res);
    const out = try gpa.alloc(f32, count);
    defer gpa.free(out);
    const ref = try gpa.alloc(f64, count);
    defer gpa.free(ref);
    for (x, 0..) |*v, i| v.* = @floatCast((fromInt(i * 7 % 23) - 11) / 16);
    for (w, 0..) |*v, i| v.* = @floatCast((fromInt(i * 13 % 15) - 7) / 32);
    for (res, 0..) |*v, i| v.* = @floatCast((fromInt(i * 5 % 17) - 8) / 16);
    const bias = [_]f32{ -0.5, 0.1, 0.8, 0.2, 0.3, -0.09 };
    const scale = [_]f32{ 2, 0.5, 1, 1, 1.25, -0.5 };
    try p.epilogue.append(.{ .add_bias = 31 });
    try p.epilogue.append(.{ .unary = .relu });
    try p.epilogue.append(.{ .add_residual = 70 });
    try p.epilogue.append(.{ .mul_scale = 49 });
    try p.epilogue.append(.{ .unary = .silu });
    const id_order = try metal.epilogueBindings(p.epilogue);
    try std.testing.expectEqualSlices(ir.ValueId, &.{ 31, 70, 49 }, id_order.ids[0..id_order.len]);
    try cpu.run(.{ .conv2d_direct = p }, .{ .out = out, .input = x, .rhs = w, .epilogue = &.{ &bias, res, &scale } });
    for (ref, 0..) |*expected, i| {
        const batch = i / (p.out_c * oh * ow);
        const oc = i / (oh * ow) % p.out_c;
        const oy = i / ow % oh;
        const ox = i % ow;
        var sum: f64 = 0;
        for (0..icg) |c| for (0..p.kh) |ky| for (0..p.kw) |kx| {
            const y = @as(i64, @intCast(oy * p.stride[0] + ky)) - p.pad[0];
            const z = @as(i64, @intCast(ox * p.stride[1] + kx)) - p.pad[1];
            if (y < 0 or y >= p.in_h or z < 0 or z >= p.in_w) continue;
            const ic = (oc / ocg) * icg + c;
            const ix = ((batch * p.in_c + ic) * p.in_h + @as(usize, @intCast(y))) * p.in_w + @as(usize, @intCast(z));
            const iw = ((oc * icg + c) * p.kh + ky) * p.kw + kx;
            sum += @as(f64, x[ix]) * w[iw];
        };
        const pre = (@max(0, sum + bias[oc]) + res[i]) * scale[oc];
        expected.* = pre / (1 + @exp(-pre));
    }
    try expectNear(ref, out);
}

test "RMSNorm, LayerNorm, stable Softmax, GlobalAvgPool and first-tie ArgMax" {
    const width = 17;
    var data: [width * 2]f32 = undefined;
    for (&data, 0..) |*x, i| x.* = @floatCast((fromInt(i * 13 % 33) - 16) / 16);
    // Argmax ties traverse both vector lanes and a scalar tail.
    data[2] = 2;
    data[16] = 2;
    data[width + 8] = 3;
    data[width + 13] = 3;
    var out: [data.len]f32 = undefined;
    var ref: [data.len]f64 = undefined;
    var indices: [2]u32 = undefined;
    for ([_]metal.ReduceKind{ .rmsnorm, .layernorm, .softmax, .global_avg_pool, .argmax }) |kind| {
        const eps: f32 = 0.005;
        var x = data;
        // Large logits would overflow an unstabilized exp.
        if (kind == .softmax) for (&x) |*v| {
            v.* = 1000 + v.* * 10;
        };
        try cpu.run(.{ .reduce_norm = .{ .kind = kind, .rows = 2, .width = width, .eps = eps } }, .{ .input = &x, .out = &out, .out_indices = &indices });
        if (kind == .argmax) {
            try std.testing.expectEqual(@as([2]u32, .{ 2, 8 }), indices);
            continue;
        }
        for (0..2) |row| {
            const src = x[row * width ..][0..width];
            const dst = ref[row * width ..][0..width];
            var total: f64 = 0;
            var top = -std.math.inf(f64);
            for (src) |v| {
                total += v;
                top = @max(top, v);
            }
            if (kind == .global_avg_pool) {
                ref[row] = total / width;
            } else if (kind == .softmax) {
                var denom: f64 = 0;
                for (src, dst) |v, *d| {
                    d.* = @exp(@as(f64, v) - top);
                    denom += d.*;
                }
                for (dst) |*v| v.* /= denom;
            } else {
                const center = if (kind == .layernorm) total / width else 0;
                var ss: f64 = 0;
                for (src) |v| ss += (@as(f64, v) - center) * (@as(f64, v) - center);
                const denom = @sqrt(ss / width + @as(f64, eps));
                for (src, dst) |v, *d| d.* = (@as(f64, v) - center) / denom;
            }
        }
        const len = if (kind == .global_avg_pool) 2 else x.len;
        try expectNear(ref[0..len], out[0..len]);
    }
}

test "MaxPool2D uses negative infinity for padding and checks borders/strides" {
    const p = pool_shape;
    const oh, const ow = try p.outShape();
    const width = p.in_h * p.in_w;
    var x: [88]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatCast(-1 - fromInt(i * 13 % 29) / 16);
    const spec: Spec = .{ .reduce_norm = .{ .width = width, .rows = 2, .pool = p, .kind = .max_pool2d } };
    const out = try gpa.alloc(f32, try spec.outputLen());
    defer gpa.free(out);
    const ref = try gpa.alloc(f64, out.len);
    defer gpa.free(ref);
    try cpu.run(spec, .{ .input = &x, .out = out });
    for (ref, 0..) |*r, i| {
        const channel = i / (oh * ow);
        var best = -std.math.inf(f64);
        for (0..p.kh) |dy| for (0..p.kw) |dx| {
            const yy = @as(i64, @intCast((i / ow % oh) * p.stride[0] + dy)) - p.pad[0];
            const xx = @as(i64, @intCast((i % ow) * p.stride[1] + dx)) - p.pad[1];
            if (yy < 0 or yy >= p.in_h or xx < 0 or xx >= p.in_w) continue;
            best = @max(best, x[channel * width + @as(usize, @intCast(yy)) * p.in_w + @as(usize, @intCast(xx))]);
        };
        r.* = best;
    }
    try expectNear(ref, out);
    var empty_edges: [3]f32 = undefined;
    try cpu.run(.{ .reduce_norm = .{ .kind = .max_pool2d, .width = 1, .pool = .{ .in_h = 1, .in_w = 1, .kh = 1, .kw = 1, .pad = .{ 0, 1 } } } }, .{ .input = &.{-4}, .out = &empty_edges });
    try expectNear(&.{ -std.math.inf(f64), -4, -std.math.inf(f64) }, &empty_edges);
}

test "SDPA decode: stable online softmax, grouped queries, causal and full-cache variants" {
    const dim = 11;
    const q_heads = 6;
    const kv_heads = 2;
    const tokens = 5;
    var q: [dim * q_heads]f32 = undefined;
    var k: [dim * kv_heads * tokens]f32 = undefined;
    var v: [k.len]f32 = undefined;
    var out: [q.len]f32 = undefined;
    var ref: [q.len]f64 = undefined;
    for (&q, 0..) |*x, i| x.* = @floatCast(7 + fromInt(i * 13 % 15) / 16);
    for (&k, &v, 0..) |*x, *y, i| {
        x.* = @floatCast(5 + fromInt(i * 9 % 31) / 32);
        y.* = @floatCast((fromInt(i * 11 % 19) - 9) / 32);
    }
    for ([_]bool{ true, false }) |causal| {
        const p: metal.Sdpa = .{ .head_dim = dim, .q_heads = q_heads, .kv_heads = kv_heads, .tokens = tokens, .visible = 3, .causal = causal, .scale = if (causal) 0 else 0.4 };
        try cpu.run(.{ .sdpa_decode = p }, .{ .input = &q, .rhs = &k, .values = &v, .out = &out });
        const visible: usize = if (causal) 3 else tokens;
        const scale: f64 = if (causal) 1 / @sqrt(@as(f64, dim)) else @as(f64, @as(f32, 0.4));
        for (0..q_heads) |head| {
            const kv = head / (q_heads / kv_heads);
            var scores: [tokens]f64 = undefined;
            var max = -std.math.inf(f64);
            for (0..visible) |t| {
                const key = (t * kv_heads + kv) * dim;
                var dot: f64 = 0;
                for (0..dim) |j| dot += @as(f64, q[head * dim + j]) * k[key + j];
                scores[t] = dot * scale;
                max = @max(max, scores[t]);
            }
            var sum: f64 = 0;
            for (scores[0..visible]) |*s| {
                s.* = @exp(s.* - max);
                sum += s.*;
            }
            for (0..dim) |j| {
                var r: f64 = 0;
                for (0..visible) |t| r += scores[t] * v[(t * kv_heads + kv) * dim + j];
                ref[head * dim + j] = r / sum;
            }
        }
        try expectNear(&ref, &out);
    }
}

test "runtime SDPA key count clamps to the compiled limit and handles empty masks" {
    const spec: Spec = .{ .sdpa_decode = .{ .head_dim = 2, .q_heads = 1, .kv_heads = 1, .tokens = 4, .visible = 3, .runtime_visible = true } };
    var out: [2]f32 = .{ 7, 7 };
    var b: cpu.Buffers = .{ .out = &out, .input = &.{ 0, 0 }, .rhs = &.{ 1, 0, 0, 1, 1, 1 }, .values = &.{ 1, 10, 4, 40, 7, 70 } };
    try std.testing.expectError(error.InvalidShape, cpu.run(spec, b));
    try expectNear(&.{ 7, 7 }, &out);
    b.visible = 1;
    try cpu.run(spec, b);
    try expectNear(&.{ 1, 10 }, &out);
    b.visible = 100;
    try cpu.run(spec, b);
    try expectNear(&.{ 4, 40 }, &out);
    b.visible = 0;
    b.rhs = &.{};
    b.values = &.{};
    try cpu.run(spec, b);
    try expectNear(&.{ 0, 0 }, &out);
}

test "SDPA position slot is a storage buffer and saturates to the token capacity" {
    var spec: Spec = .{ .sdpa_decode = .{ .head_dim = 1, .q_heads = 1, .kv_heads = 1, .tokens = 3, .visible = 0, .position_slot = true } };
    var out: [1]f32 = .{42};
    var b: cpu.Buffers = .{ .out = &out, .input = &.{0}, .rhs = &.{ 0, 0, 0 }, .values = &.{ 3, 6, 12 } };
    try std.testing.expectError(error.InvalidBufferSize, cpu.run(spec, b));
    try std.testing.expectEqual(@as(f32, 42), out[0]);
    b.indices = &.{0};
    try cpu.run(spec, b);
    try expectNear(&.{3}, &out);
    b.indices = &.{1};
    try cpu.run(spec, b);
    try expectNear(&.{4.5}, &out);
    b.indices = &.{std.math.maxInt(u32)};
    try cpu.run(spec, b);
    try expectNear(&.{7}, &out);

    const source = try metal.emit(gpa, spec);
    defer gpa.free(source);
    try std.testing.expect(std.mem.indexOf(u8, source, "device const uint* position [[buffer(4)]]") != null);
    const words = try spirv.emit(gpa, spec);
    defer gpa.free(words);
    var binding_4: ?u32 = null;
    var matched_binding = false;
    var cursor: usize = 5;
    while (cursor < words.len) {
        const len = words[cursor] >> 16;
        const op = words[cursor] & 0xffff;
        const args = words[cursor + 1 ..][0 .. len - 1];
        if (op == 71 and len == 4 and args[1] == 33 and args[2] == 4) binding_4 = args[0]; // OpDecorate Binding
        if (op == 59) { // OpVariable
            try std.testing.expect(args[2] != 9); // no PushConstant
            if (binding_4 == args[1]) {
                try std.testing.expectEqual(@as(u32, 12), args[2]); // StorageBuffer
                matched_binding = true;
            }
        }
        cursor += len;
    }
    try std.testing.expect(matched_binding);
    spec.sdpa_decode.visible = null;
    spec.sdpa_decode.runtime_visible = true;
    try std.testing.expectError(error.InvalidShape, spec.outputLen());
}

test "SIMD elementwise broadcast, rotary pairs, SwiGLU, gather and probe tails" {
    const count = 18;
    var x: [count]f32 = undefined;
    var y: [count]f32 = undefined;
    var ref: [count]f64 = undefined;
    var out: [count]f32 = undefined;
    for (&x, &y, 0..) |*a, *b, i| {
        a.* = @floatCast((fromInt(i * 7 % 17) - 8) / 8);
        b.* = @floatCast((fromInt(i * 3 % 16) - 7) / 8);
    }
    const rhs = [_]f32{ 3, -4, 7, 2 };
    try cpu.run(.{ .elementwise = .{ .op = .{ .binary = .mul }, .count = count, .rhs_period = rhs.len } }, .{ .out = &out, .input = &x, .rhs = &rhs });
    for (&ref, 0..) |*a, i| a.* = @as(f64, x[i]) * rhs[i % rhs.len];
    try expectNear(&ref, &out);

    const cs = [_]f32{ 0.6, 0.8, 0, -1, 1, 0 };
    try cpu.run(.{ .elementwise = .{ .op = .{ .rope = cs.len }, .count = count } }, .{ .out = &out, .input = &x, .rhs = &cs });
    for (0..count / 2) |pair| {
        const j = pair * 2;
        const r = j % cs.len;
        ref[j] = @as(f64, x[j]) * cs[r] - @as(f64, x[j + 1]) * cs[r + 1];
        ref[j + 1] = @as(f64, x[j + 1]) * cs[r] + @as(f64, x[j]) * cs[r + 1];
    }
    try expectNear(&ref, &out);

    try cpu.run(.{ .elementwise = .{ .op = .swiglu, .count = count } }, .{ .out = &out, .input = &x, .rhs = &y });
    for (&ref, 0..) |*a, i| a.* = @as(f64, x[i]) * y[i] / (1 + @exp(-@as(f64, x[i])));
    try expectNear(&ref, &out);

    try cpu.run(.{ .gather = .{ .rows = 3, .count = 3, .width = 6 } }, .{ .out = &out, .input = &x, .indices = &.{ 2, 0, 5 } });
    try std.testing.expectEqualSlices(f32, x[12..18], out[0..6]);
    try std.testing.expectEqualSlices(f32, x[0..6], out[6..12]);
    try std.testing.expectEqualSlices(f32, &@as([6]f32, @splat(0)), out[12..18]);

    try cpu.run(.{ .probe_bandwidth = count }, .{ .out = &out, .input = &x });
    try std.testing.expectEqual(x, out);
    try cpu.run(.{ .probe_fma = .{ .count = count, .iterations = 31 } }, .{ .out = &out, .input = &x });
    for (&ref, x) |*r, x0| {
        r.* = x0;
        for (0..31) |_| r.* = @as(f32, 0.99991) * r.* + @as(f32, 0.00017);
    }
    try expectNear(&ref, &out);
}

test "elementwise operands broadcast independently across SIMD and scalar tails" {
    var spec: Spec = .{ .elementwise = .{ .op = .{ .binary = .sub }, .count = 19, .lhs_period = 2, .lhs_repeat = 3, .rhs_period = 3, .rhs_repeat = 2 } };
    const left = [_]f32{ 10, 20 };
    const right = [_]f32{ 1, 2, 3 };
    var out: [19]f32 = @splat(-1);
    try std.testing.expectError(error.InvalidBufferSize, cpu.run(spec, .{ .out = &out, .input = left[0..1], .rhs = &right }));
    try std.testing.expectEqual(@as([19]f32, @splat(-1)), out);
    try cpu.run(spec, .{ .out = &out, .input = &left, .rhs = &right });
    for (out, 0..) |v, i| try std.testing.expectEqual(left[(i / 3) % 2] - right[(i / 2) % 3], v);
    spec.elementwise.lhs_period = 1;
    spec.elementwise.rhs_period = 0;
    spec.elementwise.rhs_repeat = 8;
    try cpu.run(spec, .{ .out = &out, .input = left[0..1], .rhs = &right });
    for (out, 0..) |v, i| try std.testing.expectEqual(left[0] - right[i / 8], v);
    spec.elementwise.lhs_repeat = 0;
    try std.testing.expectError(error.InvalidShape, spec.outputLen());
}

test "tensor raw copies preserve bits and u32 conversion handles unsigned values" {
    const words = [_]u32{ 0x7f801234, 0x80000000, 0xffffffff, 0, 10, 16777215, 16777216, 16777217, 16777218 };
    const copy: Spec = .{ .tensor = .{ .copy = words.len } };
    var out_words: [words.len]u32 = undefined;
    try cpu.run(copy, .{ .out_indices = &out_words, .input_u32 = &words });
    try std.testing.expectEqual(words, out_words);
    const floats: [words.len]f32 = @bitCast(words);
    var out: [words.len]f32 = undefined;
    try cpu.run(copy, .{ .out = &out, .input = &floats });
    try std.testing.expectEqual(words, @as([words.len]u32, @bitCast(out)));
    try cpu.run(.{ .tensor = .{ .u32_to_f32 = words.len } }, .{ .out = &out, .input_u32 = &words });
    for (words, out) |word, value| try std.testing.expectEqual(@as(f32, @floatFromInt(word)), value);
}

test "tensor decode and gather rows handle all codecs and unpadded packed rows" {
    const rows = 3;
    const max_width = 256;
    const pick = [_]u32{ 2, 0, 9, 2 };
    var bytes: [rows * max_width * 4 + 1]u8 = undefined;
    var logical: [rows][max_width]f64 = undefined;
    var out: [pick.len * max_width]f32 = undefined;
    var floats: [rows * max_width]f32 = undefined;
    for (codecs) |codec| {
        const g = try metal.geometry(codec);
        const width = @max(3, g.block_elems);
        const row_bytes: usize = @intCast(try g.rowBytes(width));
        const w = bytes[1..][0 .. rows * row_bytes];
        for (0..rows) |row| {
            try packOracle(codec, w[row * row_bytes ..][0..row_bytes], logical[row][0..width], row);
            for (logical[row][0..width], floats[row * width ..][0..width]) |x, *y| y.* = @floatCast(x);
        }
        const decode: Spec = .{ .tensor = .{ .decode = .{ .codec_id = codec, .width = width, .rows = rows } } };
        try cpu.run(decode, .{ .out = &out, .weights = w });
        for (0..rows) |row| try expectNear(logical[row][0..width], out[row * width ..][0..width]);
        const gather: Spec = .{ .tensor = .{ .gather_rows = .{ .codec_id = codec, .width = width, .rows = rows, .count = pick.len } } };
        try cpu.run(gather, .{ .out = &out, .weights = w, .input = &floats, .indices = &pick });
        for (pick, 0..) |row, i| {
            const zero: [max_width]f64 = @splat(0);
            const want = if (row < rows) logical[row][0..width] else zero[0..width];
            try expectNear(want, out[i * width ..][0..width]);
        }
    }
}

test "tensor gather-last, concat-last and cache append respect their row layout" {
    const x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var out: [8]f32 = undefined;
    const gather: Spec = .{ .tensor = .{ .gather_last = .{ .rows = 2, .width = 3, .count = 4 } } };
    try cpu.run(gather, .{ .out = &out, .input = &x, .indices = &.{ 2, 0, 4, 2 } });
    try expectNear(&.{ 3, 1, 0, 3, 6, 4, 0, 6 }, &out);
    const concat: Spec = .{ .tensor = .{ .concat_last = .{ .rows = 2, .left = 3, .right = 1 } } };
    try cpu.run(concat, .{ .out = &out, .input = &x, .rhs = &.{ 7, 8 } });
    try expectNear(&.{ 1, 2, 3, 7, 4, 5, 6, 8 }, &out);
    const append_cache: Spec = .{ .tensor = .{ .cache_append = .{ .capacity = 3, .width = 2 } } };
    out = @splat(-1);
    try std.testing.expectEqual(@as(u32, 6), try append_cache.outputLen());
    try std.testing.expectError(error.InvalidBufferSize, cpu.run(append_cache, .{ .out = out[0..5], .input = &.{ 8, 9 }, .indices = &.{4} }));
    try std.testing.expectEqual(@as([8]f32, @splat(-1)), out);
    try cpu.run(append_cache, .{ .out = &out, .input = &.{ 8, 9 }, .indices = &.{4} });
    try expectNear(&.{ -1, -1, 8, 9, -1, -1, -1, -1 }, &out);
    try cpu.run(append_cache, .{ .out = &out, .input = &.{ 3, 2 }, .indices = &.{5} });
    try expectNear(&.{ -1, -1, 8, 9, 3, 2, -1, -1 }, &out);
}

test "tensor sum and max reduce the middle axis, including contiguous and SIMD-inner cases" {
    const outer = 2;
    const width = 3;
    const max_inner = 9;
    var x: [outer * width * max_inner]f32 = undefined;
    var out: [outer * max_inner]f32 = undefined;
    for ([_]u32{ 1, 2, max_inner }) |inner| {
        for (x[0 .. outer * width * inner], 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) - 13;
        const p: metal.TensorReduce = .{ .outer = outer, .width = width, .inner = inner };
        const sum: Spec = .{ .tensor = .{ .reduce_sum = p } };
        const max: Spec = .{ .tensor = .{ .reduce_max = p } };
        try cpu.run(sum, .{ .out = &out, .input = &x });
        for (out[0 .. outer * inner], 0..) |actual, i| {
            const base = (i / inner) * width * inner + i % inner;
            try std.testing.expectEqual(x[base] + x[base + inner] + x[base + 2 * inner], actual);
        }
        try cpu.run(max, .{ .out = &out, .input = &x });
        for (out[0 .. outer * inner], 0..) |actual, i| {
            const base = (i / inner) * width * inner + i % inner;
            try std.testing.expectEqual(@max(x[base], x[base + inner], x[base + 2 * inner]), actual);
        }
    }
}

test "SPIR-V dispatch respects Vulkan group limits and flat u32 indexing" {
    const boundary = 65535 * 64;
    const matvec: Spec = .{ .matvec_quant = .{ .codec_id = .f32, .k = 1, .n = boundary + 1 } };
    const geo = try spirv.dispatch(matvec);
    try std.testing.expectEqual([3]u32{ 32768, 2, 1 }, geo.groups);
    for ([_]u32{ 1, boundary, boundary + 1, boundary + 65, std.math.maxInt(u32) - 1 }) |n| {
        const shape = try spirv.dispatch(.{ .tensor = .{ .copy = n } });
        for (shape.groups) |g| try std.testing.expect(g > 0 and g <= 65535);
        const invocations = @as(u64, shape.groups[0]) * shape.groups[1] * shape.groups[2] * shape.local[0];
        try std.testing.expect(invocations >= n and invocations <= 1 << 32);
        if (n <= boundary) try std.testing.expectEqual(@as(u32, 1), shape.groups[1]);
    }
    const append_cache: Spec = .{ .tensor = .{ .cache_append = .{ .capacity = 16777216, .width = 13 } } };
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, (try spirv.dispatch(append_cache)).groups);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, (try metal.dispatch(append_cache, 32)).groups);
}

test "epilogue binding reuse, ordered clamp/softcap and BF16 round-to-nearest-even" {
    var ep: ir.EpilogueChain = .{};
    try ep.append(.{ .add_bias = 677 });
    try ep.append(.{ .mul_scale = 677 });
    try ep.append(.{ .clamp = .{ .lo = -1, .hi = 1 } });
    try ep.append(.{ .softcap = 2 });
    const b = try metal.epilogueBindings(ep);
    try std.testing.expectEqualSlices(ir.ValueId, &.{677}, b.ids[0..b.len]);
    const input = [_]f32{ -5, -2, 0, 3, 5, 6, 9, 0.5, 0.25 };
    const add_scale = [_]f32{ 0.5, 0.25, -2 };
    var out: [input.len]f32 = undefined;
    var ref: [input.len]f64 = undefined;
    try cpu.run(.{ .elementwise = .{ .op = .{ .unary = .cast }, .count = input.len, .channels = 3, .epilogue = ep } }, .{ .input = &input, .out = &out, .epilogue = &.{&add_scale} });
    for (&ref, 0..) |*r, i| {
        const v = @as(f64, add_scale[i % 3]);
        r.* = 2 * std.math.tanh(@min(1, @max(-1, (input[i] + v) * v)) / 2);
    }
    try expectNear(&ref, &out);

    ep = .{};
    try ep.append(.{ .cast = .bf16 });
    const ties = [_]f32{ 1 + 1.0 / 256.0, 1 + 3.0 / 256.0, -1 - 1.0 / 256.0, -1 - 3.0 / 256.0, 0, -0.0, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) };
    try cpu.run(.{ .elementwise = .{ .op = .{ .unary = .cast }, .count = ties.len, .epilogue = ep } }, .{ .input = &ties, .out = &out });
    try std.testing.expectEqualSlices(f32, &.{ 1, 1 + 2.0 / 128.0, -1, -1 - 2.0 / 128.0, 0, -0.0, std.math.inf(f32), -std.math.inf(f32) }, out[0..8]);
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(out[5])));
    try std.testing.expect(std.math.isNan(out[8]));
}

test "invalid shapes, codecs, epilogues and short buffers fail before emission or writes" {
    const bad_codec: Spec = .{ .matvec_quant = .{ .k = 256, .n = 2, .codec_id = .none } };
    try std.testing.expectError(error.UnsupportedCodec, cpu.run(bad_codec, .{ .input = &.{} }));
    try std.testing.expectError(error.UnsupportedCodec, metal.emit(gpa, bad_codec));
    try std.testing.expectError(error.UnsupportedCodec, spirv.emit(gpa, bad_codec));
    const bad_block: Spec = .{ .matvec_quant = .{ .k = 257, .n = 1, .codec_id = .gguf_q4_k } };
    try std.testing.expectError(error.InvalidShape, metal.emit(gpa, bad_block));
    try std.testing.expectError(error.InvalidShape, spirv.emit(gpa, bad_block));
    const invalid_tensors = [_]Spec{
        .{ .tensor = .{ .copy = 0 } },
        .{ .tensor = .{ .decode = .{ .codec_id = .gguf_q4_k, .width = 257, .rows = 2 } } },
        .{ .tensor = .{ .gather_last = .{ .rows = 3, .width = 4, .count = std.math.maxInt(u32) } } },
        .{ .tensor = .{ .concat_last = .{ .rows = 2, .left = std.math.maxInt(u32), .right = 1 } } },
        .{ .tensor = .{ .reduce_max = .{ .outer = 65536, .width = 65536, .inner = 1 } } },
        .{ .tensor = .{ .cache_append = .{ .capacity = 0, .width = 16 } } },
    };
    for (invalid_tensors) |invalid| {
        try std.testing.expectError(error.InvalidShape, cpu.run(invalid, .{}));
        try std.testing.expectError(error.InvalidShape, metal.emit(gpa, invalid));
        try std.testing.expectError(error.InvalidShape, spirv.emit(gpa, invalid));
    }
    const huge_pool: Spec = .{ .reduce_norm = .{ .kind = .max_pool2d, .width = 1, .pool = .{ .kh = 65536, .kw = 65536, .in_h = 1, .in_w = 1, .pad = .{ 32768, 32768 } } } };
    try std.testing.expectError(error.InvalidShape, huge_pool.outputLen());
    const zero_kv: Spec = .{ .sdpa_decode = .{ .q_heads = 4, .kv_heads = 0, .head_dim = 32, .tokens = 10 } };
    try std.testing.expectError(error.InvalidShape, zero_kv.outputLen());
    const unsupported_ep: ir.EpilogueChain = .{ .len = 255 };
    const bad_ep: Spec = .{ .elementwise = .{ .count = 3, .op = .{ .unary = .neg }, .epilogue = unsupported_ep } };
    try std.testing.expectError(error.InvalidEpilogue, metal.emit(gpa, bad_ep));
    try std.testing.expectError(error.InvalidEpilogue, spirv.emit(gpa, bad_ep));
    var ep: ir.EpilogueChain = .{};
    try ep.append(.{ .quant_pack = @backingInt(metal.CodecId.gguf_q4_0) });
    const bad_result: Spec = .{ .elementwise = .{ .count = 3, .op = .{ .unary = .neg }, .epilogue = ep } };
    try std.testing.expectError(error.InvalidEpilogue, bad_result.outputLen());

    ep = .{};
    try ep.append(.{ .add_bias = 1 });
    try ep.append(.{ .add_residual = 1 }); // same binding, larger required slice
    const spec: Spec = .{ .elementwise = .{ .count = 3, .channels = 1, .op = .{ .unary = .neg }, .epilogue = ep } };
    var out: [3]f32 = @splat(123);
    try std.testing.expectError(error.InvalidBufferSize, cpu.run(spec, .{ .out = &out, .input = &.{ 1, 2, 3 }, .epilogue = &.{&.{1}} }));
    try std.testing.expectEqual(@as([3]f32, @splat(123)), out);
}

test "v2.1 shape and buffer failures do not mutate outputs or emit partial kernels" {
    const bad = [_]CodegenSpec{
        .{ .matvec_quant = .{ .k = 48, .n = 31, .codec_id = .exl3_mul1_r2 } },
        .{ .grouped_matmul = .{ .k = 32, .n = 32, .top_k = 1, .experts = std.math.maxInt(u32), .codec_id = .exl3_mul1_r8 } },
        .{ .grouped_matmul = .{ .k = 16, .n = 16, .top_k = 0, .experts = 1, .codec_id = .nvfp4_e2m1 } },
        .{ .orth_transform = .{ .kind = .folded_block, .rows = 2 } },
        .{ .scan_linear = .{ .steps = 256, .channels = 256, .state_width = 257 } },
        .{ .scan_linear = .{ .steps = 65536, .channels = 65536, .state_width = 256 } },
        .{ .sdpa = .{ .head_dim = 32, .q_heads = 3, .kv_heads = 2, .tokens = 8 } },
        .{ .sdpa = .{ .head_dim = 32, .q_heads = 2, .kv_heads = 2, .tokens = 8, .query_base = 8 } },
        .{ .sdpa = .{ .head_dim = 32, .q_heads = 2, .kv_heads = 2, .tokens = 8, .splits = 2 } },
        .{ .sdpa = .{ .head_dim = 33, .q_heads = 2, .kv_heads = 2, .tokens = 8, .kv_codec = .gguf_q8_0 } },
    };
    var sentinel: [64]f32 = @splat(-7);
    for (bad) |spec| {
        try std.testing.expectError(error.InvalidShape, metal.emitCodegen(gpa, spec));
        try std.testing.expectError(error.InvalidShape, spirv.emitCodegen(gpa, spec));
        try std.testing.expectError(error.InvalidShape, cpu.runCodegen(spec, .{ .out = &sentinel }));
    }
    const needs_inputs = [_]CodegenSpec{
        .{ .grouped_matmul = .{ .n = 1, .k = 1, .codec_id = .f16, .experts = 1, .top_k = 1 } },
        .{ .scan_linear = .{ .steps = 4, .channels = 16, .state_width = 2 } },
        .{ .orth_transform = .{ .kind = .fwht64, .rows = 1 } },
        .{ .sdpa = .{ .head_dim = 32, .q_heads = 1, .kv_heads = 1, .tokens = 8, .splits = 2, .pass = .combine } },
    };
    for (needs_inputs) |spec| try std.testing.expectError(error.InvalidBufferSize, cpu.runCodegen(spec, .{ .out = &sentinel }));
    try std.testing.expectEqual(@as([64]f32, @splat(-7)), sentinel);
}

/// Deterministic inputs shared with the host's live parity driver. The
/// callback runs synchronously; input and epilogue slices are borrowed only
/// for the call. CPU tests below use independent oracles on these inputs.
pub fn modalityParitySuite(a: std.mem.Allocator, ctx: anytype, run: fn (@TypeOf(ctx), []const u8, CodegenSpec, cpu.Buffers) anyerror!void) !void {
    for (modality_convs, 0..) |f, i| {
        const p = try modalityConv(i);
        const l = try p.layout();
        const x = try a.alloc(f32, l.input_len);
        defer a.free(x);
        const w = try a.alloc(f32, l.weight_len);
        defer a.free(w);
        for (x, 0..) |*v, j| v.* = sample(j, 17) * 0.125;
        for (w, 0..) |*v, j| v.* = sample(j, 21) * 0.125;
        const bias = [_]f32{ -0.75, -0.25, 0, 0.25, 0.5, 0.75 };
        try run(ctx, f.name, .{ .conv_nd = p }, .{ .input = x, .rhs = w, .epilogue = if (p.epilogue.len != 0) &.{&bias} else &.{} });
    }
    for (modality_ffts) |f| {
        const l = try f.p.layout();
        const x = try a.alloc(f32, l.input_len);
        defer a.free(x);
        // Arbitrary spectra can amplify edge samples by 1/window. Keep the
        // long inverse fixture in range while exercising those edge bins.
        const amp: f32 = if (f.p.attr.inverse and f.p.attr.fft_len >= 400) 0.0078125 else 0.125;
        for (x, 0..) |*v, i| v.* = sample(i, 7) * amp;
        try run(ctx, f.name, .{ .fft = f.p }, .{ .input = x });
    }
    const routes = [_]i32{ 2, -3, 2, -1, 0, 3, 4, std.math.minInt(i32), 5, 3, 3, 0, -4, 1, 4, -2, -6, std.math.maxInt(i32) };
    var base: [2 * 5 * 13]f32 = undefined;
    var updates: [2 * 9 * 13]f32 = undefined;
    var indices: [updates.len]u32 = undefined;
    for (&base, 0..) |*v, i| v.* = sample(i, 31);
    for (&updates, &indices, 0..) |*v, *idx, i| {
        v.* = sample(i, 19);
        const lane = i % 13;
        const dest = routes[i / 13];
        idx.* = @bitCast(if (lane == 0 or dest < 0 or dest >= 5) dest else @mod(dest + @as(i32, @intCast(lane)), 5));
    }
    base[2 * 13] = 0;
    updates[0] = 16777216;
    updates[13] = 1;
    updates[26] = -16777216;
    for ([_]bool{ false, true }) |shared| try run(ctx, if (shared) "scatter_mesh_edges" else "scatter_elements", .{ .scatter_add = .{
        .outer = 2,
        .width = 5,
        .inner = 13,
        .updates = 9,
        .shared_indices = shared,
    } }, .{ .input = &base, .rhs = &updates, .indices = if (shared) @as(*const [routes.len]u32, @ptrCast(&routes)) else &indices });
    var init: [modality_loop.width]f32 = undefined;
    var rhs: [2 * modality_loop.width]f32 = undefined;
    for (&init, 0..) |*v, i| v.* = sample(i, 7);
    for (&rhs, 0..) |*v, i| v.* = sample(i, 13) * 0.125;
    try run(ctx, "loop_rollout", .{ .loop_region = modality_loop }, .{ .input = &init, .rhs = &rhs });
    try run(ctx, "loop_zero_trips", .{ .loop_region = .{ .width = init.len, .trips = 0, .step_count = 1 } }, .{ .input = &init });
    for (modality_resize) |f| {
        const l = try f.p.layout();
        const x = try a.alloc(f32, l.input_len);
        defer a.free(x);
        for (x, 0..) |*v, i| {
            const q = coordinates(i % l.in_plane, l.input);
            v.* = @floatFromInt(3 * (i / l.in_plane) + q[0] + 2 * q[1] + 4 * q[2]);
        }
        try run(ctx, f.name, .{ .upsample_nd = f.p }, .{ .input = x });
    }
}

fn coordinates(i: usize, dims: [3]u32) [3]usize {
    return .{ i / dims[2] / dims[1], i / dims[2] % dims[1], i % dims[2] };
}

fn convOracle(f: metal.ConvNd, out_dims: [3]u32, b: cpu.Buffers, want: []f64) !void {
    const ip = @as(usize, f.input[0]) * f.input[1] * f.input[2];
    const kp = @as(usize, f.kernel[0]) * f.kernel[1] * f.kernel[2];
    const op = @as(usize, out_dims[0]) * out_dims[1] * out_dims[2];
    const ic_group = f.in_c / f.attr.groups;
    const oc_group = f.out_c / f.attr.groups;
    @memset(want, 0);
    // Input-driven scatter into output cells, as opposed to the kernels'
    // output-driven gather. Accumulate in double precision for the oracle.
    for (0..f.batch) |n| for (0..f.in_c) |ic| for (0..ip) |pos| {
        const x = coordinates(pos, f.input);
        for (0..kp) |k| {
            const t = coordinates(k, f.kernel);
            var out: usize = 0;
            for (0..3) |d| {
                const xi: i64 = @intCast(x[d]);
                const ki: i64 = @intCast(t[d]);
                const stride: i64 = f.attr.strides[d];
                const dil: i64 = f.attr.dilations[d];
                const pad: i64 = f.attr.pads[d];
                const num = if (f.attr.transposed) xi * stride + ki * dil - pad else xi + pad - ki * dil;
                if (num < 0 or (!f.attr.transposed and @mod(num, stride) != 0)) break;
                const coord = if (f.attr.transposed) num else @divTrunc(num, stride);
                if (coord >= out_dims[d]) break;
                out = out * out_dims[d] + @as(usize, @intCast(coord));
            } else {
                const first = (ic / ic_group) * oc_group;
                for (first..first + oc_group) |oc| {
                    const w = if (f.attr.transposed) ic * oc_group + oc - first else oc * ic_group + ic % ic_group;
                    want[(n * f.out_c + oc) * op + out] += @as(f64, b.input[(n * f.in_c + ic) * ip + pos]) * b.rhs[w * kp + k];
                }
            }
        }
    };
    if (f.epilogue.len != 0) for (want, 0..) |*v, i| {
        v.* = @max(0.0, v.* + b.epilogue[0][i / op % f.out_c]);
    };
}

fn fftWindow(f: metal.Fft, n: u32, j: usize) f64 {
    if (f.attr.window == .none or n == 1) return 1;
    return (1 - @cos(2 * std.math.pi * fromInt(j) / fromInt(n))) / 2;
}

fn fftOracle(f: metal.Fft, x: []const f32, want: []f64) !void {
    const l = try f.layout();
    @memset(want, 0);
    for (0..f.batch) |batch| {
        const start = batch * l.signal_len * l.components;
        if (!f.attr.inverse) {
            for (0..f.frames) |frame| for (0..l.bins) |bin| {
                var accum: [2]f64 = @splat(0);
                for (0..l.n) |j| {
                    const angle = -2 * std.math.pi * fromInt(j * bin) / fromInt(l.n);
                    const src = start + (frame * l.hop + j) * l.components;
                    const w = fftWindow(f, l.n, j);
                    const a = @as(f64, x[src]) * w;
                    const b = if (l.components == 2) @as(f64, x[src + 1]) * w else 0;
                    accum[0] += a * @cos(angle) - b * @sin(angle);
                    accum[1] += a * @sin(angle) + b * @cos(angle);
                }
                const dest = ((batch * f.frames + frame) * l.bins + bin) * 2;
                want[dest..][0..2].* = accum;
            };
        } else {
            for (0..l.signal_len) |sample_index| {
                var denom: f64 = 0;
                var accum: [2]f64 = @splat(0);
                for (0..f.frames) |frame| {
                    const off = frame * l.hop;
                    if (sample_index < off or sample_index - off >= l.n) continue;
                    const j = sample_index - off;
                    const w = fftWindow(f, l.n, j);
                    denom += w * w;
                    for (0..l.n) |bin| {
                        const angle = 2 * std.math.pi * fromInt(j * bin) / fromInt(l.n);
                        const mirror = bin >= l.bins;
                        const src = ((batch * f.frames + frame) * l.bins + (if (mirror) l.n - bin else bin)) * 2;
                        const a = @as(f64, x[src]) * w / fromInt(l.n);
                        const im = if (l.components == 1 and (bin == 0 or bin == l.n / 2)) 0 else x[src + 1];
                        const b = @as(f64, im) * w / fromInt(l.n) * (if (mirror) @as(f64, -1) else 1);
                        accum[0] += a * @cos(angle) - b * @sin(angle);
                        accum[1] += a * @sin(angle) + b * @cos(angle);
                    }
                }
                if (denom != 0) for (0..l.components) |c| {
                    want[start + sample_index * l.components + c] = accum[c] / denom;
                };
            }
        }
    }
}

fn runModalityOracle(_: void, name: []const u8, spec: CodegenSpec, inputs: cpu.Buffers) !void {
    const n = try spec.outputLen();
    const actual = try gpa.alloc(f32, n);
    defer gpa.free(actual);
    const want = try gpa.alloc(f64, n);
    defer gpa.free(want);
    var b = inputs;
    b.out = actual;
    try cpu.runCodegen(spec, b);
    errdefer std.debug.print("multimodal fixture: {s}\n", .{name});
    switch (spec) {
        .conv_nd => |p| {
            for (modality_convs) |f| {
                if (!std.mem.eql(u8, f.name, name)) continue;
                const l = try p.layout();
                try std.testing.expectEqual(f.out, l.out_spatial);
                try convOracle(p, f.out, b, want);
                break;
            } else return error.MissingFixture;
        },
        .fft => |p| try fftOracle(p, b.input, want),
        .scatter_add => |p| {
            // Exercise source-order edge accumulation (including exact
            // non-associativity) with an independent, input-driven oracle.
            const exact = try gpa.dupe(f32, b.input);
            defer gpa.free(exact);
            for (0..p.outer) |o| for (0..p.updates) |j| for (0..p.inner) |k| {
                const edge = o * p.updates + j;
                const src = edge * p.inner + k;
                const raw: i32 = @bitCast(b.indices[if (p.shared_indices) edge else src]);
                const dest = if (raw < 0) raw + @as(i32, @intCast(p.width)) else raw;
                if (dest < 0 or dest >= p.width) continue;
                exact[(o * p.width + @as(usize, @intCast(dest))) * p.inner + k] += b.rhs[src];
            };
            try expectBits(exact, actual);
            return;
        },
        .loop_region => |p| {
            for (want, b.input, 0..) |*v, seed, i| {
                var carry = seed;
                for (0..p.trips) |_| carry = @abs(-(carry * b.rhs[i] + b.rhs[p.width + i]));
                v.* = carry;
            }
        },
        .upsample_nd => |p| {
            const l = try p.layout();
            for (want, 0..) |*v, i| {
                const q = coordinates(i % l.out_plane, l.output);
                var result = fromInt(3 * (i / l.out_plane));
                for (0..3) |d| {
                    const x = fromInt(q[d]);
                    const input = fromInt(l.input[d]);
                    const output = fromInt(l.output[d]);
                    const t = switch (p.attr.coordinate_mode) {
                        .asymmetric => x * input / output,
                        .half_pixel => (x + 0.5) * input / output - 0.5,
                        .align_corners => if (output == 1) 0 else x * (input - 1) / (output - 1),
                    };
                    const clamped = std.math.clamp(t, 0, input - 1);
                    const y = if (p.attr.kind == .upsample_linear) clamped else switch (p.attr.nearest_mode) {
                        .floor => @floor(clamped),
                        .ceil => @ceil(clamped),
                        .round_prefer_floor => @ceil(clamped - 0.5),
                        .round_prefer_ceil => @floor(clamped + 0.5),
                    };
                    result += fromInt(@as(u32, 1) << @as(u5, @intCast(d))) * y;
                }
                v.* = result;
            }
        },
        else => unreachable,
    }
    for (want, actual, 0..) |w, v, i| {
        if (@abs(w - v) > 1e-4 or !std.math.isFinite(v)) {
            std.debug.print("multimodal word {d}: want {d}, got {d}\n", .{ i, w, v });
            return error.NumericalMismatch;
        }
    }
}

test "multimodal CPU kernels match input-driven, DFT and analytic oracles" {
    try modalityParitySuite(gpa, {}, runModalityOracle);
}

test "FFT plus inverse reconstruct covered samples with periodic Hann overlap-add" {
    const p: metal.Fft = .{ .attr = .{ .fft_len = 32, .hop_length = 9, .window = .hann }, .batch = 2, .frames = 4 };
    const l = comptime p.layout() catch unreachable;
    var in: [l.input_len]f32 = undefined;
    var spec: [l.output_len]f32 = undefined;
    var got: [in.len]f32 = undefined;
    for (&in, 0..) |*x, i| x.* = sample(i, 4) * 0.125;
    try cpu.runCodegen(.{ .fft = p }, .{ .input = &in, .out = &spec });
    var inverse = p;
    inverse.attr.inverse = true;
    try cpu.runCodegen(.{ .fft = inverse }, .{ .input = &spec, .out = &got });
    for (got, in, 0..) |x, y, i| try std.testing.expectApproxEqAbs(if (i % l.signal_len == 0) 0 else y, x, 1e-4);
}

test "multimodal layout validation fails before launch and writes" {
    const bad = [_]CodegenSpec{
        .{ .conv_nd = .{ .attr = .{ .spatial_rank = 0 }, .in_c = 4, .out_c = 6, .input = @splat(1), .kernel = @splat(1) } },
        .{ .conv_nd = .{ .attr = .{ .spatial_rank = 1, .groups = 3 }, .in_c = 4, .out_c = 6, .input = @splat(1), .kernel = @splat(1) } },
        .{ .conv_nd = .{ .attr = .{ .spatial_rank = 1, .transposed = true, .output_padding = .{ 1, 0, 0 } }, .in_c = 4, .out_c = 6, .input = @splat(1), .kernel = @splat(1) } },
        .{ .fft = .{ .attr = .{ .fft_len = 3 } } },
        .{ .fft = .{ .attr = .{ .fft_len = 8 }, .signal_len = 17 } },
        .{ .fft = .{ .attr = .{ .fft_len = 8 }, .frames = std.math.maxInt(u32) } },
        .{ .scatter_add = .{ .width = std.math.maxInt(u32), .updates = 1 } },
        .{ .loop_region = .{ .width = 1, .trips = 1, .step_count = 9 } },
        .{ .upsample_nd = .{ .attr = .{ .kind = .reshape }, .spatial_rank = 2, .planes = 1, .input = @splat(1), .output = @splat(1) } },
    };
    for (bad) |p| {
        var dst = [_]f32{37};
        try std.testing.expectError(error.InvalidShape, metal.emitCodegen(gpa, p));
        try std.testing.expectError(error.InvalidShape, spirv.emitCodegen(gpa, p));
        try std.testing.expectError(error.InvalidShape, cpu.runCodegen(p, .{ .out = &dst }));
        try std.testing.expectEqual(@as(f32, 37), dst[0]);
    }
}

test "lower multimodal IR nodes and reject escaping loop carries" {
    var graph = ir.Graph.init(gpa);
    defer graph.deinit();
    const s = ir.Shape.fromStatic(&.{4});
    const x = try graph.addValue(.{ .id = 0, .dtype = .f32, .shape = s, .kind = .input });
    const gain = try graph.addValue(.{ .id = 0, .dtype = .f32, .shape = s, .kind = .input });
    const carry = try graph.addValue(.{ .id = 0, .dtype = .f32, .shape = s });
    const body = try graph.addNode(.{ .binary = .mul }, &.{ x, gain }, carry);
    const negated = try graph.addValue(.{ .id = 0, .dtype = .f32, .shape = s });
    _ = try graph.addNode(.{ .unary = .neg }, &.{carry}, negated);
    const y = try graph.addValue(.{ .id = 0, .dtype = .f32, .shape = s });
    const loop = try graph.addNode(.{ .loop_region = .{ .body_start = body, .body_end = body + 2, .trips_sym = 0 } }, &.{ x, gain }, y);
    const lowered = try metal.lowerMultimodal(&graph, loop, &.{3});
    try std.testing.expectEqual(body, lowered.body.?.start);
    try std.testing.expectEqual(gain, lowered.invariants[0]);
    const initial = [_]f32{ 2, 4, 6, 8 };
    const factors = [_]f32{ 4, 1, 0.5, 2 };
    var out: [4]f32 = undefined;
    try cpu.runCodegen(lowered.spec, .{ .input = &initial, .rhs = &factors, .out = &out });
    try std.testing.expectEqualSlices(f32, &.{ -128, -4, -0.75, -64 }, &out);
    try std.testing.expectError(error.InvalidShape, metal.lowerMultimodal(&graph, loop, &.{}));
    try graph.graph_outputs.append(gpa, carry);
    try std.testing.expectError(error.InvalidShape, metal.lowerMultimodal(&graph, loop, &.{3}));
}

fn allocCheck(a: std.mem.Allocator) !void {
    const spec: Spec = .{ .matvec_quant = .{ .k = 512, .n = 11, .codec_id = .gguf_q4_k, .epilogue = try pipelineEpilogue() } };
    const source = try metal.emit(a, spec);
    defer a.free(source);
    const words = try spirv.emit(a, spec);
    defer a.free(words);
    try std.testing.expect(source.len > 0);
    try std.testing.expectEqual(@as(u32, 0x07230203), words[0]);
}

test "both emitters free all partial allocations on allocation failure" {
    try std.testing.checkAllAllocationFailures(gpa, allocCheck, .{});
}

// A non-test freestanding object root that forces code generation of the real
// APIs with runtime inputs. No test runner is linked.
comptime {
    if (!builtin.is_test and builtin.os.tag == .freestanding) {
        @export(&freestandingCheck, .{ .name = "zord_codegen_freestanding_check" });
        @export(&freestandingPackCheck, .{ .name = "zord_pack_freestanding_check" });
    }
}

fn freestandingPackCheck(elements: u32, storage: [*]u8, len: usize) callconv(.c) usize {
    var scratch: std.heap.FixedBufferAllocator = .init(storage[0..len]);
    const allocator = scratch.allocator();
    const spec: metal.Lbf11Pack = .{ .elements = elements };
    const source = metal.emitLbf11Pack(allocator, spec) catch return 0;
    const words = spirv.emitLbf11Pack(allocator, spec) catch return 0;
    const ptx_source = @import("ptx.zig").emitLbf11Pack(allocator, spec, .{ .sm_major = 8, .sm_minor = 0 }) catch return 0;
    return source.len + words.len + ptx_source.len;
}

fn freestandingCheck(spec: *const CodegenSpec, b: *const cpu.Buffers, storage: [*]u8, len: usize) callconv(.c) usize {
    var scratch: std.heap.FixedBufferAllocator = .init(storage[0..len]);
    const allocator = scratch.allocator();
    const source = metal.emitCodegen(allocator, spec.*) catch return 0;
    const words = spirv.emitCodegen(allocator, spec.*) catch return 0;
    const ptx_source = @import("ptx.zig").emitCodegen(allocator, spec.*, .{ .sm_major = 8, .sm_minor = 0 }) catch return 0;
    cpu.runCodegen(spec.*, b.*) catch return 0;
    return source.len + words.len + ptx_source.len;
}
