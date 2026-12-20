//! Structural tests plus an in-memory fixture inventory for external PTX
//! assembler/device validation. Neither the tests nor the emitter run tools.
const std = @import("std");
const ptx = @import("ptx.zig");
const shared = @import("msl.zig");
const quant = @import("zord_core").quant_codec;
const gpa = std.testing.allocator;
const target: ptx.Options = .{ .sm_major = 8, .sm_minor = 9 };
const codecs = [_]shared.CodecId{
    .f32,          .f16,          .bf16,          .gguf_q4_k,     .gguf_q4_0,
    .gguf_q8_0,    .fp8_e4m3,     .fp8_e5m2,      .nvfp4_e2m1,    .ternary_i2_s,
    .exl3_mul1_r2, .exl3_mul1_r3, .exl3_mul1_r4,  .exl3_mul1_r5,  .exl3_mul1_r6,
    .exl3_mul1_r7, .exl3_mul1_r8, .exl3_mul1_r10, .exl3_mul1_r12, .lbf11,
};

test "PTX DAG emits separate roots, packed inputs, and a counted reduction" {
    var p: shared.fused_dag.Dag = .{ .len = 5, .output_count = 2, .binding_count = 4, .outputs = .{ 4, 2, 0, 0 } };
    p.instructions[0..5].* = .{
        .{ .len = 24, .op = .{ .load = .{ .binding = 2, .dtype = .bf16 } } },
        .{ .len = 12, .op = .{ .gather = .{ .x = 0, .indices = 3, .width = 4, .count = 2, .inner = 2, .signed = true } } },
        .{ .len = 6, .op = .{ .reduce = .{ .x = 1, .kind = .sum, .width = 2, .inner = 2 } } },
        .{ .len = 12, .op = .{ .broadcast = .{ .x = 2, .repeat = 2 } } },
        .{ .len = 12, .op = .{ .binary = .{ .op = .mul, .x = 1, .y = 3 } } },
    };
    const text = try ptx.emitDag(gpa, &p, target);
    defer gpa.free(text);
    const d = try ptx.dispatchDag(&p, target);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, d.groups);
    for ([_][]const u8{ ".entry zord_kernel", "DAG_LOOP_", "ld.global.u16", "mul.rn.f32", "ld.param.u64 %buf3", "add.u64 %a, %buf1" }) |part|
        try std.testing.expect(std.mem.indexOf(u8, text, part) != null);
    p.instructions[4].op.binary.op = .pow;
    try std.testing.expectError(error.UnsupportedKernel, ptx.emitDag(gpa, &p, target));
}

fn pipelineEpilogue() !shared.EpilogueChain {
    var ep: shared.EpilogueChain = .{};
    try ep.append(.{ .add_bias = 31 });
    try ep.append(.{ .mul_scale = 31 }); // Same slot as bias.
    try ep.append(.{ .unary = .relu });
    try ep.append(.{ .add_residual = 27 });
    try ep.append(.{ .clamp = .{ .lo = -2.5, .hi = 4 } });
    try ep.append(.{ .softcap = 3 });
    try ep.append(.{ .cast = .f16 });
    try ep.append(.{ .cast = .bf16 });
    return ep;
}

/// Shared with standalone assembler drivers. Validation is injected through
/// the callback; this function can also be compiled to a freestanding object.
pub fn validationSuite(context: anytype, validate: fn (@TypeOf(context), ptx.CodegenSpec) anyerror!void) !usize {
    const Check = struct {
        ctx: @TypeOf(context),
        n: usize = 0,
        fn add(c: *@This(), spec: ptx.CodegenSpec) !void {
            try validate(c.ctx, spec);
            c.n += 1;
        }
    };
    var c: Check = .{ .ctx = context };
    const ep = try pipelineEpilogue();
    for (codecs) |codec| {
        const block = (try shared.geometry(codec)).block_elems;
        const trellis = quant.exl3Rate(codec) != null;
        const n: u32 = if (trellis) 32 else 7;
        const k: u32 = if (trellis) 80 else if (block == 1) 97 else block * 3;
        try c.add(.{ .matvec_quant = .{ .codec_id = codec, .k = k, .n = n, .rows_per_wg = 3, .split_k = 3, .epilogue = ep } });
        try c.add(.{ .matmul_tiled = .{ .codec_id = codec, .m = 5, .k = k, .n = n, .tile_m = 2, .tile_n = 3, .tile_k = 19, .epilogue = ep } });
        try c.add(.{ .matmul_tiled = .{ .codec_id = codec, .m = 1, .k = k, .n = n } });
        try c.add(.{ .tensor = .{ .decode = .{ .codec_id = codec, .width = k, .rows = n } } });
        try c.add(.{ .tensor = .{ .gather_rows = .{ .codec_id = codec, .width = k, .rows = n, .count = 11 } } });
        if (codec == .lbf11) continue; // An expert bank needs fixed strides.
        for ([_]bool{ false, true }) |weighted| try c.add(.{ .grouped_matmul = .{
            .codec_id = codec,
            .k = k,
            .n = n,
            .tokens = 5,
            .experts = 3,
            .top_k = 4,
            .weighted_reduce = weighted,
        } });
    }
    for ([_]shared.CodecId{ .f32, .bf16, .gguf_q8_0, .gguf_q4_0 }) |codec| {
        var attention: shared.Attention = .{ .head_dim = 64, .q_heads = 4, .kv_heads = 2, .queries = 9, .tokens = 65, .kv_codec = codec };
        try c.add(.{ .sdpa = attention });
        attention.query_base = 6;
        attention.splits = 7;
        attention.pass = .partial;
        try c.add(.{ .sdpa = attention });
        attention.pass = .combine;
        try c.add(.{ .sdpa = attention });
    }
    try c.add(.{ .sdpa = .{ .head_dim = 37, .q_heads = 4, .kv_heads = 2, .queries = 3, .tokens = 64, .causal = false } });
    try c.add(.{ .sdpa_decode = .{ .head_dim = 33, .q_heads = 4, .kv_heads = 2, .tokens = 7, .visible = 5, .runtime_visible = true } });
    try c.add(.{ .sdpa_decode = .{ .head_dim = 1024, .q_heads = 4, .kv_heads = 1, .tokens = 7, .causal = false, .scale = 0.5 } });
    try c.add(.{ .sdpa_decode = .{ .head_dim = 33, .q_heads = 4, .kv_heads = 2, .tokens = 7, .position_slot = true } });
    try c.add(.{ .sdpa_decode = .{ .head_dim = 16, .value_dim = 65, .q_heads = 4, .kv_heads = 2, .tokens = 17, .position_slot = true, .sliding_window = 7 } });
    for ([_]bool{ false, true }) |delta| for ([_]bool{ false, true }) |reverse| try c.add(.{ .scan_linear = .{
        .steps = 7,
        .channels = 9,
        .state_width = if (reverse) 37 else 256,
        .delta_rule = delta,
        .reverse = reverse,
    } });
    for ([_]shared.ir.OrthTransformKind{ .fwht64, .had128 }) |kind| try c.add(.{ .orth_transform = .{ .kind = kind, .rows = 3 } });
    for (std.enums.values(shared.ir.UnaryKind)) |u| {
        var unary_ep: shared.EpilogueChain = .{};
        try unary_ep.append(.{ .unary = u });
        try c.add(.{ .elementwise = .{ .op = .{ .unary = u }, .count = 11, .epilogue = unary_ep } });
    }
    for (std.enums.values(shared.ir.BinaryKind)) |op| {
        if (op == .pow) continue;
        try c.add(.{ .elementwise = .{
            .op = .{ .binary = op },
            .count = 51,
            .lhs_period = 2,
            .lhs_repeat = 5,
            .rhs_period = 3,
            .rhs_repeat = 4,
            .channels = 3,
            .epilogue = ep,
        } });
    }
    try c.add(.{ .elementwise = .{ .op = .{ .rope = 10 }, .count = 30 } });
    try c.add(.{ .elementwise = .{ .op = .swiglu, .count = 21 } });
    for (std.enums.values(shared.ReduceKind)) |kind| if (kind != .max_pool2d) try c.add(.{ .reduce_norm = .{ .kind = kind, .rows = 3, .width = 33 } });
    try c.add(.{ .conv2d_direct = .{ .in_c = 4, .out_c = 6, .in_h = 4, .in_w = 11, .kh = 3, .kw = 8, .stride = .{ 2, 1 }, .pad = .{ 1, 2 }, .groups = 2, .batch = 2, .epilogue = ep } });
    try c.add(.{ .conv2d_direct = .{ .in_c = 4, .out_c = 5, .in_h = 1, .in_w = 11, .kh = 1, .kw = 3, .stride = .{ 1, 2 }, .pad = .{ 0, 1 } } });
    try c.add(.{ .gather = .{ .rows = 7, .width = 13, .count = 5 } });
    try c.add(.{ .tensor = .{ .copy = 17 } });
    try c.add(.{ .tensor = .{ .u32_to_f32 = 17 } });
    try c.add(.{ .tensor = .{ .gather_last = .{ .rows = 3, .width = 9, .count = 5, .inner = 2 } } });
    try c.add(.{ .tensor = .{ .gather_last = .{ .rows = 7, .width = 13, .count = 5, .signed = true } } });
    try c.add(.{ .tensor = .{ .concat_last = .{ .rows = 7, .left = 13, .right = 5 } } });
    try c.add(.{ .tensor = .{ .reduce_sum = .{ .outer = 7, .width = 13, .inner = 5 } } });
    try c.add(.{ .tensor = .{ .reduce_max = .{ .outer = 7, .width = 13, .inner = 5 } } });
    try c.add(.{ .tensor = .{ .cache_append = .{ .capacity = 7, .width = 13 } } });
    try c.add(.{ .probe_bandwidth = 259 });
    try c.add(.{ .probe_fma = .{ .count = 67 } });
    try c.add(.{ .matvec_quant = .{ .codec_id = .fp8_e4m3, .k = 1, .n = std.math.maxInt(u32) - 3, .rows_per_wg = 3 } });
    for ([_]u8{ 1, 2, 3 }) |rank| for ([_]bool{ false, true }) |transposed| try c.add(.{ .conv_nd = .{
        .attr = .{
            .spatial_rank = rank,
            .groups = 2,
            .strides = .{ 2, 1, 3 },
            .pads = .{ 2, 1, 0, 0, 3, 1 },
            .dilations = .{ 2, 1, 2 },
            .transposed = transposed,
            .output_padding = if (transposed) .{ 1, 0, 2 } else @splat(0),
        },
        .batch = 2,
        .in_c = 4,
        .out_c = 6,
        .input = .{ 8, 5, 6 },
        .kernel = .{ 3, 2, 2 },
        .epilogue = ep,
    } });
    for ([_]u32{ 1, 16, 400, shared.Fft.max_len }) |len| {
        for ([_]bool{ false, true }) |inverse| for ([_]bool{ false, true }) |real| for ([_]bool{ false, true }) |hann| {
            try c.add(.{ .fft = .{
                .attr = .{
                    .fft_len = len,
                    .hop_length = if (len == 1) 0 else if (real) len / 2 else len + 1,
                    .inverse = inverse,
                    .real_input = real,
                    .window = if (hann) .hann else .none,
                },
                .batch = 2,
                .frames = 3,
            } });
        };
    }
    for ([_]bool{ false, true }) |shared_indices| try c.add(.{ .scatter_add = .{
        .outer = 3,
        .width = 13,
        .inner = 5,
        .updates = 9,
        .shared_indices = shared_indices,
    } });
    for (std.enums.values(shared.ir.BinaryKind)) |op| {
        if (op == .pow) continue;
        var loop: shared.LoopRegion = .{ .width = 13, .trips = 11, .step_count = 4 };
        loop.steps[0..4].* = .{ .{ .binary = op }, .{ .unary = .abs }, .{ .binary = .mul }, .{ .unary = .relu } };
        try c.add(.{ .loop_region = loop });
    }
    try c.add(.{ .loop_region = .{ .width = 9, .trips = 4, .step_count = 1 } });
    var empty_loop: shared.LoopRegion = .{ .width = 9, .trips = 0, .step_count = 1 };
    empty_loop.steps[0] = .{ .binary = .sub };
    try c.add(.{ .loop_region = empty_loop });
    for ([_]u8{ 2, 3 }) |rank| {
        for (std.enums.values(@FieldType(shared.ir.ViewAttr, "coordinate_mode"))) |coord| {
            const base: shared.UpsampleNd = .{
                .attr = .{ .kind = .upsample_linear, .coordinate_mode = coord },
                .spatial_rank = rank,
                .planes = 3,
                .input = .{ 5, 4, 3 },
                .output = .{ 8, 7, 9 },
            };
            try c.add(.{ .upsample_nd = base });
            var nearest = base;
            nearest.attr.kind = .upsample_nearest;
            for (std.enums.values(@FieldType(shared.ir.ViewAttr, "nearest_mode"))) |mode| {
                nearest.attr.nearest_mode = mode;
                try c.add(.{ .upsample_nd = nearest });
            }
        }
        for ([_]bool{ false, true }) |linear| try c.add(.{ .upsample_nd = .{
            .attr = .{ .kind = if (linear) .upsample_linear else .upsample_nearest, .coordinate_mode = .align_corners },
            .spatial_rank = rank,
            .planes = 3,
            .input = .{ 7, 1, 5 },
            .output = .{ 1, 3, 9 },
        } });
    }
    // A wide axis near the exact-coordinate bound plus a small axis with
    // half-pixel and align-corners ties and a singleton output axis.
    for (std.enums.values(@FieldType(shared.ir.ViewAttr, "coordinate_mode"))) |coord| {
        for (std.enums.values(@FieldType(shared.ir.ViewAttr, "nearest_mode"))) |mode| {
            try c.add(.{ .upsample_nd = .{
                .attr = .{ .kind = .upsample_nearest, .coordinate_mode = coord, .nearest_mode = mode },
                .spatial_rank = 3,
                .planes = 1,
                .input = .{ 32767, 6, 3 },
                .output = .{ 32768, 9, 1 },
            } });
        }
    }
    return c.n;
}

fn contains(source: []const u8, text: []const u8) !void {
    try std.testing.expect(std.mem.find(u8, source, text) != null);
}

fn omits(source: []const u8, text: []const u8) !void {
    try std.testing.expect(std.mem.find(u8, source, text) == null);
}

fn checkStructure(source: []const u8) !void {
    var delimiters: [16]u8 = undefined;
    var depth: usize = 0;
    var register_lines: usize = 0;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw[0 .. std.mem.find(u8, raw, "//") orelse raw.len], " \t");
        for (line) |c| switch (c) {
            '{', '[', '(' => {
                try std.testing.expect(depth < delimiters.len);
                delimiters[depth] = switch (c) {
                    '{' => '}',
                    '[' => ']',
                    '(' => ')',
                    else => unreachable,
                };
                depth += 1;
            },
            '}', ']', ')' => {
                try std.testing.expect(depth != 0);
                depth -= 1;
                try std.testing.expectEqual(delimiters[depth], c);
            },
            else => {},
        };
        if (!std.mem.startsWith(u8, line, ".reg ")) continue;
        register_lines += 1;
        try std.testing.expect(line[line.len - 1] == ';' and depth != 0);
        var tokens = std.mem.tokenizeAny(u8, line[5 .. line.len - 1], " \t,");
        const typ = tokens.next() orelse return error.MissingRegisterType;
        try std.testing.expect(std.mem.eql(u8, typ, ".pred") or std.mem.eql(u8, typ, ".f32") or
            std.mem.eql(u8, typ, ".b16") or std.mem.eql(u8, typ, ".b32") or std.mem.eql(u8, typ, ".b64"));
        var name_count: usize = 0;
        while (tokens.next()) |token| {
            try std.testing.expect(token.len >= 2 and token[0] == '%');
            const vector = std.mem.findScalar(u8, token, '<');
            if (vector) |at| {
                try std.testing.expect(token[token.len - 1] == '>');
                try std.testing.expect(try std.fmt.parseInt(usize, token[at + 1 .. token.len - 1], 10) > 0);
            }
            const name = token[1 .. vector orelse token.len];
            try std.testing.expect(name.len != 0 and std.ascii.isAlphabetic(name[0]));
            for (name) |c| try std.testing.expect(std.ascii.isAlphanumeric(c) or c == '_');
            name_count += 1;
        }
        try std.testing.expect(name_count > 0);
    }
    try std.testing.expectEqual(@as(usize, 0), depth);
    try std.testing.expect(register_lines >= 5);
}

test "all PTX fixtures have balanced structure, matching signatures and bounded blocks" {
    const n = try validationSuite({}, struct {
        fn check(_: void, spec: ptx.CodegenSpec) !void {
            const launch = try ptx.describeCodegen(spec, target);
            const ptx_text = try ptx.emitCodegen(gpa, spec, target);
            defer gpa.free(ptx_text);
            try checkStructure(ptx_text);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ptx_text, ".visible .entry " ++ ptx.entry_point));
            try std.testing.expectEqual(@as(usize, launch.slot_count), std.mem.count(u8, ptx_text, ".ptr .global .align 4 p"));
            try std.testing.expectEqual(@as(u8, 0), ptx_text[ptx_text.len]);
            try std.testing.expect(std.mem.findScalar(u8, ptx_text, 0) == null);
            for (launch.parameterSlots()) |slot| {
                var buf: [64]u8 = undefined;
                const pt = try std.fmt.bufPrint(&buf, "ld.param.u64 %buf{d}, [p{d}];", .{ slot, slot });
                try contains(ptx_text, pt);
            }
            var buf: [64]u8 = undefined;
            const ntid = try std.fmt.bufPrint(&buf, ".reqntid {d}, 1, 1", .{launch.dispatch.local[0]});
            try contains(ptx_text, ntid);
            try std.testing.expect(launch.dispatch.local[0] <= 1024);
        }
    }.check);
    try std.testing.expectEqual(@as(usize, 298), n);
}

test "LBF11 pack emits the two-word-buffer ABI on every numeric target" {
    for ([_][2]u8{ .{ 7, 0 }, .{ 7, 2 }, .{ 7, 5 }, .{ 8, 0 }, .{ 8, 6 }, .{ 8, 7 }, .{ 8, 9 }, .{ 9, 0 }, .{ 10, 0 } }) |v| {
        const opts: ptx.Options = .{ .sm_major = v[0], .sm_minor = v[1] };
        const shape: shared.Lbf11Pack = .{ .elements = 32 * 257 };
        const d = try ptx.dispatchLbf11Pack(shape, opts);
        try std.testing.expectEqual(ptx.Dispatch{ .groups = .{ 3, 1, 1 }, .local = .{ 128, 1, 1 } }, d);
        const kernel = try ptx.emitLbf11Pack(gpa, shape, opts);
        defer gpa.free(kernel);
        try std.testing.expect(std.mem.indexOf(u8, kernel, ".param .u64 .ptr .global .align 4 p1") != null);
        try std.testing.expect(std.mem.indexOf(u8, kernel, "mad.wide.u32 %out, %r0, 68, %out;") != null);
    }
}

test "numeric profiles emit ISA 8.5 baseline and 8.6 for compute 10.0" {
    const spec: ptx.KernelSpec = .{ .probe_bandwidth = 256 };
    for ([_]ptx.Options{ .{ .sm_major = 7, .sm_minor = 0 }, target, .{ .sm_major = 9, .sm_minor = 0 }, .{ .sm_major = 10, .sm_minor = 0 } }) |opt| {
        const ptx_text = try ptx.emit(gpa, spec, opt);
        defer gpa.free(ptx_text);
        var buf: [80]u8 = undefined;
        const header = try std.fmt.bufPrint(&buf, ".version 8.{d}\n.target sm_{d}{d}\n.address_size 64\n", .{ if (opt.sm_major == 10) @as(u8, 6) else 5, opt.sm_major, opt.sm_minor });
        try std.testing.expect(std.mem.startsWith(u8, ptx_text, header));
    }
    try std.testing.expectError(error.UnsupportedTarget, ptx.emit(gpa, spec, .{ .sm_major = 10, .sm_minor = 7 }));
}

test "buffer slots omit holes and epilogue bindings are deduplicated in first-use order" {
    const gather: ptx.CodegenSpec = .{ .gather = .{ .rows = 7, .width = 13, .count = 5 } };
    const launch = try ptx.describeCodegen(gather, target);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 3 }, launch.parameterSlots());
    const text = try ptx.emitCodegen(gpa, gather, target);
    defer gpa.free(text);
    try omits(text, ".align 4 p2");
    try contains(text, "@%p0 bra GATHER_WRITE;");

    const spec: ptx.CodegenSpec = .{ .elementwise = .{ .count = 91, .op = .{ .unary = .silu }, .epilogue = try pipelineEpilogue() } };
    const with_ep = try ptx.describeCodegen(spec, target);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 4, 5 }, with_ep.parameterSlots());
    const ep_text = try ptx.emitCodegen(gpa, spec, target);
    defer gpa.free(ep_text);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, ep_text, "4, %buf4;"));
    try contains(ep_text, "mad.wide.u32 %a, %r0, 4, %buf5;");
}

test "shared GEMM and warp split matvec use disjoint tails and matching scratch" {
    const matmul: ptx.CodegenSpec = .{ .matmul_tiled = .{ .codec_id = .gguf_q4_k, .m = 13, .k = 256, .n = 27, .tile_m = 3, .tile_n = 5, .tile_k = 11 } };
    const launch = try ptx.describeCodegen(matmul, target);
    try std.testing.expectEqual([3]u32{ 30, 1, 1 }, launch.dispatch.groups);
    try std.testing.expectEqual([3]u32{ 15, 1, 1 }, launch.dispatch.local);
    try std.testing.expectEqual(@as(u32, 352), launch.static_shared_bytes);
    const source = try ptx.emitCodegen(gpa, matmul, target);
    defer gpa.free(source);
    try contains(source, ".shared .align 4 .b8 scratch[352];");
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, source, "bar.sync 0;"));
    try contains(source, "GEMM_W_STORE:");
    try contains(source, "Q4K_PAYLOAD:");

    const matvec: ptx.CodegenSpec = .{ .matvec_quant = .{ .codec_id = .nvfp4_e2m1, .k = 96, .n = 7, .rows_per_wg = 3, .split_k = 5 } };
    const mf = try ptx.describeCodegen(matvec, target);
    try std.testing.expectEqual([3]u32{ 3, 1, 1 }, mf.dispatch.groups);
    try std.testing.expectEqual([3]u32{ 288, 1, 1 }, mf.dispatch.local);
    try std.testing.expectEqual(@as(u32, 36), mf.static_shared_bytes);
    const mtext = try ptx.emitCodegen(gpa, matvec, target);
    defer gpa.free(mtext);
    try contains(mtext, "shfl.sync.bfly.b32");
    try contains(mtext, "bar.sync 0;");
    try contains(mtext, "MV_MERGE:");
}

test "large launch grid flattens CTAs and checks a wide matvec row before narrowing" {
    const spec: ptx.CodegenSpec = .{ .matvec_quant = .{ .codec_id = .fp8_e4m3, .k = 1, .n = std.math.maxInt(u32) - 3, .rows_per_wg = 3 } };
    const launch = try ptx.describeCodegen(spec, target);
    try std.testing.expectEqual([3]u32{ 1 << 30, 2, 1 }, launch.dispatch.groups);
    try std.testing.expectEqual([3]u32{ 96, 1, 1 }, launch.dispatch.local);
    const text = try ptx.emitCodegen(gpa, spec, target);
    defer gpa.free(text);
    try contains(text, "mov.u32 %r3, %ctaid.y;");
    try contains(text, "setp.ge.u64 %p7, %wide, 4294967292;");
}

test "split attention writes numerators, max and denominator and combine reads slot one" {
    var attention: shared.Attention = .{ .head_dim = 64, .q_heads = 8, .kv_heads = 2, .queries = 3, .tokens = 29, .splits = 7, .kv_codec = .gguf_q8_0, .pass = .partial };
    const partial: ptx.CodegenSpec = .{ .sdpa = attention };
    try std.testing.expectEqual(@as(u32, 3 * 8 * 7 * 66), try partial.outputLen());
    const launch = try ptx.describeCodegen(partial, target);
    try std.testing.expectEqual([3]u32{ 168, 1, 1 }, launch.dispatch.groups);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3 }, launch.parameterSlots());
    const text = try ptx.emitCodegen(gpa, partial, target);
    defer gpa.free(text);
    try contains(text, "min.u32 %r7, %r12, 1;"); // uneven split partition
    try contains(text, "min.u32 %r8, %r8, %r11;"); // causal cutoff
    try contains(text, "mov.f32 %f1, 0fff800000;"); // empty maximum
    try contains(text, "st.global.f32 [%a], %f1;\n    st.global.f32 [%a+4], %f2;");
    attention.pass = .combine;
    const combine: ptx.CodegenSpec = .{ .sdpa = attention };
    const combine_launch = try ptx.describeCodegen(combine, target);
    try std.testing.expectEqual([3]u32{ 24, 1, 1 }, combine_launch.dispatch.groups);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1 }, combine_launch.parameterSlots());
    const ctext = try ptx.emitCodegen(gpa, combine, target);
    defer gpa.free(ctext);
    try omits(ctext, "zord_weight");
    try contains(ctext, "ld.global.f32 %f7, [%a+4];");
    try contains(ctext, "div.rn.f32 %f0, %acc0, %f2;");
}

test "scan and transforms use warp collectives with register slabs" {
    const scan: ptx.CodegenSpec = .{ .scan_linear = .{ .steps = 5, .channels = 12, .state_width = 37, .delta_rule = true, .reverse = true } };
    const st = try ptx.emitCodegen(gpa, scan, target);
    defer gpa.free(st);
    try contains(st, ".reg .f32 %acc<2>;");
    try contains(st, "sub.u32 %r4, 4, %r3;");
    try contains(st, "SCAN_PREDICT_TAIL:");
    try contains(st, "SCAN_DELTA_TAIL:");
    try contains(st, "shfl.sync.bfly.b32");
    try omits(st, "bar.sync");
    const had: ptx.CodegenSpec = .{ .orth_transform = .{ .kind = .had128, .rows = 5 } };
    const ht = try ptx.emitCodegen(gpa, had, target);
    defer gpa.free(ht);
    try std.testing.expectEqual(@as(usize, 20), std.mem.count(u8, ht, "shfl.sync.bfly.b32"));
    try contains(ht, "sub.rn.f32 %f0, %acc1, %acc3;");
    try omits(ht, "bar.sync");
}

test "grouped transposed conv branches over nonaligned taps on every axis and binds epilogue" {
    const spec: ptx.CodegenSpec = .{ .conv_nd = .{
        .attr = .{ .spatial_rank = 3, .groups = 2, .transposed = true, .strides = .{ 2, 3, 2 } },
        .in_c = 4,
        .out_c = 6,
        .input = .{ 3, 4, 5 },
        .kernel = .{ 2, 2, 2 },
        .epilogue = try pipelineEpilogue(),
    } };
    const launch = try ptx.describeCodegen(spec, target);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 4, 5 }, launch.parameterSlots());
    const text = try ptx.emitCodegen(gpa, spec, target);
    defer gpa.free(text);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, text, "setp.lt.s32 %p0, %r6, 0;"));
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, text, "setp.ne.u32 %p0, %r11, 0;"));
    try contains(text, "mad.wide.u32 %a, %r4, 4, %buf4;");
    try contains(text, "mad.wide.u32 %a, %r0, 4, %buf5;");
}

test "FFT launches frame or batch work and inverse owns overlap-add output" {
    var fft: shared.Fft = .{ .attr = .{ .fft_len = 16, .hop_length = 4, .window = .hann }, .batch = 3, .frames = 17 };
    const fwd = try ptx.describeCodegen(.{ .fft = fft }, target);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1 }, fwd.parameterSlots());
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, fwd.dispatch.groups);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, fwd.dispatch.local);
    const forward = try ptx.emitCodegen(gpa, .{ .fft = fft }, target);
    defer gpa.free(forward);
    try contains(forward, ".local .align 8 .b8 fft_data[128];");
    try contains(forward, "brev.b32");
    try contains(forward, "@%p0 bra FFT_STAGE;");
    try omits(forward, "FFT_JOIN:");
    try omits(forward, "IFFT_ZERO:");

    fft.attr.inverse = true;
    const inv = try ptx.describeCodegen(.{ .fft = fft }, target);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, inv.dispatch.groups);
    const inverse = try ptx.emitCodegen(gpa, .{ .fft = fft }, target);
    defer gpa.free(inverse);
    try contains(inverse, "@%p1 neg.f32 %f1, %f1;");
    try contains(inverse, "IFFT_ZERO:");
    try contains(inverse, "IFFT_ADD:");
    try contains(inverse, "IFFT_NORM_TAP:");
    try omits(inverse, "atom.");

    fft.attr.fft_len = 1;
    const singleton = try ptx.emitCodegen(gpa, .{ .fft = fft }, target);
    defer gpa.free(singleton);
    try omits(singleton, "FFT_STAGE:");
    try omits(singleton, "sin.approx");
}

test "400-point FFT joins 25 radix-2 blocks in both directions" {
    var fft: shared.Fft = .{ .attr = .{ .fft_len = 400, .hop_length = 160, .window = .hann }, .batch = 2, .frames = 3 };
    for ([_]bool{ false, true }) |inverse| {
        fft.attr.inverse = inverse;
        const source = try ptx.emitCodegen(gpa, .{ .fft = fft }, target);
        defer gpa.free(source);
        try contains(source, ".local .align 8 .b8 fft_data[3200];");
        try contains(source, "div.u32 %r7, %r6, 25;\n    brev.b32 %r7, %r7;\n    shr.u32 %r7, %r7, 28;");
        try contains(source, "rem.u32 %r8, %r6, 25;\n    mad.lo.u32 %r7, %r8, 16, %r7;");
        try contains(source, "setp.lt.u32 %p0, %r6, 200;\n    @%p0 bra FFT_BUTTERFLY;");
        try contains(source, "setp.le.u32 %p0, %r11, 16;\n    @%p0 bra FFT_STAGE;");
        try contains(source, "and.b32 %r8, %r6, 15;\n    mov.u32 %r7, 0;\nFFT_JOIN:");
        try contains(source, "mul.lo.u32 %r9, %r7, %r6;\n    rem.u32 %r9, %r9, 400;");
        try contains(source, "setp.lt.u32 %p0, %r7, 25;\n    @%p0 bra FFT_JOIN;");
        if (inverse) {
            try contains(source, "setp.eq.u32 %p2, %r6, 0;\n    setp.eq.or.u32 %p2, %r6, 200, %p2;\n    @%p2 mov.f32 %f1, 0f00000000;");
            try contains(source, "IFFT_ADD:\n    mov.f32 %f0, 0f00000000;\n    and.b32 %r8, %r6, 15;");
            try omits(source, "add.rn.f32 %f1, %f1, %f5;");
        } else {
            try contains(source, "FFT_STORE:\n    mov.f32 %f0, 0f00000000;\n    mov.f32 %f1, 0f00000000;\n    and.b32 %r8, %r6, 15;");
            try contains(source, "add.rn.f32 %f1, %f1, %f5;");
        }
    }
}

test "scatter add uses ordered scalar gather and loop region packs only binary invariants" {
    const scatter: ptx.CodegenSpec = .{ .scatter_add = .{ .outer = 2, .width = 13, .inner = 3, .updates = 9 } };
    const launch = try ptx.describeCodegen(scatter, target);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3 }, launch.parameterSlots());
    const st = try ptx.emitCodegen(gpa, scatter, target);
    defer gpa.free(st);
    try contains(st, "ld.global.s32");
    try contains(st, "@%p0 add.s32 %r9, %r9, 13;");
    try contains(st, "add.rn.f32 %f0, %f0, %f1;");
    try contains(st, "@%p0 bra SCATTER_ADD_UPDATE;");
    try omits(st, "atom.");
    try omits(st, "fma.");

    var loop: shared.LoopRegion = .{ .width = 13, .trips = 7, .step_count = 3 };
    loop.steps[0..3].* = .{ .{ .binary = .sub }, .{ .unary = .neg }, .{ .binary = .div } };
    const lt = try ptx.emitCodegen(gpa, .{ .loop_region = loop }, target);
    defer gpa.free(lt);
    try omits(lt, ".align 4 p3");
    try contains(lt, "add.u32 %r4, %r0, 0;");
    try contains(lt, "add.u32 %r4, %r0, 13;");
    try contains(lt, "@%p0 bra LOOP_REGION_BODY;");
    loop.trips = 0;
    const empty = try ptx.emitCodegen(gpa, .{ .loop_region = loop }, target);
    defer gpa.free(empty);
    try contains(empty, ".align 4 p2");
    try omits(empty, "LOOP_REGION_BODY:");
    try omits(empty, "4, %buf2;");
}

test "upsample distinguishes exact nearest ties and emits eight linear corners in 3D" {
    var upsample: shared.UpsampleNd = .{
        .attr = .{ .kind = .upsample_nearest, .coordinate_mode = .half_pixel, .nearest_mode = .round_prefer_floor },
        .spatial_rank = 3,
        .planes = 2,
        .input = .{ 2, 4, 7 },
        .output = .{ 3, 7, 11 },
    };
    const floor = try ptx.emitCodegen(gpa, .{ .upsample_nd = upsample }, target);
    defer gpa.free(floor);
    try contains(floor, "mul.lo.u32 %r5, %r5, 2;\n    max.u32 %r5, %r5, 3;\n    sub.u32 %r5, %r5, 3;");
    try contains(floor, "div.u32 %r10, %r5, 6;\n    rem.u32 %r5, %r5, 6;\n    sub.u32 %r6, 6, %r5;");
    try contains(floor, "setp.gt.u32 %p0, %r5, %r6;");
    try contains(floor, "@%p0 add.u32 %r10, %r10, 1;\n    min.u32 %r10, %r10, 1;");
    try omits(floor, "div.u64");
    try omits(floor, "cvt.rn.f32");
    upsample.attr.nearest_mode = .round_prefer_ceil;
    const ceil = try ptx.emitCodegen(gpa, .{ .upsample_nd = upsample }, target);
    defer gpa.free(ceil);
    try contains(ceil, "setp.ge.u32 %p0, %r5, %r6;");
    upsample.attr.kind = .upsample_linear;
    const linear = try ptx.emitCodegen(gpa, .{ .upsample_nd = upsample }, target);
    defer gpa.free(linear);
    try std.testing.expectEqual(@as(usize, 8), std.mem.count(u8, linear, "ld.global.f32"));
}

test "unsupported or malformed shared contracts do not produce PTX or dispatch" {
    var ep: shared.EpilogueChain = .{};
    try ep.append(.{ .add_bias = shared.ir.invalid_id });
    const cases = [_]struct { spec: ptx.CodegenSpec, err: ptx.Error }{
        .{ .spec = .{ .matmul_tiled = .{ .codec_id = .gguf_q4_k, .m = 3, .k = 257, .n = 7 } }, .err = error.InvalidShape },
        .{ .spec = .{ .matvec_quant = .{ .codec_id = .gguf_q6_k, .k = 256, .n = 7 } }, .err = error.UnsupportedCodec },
        .{ .spec = .{ .elementwise = .{ .count = 5, .op = .{ .binary = .pow } } }, .err = error.UnsupportedKernel },
        .{ .spec = .{ .elementwise = .{ .count = 5, .op = .{ .unary = .neg }, .epilogue = ep } }, .err = error.InvalidEpilogue },
        .{ .spec = .{ .orth_transform = .{ .kind = .none, .rows = 11 } }, .err = error.InvalidShape },
        .{ .spec = .{ .reduce_norm = .{ .kind = .max_pool2d, .width = 4, .pool = .{ .in_h = 2, .in_w = 2, .kh = 2, .kw = 2 } } }, .err = error.UnsupportedKernel },
        .{ .spec = .{ .sdpa_decode = .{ .head_dim = 16, .q_heads = 4, .kv_heads = 2, .tokens = 5, .position_slot = true, .runtime_visible = true } }, .err = error.InvalidShape },
        .{ .spec = .{ .conv_nd = .{ .attr = .{ .transposed = true, .output_padding = .{ 1, 0, 0 } }, .in_c = 1, .out_c = 1, .input = @splat(1), .kernel = @splat(1) } }, .err = error.InvalidShape },
        .{ .spec = .{ .fft = .{ .attr = .{ .fft_len = 3 } } }, .err = error.InvalidShape },
        .{ .spec = .{ .scatter_add = .{ .width = 1 << 31, .updates = 1 } }, .err = error.InvalidShape },
        .{ .spec = .{ .loop_region = .{ .width = 1, .trips = 1, .step_count = 0 } }, .err = error.InvalidShape },
        .{ .spec = .{ .upsample_nd = .{ .attr = .{ .kind = .upsample_linear }, .spatial_rank = 1, .planes = 1, .input = @splat(1), .output = @splat(1) } }, .err = error.InvalidShape },
        .{ .spec = .{ .upsample_nd = .{ .attr = .{ .kind = .upsample_nearest }, .spatial_rank = 2, .planes = 1, .input = .{ 32768, 1, 1 }, .output = .{ 32768, 1, 1 } } }, .err = error.InvalidShape },
    };
    for (cases) |item| {
        try std.testing.expectError(item.err, ptx.describeCodegen(item.spec, target));
        try std.testing.expectError(item.err, ptx.emitCodegen(gpa, item.spec, target));
    }
}

test "source ownership is leak-free on allocation failure" {
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn emitWithAllocator(a: std.mem.Allocator) !void {
            const bytes = try ptx.emitCodegen(a, .{ .matmul_tiled = .{
                .codec_id = .exl3_mul1_r7,
                .m = 5,
                .k = 32,
                .n = 32,
                .epilogue = try pipelineEpilogue(),
            } }, target);
            defer a.free(bytes);
            try contains(bytes, "TRELLIS_MIX:");
        }
    }.emitWithAllocator, .{});
}
