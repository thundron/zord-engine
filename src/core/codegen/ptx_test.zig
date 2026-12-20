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
    .exl3_mul1_r7, .exl3_mul1_r8, .exl3_mul1_r10, .exl3_mul1_r12,
};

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
    try std.testing.expectEqual(@as(usize, 198), n);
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
