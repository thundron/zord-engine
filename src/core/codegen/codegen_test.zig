//! Standalone suite (from the worktree root):
//! zig test --dep zord_core -Mroot=src/core/codegen/codegen_test.zig -Mzord_core=src/v2_root.zig
const std = @import("std");
const builtin = @import("builtin");
const metal = @import("msl.zig");
const cpu = @import("cpu_simd.zig");
const spirv = @import("spirv.zig");
const ir = metal.ir;
const Spec = metal.KernelSpec;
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

fn runValidator(argv: []const []const u8, bytes: []const u8) !void {
    const io = std.testing.io;
    var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .pipe, .stdout = .ignore, .stderr = .inherit });
    defer child.kill(io);
    const input = child.stdin.?;
    const written = input.writeStreamingAll(io, bytes);
    input.close(io);
    child.stdin = null;
    const term = try child.wait(io);
    if (!term.success()) {
        std.debug.print("{s} failed: {f}\n", .{ argv[0], term });
        return error.ValidatorFailed;
    }
    try written;
}

const conv_shape: metal.Conv2d = .{ .in_c = 4, .out_c = 6, .in_h = 4, .in_w = 11, .kh = 3, .kw = 8, .stride = .{ 2, 1 }, .pad = .{ 1, 2 }, .groups = 2, .batch = 2 };
const pool_shape: metal.Pool2d = .{ .in_h = 4, .in_w = 11, .kh = 2, .kw = 9, .stride = .{ 1, 2 }, .pad = .{ 1, 2 } };

fn validationSuite(validate: fn (Spec) anyerror!void) !void {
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
}

test "all Metal template variants compile as MSL 3.1 with -Werror" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    try validationSuite(struct {
        fn validate(spec: Spec) !void {
            const source = try metal.emit(gpa, spec);
            defer gpa.free(source);
            runValidator(&.{ "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-Werror", "-x", "metal", "-", "-o", "/dev/null" }, source) catch |err| {
                std.debug.print("Metal template {s}:\n{s}\n", .{ @tagName(spec), source });
                return err;
            };
        }
    }.validate);
}

test "all SPIR-V template variants validate as Vulkan 1.1" {
    try validationSuite(struct {
        fn validate(spec: Spec) !void {
            const words = try spirv.emit(gpa, spec);
            defer gpa.free(words);
            try std.testing.expectEqual(@as(u32, 0x00010300), words[1]);
            if (builtin.cpu.arch.endian() == .big) for (words) |*w| {
                w.* = @byteSwap(w.*);
            };
            runValidator(&.{ "spirv-val", "--target-env", "vulkan1.1", "-" }, std.mem.sliceAsBytes(words)) catch |err| {
                std.debug.print("SPIR-V template {s}\n", .{@tagName(spec)});
                return err;
            };
        }
    }.validate);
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
// APIs with a runtime spec; the platform test runner is not linked in:
// zig build-obj -target aarch64-freestanding -O ReleaseFast -fcompiler-rt \
//   --dep zord_core -Mroot=src/core/codegen/codegen_test.zig -Mzord_core=src/v2_root.zig
comptime {
    if (!builtin.is_test and builtin.os.tag == .freestanding)
        @export(&freestandingCheck, .{ .name = "zord_codegen_freestanding_check" });
}

fn freestandingCheck(spec: *const Spec, b: *const cpu.Buffers, storage: [*]u8, len: usize) callconv(.c) usize {
    var scratch: std.heap.FixedBufferAllocator = .init(storage[0..len]);
    const allocator = scratch.allocator();
    const source = metal.emit(allocator, spec.*) catch return 0;
    const words = spirv.emit(allocator, spec.*) catch return 0;
    cpu.run(spec.*, b.*) catch return 0;
    return source.len + words.len;
}
