const std = @import("std");
const v2 = @import("v2");
const t = std.testing;
const ir = v2.ir;
const hal = v2.device;

fn testSource(format: v2.source.Format) v2.source.Source {
    return .{ .arena = .init(t.allocator), .graph = .init(t.allocator), .format = format };
}

fn tensor(g: *ir.Graph, kind: ir.ValueKind, dtype: ir.DType, dims: []const u64) !ir.ValueId {
    return g.addValue(.{ .id = undefined, .shape = .fromStatic(dims), .kind = kind, .dtype = dtype });
}

fn sequenceTensor(g: *ir.Graph, kind: ir.ValueKind, dtype: ir.DType, dims: []const u64, axis: usize) !ir.ValueId {
    var s = ir.Shape.fromStatic(dims);
    s.dims[axis] = .{ .symbolic = 0 };
    return g.addValue(.{ .id = undefined, .shape = s, .kind = kind, .dtype = dtype });
}

fn checkStructuralState(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const caps = try dev.queryCaps();
    var source = testSource(.safetensors);
    defer source.deinit();
    const g = &source.graph;
    const token = try sequenceTensor(g, .input, .u32, &.{1}, 0);
    const pos = try sequenceTensor(g, .input, .u32, &.{1}, 0);
    const embed = try tensor(g, .constant, .f32, &.{ 4, 4 });
    const conv_weight = try tensor(g, .constant, .f32, &.{ 4, 1, 3 });
    const meta = try tensor(g, .constant, .f32, &.{ 4, 2 });
    const bc = try tensor(g, .constant, .f32, &.{ 4, 1, 2 });
    const d = try tensor(g, .constant, .f32, &.{2});
    const x = try sequenceTensor(g, .activation, .f32, &.{ 1, 4 }, 0);
    const xt = try sequenceTensor(g, .activation, .f32, &.{ 4, 1 }, 1);
    const xc = try sequenceTensor(g, .activation, .f32, &.{ 1, 4, 1 }, 2);
    const conv = try sequenceTensor(g, .activation, .f32, &.{ 1, 4, 1 }, 2);
    const flat = try sequenceTensor(g, .activation, .f32, &.{ 4, 1 }, 1);
    const xt2 = try sequenceTensor(g, .activation, .f32, &.{ 1, 4 }, 0);
    const scan_in = try sequenceTensor(g, .activation, .f32, &.{ 1, 2, 2 }, 0);
    const tm = try sequenceTensor(g, .activation, .f32, &.{ 1, 2 }, 0);
    const tb = try sequenceTensor(g, .activation, .f32, &.{ 1, 1, 2 }, 0);
    const y = try sequenceTensor(g, .activation, .f32, &.{ 1, 2, 2 }, 0);
    const heads = try sequenceTensor(g, .activation, .f32, &.{ 2, 1, 2 }, 1);
    const ctx = try sequenceTensor(g, .activation, .f32, &.{ 2, 1, 2 }, 1);
    const ctx_t = try sequenceTensor(g, .activation, .f32, &.{ 1, 2, 2 }, 0);
    const logits = try sequenceTensor(g, .activation, .f32, &.{ 1, 4 }, 0);
    const transpose: ir.Op = .{ .pad_slice_reshape = .{ .kind = .transpose, .perm = .{ 1, 0, 2, 3, 4, 5 } } };
    const reshape: ir.Op = .{ .pad_slice_reshape = .{ .kind = .reshape } };
    _ = try g.addNode(.{ .gather = .{} }, &.{ embed, token }, x);
    _ = try g.addNode(transpose, &.{x}, xt);
    _ = try g.addNode(reshape, &.{xt}, xc);
    _ = try g.addNode(.{ .conv_nd = .{ .spatial_rank = 1, .groups = 4, .dilations = .{ 2, 1, 1 }, .pads = .{ 4, 0, 0, 0, 0, 0 } } }, &.{ xc, conv_weight }, conv);
    _ = try g.addNode(reshape, &.{conv}, flat);
    _ = try g.addNode(transpose, &.{flat}, xt2);
    _ = try g.addNode(reshape, &.{xt2}, scan_in);
    _ = try g.addNode(.{ .gather = .{} }, &.{ meta, token }, tm);
    _ = try g.addNode(.{ .gather = .{} }, &.{ bc, token }, tb);
    _ = try g.addNode(.{ .scan_linear = .{ .axis = 0 } }, &.{ scan_in, tm, tm, tb, tb, d }, y);
    _ = try g.addNode(transpose, &.{y}, heads);
    _ = try g.addNode(.{ .sdpa = .{ .kv_heads = 2 } }, &.{ heads, heads, heads }, ctx);
    _ = try g.addNode(transpose, &.{ctx}, ctx_t);
    _ = try g.addNode(reshape, &.{ctx_t}, logits);
    try g.graph_inputs.appendSlice(a, &.{ token, pos });
    try g.graph_outputs.append(a, logits);
    const bindings = try source.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(bindings, .none);
    bindings[embed] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, -2, 3, -4, 4, 3, 2, 1, -1, 2, -3, 4, 2, 4, 1, 3 }) };
    bindings[conv_weight] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 0.1, 0.2, 0.3, 0.2, -0.5, 0.1, -0.6, 0.2, 0.7, 0.1, 0.2, 0.4 }) };
    bindings[meta] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 0.5, 0.6, 0.6, 0.7, 0.2, 0.3, 0.7, 0.8 }) };
    bindings[bc] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, 0.2, -0.6, 0.4, 0.7, 0.1, -0.5, 0.3 }) };
    bindings[d] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 0.1, 0.4 }) };
    source.bindings = bindings;
    const ids = [_]u32{ 1, 0, 2, 3, 0, 2 };
    const positions = [_]u32{ 0, 1, 2, 3, 4, 5 };
    var replay_program = try v2.compiler.compile(a, g, caps, .{ .context = ids.len, .sequence = ids.len });
    defer replay_program.deinit();
    var replay = try v2.runtime.Session.init(a, dev, &replay_program, &source, .{});
    defer replay.deinit();
    try replay.upload(token, std.mem.asBytes(&ids));
    try replay.upload(pos, std.mem.asBytes(&positions));
    _ = try replay.step();
    var expected: [ids.len][4]f32 = undefined;
    try replay.download(logits, std.mem.asBytes(&expected));
    var program = try v2.compiler.compile(a, g, caps, .{ .context = ids.len, .sequence = 1, .incremental = true });
    defer program.deinit();
    var commits: usize = 0;
    for (program.rewritten.graph.nodes.items) |node| commits += @intFromBool(node.op == .state_write);
    try t.expectEqual(4, commits); // convolution, diagonal SSM, K and V
    var session = try v2.runtime.Session.init(a, dev, &program, &source, .{
        .sequence_inputs = .{ .token = token, .position = pos, .logits = logits, .vocab = 4 },
        .greedy = true,
        .prefill_chunk = 2,
    });
    defer session.deinit();
    try t.expectError(error.NoResult, session.greedyToken());
    for ([_]usize{ 1, 4, 6, 2 }) |prefill_len| {
        session.reset();
        try t.expectError(error.TokenOutOfRange, session.prefill(&.{ 1, 4 }));
        _ = try session.prefill(ids[0..prefill_len]);
        for (prefill_len - 1..ids.len) |i| {
            if (i >= prefill_len) {
                try session.upload(token, std.mem.asBytes(&ids[i]));
                try t.expectError(error.NonSequentialPosition, session.upload(pos, std.mem.asBytes(&positions[0])));
                try session.upload(pos, std.mem.asBytes(&positions[i]));
                _ = try session.step();
            }
            var actual: [4]f32 = undefined;
            try session.download(logits, std.mem.asBytes(&actual));
            var best: u32 = 0;
            for (expected[i], actual, 0..) |xv, yv, j| {
                try t.expectApproxEqAbs(xv, yv, 3e-6);
                if (xv > expected[i][best]) best = @intCast(j);
            }
            try t.expectEqual(best, try session.greedyToken());
        }
        try t.expectError(error.ContextExceeded, session.prefill(&.{1}));
    }
}

test "structural incremental convolution, SSM and KV retain only causal state on CPU" {
    try checkStructuralState(.cpu);
}

test "structural incremental convolution, SSM and KV match replay on Metal" {
    try checkStructuralState(.metal);
}

test "structural incremental convolution, SSM and KV match replay on Vulkan" {
    try checkStructuralState(.vulkan);
}

fn checkHpleHistory(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const row_bytes = 50;
    const rows = 7;
    const offset = 64;
    var image: [offset + rows * row_bytes]u8 = @splat(0xff);
    for (0..rows) |row| {
        const scale: f16 = @floatFromInt(row + 1);
        std.mem.writeInt(u16, image[offset + row * row_bytes + 48 ..][0..2], @bitCast(scale), .little);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = "table.hple", .data = &image });
    var path: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPathFile(t.io, "table.hple", &path);
    var source = testSource(.safetensors);
    defer source.deinit();
    source.paths = &.{path[0..path_len]};
    const g = &source.graph;
    const ids = try sequenceTensor(g, .input, .u32, &.{1}, 0);
    const table = try g.addValue(.{
        .id = undefined,
        .kind = .weight,
        .dtype = .packed_quant,
        .codec_id = @backingInt(v2.quant_codec.CodecId.hple_3b),
        .shape = .fromStatic(&.{ rows, 128 }),
        .storage_bytes = rows * row_bytes,
    });
    const multipliers = try tensor(g, .constant, .u8, &.{ 3, 8 });
    const offsets = try tensor(g, .constant, .u8, &.{ 2, 8 });
    const moduli = try tensor(g, .constant, .u8, &.{ 2, 8 });
    const eos = try tensor(g, .constant, .u32, &.{});
    const out = try sequenceTensor(g, .activation, .f32, &.{ 1, 256 }, 0);
    const pos = try sequenceTensor(g, .input, .u32, &.{1}, 0);
    try g.graph_inputs.appendSlice(a, &.{ ids, pos });
    try g.graph_outputs.append(a, out);
    _ = try g.addNode(.{ .gather = .{} }, &.{ table, ids, multipliers, offsets, moduli, eos }, out);
    source.bindings = &.{
        .none,
        .{ .file_range = .{ .shard = 0, .offset = offset, .bytes = rows * row_bytes } },
        .{ .inline_bytes = std.mem.sliceAsBytes(&[_]i64{ 0x7ffffffffffffff9, -0x7fffffffffffffd9, 0x52dce7aaff307654 }) },
        .{ .inline_bytes = std.mem.sliceAsBytes(&[_]i64{ 0, 0 }) },
        .{ .inline_bytes = std.mem.sliceAsBytes(&[_]i64{ rows, rows }) },
        .{ .inline_bytes = std.mem.asBytes(&@as(u32, 3)) },
        .none,
        .none,
    };
    const cpu = try v2.runtime.openDevice(a, .cpu);
    defer cpu.deinit();
    const device = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer device.deinit();
    const capabilities = try device.queryCaps();
    const tokens = [_]u32{ 2, 3, 1, 2 };
    const indices = [4][2]usize{ .{ 6, 1 }, .{ 1, 2 }, .{ 3, 5 }, .{ 0, 3 } };
    var full = try v2.compiler.compile(a, g, try cpu.queryCaps(), .{ .context = 4, .sequence = 4 });
    defer full.deinit();
    var reference = try v2.runtime.Session.init(a, cpu, &full, &source, .{});
    defer reference.deinit();
    const positions = [_]u32{ 0, 1, 2, 3 };
    try reference.upload(ids, std.mem.asBytes(&tokens));
    try reference.upload(pos, std.mem.asBytes(&positions));
    _ = try reference.step();
    var expected: [4][256]f32 = undefined;
    try reference.download(out, std.mem.asBytes(&expected));
    for (expected, indices) |row, pair| for (pair, 0..) |index, head| {
        const v = row[head * 128 ..][0..128];
        try t.expectApproxEqAbs(2.1519 * @sqrt(@as(f32, 128)) * @as(f32, @floatFromInt(index + 1)), v[0], 2e-5);
        for (v[1..]) |x| try t.expectEqual(0, x);
    };
    var incremental = try v2.compiler.compile(a, g, capabilities, .{ .context = 4, .sequence = 1, .incremental = true });
    defer incremental.deinit();
    var session = try v2.runtime.Session.init(a, device, &incremental, &source, .{
        .sequence_inputs = .{ .token = ids, .position = pos, .logits = out, .vocab = 256 },
        .greedy = true,
        .prefill_chunk = if (backend == .cpu) 0 else 2,
    });
    defer session.deinit();
    try t.expectEqual(@as(usize, if (backend == .cpu) 0 else 1), session.device_gathers.items.len);
    try t.expectEqual(@as(usize, if (backend == .cpu) 1 else 0), session.mapped_gathers.items.len);
    _ = try session.prefill(tokens[0..2]);
    var observed: [256]f32 = undefined;
    for (1..4) |i| {
        if (i >= 2) {
            try session.upload(ids, std.mem.asBytes(&tokens[i]));
            try session.upload(pos, std.mem.asBytes(&positions[i]));
            _ = try session.step();
        }
        try session.download(out, std.mem.asBytes(&observed));
        try t.expectEqualSlices(f32, &expected[i], &observed);
    }
    session.reset();
    _ = try session.prefill(tokens[0..1]);
    try session.download(out, std.mem.asBytes(&observed));
    try t.expectEqualSlices(f32, &expected[0], &observed);
    session.reset();
    _ = try session.prefill(&tokens);
    try session.download(out, std.mem.asBytes(&observed));
    try t.expectEqualSlices(f32, &expected[3], &observed);
}

test "mapped HPLE gather preserves EOS-bounded history without uploading the table" {
    try checkHpleHistory(.cpu);
}

test "Metal keeps HPLE lookup and history inside the prepared graph" {
    try checkHpleHistory(.metal);
}

test "Vulkan keeps HPLE lookup and history inside the prepared graph" {
    try checkHpleHistory(.vulkan);
}

fn checkLosslessProjection(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const caps = try dev.queryCaps();
    for ([_]usize{ 1, 8 }) |m| {
        var source = testSource(.safetensors);
        defer source.deinit();
        const g = &source.graph;
        const x = try tensor(g, .input, .f32, &.{ m, 128 });
        const w = try tensor(g, .weight, .bf16, &.{ 16, 128 });
        const y = try tensor(g, .activation, .f32, &.{ m, 16 });
        try g.graph_inputs.append(a, x);
        try g.graph_outputs.append(a, y);
        _ = try g.addNode(.{ .matmul = .{} }, &.{ x, w }, y);
        var weights: [16 * 128]u16 = undefined;
        for (&weights, 0..) |*val, i| {
            // Include exponent escapes and a raw block, not just compressible weights.
            const exponent: u16 = if (i < 32) @intCast(115 + i) else @intCast(if (i % 31 == 0) 111 else 121 + i % 7);
            val.* = (@as(u16, @intCast(i & 1)) << 15) | (exponent << 7) | @as(u16, @intCast(i % 64));
        }
        source.bindings = &.{ .none, .{ .inline_bytes = std.mem.sliceAsBytes(&weights) }, .none };
        var input: [8 * 128]f32 = undefined;
        for (input[0 .. m * 128], 0..) |*val, i| val.* = @as(f32, @floatFromInt(i % 17)) / 16;
        var outputs: [2][8 * 16]f32 = undefined;
        for ([_]bool{ false, true }, &outputs) |compress, *output| {
            var program = try v2.compiler.compile(a, g, caps, .{ .compress_bf16 = compress });
            defer program.deinit();
            const layout = program.weight_layouts[program.rewritten.value_map[w]];
            try t.expectEqual(if (compress) std.meta.Tag(v2.compiler.WeightLayout).lbf11 else .native, std.meta.activeTag(layout));
            var session = try v2.runtime.Session.init(a, dev, &program, &source, .{});
            defer session.deinit();
            try session.upload(x, std.mem.sliceAsBytes(input[0 .. m * 128]));
            _ = try session.step();
            try session.download(y, std.mem.sliceAsBytes(output[0 .. m * 16]));
        }
        // Storage is exact; dense and packed kernels may sum in different
        // orders, particularly for nearly cancelling GEMV rows.
        for (outputs[0][0 .. m * 16], outputs[1][0 .. m * 16]) |want, got| try t.expectApproxEqAbs(want, got, 4e-6 * @max(1, @abs(want)));
    }
}

test "lossless BF16 projection storage agrees with native Metal GEMV and GEMM" {
    try checkLosslessProjection(.metal);
}

test "lossless BF16 projection storage agrees with native Vulkan GEMV and GEMM" {
    try checkLosslessProjection(.vulkan);
}

fn checkWideArgmax(backend: v2.runtime.Backend) !void {
    const dev = v2.runtime.openDevice(t.allocator, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const width = 4103;
    const msl = @import("core/codegen/msl.zig");
    const kernel = try @import("v2_tune.zig").compileKernel(t.allocator, dev, try dev.queryCaps(), .{ .reduce_norm = msl.Reduce{ .kind = .argmax, .width = width, .rows = 3 } });
    defer dev.destroyKernel(kernel.id);
    var scores: [3][width]f32 = @splat(@splat(-std.math.inf(f32)));
    scores[0][31] = 4;
    scores[0][width - 1] = 4;
    scores[0][320] = std.math.nan(f32);
    scores[1] = @splat(std.math.nan(f32));
    scores[2][33] = std.math.inf(f32);
    scores[2][100] = std.math.inf(f32);
    const input = try dev.allocBuffer(@sizeOf(@TypeOf(scores)), .host_shared);
    defer dev.freeBuffer(input);
    const out = try dev.allocBuffer(3 * @sizeOf(u32), .host_shared);
    defer dev.freeBuffer(out);
    try dev.upload(input, 0, std.mem.asBytes(&scores));
    _ = try dev.submitBatch(&.{.{ .kernel = kernel.id, .buffers = &.{ out, input }, .launch = kernel.launch }});
    var result: [3]u32 = undefined;
    try dev.download(out, 0, std.mem.asBytes(&result));
    try t.expectEqualSlices(u32, &.{ 31, 0, 33 }, &result);
}

test "wide Metal argmax preserves first-index ties, including nonfinite inputs" {
    try checkWideArgmax(.metal);
}

test "wide Vulkan argmax preserves first-index ties, including nonfinite inputs" {
    try checkWideArgmax(.vulkan);
}

fn validateShader(argv: []const []const u8, bytes: []const u8) !void {
    var tool = std.process.spawn(t.io, .{ .argv = argv, .stdin = .pipe, .stdout = .ignore, .stderr = .inherit }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer tool.kill(t.io);
    const input = tool.stdin.?;
    const result = input.writeStreamingAll(t.io, bytes);
    input.close(t.io);
    tool.stdin = null;
    try t.expect((try tool.wait(t.io)).success());
    try result;
}

test "Wave 3 generated Metal and Vulkan kernels pass offline validation" {
    const a = t.allocator;
    const msl = @import("core/codegen/msl.zig");
    const spirv = @import("core/codegen/spirv.zig");
    const vk: []const []const u8 = &.{ "spirv-val", "--target-env", "vulkan1.1", "-" };
    const metal: []const []const u8 = &.{ "xcrun", "metal", "-Werror", "-x", "metal", "-c", "-o", "/dev/null", "-" };
    const is_mac = @import("builtin").os.tag == .macos;
    for ([_]msl.CodecId{ .hple_2b, .hple_2_5b, .hple_3b, .hple_4b }) |codec| {
        const p: msl.HpleLookup = .{ .width = 256, .order = 3, .codec = codec };
        const words = try spirv.emitHpleLookup(a, p);
        defer a.free(words);
        try validateShader(vk, std.mem.sliceAsBytes(words));
        if (is_mac) {
            const code = try msl.emitHpleLookup(a, p);
            defer a.free(code);
            try validateShader(metal, code);
        }
    }
    const norm: msl.WeightedRms = .{ .width = 127, .rows = 3, .gain_period = 127 };
    const rms_words = try spirv.emitWeightedRms(a, norm);
    defer a.free(rms_words);
    try validateShader(vk, std.mem.sliceAsBytes(rms_words));
    var expr: msl.Pointwise = .{ .count = 125, .inputs = 1, .len = 3 };
    expr.instructions[0..3].* = .{
        .{ .load = .{ .binding = 1, .map = .{ .period = 125, .repeat = 1 } } },
        .{ .unary = .{ .op = .sigmoid, .x = 0 } },
        .{ .cast = .{ .dtype = .bf16, .x = 1 } },
    };
    const pw_words = try spirv.emitPointwise(a, expr);
    defer a.free(pw_words);
    try validateShader(vk, std.mem.sliceAsBytes(pw_words));
    if (is_mac) {
        const rms_code = try msl.emitWeightedRms(a, norm);
        defer a.free(rms_code);
        try validateShader(metal, rms_code);
        const pw_code = try msl.emitPointwise(a, expr);
        defer a.free(pw_code);
        try validateShader(metal, pw_code);
    }
    const specs = [_]msl.CodegenSpec{
        .{ .orth_transform = .{ .kind = .had128, .rows = 3 } },
        .{ .reduce_norm = .{ .kind = .argmax, .width = 4103, .rows = 3 } },
        .{ .matvec_quant = .{ .codec_id = .exl3_mul1_r7, .k = 1040, .n = 32 } },
        .{ .grouped_matmul = .{ .n = 16, .k = 512, .tokens = 2, .experts = 3, .top_k = 2, .codec_id = .exl3_mul1_r12 } },
        .{ .grouped_matmul = .{ .n = 16, .k = 512, .tokens = 2, .experts = 3, .top_k = 2, .codec_id = .exl3_mul1_r5, .weighted_reduce = false } },
        .{ .matmul_tiled = .{ .m = 8, .k = 128, .n = 16, .codec_id = .lbf11, .use_mma = true } },
    };
    for (specs) |spec| {
        const words = try spirv.emitCodegen(a, spec);
        defer a.free(words);
        try validateShader(vk, std.mem.sliceAsBytes(words));
        if (is_mac) {
            const code = try msl.emitCodegen(a, spec);
            defer a.free(code);
            try validateShader(metal, code);
        }
    }
}

const dag_contract = @import("core/codegen/msl.zig").fused_dag;

fn sampleDag() dag_contract.Dag {
    var p: dag_contract.Dag = .{ .len = 8, .output_count = 2, .binding_count = 4, .outputs = .{ 7, 4, 0, 0 } };
    p.instructions[0..8].* = .{
        .{ .len = 10, .op = .{ .load = .{ .binding = 2, .dtype = .bf16 } } },
        .{ .len = 6, .op = .{ .slice = .{ .x = 0, .width = 5, .start = 1, .count = 3 } } },
        .{ .len = 6, .op = .{ .gather = .{ .x = 1, .indices = 3, .width = 3, .count = 3, .inner = 1, .signed = true } } },
        .{ .len = 12, .op = .{ .concat = .{ .x = 1, .y = 2, .left = 3, .right = 3 } } },
        .{ .len = 2, .op = .{ .reduce = .{ .x = 3, .width = 6, .inner = 1, .kind = .sum } } },
        .{ .len = 12, .op = .{ .broadcast = .{ .x = 4, .repeat = 6 } } },
        .{ .len = 12, .op = .{ .binary = .{ .op = .add, .x = 3, .y = 5 } } },
        .{ .len = 12, .op = .{ .cast = .{ .dtype = .f16, .x = 6 } } },
    };
    return p;
}

const dag_ids = [_]i32{ -1, 0, 9 };
const dag_expected = [_]f32{ 17, 18, 19, 19, 17, 15, 47, 48, 49, 49, 47, 40 };
const dag_sums = [_]f32{ 15, 40 };

fn dagInput(out: []u16, scale: f32) void {
    for (out, 1..) |*x, j| {
        const bits: u32 = @bitCast(scale * @as(f32, @floatFromInt(j)));
        x.* = @truncate(bits >> 16);
    }
}

test "fused DAG SIMD tail, fan-out and validation before writes" {
    const cpu = @import("core/codegen/cpu_simd.zig");
    var p = sampleDag();
    var out: [12]f32 = @splat(-1);
    var sums: [2]f32 = @splat(-1);
    var input: [10]u16 = undefined;
    var indices = dag_ids;
    dagInput(&input, 1);
    const buffers = [_][]u8{ std.mem.asBytes(&out), std.mem.asBytes(&sums), std.mem.asBytes(&input), std.mem.asBytes(&indices) };
    var bad = buffers;
    bad[2] = bad[2][0..18];
    try t.expectError(error.InvalidBufferSize, cpu.runDag(&p, &bad));
    try t.expectEqual(@as(f32, -1), out[0]);
    try cpu.runDag(&p, &buffers);
    try t.expectEqualSlices(f32, &dag_expected, &out);
    try t.expectEqualSlices(f32, &dag_sums, &sums);
    p.instructions[4].op.reduce.x = 4;
    try t.expectError(error.InvalidShape, cpu.runDag(&p, &buffers));
    p = sampleDag();
    p.instructions[1].op.slice.start = 3;
    try t.expectError(error.InvalidShape, p.layout());
}

test "compiler schedules two co-produced outputs before consumers, never across a fence" {
    const a = t.allocator;
    const dev = try v2.runtime.openDevice(a, .cpu);
    defer dev.deinit();
    const caps = try dev.queryCaps();
    for ([_]bool{ false, true }) |fenced| {
        var src = testSource(.zgraph);
        defer src.deinit();
        const g = &src.graph;
        const x = try tensor(g, .input, .f32, &.{4});
        const y = try tensor(g, .activation, .f32, &.{4});
        const z = try tensor(g, .activation, .f32, &.{4});
        const result = try tensor(g, .activation, .f32, &.{4});
        try g.graph_inputs.append(a, x);
        try g.graph_outputs.appendSlice(a, &.{ y, z, result });
        _ = try g.addNode(.{ .binary = .add }, &.{ x, x }, y);
        if (fenced) {
            const fence = try tensor(g, .activation, .f32, &.{});
            _ = try g.addNode(.{ .barrier_sync = .{} }, &.{}, fence);
        }
        _ = try g.addNode(.{ .binary = .mul }, &.{ x, x }, z);
        _ = try g.addNode(.{ .binary = .add }, &.{ y, z }, result);
        const bindings = try src.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
        @memset(bindings, .none);
        src.bindings = bindings;
        var program = try v2.compiler.compile(a, g, caps, .{});
        defer program.deinit();
        const yr = program.scratch.range(program.rewritten.value_map[y]).?;
        const zr = program.scratch.range(program.rewritten.value_map[z]).?;
        try t.expect(yr.offset + yr.bytes <= zr.offset or zr.offset + zr.bytes <= yr.offset);
        var session = try v2.runtime.Session.init(a, dev, &program, &src, .{ .budget_s = 0 });
        defer session.deinit();
        try t.expectEqual(@as(usize, if (fenced) 3 else 2), session.decodeDispatchCount());
        try session.upload(x, std.mem.asBytes(&[_]f32{ -2, -1, 0, 3 }));
        _ = try session.step();
        var out: [4]f32 = undefined;
        try session.download(result, std.mem.asBytes(&out));
        try t.expectEqualSlices(f32, &.{ 0, -1, 0, 15 }, &out);
    }
}

test "wide DAG schedules activation reads beyond the IR operand array" {
    const a = t.allocator;
    const dev = try v2.runtime.openDevice(a, .cpu);
    defer dev.deinit();
    var src = testSource(.zgraph);
    defer src.deinit();
    const g = &src.graph;
    var ids: [11]v2.ir.ValueId = undefined;
    for (&ids) |*id| {
        id.* = try tensor(g, .input, .f32, &.{4});
        try g.graph_inputs.append(a, id.*);
    }
    const w = try tensor(g, .weight, .f32, &.{ 4, 4 });
    const projected = try tensor(g, .activation, .f32, &.{4});
    const producer = try g.addNode(.{ .matmul = .{} }, &.{ ids[0], w }, projected);
    var sum = ids[1];
    for (ids[2..].* ++ .{projected}) |id| {
        const y = try tensor(g, .activation, .f32, &.{4});
        _ = try g.addNode(.{ .binary = .add }, &.{ sum, id }, y);
        sum = y;
    }
    try g.graph_outputs.appendSlice(a, &.{ sum, projected });
    const binds = try src.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(binds, .none);
    binds[w] = .{ .inline_bytes = std.mem.asBytes(&[_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 }) };
    src.bindings = binds;
    var program = try v2.compiler.compile(a, g, try dev.queryCaps(), .{});
    defer program.deinit();
    const producer_id = program.rewritten.node_map[producer];
    const root = for (program.kernels, 0..) |maybe, i| {
        const k = maybe orelse continue;
        if (k.expression != null and k.expression.? == .fused_dag) {
            try t.expectEqual(@as(u8, 12), k.count);
            try t.expectEqual(program.rewritten.value_map[projected], k.slots[11]);
            break i;
        }
    } else return error.MissingFusedDag;
    for (program.scratch.steps) |step| if (step.node == root) {
        try t.expect(std.mem.findScalar(v2.ir.NodeId, step.wait_for, producer_id) != null);
    };
    var session = try v2.runtime.Session.init(a, dev, &program, &src, .{ .budget_s = 0 });
    defer session.deinit();
    try t.expectEqual(@as(usize, 2), session.decodeDispatchCount());
    for (ids, 1..) |id, j| try session.upload(id, std.mem.asBytes(&@as([4]f32, @splat(@floatFromInt(j)))));
    _ = try session.step();
    var actual: [4]f32 = undefined;
    try session.download(sum, std.mem.asBytes(&actual));
    try t.expectEqualSlices(f32, &.{ 66, 66, 66, 66 }, &actual);
}

fn checkDagGpu(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const p = sampleDag();
    const batch: dag_contract.Batch = .{ .rows = 2, .strides = .{ 16, 8, 16, 0 } ++ @as([dag_contract.bindings - 4]u32, @splat(0)) };
    var input: [32]u16 = @splat(0);
    dagInput(input[0..10], 1);
    dagInput(input[16..26], 2);
    const sizes = [_]u64{ 128, 64, @sizeOf(@TypeOf(input)), @sizeOf(@TypeOf(dag_ids)) };
    var ids: [4]hal.BufferId = undefined;
    var count: usize = 0;
    defer for (ids[0..count]) |id| dev.freeBuffer(id);
    for (sizes, &ids) |size, *id| {
        id.* = try dev.allocBuffer(size, .host_shared);
        count += 1;
    }
    try dev.upload(ids[2], 0, std.mem.asBytes(&input));
    try dev.upload(ids[3], 0, std.mem.asBytes(&dag_ids));
    const k = try @import("v2_tune.zig").compileDag(a, dev, &p, batch);
    defer dev.destroyKernel(k.id);
    _ = try dev.submitBatch(&.{.{ .kernel = k.id, .buffers = &ids, .launch = k.launch }});
    for (0..2) |row| {
        var y: [12]f32 = undefined;
        var sums: [2]f32 = undefined;
        try dev.download(ids[0], row * 64, std.mem.asBytes(&y));
        try dev.download(ids[1], row * 32, std.mem.asBytes(&sums));
        const scale: f32 = @floatFromInt(row + 1);
        for (y, dag_expected) |value, want| try t.expectEqual(scale * want, value);
        for (sums, dag_sums) |value, want| try t.expectEqual(scale * want, value);
    }
}

test "Metal fused DAG evaluates two roots over strided rows" {
    try checkDagGpu(.metal);
}
test "Vulkan fused DAG evaluates two roots over strided rows" {
    try checkDagGpu(.vulkan);
}

test "fused DAG and batched trellis SPIR-V and MSL pass offline validation" {
    const a = t.allocator;
    const msl = @import("core/codegen/msl.zig");
    const spirv = @import("core/codegen/spirv.zig");
    const p = sampleDag();
    const batch: dag_contract.Batch = .{ .rows = 2, .strides = .{ 16, 8, 16, 0 } ++ @as([dag_contract.bindings - 4]u32, @splat(0)) };
    const words = try spirv.emitDagBatch(a, &p, batch);
    defer a.free(words);
    const vk: []const []const u8 = &.{ "spirv-val", "--target-env", "vulkan1.1", "-" };
    try validateShader(vk, std.mem.sliceAsBytes(words));
    for ([_]msl.CodecId{ .exl3_mul1_r3, .exl3_mul1_r8, .exl3_mul1_r12 }) |codec| {
        const w = try spirv.emit(a, .{ .matmul_tiled = .{ .m = 16, .k = 128, .n = 32, .codec_id = codec } });
        defer a.free(w);
        try validateShader(vk, std.mem.sliceAsBytes(w));
    }
    for ([_]u32{ 128, 512 }) |k| {
        const w = try spirv.emitTrellisShuffle(a, .{ .matmul_tiled = .{ .m = 16, .k = k, .n = 32, .codec_id = .exl3_mul1_r8 } });
        defer a.free(w);
        try validateShader(vk, std.mem.sliceAsBytes(w));
    }
    const had = try spirv.emitOrthShuffle(a, .{ .rows = 2, .kind = .had128 });
    defer a.free(had);
    try validateShader(vk, std.mem.sliceAsBytes(had));
    if (@import("builtin").os.tag == .macos) {
        const code = try msl.emitDagBatch(a, &p, batch);
        defer a.free(code);
        try validateShader(&.{ "xcrun", "metal", "-std=metal3.1", "-Werror", "-x", "metal", "-c", "-o", "/dev/null", "-" }, code);
    }
}

fn checkForward(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const capabilities = try dev.queryCaps();
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const x = try tensor(g, .input, .f32, &.{4});
    const w0 = try tensor(g, .weight, .f32, &.{ 2, 4 });
    const w1 = try tensor(g, .weight, .f32, &.{ 2, 4 });
    const y0 = try tensor(g, .activation, .f32, &.{2});
    const y1 = try tensor(g, .activation, .f32, &.{2});
    const sum = try tensor(g, .activation, .f32, &.{2});
    const result = try tensor(g, .activation, .f32, &.{2});
    try g.graph_inputs.append(a, x);
    try g.graph_outputs.append(a, result);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, w0 }, y0);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, w1 }, y1);
    _ = try g.addNode(.{ .binary = .add }, &.{ y0, y1 }, sum);
    _ = try g.addNode(.{ .unary = .relu }, &.{sum}, result);
    const values0 = [_]f32{ 1, 2, 0, 0, -4, 0, 0, 0 };
    const values1 = [_]f32{ 0, 0, 3, 0, 0, -1, 0, 0 };
    var bindings: [7]v2.source.Binding = @splat(.none);
    bindings[w0] = .{ .inline_bytes = std.mem.sliceAsBytes(&values0) };
    bindings[w1] = .{ .inline_bytes = std.mem.sliceAsBytes(&values1) };
    s.bindings = &bindings;
    var p = try v2.compiler.compile(a, g, capabilities, .{});
    defer p.deinit();
    // Both contractions offer the same Add/Relu chain; exactly one owns it.
    try t.expectEqual(2, p.rewritten.graph.nodes.items.len);
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    var out: [2]f32 = undefined;
    try t.expectError(error.NoResult, session.download(result, std.mem.asBytes(&out)));
    try t.expectError(error.MissingInput, session.step());
    const in = [_]f32{ 1, 2, 3, 4 };
    try session.upload(x, std.mem.asBytes(&in));
    const timing = try session.step();
    if (backend != .cpu) try t.expect(timing.gpu_ns > 0);
    try session.download(result, std.mem.asBytes(&out));
    try t.expectEqualSlices(f32, &.{ 14, 0 }, &out);
}

fn checkSpecializedSequence(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    var s = testSource(.safetensors);
    defer s.deinit();
    const g = &s.graph;
    const codec = @import("core/codegen/msl.zig").CodecId;
    const x = try tensor(g, .input, .f32, &.{ 1, 128 });
    const ternary = try g.addValue(.{ .id = undefined, .kind = .weight, .dtype = .packed_quant, .codec_id = @backingInt(codec.ternary_i2_s), .shape = .fromStatic(&.{ 8, 128 }), .storage_bytes = 256 });
    const scale = try tensor(g, .weight, .f32, &.{1});
    const dots = try tensor(g, .activation, .f32, &.{ 1, 8 });
    const nv_input = try tensor(g, .input, .f32, &.{ 1, 16 });
    const nv = try g.addValue(.{ .id = undefined, .kind = .weight, .dtype = .packed_quant, .codec_id = @backingInt(codec.nvfp4_e2m1), .shape = .fromStatic(&.{ 1, 16 }), .storage_bytes = 8 });
    const fp8 = try g.addValue(.{ .id = undefined, .kind = .weight, .dtype = .packed_quant, .codec_id = @backingInt(codec.fp8_e4m3), .shape = .fromStatic(&.{ 1, 1 }), .storage_bytes = 1 });
    const nv_out = try tensor(g, .activation, .f32, &.{ 1, 1 });
    const input = try tensor(g, .input, .f32, &.{ 1, 2, 1 });
    const filter = try tensor(g, .weight, .f32, &.{ 2, 1, 2 });
    const convolved = try tensor(g, .activation, .f32, &.{ 1, 2, 1 });
    const seq = try tensor(g, .activation, .f32, &.{ 1, 2, 1 });
    const decay = try tensor(g, .constant, .f32, &.{ 1, 2 });
    const dt = try tensor(g, .constant, .f32, &.{ 1, 2 });
    const b = try tensor(g, .constant, .f32, &.{ 1, 1, 1 });
    const c = try tensor(g, .constant, .f32, &.{ 1, 1, 1 });
    const d = try tensor(g, .constant, .f32, &.{2});
    const scan = try tensor(g, .activation, .f32, &.{ 1, 2, 1 });
    for ([_]ir.ValueId{ input, convolved }) |id| g.values.items[id].shape.dims[2] = .{ .symbolic = 0 };
    for ([_]ir.ValueId{ seq, decay, dt, b, c, scan }) |id| g.values.items[id].shape.dims[0] = .{ .symbolic = 0 };
    try g.graph_inputs.appendSlice(a, &.{ x, nv_input, input });
    try g.graph_outputs.appendSlice(a, &.{ dots, nv_out, scan });
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, ternary, scale }, dots);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ nv_input, nv, fp8, scale }, nv_out);
    _ = try g.addNode(.{ .conv_nd = .{ .spatial_rank = 1, .groups = 2, .pads = .{ 1, 0, 0, 0, 0, 0 } } }, &.{ input, filter }, convolved);
    _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .transpose, .perm = .{ 2, 1, 0, 3, 4, 5 } } }, &.{convolved}, seq);
    _ = try g.addNode(.{ .scan_linear = .{ .axis = 0 } }, &.{ seq, decay, dt, b, c, d }, scan);
    const bindings = try s.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(bindings, .none);
    // Two physical rows, two input planes per block are exercised by the
    // nonzero input indices 1 and 33. Output planes are least-significant first.
    var wire: [256]u8 = @splat(0x55);
    wire[1] = 0x92;
    wire[33] = 0x50;
    wire[128 + 1] = 0x49;
    bindings[ternary] = .{ .inline_bytes = &wire };
    bindings[scale] = .{ .inline_bytes = std.mem.asBytes(&@as(f32, 2)) };
    bindings[nv] = .{ .inline_bytes = &(@as([8]u8, @splat(0x22))) }; // E2M1 +1 in both nibbles.
    bindings[fp8] = .{ .inline_bytes = &.{0x30} }; // E4M3 0.5.
    bindings[filter] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 2, 1, 3, 1 }) };
    bindings[decay] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, 1, 0.5, 0.5 }) };
    bindings[dt] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, 1, 2, 2 }) };
    bindings[b] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, 2 }) };
    bindings[c] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, 0.5 }) };
    bindings[d] = .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 1, 1 }) };
    s.bindings = bindings;
    const caps = try dev.queryCaps();
    try t.expectError(error.InvalidSequence, v2.compiler.compile(a, g, caps, .{ .context = 1, .sequence = 2 }));
    var prog = try v2.compiler.compile(a, g, caps, .{ .context = 2, .sequence = 2 });
    defer prog.deinit();
    var session = try v2.runtime.Session.init(a, dev, &prog, &s, .{});
    defer session.deinit();
    var inputs: [128]f32 = @splat(0);
    inputs[1] = 1;
    inputs[33] = -1;
    try session.upload(x, std.mem.asBytes(&inputs));
    try session.upload(nv_input, std.mem.sliceAsBytes(&(@as([16]f32, @splat(1)))));
    try session.upload(input, std.mem.sliceAsBytes(&[_]f32{ 3, 5, 7, 11 }));
    _ = try session.step();
    var q: [8]f32 = undefined;
    var nv_result: [1]f32 = undefined;
    var y: [4]f32 = undefined;
    try session.download(dots, std.mem.asBytes(&q));
    try session.download(nv_out, std.mem.asBytes(&nv_result));
    try session.download(scan, std.mem.asBytes(&y));
    try t.expectEqualSlices(f32, &.{ 1, 0, 0, 0.5, 0, -0.5, 0.5, 0 }, &q);
    try t.expectEqualSlices(f32, &.{16}, &nv_result);
    try t.expectEqualSlices(f32, &.{ 6, 14, 33.75, 97.75 }, &y);
}

test "structural sequence executes wire-format quantization, convolution and grouped scan on CPU" {
    try checkSpecializedSequence(.cpu);
}

test "structural sequence executes wire-format quantization, convolution and grouped scan on Metal" {
    try checkSpecializedSequence(.metal);
}

test "structural sequence executes wire-format quantization, convolution and grouped scan on Vulkan" {
    try checkSpecializedSequence(.vulkan);
}

test "fused fork/join forward runs through CPU HAL" {
    try checkForward(.cpu);
}

test "fused fork/join forward runs through Metal JIT HAL" {
    try checkForward(.metal);
}

test "fused fork/join forward runs through binary SPIR-V HAL" {
    try checkForward(.vulkan);
}

fn cache(g: *ir.Graph, position: ir.ValueId, row: ir.ValueId, slot: u32) !ir.ValueId {
    var shape = ir.Shape.fromStatic(&.{ 1, 1, 1 });
    shape.dims[1] = .{ .symbolic = 0 };
    const past = try g.addValue(.{ .id = undefined, .dtype = .f32, .kind = .state, .shape = shape });
    _ = try g.addNode(.{ .state_read = .{ .slot_id = slot } }, &.{position}, past);
    shape.dims[1] = .{ .symbolic = 1 };
    const now = try g.addValue(.{ .id = undefined, .dtype = .f32, .kind = .state, .shape = shape });
    _ = try g.addNode(.{ .state_write = .{ .slot_id = slot } }, &.{ past, row, position }, now);
    return now;
}

fn checkState(backend: v2.runtime.Backend) !void {
    const dev = v2.runtime.openDevice(t.allocator, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    try checkStateDevice(dev, 2, null);
}

fn checkStateDevice(dev: hal.Device, capacity: u32, replay: ?*ReplayDevice) !void {
    const a = t.allocator;
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const pos = try tensor(g, .input, .u32, &.{});
    const q = try tensor(g, .constant, .f32, &.{ 1, 1, 1 });
    const row = try tensor(g, .input, .f32, &.{ 1, 1, 1 });
    try g.graph_inputs.appendSlice(a, &.{ pos, row });
    const k = try cache(g, pos, q, 7);
    const v = try cache(g, pos, row, 9);
    const result = try tensor(g, .activation, .f32, &.{ 1, 1, 1 });
    _ = try g.addNode(.{ .sdpa = .{ .causal = false, .kv_heads = 1 } }, &.{ q, k, v }, result);
    try g.graph_outputs.append(a, result);
    const bindings = try s.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(bindings, .none);
    const zero: f32 = 0;
    bindings[q] = .{ .inline_bytes = std.mem.asBytes(&zero) };
    s.bindings = bindings;
    var p = try v2.compiler.compile(a, g, try dev.queryCaps(), .{ .context = capacity });
    defer p.deinit();
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    if (replay) |spy| {
        try t.expectEqual(1, spy.prepares);
        try t.expectEqual(0, spy.replays);
    }
    const out_of_order: u32 = 1;
    try t.expectError(error.NonSequentialPosition, session.upload(pos, std.mem.asBytes(&out_of_order)));
    try t.expectError(error.MissingInput, session.step());
    const rows = [_]f32{ 4, 10, 20 };
    const expected = [_]f32{ 4, 7, if (capacity == 2) 15 else 34.0 / 3.0 };
    for (rows, expected, 0..) |value, want, i| {
        const index: u32 = @intCast(i);
        try session.upload(pos, std.mem.asBytes(&index));
        try session.upload(row, std.mem.asBytes(&value));
        var out: f32 = undefined;
        // Fail before dispatch: no stale result, no fallback after a submit
        // error, and the same position can be retried on the same graph.
        if (replay) |spy| {
            if (i == 1) {
                spy.fail_next = true;
                try t.expectError(error.InjectedReplayFailure, session.step());
                try t.expectError(error.NoResult, session.download(result, std.mem.asBytes(&out)));
                try session.upload(pos, std.mem.asBytes(&index));
            }
        }
        const timing = try session.step();
        if (replay != null) try t.expectEqual(ReplayDevice.timing, timing);
        try session.download(result, std.mem.asBytes(&out));
        try t.expectApproxEqAbs(want, out, 1e-5);
        try t.expectError(error.MissingInput, session.step());
    }
    session.reset();
    var out: f32 = undefined;
    try t.expectError(error.NoResult, session.download(result, std.mem.asBytes(&out)));
    try t.expectError(error.MissingInput, session.step());
    const index: u32 = 0;
    try session.upload(pos, std.mem.asBytes(&index));
    try session.upload(row, std.mem.asBytes(&rows[2]));
    _ = try session.step();
    try session.download(result, std.mem.asBytes(&out));
    try t.expectApproxEqAbs(@as(f32, 20), out, 1e-5);
}

fn checkPrefill(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const tok = try tensor(g, .input, .u32, &.{});
    const pos = try tensor(g, .input, .u32, &.{});
    const row = try tensor(g, .activation, .f32, &.{});
    const view = try tensor(g, .activation, .f32, &.{ 1, 1, 1 });
    const query = try tensor(g, .constant, .f32, &.{ 1, 1, 1 });
    const attended = try tensor(g, .activation, .f32, &.{ 1, 1, 1 });
    const flat = try tensor(g, .activation, .f32, &.{1});
    const zero = try tensor(g, .constant, .f32, &.{1});
    const logits = try tensor(g, .activation, .f32, &.{2});
    try g.graph_inputs.appendSlice(a, &.{ tok, pos });
    try g.graph_outputs.append(a, logits);
    _ = try g.addNode(.{ .unary = .cast }, &.{tok}, row);
    _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{row}, view);
    const k = try cache(g, pos, query, 0);
    const v = try cache(g, pos, view, 1);
    _ = try g.addNode(.{ .sdpa = .{ .kv_heads = 1 } }, &.{ query, k, v }, attended);
    _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{attended}, flat);
    _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .concat, .axis = -1 } }, &.{ zero, flat }, logits);
    s.decode = .{ .token = tok, .position = pos, .logits = logits, .vocab = 2, .context = 6 };
    const bindings = try s.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(bindings, .none);
    const z: f32 = 0;
    bindings[query] = .{ .inline_bytes = std.mem.asBytes(&z) };
    bindings[zero] = .{ .inline_bytes = std.mem.asBytes(&z) };
    s.bindings = bindings;
    var p = try v2.compiler.compile(a, g, try dev.queryCaps(), .{ .context = 6 });
    defer p.deinit();
    try t.expectEqual(p.rewritten.value_map[row], p.aliases[p.rewritten.value_map[view]].?);
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0, .prefill_chunk = 2, .greedy = true });
    defer session.deinit();
    try t.expectError(error.NoResult, session.greedyToken());
    try t.expectError(error.TokenOutOfRange, session.prefill(&.{ 1, 0, 2 }));
    try t.expectEqual(0, session.next_position);
    _ = try session.prefill(&.{ 1, 1, 0, 1, 0 });
    try t.expectEqual(5, session.next_position);
    try t.expectEqual(1, try session.greedyToken());
    var out: [2]f32 = undefined;
    try session.download(logits, std.mem.asBytes(&out));
    try t.expectApproxEqAbs(@as(f32, 0.6), out[1], 1e-6);
    _ = try session.prefill(&.{0});
    try session.download(logits, std.mem.asBytes(&out));
    try t.expectApproxEqAbs(@as(f32, 0.5), out[1], 1e-6);
    try t.expectError(error.ContextExceeded, session.prefill(&.{0}));
    session.reset();
    _ = try session.prefill(&.{ 0, 0, 0 });
    try t.expectEqual(0, try session.greedyToken());
}

test "layer-major prefill and in-batch greedy on CPU" {
    try checkPrefill(.cpu);
}

test "layer-major prefill and in-batch greedy on Metal" {
    try checkPrefill(.metal);
}

test "layer-major prefill and in-batch greedy on Vulkan" {
    try checkPrefill(.vulkan);
}

fn checkExpressions(backend: v2.runtime.Backend) !void {
    const a = t.allocator;
    const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const c = try dev.queryCaps();
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const shape = &.{4};
    const x = try tensor(g, .input, .f32, shape);
    const inv = try tensor(g, .input, .f32, &.{});
    const eps = try tensor(g, .input, .f32, &.{});
    const gain = try tensor(g, .constant, .f32, shape);
    const sum = try tensor(g, .activation, .f32, &.{});
    const mean = try tensor(g, .activation, .f32, &.{});
    const var_eps = try tensor(g, .activation, .f32, &.{});
    const scale = try tensor(g, .activation, .f32, &.{});
    const square = try tensor(g, .activation, .f32, shape);
    const norm = try tensor(g, .activation, .f32, shape);
    const weighted = try tensor(g, .activation, .f32, shape);
    const cos = try tensor(g, .constant, .f32, shape);
    const sin = try tensor(g, .constant, .f32, shape);
    const indices = try tensor(g, .constant, .u32, shape);
    const swapped = try tensor(g, .activation, .f32, shape);
    const left = try tensor(g, .activation, .f32, shape);
    const right = try tensor(g, .activation, .f32, shape);
    const out = try tensor(g, .activation, .f32, shape);
    try g.graph_inputs.appendSlice(a, &.{ x, inv, eps });
    try g.graph_outputs.append(a, out);
    const mul: ir.Op = .{ .binary = .mul };
    const add: ir.Op = .{ .binary = .add };
    _ = try g.addNode(mul, &.{ x, x }, square);
    _ = try g.addNode(.{ .reduce_sum = .{ .keep_dims = false } }, &.{square}, sum);
    _ = try g.addNode(mul, &.{ sum, inv }, mean);
    _ = try g.addNode(add, &.{ mean, eps }, var_eps);
    _ = try g.addNode(.{ .unary = .rsqrt }, &.{var_eps}, scale);
    _ = try g.addNode(mul, &.{ x, scale }, norm);
    _ = try g.addNode(mul, &.{ norm, gain }, weighted);
    _ = try g.addNode(.{ .gather = .{ .axis = -1 } }, &.{ weighted, indices }, swapped);
    _ = try g.addNode(mul, &.{ weighted, cos }, left);
    _ = try g.addNode(mul, &.{ swapped, sin }, right);
    _ = try g.addNode(add, &.{ left, right }, out);
    const gains: [4]f32 = .{ 1, 2, 1, 3 };
    const cosines: [4]f32 = @splat(1);
    const sines: [4]f32 = .{ -1, 1, 1, -1 };
    const lookup: [4]u32 = .{ 1, 0, 9, 2 };
    const bindings = try s.arena.allocator().alloc(v2.source.Binding, g.values.items.len);
    @memset(bindings, .none);
    bindings[gain] = .{ .inline_bytes = std.mem.asBytes(&gains) };
    bindings[cos] = .{ .inline_bytes = std.mem.asBytes(&cosines) };
    bindings[sin] = .{ .inline_bytes = std.mem.asBytes(&sines) };
    bindings[indices] = .{ .inline_bytes = std.mem.asBytes(&lookup) };
    s.bindings = bindings;
    var p = try v2.compiler.compile(a, g, c, .{});
    defer p.deinit();
    if (c.max_workgroup_threads.value >= 128 and (backend == .vulkan or (backend == .metal and c.warp_size.value == 32))) {
        var fusions: usize = 0;
        for (p.kernels) |maybe| if (maybe) |kernel| {
            fusions += @intFromBool(kernel.expression != null);
        };
        try t.expectEqual(2, fusions);
    }
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    const in: [4]f32 = .{ 1, 2, 3, 4 };
    const inverse: f32 = 0.25;
    const epsilon: f32 = 0.5;
    try session.upload(x, std.mem.asBytes(&in));
    try session.upload(inv, std.mem.asBytes(&inverse));
    try session.upload(eps, std.mem.asBytes(&epsilon));
    _ = try session.step();
    var result: [4]f32 = undefined;
    try session.download(out, std.mem.asBytes(&result));
    for (result, &[_]f32{ -3, 5, 3, 9 }) |actual, unscaled| {
        try t.expectApproxEqAbs(unscaled / @sqrt(@as(f32, 8)), actual, 1e-6);
    }
}

test "fused Metal normalization and indexed rotation preserve dynamic operands" {
    try checkExpressions(.metal);
}

test "fused Vulkan normalization and indexed rotation preserve dynamic operands" {
    try checkExpressions(.vulkan);
}

// Opt-in benchmark (use -Doptimize=ReleaseFast). Known prompt tokens go
// through the public chunk API; subsequent tokens use the same one-CB greedy
// path as a serving caller. Paths and token patterns are supplied externally.
// Example inputs: ZORD_ROOFLINE_MODEL, ZORD_ROOFLINE_BACKEND=metal|vulkan,
// ZORD_ROOFLINE_IDS=128000,9906,198, ZORD_ROOFLINE_BUDGET=10.
test "live ZordIR decode roofline" {
    const a = t.allocator;
    const model = t.environ.getAlloc(a, "ZORD_ROOFLINE_MODEL") catch |err| switch (err) {
        error.EnvironmentVariableMissing => return error.SkipZigTest,
        else => return err,
    };
    defer a.free(model);
    const backend_name = try t.environ.getAlloc(a, "ZORD_ROOFLINE_BACKEND");
    defer a.free(backend_name);
    const backend = std.meta.stringToEnum(v2.runtime.Backend, backend_name) orelse return error.UnsupportedBackend;
    if (backend != .metal and backend != .vulkan) return error.UnsupportedBackend;
    const ids_arg = try t.environ.getAlloc(a, "ZORD_ROOFLINE_IDS");
    defer a.free(ids_arg);
    const budget = if (t.environ.getAlloc(a, "ZORD_ROOFLINE_BUDGET")) |text| blk: {
        defer a.free(text);
        break :blk try std.fmt.parseInt(u32, text, 10);
    } else |err| switch (err) {
        error.EnvironmentVariableMissing => 10,
        else => return err,
    };
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    var fields = std.mem.splitScalar(u8, ids_arg, ',');
    while (fields.next()) |field| try ids.append(a, try std.fmt.parseInt(u32, field, 10));
    const dev = try v2.runtime.openDevice(a, backend);
    defer dev.deinit();
    var source = try v2.source.load(a, t.io, model);
    defer source.deinit();
    const decode = source.decode orelse return error.NotDecodeGraph;
    if (decode.context) |cap| if (cap < 8320) return error.ContextExceeded;
    const capabilities = try dev.queryCaps();
    const tokens = try a.alloc(u32, 8192);
    defer a.free(tokens);
    tokens[0] = ids.items[0];
    for (tokens[1..], 0..) |*token, i| token.* = if (ids.items.len == 1) ids.items[0] else ids.items[1 + i % (ids.items.len - 1)];
    const clock = v2.host.clock;

    for ([_][2]u32{ .{ 1, 64 }, .{ 1, 128 }, .{ 512, 0 }, .{ 4096, 128 }, .{ 8192, 128 } }) |work| {
        var program = try v2.compiler.compile(a, &source.graph, capabilities, .{ .context = work[0] + work[1] });
        defer program.deinit();
        var session = try v2.runtime.Session.init(a, dev, &program, &source, .{ .budget_s = 0, .greedy = true, .prefill_chunk = 8 });
        defer session.deinit();
        const start = clock.nowNs();
        _ = try session.prefill(tokens[0..work[0]]);
        var next = try session.greedyToken();
        const prompt_end = clock.nowNs();
        for (0..work[1]) |i| {
            var bytes: [4]u8 = undefined;
            std.mem.writeInt(u32, &bytes, next, .little);
            try session.upload(decode.token, &bytes);
            std.mem.writeInt(u32, &bytes, @intCast(work[0] + i), .little);
            try session.upload(decode.position, &bytes);
            _ = try session.step();
            next = try session.greedyToken();
        }
        const finish = clock.nowNs();
        std.debug.print("\nroofline {s}: pp={d} pp_wall_ns={d} tg={d} tg_wall_ns={d} last_token={d}\n", .{
            backend_name, work[0], prompt_end -| start, work[1], finish -| prompt_end, next,
        });
    }

    var program = try v2.compiler.compile(a, &source.graph, capabilities, .{ .context = 160 });
    defer program.deinit();
    var verdicts = v2.verdict_cache.VerdictCache.init(a);
    defer verdicts.deinit();
    for ([_]u32{ budget, 0 }, [_][]const u8{ "cold", "warm" }) |seconds, label| {
        const start = clock.nowNs();
        var session = try v2.runtime.Session.init(a, dev, &program, &source, .{ .cache = &verdicts, .budget_s = seconds, .greedy = true, .prefill_chunk = 8 });
        defer session.deinit();
        std.debug.print("\nroofline {s} {s}: setup_ns={d} tuning_ns={d} measured={d} hits={d}\n", .{
            backend_name, label, clock.nowNs() -| start, session.tuning.elapsed_ns, session.tuning.measured, session.tuning.hits,
        });
    }
}

test "KV live prefix, wrap and logical reset on CPU" {
    try checkState(.cpu);
}

test "KV live prefix, wrap and logical reset on Metal" {
    try checkState(.metal);
}

test "KV live prefix, wrap and logical reset on Vulkan" {
    try checkState(.vulkan);
}

// Own the prepared descriptors, but bind real CPU HAL buffers so replay reads
// the current uploaded contents and operates on the same persistent KV state.
const ReplayDevice = struct {
    const graph_id: hal.GraphId = 41;
    const timing: hal.SubmitTiming = .{ .host_ns = 101, .gpu_ns = 23 };

    backing: hal.Device,
    arena: std.heap.ArenaAllocator = .init(t.allocator),
    batch: ?[]const hal.DispatchDesc = null,
    prepares: usize = 0,
    replays: usize = 0,
    destroys: usize = 0,
    plain_submits: usize = 0,
    early_resource_release: bool = false,
    invalid_destroy: bool = false,
    fail_next: bool = false,

    fn state(ctx: *anyopaque) *ReplayDevice {
        return @ptrCast(@alignCast(ctx));
    }

    fn device(self: *ReplayDevice, comptime prepared: bool) hal.Device {
        return .{ .ctx = self, .vtable = &.{
            .kind = kind,
            .query_caps = queryCaps,
            .alloc_buffer = allocBuffer,
            .free_buffer = freeBuffer,
            .upload = upload,
            .download = download,
            .compile_kernel = compileKernel,
            .destroy_kernel = destroyKernel,
            .submit_batch = submitBatch,
            .prepare_batch = if (prepared) prepareBatch else null,
            .submit_prepared = if (prepared) submitPrepared else null,
            .destroy_prepared = if (prepared) destroyPrepared else null,
            .deinit = noDeinit,
        } };
    }

    fn kind(ctx: *anyopaque) v2.caps.BackendKind {
        return state(ctx).backing.kind();
    }
    fn queryCaps(ctx: *anyopaque) anyerror!v2.caps.DeviceCaps {
        return state(ctx).backing.queryCaps();
    }
    fn allocBuffer(ctx: *anyopaque, bytes: u64, usage: hal.MemoryUsage) anyerror!hal.BufferId {
        return state(ctx).backing.allocBuffer(bytes, usage);
    }
    fn freeBuffer(ctx: *anyopaque, id: hal.BufferId) void {
        const self = state(ctx);
        self.early_resource_release = self.early_resource_release or self.batch != null;
        self.backing.freeBuffer(id);
    }
    fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, src: []const u8) anyerror!void {
        return state(ctx).backing.upload(id, offset, src);
    }
    fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, dst: []u8) anyerror!void {
        return state(ctx).backing.download(id, offset, dst);
    }
    fn compileKernel(ctx: *anyopaque, src: hal.KernelSource) anyerror!hal.KernelId {
        return state(ctx).backing.compileKernel(src);
    }
    fn destroyKernel(ctx: *anyopaque, id: hal.KernelId) void {
        const self = state(ctx);
        self.early_resource_release = self.early_resource_release or self.batch != null;
        self.backing.destroyKernel(id);
    }
    fn submitBatch(ctx: *anyopaque, batch: []const hal.DispatchDesc) anyerror!hal.SubmitTiming {
        const self = state(ctx);
        self.plain_submits += 1;
        return self.backing.submitBatch(batch);
    }
    fn prepareBatch(ctx: *anyopaque, batch: []const hal.DispatchDesc) anyerror!hal.GraphId {
        const self = state(ctx);
        self.prepares += 1;
        if (self.batch != null) return error.DuplicatePrepare;
        if (batch.len == 0) return error.EmptyTestBatch;
        const a = self.arena.allocator();
        const owned = try a.dupe(hal.DispatchDesc, batch);
        for (owned) |*desc| {
            desc.buffers = try a.dupe(hal.BufferId, desc.buffers);
            desc.offsets = try a.dupe(u64, desc.offsets);
            desc.push_constants = try a.dupe(u8, desc.push_constants);
        }
        self.batch = owned;
        return graph_id;
    }
    fn submitPrepared(ctx: *anyopaque, id: hal.GraphId) anyerror!hal.SubmitTiming {
        const self = state(ctx);
        if (id != graph_id) return error.InvalidTestGraph;
        const batch = self.batch orelse return error.InvalidTestGraph;
        self.replays += 1;
        if (self.fail_next) {
            self.fail_next = false;
            return error.InjectedReplayFailure;
        }
        _ = try self.backing.submitBatch(batch);
        return timing;
    }
    fn destroyPrepared(ctx: *anyopaque, id: hal.GraphId) void {
        const self = state(ctx);
        self.destroys += 1;
        self.invalid_destroy = self.invalid_destroy or id != graph_id or self.batch == null;
        self.batch = null;
        _ = self.arena.reset(.free_all);
    }
    fn noDeinit(_: *anyopaque) void {}
};

test "prepared KV graph and CPU fallback use current bindings and survive reset" {
    const cpu = try v2.runtime.openDevice(t.allocator, .cpu);
    defer cpu.deinit();
    inline for (.{ false, true }) |prepared| {
        var spy: ReplayDevice = .{ .backing = cpu };
        defer spy.arena.deinit();
        try checkStateDevice(spy.device(prepared), 3, if (prepared) &spy else null);
        try t.expectEqual(if (prepared) 1 else 0, spy.prepares);
        try t.expectEqual(if (prepared) 5 else 0, spy.replays); // 4 steps + 1 rejected replay
        try t.expectEqual(if (prepared) 0 else 4, spy.plain_submits);
        try t.expectEqual(if (prepared) 1 else 0, spy.destroys);
        try t.expect(!spy.invalid_destroy);
        try t.expect(!spy.early_resource_release);
    }
}

test "packed RHS unpack fuses with the contraction, not a full-size allocation" {
    const a = t.allocator;
    var s = testSource(.zgraph);
    defer s.deinit();
    const g = &s.graph;
    const x = try tensor(g, .input, .f32, &.{32});
    const codec = @backingInt(v2.quant_codec.CodecId.gguf_q4_0);
    const w = try g.addValue(.{ .id = undefined, .kind = .weight, .dtype = .packed_quant, .codec_id = codec, .shape = .fromStatic(&.{ 1, 32 }) });
    const unpacked = try tensor(g, .activation, .f32, &.{ 1, 32 });
    const dot = try tensor(g, .activation, .f32, &.{1});
    const result = try tensor(g, .activation, .f32, &.{1});
    try g.graph_inputs.append(a, x);
    try g.graph_outputs.append(a, result);
    _ = try g.addNode(.{ .codec_unpack = .{ .codec_id = codec } }, &.{w}, unpacked);
    _ = try g.addNode(.{ .matmul = .{} }, &.{ x, unpacked }, dot);
    _ = try g.addNode(.{ .unary = .relu }, &.{dot}, result);
    var bytes: [18]u8 = @splat(0x99);
    std.mem.writeInt(u16, bytes[0..2], 0x3c00, .little);
    var bindings: [5]v2.source.Binding = @splat(.none);
    bindings[w] = .{ .inline_bytes = &bytes };
    s.bindings = &bindings;
    const dev = try v2.runtime.openDevice(a, .cpu);
    defer dev.deinit();
    var p = try v2.compiler.compile(a, g, try dev.queryCaps(), .{});
    defer p.deinit();
    try t.expectEqual(ir.invalid_id, p.rewritten.value_map[unpacked]);
    try t.expectEqual(1, p.rewritten.graph.nodes.items.len);
    try t.expect(p.rewritten.hooks[0].prologues[1] != null);
    var session = try v2.runtime.Session.init(a, dev, &p, &s, .{ .budget_s = 0 });
    defer session.deinit();
    const input: [32]f32 = @splat(0.5);
    try session.upload(x, std.mem.asBytes(&input));
    _ = try session.step();
    var value: f32 = undefined;
    try session.download(result, std.mem.asBytes(&value));
    try t.expectEqual(@as(f32, 16), value);
}
