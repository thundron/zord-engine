const std = @import("std");
const builtin = @import("builtin");
const model = @import("deepseek_model.zig");
const checkpoint = @import("deepseek_checkpoint.zig");
const moe = @import("deepseek_moe.zig");
const math = @import("deepseek_math.zig");
const engram = @import("deepseek_engram.zig");
const t = std.testing;

const Writer = std.Io.Writer.Allocating;
const ShardFile = struct {
    header: Writer = .init(t.allocator),
    data: Writer = .init(t.allocator),

    fn deinit(self: *ShardFile) void {
        self.header.deinit();
        self.data.deinit();
    }

    fn add(self: *ShardFile, prefix: []const u8, suffix: []const u8, dtype: []const u8, element_bytes: usize, shape: []const usize) ![]u8 {
        var elements: usize = 1;
        const h = &self.header.writer;
        if (self.header.written().len == 0) try h.writeByte('{') else try h.writeByte(',');
        try h.print("\"{s}{s}{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ prefix, if (prefix.len == 0) "" else ".", suffix, dtype });
        for (shape, 0..) |d, i| {
            if (i != 0) try h.writeByte(',');
            try h.print("{d}", .{d});
            elements *= d;
        }
        const start = self.data.written().len;
        try h.print("],\"data_offsets\":[{d},{d}]}}", .{ start, start + elements * element_bytes });
        const data = try self.data.writer.writableSliceGreedy(elements * element_bytes);
        const slice = data[0 .. elements * element_bytes];
        @memset(slice, 0);
        self.data.writer.advance(slice.len);
        return slice;
    }

    fn bf16(self: *ShardFile, prefix: []const u8, suffix: []const u8, shape: []const usize, bits: u16) !void {
        const x = try self.add(prefix, suffix, "BF16", 2, shape);
        for (0..x.len / 2) |i| std.mem.writeInt(u16, x[i * 2 ..][0..2], bits, .little);
    }

    fn save(self: *ShardFile, dir: std.Io.Dir, name: []const u8) !void {
        try self.header.writer.writeByte('}');
        // Force unaligned weight bytes, including for F32 and mul1 scalars.
        if (self.header.written().len % 2 == 0) try self.header.writer.writeByte(' ');
        var bytes = Writer.init(t.allocator);
        defer bytes.deinit();
        try bytes.writer.writeInt(u64, self.header.written().len, .little);
        try bytes.writer.writeAll(self.header.written());
        try bytes.writer.writeAll(self.data.written());
        try dir.writeFile(t.io, .{ .sub_path = name, .data = bytes.written() });
    }

    fn packedMatrix(self: *ShardFile, prefix: []const u8, k: usize, n: usize, rate: u32, bias: f32, randomize: bool) !void {
        std.mem.writeInt(u32, (try self.add(prefix, "mul1", "I32", 4, &.{}))[0..4], checkpoint.mul1_multiplier, .little);
        const suh = try self.add(prefix, "suh", "F16", 2, &.{k});
        for (0..k) |i| std.mem.writeInt(u16, suh[i * 2 ..][0..2], if (i % 7 == 1) 0xbc00 else 0x3c00, .little);
        const svh = try self.add(prefix, "svh", "BF16", 2, &.{n});
        for (0..n) |i| std.mem.writeInt(u16, svh[i * 2 ..][0..2], if (i % 5 == 2) 0xbf80 else 0x3f80, .little);
        const scale = try self.add(prefix, "out_scales", "F32", 4, &.{n});
        for (0..n) |i| std.mem.writeInt(u32, scale[i * 4 ..][0..4], @bitCast(@as(f32, 0.125) + @as(f32, @floatFromInt(i % 4)) / 32), .little);
        const b = try self.add(prefix, "bias", "F32", 4, &.{n});
        for (0..n) |i| std.mem.writeInt(u32, b[i * 4 ..][0..4], @bitCast(bias), .little);
        const rings = try self.add(prefix, "trellis", "I16", 2, &.{ k / 16, n / 16, rate * 8 });
        if (randomize) for (rings, 0..) |*x, i| {
            x.* = @truncate(i *% 171 +% (i / 9) *% 31 +% 116);
        };
    }
};

fn pathOf(tmp: *const t.TmpDir) ![]u8 {
    return std.Io.Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
}

const config_json =
    \\{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text",
    \\"hidden_size":16,"vocab_size":128,"num_hidden_layers":5,"max_position_embeddings":64,
    \\"num_key_value_heads":1,"hc_mult":4,"n_shared_experts":1,"hidden_act":"silu",
    \\"scoring_func":"sqrtsoftplus","topk_method":"noaux_tc","rms_norm_eps":0.000001,
    \\"num_attention_heads":2,"head_dim":128,"qk_rope_head_dim":64,"q_lora_rank":128,
    \\"o_lora_rank":128,"o_groups":2,"sliding_window":2,"rope_theta":10000,"compress_rope_theta":160000,
    \\"rope_scaling":{"rope_type":"yarn","factor":4,"beta_fast":16,"beta_slow":1,"original_max_position_embeddings":32},
    \\"compress_ratios":[0,2,2,1,1],"kv_source_layer_ids":[1,3],"index_source_layer_ids":[1,3,4],
    \\"index_n_heads":1,"index_head_dim":128,"index_topk":2,"candidate_source_layer_id":3,
    \\"candidate_topk_blocks":1,"candidate_block_size":2,"hc_sinkhorn_iters":20,"hc_eps":0.000001,
    \\"moe_intermediate_size":16,"n_routed_experts":2,"num_experts_per_tok":1,
    \\"routed_scaling_factor":1.5,"swiglu_limit":10,"num_nextn_predict_layers":3,
    \\"dspark_target_layer_ids":[2,3,4],"dspark_block_size":5,"dspark_noise_token_id":127,
    \\"dspark_markov_rank":4,"dspark_n_routed_experts":2,"dspark_num_experts_per_tok":1,"eos_token_id":1}}
;

fn shardFixture(tmp: *const t.TmpDir, defect: enum { none, missing_head, incomplete_head, wrong_native_dtype, missing_expert, duplicate_group }) !void {
    const dir = tmp.dir;
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config_json });
    var natives: ShardFile = .{};
    defer natives.deinit();
    var packed_fixture: ShardFile = .{};
    defer packed_fixture.deinit();
    // Sparse values; test verifies embedding, head, experts, grouped ordering and Graph steps.
    const embedding = try natives.add("embed", "weight", "BF16", 2, &.{ 128, 16 });
    std.mem.writeInt(u16, embedding[0..2], 0x3f80, .little);
    std.mem.writeInt(u16, embedding[32..34], 0xbf80, .little);
    try natives.bf16("norm", "weight", &.{16}, 0x3f80);
    if (defect == .incomplete_head) {
        const code = try packed_fixture.add("head", "mul1", "I32", 4, &.{});
        std.mem.writeInt(u32, code[0..4], checkpoint.mul1_multiplier, .little);
    } else if (defect != .missing_head) {
        const head = try natives.add("head", "weight", "BF16", 2, &.{ 128, 16 });
        std.mem.writeInt(u16, head[0..2], 0x3f80, .little);
        std.mem.writeInt(u16, head[32..34], 0xbf80, .little);
    }
    for (0..5) |i| {
        var name_buf: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&name_buf, "layers.{d}", .{i});
        for ([_][]const u8{ "hc_attn_fn", "hc_ffn_fn" }) |name|
            _ = try natives.add(p, name, "F32", 4, &.{ 24, 64 });
        for ([_][]const u8{ "hc_attn_scale", "hc_ffn_scale" }) |name|
            _ = try natives.add(p, name, "F32", 4, &.{3});
        for ([_][]const u8{ "hc_attn_base", "hc_ffn_base" }) |name|
            _ = try natives.add(p, name, "F32", 4, &.{24});
        for ([_][]const u8{ "attn_norm.weight", "ffn_norm.weight" }) |name|
            try natives.bf16(p, name, &.{16}, 0x3f80);
        _ = try natives.add(p, "attn.attn_sink", "F32", 4, &.{2});
        if (defect == .wrong_native_dtype and i == 1) {
            _ = try natives.add(p, "attn.q_norm.weight", "F16", 2, &.{128});
        } else try natives.bf16(p, "attn.q_norm.weight", &.{128}, 0x3f80);
        try natives.bf16(p, "attn.kv_norm.weight", &.{128}, 0x3f80);
        try natives.bf16(p, "attn.wq_a.weight", &.{ 128, 16 }, 0);
        try natives.bf16(p, "attn.wq_b.weight", &.{ 256, 128 }, 0);
        try natives.bf16(p, "attn.wkv.weight", &.{ 128, 16 }, 0);
        try natives.bf16(p, "attn.wo_b.weight", &.{ 16, 256 }, 0);
        if (i == 0) {
            try packed_fixture.packedMatrix("layers.0.attn.wo_a.slice.0", 128, 128, 3, 0.25, true);
            try packed_fixture.packedMatrix("layers.0.attn.wo_a.slice.1", 128, 128, 10, -0.5, true);
        }
        if (i != 0 or defect == .duplicate_group) try natives.bf16(p, "attn.wo_a.weight", &.{ 256, 128 }, 0);
        if (i == 1 or i == 3) {
            if (i == 1) try natives.bf16(p, "attn.compressor.wgate.weight", &.{ 128, 16 }, 0);
            try natives.bf16(p, "attn.compressor.wkv.weight", &.{ 128, 16 }, 0);
            try natives.bf16(p, "attn.compressor.norm.weight", &.{128}, 0x3f80);
            try natives.bf16(p, "attn.indexer.wk.weight", &.{ 128, 128 }, 0);
            try natives.bf16(p, "attn.indexer.k_norm.weight", &.{128}, 0x3f80);
        }
        if (i == 1 or i == 3 or i == 4) {
            try natives.bf16(p, "attn.indexer.wq_b.weight", &.{ 128, 128 }, 0);
            try natives.bf16(p, "attn.indexer.weights_proj.weight", &.{ 1, 16 }, 0);
        }
        try natives.bf16(p, "ffn.gate.weight", &.{ 2, 16 }, 0);
        _ = try natives.add(p, "ffn.gate.bias", "F32", 4, &.{2});
        for ([_][]const u8{ "ffn.experts.0", "ffn.experts.1", "ffn.shared_experts" }) |name| {
            var expert_buf: [100]u8 = undefined;
            const expert = try std.fmt.bufPrint(&expert_buf, "{s}.{s}", .{ p, name });
            try natives.bf16(expert, "w1.weight", &.{ 16, 16 }, 0);
            if (!(defect == .missing_expert and i == 4 and std.mem.eql(u8, name, "ffn.experts.1")))
                try natives.bf16(expert, "w2.weight", &.{ 16, 16 }, 0);
            try natives.bf16(expert, "w3.weight", &.{ 16, 16 }, 0);
        }
    }
    // Neither shard has a special filename or corresponds to only one layer.
    try natives.save(dir, "export_part-A.safetensors");
    try packed_fixture.save(dir, "export_part-Z.safetensors");
}

test "adapter opens an arbitrary complete mixed inventory and runs a target graph" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try shardFixture(&tmp, .none);
    const root = try pathOf(&tmp);
    defer t.allocator.free(root);
    const m = try model.Model.open(t.io, t.allocator, root, null);
    defer m.close();
    const g = m.graph;
    try t.expectEqual(@as(usize, 5), g.weights.layers.len);
    try t.expect(g.weights.layers[1].attention.compressor.?.gate != null);
    try t.expect(g.weights.layers[2].attention.compressor == null);
    try t.expect(g.weights.layers[3].attention.compressor.?.gate == null);
    try t.expect(g.weights.layers[4].attention.compressor == null and g.weights.layers[4].attention.indexer != null);
    const source = try m.inventory.get("embed.weight");
    try t.expectEqual(source.tensor.bytes.ptr, g.weights.embed.storage.bf16_le.ptr);
    try t.expectEqual(source.tensor.bytes.ptr, source.shard.file.mapping.ptr + source.tensor.offset);

    // Nonzero independent per-slice epilogues and a range which crosses a slice boundary.
    const zero: [128]f32 = @splat(0);
    var chunk: [4]f32 = undefined;
    g.weights.layers[0].attention.o_a.projectRows(126, &zero, &chunk);
    try t.expectEqualSlices(f32, &.{ 0.25, 0.25, -0.5, -0.5 }, &chunk);
    var state = try g.newState(t.allocator, 8, .f32_attention_quantized);
    defer state.deinit();
    var hidden: [4 * 16]f32 = undefined;
    var logits: [4 * 128]f32 = undefined;
    try state.forward(&.{ 0, 1, 0, 1 }, .{ .hidden = &hidden, .logits = &logits });
    try t.expectEqual(@as(usize, 4), state.position);
    for (0..4) |i| {
        const want: f32 = if (i % 2 == 0) 4 else -4;
        try t.expectApproxEqAbs(want, hidden[16 * i], 0.001);
        try t.expectEqual(hidden[16 * i], logits[i * 128]);
        try t.expectEqual(-hidden[16 * i], logits[i * 128 + 1]);
        for (logits[i * 128 + 2 ..][0..126]) |v| try t.expectEqual(@as(f32, 0), v);
    }
}

fn draftShard(dir: std.Io.Dir) !void {
    var s: ShardFile = .{};
    defer s.deinit();
    try s.bf16("mtp.0.main_proj", "weight", &.{ 16, 48 }, 0);
    try s.bf16("mtp.0.main_norm", "weight", &.{16}, 0x3f80);
    try s.bf16("mtp.2.norm", "weight", &.{16}, 0x3f80);
    try s.bf16("mtp.2.markov_head.embed", "weight", &.{ 128, 4 }, 0);
    try s.bf16("mtp.2.markov_head.head", "weight", &.{ 128, 4 }, 0);
    try s.bf16("mtp.2.confidence_head.proj", "weight", &.{ 1, 20 }, 0);
    for (0..3) |i| {
        var name: [32]u8 = undefined;
        const p = try std.fmt.bufPrint(&name, "mtp.{d}", .{i});
        for ([_][]const u8{ "hc_attn_fn", "hc_ffn_fn" }) |field| _ = try s.add(p, field, "F32", 4, &.{ 24, 64 });
        for ([_][]const u8{ "hc_attn_scale", "hc_ffn_scale" }) |field| _ = try s.add(p, field, "F32", 4, &.{3});
        for ([_][]const u8{ "hc_attn_base", "hc_ffn_base" }) |field| _ = try s.add(p, field, "F32", 4, &.{24});
        for ([_][]const u8{ "attn_norm.weight", "ffn_norm.weight" }) |field| try s.bf16(p, field, &.{16}, 0x3f80);
        _ = try s.add(p, "attn.attn_sink", "F32", 4, &.{2});
        try s.bf16(p, "attn.q_norm.weight", &.{128}, 0x3f80);
        try s.bf16(p, "attn.kv_norm.weight", &.{128}, 0x3f80);
        try s.bf16(p, "attn.wq_a.weight", &.{ 128, 16 }, 0);
        try s.bf16(p, "attn.wq_b.weight", &.{ 256, 128 }, 0);
        try s.bf16(p, "attn.wkv.weight", &.{ 128, 16 }, 0);
        try s.bf16(p, "attn.wo_a.weight", &.{ 256, 128 }, 0);
        try s.bf16(p, "attn.wo_b.weight", &.{ 16, 256 }, 0);
        try s.bf16(p, "ffn.gate.weight", &.{ 2, 16 }, 0);
        _ = try s.add(p, "ffn.gate.bias", "F32", 4, &.{2});
        for ([_][]const u8{ "ffn.experts.0", "ffn.experts.1", "ffn.shared_experts" }) |field| {
            var expert_name: [80]u8 = undefined;
            const prefix = try std.fmt.bufPrint(&expert_name, "{s}.{s}", .{ p, field });
            for ([_][]const u8{ "w1.weight", "w2.weight", "w3.weight" }) |suffix| try s.bf16(prefix, suffix, &.{ 16, 16 }, 0);
        }
    }
    try s.save(dir, "dspark.safetensors");
}

test "file-backed mixed target binds all three DSpark stages and proposes without advancing target" {
    const engine = @import("deepseek_cpu.zig").Engine;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try shardFixture(&tmp, .none);
    const root = try pathOf(&tmp);
    defer t.allocator.free(root);
    try t.expectError(error.TensorNotFound, engine.open(t.io, t.allocator, root, null, 1, 16, true));
    try draftShard(tmp.dir);
    const e = try engine.open(t.io, t.allocator, root, null, 1, 16, true);
    defer e.deinit(t.allocator);
    try e.prefill(0, &.{ 1, 0, 1, 0 }, .greedy);
    try t.expectEqual(@as(usize, 4), e.lanes[0].state.position);
    const tree = try e.propose(0, 0, 4);
    try t.expectEqual(@as(usize, 4), tree.count);
    for (tree.nodes()) |node| try t.expectEqual(@as(u32, 0), node.token);
    try t.expectEqual(@as(usize, 4), e.lanes[0].state.position);
}

test "adapter rejects missing target head, malformed native dtype, missing late expert and ambiguous grouped layout" {
    inline for (.{ .{ .missing_head, error.MissingTargetHead }, .{ .incomplete_head, error.IncompleteTargetHead }, .{ .wrong_native_dtype, error.InvalidWeightDType }, .{ .missing_expert, error.TensorNotFound }, .{ .duplicate_group, error.AmbiguousProjection } }) |test_case| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try shardFixture(&tmp, test_case[0]);
        const root = try pathOf(&tmp);
        defer t.allocator.free(root);
        try t.expectError(test_case[1], model.Model.open(t.io, t.allocator, root, null));
    }
}

fn referenceWeight(ring: []const u8, rate: u32, j: usize) f32 {
    // Reference reads every bit independently using the serialized byte order.
    // State wraps before the first symbol, and half-rate symbols alternate.
    const bit_length = ring.len * 8;
    const end = (j + 1) * rate / 2;
    var state: u16 = 0;
    for (0..16) |b| {
        const bit = (bit_length + end - 16 + b) % bit_length;
        const pos = (bit / 32) * 4 + 3 - (bit % 32) / 8;
        state = (state << 1) | @as(u16, (ring[pos] >> @as(u3, @intCast(7 - bit % 8))) & 1);
    }
    const p = @as(u32, state) *% 0x83dcd12d;
    var sum: u16 = 0;
    for (0..4) |i| sum += @as(u8, @truncate(p >> @as(u5, @intCast(8 * i))));
    const a: f16 = @bitCast(@as(u16, 0x6400) + sum);
    const b: f16 = @bitCast(@as(u16, 0x1eee));
    const c: f16 = @bitCast(@as(u16, 0xc931));
    return @as(f16, @floatCast(@as(f64, a) * @as(f64, b) + @as(f64, c)));
}

fn fwhtSign(row: usize, col: usize) f64 {
    return if (@popCount(row & col & 127) % 2 == 0) 1 else -1;
}

fn referenceProjection(w: checkpoint.EXL3Weight, input: []const f32, row: usize) f32 {
    const factor = 1.0 / @sqrt(128.0);
    var acc: f64 = 0;
    for (0..input.len, 0..) |kr, i| {
        var rotated_input: f64 = 0;
        const start = kr / 128 * 128;
        for (start..start + 128) |k| rotated_input += fwhtSign(i, k) * input[k] * w.suh.at(k);
        for (row / 128 * 128..row / 128 * 128 + 128) |nc| {
            const len = @as(usize, w.rate_x2) * 16;
            const pos = (kr / 16 * (w.n / 16) + nc / 16) * len;
            const ri = kr % 16;
            const ci = nc % 16;
            const j = (ci % 8) * 32 + ((ri % 8) / 2) * 8 + ri % 2 + (ri / 8) * 2 + (ci / 8) * 4;
            const weight = referenceWeight(w.trellis.tensor.bytes[pos..][0..len], w.rate_x2, j);
            acc += rotated_input * weight * fwhtSign(row, nc) * factor * factor;
        }
    }
    return @floatCast((acc * w.svh.at(row)) * w.out_scales.?.at(row) + w.bias.?.at(row));
}

test "EXL3 LE ranged reference matches independent bit-walk and existing scalar for mixed rates" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var fixture: ShardFile = .{};
    defer fixture.deinit();
    const rates = [_]u32{ 2, 3, 5, 10, 12, 16 };
    for (rates) |rate| {
        var name: [32]u8 = undefined;
        try fixture.packedMatrix(try std.fmt.bufPrint(&name, "p{d}", .{rate}), 256, 256, rate, -0.125, true);
    }
    try fixture.save(tmp.dir, "dense-00.safetensors");
    const root = try pathOf(&tmp);
    defer t.allocator.free(root);
    var cp = try checkpoint.Checkpoint.openFiles(t.allocator, root, &.{"dense-00.safetensors"});
    defer cp.deinit();
    var input: [256]f32 = undefined;
    for (&input, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) / 64;
    for (rates) |rate| {
        var name: [32]u8 = undefined;
        const w = try cp.exl3Weight(try std.fmt.bufPrint(&name, "p{d}", .{rate}), input.len, 256);
        try t.expectEqual(@as(usize, 1), w.trellis.tensor.offset % 2);
        const p = try model.ScalarProjection.init(w);
        var all: [256]f32 = undefined;
        p.linear().project(&input, &all);
        var cropped: [5]f32 = undefined;
        p.linear().projectRows(125, &input, &cropped);
        try t.expectEqualSlices(f32, all[125..130], &cropped);
        for ([_]usize{ 0, 15, 16, 127, 128, 129, 255 }) |row|
            try t.expectApproxEqAbs(referenceProjection(w, &input, row), all[row], 0.00001);

        // The older MoE reference rounds each output to BF16, then adds a
        // BF16 bias. Compare exactly after reproducing only this epilogue.
        const m = try w.metal();
        const old: moe.PackedMatrix = .{ .k = m.k, .n = m.n, .desc = m.matrix, .shard = w.trellis.shard.file.mapping };
        var expected: [256]f32 = undefined;
        var scratch: [256]f32 = undefined;
        try old.project(&input, &expected, &scratch);
        for (all, expected) |x, y| try t.expectEqual(y, math.roundBF16(math.roundBF16(x + 0.125) - 0.125));
    }
}

fn hpleFixture(dir: std.Io.Dir, suffix: []const u8, tail: usize) !void {
    const h =
        \\{"model_family":"deepseek_v41_engram","layer_idx":14,"num_rows":3,"dim":256,
        \\"block_size":128,"n_blocks":2,"bpw":2.0,"seed":777,"code_bytes_per_row":64,
        \\"scale_bytes_per_row":4,"row_bytes":68,"data_offset":256}
    ;
    var bytes: [256 + 3 * 68]u8 = @splat(0);
    bytes[0..8].* = "HPLE0001".*;
    std.mem.writeInt(u32, bytes[8..12], h.len, .little);
    @memcpy(bytes[12..][0..h.len], h);
    // All codes equal: only coefficient zero of each inverse Hadamard is
    // nonzero. Distinguish the final row and its two differently scaled blocks.
    const row = bytes[256 + 2 * 68 ..];
    @memset(row[0..32], 0xff);
    @memset(row[32..64], 0x55);
    std.mem.writeInt(u16, row[64..66], 0x4000, .little);
    std.mem.writeInt(u16, row[66..68], 0x3800, .little);
    try dir.writeFile(t.io, .{ .sub_path = suffix, .data = bytes[0 .. bytes.len - tail] });
}

test "V4.1 HPLE stores direct 256-wide local rows, no second hash; checks layer, dimensions and EOF" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try hpleFixture(tmp.dir, "layer14.hple", 0);
    try hpleFixture(tmp.dir, "truncated.hple", 1);
    const path = try tmp.dir.realPathFileAlloc(t.io, "layer14.hple", t.allocator);
    defer t.allocator.free(path);
    const truncated = try tmp.dir.realPathFileAlloc(t.io, "truncated.hple", t.allocator);
    defer t.allocator.free(truncated);
    try t.expectError(error.WrongEngramHpleLayer, model.HpleRows.open(t.io, t.allocator, path, 1, 3, 256));
    try t.expectError(error.InvalidHpleLayout, model.HpleRows.open(t.io, t.allocator, path, 14, 3, 128));
    try t.expectError(error.InvalidHpleLayout, model.HpleRows.open(t.io, t.allocator, path, 14, 2, 256));
    try t.expectError(error.TruncatedFile, model.HpleRows.open(t.io, t.allocator, truncated, 14, 3, 256));
    var table = try model.HpleRows.open(t.io, t.allocator, path, 14, 3, 256);
    defer table.close();
    const view = table.view();
    try view.check(3, 256);
    var values: [256]f32 = undefined;
    try view.read(1, &values);
    for (values) |x| try t.expectEqual(@as(f32, 0), x);
    // Graph's V41 gather supplies a *local* direct row. token=2 maps to 1,
    // missing lag pads with map[0] = 1, so (1 ^ 3) % 3 selects row 2.
    const hash = try engram.V41Hash.init(.{
        .layer_ids = &.{14},
        .num_embeddings = &.{3},
        .max_ngram_size = 2,
        .vocab_size = 3,
        .n_heads = 1,
        .head_dim = 256,
        .pad_token_id = 0,
        .compressed_vocab_size = 2,
    }, 0, &.{ 1, 0, 1 }, &.{ 1, 3 });
    const gather: engram.V41Weights = .{
        .table = view,
        .multipliers = &.{ 1, 3 },
        .wkv = undefined, // gather only, not injection
        .q_weight = &.{},
        .k_weight = &.{},
    };
    try gather.gather(&hash, &.{2}, &values);
    const norm: f32 = 0.08838834764831844;
    try t.expectApproxEqAbs(128 * 1.5104 * norm * 2, values[0], 0.00001);
    try t.expectApproxEqAbs(-128 * 0.4528 * norm * 0.5, values[128], 0.00001);
    for (values, 0..) |x, i| if (i % 128 != 0) try t.expectEqual(@as(f32, 0), x);
    try t.expectError(error.InvalidShape, view.read(3, &values));
}

pub fn deviceWeightsParity(kind: @import("deepseek_v41_accel.zig").Kind) !void {
    const accel = @import("deepseek_v41_accel.zig");
    const cfg = @import("deepseek_fixture.zig").cfg;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var file: ShardFile = .{};
    defer file.deinit();
    const width = 128;
    const rates = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 };
    for (rates) |rate| {
        var name: [8]u8 = undefined;
        try file.packedMatrix(try std.fmt.bufPrint(&name, "p{d}", .{rate}), width, 2 * width, rate, -0.125, true);
        try file.packedMatrix(try std.fmt.bufPrint(&name, "g{d}", .{rate}), width, width, rate, 0.125, true);
    }
    const values = try file.add("projection", "weight", "BF16", 2, &.{ 3, 5 });
    for (0..15) |i| std.mem.writeInt(u16, values[i * 2 ..][0..2], 0x3e00 + @as(u16, @intCast(i * 19)), .little);
    const fp8 = try file.add("main", "weight", "F8_E4M3", 1, &.{ 2, 3 });
    @memcpy(fp8, &[_]u8{ 0x38, 0xb0, 0x40, 0x00, 0x01, 0x7e });
    (try file.add("main", "scale", "F8_E8M0", 1, &.{ 1, 1 }))[0] = 126;
    try file.save(tmp.dir, "routed-00.safetensors");
    const root = try pathOf(&tmp);
    defer t.allocator.free(root);
    var cp = try checkpoint.Checkpoint.openFiles(t.allocator, root, &.{"routed-00.safetensors"});
    defer cp.deinit();
    var c = cfg;
    c.hidden_size = width;
    c.vocab_size = 512;
    c.moe_intermediate_size = width;
    c.n_routed_experts = 384;
    c.num_experts_per_tok = 6;
    const ctx = try accel.Context.init(t.allocator, c, 32, kind);
    defer ctx.deinit();
    try ctx.enableCompute(c, 3 * width);
    const dev = &ctx.compute_ops.?;
    dev.slab_limit = 512 * 1024;
    var x: [width]f32 = undefined;
    for (&x, 0..) |*val, i| val.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 23)) - 11)) / 32;
    var storage: [rates.len]model.ScalarProjection = undefined;
    for (rates, &storage) |rate, *store| {
        var name: [8]u8 = undefined;
        const w = try cp.exl3Weight(try std.fmt.bufPrint(&name, "p{d}", .{rate}), width, 2 * width);
        const cpu = try model.ScalarProjection.init(w);
        const lin = cpu.linear();
        var expected: [2 * width]f32 = undefined;
        var actual: [2 * width]f32 = undefined;
        lin.project(&x, &expected);
        try dev.project(.f32, lin, 0, &x, &actual);
        for (expected, actual) |want, got| try t.expectApproxEqAbs(want, got, 1e-4);
        // Force two output chunks and exercise nonzero first rows.
        dev.slab_limit = 40 * 1024;
        if (rate == 16) {
            try dev.project(.f32, lin, 0, &x, &actual);
            for (expected, actual) |want, got| try t.expectApproxEqAbs(want, got, 1e-4);
        }
        dev.slab_limit = 512 * 1024;
        try dev.project(.bf16, lin, width, &x, actual[0..width]);
        for (expected[width..], actual[0..width]) |want, got| try t.expectEqual(math.roundBF16(want), got);
        store.* = try model.ScalarProjection.init(try cp.exl3Weight(try std.fmt.bufPrint(&name, "g{d}", .{rate}), width, width));
    }

    const bf16 = cp.find("projection.weight").?;
    const dense: math.Linear = .{ .rows = 3, .cols = 5, .storage = .{ .bf16_le = bf16.tensor.bytes } };
    var expected_bf16: [3]f32 = undefined;
    var actual_bf16: [3]f32 = undefined;
    math.Precision.bf16.project(dense, x[0..5], &expected_bf16);
    try dev.project(.bf16, dense, 0, x[0..5], &actual_bf16);
    try t.expectEqualSlices(f32, &expected_bf16, &actual_bf16);
    try t.expectEqual(@as(u32, 1), try dev.head(dense, .bf16, x[0..5], 1, 3, 2, null));
    try dev.draftMain(.{ .fp8 = .{ .weight = cp.find("main.weight").?, .scale = cp.find("main.scale").? } }, &.{ 1, 1, 1 }, actual_bf16[0..2]);
    try t.expectEqualSlices(f32, &.{ 1.25, 224.0009765625 }, actual_bf16[0..2]);

    const experts = try t.allocator.alloc(moe.V41Expert, c.n_routed_experts);
    defer t.allocator.free(experts);
    const bias = try t.allocator.alloc(f32, experts.len);
    defer t.allocator.free(bias);
    @memset(bias, 0);
    const router = try t.allocator.alloc(f32, experts.len * width);
    defer t.allocator.free(router);
    @memset(router, 0);
    for (experts, 0..) |*e, i| e.* = .{
        .gate = storage[i % rates.len].linear(),
        .up = storage[(i + 1) % rates.len].linear(),
        .down = storage[(i + 3) % rates.len].linear(),
    };
    // Select across slab boundaries; equal scores must retain lower IDs.
    for ([_]usize{ 1, 19, 57, 91, 225, 333, 370 }) |i| bias[i] = 2;
    const ff: moe.V41Weights = .{
        .router = math.Linear.dense(experts.len, width, router),
        .selection_bias = bias,
        .experts = experts,
        .shared = experts[3],
    };
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const scratch = try moe.V41Weights.Scratch.init(arena.allocator(), c);
    var expected_moe: [width]f32 = undefined;
    var actual_moe: [width]f32 = undefined;
    try ff.forward(c, .f32, &x, &expected_moe, scratch);
    try dev.mixture(ff, c, .f32, &x, &actual_moe);
    for (expected_moe, actual_moe) |want, got| try t.expectApproxEqAbs(want, got, 1e-4);
    try ff.forward(c, .bf16, &x, &expected_moe, scratch);
    try dev.mixture(ff, c, .bf16, &x, &actual_moe);
    for (expected_moe, actual_moe) |want, got| try t.expectApproxEqAbs(want, got, 1e-3);
    try packedGraphParity(arena.allocator(), kind, ff, &storage);
}

fn packedGraphParity(a: std.mem.Allocator, kind: @import("deepseek_v41_accel.zig").Kind, ff: moe.V41Weights, packed_weights: []const model.ScalarProjection) !void {
    const f = @import("deepseek_forward.zig");
    const accel = @import("deepseek_v41_accel.zig");
    const h = 128;
    var c = @import("deepseek_fixture.zig").cfg;
    c.hidden_size = h;
    c.vocab_size = h;
    c.head_dim = 32;
    c.index_head_dim = 32;
    c.q_lora_rank = h;
    c.o_groups = 1;
    c.o_lora_rank = h;
    c.moe_intermediate_size = h;
    c.n_routed_experts = ff.experts.len;
    c.num_experts_per_tok = 6;
    c.engram = null;

    const data = try a.alloc(f32, h * h);
    for (data, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / h) % 17)) - 8)) / 256;
    const fn_data = try a.alloc(f32, 24 * 4 * h);
    @memcpy(fn_data, data[0..fn_data.len]);
    const one: *const [h]f32 = &@as([h]f32, @splat(1));
    const sink: []const f32 = &.{ 0.33, -0.5, 0.0625, -0.125 };
    const hc: f.HyperConnection = .{ .function = f.Linear.dense(24, 4 * h, fn_data), .base = @splat(0.125), .scale = .{ 0.25, 1.0, 0.5 } };
    const layers = try a.alloc(f.LayerWeights, c.num_hidden_layers);
    for (layers, 0..) |*l, i| {
        const layout = c.layerLayout(i);
        l.* = .{
            .attn_hc = hc,
            .ffn_hc = hc,
            .attn_norm = one,
            .ffn_norm = one,
            .attention = .{
                .q_a = packed_weights[i].linear(),
                .q_norm = one,
                .q_b = packed_weights[i + 1].linear(),
                .kv = f.Linear.dense(32, h, data[0 .. 32 * h]),
                .kv_norm = one[0..32],
                .sink = sink,
                .o_a = packed_weights[i + 2].linear(),
                .o_b = packed_weights[i + 3].linear(),
                .compressor = if (layout.kv_source == i) .{
                    .kv = f.Linear.dense(32, h, data[0 .. 32 * h]),
                    .gate = if (layout.ratio == 2) f.Linear.dense(32, h, data[0 .. 32 * h]) else null,
                    .norm = one[0..32],
                    .index_key = f.Linear.dense(32, 32, data[0 .. 32 * 32]),
                    .index_norm = one[0..32],
                } else null,
                .indexer = if (layout.index_source == i) .{
                    .q_b = f.Linear.dense(64, h, data[0 .. 64 * h]),
                    .weight = f.Linear.dense(2, h, data[0 .. 2 * h]),
                } else null,
            },
            .moe = ff,
        };
    }
    const graph = try f.Graph.init(c, .{ .layers = layers, .embed = f.Rows.dense(h, h, data), .head = packed_weights[8].linear(), .norm = one });
    const ctx = try accel.Context.init(a, c, 8, kind);
    defer ctx.deinit();
    try ctx.enableCompute(c, 0);
    try ctx.compute_ops.?.checkCapacity(graph, &.{}, null);
    var cpu = try graph.newState(a, 8, .bf16_attention_quantized);
    defer cpu.deinit();
    var gpu = try graph.newState(a, 8, .bf16_attention_quantized);
    defer gpu.deinit();
    gpu.setExecutor(ctx.graphExecutor());
    gpu.setAttentionExecutor(ctx.executor());
    var expected: [3 * h]f32 = undefined;
    var actual: [3 * h]f32 = undefined;
    var cpu_ids: [3]u32 = undefined;
    var gpu_ids: [3]u32 = undefined;
    const inputs = &[_]u32{ 3, 77, 12 };
    try cpu.forward(inputs, .{ .logits = &expected, .greedy = .{ .ids = &cpu_ids } });
    try gpu.forward(inputs, .{ .logits = &actual, .greedy = .{ .ids = &gpu_ids } });
    var worst: f32 = 0;
    for (expected, actual) |want, got| {
        try t.expectApproxEqAbs(want, got, 1e-3);
        worst = @max(worst, @abs(want - got));
    }
    try t.expectEqualSlices(u32, &cpu_ids, &gpu_ids);
    if (builtin.mode == .fast) {
        const continuation = &[_]u32{ 19, 53, 56, 90, 7 };
        var ref: [continuation.len]u32 = undefined;
        var got: [continuation.len]u32 = undefined;
        const clock = std.Io.Clock.Timestamp;
        const start_cpu = clock.now(t.io, .awake);
        try cpu.forward(continuation, .{ .greedy = .{ .ids = &ref } });
        const cpu_ns: f64 = @floatFromInt(start_cpu.untilNow(t.io).raw.toNanoseconds());
        const start_gpu = clock.now(t.io, .awake);
        try gpu.forward(continuation, .{ .greedy = .{ .ids = &got } });
        const gpu_ns: f64 = @floatFromInt(start_gpu.untilNow(t.io).raw.toNanoseconds());
        try t.expectEqualSlices(u32, &ref, &got);
        const divisor = continuation.len * std.time.ns_per_ms;
        std.debug.print("deepseek packed flash-1214 {s}: max |logit diff|={e:.3}, greedy={d}/{d}, warm CPU={d:.3} ms/token GPU={d:.3} ms/token ({d:.3}x)\n", .{
            @tagName(kind), worst, inputs.len + continuation.len, inputs.len + continuation.len, cpu_ns / divisor, gpu_ns / divisor, cpu_ns / gpu_ns,
        });
    }
}

test "deepseek Flash-1214 Metal target and SAM to DSpark parity" {
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    try @import("deepseek_cpu_test.zig").cascadeParity(.metal);
}

test "deepseek Flash-1214 Vulkan target and SAM to DSpark parity" {
    if (!@import("vulkan.zig").enabled) return error.SkipZigTest;
    @import("deepseek_cpu_test.zig").cascadeParity(.vulkan) catch |err| switch (err) {
        error.VulkanUnavailable => return error.SkipZigTest,
        else => return err,
    };
}

test "deepseek Metal BF16 and mixed-bit EXL3 sharded device weights" {
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    try deviceWeightsParity(.metal);
}

test "deepseek Vulkan BF16 and mixed-bit EXL3 sharded device weights" {
    if (!@import("vulkan.zig").enabled) return error.SkipZigTest;
    deviceWeightsParity(.vulkan) catch |err| switch (err) {
        error.VulkanUnavailable => return error.SkipZigTest,
        else => return err,
    };
}
