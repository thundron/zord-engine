//! Asset-free, mixed-dtype fixtures reproducible against the NumPy reference.
const std = @import("std");
const q = @import("vision_qwen4.zig");
const d = @import("vision_deepseek.zig");
const c = @import("vision_common.zig");
const st = @import("safetensors.zig");
const t = std.testing;

const TensorSpec = struct { name: []const u8, shape: []const usize };

fn shard(tmp: *t.TmpDir, specs: []const TensorSpec) ![]u8 {
    const path = "vision.safetensors";
    var header = std.Io.Writer.Allocating.init(t.allocator);
    defer header.deinit();
    var bytes = std.Io.Writer.Allocating.init(t.allocator);
    defer bytes.deinit();
    try bytes.writer.writeAll("\x00\x00\x00\x00\x00\x00\x00\x00");
    try header.writer.writeByte('{');
    var offset: usize = 0;
    for (specs, 0..) |spec, j| {
        if (j != 0) try header.writer.writeByte(',');
        const dtype: st.DType = switch (j % 3) {
            0 => .bf16,
            1 => .f16,
            else => .f32,
        };
        const tag = switch (dtype) {
            .bf16 => "BF16",
            .f16 => "F16",
            else => "F32",
        };
        try header.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ spec.name, tag });
        var count: usize = 1;
        for (spec.shape, 0..) |n, i| {
            if (i != 0) try header.writer.writeByte(',');
            try header.writer.print("{d}", .{n});
            count *= n;
        }
        const end = offset + count * dtype.byteSize();
        try header.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        offset = end;
    }
    try header.writer.writeByte('}');
    // Force an odd payload offset to exercise unaligned FP32/BF16/F16 loads.
    if (header.written().len % 2 == 0) try header.writer.writeByte(' ');
    try bytes.writer.writeAll(header.written());
    for (specs, 0..) |spec, j| {
        var count: usize = 1;
        for (spec.shape) |n| count *= n;
        var seed: usize = 0;
        for (spec.name, 1..) |ch, i| seed += i * ch;
        seed %= 97;
        for (0..count) |ix| {
            var v = (@as(f32, @floatFromInt((ix * 17 + seed + ix / 9) % 31)) - 15) / 64;
            if (std.mem.indexOf(u8, spec.name, "norm") != null and std.mem.endsWith(u8, spec.name, ".weight")) v += 1;
            var cell: [4]u8 = undefined;
            const dtype: st.DType = switch (j % 3) {
                0 => .bf16,
                1 => .f16,
                else => .f32,
            };
            const bits: u32 = @bitCast(v);
            switch (dtype) {
                .bf16 => std.mem.writeInt(u16, cell[0..2], @intCast(bits >> 16), .little),
                .f16 => std.mem.writeInt(u16, cell[0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                .f32 => std.mem.writeInt(u32, &cell, bits, .little),
                else => unreachable,
            }
            try bytes.writer.writeAll(cell[0..dtype.byteSize()]);
        }
    }
    const contents = try bytes.toOwnedSlice();
    defer t.allocator.free(contents);
    std.mem.writeInt(u64, contents[0..8], header.written().len, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = path, .data = contents });
    return std.Io.Dir.path.join(t.allocator, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path, path });
}

fn fill(x: []f32) void {
    for (x, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 7 % 31)) - 15) / 16;
}

test "Qwen4 tiny block, both merger norms, mixed dtypes, and isolated temporal spans" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const cfg: q.Config = .{ .depth = 1, .hidden_size = 4, .intermediate_size = 5, .num_heads = 1, .patch_size = 1, .num_position_embeddings = 9, .out_hidden_size = 3 };
    const grids: [2]c.Grid = .{ .{ .t = 2, .h = 2, .w = 4 }, .{ .t = 1, .h = 2, .w = 2 } };
    var patches: [20 * 6]f32 = undefined;
    fill(&patches);
    for ([_]usize{ 4, 16 }, [2][15]f32{
        .{ -0.28451052, 0.03551319, -0.15854846, -0.47559291, 0.39682403, -0.17744190, -0.32823500, -0.15300579, -0.20550698, -0.29980057, 0.13965738, -0.15061176, -0.21924292, -0.14764455, 0.00677243 },
        .{ -0.23112649, -0.07920784, -0.18513298, -0.43172431, 0.20698272, -0.21489599, -0.31808388, -0.15485114, -0.22041684, -0.30047980, 0.06084135, -0.13172379, -0.25221789, -0.08785369, -0.04912922 },
    }) |width, golden| {
        const path = try shard(&tmp, &.{
            .{ .name = "patch_embed.proj.weight", .shape = &.{ 4, 3, 2, 1, 1 } },
            .{ .name = "patch_embed.proj.bias", .shape = &.{4} },
            .{ .name = "pos_embed.weight", .shape = &.{ 9, 4 } },
            .{ .name = "merger.norm.weight", .shape = &.{width} },
            .{ .name = "merger.norm.bias", .shape = &.{width} },
            .{ .name = "merger.linear_fc1.weight", .shape = &.{ 16, 16 } },
            .{ .name = "merger.linear_fc1.bias", .shape = &.{16} },
            .{ .name = "merger.linear_fc2.weight", .shape = &.{ 3, 16 } },
            .{ .name = "merger.linear_fc2.bias", .shape = &.{3} },
            .{ .name = "blocks.0.norm1.weight", .shape = &.{4} },
            .{ .name = "blocks.0.norm1.bias", .shape = &.{4} },
            .{ .name = "blocks.0.norm2.weight", .shape = &.{4} },
            .{ .name = "blocks.0.norm2.bias", .shape = &.{4} },
            .{ .name = "blocks.0.attn.qkv.weight", .shape = &.{ 12, 4 } },
            .{ .name = "blocks.0.attn.qkv.bias", .shape = &.{12} },
            .{ .name = "blocks.0.attn.proj.weight", .shape = &.{ 4, 4 } },
            .{ .name = "blocks.0.attn.proj.bias", .shape = &.{4} },
            .{ .name = "blocks.0.mlp.linear_fc1.weight", .shape = &.{ 5, 4 } },
            .{ .name = "blocks.0.mlp.linear_fc1.bias", .shape = &.{5} },
            .{ .name = "blocks.0.mlp.linear_fc2.weight", .shape = &.{ 4, 5 } },
            .{ .name = "blocks.0.mlp.linear_fc2.bias", .shape = &.{4} },
        });
        defer a.free(path);
        var encoder = try q.Encoder.open(a, path, cfg);
        defer encoder.deinit();
        try t.expectEqual(width, encoder.merger_norm.width);
        try t.expectError(error.InvalidVisionPatchShape, encoder.encode(a, patches[1..], &grids));
        var features = try encoder.encode(a, &patches, &grids);
        defer features.deinit(a);
        try t.expectEqual(5, features.rows);
        try t.expectEqual(3, features.width);
        for (features.values, golden) |actual, expected| try t.expectApproxEqAbs(expected, actual, 3e-6);
        var wrong_cfg = cfg;
        wrong_cfg.num_position_embeddings = 16;
        try t.expectError(error.InvalidVisionTensorShape, q.Encoder.open(a, path, wrong_cfg));
        // Encode the first of two frames alone: identical to its prefix result
        // up to kernel tiling/reduction noise, with no cross-frame attention.
        var first = try encoder.encode(a, patches[0..48], &.{.{ .t = 1, .h = 2, .w = 4 }});
        defer first.deinit(a);
        for (first.values, features.values[0..6]) |actual, expected| try t.expectApproxEqAbs(expected, actual, 1e-6);
    }
}

test "DeepSeek tiny block, channel-first unfold/padding, and image sentinels" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try shard(&tmp, &.{
        .{ .name = "vision.patch_embed.proj.weight", .shape = &.{ 4, 3 } },
        .{ .name = "vision.patch_embed.proj.bias", .shape = &.{4} },
        .{ .name = "vision.norm.weight", .shape = &.{4} },
        .{ .name = "aligner.w1.weight", .shape = &.{ 3, 16 } },
        .{ .name = "aligner.w1.bias", .shape = &.{3} },
        .{ .name = "aligner.w2.weight", .shape = &.{ 3, 3 } },
        .{ .name = "aligner.w2.bias", .shape = &.{3} },
        .{ .name = "image_start", .shape = &.{3} },
        .{ .name = "image_end", .shape = &.{3} },
        .{ .name = "image_newline", .shape = &.{3} },
        .{ .name = "vision.blocks.0.norm1.weight", .shape = &.{4} },
        .{ .name = "vision.blocks.0.norm2.weight", .shape = &.{4} },
        .{ .name = "vision.blocks.0.attn.wqkv.weight", .shape = &.{ 12, 4 } },
        .{ .name = "vision.blocks.0.attn.wqkv.bias", .shape = &.{12} },
        .{ .name = "vision.blocks.0.attn.wo.weight", .shape = &.{ 4, 4 } },
        .{ .name = "vision.blocks.0.attn.wo.bias", .shape = &.{4} },
        .{ .name = "vision.blocks.0.mlp.w1.weight", .shape = &.{ 10, 4 } },
        .{ .name = "vision.blocks.0.mlp.w2.weight", .shape = &.{ 4, 5 } },
    });
    defer a.free(path);
    const cfg: d.Config = .{ .num_hidden_layers = 1, .hidden_size = 4, .num_attention_heads = 1, .intermediate_size = 5, .patch_size = 1, .downsample_ratio = 2, .max_image_tokens = 50, .min_pixels = 0, .out_hidden_size = 3 };
    var encoder = try d.Encoder.open(a, path, cfg);
    defer encoder.deinit();
    var patches: [30]f32 = undefined;
    fill(&patches);
    const grids: [2]c.Grid = .{ .{ .t = 1, .h = 3, .w = 3 }, .{ .t = 1, .h = 1, .w = 1 } };
    var features = try encoder.encodeImageBlocks(a, &patches, &grids);
    defer features.deinit(a);
    try t.expectEqual(12, features.rows);
    try t.expectEqual(3, features.width);
    const golden = [_]f32{
        -0.0625,     0.203125,   -0.015625,   -0.07011326, 0.11782551, -0.18260023, -0.13423367, 0.13301580, -0.12250316, 0,       -0.21875, 0.046875,
        -0.14488906, 0.07720525, -0.11027491, -0.18003935, 0.07389706, -0.08084421, 0,           -0.21875,   0.046875,    0.21875, 0,        -0.21875,
        -0.0625,     0.203125,   -0.015625,   -0.17189014, 0.09111373, -0.09308633, 0,           -0.21875,   0.046875,    0.21875, 0,        -0.21875,
    };
    for (features.values, golden) |actual, expected| try t.expectApproxEqAbs(expected, actual, 2e-6);
    var plain = try encoder.encode(a, &patches, &grids);
    defer plain.deinit(a);
    try t.expectEqual(5, plain.rows);
    for ([_]usize{ 1, 2, 4, 5, 9 }, 0..) |sample, i| try t.expectEqualSlices(f32, features.values[sample * 3 ..][0..3], plain.values[i * 3 ..][0..3]);
    try t.expectError(error.DeepSeekVisionStillImagesOnly, encoder.encode(a, &patches, &.{.{ .t = 2, .h = 1, .w = 1 }}));
}
