const std = @import("std");
const native = @import("quantize.zig");
const vulkan = @import("quantize_vulkan.zig");

test "Vulkan native EXL3 trellis words agree with Zig Viterbi for all rates" {
    const t = std.testing;
    var gpu = try vulkan.Encoder.init(t.allocator, 33);
    defer gpu.deinit(t.allocator);
    var inputs: [33 * native.tile_values]f32 = undefined;
    for (&inputs, 0..) |*x, i| {
        const f: f32 = @floatFromInt(i);
        x.* = @sin(f * 0.173) + 0.13 * @cos(f * 0.37);
    }
    for (native.supported_rates_x2) |rate| {
        const rows: usize = if (rate == 5) 33 else 2;
        const samples = inputs[0 .. rows * native.tile_values];
        var cpu = try native.quantizeTiles(t.allocator, samples, rate, .cpu);
        defer cpu.deinit();
        const actual = try t.allocator.alloc(u16, cpu.trellis.len);
        defer t.allocator.free(actual);
        try gpu.encode(samples, rate, actual);
        try t.expectEqualSlices(u16, cpu.trellis, actual);
        var reconstructed: [33 * native.tile_values]f32 = undefined;
        try native.dequantizeTiles(actual, rate, reconstructed[0..samples.len]);
        for (reconstructed[0..samples.len]) |x| try t.expect(std.math.isFinite(x));
    }
}
