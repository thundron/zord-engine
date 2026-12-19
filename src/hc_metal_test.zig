const std = @import("std");
const metal = @import("metal.zig");

const hidden = 2048;
const streams = 4;
const rank = 256;
const width = hidden * streams;

fn fillBf16(buffer: metal.Buffer, random: std.Random, exponent: u16, count: u16) void {
    for (std.mem.bytesAsSlice(u16, buffer.contents())) |*word| {
        const bits = random.int(u16);
        word.* = (bits & 0x807f) | ((exponent + (bits >> 7 & 0xff) % count) << 7);
    }
}

const TestGpu = struct {
    device: metal.Device,
    library: metal.Library,
    encoder: metal.Encoder,
    pipelines: std.ArrayList(metal.Pipeline) = .empty,
    buffers: std.ArrayList(metal.Buffer) = .empty,

    fn deinit(self: *TestGpu) void {
        const a = std.testing.allocator;
        for (self.pipelines.items) |p| p.deinit();
        for (self.buffers.items) |b| b.deinit();
        self.pipelines.deinit(a);
        self.buffers.deinit(a);
    }

    fn buffer(self: *TestGpu, comptime T: type, count: usize) !metal.Buffer {
        const b = try self.device.newBuffer(@sizeOf(T) * count);
        errdefer b.deinit();
        try self.buffers.append(std.testing.allocator, b);
        @memset(b.contents(), 0);
        return b;
    }

    fn launch(self: *TestGpu, name: [:0]const u8, buffers: []const metal.Buffer, params: anytype, group: usize, grid: metal.Size) !void {
        const p = try self.library.pipeline(self.device, name);
        errdefer p.deinit();
        try self.pipelines.append(std.testing.allocator, p);
        self.encoder.setPipeline(p);
        for (buffers, 0..) |b, i| self.encoder.setBuffer(i, b.binding());
        self.encoder.setBytes(buffers.len, std.mem.asBytes(&params));
        self.encoder.dispatchGroups(grid, .{ .width = group });
    }
};

test "native HC fast paths preserve baseline bits with and without residual and injection" {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer lib.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const cmd = try queue.commandBuffer();
    var gpu: TestGpu = .{ .device = device, .library = lib, .encoder = try cmd.encoder() };
    defer gpu.deinit();

    var rng = std.Random.DefaultPrng.init(0x10203040);
    const rnd = rng.random();
    const h = try gpu.buffer(u16, width);
    const w_norm = try gpu.buffer(u16, width);
    const delta = try gpu.buffer(u16, hidden);
    const gate = try gpu.buffer(f32, streams);
    const w_down = try gpu.buffer(u16, (rank + streams) * width);
    const w_up = try gpu.buffer(u16, width * rank);
    fillBf16(h, rnd, 117, 14);
    fillBf16(w_norm, rnd, 119, 8);
    fillBf16(delta, rnd, 118, 10);
    fillBf16(w_down, rnd, 114, 7);
    fillBf16(w_up, rnd, 118, 7);
    @memcpy(std.mem.bytesAsSlice(f32, gate.contents()), &[_]f32{ 0.125, 0.73, 1.12, 1.875 });

    const pair = struct { reference: metal.Buffer, fast: metal.Buffer };
    var checks: [8]pair = undefined;
    var check_count: usize = 0;
    const grid: metal.Size = .{ .width = 8, .height = streams };
    const norm_params = [3]u32{ hidden, hidden, @bitCast(@as(f32, 1e-6)) };
    const hc_params = [3]u32{ hidden, streams, rank };
    inline for (.{ false, true }) |residual| {
        const norm_ref = try gpu.buffer(u16, width);
        const norm_fast = try gpu.buffer(u16, width);
        checks[check_count] = .{ .reference = norm_ref, .fast = norm_fast };
        check_count += 1;
        if (residual) {
            const out_ref = try gpu.buffer(u16, width);
            const out_fast = try gpu.buffer(u16, width);
            checks[check_count] = .{ .reference = out_ref, .fast = out_fast };
            check_count += 1;
            try gpu.launch("qwen4_hc_residual_norm", &.{ h, w_norm, delta, gate, norm_ref, out_ref }, norm_params, 32, grid);
            try gpu.launch("qwen4_hc_residual_norm_parallel", &.{ h, w_norm, delta, gate, norm_fast, out_fast }, norm_params, 256, grid);
        } else {
            try gpu.launch("qwen4_hc_tiled_norm", &.{ h, w_norm, norm_ref }, norm_params, 32, grid);
            try gpu.launch("qwen4_hc_tiled_norm_parallel", &.{ h, w_norm, norm_fast }, norm_params, 256, grid);
        }
        const rows = if (residual) rank + streams else rank;
        const low_ref = try gpu.buffer(u16, rows);
        const low_fast = try gpu.buffer(u16, rows);
        checks[check_count] = .{ .reference = low_ref, .fast = low_fast };
        check_count += 1;
        const down_params = [2]u32{ width, rows };
        try gpu.launch("qwen4_gemv_bf16", &.{ norm_ref, w_down, low_ref }, down_params, 128, .{ .width = rows / 4 });
        try gpu.launch("qwen4_gemv_bf16_k8192", &.{ norm_fast, w_down, low_fast }, down_params, 32, .{ .width = rows });
        const mixed_ref = try gpu.buffer(u16, hidden);
        const mixed_fast = try gpu.buffer(u16, hidden);
        checks[check_count] = .{ .reference = mixed_ref, .fast = mixed_fast };
        check_count += 1;
        if (residual) {
            const inject_ref = try gpu.buffer(f32, streams);
            const inject_fast = try gpu.buffer(f32, streams);
            checks[check_count] = .{ .reference = inject_ref, .fast = inject_fast };
            check_count += 1;
            try gpu.launch("qwen4_hc_up_collapse_inject", &.{ norm_ref, low_ref, w_up, mixed_ref, inject_ref }, hc_params, 128, .{ .width = hidden / 16 });
            try gpu.launch("qwen4_hc_up_collapse_inject_streams", &.{ norm_fast, low_fast, w_up, mixed_fast, inject_fast }, hc_params, 128, .{ .width = hidden / 4 });
        } else {
            try gpu.launch("qwen4_hc_up_collapse", &.{ norm_ref, low_ref, w_up, mixed_ref }, hc_params, 128, .{ .width = hidden / 16 });
            try gpu.launch("qwen4_hc_up_collapse_streams", &.{ norm_fast, low_fast, w_up, mixed_fast }, hc_params, 128, .{ .width = hidden / 4 });
        }
    }
    gpu.encoder.end();
    _ = try cmd.submitAndWait();
    for (checks[0..check_count]) |check| {
        try std.testing.expectEqualSlices(u8, check.reference.contents(), check.fast.contents());
        // Catch a false pass where a launch wrote nothing.
        try std.testing.expect(std.mem.indexOfNone(u8, check.fast.contents(), &.{0}) != null);
    }
}
