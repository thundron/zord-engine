//! Core test root and executable-code probe for freestanding object builds.
const std = @import("std");
const builtin = @import("builtin");
const ir = @import("ir.zig");
const caps = @import("caps.zig");
const quant = @import("quant_codec.zig");
const registry = @import("codecs/registry.zig");
const fusion = @import("fusion.zig");
const graph_exec = @import("graph_exec.zig");
const schedule = @import("schedule.zig");
const verdict_cache = @import("verdict_cache.zig");
const placement = @import("placement.zig");
const Allocator = std.mem.Allocator;

fn fixtureDevice() caps.DeviceCaps {
    return .{
        .fingerprint = .{ .backend = .vulkan, .device_index = 0, .arch_hash = 9, .driver_hash = 5, .compiler_hash = 1 },
        .compute_units = .init(7, .pinned),
        .warp_size = .init(8, .pinned),
        .max_workgroup_threads = .init(24, .pinned),
        .shared_mem_bytes = .init(1536, .pinned),
        .vram_bytes = .init(4096, .pinned),
        .unified_memory = .init(false, .pinned),
        .supports_fp16 = .init(true, .pinned),
        .supports_bf16 = .init(false, .pinned),
        .supports_int_dot4 = .init(false, .pinned),
        .supports_hw_fp8 = .init(false, .pinned),
        .supports_hw_fp4 = .init(false, .pinned),
        .supports_subgroups = .init(true, .pinned),
        .supports_external_mem_p2p = .init(false, .pinned),
        .dram_bw_gbs = .init(90, .measured),
        .l2_bw_gbs = .init(110, .measured),
        .shared_bw_gbs = .init(420, .measured),
        .launch_overhead_us = .init(3, .measured),
        .graph_launch_overhead_us = .init(1, .measured),
        .fp16_tflops = .init(7, .measured),
    };
}

fn require(ok: bool) !void {
    if (!ok) return error.IntegrationCheckFailed;
}

fn value(graph: *ir.Graph, dims: []const u64, kind: ir.ValueKind) !ir.ValueId {
    return graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(dims), .kind = kind });
}

fn checkCore(a: Allocator) !void {
    const codec = registry.lookup(.gguf_q4_0) orelse return error.CodecMissing;
    try require(codec.geometry.block_bytes == 18 and codec.geometry.block_elems == 32);
    var block: [18]u8 = @splat(0xf0);
    std.mem.writeInt(u16, block[0..2], 0x3c00, .little); // scale 1
    var decoded: [32]f32 = undefined;
    try codec.dequant_row.?(&block, &decoded);
    try require(decoded[0] == -8 and decoded[15] == -8 and decoded[16] == 7 and decoded[31] == 7);
    if (codec.dequant_row.?(block[0..17], &decoded)) |_| return error.IntegrationCheckFailed else |err| {
        try require(err == error.InvalidBufferSize);
    }

    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const input = try value(&graph, &.{ 2, 32 }, .input);
    const bias_input = try value(&graph, &.{4}, .input);
    const bias = try value(&graph, &.{4}, .activation);
    const codec_id = @backingInt(codec.id);
    const weight = try graph.addValue(.{
        .id = undefined,
        .kind = .weight,
        .dtype = .packed_quant,
        .codec_id = codec_id,
        .shape = .fromStatic(&.{ 4, 32 }),
        .storage_bytes = try codec.geometry.rowBytes(32) * 4,
    });
    const unpacked = try value(&graph, &.{ 4, 32 }, .activation);
    const product = try value(&graph, &.{ 2, 4 }, .activation);
    const sum = try value(&graph, &.{ 2, 4 }, .activation);
    const output = try value(&graph, &.{ 2, 4 }, .activation);
    const product_node = try graph.addNode(.{ .matmul = .{} }, &.{ input, unpacked }, product);
    _ = try graph.addNode(.{ .codec_unpack = .{ .codec_id = codec_id } }, &.{weight}, unpacked);
    _ = try graph.addNode(.{ .binary = .add }, &.{ product, bias }, sum);
    _ = try graph.addNode(.{ .unary = .relu }, &.{sum}, output);
    const bias_node = try graph.addNode(.{ .unary = .neg }, &.{bias_input}, bias);
    try graph.graph_outputs.append(a, output);

    var space = try fusion.discover(a, &graph);
    defer space.deinit();
    var selected = try space.makePlan(a, .maximal);
    defer selected.deinit();
    var rewritten = try space.apply(a, &selected);
    defer rewritten.deinit();
    try rewritten.graph.validate();
    const contraction = rewritten.node_map[product_node];
    const bias_producer = rewritten.node_map[bias_node];
    try require(rewritten.hooks[contraction].prologues[1].?.op.codec_unpack.codec_id == codec_id);
    try require(rewritten.value_map[unpacked] == ir.invalid_id and rewritten.value_map[product] == ir.invalid_id);

    var execution = try graph_exec.ScratchPlan.init(a, &rewritten.graph, &.{});
    defer execution.deinit();
    try require(execution.steps.len == 2 and execution.steps[0].node == bias_producer and execution.steps[1].node == contraction);
    try require(std.mem.eql(ir.NodeId, execution.steps[1].wait_for, &.{bias_producer}));
    try require(execution.ranges[rewritten.value_map[output]].?.bytes == 32);
    try require(execution.arena.bytes == 48); // the bias and output overlap in lifetime

    const device = fixtureDevice();
    const key: schedule.ShapeKey = .{
        .template = .matmul_tiled,
        .m = 2,
        .n = 4,
        .k = 32,
        .rhs_codec_id = codec_id,
        .rhs_block_elems = codec.geometry.block_elems,
        .rhs_block_bytes = codec.geometry.block_bytes,
        .epilogue_hash = rewritten.hookSignature(contraction),
    };
    try require(key.epilogue_hash != 0);
    const finalists = try schedule.generate(a, &device, key, 3);
    defer a.free(finalists);
    try require(finalists.len != 0 and finalists[0].candidate.fitsShape(key));
    try require(finalists[0].estimate.roof_us > 0);

    var cache = verdict_cache.VerdictCache.init(a);
    defer cache.deinit();
    // Inject a fixture measurement, deliberately independent of the estimate.
    try cache.put(key, device.fingerprint, .{ .candidate = finalists[0].candidate, .median_us = 9 });
    const bytes = try cache.toBytes(a);
    defer a.free(bytes);
    var snapshot = verdict_cache.VerdictCache.init(a);
    defer snapshot.deinit();
    try snapshot.fromBytes(bytes);
    const measured = snapshot.get(key, device.fingerprint) orelse return error.IntegrationCheckFailed;
    try require(measured.median_us == 9);
    bytes[bytes.len - 1] ^= 1;
    if (snapshot.fromBytes(bytes)) |_| return error.IntegrationCheckFailed else |err| {
        try require(err == error.CorruptCacheChecksum and snapshot.count() == 1);
    }
    var budget = verdict_cache.TuningBudget.start(100, 25);
    try require(!budget.exhausted(124) and budget.exhausted(125));

    const topology: caps.MachineTopology = .{
        .devices = &.{device},
        .links = &.{
            .{ .src_device = 0, .dst_device = placement.host_endpoint, .kind = .host_staged, .bw_gbs = .init(20, .measured), .latency_us = .init(4, .measured) },
            .{ .src_device = placement.host_endpoint, .dst_device = 0, .kind = .host_staged, .bw_gbs = .init(20, .measured), .latency_us = .init(4, .measured) },
        },
        .host_ram_bytes = .init(2048, .pinned),
        .host_ram_bw_gbs = .init(30, .measured),
        .nvme_read_bw_gbs = .init(0, .pinned),
        .cpu_cores = .init(2, .pinned),
        .cpu_simd_bits = .init(64, .pinned),
    };
    const contraction_timings = [1]?placement.NodeTiming{.{ .us = measured.median_us }};
    const bias_timings = [1]?placement.NodeTiming{.{ .us = 1 }};
    var timings: [2]placement.NodeTimings = undefined;
    timings[contraction] = .{ .devices = &contraction_timings, .host_cpu = .{ .us = 50 } };
    timings[bias_producer] = .{ .devices = &bias_timings, .host_cpu = .{ .us = 5 } };
    var homes = try placement.solvePlacement(a, &rewritten.graph, &topology, &timings, .{});
    defer homes.deinit(a);
    try require(homes.estimated_step_us == 10 and homes.host_ram_used_bytes == 0);
    try require(homes.nodes[contraction].target.device == 0 and homes.nodes[bias_producer].target.device == 0);
    try require(homes.tensor_domains[rewritten.value_map[weight]].device == 0);
    try require(homes.device_used_bytes[0] == 256 + 16 + 16 + 72 + 32);
}

test "packed graph: fusion, scratch, silicon shortlist, verdict snapshot, and placement" {
    try checkCore(std.testing.allocator);
}

test "integrated core resources unwind on allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkCore, .{});
}

test {
    _ = ir;
    _ = caps;
    _ = quant;
    _ = registry;
    _ = fusion;
    _ = graph_exec;
    _ = schedule;
    _ = verdict_cache;
    _ = placement;
}

// Export a real call path, rather than only testing that dead declarations
// parse when the target omits a host runtime. Storage is provided by the caller.
comptime {
    if (builtin.os.tag == .freestanding)
        @export(&freestandingProbe, .{ .name = "zord_core_probe" });
}

fn freestandingProbe(memory: [*]u8, len: usize) callconv(.c) u8 {
    var fixed = std.heap.FixedBufferAllocator.init(memory[0..len]);
    checkCore(fixed.allocator()) catch return 1;
    return 0;
}
