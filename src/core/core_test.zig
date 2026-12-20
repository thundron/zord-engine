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

const GiB = 1 << 30;

fn layeredTopology(devices: []const caps.DeviceCaps, links: []const caps.LinkCaps, ram: u64) caps.MachineTopology {
    return .{
        .devices = devices,
        .links = links,
        .host_ram_bytes = .init(ram, .pinned),
        .host_ram_bw_gbs = .init(100, .measured),
        .nvme_read_bw_gbs = .init(7, .measured),
        .cpu_cores = .init(8, .queried),
        .cpu_simd_bits = .init(128, .queried),
    };
}

fn layerLink(src: u32, dst: u32, kind: caps.LinkKind, bw: f64, us: f64) caps.LinkCaps {
    return .{ .src_device = src, .dst_device = dst, .kind = kind, .bw_gbs = .init(bw, .measured), .latency_us = .init(us, .measured) };
}

fn checkLayerSplit(a: Allocator) !void {
    var devices: [2]caps.DeviceCaps = @splat(fixtureDevice());
    devices[0].vram_bytes.value = 32 * GiB;
    devices[0].dram_bw_gbs.value = 1800;
    devices[0].fp16_tflops.value = 32;
    devices[1].vram_bytes.value = 24 * GiB;
    devices[1].dram_bw_gbs.value = 960;
    devices[1].fp16_tflops.value = 16;
    const links = [_]caps.LinkCaps{
        layerLink(0, 1, .pcie_p2p_dmabuf, 40, 2),
        layerLink(1, 0, .pcie_p2p_dmabuf, 40, 8),
    };
    const topo = layeredTopology(&devices, &links, 32 * GiB);
    var layers: [6]placement.LayerFootprint = @splat(.{ .weight_bytes = 6 * GiB, .kv_bytes = 2 * GiB, .flops = 32_000_000_000, .activation_bytes = 4096 });
    var best = try placement.solveLayerPlacement(a, &layers, &topo, .{});
    defer best.deinit(a);
    try require(std.mem.eql(u64, best.device_reserved_bytes, &.{ 32 * GiB, 16 * GiB }));
    for (best.layers, 0..) |entry, i| try require(entry.target.device == @intFromBool(i >= 4));
    const rd: f64 = 8 * GiB;
    const expected = 4 * (1000 + rd / 1_800_000) + 2 * (2000 + rd / 960_000) + 2 + @as(f64, 4096) / 40_000;
    try require(@abs(best.estimated_step_us - expected) < 1e-8);

    layers[3].activation_bytes = GiB;
    layers[1].activation_bytes = GiB;
    var shifted = try placement.solveLayerPlacement(a, &layers, &topo, .{});
    defer shifted.deinit(a);
    // Both four-layer placements now pay for the large boundary. It is
    // faster to move one layer to the slower device and avoid that copy.
    for (shifted.layers, 0..) |entry, i| try require(entry.target.device == @intFromBool(i >= 3));
    try require(std.mem.eql(u64, shifted.device_reserved_bytes, &.{ 24 * GiB, 24 * GiB }));
}

test "layer splits optimize asymmetric compute, DRAM, and directed activation transfer under KV budgets" {
    try checkLayerSplit(std.testing.allocator);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkLayerSplit, .{});
}

test "layer placement falls back to bounded RAM and NVMe staging, never ignoring KV or headroom" {
    var device = fixtureDevice();
    device.vram_bytes.value = 12 * GiB + 64;
    device.dram_bw_gbs.value = 1800;
    const links = [_]caps.LinkCaps{
        layerLink(placement.host_endpoint, 0, .host_staged, 32, 3),
        layerLink(placement.nvme_endpoint, 0, .nvme_direct, 20, 7),
    };
    const topo = layeredTopology(&.{device}, &links, 5 * GiB);
    var layers: [3]placement.LayerFootprint = @splat(.{ .weight_bytes = 4 * GiB, .kv_bytes = GiB, .flops = 7_000_000, .workspace_bytes = 64 });
    layers[1].weight_bytes = 5 * GiB;
    layers[2].weight_bytes = 3 * GiB;
    const t = std.testing;
    var plan = try placement.solveLayerPlacement(t.allocator, &layers, &topo, .{ .nvme_capacity_bytes = 4 * GiB });
    defer plan.deinit(t.allocator);
    try t.expectEqual(@as(u64, 12 * GiB + 64), plan.device_reserved_bytes[0]);
    try t.expectEqual(@as(u64, 4 * GiB), plan.host_reserved_bytes);
    try t.expectEqual(@as(u64, 3 * GiB), plan.nvme_used_bytes);
    try t.expectEqual(.host_ram, plan.layers[0].weights);
    try t.expectEqual(placement.MemoryDomain{ .device = 0 }, plan.layers[1].weights);
    try t.expectEqual(.nvme, plan.layers[2].weights);
    try t.expectApproxEqAbs(7 + (3 * @as(f64, GiB)) / 7000, plan.layers[2].transfer_us, 1e-9);
    try t.expectError(error.Infeasible, placement.solveLayerPlacement(t.allocator, &layers, &topo, .{}));
    try t.expectError(error.Infeasible, placement.solveLayerPlacement(t.allocator, &layers, &topo, .{ .nvme_capacity_bytes = 4 * GiB, .device_headroom_bytes = &.{2 * GiB} }));
    try t.expectError(error.SearchLimitExceeded, placement.solveLayerPlacement(t.allocator, &layers, &topo, .{ .max_search_states = 1 }));
}

test "a fifty-layer split finds the minimum RAM offload with both heterogeneous devices full" {
    const t = std.testing;
    var devices: [2]caps.DeviceCaps = @splat(fixtureDevice());
    devices[0].vram_bytes.value = 32 * GiB;
    devices[0].dram_bw_gbs.value = 1800;
    devices[1].vram_bytes.value = 24 * GiB;
    devices[1].dram_bw_gbs.value = 960;
    const topo = layeredTopology(&devices, &.{
        layerLink(placement.host_endpoint, 0, .host_staged, 32, 3),
        layerLink(placement.host_endpoint, 1, .host_staged, 24, 3),
        layerLink(0, 1, .pcie_p2p_dmabuf, 40, 2),
        layerLink(1, 0, .pcie_p2p_dmabuf, 40, 8),
    }, 64 * GiB);
    const layers: [50]placement.LayerFootprint = @splat(.{ .weight_bytes = GiB, .kv_bytes = GiB / 8, .flops = 7_000_000, .activation_bytes = 4096 });
    var plan = try placement.solveLayerPlacement(t.allocator, &layers, &topo, .{});
    defer plan.deinit(t.allocator);
    // Without staging, max resident counts are 28 + 21. Staging one
    // layer and keeping all KV drops the maximum resident count to 48.
    try t.expectEqual(@as(u64, 2 * GiB), plan.host_reserved_bytes);
    for (plan.device_reserved_bytes, devices) |used, device| try t.expect(used <= device.vram_bytes.value);
    try t.expect(plan.search_states < (placement.LayerOptions{}).max_search_states);
}

test "offloaded weight spans can divide KV and staging between executors" {
    const t = std.testing;
    var devices: [2]caps.DeviceCaps = @splat(fixtureDevice());
    for (&devices) |*device| device.vram_bytes.value = 7 * GiB;
    const topo = layeredTopology(&devices, &.{
        layerLink(placement.host_endpoint, 0, .host_staged, 32, 3),
        layerLink(placement.host_endpoint, 1, .host_staged, 24, 3),
        layerLink(0, 1, .pcie_p2p_dmabuf, 40, 2),
        layerLink(1, 0, .pcie_p2p_dmabuf, 40, 8),
    }, 24 * GiB);
    const layers: [6]placement.LayerFootprint = @splat(.{ .weight_bytes = 4 * GiB, .kv_bytes = GiB, .flops = 7_000_000, .activation_bytes = 4096 });
    var plan = try placement.solveLayerPlacement(t.allocator, &layers, &topo, .{});
    defer plan.deinit(t.allocator);
    try t.expectEqual(@as(u64, 24 * GiB), plan.host_reserved_bytes);
    try t.expectEqualSlices(u64, &.{ 7 * GiB, 7 * GiB }, plan.device_reserved_bytes);
    for (plan.layers, 0..) |layer, i| {
        try t.expectEqual(.host_ram, layer.weights);
        try t.expectEqual(@as(u32, @intFromBool(i >= 3)), layer.target.device);
    }
}

const Refiner = verdict_cache.IdleRefiner;
const tune_shape: schedule.ShapeKey = .{ .template = .matmul_tiled, .m = 32, .n = 64, .k = 128 };
const tune_base: schedule.ScheduleCandidate = .{ .template = .matmul_tiled, .tile_m = 4, .tile_n = 8, .tile_k = 16 };
const tune_fingerprint: caps.HardwareFingerprint = .{ .backend = .metal, .device_index = 0, .arch_hash = 9, .driver_hash = 6, .compiler_hash = 2 };
const split_job: Refiner.Job = .{
    .shape = tune_shape,
    .fingerprint = tune_fingerprint,
    .candidate = .{ .template = .matmul_tiled, .tile_m = 4, .tile_n = 8, .tile_k = 16, .split_k = 2 },
    .heat = 8,
};

fn quartet(refiner: *Refiner, cache: *verdict_cache.VerdictCache, times: [4]f64, check: verdict_cache.Evidence) !Refiner.Outcome {
    const order = [4]Refiner.Arm{ .baseline, .challenger, .challenger, .baseline };
    for (order, times) |arm, ts| {
        const task = refiner.next(cache, true) orelse return error.IntegrationCheckFailed;
        try require(task.arm == arm and task.shape.eql(tune_shape));
        try require(task.candidate.split_k == if (arm == .baseline) @as(u32, 1) else 2);
        try require(refiner.next(cache, true) == null);
        const result = refiner.record(cache, task.ticket, ts, if (arm == .challenger) check else null);
        if (result != .pending) return result;
    }
    return .pending;
}

test "idle refinement cancels drift, rejects asymmetric noise, and persists the verified winner" {
    const t = std.testing;
    var cache = verdict_cache.VerdictCache.init(t.allocator);
    defer cache.deinit();
    try cache.put(tune_shape, tune_fingerprint, .{ .candidate = tune_base, .median_us = 70 });
    var queue: [2]Refiner.Job = undefined;
    var refiner = Refiner.init(&queue);
    const exact = verdict_cache.Evidence.compare(&.{ 1, -0.0 }, &.{ 1, -0.0 }).?;
    const approx = verdict_cache.Evidence.compare(&.{ 0, 1, -0.0 }, &.{ 0.00005, 1, 0.0 }).?;
    try t.expect(!approx.bit_exact);
    try t.expect(verdict_cache.Evidence.compare(&.{std.math.inf(f32)}, &.{1}) == null);
    const nan: f32 = @bitCast(@as(u32, 0x7f810000));
    try t.expect(verdict_cache.Evidence.compare(&.{nan}, &.{nan}).?.bit_exact);
    try t.expect(verdict_cache.Evidence.compare(&.{nan}, &.{std.math.nan(f32)}) == null);

    var strict = split_job;
    strict.policy = .strict_0ulp;
    try refiner.enqueue(strict);
    try t.expect(refiner.next(&cache, false) == null);
    const interrupted = refiner.next(&cache, true).?;
    try t.expect(refiner.next(&cache, false) == null);
    try t.expectEqual(.stale, refiner.record(&cache, interrupted.ticket, 100, null));
    try t.expectEqual(.verification_failed, try quartet(&refiner, &cache, .{ 100, 82, 84, 106 }, approx));
    try refiner.enqueue(split_job);
    try t.expectEqual(.noisy, try quartet(&refiner, &cache, .{ 100, 82, 94, 106 }, exact));
    try refiner.enqueue(split_job);
    try t.expectEqual(.not_faster, try quartet(&refiner, &cache, .{ 100, 101, 103, 106 }, exact));
    try t.expectEqual(tune_base, cache.get(tune_shape, tune_fingerprint).?.candidate);
    try refiner.enqueue(split_job);
    try t.expectEqual(.promoted, try quartet(&refiner, &cache, .{ 100, 82, 84, 106 }, approx));
    const winner = cache.getVerified(tune_shape, tune_fingerprint, .fast_approx).?;
    try t.expectEqual(split_job.candidate, winner.candidate);
    try t.expectEqual(@as(f64, 83), winner.median_us);
    try t.expect(cache.getVerified(tune_shape, tune_fingerprint, .strict_0ulp) == null);
    const bytes = try cache.toBytes(t.allocator);
    defer t.allocator.free(bytes);
    var reload = verdict_cache.VerdictCache.init(t.allocator);
    defer reload.deinit();
    try reload.fromBytes(bytes);
    try t.expectEqualDeep(winner, reload.getVerified(tune_shape, tune_fingerprint, .fast_approx).?);
    try t.expect(reload.getVerified(tune_shape, tune_fingerprint, .strict_0ulp) == null);
}

test "idle refinement prioritizes heat and removes drift at uneven caller timestamps" {
    const t = std.testing;
    var cache = verdict_cache.VerdictCache.init(t.allocator);
    defer cache.deinit();
    const baseline: verdict_cache.MeasuredVerdict = .{ .candidate = tune_base, .median_us = 100 };
    try cache.put(tune_shape, tune_fingerprint, baseline);
    var cold = split_job;
    cold.shape.epilogue_hash = 1;
    cold.heat = 3;
    try cache.put(cold.shape, cold.fingerprint, baseline);
    var queue: [2]Refiner.Job = undefined;
    var refiner = Refiner.init(&queue);
    try refiner.enqueue(cold);
    try refiner.enqueue(split_job);
    try refiner.enqueue(split_job); // Duplicate hot job still fits a full queue.
    const epoch = 0xff00_ff00_ff00_ff00;
    const exact = verdict_cache.Evidence.compare(&.{1}, &.{1}).?;
    for ([_]u64{ 10, 20, 30, 90 }, [_]f64{ 100, 110, 120, 180 }, 0..) |tick, us, i| {
        const task = refiner.next(&cache, true).?;
        try t.expect(task.shape.eql(tune_shape));
        try t.expectEqual(if (i == 3) Refiner.Outcome.not_faster else .pending, refiner.recordTimed(&cache, task.ticket, us, epoch + tick, exact));
    }
    const task = refiner.next(&cache, true).?;
    try t.expect(task.shape.eql(cold.shape));
    try t.expectEqual(.invalid_sample, refiner.record(&cache, task.ticket, std.math.nan(f64), null));
}

test "an intervening cache replacement makes an otherwise winning idle refinement stale" {
    const t = std.testing;
    var cache = verdict_cache.VerdictCache.init(t.allocator);
    defer cache.deinit();
    try cache.put(tune_shape, tune_fingerprint, .{ .candidate = tune_base, .median_us = 100 });
    var queue: [1]Refiner.Job = undefined;
    var refiner = Refiner.init(&queue);
    var strict = split_job;
    strict.policy = .strict_0ulp;
    const exact = verdict_cache.Evidence.compare(&.{1}, &.{1}).?;
    try refiner.enqueue(strict);
    for ([_]f64{ 100, 81, 80 }) |ts| {
        const req = refiner.next(&cache, true).?;
        try t.expectEqual(.pending, refiner.record(&cache, req.ticket, ts, exact));
    }
    var other = tune_base;
    other.tile_n *= 2;
    try cache.put(tune_shape, tune_fingerprint, .{ .candidate = other, .median_us = 99 });
    try t.expectEqual(.stale, refiner.record(&cache, refiner.next(&cache, true).?.ticket, 97, null));
    try t.expectEqual(other, cache.get(tune_shape, tune_fingerprint).?.candidate);
    // The same exact B results succeed with an unchanged baseline.
    try refiner.enqueue(strict);
    try t.expectEqual(.promoted, try quartet(&refiner, &cache, .{ 100, 81, 80, 97 }, exact));
    try t.expectEqual(strict.candidate, cache.getVerified(tune_shape, tune_fingerprint, .strict_0ulp).?.candidate);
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
    const allocator = fixed.allocator();
    checkCore(allocator) catch return 1;
    checkLayerSplit(allocator) catch return 2;
    const bits: [32]u16 = @splat(0x7f81);
    var encoded: [72]u8 = undefined;
    const s = quant.lbf11.encode(&bits, &encoded) catch return 3;
    var decoded: [32]u16 = undefined;
    quant.lbf11.decode(s, &decoded) catch return 4;
    return if (std.mem.eql(u16, &bits, &decoded)) 0 else 5;
}
