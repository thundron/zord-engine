//! x86_64 UEFI boot-services application: no host PAL, driver, OS or libc.
const std = @import("std");
const uefi = std.os.uefi;
const firmware = @import("pal/uefi_ring0.zig");
pub const pci = @import("hal/pci_mmio.zig");
pub const ir = @import("core/ir.zig");
pub const caps = @import("core/caps.zig");
pub const quant_codec = @import("core/quant_codec.zig");
const schedule = @import("core/schedule.zig");
const placement = @import("core/placement.zig");
const verdict = @import("core/verdict_cache.zig");
const registry = @import("core/codecs/registry.zig");
const ptx = @import("core/codegen/ptx.zig");

pub fn main() uefi.Status {
    const fw = firmware.Firmware.init() catch return .unsupported;
    smoke(fw) catch |err| {
        var text: [128]u8 = undefined;
        fw.print(std.fmt.bufPrint(&text, "ZordOS failed: {s}\r\n", .{@errorName(err)}) catch "ZordOS failed\r\n") catch {};
        return .aborted;
    };
    return .success;
}

fn pin(value: anytype) caps.Tracked(@TypeOf(value)) {
    return .init(value, .pinned);
}

fn smoke(fw: firmware.Firmware) !void {
    var pages = try fw.allocPages(64);
    defer pages.deinit() catch {};
    if (try fw.firstBlockDevice()) |disk| {
        const block_bytes = disk.media.block_size;
        if (disk.media.media_present and block_bytes != 0 and block_bytes <= pages.bytes().len and
            @intFromPtr(pages.bytes().ptr) % @max(disk.media.io_align, 1) == 0)
        {
            if (firmware.readBlocks(disk, 0, pages.bytes()[0..block_bytes])) |_| {
                try fw.print("ZordOS: EFI block read OK\r\n");
            } else |_| {} // Optional smoke read; removable media can disappear.
        }
    }
    var fba = std.heap.FixedBufferAllocator.init(pages.bytes());
    const a = fba.allocator();
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const shape = ir.Shape.fromStatic(&.{256});
    const x = try graph.addValue(.{ .id = undefined, .kind = .input, .dtype = .f32, .shape = shape });
    const y = try graph.addValue(.{ .id = undefined, .kind = .input, .dtype = .f32, .shape = shape });
    const z = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = shape });
    try graph.graph_inputs.appendSlice(a, &.{ x, y });
    try graph.graph_outputs.append(a, z);
    _ = try graph.addNode(.{ .binary = .add }, &.{ x, y }, z);
    try graph.validate();
    // The smoke graph has exactly one definition, dominated by its inputs.
    const n = graph.nodes.items[0];
    if (graph.nodes.items.len != 1 or n.output != z or z == x or z == y or x == y or
        !std.mem.eql(ir.ValueId, n.inputSlice(), graph.graph_inputs.items)) return error.InvalidSsa;

    // Explicit, synthetic GPU profile for the planner, NOT a hardware probe.
    const device = caps.DeviceCaps{
        .fingerprint = .{ .backend = .pci_mmio, .device_index = 0, .arch_hash = 80, .driver_hash = 0, .compiler_hash = 1 },
        .compute_units = pin(@as(u32, 16)),
        .warp_size = pin(@as(u32, 32)),
        .max_workgroup_threads = pin(@as(u32, 256)),
        .shared_mem_bytes = pin(@as(u32, 32 * 1024)),
        .vram_bytes = pin(@as(u64, 0)),
        .unified_memory = pin(true),
        .supports_fp16 = pin(true),
        .supports_bf16 = pin(false),
        .supports_int_dot4 = pin(false),
        .supports_hw_fp8 = pin(false),
        .supports_hw_fp4 = pin(false),
        .supports_subgroups = pin(true),
        .supports_external_mem_p2p = pin(false),
        .dram_bw_gbs = pin(@as(f64, 100)),
        .l2_bw_gbs = pin(@as(f64, 200)),
        .shared_bw_gbs = pin(@as(f64, 300)),
        .launch_overhead_us = pin(@as(f64, 1)),
        .graph_launch_overhead_us = pin(@as(f64, 1)),
        .fp16_tflops = pin(@as(f64, 2)),
    };
    const key: schedule.ShapeKey = .{ .template = .elementwise_fused, .n = 256 };
    const finalists = try schedule.generate(a, &device, key, 4);
    defer a.free(finalists);
    if (finalists.len == 0) return error.NoSchedule;
    const topology: caps.MachineTopology = .{
        .devices = &.{device},
        .links = &.{},
        .host_ram_bytes = pin(@as(u64, 1024 * 1024)),
        .host_ram_bw_gbs = device.dram_bw_gbs,
        .nvme_read_bw_gbs = pin(@as(f64, 0)),
        .cpu_cores = pin(@as(u32, 1)),
        .cpu_simd_bits = pin(@as(u32, 128)),
    };
    var plan = try placement.solvePlacement(a, &graph, &topology, &.{.{ .devices = &.{.{ .us = finalists[0].estimate.roof_us }} }}, .{});
    defer plan.deinit(a);
    var cache = verdict.VerdictCache.init(a);
    defer cache.deinit();
    if (cache.get(key, device.fingerprint) != null or registry.lookup(.gguf_q4_0) == null) return error.InvalidCoreState;
    const text = try ptx.emit(a, .{ .elementwise = .{ .op = .{ .binary = .add }, .count = 256 } }, .{ .sm_major = 8, .sm_minor = 0 });
    defer a.free(text);
    if (std.mem.find(u8, text, ".entry") == null) return error.InvalidPtx;
    var status: [160]u8 = undefined;
    try fw.print(try std.fmt.bufPrint(&status, "ZordOS: SSA verified; {d} roofline finalists; placement ready; {d} PTX bytes\r\n", .{ finalists.len, text.len }));
}
