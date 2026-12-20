//! Legalizes the supported single-device subset of ZordIR to the shared kernel ABI.
//! No file formats, tensor names, or model topology are used in selection.
const std = @import("std");
const ir = @import("core/ir.zig");
const fusion = @import("core/fusion.zig");
const exec = @import("core/graph_exec.zig");
const placement = @import("core/placement.zig");
const sched = @import("core/schedule.zig");
const caps = @import("core/caps.zig");
const host = @import("pal/host_os.zig");
const msl = @import("core/codegen/msl.zig");
const tune = @import("v2_tune.zig");
const dag = msl.fused_dag;
const A = std.mem.Allocator;

pub const KvDType = msl.KvDType;

pub const Options = struct {
    context: u32 = 256,
    /// Resolve the structural graph's sequence symbol (0), not GGUF KV capacity.
    sequence: ?u32 = null,
    /// Retain causal state between evaluations instead of replaying the prefix.
    incremental: bool = false,
    /// Physical storage for position-indexed attention state, not for
    /// recurrent state or ordinary IR values.
    kv_dtype: KvDType = .f32,
    /// Choose lossless BF16 storage for projection-only constant matrices.
    /// This changes the GPU binding ABI, not IR dtypes or arithmetic.
    compress_bf16: bool = false,
};
pub const max_bindings = dag.bindings;
const primitive_bindings = 8;
// Storage-buffer offsets must satisfy both the GPU ABI and the scratch planner.
pub const binding_alignment = 256;

pub fn bindingStride(bytes: u64) !u64 {
    return (try std.math.add(u64, bytes, binding_alignment - 1)) & ~@as(u64, binding_alignment - 1);
}

pub const Kernel = struct {
    pub const Expression = union(enum) {
        weighted_rms: msl.WeightedRms,
        gathered_rotation: u32,
        fused_dag: *const dag.Dag,
        q4k_siblings: msl.Q4KSiblings,
        q4k_swiglu: msl.Q4KSwiGlu,
    };
    pub const MappedGather = struct { rows: u32, width: u32, order: u32, heads: u32, steps: u32, codec: msl.CodecId };

    spec: msl.KernelSpec = undefined,
    codegen: ?msl.CodegenSpec = null,
    // The six-operand scan uses compact head/group coefficients instead of
    // the expanded [time, channel, state, 3] portable codegen binding.
    factorized_scan: ?tune.FactorizedScan = null,
    extra: ?tune.Extra = null,
    mapped_gather: ?MappedGather = null,
    expression: ?Expression = null,

    key: sched.ShapeKey = undefined,
    slots: [max_bindings]ir.ValueId = @splat(ir.invalid_id),
    count: u8 = 0,

    pub fn outputCount(self: Kernel) u8 {
        return if (self.expression) |expr| switch (expr) {
            .fused_dag => |d| d.output_count,
            .q4k_siblings => |p| p.count,
            else => 1,
        } else 1;
    }

    pub fn effectiveSpec(self: Kernel) msl.CodegenSpec {
        if (self.factorized_scan) |p| return .{ .scan_linear = .{
            .steps = p.steps,
            .channels = p.heads * p.head_dim,
            .state_width = p.state,
            .reverse = p.reverse,
        } };
        return self.codegen orelse self.spec.codegen();
    }

    fn bind(self: *Kernel, slot: u8, id: ir.ValueId) void {
        self.slots[slot] = id;
        self.count = @max(self.count, slot + 1);
    }
};

pub const SequenceLiteral = struct { id: ir.ValueId, values: []const u32 };
pub const WeightLayout = union(enum) {
    native,
    nvfp4_scale: ir.ValueId,
    ternary_output_planes,
    lbf11,
};

pub const Program = struct {
    allocator: A,
    rewritten: fusion.Rewritten,
    scratch: exec.ScratchPlan,
    placement: placement.PlacementPlan,
    /// Indexed by rewritten NodeId. State reads and explicit fences have no kernel.
    kernels: []const ?Kernel,
    bytes: []const u64,
    /// Structural checkpoint payloads may differ from the codegen row ABI.
    weight_layouts: []const WeightLayout,
    source_value_count: usize,
    literals: []const SequenceLiteral,
    /// A contiguous reshape is a different descriptor for the same bytes.
    aliases: []const ?ir.ValueId,
    state_slots: []const ?u32,
    fingerprint: caps.HardwareFingerprint,
    device_caps: caps.DeviceCaps,
    context: u32,
    incremental: bool,

    pub fn deinit(self: *Program) void {
        self.allocator.free(self.state_slots);
        self.allocator.free(self.aliases);
        self.allocator.free(self.bytes);
        self.allocator.free(self.weight_layouts);
        for (self.literals) |literal| self.allocator.free(literal.values);
        self.allocator.free(self.literals);
        freeExpressions(self.allocator, self.kernels);
        self.allocator.free(self.kernels);
        self.placement.deinit(self.allocator);
        self.scratch.deinit();
        self.rewritten.deinit();
        self.* = undefined;
    }
};

pub fn compile(a: A, original: *const ir.Graph, device: caps.DeviceCaps, options: Options) !Program {
    if (options.context == 0) return error.InvalidContext;
    try original.validate();
    for (original.values.items) |v| if (v.shape.rank > ir.max_rank) return error.InvalidShape;
    var specialized: ?ir.Graph = null;
    defer if (specialized) |*g| g.deinit();
    var literals: std.ArrayList(SequenceLiteral) = .empty;
    defer {
        for (literals.items) |literal| a.free(literal.values);
        literals.deinit(a);
    }
    if (options.sequence) |sequence| {
        if (sequence == 0 or sequence > options.context) return error.InvalidSequence;
        specialized = try specializeSequence(a, original, &literals, options, sequence);
    } else if (options.incremental) {
        return error.InvalidSequence;
    }
    const graph = if (specialized) |*g| g else original;
    var space = try fusion.discover(a, graph);
    defer space.deinit();
    var choices = try space.makePlan(a, .unfused);
    defer choices.deinit();
    const claimed = try a.alloc(bool, graph.nodes.items.len);
    defer a.free(claimed);
    @memset(claimed, false);
    for (space.regions, choices.choices) |region, *choice| {
        const base = graph.nodes.items[region.base];
        if (base.op == .matmul and base.op.matmul.transpose_b) {
            for (region.prologues[0..region.prologue_count], 0..) |p, i| {
                const node = graph.nodes.items[p.node];
                if (p.input_slot != 1 or node.op != .codec_unpack or node.op.codec_unpack.target_dtype != .f32) continue;
                const in = graph.values.items[node.inputs[0]];
                const decoded = graph.values.items[node.output];
                if (in.dtype != .packed_quant or in.codec_id != node.op.codec_unpack.codec_id or decoded.dtype != .f32 or !sameShape(in, decoded)) continue;
                _ = codec(in) catch continue;
                choice.prologue_mask |= @as(u8, 1) << @intCast(i);
            }
        }
        if ((base.op != .matmul and base.op != .conv_nd) or base.input_count != 2) continue;
        var epilogue = base.epilogue;
        for (region.post[0..region.post_count]) |post| {
            if (claimed[post.node]) break;
            var candidate = base;
            candidate.output = graph.nodes.items[post.node].output;
            const post_out = graph.values.items[candidate.output];
            if (post_out.dtype != .f32 or !sameShape(graph.values.items[base.output], post_out)) break;
            checkEpilogueOp(graph, candidate, post.op) catch break;
            if (post.inverse) break;
            try epilogue.append(post.op);
            if ((try msl.epilogueBindings(epilogue)).len > primitive_bindings - 4) break;
            claimed[post.node] = true;
            choice.epilogue_prefix += 1;
        }
    }
    var rewritten = try space.apply(a, &choices);
    errdefer rewritten.deinit();
    const g = &rewritten.graph;
    const vals = g.values.items;
    const nodes = g.nodes.items;
    const kernels = try a.alloc(?Kernel, nodes.len);
    @memset(kernels, null);
    errdefer {
        freeExpressions(a, kernels);
        a.free(kernels);
    }
    const bytes = try a.alloc(u64, vals.len);
    errdefer a.free(bytes);
    const weight_layouts = try a.alloc(WeightLayout, vals.len);
    errdefer a.free(weight_layouts);
    @memset(weight_layouts, .native);
    if (options.sequence != null) for (original.nodes.items) |n| {
        if (n.op != .matmul or n.input_count != 3) continue;
        const source = original.values.items[n.inputs[1]];
        if (source.dtype != .packed_quant or source.codec_id != @backingInt(msl.CodecId.ternary_i2_s)) continue;
        const id = rewritten.value_map[source.id];
        if (id == ir.invalid_id) continue;
        const w = vals[id];
        if (w.kind != .weight or w.shape.rank != 2 or try dim(w, 0) % 4 != 0) return error.InvalidStorageSize;
        weight_layouts[id] = .ternary_output_planes;
    };
    for (nodes) |n| {
        if (n.op != .matmul or n.input_count < 3) continue;
        const w = vals[n.inputs[1]];
        if (w.dtype != .packed_quant or w.codec_id != @backingInt(msl.CodecId.nvfp4_e2m1)) continue;
        const scale = vals[n.inputs[2]];
        if (w.kind != .weight or scale.kind != .weight or w.shape.rank != 2 or scale.shape.rank != 2 or
            scale.dtype != .packed_quant or scale.codec_id != @backingInt(msl.CodecId.fp8_e4m3) or
            try dim(w, 0) != try dim(scale, 0) or try dim(w, 1) != 16 * @as(u64, try dim(scale, 1))) return error.InvalidBlockScale;
        if (weight_layouts[w.id] == .nvfp4_scale and weight_layouts[w.id].nvfp4_scale != scale.id) return error.ConflictingBlockScale;
        weight_layouts[w.id] = .{ .nvfp4_scale = scale.id };
    }
    const aliases = try a.alloc(?ir.ValueId, vals.len);
    errdefer a.free(aliases);
    @memset(aliases, null);
    const state_slots = try a.alloc(?u32, vals.len);
    errdefer a.free(state_slots);
    @memset(state_slots, null);
    var temp_state = std.heap.ArenaAllocator.init(a);
    defer temp_state.deinit();
    const temp = temp_state.allocator();
    const producers = try temp.alloc(?ir.NodeId, vals.len);
    @memset(producers, null);
    const token_counts = try temp.alloc(u32, vals.len);
    @memset(token_counts, 0);
    for (nodes) |n| {
        producers[n.output] = n.id;
        switch (n.op) {
            .state_read => |p| state_slots[n.output] = p.slot_id,
            .state_write => |p| state_slots[n.output] = p.slot_id,
            else => {},
        }
        for (n.inputSlice()) |id| token_counts[id] += 1;
        for (n.epilogue.slice()) |ep| if (msl.bindingValue(ep)) |id| {
            token_counts[id] += 1;
        };
    }
    for (g.graph_outputs.items) |id| {
        if (state_slots[id] != null) return error.UnsupportedStateOutput;
        token_counts[id] += 1;
    }
    if (options.kv_dtype != .f32) for (nodes) |n| {
        for (n.inputSlice(), 0..) |id, i| {
            if (state_slots[id] == null or vals[id].shape.rank != 3) continue;
            if (!((n.op == .state_write and i == 0) or (n.op == .sdpa and (i == 1 or i == 2)))) return error.UnsupportedState;
        }
        for (n.epilogue.slice()) |ep| if (msl.bindingValue(ep)) |id| {
            if (state_slots[id] != null and vals[id].shape.rank == 3) return error.UnsupportedState;
        };
    };
    if (options.compress_bf16 and (device.fingerprint.backend == .metal or device.fingerprint.backend == .vulkan)) {
        const projections = try temp.alloc(u32, vals.len);
        @memset(projections, 0);
        for (nodes) |n| if (n.op == .matmul and n.input_count == 2) {
            projections[n.inputs[1]] += 1;
        };
        for (vals, weight_layouts, projections, token_counts) |v, *layout, refs, uses| {
            if (layout.* != .native or refs == 0 or refs != uses or v.kind != .weight or v.dtype != .bf16 or v.shape.rank != 2) continue;
            const k = try dim(v, 1);
            if (k % 32 != 0) continue;
            _ = msl.matrixAllocationBound(.lbf11, k, try dim(v, 0)) catch continue;
            layout.* = .lbf11;
        }
    }
    var slots: std.AutoHashMapUnmanaged(u32, ir.ValueId) = .empty;
    for (vals, bytes, 0..) |v, *size, i| {
        if (state_slots[i]) |slot| {
            const fixed = v.shape.rank == 1 and v.shape.dims[0] == .static;
            if (v.kind != .state or v.dtype != .f32 or (!fixed and (v.shape.rank != 3 or v.shape.dims[1] != .symbolic))) return error.UnsupportedState;
            const n = nodes[producers[i].?];
            if (n.op == .state_read and token_counts[i] != @as(u32, if (fixed) 2 else 1)) return error.UnsupportedState;
            if (fixed and n.op == .state_write and token_counts[i] != 0) return error.UnsupportedState;
            if (n.op == .state_write) {
                const entry = try slots.getOrPut(temp, slot);
                if (entry.found_existing) return error.MultipleStateWrites;
                entry.value_ptr.* = v.id;
            }
            if (fixed) {
                size.* = try valueBytes(v, false);
            } else {
                const width = try mul(try dim(v, 0), try dim(v, 2));
                if (options.kv_dtype != .f32 and width % 2 != 0) return error.UnsupportedCacheWidth;
                size.* = @as(u64, options.kv_dtype.bytes()) * try mul(width, options.context);
            }
        } else if (producers[i] != null and nodes[producers[i].?].op == .barrier_sync) {
            if (token_counts[i] != 0) return error.UnsupportedFenceValue;
            size.* = 0;
        } else {
            size.* = if (weight_layouts[i] == .lbf11)
                try msl.matrixAllocationBound(.lbf11, try dim(v, 1), try dim(v, 0))
            else
                try valueBytes(v, weight_layouts[i] == .nvfp4_scale);
        }
    }
    for (nodes, kernels) |n, *k| {
        for (n.epilogue.slice()) |ep| try checkEpilogueOp(g, n, ep);
        k.* = lower(g, n, producers, options) catch |err| {
            std.log.err("cannot lower IR node {d} ({s}): {s}", .{ n.id, @tagName(n.op), @errorName(err) });
            return err;
        };
        if (k.*) |*kernel| {
            if (n.op == .matmul and weight_layouts[n.inputs[1]] == .lbf11) switch (kernel.spec) {
                .matvec_quant => |*p| p.codec_id = .lbf11,
                .matmul_tiled => |*p| p.codec_id = .lbf11,
                else => return error.UnsupportedStorageLayout,
            };
            const expected = if (n.op == .state_write) bytes[n.output] / options.kv_dtype.bytes() else try elems(vals[n.output]);
            const actual = if (kernel.extra) |p| (try p.bindingBytes())[0] / 4 else try kernel.effectiveSpec().outputLen();
            if (actual != expected) return error.ShapeMismatch;
            if (n.op == .pad_slice_reshape and n.op.pad_slice_reshape.kind == .reshape) {
                // Lowering already checked equal dtype/volume and contiguous
                // flat copy semantics. Preserve both logical descriptors.
                aliases[n.output] = n.inputs[0];
                k.* = null;
            } else {
                if (kernel.codegen) |*spec| {
                    if (spec.* == .matvec_quant and device.fingerprint.backend == .metal and device.warp_size.value == 32 and device.max_workgroup_threads.value >= 128) {
                        if (spec.matvec_quant.n >= 512) spec.matvec_quant.rows_per_wg = 4;
                    }
                }
                kernel.key = try shapeKey(&rewritten, n, kernel.effectiveSpec(), options.context);
                if (kernel.extra) |p| {
                    var h = std.hash.Fnv1a_64.init();
                    hashScalar(&h, kernel.key.variant_hash);
                    hashScalar(&h, p);
                    kernel.key.variant_hash = h.final();
                }
                if (kernel.factorized_scan) |p| {
                    var h = std.hash.Fnv1a_64.init();
                    hashScalar(&h, kernel.key.variant_hash);
                    hashScalar(&h, p);
                    kernel.key.variant_hash = h.final();
                }
            }
        }
    }
    for (aliases) |*alias| if (alias.*) |direct| {
        var root = direct;
        var hops: usize = 0;
        while (aliases[root]) |prior| : (hops += 1) {
            if (hops >= aliases.len) return error.Cycle;
            root = prior;
        }
        alias.* = root;
    };
    const segments = try fusion.fenceSegments(temp, g);
    const dag_capable = device.fingerprint.backend == .cpu or (device.max_workgroup_threads.value >= 64 and
        (device.fingerprint.backend == .metal or device.fingerprint.backend == .vulkan));
    if (device.max_workgroup_threads.value >= 128 and (device.fingerprint.backend == .vulkan or
        (device.fingerprint.backend == .metal and device.warp_size.value == 32)))
    {
        try fuseExpressions(&rewritten, kernels, producers, token_counts, segments, options.context);
        try fuseRmsAdd(&rewritten, kernels, producers, token_counts, segments, options.context);
    }
    if (dag_capable and device.fingerprint.backend != .cpu)
        try fuseOrthGains(temp, &rewritten, kernels, producers, token_counts, segments, options.context);
    const binding_limit = switch (device.fingerprint.backend) {
        .metal, .cpu => max_bindings,
        else => if (device.storage_buffer_bindings) |limit| @min(max_bindings, limit.value) else primitive_bindings,
    };
    if (metalQ4KFusion(device)) try fuseSwiGlu(&rewritten, kernels, producers, token_counts, aliases, segments, options.context);
    if (dag_capable) try fuseDags(a, temp, &rewritten, kernels, producers, aliases, segments, binding_limit, options.context);
    // Plan physical reads against the root so all alias consumers (including
    // graph output readback) extend its scratch lifetime. Lowering still sees
    // the original shapes; neither source maps nor kernel bindings change.
    var physical = g.*;
    physical.nodes.items = try temp.dupe(ir.Node, nodes);
    physical.graph_outputs.items = try temp.dupe(ir.ValueId, g.graph_outputs.items);
    const extra_reads = try temp.alloc([]const ir.ValueId, nodes.len);
    @memset(extra_reads, &.{});
    for (physical.nodes.items, kernels) |*n, k| {
        if (k) |kernel| {
            if (kernel.expression != null or (kernel.codegen != null and kernel.codegen.? == .orth_transform)) {
                try setPhysicalReads(temp, n, kernel, aliases, &extra_reads[n.id]);
            }
        } else if (aliases[n.output] == null and n.op != .state_read and n.op != .state_write and n.op != .barrier_sync) {
            // Fused-away SSA values aren't materialized. Keep the node ID
            // stable, but do not allocate its result or retain its operands.
            n.input_count = 0;
            n.epilogue = .{};
            bytes[n.output] = 0;
        }
        for (n.inputs[0..n.input_count]) |*id| id.* = aliases[id.*] orelse id.*;
        for (n.epilogue.ops[0..n.epilogue.len]) |*ep| switch (ep.*) {
            .add_bias, .add_residual, .mul_scale => |*id| id.* = aliases[id.*] orelse id.*,
            else => {},
        };
    }
    for (physical.graph_outputs.items) |*id| id.* = aliases[id.*] orelse id.*;
    const overrides = try temp.alloc(exec.TensorOverride, vals.len);
    for (overrides, bytes, state_slots, 0..) |*over, size, state, i| over.* = .{
        .value = @intCast(i),
        .bytes = size,
        // Satisfies Metal vector ABI and Vulkan's guaranteed worst-case storage alignment.
        .alignment = binding_alignment,
        .lifetime = if (state != null or vals[i].kind == .state or size == 0 or aliases[i] != null) .external else .inferred,
    };
    for (nodes, kernels) |n, k| if (k != null and k.?.mapped_gather != null) {
        // A host-produced gather is uploaded before the prepared dispatches;
        // earlier GPU scratch writes must not overwrite those bytes.
        overrides[n.output].lifetime = .external;
    };
    var scratch = try exec.ScratchPlan.initLowered(a, &physical, overrides, &.{}, extra_reads);
    errdefer scratch.deinit();
    if (dag_capable) {
        const outputs = try packIndependent(a, temp, &rewritten, kernels, aliases, &physical, scratch.steps, extra_reads, binding_limit, device, options.context);
        if (outputs.len != 0) {
            var next = try exec.ScratchPlan.initLowered(a, &physical, overrides, outputs, extra_reads);
            std.mem.swap(exec.ScratchPlan, &scratch, &next);
            next.deinit();
        }
    }
    const domain: placement.MemoryDomain = if (device.unified_memory.value or device.fingerprint.backend == .cpu) .host_ram else .{ .device = 0 };
    const pinned = try temp.alloc(?placement.MemoryDomain, vals.len);
    @memset(pinned, domain);
    const sizes = try temp.alloc(?u64, vals.len);
    const reserved = scratch.arena.bytes;
    for (sizes, bytes, vals, state_slots) |*bound, size, v, state| {
        bound.* = if (aliases[v.id] != null or scratch.range(v.id) != null or (state != null and slots.get(state.?) != v.id)) 0 else size;
    }
    const node_times = try temp.alloc(placement.NodeTimings, nodes.len);
    const costs = try temp.alloc([1]?placement.NodeTiming, nodes.len);
    for (node_times, costs, kernels) |*t, *cost, kernel| {
        const us = if (kernel) |k| roughTime(a, &device, k.key) else 0;
        cost.* = .{.{ .us = us, .workspace_bytes = reserved }};
        t.* = .{ .devices = cost };
    }
    const topology: caps.MachineTopology = .{
        .devices = &.{device},
        .links = &.{},
        .host_ram_bytes = try host.hostRamBytes(),
        .host_ram_bw_gbs = device.dram_bw_gbs,
        .nvme_read_bw_gbs = .init(0, .pinned),
        .cpu_cores = try host.cpuCores(),
        .cpu_simd_bits = host.cpuSimdBits() catch .init(0, .pinned),
    };
    const homes = try placement.solvePlacement(a, g, &topology, node_times, .{
        .tensor_bytes = sizes,
        .pinned_domains = pinned,
        .max_search_states = 1 + @as(u64, vals.len) * 2 + @as(u64, nodes.len) * 2,
    });
    var owned_homes = homes;
    errdefer owned_homes.deinit(a);
    const owned_literals = try literals.toOwnedSlice(a);
    return .{
        .allocator = a,
        .rewritten = rewritten,
        .scratch = scratch,
        .placement = homes,
        .kernels = kernels,
        .bytes = bytes,
        .weight_layouts = weight_layouts,
        .source_value_count = original.values.items.len,
        .literals = owned_literals,
        .aliases = aliases,
        .state_slots = state_slots,
        .fingerprint = device.fingerprint,
        .device_caps = device,
        .context = options.context,
        .incremental = options.incremental,
    };
}

fn setPhysicalReads(temp: A, node: *ir.Node, kernel: Kernel, aliases: []const ?ir.ValueId, extra: *[]const ir.ValueId) !void {
    var reads: [max_bindings]ir.ValueId = undefined;
    var count: usize = 0;
    for (kernel.slots[kernel.outputCount()..kernel.count]) |id| if (id != ir.invalid_id) {
        reads[count] = aliases[id] orelse id;
        count += 1;
    };
    node.input_count = @intCast(@min(count, ir.max_inputs));
    @memcpy(node.inputs[0..node.input_count], reads[0..node.input_count]);
    node.epilogue = .{};
    extra.* = if (count > ir.max_inputs) try temp.dupe(ir.ValueId, reads[ir.max_inputs..count]) else &.{};
}

/// State-only prefix of a decode step. The final prompt token still executes
/// the full graph, including the graph outputs. Build liveness in reverse
/// topological order, including already-fused epilogue operands.
pub fn prefillLive(a: A, program: *const Program) ![]bool {
    const graph = &program.rewritten.graph;
    const values = try a.alloc(bool, graph.values.items.len);
    defer a.free(values);
    @memset(values, false);
    const live = try a.alloc(bool, graph.nodes.items.len);
    errdefer a.free(live);
    var i = program.scratch.steps.len;
    while (i != 0) {
        i -= 1;
        const node = graph.nodes.items[program.scratch.steps[i].node];
        const maybe = program.kernels[node.id];
        live[node.id] = node.op == .state_write or node.op == .barrier_sync or values[node.output];
        if (maybe) |kernel| for (kernel.slots[0..kernel.outputCount()]) |id| {
            live[node.id] = live[node.id] or values[id];
        };
        if (!live[node.id]) continue;
        if (maybe) |kernel| {
            for (kernel.slots[kernel.outputCount()..kernel.count]) |id| {
                if (id != ir.invalid_id) values[program.aliases[id] orelse id] = true;
            }
        } else if (node.op == .state_write) {
            // Fixed-state commits are fused into the stateful producer, but
            // retain its SSA dependency for state-only prefill.
            for (node.inputSlice()) |id| values[program.aliases[id] orelse id] = true;
        }
    }
    return live;
}

/// Legalize a tile of independent matvecs to GEMM when token rows are packed.
/// The original epilogue is applied with the same per-token semantics.
pub fn prefillMatmul(program: *const Program, kernel: Kernel, rows: u32) !?msl.KernelSpec {
    const decode = kernel.effectiveSpec();
    if (decode != .matvec_quant) return null;
    const p = decode.matvec_quant;
    const trellis = @import("core/quant_codec.zig").exl3Rate(p.codec_id) != null;
    switch (program.fingerprint.backend) {
        .metal => if (trellis and (p.n % 32 != 0 or p.k % 128 != 0 or p.epilogue.len != 0 or rows % 4 != 0)) return null,
        // Runtime checks whether the packed or trellis specialization fits
        // the device; otherwise the layer-major graph can replay tuned GEMV.
        .vulkan => if (trellis and (rows % 4 != 0 or program.device_caps.max_workgroup_threads.value < 128 or
            program.device_caps.shared_mem_bytes.value < 128 * @as(u32, if (rows >= 16 and rows % 8 == 0) 16 else 8) * 4)) return null,
        else => return null,
    }
    const g = &program.rewritten.graph;
    const weights = g.values.items[kernel.slots[2]];
    if (weights.kind != .weight and weights.kind != .constant) return null;
    for (kernel.slots[0..2]) |id| {
        if (program.scratch.range(program.aliases[id] orelse id) == null or program.bytes[id] % binding_alignment != 0) return null;
    }
    for (p.epilogue.slice()) |ep| {
        const id = msl.bindingValue(ep) orelse continue;
        if (ep == .add_residual) {
            if (program.scratch.range(program.aliases[id] orelse id) == null or program.bytes[id] != 4 * @as(u64, p.n)) return null;
        } else if (g.values.items[id].kind != .constant and g.values.items[id].kind != .weight) return null;
    }
    // A tile is allowed to be smaller than the logical batch. This keeps the
    // generic fallback within workgroup limits even at 64 sequence rows.
    return .{ .matmul_tiled = .{ .m = rows, .k = p.k, .n = p.n, .codec_id = p.codec_id, .epilogue = p.epilogue, .tile_m = @min(rows, 8), .tile_n = 16, .tile_k = 32, .prefill = true } };
}

const Pattern = struct {
    graph: *const ir.Graph,
    kernels: []const ?Kernel,
    producers: []const ?ir.NodeId,
    uses: []const u32,
    segments: []const u32,
    segment: u32,

    fn single(self: Pattern, id: ir.ValueId) ?ir.Node {
        if (self.uses[id] != 1 or !fusion.eliminable(self.graph.values.items[id])) return null;
        const node = self.graph.nodes.items[self.producers[id] orelse return null];
        if (self.segments[node.id] != self.segment) return null;
        const k = self.kernels[node.id] orelse return null;
        if (k.expression != null or k.factorized_scan != null or k.mapped_gather != null or node.epilogue.len != 0) return null;
        // The normalization matcher carries the portable standalone rsqrt
        // precision contract into the fused kernel.
        if (k.codegen != null and !(node.op == .unary and node.op.unary == .rsqrt)) return null;
        return node;
    }

    fn binary(self: Pattern, id: ir.ValueId, op: ir.BinaryKind) ?ir.Node {
        const n = self.single(id) orelse return null;
        return if (n.op == .binary and n.op.binary == op) n else null;
    }

    fn scalar(self: Pattern, id: ir.ValueId) bool {
        return (elems(self.graph.values.items[id]) catch 0) == 1;
    }

    fn sameOutput(self: Pattern, n: ir.Node, a: ir.ValueId) bool {
        return sameShape(self.graph.values.items[n.output], self.graph.values.items[a]);
    }
};

const ExpressionMatch = struct {
    kind: Kernel.Expression,
    inputs: [4]ir.ValueId,
    dead: [6]ir.NodeId,
};

// Match algebra and lifetime, not tensor names, constant payloads, or a model
// family. Match only the unambiguous operand order produced by the graph.
fn matchRms(p: Pattern, n: ir.Node) ?ExpressionMatch {
    if (n.op != .binary or n.op.binary != .mul or n.epilogue.len != 0) return null;
    if (p.binary(n.inputs[0], .mul)) |norm| {
        if (matchRmsBody(p, n, norm, n.inputs[1])) |match| return match;
    }
    return matchRmsBody(p, n, n, ir.invalid_id);
}

fn matchRmsBody(p: Pattern, n: ir.Node, norm: ir.Node, weight: ir.ValueId) ?ExpressionMatch {
    const x = norm.inputs[0];
    const vals = p.graph.values.items;
    const shape = vals[x].shape;
    if (shape.rank == 0 or !p.sameOutput(n, x) or !p.sameOutput(n, norm.output)) return null;
    const width = dim(vals[x], shape.rank - 1) catch return null;
    const rows = (elems(vals[x]) catch return null) / width;
    const gain_period = if (weight != ir.invalid_id) blk: {
        const map = broadcast(vals[weight], vals[n.output]) catch return null;
        if (map.repeat != 1 or map.period % width != 0) return null;
        break :blk map.period;
    } else 0;
    const scale = p.single(norm.inputs[1]) orelse return null;
    if (scale.op != .unary or scale.op.unary != .rsqrt) return null;
    const norm_spec = p.kernels[norm.id].?.spec;
    if (norm_spec != .elementwise or !std.meta.eql(norm_spec.elementwise.rhsBroadcast(), msl.Elementwise.Broadcast{ .period = rows, .repeat = width })) {
        // Rank-one scalar broadcasts may canonically use repeat=1.
        if (rows != 1 or !p.scalar(scale.output)) return null;
    }
    const eps_add = p.binary(scale.inputs[0], .add) orelse return null;
    const eps = eps_add.inputs[1];
    const mean = p.binary(eps_add.inputs[0], .mul) orelse return null;
    const inv = mean.inputs[1];
    const sum = p.single(mean.inputs[0]) orelse return null;
    if (sum.op != .reduce_sum or !p.scalar(eps) or !p.scalar(inv) or !sameShape(vals[sum.output], vals[scale.output])) return null;
    const reduce = p.kernels[sum.id].?.spec.tensor.reduce_sum;
    if (reduce.inner != 1 or reduce.width != width or reduce.outer != rows) return null;
    const square = p.binary(sum.inputs[0], .mul) orelse return null;
    if (square.inputs[0] != x or square.inputs[1] != x or !p.sameOutput(n, square.output)) return null;
    return .{
        .kind = .{ .weighted_rms = .{ .rows = rows, .width = width, .gain_period = gain_period, .stable_rsqrt = p.kernels[scale.id].?.codegen != null } },
        .inputs = .{ x, weight, inv, eps },
        .dead = .{ if (norm.id == n.id) ir.invalid_id else norm.id, scale.id, eps_add.id, mean.id, sum.id, square.id },
    };
}

fn matchRotation(p: Pattern, n: ir.Node) ?ExpressionMatch {
    if (n.op != .binary or n.op.binary != .add or n.epilogue.len != 0) return null;
    const left = p.binary(n.inputs[0], .mul) orelse return null;
    const right = p.binary(n.inputs[1], .mul) orelse return null;
    const gather = p.single(right.inputs[0]) orelse return null;
    const spec = p.kernels[gather.id].?.spec;
    if (spec != .tensor or spec.tensor != .gather_last) return null;
    const g = spec.tensor.gather_last;
    const x = left.inputs[0];
    if (g.width != g.count or g.inner != 1 or gather.inputs[0] != x or !p.sameOutput(n, left.output) or !p.sameOutput(n, right.output) or !p.sameOutput(n, x) or !p.sameOutput(n, gather.output)) return null;
    const coefficient_shape = ir.Shape.fromStatic(&.{g.width});
    const vals = p.graph.values.items;
    const cos = vals[left.inputs[1]];
    const sin = vals[right.inputs[1]];
    if (cos.shape.rank != 1 or sin.shape.rank != 1 or !cos.shape.dims[0].eql(coefficient_shape.dims[0]) or !sin.shape.dims[0].eql(coefficient_shape.dims[0])) return null;
    if (g.signed) return null;
    return .{ .kind = .{ .gathered_rotation = g.width }, .inputs = .{ x, cos.id, sin.id, gather.inputs[1] }, .dead = .{ left.id, right.id, gather.id, ir.invalid_id, ir.invalid_id, ir.invalid_id } };
}

fn fuseExpressions(rewritten: *const fusion.Rewritten, kernels: []?Kernel, producers: []const ?ir.NodeId, uses: []const u32, segments: []const u32, context: u32) !void {
    const graph = &rewritten.graph;
    var p: Pattern = .{ .graph = graph, .kernels = kernels, .producers = producers, .uses = uses, .segments = segments, .segment = 0 };
    var i = graph.nodes.items.len;
    while (i != 0) {
        i -= 1;
        const n = graph.nodes.items[i];
        if (kernels[n.id] == null or kernels[n.id].?.codegen != null or kernels[n.id].?.factorized_scan != null) continue;
        p.segment = segments[n.id];
        const expr = matchRms(p, n) orelse matchRotation(p, n) orelse continue;
        const original = kernels[n.id].?.spec;
        // 65,535 workgroups in X is the Vulkan portable minimum.
        if (try original.outputLen() > 65_535 * 128) continue;
        var k: Kernel = .{ .spec = original, .expression = expr.kind };
        k.bind(0, n.output);
        for (expr.inputs, 1..) |id, slot| k.bind(@intCast(slot), id);
        k.key = try shapeKey(rewritten, n, k.effectiveSpec(), context);
        var hash = std.hash.Fnv1a_64.init();
        hashScalar(&hash, k.key.variant_hash);
        hashScalar(&hash, expr.kind);
        k.key.variant_hash = hash.final();
        kernels[n.id] = k;
        for (expr.dead) |id| if (id != ir.invalid_id) {
            kernels[id] = null;
        };
    }
}

fn fuseRmsAdd(rew: *const fusion.Rewritten, kernels: []?Kernel, producers: []const ?ir.NodeId, uses: []const u32, segments: []const u32, context: u32) !void {
    const graph = &rew.graph;
    for (graph.nodes.items) |n| {
        if (n.op != .binary or n.op.binary != .add or n.epilogue.len != 0 or kernels[n.id] == null or kernels[n.id].?.expression != null) continue;
        for (0..2) |side| {
            const y = n.inputs[side];
            const z = n.inputs[1 - side];
            if (uses[y] != 1 or !fusion.eliminable(graph.values.items[y]) or
                !sameShape(graph.values.items[y], graph.values.items[n.output]) or
                !sameShape(graph.values.items[z], graph.values.items[n.output])) continue;
            const id = producers[y] orelse continue;
            if (segments[id] != segments[n.id]) continue;
            var k = kernels[id] orelse continue;
            const expr = k.expression orelse continue;
            if (expr != .weighted_rms or expr.weighted_rms.residual != .none) continue;
            var rms = expr.weighted_rms;
            rms.residual = if (side == 0) .rhs else .lhs;
            k.expression = .{ .weighted_rms = rms };
            k.bind(0, n.output);
            k.bind(5, z);
            k.key = try shapeKey(rew, n, k.effectiveSpec(), context);
            var hash = std.hash.Fnv1a_64.init();
            hashScalar(&hash, k.key.variant_hash);
            hashScalar(&hash, k.expression.?);
            k.key.variant_hash = hash.final();
            kernels[id] = null;
            kernels[n.id] = k;
            break;
        }
    }
}

const OrthGainMatch = struct { gain: msl.OrthTransform.Gain, id: ir.ValueId, dead: ?ir.NodeId = null };

fn orthGain(p: Pattern, id: ir.ValueId, out: ir.ValueId) ?OrthGainMatch {
    const vals = p.graph.values.items;
    const map = broadcast(vals[id], vals[out]) catch return null;
    if (map.repeat != 1 or (elems(vals[out]) catch return null) % map.period != 0) return null;
    var result: OrthGainMatch = .{ .gain = .{ .period = map.period, .dtype = vals[id].dtype }, .id = id };
    if (p.producers[id]) |node| {
        const n = p.graph.nodes.items[node];
        if (n.op == .unary and n.op.unary == .cast and n.epilogue.len == 0) {
            result.id = n.inputs[0];
            result.gain.dtype = vals[result.id].dtype;
            if (p.single(id) != null) result.dead = node;
        }
    }
    const v = vals[result.id];
    if (v.kind != .constant and v.kind != .weight) return null;
    switch (result.gain.dtype) {
        .f32 => {},
        .f16, .bf16 => if (map.period % 2 != 0) return null,
        else => return null,
    }
    return result;
}

/// Absorb a contiguous rotation's immutable input/output gains without
/// replacing the logical operation or moving across an effect fence.
fn fuseOrthGains(temp: A, rew: *const fusion.Rewritten, kernels: []?Kernel, producers: []const ?ir.NodeId, uses: []const u32, segments: []const u32, context: u32) !void {
    const graph = &rew.graph;
    const next = try temp.alloc(?ir.NodeId, uses.len);
    @memset(next, null);
    for (graph.nodes.items) |n| for (n.inputSlice()) |id| {
        if (uses[id] == 1 and fusion.eliminable(graph.values.items[id])) next[id] = n.id;
    };
    for (graph.nodes.items) |n| {
        if (n.op != .orth_transform) continue;
        const k = kernels[n.id] orelse continue;
        const spec = k.codegen orelse continue;
        if (spec != .orth_transform) continue;
        const p: Pattern = .{ .graph = graph, .kernels = kernels, .producers = producers, .uses = uses, .segments = segments, .segment = segments[n.id] };
        var plan = spec.orth_transform;
        var gains: [3]?OrthGainMatch = @splat(null);
        var x = n.inputs[0];
        var pre: ?ir.NodeId = null;
        if (p.binary(x, .mul)) |mul_node| {
            if (p.sameOutput(mul_node, mul_node.inputs[0])) {
                gains[0] = orthGain(p, mul_node.inputs[1], mul_node.output);
                if (gains[0] != null) {
                    x = mul_node.inputs[0];
                    pre = mul_node.id;
                }
            }
        }
        var end = n;
        for (gains[1..]) |*gain| {
            const id = next[end.output] orelse break;
            const post = graph.nodes.items[id];
            if (segments[id] != segments[n.id] or kernels[id] == null or kernels[id].?.expression != null or
                post.op != .binary or post.op.binary != .mul or post.epilogue.len != 0 or
                post.inputs[0] != end.output or !p.sameOutput(post, end.output)) break;
            gain.* = orthGain(p, post.inputs[1], post.output) orelse break;
            end = post;
        }
        if (next[end.output]) |id| {
            const post = graph.nodes.items[id];
            if (segments[id] == segments[n.id] and kernels[id] != null and kernels[id].?.expression == null and
                post.op == .unary and post.op.unary == .cast and post.epilogue.len == 1 and
                post.epilogue.ops[0] == .cast and p.sameOutput(post, end.output))
            {
                plan.round_to = post.epilogue.ops[0].cast;
                end = post;
            }
        }
        if (pre == null and end.id == n.id) continue;
        var fused = k;
        fused.bind(0, end.output);
        fused.bind(1, x);
        for (gains, &plan.gains) |maybe, *dst| if (maybe) |g| {
            fused.bind(fused.count, g.id);
            dst.* = g.gain;
        };
        fused.codegen = .{ .orth_transform = plan };
        _ = fused.codegen.?.outputLen() catch continue;
        fused.key = try shapeKey(rew, end, fused.codegen.?, context);
        if (pre) |id| kernels[id] = null;
        for (gains) |maybe| if (maybe) |g| {
            if (g.dead) |id| kernels[id] = null;
        };
        var dead = n;
        while (dead.id != end.id) {
            kernels[dead.id] = null;
            dead = graph.nodes.items[next[dead.output].?];
        }
        kernels[end.id] = fused;
    }
}

fn freeExpressions(a: A, kernels: []const ?Kernel) void {
    for (kernels) |maybe| if (maybe) |kernel| if (kernel.expression) |expr| {
        if (expr == .fused_dag) a.destroy(expr.fused_dag);
    };
}

const DagBuilder = struct {
    graph: *const ir.Graph,
    kernels: []const ?Kernel,
    aliases: []const ?ir.ValueId,
    producers: []const ?ir.NodeId,
    uses: []const u32,
    segments: []const u32,
    segment: u32,
    binding_limit: usize = max_bindings,
    plan: dag.Dag = .{ .output_count = 1, .binding_count = 1 },
    slots: [max_bindings]ir.ValueId = @splat(ir.invalid_id),
    folded: [dag.capacity]struct { node: ir.NodeId, ref: dag.Ref } = undefined,
    folded_count: usize = 0,

    const Ref = dag.Ref;
    const RefError = error{RegionFull};

    fn append(b: *DagBuilder, len: u32, op: @FieldType(dag.Instruction, "op")) RefError!Ref {
        const i = b.plan.len;
        if (i == dag.capacity) return error.RegionFull;
        b.plan.instructions[i] = .{ .len = len, .op = op };
        b.plan.len += 1;
        return i;
    }

    fn slot(b: *DagBuilder, id: ir.ValueId) RefError!u8 {
        for (b.plan.output_count..b.plan.binding_count) |i| if (b.slots[i] == id) return @intCast(i);
        const i = b.plan.binding_count;
        if (i == b.binding_limit) return error.RegionFull;
        b.slots[i] = id;
        b.plan.binding_count += 1;
        return i;
    }

    fn load(b: *DagBuilder, id: ir.ValueId) RefError!Ref {
        const v = b.graph.values.items[id];
        const ty: dag.LoadType = switch (v.dtype) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .u32 => .u32,
            else => return error.RegionFull,
        };
        const binding = try b.slot(id);
        for (b.plan.ops(), 0..) |op, i| if (op.op == .load and op.op.load.binding == binding) return @intCast(i);
        return b.append(elems(v) catch return error.RegionFull, .{ .load = .{ .binding = binding, .dtype = ty } });
    }

    fn operand(b: *DagBuilder, value: ir.ValueId, depth: u8) RefError!Ref {
        const id = b.aliases[value] orelse value;
        if (depth > 0 and b.uses[id] == 1) if (b.producers[id]) |node| {
            const desc = b.graph.values.items[id];
            if (fusion.eliminable(desc) and b.segments[node] == b.segment) if (b.kernels[node]) |k| {
                for (b.folded[0..b.folded_count]) |part| if (part.node == node) return part.ref;
                const rollback = .{ b.plan.len, b.plan.binding_count, b.folded_count };
                if (b.emit(node, k, depth - 1, false)) |r| {
                    if (b.folded_count < b.folded.len) {
                        b.folded[b.folded_count] = .{ .node = node, .ref = r };
                        b.folded_count += 1;
                        return r;
                    }
                } else |_| {}
                b.plan.len, b.plan.binding_count, b.folded_count = rollback;
            };
        };
        return b.load(id);
    }

    fn mapped(b: *DagBuilder, r: Ref, count: u32, repeat: u32) RefError!Ref {
        if (b.plan.instructions[r].len == count and repeat == 1) return r;
        for (b.plan.ops(), 0..) |op, i| if (op.len == count and op.op == .broadcast and op.op.broadcast.x == r and op.op.broadcast.repeat == repeat) return @intCast(i);
        return b.append(count, .{ .broadcast = .{ .x = r, .repeat = repeat } });
    }

    fn emit(b: *DagBuilder, node: ir.NodeId, k: Kernel, depth: u8, root: bool) RefError!Ref {
        const n = b.graph.nodes.items[node];
        if (k.expression != null or k.codegen != null or k.factorized_scan != null or k.mapped_gather != null) return error.RegionFull;
        const count = elems(b.graph.values.items[n.output]) catch return error.RegionFull;
        if (k.extra) |e| return switch (e) {
            .select_scalar_else => b.append(count, .{ .select = .{
                .cond = try b.operand(k.slots[1], depth),
                .yes = try b.operand(k.slots[2], depth),
                .no = try b.mapped(try b.operand(k.slots[3], depth), count, 1),
            } }),
            .row_gather => |p| b.append(count, .{ .gather = .{
                .x = try b.operand(k.slots[1], depth),
                .indices = try b.slot(b.aliases[k.slots[2]] orelse k.slots[2]),
                .width = p.indices.width,
                .count = p.indices.k,
                .inner = 1,
                .per_row = true,
            } }),
            else => error.RegionFull,
        };
        switch (k.spec) {
            .tensor => |t| return switch (t) {
                .decode => |p| if (n.op == .unary and (p.codec_id == .f16 or p.codec_id == .bf16)) b.load(k.slots[1]) else error.RegionFull,
                .u32_to_f32 => b.load(k.slots[1]),
                .reduce_sum, .reduce_max => |p| if (p.width <= @as(u32, if (root) 256 else 16)) b.append(count, .{ .reduce = .{
                    .x = try b.operand(k.slots[1], depth),
                    .width = p.width,
                    .inner = p.inner,
                    .kind = if (t == .reduce_sum) .sum else .max,
                } }) else error.RegionFull,
                .gather_last => |p| b.append(count, .{ .gather = .{
                    .x = try b.operand(k.slots[1], depth),
                    .indices = try b.slot(b.aliases[k.slots[3]] orelse k.slots[3]),
                    .width = p.width,
                    .count = p.count,
                    .inner = p.inner,
                    .signed = p.signed,
                } }),
                .concat_last => |p| b.append(count, .{ .concat = .{
                    .x = try b.operand(k.slots[1], depth),
                    .y = try b.operand(k.slots[2], depth),
                    .left = p.left,
                    .right = p.right,
                } }),
                else => error.RegionFull,
            },
            .elementwise => |p| {
                if (p.op == .rope) return error.RegionFull;
                const x = try b.mapped(try b.operand(k.slots[1], depth), count, p.lhsBroadcast().repeat);
                var r = switch (p.op) {
                    .unary => |op| if (op == .cast) x else try b.append(count, .{ .unary = .{ .op = op, .x = x } }),
                    .binary => |op| try b.append(count, .{ .binary = .{
                        .op = op,
                        .x = x,
                        .y = try b.mapped(try b.operand(k.slots[2], depth), count, p.rhsBroadcast().repeat),
                    } }),
                    .swiglu => try b.append(count, .{ .binary = .{
                        .op = .mul,
                        .x = try b.append(count, .{ .unary = .{ .op = .silu, .x = x } }),
                        .y = try b.operand(k.slots[2], depth),
                    } }),
                    .rope => unreachable,
                };
                for (p.epilogue.slice()) |ep| r = switch (ep) {
                    .unary => |op| try b.append(count, .{ .unary = .{ .op = op, .x = r } }),
                    .cast => |ty| try b.append(count, .{ .cast = .{ .dtype = ty, .x = r } }),
                    .add_bias, .add_residual, .mul_scale => |id| try b.append(count, .{ .binary = .{
                        .op = if (ep == .mul_scale) .mul else .add,
                        .x = r,
                        .y = try b.mapped(try b.operand(id, depth), count, 1),
                    } }),
                    .orth_transform => r, // Legacy lowering allows only .none.
                    else => return error.RegionFull,
                };
                return r;
            },
            else => return error.RegionFull,
        }
    }
};

fn fuseDags(a: A, temp: A, rewritten: *const fusion.Rewritten, kernels: []?Kernel, producers: []const ?ir.NodeId, aliases: []const ?ir.ValueId, segments: []const u32, binding_limit: usize, context: u32) !void {
    const graph = &rewritten.graph;
    const uses = try temp.alloc(u32, graph.values.items.len);
    @memset(uses, 0);
    const stamps = try temp.alloc(?ir.NodeId, uses.len);
    @memset(stamps, null);
    for (graph.nodes.items, kernels) |n, maybe| {
        if (aliases[n.output] != null) continue;
        var refs: [ir.max_inputs + ir.max_epilogue_ops]ir.ValueId = undefined;
        var count: usize = 0;
        if (maybe != null and (maybe.?.expression != null or (maybe.?.codegen != null and maybe.?.codegen.? == .orth_transform))) {
            for (maybe.?.slots[1..maybe.?.count]) |id| if (id != ir.invalid_id) {
                refs[count] = id;
                count += 1;
            };
        } else if (maybe != null or n.op == .state_read or n.op == .state_write) {
            @memcpy(refs[0..n.input_count], n.inputSlice());
            count = n.input_count;
            for (n.epilogue.slice()) |ep| if (msl.bindingValue(ep)) |id| {
                refs[count] = id;
                count += 1;
            };
        }
        for (refs[0..count]) |value| {
            const id = aliases[value] orelse value;
            if (stamps[id] == n.id) continue;
            stamps[id] = n.id;
            uses[id] += 1;
        }
    }
    for (graph.graph_inputs.items) |id| uses[aliases[id] orelse id] += 1;
    for (graph.graph_outputs.items) |id| uses[aliases[id] orelse id] += 1;
    var i = kernels.len;
    while (i != 0) {
        i -= 1;
        const k = kernels[i] orelse continue;
        const n = graph.nodes.items[i];
        for ([_]u8{ 32, 16, 8, 4, 2, 1 }) |depth| {
            var b: DagBuilder = .{ .graph = graph, .kernels = kernels, .aliases = aliases, .producers = producers, .uses = uses, .segments = segments, .segment = segments[i], .binding_limit = binding_limit };
            b.plan.outputs[0] = b.emit(n.id, k, depth, true) catch continue;
            if (b.folded_count == 0) break;
            _ = b.plan.layout() catch continue;
            const count = b.plan.workItems();
            const spec: msl.KernelSpec = .{ .tensor = .{ .copy = count } };
            var key = try shapeKey(rewritten, n, spec.codegen(), context);
            key.variant_hash = dagHash(key.variant_hash, &b.plan);
            const owned = try a.create(dag.Dag);
            owned.* = b.plan;
            b.slots[0] = n.output;
            kernels[i] = .{ .spec = spec, .expression = .{ .fused_dag = owned }, .slots = b.slots, .count = b.plan.binding_count, .key = key };
            for (b.folded[0..b.folded_count]) |part| kernels[part.node] = null;
            break;
        }
    }
}

pub const BoundDag = struct {
    plan: dag.Dag,
    slots: [max_bindings]ir.ValueId,
};

fn pointDag(graph: *const ir.Graph, aliases: []const ?ir.ValueId, n: ir.NodeId, k: Kernel) ?BoundDag {
    if (k.expression) |e| return if (e == .fused_dag) .{ .plan = e.fused_dag.*, .slots = k.slots } else null;
    var b: DagBuilder = .{ .graph = graph, .kernels = &.{}, .producers = &.{}, .uses = &.{}, .segments = &.{}, .aliases = aliases, .segment = 0 };
    b.plan.outputs[0] = b.emit(n, k, 0, true) catch return null;
    _ = b.plan.layout() catch return null;
    b.slots[0] = graph.nodes.items[n].output;
    return .{ .plan = b.plan, .slots = b.slots };
}

/// The same virtual point expression can run over strided prefill rows even
/// if it had no profitable fusion partner for single-token decode.
pub fn prefillDag(program: *const Program, node: ir.NodeId, k: Kernel) ?BoundDag {
    const graph = &program.rewritten.graph;
    if (k.expression) |expr| if (expr == .gathered_rotation) {
        return rotationDag(graph, program.aliases, node, k, expr.gathered_rotation) catch null;
    };
    return pointDag(graph, program.aliases, node, k);
}

fn rotationDag(graph: *const ir.Graph, aliases: []const ?ir.ValueId, node: ir.NodeId, k: Kernel, width: u32) !BoundDag {
    // The decode-specific kernel computes the same gather and two products.
    // Recover the expression for a strided slab without replaying it per row.
    var b: DagBuilder = .{ .graph = graph, .kernels = &.{}, .producers = &.{}, .uses = &.{}, .segments = &.{}, .aliases = aliases, .segment = 0 };
    const out = graph.nodes.items[node].output;
    const count = try elems(graph.values.items[out]);
    const x = try b.operand(k.slots[1], 0);
    const cosine = try b.mapped(try b.operand(k.slots[2], 0), count, 1);
    const sine = try b.mapped(try b.operand(k.slots[3], 0), count, 1);
    const other = try b.append(count, .{ .gather = .{
        .x = x,
        .indices = try b.slot(aliases[k.slots[4]] orelse k.slots[4]),
        .width = width,
        .count = width,
        .inner = 1,
    } });
    const a = try b.append(count, .{ .binary = .{ .op = .mul, .x = x, .y = cosine } });
    const d = try b.append(count, .{ .binary = .{ .op = .mul, .x = other, .y = sine } });
    b.plan.outputs[0] = try b.append(count, .{ .binary = .{ .op = .add, .x = a, .y = d } });
    _ = try b.plan.layout();
    b.slots[0] = out;
    return .{ .plan = b.plan, .slots = b.slots };
}

const DagPack = struct {
    binding_limit: usize,
    plan: dag.Dag = .{},
    inputs: [max_bindings]ir.ValueId = @splat(ir.invalid_id),
    ids: [dag.max_outputs]ir.NodeId = undefined,
    outputs: [dag.max_outputs]ir.ValueId = undefined,

    fn add(pack: *DagPack, p: BoundDag, node: ir.NodeId) !void {
        // A participant is an intact scheduled region. All reads must be
        // available before the anchor, and we never split a region here.
        if (p.plan.output_count != 1 or pack.plan.output_count == dag.max_outputs) return error.RegionFull;
        const out = pack.plan.output_count;
        pack.plan.output_count += 1;
        var bindings: [max_bindings]u8 = undefined;
        for (p.slots[1..p.plan.binding_count], 1..) |value, src| {
            for (pack.inputs, 0..) |id, i| {
                if (id == value or id == ir.invalid_id) {
                    if (i + pack.plan.output_count >= pack.binding_limit) return error.RegionFull;
                    bindings[src] = @intCast(i);
                    if (id == ir.invalid_id) {
                        pack.inputs[i] = value;
                        pack.plan.binding_count += 1;
                    }
                    break;
                }
            } else return error.RegionFull;
        }
        if (pack.plan.output_count + pack.plan.binding_count > pack.binding_limit) return error.RegionFull;
        var refs: [dag.capacity]dag.Ref = undefined;
        for (p.plan.ops(), 0..) |original, i| {
            var inst = original;
            switch (inst.op) {
                .load => |*v| v.binding = bindings[v.binding],
                .unary => |*v| v.x = refs[v.x],
                .binary => |*v| {
                    v.x = refs[v.x];
                    v.y = refs[v.y];
                },
                .cast => |*v| v.x = refs[v.x],
                .select => |*v| {
                    v.cond = refs[v.cond];
                    v.yes = refs[v.yes];
                    v.no = refs[v.no];
                },
                .broadcast => |*v| v.x = refs[v.x],
                .slice => |*v| v.x = refs[v.x],
                .gather => |*v| {
                    v.x = refs[v.x];
                    v.indices = bindings[v.indices];
                },
                .concat => |*v| {
                    v.x = refs[v.x];
                    v.y = refs[v.y];
                },
                .reduce => |*v| v.x = refs[v.x],
            }
            const r = for (pack.plan.ops(), 0..) |present, j| {
                if (std.meta.eql(inst, present)) break j;
            } else blk: {
                const next = pack.plan.len;
                if (next == dag.capacity) return error.RegionFull;
                pack.plan.instructions[next] = inst;
                pack.plan.len += 1;
                break :blk next;
            };
            refs[i] = @intCast(r);
        }
        pack.plan.outputs[out] = refs[p.plan.outputs[0]];
        pack.outputs[out] = p.slots[0];
        pack.ids[out] = node;
    }

    fn finish(pack: *const DagPack) !BoundDag {
        var plan = pack.plan;
        const n = plan.output_count;
        for (plan.instructions[0..plan.len]) |*inst| switch (inst.op) {
            .load => |*v| v.binding += n,
            .gather => |*v| v.indices += n,
            else => {},
        };
        plan.binding_count += n;
        _ = try plan.layout();
        var slots: [max_bindings]ir.ValueId = @splat(ir.invalid_id);
        @memcpy(slots[0..n], pack.outputs[0..n]);
        @memcpy(slots[n..plan.binding_count], pack.inputs[0..pack.plan.binding_count]);
        return .{ .plan = plan, .slots = slots };
    }
};

fn metalQ4KFusion(device: caps.DeviceCaps) bool {
    return device.fingerprint.backend == .metal and device.warp_size.value == 32 and
        device.max_workgroup_threads.value >= 128 and device.supports_subgroups.value;
}

fn fuseSwiGlu(rew: *const fusion.Rewritten, kernels: []?Kernel, producers: []const ?ir.NodeId, uses: []const u32, aliases: []const ?ir.ValueId, segments: []const u32, context: u32) !void {
    const graph = &rew.graph;
    for (graph.nodes.items) |n| {
        if (n.op != .binary or n.op.binary != .mul or n.epilogue.len != 0 or kernels[n.id] == null or kernels[n.id].?.expression != null) continue;
        const gate, const up = .{ n.inputs[0], n.inputs[1] };
        if (uses[gate] != 1 or uses[up] != 1 or !fusion.eliminable(graph.values.items[gate]) or
            !fusion.eliminable(graph.values.items[up]) or !sameShape(graph.values.items[gate], graph.values.items[n.output]) or
            !sameShape(graph.values.items[up], graph.values.items[n.output])) continue;
        const g, const u = .{ producers[gate] orelse continue, producers[up] orelse continue };
        if (segments[g] != segments[n.id] or segments[u] != segments[n.id]) continue;
        const gk, const uk = .{ kernels[g] orelse continue, kernels[u] orelse continue };
        if (gk.expression != null or gk.count != 3) continue;
        const left = gk.effectiveSpec();
        const right = siblingProjection(uk, false) orelse continue;
        if (left != .matvec_quant) continue;
        const p = left.matvec_quant;
        const x = aliases[gk.slots[1]] orelse gk.slots[1];
        if (p.codec_id != .gguf_q4_k or p.split_k != 1 or p.k != right.k or p.n != right.n or
            x != (aliases[uk.slots[1]] orelse uk.slots[1]) or p.epilogue.len != 1 or
            p.epilogue.ops[0] != .unary or p.epilogue.ops[0].unary != .silu) continue;
        const plan: msl.Q4KSwiGlu = .{ .k = p.k, .n = p.n, .groups = @max(2, p.rows_per_wg, right.rows_per_wg), .rows = if (p.n >= 4096) 2 else 1 };
        _ = plan.dispatch() catch continue;
        const spec: msl.KernelSpec = .{ .tensor = .{ .copy = p.n } };
        var k: Kernel = .{ .spec = spec, .expression = .{ .q4k_swiglu = plan } };
        for ([_]ir.ValueId{ n.output, x, gk.slots[2], uk.slots[2] }, 0..) |v, j| k.bind(@intCast(j), v);
        k.key = try shapeKey(rew, n, spec.codegen(), context);
        var h = std.hash.Fnv1a_64.init();
        hashScalar(&h, k.key.variant_hash);
        hashScalar(&h, @as(u32, 0x5357));
        hashScalar(&h, plan);
        k.key.variant_hash = h.final();
        kernels[g] = null;
        kernels[u] = null;
        kernels[n.id] = k;
    }
}

fn siblingProjection(k: Kernel, allow_unary: bool) ?msl.Matvec {
    if (k.expression != null or k.extra != null or k.factorized_scan != null or k.count != 3) return null;
    const spec = k.effectiveSpec();
    if (spec != .matvec_quant) return null;
    const p = spec.matvec_quant;
    const no_aux = p.epilogue.len == 0 or (allow_unary and p.epilogue.len == 1 and p.epilogue.ops[0] == .unary);
    return if (p.codec_id == .gguf_q4_k and p.split_k == 1 and no_aux and p.n >= 128) p else null;
}

fn readyAt(step: exec.Step, order: []const usize, anchor: usize) bool {
    for (step.wait_for) |prior| if (order[prior] >= anchor) return false;
    return true;
}

fn packProjections(rew: *const fusion.Rewritten, physical: *ir.Graph, kernels: []?Kernel, aliases: []const ?ir.ValueId, steps: []const exec.Step, order: []const usize, anchor: usize, context: u32, moved: *std.ArrayList(exec.CoProduced), temp: A) !bool {
    const head = steps[anchor].node;
    const lead = kernels[head].?;
    const p = siblingProjection(lead, true) orelse return false;
    const x = aliases[lead.slots[1]] orelse lead.slots[1];
    var pack: msl.Q4KSiblings = .{ .count = 1, .k = p.k, .groups = p.rows_per_wg, .rows = if (p.n >= 4096) 2 else 1 };
    pack.n[0] = p.n;
    if (p.epilogue.len != 0) pack.activations[0] = p.epilogue.ops[0].unary;
    var ids: [msl.Q4KSiblings.capacity]ir.NodeId = undefined;
    ids[0] = head;
    for (steps[anchor + 1 .. @min(anchor + 16, steps.len)]) |step| {
        if (physical.nodes.items[step.node].op == .barrier_sync) break;
        const candidate = kernels[step.node] orelse continue;
        const q = siblingProjection(candidate, true) orelse continue;
        if (q.k != p.k or (aliases[candidate.slots[1]] orelse candidate.slots[1]) != x or !readyAt(step, order, anchor)) continue;
        ids[pack.count] = step.node;
        pack.n[pack.count] = q.n;
        if (q.epilogue.len != 0) pack.activations[pack.count] = q.epilogue.ops[0].unary;
        pack.groups = @max(pack.groups, q.rows_per_wg);
        if (q.n >= 4096) pack.rows = 2;
        pack.count += 1;
        if (pack.count == msl.Q4KSiblings.capacity) break;
    }
    if (pack.count == 1) return false;
    _ = pack.dispatch() catch return false;
    var fused: Kernel = .{ .spec = .{ .tensor = .{ .copy = p.n } }, .expression = .{ .q4k_siblings = pack } };
    for (ids[0..pack.count], 0..) |id, j| {
        const orig = kernels[id].?;
        fused.bind(@intCast(j), orig.slots[0]);
        fused.bind(@intCast(pack.count + 1 + j), orig.slots[2]);
    }
    fused.bind(pack.count, x);
    fused.key = try shapeKey(rew, rew.graph.nodes.items[head], fused.effectiveSpec(), context);
    var h = std.hash.Fnv1a_64.init();
    hashScalar(&h, fused.key.variant_hash);
    hashScalar(&h, @as(u32, 0x514b));
    hashScalar(&h, pack);
    fused.key.variant_hash = h.final();
    const leader = &physical.nodes.items[head];
    leader.input_count = fused.count - pack.count;
    leader.epilogue = .{};
    @memcpy(leader.inputs[0..leader.input_count], fused.slots[pack.count..fused.count]);
    kernels[head] = fused;
    for (ids[1..pack.count], fused.slots[1..pack.count]) |id, value| {
        try moved.append(temp, .{ .value = value, .writer = head });
        kernels[id] = null;
        physical.nodes.items[id].input_count = 0;
        physical.nodes.items[id].epilogue = .{};
    }
    return true;
}

fn packIndependent(a: A, temp: A, rew: *const fusion.Rewritten, kernels: []?Kernel, aliases: []const ?ir.ValueId, physical: *ir.Graph, steps: []const exec.Step, extra_reads: [][]const ir.ValueId, binding_limit: usize, device: caps.DeviceCaps, context: u32) ![]const exec.CoProduced {
    const graph = &rew.graph;
    var moved: std.ArrayList(exec.CoProduced) = .empty;
    const order = try temp.alloc(usize, steps.len);
    for (steps, 0..) |step, i| order[step.node] = i;
    const q4k_capable = metalQ4KFusion(device);
    for (steps, 0..) |head, i| {
        const first = kernels[head.node] orelse continue;
        if (q4k_capable and try packProjections(rew, physical, kernels, aliases, steps, order, i, context, &moved, temp)) continue;
        const p = pointDag(graph, aliases, head.node, first) orelse continue;
        var pack: DagPack = .{ .binding_limit = binding_limit };
        pack.add(p, head.node) catch continue;
        const n = p.plan.workItems();
        for (steps[i + 1 .. @min(i + 16, steps.len)]) |next| {
            const v = graph.nodes.items[next.node];
            if (v.op == .barrier_sync) break;
            const k = kernels[next.node] orelse continue;
            // A wait on anything at or after the anchor means it cannot run
            // at the anchor's position. This also covers storage reuse waits.
            if (!readyAt(next, order, i)) continue;
            const q = pointDag(graph, aliases, next.node, k) orelse continue;
            // Avoid combining a tiny scalar with a long vector or a
            // gather that would leave most lanes idle in all but one arm.
            if (q.plan.workItems() != n and @max(n, q.plan.workItems()) > 64) continue;
            var trial = pack;
            trial.add(q, next.node) catch continue;
            _ = trial.finish() catch continue;
            pack = trial;
            if (pack.plan.output_count == dag.max_outputs) break;
        }
        if (pack.plan.output_count < 2) continue;
        const bound = try pack.finish();
        const spec: msl.KernelSpec = .{ .tensor = .{ .copy = bound.plan.workItems() } };
        var key = try shapeKey(rew, graph.nodes.items[head.node], spec.codegen(), context);
        key.variant_hash = dagHash(key.variant_hash, &bound.plan);
        const owned = try a.create(dag.Dag);
        owned.* = bound.plan;
        const prefix = owned.output_count;
        const fused: Kernel = .{ .spec = spec, .expression = .{ .fused_dag = owned }, .slots = bound.slots, .count = owned.binding_count, .key = key };
        setPhysicalReads(temp, &physical.nodes.items[head.node], fused, aliases, &extra_reads[head.node]) catch |err| {
            a.destroy(owned);
            return err;
        };
        freeExpressions(a, kernels[head.node..][0..1]);
        kernels[head.node] = fused;
        for (pack.ids[1..prefix], pack.outputs[1..prefix]) |id, value| {
            try moved.append(temp, .{ .value = value, .writer = head.node });
            freeExpressions(a, kernels[id..][0..1]);
            kernels[id] = null;
            physical.nodes.items[id].input_count = 0;
            physical.nodes.items[id].epilogue = .{};
            extra_reads[id] = &.{};
        }
    }
    return moved.items;
}

pub fn dagHash(seed: u64, plan: *const dag.Dag) u64 {
    var hash = std.hash.Fnv1a_64.init();
    hashScalar(&hash, @as(u32, 0xdaf1));
    hashScalar(&hash, seed);
    hashScalar(&hash, plan.binding_count);
    for (plan.roots()) |output| hashScalar(&hash, output);
    for (plan.ops()) |op| hashScalar(&hash, op);
    return hash.final();
}

/// Resolve only the declared sequence axis and keep original ValueIds for source bindings.
fn specializeSequence(a: A, source: *const ir.Graph, literals: *std.ArrayList(SequenceLiteral), options: Options, sequence: u32) !ir.Graph {
    if (options.incremental and sequence != 1) return error.InvalidSequence;
    var next_slot: u32 = 0;
    const position = if (options.incremental and source.graph_inputs.items.len == 2) source.graph_inputs.items[1] else null;
    var g = ir.Graph.init(a);
    errdefer g.deinit();
    for (source.values.items) |v| {
        var resolved = v;
        for (resolved.shape.dims[0..resolved.shape.rank]) |*d| switch (d.*) {
            .static => {},
            .symbolic => |sym| {
                if (sym != 0 or resolved.kind == .state) return error.UnresolvedDimension;
                d.* = .{ .static = sequence };
            },
        };
        _ = try g.addValue(resolved);
    }
    try g.graph_inputs.appendSlice(a, source.graph_inputs.items);
    try g.graph_outputs.appendSlice(a, source.graph_outputs.items);
    for (source.nodes.items) |n| {
        if (try SequenceLegalize.rewrite(&g, literals, n, options.incremental, position, &next_slot)) continue;
        const id = try g.addNode(n.op, n.inputSlice(), n.output);
        g.nodes.items[id].epilogue = n.epilogue;
    }
    return g;
}

const SequenceLegalize = struct {
    fn add(g: *ir.Graph, op: ir.Op, inputs: []const ir.ValueId, shape: ir.Shape) !ir.ValueId {
        const out = try g.addValue(.{ .id = undefined, .dtype = .f32, .shape = shape });
        _ = try g.addNode(op, inputs, out);
        return out;
    }

    fn float(g: *ir.Graph, id: ir.ValueId) !ir.ValueId {
        const d = g.values.items[id];
        return switch (d.dtype) {
            .f32 => id,
            .f16, .bf16 => add(g, .{ .unary = .cast }, &.{id}, d.shape),
            else => error.UnsupportedType,
        };
    }

    // A cast epilogue rounds at the checkpoint's activation precision while
    // keeping the internal buffer f32 for portable execution.
    fn rounded(g: *ir.Graph, id: ir.ValueId, dtype: ir.DType) !ir.ValueId {
        if (dtype != .bf16 and dtype != .f16) return id;
        const out = try g.addValue(.{ .id = undefined, .dtype = .f32, .shape = g.values.items[id].shape });
        const node = try g.addNode(.{ .unary = .cast }, &.{id}, out);
        try g.nodes.items[node].epilogue.append(.{ .cast = dtype });
        return out;
    }

    fn scalar(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), x: f32) !ir.ValueId {
        const id = try g.addValue(.{ .id = undefined, .dtype = .f32, .kind = .constant, .shape = .fromStatic(&.{}) });
        const data = try g.allocator.dupe(u32, &.{@bitCast(x)});
        errdefer g.allocator.free(data);
        try literals.append(g.allocator, .{ .id = id, .values = data });
        return id;
    }

    fn swapAxes(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), input: ir.ValueId, out: ir.ValueId) !void {
        var n: ir.Node = .{ .id = undefined, .output = out, .op = .{ .pad_slice_reshape = .{ .kind = .transpose, .perm = .{ 1, 0, 2, 3, 4, 5 } } } };
        n.input_count = 1;
        n.inputs[0] = input;
        try transpose(g, literals, n);
    }

    fn swappedShape(v: ir.TensorDesc) !ir.Shape {
        if (v.shape.rank != 3 or v.dtype != .f32) return error.UnsupportedAttention;
        return .fromStatic(&.{ try dim(v, 1), try dim(v, 0), try dim(v, 2) });
    }

    // A transposition is a gather on a flattened source followed by an alias.
    fn transpose(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), n: ir.Node) !void {
        try requireArity(n, 1);
        const x = g.values.items[n.inputs[0]];
        const out = g.values.items[n.output];
        if (x.dtype != .f32 or out.dtype != .f32 or x.shape.rank != out.shape.rank or n.epilogue.len != 0) return error.UnsupportedView;
        const perm = n.op.pad_slice_reshape.perm;
        var used: [ir.max_rank]bool = @splat(false);
        var prior: ?u8 = null;
        var contiguous = true;
        for (0..out.shape.rank) |i| {
            if (perm[i] >= out.shape.rank or used[perm[i]] or try dim(out, i) != try dim(x, perm[i])) return error.ShapeMismatch;
            used[perm[i]] = true;
            if (try dim(out, i) == 1) continue;
            if (prior) |axis| contiguous = contiguous and axis < perm[i];
            prior = perm[i];
        }
        if (contiguous) {
            _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{x.id}, out.id);
            return;
        }
        const count = try elems(out);
        if (count > 1_048_576) return error.UnsupportedView;
        var strides: [ir.max_rank]u32 = undefined;
        var stride: u32 = 1;
        var axis: usize = out.shape.rank;
        while (axis != 0) {
            axis -= 1;
            strides[axis] = stride;
            stride *= try dim(x, axis);
        }
        const idx = idx: {
            const indices = try g.allocator.alloc(u32, count);
            errdefer g.allocator.free(indices);
            for (indices, 0..) |*index, i| {
                var flat: u32 = @intCast(i);
                var src: u32 = 0;
                axis = out.shape.rank;
                while (axis != 0) {
                    axis -= 1;
                    const size = try dim(out, axis);
                    src += (flat % size) * strides[perm[axis]];
                    flat /= size;
                }
                index.* = src;
            }
            break :idx try indexLiteral(g, literals, indices);
        };
        const flat_shape: ir.Shape = .fromStatic(&.{count});
        const flat = try add(g, .{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{x.id}, flat_shape);
        const gathered = try add(g, .{ .gather = .{} }, &.{ flat, idx }, flat_shape);
        _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{gathered}, out.id);
    }

    // Takes ownership of data on success.
    fn indexLiteral(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), data: []const u32) !ir.ValueId {
        const id = try g.addValue(.{ .id = undefined, .dtype = .u32, .kind = .constant, .shape = .fromStatic(&.{data.len}) });
        try literals.append(g.allocator, .{ .id = id, .values = data });
        return id;
    }

    const RecurrentState = struct {
        id: ir.ValueId,
        slot: ?u32,

        fn init(g: *ir.Graph, words: u32, next_slot: ?*u32) !RecurrentState {
            const id = try g.addValue(.{ .id = undefined, .kind = .state, .dtype = .f32, .shape = .fromStatic(&.{words}) });
            const slot = if (next_slot) |counter| counter.* else return .{ .id = id, .slot = null };
            _ = try g.addNode(.{ .state_read = .{ .slot_id = slot } }, &.{}, id);
            next_slot.?.* = try std.math.add(u32, slot, 1);
            return .{ .id = id, .slot = slot };
        }

        fn commit(self: RecurrentState, g: *ir.Graph, effect: ir.ValueId) !void {
            const slot = self.slot orelse return;
            const next = try g.addValue(g.values.items[self.id]);
            _ = try g.addNode(.{ .state_write = .{ .slot_id = slot } }, &.{ self.id, effect }, next);
        }
    };

    fn appendCache(g: *ir.Graph, input: ir.ValueId, position: ir.ValueId, slot: u32) !ir.ValueId {
        var shape = g.values.items[input].shape;
        if (shape.rank != 3 or try dim(g.values.items[input], 1) != 1) return error.UnsupportedAttention;
        shape.dims[1] = .{ .symbolic = 1 };
        const desc: ir.TensorDesc = .{ .id = undefined, .kind = .state, .dtype = .f32, .shape = shape };
        const prior = try g.addValue(desc);
        _ = try g.addNode(.{ .state_read = .{ .slot_id = slot } }, &.{position}, prior);
        const next = try g.addValue(desc);
        _ = try g.addNode(.{ .state_write = .{ .slot_id = slot } }, &.{ prior, input, position }, next);
        return next;
    }

    fn depthwise(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), n: ir.Node, next_slot: ?*u32) !void {
        const attr = n.op.conv_nd;
        if ((n.input_count != 2 and n.input_count != 3) or attr.transposed or attr.strides[0] != 1 or attr.pads[3] != 0 or attr.dilations[0] == 0 or n.epilogue.len != 0) return error.UnsupportedConvolution;
        const x = g.values.items[n.inputs[0]];
        const w = g.values.items[n.inputs[1]];
        const out = g.values.items[n.output];
        if (x.dtype != .f32 or out.dtype != .f32 or x.shape.rank != 3 or !sameShape(x, out) or w.shape.rank != 3 or try dim(x, 0) != 1 or
            try dim(w, 0) != try dim(x, 1) or attr.groups != try dim(x, 1) or try dim(w, 1) != 1) return error.UnsupportedConvolution;
        const channels = try dim(x, 1);
        const steps = try dim(x, 2);
        const taps = try dim(w, 2);
        if (taps > 64 or steps > 1_048_576 or attr.pads[0] != try mul(taps - 1, attr.dilations[0])) return error.UnsupportedConvolution;
        if (next_slot != null and attr.pads[0] != 0) {
            const weight = try float(g, w.id);
            const history = try RecurrentState.init(g, try mul(channels, attr.pads[0]), next_slot);
            if (n.input_count == 3) {
                _ = try g.addNode(n.op, &.{ x.id, weight, history.id, try float(g, n.inputs[2]) }, n.output);
            } else {
                _ = try g.addNode(n.op, &.{ x.id, weight, history.id }, n.output);
            }
            try history.commit(g, n.output);
            return;
        }
        const weights = try add(g, .{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{try float(g, w.id)}, .fromStatic(&.{ 1, channels, taps }));
        var accum: ?ir.ValueId = null;
        if (n.input_count == 3) {
            const bias = try float(g, n.inputs[2]);
            const desc = g.values.items[bias];
            if (desc.shape.rank != 1 or try dim(desc, 0) != channels) return error.ShapeMismatch;
            accum = try add(g, .{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{bias}, .fromStatic(&.{ 1, channels, 1 }));
        }
        for (0..taps) |tap| {
            const back = attr.pads[0] - @as(u32, @intCast(tap)) * attr.dilations[0];
            if (back >= steps) continue;
            const inputs = if (back == 0) x.id else blk: {
                const idx = idx: {
                    const data = try g.allocator.alloc(u32, steps);
                    errdefer g.allocator.free(data);
                    for (data, 0..) |*item, t| item.* = if (t < back) steps else @as(u32, @intCast(t)) - back;
                    break :idx try indexLiteral(g, literals, data);
                };
                break :blk try add(g, .{ .gather = .{ .axis = -1 } }, &.{ x.id, idx }, x.shape);
            };
            const tap_idx = idx: {
                const data = try g.allocator.dupe(u32, &.{@intCast(tap)});
                errdefer g.allocator.free(data);
                break :idx try indexLiteral(g, literals, data);
            };
            const gain = try add(g, .{ .gather = .{ .axis = -1 } }, &.{ weights, tap_idx }, .fromStatic(&.{ 1, channels, 1 }));
            const part = try add(g, .{ .binary = .mul }, &.{ inputs, gain }, x.shape);
            accum = if (accum) |prior| try add(g, .{ .binary = .add }, &.{ prior, part }, x.shape) else part;
        }
        _ = try g.addNode(.{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{accum.?}, out.id);
    }

    fn rewrite(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), n: ir.Node, incremental: bool, position: ?ir.ValueId, next_slot: *u32) !bool {
        const out = g.values.items[n.output];
        switch (n.op) {
            .pad_slice_reshape => |attr| if (attr.kind == .transpose) {
                try transpose(g, literals, n);
                return true;
            },
            .conv_nd => |attr| if (attr.spatial_rank == 1) {
                try depthwise(g, literals, n, if (incremental) next_slot else null);
                return true;
            },
            .scan_linear => |attr| {
                if (attr.delta_rule and n.input_count == 5) {
                    if (attr.reverse) return error.UnsupportedScan;
                    const q = g.values.items[n.inputs[0]];
                    const state = try RecurrentState.init(g, try mul(try mul(try dim(out, 1), try dim(out, 2)), try dim(q, 2)), if (incremental) next_slot else null);
                    _ = try g.addNode(n.op, &(n.inputs[0..5].* ++ .{state.id}), n.output);
                    try state.commit(g, n.output);
                    return true;
                }
                if (incremental and n.input_count == 6 and !attr.delta_rule) {
                    if (attr.reverse) return error.NonCausalSequence;
                    const b = g.values.items[n.inputs[3]];
                    const state = try RecurrentState.init(g, try mul(try mul(try dim(out, 1), try dim(out, 2)), try dim(b, 2)), next_slot);
                    _ = try g.addNode(n.op, &(n.inputs[0..6].* ++ .{state.id}), n.output);
                    try state.commit(g, n.output);
                    return true;
                }
            },
            .sdpa => |attr| {
                try requireArity(n, 3);
                if (n.epilogue.len != 0) return error.UnsupportedEpilogue;
                if (incremental) {
                    if (!attr.causal) return error.NonCausalSequence;
                    const pos = position orelse return error.UnsupportedStatePosition;
                    const k = try appendCache(g, n.inputs[1], pos, next_slot.*);
                    const v = try appendCache(g, n.inputs[2], pos, next_slot.* + 1);
                    next_slot.* += 2;
                    _ = try g.addNode(n.op, &.{ n.inputs[0], k, v }, n.output);
                    return true;
                }
                var inputs: [3]ir.ValueId = undefined;
                for (n.inputSlice(), &inputs) |id, *dst| {
                    dst.* = try g.addValue(.{ .id = undefined, .dtype = .f32, .shape = try swappedShape(g.values.items[id]) });
                    try swapAxes(g, literals, id, dst.*);
                }
                const result = try add(g, n.op, &inputs, try swappedShape(out));
                try swapAxes(g, literals, result, n.output);
                return true;
            },
            .matmul => if (n.input_count > 2) {
                if (n.epilogue.len != 0) return error.UnsupportedEpilogue;
                const w = g.values.items[n.inputs[1]];
                const x = n.inputs[0];
                const xs = g.values.items[x].shape;
                const id = try codec(w);
                const op: ir.Op = .{ .orth_transform = .{ .kind = .had128 } };
                if (@import("core/quant_codec.zig").exl3Rate(id) != null) {
                    if (n.input_count < 4 or n.input_count > 6) return error.UnsupportedCodec;
                    const suh = try float(g, n.inputs[2]);
                    const svh = try float(g, n.inputs[3]);
                    const signed = try add(g, .{ .binary = .mul }, &.{ x, suh }, xs);
                    const rotated = try add(g, op, &.{signed}, xs);
                    const dots = try add(g, n.op, &.{ rotated, w.id }, out.shape);
                    const unrotated = try add(g, op, &.{dots}, out.shape);
                    const post = if (n.input_count >= 5 and g.values.items[n.inputs[4]].dtype.isFloat()) n.inputs[4] else null;
                    const scaled = if (post != null) try add(g, .{ .binary = .mul }, &.{ unrotated, svh }, out.shape) else unrotated;
                    _ = try g.addNode(.{ .binary = .mul }, &.{ scaled, if (post) |p| try float(g, p) else svh }, n.output);
                    return true;
                }
                if (id == .ternary_i2_s) {
                    if (n.input_count != 3 or xs.rank != 2 or out.shape.rank != 2) return error.UnsupportedCodec;
                    const precision: ir.DType = if (g.values.items[n.inputs[2]].dtype == .bf16) .bf16 else .f32;
                    const scale = try float(g, n.inputs[2]);
                    if (try elems(g.values.items[scale]) != 1) return error.UnsupportedCodec;
                    // The packed projection uses per-token int8 activations.
                    // Match the source dtype at the activation/scale boundaries
                    // before RNE; doing the rounding on full f32 scratch can
                    // amplify one-ULP backend differences into whole int8 steps.
                    const activation = try rounded(g, x, precision);
                    var row = xs;
                    row.dims[row.rank - 1] = .{ .static = 1 };
                    const absolute = try add(g, .{ .unary = .abs }, &.{activation}, xs);
                    const maxabs = try add(g, .{ .reduce_max = .{ .axis = -1, .keep_dims = true } }, &.{absolute}, row);
                    const lower_bound = try scalar(g, literals, 1e-5);
                    const maximum = try add(g, .{ .binary = .max }, &.{ maxabs, lower_bound }, row);
                    const r127 = try scalar(g, literals, 127);
                    const mult = try add(g, .{ .binary = .div }, &.{ r127, maximum }, row);
                    if (precision == .bf16) try g.nodes.items[g.nodes.items.len - 1].epilogue.append(.{ .cast = .bf16 });
                    const normalized = try rounded(g, try add(g, .{ .binary = .mul }, &.{ activation, mult }, xs), precision);
                    // Each node rounds to f32; adding/subtracting this bias rounds
                    // the bounded activation to an integer, ties to even.
                    const magic = try scalar(g, literals, 12_582_912);
                    const biased = try add(g, .{ .binary = .add }, &.{ normalized, magic }, xs);
                    const integer = try add(g, .{ .binary = .sub }, &.{ biased, magic }, xs);
                    const quantized = if (precision == .bf16) blk: {
                        // Quantizing the scale to the source dtype can round a
                        // maximum-magnitude activation to +/-128.
                        const hi = try scalar(g, literals, 127);
                        const lo = try scalar(g, literals, -128);
                        const clipped = try add(g, .{ .binary = .min }, &.{ integer, hi }, xs);
                        break :blk try add(g, .{ .binary = .max }, &.{ clipped, lo }, xs);
                    } else integer;
                    const dot = try rounded(g, try add(g, n.op, &.{ quantized, w.id }, out.shape), precision);
                    const denom = try rounded(g, try add(g, .{ .binary = .mul }, &.{ mult, scale }, row), precision);
                    const node = try g.addNode(.{ .binary = .div }, &.{ dot, denom }, n.output);
                    if (precision == .bf16) try g.nodes.items[node].epilogue.append(.{ .cast = .bf16 });
                    return true;
                }
                if (id == .nvfp4_e2m1) {
                    if (n.input_count != 4 and n.input_count != 5) return error.UnsupportedCodec;
                    const global = try float(g, n.inputs[3]);
                    if (try elems(g.values.items[global]) != 1) return error.InvalidBlockScale;
                    // Weight-only floating reference: dequantize E2M1 with both
                    // the per-block FP8 scale and the exported tensor scale.
                    // This does not emulate compressed activation arithmetic.
                    const dot = try add(g, n.op, n.inputSlice()[0..3], out.shape);
                    _ = try g.addNode(.{ .binary = .mul }, &.{ dot, global }, n.output);
                    return true;
                }
            },
            .binary => {
                try requireArity(n, 2);
                var inputs = n.inputs[0..2].*;
                for (&inputs) |*id| {
                    const v = g.values.items[id.*];
                    _ = broadcast(v, out) catch |err| switch (err) {
                        error.UnsupportedBroadcast => {
                            id.* = try expandBroadcast(g, literals, v, out);
                            continue;
                        },
                        else => return err,
                    };
                }
                if (std.mem.eql(ir.ValueId, &inputs, n.inputSlice())) return false;
                const node = try g.addNode(n.op, &inputs, n.output);
                g.nodes.items[node].epilogue = n.epilogue;
                return true;
            },
            else => {},
        }
        return false;
    }

    fn expandBroadcast(g: *ir.Graph, literals: *std.ArrayList(SequenceLiteral), v: ir.TensorDesc, out: ir.TensorDesc) !ir.ValueId {
        const count = try elems(out);
        if (count > 1_048_576 or v.dtype != .f32) return error.UnsupportedBroadcast;
        const in_flat = try add(g, .{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{v.id}, .fromStatic(&.{try elems(v)}));
        const indices = try g.addValue(.{ .id = undefined, .dtype = .u32, .kind = .constant, .shape = .fromStatic(&.{count}) });
        const data = try g.allocator.alloc(u32, count);
        {
            errdefer g.allocator.free(data);
            const shift = out.shape.rank - v.shape.rank;
            var from: [ir.max_rank]u32 = @splat(1);
            var to: [ir.max_rank]u32 = @splat(1);
            for (0..out.shape.rank) |i| {
                to[i] = try dim(out, i);
                if (i >= shift) from[i] = try dim(v, i - shift);
                if (from[i] != 1 and from[i] != to[i]) return error.ShapeMismatch;
            }
            for (data, 0..) |*index, flat| {
                var src: u32 = 0;
                var stride: u32 = 1;
                var position: u32 = @intCast(flat);
                var i: usize = out.shape.rank;
                while (i != 0) {
                    i -= 1;
                    src += (position % to[i]) % from[i] * stride;
                    stride *= from[i];
                    position /= to[i];
                }
                index.* = src;
            }
            try literals.append(g.allocator, .{ .id = indices, .values = data });
        }
        const flat = try add(g, .{ .gather = .{} }, &.{ in_flat, indices }, .fromStatic(&.{count}));
        return add(g, .{ .pad_slice_reshape = .{ .kind = .reshape } }, &.{flat}, out.shape);
    }
};

fn roughTime(a: A, device: *const caps.DeviceCaps, key: sched.ShapeKey) f64 {
    const list = sched.generate(a, device, key, 1) catch return @max(device.graph_launch_overhead_us.value, 0);
    defer a.free(list);
    return if (list.len == 0) @max(device.graph_launch_overhead_us.value, 0) else list[0].estimate.roof_us;
}

fn dim(v: ir.TensorDesc, i: usize) !u32 {
    if (i >= v.shape.rank) return error.InvalidShape;
    return switch (v.shape.dims[i]) {
        .static => |x| if (x != 0) std.math.cast(u32, x) orelse error.InvalidShape else error.InvalidShape,
        .symbolic => error.UnresolvedDimension,
    };
}

fn mul(a: u32, b: u32) !u32 {
    return std.math.mul(u32, a, b) catch error.InvalidShape;
}

fn volume(v: ir.TensorDesc, begin: usize, end: usize) !u32 {
    if (end > v.shape.rank) return error.InvalidShape;
    var n: u32 = 1;
    for (begin..end) |i| n = try mul(n, try dim(v, i));
    return n;
}

fn elems(v: ir.TensorDesc) !u32 {
    return volume(v, 0, v.shape.rank);
}

fn codec(v: ir.TensorDesc) !msl.CodecId {
    const id: msl.CodecId = switch (v.dtype) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        .packed_quant => std.enums.fromInt(msl.CodecId, v.codec_id) orelse return error.UnsupportedCodec,
        else => return error.UnsupportedType,
    };
    _ = try msl.geometry(id);
    return id;
}

pub fn hpleCodeBytes(id: msl.CodecId) ?u32 {
    return switch (id) {
        .hple_2b => 32,
        .hple_2_5b => 43,
        .hple_3b => 48,
        .hple_4b => 64,
        else => null,
    };
}

fn valueBytes(v: ir.TensorDesc, separate_scales: bool) !u64 {
    if (v.dtype == .packed_quant) {
        const id = std.enums.fromInt(msl.CodecId, v.codec_id) orelse return error.UnsupportedCodec;
        if (hpleCodeBytes(id) != null) {
            if (v.kind != .weight or v.shape.rank != 2 or v.storage_bytes == 0) return error.InvalidStorageSize;
            // Validated against the mapped range at bind time; never allocate
            // a device buffer for this weight or charge it to device placement.
            return 0;
        }
    }
    const count = v.shape.staticElems() orelse return error.UnresolvedDimension;
    if (count == 0) return error.InvalidShape;
    const bytes = if (v.dtype.byteSize()) |size| try std.math.mul(u64, count, size) else blk: {
        if (v.shape.rank == 0) return error.InvalidShape;
        const width = try dim(v, v.shape.rank - 1);
        const geometry = try msl.geometry(try codec(v));
        break :blk try std.math.mul(u64, try geometry.rowBytes(width), count / width);
    };
    if (v.storage_bytes != 0 and (if (separate_scales) count / 2 else bytes) != v.storage_bytes) return error.InvalidStorageSize;
    return bytes;
}

fn axisIndex(axis: i8, rank: u8) !usize {
    const i = if (axis < 0) @as(i16, rank) + axis else axis;
    if (i < 0 or i >= rank) return error.InvalidAxis;
    return @intCast(i);
}

fn checkEpilogueOp(g: *const ir.Graph, n: ir.Node, op: ir.EpilogueOp) !void {
    const vals = g.values.items;
    const out = vals[n.output];
    switch (op) {
        .add_residual => |id| {
            if (vals[id].dtype != .f32 or !sameShape(vals[id], out)) return error.InvalidEpilogue;
        },
        .add_bias, .mul_scale => |id| {
            const axis = if (n.op == .conv_nd) 1 else out.shape.rank -| 1;
            const c = if (out.shape.rank == 0) 1 else try dim(out, axis);
            if (vals[id].dtype != .f32 or try elems(vals[id]) != c) return error.InvalidEpilogue;
        },
        .orth_transform => |kind| if (kind != .none) return error.UnsupportedKernel,
        .cast => |dtype| if (dtype != .f32 and dtype != .bf16 and dtype != .f16) return error.UnsupportedOutputType,
        .quant_pack => return error.UnsupportedKernel,
        else => {},
    }
}

fn sameShape(x: ir.TensorDesc, y: ir.TensorDesc) bool {
    if (x.shape.rank != y.shape.rank) return false;
    for (x.shape.slice(), y.shape.slice()) |xd, yd| if (!xd.eql(yd)) return false;
    return true;
}

fn requireArity(n: ir.Node, count: u8) !void {
    if (n.input_count != count) return error.InvalidArity;
}

/// Lower a broadcast representable by cycling a dense run of axes and repeating
/// each element across the trailing unit axes. Reject interleaved unit axes.
fn broadcast(v: ir.TensorDesc, out: ir.TensorDesc) !struct { period: u32, repeat: u32 } {
    if (v.shape.rank > out.shape.rank) return error.ShapeMismatch;
    var period: u32 = 1;
    var repeat: u32 = 1;
    var stage: enum { leading, data, trailing } = .leading;
    const shift = out.shape.rank - v.shape.rank;
    for (0..out.shape.rank) |i| {
        const to = try dim(out, i);
        const from = if (i < shift) 1 else try dim(v, i - shift);
        if (from != 1 and from != to) return error.ShapeMismatch;
        if (to == 1) continue;
        if (from != 1) {
            if (stage == .trailing) return error.UnsupportedBroadcast;
            stage = .data;
            period = try mul(period, from);
        } else if (stage != .leading) {
            stage = .trailing;
            repeat = try mul(repeat, to);
        }
    }
    return .{ .period = period, .repeat = repeat };
}

fn lowerRoutedExl3(g: *const ir.Graph, n: ir.Node, stage: @FieldType(tune.RoutedExl3, "stage")) !Kernel {
    try requireArity(n, 4);
    const vals = g.values.items;
    const x, const bank, const routes, const meta, const out = .{ vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]], vals[n.inputs[3]], vals[n.output] };
    if (x.dtype != .f32 or out.dtype != .f32 or routes.dtype != .u32 or bank.dtype != .u8 or meta.dtype != .u32 or
        routes.shape.rank != 2 or out.shape.rank != 3 or bank.shape.rank != 1 or meta.shape.rank != 2 or try dim(meta, 1) != 5 or
        (x.shape.rank != 3 and !(x.shape.rank == 2 and stage == .rotate_input))) return error.InvalidExpertShape;
    const tokens = try dim(routes, 0);
    const top_k = try dim(routes, 1);
    const broadcast_input = x.shape.rank == 2;
    const input_width = try dim(x, x.shape.rank - 1);
    const output_width = try dim(out, 2);
    if (try dim(x, 0) != tokens or try dim(out, 0) != tokens or try dim(out, 1) != top_k or
        (!broadcast_input and try dim(x, 1) != top_k) or (stage != .dot and input_width != output_width)) return error.InvalidExpertShape;
    var kernel: Kernel = .{
        .extra = .{ .routed_exl3 = .{
            .tokens = tokens,
            .top_k = top_k,
            .experts = try dim(meta, 0),
            .bank_bytes = try dim(bank, 0),
            .input_width = input_width,
            .output_width = output_width,
            .stage = stage,
            .broadcast_input = broadcast_input,
        } },
        .spec = .{ .tensor = .{ .copy = try elems(out) } },
    };
    kernel.bind(0, n.output);
    for (n.inputSlice(), 1..) |id, slot| kernel.bind(@intCast(slot), id);
    return kernel;
}

fn lower(g: *const ir.Graph, n: ir.Node, producers: []const ?ir.NodeId, options: Options) !?Kernel {
    const vals = g.values.items;
    const out = vals[n.output];
    var kernel: Kernel = .{};
    kernel.bind(0, n.output);
    if (n.input_count != 0) kernel.bind(1, n.inputs[0]);
    if (n.epilogue.len != 0) switch (n.op) {
        .unary, .binary, .conv_nd, .matmul => {},
        else => return error.UnsupportedEpilogue,
    };
    switch (n.op) {
        .barrier_sync => return null,
        .state_read => {
            if (out.shape.rank == 1 and options.incremental) {
                try requireArity(n, 0);
                return null;
            }
            try requireArity(n, 1);
            if (vals[n.inputs[0]].dtype != .u32 or try elems(vals[n.inputs[0]]) != 1) return error.UnsupportedState;
            return null;
        },
        .state_write => |attr| {
            if (out.shape.rank == 1 and options.incremental) {
                try requireArity(n, 2);
                const read = g.nodes.items[producers[n.inputs[0]] orelse return error.UnsupportedState];
                const effect = g.nodes.items[producers[n.inputs[1]] orelse return error.UnsupportedState];
                if (read.op != .state_read or read.op.state_read.slot_id != attr.slot_id or !sameShape(vals[read.output], out)) return error.UnsupportedState;
                const state_input = switch (effect.op) {
                    .conv_nd => if (effect.op.conv_nd.spatial_rank == 1 and effect.input_count >= 3) effect.inputs[2] else return error.UnsupportedState,
                    .scan_linear => if (effect.input_count == (if (effect.op.scan_linear.delta_rule) @as(u8, 6) else 7)) effect.inputs[effect.input_count - 1] else return error.UnsupportedState,
                    else => return error.UnsupportedState,
                };
                if (state_input != read.output) return error.UnsupportedState;
                return null;
            }
            try requireArity(n, 3);
            const prior = g.nodes.items[producers[n.inputs[0]] orelse return error.UnsupportedState];
            const source = vals[n.inputs[1]];
            const pos = vals[n.inputs[2]];
            if (prior.op != .state_read or prior.op.state_read.slot_id != attr.slot_id or prior.inputs[0] != pos.id or
                pos.dtype != .u32 or try elems(pos) != 1 or source.dtype != .f32 or
                try dim(vals[prior.output], 0) != try dim(out, 0) or try dim(vals[prior.output], 2) != try dim(out, 2)) return error.UnsupportedState;
            const width = try mul(try dim(out, 0), try dim(out, 2));
            if (try elems(source) != width) return error.ShapeMismatch;
            kernel.bind(1, source.id);
            kernel.bind(3, pos.id);
            kernel.spec = .{ .tensor = .{ .cache_append = .{ .capacity = options.context, .width = width, .dtype = options.kv_dtype } } };
            return kernel;
        },
        else => {},
    }
    if (out.dtype != .f32 and n.op != .pad_slice_reshape and n.op != .topk) return error.UnsupportedOutputType;
    switch (n.op) {
        .matmul => |attr| {
            if (n.input_count != 2 and n.input_count != 3) return error.InvalidArity;
            const x, const w = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
            if (n.input_count == 3 and (w.dtype != .packed_quant or w.codec_id != @backingInt(msl.CodecId.nvfp4_e2m1))) return error.UnsupportedCodec;
            if (!attr.accumulate_f32 or !attr.transpose_b or x.dtype != .f32 or x.shape.rank == 0 or x.shape.rank > 2 or w.shape.rank != 2 or out.shape.rank != x.shape.rank) return error.UnsupportedMatmul;
            const depth = try dim(x, x.shape.rank - 1);
            const columns = try dim(w, 0);
            const rows = if (x.shape.rank == 2) try dim(x, 0) else 1;
            if (depth != try dim(w, 1) or columns != try dim(out, out.shape.rank - 1) or (out.shape.rank == 2 and rows != try dim(out, 0))) return error.ShapeMismatch;
            kernel.bind(2, w.id);
            const id = try codec(w);
            kernel.spec = if (rows == 1) .{ .matvec_quant = .{ .k = depth, .n = columns, .codec_id = id, .epilogue = n.epilogue } } else .{ .matmul_tiled = .{ .m = rows, .k = depth, .n = columns, .codec_id = id, .epilogue = n.epilogue } };
        },
        .conv_nd => |attr| {
            if (options.incremental and attr.spatial_rank == 1) {
                if (n.input_count != 3 and n.input_count != 4) return error.InvalidArity;
                const x, const w, const state = .{ vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]] };
                if (x.dtype != .f32 or w.dtype != .f32 or state.kind != .state or state.dtype != .f32 or n.epilogue.len != 0) return error.UnsupportedConvolution;
                const plan: tune.ConvHistory = .{ .channels = try dim(x, 1), .taps = try dim(w, 2), .dilation = attr.dilations[0], .bias = n.input_count == 4 };
                for (n.inputSlice(), 1..) |id, slot| kernel.bind(@intCast(slot), id);
                kernel.extra = .{ .conv_history = plan };
                kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
                return kernel;
            }
            try requireArity(n, 2);
            const x, const w = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
            if (x.dtype != .f32 or w.dtype != .f32 or attr.spatial_rank != 2 or attr.transposed or attr.dilations[0] != 1 or attr.dilations[1] != 1 or
                attr.pads[0] != attr.pads[3] or attr.pads[1] != attr.pads[4] or x.shape.rank != 4 or w.shape.rank != 4 or out.shape.rank != 4) return error.UnsupportedConvolution;
            const s: msl.Conv2d = .{ .batch = try dim(x, 0), .in_c = try dim(x, 1), .out_c = try dim(w, 0), .in_h = try dim(x, 2), .in_w = try dim(x, 3), .kh = try dim(w, 2), .kw = try dim(w, 3), .groups = attr.groups, .stride = attr.strides[0..2].*, .pad = attr.pads[0..2].*, .epilogue = n.epilogue };
            const hw = try s.outShape();
            if (s.groups == 0 or s.in_c % s.groups != 0 or try dim(w, 1) != s.in_c / s.groups or s.batch != try dim(out, 0) or s.out_c != try dim(out, 1) or hw[0] != try dim(out, 2) or hw[1] != try dim(out, 3)) return error.ShapeMismatch;
            kernel.bind(2, w.id);
            kernel.spec = .{ .conv2d_direct = s };
        },
        .unary => |op| {
            try requireArity(n, 1);
            const x = vals[n.inputs[0]];
            if (!sameShape(x, out)) return error.ShapeMismatch;
            if (op == .cast and x.dtype != .f32) {
                if (n.epilogue.len != 0) return error.UnsupportedEpilogue;
                kernel.spec = .{ .tensor = switch (x.dtype) {
                    .u32 => .{ .u32_to_f32 = try elems(x) },
                    .f16, .bf16 => .{ .decode = .{ .codec_id = try codec(x), .width = try elems(x), .rows = 1 } },
                    else => return error.UnsupportedCast,
                } };
            } else {
                if (x.dtype != .f32) return error.UnsupportedType;
                kernel.spec = .{ .elementwise = .{ .op = .{ .unary = op }, .count = try elems(out), .epilogue = n.epilogue } };
            }
        },
        .binary => |op| {
            try requireArity(n, 2);
            const x, const y = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
            if (x.dtype != .f32 or y.dtype != .f32) return error.UnsupportedType;
            const l = try broadcast(x, out);
            const r = try broadcast(y, out);
            kernel.bind(2, y.id);
            kernel.spec = .{ .elementwise = .{ .op = .{ .binary = op }, .count = try elems(out), .lhs_period = l.period, .lhs_repeat = l.repeat, .rhs_period = r.period, .rhs_repeat = r.repeat, .epilogue = n.epilogue } };
        },
        .codec_unpack => |op| {
            try requireArity(n, 1);
            const x = vals[n.inputs[0]];
            if (x.dtype != .packed_quant or x.codec_id != op.codec_id or op.target_dtype != out.dtype or !sameShape(x, out) or x.shape.rank == 0) return error.UnsupportedCodec;
            const width = try dim(x, x.shape.rank - 1);
            kernel.spec = .{ .tensor = .{ .decode = .{ .codec_id = try codec(x), .width = width, .rows = (try elems(x)) / width } } };
        },
        .gather => |attr| {
            if (n.input_count == 6 and options.sequence != null) {
                const table, const tokens = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
                const id = std.enums.fromInt(msl.CodecId, table.codec_id) orelse return error.UnsupportedCodec;
                if (table.dtype != .packed_quant or hpleCodeBytes(id) == null or attr.axis != 0 or tokens.kind != .input or tokens.dtype != .u32 or
                    tokens.shape.rank != 1 or out.shape.rank != 2) return error.UnsupportedGather;
                const width = try dim(table, 1);
                const heads = try dim(vals[n.inputs[3]], 0);
                const order = try dim(vals[n.inputs[2]], 0);
                const steps = try dim(tokens, 0);
                if (width % 128 != 0 or order < 2 or heads % (order - 1) != 0 or !sameShape(vals[n.inputs[3]], vals[n.inputs[4]]) or
                    try dim(out, 0) != steps or try dim(out, 1) != try mul(width, heads) or vals[n.inputs[5]].dtype != .u32 or try elems(vals[n.inputs[5]]) != 1) return error.ShapeMismatch;
                for (n.inputSlice(), 1..) |value, slot| kernel.bind(@intCast(slot), value);
                kernel.mapped_gather = .{ .rows = try dim(table, 0), .width = width, .order = order, .heads = heads, .steps = steps, .codec = id };
                kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
                return kernel;
            }
            try requireArity(n, 2);
            const x, const indices = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
            if (indices.dtype != .u32 and indices.dtype != .i32) return error.UnsupportedIndices;
            const axis = try axisIndex(attr.axis, x.shape.rank);
            if (indices.dtype == .u32 and x.dtype == .f32 and x.shape.rank == 2 and axis == 1 and sameShape(indices, out) and
                out.shape.rank == 2 and try dim(x, 0) == try dim(out, 0))
            {
                kernel.bind(2, indices.id);
                kernel.extra = .{ .row_gather = .{ .indices = .{ .rows = try dim(x, 0), .width = try dim(x, 1), .k = try dim(out, 1) } } };
                kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
                return kernel;
            }
            if (@as(usize, x.shape.rank) - 1 + indices.shape.rank != out.shape.rank) return error.ShapeMismatch;
            for (x.shape.slice()[0..axis], out.shape.slice()[0..axis]) |lhs, rhs| if (!lhs.eql(rhs)) return error.ShapeMismatch;
            const middle = axis + indices.shape.rank;
            for (indices.shape.slice(), out.shape.slice()[axis..middle]) |lhs, rhs| if (!lhs.eql(rhs)) return error.ShapeMismatch;
            for (x.shape.slice()[axis + 1 ..], out.shape.slice()[middle..]) |lhs, rhs| if (!lhs.eql(rhs)) return error.ShapeMismatch;
            const width = try dim(x, axis);
            const outer = try volume(x, 0, axis);
            const inner = try volume(x, axis + 1, x.shape.rank);
            const count = try elems(indices);
            kernel.bind(3, indices.id);
            kernel.spec = .{ .tensor = if (axis == 0 and x.dtype != .f32) blk: {
                if (indices.dtype != .u32) return error.UnsupportedIndices;
                break :blk .{ .gather_rows = .{ .codec_id = try codec(x), .rows = width, .width = inner, .count = count } };
            } else blk: {
                if (x.dtype != .f32) return error.UnsupportedType;
                break :blk .{ .gather_last = .{ .rows = outer, .width = width, .count = count, .inner = inner, .signed = indices.dtype == .i32 } };
            } };
        },
        .reduce_sum, .reduce_max => |attr| {
            try requireArity(n, 1);
            const x = vals[n.inputs[0]];
            if (x.dtype != .f32) return error.UnsupportedType;
            const axis = try axisIndex(attr.axis, x.shape.rank);
            if (out.shape.rank != x.shape.rank - @intFromBool(!attr.keep_dims)) return error.ShapeMismatch;
            var j: usize = 0;
            for (x.shape.slice(), 0..) |d, i| {
                if (i == axis) {
                    if (!attr.keep_dims) continue;
                    if (try dim(out, j) != 1) return error.ShapeMismatch;
                } else if (!d.eql(out.shape.dims[j])) return error.ShapeMismatch;
                j += 1;
            }
            const outer = try volume(x, 0, axis);
            const inner = try volume(x, axis + 1, x.shape.rank);
            const width = try dim(x, axis);
            kernel.spec = .{ .tensor = if (n.op == .reduce_sum)
                .{ .reduce_sum = .{ .outer = outer, .inner = inner, .width = width } }
            else
                .{ .reduce_max = .{ .outer = outer, .inner = inner, .width = width } } };
        },
        .topk => |attr| {
            try requireArity(n, 1);
            const x = vals[n.inputs[0]];
            const axis = try axisIndex(attr.axis, x.shape.rank);
            if (!attr.largest or attr.k == 0 or axis + 1 != x.shape.rank or x.dtype != .f32 or out.dtype != .u32) return error.UnsupportedTopK;
            const width = try dim(x, axis);
            const rows = try volume(x, 0, axis);
            if (attr.k > width or x.shape.rank != out.shape.rank or try dim(out, axis) != attr.k) return error.ShapeMismatch;
            for (x.shape.slice()[0..axis], out.shape.slice()[0..axis]) |lhs, rhs| if (!lhs.eql(rhs)) return error.ShapeMismatch;
            if (attr.k == 1) {
                kernel.spec = .{ .reduce_norm = .{ .kind = .argmax, .width = width, .rows = rows } };
            } else {
                kernel.extra = .{ .topk = .{ .rows = rows, .width = width, .k = attr.k } };
                kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
                return kernel;
            }
        },
        .where => {
            try requireArity(n, 3);
            for (n.inputSlice()) |id| if (vals[id].dtype != .f32) return error.UnsupportedType;
            if (!sameShape(vals[n.inputs[0]], out) or !sameShape(vals[n.inputs[1]], out) or try elems(vals[n.inputs[2]]) != 1) return error.ShapeMismatch;
            kernel.bind(2, n.inputs[1]);
            kernel.bind(3, n.inputs[2]);
            kernel.extra = .{ .select_scalar_else = .{ .count = try elems(out) } };
            kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
            return kernel;
        },
        .pad_slice_reshape => |attr| switch (attr.kind) {
            .reshape => {
                try requireArity(n, 1);
                const x = vals[n.inputs[0]];
                if (out.dtype != x.dtype or out.dtype.byteSize() != 4 or try elems(x) != try elems(out)) return error.UnsupportedView;
                kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
            },
            .concat => {
                try requireArity(n, 2);
                const x, const y = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
                const axis = try axisIndex(attr.axis, out.shape.rank);
                if (axis + 1 != out.shape.rank or x.shape.rank != out.shape.rank or y.shape.rank != out.shape.rank or x.dtype != .f32 or y.dtype != .f32 or out.dtype != .f32) return error.UnsupportedView;
                for (0..axis) |i| if (try dim(x, i) != try dim(out, i) or try dim(y, i) != try dim(out, i)) return error.ShapeMismatch;
                kernel.bind(2, y.id);
                kernel.spec = .{ .tensor = .{ .concat_last = .{ .rows = try volume(out, 0, axis), .left = try dim(x, axis), .right = try dim(y, axis) } } };
            },
            else => return error.UnsupportedView,
        },
        .orth_transform => |attr| {
            if (n.input_count == 4 and attr.kind == .had128) return try lowerRoutedExl3(g, n, if (attr.inverse) .rotate_output else .rotate_input);
            try requireArity(n, 1);
            const x = vals[n.inputs[0]];
            const width: u32 = switch (attr.kind) {
                .had128 => 128,
                .fwht64 => 64,
                else => return error.UnsupportedKernel,
            };
            if (x.dtype != .f32 or !sameShape(x, out) or x.shape.rank == 0 or try dim(x, x.shape.rank - 1) % width != 0) return error.InvalidShape;
            kernel.codegen = .{ .orth_transform = .{ .kind = attr.kind, .inverse = attr.inverse, .rows = (try elems(out)) / width } };
            return kernel;
        },
        .scan_linear => |attr| {
            if (options.sequence != null and n.input_count == 6 and attr.delta_rule) {
                if (attr.axis != 0 or attr.reverse or out.shape.rank != 3) return error.UnsupportedScan;
                const q, const k, const v, const decay, const beta, const state = .{
                    vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]], vals[n.inputs[3]], vals[n.inputs[4]], vals[n.inputs[5]],
                };
                for (n.inputSlice()) |id| if (vals[id].dtype != .f32) return error.UnsupportedScan;
                const steps = try dim(out, 0);
                const heads = try dim(out, 1);
                if (!sameShape(q, k) or q.shape.rank != 3 or !sameShape(v, out) or !sameShape(decay, beta) or decay.shape.rank != 2 or
                    try dim(q, 0) != steps or try dim(decay, 0) != steps or try dim(decay, 1) != heads or state.kind != .state) return error.ShapeMismatch;
                for (n.inputSlice(), 1..) |id, slot| kernel.bind(@intCast(slot), id);
                kernel.extra = .{ .delta_scan = .{ .steps = steps, .key_heads = try dim(q, 1), .value_heads = heads, .keys = try dim(q, 2), .values = try dim(out, 2), .persistent = options.incremental } };
                kernel.spec = .{ .tensor = .{ .copy = try elems(out) } };
                return kernel;
            }
            if ((n.input_count == 6 or (options.incremental and n.input_count == 7)) and !attr.delta_rule) {
                if (attr.axis != 0 or out.shape.rank != 3) return error.UnsupportedScan;
                const x, const decay, const dt, const b, const c, const d = .{
                    vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]], vals[n.inputs[3]], vals[n.inputs[4]], vals[n.inputs[5]],
                };
                for (n.inputSlice()) |id| if (vals[id].dtype != .f32) return error.UnsupportedScan;
                const steps = try dim(out, 0);
                const heads = try dim(out, 1);
                if (!sameShape(x, out) or !sameShape(decay, dt) or !sameShape(b, c) or decay.shape.rank != 2 or b.shape.rank != 3 or d.shape.rank != 1 or
                    try dim(decay, 0) != steps or try dim(decay, 1) != heads or try dim(b, 0) != steps or try dim(d, 0) != heads) return error.ShapeMismatch;
                const plan: tune.FactorizedScan = .{ .steps = steps, .heads = heads, .head_dim = try dim(out, 2), .groups = try dim(b, 1), .state = try dim(b, 2), .reverse = attr.reverse, .persistent = n.input_count == 7 };
                _ = try plan.bindingBytes();
                for (n.inputSlice(), 1..) |id, slot| kernel.bind(@intCast(slot), id);
                kernel.factorized_scan = plan;
                return kernel;
            }
            try requireArity(n, 3);
            const x, const rhs, const meta = .{ vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]] };
            if (attr.axis != 0 or out.shape.rank != 2 or x.dtype != .f32 or rhs.dtype != .f32 or meta.dtype != .f32) return error.UnsupportedScan;
            const steps = try dim(out, 0);
            const channels = try dim(out, 1);
            const width = if (attr.delta_rule) blk: {
                if (!sameShape(rhs, out) or x.shape.rank != 2 or try dim(x, 0) != steps or meta.shape.rank != 1 or try dim(meta, 0) != steps) return error.ShapeMismatch;
                break :blk try dim(x, 1);
            } else blk: {
                if (!sameShape(x, out) or rhs.shape.rank != 4 or try dim(rhs, 0) != steps or try dim(rhs, 1) != channels or try dim(rhs, 3) != 3 or meta.shape.rank != 1 or try dim(meta, 0) != channels) return error.ShapeMismatch;
                break :blk try dim(rhs, 2);
            };
            kernel.bind(2, rhs.id);
            kernel.bind(3, meta.id);
            kernel.codegen = .{ .scan_linear = .{ .steps = steps, .channels = channels, .state_width = width, .delta_rule = attr.delta_rule, .reverse = attr.reverse } };
            return kernel;
        },
        .grouped_matmul => |attr| {
            if (n.input_count == 4 and attr.transpose_b and attr.groups_axis == 1) return try lowerRoutedExl3(g, n, .dot);
            if ((n.input_count != 3 and n.input_count != 4) or !attr.transpose_b or attr.groups_axis != 0) return error.UnsupportedGroupedMatmul;
            const x, const bank, const routes = .{ vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]] };
            if (x.dtype != .f32 or routes.dtype != .u32 or x.shape.rank != 2 or bank.shape.rank != 3 or routes.shape.rank != 2) return error.ShapeMismatch;
            const tokens = try dim(x, 0);
            const k = try dim(x, 1);
            const columns = try dim(bank, 1);
            const top_k = try dim(routes, 1);
            const weighted = n.input_count == 4;
            if (try dim(bank, 2) != k or try dim(routes, 0) != tokens or out.shape.rank != @as(u8, if (weighted) 2 else 3) or
                try dim(out, 0) != tokens or try dim(out, out.shape.rank - 1) != columns or (!weighted and try dim(out, 1) != top_k)) return error.ShapeMismatch;
            kernel.bind(2, bank.id);
            kernel.bind(3, routes.id);
            if (weighted) {
                const scores = vals[n.inputs[3]];
                if (scores.dtype != .f32 or !sameShape(scores, routes)) return error.ShapeMismatch;
                kernel.bind(4, scores.id);
            }
            kernel.codegen = .{ .grouped_matmul = .{ .tokens = tokens, .n = columns, .k = k, .experts = try dim(bank, 0), .top_k = top_k, .codec_id = try codec(bank), .weighted_reduce = weighted } };
            return kernel;
        },
        .sdpa => |attr| {
            try requireArity(n, 3);
            const q, const k, const v = .{ vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]] };
            if (options.sequence != null and !options.incremental) {
                if (q.dtype != .f32 or q.shape.rank != 3 or k.shape.rank != 3 or !sameShape(k, v) or !sameShape(q, out) or attr.softcap != 0) return error.UnsupportedAttention;
                const tokens = try dim(k, 0);
                const queries = try dim(q, 0);
                const kv_heads = try dim(k, 1);
                const head_dim = try dim(q, 2);
                const kv_codec = try codec(k);
                if (kv_codec != try codec(v) or try dim(k, 2) != head_dim or (attr.causal and tokens != queries) or
                    (attr.kv_heads != 0 and attr.kv_heads != kv_heads) or (attr.sliding_window != 0 and attr.sliding_window < tokens)) return error.UnsupportedAttention;
                kernel.bind(2, k.id);
                kernel.bind(3, v.id);
                kernel.codegen = .{ .sdpa = .{ .tokens = tokens, .queries = queries, .q_heads = try dim(q, 1), .kv_heads = kv_heads, .head_dim = head_dim, .scale = attr.scale, .causal = attr.causal, .kv_codec = kv_codec } };
                return kernel;
            }
            if (q.dtype != .f32 or k.dtype != .f32 or v.dtype != .f32 or q.shape.rank != 3 or k.shape.rank != 3 or v.shape.rank != 3 or try dim(q, 1) != 1 or
                attr.softcap != 0 or out.dtype != .f32 or out.shape.rank != 3) return error.UnsupportedAttention;
            const head_dim = try dim(q, 2);
            const q_heads = try dim(q, 0);
            const kv = try dim(k, 0);
            const value_dim = try dim(v, 2);
            if (try dim(k, 2) != head_dim or try dim(v, 0) != kv or !k.shape.dims[1].eql(v.shape.dims[1]) or
                try dim(out, 0) != q_heads or try dim(out, 1) != 1 or try dim(out, 2) != value_dim or
                (attr.kv_heads != 0 and attr.kv_heads != kv)) return error.ShapeMismatch;
            const kp = g.nodes.items[producers[k.id] orelse return error.UnsupportedAttention];
            const vp = g.nodes.items[producers[v.id] orelse return error.UnsupportedAttention];
            if (kp.op != .state_write or vp.op != .state_write or kp.input_count != 3 or vp.input_count != 3 or kp.inputs[2] != vp.inputs[2]) return error.UnsupportedAttention;
            kernel.bind(2, k.id);
            kernel.bind(3, v.id);
            kernel.bind(4, kp.inputs[2]);
            kernel.codegen = .{ .sdpa_decode = .{
                .head_dim = head_dim,
                .kv_dtype = options.kv_dtype,
                .value_dim = if (value_dim == head_dim) null else value_dim,
                .q_heads = q_heads,
                .kv_heads = kv,
                .scale = attr.scale,
                .tokens = options.context,
                .causal = true,
                .position_slot = true,
                .sliding_window = if (attr.sliding_window < options.context) attr.sliding_window else 0,
            } };
            return kernel;
        },
        else => return error.UnsupportedKernel,
    }
    const aux = try msl.epilogueBindings(kernel.spec.epilogue());
    if (aux.len > primitive_bindings - 4) return error.TooManyBufferBindings;
    for (aux.ids[0..aux.len], 4..) |id, slot| kernel.bind(@intCast(slot), id);
    if ((kernel.spec == .matvec_quant and (kernel.spec.matvec_quant.codec_id == .gguf_q4_k or kernel.spec.matvec_quant.codec_id == .gguf_q6_k)) or
        (options.sequence != null and n.op == .unary and n.op.unary == .rsqrt))
    {
        kernel.codegen = kernel.spec.codegen();
    }
    return kernel;
}

fn hashScalar(hash: *std.hash.Fnv1a_64, x: anytype) void {
    switch (@typeInfo(@TypeOf(x))) {
        .float => hash.update(std.mem.asBytes(&x)),
        .@"struct" => inline for (comptime std.meta.fieldNames(@TypeOf(x))) |name| hashScalar(hash, @field(x, name)),
        .array => for (x) |elem| hashScalar(hash, elem),
        .@"union" => {
            hashScalar(hash, std.meta.activeTag(x));
            switch (x) {
                inline else => |payload| hashScalar(hash, payload),
            }
        },
        else => std.hash.autoHash(hash, x),
    }
}

fn shapeKey(rewritten: *const fusion.Rewritten, n: ir.Node, spec: msl.CodegenSpec, context: u32) !sched.ShapeKey {
    const vals = rewritten.graph.values.items;
    var weight: ?msl.CodecId = null;
    var key: sched.ShapeKey = .{ .template = .elementwise_fused, .n = try spec.outputLen() };
    switch (spec) {
        .matvec_quant => |p| {
            key.template = .matvec_quant;
            key.n = p.n;
            key.k = p.k;
            weight = p.codec_id;
        },
        .matmul_tiled => |p| {
            key.template = .matmul_tiled;
            key.m = p.m;
            key.n = p.n;
            key.k = p.k;
            weight = p.codec_id;
        },
        .conv2d_direct => |p| {
            const hw = try p.outShape();
            key = .{ .template = .conv_nd_im2col, .m = @as(u64, hw[0]) * hw[1], .n = p.out_c / p.groups, .k = @as(u64, p.in_c / p.groups) * p.kh * p.kw, .batch = @as(u64, p.batch) * p.groups };
        },
        .sdpa_decode => |p| key = .{ .template = .sdpa_flash, .m = 1, .n = p.tokens, .k = p.head_dim, .batch = p.q_heads },
        .sdpa => |p| key = .{ .template = .sdpa_flash, .m = p.queries, .n = p.tokens, .k = p.head_dim, .batch = p.q_heads },
        .reduce_norm => |p| key = .{ .template = .reduce_warp, .n = p.rows, .k = p.width },
        .tensor => |t| switch (t) {
            .reduce_sum => |r| key = .{ .template = .reduce_warp, .n = @as(u64, r.outer) * r.inner, .k = r.width },
            .reduce_max => |r| key = .{ .template = .reduce_warp, .n = @as(u64, r.outer) * r.inner, .k = r.width },
            .gather_rows, .gather_last => key.template = .gather_scatter,
            else => {},
        },
        else => {},
    }
    if (weight) |codec_id| if (codec_id != .f32) {
        const geom = try msl.geometry(codec_id);
        key.rhs_codec_id = @backingInt(codec_id);
        key.rhs_block_elems = geom.block_elems;
        key.rhs_block_bytes = geom.block_bytes;
    };
    var h = std.hash.Fnv1a_64.init();
    // Change the revision on semantic/ABI changes to reject old measurements.
    hashScalar(&h, @as(u32, 5));
    if (spec == .sdpa_decode) hashScalar(&h, spec.sdpa_decode.kv_dtype);
    if (spec == .orth_transform) {
        const p = spec.orth_transform;
        hashScalar(&h, @as(u32, 0x4f52));
        hashScalar(&h, p.kind);
        hashScalar(&h, p.rows);
        hashScalar(&h, p.inverse);
        hashScalar(&h, p.round_to);
        for (p.gains) |gain| {
            hashScalar(&h, gain != null);
            if (gain) |g| hashScalar(&h, g);
        }
    }
    if (spec == .tensor and spec.tensor == .cache_append) hashScalar(&h, spec.tensor.cache_append.dtype);
    if (n.op == .state_write) {
        hashScalar(&h, std.meta.activeTag(n.op));
    } else hashScalar(&h, n.op);
    if (n.op == .sdpa or n.op == .state_write) hashScalar(&h, context);
    hashScalar(&h, n.input_count);
    var values: [ir.max_inputs + 1]ir.ValueId = undefined;
    @memcpy(values[0..n.input_count], n.inputSlice());
    values[n.input_count] = n.output;
    for (values[0 .. n.input_count + 1]) |id| {
        const v = vals[id];
        hashScalar(&h, v.dtype);
        hashScalar(&h, v.codec_id);
        hashScalar(&h, v.shape.rank);
        for (v.shape.slice()) |d| hashScalar(&h, d);
    }
    key.variant_hash = h.final();
    var ep_hash = std.hash.Fnv1a_64.init();
    hashScalar(&ep_hash, rewritten.hookSignature(n.id));
    const aux = try msl.epilogueBindings(spec.epilogue());
    for (spec.epilogue().slice()) |ep| if (msl.bindingValue(ep)) |id| hashScalar(&ep_hash, aux.index(id).?);
    key.epilogue_hash = if (spec.epilogue().len == 0 and rewritten.hookSignature(n.id) == 0) 0 else ep_hash.final();
    return key;
}
