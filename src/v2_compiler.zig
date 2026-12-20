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
const A = std.mem.Allocator;

pub const Options = struct { context: u32 = 256 };
pub const max_bindings = 8;
// Storage-buffer offsets must satisfy both the GPU ABI and the scratch planner.
pub const binding_alignment = 256;

pub fn bindingStride(bytes: u64) !u64 {
    return (try std.math.add(u64, bytes, binding_alignment - 1)) & ~@as(u64, binding_alignment - 1);
}

pub const Kernel = struct {
    pub const Expression = union(enum) { weighted_rms, gathered_rotation: u32 };

    spec: msl.KernelSpec,
    expression: ?Expression = null,
    key: sched.ShapeKey = undefined,
    slots: [max_bindings]ir.ValueId = @splat(ir.invalid_id),
    count: u8 = 0,

    fn bind(self: *Kernel, slot: u8, id: ir.ValueId) void {
        self.slots[slot] = id;
        self.count = @max(self.count, slot + 1);
    }
};

pub const Program = struct {
    allocator: A,
    rewritten: fusion.Rewritten,
    scratch: exec.ScratchPlan,
    placement: placement.PlacementPlan,
    /// Indexed by rewritten NodeId. State reads and explicit fences have no kernel.
    kernels: []const ?Kernel,
    bytes: []const u64,
    /// A contiguous reshape is a different descriptor for the same bytes.
    aliases: []const ?ir.ValueId,
    state_slots: []const ?u32,
    fingerprint: caps.HardwareFingerprint,
    device_caps: caps.DeviceCaps,
    context: u32,

    pub fn deinit(self: *Program) void {
        self.allocator.free(self.state_slots);
        self.allocator.free(self.aliases);
        self.allocator.free(self.bytes);
        self.allocator.free(self.kernels);
        self.placement.deinit(self.allocator);
        self.scratch.deinit();
        self.rewritten.deinit();
        self.* = undefined;
    }
};

pub fn compile(a: A, graph: *const ir.Graph, device: caps.DeviceCaps, options: Options) !Program {
    if (options.context == 0) return error.InvalidContext;
    for (graph.values.items) |v| if (v.shape.rank > ir.max_rank) return error.InvalidShape;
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
        if (base.op != .matmul and base.op != .conv_nd) continue;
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
            if ((try msl.epilogueBindings(epilogue)).len > max_bindings - 4) break;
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
    errdefer a.free(kernels);
    const bytes = try a.alloc(u64, vals.len);
    errdefer a.free(bytes);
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
    var slots: std.AutoHashMapUnmanaged(u32, ir.ValueId) = .empty;
    for (vals, bytes, 0..) |v, *size, i| {
        if (state_slots[i]) |slot| {
            if (v.kind != .state or v.dtype != .f32 or v.shape.rank != 3 or v.shape.dims[1] != .symbolic) return error.UnsupportedState;
            const n = nodes[producers[i].?];
            if (n.op == .state_read and token_counts[i] != 1) return error.UnsupportedState;
            if (n.op == .state_write) {
                const entry = try slots.getOrPut(temp, slot);
                if (entry.found_existing) return error.MultipleStateWrites;
                entry.value_ptr.* = v.id;
            }
            size.* = 4 * @as(u64, try mul(try dim(v, 0), try mul(try dim(v, 2), options.context)));
        } else if (producers[i] != null and nodes[producers[i].?].op == .barrier_sync) {
            if (token_counts[i] != 0) return error.UnsupportedFenceValue;
            size.* = 0;
        } else {
            size.* = try valueBytes(v);
        }
    }
    for (nodes, kernels) |n, *k| {
        for (n.epilogue.slice()) |ep| try checkEpilogueOp(g, n, ep);
        k.* = lower(g, n, producers, options) catch |err| {
            std.log.err("cannot lower IR node {d} ({s}): {s}", .{ n.id, @tagName(n.op), @errorName(err) });
            return err;
        };
        if (k.*) |*kernel| {
            const expected = if (n.op == .state_write) bytes[n.output] / 4 else try elems(vals[n.output]);
            if (try kernel.spec.outputLen() != expected) return error.ShapeMismatch;
            if (n.op == .pad_slice_reshape and n.op.pad_slice_reshape.kind == .reshape) {
                // Lowering already checked equal dtype/volume and contiguous
                // flat copy semantics. Preserve both logical descriptors.
                aliases[n.output] = n.inputs[0];
                k.* = null;
            } else {
                if (device.fingerprint.backend == .metal and device.warp_size.value == 32 and device.max_workgroup_threads.value >= 128 and kernel.spec == .matvec_quant) {
                    const mv = &kernel.spec.matvec_quant;
                    if (mv.n >= 512 and (mv.codec_id == .gguf_q4_k or mv.codec_id == .gguf_q6_k)) mv.rows_per_wg = 4;
                }
                kernel.key = try shapeKey(&rewritten, n, kernel.spec, options.context);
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
    if (device.max_workgroup_threads.value >= 128 and (device.fingerprint.backend == .vulkan or
        (device.fingerprint.backend == .metal and device.warp_size.value == 32)))
        try fuseExpressions(&rewritten, kernels, producers, token_counts, options.context);
    // Plan physical reads against the root so all alias consumers (including
    // graph output readback) extend its scratch lifetime. Lowering still sees
    // the original shapes; neither source maps nor kernel bindings change.
    var physical = g.*;
    physical.nodes.items = try temp.dupe(ir.Node, nodes);
    physical.graph_outputs.items = try temp.dupe(ir.ValueId, g.graph_outputs.items);
    for (physical.nodes.items, kernels) |*n, k| {
        if (k) |kernel| if (kernel.expression != null) {
            n.input_count = kernel.count - 1;
            @memcpy(n.inputs[0..n.input_count], kernel.slots[1..kernel.count]);
        };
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
        .lifetime = if (state != null or size == 0 or aliases[i] != null) .external else .inferred,
    };
    var scratch = try exec.ScratchPlan.init(a, &physical, overrides);
    errdefer scratch.deinit();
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
    return .{
        .allocator = a,
        .rewritten = rewritten,
        .scratch = scratch,
        .placement = homes,
        .kernels = kernels,
        .bytes = bytes,
        .aliases = aliases,
        .state_slots = state_slots,
        .fingerprint = device.fingerprint,
        .device_caps = device,
        .context = options.context,
    };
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
        live[node.id] = node.op == .state_write or node.op == .barrier_sync or values[node.output];
        if (!live[node.id]) continue;
        if (program.kernels[node.id]) |kernel| {
            for (kernel.slots[1..kernel.count]) |id| {
                if (id != ir.invalid_id) values[program.aliases[id] orelse id] = true;
            }
        }
    }
    return live;
}

/// Legalize a tile of independent matvecs to GEMM when token rows are packed.
/// The original epilogue is applied with the same per-token semantics.
pub fn prefillMatmul(program: *const Program, kernel: Kernel, rows: u32) !?msl.KernelSpec {
    if (kernel.spec != .matvec_quant) return null;
    const p = kernel.spec.matvec_quant;
    switch (program.fingerprint.backend) {
        .metal => {},
        // Q4_K amortizes unpacking across the eight rows. On the measured
        // Vulkan device, Q6_K is better as replicated subgroup GEMV.
        .vulkan => if (rows != 8 or p.codec_id != .gguf_q4_k) return null,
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
    return .{ .matmul_tiled = .{ .m = rows, .k = p.k, .n = p.n, .codec_id = p.codec_id, .epilogue = p.epilogue, .tile_m = rows, .tile_n = 16, .tile_k = 32 } };
}

const Pattern = struct {
    graph: *const ir.Graph,
    kernels: []const ?Kernel,
    producers: []const ?ir.NodeId,
    uses: []const u32,

    fn single(self: Pattern, id: ir.ValueId) ?ir.Node {
        if (self.uses[id] != 1) return null;
        const node = self.graph.nodes.items[self.producers[id] orelse return null];
        const k = self.kernels[node.id] orelse return null;
        if (k.expression != null or node.epilogue.len != 0) return null;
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
    const norm = p.binary(n.inputs[0], .mul) orelse return null;
    const x = norm.inputs[0];
    const weight = n.inputs[1];
    if (p.graph.values.items[x].shape.rank != 1 or !p.sameOutput(n, x) or !p.sameOutput(n, weight) or !p.sameOutput(n, norm.output)) return null;
    const scale = p.single(norm.inputs[1]) orelse return null;
    if (scale.op != .unary or scale.op.unary != .rsqrt or !p.scalar(scale.output)) return null;
    const eps_add = p.binary(scale.inputs[0], .add) orelse return null;
    const eps = eps_add.inputs[1];
    const mean = p.binary(eps_add.inputs[0], .mul) orelse return null;
    const inv = mean.inputs[1];
    const sum = p.single(mean.inputs[0]) orelse return null;
    if (sum.op != .reduce_sum or !p.scalar(sum.output) or !p.scalar(eps) or !p.scalar(inv)) return null;
    const square = p.binary(sum.inputs[0], .mul) orelse return null;
    if (square.inputs[0] != x or square.inputs[1] != x or !p.sameOutput(n, square.output)) return null;
    return .{ .kind = .weighted_rms, .inputs = .{ x, weight, inv, eps }, .dead = .{ norm.id, scale.id, eps_add.id, mean.id, sum.id, square.id } };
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

fn fuseExpressions(rewritten: *const fusion.Rewritten, kernels: []?Kernel, producers: []const ?ir.NodeId, uses: []const u32, context: u32) !void {
    const graph = &rewritten.graph;
    const p: Pattern = .{ .graph = graph, .kernels = kernels, .producers = producers, .uses = uses };
    for (graph.nodes.items) |n| {
        if (kernels[n.id] == null) continue;
        const expr = matchRms(p, n) orelse matchRotation(p, n) orelse continue;
        const original = kernels[n.id].?.spec;
        // 65,535 workgroups in X is the Vulkan portable minimum.
        if (try original.outputLen() > 65_535 * 128) continue;
        var k: Kernel = .{ .spec = original, .expression = expr.kind };
        k.bind(0, n.output);
        for (expr.inputs, 1..) |id, slot| k.bind(@intCast(slot), id);
        k.key = try shapeKey(rewritten, n, k.spec, context);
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

fn valueBytes(v: ir.TensorDesc) !u64 {
    const count = try elems(v);
    const bytes = if (v.dtype.byteSize()) |size| @as(u64, count) * size else blk: {
        if (v.shape.rank == 0) return error.InvalidShape;
        const width = try dim(v, v.shape.rank - 1);
        const geometry = try msl.geometry(try codec(v));
        break :blk (try geometry.rowBytes(width)) * (count / width);
    };
    if (v.storage_bytes != 0 and bytes != v.storage_bytes) return error.InvalidStorageSize;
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
        .cast => |dtype| if (dtype != .f32) return error.UnsupportedOutputType,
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

fn lower(g: *const ir.Graph, n: ir.Node, producers: []const ?ir.NodeId, options: Options) !?Kernel {
    const vals = g.values.items;
    const out = vals[n.output];
    var kernel: Kernel = .{ .spec = undefined };
    kernel.bind(0, n.output);
    if (n.input_count != 0) kernel.bind(1, n.inputs[0]);
    if (n.epilogue.len != 0) switch (n.op) {
        .unary, .binary, .conv_nd, .matmul => {},
        else => return error.UnsupportedEpilogue,
    };
    switch (n.op) {
        .barrier_sync => return null,
        .state_read => {
            try requireArity(n, 1);
            if (vals[n.inputs[0]].dtype != .u32 or try elems(vals[n.inputs[0]]) != 1) return error.UnsupportedState;
            return null;
        },
        .state_write => |attr| {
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
            kernel.spec = .{ .tensor = .{ .cache_append = .{ .capacity = options.context, .width = width } } };
            return kernel;
        },
        else => {},
    }
    if (out.dtype != .f32 and n.op != .pad_slice_reshape and n.op != .topk) return error.UnsupportedOutputType;
    switch (n.op) {
        .matmul => |attr| {
            try requireArity(n, 2);
            const x, const w = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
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
            try requireArity(n, 2);
            const x, const indices = .{ vals[n.inputs[0]], vals[n.inputs[1]] };
            if (indices.dtype != .u32 and indices.dtype != .i32) return error.UnsupportedIndices;
            const axis = try axisIndex(attr.axis, x.shape.rank);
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
            if (!attr.largest or attr.k != 1 or axis + 1 != x.shape.rank or x.dtype != .f32 or out.dtype != .u32) return error.UnsupportedTopK;
            if (x.shape.rank != out.shape.rank or try dim(out, axis) != 1) return error.ShapeMismatch;
            for (x.shape.slice()[0..axis], out.shape.slice()[0..axis]) |lhs, rhs| if (!lhs.eql(rhs)) return error.ShapeMismatch;
            kernel.spec = .{ .reduce_norm = .{ .kind = .argmax, .width = try dim(x, axis), .rows = try volume(x, 0, axis) } };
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
        .sdpa => |attr| {
            try requireArity(n, 3);
            const q, const k, const v = .{ vals[n.inputs[0]], vals[n.inputs[1]], vals[n.inputs[2]] };
            if (q.dtype != .f32 or k.dtype != .f32 or v.dtype != .f32 or q.shape.rank != 3 or k.shape.rank != 3 or v.shape.rank != 3 or try dim(q, 1) != 1 or
                attr.sliding_window != 0 or attr.softcap != 0 or !sameShape(q, out)) return error.UnsupportedAttention;
            const head_dim = try dim(q, 2);
            const kv = try dim(k, 0);
            if (try dim(k, 2) != head_dim or try dim(v, 2) != head_dim or try dim(v, 0) != kv or (attr.kv_heads != 0 and attr.kv_heads != kv)) return error.ShapeMismatch;
            const kp = g.nodes.items[producers[k.id] orelse return error.UnsupportedAttention];
            const vp = g.nodes.items[producers[v.id] orelse return error.UnsupportedAttention];
            if (kp.op != .state_write or vp.op != .state_write or kp.input_count != 3 or vp.input_count != 3 or kp.inputs[2] != vp.inputs[2]) return error.UnsupportedAttention;
            kernel.bind(2, k.id);
            kernel.bind(3, v.id);
            kernel.bind(4, kp.inputs[2]);
            kernel.spec = .{ .sdpa_decode = .{ .head_dim = head_dim, .q_heads = try dim(q, 0), .kv_heads = kv, .scale = attr.scale, .tokens = options.context, .causal = true, .position_slot = true } };
        },
        else => return error.UnsupportedKernel,
    }
    const aux = try msl.epilogueBindings(kernel.spec.epilogue());
    if (aux.len > max_bindings - 4) return error.TooManyBufferBindings;
    for (aux.ids[0..aux.len], 4..) |id, slot| kernel.bind(@intCast(slot), id);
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

fn shapeKey(rewritten: *const fusion.Rewritten, n: ir.Node, spec: msl.KernelSpec, context: u32) !sched.ShapeKey {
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
    hashScalar(&h, @as(u32, 4));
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
