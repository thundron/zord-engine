//! Structural fusion for straight-line tensor dataflow. Plans describe legal
//! boundaries, not promises that a lowering supports them or that they win.
const std = @import("std");
const ir = @import("ir.zig");
const Allocator = std.mem.Allocator;

/// These fields supplement the immutable IR contract. A lowering must consume
/// them with the rewritten graph, or select an unfused plan. Hooks preserve the
/// original transform/decode semantics, including materialization precision.
pub const TilePrologue = struct {
    op: union(enum) {
        codec_unpack: @FieldType(ir.Op, "codec_unpack"),
        orth_transform: @FieldType(ir.Op, "orth_transform"),
    },
    materialized_dtype: ir.DType,
};

pub const NodeHooks = struct {
    /// Indexed by matrix operand (the first two inputs).
    prologues: [2]?TilePrologue = @splat(null),
    /// Applies to the final epilogue op, which must be an orthogonal transform.
    inverse_output_transform: bool = false,
    /// A set bit preserves argument order for an appended add whose chain
    /// value was operand 1 of the original binary operation.
    reversed_adds: u8 = 0,
};

pub const Prologue = struct { node: ir.NodeId, input_slot: u8 };
pub const PostOp = struct {
    node: ir.NodeId,
    op: ir.EpilogueOp,
    inverse: bool = false,
    reversed_add: bool = false,
};

pub const Region = struct {
    base: ir.NodeId,
    prologue_count: u8 = 0,
    post_count: u8 = 0,
    prologues: [2]Prologue = undefined,
    post: [ir.max_epilogue_ops]PostOp = undefined,
};

pub const Choice = struct {
    /// Bit i selects region.prologues[i]. Individual operands can be measured.
    prologue_mask: u8 = 0,
    /// Only prefixes of an ordinary producer/consumer chain are legal.
    epilogue_prefix: u8 = 0,
};

pub const FusionPlan = struct {
    allocator: Allocator,
    choices: []Choice,

    pub fn deinit(self: *FusionPlan) void {
        self.allocator.free(self.choices);
        self.* = undefined;
    }
};

pub const Rewritten = struct {
    graph: ir.Graph,
    /// Indexed by new NodeId; must be carried through to lowering.
    hooks: []NodeHooks,
    /// Maps original IDs to compacted IDs; eliminated entities are invalid_id.
    node_map: []ir.NodeId,
    value_map: []ir.ValueId,

    /// Field-wise fingerprint for a schedule key. Uses logical auxiliary
    /// operand types/shapes, not graph-local IDs or union padding. Base-op
    /// attributes and backend specialization still belong in the variant key.
    pub fn hookSignature(self: *const Rewritten, node_id: ir.NodeId) u64 {
        const node = self.graph.nodes.items[node_id];
        const hooks = self.hooks[node_id];
        if (node.epilogue.len == 0 and hooks.prologues[0] == null and hooks.prologues[1] == null) return 0;
        var hash = std.hash.Fnv1a_64.init();
        for (hooks.prologues) |maybe_hook| {
            const hook = maybe_hook orelse {
                hashWord(&hash, 0);
                continue;
            };
            hashWord(&hash, 1 + @as(u64, @backingInt(std.meta.activeTag(hook.op))));
            hashWord(&hash, @backingInt(hook.materialized_dtype));
            switch (hook.op) {
                .codec_unpack => |unpack| hashWord(&hash, unpack.codec_id),
                .orth_transform => |rotation| {
                    hashWord(&hash, @backingInt(rotation.kind));
                    hashWord(&hash, @intFromBool(rotation.inverse));
                },
            }
        }
        hashWord(&hash, @intFromBool(hooks.inverse_output_transform));
        hashWord(&hash, hooks.reversed_adds);
        hashWord(&hash, node.epilogue.len);
        for (node.epilogue.slice()) |op| {
            hashWord(&hash, @backingInt(std.meta.activeTag(op)));
            switch (op) {
                .unary => |kind| hashWord(&hash, @backingInt(kind)),
                .cast => |dtype| hashWord(&hash, @backingInt(dtype)),
                .orth_transform => |kind| hashWord(&hash, @backingInt(kind)),
                .quant_pack => |codec_id| hashWord(&hash, codec_id),
                .softcap => |cap| hashWord(&hash, @as(u32, @bitCast(cap))),
                .clamp => |clamp| {
                    hashWord(&hash, @as(u32, @bitCast(clamp.lo)));
                    hashWord(&hash, @as(u32, @bitCast(clamp.hi)));
                },
                .add_bias, .add_residual, .mul_scale => |id| {
                    const value = self.graph.values.items[id];
                    hashWord(&hash, @backingInt(value.dtype));
                    hashWord(&hash, value.shape.rank);
                    for (value.shape.slice()) |dim| switch (dim) {
                        .static => |extent| {
                            hashWord(&hash, 0);
                            hashWord(&hash, extent);
                        },
                        .symbolic => |index| {
                            hashWord(&hash, 1);
                            hashWord(&hash, index);
                        },
                    };
                },
            }
        }
        return @max(hash.final(), 1);
    }

    pub fn deinit(self: *Rewritten) void {
        const allocator = self.graph.allocator;
        self.graph.deinit();
        allocator.free(self.hooks);
        allocator.free(self.node_map);
        allocator.free(self.value_map);
        self.* = undefined;
    }
};

/// Borrowed graph must remain unchanged for the lifetime of the space. The
/// alternatives are factored by contraction. This avoids allocating an
/// exponential number of plans and permits measuring single-region changes.
pub const FusionSpace = struct {
    allocator: Allocator,
    graph: *const ir.Graph,
    regions: []const Region,

    pub fn deinit(self: *FusionSpace) void {
        self.allocator.free(self.regions);
        self.* = undefined;
    }

    pub fn makePlan(self: *const FusionSpace, allocator: Allocator, initial: enum { unfused, maximal }) !FusionPlan {
        const choices = try allocator.alloc(Choice, self.regions.len);
        for (choices, self.regions) |*choice, region| choice.* = switch (initial) {
            .unfused => .{},
            .maximal => .{ .prologue_mask = fullMask(region), .epilogue_prefix = region.post_count },
        };
        return .{ .allocator = allocator, .choices = choices };
    }

    /// Advance a caller-owned plan in mixed-radix order (region 0 fastest).
    /// Returns false and resets to baseline after the final combination.
    pub fn next(self: *const FusionSpace, plan: *FusionPlan) error{InvalidPlan}!bool {
        try self.checkPlan(plan);
        for (plan.choices, self.regions) |*choice, region| {
            if (choice.epilogue_prefix < region.post_count) {
                choice.epilogue_prefix += 1;
                return true;
            }
            choice.epilogue_prefix = 0;
            if (choice.prologue_mask < fullMask(region)) {
                choice.prologue_mask += 1;
                return true;
            }
            choice.prologue_mask = 0;
        }
        return false;
    }

    fn checkPlan(self: *const FusionSpace, plan: *const FusionPlan) error{InvalidPlan}!void {
        if (plan.choices.len != self.regions.len) return error.InvalidPlan;
        for (plan.choices, self.regions) |choice, region| {
            if (choice.prologue_mask > fullMask(region) or choice.epilogue_prefix > region.post_count)
                return error.InvalidPlan;
        }
    }

    pub fn apply(self: *const FusionSpace, allocator: Allocator, plan: *const FusionPlan) !Rewritten {
        try self.checkPlan(plan);
        const source = self.graph;
        const nodes = source.nodes.items;
        const node_map = try allocator.alloc(ir.NodeId, nodes.len);
        errdefer allocator.free(node_map);
        const value_map = try allocator.alloc(ir.ValueId, source.values.items.len);
        errdefer allocator.free(value_map);
        @memset(node_map, 0);
        @memset(value_map, 0);

        for (self.regions, plan.choices) |region, choice| {
            for (region.prologues[0..region.prologue_count], 0..) |candidate, i| {
                if (!selected(choice, i)) continue;
                node_map[candidate.node] = ir.invalid_id;
                value_map[nodes[candidate.node].output] = ir.invalid_id;
            }
            var prior = nodes[region.base].output;
            for (region.post[0..choice.epilogue_prefix]) |candidate| {
                node_map[candidate.node] = ir.invalid_id;
                value_map[prior] = ir.invalid_id;
                prior = nodes[candidate.node].output;
            }
        }

        var graph = ir.Graph.init(allocator);
        errdefer graph.deinit();
        for (source.values.items, value_map) |desc, *mapped| {
            if (mapped.* != ir.invalid_id) mapped.* = try graph.addValue(desc);
        }
        for (source.graph_inputs.items) |value| try graph.graph_inputs.append(allocator, value_map[value]);
        for (source.graph_outputs.items) |value| try graph.graph_outputs.append(allocator, value_map[value]);

        var node_count: usize = 0;
        for (node_map) |*mapped| {
            if (mapped.* == ir.invalid_id) continue;
            mapped.* = @intCast(node_count);
            node_count += 1;
        }
        const hooks = try allocator.alloc(NodeHooks, node_count);
        errdefer allocator.free(hooks);
        @memset(hooks, .{});
        try graph.nodes.ensureTotalCapacity(allocator, node_count);

        var region_index: usize = 0;
        for (nodes, node_map) |original, mapped| {
            if (mapped == ir.invalid_id) continue;
            var node = original;
            if (region_index < self.regions.len and self.regions[region_index].base == node.id) {
                const region = self.regions[region_index];
                const choice = plan.choices[region_index];
                region_index += 1;
                for (region.prologues[0..region.prologue_count], 0..) |candidate, i| {
                    if (!selected(choice, i)) continue;
                    const producer = nodes[candidate.node];
                    node.inputs[candidate.input_slot] = producer.inputs[0];
                    hooks[mapped].prologues[candidate.input_slot] = .{
                        .op = switch (producer.op) {
                            .codec_unpack => |unpack| .{ .codec_unpack = unpack },
                            .orth_transform => |rotation| .{ .orth_transform = rotation },
                            else => unreachable,
                        },
                        .materialized_dtype = source.values.items[producer.output].dtype,
                    };
                }
                for (region.post[0..choice.epilogue_prefix]) |candidate| {
                    if (candidate.reversed_add)
                        hooks[mapped].reversed_adds |= @as(u8, 1) << @as(u3, @intCast(node.epilogue.len));
                    try node.epilogue.append(candidate.op);
                    node.output = nodes[candidate.node].output;
                    hooks[mapped].inverse_output_transform = candidate.inverse;
                }
            }
            node.id = mapped;
            node.output = value_map[node.output];
            for (node.inputs[0..node.input_count]) |*value| value.* = value_map[value.*];
            for (node.epilogue.ops[0..node.epilogue.len]) |*op| {
                if (auxOperand(op)) |value| value.* = value_map[value.*];
            }
            graph.nodes.appendAssumeCapacity(node);
        }
        return .{ .graph = graph, .hooks = hooks, .node_map = node_map, .value_map = value_map };
    }
};

fn hashWord(hash: *std.hash.Fnv1a_64, word: u64) void {
    var encoded: [8]u8 = undefined;
    std.mem.writeInt(u64, &encoded, word, .little);
    hash.update(&encoded);
}

fn fullMask(region: Region) u8 {
    return (@as(u8, 1) << @as(u3, @intCast(region.prologue_count))) - 1;
}

fn selected(choice: Choice, index: usize) bool {
    return choice.prologue_mask & (@as(u8, 1) << @as(u3, @intCast(index))) != 0;
}

fn auxOperand(op: *ir.EpilogueOp) ?*ir.ValueId {
    return switch (op.*) {
        .add_bias => &op.add_bias,
        .add_residual => &op.add_residual,
        .mul_scale => &op.mul_scale,
        else => null,
    };
}

const ValueUse = struct {
    producer: ir.NodeId = ir.invalid_id,
    only_user: ir.NodeId = ir.invalid_id,
    // Saturation is intentional: only the distinction 0/1/many matters.
    uses: u2 = 0,
    visible: bool = false,

    fn mark(self: *ValueUse, user: ir.NodeId) void {
        self.uses +|= 1;
        self.only_user = user;
    }

    fn uniqueUser(self: ValueUse) ?ir.NodeId {
        return if (self.uses == 1 and !self.visible) self.only_user else null;
    }
};

fn sameShape(a: ir.Shape, b: ir.Shape) bool {
    if (a.rank != b.rank) return false;
    for (a.slice(), b.slice()) |x, y| if (!x.eql(y)) return false;
    return true;
}

fn broadcastsTo(input: ir.Shape, output: ir.Shape) bool {
    if (input.rank > output.rank) return false;
    for (input.slice(), output.slice()[output.rank - input.rank ..]) |src, dst| {
        if (!src.eql(.{ .static = 1 }) and !src.eql(dst)) return false;
    }
    return true;
}

fn hasOrderingEffect(op: ir.Op) bool {
    return switch (op) {
        .state_read, .state_write, .loop_region, .barrier_sync, .scatter_add => true,
        else => false,
    };
}

fn isMatrix(op: ir.Op) bool {
    return switch (op) {
        .matmul, .grouped_matmul => true,
        else => false,
    };
}

/// Partition pure-kernel motion at explicit fences. A transform must still
/// obey SSA dependencies and must not absorb or move effectful operations.
pub fn fenceSegments(a: Allocator, graph: *const ir.Graph) ![]u32 {
    const segments = try a.alloc(u32, graph.nodes.items.len);
    var segment: u32 = 0;
    for (segments, graph.nodes.items) |*out, node| {
        if (node.op == .barrier_sync) segment += 1;
        out.* = segment;
    }
    return segments;
}

/// Materialization may be elided only when the caller has also proved that
/// there are no external observers or consumers outside the region.
pub fn eliminable(desc: ir.TensorDesc) bool {
    return desc.kind == .activation and desc.storage_bytes == 0 and desc.storage_offset == 0 and desc.storage_shard == 0;
}

fn getPrologue(graph: *const ir.Graph, uses: []const ValueUse, segments: []const usize, base: ir.Node, slot: u8) ?Prologue {
    const value = base.inputs[slot];
    const use = uses[value];
    if (use.uniqueUser() != base.id or use.producer == ir.invalid_id) return null;
    const producer = graph.nodes.items[use.producer];
    if (segments[producer.id] != segments[base.id] or producer.input_count != 1 or producer.epilogue.len != 0) return null;
    const intermediate = graph.values.items[value];
    const input = graph.values.items[producer.inputs[0]];
    if (!eliminable(intermediate) or !sameShape(input.shape, intermediate.shape)) return null;
    switch (producer.op) {
        .codec_unpack => |unpack| {
            if (input.dtype != .packed_quant or unpack.codec_id == 0 or input.codec_id != unpack.codec_id or
                unpack.target_dtype != intermediate.dtype or intermediate.dtype.byteSize() == null) return null;
        },
        .orth_transform => |rotation| {
            if (rotation.kind == .none or input.dtype != intermediate.dtype or !input.dtype.isFloat()) return null;
        },
        else => return null,
    }
    return .{ .node = producer.id, .input_slot = slot };
}

fn getPost(graph: *const ir.Graph, uses: []const ValueUse, segments: []const usize, base: ir.Node, previous: ir.ValueId) ?PostOp {
    const before = graph.values.items[previous];
    if (!eliminable(before) or before.dtype.byteSize() == null) return null;
    const node = graph.nodes.items[uses[previous].uniqueUser() orelse return null];
    if (segments[node.id] != segments[base.id] or node.epilogue.len != 0) return null;
    const after = graph.values.items[node.output];
    if (before.dtype != after.dtype or !sameShape(before.shape, after.shape)) return null;
    switch (node.op) {
        .binary => |kind| {
            if (kind != .add or node.input_count != 2) return null;
            const other = if (node.inputs[0] == previous) node.inputs[1] else if (node.inputs[1] == previous) node.inputs[0] else return null;
            const operand = graph.values.items[other];
            if (operand.dtype != before.dtype or !broadcastsTo(operand.shape, before.shape)) return null;
            return .{
                .node = node.id,
                .op = if (sameShape(operand.shape, before.shape)) .{ .add_residual = other } else .{ .add_bias = other },
                .reversed_add = node.inputs[1] == previous,
            };
        },
        .unary => |kind| {
            if (kind == .cast or node.input_count != 1 or node.inputs[0] != previous) return null;
            return .{ .node = node.id, .op = .{ .unary = kind } };
        },
        .orth_transform => |rotation| {
            if (!isMatrix(base.op) or rotation.kind == .none or !before.dtype.isFloat() or
                node.input_count != 1 or node.inputs[0] != previous) return null;
            return .{ .node = node.id, .op = .{ .orth_transform = rotation.kind }, .inverse = rotation.inverse };
        },
        else => return null,
    }
}

const Frame = struct { node: ir.NodeId, next: usize = 0 };

/// Iterative DFS over ordinary and epilogue operands; large DAGs do not depend
/// on the caller's stack. The graph's flat node order need not be topological.
fn checkAcyclic(allocator: Allocator, nodes: []const ir.Node, uses: []const ValueUse) !void {
    const marks = try allocator.alloc(enum { unseen, active, done }, nodes.len);
    defer allocator.free(marks);
    @memset(marks, .unseen);
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(allocator);
    for (nodes) |root| {
        if (marks[root.id] != .unseen) continue;
        try stack.append(allocator, .{ .node = root.id });
        marks[root.id] = .active;
        while (stack.items.len != 0) {
            const frame = &stack.items[stack.items.len - 1];
            const node = &nodes[frame.node];
            const i = frame.next;
            frame.next += 1;
            const input_count: usize = node.input_count;
            const value = if (i < input_count) node.inputs[i] else value: {
                const op_index = i - input_count;
                if (op_index >= node.epilogue.len) {
                    marks[frame.node] = .done;
                    _ = stack.pop();
                    continue;
                }
                var op = node.epilogue.ops[op_index];
                break :value (auxOperand(&op) orelse continue).*;
            };
            const producer = uses[value].producer;
            if (producer == ir.invalid_id) continue;
            switch (marks[producer]) {
                .done => {},
                .active => return error.Cycle,
                .unseen => {
                    try stack.append(allocator, .{ .node = producer });
                    marks[producer] = .active;
                },
            }
        }
    }
}

/// Discover independent contraction regions without modifying the source. A
/// value with fanout, external visibility or storage cannot be removed. The
/// immutable IR has no explicit loop membership map, so graphs containing loop
/// regions get only the identity plan; other ordering ops split the scan.
pub fn discover(allocator: Allocator, graph: *const ir.Graph) !FusionSpace {
    const nodes = graph.nodes.items;
    const values = graph.values.items;
    if (nodes.len > ir.invalid_id or values.len > ir.invalid_id) return error.InvalidGraph;
    const uses = try allocator.alloc(ValueUse, values.len);
    defer allocator.free(uses);
    @memset(uses, .{});
    const segments = try allocator.alloc(usize, nodes.len);
    defer allocator.free(segments);
    for (values, 0..) |value, i| {
        if (value.id != i or value.shape.rank > ir.max_rank) return error.InvalidGraph;
    }
    for ([_][]const ir.ValueId{ graph.graph_inputs.items, graph.graph_outputs.items }) |boundary| {
        for (boundary) |value| {
            if (value >= values.len) return error.InvalidGraph;
            uses[value].visible = true;
        }
    }
    var segment: usize = 0;
    var has_loop = false;
    for (nodes, segments, 0..) |node, *node_segment, i| {
        if (node.id != i or node.output >= values.len or node.input_count > ir.max_inputs or
            node.epilogue.len > ir.max_epilogue_ops or uses[node.output].producer != ir.invalid_id) return error.InvalidGraph;
        uses[node.output].producer = node.id;
        for (node.inputSlice()) |value| {
            if (value >= values.len) return error.InvalidGraph;
            uses[value].mark(node.id);
        }
        for (node.epilogue.slice()) |original| {
            var op = original;
            if (auxOperand(&op)) |value| {
                if (value.* >= values.len) return error.InvalidGraph;
                uses[value.*].mark(node.id);
            }
        }
        node_segment.* = segment;
        if (hasOrderingEffect(node.op)) segment += 1;
        has_loop = has_loop or node.op == .loop_region;
    }
    try checkAcyclic(allocator, nodes, uses);

    var regions: std.ArrayList(Region) = .empty;
    errdefer regions.deinit(allocator);
    if (!has_loop) for (nodes) |base| {
        if ((!isMatrix(base.op) and base.op != .conv_nd) or base.input_count < 2) continue;
        var region: Region = .{ .base = base.id };
        if (isMatrix(base.op)) for (0..2) |slot| {
            if (getPrologue(graph, uses, segments, base, @intCast(slot))) |candidate| {
                region.prologues[region.prologue_count] = candidate;
                region.prologue_count += 1;
            }
        };
        var prior = base.output;
        while (region.post_count < ir.max_epilogue_ops - base.epilogue.len) {
            const candidate = getPost(graph, uses, segments, base, prior) orelse break;
            region.post[region.post_count] = candidate;
            region.post_count += 1;
            prior = nodes[candidate.node].output;
            if (candidate.op == .orth_transform) break;
        }
        if (region.post_count != 0 or region.prologue_count != 0) try regions.append(allocator, region);
    };
    // A transform connecting two contractions could be claimed by both. Give
    // it one owner (the producer), keeping independently selectable regions.
    const claimed = try allocator.alloc(bool, nodes.len);
    defer allocator.free(claimed);
    @memset(claimed, false);
    for (regions.items) |region| {
        for (region.post[0..region.post_count]) |post| claimed[post.node] = true;
    }
    var kept: usize = 0;
    for (regions.items) |original| {
        var region = original;
        region.prologue_count = 0;
        for (original.prologues[0..original.prologue_count]) |candidate| {
            if (claimed[candidate.node]) continue;
            region.prologues[region.prologue_count] = candidate;
            region.prologue_count += 1;
        }
        if (region.post_count == 0 and region.prologue_count == 0) continue;
        regions.items[kept] = region;
        kept += 1;
    }
    regions.shrinkRetainingCapacity(kept);
    return .{ .allocator = allocator, .graph = graph, .regions = try regions.toOwnedSlice(allocator) };
}

fn testValue(graph: *ir.Graph, dims: []const u64) !ir.ValueId {
    return graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(dims) });
}

test "contraction epilogues preserve order, operand direction, and output IDs" {
    const a = std.testing.allocator;
    for ([_]ir.Op{ .{ .matmul = .{} }, .{ .conv_nd = .{} } }) |op| {
        var graph = ir.Graph.init(a);
        defer graph.deinit();
        const x = try testValue(&graph, &.{ 2, 4 });
        const w = try testValue(&graph, &.{ 4, 4 });
        const bias = try testValue(&graph, &.{4});
        const residual = try testValue(&graph, &.{ 2, 4 });
        const y = try testValue(&graph, &.{ 2, 4 });
        const biased = try testValue(&graph, &.{ 2, 4 });
        const activated = try testValue(&graph, &.{ 2, 4 });
        const output = try testValue(&graph, &.{ 2, 4 });
        // Intentionally not stored in data-dependency order.
        const add = try graph.addNode(.{ .binary = .add }, &.{ bias, y }, biased);
        const base = try graph.addNode(op, &.{ x, w }, y);
        _ = try graph.addNode(.{ .unary = .relu }, &.{biased}, activated);
        _ = try graph.addNode(.{ .binary = .add }, &.{ activated, residual }, output);
        try graph.graph_outputs.append(a, output);
        var space = try discover(a, &graph);
        defer space.deinit();
        var plan = try space.makePlan(a, .unfused);
        defer plan.deinit();
        var variants: usize = 0;
        while (true) : (variants += 1) {
            var rewritten = try space.apply(a, &plan);
            defer rewritten.deinit();
            try rewritten.graph.validate();
            const length = plan.choices[0].epilogue_prefix;
            const node = rewritten.graph.nodes.items[rewritten.node_map[base]];
            try std.testing.expectEqual(@as(usize, 4) - length, rewritten.graph.nodes.items.len);
            try std.testing.expectEqual(length, node.epilogue.len);
            if (length != 0) {
                try std.testing.expectEqual(rewritten.value_map[bias], node.epilogue.ops[0].add_bias);
                try std.testing.expectEqual(@as(u8, 1), rewritten.hooks[node.id].reversed_adds);
                try std.testing.expectEqual(ir.invalid_id, rewritten.node_map[add]);
            }
            if (length == 3) {
                try std.testing.expectEqual(.relu, node.epilogue.ops[1].unary);
                try std.testing.expectEqual(rewritten.value_map[residual], node.epilogue.ops[2].add_residual);
                try std.testing.expectEqual(rewritten.graph.graph_outputs.items[0], node.output);
            }
            if (!try space.next(&plan)) break;
        }
        try std.testing.expectEqual(@as(usize, 4), variants + 1);
        plan.choices[0].epilogue_prefix = 4;
        try std.testing.expectError(error.InvalidPlan, space.apply(a, &plan));
    }
}

test "grouped tiles can choose packed decode and rotations independently" {
    const a = std.testing.allocator;
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const x = try testValue(&graph, &.{128});
    const rotated = try testValue(&graph, &.{128});
    const w = try graph.addValue(.{ .id = undefined, .dtype = .packed_quant, .shape = .fromStatic(&.{128}), .kind = .weight, .codec_id = 42 });
    const unpacked = try testValue(&graph, &.{128});
    const route = try testValue(&graph, &.{1});
    const y = try testValue(&graph, &.{128});
    const out = try testValue(&graph, &.{128});
    _ = try graph.addNode(.{ .orth_transform = .{ .kind = .had128 } }, &.{x}, rotated);
    _ = try graph.addNode(.{ .codec_unpack = .{ .codec_id = 42 } }, &.{w}, unpacked);
    _ = try graph.addNode(.{ .grouped_matmul = .{} }, &.{ rotated, unpacked, route }, y);
    _ = try graph.addNode(.{ .orth_transform = .{ .kind = .had128, .inverse = true } }, &.{y}, out);
    var space = try discover(a, &graph);
    defer space.deinit();
    try std.testing.expectEqual(@as(usize, 1), space.regions.len);
    var plan = try space.makePlan(a, .maximal);
    defer plan.deinit();
    var fused = try space.apply(a, &plan);
    defer fused.deinit();
    try std.testing.expectEqual(@as(usize, 1), fused.graph.nodes.items.len);
    const node = fused.graph.nodes.items[0];
    try std.testing.expectEqualSlices(ir.ValueId, &.{ fused.value_map[x], fused.value_map[w], fused.value_map[route] }, node.inputSlice());
    try std.testing.expectEqual(.had128, node.epilogue.ops[0].orth_transform);
    try std.testing.expect(fused.hooks[0].inverse_output_transform);
    try std.testing.expectEqual(.had128, fused.hooks[0].prologues[0].?.op.orth_transform.kind);
    try std.testing.expectEqual(@as(u16, 42), fused.hooks[0].prologues[1].?.op.codec_unpack.codec_id);
    const signature = fused.hookSignature(0);
    fused.hooks[0].inverse_output_transform = false;
    try std.testing.expect(signature != 0 and signature != fused.hookSignature(0));
    plan.choices[0] = .{};
    var count: usize = 1;
    while (try space.next(&plan)) count += 1;
    try std.testing.expectEqual(@as(usize, 8), count);
}

test "neighboring contractions never both claim a shared transform" {
    const a = std.testing.allocator;
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const x = try testValue(&graph, &.{128});
    const w = try testValue(&graph, &.{128});
    const y = try testValue(&graph, &.{128});
    const z = try testValue(&graph, &.{128});
    const out = try testValue(&graph, &.{128});
    _ = try graph.addNode(.{ .matmul = .{} }, &.{ x, w }, y);
    _ = try graph.addNode(.{ .orth_transform = .{ .kind = .had128 } }, &.{y}, z);
    _ = try graph.addNode(.{ .matmul = .{} }, &.{ z, w }, out);
    var space = try discover(a, &graph);
    defer space.deinit();
    try std.testing.expectEqual(@as(usize, 1), space.regions.len);
    var plan = try space.makePlan(a, .maximal);
    defer plan.deinit();
    var fused = try space.apply(a, &plan);
    defer fused.deinit();
    try fused.graph.validate();
    try std.testing.expectEqual(fused.graph.nodes.items[0].output, fused.graph.nodes.items[1].inputs[0]);
}

test "fanout, graph outputs, and ordering effects stop fusion" {
    const a = std.testing.allocator;
    var graph = ir.Graph.init(a);
    defer graph.deinit();
    const x = try testValue(&graph, &.{1});
    const y = try testValue(&graph, &.{1});
    const z = try testValue(&graph, &.{1});
    const out = try testValue(&graph, &.{1});
    const base = try graph.addNode(.{ .matmul = .{} }, &.{ x, x }, y);
    _ = try graph.addNode(.{ .unary = .neg }, &.{y}, z);
    const consumer = try graph.addNode(.{ .unary = .abs }, &.{x}, out);
    try graph.nodes.items[consumer].epilogue.append(.{ .add_residual = y });
    {
        var space = try discover(a, &graph);
        defer space.deinit();
        try std.testing.expectEqual(@as(usize, 0), space.regions.len);
    }
    graph.nodes.items[consumer].epilogue.len = 0;
    try graph.graph_outputs.append(a, y);
    {
        var space = try discover(a, &graph);
        defer space.deinit();
        try std.testing.expectEqual(@as(usize, 0), space.regions.len);
    }
    graph.graph_outputs.clearRetainingCapacity();
    const ordering = try testValue(&graph, &.{1});
    _ = try graph.addNode(.{ .barrier_sync = .{} }, &.{}, ordering);
    std.mem.swap(ir.Node, &graph.nodes.items[1], &graph.nodes.items[3]);
    graph.nodes.items[1].id = 1;
    graph.nodes.items[3].id = 3;
    {
        var space = try discover(a, &graph);
        defer space.deinit();
        try std.testing.expectEqual(@as(usize, 0), space.regions.len);
    }
    try graph.nodes.items[base].epilogue.append(.{ .add_bias = z });
    try std.testing.expectError(error.Cycle, discover(a, &graph));
    graph.nodes.items[base].epilogue.len = 0;
    graph.nodes.items[consumer].output = y;
    try std.testing.expectError(error.InvalidGraph, discover(a, &graph));
}
