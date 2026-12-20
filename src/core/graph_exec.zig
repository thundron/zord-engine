//! Static execution and scratch layout for a flat IR graph. A plan describes offsets
//! and completion dependencies; it neither allocates the backing bytes nor runs nodes.
const std = @import("std");
const ir = @import("ir.zig");
const Allocator = std.mem.Allocator;

pub const ScratchRange = struct {
    offset: u64,
    bytes: u64,
};

/// Offset-only arena. Backing storage must be at least `bytes` long and its base
/// must be aligned to `alignment`. The byte extent is not rounded up at the end.
/// Empty allocations use offset zero and do not change either requirement.
pub const ScratchArena = struct {
    bytes: u64 = 0,
    alignment: u64 = 1,

    pub const Error = error{ InvalidAlignment, Overflow };

    pub fn alloc(self: *ScratchArena, bytes: u64, alignment: u64) Error!ScratchRange {
        try checkAlignment(alignment);
        if (bytes == 0) return .{ .offset = 0, .bytes = 0 };
        const offset = try alignForward(self.bytes, alignment);
        const end = try std.math.add(u64, offset, bytes);
        self.record(end, alignment);
        return .{ .offset = offset, .bytes = bytes };
    }

    pub fn reset(self: *ScratchArena) void {
        self.* = .{};
    }

    fn record(self: *ScratchArena, end: u64, alignment: u64) void {
        self.bytes = @max(self.bytes, end);
        self.alignment = @max(self.alignment, alignment);
    }
};

fn checkAlignment(alignment: u64) ScratchArena.Error!void {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
}

fn alignForward(offset: u64, alignment: u64) ScratchArena.Error!u64 {
    const remainder = offset & (alignment - 1);
    return if (remainder == 0) offset else std.math.add(u64, offset, alignment - remainder);
}

/// At most one entry per value. Without an override, scratch uses nonzero
/// `storage_bytes` or a tightly laid out static shape with a known element byte
/// size. The default alignment is the element byte size, or 1 if unknown.
/// Overrides describe the actual byte extent and alignment, not dependencies.
pub const TensorOverride = struct {
    value: ir.ValueId,
    bytes: ?u64 = null,
    alignment: ?u64 = null,
    lifetime: enum {
        inferred,
        /// Use caller-bound storage regardless of the value's kind.
        external,
        /// Never recycle this value's scratch range during the execution.
        retain,
    } = .inferred,
};

/// Move one materialization to the node that now writes it. The caller must
/// remap the producer's input dependencies and clear the old producer's reads.
/// Both output ranges are allocated at the new writer's wave.
pub const CoProduced = struct { value: ir.ValueId, writer: ir.NodeId };

pub const Step = struct {
    node: ir.NodeId,
    /// A barrier for each listed node: it must complete and its effects must
    /// be visible before this node starts. The list is sorted and deduplicated.
    wait_for: []const ir.NodeId,
};

/// Only produced activations not listed as graph inputs use scratch by default.
/// This includes materialized results of view operations: there is no implicit
/// aliasing. Distinct external bindings must not alias each other or scratch in
/// ways that introduce dependencies not represented by the graph.
///
/// A range is live from its producing node through its last consumer, inclusive
/// of each endpoint's ready wave. A ready wave is the set made runnable by all
/// preceding waves; preventing reuse within a wave preserves sibling parallelism.
/// Waves do not impose runtime barriers. Listed waits suffice, including waits
/// for all readers of the old contents when a range is recycled. Explicit sync
/// nodes fence list order, and accesses to one state slot follow list order when
/// at least one access writes. Independent reads do not wait on one another.
///
/// Declared graph outputs, all produced values without consumers, and explicitly
/// retained scratch values remain live through completion. Keep the backing
/// storage intact for as long as results are needed; concurrent executions need
/// distinct backing storage. Wait for every submitted step before ending an
/// execution. Structured loops cannot be represented by this flat plan.
pub const ScratchPlan = struct {
    allocator: Allocator,
    arena: ScratchArena,
    steps: []const Step,
    /// Indexed by ValueId. Null means the value has no scratch allocation.
    ranges: []const ?ScratchRange,
    wait_storage: []const ir.NodeId,

    pub const Error = Allocator.Error || ScratchArena.Error || error{
        InvalidValueRef,
        InvalidValueId,
        InvalidNodeId,
        InvalidShape,
        InvalidOperandCount,
        DuplicateOutputDef,
        DuplicateOverride,
        SelfCycle,
        Cycle,
        MissingByteSize,
        UnsupportedLoopRegion,
    };

    /// Builds an owning plan without changing the graph or retaining pointers to it.
    /// IDs must match their indices, as assigned by Graph.addValue and Graph.addNode.
    /// Each scratch lifetime gets the lowest aligned offset that fits.
    pub fn init(allocator: Allocator, graph: *const ir.Graph, overrides: []const TensorOverride) Error!ScratchPlan {
        return initWithOutputs(allocator, graph, overrides, &.{});
    }

    pub fn initWithOutputs(allocator: Allocator, graph: *const ir.Graph, overrides: []const TensorOverride, outputs: []const CoProduced) Error!ScratchPlan {
        return initLowered(allocator, graph, overrides, outputs, &.{});
    }

    /// Some lowered kernels have more dependencies than fit into one IR
    /// node's operand list. These extra reads are indexed by NodeId and
    /// participate in both dependencies and range lifetimes like IR reads.
    pub fn initLowered(allocator: Allocator, graph: *const ir.Graph, overrides: []const TensorOverride, outputs: []const CoProduced, extra_reads: []const []const ir.ValueId) Error!ScratchPlan {
        if (extra_reads.len != 0 and extra_reads.len != graph.nodes.items.len) return error.InvalidOperandCount;
        const values = try allocator.alloc(ValueInfo, graph.values.items.len);
        defer allocator.free(values);
        @memset(values, .{});
        const nodes = try allocator.alloc(NodeInfo, graph.nodes.items.len);
        defer allocator.free(nodes);
        @memset(nodes, .{});
        var deps: Dependencies = .{ .allocator = allocator, .values = values, .nodes = nodes };
        defer deps.edges.deinit(allocator);
        defer deps.readers.deinit(allocator);
        try deps.index(graph, overrides, outputs, extra_reads);

        const order = try allocator.alloc(ir.NodeId, nodes.len);
        defer allocator.free(order);
        try deps.schedule(order);
        deps.markLastWaves();

        const ranges = try allocator.alloc(?ScratchRange, values.len);
        errdefer allocator.free(ranges);
        @memset(ranges, null);
        var layout: Layout = .{ .deps = &deps };
        defer layout.owners.deinit(allocator);
        defer layout.waits.deinit(allocator);
        for (order) |node| {
            const info = &nodes[node];
            info.wait_begin = layout.waits.items.len;
            var edge = info.in_head;
            while (edge != none) : (edge = deps.edges.items[edge].next_in) {
                try layout.wait(node, deps.edges.items[edge].before);
            }
            const primary = graph.nodes.items[node].output;
            if (values[primary].producer == node) try placeOutput(graph, values, ranges, &layout, node, primary);
            var value = info.extra_output;
            while (value != ir.invalid_id) : (value = values[value].next_output)
                try placeOutput(graph, values, ranges, &layout, node, value);
            std.mem.sort(ir.NodeId, layout.waits.items[info.wait_begin..], {}, std.sort.asc(ir.NodeId));
        }

        const waits = try layout.waits.toOwnedSlice(allocator);
        errdefer allocator.free(waits);
        const steps = try allocator.alloc(Step, order.len);
        for (order, 0..) |node, i| {
            const end = if (i + 1 == order.len) waits.len else nodes[order[i + 1]].wait_begin;
            steps[i] = .{ .node = node, .wait_for = waits[nodes[node].wait_begin..end] };
        }
        return .{ .allocator = allocator, .arena = layout.arena, .steps = steps, .ranges = ranges, .wait_storage = waits };
    }

    fn placeOutput(graph: *const ir.Graph, values: []const ValueInfo, ranges: []?ScratchRange, layout: *Layout, node: ir.NodeId, value: ir.ValueId) Error!void {
        if (values[value].external) return;
        const desc = graph.values.items[value];
        const over = values[value].override;
        const alignment: u64 = over.alignment orelse desc.dtype.byteSize() orelse 1;
        const bytes = over.bytes orelse try tensorBytes(desc);
        ranges[value] = try layout.place(node, value, bytes, alignment);
    }

    pub fn deinit(self: *ScratchPlan) void {
        self.allocator.free(self.wait_storage);
        self.allocator.free(self.steps);
        self.allocator.free(self.ranges);
        self.* = undefined;
    }

    pub fn range(self: *const ScratchPlan, value: ir.ValueId) ?ScratchRange {
        return if (value < self.ranges.len) self.ranges[value] else null;
    }
};

/// Explicit storage extents take precedence over a tightly laid out static
/// shape. Layouts without a fixed element byte size need a storage extent or
/// override; guessing their packing would be unsafe.
fn tensorBytes(desc: ir.TensorDesc) ScratchPlan.Error!u64 {
    if (desc.storage_bytes != 0) return desc.storage_bytes;
    const elem_bytes = desc.dtype.byteSize() orelse return error.MissingByteSize;
    var empty = false;
    for (desc.shape.slice()) |dim| switch (dim) {
        .symbolic => return error.MissingByteSize,
        .static => |size| empty = empty or size == 0,
    };
    if (empty) return 0;
    var bytes: u64 = elem_bytes;
    for (desc.shape.slice()) |dim| bytes = try std.math.mul(u64, bytes, dim.static);
    return bytes;
}

const none = std.math.maxInt(usize);
const ValueInfo = struct {
    producer: ir.NodeId = ir.invalid_id,
    next_output: ir.ValueId = ir.invalid_id,
    read_head: usize = none,
    external: bool = false,
    retained: bool = false,
    last_wave: usize = 0,
    override: TensorOverride = .{ .value = ir.invalid_id },
    reuse_stamp: ir.NodeId = ir.invalid_id,
};
const NodeInfo = struct {
    indegree: usize = 0,
    extra_output: ir.ValueId = ir.invalid_id,
    out_head: usize = none,
    out_tail: usize = none,
    in_head: usize = none,
    wave: usize = 0,
    wait_begin: usize = 0,
    wait_stamp: ir.NodeId = ir.invalid_id,
};
const Edge = struct {
    before: ir.NodeId,
    after: ir.NodeId,
    next_in: usize,
    next_out: usize = none,
};
const Reader = struct { node: ir.NodeId, next: usize };
const StateAccess = struct {
    slot: u32,
    node: ir.NodeId,
    write: bool,

    fn lessThan(_: void, a: StateAccess, b: StateAccess) bool {
        return a.slot < b.slot or (a.slot == b.slot and a.node < b.node);
    }
};

const Dependencies = struct {
    allocator: Allocator,
    values: []ValueInfo,
    nodes: []NodeInfo,
    edges: std.ArrayList(Edge) = .empty,
    readers: std.ArrayList(Reader) = .empty,

    fn edge(self: *Dependencies, before: ir.NodeId, after: ir.NodeId) Allocator.Error!void {
        const from = &self.nodes[before];
        const to = &self.nodes[after];
        const index_ = self.edges.items.len;
        try self.edges.append(self.allocator, .{ .before = before, .after = after, .next_in = to.in_head });
        if (from.out_tail == none) from.out_head = index_ else self.edges.items[from.out_tail].next_out = index_;
        from.out_tail = index_;
        to.in_head = index_;
        to.indegree += 1;
    }

    fn readValue(self: *Dependencies, node: ir.NodeId, value: ir.ValueId) ScratchPlan.Error!void {
        if (value >= self.values.len) return error.InvalidValueRef;
        const info = &self.values[value];
        if (info.producer == node) return error.SelfCycle;
        if (info.read_head != none and self.readers.items[info.read_head].node == node) return;
        const index_ = self.readers.items.len;
        try self.readers.append(self.allocator, .{ .node = node, .next = info.read_head });
        info.read_head = index_;
        if (info.producer != ir.invalid_id) try self.edge(info.producer, node);
    }

    fn index(self: *Dependencies, graph: *const ir.Graph, overrides: []const TensorOverride, outputs: []const CoProduced, extra_reads: []const []const ir.ValueId) ScratchPlan.Error!void {
        for (graph.values.items, self.values, 0..) |desc, *value, i| {
            if (desc.id != i or desc.id == ir.invalid_id) return error.InvalidValueId;
            if (desc.shape.rank > ir.max_rank) return error.InvalidShape;
            value.external = desc.kind != .activation;
        }
        for (graph.nodes.items, 0..) |node, i| {
            if (node.id != i or node.id == ir.invalid_id) return error.InvalidNodeId;
            if (node.output >= self.values.len) return error.InvalidValueRef;
            const value = &self.values[node.output];
            if (value.producer != ir.invalid_id) return error.DuplicateOutputDef;
            value.producer = node.id;
        }
        var moved: std.DynamicBitSetUnmanaged = .{};
        defer moved.deinit(self.allocator);
        if (outputs.len != 0) moved = try .initEmpty(self.allocator, self.values.len);
        for (outputs) |entry| {
            if (entry.writer >= self.nodes.len) return error.InvalidNodeId;
            if (entry.value >= self.values.len) return error.InvalidValueRef;
            const v = &self.values[entry.value];
            if (v.producer == ir.invalid_id or v.producer == entry.writer or moved.isSet(entry.value)) return error.InvalidValueRef;
            moved.set(entry.value);
            v.producer = entry.writer;
            v.next_output = self.nodes[entry.writer].extra_output;
            self.nodes[entry.writer].extra_output = entry.value;
        }
        for (graph.graph_inputs.items) |id| {
            if (id >= self.values.len) return error.InvalidValueRef;
            self.values[id].external = true;
        }
        for (graph.graph_outputs.items) |id| {
            if (id >= self.values.len) return error.InvalidValueRef;
            self.values[id].retained = true;
        }
        for (overrides) |over| {
            if (over.value >= self.values.len) return error.InvalidValueRef;
            const value = &self.values[over.value];
            if (value.override.value != ir.invalid_id) return error.DuplicateOverride;
            if (over.alignment) |alignment| try checkAlignment(alignment);
            value.override = over;
            switch (over.lifetime) {
                .inferred => {},
                .external => value.external = true,
                .retain => value.retained = true,
            }
        }

        var accesses: std.ArrayList(StateAccess) = .empty;
        defer accesses.deinit(self.allocator);
        var fence: ?ir.NodeId = null;
        var block_start: usize = 0;
        for (graph.nodes.items, 0..) |*node, i| {
            if (node.input_count > ir.max_inputs or node.epilogue.len > ir.max_epilogue_ops)
                return error.InvalidOperandCount;
            for (node.inputSlice()) |value| try self.readValue(node.id, value);
            if (extra_reads.len != 0) for (extra_reads[node.id]) |value| try self.readValue(node.id, value);
            for (node.epilogue.slice()) |op| switch (op) {
                .add_bias, .mul_scale, .add_residual => |value| try self.readValue(node.id, value),
                else => {},
            };

            switch (node.op) {
                .loop_region => return error.UnsupportedLoopRegion,
                .state_read => |attr| try accesses.append(self.allocator, .{ .slot = attr.slot_id, .node = node.id, .write = false }),
                .state_write => |attr| try accesses.append(self.allocator, .{ .slot = attr.slot_id, .node = node.id, .write = true }),
                else => {},
            }
            if (node.op == .barrier_sync) {
                if (block_start == i) if (fence) |prev| try self.edge(prev, node.id);
                for (block_start..i) |prev| try self.edge(@intCast(prev), node.id);
                fence = node.id;
                block_start = i + 1;
            } else if (fence) |prev| {
                try self.edge(prev, node.id);
            }
        }
        try self.stateEdges(accesses.items);
    }

    fn stateEdges(self: *Dependencies, accesses: []StateAccess) Allocator.Error!void {
        std.mem.sort(StateAccess, accesses, {}, StateAccess.lessThan);
        var slot: ?u32 = null;
        var previous_write: ?ir.NodeId = null;
        var first_read: usize = 0;
        for (accesses, 0..) |access, i| {
            if (slot != access.slot) {
                slot = access.slot;
                previous_write = null;
                first_read = i;
            }
            if (access.write) {
                if (first_read == i) if (previous_write) |prev| try self.edge(prev, access.node);
                for (accesses[first_read..i]) |reader| try self.edge(reader.node, access.node);
                previous_write = access.node;
                first_read = i + 1;
            } else if (previous_write) |prev| {
                try self.edge(prev, access.node);
            }
        }
    }

    fn schedule(self: *Dependencies, order: []ir.NodeId) ScratchPlan.Error!void {
        var tail: usize = 0;
        for (self.nodes, 0..) |node, id| if (node.indegree == 0) {
            order[tail] = @intCast(id);
            tail += 1;
        };
        var head: usize = 0;
        var wave: usize = 0;
        while (head < tail) : (wave += 1) {
            const wave_end = tail;
            while (head < wave_end) : (head += 1) {
                const node = &self.nodes[order[head]];
                node.wave = wave;
                var index_ = node.out_head;
                while (index_ != none) : (index_ = self.edges.items[index_].next_out) {
                    const after = self.edges.items[index_].after;
                    const next = &self.nodes[after];
                    next.indegree -= 1;
                    if (next.indegree == 0) {
                        order[tail] = after;
                        tail += 1;
                    }
                }
            }
        }
        if (tail != order.len) return error.Cycle;
    }

    fn markLastWaves(self: *Dependencies) void {
        for (self.values) |*value| {
            if (value.retained or value.read_head == none) {
                value.last_wave = none;
            } else {
                var reader = value.read_head;
                while (reader != none) : (reader = self.readers.items[reader].next) {
                    value.last_wave = @max(value.last_wave, self.nodes[self.readers.items[reader].node].wave);
                }
            }
        }
    }
};

// Sorted, disjoint spans of the most recent owner of each written byte. Expired
// owners don't obstruct allocation but retain the information needed for reuse.
const Owner = struct { start: u64, end: u64, value: ir.ValueId };
const Layout = struct {
    deps: *Dependencies,
    arena: ScratchArena = .{},
    owners: std.ArrayList(Owner) = .empty,
    waits: std.ArrayList(ir.NodeId) = .empty,

    fn wait(self: *Layout, node: ir.NodeId, before: ir.NodeId) Allocator.Error!void {
        const target = &self.deps.nodes[before];
        if (target.wait_stamp == node) return;
        try self.waits.append(self.deps.allocator, before);
        target.wait_stamp = node;
    }

    fn waitForOwner(self: *Layout, node: ir.NodeId, value: ir.ValueId) Allocator.Error!void {
        const info = &self.deps.values[value];
        if (info.reuse_stamp == node) return;
        info.reuse_stamp = node;
        // Every reader already waits for the producer. Waiting for only the
        // last scheduled reader would miss other potentially in-flight readers.
        var reader = info.read_head;
        std.debug.assert(reader != none); // A result without readers is retained.
        while (reader != none) : (reader = self.deps.readers.items[reader].next) {
            try self.wait(node, self.deps.readers.items[reader].node);
        }
    }

    fn place(self: *Layout, node: ir.NodeId, value: ir.ValueId, bytes: u64, alignment: u64) ScratchPlan.Error!ScratchRange {
        if (bytes == 0) return .{ .offset = 0, .bytes = 0 };
        const wave = self.deps.nodes[node].wave;
        var start: u64 = 0;
        for (self.owners.items) |span| {
            if (span.end <= start or self.deps.values[span.value].last_wave < wave) continue;
            if (start <= span.start and bytes <= span.start - start) break;
            start = try alignForward(span.end, alignment);
        }
        const end = try std.math.add(u64, start, bytes);

        // Replace the covered spans, retaining parts on either side. Waits for
        // superseded owners are inherited transitively from their replacements.
        var lo: usize = 0;
        var hi = self.owners.items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.owners.items[mid].end <= start) lo = mid + 1 else hi = mid;
        }
        var stop = lo;
        while (stop < self.owners.items.len and self.owners.items[stop].start < end) : (stop += 1) {
            const previous = self.owners.items[stop].value;
            std.debug.assert(self.deps.values[previous].last_wave < wave);
            try self.waitForOwner(node, previous);
        }
        var replacement: [3]Owner = undefined;
        var len: usize = 0;
        if (lo < stop and self.owners.items[lo].start < start) {
            replacement[len] = self.owners.items[lo];
            replacement[len].end = start;
            len += 1;
        }
        replacement[len] = .{ .start = start, .end = end, .value = value };
        len += 1;
        if (lo < stop and self.owners.items[stop - 1].end > end) {
            replacement[len] = self.owners.items[stop - 1];
            replacement[len].start = end;
            len += 1;
        }
        try self.owners.replaceRange(self.deps.allocator, lo, stop - lo, replacement[0..len]);
        self.arena.record(end, alignment);
        return .{ .offset = start, .bytes = bytes };
    }
};

fn testValue(graph: *ir.Graph, bytes: u64) !ir.ValueId {
    return graph.addValue(.{ .id = undefined, .dtype = .u8, .shape = .fromStatic(&.{bytes}) });
}

fn testNode(graph: *ir.Graph, inputs: []const ir.ValueId, output: ir.ValueId) !ir.NodeId {
    return graph.addNode(.{ .unary = .neg }, inputs, output);
}

fn expectStep(plan: *const ScratchPlan, at: usize, node: ir.NodeId, waits: []const ir.NodeId) !void {
    try std.testing.expectEqual(node, plan.steps[at].node);
    try std.testing.expectEqualSlices(ir.NodeId, waits, plan.steps[at].wait_for);
}

fn expectRange(plan: *const ScratchPlan, value: ir.ValueId, offset: u64, bytes: u64) !void {
    try std.testing.expectEqual(@as(?ScratchRange, .{ .offset = offset, .bytes = bytes }), plan.range(value));
}

const testing = std.testing;

test "arena uses exact checked offsets and does not change on failure" {
    var arena: ScratchArena = .{};
    const big = (1 << 32) + 1;
    try testing.expectEqual(ScratchRange{ .offset = 0, .bytes = big }, try arena.alloc(big, 1));
    try testing.expectEqual(ScratchRange{ .offset = big + 63, .bytes = 3 }, try arena.alloc(3, 64));
    try testing.expectEqual(ScratchRange{ .offset = 0, .bytes = 0 }, try arena.alloc(0, 256));
    try testing.expectEqual(ScratchArena{ .bytes = big + 66, .alignment = 64 }, arena);
    try testing.expectError(error.InvalidAlignment, arena.alloc(1, 0));
    try testing.expectError(error.InvalidAlignment, arena.alloc(1, 3));
    arena.reset();
    _ = try arena.alloc((1 << 63), 1);
    _ = try arena.alloc((1 << 63) - 1, (1 << 63));
    try testing.expectError(error.Overflow, arena.alloc(1, 2));
    try testing.expectError(error.Overflow, arena.alloc(1, 1));
    try testing.expectEqual(ScratchArena{ .bytes = std.math.maxInt(u64), .alignment = (1 << 63) }, arena);
}

test "topological order includes all auxiliary operands and no sibling wait" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const out = try testValue(&graph, 8);
    const a = try testValue(&graph, 8);
    const b = try testValue(&graph, 8);
    const c = try testValue(&graph, 8);
    const d = try testValue(&graph, 8);
    const root = try testValue(&graph, 8);
    const join = try testNode(&graph, &.{a}, out);
    const na = try testNode(&graph, &.{root}, a);
    const nb = try testNode(&graph, &.{root}, b);
    const nc = try testNode(&graph, &.{root}, c);
    const nd = try testNode(&graph, &.{root}, d);
    const nr = try testNode(&graph, &.{}, root);
    const epilogue = &graph.nodes.items[join].epilogue;
    try epilogue.append(.{ .add_bias = b });
    try epilogue.append(.{ .mul_scale = c });
    try epilogue.append(.{ .add_residual = d });
    try epilogue.append(.{ .add_bias = a });
    var plan = try ScratchPlan.init(testing.allocator, &graph, &.{});
    defer plan.deinit();
    try expectStep(&plan, 0, nr, &.{});
    try expectStep(&plan, 1, na, &.{nr});
    try expectStep(&plan, 2, nb, &.{nr});
    try expectStep(&plan, 3, nc, &.{nr});
    try expectStep(&plan, 4, nd, &.{nr});
    try expectStep(&plan, 5, join, &.{ na, nb, nc, nd });
    try expectRange(&plan, root, 0, 8);
    try expectRange(&plan, a, 8, 8);
    try expectRange(&plan, b, 16, 8);
    try expectRange(&plan, c, 24, 8);
    try expectRange(&plan, d, 32, 8);
    try expectRange(&plan, out, 0, 8);
    try testing.expectEqual(@as(u64, 40), plan.arena.bytes);
}

test "reuse waits for all readers and retains partial ownership after a split" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const old = try testValue(&graph, 16);
    const one = try testValue(&graph, 0);
    const two = try testValue(&graph, 0);
    const unrelated = try testValue(&graph, 8);
    const relay = try testValue(&graph, 0);
    const half = try testValue(&graph, 8);
    const other_half = try testValue(&graph, 8);
    const drained = try testValue(&graph, 0);
    const whole = try testValue(&graph, 24);
    const source = try testNode(&graph, &.{}, old);
    const read_one = try testNode(&graph, &.{old}, one);
    const read_two = try testNode(&graph, &.{}, two);
    try graph.nodes.items[read_two].epilogue.append(.{ .add_residual = old });
    const setup = try testNode(&graph, &.{}, relay);
    const peer = try testNode(&graph, &.{relay}, unrelated);
    const first = try testNode(&graph, &.{unrelated}, half);
    const second = try testNode(&graph, &.{half}, other_half);
    const drain = try testNode(&graph, &.{other_half}, drained);
    const merge = try testNode(&graph, &.{drained}, whole);
    var plan = try ScratchPlan.init(testing.allocator, &graph, &.{});
    defer plan.deinit();
    try expectStep(&plan, 0, source, &.{});
    try expectStep(&plan, 1, setup, &.{});
    try expectStep(&plan, 2, read_one, &.{source});
    try expectStep(&plan, 3, read_two, &.{source});
    // This peer cannot take the old range in the readers' wave.
    try expectStep(&plan, 4, peer, &.{setup});
    try expectRange(&plan, unrelated, 16, 8);
    // Neither reader is a data dependency of either replacement.
    try expectStep(&plan, 5, first, &.{ read_one, read_two, peer });
    try expectStep(&plan, 6, second, &.{ read_one, read_two, first });
    try expectRange(&plan, half, 0, 8);
    try expectRange(&plan, other_half, 8, 8);
    try expectStep(&plan, 8, merge, &.{ first, second, drain });
    try expectRange(&plan, whole, 0, 24);
    try testing.expectEqual(@as(u64, 24), plan.arena.bytes);
}

test "declared outputs and retained ranges stay live, with exact large layout overrides" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    var symbolic: ir.Shape = .{ .rank = 1 };
    symbolic.dims[0] = .{ .symbolic = 0 };
    const old = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = symbolic });
    const external = try graph.addValue(.{ .id = undefined, .dtype = .packed_quant, .shape = symbolic });
    const held = try graph.addValue(.{ .id = undefined, .dtype = .packed_quant, .shape = symbolic, .storage_bytes = 7 });
    const bridge = try graph.addValue(.{ .id = undefined, .dtype = .packed_quant, .shape = symbolic, .kind = .state });
    const end = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{}) });
    try graph.graph_outputs.append(testing.allocator, old);
    _ = try testNode(&graph, &.{}, old);
    _ = try testNode(&graph, &.{old}, external);
    _ = try testNode(&graph, &.{external}, held);
    _ = try testNode(&graph, &.{held}, bridge);
    _ = try testNode(&graph, &.{bridge}, end);
    try testing.expectError(error.MissingByteSize, ScratchPlan.init(testing.allocator, &graph, &.{}));
    const big = 1 << 32;
    const overrides: []const TensorOverride = &.{
        .{ .value = old, .bytes = big + 5 },
        .{ .value = external, .lifetime = .external },
        .{ .value = held, .alignment = 8, .lifetime = .retain },
    };
    var plan = try ScratchPlan.init(testing.allocator, &graph, overrides);
    defer plan.deinit();
    var again = try ScratchPlan.init(testing.allocator, &graph, overrides);
    defer again.deinit();
    try testing.expectEqualSlices(?ScratchRange, plan.ranges, again.ranges);
    for (plan.steps, 0..) |step, i| try expectStep(&again, i, step.node, step.wait_for);
    try expectStep(&plan, 2, 2, &.{1}); // External storage does not erase the data edge.
    try expectRange(&plan, old, 0, big + 5);
    try testing.expectEqual(null, plan.range(external));
    try expectRange(&plan, held, big + 8, 7);
    try testing.expectEqual(null, plan.range(bridge));
    try expectRange(&plan, end, big + 16, 4);
    try testing.expectEqual(ScratchArena{ .bytes = big + 20, .alignment = 8 }, plan.arena);
}

test "terminal values are not recycled and zero-sized values occupy no bytes" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const terminal = try testValue(&graph, 8);
    const empty = try graph.addValue(.{ .id = undefined, .dtype = .f32, .shape = .fromStatic(&.{ std.math.maxInt(u64), 2, 0 }) });
    const child = try testValue(&graph, 8);
    _ = try testNode(&graph, &.{}, terminal);
    _ = try testNode(&graph, &.{}, empty);
    _ = try testNode(&graph, &.{empty}, child);
    var plan = try ScratchPlan.init(testing.allocator, &graph, &.{});
    defer plan.deinit();
    try expectRange(&plan, terminal, 0, 8);
    try expectRange(&plan, empty, 0, 0);
    try expectRange(&plan, child, 8, 8);
    try testing.expectEqual(ScratchArena{ .bytes = 16, .alignment = 1 }, plan.arena);
    try testing.expectError(error.Overflow, ScratchPlan.init(testing.allocator, &graph, &.{
        .{ .value = terminal, .bytes = std.math.maxInt(u64) },
    }));
    graph.values.items[empty].shape = .fromStatic(&.{ std.math.maxInt(u64), 2 });
    try testing.expectError(error.Overflow, ScratchPlan.init(testing.allocator, &graph, &.{}));
}

test "state slots have selective ordering, and explicit sync nodes fence list order" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const write = try graph.addNode(.{ .state_write = .{ .slot_id = 7 } }, &.{}, try testValue(&graph, 0));
    const r1 = try graph.addNode(.{ .state_read = .{ .slot_id = 7 } }, &.{}, try testValue(&graph, 0));
    const r2 = try graph.addNode(.{ .state_read = .{ .slot_id = 7 } }, &.{}, try testValue(&graph, 0));
    const independent = try graph.addNode(.{ .state_read = .{ .slot_id = 8 } }, &.{}, try testValue(&graph, 0));
    const write2 = try graph.addNode(.{ .state_write = .{ .slot_id = 7 } }, &.{}, try testValue(&graph, 0));
    const fence = try graph.addNode(.{ .barrier_sync = .{} }, &.{}, try testValue(&graph, 0));
    const fence2 = try graph.addNode(.{ .barrier_sync = .{} }, &.{}, try testValue(&graph, 0));
    const tail = try testNode(&graph, &.{}, try testValue(&graph, 0));
    var plan = try ScratchPlan.init(testing.allocator, &graph, &.{});
    defer plan.deinit();
    try expectStep(&plan, 0, write, &.{});
    try expectStep(&plan, 1, independent, &.{});
    try expectStep(&plan, 2, r1, &.{write});
    try expectStep(&plan, 3, r2, &.{write});
    try expectStep(&plan, 4, write2, &.{ r1, r2 });
    try expectStep(&plan, 5, fence, &.{ write, r1, r2, independent, write2 });
    try expectStep(&plan, 6, fence2, &.{fence});
    try expectStep(&plan, 7, tail, &.{fence2});
}

test "rejects cycles and malformed fused operands" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try testValue(&graph, 1);
    const b = try testValue(&graph, 1);
    _ = try testNode(&graph, &.{b}, a);
    const other = try testNode(&graph, &.{}, b);
    const epilogue = &graph.nodes.items[other].epilogue;
    try epilogue.append(.{ .mul_scale = a });
    try testing.expectError(error.Cycle, ScratchPlan.init(testing.allocator, &graph, &.{}));
    epilogue.ops[0] = .{ .add_bias = b };
    try testing.expectError(error.SelfCycle, ScratchPlan.init(testing.allocator, &graph, &.{}));
    epilogue.ops[0] = .{ .add_residual = ir.invalid_id };
    try testing.expectError(error.InvalidValueRef, ScratchPlan.init(testing.allocator, &graph, &.{}));
    epilogue.len = 0;
    graph.nodes.items[other].output = a;
    try testing.expectError(error.DuplicateOutputDef, ScratchPlan.init(testing.allocator, &graph, &.{}));
    graph.nodes.items[other].output = b;
    try testing.expectError(error.DuplicateOverride, ScratchPlan.init(testing.allocator, &graph, &.{ .{ .value = b }, .{ .value = b } }));
    graph.nodes.items[other].op = .{ .loop_region = .{ .body_start = 0, .body_end = 0, .trips_sym = 0 } };
    try testing.expectError(error.UnsupportedLoopRegion, ScratchPlan.init(testing.allocator, &graph, &.{}));
}

fn testPlanAllocation(allocator: Allocator, graph: *const ir.Graph) !void {
    var plan = try ScratchPlan.init(allocator, graph, &.{});
    defer plan.deinit();
    try testing.expectEqual(graph.nodes.items.len, plan.steps.len);
}

test "empty graphs and allocation failures clean up" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    try testPlanAllocation(testing.allocator, &graph);
    const a = try testValue(&graph, 1);
    const b = try testValue(&graph, 1);
    const c = try testValue(&graph, 1);
    _ = try testNode(&graph, &.{}, a);
    _ = try testNode(&graph, &.{a}, b);
    _ = try testNode(&graph, &.{b}, c);
    try testing.checkAllAllocationFailures(testing.allocator, testPlanAllocation, .{&graph});
}
