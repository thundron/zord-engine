//! Exact small-instance placement for a serial step, without changing the graph.
//! Each tensor has one home reserved for the whole step. Each node executes once:
//! read remote operands into its execution memory, execute, then write a remote
//! result back to its home. Operands include epilogue references, counted once
//! per node. Inputs start in their homes and outputs end there. There is no
//! liveness reuse, aliasing, caching, batching of transfers, overlap, or inferred
//! control-flow frequency. Effects not expressed as value references (including
//! external state, extra loop iterations, and synchronization) are the caller's
//! responsibility when supplying timings and execution support.
const std = @import("std");
const caps = @import("caps.zig");
const ir = @import("ir.zig");
const Allocator = std.mem.Allocator;

/// Link endpoints are indices into `MachineTopology.devices`, not fingerprint
/// indices. The following two reserved endpoints address host RAM and storage.
pub const host_endpoint: u32 = std.math.maxInt(u32);
pub const nvme_endpoint: u32 = host_endpoint - 1;

pub const MemoryDomain = union(enum) {
    /// Dedicated memory belonging to the device at this topology index.
    device: u32,
    host_ram,
    nvme,
};

pub const ExecutionTarget = union(enum) {
    /// A topology device; a coherent shared-memory or CPU device uses host RAM.
    device: u32,
    /// Execution on the host CPU, separate from explicit device entries.
    host_cpu,
};

pub const NodeTiming = struct {
    /// Measured or estimated microseconds, including launch and all local
    /// memory accesses, but excluding placements' inter-domain transfers.
    us: f64,
    /// Additional local memory while executing, beyond operands and result.
    workspace_bytes: u64 = 0,
};

pub const NodeTimings = struct {
    /// Exactly one entry per topology device. Null means unsupported.
    devices: []const ?NodeTiming,
    /// Null means unsupported. Non-null requires nonzero topology CPU cores.
    host_cpu: ?NodeTiming = null,
};

pub const Options = struct {
    /// Optional per-value authoritative footprints, used both in storage and
    /// in execution memory and transfers. Null entries fall back first to a
    /// nonzero descriptor storage_bytes, then to a static whole-byte size.
    /// Supply explicit footprints for other representations (zero is allowed).
    tensor_bytes: []const ?u64 = &.{},
    /// Optional per-value fixed homes. A shared-memory device is not a home;
    /// use host_ram. An empty slice is equivalent to all null entries.
    pinned_domains: []const ?MemoryDomain = &.{},
    /// Topology supplies storage read bandwidth but not capacity or write rate.
    nvme_capacity_bytes: u64 = 0,
    /// Null makes storage read-only (no node results). Positive GB/s otherwise.
    nvme_write_bw_gbs: ?f64 = null,
    /// Limit on tensor-domain attempts and execution-target checks in search.
    /// Exhaustion returns SearchLimitExceeded, never a purported optimum or
    /// infeasibility. Input validation and individual route queries are not
    /// counted as states.
    max_search_states: u64 = 100_000,
};

pub const NodePlacement = struct {
    target: ExecutionTarget,
    memory: MemoryDomain,
    compute_us: f64,
    transfer_us: f64,
};

pub const PlacementPlan = struct {
    /// Indexed by ValueId and NodeId, respectively.
    tensor_domains: []MemoryDomain,
    nodes: []NodePlacement,
    /// Persistent homes only. Shared-memory devices have zero dedicated use.
    /// Transient workspace, local copies, and relays are checked independently
    /// against the unused capacity at each node/transfer, not included here.
    device_used_bytes: []u64,
    host_ram_used_bytes: u64,
    nvme_used_bytes: u64,
    estimated_step_us: f64,
    search_states: u64,

    pub fn deinit(self: *PlacementPlan, allocator: Allocator) void {
        allocator.free(self.device_used_bytes);
        allocator.free(self.nodes);
        allocator.free(self.tensor_domains);
        self.* = undefined;
    }
};

pub const Error = Allocator.Error || error{
    InvalidGraph,
    InvalidTopology,
    InvalidOptions,
    InvalidTimings,
    MissingTensorSize,
    TensorSizeOverflow,
    CostOverflow,
    Infeasible,
    SearchLimitExceeded,
};

/// Global minimum of the modeled serial sum of node and transfer costs,
/// evaluated in wide floating point. Uses iterative enumeration of tensor homes,
/// then independently minimizes each node's cost for those homes. Ties keep the
/// first candidate in value order, with dedicated homes before RAM and storage,
/// and device execution in topology order before host CPU.
///
/// Links are directed. A hop costs latency_us + bytes/(1000 * GB/s). RAM and
/// storage rates cap hops that use those resources; zero disables that direction
/// of service. There are implicit storage <-> RAM hops (no fixed latency in
/// topology), explicit nvme_direct links must touch storage, and otherwise no
/// links are inferred. Shared memory uses one RAM domain and needs no copy.
/// A route can relay through other memory domains, but not through storage.
/// Neither routes nor execution order are emitted. Each relay needs room for the
/// entire payload; a host_staged link between two dedicated domains additionally
/// needs a full RAM buffer. Transfers serialize
/// so relay space is reused; node workspace and all remote operands and results
/// are reserved together, in addition to the persistent homes. Zero-byte values
/// require no route. Each nonlocal transfer uses a cheapest feasible route
/// (dense Dijkstra selection, O(domains^2 + links) per query).
pub fn solvePlacement(
    allocator: Allocator,
    graph: *const ir.Graph,
    topology: *const caps.MachineTopology,
    timings: []const NodeTimings,
    options: Options,
) Error!PlacementPlan {
    const values = graph.values.items;
    const nodes = graph.nodes.items;
    if ((options.tensor_bytes.len != 0 and options.tensor_bytes.len != values.len) or
        (options.pinned_domains.len != 0 and options.pinned_domains.len != values.len)) return error.InvalidOptions;

    // Reserve result storage first so temporary storage can be released without
    // being stranded underneath the result in a stack-like allocator.
    const homes = try allocator.alloc(MemoryDomain, values.len);
    errdefer allocator.free(homes);
    const placements = try allocator.alloc(NodePlacement, nodes.len);
    errdefer allocator.free(placements);
    const device_used = try allocator.alloc(u64, topology.devices.len);
    errdefer allocator.free(device_used);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const temp = arena.allocator();
    const network = try Network.init(temp, topology, options);
    const producers = try temp.alloc(ir.NodeId, values.len);
    const inputs = try validateGraph(temp, graph, producers);
    const lower_bound = try validateTimings(topology, timings, nodes.len);
    const specs = try temp.alloc(ValueSpec, values.len);
    for (specs, values, producers, 0..) |*spec, value, producer, i| {
        const bytes = if (options.tensor_bytes.len != 0) options.tensor_bytes[i] else null;
        const pin = if (options.pinned_domains.len != 0) options.pinned_domains[i] else null;
        spec.* = .{
            .bytes = bytes orelse try tensorBytes(value),
            .pinned = if (pin) |domain| try network.domainIndex(domain) else null,
            .can_use_storage = producer == ir.invalid_id or options.nvme_write_bw_gbs != null,
        };
    }
    var search: Search = .{
        .network = &network,
        .values = specs,
        .nodes = nodes,
        .inputs = inputs,
        .timings = timings,
        .lower_bound = lower_bound orelse return error.Infeasible,
        .budget = options.max_search_states,
        .free_bytes = try temp.alloc(u64, network.domains.len),
        .homes = try temp.alloc(usize, values.len),
        .next_choice = try temp.alloc(usize, values.len),
        .candidate_nodes = try temp.alloc(NodeChoice, nodes.len),
        .best_homes = try temp.alloc(usize, values.len),
        .best_nodes = try temp.alloc(NodeChoice, nodes.len),
        .distances = try temp.alloc(Wide, network.domains.len),
        .visited = try temp.alloc(bool, network.domains.len),
    };
    for (search.free_bytes, network.domains) |*free, domain| free.* = domain.capacity;
    @memset(search.next_choice, 0);
    try search.run();
    if (search.best_us == infinity) return error.Infeasible;
    if (search.best_us > std.math.floatMax(f64)) return error.CostOverflow;

    @memset(device_used, 0);
    var plan: PlacementPlan = .{
        .tensor_domains = homes,
        .nodes = placements,
        .device_used_bytes = device_used,
        .host_ram_used_bytes = 0,
        .nvme_used_bytes = 0,
        .estimated_step_us = @floatCast(search.best_us),
        .search_states = options.max_search_states - search.budget,
    };
    for (homes, search.best_homes, specs) |*home, index, spec| {
        home.* = network.domains[index].name;
        // Bounded by the capacity checks during enumeration.
        switch (home.*) {
            .device => |device| device_used[device] += spec.bytes,
            .host_ram => plan.host_ram_used_bytes += spec.bytes,
            .nvme => plan.nvme_used_bytes += spec.bytes,
        }
    }
    for (placements, search.best_nodes) |*placement, choice| {
        placement.* = .{
            .target = choice.target,
            .memory = network.domains[choice.domain].name,
            .compute_us = choice.compute_us,
            .transfer_us = @floatCast(choice.transfer_us),
        };
    }
    return plan;
}

// A wider exponent handles finite f64 measurements and u64 payloads, including
// sums across all graph nodes and hops, before checking the public f64 result.
const Wide = f128;
const infinity = std.math.inf(Wide);
const none = std.math.maxInt(usize);
const host: usize = 0;
const storage: usize = 1;
const first_device: usize = 2;

fn finiteNonnegative(value: f64) bool {
    return std.math.isFinite(value) and value >= 0;
}

fn positive(value: f64) bool {
    return std.math.isFinite(value) and value > 0;
}

fn tensorBytes(value: ir.TensorDesc) Error!u64 {
    if (value.storage_bytes != 0) return value.storage_bytes;
    const width = value.dtype.byteSize() orelse return error.MissingTensorSize;
    var zero = false;
    for (value.shape.slice()) |dim| switch (dim) {
        .static => |size| zero = zero or size == 0,
        .symbolic => return error.MissingTensorSize,
    };
    if (zero) return 0;
    var bytes: u64 = @intCast(width);
    for (value.shape.slice()) |dim| {
        bytes = std.math.mul(u64, bytes, dim.static) catch return error.TensorSizeOverflow;
    }
    return bytes;
}

const Operands = struct {
    len: usize = 0,
    ids: [ir.max_inputs + ir.max_epilogue_ops]ir.ValueId = undefined,

    fn add(self: *Operands, output: ir.ValueId, value: ir.ValueId, value_count: usize) Error!void {
        if (value >= value_count or value == output) return error.InvalidGraph;
        for (self.slice()) |other| if (other == value) return;
        self.ids[self.len] = value;
        self.len += 1;
    }

    fn slice(self: *const Operands) []const ir.ValueId {
        return self.ids[0..self.len];
    }
};

fn validateGraph(allocator: Allocator, graph: *const ir.Graph, producers: []ir.NodeId) Error![]const Operands {
    const values = graph.values.items;
    const nodes = graph.nodes.items;
    if (values.len > ir.invalid_id or nodes.len > ir.invalid_id) return error.InvalidGraph;
    for (values, 0..) |value, i| {
        if (value.id != i or value.shape.rank > ir.max_rank) return error.InvalidGraph;
    }
    const operands = try allocator.alloc(Operands, nodes.len);
    @memset(producers, ir.invalid_id);
    for (nodes, operands, 0..) |node, *refs, i| {
        if (node.id != i or node.output >= values.len or node.input_count > ir.max_inputs or
            node.epilogue.len > ir.max_epilogue_ops or producers[node.output] != ir.invalid_id) return error.InvalidGraph;
        producers[node.output] = node.id;
        refs.* = .{};
        for (node.inputSlice()) |value| try refs.add(node.output, value, values.len);
        for (node.epilogue.slice()) |op| switch (op) {
            .add_bias, .mul_scale, .add_residual => |value| try refs.add(node.output, value, values.len),
            else => {},
        };
    }
    for (graph.graph_inputs.items) |value| {
        if (value >= values.len or producers[value] != ir.invalid_id) return error.InvalidGraph;
    }
    for (graph.graph_outputs.items) |value| if (value >= values.len) return error.InvalidGraph;

    // Detect dependency cycles without requiring node insertion in topological order.
    const Color = enum { white, gray, black };
    const Frame = struct { node: usize, next_input: usize = 0 };
    const colors = try allocator.alloc(Color, nodes.len);
    const stack = try allocator.alloc(Frame, nodes.len);
    @memset(colors, .white);
    for (0..nodes.len) |start| {
        if (colors[start] != .white) continue;
        colors[start] = .gray;
        stack[0] = .{ .node = start };
        var depth: usize = 1;
        while (depth != 0) {
            const frame = &stack[depth - 1];
            const refs = &operands[frame.node];
            if (frame.next_input == refs.len) {
                colors[frame.node] = .black;
                depth -= 1;
                continue;
            }
            const producer = producers[refs.ids[frame.next_input]];
            frame.next_input += 1;
            if (producer == ir.invalid_id or colors[producer] == .black) continue;
            if (colors[producer] == .gray) return error.InvalidGraph;
            colors[producer] = .gray;
            stack[depth] = .{ .node = producer };
            depth += 1;
        }
    }
    return operands;
}

fn validateTimings(topology: *const caps.MachineTopology, rows: []const NodeTimings, len: usize) Error!?Wide {
    if (rows.len != len) return error.InvalidTimings;
    var lower_bound: Wide = 0;
    for (rows) |row| {
        if (row.devices.len != topology.devices.len) return error.InvalidTimings;
        var min_time = infinity;
        for (row.devices) |entry| if (entry) |timing| {
            if (!finiteNonnegative(timing.us)) return error.InvalidTimings;
            min_time = @min(min_time, timing.us);
        };
        if (row.host_cpu) |timing| {
            if (topology.cpu_cores.value == 0 or !finiteNonnegative(timing.us)) return error.InvalidTimings;
            min_time = @min(min_time, timing.us);
        }
        lower_bound += min_time;
    }
    return if (lower_bound == infinity) null else lower_bound;
}

const Domain = struct { name: MemoryDomain, capacity: u64, head: usize = none };
const Edge = struct { to: usize, bw: f64, latency: f64, host_buffer: bool, next: usize };

const Network = struct {
    domains: []const Domain,
    edges: []const Edge,
    device_domains: []const usize,

    fn init(allocator: Allocator, topology: *const caps.MachineTopology, options: Options) Error!Network {
        if (topology.devices.len > nvme_endpoint or !finiteNonnegative(topology.host_ram_bw_gbs.value) or
            !finiteNonnegative(topology.nvme_read_bw_gbs.value)) return error.InvalidTopology;
        if (options.nvme_write_bw_gbs) |bw| if (!positive(bw)) return error.InvalidOptions;
        const ram_bw = topology.host_ram_bw_gbs.value;
        const read_bw = topology.nvme_read_bw_gbs.value;
        const write_bw = options.nvme_write_bw_gbs orelse 0;
        var domains: std.ArrayList(Domain) = .empty;
        var edges: std.ArrayList(Edge) = .empty;
        try domains.append(allocator, .{ .name = .host_ram, .capacity = topology.host_ram_bytes.value });
        try domains.append(allocator, .{ .name = .nvme, .capacity = options.nvme_capacity_bytes });
        const device_domains = try allocator.alloc(usize, topology.devices.len);
        for (topology.devices, device_domains, 0..) |device, *domain, i| {
            if (device.unified_memory.value or device.fingerprint.backend == .cpu) {
                domain.* = host;
            } else {
                domain.* = domains.items.len;
                try domains.append(allocator, .{
                    .name = .{ .device = @intCast(i) },
                    .capacity = device.vram_bytes.value,
                });
            }
        }
        for (topology.links) |link| {
            const src = try endpoint(device_domains, link.src_device);
            const dst = try endpoint(device_domains, link.dst_device);
            const touches_storage = src == storage or dst == storage;
            if (link.src_device == link.dst_device or (link.kind == .nvme_direct) != touches_storage or
                !positive(link.bw_gbs.value) or !finiteNonnegative(link.latency_us.value)) return error.InvalidTopology;
            if (src == dst) continue;
            const staged = link.kind == .host_staged and src != host and dst != host;
            var bw = link.bw_gbs.value;
            if (src == host or dst == host or staged) bw = @min(bw, ram_bw);
            if (src == storage) bw = @min(bw, read_bw);
            if (dst == storage) bw = @min(bw, write_bw);
            try addEdge(allocator, domains.items, &edges, src, dst, bw, link.latency_us.value, staged);
        }
        try addEdge(allocator, domains.items, &edges, storage, host, @min(ram_bw, read_bw), 0, false);
        try addEdge(allocator, domains.items, &edges, host, storage, @min(ram_bw, write_bw), 0, false);
        return .{ .domains = domains.items, .edges = edges.items, .device_domains = device_domains };
    }

    fn endpoint(devices: []const usize, id: u32) Error!usize {
        return switch (id) {
            host_endpoint => host,
            nvme_endpoint => storage,
            else => if (id < devices.len) devices[id] else error.InvalidTopology,
        };
    }

    fn domainIndex(self: *const Network, domain: MemoryDomain) Error!usize {
        return switch (domain) {
            .host_ram => host,
            .nvme => storage,
            .device => |device| if (device < self.device_domains.len and self.device_domains[device] != host)
                self.device_domains[device]
            else
                error.InvalidOptions,
        };
    }

    fn addEdge(allocator: Allocator, domains: []Domain, edges: *std.ArrayList(Edge), src: usize, dst: usize, bw: f64, latency: f64, staged: bool) Error!void {
        if (bw == 0) return;
        const index = edges.items.len;
        try edges.append(allocator, .{ .to = dst, .bw = bw, .latency = latency, .host_buffer = staged, .next = domains[src].head });
        domains[src].head = index;
    }
};

const ValueSpec = struct { bytes: u64, pinned: ?usize, can_use_storage: bool };
const NodeChoice = struct {
    target: ExecutionTarget,
    domain: usize,
    compute_us: f64,
    transfer_us: Wide,

    fn total(self: NodeChoice) Wide {
        return @as(Wide, self.compute_us) + self.transfer_us;
    }
};

const Search = struct {
    network: *const Network,
    values: []const ValueSpec,
    nodes: []const ir.Node,
    inputs: []const Operands,
    timings: []const NodeTimings,
    lower_bound: Wide,
    budget: u64,
    free_bytes: []u64,
    homes: []usize,
    next_choice: []usize,
    candidate_nodes: []NodeChoice,
    best_homes: []usize,
    best_nodes: []NodeChoice,
    best_us: Wide = infinity,
    distances: []Wide,
    visited: []bool,

    fn visit(self: *Search) Error!void {
        if (self.budget == 0) return error.SearchLimitExceeded;
        self.budget -= 1;
    }

    fn run(self: *Search) Error!void {
        var depth: usize = 0;
        enumerate: while (true) {
            if (depth == self.values.len) {
                try self.evaluate();
                if (self.best_us == self.lower_bound) return;
            } else {
                const spec = self.values[depth];
                const choice_limit = if (spec.pinned != null) 1 else self.network.domains.len;
                while (self.next_choice[depth] < choice_limit) {
                    const choice = self.next_choice[depth];
                    self.next_choice[depth] += 1;
                    try self.visit();
                    const dedicated_count = self.network.domains.len - first_device;
                    const domain = spec.pinned orelse if (choice < dedicated_count)
                        choice + first_device
                    else
                        choice - dedicated_count;
                    if (domain == storage and !spec.can_use_storage) continue;
                    if (!reserve(&self.free_bytes[domain], spec.bytes)) continue;
                    self.homes[depth] = domain;
                    depth += 1;
                    continue :enumerate;
                }
                self.next_choice[depth] = 0;
            }
            if (depth == 0) return;
            depth -= 1;
            self.free_bytes[self.homes[depth]] += self.values[depth].bytes;
        }
    }

    fn evaluate(self: *Search) Error!void {
        var step: Wide = 0;
        for (self.nodes, self.inputs, self.timings, self.candidate_nodes) |node, *inputs, row, *candidate| {
            var best: ?NodeChoice = null;
            var best_time = infinity;
            for (row.devices, self.network.device_domains, 0..) |entry, domain, i| {
                try self.visit();
                const timing = entry orelse continue;
                if (@as(Wide, timing.us) >= best_time) continue;
                const choice = self.nodeCost(node, inputs.slice(), .{ .device = @intCast(i) }, domain, timing) orelse continue;
                if (choice.total() < best_time) {
                    best = choice;
                    best_time = choice.total();
                }
            }
            if (row.host_cpu) |timing| {
                try self.visit();
                if (@as(Wide, timing.us) < best_time) {
                    if (self.nodeCost(node, inputs.slice(), .host_cpu, host, timing)) |choice| {
                        if (choice.total() < best_time) best = choice;
                    }
                }
            }
            candidate.* = best orelse return;
            step += candidate.total();
            if (step >= self.best_us) return;
        }
        if (step < self.best_us) {
            self.best_us = step;
            @memcpy(self.best_homes, self.homes);
            @memcpy(self.best_nodes, self.candidate_nodes);
        }
    }

    fn nodeCost(self: *Search, node: ir.Node, inputs: []const ir.ValueId, target: ExecutionTarget, domain: usize, timing: NodeTiming) ?NodeChoice {
        var local_free = self.free_bytes[domain];
        if (!reserve(&local_free, timing.workspace_bytes)) return null;
        for (inputs) |id| {
            if (self.homes[id] != domain and !reserve(&local_free, self.values[id].bytes)) return null;
        }
        const output_home = self.homes[node.output];
        const output_bytes = self.values[node.output].bytes;
        if (output_home != domain and !reserve(&local_free, output_bytes)) return null;
        var transfer: Wide = 0;
        for (inputs) |id| {
            transfer += self.route(self.homes[id], domain, self.values[id].bytes, domain, local_free) orelse return null;
        }
        transfer += self.route(domain, output_home, output_bytes, domain, local_free) orelse return null;
        return .{ .target = target, .domain = domain, .compute_us = timing.us, .transfer_us = transfer };
    }

    fn route(self: *Search, src: usize, dst: usize, bytes: u64, execution: usize, local_free: u64) ?Wide {
        return (RouteScratch{ .network = self.network, .free_bytes = self.free_bytes, .distances = self.distances, .visited = self.visited }).route(src, dst, bytes, execution, local_free);
    }
};

const RouteScratch = struct {
    network: *const Network,
    free_bytes: []const u64,
    distances: []Wide,
    visited: []bool,

    fn remaining(self: RouteScratch, domain: usize, execution: usize, local_free: u64) u64 {
        return if (domain == execution) local_free else self.free_bytes[domain];
    }

    fn route(self: RouteScratch, src: usize, dst: usize, bytes: u64, execution: usize, local_free: u64) ?Wide {
        if (src == dst or bytes == 0) return 0;
        @memset(self.distances, infinity);
        @memset(self.visited, false);
        self.distances[src] = 0;
        const kb = @as(Wide, @floatFromInt(bytes)) / 1000;
        while (true) {
            var at: usize = none;
            var closest = infinity;
            for (self.distances, self.visited, 0..) |distance, visited, i| {
                if (!visited and distance < closest) {
                    closest = distance;
                    at = i;
                }
            }
            if (at == none) return null;
            if (at == dst) return closest;
            self.visited[at] = true;
            var next = self.network.domains[at].head;
            while (next != none) {
                const edge = self.network.edges[next];
                next = edge.next;
                if (self.visited[edge.to]) continue;
                if (edge.to != dst and (edge.to == storage or
                    bytes > self.remaining(edge.to, execution, local_free))) continue;
                if (edge.host_buffer and bytes > self.remaining(host, execution, local_free)) continue;
                const cost = closest + (@as(Wide, edge.latency) + kb / @as(Wide, edge.bw));
                self.distances[edge.to] = @min(self.distances[edge.to], cost);
            }
        }
    }
};

fn reserve(free: *u64, bytes: u64) bool {
    if (bytes > free.*) return false;
    free.* -= bytes;
    return true;
}

/// Serial, ordered layer chain. Weights and KV survive the step; KV is
/// always resident on the executor. Workspace includes local activations
/// (including input/output buffers); activation_bytes is the outgoing link
/// payload, ignored on the final layer.
pub const LayerFootprint = struct {
    weight_bytes: u64,
    flops: u64,
    kv_bytes: u64 = 0,
    activation_bytes: u64 = 0,
    workspace_bytes: u64 = 0,
};

pub const LayerOptions = struct {
    /// Per-device extra reserved memory, in topology order. Shared devices
    /// use host_headroom_bytes instead; their per-device entry must be zero.
    device_headroom_bytes: []const u64 = &.{},
    host_headroom_bytes: u64 = 0,
    nvme_capacity_bytes: u64 = 0,
    /// Zero disables the implicit host CPU executor (RAM can still offload).
    host_tflops: f64 = 0,
    max_search_states: u64 = 1_000_000,
};

pub const LayerPlacement = struct {
    weights: MemoryDomain,
    target: ExecutionTarget,
    compute_us: f64,
    dram_us: f64,
    /// Weight fetch plus incoming activation, if any.
    transfer_us: f64,
};

pub const LayerPlan = struct {
    layers: []LayerPlacement,
    /// Peak reservation: weights + KV + largest local workspace/staging
    /// requirement + requested headroom. Transient relays use free capacity.
    device_reserved_bytes: []u64,
    host_reserved_bytes: u64,
    nvme_used_bytes: u64,
    estimated_step_us: f64,
    search_states: u64,

    pub fn deinit(self: *LayerPlan, allocator: Allocator) void {
        allocator.free(self.device_reserved_bytes);
        allocator.free(self.layers);
        self.* = undefined;
    }
};

/// Exact bounded split-point search for a layer chain. Each (weight home,
/// executor) pair can own one contiguous span, in any order. A resident
/// accelerator span must run locally; RAM and NVMe may each supply multiple
/// executors, with capacity shared across those spans. The same executor can
/// run its resident span and offloaded spans. This is not a general graph scheduler;
/// for independently assignable tensor homes use solvePlacement instead.
///
/// Costs serialize FLOPs/TFLOP/s plus local weight/KV reads/GB/s, weight
/// staging when remote, and directed activation transfers at split points.
/// Uses the same sparse pairwise topology and routing as solvePlacement.
/// Ties retain the first assignment (resident topology order, then offload
/// tier and executor order). A search limit returns an error, not a heuristic
/// plan disguised as an optimum. Execution and transfers do not overlap.
pub fn solveLayerPlacement(allocator: Allocator, layers: []const LayerFootprint, topology: *const caps.MachineTopology, options: LayerOptions) Error!LayerPlan {
    if (!finiteNonnegative(options.host_tflops) or (options.host_tflops > 0 and topology.cpu_cores.value == 0) or
        (options.device_headroom_bytes.len != 0 and options.device_headroom_bytes.len != topology.devices.len)) return error.InvalidOptions;
    const result = try allocator.alloc(LayerPlacement, layers.len);
    errdefer allocator.free(result);
    const device_used = try allocator.alloc(u64, topology.devices.len);
    errdefer allocator.free(device_used);
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const temp = arena.allocator();
    const net = try Network.init(temp, topology, .{ .nvme_capacity_bytes = options.nvme_capacity_bytes });
    const free = try temp.alloc(u64, net.domains.len);
    for (free, net.domains) |*f, d| f.* = d.capacity;
    if (!reserve(&free[host], options.host_headroom_bytes)) return error.Infeasible;
    for (options.device_headroom_bytes, net.device_domains[0..options.device_headroom_bytes.len]) |bytes, d| {
        if (d == host and bytes != 0) return error.InvalidOptions;
        if (!reserve(&free[d], bytes)) return error.Infeasible;
    }
    var places: std.ArrayList(LayerChoice) = .empty;
    const host_bw = topology.host_ram_bw_gbs.value;
    for (topology.devices, net.device_domains, 0..) |d, memory, i| {
        if (!finiteNonnegative(d.dram_bw_gbs.value) or !finiteNonnegative(d.fp16_tflops.value)) return error.InvalidTopology;
        try places.append(temp, .{
            .home = memory,
            .memory = memory,
            .target = .{ .device = @intCast(i) },
            .tflops = d.fp16_tflops.value,
            .bw = if (memory == host) @min(host_bw, d.dram_bw_gbs.value) else d.dram_bw_gbs.value,
        });
    }
    if (options.host_tflops > 0) try places.append(temp, .{ .home = host, .memory = host, .target = .host_cpu, .tflops = options.host_tflops, .bw = host_bw });
    const residents = places.items.len;
    for ([_]usize{ host, storage }) |tier| {
        if (net.domains[tier].capacity == 0) continue;
        for (0..residents) |i| {
            var place = places.items[i];
            if (place.home == tier) continue;
            place.home = tier;
            try places.append(temp, place);
        }
    }
    const used = try temp.alloc(bool, places.items.len);
    const peaks = try temp.alloc(u64, net.domains.len);
    @memset(used, false);
    @memset(peaks, 0);
    @memset(device_used, 0);
    const suffix = try temp.alloc(LayerSearch.Suffix, layers.len + 1);
    suffix[layers.len] = .{ .weight_bytes = 0, .local_us = 0 };
    var i = layers.len;
    while (i != 0) {
        i -= 1;
        var cheapest = infinity;
        for (places.items[0..residents]) |place| cheapest = @min(cheapest, place.compute(layers[i]) + place.dram(layers[i]));
        if (cheapest == infinity) return error.Infeasible;
        suffix[i] = .{ .weight_bytes = suffix[i + 1].weight_bytes + layers[i].weight_bytes, .local_us = suffix[i + 1].local_us + cheapest };
    }
    var search: LayerSearch = .{
        .layers = layers,
        .choices = places.items,
        .routes = .{ .network = &net, .free_bytes = free, .distances = try temp.alloc(Wide, net.domains.len), .visited = try temp.alloc(bool, net.domains.len) },
        .free = free,
        .peaks = peaks,
        .used = used,
        .suffix = suffix,
        .available = try temp.alloc(LayerSearch.Availability, net.domains.len),
        .host_bw = host_bw,
        .nvme_bw = topology.nvme_read_bw_gbs.value,
        .frames = try temp.alloc(LayerSearch.Frame, layers.len),
        .trial = try temp.alloc(LayerPlacement, layers.len),
        .budget = options.max_search_states,
        .plan = .{
            .layers = result,
            .device_reserved_bytes = device_used,
            .host_reserved_bytes = 0,
            .nvme_used_bytes = 0,
            .estimated_step_us = 0,
            .search_states = 0,
        },
    };
    try search.run();
    if (search.best == infinity) return error.Infeasible;
    if (search.best > std.math.floatMax(f64)) return error.CostOverflow;
    search.plan.estimated_step_us = @floatCast(search.best);
    search.plan.search_states = options.max_search_states - search.budget;
    return search.plan;
}

const LayerChoice = struct {
    home: usize,
    memory: usize,
    target: ExecutionTarget,
    tflops: f64,
    bw: f64,

    fn compute(place: LayerChoice, layer: LayerFootprint) Wide {
        return layerTime(layer.flops, place.tflops, 1_000_000);
    }

    fn dram(place: LayerChoice, layer: LayerFootprint) Wide {
        return layerTime(@as(u128, layer.weight_bytes) + layer.kv_bytes, place.bw, 1000);
    }
};

fn layerTime(amount: u128, throughput: f64, scale: Wide) Wide {
    if (amount == 0) return 0;
    if (throughput == 0) return infinity;
    return @as(Wide, @floatFromInt(amount)) / (@as(Wide, throughput) * scale);
}

const LayerSearch = struct {
    const Suffix = struct { weight_bytes: u128, local_us: Wide };
    const Availability = struct { home: bool = false, resident: bool = false };
    const Frame = struct {
        next: usize = 0,
        choice: usize = undefined,
        old_peak: u64 = undefined,
        new_span: bool = undefined,
        prefix: Wide = undefined,
    };

    layers: []const LayerFootprint,
    choices: []const LayerChoice,
    routes: RouteScratch,
    free: []u64,
    peaks: []u64,
    used: []bool,
    suffix: []const Suffix,
    available: []Availability,
    host_bw: f64,
    nvme_bw: f64,
    frames: []Frame,
    trial: []LayerPlacement,
    budget: u64,
    best: Wide = infinity,
    plan: LayerPlan,

    fn run(s: *LayerSearch) Error!void {
        @memset(s.frames, .{});
        var depth: usize = 0;
        enumerate: while (true) {
            if (depth == s.layers.len) {
                s.evaluate();
                if (s.best == 0) return;
            } else {
                const f = &s.frames[depth];
                const layer = s.layers[depth];
                const prev = if (depth == 0) null else s.frames[depth - 1];
                const base = if (prev) |p| p.prefix else 0;
                while (f.next < s.choices.len) {
                    if (s.budget == 0) return error.SearchLimitExceeded;
                    s.budget -= 1;
                    const choice = f.next;
                    f.next += 1;
                    const place = s.choices[choice];
                    const new_span = if (prev) |p| p.choice != choice else true;
                    if (new_span and s.used[choice]) continue;
                    const local = place.compute(layer) + place.dram(layer);
                    if (base + local >= s.best) continue;
                    const old_peak = s.apply(layer, place) orelse continue;
                    f.choice = choice;
                    f.old_peak = old_peak;
                    f.new_span = new_span;
                    s.used[choice] = true;
                    // Partial assignments have more free relay space, so these
                    // route prices lower-bound their prices in a complete plan.
                    if (s.transfers(depth, place)) |transfer| {
                        f.prefix = base + (local + transfer);
                        if (f.prefix < s.best and s.canImprove(depth + 1, choice, f.prefix)) {
                            depth += 1;
                            continue :enumerate;
                        }
                    }
                    s.undo(depth);
                }
                f.next = 0;
            }
            if (depth == 0) return;
            depth -= 1;
            s.undo(depth);
        }
    }

    fn canImprove(s: *LayerSearch, next: usize, active: usize, prefix: Wide) bool {
        if (next == s.layers.len) return true;
        // Relax the remaining problem: split weights fractionally, ignore
        // future KV/workspace, use the cheapest local roof for each layer,
        // and charge transfer time only for the *unavoidable* streamed bytes.
        @memset(s.available, .{});
        for (s.choices, s.used, 0..) |place, used, i| {
            if (used and i != active) continue;
            const a = &s.available[place.home];
            a.home = true;
            a.resident = a.resident or place.home == place.memory;
        }
        var resident: u128 = 0;
        var not_storage: u128 = 0;
        for (s.available, s.free, 0..) |a, bytes, d| {
            if (d != storage and a.home) not_storage += bytes;
            if (a.resident) resident += bytes;
        }
        const todo = s.suffix[next];
        const nvme_bytes = todo.weight_bytes -| not_storage;
        if (nvme_bytes != 0 and (!s.available[storage].home or nvme_bytes > s.free[storage])) return false;
        if (s.best == infinity) return true;
        const remote = todo.weight_bytes -| resident;
        const transfer = layerTime(nvme_bytes, s.nvme_bw, 1000) + layerTime(remote - nvme_bytes, @max(s.host_bw, s.nvme_bw), 1000);
        const relaxed = prefix + (todo.local_us + transfer);
        // The relaxed sums use a different grouping from the leaf's serial
        // sum. Bias pruning conservatively by more than their rounding bound.
        const rounding = 8 * std.math.floatEps(Wide) * @as(Wide, @floatFromInt(s.layers.len + 1));
        return relaxed <= s.best * (1 + rounding);
    }

    fn apply(s: *LayerSearch, layer: LayerFootprint, place: LayerChoice) ?u64 {
        const old_peak = s.peaks[place.memory];
        const stage = if (place.home != place.memory) layer.weight_bytes else 0;
        const temp = std.math.add(u64, layer.workspace_bytes, stage) catch return null;
        const extra = temp -| old_peak;
        if (!reserve(&s.free[place.home], layer.weight_bytes)) return null;
        if (!reserve(&s.free[place.memory], layer.kv_bytes)) {
            s.free[place.home] += layer.weight_bytes;
            return null;
        }
        if (!reserve(&s.free[place.memory], extra)) {
            s.free[place.memory] += layer.kv_bytes;
            s.free[place.home] += layer.weight_bytes;
            return null;
        }
        s.peaks[place.memory] = old_peak + extra;
        return old_peak;
    }

    fn undo(s: *LayerSearch, depth: usize) void {
        const f = s.frames[depth];
        const place = s.choices[f.choice];
        const layer = s.layers[depth];
        s.free[place.memory] += s.peaks[place.memory] - f.old_peak;
        s.free[place.memory] += layer.kv_bytes;
        s.free[place.home] += layer.weight_bytes;
        s.peaks[place.memory] = f.old_peak;
        if (f.new_span) s.used[f.choice] = false;
    }

    fn transfers(s: *const LayerSearch, depth: usize, place: LayerChoice) ?Wide {
        var cost = s.routes.route(place.home, place.memory, s.layers[depth].weight_bytes, none, 0) orelse return null;
        if (depth != 0) {
            const previous = s.choices[s.frames[depth - 1].choice];
            cost += s.routes.route(previous.memory, place.memory, s.layers[depth - 1].activation_bytes, none, 0) orelse return null;
        }
        return cost;
    }

    fn evaluate(s: *LayerSearch) void {
        var total: Wide = 0;
        const net = s.routes.network;
        for (s.layers, s.frames, s.trial, 0..) |layer, f, *trial, i| {
            const place = s.choices[f.choice];
            const compute = place.compute(layer);
            const dram = place.dram(layer);
            const transfer = s.transfers(i, place) orelse return;
            total += (compute + dram) + transfer;
            if (total >= s.best) return;
            // Preserve an overflowing feasible optimum so the caller can
            // distinguish CostOverflow from Infeasible, but don't cast it.
            if (total > std.math.floatMax(f64)) continue;
            trial.* = .{ .weights = net.domains[place.home].name, .target = place.target, .compute_us = @floatCast(compute), .dram_us = @floatCast(dram), .transfer_us = @floatCast(transfer) };
        }
        s.best = total;
        if (total > std.math.floatMax(f64)) return;
        @memcpy(s.plan.layers, s.trial);
        for (net.device_domains, s.plan.device_reserved_bytes) |d, *bytes| {
            bytes.* = if (d == host) 0 else net.domains[d].capacity - s.free[d];
        }
        s.plan.host_reserved_bytes = net.domains[host].capacity - s.free[host];
        s.plan.nvme_used_bytes = net.domains[storage].capacity - s.free[storage];
    }
};

fn testTrack(comptime T: type, value: T) caps.Tracked(T) {
    return caps.Tracked(T).init(value, .pinned);
}

fn testDevice(index: u32, bytes: u64, shared: bool) caps.DeviceCaps {
    return .{
        .fingerprint = .{ .backend = .pci_mmio, .device_index = index, .arch_hash = 0, .driver_hash = 0, .compiler_hash = 0 },
        .compute_units = testTrack(u32, 1),
        .warp_size = testTrack(u32, 1),
        .max_workgroup_threads = testTrack(u32, 1),
        .shared_mem_bytes = testTrack(u32, 0),
        .vram_bytes = testTrack(u64, bytes),
        .unified_memory = testTrack(bool, shared),
        .supports_fp16 = testTrack(bool, false),
        .supports_bf16 = testTrack(bool, false),
        .supports_int_dot4 = testTrack(bool, false),
        .supports_hw_fp8 = testTrack(bool, false),
        .supports_hw_fp4 = testTrack(bool, false),
        .supports_subgroups = testTrack(bool, false),
        .supports_external_mem_p2p = testTrack(bool, false),
        .dram_bw_gbs = testTrack(f64, 0),
        .l2_bw_gbs = testTrack(f64, 0),
        .shared_bw_gbs = testTrack(f64, 0),
        .launch_overhead_us = testTrack(f64, 0),
        .graph_launch_overhead_us = testTrack(f64, 0),
        .fp16_tflops = testTrack(f64, 0),
    };
}

fn testTopology(devices: []const caps.DeviceCaps, links: []const caps.LinkCaps, ram: u64, cores: u32) caps.MachineTopology {
    return .{
        .devices = devices,
        .links = links,
        .host_ram_bytes = testTrack(u64, ram),
        .host_ram_bw_gbs = testTrack(f64, 8),
        .nvme_read_bw_gbs = testTrack(f64, 4),
        .cpu_cores = testTrack(u32, cores),
        .cpu_simd_bits = testTrack(u32, 64),
    };
}

fn testLink(src: u32, dst: u32, kind: caps.LinkKind, bw: f64, latency: f64) caps.LinkCaps {
    return .{
        .src_device = src,
        .dst_device = dst,
        .kind = kind,
        .bw_gbs = testTrack(f64, bw),
        .latency_us = testTrack(f64, latency),
    };
}

fn testValue(graph: *ir.Graph, bytes: u64) !ir.ValueId {
    return graph.addValue(.{ .id = undefined, .dtype = .u8, .shape = ir.Shape.fromStatic(&.{bytes}) });
}

const testing = std.testing;

test "hand optimum: multiple devices, direct storage, writeback and unique operands" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try testValue(&graph, 1000);
    const b = try testValue(&graph, 1000);
    const cold = try testValue(&graph, 1000);
    const d = try testValue(&graph, 1000);
    const first = try graph.addNode(.{ .unary = .neg }, &.{}, b);
    try graph.nodes.items[first].epilogue.append(.{ .add_bias = a });
    const second = try graph.addNode(.{ .binary = .add }, &.{ cold, cold }, d);
    try graph.nodes.items[second].epilogue.append(.{ .mul_scale = cold });
    const devices = [_]caps.DeviceCaps{ testDevice(9, 2000, false), testDevice(42, 3000, false) };
    var links = [_]caps.LinkCaps{
        testLink(0, 1, .pcie_p2p_dmabuf, 1, 2),
        testLink(nvme_endpoint, 1, .nvme_direct, 8, 1),
    };
    const topology = testTopology(&devices, &links, 0, 0);
    const rows: []const NodeTimings = &.{
        .{ .devices = &.{ .{ .us = 1 }, .{ .us = 3 } } },
        .{ .devices = &.{ null, .{ .us = 2 } } },
    };
    const options: Options = .{
        .nvme_capacity_bytes = 1000,
        .pinned_domains = &.{ .{ .device = 0 }, .{ .device = 1 }, .nvme, .{ .device = 1 } },
    };
    var plan = try solvePlacement(testing.allocator, &graph, &topology, rows, options);
    defer plan.deinit(testing.allocator);
    try testing.expectEqual(@as(f64, 7.25), plan.estimated_step_us);
    try testing.expectEqual(ExecutionTarget{ .device = 0 }, plan.nodes[first].target);
    try testing.expectEqual(ExecutionTarget{ .device = 1 }, plan.nodes[second].target);
    try testing.expectEqual(MemoryDomain.nvme, plan.tensor_domains[cold]);
    try testing.expectEqualSlices(u64, &.{ 1000, 2000 }, plan.device_used_bytes);
    try testing.expectEqual(@as(u64, 1000), plan.nvme_used_bytes);
    try testing.expectEqual(@as(f64, 3), plan.nodes[first].transfer_us);
    try testing.expectEqual(@as(f64, 1.25), plan.nodes[second].transfer_us);

    // Reversing the only peer hop cuts both executions off from a required home.
    links[0] = testLink(1, 0, .pcie_p2p_dmabuf, 1, 2);
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, rows, options));
}

test "unrestricted exact search matches independent exhaustive enumeration" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try testValue(&graph, 1000);
    const b = try testValue(&graph, 1000);
    const c = try testValue(&graph, 1000);
    _ = try graph.addNode(.{ .unary = .abs }, &.{a}, b);
    _ = try graph.addNode(.{ .unary = .neg }, &.{b}, c);
    const topology = testTopology(&.{testDevice(7, 2000, false)}, &.{
        testLink(0, host_endpoint, .host_staged, 1, 4),
        testLink(host_endpoint, 0, .host_staged, 1, 8),
    }, 2000, 1);
    const rows: []const NodeTimings = &.{
        .{ .devices = &.{.{ .us = 1 }}, .host_cpu = .{ .us = 11 } },
        .{ .devices = &.{.{ .us = 13 }}, .host_cpu = .{ .us = 2 } },
    };
    var plan = try solvePlacement(testing.allocator, &graph, &topology, rows, .{});
    defer plan.deinit(testing.allocator);

    // Two memory domains and as many execution targets; unit-sized payloads.
    const compute = [2][2]u64{ .{ 1, 11 }, .{ 13, 2 } };
    const copy = [2][2]u64{ .{ 0, 5 }, .{ 9, 0 } };
    var optimum: u64 = std.math.maxInt(u64);
    for (0..8) |homes| {
        const home = [3]usize{ homes % 2, homes / 2 % 2, homes / 4 };
        const ram_count = home[0] + home[1] + home[2];
        const resident = [2]usize{ 3 - ram_count, ram_count };
        if (resident[0] > 2 or resident[1] > 2) continue;
        execution: for (0..4) |targets| {
            var step: u64 = 0;
            for ([2]usize{ targets % 2, targets / 2 }, 0..) |dev, node| {
                const input_copies: usize = @intFromBool(home[node] != dev);
                const output_copies: usize = @intFromBool(home[node + 1] != dev);
                if (resident[dev] + input_copies + output_copies > 2) continue :execution;
                step += compute[node][dev] + copy[home[node]][dev] + copy[dev][home[node + 1]];
            }
            optimum = @min(optimum, step);
        }
    }
    try testing.expectEqual(@as(u64, 8), optimum);
    try testing.expectEqual(@as(f64, @floatFromInt(optimum)), plan.estimated_step_us);
    try testing.expectEqual(ExecutionTarget{ .device = 0 }, plan.nodes[0].target);
    try testing.expectEqual(ExecutionTarget.host_cpu, plan.nodes[1].target);
}

test "routing picks a feasible directed path and charges host relay space" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try testValue(&graph, 1000);
    const b = try testValue(&graph, 1000);
    _ = try graph.addNode(.{ .unary = .neg }, &.{a}, b);
    const devices = [_]caps.DeviceCaps{ testDevice(0, 1000, false), testDevice(1, 2001, false) };
    const links = [_]caps.LinkCaps{
        testLink(0, host_endpoint, .host_staged, 2, 0),
        testLink(host_endpoint, 1, .host_staged, 2, 1),
        testLink(0, 1, .pcie_p2p_dmabuf, 1, 4),
        testLink(0, 1, .host_staged, 4, 0),
    };
    var topology = testTopology(&devices, links[0..3], 1000, 0);
    const options: Options = .{ .pinned_domains = &.{ .{ .device = 0 }, .{ .device = 1 } } };
    const rows: []const NodeTimings = &.{.{ .devices = &.{ null, .{ .us = 1, .workspace_bytes = 1 } } }};
    var multi_hop = try solvePlacement(testing.allocator, &graph, &topology, rows, options);
    defer multi_hop.deinit(testing.allocator);
    try testing.expectEqual(@as(f64, 3), multi_hop.estimated_step_us);
    try testing.expectEqual(@as(u64, 0), multi_hop.host_ram_used_bytes);
    topology.links = &links;
    var staged = try solvePlacement(testing.allocator, &graph, &topology, rows, options);
    defer staged.deinit(testing.allocator);
    try testing.expectEqual(@as(f64, 1.25), staged.estimated_step_us);
    topology.host_ram_bytes.value -= 1;
    var fallback = try solvePlacement(testing.allocator, &graph, &topology, rows, options);
    defer fallback.deinit(testing.allocator);
    try testing.expectEqual(@as(f64, 6), fallback.estimated_step_us);
    topology.links = links[0..2];
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, rows, options));
    topology.links = &links;
    const bigger_workspace: []const NodeTimings = &.{.{ .devices = &.{ null, .{ .us = 1, .workspace_bytes = 2 } } }};
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, bigger_workspace, options));
}

test "shared memory draws from RAM and storage writes require explicit authority" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try graph.addValue(.{
        .id = undefined,
        .dtype = .packed_quant,
        .shape = .{ .rank = 1, .dims = @splat(.{ .symbolic = 0 }) },
    });
    const b = try testValue(&graph, 1000);
    _ = try graph.addNode(.{ .unary = .abs }, &.{a}, b);
    var topology = testTopology(&.{testDevice(0, 1_000_000, true)}, &.{}, 2000, 0);
    const rows: []const NodeTimings = &.{.{ .devices = &.{.{ .us = 1 }} }};
    var options: Options = .{ .nvme_capacity_bytes = 2000, .pinned_domains = &.{ .nvme, .nvme } };
    try testing.expectError(error.MissingTensorSize, solvePlacement(testing.allocator, &graph, &topology, rows, options));
    options.tensor_bytes = &.{ 1000, null };
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, rows, options));
    options.nvme_write_bw_gbs = 2;
    var plan = try solvePlacement(testing.allocator, &graph, &topology, rows, options);
    defer plan.deinit(testing.allocator);
    try testing.expectEqual(MemoryDomain.host_ram, plan.nodes[0].memory);
    try testing.expectEqual(@as(f64, 1.75), plan.estimated_step_us);
    try testing.expectEqual(@as(u64, 2000), plan.nvme_used_bytes);
    try testing.expectEqualSlices(u64, &.{0}, plan.device_used_bytes);
    topology.host_ram_bytes.value -= 1;
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, rows, options));
}

test "bounded search distinguishes an unproven incumbent from an optimum" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try testValue(&graph, 1000);
    const b = try testValue(&graph, 1000);
    _ = try graph.addNode(.{ .unary = .neg }, &.{a}, b);
    const topology = testTopology(&.{testDevice(0, 2000, false)}, &.{
        testLink(host_endpoint, 0, .host_staged, 1, 0),
        testLink(0, host_endpoint, .host_staged, 1, 0),
    }, 2000, 0);
    const rows: []const NodeTimings = &.{.{ .devices = &.{.{ .us = 1 }} }};
    var options: Options = .{ .pinned_domains = &.{ .host_ram, null }, .max_search_states = 3 };
    try testing.expectError(error.SearchLimitExceeded, solvePlacement(testing.allocator, &graph, &topology, rows, options));
    options.max_search_states = 6;
    var plan = try solvePlacement(testing.allocator, &graph, &topology, rows, options);
    defer plan.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 6), plan.search_states);
    try testing.expectEqual(@as(f64, 2), plan.estimated_step_us);
}

test "invalid graphs, rates, endpoints and timings are diagnosed" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const a = try testValue(&graph, 1000);
    const b = try testValue(&graph, 1000);
    const first = try graph.addNode(.{ .unary = .abs }, &.{}, a);
    const second = try graph.addNode(.{ .unary = .neg }, &.{a}, b);
    var topology = testTopology(&.{}, &.{}, 2000, 1);
    var rows = [_]NodeTimings{ .{ .devices = &.{}, .host_cpu = .{ .us = 1 } }, .{ .devices = &.{}, .host_cpu = .{ .us = 1 } } };
    try graph.nodes.items[first].epilogue.append(.{ .add_residual = b });
    try testing.expectError(error.InvalidGraph, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    graph.nodes.items[first].epilogue.len = 0;
    graph.nodes.items[second].input_count = ir.max_inputs + 1;
    try testing.expectError(error.InvalidGraph, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    graph.nodes.items[second].input_count = 1;
    graph.nodes.items[second].output = a;
    try testing.expectError(error.InvalidGraph, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    graph.nodes.items[second].output = b;
    topology.links = &.{testLink(0, host_endpoint, .host_staged, 1, 0)};
    try testing.expectError(error.InvalidTopology, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    topology.links = &.{testLink(nvme_endpoint, host_endpoint, .nvme_direct, -1, 0)};
    try testing.expectError(error.InvalidTopology, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    topology.links = &.{};
    rows[0].host_cpu.?.us = std.math.nan(f64);
    try testing.expectError(error.InvalidTimings, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    rows[0].host_cpu = null;
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
    rows[0].host_cpu = .{ .us = std.math.floatMax(f64) };
    rows[1].host_cpu = rows[0].host_cpu;
    try testing.expectError(error.CostOverflow, solvePlacement(testing.allocator, &graph, &topology, &rows, .{}));
}

test "tensor sizing checks overflow and reserves capacity at u64 limits" {
    var graph = ir.Graph.init(testing.allocator);
    defer graph.deinit();
    const max = std.math.maxInt(u64);
    const big = try testValue(&graph, max);
    const small = try testValue(&graph, 1);
    const topology = testTopology(&.{}, &.{}, max, 0);
    graph.values.items[big].shape = ir.Shape.fromStatic(&.{ max, 2 });
    try testing.expectError(error.TensorSizeOverflow, solvePlacement(testing.allocator, &graph, &topology, &.{}, .{}));
    graph.values.items[big].storage_bytes = max;
    try testing.expectError(error.Infeasible, solvePlacement(testing.allocator, &graph, &topology, &.{}, .{}));
    graph.values.items[small].shape = ir.Shape.fromStatic(&.{ max, 2, 0 });
    var plan = try solvePlacement(testing.allocator, &graph, &topology, &.{}, .{});
    defer plan.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, max), plan.host_ram_used_bytes);
    try testing.expectEqual(@as(f64, 0), plan.estimated_step_us);
}
