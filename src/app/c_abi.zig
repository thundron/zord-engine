//! Host implementation of abi/zord_abi.h. Import into the v2 module (whose
//! source root is src/) so that the compiler, runtime and frontends share IR
//! type identity. Link libc and the same system frameworks as v2.
//!
//! Wire formats (independent of ABI version 1):
//! * graph v1: the existing binary ZGRF. It carries no constant/weight bytes.
//! * graph v2: u64 little-endian ZGRF length, that many bytes of binary ZGRF,
//!   then a byte blob. Weight/constant descriptors address shard 0 in the blob
//!   using storage_offset/storage_bytes; other values do not bind storage.
//! * topology v1: UTF-8 JSON with DeviceCaps (including provenance), links
//!   and host properties. Reports describe devices accessible to this build.
//! * inspection v1: UTF-8 JSON with inputs/outputs in binding order; shape
//!   dimensions use the IR's {"static":N}/{"symbolic":N} tags, byte_size is
//!   null for an indeterminate footprint. Host tensors are little-endian.
//! * placement v1: UTF-8 JSON with a device fingerprint, estimate and a graph
//!   identifier. A plan selects one device, not a per-node partition. It does
//!   not bypass graph validation or capability queries at compile time.
//!
//! Native compilation uses the current v2 single-device runtime (CPU, Metal,
//! Vulkan). Probe also reports the standalone CUDA/HIP inventory; the planner
//! skips those devices until v2 can lower and execute graphs on them. Graphs
//! with mutable state are not yet exposed by this ABI implementation.
const std = @import("std");
const builtin = @import("builtin");
const v2 = @import("v2");
const zgraph = @import("../frontends/zgraph.zig");
const cuda = @import("../hal/cuda.zig");
const hip = @import("../hal/hip.zig");
const ir = v2.ir;
const caps = v2.caps;
const a = if (builtin.is_test) std.testing.allocator else std.heap.c_allocator;

pub const abi_version: u32 = 1;
pub const graph_version: u32 = 1;
pub const inline_graph_version: u32 = 2;
const report_version: u32 = 1;

pub const Status = enum(u32) {
    ok = 0,
    abi_mismatch = 1,
    invalid_argument = 2,
    unsupported = 3,
    out_of_memory = 4,
    backend_error = 5,
};
pub const Payload = extern struct { data: ?[*]const u8, size: usize, version: u32 };
pub const Graph = opaque {};
pub const Input = extern struct { data: ?*const anyopaque, size: usize };
pub const Output = extern struct { data: ?*anyopaque, size: usize };

const Binding = struct { id: ir.ValueId, size: usize };
const Compiled = struct {
    device: v2.device.Device,
    program: v2.compiler.Program,
    session: v2.runtime.Session,
    inputs: []Binding,
    outputs: []Binding,
    busy: bool = false, // guarded by results_lock
    released: bool = false,

    fn deinit(self: *Compiled) void {
        a.free(self.outputs);
        a.free(self.inputs);
        self.session.deinit();
        self.program.deinit();
        self.device.deinit();
    }
};

// Validate opaque handles by identity before dereferencing anything. Keep the
// lock across list operations only, not compilation, driver calls or execution.
// Use intrusive nodes so registration needs no allocation or failure path.
const Result = struct {
    next: ?*Result = null,
    value: union(enum) { payload: OwnedPayload, graph: Compiled },

    const OwnedPayload = struct {
        view: Payload,
        storage: []u8,
    };

    fn address(self: *Result) *anyopaque {
        return switch (self.value) {
            .payload => |*payload| @ptrCast(&payload.view),
            .graph => @ptrCast(self),
        };
    }

    fn publish(self: *Result) void {
        lockResults();
        defer results_lock.unlock();
        self.next = results;
        results = self;
    }

    fn destroy(self: *Result) void {
        switch (self.value) {
            .payload => |payload| a.free(payload.storage),
            .graph => |*graph| graph.deinit(),
        }
        a.destroy(self);
    }
};
var results_lock: std.atomic.Mutex = .unlocked;
var results: ?*Result = null;

fn lockResults() void {
    while (!results_lock.tryLock()) std.atomic.spinLoopHint();
}

fn acquireGraph(handle: *Graph) ?*Result {
    lockResults();
    defer results_lock.unlock();
    var current = results;
    while (current) |entry| : (current = entry.next) {
        if (entry.address() != @as(*anyopaque, @ptrCast(handle))) continue;
        switch (entry.value) {
            .payload => return null,
            .graph => |*compiled| {
                if (compiled.busy) return null;
                compiled.busy = true;
                return entry;
            },
        }
    }
    return null;
}

fn releaseGraph(entry: *Result) void {
    lockResults();
    entry.value.graph.busy = false;
    const released = entry.value.graph.released;
    results_lock.unlock();
    if (released) entry.destroy();
}

fn makeReport(value: anytype) !*Payload {
    const result = try a.create(Result);
    errdefer a.destroy(result);
    const bytes = try std.json.Stringify.valueAlloc(a, value, .{ .emit_nonportable_numbers_as_strings = true });
    result.* = .{ .value = .{ .payload = .{
        .view = .{ .data = bytes.ptr, .size = bytes.len, .version = report_version },
        .storage = bytes,
    } } };
    result.publish();
    return &result.value.payload.view;
}

fn validSpan(ptr: ?*const anyopaque, len: usize) bool {
    if (len == 0) return true;
    const start = @intFromPtr(ptr orelse return false);
    return len <= std.math.maxInt(isize) and len <= std.math.maxInt(usize) - start;
}

fn payloadBytes(payload: *const Payload) ![]const u8 {
    if (payload.size == 0) return &.{};
    const ptr = payload.data orelse return error.InvalidArgument;
    if (!validSpan(@ptrCast(ptr), payload.size)) return error.InvalidArgument;
    return ptr[0..payload.size];
}

const WireGraph = struct {
    graph: ir.Graph,
    blob: ?[]const u8 = null,
    id: u64,

    fn load(payload: *const Payload) !WireGraph {
        const bytes = try payloadBytes(payload);
        var graph_bytes = bytes;
        var blob: ?[]const u8 = null;
        switch (payload.version) {
            graph_version => {},
            inline_graph_version => {
                if (bytes.len < 8) return error.InvalidArgument;
                const len = std.mem.readInt(u64, bytes[0..8], .little);
                if (len > bytes.len - 8) return error.InvalidArgument;
                const end = 8 + @as(usize, @intCast(len));
                graph_bytes = bytes[8..end];
                blob = bytes[end..];
            },
            else => return error.UnsupportedVersion,
        }
        var graph = try zgraph.decodeBinary(a, graph_bytes);
        errdefer graph.deinit();
        try validateGraph(&graph);
        if (blob) |storage| for (graph.values.items) |desc| {
            if (desc.kind != .weight and desc.kind != .constant) continue;
            if (desc.storage_shard != 0 or desc.storage_bytes == 0 or desc.storage_offset > storage.len or
                desc.storage_bytes > storage.len - desc.storage_offset) return error.InvalidArgument;
            if (tensorBytes(desc)) |size| if (size != desc.storage_bytes) return error.InvalidArgument;
        };
        return .{ .graph = graph, .blob = blob, .id = std.hash.Wyhash.hash(payload.version, bytes) };
    }

    fn deinit(self: *WireGraph) void {
        self.graph.deinit();
    }

    fn checkExecutable(self: *const WireGraph) !void {
        for (self.graph.values.items) |desc| {
            if (desc.kind == .state) return error.UnsupportedState;
            const size = tensorBytes(desc) orelse return error.UnsupportedType;
            if (size == 0 or size > std.math.maxInt(isize)) return error.UnsupportedShape;
        }
    }

    fn makeBindings(self: *const WireGraph) ![]v2.source.Binding {
        try self.checkExecutable();
        const bindings = try a.alloc(v2.source.Binding, self.graph.values.items.len);
        errdefer a.free(bindings);
        for (self.graph.values.items, bindings) |desc, *binding| {
            binding.* = .none;
            if (desc.kind == .weight or desc.kind == .constant) {
                const storage = self.blob orelse return error.MissingWeightBinding;
                const start: usize = @intCast(desc.storage_offset);
                binding.* = .{ .inline_bytes = storage[start..][0..@intCast(desc.storage_bytes)] };
            }
        }
        return bindings;
    }
};

// ZGRF checks encoding and reference bounds. The ABI also requires a closed
// dataflow graph: no unbound live reads or ambiguity about host binding order.
fn validateGraph(graph: *const ir.Graph) !void {
    const flags = try a.alloc(packed struct { input: bool = false, output: bool = false, produced: bool = false, read: bool = false }, graph.values.items.len);
    defer a.free(flags);
    @memset(flags, .{});
    for (graph.graph_inputs.items) |id| {
        if (flags[id].input or graph.values.items[id].kind != .input) return error.InvalidGraph;
        flags[id].input = true;
    }
    for (graph.graph_outputs.items) |id| {
        if (flags[id].output) return error.InvalidGraph;
        flags[id].output = true;
        flags[id].read = true;
    }
    for (graph.nodes.items, 0..) |node, i| {
        if (node.id != i or flags[node.output].produced) return error.InvalidGraph;
        const kind = graph.values.items[node.output].kind;
        if (kind != .activation and kind != .state) return error.InvalidGraph;
        flags[node.output].produced = true;
        for (node.inputSlice()) |id| flags[id].read = true;
        for (node.epilogue.slice()) |op| switch (op) {
            .add_bias, .add_residual, .mul_scale => |id| flags[id].read = true,
            else => {},
        };
    }
    for (graph.values.items, flags, 0..) |v, f, i| {
        if (v.id != i or (v.kind == .input and !f.input)) return error.InvalidGraph;
        if (f.read and !f.input and !f.produced and v.kind != .constant and v.kind != .weight) return error.InvalidGraph;
    }
}

fn tensorBytes(desc: ir.TensorDesc) ?u64 {
    const elems = desc.shape.staticElems() orelse return null;
    if (desc.dtype.byteSize()) |size| return std.math.mul(u64, elems, size) catch null;
    if (desc.dtype != .packed_quant or desc.shape.rank == 0) return null;
    const id = std.enums.fromInt(v2.quant_codec.CodecId, desc.codec_id) orelse return null;
    const codec = v2.quant_codec.lookup(id) orelse return null;
    const width = desc.shape.dims[desc.shape.rank - 1].static;
    if (width == 0) return null;
    const row = codec.geometry.rowBytes(width) catch return null;
    return std.math.mul(u64, row, elems / width) catch null;
}

const Tensor = struct {
    value_id: ir.ValueId,
    dtype: ir.DType,
    shape: []const ir.Dim,
    byte_size: ?u64,
    layout: enum { row_major, codec_row_major },
    codec_id: ?u16,
};

fn signature(graph: *const ir.Graph, ids: []const ir.ValueId) ![]Tensor {
    const tensors = try a.alloc(Tensor, ids.len);
    for (tensors, ids) |*tensor, id| {
        const desc = &graph.values.items[id];
        tensor.* = .{
            .value_id = id,
            .dtype = desc.dtype,
            .shape = desc.shape.slice(),
            .byte_size = tensorBytes(desc.*),
            .layout = if (desc.dtype == .packed_quant) .codec_row_major else .row_major,
            .codec_id = if (desc.dtype == .packed_quant) desc.codec_id else null,
        };
    }
    return tensors;
}

const backends = [_]v2.runtime.Backend{ .metal, .vulkan, .cpu };
const Placement = struct {
    graph_id: u64,
    device: caps.HardwareFingerprint,
    estimated_step_us: f64,
};

fn runtimeBackend(backend: caps.BackendKind) !v2.runtime.Backend {
    return switch (backend) {
        .metal => .metal,
        .vulkan => .vulkan,
        .cpu => .cpu,
        else => error.UnsupportedBackend,
    };
}

fn probe() !*Payload {
    var devices: std.ArrayList(caps.DeviceCaps) = .empty;
    defer devices.deinit(a);
    var host_bw: caps.Tracked(f64) = .init(0, .pinned);
    for (backends) |backend| {
        const dev = v2.runtime.openDevice(a, backend) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => if (backend == .cpu) return err else continue,
        };
        defer dev.deinit();
        const device = dev.queryCaps() catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => if (backend == .cpu) return err else continue,
        };
        try devices.append(a, device);
        if (backend == .cpu) host_bw = device.dram_bw_gbs;
    }
    // These are standalone HALs, not yet graph compilation targets. Don't
    // fabricate a MachineTopology link from a driver peer-access predicate:
    // it supplies neither bandwidth nor latency, nor DMA-BUF interoperability.
    try addDriverDevices(cuda, &devices);
    try addDriverDevices(hip, &devices);
    return makeReport(@as(caps.MachineTopology, .{
        .devices = devices.items,
        .links = &.{},
        .host_ram_bytes = try v2.host.hostRamBytes(),
        .host_ram_bw_gbs = host_bw,
        .nvme_read_bw_gbs = .init(0, .pinned),
        .cpu_cores = try v2.host.cpuCores(),
        .cpu_simd_bits = try v2.host.cpuSimdBits(),
    }));
}

fn addDriverDevices(comptime driver: type, devices: *std.ArrayList(caps.DeviceCaps)) !void {
    if (comptime !cuda.supported) return; // CUDA and HIP share the same host loader boundary.
    const count = driver.deviceCount() catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return,
    };
    for (0..count) |ordinal| {
        const info = driver.deviceInfo(@intCast(ordinal)) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => continue,
        };
        try devices.append(a, info.capabilities);
    }
}

fn parseReport(comptime T: type, payload: *const Payload) !std.json.Parsed(T) {
    if (payload.version != report_version) return error.UnsupportedVersion;
    const bytes = try payloadBytes(payload);
    return std.json.parseFromSlice(T, a, bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidArgument,
    };
}

fn choosePlacement(graph: *const WireGraph, topology: caps.MachineTopology) !Placement {
    if (topology.devices.len == 0 or topology.host_ram_bytes.value == 0) return error.InvalidArgument;
    try graph.checkExecutable();
    var best: ?Placement = null;
    for (topology.devices) |device| {
        _ = runtimeBackend(device.fingerprint.backend) catch continue;
        if (device.compute_units.value == 0 or device.warp_size.value == 0 or
            device.max_workgroup_threads.value == 0) return error.InvalidArgument;
        var program = v2.compiler.compile(a, &graph.graph, device, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => continue,
        };
        defer program.deinit();
        if (program.placement.host_ram_used_bytes > topology.host_ram_bytes.value) continue;
        const us = program.placement.estimated_step_us;
        if (best == null or us < best.?.estimated_step_us) best = .{
            .graph_id = graph.id,
            .device = device.fingerprint,
            .estimated_step_us = us,
        };
    }
    return best orelse error.UnsupportedGraph;
}

fn executionSignature(program: *const v2.compiler.Program, ids: []const ir.ValueId) ![]Binding {
    const bindings = try a.alloc(Binding, ids.len);
    errdefer a.free(bindings);
    for (bindings, ids) |*binding, id| {
        const rewritten_id = program.rewritten.value_map[id];
        if (rewritten_id == ir.invalid_id) return error.InvalidGraph;
        binding.* = .{ .id = id, .size = std.math.cast(usize, program.bytes[rewritten_id]) orelse return error.UnsupportedShape };
    }
    return bindings;
}

fn compileOn(source: *const v2.source.Source, backend: v2.runtime.Backend, fingerprint: ?caps.HardwareFingerprint) !*Graph {
    const dev = try v2.runtime.openDevice(a, backend);
    errdefer dev.deinit();
    const device = try dev.queryCaps();
    if (fingerprint) |expected| if (!std.meta.eql(device.fingerprint, expected)) return error.DeviceMismatch;
    const result = try a.create(Result);
    errdefer a.destroy(result);
    result.* = .{ .value = .{ .graph = .{
        .device = dev,
        .program = undefined,
        .session = undefined,
        .inputs = undefined,
        .outputs = undefined,
    } } };
    const compiled = &result.value.graph;
    compiled.program = try v2.compiler.compile(a, &source.graph, device, .{});
    errdefer compiled.program.deinit();
    compiled.inputs = try executionSignature(&compiled.program, source.graph.graph_inputs.items);
    errdefer a.free(compiled.inputs);
    compiled.outputs = try executionSignature(&compiled.program, source.graph.graph_outputs.items);
    errdefer a.free(compiled.outputs);
    compiled.session = try v2.runtime.Session.init(a, dev, &compiled.program, source, .{ .budget_s = 0 });
    result.publish();
    return @ptrCast(result);
}

fn compile(wire: *const WireGraph, placement: ?*const Payload) !*Graph {
    const bindings = try wire.makeBindings();
    defer a.free(bindings);
    var source: v2.source.Source = .{
        .arena = .init(a),
        .graph = wire.graph, // borrowed; do not call Source.deinit
        .format = .zgraph,
        .bindings = bindings,
    };
    defer source.arena.deinit();
    if (placement) |payload| {
        const parsed = try parseReport(Placement, payload);
        defer parsed.deinit();
        const plan = parsed.value;
        if (plan.graph_id != wire.id or !std.math.isFinite(plan.estimated_step_us) or plan.estimated_step_us < 0)
            return error.InvalidArgument;
        return compileOn(&source, try runtimeBackend(plan.device.backend), plan.device);
    }
    var failure: anyerror = error.BackendUnavailable;
    for (backends) |backend| {
        return compileOn(&source, backend, null) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                failure = err;
                continue;
            },
        };
    }
    return failure;
}

fn intersects(p: ?*const anyopaque, n: usize, q: ?*const anyopaque, m: usize) bool {
    if (n == 0 or m == 0) return false;
    const start = @intFromPtr(p.?);
    const other = @intFromPtr(q.?);
    return start < other + m and other < start + n;
}

fn binds(comptime T: type, array: ?[*]const T, count: usize, expected: []const Binding) ![]const T {
    if (count != expected.len) return error.InvalidArgument;
    if (count == 0) return &.{};
    const ptr = array orelse return error.InvalidArgument;
    const bytes = std.math.mul(usize, count, @sizeOf(T)) catch return error.InvalidArgument;
    if (!validSpan(@ptrCast(ptr), bytes)) return error.InvalidArgument;
    for (ptr[0..count], expected) |buffer, tensor| {
        if (buffer.size != tensor.size or !validSpan(buffer.data, buffer.size)) return error.InvalidArgument;
    }
    return ptr[0..count];
}

fn execute(graph: *Compiled, inputs: []const Input, outputs: []const Output) !void {
    // Validate the entire invocation before uploading anything. Overlap with
    // output descriptors themselves would also corrupt subsequent readbacks.
    for (outputs, 0..) |out, i| {
        if (intersects(out.data, out.size, @ptrCast(outputs.ptr), std.mem.sliceAsBytes(outputs).len)) return error.InvalidArgument;
        for (inputs) |in| if (intersects(out.data, out.size, in.data, in.size)) return error.InvalidArgument;
        for (outputs[0..i]) |other| if (intersects(out.data, out.size, other.data, other.size)) return error.InvalidArgument;
    }
    for (inputs, graph.inputs) |in, binding| {
        const bytes = if (in.size == 0) &.{} else @as([*]const u8, @ptrCast(in.data.?))[0..in.size];
        try graph.session.upload(binding.id, bytes);
    }
    _ = try graph.session.step();
    for (outputs, graph.outputs) |out, binding| {
        const bytes: []u8 = if (out.size == 0) &.{} else @as([*]u8, @ptrCast(out.data.?))[0..out.size];
        try graph.session.download(binding.id, bytes);
    }
}

fn status(err: anyerror) Status {
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.InvalidArgument,
        error.InvalidGraph,
        error.InvalidEncoding,
        error.TruncatedGraph,
        error.TrailingData,
        error.Cycle,
        error.InvalidArity,
        error.InvalidStorageSize,
        error.ShapeMismatch,
        => .invalid_argument,
        error.UnsupportedVersion,
        error.UnsupportedBackend,
        error.BackendUnavailable,
        error.UnsupportedGraph,
        error.UnsupportedShape,
        error.UnsupportedType,
        error.UnsupportedState,
        error.UnsupportedKernel,
        error.UnsupportedEpilogue,
        error.UnsupportedOutputType,
        error.UnsupportedCodec,
        error.UnsupportedCast,
        error.UnsupportedConvolution,
        error.UnsupportedMatmul,
        error.UnsupportedAttention,
        error.UnsupportedView,
        error.UnsupportedBroadcast,
        error.UnsupportedTopK,
        error.UnsupportedIndices,
        error.UnsupportedStateOutput,
        error.MissingWeightBinding,
        error.Infeasible,
        error.DeviceMismatch,
        => .unsupported,
        else => .backend_error,
    };
}

pub export fn zord_probe(version: u32, out: ?*?*Payload) callconv(.c) Status {
    if (out) |ptr| ptr.* = null;
    if (version != abi_version) return .abi_mismatch;
    const result = out orelse return .invalid_argument;
    result.* = probe() catch |err| return status(err);
    return .ok;
}

pub export fn zord_inspect(version: u32, graph_ir: ?*const Payload, out: ?*?*Payload) callconv(.c) Status {
    if (out) |ptr| ptr.* = null;
    if (version != abi_version) return .abi_mismatch;
    const result = out orelse return .invalid_argument;
    var wire = WireGraph.load(graph_ir orelse return .invalid_argument) catch |err| return status(err);
    defer wire.deinit();
    const inputs = signature(&wire.graph, wire.graph.graph_inputs.items) catch |err| return status(err);
    defer a.free(inputs);
    const outputs = signature(&wire.graph, wire.graph.graph_outputs.items) catch |err| return status(err);
    defer a.free(outputs);
    result.* = makeReport(.{ .inputs = inputs, .outputs = outputs }) catch |err| return status(err);
    return .ok;
}

pub export fn zord_plan_placement(version: u32, graph_ir: ?*const Payload, topology: ?*const Payload, out: ?*?*Payload) callconv(.c) Status {
    if (out) |ptr| ptr.* = null;
    if (version != abi_version) return .abi_mismatch;
    const result = out orelse return .invalid_argument;
    var wire = WireGraph.load(graph_ir orelse return .invalid_argument) catch |err| return status(err);
    defer wire.deinit();
    const parsed = parseReport(caps.MachineTopology, topology orelse return .invalid_argument) catch |err| return status(err);
    defer parsed.deinit();
    const placement = choosePlacement(&wire, parsed.value) catch |err| return status(err);
    result.* = makeReport(placement) catch |err| return status(err);
    return .ok;
}

pub export fn zord_compile_graph(version: u32, graph_ir: ?*const Payload, placement: ?*const Payload, out: ?*?*Graph) callconv(.c) Status {
    if (out) |ptr| ptr.* = null;
    if (version != abi_version) return .abi_mismatch;
    const result = out orelse return .invalid_argument;
    var wire = WireGraph.load(graph_ir orelse return .invalid_argument) catch |err| return status(err);
    defer wire.deinit();
    result.* = compile(&wire, placement) catch |err| return status(err);
    return .ok;
}

pub export fn zord_execute(version: u32, handle: ?*Graph, inputs: ?[*]const Input, input_count: usize, outputs: ?[*]const Output, output_count: usize) callconv(.c) Status {
    if (version != abi_version) return .abi_mismatch;
    const entry = acquireGraph(handle orelse return .invalid_argument) orelse return .invalid_argument;
    defer releaseGraph(entry);
    const graph = &entry.value.graph;
    const ins = binds(Input, inputs, input_count, graph.inputs) catch |err| return status(err);
    const outs = binds(Output, outputs, output_count, graph.outputs) catch |err| return status(err);
    execute(graph, ins, outs) catch |err| return status(err);
    return .ok;
}

pub export fn zord_free(result: ?*anyopaque) callconv(.c) void {
    const target = result orelse return;
    lockResults();
    var link = &results;
    while (link.*) |entry| : (link = &entry.next) {
        if (entry.address() != target) continue;
        link.* = entry.next;
        if (entry.value == .graph and entry.value.graph.busy) {
            entry.value.graph.released = true;
            results_lock.unlock();
            return;
        }
        results_lock.unlock();
        entry.destroy();
        return;
    }
    results_lock.unlock();
}
