//! Single-device graph sessions. All bindings and dispatches are prepared once;
//! each step updates only the caller's inputs and submits a single batch.
const std = @import("std");
const hal = @import("hal/device.zig");
const ir = @import("core/ir.zig");
const schedule = @import("core/schedule.zig");
const verdict = @import("core/verdict_cache.zig");
const host = @import("pal/host_os.zig");
const pal = @import("pal/pal.zig");
const compiler = @import("v2_compiler.zig");
const model = @import("v2_source.zig");
const tune = @import("v2_tune.zig");

pub const Backend = enum { auto, metal, vulkan, cpu };

pub fn openDevice(a: std.mem.Allocator, backend: Backend) !hal.Device {
    if (backend == .auto or backend == .metal) {
        if (@import("hal/metal.zig").init(a, host.clock)) |dev| return dev else |err| {
            if (backend == .metal or err != error.BackendUnavailable) return err;
        }
    }
    if (backend == .auto or backend == .vulkan) {
        if (@import("hal/vulkan.zig").init(a, host.clock)) |dev| return dev else |err| {
            if (backend == .vulkan or err != error.BackendUnavailable) return err;
        }
    }
    return @import("hal/cpu.zig").init(a, host.clock);
}

pub const Options = struct {
    cache: ?*verdict.VerdictCache = null,
    budget_s: u32 = 120,
};

const Address = struct { id: hal.BufferId = 0, offset: u64 = 0 };
const Args = struct {
    ids: [compiler.max_bindings]hal.BufferId = undefined,
    offsets: [compiler.max_bindings]u64 = undefined,
};

const KeyContext = struct {
    pub fn hash(_: @This(), key: schedule.ShapeKey) u64 {
        return key.hash();
    }
    pub fn eql(_: @This(), lhs: schedule.ShapeKey, rhs: schedule.ShapeKey) bool {
        return lhs.eql(rhs);
    }
};

pub const Session = struct {
    const A = std.mem.Allocator;
    allocator: A,
    dev: hal.Device,
    program: *const compiler.Program,
    owned_buffers: std.ArrayList(hal.BufferId) = .empty,
    kernels: std.ArrayList(tune.Compiled) = .empty,
    addresses: []Address,
    args: []Args,
    dispatches: []hal.DispatchDesc,
    present: []bool,
    position_inputs: []bool,
    dispatch_count: usize = 0,
    next_position: u64 = 0,
    successful_step: bool = false,
    token: ?ir.ValueId = null,
    vocab: u32 = 0,
    tuning: tune.Stats = .{},

    /// The caller retains the device and program until session deinit. Source
    /// payloads are copied exactly once; the source itself need not outlive init.
    pub fn init(a: A, dev: hal.Device, program: *const compiler.Program, source: *const model.Source, options: Options) !Session {
        if (!std.meta.eql((try dev.queryCaps()).fingerprint, program.fingerprint)) return error.DeviceMismatch;
        if (source.graph.values.items.len != program.rewritten.value_map.len or source.bindings.len != program.rewritten.value_map.len) return error.BindingTableMismatch;
        const g = &program.rewritten.graph;
        const addresses = try a.alloc(Address, g.values.items.len);
        errdefer a.free(addresses);
        @memset(addresses, .{});
        const args = try a.alloc(Args, g.nodes.items.len);
        errdefer a.free(args);
        const dispatches = try a.alloc(hal.DispatchDesc, g.nodes.items.len);
        errdefer a.free(dispatches);
        const present = try a.alloc(bool, g.values.items.len);
        errdefer a.free(present);
        @memset(present, false);
        const position_inputs = try a.alloc(bool, g.values.items.len);
        errdefer a.free(position_inputs);
        @memset(position_inputs, false);
        var self: Session = .{ .allocator = a, .dev = dev, .program = program, .addresses = addresses, .args = args, .dispatches = dispatches, .present = present, .position_inputs = position_inputs };
        errdefer self.destroyDeviceObjects();
        if (source.decode) |d| {
            const tok = try self.translate(d.token);
            const pos = try self.translate(d.position);
            const logits = try self.translate(d.logits);
            if (tok == pos or d.vocab == 0 or program.bytes[tok] != 4 or program.bytes[pos] != 4 or program.bytes[logits] != 4 * @as(u64, d.vocab) or
                g.values.items[tok].dtype != .u32 or g.values.items[pos].dtype != .u32 or g.values.items[logits].dtype != .f32 or
                std.mem.findScalar(ir.ValueId, g.graph_inputs.items, tok) == null or std.mem.findScalar(ir.ValueId, g.graph_inputs.items, pos) == null or
                std.mem.findScalar(ir.ValueId, g.graph_outputs.items, logits) == null) return error.InvalidDecodeBindings;
            self.token = tok;
            self.vocab = d.vocab;
        }
        try self.bindValues(source);
        var tuner = tune.Tuner.init(a, dev, program.device_caps, options.cache, options.budget_s);
        try self.makeBatch(&tuner);
        self.tuning = tuner.stats;
        return self;
    }

    pub fn deinit(self: *Session) void {
        self.destroyDeviceObjects();
        self.allocator.free(self.position_inputs);
        self.allocator.free(self.present);
        self.allocator.free(self.dispatches);
        self.allocator.free(self.args);
        self.allocator.free(self.addresses);
        self.* = undefined;
    }

    fn destroyDeviceObjects(self: *Session) void {
        for (self.kernels.items) |k| self.dev.destroyKernel(k.id);
        for (self.owned_buffers.items) |id| self.dev.freeBuffer(id);
        self.kernels.deinit(self.allocator);
        self.owned_buffers.deinit(self.allocator);
    }

    fn allocBuffer(self: *Session, bytes: u64, usage: hal.MemoryUsage) !hal.BufferId {
        try self.owned_buffers.ensureUnusedCapacity(self.allocator, 1);
        const padded = try std.math.add(u64, bytes, 3);
        const id = try self.dev.allocBuffer(@max(@as(u64, 4), padded & ~@as(u64, 3)), usage);
        self.owned_buffers.appendAssumeCapacity(id);
        return id;
    }

    fn bindValues(self: *Session, source: *const model.Source) !void {
        const a = self.allocator;
        const device = self.dev;
        const p = self.program;
        const g = &p.rewritten.graph;
        const scratch = try self.allocBuffer(p.scratch.arena.bytes, .host_shared);
        var states: std.AutoHashMapUnmanaged(u32, Address) = .empty;
        defer states.deinit(a);
        for (g.values.items, p.bytes, p.state_slots) |v, bytes, slot| {
            if (slot) |s| {
                const entry = try states.getOrPut(a, s);
                if (!entry.found_existing) entry.value_ptr.* = .{ .id = try self.allocBuffer(bytes, .device_local) };
                self.addresses[v.id] = entry.value_ptr.*;
            } else if (p.scratch.range(v.id)) |range| {
                self.addresses[v.id] = .{ .id = scratch, .offset = range.offset };
            } else if (bytes != 0) {
                self.addresses[v.id] = .{ .id = try self.allocBuffer(bytes, if (v.kind == .input) .host_shared else .device_local) };
            }
        }
        const platform = host.platform();
        const files = try a.alloc(?pal.FileHandle, source.paths.len);
        defer a.free(files);
        @memset(files, null);
        defer for (files) |file| if (file) |f| platform.io.close(f);
        const chunk = try a.alloc(u8, 8 * 1024 * 1024);
        defer a.free(chunk);
        for (source.bindings, p.rewritten.value_map) |binding, id| {
            if (id == ir.invalid_id) continue;
            const desc = g.values.items[id];
            switch (binding) {
                .none => {
                    if (desc.kind == .weight or desc.kind == .constant) return error.MissingWeightBinding;
                },
                .inline_bytes => |data| {
                    if ((desc.kind != .weight and desc.kind != .constant) or data.len != p.bytes[id]) return error.BindingSizeMismatch;
                    try self.uploadBinding(id, data);
                },
                .file_range => |r| {
                    if ((desc.kind != .weight and desc.kind != .constant) or r.shard >= files.len or r.bytes != p.bytes[id]) return error.BindingSizeMismatch;
                    if (files[r.shard] == null) files[r.shard] = try platform.io.openRead(source.paths[r.shard]);
                    const file = files[r.shard].?;
                    const length = try platform.io.fileSize(file);
                    if (r.offset > length or r.bytes > length - r.offset) return error.TruncatedWeight;
                    var read: u64 = 0;
                    const address = self.addresses[id];
                    while (read < r.bytes) {
                        const n: usize = @intCast(@min(chunk.len, r.bytes - read));
                        try platform.io.preadAll(file, r.offset + read, chunk[0..n]);
                        try device.upload(address.id, address.offset + read, chunk[0..n]);
                        read += n;
                    }
                    try self.padWeight(id);
                },
            }
        }
    }

    fn uploadBinding(self: *Session, id: ir.ValueId, data: []const u8) !void {
        const address = self.addresses[id];
        try self.dev.upload(address.id, address.offset, data);
        try self.padWeight(id);
    }

    fn padWeight(self: *Session, id: ir.ValueId) !void {
        const bytes = self.program.bytes[id];
        const tail = (4 - (bytes & 3)) & 3;
        if (tail == 0) return;
        const address = self.addresses[id];
        const zeros: [3]u8 = @splat(0);
        try self.dev.upload(address.id, address.offset + bytes, zeros[0..tail]);
    }

    fn makeBatch(self: *Session, tuner: *tune.Tuner) !void {
        const a = self.allocator;
        const p = self.program;
        const g = &p.rewritten.graph;
        var compiled: std.HashMapUnmanaged(schedule.ShapeKey, usize, KeyContext, 80) = .empty;
        defer compiled.deinit(a);
        // Reserve stable storage for CPU push descriptors that borrow specs.
        try self.kernels.ensureTotalCapacity(a, p.kernels.len);
        const seen = try a.alloc(usize, p.kernels.len);
        defer a.free(seen);
        @memset(seen, 0);
        const dummy = try self.allocBuffer(4, .host_shared);
        var epoch: usize = 1;
        var fenced = false;
        for (p.scratch.steps) |s| {
            const n = g.nodes.items[s.node];
            const kernel = p.kernels[s.node] orelse {
                if (n.op == .barrier_sync) fenced = true;
                // A zero-dispatch alias must propagate the newest dependency in
                // its transitive prefix to downstream real commands.
                for (s.wait_for) |prior| seen[s.node] = @max(seen[s.node], seen[prior]);
                continue;
            };
            if (n.op == .state_write) {
                const pos = n.inputs[2];
                if (g.values.items[pos].kind != .input or std.mem.findScalar(ir.ValueId, g.graph_inputs.items, pos) == null) return error.UnsupportedStatePosition;
                self.position_inputs[pos] = true;
            }
            const entry = try compiled.getOrPut(a, kernel.key);
            if (!entry.found_existing) {
                const item = tuner.compile(kernel.spec, kernel.key) catch |err| {
                    std.log.err("cannot compile kernel for IR node {d} ({s}): {s}", .{ n.id, @tagName(n.op), @errorName(err) });
                    return err;
                };
                entry.value_ptr.* = self.kernels.items.len;
                self.kernels.appendAssumeCapacity(item);
            }
            const object = &self.kernels.items[entry.value_ptr.*];
            const i = self.dispatch_count;
            const arg = &self.args[i];
            const required = try tune.cpuBindingBytes(object.spec);
            for (required, 0..) |bytes, slot| {
                if (bytes == 0) continue;
                if (slot >= kernel.count) return error.MissingBufferBinding;
                const value = kernel.slots[slot];
                if (value == ir.invalid_id or p.bytes[value] < bytes) return error.BindingSizeMismatch;
            }
            for (kernel.slots[0..kernel.count], 0..) |value, slot| {
                const address = if (value == ir.invalid_id) Address{ .id = dummy } else self.addresses[value];
                if (address.id == 0) return error.MissingBufferBinding;
                arg.ids[slot] = address.id;
                arg.offsets[slot] = address.offset;
            }
            var barrier = fenced or i == 0; // the first command also orders prior-batch writes
            for (s.wait_for) |prior| barrier = barrier or seen[prior] >= epoch;
            if (barrier) epoch = i + 1;
            fenced = false;
            seen[s.node] = i + 1;
            self.dispatches[i] = .{
                .kernel = object.id,
                .buffers = arg.ids[0..kernel.count],
                .offsets = arg.offsets[0..kernel.count],
                .launch = object.launch,
                .barrier_before = barrier,
                .push_constants = if (self.dev.kind() == .cpu) std.mem.asBytes(&object.spec) else &.{},
            };
            self.dispatch_count += 1;
        }
    }

    fn translate(self: *const Session, original: ir.ValueId) !ir.ValueId {
        const map = self.program.rewritten.value_map;
        if (original >= map.len or map[original] == ir.invalid_id) return error.InvalidValue;
        return map[original];
    }

    pub fn upload(self: *Session, original: ir.ValueId, bytes: []const u8) !void {
        const id = try self.translate(original);
        if (std.mem.findScalar(ir.ValueId, self.program.rewritten.graph.graph_inputs.items, id) == null) return error.NotGraphInput;
        if (bytes.len != self.program.bytes[id]) return error.InputSizeMismatch;
        if (self.token == id and std.mem.readInt(u32, bytes[0..4], .little) >= self.vocab) return error.TokenOutOfRange;
        if (self.position_inputs[id] and std.mem.readInt(u32, bytes[0..4], .little) != self.next_position) return error.NonSequentialPosition;
        const address = self.addresses[id];
        try self.dev.upload(address.id, address.offset, bytes);
        self.present[id] = true;
    }

    pub fn download(self: *const Session, original: ir.ValueId, dst: []u8) !void {
        const id = try self.translate(original);
        if (!self.successful_step) return error.NoResult;
        if (std.mem.findScalar(ir.ValueId, self.program.rewritten.graph.graph_outputs.items, id) == null) return error.NotGraphOutput;
        if (dst.len != self.program.bytes[id]) return error.OutputSizeMismatch;
        const address = self.addresses[id];
        try self.dev.download(address.id, address.offset, dst);
    }

    pub fn step(self: *Session) !hal.SubmitTiming {
        for (self.program.rewritten.graph.graph_inputs.items) |id| if (!self.present[id]) return error.MissingInput;
        self.successful_step = false;
        const timing = try self.dev.submitBatch(self.dispatches[0..self.dispatch_count]);
        self.successful_step = true;
        self.next_position += 1;
        for (self.position_inputs, self.present) |is_position, *present| {
            if (is_position) present.* = false;
        }
        return timing;
    }

    /// Logical reset: subsequent writes reinitialize the visible prefix before
    /// attention can read it. No device reallocation or buffer clear is needed.
    pub fn reset(self: *Session) void {
        self.next_position = 0;
        self.successful_step = false;
        @memset(self.present, false);
    }
};
