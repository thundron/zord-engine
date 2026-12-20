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
const msl = @import("core/codegen/msl.zig");
const spirv = @import("core/codegen/spirv.zig");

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

pub const SequenceInputs = struct { token: ir.ValueId, position: ?ir.ValueId, logits: ir.ValueId, vocab: u32 };

pub const max_prefill_chunk = 128;

pub const Options = struct {
    sequence_inputs: ?SequenceInputs = null,
    cache: ?*verdict.VerdictCache = null,
    budget_s: u32 = 120,
    /// Append a device-side greedy reduction to a decode graph. The original
    /// logits remain downloadable; callers needing only the ID can read 4 bytes.
    greedy: bool = false,
    /// Layer-major prefix tile: zero selects the automatic policy; one
    /// forces streaming; 2–128 requests an explicit tile. The final prompt
    /// token always computes the normal outputs.
    prefill_chunk: u8 = 0,
    /// Expected prefix length for the automatic policy, if already known.
    /// Large slabs amortize their wider auxiliary kernels over long prompts.
    prefill_rows_hint: usize = 0,
    /// Allow a separate workgroup-parallel attention plan for decode replay.
    split_decode: bool = true,
};

const Address = struct {
    id: hal.BufferId = 0,
    offset: u64 = 0,
    stride: u64 = 0,

    fn at(self: Address, row: u32) u64 {
        return self.offset + self.stride * row;
    }
};
const Args = struct {
    ids: [compiler.max_bindings]hal.BufferId = undefined,
    offsets: [compiler.max_bindings]u64 = undefined,
};

const Prefill = struct {
    args: []Args,
    dispatches: []hal.DispatchDesc,
    used: usize = 0,
    prepared: ?hal.GraphId = null,
    kernels: std.ArrayList(hal.KernelId) = .empty,

    fn deinit(self: *Prefill, a: std.mem.Allocator, dev: hal.Device) void {
        if (self.prepared) |id| dev.destroyPrepared(id);
        for (self.kernels.items) |id| dev.destroyKernel(id);
        self.kernels.deinit(a);
        a.free(self.dispatches);
        a.free(self.args);
    }
};

// Keep rounds at the algebra boundaries of the unfused graph. Only the
// reduction tree differs; fp32 data/weights and dynamic constants are retained.
const weighted_rms_msl =
    \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
    \\    device const float* gain [[buffer(2)]], device const float* inv_width [[buffer(3)]],
    \\    device const float* eps [[buffer(4)]] RMS_ARGUMENT, uint t [[thread_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    \\    #pragma clang fp contract(off)
    \\    threadgroup float parts[4];
    \\    float sum = 0.0f;
    \\    for (uint i = t; i < COUNT; i += 128u) sum += x[i] * x[i];
    \\    sum = simd_sum(sum);
    \\    if (lane == 0) parts[sg] = sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float total = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    \\    float scale = rsqrt(total * inv_width[0] + eps[0]);
    \\    for (uint i = t; i < COUNT; i += 128u) out[i] = RMS_OUTPUT((x[i] * scale) * gain[i]);
    \\}
;

const gathered_rotation_msl =
    \\kernel void zord_kernel(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
    \\    device const float* cosines [[buffer(2)]], device const float* sines [[buffer(3)]],
    \\    device const uint* indices [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    \\    #pragma clang fp contract(off)
    \\    if (i >= COUNT) return;
    \\    uint col = i % WIDTH, j = indices[col];
    \\    float other = j < WIDTH ? x[i - col + j] : 0.0f;
    \\    out[i] = x[i] * cosines[col] + other * sines[col];
    \\}
;

const KeyContext = struct {
    pub fn hash(_: @This(), key: schedule.ShapeKey) u64 {
        return key.hash();
    }
    pub fn eql(_: @This(), lhs: schedule.ShapeKey, rhs: schedule.ShapeKey) bool {
        return lhs.eql(rhs);
    }
};

fn padBindingSizes(sizes: [8]usize) [compiler.max_bindings]usize {
    return sizes ++ @as([compiler.max_bindings - 8]usize, @splat(0));
}

const Compiled = struct {
    id: hal.KernelId,
    launch: hal.LaunchConfig,
    spec: union(enum) { legacy: msl.KernelSpec, codegen: msl.CodegenSpec, factorized_scan: tune.FactorizedScan, extra: tune.Extra, fused_dag: *const msl.fused_dag.Dag },

    fn legacy(item: tune.Compiled) Compiled {
        return .{ .id = item.id, .launch = item.launch, .spec = .{ .legacy = item.spec } };
    }

    fn codegen(item: tune.CodegenCompiled) Compiled {
        return .{ .id = item.id, .launch = item.launch, .spec = .{ .codegen = item.spec } };
    }

    fn cpuPush(self: *const Compiled) []const u8 {
        return switch (self.spec) {
            inline else => |*spec| std.mem.asBytes(spec),
        };
    }

    fn bindingBytes(self: *const Compiled) ![compiler.max_bindings]usize {
        return switch (self.spec) {
            .legacy => |spec| padBindingSizes((try tune.cpuBindingBytes(spec))[0..8].*),
            .codegen => |spec| padBindingSizes(try tune.codegenBindingBytes(spec)),
            .factorized_scan => |spec| padBindingSizes(try spec.bindingBytes()),
            .extra => |spec| padBindingSizes(try spec.bindingBytes()),
            .fused_dag => |plan| (try plan.layout()).sizes,
        };
    }
};

const DeviceGather = struct {
    kernel: hal.KernelId,
    args: []Args,
    dispatches: []hal.DispatchDesc,
    output_stride: u64,

    fn deinit(self: DeviceGather, a: std.mem.Allocator, dev: hal.Device) void {
        dev.destroyKernel(self.kernel);
        a.free(self.dispatches);
        a.free(self.args);
    }
};

const MappedGather = struct {
    plan: compiler.Kernel.MappedGather,
    region: pal.MappedRegion,
    payload: []const u8,
    tokens: ir.ValueId,
    output: ir.ValueId,
    multipliers: []i64,
    offsets: []i64,
    moduli: []i64,
    pad: u32,
    input: []u32,
    history: []u32,
    decoded: []f32,

    fn deinit(self: MappedGather, a: std.mem.Allocator) void {
        a.free(self.multipliers);
        a.free(self.offsets);
        a.free(self.moduli);
        a.free(self.input);
        a.free(self.history);
        a.free(self.decoded);
        self.region.deinit();
    }

    fn apply(self: *MappedGather, session: *Session) !void {
        if (session.next_position == 0 or !session.incremental) @memset(self.history, self.pad);
        const width = self.plan.width;
        const heads_per_order = self.plan.heads / (self.plan.order - 1);
        const bytes = compiler.hpleCodeBytes(self.plan.codec).?;
        const row_bytes = (width / 128) * (bytes + 2);
        for (self.input, 0..) |token, t| {
            var mixed = @as(i64, token) *% self.multipliers[0];
            var terminated = false;
            for (self.history, 1..) |previous, lag| {
                terminated = terminated or previous == self.pad;
                mixed ^= @as(i64, if (terminated) self.pad else previous) *% self.multipliers[lag];
                const first = (lag - 1) * heads_per_order;
                for (first..first + heads_per_order) |head| {
                    const index: usize = @intCast(@mod(mixed, self.moduli[head]) + self.offsets[head]);
                    const row = self.payload[index * row_bytes ..][0..row_bytes];
                    const out = self.decoded[(t * self.plan.heads + head) * width ..][0..width];
                    decodeHpleRow(self.plan.codec, bytes, row, out);
                }
            }
            @memmove(self.history[1..], self.history[0 .. self.history.len - 1]);
            self.history[0] = token;
        }
        const out = session.addresses[self.output];
        try session.dev.upload(out.id, out.offset, std.mem.sliceAsBytes(self.decoded));
    }
};

fn decodeHpleRow(codec: msl.CodecId, code_bytes: usize, row: []const u8, out: []f32) void {
    const signs = msl.HpleLookup.signs;
    const centroids = msl.HpleLookup.centroids(codec);
    const n = out.len / 128;
    for (0..n) |block| {
        const codes = row[block * code_bytes ..][0..code_bytes];
        const scale: f16 = @bitCast(std.mem.readInt(u16, row[n * code_bytes + 2 * block ..][0..2], .little));
        const values = out[block * 128 ..][0..128];
        for (values, 0..) |*val, i| {
            const code = switch (codec) {
                .hple_2b => (codes[i / 4] >> @as(u3, @intCast((i % 4) * 2))) & 3,
                .hple_2_5b => (@min(codes[i / 3], 215) / @as(u8, switch (i % 3) {
                    0 => 1,
                    1 => 6,
                    else => 36,
                })) % 6,
                .hple_3b => (std.mem.readInt(u24, codes[(i / 8) * 3 ..][0..3], .little) >> @as(u5, @intCast((i % 8) * 3))) & 7,
                .hple_4b => (codes[i / 2] >> @as(u3, @intCast((i % 2) * 4))) & 15,
                else => unreachable,
            };
            val.* = centroids[code];
        }
        var span: usize = 1;
        while (span < 128) : (span *= 2) {
            var base: usize = 0;
            while (base < 128) : (base += 2 * span) for (base..base + span) |i| {
                const x = values[i];
                const y = values[i + span];
                values[i] = x + y;
                values[i + span] = x - y;
            };
        }
        for (values, 0..) |*val, i| {
            const sign: f32 = if (signs & (@as(u128, 1) << @as(u7, @intCast(i))) != 0) 1 else -1;
            val.* = (val.* * (1 / @sqrt(@as(f32, 128))) * sign) * @as(f32, scale);
        }
    }
}

pub const Session = struct {
    const A = std.mem.Allocator;
    allocator: A,
    dev: hal.Device,
    program: *const compiler.Program,
    owned_buffers: std.ArrayList(hal.BufferId) = .empty,
    fixed_states: std.ArrayList(struct { id: hal.BufferId, bytes: u64 }) = .empty,
    kernels: std.ArrayList(Compiled) = .empty,
    split_kernels: std.ArrayList(hal.KernelId) = .empty,
    mapped_gathers: std.ArrayList(MappedGather) = .empty,
    device_gathers: std.ArrayList(DeviceGather) = .empty,
    addresses: []Address,
    args: []Args,
    dispatches: []hal.DispatchDesc,
    present: []bool,
    position_inputs: []bool,
    dispatch_count: usize = 0,
    split_dispatch_count: usize = 0,
    prepared: ?hal.GraphId = null,
    greedy_output: ?hal.BufferId = null,
    prefill_plan: ?Prefill = null,
    prefill_tail: ?struct { rows: u8, plan: Prefill } = null,
    stream_prefill: ?struct { dispatches: []hal.DispatchDesc, prepared: ?hal.GraphId } = null,
    prefill_chunk: u8 = 0,
    prefill_granularity: u8 = 1,
    lazy_prefill: bool = false,
    position: ?ir.ValueId = null,
    next_position: u64 = 0,
    successful_step: bool = false,
    clear_fixed_state: bool = true,
    incremental: bool = false,
    failed_step: bool = false,
    token: ?ir.ValueId = null,
    vocab: u32 = 0,
    tuning: tune.Stats = .{},

    /// The caller retains the device and program until session deinit. Source
    /// payloads are copied exactly once; the source itself need not outlive init.
    pub fn init(a: A, dev: hal.Device, program: *const compiler.Program, source: *const model.Source, options: Options) !Session {
        if (options.prefill_chunk > max_prefill_chunk) return error.InvalidPrefillChunk;
        if (!std.meta.eql((try dev.queryCaps()).fingerprint, program.fingerprint)) return error.DeviceMismatch;
        if (source.graph.values.items.len != program.source_value_count or source.bindings.len != program.source_value_count) return error.BindingTableMismatch;
        const g = &program.rewritten.graph;
        const addresses = try a.alloc(Address, g.values.items.len);
        errdefer a.free(addresses);
        @memset(addresses, .{});
        const command_capacity = g.nodes.items.len + @intFromBool(options.greedy);
        const args = try a.alloc(Args, command_capacity);
        errdefer a.free(args);
        const dispatches = try a.alloc(hal.DispatchDesc, command_capacity);
        errdefer a.free(dispatches);
        const present = try a.alloc(bool, g.values.items.len);
        errdefer a.free(present);
        @memset(present, false);
        const position_inputs = try a.alloc(bool, g.values.items.len);
        errdefer a.free(position_inputs);
        @memset(position_inputs, false);
        var self: Session = .{ .allocator = a, .dev = dev, .program = program, .addresses = addresses, .args = args, .dispatches = dispatches, .present = present, .position_inputs = position_inputs };
        errdefer self.destroyDeviceObjects();
        if (program.incremental != (options.sequence_inputs != null) or (program.incremental and source.decode != null)) return error.InvalidDecodeBindings;
        self.incremental = program.incremental;
        const inputs: ?SequenceInputs = options.sequence_inputs orelse if (source.decode) |d| .{ .token = d.token, .position = d.position, .logits = d.logits, .vocab = d.vocab } else null;
        if (inputs) |d| {
            const tok = try self.translate(d.token);
            const logits = try self.translate(d.logits);
            if (d.vocab == 0 or program.bytes[tok] != 4 or program.bytes[logits] != 4 * @as(u64, d.vocab) or
                g.values.items[tok].dtype != .u32 or g.values.items[logits].dtype != .f32 or
                std.mem.findScalar(ir.ValueId, g.graph_inputs.items, tok) == null or
                std.mem.findScalar(ir.ValueId, g.graph_outputs.items, logits) == null) return error.InvalidDecodeBindings;
            if (d.position) |original| {
                const pos = try self.translate(original);
                if (tok == pos or program.bytes[pos] != 4 or g.values.items[pos].dtype != .u32 or
                    std.mem.findScalar(ir.ValueId, g.graph_inputs.items, pos) == null) return error.InvalidDecodeBindings;
                self.position = pos;
                self.position_inputs[pos] = true;
            }
            self.token = tok;
            self.vocab = d.vocab;
        }
        self.prefill_chunk = if (options.prefill_chunk > 1) options.prefill_chunk else 0;
        const simple_inputs = self.token != null and g.graph_inputs.items.len == 1 + @as(usize, @intFromBool(self.position != null));
        if (self.prefill_chunk != 0 and !simple_inputs) return error.UnsupportedPrefillGraph;
        if (simple_inputs and self.incremental and (dev.kind() == .metal or dev.kind() == .vulkan)) {
            const trellis = for (program.kernels) |maybe| {
                const k = maybe orelse continue;
                const spec = k.effectiveSpec();
                if (spec == .matvec_quant and @import("core/quant_codec.zig").exl3Rate(spec.matvec_quant.codec_id) != null) break true;
            } else false;
            if (trellis) self.prefill_granularity = 8;
            if (options.prefill_chunk == 0 and program.context >= 64) {
                const stride = try compiler.bindingStride(program.scratch.arena.bytes);
                var rows: u8 = if (trellis) (if (options.prefill_rows_hint >= 256) @as(u8, 32) else 16) else if (dev.kind() == .metal) 8 else 0;
                if (rows == 32 and stride > dev.storageLimit() / rows) rows = 16;
                if (rows != 0 and stride <= dev.storageLimit() / rows) {
                    self.prefill_chunk = rows;
                    self.lazy_prefill = true;
                }
            }
        }
        try self.bindValues(source);
        if (self.prefill_chunk != 0 and self.mapped_gathers.items.len != 0) {
            if (!self.lazy_prefill) return error.UnsupportedPrefillGraph;
            self.prefill_chunk = 0;
            self.lazy_prefill = false;
        }
        var tuner = tune.Tuner.init(a, dev, program.device_caps, options.cache, options.budget_s);
        try self.makeBatch(&tuner, command_capacity);
        if (options.greedy) {
            const decode = inputs orelse return error.NotDecodeGraph;
            try self.appendGreedy(try self.translate(decode.logits), decode.vocab);
        }
        if (self.prefill_chunk != 0 and !self.lazy_prefill) self.prefill_plan = try self.makePrefill(self.prefill_chunk);
        if (self.incremental) try self.makeStreamPrefill();
        if (self.dispatch_count != 0 or self.device_gathers.items.len != 0) {
            if (self.token != null and options.split_decode) self.prepared = try self.prepareSplitDecode();
            if (self.prepared == null) self.prepared = try self.prepareBatch(self.dispatches[0..self.dispatch_count]);
        }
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
        if (self.prefill_plan) |*plan| plan.deinit(self.allocator, self.dev);
        if (self.prefill_tail) |*tail| tail.plan.deinit(self.allocator, self.dev);
        if (self.stream_prefill) |plan| {
            if (plan.prepared) |id| self.dev.destroyPrepared(id);
            self.allocator.free(plan.dispatches);
        }
        if (self.prepared) |id| self.dev.destroyPrepared(id);
        for (self.kernels.items) |k| self.dev.destroyKernel(k.id);
        for (self.split_kernels.items) |id| self.dev.destroyKernel(id);
        for (self.device_gathers.items) |gather| gather.deinit(self.allocator, self.dev);
        self.device_gathers.deinit(self.allocator);
        for (self.owned_buffers.items) |id| self.dev.freeBuffer(id);
        for (self.mapped_gathers.items) |gather| gather.deinit(self.allocator);
        self.mapped_gathers.deinit(self.allocator);
        self.kernels.deinit(self.allocator);
        self.split_kernels.deinit(self.allocator);
        self.fixed_states.deinit(self.allocator);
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
        const rows = @max(1, self.prefill_chunk);
        const scratch_stride = try compiler.bindingStride(p.scratch.arena.bytes);
        const scratch = try self.allocBuffer(try std.math.mul(u64, scratch_stride, rows), .host_shared);
        var states: std.AutoHashMapUnmanaged(u32, Address) = .empty;
        defer states.deinit(a);
        for (g.values.items, p.bytes, p.state_slots, p.aliases) |v, bytes, slot, alias| {
            if (alias != null) continue;
            if (slot) |s| {
                const entry = try states.getOrPut(a, s);
                if (!entry.found_existing) {
                    const id = try self.allocBuffer(bytes, .device_local);
                    entry.value_ptr.* = .{ .id = id };
                    if (v.shape.rank == 1) try self.fixed_states.append(a, .{ .id = id, .bytes = bytes });
                }
                self.addresses[v.id] = entry.value_ptr.*;
            } else if (p.scratch.range(v.id)) |range| {
                self.addresses[v.id] = .{
                    .id = scratch,
                    .offset = range.offset * rows,
                    .stride = try compiler.bindingStride(range.bytes),
                };
            } else if (bytes != 0 and p.weight_layouts[v.id] != .lbf11) {
                const input = v.kind == .input;
                const mapped_output = v.kind == .activation and self.incremental and for (p.kernels) |maybe| {
                    if (maybe) |k| if (k.mapped_gather != null and k.slots[0] == v.id) break true;
                } else false;
                const stride = if ((input or mapped_output) and rows > 1) try compiler.bindingStride(bytes) else 0;
                self.addresses[v.id] = .{
                    .id = try self.allocBuffer(if (stride != 0) stride * rows else bytes, if (input) .host_shared else .device_local),
                    .stride = stride,
                };
            }
        }
        for (p.aliases, self.addresses) |alias, *address| if (alias) |root| {
            address.* = self.addresses[root];
        };
        const platform = host.platform();
        const files = try a.alloc(?pal.FileHandle, source.paths.len);
        defer a.free(files);
        @memset(files, null);
        defer for (files) |file| if (file) |f| platform.io.close(f);
        const chunk = try a.alloc(u8, 8 * 1024 * 1024);
        defer a.free(chunk);
        for (p.literals) |literal| {
            const id = p.rewritten.value_map[literal.id];
            if (id == ir.invalid_id) continue;
            const data = std.mem.sliceAsBytes(literal.values);
            if (data.len != p.bytes[id]) return error.BindingSizeMismatch;
            try self.uploadBinding(id, data);
        }
        // Invert the frontend portion of the map so split payloads can find
        // their companion binding without requiring adjacent tensor IDs.
        const source_ids = try a.alloc(ir.ValueId, g.values.items.len);
        defer a.free(source_ids);
        @memset(source_ids, ir.invalid_id);
        const map = p.rewritten.value_map[0..p.source_value_count];
        for (map, 0..) |id, from| if (id != ir.invalid_id) {
            source_ids[id] = @intCast(from);
        };
        for (source.bindings, map) |binding, id| {
            if (id == ir.invalid_id) continue;
            const desc = g.values.items[id];
            if (desc.kind == .weight and p.bytes[id] == 0) continue; // mapped HPLE table
            switch (p.weight_layouts[id]) {
                .native => {},
                .nvfp4_scale => |scale| {
                    const from = source_ids[scale];
                    if (from == ir.invalid_id) return error.MissingWeightBinding;
                    try self.uploadNvfp4(id, binding, source.bindings[from], source.paths, files, chunk);
                    continue;
                },
                .ternary_output_planes => {
                    try self.uploadTernary(id, binding, source.paths, files, chunk);
                    continue;
                },
                .lbf11 => {
                    try self.uploadLbf11(id, binding, source.paths, files);
                    continue;
                },
            }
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
                    const file = try openRange(r, source.paths, files);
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
                .packed_ranges => |ranges| {
                    if (desc.kind != .weight or desc.dtype != .u8) return error.BindingSizeMismatch;
                    const address = self.addresses[id];
                    var dst: u64 = 0;
                    for (ranges) |r| {
                        if (r.bytes == 0 or r.bytes % 4 != 0 or r.bytes > p.bytes[id] - dst) return error.BindingSizeMismatch;
                        const file = try openRange(r, source.paths, files);
                        var read: u64 = 0;
                        while (read < r.bytes) {
                            const n: usize = @intCast(@min(chunk.len, r.bytes - read));
                            try platform.io.preadAll(file, r.offset + read, chunk[0..n]);
                            try device.upload(address.id, address.offset + dst + read, chunk[0..n]);
                            read += n;
                        }
                        dst += r.bytes;
                    }
                    if (dst != p.bytes[id]) return error.BindingSizeMismatch;
                },
            }
        }
        for (p.kernels) |maybe| if (maybe) |kernel| {
            if (kernel.mapped_gather) |plan| try self.bindMappedGather(plan, kernel.slots, source, source_ids, files);
        };
    }

    fn bindMappedGather(self: *Session, p: compiler.Kernel.MappedGather, slots: [compiler.max_bindings]ir.ValueId, source: *const model.Source, source_ids: []const ir.ValueId, files: []?pal.FileHandle) !void {
        const a = self.allocator;
        const table = source_ids[slots[1]];
        if (table == ir.invalid_id or source.bindings[table] != .file_range) return error.MissingHple;
        const range = source.bindings[table].file_range;
        const row_bytes = @as(u64, p.width / 128) * (compiler.hpleCodeBytes(p.codec).? + 2);
        if (range.bytes != try std.math.mul(u64, p.rows, row_bytes)) return error.InvalidHpleLayout;
        const region = try source.mapShard(range.shard);
        errdefer region.deinit();
        const payload = try range.slice(region);
        const multipliers = try a.alloc(i64, p.order);
        errdefer a.free(multipliers);
        const offsets = try a.alloc(i64, p.heads);
        errdefer a.free(offsets);
        const moduli = try a.alloc(i64, p.heads);
        errdefer a.free(moduli);
        var pad: u32 = undefined;
        const coefficients = [_][]u8{ std.mem.sliceAsBytes(multipliers), std.mem.sliceAsBytes(offsets), std.mem.sliceAsBytes(moduli), std.mem.asBytes(&pad) };
        for (coefficients, slots[3..7]) |dst, value| {
            const from = source_ids[value];
            if (from == ir.invalid_id) return error.MissingWeightBinding;
            const reader = try BindingReader.init(source.bindings[from], dst.len, source.paths, files);
            try reader.read(0, dst);
        }
        for (offsets, moduli) |off, modulus| {
            if (off < 0 or off >= p.rows or modulus <= 0 or modulus > @as(i64, p.rows) - off) return error.InvalidHpleIndexShape;
        }
        if (try self.bindDeviceGather(p, slots, payload, @intCast(row_bytes), multipliers, offsets, moduli, pad)) {
            region.deinit();
            a.free(multipliers);
            a.free(offsets);
            a.free(moduli);
            return;
        }
        const input = try a.alloc(u32, p.steps);
        errdefer a.free(input);
        const history = try a.alloc(u32, p.order - 1);
        errdefer a.free(history);
        const decoded = try a.alloc(f32, self.program.bytes[slots[0]] / 4);
        errdefer a.free(decoded);
        try self.mapped_gathers.append(a, .{
            .plan = p,
            .region = region,
            .payload = payload,
            .tokens = slots[2],
            .output = slots[0],
            .multipliers = multipliers,
            .offsets = offsets,
            .moduli = moduli,
            .pad = pad,
            .input = input,
            .history = history,
            .decoded = decoded,
        });
    }

    fn openRange(r: model.FileRange, paths: []const []const u8, files: []?pal.FileHandle) !pal.FileHandle {
        if (r.shard >= files.len) return error.BindingSizeMismatch;
        const io = host.platform().io;
        if (files[r.shard] == null) files[r.shard] = try io.openRead(paths[r.shard]);
        const file = files[r.shard].?;
        const length = try io.fileSize(file);
        if (r.offset > length or r.bytes > length - r.offset) return error.TruncatedWeight;
        return file;
    }

    const BindingReader = union(enum) {
        bytes: []const u8,
        file: struct { handle: pal.FileHandle, offset: u64 },

        fn init(binding: model.Binding, expected: u64, paths: []const []const u8, files: []?pal.FileHandle) !BindingReader {
            return switch (binding) {
                .none => error.MissingWeightBinding,
                .packed_ranges => error.NonContiguousBinding,
                .inline_bytes => |data| if (data.len != expected) error.BindingSizeMismatch else .{ .bytes = data },
                .file_range => |r| if (r.bytes != expected) error.BindingSizeMismatch else .{ .file = .{ .handle = try openRange(r, paths, files), .offset = r.offset } },
            };
        }

        fn read(self: BindingReader, offset: u64, dst: []u8) !void {
            switch (self) {
                .bytes => |data| @memcpy(dst, data[@intCast(offset)..][0..dst.len]),
                .file => |f| try host.platform().io.preadAll(f.handle, f.offset + offset, dst),
            }
        }
    };

    fn uploadNvfp4(self: *Session, id: ir.ValueId, payload: model.Binding, scales: model.Binding, paths: []const []const u8, files: []?pal.FileHandle, chunk: []u8) !void {
        // Portable kernel codec: [E4M3 scale, eight E2M1 bytes] per 16 weights.
        const blocks = self.program.bytes[id] / 9;
        const q = try BindingReader.init(payload, blocks * 8, paths, files);
        const s = try BindingReader.init(scales, blocks, paths, files);
        const tile = chunk.len / 18;
        const qbuf = chunk[0 .. tile * 8];
        const sbuf = chunk[tile * 8 ..][0..tile];
        const dst = chunk[tile * 9 ..][0 .. tile * 9];
        const address = self.addresses[id];
        var block: u64 = 0;
        while (block < blocks) {
            const count: usize = @intCast(@min(blocks - block, tile));
            try q.read(block * 8, qbuf[0 .. count * 8]);
            try s.read(block, sbuf[0..count]);
            for (sbuf[0..count], 0..) |scale, i| {
                dst[i * 9] = scale;
                @memcpy(dst[i * 9 + 1 ..][0..8], qbuf[i * 8 ..][0..8]);
            }
            try self.dev.upload(address.id, address.offset + block * 9, dst[0 .. count * 9]);
            block += count;
        }
        try self.padWeight(id);
    }

    fn uploadLbf11(self: *Session, id: ir.ValueId, payload: model.Binding, paths: []const []const u8, files: []?pal.FileHandle) !void {
        const a = self.allocator;
        const codec = @import("core/quant_codec.zig").lbf11;
        const v = self.program.rewritten.graph.values.items[id];
        const elems: usize = @intCast(v.shape.staticElems().?);
        const reader = try BindingReader.init(payload, try std.math.mul(u64, elems, 2), paths, files);
        const raw = try a.alloc(u16, elems);
        defer a.free(raw);
        try reader.read(0, std.mem.sliceAsBytes(raw));
        const cap = try codec.maxEncodedSize(elems);
        const encoded = try a.alloc(u8, cap);
        defer a.free(encoded);
        const stream = try codec.encode(raw, encoded);
        const end = std.mem.alignForward(usize, stream.len, 4);
        @memset(encoded[stream.len..end], 0);
        const buffer = try self.allocBuffer(end, .device_local);
        self.addresses[id] = .{ .id = buffer };
        var offset: usize = 0;
        while (offset < end) {
            const next = @min(end, offset + 16 * 1024 * 1024);
            try self.dev.upload(buffer, offset, encoded[offset..next]);
            offset = next;
        }
    }

    fn uploadTernary(self: *Session, id: ir.ValueId, payload: model.Binding, paths: []const []const u8, files: []?pal.FileHandle, chunk: []u8) !void {
        const desc = self.program.rewritten.graph.values.items[id];
        const rows: usize = @intCast(desc.shape.dims[0].static / 4);
        const width: usize = @intCast(desc.shape.dims[1].static);
        const row_bytes = width / 4;
        const reader = try BindingReader.init(payload, self.program.bytes[id], paths, files);
        const tile = chunk.len / (width + row_bytes);
        const address = self.addresses[id];
        if (tile == 0) return error.BindingTooWide;
        const src = chunk[0 .. tile * width];
        const dst = chunk[tile * width ..][0 .. tile * row_bytes];
        var first: usize = 0;
        while (first < rows) {
            const count = @min(rows - first, tile);
            try reader.read(first * width, src[0 .. count * width]);
            for (0..4) |plane| {
                const shift: u3 = @intCast(2 * plane);
                for (0..count) |r| {
                    repackTernaryRow(src[r * width ..][0..width], dst[r * row_bytes ..][0..row_bytes], shift);
                }
                const offset = (plane * rows + first) * row_bytes;
                try self.dev.upload(address.id, address.offset + offset, dst[0 .. count * row_bytes]);
            }
            first += count;
        }
        try self.padWeight(id);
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

    fn makeBatch(self: *Session, tuner: *tune.Tuner, command_capacity: usize) !void {
        const a = self.allocator;
        const p = self.program;
        const g = &p.rewritten.graph;
        var compiled: std.HashMapUnmanaged(schedule.ShapeKey, usize, KeyContext, 80) = .empty;
        defer compiled.deinit(a);
        // Reserve stable storage for CPU push descriptors that borrow specs.
        try self.kernels.ensureTotalCapacity(a, command_capacity);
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
            if (kernel.mapped_gather != null) continue;
            if (n.op == .state_write) {
                const pos = n.inputs[2];
                if (g.values.items[pos].kind != .input or std.mem.findScalar(ir.ValueId, g.graph_inputs.items, pos) == null) return error.UnsupportedStatePosition;
                self.position_inputs[pos] = true;
            }
            const entry = try compiled.getOrPut(a, kernel.key);
            if (!entry.found_existing) {
                const item = self.compileNode(tuner, kernel) catch |err| {
                    std.log.err("cannot compile kernel for IR node {d} ({s}): {s}", .{ n.id, @tagName(n.op), @errorName(err) });
                    return err;
                };
                entry.value_ptr.* = self.kernels.items.len;
                self.kernels.appendAssumeCapacity(item);
            }
            const object = &self.kernels.items[entry.value_ptr.*];
            const i = self.dispatch_count;
            const arg = &self.args[i];
            const binding_bytes: ?[compiler.max_bindings]usize = if (kernel.expression) |expr| switch (expr) {
                .fused_dag => |plan| (try plan.layout()).sizes,
                .weighted_rms => |plan| padBindingSizes(try plan.bindingBytes()),
                .q4k_siblings => |plan| try plan.bindingBytes(),
                .q4k_swiglu => |plan| padBindingSizes(try plan.bindingBytes()),
                .gathered_rotation => null,
            } else try object.bindingBytes();
            if (binding_bytes) |required| {
                for (required, 0..) |bytes, slot| {
                    if (bytes == 0) continue;
                    if (slot >= kernel.count) return error.MissingBufferBinding;
                    const value = kernel.slots[slot];
                    if (value == ir.invalid_id or p.bytes[value] < bytes) return error.BindingSizeMismatch;
                }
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
                .push_constants = if (self.dev.kind() == .cpu) object.cpuPush() else &.{},
            };
            self.dispatch_count += 1;
        }
    }

    fn bindDeviceGather(self: *Session, p: compiler.Kernel.MappedGather, slots: [compiler.max_bindings]ir.ValueId, payload: []const u8, row_bytes: u32, multipliers: []const i64, offsets: []const i64, moduli: []const i64, pad: u32) !bool {
        const dev = self.dev;
        const position = self.position orelse return false;
        const caps = self.program.device_caps;
        if (!self.incremental or slots[2] != self.token or p.steps != 1 or p.order > 64 or dev.vtable.prepare_batch == null or
            (dev.kind() != .vulkan and (dev.kind() != .metal or caps.warp_size.value != 32)) or
            caps.max_workgroup_threads.value < 128 or p.width / 128 > 65535) return false;
        // Preflight the full residency cost and every descriptor range. The
        // mapped CPU implementation remains usable on smaller devices.
        const limit = @min(dev.storageLimit(), std.math.maxInt(u32) - 3);
        var resident: u64 = 0;
        for (moduli) |m| {
            const bytes = @as(u64, @intCast(m)) * row_bytes;
            if (m > 1 << 31 or std.mem.alignForward(u64, bytes, 4) > limit) return false;
            resident = try std.math.add(u64, resident, bytes);
        }
        if (resident > caps.vram_bytes.value / 4) return false;
        const a = self.allocator;
        const spec: msl.HpleLookup = .{ .width = p.width, .order = p.order, .codec = p.codec };
        const kernel = if (dev.kind() == .metal) blk: {
            const code = try msl.emitHpleLookup(a, spec);
            defer a.free(code);
            break :blk dev.compileKernel(.{ .msl_source = .{ .source = code, .entry = msl.entry_point } }) catch |err| switch (err) {
                error.MetalLibraryCompilationFailed, error.MetalPipelineCreationFailed => return false,
                else => return err,
            };
        } else blk: {
            const code = try spirv.emitHpleLookup(a, spec);
            defer a.free(code);
            break :blk try dev.compileKernel(.{ .spirv_words = .{ .words = code, .entry = spirv.entry_point } });
        };
        errdefer dev.destroyKernel(kernel);
        const args = try a.alloc(Args, p.heads);
        errdefer a.free(args);
        const dispatches = try a.alloc(hal.DispatchDesc, p.heads);
        errdefer a.free(dispatches);
        const output = self.addresses[slots[0]];
        const token = self.addresses[slots[2]];
        const pos = self.addresses[position];
        const history = try self.allocBuffer(@as(u64, p.order) * 4, .device_local);
        const stride = try compiler.bindingStride((6 + @as(u64, p.order) * 2) * 4);
        const meta = try self.allocBuffer(stride * p.heads, .host_shared);
        const heads_per_order = p.heads / (p.order - 1);
        var words: [6 + 128]u32 = undefined;
        for (multipliers, 0..) |val, i| {
            const bits: u64 = @bitCast(val);
            words[6 + 2 * i] = @truncate(bits);
            words[7 + 2 * i] = @truncate(bits >> 32);
        }
        for (moduli, offsets, args, dispatches, 0..) |m, offset, *arg, *desc, i| {
            const mu = std.math.maxInt(u64) / @as(u64, @intCast(m));
            words[0..6].* = .{ @intCast(m), @as(u32, @intCast(i)) / heads_per_order + 1, pad, @intFromBool(i == 0), @truncate(mu), @truncate(mu >> 32) };
            try dev.upload(meta, stride * i, std.mem.sliceAsBytes(words[0 .. 6 + 2 * p.order]));
            const bytes: usize = @intCast(@as(u64, @intCast(m)) * row_bytes);
            const begin: usize = @intCast(@as(u64, @intCast(offset)) * row_bytes);
            const table = try self.allocBuffer(bytes, .device_local);
            const data = payload[begin..][0..bytes];
            // Bound Vulkan staging allocations; shared-memory devices copy
            // directly into their mapped device buffer.
            var at: usize = 0;
            const aligned = data.len & ~@as(usize, 3);
            while (at < aligned) {
                const end = @min(aligned, at + 16 * 1024 * 1024);
                try dev.upload(table, at, data[at..end]);
                at = end;
            }
            if (aligned != data.len) {
                var tail: [4]u8 = @splat(0);
                @memcpy(tail[0 .. data.len - aligned], data[aligned..]);
                try dev.upload(table, aligned, &tail);
            }
            arg.ids[0..6].* = .{ output.id, table, token.id, pos.id, history, meta };
            arg.offsets[0..6].* = .{ output.offset + i * @as(u64, p.width) * 4, 0, token.offset, pos.offset, 0, stride * i };
            desc.* = .{
                .kernel = kernel,
                .buffers = arg.ids[0..6],
                .offsets = arg.offsets[0..6],
                .launch = .{ .grid = .{ p.width / 128, 1, 1 }, .block = .{ if (dev.kind() == .metal) 32 else 128, 1, 1 } },
                // The history writer touches pos % order, which no lookup in
                // this batch reads. A subsequent step sees it after replay.
                .barrier_before = i == 0,
            };
        }
        try self.device_gathers.append(a, .{ .kernel = kernel, .args = args, .dispatches = dispatches, .output_stride = output.stride });
        return true;
    }

    fn prepareBatch(self: *const Session, dispatches: []const hal.DispatchDesc) !?hal.GraphId {
        if (self.device_gathers.items.len == 0) return self.dev.prepareBatch(dispatches);
        var joined: std.ArrayList(hal.DispatchDesc) = .empty;
        defer joined.deinit(self.allocator);
        for (self.device_gathers.items) |gather| try joined.appendSlice(self.allocator, gather.dispatches);
        const first = joined.items.len;
        try joined.appendSlice(self.allocator, dispatches);
        if (first < joined.items.len) joined.items[first].barrier_before = true;
        return (try self.dev.prepareBatch(joined.items)) orelse error.UnsupportedPreparedBatch;
    }

    fn makeStreamPrefill(self: *Session) !void {
        const a = self.allocator;
        const p = self.program;
        const live = try compiler.prefillLive(a, p);
        defer a.free(live);
        var list: std.ArrayList(hal.DispatchDesc) = .empty;
        defer list.deinit(a);
        var i: usize = 0;
        var barrier = false;
        for (p.scratch.steps) |step_desc| {
            const kernel = p.kernels[step_desc.node] orelse continue;
            if (kernel.mapped_gather != null) continue;
            var desc = self.dispatches[i];
            i += 1;
            barrier = barrier or desc.barrier_before;
            if (live[step_desc.node]) {
                desc.barrier_before = barrier;
                barrier = false;
                try list.append(a, desc);
            }
        }
        const dispatches = try list.toOwnedSlice(a);
        errdefer a.free(dispatches);
        self.stream_prefill = .{
            .dispatches = dispatches,
            .prepared = if (dispatches.len != 0 or self.device_gathers.items.len != 0) try self.prepareBatch(dispatches) else null,
        };
    }

    fn compileNode(self: *Session, tuner: *tune.Tuner, kernel: compiler.Kernel) !Compiled {
        if (kernel.extra) |p| {
            const item = try tune.compileExtra(self.allocator, self.dev, self.program.device_caps, p);
            return .{ .id = item.id, .launch = item.launch, .spec = .{ .extra = p } };
        }
        if (kernel.factorized_scan) |p| {
            const item = try tune.compileFactorizedScan(self.allocator, self.dev, self.program.device_caps, p);
            return .{ .id = item.id, .launch = item.launch, .spec = .{ .factorized_scan = p } };
        }
        if (kernel.codegen) |spec| return .codegen(try tuner.compileWave(spec, kernel.key));
        if (kernel.expression) |kind| {
            if (kind == .fused_dag) {
                const obj = try tune.compileDag(self.allocator, self.dev, kind.fused_dag, .{});
                return .{ .id = obj.id, .launch = obj.launch, .spec = .{ .fused_dag = kind.fused_dag } };
            }
            return .legacy(try self.compileExpression(kernel.spec, kind));
        }
        return .legacy(try tuner.compile(kernel.spec, kernel.key));
    }

    fn prepareSplitDecode(self: *Session) !?hal.GraphId {
        if (self.dev.vtable.prepare_batch == null) return null;
        const a = self.allocator;
        const p = self.program;
        const device_caps = p.device_caps;
        var scratch_bytes: usize = 0;
        var count: usize = 0;
        for (p.scratch.steps) |step_desc| {
            const kernel = p.kernels[step_desc.node] orelse continue;
            const spec = kernel.effectiveSpec();
            if (spec != .sdpa_decode) continue;
            const plan = tune.splitDecodePlan(spec.sdpa_decode, device_caps) orelse continue;
            scratch_bytes = @max(scratch_bytes, try plan.scratchBytes());
            count += 1;
        }
        if (count == 0) return null;
        const scratch = try self.allocBuffer(scratch_bytes, .device_local);
        const args = try a.alloc(Args, try std.math.mul(usize, count, 2));
        defer a.free(args);
        const ds = try a.alloc(hal.DispatchDesc, try std.math.add(usize, self.dispatch_count, count));
        defer a.free(ds);
        var compiled: std.HashMapUnmanaged(schedule.ShapeKey, tune.SplitCompiled, KeyContext, 80) = .empty;
        defer compiled.deinit(a);
        var base_index: usize = 0;
        var used: usize = 0;
        var arg_index: usize = 0;
        for (p.scratch.steps) |step_desc| {
            const kernel = p.kernels[step_desc.node] orelse continue;
            if (kernel.mapped_gather != null) continue;
            const base = self.dispatches[base_index];
            base_index += 1;
            const spec = kernel.effectiveSpec();
            const plan = if (spec == .sdpa_decode) tune.splitDecodePlan(spec.sdpa_decode, device_caps) else null;
            if (plan) |split| {
                const entry = try compiled.getOrPut(a, kernel.key);
                if (!entry.found_existing) {
                    try self.split_kernels.ensureUnusedCapacity(a, 2);
                    entry.value_ptr.* = try tune.compileSplitDecode(a, self.dev, device_caps, spec.sdpa_decode, split);
                    self.split_kernels.appendAssumeCapacity(entry.value_ptr.partial);
                    self.split_kernels.appendAssumeCapacity(entry.value_ptr.combine.id);
                }
                const object = entry.value_ptr.*;
                const part, const merge = .{ &args[arg_index], &args[arg_index + 1] };
                arg_index += 2;
                @memcpy(part.ids[0..base.buffers.len], base.buffers);
                @memcpy(part.offsets[0..base.offsets.len], base.offsets);
                part.ids[0] = scratch;
                part.offsets[0] = 0;
                merge.ids[0..2].* = .{ base.buffers[0], scratch };
                merge.offsets[0..2].* = .{ base.offsets[0], 0 };
                // The scratch is shared across heads/layers only by the two
                // consecutive passes. Both sides are explicit barrier points.
                ds[used] = .{ .kernel = object.partial, .launch = object.partial_launch, .buffers = part.ids[0..base.buffers.len], .offsets = part.offsets[0..base.offsets.len] };
                ds[used + 1] = .{ .kernel = object.combine.id, .launch = object.combine.launch, .buffers = merge.ids[0..2], .offsets = merge.offsets[0..2] };
                used += 2;
            } else {
                ds[used] = base;
                used += 1;
            }
        }
        @memcpy(ds[used..], self.dispatches[base_index..self.dispatch_count]); // optional GPU greedy
        const prepared = try self.prepareBatch(ds);
        if (prepared != null) self.split_dispatch_count = count;
        return prepared;
    }

    fn compileExpression(self: *Session, spec: msl.KernelSpec, kind: compiler.Kernel.Expression) !tune.Compiled {
        const a = self.allocator;
        if (kind == .q4k_siblings or kind == .q4k_swiglu) {
            const d, const code = switch (kind) {
                .q4k_siblings => |p| .{ try p.dispatch(), try msl.Q4KSiblings.emit(a, p) },
                .q4k_swiglu => |p| .{ try p.dispatch(), try msl.Q4KSwiGlu.emit(a, p) },
                else => unreachable,
            };
            defer a.free(code);
            return .{ .id = try self.dev.compileKernel(.{ .msl_source = .{ .source = code, .entry = msl.entry_point } }), .spec = spec, .launch = .{ .grid = d.groups, .block = d.local } };
        }
        if (kind == .weighted_rms and (kind.weighted_rms.rows != 1 or kind.weighted_rms.gain_period == 0 or kind.weighted_rms.stable_rsqrt or
            (kind.weighted_rms.residual != .none and self.dev.kind() == .vulkan)))
        {
            const p = kind.weighted_rms;
            const dispatch = if (self.dev.kind() == .vulkan) try spirv.dispatchWeightedRms(p) else msl.Dispatch{
                .groups = .{ p.rows, 1, 1 },
                .local = .{ 32, 1, 1 },
            };
            const id = if (self.dev.kind() == .vulkan) blk: {
                const words = try spirv.emitWeightedRms(a, p);
                defer a.free(words);
                break :blk try self.dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = spirv.entry_point } });
            } else blk: {
                const code = try msl.emitWeightedRms(a, p);
                defer a.free(code);
                break :blk try self.dev.compileKernel(.{ .msl_source = .{ .source = code, .entry = msl.entry_point } });
            };
            return .{ .id = id, .spec = spec, .launch = .{ .grid = dispatch.groups, .block = dispatch.local } };
        }
        const count = try spec.outputLen();
        const width = switch (kind) {
            .weighted_rms => |p| p.width,
            .gathered_rotation => |width| width,
            .fused_dag, .q4k_siblings, .q4k_swiglu => unreachable,
        };
        const groups = if (kind == .weighted_rms) 1 else count / 128 + @intFromBool(count % 128 != 0);
        const launch: hal.LaunchConfig = .{ .grid = .{ groups, 1, 1 }, .block = .{ 128, 1, 1 } };
        if (self.dev.kind() == .vulkan) {
            const code: []const u32 = switch (kind) {
                .weighted_rms => &rms_spirv,
                .gathered_rotation => &rotation_spirv,
                .fused_dag, .q4k_siblings, .q4k_swiglu => unreachable,
            };
            return .{ .id = try self.compileVulkanTemplate(code, width, count), .spec = spec, .launch = launch };
        }
        const prefix = try std.fmt.allocPrint(a, "#include <metal_stdlib>\nusing namespace metal;\nconstant uint COUNT = {d}u;\nconstant uint WIDTH = {d}u;\n", .{ count, width });
        defer a.free(prefix);
        const rms_defines = if (kind == .weighted_rms) switch (kind.weighted_rms.residual) {
            .none => "#define RMS_ARGUMENT\n#define RMS_OUTPUT(v) (v)\n",
            .lhs => "#define RMS_ARGUMENT , device const float* residual [[buffer(5)]]\n#define RMS_OUTPUT(v) (residual[i]+(v))\n",
            .rhs => "#define RMS_ARGUMENT , device const float* residual [[buffer(5)]]\n#define RMS_OUTPUT(v) ((v)+residual[i])\n",
        } else "";
        const source = try std.mem.concat(a, u8, &.{ prefix, rms_defines, switch (kind) {
            .weighted_rms => weighted_rms_msl,
            .gathered_rotation => gathered_rotation_msl,
            .fused_dag, .q4k_siblings, .q4k_swiglu => unreachable,
        } });
        defer a.free(source);
        return .{
            .id = try self.dev.compileKernel(.{ .msl_source = .{ .source = source, .entry = "zord_kernel" } }),
            .spec = spec,
            .launch = launch,
        };
    }

    fn compileVulkanTemplate(self: *const Session, code: []const u32, width: u32, count: u32) !hal.KernelId {
        const a = self.allocator;
        const words = try a.dupe(u32, code);
        defer a.free(words);
        var j: usize = 5;
        while (j < words.len) {
            const instruction_words = words[j] >> 16;
            if (instruction_words == 0 or instruction_words > words.len - j) return error.InvalidSpirvTemplate;
            if (instruction_words == 4 and words[j] & 0xffff == 50) { // OpSpecConstant
                switch (words[j + 3]) {
                    0x7acf1681 => words[j + 3] = width,
                    0x7acf1682 => words[j + 3] = count,
                    else => {},
                }
            }
            j += instruction_words;
        }
        return self.dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = "main" } });
    }

    fn prefillDagBatch(self: *const Session, bound: *const compiler.BoundDag, rows: u32) !?msl.fused_dag.Batch {
        const dag = &bound.plan;
        const layout = try dag.layout();
        var batch: msl.fused_dag.Batch = .{ .rows = rows };
        for (bound.slots[0..dag.binding_count], layout.types[0..dag.binding_count], batch.strides[0..dag.binding_count]) |id, ty, *dst| {
            dst.* = std.math.cast(u32, self.addresses[id].stride / @as(u64, if (ty == .f16 or ty == .bf16) 2 else 4)) orelse return null;
        }
        _ = batch.validate(dag, layout) catch return null;
        return batch;
    }

    fn prefillExtra(self: *const Session, kernel: compiler.Kernel, rows: u32) !?tune.Extra {
        var extra = kernel.extra orelse return null;
        if (self.dev.kind() != .metal and self.dev.kind() != .vulkan) return null;
        const addr = self.addresses;
        const slots = kernel.slots;
        const bytes = self.program.bytes;
        if (extra != .topk and addr[slots[0]].stride != bytes[slots[0]]) return null;
        if (addr[slots[1]].stride != bytes[slots[1]]) return null;
        switch (extra) {
            .routed_exl3 => |*e| {
                if (e.tokens != 1 or addr[slots[2]].stride != 0 or addr[slots[3]].stride == 0 or addr[slots[4]].stride != 0) return null;
                e.tokens = rows;
                e.route_stride = std.math.cast(u32, addr[slots[3]].stride / 4) orelse return null;
            },
            .delta_scan => |*e| {
                if (e.steps != 1 or !e.persistent or addr[slots[2]].stride != bytes[slots[2]] or addr[slots[3]].stride != bytes[slots[3]] or
                    addr[slots[4]].stride == 0 or addr[slots[4]].stride != addr[slots[5]].stride or addr[slots[6]].stride != 0) return null;
                e.steps = rows;
                e.gate_stride = std.math.cast(u32, addr[slots[4]].stride / 4) orelse return null;
            },
            .conv_history => |*e| {
                if (e.steps != 1 or addr[slots[2]].stride != 0 or addr[slots[3]].stride != 0 or (e.bias and addr[slots[4]].stride != 0)) return null;
                e.steps = rows;
            },
            .topk => |*e| {
                if (e.rows != 1 or addr[slots[0]].stride == 0) return null;
                e.rows = rows;
                e.output_stride = std.math.cast(u32, addr[slots[0]].stride / 4) orelse return null;
            },
            else => return null,
        }
        _ = extra.bindingBytes() catch return null;
        return extra;
    }

    fn makePrefill(self: *Session, rows: u8) !Prefill {
        const a = self.allocator;
        const p = self.program;
        std.debug.assert(rows != 0 and rows <= self.prefill_chunk);
        // Narrow Vulkan slabs benefit from replaying the single-token
        // auxiliary kernels. Reserve bulk cache/attention/RMS for wide slabs.
        const batch_aux = rows >= if (self.dev.kind() == .vulkan) @as(u8, 24) else 16;
        const live = try compiler.prefillLive(a, p);
        defer a.free(live);
        // A KV slot is written at distinct positions and each reader sees
        // only its own prefix. Fixed state instead needs an ordering point
        // between replicas of its single read/modify/write kernel.
        for (p.rewritten.graph.nodes.items) |node| {
            const state = node.op == .state_write;
            if (state and node.input_count == 3 and node.inputs[2] != self.position) return error.UnsupportedPrefillGraph;
            const kernel = p.kernels[node.id] orelse continue;
            if (!state and kernel.effectiveSpec() != .sdpa_decode) {
                for (kernel.slots[0..kernel.count]) |id| {
                    if (id == ir.invalid_id or p.state_slots[id] == null) continue;
                    if (!fixedStateEffect(kernel) or p.rewritten.graph.values.items[id].shape.rank != 1) return error.UnsupportedPrefillGraph;
                }
            }
            if (live[node.id] and !state and self.addresses[node.output].stride == 0) return error.UnsupportedPrefillGraph;
        }
        var per_row = self.dispatch_count;
        for (self.device_gathers.items) |gather| per_row = try std.math.add(usize, per_row, gather.dispatches.len);
        const capacity = try std.math.mul(usize, per_row, rows);
        const args = try a.alloc(Args, capacity);
        const dispatches = a.alloc(hal.DispatchDesc, capacity) catch |err| {
            a.free(args);
            return err;
        };
        var plan: Prefill = .{ .args = args, .dispatches = dispatches };
        errdefer plan.deinit(a, self.dev);
        var compiled: std.HashMapUnmanaged(schedule.ShapeKey, tune.Compiled, KeyContext, 80) = .empty;
        defer compiled.deinit(a);
        const seen = try a.alloc(usize, p.kernels.len);
        defer a.free(seen);
        @memset(seen, 0);
        var epoch: usize = 1;
        var fenced = false;
        var base_index: usize = 0;
        // Build all per-position hashed embeddings before the layer-major
        // graph. Each row's head dispatches publish that row's history entry.
        if (self.device_gathers.items.len != 0) for (0..rows) |row| {
            for (self.device_gathers.items) |gather| for (gather.dispatches) |desc| {
                const arg = &plan.args[plan.used];
                arg.offsets[0..6].* = desc.offsets[0..6].*;
                arg.offsets[0] += gather.output_stride * row;
                arg.offsets[2] += self.addresses[self.token.?].stride * row;
                arg.offsets[3] += self.addresses[self.position.?].stride * row;
                plan.dispatches[plan.used] = desc;
                plan.dispatches[plan.used].offsets = arg.offsets[0..6];
                plan.used += 1;
            };
            fenced = true;
        };
        for (p.scratch.steps) |step_desc| {
            const node = step_desc.node;
            const kernel = p.kernels[node] orelse {
                if (p.rewritten.graph.nodes.items[node].op == .barrier_sync) fenced = true;
                for (step_desc.wait_for) |prior| seen[node] = @max(seen[node], seen[prior]);
                continue;
            };
            if (kernel.mapped_gather != null) continue;
            const base = self.dispatches[base_index];
            base_index += 1;
            if (!live[node]) {
                for (step_desc.wait_for) |prior| seen[node] = @max(seen[node], seen[prior]);
                continue;
            }
            var barrier = fenced or plan.used == 0;
            for (step_desc.wait_for) |prior| barrier = barrier or seen[prior] >= epoch;
            if (barrier) epoch = plan.used + 1;
            fenced = false;
            seen[node] = plan.used + 1;
            if (self.dev.kind() == .metal or self.dev.kind() == .vulkan) if (compiler.prefillDag(p, node, kernel)) |bound| {
                if (try self.prefillDagBatch(&bound, rows)) |batch| {
                    var key = kernel.key;
                    var hash = std.hash.Fnv1a_64.init();
                    std.hash.autoHash(&hash, compiler.dagHash(key.variant_hash, &bound.plan));
                    std.hash.autoHash(&hash, batch);
                    key.variant_hash = hash.final();
                    const entry = try compiled.getOrPut(a, key);
                    if (!entry.found_existing) {
                        try plan.kernels.ensureUnusedCapacity(a, 1);
                        const obj = try tune.compileDag(a, self.dev, &bound.plan, batch);
                        plan.kernels.appendAssumeCapacity(obj.id);
                        entry.value_ptr.* = .{ .id = obj.id, .spec = kernel.spec, .launch = obj.launch };
                    }
                    const obj = entry.value_ptr.*;
                    const nargs = bound.plan.binding_count;
                    const arg = &plan.args[plan.used];
                    for (bound.slots[0..nargs], 0..) |value, slot| {
                        const address = self.addresses[value];
                        arg.ids[slot] = address.id;
                        arg.offsets[slot] = address.offset;
                    }
                    plan.dispatches[plan.used] = .{
                        .kernel = obj.id,
                        .buffers = arg.ids[0..nargs],
                        .offsets = arg.offsets[0..nargs],
                        .launch = obj.launch,
                        .barrier_before = barrier,
                    };
                    plan.used += 1;
                    continue;
                }
            };
            if (batch_aux and (self.dev.kind() == .metal or self.dev.kind() == .vulkan)) append: {
                var spec = kernel.effectiveSpec();
                if (spec != .tensor or spec.tensor != .cache_append) break :append;
                const cache = &spec.tensor.cache_append;
                cache.rows = rows;
                cache.input_stride = std.math.cast(u32, self.addresses[kernel.slots[1]].stride / 4) orelse break :append;
                _ = spec.outputLen() catch break :append;
                var key = kernel.key;
                var hash = std.hash.Fnv1a_64.init();
                std.hash.autoHash(&hash, key.variant_hash);
                std.hash.autoHash(&hash, cache.*);
                key.variant_hash = hash.final();
                const entry = try compiled.getOrPut(a, key);
                if (!entry.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    // The runtime has already checked that every position in
                    // this slab is consecutive and writes its own cache row.
                    entry.value_ptr.* = try tune.compileKernel(a, self.dev, p.device_caps, .{ .tensor = spec.tensor });
                    plan.kernels.appendAssumeCapacity(entry.value_ptr.id);
                }
                const obj = entry.value_ptr.*;
                plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                plan.used += 1;
                continue;
            }
            if (kernel.codegen) |spec| if (spec == .sdpa_decode and batch_aux) attention: {
                // Both cache append producers have published the slab. Each
                // query uses its own absolute position, masking future rows.
                const stride = struct {
                    fn get(session: *const Session, id: ir.ValueId) ?u32 {
                        if (id == ir.invalid_id) return null;
                        return std.math.cast(u32, session.addresses[id].stride / 4);
                    }
                }.get;
                const batching: tune.PrefillQueries = .{
                    .rows = rows,
                    .query = stride(self, kernel.slots[1]) orelse break :attention,
                    .out = stride(self, kernel.slots[0]) orelse break :attention,
                    .position = stride(self, kernel.slots[4]) orelse break :attention,
                };
                var key = kernel.key;
                var hash = std.hash.Fnv1a_64.init();
                std.hash.autoHash(&hash, key.variant_hash);
                std.hash.autoHash(&hash, batching);
                key.variant_hash = hash.final();
                const obj = compiled.get(key) orelse blk: {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    try compiled.ensureUnusedCapacity(a, 1);
                    const item = (try tune.compilePrefillQueries(a, self.dev, p.device_caps, spec, batching)) orelse break :attention;
                    plan.kernels.appendAssumeCapacity(item.id);
                    const result: tune.Compiled = .{ .id = item.id, .spec = .{ .sdpa_decode = spec.sdpa_decode }, .launch = item.launch };
                    compiled.putAssumeCapacity(key, result);
                    break :blk result;
                };
                plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                plan.used += 1;
                continue;
            };
            if (batch_aux and (self.dev.kind() == .metal or self.dev.kind() == .vulkan)) if (kernel.expression) |expr| rms: {
                if (expr != .weighted_rms) break :rms;
                var op = expr.weighted_rms;
                const stride = @as(u64, op.width) * op.rows * 4;
                if (self.addresses[kernel.slots[0]].stride != stride or self.addresses[kernel.slots[1]].stride != stride or
                    (op.gain_period != 0 and stride / 4 % op.gain_period != 0)) break :rms;
                for (kernel.slots[2..5]) |id| if (id != ir.invalid_id and self.addresses[id].stride != 0) break :rms;
                if (op.residual != .none and self.addresses[kernel.slots[5]].stride != stride) break :rms;
                op.rows = try std.math.mul(u32, op.rows, rows);
                if (op.rows > 65535) break :rms;
                const entry = try compiled.getOrPut(a, kernel.key);
                if (!entry.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    entry.value_ptr.* = try self.compileExpression(kernel.spec, .{ .weighted_rms = op });
                    plan.kernels.appendAssumeCapacity(entry.value_ptr.id);
                }
                const obj = entry.value_ptr.*;
                plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                plan.used += 1;
                continue;
            };
            if (try self.prefillExtra(kernel, rows)) |op| {
                var key = kernel.key;
                var hash = std.hash.Fnv1a_64.init();
                std.hash.autoHash(&hash, key.variant_hash);
                std.hash.autoHash(&hash, op);
                key.variant_hash = hash.final();
                const entry = try compiled.getOrPut(a, key);
                if (!entry.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    const obj = try tune.compileExtra(a, self.dev, p.device_caps, op);
                    plan.kernels.appendAssumeCapacity(obj.id);
                    entry.value_ptr.* = .{ .id = obj.id, .spec = kernel.spec, .launch = obj.launch };
                }
                const obj = entry.value_ptr.*;
                plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                plan.used += 1;
                continue;
            }
            if (kernel.codegen) |spec| if (spec == .orth_transform and (self.dev.kind() == .metal or self.dev.kind() == .vulkan)) orth: {
                for (kernel.slots[0..2]) |id| if (self.addresses[id].stride != p.bytes[id]) break :orth;
                for (kernel.slots[2..kernel.count]) |id| if (self.addresses[id].stride != 0) break :orth;
                var extended = spec;
                extended.orth_transform.rows = try std.math.mul(u32, spec.orth_transform.rows, rows);
                const entry = try compiled.getOrPut(a, kernel.key);
                if (!entry.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    const obj = try tune.compileCodegen(a, self.dev, p.device_caps, extended);
                    plan.kernels.appendAssumeCapacity(obj.id);
                    entry.value_ptr.* = .{ .id = obj.id, .spec = kernel.spec, .launch = obj.launch };
                }
                const obj = entry.value_ptr.*;
                plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                plan.used += 1;
                continue;
            };
            if (kernel.expression) |expr| if (expr == .q4k_swiglu) joint: {
                const pair = expr.q4k_swiglu;
                if (rows < 16 or self.addresses[kernel.slots[3]].stride != 0) break :joint;
                var member = kernel;
                member.spec = .{ .matvec_quant = .{ .k = pair.k, .n = pair.n, .codec_id = .gguf_q4_k } };
                const spec = (try compiler.prefillMatmul(p, member, rows)) orelse break :joint;
                const entry = try compiled.getOrPut(a, kernel.key);
                if (!entry.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    if (try tune.compileQ4KSwiGluPrefill(a, self.dev, p.device_caps, spec.matmul_tiled)) |obj| {
                        plan.kernels.appendAssumeCapacity(obj.id);
                        entry.value_ptr.* = obj;
                    } else entry.value_ptr.* = .{ .id = 0, .spec = kernel.spec, .launch = .{} };
                }
                const obj = entry.value_ptr.*;
                if (obj.id == 0) break :joint;
                plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                plan.used += 1;
                continue;
            };
            if (kernel.expression) |expr| if (expr == .q4k_siblings) projections: {
                // Keep the siblings in one wide MMA dispatch when supported.
                // Otherwise use independent GEMM tiles, or replay the fused
                // GEMV for a small/padded slab.
                const pack = expr.q4k_siblings;
                if (rows < pack.count) break :projections;
                const x = kernel.slots[pack.count];
                var matmuls: [msl.Q4KSiblings.capacity]msl.KernelSpec = undefined;
                for (matmuls[0..pack.count], 0..) |*matmul, j| {
                    const w = kernel.slots[pack.count + 1 + j];
                    var epilogue: msl.EpilogueChain = .{};
                    if (pack.activations[j]) |kind| try epilogue.append(.{ .unary = kind });
                    const member: compiler.Kernel = .{
                        .spec = .{ .matvec_quant = .{ .n = pack.n[j], .k = pack.k, .codec_id = .gguf_q4_k, .epilogue = epilogue } },
                        .slots = .{ kernel.slots[j], x, w } ++ @as([compiler.max_bindings - 3]ir.ValueId, @splat(ir.invalid_id)),
                        .count = 3,
                    };
                    matmul.* = (try compiler.prefillMatmul(p, member, rows)) orelse break :projections;
                }
                const joint = try compiled.getOrPut(a, kernel.key);
                if (!joint.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    if (try tune.compileQ4KSiblingPrefill(a, self.dev, p.device_caps, pack, rows)) |obj| {
                        plan.kernels.appendAssumeCapacity(obj.id);
                        joint.value_ptr.* = obj;
                    } else joint.value_ptr.* = .{ .id = 0, .spec = kernel.spec, .launch = .{} };
                }
                if (joint.value_ptr.id != 0) {
                    const obj = joint.value_ptr.*;
                    plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = base.buffers, .offsets = base.offsets, .launch = obj.launch, .barrier_before = barrier };
                    plan.used += 1;
                    continue;
                }
                for (matmuls[0..pack.count], 0..) |spec, j| {
                    var key = kernel.key;
                    var hash = std.hash.Fnv1a_64.init();
                    std.hash.autoHash(&hash, key.variant_hash);
                    std.hash.autoHash(&hash, j);
                    key.variant_hash = hash.final();
                    const entry = try compiled.getOrPut(a, key);
                    if (!entry.found_existing) {
                        try plan.kernels.ensureUnusedCapacity(a, 1);
                        entry.value_ptr.* = try tune.compileKernel(a, self.dev, p.device_caps, spec);
                        plan.kernels.appendAssumeCapacity(entry.value_ptr.id);
                    }
                    const obj = entry.value_ptr.*;
                    const arg = &plan.args[plan.used];
                    const slots = [3]usize{ j, pack.count, pack.count + 1 + j };
                    for (slots, 0..) |src, dst| {
                        arg.ids[dst] = base.buffers[src];
                        arg.offsets[dst] = base.offsets[src];
                    }
                    plan.dispatches[plan.used] = .{ .kernel = obj.id, .buffers = arg.ids[0..3], .offsets = arg.offsets[0..3], .launch = obj.launch, .barrier_before = barrier and j == 0 };
                    plan.used += 1;
                }
                seen[node] = plan.used;
                continue;
            };
            if (try compiler.prefillMatmul(p, kernel, rows)) |spec| gemm: {
                if (self.dev.kind() == .vulkan and @import("core/quant_codec.zig").exl3Rate(spec.matmul_tiled.codec_id) == null and
                    !tune.hasVulkanPrefillMatmul(spec, p.device_caps)) break :gemm;
                const entry = try compiled.getOrPut(a, kernel.key);
                if (!entry.found_existing) {
                    try plan.kernels.ensureUnusedCapacity(a, 1);
                    entry.value_ptr.* = try tune.compileKernel(a, self.dev, p.device_caps, spec);
                    plan.kernels.appendAssumeCapacity(entry.value_ptr.id);
                }
                const object = entry.value_ptr.*;
                plan.dispatches[plan.used] = .{
                    .kernel = object.id,
                    .buffers = base.buffers,
                    .offsets = base.offsets,
                    .launch = object.launch,
                    .barrier_before = barrier,
                };
                plan.used += 1;
                continue;
            }
            for (0..rows) |row| {
                const arg = &plan.args[plan.used];
                for (kernel.slots[0..kernel.count], 0..) |value, slot| {
                    arg.offsets[slot] = if (value == ir.invalid_id) base.offsets[slot] else self.addresses[value].at(@intCast(row));
                }
                plan.dispatches[plan.used] = base;
                plan.dispatches[plan.used].offsets = arg.offsets[0..kernel.count];
                // Independent replicas can overlap. Fixed-state updates
                // use the same address for every row and must run in order.
                const ordered = if (row == 0) barrier else fixedStateEffect(kernel);
                plan.dispatches[plan.used].barrier_before = ordered;
                if (ordered) epoch = plan.used + 1;
                seen[node] = plan.used + 1;
                plan.used += 1;
            }
        }
        if (plan.used != 0) plan.prepared = try self.dev.prepareBatch(plan.dispatches[0..plan.used]);
        return plan;
    }

    fn fixedStateEffect(kernel: compiler.Kernel) bool {
        if (kernel.factorized_scan) |p| return p.persistent;
        return if (kernel.extra) |op| switch (op) {
            .conv_history => true,
            .delta_scan => |p| p.persistent,
            else => false,
        } else false;
    }

    fn appendGreedy(self: *Session, logits: ir.ValueId, vocab: u32) !void {
        const output = try self.allocBuffer(4, .host_shared);
        const spec: msl.KernelSpec = .{ .reduce_norm = .{ .kind = .argmax, .width = vocab, .rows = 1 } };
        const object_kernel: tune.Compiled = if (self.dev.kind() == .vulkan and vocab >= 4096 and self.program.device_caps.max_workgroup_threads.value >= 128) .{
            .id = try self.compileVulkanTemplate(&argmax_spirv, vocab, 1),
            .spec = spec,
            .launch = .{ .block = .{ 128, 1, 1 } },
        } else try tune.compileKernel(self.allocator, self.dev, self.program.device_caps, spec);
        self.kernels.appendAssumeCapacity(.legacy(object_kernel));
        const object = &self.kernels.items[self.kernels.items.len - 1];
        const i = self.dispatch_count;
        const input = self.addresses[logits];
        self.args[i].ids[0..2].* = .{ output, input.id };
        self.args[i].offsets[0..2].* = .{ 0, input.offset };
        self.dispatches[i] = .{
            .kernel = object.id,
            .buffers = self.args[i].ids[0..2],
            .offsets = self.args[i].offsets[0..2],
            .launch = object.launch,
            .push_constants = if (self.dev.kind() == .cpu) object.cpuPush() else &.{},
        };
        self.dispatch_count += 1;
        self.greedy_output = output;
    }

    /// Actual dispatches in one result-producing step, including device
    /// gathers, extra split-attention passes and the optional greedy kernel.
    pub fn decodeDispatchCount(self: *const Session) usize {
        var n = self.dispatch_count + self.split_dispatch_count;
        for (self.device_gathers.items) |gather| n += gather.dispatches.len;
        return n;
    }

    /// Read the greedy token computed in the same submission as the logits.
    /// Ties take the first index. Use download for full logits or NaN diagnostics.
    pub fn greedyToken(self: *const Session) !u32 {
        const output = self.greedy_output orelse return error.GreedyNotEnabled;
        if (!self.successful_step) return error.NoResult;
        var raw: [4]u8 = undefined;
        try self.dev.download(output, 0, &raw);
        return std.mem.readInt(u32, &raw, .little);
    }

    fn translate(self: *const Session, original: ir.ValueId) !ir.ValueId {
        const map = self.program.rewritten.value_map;
        if (original >= self.program.source_value_count or map[original] == ir.invalid_id) return error.InvalidValue;
        return map[original];
    }

    pub fn upload(self: *Session, original: ir.ValueId, bytes: []const u8) !void {
        const id = try self.translate(original);
        if (std.mem.findScalar(ir.ValueId, self.program.rewritten.graph.graph_inputs.items, id) == null) return error.NotGraphInput;
        if (bytes.len != self.program.bytes[id]) return error.InputSizeMismatch;
        if (self.token == id and std.mem.readInt(u32, bytes[0..4], .little) >= self.vocab) return error.TokenOutOfRange;
        if (self.position_inputs[id]) {
            if (self.token != null and self.next_position >= self.program.context) return error.ContextExceeded;
            if (std.mem.readInt(u32, bytes[0..4], .little) != self.next_position) return error.NonSequentialPosition;
        }
        const address = self.addresses[id];
        try self.dev.upload(address.id, address.offset, bytes);
        self.mirrorGatherInput(id, bytes);
        self.present[id] = true;
    }

    fn mirrorGatherInput(self: *Session, id: ir.ValueId, bytes: []const u8) void {
        for (self.mapped_gathers.items) |*gather| {
            if (gather.tokens == id) @memcpy(std.mem.sliceAsBytes(gather.input), bytes);
        }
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
        return self.stepInternal(true);
    }

    fn stepInternal(self: *Session, result: bool) !hal.SubmitTiming {
        if (self.failed_step) return error.ResetRequired;
        if (self.token != null and self.next_position >= self.program.context) return error.ContextExceeded;
        for (self.program.rewritten.graph.graph_inputs.items) |id| if (!self.present[id]) return error.MissingInput;
        self.successful_step = false;
        errdefer if (self.incremental) {
            self.failed_step = true;
        };
        try self.clearFixedStates();
        for (self.mapped_gathers.items) |*gather| try gather.apply(self);
        const timing = if (!result and self.stream_prefill != null) blk: {
            const plan = self.stream_prefill.?;
            break :blk if (plan.prepared) |id| try self.dev.submitPrepared(id) else try self.dev.submitBatch(plan.dispatches);
        } else if (self.prepared) |id| try self.dev.submitPrepared(id) else try self.dev.submitBatch(self.dispatches[0..self.dispatch_count]);
        self.successful_step = result;
        self.next_position += 1;
        for (self.position_inputs, self.present) |is_position, *present| {
            if (is_position) present.* = false;
        }
        return timing;
    }

    fn clearFixedStates(self: *Session) !void {
        if (!self.clear_fixed_state) return;
        const zeros: [64 * 1024]u8 = @splat(0);
        for (self.fixed_states.items) |state| {
            var offset: u64 = 0;
            while (offset < state.bytes) : (offset += zeros.len) {
                const size: usize = @intCast(@min(zeros.len, state.bytes - offset));
                try self.dev.upload(state.id, offset, zeros[0..size]);
            }
        }
        self.clear_fixed_state = false;
    }

    /// Prepare a state-only remainder without adding dummy tokens or doing
    /// up to a full chunk of decode steps. Benchmarks call this before timing.
    pub fn preparePrefill(self: *Session, len: usize) !void {
        if (self.prefill_chunk == 0 or len == 0) return;
        if (self.lazy_prefill and len > self.prefill_chunk) {
            self.prefill_plan = self.makePrefill(self.prefill_chunk) catch |err| switch (err) {
                error.UnsupportedPrefillGraph => null,
                else => return err,
            };
            self.lazy_prefill = false;
        }
        if (self.prefill_plan == null or self.prefill_chunk < 32) return;
        const remainder: u8 = @intCast((len - 1) % self.prefill_chunk);
        // Keep a wide trellis tile in its batched matrix path. Stream the
        // remaining few tokens rather than lowering every projection in a
        // whole tail slab to independent GEMVs for a one-row misalignment.
        const rows = remainder - remainder % self.prefill_granularity;
        if (rows < 16) return;
        if (self.prefill_tail) |*tail| {
            if (tail.rows == rows) return;
            tail.plan.deinit(self.allocator, self.dev);
            self.prefill_tail = null;
        }
        // Tail plans are an optimization; unusual lengths may not be
        // supported by all the full-chunk graph's specializations.
        const plan = self.makePrefill(rows) catch |err| switch (err) {
            error.UnsupportedPrefillGraph => return,
            else => return err,
        };
        self.prefill_tail = .{ .rows = rows, .plan = plan };
    }

    fn runPrefillSlab(self: *Session, plan: *const Prefill, tokens: []const u32) !hal.SubmitTiming {
        errdefer if (self.incremental) {
            self.failed_step = true;
        };
        try self.clearFixedStates();
        self.successful_step = false;
        for (tokens, 0..) |token, row| {
            try self.uploadWord(self.token.?, @intCast(row), token);
            if (self.position) |pos| try self.uploadWord(pos, @intCast(row), @intCast(self.next_position + row));
        }
        const timing = if (plan.prepared) |id| try self.dev.submitPrepared(id) else try self.dev.submitBatch(plan.dispatches[0..plan.used]);
        self.next_position += @intCast(tokens.len);
        return timing;
    }

    /// Consume a known prompt, leaving logits (and optionally greedy ID) for
    /// the last token. Replays state-only tiles for the prefix; a short tail
    /// uses the ordinary step. All tokens and the capacity are checked before
    /// touching state. As with step(), reset after a device execution error.
    pub fn prefill(self: *Session, tokens: []const u32) !hal.SubmitTiming {
        const tok = self.token orelse return error.NotDecodeGraph;
        const pos = self.position;
        if (self.failed_step) return error.ResetRequired;
        if (self.program.rewritten.graph.graph_inputs.items.len != 1 + @as(usize, @intFromBool(pos != null))) return error.UnsupportedPrefillGraph;
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.program.context -| self.next_position) return error.ContextExceeded;
        for (tokens) |token| if (token >= self.vocab) return error.TokenOutOfRange;
        try self.preparePrefill(tokens.len);
        var total: hal.SubmitTiming = .{};
        var start: usize = 0;
        if (self.prefill_plan) |*plan| {
            while (tokens.len - start > self.prefill_chunk) : (start += self.prefill_chunk) {
                const timing = try self.runPrefillSlab(plan, tokens[start..][0..self.prefill_chunk]);
                total.gpu_ns +|= timing.gpu_ns;
                total.host_ns +|= timing.host_ns;
            }
        }
        if (self.prefill_tail) |*tail| if (tail.rows <= tokens.len - start - 1) {
            const timing = try self.runPrefillSlab(&tail.plan, tokens[start..][0..tail.rows]);
            total.gpu_ns +|= timing.gpu_ns;
            total.host_ns +|= timing.host_ns;
            start += tail.rows;
        };
        for (tokens[start..], start..) |token, i| {
            try self.uploadWord(tok, 0, token);
            if (pos) |id| {
                try self.uploadWord(id, 0, @intCast(self.next_position));
                self.present[id] = true;
            }
            self.present[tok] = true;
            const timing = try self.stepInternal(self.stream_prefill == null or i + 1 == tokens.len);
            total.gpu_ns +|= timing.gpu_ns;
            total.host_ns +|= timing.host_ns;
        }
        return total;
    }

    fn uploadWord(self: *Session, id: ir.ValueId, row: u32, word: u32) !void {
        const address = self.addresses[id];
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, word, .little);
        try self.dev.upload(address.id, address.at(row), &bytes);
        if (row == 0) self.mirrorGatherInput(id, &bytes);
    }

    /// Logical reset: subsequent writes reinitialize the visible prefix before
    /// attention can read it. Fixed-window and recurrent state are cleared on
    /// the first step of the new sequence. No device reallocation is needed.
    pub fn reset(self: *Session) void {
        self.next_position = 0;
        self.successful_step = false;
        self.clear_fixed_state = true;
        self.failed_step = false;
        @memset(self.present, false);
    }

    pub fn currentPosition(self: *const Session) u64 {
        return self.next_position;
    }

    /// True when the graph holds only positional KV cache state (no recurrent
    /// or fixed-window buffers), so logical position can be safely rewound.
    pub fn canRewind(self: *const Session) bool {
        return self.fixed_states.items.len == 0;
    }

    /// Rewind a positional KV-only session to an earlier prefix length without
    /// discarding earlier cache entries. Subsequent prefill/step overwrites
    /// positions >= pos before attention reads them.
    pub fn rewind(self: *Session, pos: u64) !void {
        if (self.failed_step) return error.ResetRequired;
        if (!self.canRewind() or pos > self.next_position) return error.CannotRewind;
        if (pos == 0) {
            self.reset();
            return;
        }
        self.next_position = pos;
        self.successful_step = false;
        @memset(self.present, false);
    }
};

// The wire byte at (r, k) holds rows r + plane * packed_rows, LSB
// first. The kernel byte holds four input lanes 32 apart, MSB first.
fn repackTernaryRow(src: []const u8, dst: []u8, shift: u3) void {
    for (0..src.len / 128) |block| {
        const lanes = src[block * 128 ..][0..128];
        for (dst[block * 32 ..][0..32], 0..) |*byte, i| {
            byte.* = (((lanes[i] >> shift) & 3) << 6) |
                (((lanes[i + 32] >> shift) & 3) << 4) |
                (((lanes[i + 64] >> shift) & 3) << 2) |
                ((lanes[i + 96] >> shift) & 3);
        }
    }
}

// Vulkan 1.1 templates generated with glslangValidator -V --target-env vulkan1.1 -Os -g0
// then spirv-opt --strip-debug --compact-ids. The specialized constants
// are patched by compileExpression; the GLSL is included for maintenance.

// #version 450
// layout(local_size_x = 128) in;
// layout(constant_id = 0) const uint WIDTH = 0x7acf1681u;
// layout(std430,set=0,binding=0) writeonly buffer Out { float outv[]; };
// layout(std430,set=0,binding=1) readonly buffer X { float x[]; };
// layout(std430,set=0,binding=2) readonly buffer Gain { float gain[]; };
// layout(std430,set=0,binding=3) readonly buffer Inverse { float inv_width[]; };
// layout(std430,set=0,binding=4) readonly buffer Eps { float eps[]; };
// shared float parts[128];
// void main() {
//     uint t = gl_LocalInvocationID.x;
//     precise float sum = 0.0;
//     for (uint i = t; i < WIDTH; i += 128u) sum += x[i] * x[i];
//     parts[t] = sum;
//     barrier();
//     for (uint stride = 64u; stride > 0u; stride >>= 1u) {
//         if (t < stride) parts[t] += parts[t + stride];
//         barrier();
//     }
//     precise float var = parts[0] * inv_width[0] + eps[0];
//     float scale = inversesqrt(var);
//     for (uint i = t; i < WIDTH; i += 128u) outv[i] = (x[i] * scale) * gain[i];
// }
const rms_spirv = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x00000064, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00060010, 0x00000002,
    0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x0000000b, 0x0000001b,
    0x00040047, 0x00000004, 0x00000001, 0x00000000, 0x00040047, 0x00000005, 0x00000006, 0x00000004,
    0x00030047, 0x00000006, 0x00000002, 0x00040048, 0x00000006, 0x00000000, 0x00000018, 0x00050048,
    0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000007, 0x00000018, 0x00040047,
    0x00000007, 0x00000021, 0x00000001, 0x00040047, 0x00000007, 0x00000022, 0x00000000, 0x00030047,
    0x00000008, 0x0000002a, 0x00030047, 0x00000009, 0x0000002a, 0x00030047, 0x0000000a, 0x0000002a,
    0x00040047, 0x0000000b, 0x00000006, 0x00000004, 0x00030047, 0x0000000c, 0x00000002, 0x00040048,
    0x0000000c, 0x00000000, 0x00000018, 0x00050048, 0x0000000c, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x0000000d, 0x00000018, 0x00040047, 0x0000000d, 0x00000021, 0x00000003, 0x00040047,
    0x0000000d, 0x00000022, 0x00000000, 0x00030047, 0x0000000e, 0x0000002a, 0x00040047, 0x0000000f,
    0x00000006, 0x00000004, 0x00030047, 0x00000010, 0x00000002, 0x00040048, 0x00000010, 0x00000000,
    0x00000018, 0x00050048, 0x00000010, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000011,
    0x00000018, 0x00040047, 0x00000011, 0x00000021, 0x00000004, 0x00040047, 0x00000011, 0x00000022,
    0x00000000, 0x00030047, 0x00000012, 0x0000002a, 0x00040047, 0x00000013, 0x00000006, 0x00000004,
    0x00030047, 0x00000014, 0x00000002, 0x00040048, 0x00000014, 0x00000000, 0x00000019, 0x00050048,
    0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000015, 0x00000019, 0x00040047,
    0x00000015, 0x00000021, 0x00000000, 0x00040047, 0x00000015, 0x00000022, 0x00000000, 0x00040047,
    0x00000016, 0x00000006, 0x00000004, 0x00030047, 0x00000017, 0x00000002, 0x00040048, 0x00000017,
    0x00000000, 0x00000018, 0x00050048, 0x00000017, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
    0x00000018, 0x00000018, 0x00040047, 0x00000018, 0x00000021, 0x00000002, 0x00040047, 0x00000018,
    0x00000022, 0x00000000, 0x00040047, 0x00000019, 0x0000000b, 0x00000019, 0x00020013, 0x0000001a,
    0x00030021, 0x0000001b, 0x0000001a, 0x00040015, 0x0000001c, 0x00000020, 0x00000000, 0x00040017,
    0x0000001d, 0x0000001c, 0x00000003, 0x00040020, 0x0000001e, 0x00000001, 0x0000001d, 0x0004003b,
    0x0000001e, 0x00000003, 0x00000001, 0x0004002b, 0x0000001c, 0x0000001f, 0x00000000, 0x00040020,
    0x00000020, 0x00000001, 0x0000001c, 0x00030016, 0x00000021, 0x00000020, 0x0004002b, 0x00000021,
    0x00000022, 0x00000000, 0x00040032, 0x0000001c, 0x00000004, 0x7acf1681, 0x00020014, 0x00000023,
    0x0003001d, 0x00000005, 0x00000021, 0x0003001e, 0x00000006, 0x00000005, 0x00040020, 0x00000024,
    0x0000000c, 0x00000006, 0x0004003b, 0x00000024, 0x00000007, 0x0000000c, 0x00040015, 0x00000025,
    0x00000020, 0x00000001, 0x0004002b, 0x00000025, 0x00000026, 0x00000000, 0x00040020, 0x00000027,
    0x0000000c, 0x00000021, 0x0004002b, 0x0000001c, 0x00000028, 0x00000080, 0x0004001c, 0x00000029,
    0x00000021, 0x00000028, 0x00040020, 0x0000002a, 0x00000004, 0x00000029, 0x0004003b, 0x0000002a,
    0x0000002b, 0x00000004, 0x00040020, 0x0000002c, 0x00000004, 0x00000021, 0x0004002b, 0x0000001c,
    0x0000002d, 0x00000002, 0x0004002b, 0x0000001c, 0x0000002e, 0x00000108, 0x0004002b, 0x0000001c,
    0x0000002f, 0x00000040, 0x0004002b, 0x0000001c, 0x00000030, 0x00000001, 0x0003001d, 0x0000000b,
    0x00000021, 0x0003001e, 0x0000000c, 0x0000000b, 0x00040020, 0x00000031, 0x0000000c, 0x0000000c,
    0x0004003b, 0x00000031, 0x0000000d, 0x0000000c, 0x0003001d, 0x0000000f, 0x00000021, 0x0003001e,
    0x00000010, 0x0000000f, 0x00040020, 0x00000032, 0x0000000c, 0x00000010, 0x0004003b, 0x00000032,
    0x00000011, 0x0000000c, 0x0003001d, 0x00000013, 0x00000021, 0x0003001e, 0x00000014, 0x00000013,
    0x00040020, 0x00000033, 0x0000000c, 0x00000014, 0x0004003b, 0x00000033, 0x00000015, 0x0000000c,
    0x0003001d, 0x00000016, 0x00000021, 0x0003001e, 0x00000017, 0x00000016, 0x00040020, 0x00000034,
    0x0000000c, 0x00000017, 0x0004003b, 0x00000034, 0x00000018, 0x0000000c, 0x0006002c, 0x0000001d,
    0x00000019, 0x00000028, 0x00000030, 0x00000030, 0x00050036, 0x0000001a, 0x00000002, 0x00000000,
    0x0000001b, 0x000200f8, 0x00000035, 0x00050041, 0x00000020, 0x00000036, 0x00000003, 0x0000001f,
    0x0004003d, 0x0000001c, 0x00000037, 0x00000036, 0x000200f9, 0x00000038, 0x000200f8, 0x00000038,
    0x000700f5, 0x00000021, 0x00000039, 0x00000022, 0x00000035, 0x00000009, 0x0000003a, 0x000700f5,
    0x0000001c, 0x0000003b, 0x00000037, 0x00000035, 0x0000003c, 0x0000003a, 0x000500b0, 0x00000023,
    0x0000003d, 0x0000003b, 0x00000004, 0x000400f6, 0x0000003e, 0x0000003a, 0x00000000, 0x000400fa,
    0x0000003d, 0x0000003a, 0x0000003e, 0x000200f8, 0x0000003a, 0x00060041, 0x00000027, 0x0000003f,
    0x00000007, 0x00000026, 0x0000003b, 0x0004003d, 0x00000021, 0x00000040, 0x0000003f, 0x00050085,
    0x00000021, 0x00000008, 0x00000040, 0x00000040, 0x00050081, 0x00000021, 0x00000009, 0x00000039,
    0x00000008, 0x00050080, 0x0000001c, 0x0000003c, 0x0000003b, 0x00000028, 0x000200f9, 0x00000038,
    0x000200f8, 0x0000003e, 0x00050041, 0x0000002c, 0x00000041, 0x0000002b, 0x00000037, 0x0003003e,
    0x00000041, 0x00000039, 0x000400e0, 0x0000002d, 0x0000002d, 0x0000002e, 0x000200f9, 0x00000042,
    0x000200f8, 0x00000042, 0x000700f5, 0x0000001c, 0x00000043, 0x0000002f, 0x0000003e, 0x00000044,
    0x00000045, 0x000500ac, 0x00000023, 0x00000046, 0x00000043, 0x0000001f, 0x000400f6, 0x00000047,
    0x00000045, 0x00000000, 0x000400fa, 0x00000046, 0x00000048, 0x00000047, 0x000200f8, 0x00000048,
    0x000500b0, 0x00000023, 0x00000049, 0x00000037, 0x00000043, 0x000300f7, 0x0000004a, 0x00000000,
    0x000400fa, 0x00000049, 0x0000004b, 0x0000004a, 0x000200f8, 0x0000004b, 0x00050080, 0x0000001c,
    0x0000004c, 0x00000037, 0x00000043, 0x00050041, 0x0000002c, 0x0000004d, 0x0000002b, 0x0000004c,
    0x0004003d, 0x00000021, 0x0000004e, 0x0000004d, 0x0004003d, 0x00000021, 0x0000004f, 0x00000041,
    0x00050081, 0x00000021, 0x0000000a, 0x0000004f, 0x0000004e, 0x0003003e, 0x00000041, 0x0000000a,
    0x000200f9, 0x0000004a, 0x000200f8, 0x0000004a, 0x000400e0, 0x0000002d, 0x0000002d, 0x0000002e,
    0x000200f9, 0x00000045, 0x000200f8, 0x00000045, 0x000500c2, 0x0000001c, 0x00000044, 0x00000043,
    0x00000030, 0x000200f9, 0x00000042, 0x000200f8, 0x00000047, 0x00050041, 0x0000002c, 0x00000050,
    0x0000002b, 0x00000026, 0x0004003d, 0x00000021, 0x00000051, 0x00000050, 0x00060041, 0x00000027,
    0x00000052, 0x0000000d, 0x00000026, 0x00000026, 0x0004003d, 0x00000021, 0x00000053, 0x00000052,
    0x00050085, 0x00000021, 0x0000000e, 0x00000051, 0x00000053, 0x00060041, 0x00000027, 0x00000054,
    0x00000011, 0x00000026, 0x00000026, 0x0004003d, 0x00000021, 0x00000055, 0x00000054, 0x00050081,
    0x00000021, 0x00000012, 0x0000000e, 0x00000055, 0x0006000c, 0x00000021, 0x00000056, 0x00000001,
    0x00000020, 0x00000012, 0x000200f9, 0x00000057, 0x000200f8, 0x00000057, 0x000700f5, 0x0000001c,
    0x00000058, 0x00000037, 0x00000047, 0x00000059, 0x0000005a, 0x000500b0, 0x00000023, 0x0000005b,
    0x00000058, 0x00000004, 0x000400f6, 0x0000005c, 0x0000005a, 0x00000000, 0x000400fa, 0x0000005b,
    0x0000005a, 0x0000005c, 0x000200f8, 0x0000005a, 0x00060041, 0x00000027, 0x0000005d, 0x00000007,
    0x00000026, 0x00000058, 0x0004003d, 0x00000021, 0x0000005e, 0x0000005d, 0x00050085, 0x00000021,
    0x0000005f, 0x0000005e, 0x00000056, 0x00060041, 0x00000027, 0x00000060, 0x00000018, 0x00000026,
    0x00000058, 0x0004003d, 0x00000021, 0x00000061, 0x00000060, 0x00050085, 0x00000021, 0x00000062,
    0x0000005f, 0x00000061, 0x00060041, 0x00000027, 0x00000063, 0x00000015, 0x00000026, 0x00000058,
    0x0003003e, 0x00000063, 0x00000062, 0x00050080, 0x0000001c, 0x00000059, 0x00000058, 0x00000028,
    0x000200f9, 0x00000057, 0x000200f8, 0x0000005c, 0x000100fd, 0x00010038,
};

// #version 450
// layout(local_size_x = 128) in;
// layout(constant_id = 0) const uint WIDTH = 0x7acf1681u;
// layout(constant_id = 1) const uint COUNT = 0x7acf1682u;
// layout(std430,set=0,binding=0) writeonly buffer Out { float outv[]; };
// layout(std430,set=0,binding=1) readonly buffer X { float x[]; };
// layout(std430,set=0,binding=2) readonly buffer Cos { float cosines[]; };
// layout(std430,set=0,binding=3) readonly buffer Sin { float sines[]; };
// layout(std430,set=0,binding=4) readonly buffer Index { uint indices[]; };
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i >= COUNT) return;
//     uint col = i % WIDTH, j = indices[col];
//     float other = j < WIDTH ? x[i - col + j] : 0.0;
//     precise float result = x[i] * cosines[col] + other * sines[col];
//     outv[i] = result;
// }
const rotation_spirv = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x00000049, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00060010, 0x00000002,
    0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x0000000b, 0x0000001c,
    0x00040047, 0x00000004, 0x00000001, 0x00000001, 0x00040047, 0x00000005, 0x00000001, 0x00000000,
    0x00040047, 0x00000006, 0x00000006, 0x00000004, 0x00030047, 0x00000007, 0x00000002, 0x00040048,
    0x00000007, 0x00000000, 0x00000018, 0x00050048, 0x00000007, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x00000008, 0x00000018, 0x00040047, 0x00000008, 0x00000021, 0x00000004, 0x00040047,
    0x00000008, 0x00000022, 0x00000000, 0x00040047, 0x00000009, 0x00000006, 0x00000004, 0x00030047,
    0x0000000a, 0x00000002, 0x00040048, 0x0000000a, 0x00000000, 0x00000018, 0x00050048, 0x0000000a,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000b, 0x00000018, 0x00040047, 0x0000000b,
    0x00000021, 0x00000001, 0x00040047, 0x0000000b, 0x00000022, 0x00000000, 0x00040047, 0x0000000c,
    0x00000006, 0x00000004, 0x00030047, 0x0000000d, 0x00000002, 0x00040048, 0x0000000d, 0x00000000,
    0x00000018, 0x00050048, 0x0000000d, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000e,
    0x00000018, 0x00040047, 0x0000000e, 0x00000021, 0x00000002, 0x00040047, 0x0000000e, 0x00000022,
    0x00000000, 0x00030047, 0x0000000f, 0x0000002a, 0x00040047, 0x00000010, 0x00000006, 0x00000004,
    0x00030047, 0x00000011, 0x00000002, 0x00040048, 0x00000011, 0x00000000, 0x00000018, 0x00050048,
    0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000012, 0x00000018, 0x00040047,
    0x00000012, 0x00000021, 0x00000003, 0x00040047, 0x00000012, 0x00000022, 0x00000000, 0x00030047,
    0x00000013, 0x0000002a, 0x00030047, 0x00000014, 0x0000002a, 0x00040047, 0x00000015, 0x00000006,
    0x00000004, 0x00030047, 0x00000016, 0x00000002, 0x00040048, 0x00000016, 0x00000000, 0x00000019,
    0x00050048, 0x00000016, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000017, 0x00000019,
    0x00040047, 0x00000017, 0x00000021, 0x00000000, 0x00040047, 0x00000017, 0x00000022, 0x00000000,
    0x00040047, 0x00000018, 0x0000000b, 0x00000019, 0x00020013, 0x00000019, 0x00030021, 0x0000001a,
    0x00000019, 0x00040015, 0x0000001b, 0x00000020, 0x00000000, 0x00040017, 0x0000001c, 0x0000001b,
    0x00000003, 0x00040020, 0x0000001d, 0x00000001, 0x0000001c, 0x0004003b, 0x0000001d, 0x00000003,
    0x00000001, 0x0004002b, 0x0000001b, 0x0000001e, 0x00000000, 0x00040020, 0x0000001f, 0x00000001,
    0x0000001b, 0x00040032, 0x0000001b, 0x00000004, 0x7acf1682, 0x00020014, 0x00000020, 0x00040032,
    0x0000001b, 0x00000005, 0x7acf1681, 0x0003001d, 0x00000006, 0x0000001b, 0x0003001e, 0x00000007,
    0x00000006, 0x00040020, 0x00000021, 0x0000000c, 0x00000007, 0x0004003b, 0x00000021, 0x00000008,
    0x0000000c, 0x00040015, 0x00000022, 0x00000020, 0x00000001, 0x0004002b, 0x00000022, 0x00000023,
    0x00000000, 0x00040020, 0x00000024, 0x0000000c, 0x0000001b, 0x00030016, 0x00000025, 0x00000020,
    0x0003001d, 0x00000009, 0x00000025, 0x0003001e, 0x0000000a, 0x00000009, 0x00040020, 0x00000026,
    0x0000000c, 0x0000000a, 0x0004003b, 0x00000026, 0x0000000b, 0x0000000c, 0x00040020, 0x00000027,
    0x0000000c, 0x00000025, 0x0004002b, 0x00000025, 0x00000028, 0x00000000, 0x0003001d, 0x0000000c,
    0x00000025, 0x0003001e, 0x0000000d, 0x0000000c, 0x00040020, 0x00000029, 0x0000000c, 0x0000000d,
    0x0004003b, 0x00000029, 0x0000000e, 0x0000000c, 0x0003001d, 0x00000010, 0x00000025, 0x0003001e,
    0x00000011, 0x00000010, 0x00040020, 0x0000002a, 0x0000000c, 0x00000011, 0x0004003b, 0x0000002a,
    0x00000012, 0x0000000c, 0x0003001d, 0x00000015, 0x00000025, 0x0003001e, 0x00000016, 0x00000015,
    0x00040020, 0x0000002b, 0x0000000c, 0x00000016, 0x0004003b, 0x0000002b, 0x00000017, 0x0000000c,
    0x0004002b, 0x0000001b, 0x0000002c, 0x00000080, 0x0004002b, 0x0000001b, 0x0000002d, 0x00000001,
    0x0006002c, 0x0000001c, 0x00000018, 0x0000002c, 0x0000002d, 0x0000002d, 0x00050036, 0x00000019,
    0x00000002, 0x00000000, 0x0000001a, 0x000200f8, 0x0000002e, 0x000300f7, 0x0000002f, 0x00000000,
    0x000300fb, 0x0000001e, 0x00000030, 0x000200f8, 0x00000030, 0x00050041, 0x0000001f, 0x00000031,
    0x00000003, 0x0000001e, 0x0004003d, 0x0000001b, 0x00000032, 0x00000031, 0x000500ae, 0x00000020,
    0x00000033, 0x00000032, 0x00000004, 0x000300f7, 0x00000034, 0x00000000, 0x000400fa, 0x00000033,
    0x00000035, 0x00000034, 0x000200f8, 0x00000035, 0x000200f9, 0x0000002f, 0x000200f8, 0x00000034,
    0x00050089, 0x0000001b, 0x00000036, 0x00000032, 0x00000005, 0x00060041, 0x00000024, 0x00000037,
    0x00000008, 0x00000023, 0x00000036, 0x0004003d, 0x0000001b, 0x00000038, 0x00000037, 0x000500b0,
    0x00000020, 0x00000039, 0x00000038, 0x00000005, 0x000300f7, 0x0000003a, 0x00000000, 0x000400fa,
    0x00000039, 0x0000003b, 0x0000003c, 0x000200f8, 0x0000003b, 0x00050082, 0x0000001b, 0x0000003d,
    0x00000032, 0x00000036, 0x00050080, 0x0000001b, 0x0000003e, 0x0000003d, 0x00000038, 0x00060041,
    0x00000027, 0x0000003f, 0x0000000b, 0x00000023, 0x0000003e, 0x0004003d, 0x00000025, 0x00000040,
    0x0000003f, 0x000200f9, 0x0000003a, 0x000200f8, 0x0000003c, 0x000200f9, 0x0000003a, 0x000200f8,
    0x0000003a, 0x000700f5, 0x00000025, 0x00000041, 0x00000040, 0x0000003b, 0x00000028, 0x0000003c,
    0x00060041, 0x00000027, 0x00000042, 0x0000000b, 0x00000023, 0x00000032, 0x0004003d, 0x00000025,
    0x00000043, 0x00000042, 0x00060041, 0x00000027, 0x00000044, 0x0000000e, 0x00000023, 0x00000036,
    0x0004003d, 0x00000025, 0x00000045, 0x00000044, 0x00050085, 0x00000025, 0x0000000f, 0x00000043,
    0x00000045, 0x00060041, 0x00000027, 0x00000046, 0x00000012, 0x00000023, 0x00000036, 0x0004003d,
    0x00000025, 0x00000047, 0x00000046, 0x00050085, 0x00000025, 0x00000013, 0x00000041, 0x00000047,
    0x00050081, 0x00000025, 0x00000014, 0x0000000f, 0x00000013, 0x00060041, 0x00000027, 0x00000048,
    0x00000017, 0x00000023, 0x00000032, 0x0003003e, 0x00000048, 0x00000014, 0x000200f9, 0x0000002f,
    0x000200f8, 0x0000002f, 0x000100fd, 0x00010038,
};

// #version 450
// layout(local_size_x = 128) in;
// layout(constant_id = 0) const uint WIDTH = 0x7acf1681u;
// layout(std430,set=0,binding=0) writeonly buffer Out { uint outv[]; };
// layout(std430,set=0,binding=1) readonly buffer X { float x[]; };
// shared float tops[128];
// shared uint bests[128];
// bool better(float a,uint ai,float b,uint bi) { return a > b || (a == b && ai < bi); }
// void main() {
//     uint t = gl_LocalInvocationID.x;
//     float top = uintBitsToFloat(0xff800000u);
//     uint best = 0xffffffffu;
//     for (uint i = t; i < WIDTH; i += 128u) {
//         float value = x[i];
//         if (better(value,i,top,best)) { top = value; best = i; }
//     }
//     tops[t] = top; bests[t] = best;
//     barrier();
//     for (uint stride = 64u; stride > 0u; stride >>= 1u) {
//         if (t < stride && better(tops[t+stride],bests[t+stride],tops[t],bests[t])) {
//             tops[t] = tops[t+stride]; bests[t] = bests[t+stride];
//         }
//         barrier();
//     }
//     if (t == 0u) outv[0] = bests[0] == 0xffffffffu ? 0u : bests[0];
// }
const argmax_spirv = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x00000071, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00060010, 0x00000002,
    0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x00000003, 0x0000000b, 0x0000001b,
    0x00040047, 0x00000004, 0x00000001, 0x00000000, 0x00040047, 0x00000005, 0x00000006, 0x00000004,
    0x00030047, 0x00000006, 0x00000002, 0x00040048, 0x00000006, 0x00000000, 0x00000018, 0x00050048,
    0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000007, 0x00000018, 0x00040047,
    0x00000007, 0x00000021, 0x00000001, 0x00040047, 0x00000007, 0x00000022, 0x00000000, 0x00040047,
    0x00000008, 0x00000006, 0x00000004, 0x00030047, 0x00000009, 0x00000002, 0x00040048, 0x00000009,
    0x00000000, 0x00000019, 0x00050048, 0x00000009, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
    0x0000000a, 0x00000019, 0x00040047, 0x0000000a, 0x00000021, 0x00000000, 0x00040047, 0x0000000a,
    0x00000022, 0x00000000, 0x00040047, 0x0000000b, 0x0000000b, 0x00000019, 0x00020013, 0x0000000c,
    0x00030021, 0x0000000d, 0x0000000c, 0x00030016, 0x0000000e, 0x00000020, 0x00040015, 0x0000000f,
    0x00000020, 0x00000000, 0x00020014, 0x00000010, 0x00040017, 0x00000011, 0x0000000f, 0x00000003,
    0x00040020, 0x00000012, 0x00000001, 0x00000011, 0x0004003b, 0x00000012, 0x00000003, 0x00000001,
    0x0004002b, 0x0000000f, 0x00000013, 0x00000000, 0x00040020, 0x00000014, 0x00000001, 0x0000000f,
    0x0004002b, 0x0000000e, 0x00000015, 0xff800000, 0x0004002b, 0x0000000f, 0x00000016, 0xffffffff,
    0x00040032, 0x0000000f, 0x00000004, 0x7acf1681, 0x0003001d, 0x00000005, 0x0000000e, 0x0003001e,
    0x00000006, 0x00000005, 0x00040020, 0x00000017, 0x0000000c, 0x00000006, 0x0004003b, 0x00000017,
    0x00000007, 0x0000000c, 0x00040015, 0x00000018, 0x00000020, 0x00000001, 0x0004002b, 0x00000018,
    0x00000019, 0x00000000, 0x00040020, 0x0000001a, 0x0000000c, 0x0000000e, 0x0004002b, 0x0000000f,
    0x0000001b, 0x00000080, 0x0004001c, 0x0000001c, 0x0000000e, 0x0000001b, 0x00040020, 0x0000001d,
    0x00000004, 0x0000001c, 0x0004003b, 0x0000001d, 0x0000001e, 0x00000004, 0x00040020, 0x0000001f,
    0x00000004, 0x0000000e, 0x0004001c, 0x00000020, 0x0000000f, 0x0000001b, 0x00040020, 0x00000021,
    0x00000004, 0x00000020, 0x0004003b, 0x00000021, 0x00000022, 0x00000004, 0x00040020, 0x00000023,
    0x00000004, 0x0000000f, 0x0004002b, 0x0000000f, 0x00000024, 0x00000002, 0x0004002b, 0x0000000f,
    0x00000025, 0x00000108, 0x0004002b, 0x0000000f, 0x00000026, 0x00000040, 0x0004002b, 0x0000000f,
    0x00000027, 0x00000001, 0x0003001d, 0x00000008, 0x0000000f, 0x0003001e, 0x00000009, 0x00000008,
    0x00040020, 0x00000028, 0x0000000c, 0x00000009, 0x0004003b, 0x00000028, 0x0000000a, 0x0000000c,
    0x00040020, 0x00000029, 0x0000000c, 0x0000000f, 0x0006002c, 0x00000011, 0x0000000b, 0x0000001b,
    0x00000027, 0x00000027, 0x00050036, 0x0000000c, 0x00000002, 0x00000000, 0x0000000d, 0x000200f8,
    0x0000002a, 0x00050041, 0x00000014, 0x0000002b, 0x00000003, 0x00000013, 0x0004003d, 0x0000000f,
    0x0000002c, 0x0000002b, 0x000200f9, 0x0000002d, 0x000200f8, 0x0000002d, 0x000700f5, 0x0000000f,
    0x0000002e, 0x00000016, 0x0000002a, 0x0000002f, 0x00000030, 0x000700f5, 0x0000000e, 0x00000031,
    0x00000015, 0x0000002a, 0x00000032, 0x00000030, 0x000700f5, 0x0000000f, 0x00000033, 0x0000002c,
    0x0000002a, 0x00000034, 0x00000030, 0x000500b0, 0x00000010, 0x00000035, 0x00000033, 0x00000004,
    0x000400f6, 0x00000036, 0x00000030, 0x00000000, 0x000400fa, 0x00000035, 0x00000037, 0x00000036,
    0x000200f8, 0x00000037, 0x00060041, 0x0000001a, 0x00000038, 0x00000007, 0x00000019, 0x00000033,
    0x0004003d, 0x0000000e, 0x00000039, 0x00000038, 0x000500ba, 0x00000010, 0x0000003a, 0x00000039,
    0x00000031, 0x000400a8, 0x00000010, 0x0000003b, 0x0000003a, 0x000300f7, 0x0000003c, 0x00000000,
    0x000400fa, 0x0000003b, 0x0000003d, 0x0000003c, 0x000200f8, 0x0000003d, 0x000500b4, 0x00000010,
    0x0000003e, 0x00000039, 0x00000031, 0x000500b0, 0x00000010, 0x0000003f, 0x00000033, 0x0000002e,
    0x000500a7, 0x00000010, 0x00000040, 0x0000003e, 0x0000003f, 0x000200f9, 0x0000003c, 0x000200f8,
    0x0000003c, 0x000700f5, 0x00000010, 0x00000041, 0x0000003a, 0x00000037, 0x00000040, 0x0000003d,
    0x000600a9, 0x0000000f, 0x0000002f, 0x00000041, 0x00000033, 0x0000002e, 0x000600a9, 0x0000000e,
    0x00000032, 0x00000041, 0x00000039, 0x00000031, 0x000200f9, 0x00000030, 0x000200f8, 0x00000030,
    0x00050080, 0x0000000f, 0x00000034, 0x00000033, 0x0000001b, 0x000200f9, 0x0000002d, 0x000200f8,
    0x00000036, 0x00050041, 0x0000001f, 0x00000042, 0x0000001e, 0x0000002c, 0x0003003e, 0x00000042,
    0x00000031, 0x00050041, 0x00000023, 0x00000043, 0x00000022, 0x0000002c, 0x0003003e, 0x00000043,
    0x0000002e, 0x000400e0, 0x00000024, 0x00000024, 0x00000025, 0x000200f9, 0x00000044, 0x000200f8,
    0x00000044, 0x000700f5, 0x0000000f, 0x00000045, 0x00000026, 0x00000036, 0x00000046, 0x00000047,
    0x000500ac, 0x00000010, 0x00000048, 0x00000045, 0x00000013, 0x000400f6, 0x00000049, 0x00000047,
    0x00000000, 0x000400fa, 0x00000048, 0x0000004a, 0x00000049, 0x000200f8, 0x0000004a, 0x000500b0,
    0x00000010, 0x0000004b, 0x0000002c, 0x00000045, 0x000300f7, 0x0000004c, 0x00000000, 0x000400fa,
    0x0000004b, 0x0000004d, 0x0000004c, 0x000200f8, 0x0000004d, 0x00050080, 0x0000000f, 0x0000004e,
    0x0000002c, 0x00000045, 0x00050041, 0x0000001f, 0x0000004f, 0x0000001e, 0x0000004e, 0x0004003d,
    0x0000000e, 0x00000050, 0x0000004f, 0x00050041, 0x00000023, 0x00000051, 0x00000022, 0x0000004e,
    0x0004003d, 0x0000000f, 0x00000052, 0x00000051, 0x0004003d, 0x0000000e, 0x00000053, 0x00000042,
    0x0004003d, 0x0000000f, 0x00000054, 0x00000043, 0x000500ba, 0x00000010, 0x00000055, 0x00000050,
    0x00000053, 0x000400a8, 0x00000010, 0x00000056, 0x00000055, 0x000300f7, 0x00000057, 0x00000000,
    0x000400fa, 0x00000056, 0x00000058, 0x00000057, 0x000200f8, 0x00000058, 0x000500b4, 0x00000010,
    0x00000059, 0x00000050, 0x00000053, 0x000500b0, 0x00000010, 0x0000005a, 0x00000052, 0x00000054,
    0x000500a7, 0x00000010, 0x0000005b, 0x00000059, 0x0000005a, 0x000200f9, 0x00000057, 0x000200f8,
    0x00000057, 0x000700f5, 0x00000010, 0x0000005c, 0x00000055, 0x0000004d, 0x0000005b, 0x00000058,
    0x000200f9, 0x0000004c, 0x000200f8, 0x0000004c, 0x000700f5, 0x00000010, 0x0000005d, 0x0000004b,
    0x0000004a, 0x0000005c, 0x00000057, 0x000300f7, 0x0000005e, 0x00000000, 0x000400fa, 0x0000005d,
    0x0000005f, 0x0000005e, 0x000200f8, 0x0000005f, 0x00050080, 0x0000000f, 0x00000060, 0x0000002c,
    0x00000045, 0x00050041, 0x0000001f, 0x00000061, 0x0000001e, 0x00000060, 0x0004003d, 0x0000000e,
    0x00000062, 0x00000061, 0x0003003e, 0x00000042, 0x00000062, 0x00050041, 0x00000023, 0x00000063,
    0x00000022, 0x00000060, 0x0004003d, 0x0000000f, 0x00000064, 0x00000063, 0x0003003e, 0x00000043,
    0x00000064, 0x000200f9, 0x0000005e, 0x000200f8, 0x0000005e, 0x000400e0, 0x00000024, 0x00000024,
    0x00000025, 0x000200f9, 0x00000047, 0x000200f8, 0x00000047, 0x000500c2, 0x0000000f, 0x00000046,
    0x00000045, 0x00000027, 0x000200f9, 0x00000044, 0x000200f8, 0x00000049, 0x000500aa, 0x00000010,
    0x00000065, 0x0000002c, 0x00000013, 0x000300f7, 0x00000066, 0x00000000, 0x000400fa, 0x00000065,
    0x00000067, 0x00000066, 0x000200f8, 0x00000067, 0x00050041, 0x00000023, 0x00000068, 0x00000022,
    0x00000019, 0x0004003d, 0x0000000f, 0x00000069, 0x00000068, 0x000500aa, 0x00000010, 0x0000006a,
    0x00000069, 0x00000016, 0x000300f7, 0x0000006b, 0x00000000, 0x000400fa, 0x0000006a, 0x0000006c,
    0x0000006d, 0x000200f8, 0x0000006c, 0x000200f9, 0x0000006b, 0x000200f8, 0x0000006d, 0x0004003d,
    0x0000000f, 0x0000006e, 0x00000068, 0x000200f9, 0x0000006b, 0x000200f8, 0x0000006b, 0x000700f5,
    0x0000000f, 0x0000006f, 0x00000013, 0x0000006c, 0x0000006e, 0x0000006d, 0x00060041, 0x00000029,
    0x00000070, 0x0000000a, 0x00000019, 0x00000019, 0x0003003e, 0x00000070, 0x0000006f, 0x000200f9,
    0x00000066, 0x000200f8, 0x00000066, 0x000100fd, 0x00010038,
};
