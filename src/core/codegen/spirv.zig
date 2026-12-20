//! Direct SPIR-V 1.3, Vulkan 1.1 compute. Only Shader capability is needed:
//! half and quantized values are unpacked from u32 storage, not optional types.
const std = @import("std");
const contract = @import("msl.zig");
const quant_codec = @import("zord_core").quant_codec;
pub const KernelSpec = contract.KernelSpec;
pub const CodegenSpec = contract.CodegenSpec;
const ir = contract.ir;
const Allocator = std.mem.Allocator;
const Error = contract.Error || Allocator.Error;
const Id = u32;

pub const entry_point = contract.entry_point;
/// Default per-invocation local size; cooperative kernels use dispatch().local.
pub const local_size = [3]u32{ 64, 1, 1 };

/// The grid and local size must come from the same spec passed to emit().
pub fn dispatch(spec: KernelSpec) contract.Error!contract.Dispatch {
    return dispatchCodegen(spec.codegen());
}

pub fn dispatchCodegen(spec: CodegenSpec) contract.Error!contract.Dispatch {
    const count = try workItems(spec);
    if (Trellis.fromSpec(spec)) |p| return p.dispatch();
    if (spec == .reduce_norm and spec.reduce_norm.kind == .argmax and spec.reduce_norm.width >= 4096) return argmaxDispatch(spec.reduce_norm);
    if (spec == .matvec_quant) {
        if (matvecGeometry(spec.matvec_quant)) |mv| return mv.dispatch();
    }
    if (spec == .matmul_tiled) {
        if (matmulGeometry(spec.matmul_tiled)) |mm| return mm.dispatch();
    }
    if (spec == .orth_transform) return orthDispatch(spec.orth_transform);
    return .{ .groups = grid(count), .local = local_size };
}

fn ceilDiv(x: u32, y: u32) u32 {
    return x / y + @intFromBool(x % y != 0);
}

fn grid(count: u32) [3]u32 {
    // Vulkan guarantees at least 65535 workgroups in each dimension. All
    // validated u32 indexing fits in two dimensions with 64 threads/group.
    const limit = 65535;
    const groups = ceilDiv(count, local_size[0]);
    const y = ceilDiv(groups, limit);
    const x = ceilDiv(groups, y);
    const max_groups = std.math.maxInt(u32) / local_size[0] + 1;
    // Right at the u32 boundary choose an exact product: even tail invocations
    // need representable flat indices for the kernel's bounds guard.
    return if (x * y <= max_groups) .{ x, y, 1 } else .{ 32768, max_groups / 32768, 1 };
}

fn workgroupGrid(groups: u32) [3]u32 {
    const y = ceilDiv(groups, 65535);
    return .{ ceilDiv(groups, y), y, 1 };
}

fn orthDispatch(p: contract.OrthTransform) contract.Dispatch {
    return .{ .groups = workgroupGrid(p.rows), .local = .{ p.width(), 1, 1 } };
}

const MatvecGeometry = struct {
    rows: u32,
    lanes: u32,
    units: u32,
    groups: u32,

    fn dispatch(mv: MatvecGeometry) contract.Dispatch {
        // Unlike the per-invocation grid, this flattens workgroups, not lanes.
        // Validation bounds N below 2^31 (at least two weight bytes per row).
        return .{ .groups = workgroupGrid(mv.groups), .local = .{ mv.rows * mv.lanes, 1, 1 } };
    }
};

// A unit shares packed payload/metadata loads for two or more weights. The
// block formats are validated to have no partial units; use pairs for dense
// 16-bit weights only when all row starts are word-aligned and K is even.
fn matvecUnit(codec: contract.CodecId, k: u32) u32 {
    return switch (codec) {
        .f16, .bf16 => if (k >= 32 and k % 2 == 0) 2 else 1,
        .gguf_q4_k, .gguf_q6_k => 8,
        .gguf_q4_0 => 4,
        .gguf_q8_0 => 2,
        else => 1,
    };
}

fn matvecGeometry(p: contract.Matvec) ?MatvecGeometry {
    const automatic = p.rows_per_wg == 1 and p.split_k == 1;
    if (automatic and p.k <= 16) return null;
    const default_rows: u32 = if (p.n >= 1024) 4 else if (p.n >= 256) 2 else 1;
    const rows = @min(p.n, if (automatic) default_rows else p.rows_per_wg);
    const units = p.k / matvecUnit(p.codec_id, p.k);
    // The split multiplies lanes per row (within one workgroup, not across
    // dispatches), saturating at useful K work or the workgroup budget. Leave
    // room for a split to enlarge the K dimension. The cap is Vulkan's
    // guaranteed minimum maxComputeWorkGroupInvocations, not a subgroup size.
    const budget = 128 / rows;
    const preferred: u32 = if (units >= 64) 16 else if (units >= 16) 8 else 4;
    const base = @min(preferred, budget / 2);
    const lanes = @min(units, budget, base * @min(p.split_k, budget));
    return .{ .rows = rows, .lanes = lanes, .units = units, .groups = ceilDiv(p.n, rows) };
}

const MatmulGeometry = struct {
    m: u32,
    n: u32,
    k: u32,
    groups_n: u32,
    groups: u32,

    fn dispatch(mm: MatmulGeometry) contract.Dispatch {
        return .{ .groups = workgroupGrid(mm.groups), .local = .{ mm.m * mm.n, 1, 1 } };
    }
};

fn matmulGeometry(p: contract.Matmul) ?MatmulGeometry {
    // Use shared tiles only when both dimensions offer reuse. Clamp requests
    // to the Vulkan minima for workgroup invocations and shared memory.
    // Avoid barrier overhead on small default requests; explicit tuning
    // choices can select shared tiles on small or ragged shapes too.
    const default_tiles = p.tile_m == 4 and p.tile_n == 8 and p.tile_k == 32;
    if (default_tiles and (p.m < 8 or @as(u64, p.m) * p.n * p.k < 1 << 20)) return null;
    const n: u32 = @min(p.n, p.tile_n, 64);
    const m: u32 = @min(p.m, p.tile_m, 128 / n);
    const k: u32 = @min(p.k, p.tile_k, 32);
    if (m < 2 or n < 2 or k < 8) return null;
    const groups_n = ceilDiv(p.n, n);
    return .{ .m = m, .n = n, .k = k, .groups_n = groups_n, .groups = ceilDiv(p.m, m) * groups_n };
}

test "matvec workgroup dimensions use shape and requested tuning" {
    var spec: KernelSpec = .{ .matvec_quant = .{ .codec_id = .gguf_q4_k, .n = 4097, .k = 4096 } };
    var launch = try dispatch(spec);
    try std.testing.expectEqual([3]u32{ 1025, 1, 1 }, launch.groups);
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, launch.local);
    spec.matvec_quant.rows_per_wg = 2;
    launch = try dispatch(spec);
    try std.testing.expectEqual([3]u32{ 2049, 1, 1 }, launch.groups);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, launch.local);
    spec.matvec_quant.split_k = 3;
    launch = try dispatch(spec);
    try std.testing.expectEqual([3]u32{ 2049, 1, 1 }, launch.groups);
    try std.testing.expectEqual([3]u32{ 96, 1, 1 }, launch.local);
    spec.matvec_quant.split_k = 4096;
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, (try dispatch(spec)).local);
}

test "matvec tiles wide output without changing row stride" {
    const spec: KernelSpec = .{ .matvec_quant = .{ .codec_id = .gguf_q6_k, .n = 65537, .k = 256, .rows_per_wg = 1, .split_k = 3 } };
    const launch = try dispatch(spec);
    try std.testing.expectEqual([3]u32{ 32769, 2, 1 }, launch.groups);
    try std.testing.expectEqual([3]u32{ 24, 1, 1 }, launch.local);
}

fn workItems(spec: CodegenSpec) contract.Error!u32 {
    const n = try spec.outputLen();
    return switch (spec) {
        .probe_bandwidth => n / 4 + @intFromBool(n % 4 != 0),
        .reduce_norm => |p| if (p.kind == .max_pool2d) n else p.rows,
        .sdpa_decode => |p| p.q_heads,
        .sdpa => |p| p.queries * p.q_heads * (if (p.pass == .partial) p.splits else @as(u32, 1)),
        .orth_transform => |p| p.rows,
        .scan_linear => |p| p.channels,
        .fft => |p| (try p.layout()).work_items,
        .tensor => |p| p.workItems(n),
        else => n,
    };
}

// Numeric assignments are from the SPIR-V 1.3 and GLSL.std.450 grammars.
const Op = enum(u16) {
    ext_inst_import = 11,
    ext_inst = 12,
    memory_model = 14,
    entry_point = 15,
    execution_mode = 16,
    capability = 17,
    type_void = 19,
    type_bool = 20,
    type_int = 21,
    type_float = 22,
    type_vector = 23,
    type_array = 28,
    type_runtime_array = 29,
    type_struct = 30,
    type_pointer = 32,
    type_function = 33,
    constant = 43,
    function = 54,
    function_end = 56,
    variable = 59,
    load = 61,
    store = 62,
    access_chain = 65,
    decorate = 71,
    member_decorate = 72,
    vector_extract_dynamic = 77,
    composite_construct = 80,
    composite_extract = 81,
    copy_object = 83,
    f_to_u = 109,
    s_to_f = 111,
    u_to_f = 112,
    bitcast = 124,
    fnegate = 127,
    iadd = 128,
    fadd = 129,
    isub = 130,
    fsub = 131,
    imul = 132,
    fmul = 133,
    udiv = 134,
    fdiv = 136,
    umul_extended = 151,
    umod = 137,
    logical_or = 166,
    logical_and = 167,
    select = 169,
    iequal = 170,
    inot_equal = 171,
    ugt = 172,
    uge = 174,
    ult = 176,
    slt = 177,
    ford_equal = 180,
    funord_not_equal = 183,
    ford_lt = 184,
    ford_gt = 186,
    shift_right_logical = 194,
    shift_left_logical = 196,
    bit_or = 197,
    bit_xor = 198,
    bit_and = 199,
    bit_reverse = 204,
    bit_count = 205,
    control_barrier = 224,
    merge_value = 245,
    loop_merge = 246,
    selection_merge = 247,
    label = 248,
    branch = 249,
    branch_conditional = 250,
    ret = 253,
    subgroup_shuffle = 345,
    subgroup_shuffle_xor = 346,
};

const Ext = enum(u32) {
    abs = 4,
    floor = 8,
    ceil = 9,
    sin = 13,
    cos = 14,
    tanh = 21,
    pow = 26,
    exp = 27,
    log = 28,
    sqrt = 31,
    rsqrt = 32,
    fmin = 37,
    fmax = 40,
    fclamp = 43,
    fma = 50,
    pack_half2 = 58,
    unpack_half2 = 62,
};

const Storage = enum(u32) { input = 1, workgroup = 4, function = 7, push_constant = 9, storage_buffer = 12 };
const Decoration = enum(u32) {
    block = 2,
    array_stride = 6,
    built_in = 11,
    non_writable = 24,
    binding = 33,
    descriptor_set = 34,
    offset = 35,
    no_contraction = 42,
};

const Stream = struct {
    words: std.ArrayList(u32) = .empty,

    fn ins(s: *Stream, a: Allocator, op: Op, leading: []const u32, operands: []const u32) Allocator.Error!void {
        const count = 1 + leading.len + operands.len;
        std.debug.assert(count < 65536);
        try s.words.ensureUnusedCapacity(a, count);
        s.words.appendAssumeCapacity((@as(u32, @intCast(count)) << 16) | @backingInt(op));
        s.words.appendSliceAssumeCapacity(leading);
        s.words.appendSliceAssumeCapacity(operands);
    }

    fn string(s: *Stream, a: Allocator, op: Op, leading: []const u32, text: []const u8, trailing: []const u32) Allocator.Error!void {
        const count = 1 + leading.len + text.len / 4 + 1 + trailing.len;
        std.debug.assert(count < 65536);
        try s.words.ensureUnusedCapacity(a, count);
        s.words.appendAssumeCapacity((@as(u32, @intCast(count)) << 16) | @backingInt(op));
        s.words.appendSliceAssumeCapacity(leading);
        // Encode strings in SPIR-V little-endian word order on any host.
        for (0..text.len / 4 + 1) |i| {
            var word: u32 = 0;
            for (0..4) |j| {
                const byte = i * 4 + j;
                if (byte < text.len) word |= @as(u32, text[byte]) << @as(u5, @intCast(j * 8));
            }
            s.words.appendAssumeCapacity(word);
        }
        s.words.appendSliceAssumeCapacity(trailing);
    }
};

const Scalar = enum { uint, sint, float, boolean };
const BufferKind = enum { uint, float };
const BufferType = struct { scalar_ptr: Id, struct_ptr: Id, scalar: Id };
const Buffer = struct { layout: BufferType, variable: Id };
const FloatArray = struct { scalar_ptr: Id, variable: Id };
const Value = struct { ty: Id, id: Id };
const ConstantKey = struct { ty: Id, bits: u32 };
const Loop = struct {
    header: Id,
    continuing: Id,
    end: Id,
    index: Id,
    next_index: Id,
    slots: [16]struct { ty: Id, id: Id, next: Id } = undefined,
    count: usize,

    fn get(self: Loop, i: usize) Id {
        return self.slots[i].id;
    }
};
const Selection = struct { from: Id, merge: Id };

/// The builder keeps independent logical-layout streams so constants and
/// declarations may be interned while assembling structured function bodies.
pub const SpirvBuilder = struct {
    allocator: Allocator,
    next_id: Id = 1,
    preamble: Stream = .{},
    annotations: Stream = .{},
    declarations: Stream = .{},
    functions: Stream = .{},
    constants: std.AutoHashMapUnmanaged(ConstantKey, Id) = .empty,
    ty_void: Id = undefined,
    ty_bool: Id = undefined,
    ty_u32: Id = undefined,
    ty_i32: Id = undefined,
    ty_f32: Id = undefined,
    ty_v2f: Id = undefined,
    ty_v3u: Id = undefined,
    ty_function: Id = undefined,
    ext_import: Id = undefined,
    buffer_u32: BufferType = undefined,
    buffer_f32: BufferType = undefined,
    local_index: Id = undefined,
    subgroup_index: Id = undefined,
    private_state: FloatArray = undefined,
    current_label: Id = undefined,

    fn deinit(b: *SpirvBuilder) void {
        b.preamble.words.deinit(b.allocator);
        b.annotations.words.deinit(b.allocator);
        b.declarations.words.deinit(b.allocator);
        b.functions.words.deinit(b.allocator);
        b.constants.deinit(b.allocator);
    }

    fn id(b: *SpirvBuilder) Id {
        const next = b.next_id;
        b.next_id += 1;
        return next;
    }
    fn typ(b: *SpirvBuilder, op: Op, operands: []const u32) !Id {
        const result_id = b.id();
        try b.declarations.ins(b.allocator, op, &.{result_id}, operands);
        return result_id;
    }
    fn declResult(b: *SpirvBuilder, op: Op, ty: Id, operands: []const u32) !Id {
        const result_id = b.id();
        try b.declarations.ins(b.allocator, op, &.{ ty, result_id }, operands);
        return result_id;
    }
    fn instruction(b: *SpirvBuilder, op: Op, operands: []const u32) !void {
        try b.functions.ins(b.allocator, op, &.{}, operands);
    }
    fn result(b: *SpirvBuilder, op: Op, ty: Id, operands: []const u32) !Id {
        const result_id = b.id();
        try b.functions.ins(b.allocator, op, &.{ ty, result_id }, operands);
        return result_id;
    }
    fn decorate(b: *SpirvBuilder, target: Id, decoration: Decoration, operands: []const u32) !void {
        try b.annotations.ins(b.allocator, .decorate, &.{ target, @backingInt(decoration) }, operands);
    }
    fn makeBufferType(b: *SpirvBuilder, scalar: Id) !BufferType {
        const array = try b.typ(.type_runtime_array, &.{scalar});
        try b.decorate(array, .array_stride, &.{4});
        const block = try b.typ(.type_struct, &.{array});
        try b.decorate(block, .block, &.{});
        try b.annotations.ins(b.allocator, .member_decorate, &.{ block, 0, @backingInt(Decoration.offset) }, &.{0});
        return .{
            .scalar = scalar,
            .scalar_ptr = try b.typ(.type_pointer, &.{ @backingInt(Storage.storage_buffer), scalar }),
            .struct_ptr = try b.typ(.type_pointer, &.{ @backingInt(Storage.storage_buffer), block }),
        };
    }
    fn buffer(b: *SpirvBuilder, kind: BufferKind, binding: u32, readonly: bool) !Buffer {
        const layout = switch (kind) {
            .uint => b.buffer_u32,
            .float => b.buffer_f32,
        };
        return .{ .layout = layout, .variable = try b.bufferVariable(layout.struct_ptr, binding, readonly) };
    }
    fn bufferVariable(b: *SpirvBuilder, struct_ptr: Id, binding: u32, readonly: bool) !Id {
        const variable = try b.declResult(.variable, struct_ptr, &.{@backingInt(Storage.storage_buffer)});
        try b.decorate(variable, .descriptor_set, &.{0});
        try b.decorate(variable, .binding, &.{binding});
        if (readonly) try b.decorate(variable, .non_writable, &.{});
        return variable;
    }
    fn pushU32(b: *SpirvBuilder) !Id {
        const storage = @backingInt(Storage.push_constant);
        const block = try b.typ(.type_struct, &.{b.ty_u32});
        try b.decorate(block, .block, &.{});
        try b.annotations.ins(b.allocator, .member_decorate, &.{ block, 0, @backingInt(Decoration.offset) }, &.{0});
        const block_ptr = try b.typ(.type_pointer, &.{ storage, block });
        const uint_ptr = try b.typ(.type_pointer, &.{ storage, b.ty_u32 });
        const variable = try b.declResult(.variable, block_ptr, &.{storage});
        const pointer = try b.result(.access_chain, uint_ptr, &.{ variable, try b.u(0) });
        return b.result(.load, b.ty_u32, &.{pointer});
    }
    fn floatArray(b: *SpirvBuilder, kind: Storage, count: u32) !FloatArray {
        return b.scalarArray(b.ty_f32, kind, count);
    }
    fn scalarArray(b: *SpirvBuilder, scalar: Id, kind: Storage, count: u32) !FloatArray {
        const storage = @backingInt(kind);
        const array = try b.typ(.type_array, &.{ scalar, try b.u(count) });
        const ptr = try b.typ(.type_pointer, &.{ storage, array });
        const scalar_ptr = try b.typ(.type_pointer, &.{ storage, scalar });
        const variable = if (kind == .function)
            try b.result(.variable, ptr, &.{storage})
        else
            try b.declResult(.variable, ptr, &.{storage});
        return .{ .scalar_ptr = scalar_ptr, .variable = variable };
    }
    fn floatAddress(b: *SpirvBuilder, mem: FloatArray, index: Id) !Id {
        return b.result(.access_chain, mem.scalar_ptr, &.{ mem.variable, index });
    }
    fn readFloat(b: *SpirvBuilder, mem: FloatArray, index: Id) !Id {
        return b.result(.load, b.ty_f32, &.{try b.floatAddress(mem, index)});
    }
    fn writeFloat(b: *SpirvBuilder, mem: FloatArray, index: Id, value: Id) !void {
        try b.instruction(.store, &.{ try b.floatAddress(mem, index), value });
    }
    fn workgroupBarrier(b: *SpirvBuilder) !void {
        const scope = try b.u(2); // Workgroup execution and memory scope
        try b.instruction(.control_barrier, &.{ scope, scope, try b.u(0x108) }); // AcquireRelease | WorkgroupMemory
    }
    fn start(b: *SpirvBuilder, launch: contract.Dispatch, cooperative: bool, private_count: u32) !Id {
        return b.startWithLane(launch, cooperative, private_count, false);
    }

    fn startWithLane(b: *SpirvBuilder, launch: contract.Dispatch, cooperative: bool, private_count: u32, shuffle: bool) !Id {
        try b.preamble.ins(b.allocator, .capability, &.{1}, &.{}); // Shader
        if (shuffle) {
            try b.preamble.ins(b.allocator, .capability, &.{61}, &.{}); // GroupNonUniform
            try b.preamble.ins(b.allocator, .capability, &.{65}, &.{}); // GroupNonUniformShuffle
        }
        b.ext_import = b.id();
        try b.preamble.string(b.allocator, .ext_inst_import, &.{b.ext_import}, "GLSL.std.450", &.{});
        try b.preamble.ins(b.allocator, .memory_model, &.{ 0, 1 }, &.{}); // Logical GLSL450
        b.ty_void = try b.typ(.type_void, &.{});
        b.ty_bool = try b.typ(.type_bool, &.{});
        b.ty_u32 = try b.typ(.type_int, &.{ 32, 0 });
        b.ty_i32 = try b.typ(.type_int, &.{ 32, 1 });
        b.ty_f32 = try b.typ(.type_float, &.{32});
        b.ty_v2f = try b.typ(.type_vector, &.{ b.ty_f32, 2 });
        b.ty_v3u = try b.typ(.type_vector, &.{ b.ty_u32, 3 });
        b.ty_function = try b.typ(.type_function, &.{b.ty_void});
        const input_ptr = try b.typ(.type_pointer, &.{ @backingInt(Storage.input), b.ty_v3u });
        const invocation = try b.declResult(.variable, input_ptr, &.{@backingInt(Storage.input)});
        try b.decorate(invocation, .built_in, &.{if (cooperative) 26 else 28}); // WorkgroupId / GlobalInvocationId
        var interface = [3]Id{ invocation, undefined, undefined };
        const multiple_subgroups = shuffle and launch.local[0] > 32;
        if (cooperative) {
            const index_ptr = try b.typ(.type_pointer, &.{ @backingInt(Storage.input), b.ty_u32 });
            interface[1] = try b.declResult(.variable, index_ptr, &.{@backingInt(Storage.input)});
            try b.decorate(interface[1], .built_in, &.{if (shuffle) 41 else 29}); // SubgroupLocalInvocationId / LocalInvocationIndex
            if (multiple_subgroups) {
                interface[2] = try b.declResult(.variable, index_ptr, &.{@backingInt(Storage.input)});
                try b.decorate(interface[2], .built_in, &.{40}); // SubgroupId
            }
        }
        b.buffer_f32 = try b.makeBufferType(b.ty_f32);
        b.buffer_u32 = try b.makeBufferType(b.ty_u32);
        const main = b.id();
        try b.preamble.string(b.allocator, .entry_point, &.{ 5, main }, entry_point, interface[0..if (multiple_subgroups) 3 else if (cooperative) 2 else 1]); // GLCompute
        try b.preamble.ins(b.allocator, .execution_mode, &.{ main, 17 }, &launch.local); // LocalSize
        try b.instruction(.function, &.{ b.ty_void, main, 0, b.ty_function });
        try b.label(b.id());
        // Function-storage variables must precede all other entry-block instructions.
        if (private_count != 0) b.private_state = try b.floatArray(.function, private_count);
        if (cooperative) b.local_index = try b.result(.load, b.ty_u32, &.{interface[1]});
        if (shuffle) b.subgroup_index = if (multiple_subgroups) try b.result(.load, b.ty_u32, &.{interface[2]}) else try b.u(0);
        const ids = try b.result(.load, b.ty_v3u, &.{invocation});
        const x = try b.result(.composite_extract, b.ty_u32, &.{ ids, 0 });
        if (launch.groups[1] == 1) return x;
        const y = try b.result(.composite_extract, b.ty_u32, &.{ ids, 1 });
        return b.ui(.iadd, x, try b.imm(.imul, y, launch.groups[0] * if (cooperative) @as(u32, 1) else launch.local[0]));
    }
    fn finish(b: *SpirvBuilder) ![]u32 {
        try b.instruction(.ret, &.{});
        try b.instruction(.function_end, &.{});
        const sections = [_]Stream{ b.preamble, b.annotations, b.declarations, b.functions };
        var len: usize = 5;
        for (sections) |s| len += s.words.items.len;
        const words = try b.allocator.alloc(u32, len);
        words[0..5].* = .{ 0x07230203, 0x00010300, 0, b.next_id, 0 };
        var cursor: usize = 5;
        for (sections) |s| {
            @memcpy(words[cursor..][0..s.words.items.len], s.words.items);
            cursor += s.words.items.len;
        }
        return words;
    }

    fn typeOf(b: *SpirvBuilder, scalar: Scalar) Id {
        return switch (scalar) {
            .uint => b.ty_u32,
            .sint => b.ty_i32,
            .float => b.ty_f32,
            .boolean => b.ty_bool,
        };
    }
    fn literal(b: *SpirvBuilder, ty: Id, bits: u32) !Id {
        if (b.constants.get(.{ .ty = ty, .bits = bits })) |value| return value;
        const value = try b.declResult(.constant, ty, &.{bits});
        try b.constants.put(b.allocator, .{ .ty = ty, .bits = bits }, value);
        return value;
    }
    fn u(b: *SpirvBuilder, bits: u32) !Id {
        return b.literal(b.ty_u32, bits);
    }
    fn f(b: *SpirvBuilder, value: f32) !Id {
        return b.literal(b.ty_f32, @bitCast(value));
    }
    fn label(b: *SpirvBuilder, block: Id) !void {
        try b.instruction(.label, &.{block});
        b.current_label = block;
    }
    fn address(b: *SpirvBuilder, buf: Buffer, index: Id) !Id {
        return b.result(.access_chain, buf.layout.scalar_ptr, &.{ buf.variable, try b.u(0), index });
    }
    fn read(b: *SpirvBuilder, buf: Buffer, index: Id) !Id {
        return b.result(.load, buf.layout.scalar, &.{try b.address(buf, index)});
    }
    fn write(b: *SpirvBuilder, buf: Buffer, index: Id, value: Id) !void {
        try b.instruction(.store, &.{ try b.address(buf, index), value });
    }
    fn ui(b: *SpirvBuilder, op: Op, a: Id, c: Id) !Id {
        return b.result(op, b.ty_u32, &.{ a, c });
    }
    fn imm(b: *SpirvBuilder, op: Op, a: Id, literal_value: u32) !Id {
        return b.ui(op, a, try b.u(literal_value));
    }
    fn fi(b: *SpirvBuilder, op: Op, a: Id, c: Id) !Id {
        return b.result(op, b.ty_f32, &.{ a, c });
    }
    fn cmp(b: *SpirvBuilder, op: Op, a: Id, c: Id) !Id {
        return b.result(op, b.ty_bool, &.{ a, c });
    }
    fn choose(b: *SpirvBuilder, scalar: Scalar, cond: Id, yes: Id, no: Id) !Id {
        return b.result(.select, b.typeOf(scalar), &.{ cond, yes, no });
    }
    fn ext(b: *SpirvBuilder, ty: Id, op: Ext, operands: []const Id) !Id {
        const result_id = b.id();
        try b.functions.ins(b.allocator, .ext_inst, &.{ ty, result_id, b.ext_import, @backingInt(op) }, operands);
        return result_id;
    }
    fn xf(b: *SpirvBuilder, op: Ext, operands: []const Id) !Id {
        return b.ext(b.ty_f32, op, operands);
    }
    fn asFloat(b: *SpirvBuilder, value: Id) !Id {
        return b.result(.u_to_f, b.ty_f32, &.{value});
    }
    fn asUint(b: *SpirvBuilder, value: Id) !Id {
        return b.result(.f_to_u, b.ty_u32, &.{value});
    }
    fn negate(b: *SpirvBuilder, value: Id) !Id {
        return b.result(.fnegate, b.ty_f32, &.{value});
    }

    /// Structured `if (condition)` with the false edge going directly to merge.
    fn ifBegin(b: *SpirvBuilder, condition: Id) !Selection {
        const s: Selection = .{ .from = b.current_label, .merge = b.id() };
        const body = b.id();
        try b.instruction(.selection_merge, &.{ s.merge, 0 });
        try b.instruction(.branch_conditional, &.{ condition, body, s.merge });
        try b.label(body);
        return s;
    }
    fn ifEnd(b: *SpirvBuilder, s: Selection) !void {
        try b.instruction(.branch, &.{s.merge});
        try b.label(s.merge);
    }
    fn ifResult(b: *SpirvBuilder, s: Selection, scalar: Scalar, yes: Id, no: Id) !Id {
        const body = b.current_label;
        try b.ifEnd(s);
        return b.result(.merge_value, b.typeOf(scalar), &.{ yes, body, no, s.from });
    }

    /// Structured counted loop with loop-carried SSA values. IDs used on the
    /// back edge are reserved up front and defined in the continue block.
    fn loopBegin(b: *SpirvBuilder, limit: Id, initial: []const Value) !Loop {
        const pre = b.current_label;
        var l: Loop = .{ .header = b.id(), .continuing = b.id(), .end = b.id(), .index = b.id(), .next_index = b.id(), .count = initial.len };
        std.debug.assert(initial.len <= l.slots.len);
        const body = b.id();
        try b.instruction(.branch, &.{l.header});
        try b.label(l.header);
        try b.instruction(.merge_value, &.{ b.ty_u32, l.index, try b.u(0), pre, l.next_index, l.continuing });
        for (initial, l.slots[0..initial.len]) |v, *slot| {
            slot.* = .{ .ty = v.ty, .id = b.id(), .next = b.id() };
            try b.instruction(.merge_value, &.{ v.ty, slot.id, v.id, pre, slot.next, l.continuing });
        }
        const more = try b.cmp(.ult, l.index, limit);
        try b.instruction(.loop_merge, &.{ l.end, l.continuing, 0 });
        try b.instruction(.branch_conditional, &.{ more, body, l.end });
        try b.label(body);
        return l;
    }
    fn loopEnd(b: *SpirvBuilder, l: Loop, next: []const Id) !void {
        try b.instruction(.branch, &.{l.continuing});
        try b.label(l.continuing);
        try b.instruction(.iadd, &.{ b.ty_u32, l.next_index, l.index, try b.u(1) });
        for (next, l.slots[0..l.count]) |value, slot| try b.instruction(.copy_object, &.{ slot.ty, slot.next, value });
        try b.instruction(.branch, &.{l.header});
        try b.label(l.end);
    }
};

/// Return caller-owned words. Serialize little-endian when exposing a byte
/// stream. All arrays are storage buffers in descriptor set zero.
pub fn emit(allocator: Allocator, spec: KernelSpec) Error![]u32 {
    return emitCodegen(allocator, spec.codegen());
}

pub fn dispatchLbf11Pack(p: contract.Lbf11Pack) contract.Error!contract.Dispatch {
    return .{ .groups = grid(try p.blocks()), .local = local_size };
}

/// Encode aligned scratch records using only 32-bit storage buffers.
pub fn emitLbf11Pack(allocator: Allocator, p: contract.Lbf11Pack) Error![]u32 {
    const count = try p.blocks();
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const i = try b.start(try dispatchLbf11Pack(p), false, 0);
    const guard = try b.ifBegin(try b.cmp(.ult, i, try b.u(count)));
    try emitLbf11Records(&b, i);
    try b.ifEnd(guard);
    return b.finish();
}

fn lbf11Input(b: *SpirvBuilder, src: Buffer, start: Id, i: Id) !Id {
    return packedField(b, src, try b.ui(.iadd, start, try b.imm(.imul, i, 2)), 65535);
}

fn lbf11Exponent(b: *SpirvBuilder, bits: Id) !Id {
    return b.imm(.bit_and, try b.imm(.shift_right_logical, bits, 7), 255);
}

fn lbf11StoreByte(b: *SpirvBuilder, out: Buffer, start: Id, byte: Id, value: Id) !void {
    // The target byte is still zero, and this invocation exclusively owns
    // the whole 17-word record. No subword stores or atomics are needed.
    const index = try b.ui(.iadd, start, try b.imm(.shift_right_logical, byte, 2));
    const shift = try b.imm(.imul, try b.imm(.bit_and, byte, 3), 8);
    const old = try b.read(out, index);
    try b.write(out, index, try b.ui(.bit_or, old, try b.ui(.shift_left_logical, value, shift)));
}

fn emitLbf11Records(b: *SpirvBuilder, i: Id) !void {
    const src = try b.buffer(.uint, 1, true);
    const out = try b.buffer(.uint, 0, false);
    const input_byte = try b.imm(.imul, i, 64);
    const record = try b.imm(.imul, i, 17);
    const payload = try b.imm(.iadd, record, 1);
    const zero: Value = .{ .ty = b.ty_u32, .id = try b.u(0) };
    const n = try b.u(32);
    const bounds = try b.loopBegin(n, &.{ .{ .ty = b.ty_u32, .id = try b.u(255) }, zero });
    const e = try lbf11Exponent(b, try lbf11Input(b, src, input_byte, bounds.index));
    const lo = try umin(b, bounds.get(0), e);
    const hi = try b.choose(.uint, try b.cmp(.ugt, e, bounds.get(1)), e, bounds.get(1));
    try b.loopEnd(bounds, &.{ lo, hi });
    const narrow = try b.cmp(.ult, try b.ui(.isub, bounds.get(1), bounds.get(0)), try b.u(7));
    const base0 = try umin(b, bounds.get(0), try b.u(249));
    const tries = try b.choose(.uint, narrow, zero.id, n);
    const windows = try b.loopBegin(tries, &.{ .{ .ty = b.ty_u32, .id = base0 }, zero });
    // A window can first improve only when a new exponent enters its right
    // end. Score those candidates (and lo) and tie-break to the lowest base.
    const right = try lbf11Exponent(b, try lbf11Input(b, src, input_byte, windows.index));
    const shifted = try b.imm(.isub, try b.choose(.uint, try b.cmp(.ult, right, try b.u(6)), try b.u(6), right), 6);
    const option = try b.choose(.uint, try b.cmp(.ugt, shifted, base0), shifted, base0);
    const score = try b.loopBegin(n, &.{zero});
    const exp = try lbf11Exponent(b, try lbf11Input(b, src, input_byte, score.index));
    const in_window = try b.cmp(.ult, try b.ui(.isub, exp, option), try b.u(7));
    const next_score = try b.ui(.iadd, score.get(0), try b.choose(.uint, in_window, try b.u(1), zero.id));
    try b.loopEnd(score, &.{next_score});
    const better = try b.cmp(.ugt, score.get(0), windows.get(1));
    const equal = try b.cmp(.iequal, score.get(0), windows.get(1));
    const earlier = try b.cmp(.ult, option, windows.get(0));
    const wins = try b.result(.logical_or, b.ty_bool, &.{ better, try b.result(.logical_and, b.ty_bool, &.{ equal, earlier }) });
    const base_next = try b.choose(.uint, wins, option, windows.get(0));
    const hits_next = try b.choose(.uint, wins, score.get(0), windows.get(1));
    try b.loopEnd(windows, &.{ base_next, hits_next });
    const hits = try b.choose(.uint, narrow, n, windows.get(1));
    const size = try b.ui(.isub, try b.u(77), hits);
    const compact = try b.cmp(.ult, size, try b.u(64));
    try b.write(out, record, try b.choose(.uint, compact, size, try b.u(64)));
    const raw = try b.ifBegin(try b.cmp(.uge, size, try b.u(64)));
    const copy = try b.loopBegin(try b.u(16), &.{});
    const word = try b.ui(.iadd, try b.imm(.imul, i, 16), copy.index);
    try b.write(out, try b.ui(.iadd, payload, copy.index), try b.read(src, word));
    try b.loopEnd(copy, &.{});
    try b.ifEnd(raw);
    const packed_branch = try b.ifBegin(compact);
    try b.write(out, try b.imm(.iadd, payload, 3), windows.get(0));
    const clear = try b.loopBegin(try b.u(12), &.{});
    try b.write(out, try b.ui(.iadd, try b.imm(.iadd, payload, 4), clear.index), zero.id);
    try b.loopEnd(clear, &.{});
    const pack = try b.loopBegin(n, &.{ zero, zero, zero, .{ .ty = b.ty_u32, .id = try b.u(45) } });
    const bits = try lbf11Input(b, src, input_byte, pack.index);
    const exp_bits = try lbf11Exponent(b, bits);
    const delta = try b.ui(.isub, exp_bits, windows.get(0));
    const escaped = try b.cmp(.uge, delta, try b.u(7));
    const save_exp = try b.ifBegin(escaped);
    try lbf11StoreByte(b, out, payload, pack.get(3), exp_bits);
    try b.ifEnd(save_exp);
    const tail = try b.ui(.iadd, pack.get(3), try b.choose(.uint, escaped, try b.u(1), zero.id));
    const code = try b.choose(.uint, escaped, try b.u(7), delta);
    const sm = try b.ui(.bit_or, try b.imm(.bit_and, bits, 127), try b.imm(.bit_and, try b.imm(.shift_right_logical, bits, 8), 128));
    try lbf11StoreByte(b, out, payload, try b.imm(.iadd, pack.index, 13), sm);
    var planes: [3]Id = undefined;
    for (&planes, 0..) |*plane, bit| {
        const one = try b.imm(.bit_and, try b.imm(.shift_right_logical, code, @intCast(bit)), 1);
        plane.* = try b.ui(.bit_or, pack.get(bit), try b.ui(.shift_left_logical, one, pack.index));
    }
    try b.loopEnd(pack, &.{ planes[0], planes[1], planes[2], tail });
    for (0..planes.len) |pi| try b.write(out, try b.imm(.iadd, payload, @intCast(pi)), pack.get(pi));
    try b.ifEnd(packed_branch);
}

const dag = contract.fused_dag;

pub fn dispatchDag(p: *const dag.Dag) contract.Error!contract.Dispatch {
    return dispatchDagBatch(p, .{});
}

pub fn dispatchDagBatch(p: *const dag.Dag, batch: dag.Batch) contract.Error!contract.Dispatch {
    const work = try batch.validate(p, try p.layout());
    return .{ .groups = grid(work), .local = local_size };
}

pub fn emitDag(allocator: Allocator, p: *const dag.Dag) Error![]u32 {
    return emitDagBatch(allocator, p, .{});
}

pub fn emitDagBatch(allocator: Allocator, p: *const dag.Dag, batch: dag.Batch) Error![]u32 {
    const layout = try p.layout();
    const work = try batch.validate(p, layout);
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const gid = try b.start(.{ .groups = grid(work), .local = local_size }, false, 0);
    const tile = if (batch.rows > 1) try b.ifBegin(try b.cmp(.ult, gid, try b.u(work))) else null;
    const i = if (tile != null) try b.imm(.umod, gid, p.workItems()) else gid;
    var e: DagWords = .{ .b = &b };
    if (tile != null) {
        const row = try b.imm(.udiv, gid, p.workItems());
        for (batch.strides[0..p.binding_count], 0..) |stride, slot| if (stride != 0) {
            e.bases[slot] = try b.imm(.imul, row, stride);
        };
    }
    for (layout.types[0..p.binding_count], 0..) |ty, slot| e.buffers[slot] =
        try b.buffer(if (ty == .f32) .float else .uint, @intCast(slot), slot >= p.output_count);
    var walker: dag.Evaluate(DagWords) = .{ .emitter = &e, .dag = p };
    var slot: usize = 0;
    while (slot < p.output_count) {
        const n = p.instructions[p.outputs[slot]].len;
        const live = try b.ifBegin(try e.lt(i, n));
        walker.used = 0;
        while (slot < p.output_count and p.instructions[p.outputs[slot]].len == n) : (slot += 1) {
            try b.write(e.buffers[slot], try e.address(@intCast(slot), i), try walker.eval(p.outputs[slot], i));
        }
        try b.ifEnd(live);
    }
    if (tile) |branch| try b.ifEnd(branch);
    return b.finish();
}

const DagWords = struct {
    pub const Index = Id;
    pub const Float = Id;
    pub const symbolic = true;
    const DagLoop = struct { index: Id, acc: Id, handle: Loop };
    b: *SpirvBuilder,
    buffers: [dag.bindings]Buffer = undefined,
    bases: [dag.bindings]?Id = @splat(null),

    fn address(e: *DagWords, slot: u8, i: Id) !Id {
        return if (e.bases[slot]) |base| e.b.ui(.iadd, i, base) else i;
    }

    fn opcode(op: dag.IndexOp) Op {
        return switch (op) {
            .add => .iadd,
            .sub => .isub,
            .mul => .imul,
            .div => .udiv,
            .mod => .umod,
        };
    }
    pub fn index(e: *DagWords, n: u32) !Id {
        return e.b.u(n);
    }
    pub fn imm(e: *DagWords, op: dag.IndexOp, x: Id, k: u32) !Id {
        return e.b.imm(opcode(op), x, k);
    }
    pub fn ix(e: *DagWords, op: dag.IndexOp, x: Id, y: Id) !Id {
        return e.b.ui(opcode(op), x, y);
    }
    pub fn lt(e: *DagWords, x: Id, k: u32) !Id {
        return e.b.cmp(.ult, x, try e.b.u(k));
    }
    pub fn chooseIndex(e: *DagWords, p: Id, yes: Id, no: Id) !Id {
        return e.b.choose(.uint, p, yes, no);
    }
    pub fn chooseFloat(e: *DagWords, p: Id, yes: Id, no: Id) !Id {
        return e.b.choose(.float, p, yes, no);
    }
    pub fn loadIndex(e: *DagWords, slot: u8, i: Id) !Id {
        return e.b.read(e.buffers[slot], try e.address(slot, i));
    }
    pub fn load(e: *DagWords, slot: u8, ty: dag.LoadType, i: Id) !Id {
        const b = e.b;
        switch (ty) {
            .f32 => return e.loadIndex(slot, i),
            .u32 => return b.asFloat(try e.loadIndex(slot, i)),
            .f16, .bf16 => {
                const at = try e.address(slot, i);
                const word = try b.read(e.buffers[slot], try b.imm(.shift_right_logical, at, 1));
                const shift = try b.imm(.shift_left_logical, try b.imm(.bit_and, at, 1), 4);
                const bits = try b.ui(.shift_right_logical, word, shift);
                return if (ty == .f16) unpackHalf(b, bits) else b.result(.bitcast, b.ty_f32, &.{try b.imm(.shift_left_logical, bits, 16)});
            },
        }
    }
    pub fn literal(e: *DagWords, x: f32) !Id {
        return e.b.f(x);
    }
    pub fn unaryOp(e: *DagWords, op: ir.UnaryKind, x: Id) !Id {
        return unary(e.b, op, x);
    }
    pub fn binaryOp(e: *DagWords, op: ir.BinaryKind, x: Id, y: Id) !Id {
        const v = try binary(e.b, op, x, y);
        switch (op) {
            .add, .sub, .mul, .div => try e.b.decorate(v, .no_contraction, &.{}),
            else => {},
        }
        return v;
    }
    pub fn castOp(e: *DagWords, ty: ir.DType, x: Id) !Id {
        return cast(e.b, ty, x);
    }
    pub fn where(e: *DagWords, cond: Id, yes: Id, no: Id) !Id {
        return e.chooseFloat(try e.b.cmp(.funord_not_equal, cond, try e.b.f(0)), yes, no);
    }
    pub fn loopBegin(e: *DagWords, width: u32, initial: Id) !DagLoop {
        const loop = try e.b.loopBegin(try e.b.u(width), &.{.{ .ty = e.b.ty_f32, .id = initial }});
        return .{ .index = loop.index, .acc = loop.get(0), .handle = loop };
    }
    pub fn loopEnd(e: *DagWords, loop: DagLoop, value: Id) !void {
        try e.b.loopEnd(loop.handle, &.{value});
    }
};

pub fn dispatchPointwise(p: contract.Pointwise) contract.Error!contract.Dispatch {
    _ = try p.bindingBytes();
    return .{ .groups = grid(p.count), .local = local_size };
}

pub fn emitPointwise(allocator: Allocator, p: contract.Pointwise) Error![]u32 {
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const i = try b.start(try dispatchPointwise(p), false, 0);
    const live = try b.ifBegin(try b.cmp(.ult, i, try b.u(p.count)));
    const out = try b.buffer(.float, 0, false);
    var inputs: [7]Buffer = undefined;
    for (inputs[0..p.inputs], 1..) |*buf, slot| buf.* = try b.buffer(.float, @intCast(slot), true);
    var values: [contract.Pointwise.capacity]Id = undefined;
    for (p.instructions[0..p.len], 0..) |op, j| {
        values[j] = switch (op) {
            .load => |l| try b.read(inputs[l.binding - 1], try operandIndex(&b, i, l.map, p.count)),
            .unary => |v| try unary(&b, v.op, values[v.x]),
            .binary => |v| blk: {
                const result = try binary(&b, v.op, values[v.x], values[v.y]);
                switch (v.op) {
                    .add, .sub, .mul, .div => try b.decorate(result, .no_contraction, &.{}),
                    else => {},
                }
                break :blk result;
            },
            .cast => |v| try cast(&b, v.dtype, values[v.x]),
            .select => |v| try b.choose(.float, try b.cmp(.funord_not_equal, values[v.cond], try b.f(0)), values[v.yes], values[v.no]),
        };
    }
    try b.write(out, i, values[p.len - 1]);
    try b.ifEnd(live);
    return b.finish();
}

/// Emit an owned binary SPIR-V 1.3 module for the lowered codegen contract.
pub fn emitCodegen(allocator: Allocator, spec: CodegenSpec) Error![]u32 {
    const count = try workItems(spec);
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    if (Trellis.fromSpec(spec)) |p| {
        const group = try b.start(p.dispatch(), true, 0);
        try emitTrellis(&b, group, p);
        return b.finish();
    }
    if (spec == .matvec_quant) {
        if (matvecGeometry(spec.matvec_quant)) |mv| {
            const group = try b.start(mv.dispatch(), true, 0);
            try emitMatvec(&b, group, mv, spec.matvec_quant);
            return b.finish();
        }
    }
    if (spec == .matmul_tiled) {
        if (matmulGeometry(spec.matmul_tiled)) |mm| {
            const group = try b.start(mm.dispatch(), true, 0);
            try emitMatmul(&b, group, mm, spec.matmul_tiled);
            return b.finish();
        }
    }
    if (spec == .reduce_norm and spec.reduce_norm.kind == .argmax and spec.reduce_norm.width >= 4096) {
        const p = spec.reduce_norm;
        const row = try b.start(argmaxDispatch(p), true, 0);
        try emitArgmax(&b, row, p);
        return b.finish();
    }
    if (spec == .orth_transform) {
        const p = spec.orth_transform;
        const row = try b.start(orthDispatch(p), true, 0);
        try emitOrthTransform(&b, row, p);
        return b.finish();
    }
    const private_count = switch (spec) {
        .scan_linear => |p| p.state_width,
        .fft => |p| p.attr.fft_len * 2,
        .sdpa => |p| if (p.pass == .combine) 0 else p.head_dim + attention_tile,
        else => 0,
    };
    const i = try b.start(.{ .groups = grid(count), .local = local_size }, false, private_count);
    const guard = try b.ifBegin(try b.cmp(.ult, i, try b.u(count)));
    if (spec == .probe_bandwidth) {
        try emitBandwidth(&b, i, spec.probe_bandwidth);
        try b.ifEnd(guard);
        return b.finish();
    }
    if (spec == .tensor) {
        try emitTensor(&b, i, spec.tensor);
        try b.ifEnd(guard);
        return b.finish();
    }
    const out = try b.buffer(if (spec == .reduce_norm and spec.reduce_norm.kind == .argmax) .uint else .float, 0, false);
    const x = try b.buffer(.float, 1, true);
    switch (spec) {
        .probe_bandwidth, .orth_transform, .tensor => unreachable,
        .probe_fma => |p| {
            const loop = try b.loopBegin(try b.u(p.iterations), &.{.{ .ty = b.ty_f32, .id = try b.read(x, i) }});
            const v = try b.xf(.fma, &.{ loop.get(0), try b.f(0.99991), try b.f(0.00017) });
            try b.loopEnd(loop, &.{v});
            try b.write(out, i, loop.get(0));
        },
        .elementwise => |p| try emitElementwise(&b, i, out, x, p),
        .matvec_quant => |p| try emitLinear(&b, i, out, x, p.k, p.n, p.codec_id, p.epilogue, false),
        .matmul_tiled => |p| try emitLinear(&b, i, out, x, p.k, p.n, p.codec_id, p.epilogue, true),
        .conv2d_direct => |p| try emitConv(&b, i, out, x, p),
        .conv_nd => |p| try emitConvNd(&b, i, out, x, p),
        .fft => |p| try emitFft(&b, i, out, x, p),
        .scatter_add => |p| try emitScatterAdd(&b, i, out, x, p),
        .loop_region => |p| try emitLoopRegion(&b, i, out, x, p),
        .upsample_nd => |p| try emitUpsampleNd(&b, i, out, x, p),
        .reduce_norm => |p| try emitReduce(&b, i, out, x, p),
        .gather => |p| try emitGatherRows(&b, i, out, .{ .buf = x, .codec = .f32, .k = p.width, .n = p.rows }),
        .grouped_matmul => |p| try emitGroupedMatmul(&b, i, out, x, p),
        .scan_linear => |p| try emitScan(&b, i, out, x, p),
        .sdpa => |p| try emitAttention(&b, i, out, x, p),
        .sdpa_decode => |p| try emitSdpa(&b, i, out, x, p),
    }
    try b.ifEnd(guard);
    return b.finish();
}

pub fn dispatchWeightedRms(p: contract.WeightedRms) contract.Error!contract.Dispatch {
    _ = try p.bindingBytes();
    return .{ .groups = workgroupGrid(p.rows), .local = .{ 32, 1, 1 } };
}

pub fn emitWeightedRms(allocator: Allocator, p: contract.WeightedRms) Error![]u32 {
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const row = try b.start(try dispatchWeightedRms(p), true, 0);
    const active = try b.ifBegin(try b.cmp(.ult, row, try b.u(p.rows)));
    const out = try b.buffer(.float, 0, false);
    const x = try b.buffer(.float, 1, true);
    const gain = if (p.gain_period != 0) try b.buffer(.float, 2, true) else undefined;
    const residual = if (p.residual != .none) try b.buffer(.float, 5, true) else undefined;
    const inv = try b.read(try b.buffer(.float, 3, true), try b.u(0));
    const eps = try b.read(try b.buffer(.float, 4, true), try b.u(0));
    const lane = b.local_index;
    const base = try b.imm(.imul, row, p.width);
    const trips = if (p.width % 32 == 0) try b.u(p.width / 32) else try b.choose(.uint, try b.cmp(.ult, lane, try b.u(p.width % 32)), try b.u(ceilDiv(p.width, 32)), try b.u(p.width / 32));
    const start = try b.ui(.iadd, base, lane);
    const loop = try b.loopBegin(trips, &.{.{ .ty = b.ty_f32, .id = try b.f(0) }});
    const i = try b.ui(.iadd, start, try b.imm(.imul, loop.index, 32));
    const value = try b.read(x, i);
    const square = try b.fi(.fmul, value, value);
    try b.decorate(square, .no_contraction, &.{});
    try b.loopEnd(loop, &.{try b.fi(.fadd, loop.get(0), square)});
    const work = try b.floatArray(.workgroup, 32);
    try b.writeFloat(work, lane, loop.get(0));
    var stride: u32 = 16;
    while (stride > 0) : (stride /= 2) {
        try b.workgroupBarrier();
        const live = try b.ifBegin(try b.cmp(.ult, lane, try b.u(stride)));
        const sum = try b.fi(.fadd, try b.readFloat(work, lane), try b.readFloat(work, try b.imm(.iadd, lane, stride)));
        try b.writeFloat(work, lane, sum);
        try b.ifEnd(live);
    }
    try b.workgroupBarrier();
    const mean = try b.fi(.fmul, try b.readFloat(work, try b.u(0)), inv);
    try b.decorate(mean, .no_contraction, &.{});
    const norm = try b.fi(.fadd, mean, eps);
    const scale = if (p.stable_rsqrt) try stableRsqrt(&b, norm) else try b.xf(.rsqrt, &.{norm});
    const store = try b.loopBegin(trips, &.{});
    const j = try b.ui(.iadd, start, try b.imm(.imul, store.index, 32));
    const v = try b.fi(.fmul, try b.read(x, j), scale);
    const y = if (p.gain_period != 0) try b.fi(.fmul, v, try b.read(gain, try b.imm(.umod, j, p.gain_period))) else v;
    try b.decorate(v, .no_contraction, &.{});
    if (y != v) try b.decorate(y, .no_contraction, &.{});
    const result = switch (p.residual) {
        .none => y,
        .lhs => try b.fi(.fadd, try b.read(residual, j), y),
        .rhs => try b.fi(.fadd, y, try b.read(residual, j)),
    };
    try b.write(out, j, result);
    try b.loopEnd(store, &.{});
    try b.ifEnd(active);
    return b.finish();
}

fn stableRsqrt(b: *SpirvBuilder, x: Id) !Id {
    const bits = try b.result(.bitcast, b.ty_u32, &.{x});
    const normal = try b.cmp(.logical_and, try b.cmp(.ult, try b.u(0x007fffff), bits), try b.cmp(.ult, bits, try b.u(0x7f800000)));
    const neg = try b.result(.bitcast, b.ty_f32, &.{try b.imm(.bit_xor, bits, 0x80000000)});
    var y = try b.result(.bitcast, b.ty_f32, &.{try b.ui(.isub, try b.u(contract.stable_rsqrt_seed), try b.imm(.shift_right_logical, bits, 1))});
    for (0..contract.stable_rsqrt_iterations) |_| {
        const xy = try b.fi(.fmul, neg, y);
        try b.decorate(xy, .no_contraction, &.{});
        const err = try b.xf(.fma, &.{ xy, y, try b.f(1) });
        const half_y = try b.fi(.fmul, try b.f(0.5), y);
        try b.decorate(half_y, .no_contraction, &.{});
        y = try b.xf(.fma, &.{ half_y, err, y });
    }
    return b.choose(.float, normal, y, try b.xf(.rsqrt, &.{x}));
}

pub fn dispatchHpleLookup(p: contract.HpleLookup) contract.Error!contract.Dispatch {
    try p.validate();
    return .{ .groups = .{ p.width / 128, 1, 1 }, .local = .{ 128, 1, 1 } };
}

/// The hash wraps at 64 bits, but using (lo, hi) and UMulExtended keeps this
/// usable on Vulkan devices without the optional shaderInt64 feature.
fn hashProduct(b: *SpirvBuilder, pair: Id, token: Id, meta: Buffer, lag: Id) ![2]Id {
    const idx = try b.imm(.iadd, try b.imm(.imul, lag, 2), 6);
    const lo = try b.read(meta, idx);
    const hi = try b.read(meta, try b.imm(.iadd, idx, 1));
    const product = try b.result(.umul_extended, pair, &.{ token, lo });
    const bottom = try b.result(.composite_extract, b.ty_u32, &.{ product, 0 });
    const carry = try b.result(.composite_extract, b.ty_u32, &.{ product, 1 });
    return .{ bottom, try b.ui(.iadd, carry, try b.ui(.imul, token, hi)) };
}

fn hpleHash(b: *SpirvBuilder, p: contract.HpleLookup, block: Id, token: Buffer, position: Buffer, history: Buffer, meta: Buffer) !Id {
    const zero = try b.u(0);
    const t = try b.read(token, zero);
    const pos = try b.read(position, zero);
    const pad = try b.read(meta, try b.u(2));
    const pair = try b.typ(.type_struct, &.{ b.ty_u32, b.ty_u32 });
    const first = try hashProduct(b, pair, t, meta, zero);
    const lag = try b.read(meta, try b.u(1));
    const loop = try b.loopBegin(lag, &.{ .{ .ty = b.ty_u32, .id = first[0] }, .{ .ty = b.ty_u32, .id = first[1] }, .{ .ty = b.ty_u32, .id = zero } });
    const k = try b.imm(.iadd, loop.index, 1);
    const in_history = try b.ifBegin(try b.cmp(.uge, pos, k));
    const old = try b.read(history, try b.imm(.umod, try b.ui(.isub, pos, k), p.order));
    const prior = try b.ifResult(in_history, .uint, old, pad);
    const stop = try b.cmp(.logical_or, try b.cmp(.iequal, prior, pad), try b.cmp(.inot_equal, loop.get(2), zero));
    const prod = try hashProduct(b, pair, try b.choose(.uint, stop, pad, prior), meta, k);
    try b.loopEnd(loop, &.{
        try b.ui(.bit_xor, loop.get(0), prod[0]),
        try b.ui(.bit_xor, loop.get(1), prod[1]),
        try b.choose(.uint, stop, try b.u(1), zero),
    });
    const save = try b.ifBegin(try b.cmp(.logical_and, try b.cmp(.iequal, block, zero), try b.cmp(.inot_equal, try b.read(meta, try b.u(3)), zero)));
    try b.write(history, try b.imm(.umod, pos, p.order), t);
    try b.ifEnd(save);
    const m = try b.read(meta, zero);
    const lo = loop.get(0);
    const hi = loop.get(1);
    const negative = try b.cmp(.uge, hi, try b.u(0x80000000));
    const abs_lo = try b.choose(.uint, negative, try b.ui(.isub, zero, lo), lo);
    const abs_hi = try b.choose(.uint, negative, try b.ui(.isub, try b.ui(.isub, zero, hi), try b.choose(.uint, try b.cmp(.iequal, lo, zero), zero, try b.u(1))), hi);
    // Word 2 of abs(mixed) * floor((2^64-1)/m) is the low word of an
    // approximate quotient. It is at most one below the exact quotient.
    // Because m <= 2^31, the provisional remainder fits in one word.
    const mu_lo = try b.read(meta, try b.u(4));
    const mu_hi = try b.read(meta, try b.u(5));
    const p00 = try b.result(.umul_extended, pair, &.{ abs_lo, mu_lo });
    const p01 = try b.result(.umul_extended, pair, &.{ abs_lo, mu_hi });
    const p10 = try b.result(.umul_extended, pair, &.{ abs_hi, mu_lo });
    const a = try b.result(.composite_extract, b.ty_u32, &.{ p00, 1 });
    const c = try b.result(.composite_extract, b.ty_u32, &.{ p01, 0 });
    const d = try b.result(.composite_extract, b.ty_u32, &.{ p10, 0 });
    const ac = try b.ui(.iadd, a, c);
    const acd = try b.ui(.iadd, ac, d);
    const carry0 = try b.choose(.uint, try b.cmp(.ult, ac, a), try b.u(1), zero);
    const carry1 = try b.choose(.uint, try b.cmp(.ult, acd, ac), try b.u(1), zero);
    const cross = try b.ui(.iadd, try b.result(.composite_extract, b.ty_u32, &.{ p01, 1 }), try b.result(.composite_extract, b.ty_u32, &.{ p10, 1 }));
    const q = try b.ui(.iadd, try b.ui(.iadd, cross, try b.ui(.imul, abs_hi, mu_hi)), try b.ui(.iadd, carry0, carry1));
    const approx = try b.ui(.isub, abs_lo, try b.ui(.imul, q, m));
    const rem = try b.choose(.uint, try b.cmp(.uge, approx, m), try b.ui(.isub, approx, m), approx);
    const adjust = try b.cmp(.logical_and, negative, try b.cmp(.inot_equal, rem, zero));
    return b.choose(.uint, adjust, try b.ui(.isub, m, rem), rem);
}

pub fn emitHpleLookup(allocator: Allocator, p: contract.HpleLookup) Error![]u32 {
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const block = try b.start(try dispatchHpleLookup(p), true, 0);
    const out = try b.buffer(.float, 0, false);
    const table = try b.buffer(.uint, 1, true);
    const token = try b.buffer(.uint, 2, true);
    const position = try b.buffer(.uint, 3, true);
    const history = try b.buffer(.uint, 4, false);
    const meta = try b.buffer(.uint, 5, true);
    const lane = b.local_index;
    const zero = try b.u(0);
    const slot = try b.floatArray(.workgroup, 1);
    const leader = try b.ifBegin(try b.cmp(.iequal, lane, zero));
    const row = try hpleHash(&b, p, block, token, position, history, meta);
    try b.writeFloat(slot, zero, try b.result(.bitcast, b.ty_f32, &.{row}));
    try b.ifEnd(leader);
    try b.workgroupBarrier();
    const code_bytes = contract.HpleLookup.codeBytes(p.codec).?;
    const base = try b.imm(.imul, try b.result(.bitcast, b.ty_u32, &.{try b.readFloat(slot, zero)}), p.width / 128 * (code_bytes + 2));
    const code_base = try b.ui(.iadd, base, try b.imm(.imul, block, code_bytes));
    const code = switch (p.codec) {
        .hple_2b, .hple_4b => blk: {
            const bits: u32 = if (p.codec == .hple_2b) 2 else 4;
            const per = 8 / bits;
            const byte = try byteField(&b, table, code_base, try b.imm(.udiv, lane, per));
            const shift = try b.imm(.imul, try b.imm(.umod, lane, per), bits);
            break :blk try b.imm(.bit_and, try b.ui(.shift_right_logical, byte, shift), (@as(u32, 1) << @as(u5, @intCast(bits))) - 1);
        },
        .hple_2_5b => blk: {
            const at = try b.imm(.umod, lane, 3);
            const power = try b.choose(.uint, try b.cmp(.iequal, at, zero), try b.u(1), try b.choose(.uint, try b.cmp(.iequal, at, try b.u(1)), try b.u(6), try b.u(36)));
            const raw = try byteField(&b, table, code_base, try b.imm(.udiv, lane, 3));
            const byte = try b.choose(.uint, try b.cmp(.ult, raw, try b.u(215)), raw, try b.u(215));
            break :blk try b.imm(.umod, try b.ui(.udiv, byte, power), 6);
        },
        .hple_3b => blk: {
            const at = try b.imm(.imul, try b.imm(.udiv, lane, 8), 3);
            var bits = try byteField(&b, table, code_base, at);
            for (1..3) |j| bits = try b.ui(.bit_or, bits, try b.imm(.shift_left_logical, try byteField(&b, table, code_base, try b.imm(.iadd, at, @intCast(j))), @intCast(8 * j)));
            const shift = try b.imm(.imul, try b.imm(.bit_and, lane, 7), 3);
            break :blk try b.imm(.bit_and, try b.ui(.shift_right_logical, bits, shift), 7);
        },
        else => unreachable,
    };
    const centroids = contract.HpleLookup.centroids(p.codec);
    var sample = try b.f(centroids[0]);
    for (centroids[1..], 1..) |v, j| sample = try b.choose(.float, try b.cmp(.iequal, code, try b.u(@intCast(j))), try b.f(v), sample);
    const y = try orthButterflies(&b, 128, lane, sample);
    const offset = try b.ui(.iadd, try b.imm(.iadd, base, p.width / 128 * code_bytes), try b.imm(.imul, block, 2));
    const low = try packedField(&b, table, offset, 255);
    const high = try packedField(&b, table, try b.imm(.iadd, offset, 1), 255);
    const scale = try unpackHalf(&b, try b.ui(.bit_or, low, try b.imm(.shift_left_logical, high, 8)));
    const v4u = try b.typ(.type_vector, &.{ b.ty_u32, 4 });
    const sign_words = try b.result(.composite_construct, v4u, &.{
        try b.u(@truncate(contract.HpleLookup.signs)),       try b.u(@truncate(contract.HpleLookup.signs >> 32)),
        try b.u(@truncate(contract.HpleLookup.signs >> 64)), try b.u(@truncate(contract.HpleLookup.signs >> 96)),
    });
    const mask = try b.result(.vector_extract_dynamic, b.ty_u32, &.{ sign_words, try b.imm(.shift_right_logical, lane, 5) });
    const sign = try b.imm(.bit_and, try b.ui(.shift_right_logical, mask, try b.imm(.bit_and, lane, 31)), 1);
    const signed_y = try b.choose(.float, try b.cmp(.iequal, sign, zero), try b.negate(y), y);
    try b.write(out, try b.ui(.iadd, try b.imm(.imul, block, 128), lane), try b.fi(.fmul, signed_y, scale));
    return b.finish();
}

pub fn dispatchOrthShuffle(p: contract.OrthTransform) contract.Error!contract.Dispatch {
    _ = try (CodegenSpec{ .orth_transform = p }).outputLen();
    return .{ .groups = workgroupGrid(p.rows), .local = .{ 32, 1, 1 } };
}

/// One full 32-lane subgroup per transform; keep the higher butterfly
/// stages in registers. The caller must query subgroup width and shuffle.
pub fn emitOrthShuffle(allocator: Allocator, p: contract.OrthTransform) Error![]u32 {
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const row = try b.startWithLane(try dispatchOrthShuffle(p), true, 0, true);
    const live = try b.ifBegin(try b.cmp(.ult, row, try b.u(p.rows)));
    const lane = b.local_index;
    const width = p.width();
    const base = try b.ui(.iadd, try b.imm(.imul, row, width), lane);
    const x = try b.buffer(.float, 1, true);
    const out = try b.buffer(.float, 0, false);
    const num = width / 32;
    var v: [4]Id = undefined;
    var at: [4]Id = undefined;
    for (v[0..num], at[0..num], 0..) |*val, *index, j| {
        index.* = try b.imm(.iadd, base, @intCast(j * 32));
        val.* = try b.read(x, index.*);
        if (p.gains[0]) |g| val.* = try orthGain(&b, g, 2, index.*, val.*);
    }
    const scope = try b.u(3); // Subgroup
    var step: u32 = 1;
    while (step < 32) : (step *= 2) {
        const upper = try b.cmp(.inot_equal, try b.imm(.bit_and, lane, step), try b.u(0));
        const mask = try b.u(step);
        for (v[0..num]) |*val| {
            const other = try b.result(.subgroup_shuffle_xor, b.ty_f32, &.{ scope, val.*, mask });
            val.* = try b.choose(.float, upper, try b.fi(.fsub, other, val.*), try b.fi(.fadd, val.*, other));
        }
    }
    // Same increasing-stride order as the workgroup fallback.
    step = 1;
    while (step < num) : (step *= 2) {
        var j: u32 = 0;
        while (j < num) : (j += step * 2) {
            for (j..j + step) |i| {
                const a = v[i];
                v[i] = try b.fi(.fadd, a, v[i + step]);
                v[i + step] = try b.fi(.fsub, a, v[i + step]);
            }
        }
    }
    const normalization = try b.f(1 / @sqrt(@as(f32, @floatFromInt(width))));
    for (v[0..num], at[0..num]) |val, index| {
        var product = try b.fi(.fmul, val, normalization);
        try b.decorate(product, .no_contraction, &.{});
        var slot: u8 = if (p.gains[0] == null) 2 else 3;
        for (p.gains[1..]) |maybe| if (maybe) |g| {
            product = try orthGain(&b, g, slot, index, product);
            slot += 1;
        };
        try b.write(out, index, try cast(&b, p.round_to, product));
    }
    try b.ifEnd(live);
    return b.finish();
}

fn emitOrthTransform(b: *SpirvBuilder, row: Id, p: contract.OrthTransform) !void {
    const width = p.width();
    const x = try b.buffer(.float, 1, true);
    const out = try b.buffer(.float, 0, false);
    // The guard depends only on WorkgroupId: all lanes take the same path
    // through every barrier, including the final rounded-up workgroup row.
    const guard = try b.ifBegin(try b.cmp(.ult, row, try b.u(p.rows)));
    const lane = b.local_index;
    const i = try b.ui(.iadd, try b.imm(.imul, row, width), lane);
    var v = try b.read(x, i);
    var slot: u8 = 2;
    if (p.gains[0]) |g| {
        v = try orthGain(b, g, slot, i, v);
        slot += 1;
    }
    v = try orthButterflies(b, width, lane, v);
    try b.decorate(v, .no_contraction, &.{});
    for (p.gains[1..]) |maybe| if (maybe) |g| {
        v = try orthGain(b, g, slot, i, v);
        slot += 1;
    };
    try b.write(out, i, try cast(b, p.round_to, v));
    try b.ifEnd(guard);
}

fn orthGain(b: *SpirvBuilder, gain: contract.OrthTransform.Gain, slot: u8, i: Id, v: Id) !Id {
    const index = if (gain.period == 1) try b.u(0) else try b.imm(.umod, i, gain.period);
    const coef = if (gain.dtype == .f32) try b.read(try b.buffer(.float, slot, true), index) else blk: {
        const word = try b.read(try b.buffer(.uint, slot, true), try b.imm(.shift_right_logical, index, 1));
        const shift = try b.imm(.shift_left_logical, try b.imm(.bit_and, index, 1), 4);
        const bits = try b.ui(.shift_right_logical, word, shift);
        break :blk if (gain.dtype == .f16) try unpackHalf(b, bits) else try b.result(.bitcast, b.ty_f32, &.{try b.imm(.shift_left_logical, bits, 16)});
    };
    const product = try b.fi(.fmul, v, coef);
    try b.decorate(product, .no_contraction, &.{});
    return product;
}

fn orthButterflies(b: *SpirvBuilder, width: u32, lane: Id, input: Id) !Id {
    const scratch = try b.floatArray(.workgroup, width * 2);
    var self = input;
    var stride: u32 = 1;
    var bank: u32 = 0;
    // Natural-order Walsh-Hadamard butterflies. Alternate shared banks so
    // all reads finish before that bank is reused, with one barrier per stage.
    while (stride < width) : ({
        stride *= 2;
        bank ^= width;
    }) {
        try b.writeFloat(scratch, try b.imm(.iadd, lane, bank), self);
        try b.workgroupBarrier();
        const peer_lane = try b.imm(.bit_xor, lane, stride);
        const peer = try b.readFloat(scratch, try b.imm(.iadd, peer_lane, bank));
        const upper = try b.cmp(.iequal, try b.imm(.bit_and, lane, stride), try b.u(stride));
        const sum = try b.fi(.fadd, self, peer);
        const diff = try b.fi(.fsub, peer, self);
        self = try b.choose(.float, upper, diff, sum);
    }
    // Normalization makes the inverse identical to the forward transform.
    const factor = try b.f(1 / @sqrt(@as(f32, @floatFromInt(width))));
    return b.fi(.fmul, self, factor);
}

fn emitScan(b: *SpirvBuilder, c: Id, out: Buffer, x: Buffer, p: contract.ScanLinear) !void {
    const aux = try b.buffer(.float, 2, true);
    const skip = try b.buffer(.float, 3, true);
    const width = try b.u(p.state_width);
    const state = b.private_state;
    const zero = try b.f(0);
    const init = try b.loopBegin(width, &.{});
    try b.writeFloat(state, init.index, zero);
    try b.loopEnd(init, &.{});

    const d = if (p.delta_rule) undefined else try b.read(skip, c);
    const time = try b.loopBegin(try b.u(p.steps), &.{});
    const t = if (p.reverse) try b.ui(.isub, try b.u(p.steps - 1), time.index) else time.index;
    const tc = try b.ui(.iadd, try b.imm(.imul, t, p.channels), c);
    const zero_acc: Value = .{ .ty = b.ty_f32, .id = zero };
    if (p.delta_rule) {
        // Slots 1/2/3 are K, V and decay. The private state is column c.
        const kb = try b.imm(.imul, t, p.state_width);
        const dot = try b.loopBegin(width, &.{zero_acc});
        const k = try b.read(x, try b.ui(.iadd, kb, dot.index));
        const h = try b.readFloat(state, dot.index);
        try b.loopEnd(dot, &.{try b.xf(.fma, &.{ k, h, dot.get(0) })});
        const delta = try b.fi(.fsub, try b.read(aux, tc), dot.get(0));
        const decay = try b.read(skip, t);
        const update = try b.loopBegin(width, &.{zero_acc});
        const key = try b.read(x, try b.ui(.iadd, kb, update.index));
        const old = try b.fi(.fmul, decay, try b.readFloat(state, update.index));
        const next = try b.xf(.fma, &.{ key, delta, old });
        try b.writeFloat(state, update.index, next);
        try b.loopEnd(update, &.{try b.xf(.fma, &.{ key, next, update.get(0) })});
        try b.write(out, tc, update.get(0));
    } else {
        const input = try b.read(x, tc);
        const coeff_base = try b.imm(.imul, tc, p.state_width * 3);
        const update = try b.loopBegin(width, &.{zero_acc});
        const abc = try b.ui(.iadd, coeff_base, try b.imm(.imul, update.index, 3));
        const a = try b.read(aux, abc);
        const coeff_b = try b.read(aux, try b.imm(.iadd, abc, 1));
        const coeff_c = try b.read(aux, try b.imm(.iadd, abc, 2));
        const injected = try b.fi(.fmul, coeff_b, input);
        const next = try b.xf(.fma, &.{ a, try b.readFloat(state, update.index), injected });
        try b.writeFloat(state, update.index, next);
        try b.loopEnd(update, &.{try b.xf(.fma, &.{ coeff_c, next, update.get(0) })});
        try b.write(out, tc, try b.xf(.fma, &.{ d, input, update.get(0) }));
    }
    try b.loopEnd(time, &.{});
}

fn emitBandwidth(b: *SpirvBuilder, item: Id, count: u32) !void {
    const vectors = count / 4;
    const tail = count % 4;
    if (vectors == 0 or (tail != 0 and @as(u64, vectors) * 16 > std.math.maxInt(u32))) {
        const out = try b.buffer(.float, 0, false);
        const x = try b.buffer(.float, 1, true);
        const base = try b.imm(.imul, item, 4);
        for (0..@min(count, 4)) |l| {
            const lane: u32 = @intCast(l);
            const index = try b.imm(.iadd, base, lane);
            if (lane >= tail) {
                const full = try b.ifBegin(try b.cmp(.ult, item, try b.u(vectors)));
                try b.write(out, index, try b.read(x, index));
                try b.ifEnd(full);
            } else try b.write(out, index, try b.read(x, index));
        }
        return;
    }
    // True 16-byte vector loads/stores, plus an explicitly laid out scalar tail
    // in the same descriptor. No overread or requirement to pad caller arrays.
    const storage = @backingInt(Storage.storage_buffer);
    const vec4 = try b.typ(.type_vector, &.{ b.ty_f32, 4 });
    const vecs = if (tail == 0)
        try b.typ(.type_runtime_array, &.{vec4})
    else
        try b.typ(.type_array, &.{ vec4, try b.u(vectors) });
    try b.decorate(vecs, .array_stride, &.{16});
    const block = if (tail == 0) try b.typ(.type_struct, &.{vecs}) else blk: {
        const floats = try b.typ(.type_array, &.{ b.ty_f32, try b.u(tail) });
        try b.decorate(floats, .array_stride, &.{4});
        break :blk try b.typ(.type_struct, &.{ vecs, floats });
    };
    try b.decorate(block, .block, &.{});
    try b.annotations.ins(b.allocator, .member_decorate, &.{ block, 0, @backingInt(Decoration.offset) }, &.{0});
    if (tail != 0) try b.annotations.ins(b.allocator, .member_decorate, &.{ block, 1, @backingInt(Decoration.offset) }, &.{vectors * 16});
    const block_ptr = try b.typ(.type_pointer, &.{ storage, block });
    const vec_ptr = try b.typ(.type_pointer, &.{ storage, vec4 });
    const out = try b.bufferVariable(block_ptr, 0, false);
    const x = try b.bufferVariable(block_ptr, 1, true);
    const guard = if (tail != 0) try b.ifBegin(try b.cmp(.ult, item, try b.u(vectors))) else null;
    const op = try b.result(.access_chain, vec_ptr, &.{ out, try b.u(0), item });
    const ip = try b.result(.access_chain, vec_ptr, &.{ x, try b.u(0), item });
    try b.instruction(.store, &.{ op, try b.result(.load, vec4, &.{ip}) });
    if (guard) |full| {
        try b.ifEnd(full);
        const last = try b.ifBegin(try b.cmp(.iequal, item, try b.u(vectors)));
        for (0..tail) |l| {
            const idx = try b.u(@intCast(l));
            const o = try b.result(.access_chain, b.buffer_f32.scalar_ptr, &.{ out, try b.u(1), idx });
            const t = try b.result(.access_chain, b.buffer_f32.scalar_ptr, &.{ x, try b.u(1), idx });
            try b.instruction(.store, &.{ o, try b.result(.load, b.ty_f32, &.{t}) });
        }
        try b.ifEnd(last);
    }
}

fn erf(b: *SpirvBuilder, x: Id) !Id {
    const zero = try b.f(0);
    const one = try b.f(1);
    const abs_x = try b.xf(.abs, &.{x});
    const t = try b.fi(.fdiv, one, try b.fi(.fadd, one, try b.fi(.fmul, try b.f(0.3275911), abs_x)));
    var poly = try b.f(1.061405429);
    for ([_]f32{ -1.453152027, 1.421413741, -0.284496736, 0.254829592 }) |c| {
        poly = try b.fi(.fadd, try b.fi(.fmul, poly, t), try b.f(c));
    }
    poly = try b.fi(.fmul, poly, t);
    const exp = try b.xf(.exp, &.{try b.negate(try b.fi(.fmul, x, x))});
    const mag = try b.fi(.fsub, one, try b.fi(.fmul, poly, exp));
    const signed_value = try b.choose(.float, try b.cmp(.ford_lt, x, zero), try b.negate(mag), mag);
    return b.choose(.float, try b.cmp(.ford_equal, x, zero), x, signed_value);
}

fn unary(b: *SpirvBuilder, kind: ir.UnaryKind, x: Id) Allocator.Error!Id {
    switch (kind) {
        .neg => return b.negate(x),
        .abs => return b.xf(.abs, &.{x}),
        .exp => return b.xf(.exp, &.{x}),
        .log => return b.xf(.log, &.{x}),
        .sqrt => return b.xf(.sqrt, &.{x}),
        .rsqrt => return b.xf(.rsqrt, &.{x}),
        .sin => return b.xf(.sin, &.{x}),
        .cos => return b.xf(.cos, &.{x}),
        .tanh => return b.xf(.tanh, &.{x}),
        .sigmoid, .silu => {
            const one = try b.f(1);
            const e = try b.xf(.exp, &.{try b.negate(x)});
            return b.fi(.fdiv, if (kind == .silu) x else one, try b.fi(.fadd, one, e));
        },
        .gelu => {
            const z = try erf(b, try b.fi(.fmul, x, try b.f(0.7071067812)));
            return b.fi(.fmul, try b.fi(.fmul, try b.f(0.5), x), try b.fi(.fadd, try b.f(1), z));
        },
        .relu => return b.xf(.fmax, &.{ x, try b.f(0) }),
        .erf => return erf(b, x),
        .softplus => {
            const z = try b.xf(.exp, &.{try b.negate(try b.xf(.abs, &.{x}))});
            const log = try b.xf(.log, &.{try b.fi(.fadd, try b.f(1), z)});
            const small = try b.cmp(.ford_lt, z, try b.f(1e-4));
            return b.fi(.fadd, try b.xf(.fmax, &.{ x, try b.f(0) }), try b.choose(.float, small, z, log));
        },
        .cast => return x,
    }
}

fn unpackHalf(b: *SpirvBuilder, bits: Id) !Id {
    const pair = try b.ext(b.ty_v2f, .unpack_half2, &.{bits});
    return b.result(.composite_extract, b.ty_f32, &.{ pair, 0 });
}

fn cast(b: *SpirvBuilder, dtype: ir.DType, v: Id) !Id {
    switch (dtype) {
        .f32 => return v,
        .f16 => {
            const pair = try b.result(.composite_construct, b.ty_v2f, &.{ v, try b.f(0) });
            const bits = try b.ext(b.ty_u32, .pack_half2, &.{pair});
            return unpackHalf(b, bits);
        },
        .bf16 => {
            const bits = try b.result(.bitcast, b.ty_u32, &.{v});
            const mag = try b.imm(.bit_and, bits, 0x7fffffff);
            const nan = try b.cmp(.ugt, mag, try b.u(0x7f800000));
            const quiet = try b.imm(.bit_or, bits, 0x00400000);
            const lsb = try b.imm(.bit_and, try b.imm(.shift_right_logical, bits, 16), 1);
            const rounded = try b.ui(.iadd, try b.imm(.iadd, bits, 0x7fff), lsb);
            const result = try b.imm(.bit_and, try b.choose(.uint, nan, quiet, rounded), 0xffff0000);
            return b.result(.bitcast, b.ty_f32, &.{result});
        },
        else => unreachable,
    }
}

fn applyEpilogue(b: *SpirvBuilder, chain: ir.EpilogueChain, value: Id, index: Id, channel: Id) !Id {
    const bindings = try contract.epilogueBindings(chain);
    var bufs: [ir.max_epilogue_ops]Buffer = undefined;
    for (bufs[0..bindings.len], 4..) |*buf, slot| buf.* = try b.buffer(.float, @intCast(slot), true);
    return applyBoundEpilogue(b, chain, bindings, bufs[0..bindings.len], value, index, channel);
}

fn applyBoundEpilogue(b: *SpirvBuilder, chain: ir.EpilogueChain, bindings: contract.Bindings, bufs: []const Buffer, value: Id, index: Id, channel: Id) !Id {
    var v = value;
    for (chain.slice()) |op| {
        v = switch (op) {
            .unary => |kind| try unary(b, kind, v),
            .add_bias => |id| try b.fi(.fadd, v, try b.read(bufs[bindings.index(id).?], channel)),
            .mul_scale => |id| try b.fi(.fmul, v, try b.read(bufs[bindings.index(id).?], channel)),
            .add_residual => |id| try b.fi(.fadd, v, try b.read(bufs[bindings.index(id).?], index)),
            .clamp => |p| try b.xf(.fclamp, &.{ v, try b.f(p.lo), try b.f(p.hi) }),
            .softcap => |f| blk: {
                const scale = try b.f(f);
                break :blk try b.fi(.fmul, scale, try b.xf(.tanh, &.{try b.fi(.fdiv, v, scale)}));
            },
            .cast => |dtype| try cast(b, dtype, v),
            .orth_transform => v,
            .quant_pack => unreachable,
        };
    }
    return v;
}

fn operandIndex(b: *SpirvBuilder, i: Id, broadcast: contract.Elementwise.Broadcast, count: u32) !Id {
    if (broadcast.period == 1) return b.u(0);
    const base = if (broadcast.repeat == 1) i else try b.imm(.udiv, i, broadcast.repeat);
    return if (broadcast.period >= ceilDiv(count, broadcast.repeat)) base else b.imm(.umod, base, broadcast.period);
}

fn binary(b: *SpirvBuilder, kind: ir.BinaryKind, a: Id, c: Id) Allocator.Error!Id {
    return switch (kind) {
        .add => b.fi(.fadd, a, c),
        .sub => b.fi(.fsub, a, c),
        .mul => b.fi(.fmul, a, c),
        .div => b.fi(.fdiv, a, c),
        .min => b.xf(.fmin, &.{ a, c }),
        .max => b.xf(.fmax, &.{ a, c }),
        .pow => b.xf(.pow, &.{ a, c }),
    };
}

fn emitElementwise(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.Elementwise) !void {
    const a = try b.read(x, try operandIndex(b, i, p.lhsBroadcast(), p.count));
    const v = switch (p.op) {
        .unary => |kind| try unary(b, kind, a),
        .binary => |kind| blk: {
            const rhs = try b.buffer(.float, 2, true);
            const j = try operandIndex(b, i, p.rhsBroadcast(), p.count);
            break :blk try binary(b, kind, a, try b.read(rhs, j));
        },
        .rope => |width| blk: {
            const rhs = try b.buffer(.float, 2, true);
            const r = try b.imm(.bit_and, try b.imm(.umod, i, width), 0xfffffffe);
            const cos = try b.read(rhs, r);
            const sin = try b.read(rhs, try b.imm(.iadd, r, 1));
            const other = try b.read(x, try b.imm(.bit_xor, i, 1));
            const even = try b.cmp(.iequal, try b.imm(.bit_and, i, 1), try b.u(0));
            const rotated = try b.choose(.float, even, try b.negate(other), other);
            break :blk try b.fi(.fadd, try b.fi(.fmul, a, cos), try b.fi(.fmul, rotated, sin));
        },
        .swiglu => blk: {
            const rhs = try b.buffer(.float, 2, true);
            break :blk try b.fi(.fmul, try unary(b, .silu, a), try b.read(rhs, i));
        },
    };
    const channel = if (p.channels == 0) i else try b.imm(.umod, i, p.channels);
    try b.write(out, i, try applyEpilogue(b, p.epilogue, v, i, channel));
}

fn packedField(b: *SpirvBuilder, buf: Buffer, byte: Id, mask: u32) !Id {
    // 16-bit fields start at even byte offsets, including at the end of a word.
    const word = try b.read(buf, try b.imm(.shift_right_logical, byte, 2));
    const shift = try b.imm(.shift_left_logical, try b.imm(.bit_and, byte, 3), 3);
    return b.imm(.bit_and, try b.ui(.shift_right_logical, word, shift), mask);
}

fn byteField(b: *SpirvBuilder, w: Buffer, base: Id, offset: Id) !Id {
    return packedField(b, w, try b.ui(.iadd, base, offset), 255);
}

fn halfField(b: *SpirvBuilder, w: Buffer, base: Id, off: u32) !Id {
    return unpackHalf(b, try packedField(b, w, try b.imm(.iadd, base, off), 65535));
}

fn signedByteFloat(b: *SpirvBuilder, bits: Id) !Id {
    return b.fi(.fsub, try b.asFloat(try b.imm(.bit_xor, bits, 128)), try b.f(128));
}

fn q4KScaleMin(b: *SpirvBuilder, w: Buffer, base: Id, g: Id, factors: Id) ![2]Id {
    const m = try b.imm(.umod, g, 4);
    const lo = try byteField(b, w, base, try b.imm(.iadd, m, 4));
    const hi = try byteField(b, w, base, try b.imm(.iadd, m, 8));
    const middle = try byteField(b, w, base, try b.imm(.iadd, m, 12));
    const first = try b.cmp(.ult, g, try b.u(4));
    const scale_high = try b.imm(.shift_left_logical, try b.imm(.shift_right_logical, lo, 6), 4);
    const min_high = try b.imm(.shift_left_logical, try b.imm(.shift_right_logical, hi, 6), 4);
    const scale_tail = try b.ui(.bit_or, try b.imm(.bit_and, middle, 15), scale_high);
    const min_tail = try b.ui(.bit_or, try b.imm(.shift_right_logical, middle, 4), min_high);
    const sc = try b.choose(.uint, first, try b.imm(.bit_and, lo, 63), scale_tail);
    const mn = try b.choose(.uint, first, try b.imm(.bit_and, hi, 63), min_tail);
    const d = try b.result(.composite_extract, b.ty_f32, &.{ factors, 0 });
    const dmin = try b.result(.composite_extract, b.ty_f32, &.{ factors, 1 });
    return .{ try b.fi(.fmul, d, try b.asFloat(sc)), try b.fi(.fmul, dmin, try b.asFloat(mn)) };
}

fn q4KFactors(b: *SpirvBuilder, w: Buffer, base: Id) !Id {
    // Q4_K's block and row strides are multiples of a word.
    return b.ext(b.ty_v2f, .unpack_half2, &.{try b.read(w, try b.imm(.shift_right_logical, base, 2))});
}

const Weights = struct {
    buf: Buffer,
    codec: contract.CodecId,
    k: u32,
    n: u32,

    fn at(w: Weights, b: *SpirvBuilder, row: Id, j: Id, expert: ?Id) !Id {
        if (quant_codec.exl3Rate(w.codec)) |rate| return exl3Weight(b, w, rate, row, j, expert);
        const bank_row = if (expert) |e| try b.ui(.iadd, try b.imm(.imul, e, w.n), row) else row;
        return rowWeightValue(b, w.buf, w.codec, w.k, bank_row, j);
    }
};

fn exl3Weight(b: *SpirvBuilder, w: Weights, rate: u32, row: Id, j: Id, expert: ?Id) !Id {
    const words = 4 * rate;
    const tile = try b.ui(.iadd, try b.imm(.imul, try b.imm(.udiv, j, 16), w.n / 16), try b.imm(.udiv, row, 16));
    const bank_tile = if (expert) |e| try b.ui(.iadd, try b.imm(.imul, e, (w.n / 16) * (w.k / 16)), tile) else tile;
    const base = try b.imm(.imul, bank_tile, words);

    // Invert the decoder's bitstream lane and step mapping inside a tile.
    const lane_hi = try b.imm(.shift_left_logical, try b.imm(.bit_and, row, 7), 2);
    const lane_lo = try b.imm(.shift_right_logical, try b.imm(.bit_and, j, 6), 1);
    const lane = try b.ui(.bit_or, lane_hi, lane_lo);
    const step_hi = try b.imm(.shift_right_logical, try b.imm(.bit_and, row, 8), 1);
    const step_mid = try b.imm(.shift_right_logical, try b.imm(.bit_and, j, 8), 2);
    const step = try b.ui(.bit_or, try b.ui(.bit_or, step_hi, step_mid), try b.imm(.bit_and, j, 1));
    const end = try b.imm(.udiv, try b.imm(.imul, try b.imm(.iadd, step, 1), rate), 2);
    const bits = words * 32;
    const end_in_tile = try b.ui(.iadd, try b.imm(.imul, lane, words), end);
    const start = try b.imm(.umod, try b.imm(.iadd, end_in_tile, bits - 16), bits);
    const bit = try b.imm(.bit_and, start, 31);
    const word = try b.imm(.shift_right_logical, start, 5);
    const a = try b.read(w.buf, try b.ui(.iadd, base, word));
    const high = try b.imm(.shift_right_logical, try b.ui(.shift_left_logical, a, bit), 16);
    const straddles = try b.ifBegin(try b.cmp(.ugt, bit, try b.u(16)));
    const next_word = try b.imm(.umod, try b.imm(.iadd, word, 1), words);
    const z = try b.read(w.buf, try b.ui(.iadd, base, next_word));
    const shift = try b.ui(.isub, try b.u(48), bit);
    const whole = try b.ui(.bit_or, high, try b.ui(.shift_right_logical, z, shift));
    const state = try b.ifResult(straddles, .uint, whole, high);
    return exl3Mul1(b, state);
}

fn exl3Mul1(b: *SpirvBuilder, state: Id) !Id {
    // mul1 rounds a dyadic affine function of the sum of four mixed bytes to
    // binary16. The exact value is a normal half-range float for every sum
    // in [0,1020] (minimum magnitude 476*2^-18). Round the low 13 mantissa
    // bits explicitly to ties-even, without depending on driver half modes.
    const x = try b.imm(.imul, state, 0x83dcd12d);
    const pairs = try b.ui(.iadd, try b.imm(.bit_and, x, 0x00ff00ff), try b.imm(.bit_and, try b.imm(.shift_right_logical, x, 8), 0x00ff00ff));
    const sum = try b.ui(.iadd, try b.imm(.bit_and, pairs, 0xffff), try b.imm(.shift_right_logical, pairs, 16));
    const exact = try b.xf(.fma, &.{ try b.asFloat(sum), try b.f(1774 * 0x1p-18), try b.f((1024 * 1774 - 1329 * 2048) * 0x1p-18) });
    const raw = try b.result(.bitcast, b.ty_u32, &.{exact});
    const tie = try b.imm(.bit_and, try b.imm(.shift_right_logical, raw, 13), 1);
    const rounded = try b.imm(.bit_and, try b.ui(.iadd, try b.imm(.iadd, raw, 0xfff), tie), 0xffffe000);
    return b.result(.bitcast, b.ty_f32, &.{rounded});
}

// A logical 32-lane tile needs neither a physical subgroup of a particular
// width nor optional SPIR-V capabilities. Four adjacent lanes share two
// output rows and each lane reuses the same ring words for eight weights.
const Trellis = struct {
    k: u32,
    n: u32,
    rows: u32,
    rate: u32,
    batch: u32 = 1,
    grouped: ?contract.GroupedMatmul = null,
    epilogue: ir.EpilogueChain = .{},
    shuffle: bool = false,

    fn fromSpec(spec: CodegenSpec) ?Trellis {
        return switch (spec) {
            .matvec_quant => |p| if (p.split_k == 1) .{ .k = p.k, .n = p.n, .rows = 1, .rate = quant_codec.exl3Rate(p.codec_id) orelse return null, .epilogue = p.epilogue } else null,
            .matmul_tiled => |p| if (p.m >= 4 and p.m % 4 == 0) .{
                .k = p.k,
                .n = p.n,
                .rows = p.m,
                .batch = if (p.m >= 16 and p.m % 8 == 0) 8 else 4,
                .rate = quant_codec.exl3Rate(p.codec_id) orelse return null,
                .epilogue = p.epilogue,
            } else null,
            .grouped_matmul => |p| .{ .k = p.k, .n = p.n, .rows = p.tokens * (if (p.weighted_reduce) @as(u32, 1) else p.top_k), .rate = quant_codec.exl3Rate(p.codec_id) orelse return null, .grouped = p },
            else => null,
        };
    }

    fn parts(p: Trellis) u32 {
        return if (p.k >= 1024) 4 else if (p.k >= 512) 2 else 1;
    }

    fn dispatch(p: Trellis) contract.Dispatch {
        return .{ .groups = workgroupGrid(p.n / 16 * (p.rows / p.batch)), .local = .{ p.parts() * 32, 1, 1 } };
    }
};

fn shuffledTrellis(spec: KernelSpec) ?Trellis {
    const code = spec.codegen();
    _ = code.outputLen() catch return null;
    var p = Trellis.fromSpec(code) orelse return null;
    if (p.rate != 8 or p.grouped != null or p.k % 128 != 0 or p.n % 16 != 0) return null;
    p.shuffle = true;
    return p;
}

pub fn dispatchTrellisShuffle(spec: KernelSpec) ?contract.Dispatch {
    return (shuffledTrellis(spec) orelse return null).dispatch();
}

pub fn emitTrellisShuffle(allocator: Allocator, spec: KernelSpec) Error![]u32 {
    const p = shuffledTrellis(spec) orelse return error.UnsupportedKernel;
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const group = try b.startWithLane(p.dispatch(), true, 0, true);
    try emitTrellis(&b, group, p);
    return b.finish();
}

fn emitTrellis(b: *SpirvBuilder, group: Id, p: Trellis) !void {
    const out = try b.buffer(.float, 0, false);
    const x = try b.buffer(.float, 1, true);
    const w = try b.buffer(.uint, 2, true);
    const tiles = p.n / 16;
    const live = try b.ifBegin(try b.cmp(.ult, group, try b.u(tiles * (p.rows / p.batch))));
    const tile = try b.imm(.umod, group, tiles);
    const row = try b.imm(.udiv, group, tiles);
    const lane = if (p.shuffle) b.local_index else try b.imm(.bit_and, b.local_index, 31);
    const part = if (p.shuffle) b.subgroup_index else try b.imm(.shift_right_logical, b.local_index, 5);
    const lid = if (p.shuffle) try b.ui(.iadd, try b.imm(.imul, part, 32), lane) else b.local_index;
    const zero = try b.f(0);
    var acc: [16]Id = undefined;
    if (p.batch > 1) {
        const input = try b.imm(.imul, row, p.batch * p.k);
        switch (p.batch) {
            4 => acc[0..8].* = try trellisDotRows(4, b, w, x, p, try b.u(0), tile, input, lane, part),
            8 => acc = try trellisDotRows(8, b, w, x, p, try b.u(0), tile, input, lane, part),
            else => unreachable,
        }
    } else if (p.grouped) |g| {
        const indices = try b.buffer(.uint, 3, true);
        const token = if (g.weighted_reduce) row else try b.imm(.udiv, row, g.top_k);
        const input = try b.imm(.imul, token, p.k);
        if (g.weighted_reduce) {
            const scores = try b.buffer(.float, 4, true);
            const first = try b.imm(.imul, row, g.top_k);
            const loop = try b.loopBegin(try b.u(g.top_k), &.{ .{ .ty = b.ty_f32, .id = zero }, .{ .ty = b.ty_f32, .id = zero } });
            const route = try b.ui(.iadd, first, loop.index);
            const e = try b.read(indices, route);
            const valid = try b.ifBegin(try b.cmp(.ult, e, try b.u(g.experts)));
            const base = try b.imm(.imul, e, p.k / 16 * tiles * (4 * p.rate));
            const dot = try trellisDot(b, w, x, p, base, tile, input, lane, part);
            const score = try b.read(scores, route);
            const merged = [2]Id{
                try b.xf(.fma, &.{ dot[0], score, loop.get(0) }),
                try b.xf(.fma, &.{ dot[1], score, loop.get(1) }),
            };
            const yes = b.current_label;
            try b.instruction(.branch, &.{valid.merge});
            try b.label(valid.merge);
            var next: [2]Id = undefined;
            for (&next, merged, 0..) |*dst, v, j| dst.* = try b.result(.merge_value, b.ty_f32, &.{ v, yes, loop.get(j), valid.from });
            try b.loopEnd(loop, &next);
            acc[0..2].* = .{ loop.get(0), loop.get(1) };
        } else {
            const e = try b.read(indices, row);
            const valid = try b.ifBegin(try b.cmp(.ult, e, try b.u(g.experts)));
            const base = try b.imm(.imul, e, p.k / 16 * tiles * (4 * p.rate));
            const dot = try trellisDot(b, w, x, p, base, tile, input, lane, part);
            const yes = b.current_label;
            try b.instruction(.branch, &.{valid.merge});
            try b.label(valid.merge);
            for (acc[0..2], dot) |*dst, v| dst.* = try b.result(.merge_value, b.ty_f32, &.{ v, yes, zero, valid.from });
        }
    } else acc[0..2].* = try trellisDot(b, w, x, p, try b.u(0), tile, try b.u(0), lane, part);
    if (p.shuffle) {
        try finishTrellisShuffle(b, p, out, acc[0 .. p.batch * 2], row, tile, lane, part);
        try b.ifEnd(live);
        return;
    }
    const stride = 32 * p.parts();
    const scratch = try b.floatArray(.workgroup, stride * 2 * p.batch);
    for (acc[0 .. p.batch * 2], 0..) |v, half| {
        const address = try b.floatAddress(scratch, try b.imm(.iadd, lid, @intCast(half * stride)));
        try b.instruction(.store, &.{ address, v });
    }
    try b.workgroupBarrier();
    const writer = try b.ifBegin(try b.cmp(.ult, lid, try b.u(16)));
    const start = try b.imm(.imul, try b.imm(.bit_and, lid, 7), 4);
    const at = try b.ui(.iadd, start, try b.imm(.imul, try b.imm(.udiv, lid, 8), stride));
    const channel = try b.ui(.iadd, try b.imm(.imul, tile, 16), lid);
    const first = try b.ui(.iadd, try b.imm(.imul, row, p.n * p.batch), channel);
    for (0..p.batch) |token| {
        var sum = zero;
        for (0..p.parts()) |split| {
            var v: [4]Id = undefined;
            for (&v, 0..) |*value, j| value.* = try b.result(.load, b.ty_f32, &.{try b.floatAddress(scratch, try b.imm(.iadd, at, @intCast(token * 2 * stride + 32 * split + j)))});
            sum = try b.fi(.fadd, sum, try b.fi(.fadd, try b.fi(.fadd, v[0], v[1]), try b.fi(.fadd, v[2], v[3])));
        }
        const i = if (token == 0) first else try b.imm(.iadd, first, @intCast(token * p.n));
        try b.write(out, i, try applyEpilogue(b, p.epilogue, sum, i, channel));
    }
    try b.ifEnd(writer);
    try b.ifEnd(live);
}

fn finishTrellisShuffle(b: *SpirvBuilder, p: Trellis, out: Buffer, acc: []Id, row: Id, tile: Id, lane: Id, part: Id) !void {
    const scope = try b.u(3);
    for (acc) |*v| {
        for ([_]u32{ 1, 2 }) |shift| {
            const other = try b.result(.subgroup_shuffle_xor, b.ty_f32, &.{ scope, v.*, try b.u(shift) });
            v.* = try b.fi(.fadd, v.*, other);
        }
    }
    const column = try b.imm(.shift_right_logical, lane, 2);
    const leader = try b.cmp(.iequal, try b.imm(.bit_and, lane, 3), try b.u(0));
    const writer = try b.ifBegin(leader);
    const scratch = if (p.parts() != 1) try b.floatArray(.workgroup, p.parts() * 16 * p.batch) else undefined;
    for (acc, 0..) |v, j| {
        const c = try b.imm(.iadd, column, @intCast((j % 2) * 8));
        if (p.parts() == 1) {
            const channel = try b.ui(.iadd, try b.imm(.imul, tile, 16), c);
            const base = try b.imm(.iadd, try b.imm(.imul, row, p.batch * p.n), @intCast((j / 2) * p.n));
            const dst = try b.ui(.iadd, base, channel);
            try b.write(out, dst, try applyEpilogue(b, p.epilogue, v, dst, channel));
        } else {
            const base = try b.imm(.iadd, try b.imm(.imul, part, 16), @intCast((j / 2) * p.parts() * 16));
            try b.writeFloat(scratch, try b.ui(.iadd, base, c), v);
        }
    }
    try b.ifEnd(writer);
    if (p.parts() == 1) return;
    try b.workgroupBarrier();
    const first_part = try b.ifBegin(try b.cmp(.logical_and, try b.cmp(.iequal, part, try b.u(0)), try b.cmp(.ult, lane, try b.u(16))));
    const channel = try b.ui(.iadd, try b.imm(.imul, tile, 16), lane);
    for (0..p.batch) |token| {
        var sum = try b.f(0);
        for (0..p.parts()) |split| sum = try b.fi(.fadd, sum, try b.readFloat(scratch, try b.imm(.iadd, lane, @intCast(16 * (token * p.parts() + split)))));
        const base = try b.imm(.iadd, try b.imm(.imul, row, p.batch * p.n), @intCast(token * p.n));
        const dst = try b.ui(.iadd, base, channel);
        try b.write(out, dst, try applyEpilogue(b, p.epilogue, sum, dst, channel));
    }
    try b.ifEnd(first_part);
}

fn trellisDot(b: *SpirvBuilder, w: Buffer, x: Buffer, p: Trellis, base: Id, tile: Id, input: Id, lane: Id, part: Id) ![2]Id {
    return trellisDotRows(1, b, w, x, p, base, tile, input, lane, part);
}

fn trellisDotRows(comptime rows: usize, b: *SpirvBuilder, w: Buffer, x: Buffer, p: Trellis, base: Id, tile: Id, input: Id, lane: Id, part: Id) ![2 * rows]Id {
    const words = 4 * p.rate;
    const first = try b.imm(.iadd, try b.imm(.imul, lane, words), 32 * words - 16);
    const bit = try b.imm(.bit_and, first, 31);
    const back = try b.ui(.isub, try b.u(31), bit);
    const a = try b.imm(.umod, try b.imm(.shift_right_logical, first, 5), words);
    const c = try b.imm(.umod, try b.imm(.iadd, a, 1), words);
    const d = try b.imm(.umod, try b.imm(.iadd, a, 2), words);
    const k0 = try b.imm(.imul, try b.imm(.bit_and, lane, 3), 2);
    const zero = try b.f(0);
    const parts = p.parts();
    const tiles_k = p.k / 16;
    const trips = if (tiles_k % parts == 0) try b.u(tiles_k / parts) else try b.choose(.uint, try b.cmp(.ult, part, try b.u(tiles_k % parts)), try b.u(ceilDiv(tiles_k, parts)), try b.u(tiles_k / parts));
    const loop = try b.loopBegin(trips, &@as([2 * rows]Value, @splat(.{ .ty = b.ty_f32, .id = zero })));
    const kt = try b.ui(.iadd, try b.imm(.imul, loop.index, parts), part);
    const w_tile = try b.ui(.iadd, base, try b.imm(.imul, try b.ui(.iadd, try b.imm(.imul, kt, p.n / 16), tile), words));
    const hi, const lo = if (p.shuffle) blk: {
        const word = try b.read(w, try b.ui(.iadd, w_tile, lane));
        const prev = try b.imm(.bit_and, try b.imm(.iadd, lane, 31), 31);
        const peer = try b.result(.subgroup_shuffle, b.ty_u32, &.{ try b.u(3), word, prev });
        break :blk .{
            try b.ui(.bit_or, try b.imm(.shift_left_logical, peer, 16), try b.imm(.shift_right_logical, word, 16)),
            try b.imm(.shift_left_logical, word, 16),
        };
    } else blk: {
        const wa = try b.read(w, try b.ui(.iadd, w_tile, a));
        const wb = try b.read(w, try b.ui(.iadd, w_tile, c));
        const wc = if (p.rate == 7 or p.rate == 10 or p.rate == 12) try b.read(w, try b.ui(.iadd, w_tile, d)) else try b.u(0);
        break :blk .{
            try b.ui(.bit_or, try b.ui(.shift_left_logical, wa, bit), try b.ui(.shift_right_logical, try b.imm(.shift_right_logical, wb, 1), back)),
            try b.ui(.bit_or, try b.ui(.shift_left_logical, wb, bit), try b.ui(.shift_right_logical, try b.imm(.shift_right_logical, wc, 1), back)),
        };
    };
    const x0 = try b.ui(.iadd, input, try b.ui(.iadd, try b.imm(.imul, kt, 16), k0));
    var sums: [2 * rows]Id = undefined;
    for (&sums, 0..) |*sum, j| sum.* = loop.get(j);
    for ([_]u32{ 0, 1, 8, 9 }, 0..) |j, i| {
        var act: [rows]Id = undefined;
        for (&act, 0..) |*v, token| v.* = try b.read(x, try b.imm(.iadd, x0, j + @as(u32, @intCast(token)) * p.k));
        for (0..2) |col| {
            const end: u32 = @intCast((1 + i + 4 * col) * p.rate / 2);
            const window = if (end <= 16) try b.imm(.shift_right_logical, hi, 16 - end) else if (end < 48)
                try b.ui(.bit_or, try b.imm(.shift_left_logical, hi, end - 16), try b.imm(.shift_right_logical, lo, 48 - end))
            else
                lo;
            const weight = try exl3Mul1(b, try b.imm(.bit_and, window, 65535));
            for (act, 0..) |v, token| {
                const sum = &sums[token * 2 + col];
                sum.* = try b.xf(.fma, &.{ weight, v, sum.* });
            }
        }
    }
    try b.loopEnd(loop, &sums);
    for (&sums, 0..) |*sum, j| sum.* = loop.get(j);
    return sums;
}

fn withSign(b: *SpirvBuilder, positive: Id, sign: Id) !Id {
    const bits = try b.result(.bitcast, b.ty_u32, &.{positive});
    return b.result(.bitcast, b.ty_f32, &.{try b.ui(.bit_or, bits, sign)});
}

fn decodeE4M3(b: *SpirvBuilder, raw: Id) !Id {
    const e = try b.imm(.bit_and, try b.imm(.shift_right_logical, raw, 3), 15);
    const mant = try b.imm(.bit_and, raw, 7);
    const sub = try b.fi(.fmul, try b.asFloat(mant), try b.f(0x1p-9));
    const is_sub = try b.cmp(.iequal, e, try b.u(0));
    const exp_bits = try b.imm(.shift_left_logical, try b.imm(.iadd, e, 120), 23);
    const norm_bits = try b.ui(.bit_or, exp_bits, try b.imm(.shift_left_logical, mant, 20));
    const norm = try b.result(.bitcast, b.ty_f32, &.{norm_bits});
    const reserved = try b.cmp(.iequal, try b.imm(.bit_and, raw, 127), try b.u(127));
    const mag = try b.choose(.float, reserved, try b.f(std.math.nan(f32)), try b.choose(.float, is_sub, sub, norm));
    return withSign(b, mag, try b.imm(.shift_left_logical, try b.imm(.bit_and, raw, 128), 24));
}

fn e2m1Magnitude(b: *SpirvBuilder, raw: Id) !Id {
    const mag = try b.imm(.bit_and, raw, 7);
    const low = try b.fi(.fmul, try b.asFloat(mag), try b.f(0.5));
    const shift = try b.imm(.bit_and, try b.imm(.shift_right_logical, mag, 1), 1);
    const high = try b.asFloat(try b.ui(.shift_left_logical, try b.imm(.iadd, try b.imm(.bit_and, mag, 1), 2), shift));
    return b.choose(.float, try b.cmp(.ult, mag, try b.u(4)), low, high);
}

fn decodeMxFp4(b: *SpirvBuilder, e: Id, q: Id) !Id {
    // E8M0 × E2M1 is dyadic. Assemble F32 bits directly so the two
    // subnormal scale codes don't depend on the device's FP32 denorm mode.
    const mag = try b.imm(.bit_and, q, 7);
    const group = try b.imm(.shift_right_logical, mag, 1);
    const ep = try b.ui(.iadd, e, group); // final biased exponent + 1
    const has_fraction = try b.cmp(.logical_and, try b.cmp(.uge, mag, try b.u(3)), try b.cmp(.iequal, try b.imm(.bit_and, mag, 1), try b.u(1)));
    const frac = try b.choose(.uint, has_fraction, try b.u(0x00400000), try b.u(0));
    const sub_base = try b.imm(.shift_left_logical, try b.imm(.iadd, ep, 1), 22);
    const sub = try b.imm(.shift_right_logical, try b.ui(.iadd, sub_base, frac), 1);
    const norm = try b.ui(.bit_or, try b.imm(.shift_left_logical, try b.imm(.isub, ep, 1), 23), frac);
    const finite = try b.choose(.uint, try b.cmp(.ult, ep, try b.u(2)), sub, norm);
    const overflow = try b.choose(.uint, try b.cmp(.uge, ep, try b.u(256)), try b.u(0x7f800000), finite);
    const positive = try b.choose(.uint, try b.cmp(.iequal, mag, try b.u(0)), try b.u(0), overflow);
    const bits = try b.choose(.uint, try b.cmp(.iequal, e, try b.u(255)), try b.u(0x7fc00000), positive);
    const sign = try b.imm(.shift_left_logical, try b.imm(.bit_and, q, 8), 28);
    return b.result(.bitcast, b.ty_f32, &.{try b.ui(.bit_or, bits, sign)});
}

fn tq1Digit(b: *SpirvBuilder, w: Buffer, base: Id, i: Id) !Id {
    // The 256 values are laid out in 5×32, 5×16, and 4×4 trit planes.
    const first = try b.cmp(.ult, i, try b.u(160));
    const tail = try b.cmp(.uge, i, try b.u(240));
    const middle = try b.imm(.isub, i, 160);
    const last = try b.imm(.isub, i, 240);
    const offset32 = try b.imm(.bit_and, i, 31);
    const offset16 = try b.imm(.iadd, try b.imm(.bit_and, middle, 15), 32);
    const offset4 = try b.imm(.iadd, try b.imm(.bit_and, last, 3), 48);
    const offset = try b.choose(.uint, first, offset32, try b.choose(.uint, tail, offset4, offset16));
    const plane32 = try b.imm(.udiv, i, 32);
    const plane16 = try b.imm(.udiv, middle, 16);
    const plane4 = try b.imm(.udiv, last, 4);
    const plane = try b.choose(.uint, first, plane32, try b.choose(.uint, tail, plane4, plane16));
    const shift = try b.imm(.imul, try b.imm(.bit_and, plane, 3), 8);
    const lookup = try b.imm(.bit_and, try b.ui(.shift_right_logical, try b.u(0x1b090301), shift), 255);
    const pow3 = try b.choose(.uint, try b.cmp(.iequal, plane, try b.u(4)), try b.u(81), lookup);
    const q = try b.imm(.bit_and, try b.ui(.imul, try byteField(b, w, base, offset), pow3), 255);
    return b.imm(.shift_right_logical, try b.imm(.imul, q, 3), 8);
}

fn lbf11Weight(b: *SpirvBuilder, w: Buffer, k: u32, row: Id, j: Id) !Id {
    const offset_idx = try b.ui(.iadd, try b.imm(.imul, row, k / 32), try b.imm(.udiv, j, 32));
    const base = try b.read(w, offset_idx);
    const end = try b.read(w, try b.imm(.iadd, offset_idx, 1));
    const lane = try b.imm(.bit_and, j, 31);
    const raw_label = b.id();
    const packed_label = b.id();
    const merge = b.id();
    const raw = try b.cmp(.iequal, try b.ui(.isub, end, base), try b.u(64));
    try b.instruction(.selection_merge, &.{ merge, 0 });
    try b.instruction(.branch_conditional, &.{ raw, raw_label, packed_label });
    try b.label(raw_label);
    const byte = try b.imm(.imul, lane, 2);
    const raw_lo = try byteField(b, w, base, byte);
    const raw_hi = try byteField(b, w, base, try b.imm(.iadd, byte, 1));
    const raw_bits = try b.ui(.bit_or, try b.imm(.shift_left_logical, raw_hi, 24), try b.imm(.shift_left_logical, raw_lo, 16));
    try b.instruction(.branch, &.{merge});
    try b.label(packed_label);
    // Payloads need not start on a word. Read four adjacent aligned words
    // (all within the padded buffer), then funnel each pair into one plane.
    const word = try b.imm(.shift_right_logical, base, 2);
    const shift = try b.imm(.imul, try b.imm(.bit_and, base, 3), 8);
    const unaligned = try b.cmp(.inot_equal, shift, try b.u(0));
    const hi_shift = try b.imm(.bit_and, try b.ui(.isub, try b.u(32), shift), 31);
    var prev = try b.read(w, word);
    var planes: [3]Id = undefined;
    for (&planes, 1..) |*p, idx| {
        const next = try b.read(w, try b.imm(.iadd, word, @intCast(idx)));
        const lo = try b.ui(.shift_right_logical, prev, shift);
        const hi = try b.choose(.uint, unaligned, try b.ui(.shift_left_logical, next, hi_shift), try b.u(0));
        p.* = try b.ui(.bit_or, lo, hi);
        prev = next;
    }
    var code = try b.u(0);
    for (planes, 0..) |p, bit| {
        const one = try b.imm(.bit_and, try b.ui(.shift_right_logical, p, lane), 1);
        code = try b.ui(.bit_or, code, try b.imm(.shift_left_logical, one, @intCast(bit)));
    }
    const common = try b.ui(.iadd, try byteField(b, w, base, try b.u(12)), code);
    const escape = try b.ifBegin(try b.cmp(.iequal, code, try b.u(7)));
    const before = try b.imm(.isub, try b.ui(.shift_left_logical, try b.u(1), lane), 1);
    const exceptional = try b.ui(.bit_and, try b.ui(.bit_and, planes[0], planes[1]), planes[2]);
    const rank = try b.result(.bit_count, b.ty_u32, &.{try b.ui(.bit_and, before, exceptional)});
    const exponent = try b.ifResult(escape, .uint, try byteField(b, w, base, try b.imm(.iadd, rank, 45)), common);
    const sm = try byteField(b, w, base, try b.imm(.iadd, lane, 13));
    const sign = try b.imm(.shift_left_logical, try b.imm(.bit_and, sm, 128), 24);
    const mant = try b.imm(.shift_left_logical, try b.imm(.bit_and, sm, 127), 16);
    const bits = try b.ui(.bit_or, try b.ui(.bit_or, sign, mant), try b.imm(.shift_left_logical, exponent, 23));
    const packed_end = b.current_label;
    try b.instruction(.branch, &.{merge});
    try b.label(merge);
    const result = try b.result(.merge_value, b.ty_u32, &.{ raw_bits, raw_label, bits, packed_end });
    return b.result(.bitcast, b.ty_f32, &.{result});
}

fn rowWeightValue(b: *SpirvBuilder, w: Buffer, codec: contract.CodecId, k: u32, row: Id, j: Id) !Id {
    if (codec == .lbf11) return lbf11Weight(b, w, k, row, j);
    if (codec == .f32) return b.read(w, try b.ui(.iadd, try b.imm(.imul, row, k), j));
    if (codec == .f16 or codec == .bf16) {
        const elem = try b.ui(.iadd, try b.imm(.imul, row, k), j);
        const bits = try packedField(b, w, try b.imm(.imul, elem, 2), 65535);
        return if (codec == .f16) unpackHalf(b, bits) else b.result(.bitcast, b.ty_f32, &.{try b.imm(.shift_left_logical, bits, 16)});
    }
    const geom = try contract.geometry(codec);
    const block_idx = try b.imm(.udiv, j, geom.block_elems);
    const row_bytes: u32 = @intCast(geom.rowBytes(k) catch unreachable);
    const base = try b.ui(.iadd, try b.imm(.imul, row, row_bytes), try b.imm(.imul, block_idx, geom.block_bytes));
    const i = try b.imm(.umod, j, geom.block_elems);
    switch (codec) {
        .fp8_e4m3 => return decodeE4M3(b, try packedField(b, w, base, 255)),
        .fp8_e5m2 => return unpackHalf(b, try b.imm(.shift_left_logical, try packedField(b, w, base, 255), 8)),
        .nvfp4_e2m1, .mxfp4_e2m1 => {
            const nv = codec == .nvfp4_e2m1;
            const scale_bits = try packedField(b, w, base, 255);
            const pair = if (nv) try b.imm(.udiv, i, 2) else try b.imm(.umod, i, 16);
            const nibble = if (nv) try b.imm(.bit_and, i, 1) else try b.imm(.udiv, i, 16);
            const raw = try byteField(b, w, base, try b.imm(.iadd, pair, 1));
            const shift = try b.imm(.imul, nibble, 4);
            const q = try b.imm(.bit_and, try b.ui(.shift_right_logical, raw, shift), 15);
            if (!nv) return decodeMxFp4(b, scale_bits, q);
            const scale = try decodeE4M3(b, try b.imm(.bit_and, scale_bits, 127));
            const value = try b.fi(.fmul, scale, try e2m1Magnitude(b, q));
            const scale_sign = try b.imm(.shift_left_logical, try b.imm(.bit_and, scale_bits, 128), 24);
            const elem_sign = try b.imm(.shift_left_logical, try b.imm(.bit_and, q, 8), 28);
            return withSign(b, value, try b.ui(.bit_xor, scale_sign, elem_sign));
        },
        .ternary_i2_s => {
            const raw = try byteField(b, w, base, try b.imm(.bit_and, i, 31));
            const shift = try b.ui(.isub, try b.u(6), try b.imm(.imul, try b.imm(.udiv, i, 32), 2));
            const q = try b.imm(.bit_and, try b.ui(.shift_right_logical, raw, shift), 3);
            const centered = try b.fi(.fsub, try b.asFloat(q), try b.f(1));
            return b.choose(.float, try b.cmp(.iequal, q, try b.u(3)), try b.f(std.math.nan(f32)), centered);
        },
        .ternary_tq1_0, .ternary_tq2_0 => {
            const q = if (codec == .ternary_tq1_0) try tq1Digit(b, w, base, i) else blk: {
                // Two groups of 4×32 two-bit planes; code 3 decodes to 2.
                const byte = try b.ui(.iadd, try b.imm(.imul, try b.imm(.udiv, i, 128), 32), try b.imm(.bit_and, i, 31));
                const shift = try b.imm(.imul, try b.imm(.bit_and, try b.imm(.udiv, i, 32), 3), 2);
                break :blk try b.imm(.bit_and, try b.ui(.shift_right_logical, try byteField(b, w, base, byte), shift), 3);
            };
            const d = try halfField(b, w, base, geom.block_bytes - 2);
            return b.fi(.fmul, d, try b.fi(.fsub, try b.asFloat(q), try b.f(1)));
        },
        .gguf_q4_0 => {
            const raw = try byteField(b, w, base, try b.imm(.iadd, try b.imm(.umod, i, 16), 2));
            const shift = try b.imm(.imul, try b.imm(.udiv, i, 16), 4);
            const q = try b.imm(.bit_and, try b.ui(.shift_right_logical, raw, shift), 15);
            const value = try b.fi(.fsub, try b.asFloat(q), try b.f(8));
            return b.fi(.fmul, try halfField(b, w, base, 0), value);
        },
        .gguf_q8_0 => {
            const raw = try byteField(b, w, base, try b.imm(.iadd, i, 2));
            return b.fi(.fmul, try halfField(b, w, base, 0), try signedByteFloat(b, raw));
        },
        .gguf_q4_k => {
            const g = try b.imm(.udiv, i, 32);
            const scale, const min = try q4KScaleMin(b, w, base, g, try q4KFactors(b, w, base));
            const group_offset = try b.imm(.imul, try b.imm(.udiv, g, 2), 32);
            const byte_offset = try b.ui(.iadd, group_offset, try b.imm(.iadd, try b.imm(.umod, i, 32), 16));
            const raw = try byteField(b, w, base, byte_offset);
            const shift = try b.imm(.imul, try b.imm(.umod, g, 2), 4);
            const q = try b.imm(.bit_and, try b.ui(.shift_right_logical, raw, shift), 15);
            return b.fi(.fsub, try b.fi(.fmul, scale, try b.asFloat(q)), min);
        },
        .gguf_q6_k => {
            const h = try b.imm(.udiv, i, 128);
            const g = try b.imm(.umod, try b.imm(.udiv, i, 32), 4);
            const l = try b.imm(.umod, i, 32);
            const ql_block = try b.ui(.iadd, try b.imm(.imul, h, 64), try b.imm(.imul, try b.imm(.umod, g, 2), 32));
            const ql_byte = try byteField(b, w, base, try b.ui(.iadd, ql_block, l));
            const ql_shift = try b.imm(.imul, try b.imm(.udiv, g, 2), 4);
            const ql = try b.imm(.bit_and, try b.ui(.shift_right_logical, ql_byte, ql_shift), 15);
            const qh_byte = try byteField(b, w, base, try b.ui(.iadd, try b.imm(.imul, h, 32), try b.imm(.iadd, l, 128)));
            const qh = try b.imm(.bit_and, try b.ui(.shift_right_logical, qh_byte, try b.imm(.imul, g, 2)), 3);
            const q = try b.ui(.bit_or, ql, try b.imm(.shift_left_logical, qh, 4));
            const scale_offset = try b.ui(.iadd, try b.imm(.imul, h, 8), try b.imm(.imul, g, 2));
            const sc = try signedByteFloat(b, try byteField(b, w, base, try b.ui(.iadd, scale_offset, try b.imm(.iadd, try b.imm(.udiv, l, 16), 192))));
            const scale = try b.fi(.fmul, try halfField(b, w, base, 208), sc);
            return b.fi(.fmul, scale, try b.fi(.fsub, try b.asFloat(q), try b.f(32)));
        },
        else => unreachable,
    }
}

fn emitGatherRows(b: *SpirvBuilder, i: Id, out: Buffer, w: Weights) !void {
    const indices = try b.buffer(.uint, 3, true);
    const row = try b.read(indices, try b.imm(.udiv, i, w.k));
    const selection = try b.ifBegin(try b.cmp(.ult, row, try b.u(w.n)));
    const value = try w.at(b, row, try b.imm(.umod, i, w.k), null);
    try b.write(out, i, try b.ifResult(selection, .float, value, try b.f(0)));
}

fn emitTensor(b: *SpirvBuilder, i: Id, t: contract.Tensor) !void {
    const out = try b.buffer(if (t == .copy or (t == .cache_append and t.cache_append.dtype != .f32)) .uint else .float, 0, false);
    const words = switch (t) {
        .copy, .u32_to_f32 => true,
        .decode => |p| p.codec_id != .f32,
        .gather_rows => |p| p.codec_id != .f32,
        else => false,
    };
    const x = try b.buffer(if (words) .uint else .float, 1, true);
    switch (t) {
        .copy => try b.write(out, i, try b.read(x, i)),
        .u32_to_f32 => try b.write(out, i, try b.asFloat(try b.read(x, i))),
        .decode => |p| {
            const row = try b.imm(.udiv, i, p.width);
            const col = try b.imm(.umod, i, p.width);
            const w: Weights = .{ .buf = x, .codec = p.codec_id, .k = p.width, .n = p.rows };
            try b.write(out, i, try w.at(b, row, col, null));
        },
        .gather_rows => |p| try emitGatherRows(b, i, out, .{ .buf = x, .codec = p.codec_id, .k = p.width, .n = p.rows }),
        .gather_last => |p| {
            const indices = try b.buffer(.uint, 3, true);
            const index = try b.imm(.udiv, i, p.inner);
            const raw = try b.read(indices, try b.imm(.umod, index, p.count));
            const col = if (p.signed) blk: {
                const negative = try b.ifBegin(try b.cmp(.ult, try b.u(0x7fffffff), raw));
                break :blk try b.ifResult(negative, .uint, try b.imm(.iadd, raw, p.width), raw);
            } else raw;
            const selection = try b.ifBegin(try b.cmp(.ult, col, try b.u(p.width)));
            const base = try b.imm(.imul, try b.imm(.udiv, index, p.count), p.width);
            const offset = try b.imm(.imul, try b.ui(.iadd, base, col), p.inner);
            const value = try b.read(x, try b.ui(.iadd, offset, try b.imm(.umod, i, p.inner)));
            try b.write(out, i, try b.ifResult(selection, .float, value, try b.f(0)));
        },
        .concat_last => |p| {
            const rhs = try b.buffer(.float, 2, true);
            const row = try b.imm(.udiv, i, p.left + p.right);
            const col = try b.imm(.umod, i, p.left + p.right);
            const left = try b.ifBegin(try b.cmp(.ult, col, try b.u(p.left)));
            const a = try b.read(x, try b.ui(.iadd, try b.imm(.imul, row, p.left), col));
            try b.write(out, i, a);
            try b.ifEnd(left);
            const right = try b.ifBegin(try b.cmp(.uge, col, try b.u(p.left)));
            const c = try b.read(rhs, try b.ui(.iadd, try b.imm(.imul, row, p.right), try b.imm(.isub, col, p.left)));
            try b.write(out, i, c);
            try b.ifEnd(right);
        },
        .reduce_sum, .reduce_max => |p| {
            const row = try b.imm(.udiv, i, p.inner);
            const col = try b.imm(.umod, i, p.inner);
            const base = try b.ui(.iadd, try b.imm(.imul, row, p.width * p.inner), col);
            const value = try fold(b, x, base, try b.u(p.width), if (t == .reduce_max) .max else .sum, try b.f(0), p.inner);
            try b.write(out, i, value);
        },
        .cache_append => |p| {
            const indices = try b.buffer(.uint, 3, true);
            const position = try b.read(indices, try b.u(0));
            const first = try b.imm(.umod, position, p.capacity);
            const row_words = p.wordsPerRow();
            const row = if (p.rows == 1) first else blk: {
                const r = try b.imm(.udiv, i, row_words);
                const left = try b.ui(.isub, try b.u(p.capacity), first);
                break :blk try b.choose(.uint, try b.cmp(.ult, r, left), try b.ui(.iadd, first, r), try b.ui(.isub, r, left));
            };
            const col = if (p.rows == 1) i else try b.imm(.umod, i, row_words);
            const src = if (p.rows == 1) col else try b.ui(.iadd, col, try b.imm(.imul, try b.imm(.udiv, i, row_words), p.input_stride / @as(u32, if (p.dtype == .f32) 1 else 2)));
            const dst = try b.ui(.iadd, try b.imm(.imul, row, row_words), col);
            if (p.dtype == .f32) {
                try b.write(out, dst, try b.read(x, src));
            } else {
                const j = try b.imm(.imul, src, 2);
                const lo = try b.read(x, j);
                const hi = try b.read(x, try b.imm(.iadd, j, 1));
                const word = if (p.dtype == .f16) blk: {
                    const pair = try b.result(.composite_construct, b.ty_v2f, &.{ lo, hi });
                    break :blk try b.ext(b.ty_u32, .pack_half2, &.{pair});
                } else blk: {
                    const l = try b.result(.bitcast, b.ty_u32, &.{try cast(b, .bf16, lo)});
                    const h = try b.result(.bitcast, b.ty_u32, &.{try cast(b, .bf16, hi)});
                    break :blk try b.ui(.bit_or, try b.imm(.shift_right_logical, l, 16), h);
                };
                try b.write(out, dst, word);
            }
        },
    }
}

fn matvecAccumulate(b: *SpirvBuilder, x: Buffer, index: Id, weight: Id, acc: Id) !Id {
    return b.xf(.fma, &.{ try b.read(x, index), weight, acc });
}

// Each unit consumes adjacent bytes and all their bit planes, reusing payload
// and dequantization parameters. The activation indices follow the GGUF layout.
fn packedMatvecStep(b: *SpirvBuilder, p: contract.Matvec, w: Buffer, x: Buffer, row: Id, unit: Id, initial: [2]Id) ![2]Id {
    if (p.codec_id == .f16 or p.codec_id == .bf16) {
        const addr = try b.ui(.iadd, try b.imm(.imul, row, p.k / 2), unit);
        const bits = try b.read(w, addr);
        const pair = if (p.codec_id == .f16) blk: {
            const half2 = try b.ext(b.ty_v2f, .unpack_half2, &.{bits});
            break :blk [2]Id{
                try b.result(.composite_extract, b.ty_f32, &.{ half2, 0 }),
                try b.result(.composite_extract, b.ty_f32, &.{ half2, 1 }),
            };
        } else [2]Id{
            try b.result(.bitcast, b.ty_f32, &.{try b.imm(.shift_left_logical, bits, 16)}),
            try b.result(.bitcast, b.ty_f32, &.{try b.imm(.bit_and, bits, 0xffff0000)}),
        };
        const j = try b.imm(.imul, unit, 2);
        return .{
            try matvecAccumulate(b, x, j, pair[0], initial[0]),
            try matvecAccumulate(b, x, try b.imm(.iadd, j, 1), pair[1], initial[1]),
        };
    }
    const geom = try contract.geometry(p.codec_id);
    const units_per_block = geom.block_elems / matvecUnit(p.codec_id, p.k);
    const block = try b.imm(.udiv, unit, units_per_block);
    const within = try b.imm(.umod, unit, units_per_block);
    const row_bytes: u32 = @intCast(geom.rowBytes(p.k) catch unreachable);
    const base = try b.ui(.iadd, try b.imm(.imul, row, row_bytes), try b.imm(.imul, block, geom.block_bytes));
    const act = try b.imm(.imul, block, geom.block_elems);
    var sums = initial;
    switch (p.codec_id) {
        .gguf_q4_k => {
            // A word provides four low and four high nibbles (two 32-value groups).
            const pair = try b.imm(.udiv, within, 8);
            const l = try b.imm(.imul, try b.imm(.umod, within, 8), 4);
            const payload_addr = try b.ui(.iadd, base, try b.imm(.iadd, try b.ui(.iadd, try b.imm(.imul, pair, 32), l), 16));
            const raw = try b.read(w, try b.imm(.shift_right_logical, payload_addr, 2));
            const factors = try q4KFactors(b, w, base);
            const group = try b.imm(.imul, pair, 2);
            const start = try b.ui(.iadd, act, try b.ui(.iadd, try b.imm(.imul, pair, 64), l));
            for (0..2) |part| {
                const t: u32 = @intCast(part);
                const scale, const min = try q4KScaleMin(b, w, base, try b.imm(.iadd, group, t), factors);
                for (0..4) |byte| {
                    const j: u32 = @intCast(byte);
                    const q = try b.imm(.bit_and, try b.imm(.shift_right_logical, raw, j * 8 + t * 4), 15);
                    const v = try b.fi(.fsub, try b.fi(.fmul, scale, try b.asFloat(q)), min);
                    sums[part] = try matvecAccumulate(b, x, try b.imm(.iadd, start, t * 32 + j), v, sums[part]);
                }
            }
        },
        .gguf_q6_k => {
            // Two adjacent low bytes per parity, and two shared high bytes.
            // The 210-byte stride guarantees halfword but not word alignment.
            const half = try b.imm(.udiv, within, 16);
            const l = try b.imm(.imul, try b.imm(.umod, within, 16), 2);
            const low_addr = try b.ui(.iadd, base, try b.ui(.iadd, try b.imm(.imul, half, 64), l));
            const lo = [2]Id{
                try packedField(b, w, low_addr, 65535),
                try packedField(b, w, try b.imm(.iadd, low_addr, 32), 65535),
            };
            const high_addr = try b.ui(.iadd, base, try b.ui(.iadd, try b.imm(.imul, half, 32), l));
            const hi = try packedField(b, w, try b.imm(.iadd, high_addr, 128), 65535);
            const d = try halfField(b, w, base, 208);
            const scale_offset = try b.ui(.iadd, try b.imm(.imul, half, 8), try b.imm(.udiv, l, 16));
            const start = try b.ui(.iadd, act, try b.ui(.iadd, try b.imm(.imul, half, 128), l));
            for (0..4) |part| {
                const t: u32 = @intCast(part);
                const sc = try signedByteFloat(b, try byteField(b, w, base, try b.imm(.iadd, scale_offset, 192 + 2 * t)));
                const scale = try b.fi(.fmul, d, sc);
                for (0..2) |byte| {
                    const j: u32 = @intCast(byte);
                    const ql = try b.imm(.bit_and, try b.imm(.shift_right_logical, lo[part % 2], j * 8 + (t / 2) * 4), 15);
                    const qh = try b.imm(.bit_and, try b.imm(.shift_right_logical, hi, j * 8 + t * 2), 3);
                    const q = try b.ui(.bit_or, ql, try b.imm(.shift_left_logical, qh, 4));
                    const centered = try b.fi(.fsub, try b.asFloat(q), try b.f(32));
                    const v = try b.fi(.fmul, scale, centered);
                    sums[byte] = try matvecAccumulate(b, x, try b.imm(.iadd, start, t * 32 + j), v, sums[byte]);
                }
            }
        },
        .gguf_q4_0, .gguf_q8_0 => {
            const l = try b.imm(.imul, within, 2);
            const addr = try b.ui(.iadd, base, try b.imm(.iadd, l, 2));
            const raw = try packedField(b, w, addr, 65535);
            const d = try halfField(b, w, base, 0);
            const start = try b.ui(.iadd, act, l);
            for (0..2) |byte| {
                const j: u32 = @intCast(byte);
                const val = try b.imm(.shift_right_logical, raw, 8 * j);
                if (p.codec_id == .gguf_q4_0) {
                    for (0..2) |part| {
                        const t: u32 = @intCast(part);
                        const q = try b.imm(.bit_and, try b.imm(.shift_right_logical, val, t * 4), 15);
                        const centered = try b.fi(.fsub, try b.asFloat(q), try b.f(8));
                        sums[part] = try matvecAccumulate(b, x, try b.imm(.iadd, start, 16 * t + j), try b.fi(.fmul, d, centered), sums[part]);
                    }
                } else {
                    const centered = try signedByteFloat(b, try b.imm(.bit_and, val, 255));
                    sums[byte] = try matvecAccumulate(b, x, try b.imm(.iadd, start, j), try b.fi(.fmul, d, centered), sums[byte]);
                }
            }
        },
        else => unreachable,
    }
    return sums;
}

fn emitMatvec(b: *SpirvBuilder, group: Id, mv: MatvecGeometry, p: contract.Matvec) !void {
    const out = try b.buffer(.float, 0, false);
    const x = try b.buffer(.float, 1, true);
    const w = try b.buffer(if (p.codec_id == .f32) .float else .uint, 2, true);
    const lid = b.local_index;
    const lane = try b.imm(.umod, lid, mv.lanes);
    const row = try b.ui(.iadd, try b.imm(.imul, group, mv.rows), try b.imm(.udiv, lid, mv.lanes));
    const in_grid = try b.cmp(.ult, group, try b.u(mv.groups));
    const valid = try b.cmp(.logical_and, in_grid, try b.cmp(.ult, row, try b.u(p.n)));
    const active = try b.ifBegin(valid);
    const zero = try b.f(0);
    const packed_unit = matvecUnit(p.codec_id, p.k) > 1;
    const zero_slot: Value = .{ .ty = b.ty_f32, .id = zero };
    const init = [_]Value{ zero_slot, zero_slot };
    const full = mv.units / mv.lanes;
    const rem = mv.units % mv.lanes;
    const steps = if (rem == 0) try b.u(full) else try b.choose(.uint, try b.cmp(.ult, lane, try b.u(rem)), try b.u(full + 1), try b.u(full));
    const loop = try b.loopBegin(steps, init[0..if (packed_unit) 2 else 1]);
    const unit = try b.ui(.iadd, try b.imm(.imul, loop.index, mv.lanes), lane);
    if (packed_unit) {
        const next = try packedMatvecStep(b, p, w, x, row, unit, .{ loop.get(0), loop.get(1) });
        try b.loopEnd(loop, &next);
    } else {
        const weights: Weights = .{ .buf = w, .codec = p.codec_id, .k = p.k, .n = p.n };
        const weight = try weights.at(b, row, unit, null);
        try b.loopEnd(loop, &.{try matvecAccumulate(b, x, unit, weight, loop.get(0))});
    }
    const acc = if (packed_unit) try b.fi(.fadd, loop.get(0), loop.get(1)) else loop.get(0);
    if (mv.lanes == 1) {
        try b.write(out, row, try applyEpilogue(b, p.epilogue, acc, row, row));
        try b.ifEnd(active);
        return;
    }
    // Even inactive rows must reach every barrier in uniform workgroup flow.
    const partial = try b.ifResult(active, .float, acc, zero);
    const scratch = try b.floatArray(.workgroup, mv.rows * mv.lanes);
    const own = try b.floatAddress(scratch, lid);
    try b.instruction(.store, &.{ own, partial });
    var stride = (std.math.ceilPowerOfTwo(u32, mv.lanes) catch unreachable) / 2;
    while (stride > 1) : (stride /= 2) {
        try b.workgroupBarrier();
        // Bound both the destination and its partner for non-power-of-two splits.
        const participate = try b.ifBegin(try b.cmp(.ult, lane, try b.u(@min(stride, mv.lanes - stride))));
        const left = try b.result(.load, b.ty_f32, &.{own});
        const peer = try b.floatAddress(scratch, try b.imm(.iadd, lid, stride));
        const right = try b.result(.load, b.ty_f32, &.{peer});
        try b.instruction(.store, &.{ own, try b.fi(.fadd, left, right) });
        try b.ifEnd(participate);
    }
    try b.workgroupBarrier();
    const writer = try b.ifBegin(try b.cmp(.logical_and, valid, try b.cmp(.iequal, lane, try b.u(0))));
    const left = try b.result(.load, b.ty_f32, &.{own});
    const peer = try b.floatAddress(scratch, try b.imm(.iadd, lid, 1));
    const right = try b.result(.load, b.ty_f32, &.{peer});
    const sum = try b.fi(.fadd, left, right);
    try b.write(out, row, try applyEpilogue(b, p.epilogue, sum, row, row));
    try b.ifEnd(writer);
}

/// Portable packed prefill: two shared K slabs feed a 4-token by
/// 2-channel register block per invocation. Neither subgroup size nor
/// native half storage is part of the buffer or dispatch contract.
pub const WideMatmul = struct {
    const tm = 32;
    const tn = 32;
    const tk = 32;
    pub const threads = 128;
    pub const shared_bytes = (tm + tn) * tk * 4;

    pub fn dispatch(p: contract.Matmul) ?contract.Dispatch {
        if (!p.prefill or p.m < 16 or p.k % tk != 0 or p.n < tn) return null;
        switch (p.codec_id) {
            .gguf_q4_k, .gguf_q6_k, .gguf_q4_0, .f16, .bf16 => {},
            else => return null,
        }
        _ = (CodegenSpec{ .matmul_tiled = p }).outputLen() catch return null;
        const groups = ceilDiv(p.n, tn) * ceilDiv(p.m, tm);
        if (groups > 65535) return null;
        return .{ .groups = .{ groups, 1, 1 }, .local = .{ threads, 1, 1 } };
    }

    pub fn emit(allocator: Allocator, p: contract.Matmul) Error![]u32 {
        const launch = WideMatmul.dispatch(p) orelse return error.UnsupportedKernel;
        var b: SpirvBuilder = .{ .allocator = allocator };
        defer b.deinit();
        const group = try b.start(launch, true, 0);
        try emitSlab(&b, group, p);
        return b.finish();
    }

    // Four consecutive weights share a packed word and dequantization
    // metadata. For 2-byte-aligned formats a +2 word straddle is legal.
    fn word4(b: *SpirvBuilder, w: Buffer, addr: Id, aligned: bool) !Id {
        const index = try b.imm(.shift_right_logical, addr, 2);
        const lo = try b.read(w, index);
        if (aligned) return lo;
        const shifted = try b.cmp(.iequal, try b.imm(.bit_and, addr, 2), try b.u(2));
        const hi = try b.read(w, try b.ui(.iadd, index, try b.choose(.uint, shifted, try b.u(1), try b.u(0))));
        const joined = try b.ui(.bit_or, try b.imm(.shift_right_logical, lo, 16), try b.imm(.shift_left_logical, hi, 16));
        return b.choose(.uint, shifted, joined, lo);
    }

    fn group4(b: *SpirvBuilder, w: Buffer, p: contract.Matmul, row: Id, k: Id) ![4]Id {
        const codec = p.codec_id;
        if (codec == .f16 or codec == .bf16) {
            const off = try b.ui(.iadd, try b.imm(.imul, row, p.k / 2), try b.imm(.udiv, k, 2));
            var result: [4]Id = undefined;
            for (0..2) |i| {
                const word = try b.read(w, try b.imm(.iadd, off, @intCast(i)));
                if (codec == .f16) {
                    const pair = try b.ext(b.ty_v2f, .unpack_half2, &.{word});
                    result[2 * i] = try b.result(.composite_extract, b.ty_f32, &.{ pair, 0 });
                    result[2 * i + 1] = try b.result(.composite_extract, b.ty_f32, &.{ pair, 1 });
                } else {
                    result[2 * i] = try b.result(.bitcast, b.ty_f32, &.{try b.imm(.shift_left_logical, word, 16)});
                    result[2 * i + 1] = try b.result(.bitcast, b.ty_f32, &.{try b.imm(.bit_and, word, 0xffff0000)});
                }
            }
            return result;
        }
        const geom = try contract.geometry(codec);
        const block = try b.imm(.udiv, k, geom.block_elems);
        const row_bytes = p.k / geom.block_elems * geom.block_bytes;
        const base = try b.ui(.iadd, try b.imm(.imul, row, row_bytes), try b.imm(.imul, block, geom.block_bytes));
        const strip = try b.imm(.bit_and, try b.imm(.udiv, k, tk), 7);
        const j = try b.imm(.bit_and, k, tk - 1);
        const scale, const bias, const raw, const shift, const upper = switch (codec) {
            .gguf_q4_k => blk: {
                const d, const m = try q4KScaleMin(b, w, base, strip, try q4KFactors(b, w, base));
                const byte = try b.ui(.iadd, try b.imm(.imul, try b.imm(.udiv, strip, 2), 32), try b.imm(.iadd, j, 16));
                const bits = try word4(b, w, try b.ui(.iadd, base, byte), true);
                break :blk .{ d, m, bits, try b.imm(.imul, try b.imm(.bit_and, strip, 1), 4), @as(?Id, null) };
            },
            .gguf_q6_k => blk: {
                const low_bytes = try b.ui(.iadd, try b.imm(.imul, try b.imm(.udiv, strip, 4), 64), try b.imm(.imul, try b.imm(.bit_and, strip, 1), 32));
                const high_bytes = try b.imm(.iadd, try b.imm(.imul, try b.imm(.udiv, strip, 4), 32), 128);
                const ptr = try b.ui(.iadd, base, j);
                const lo = try word4(b, w, try b.ui(.iadd, ptr, low_bytes), false);
                const hi = try word4(b, w, try b.ui(.iadd, ptr, high_bytes), false);
                const sc_i = try b.ui(.iadd, try b.imm(.imul, strip, 2), try b.imm(.udiv, j, 16));
                const sc = try signedByteFloat(b, try byteField(b, w, base, try b.imm(.iadd, sc_i, 192)));
                const d = try b.fi(.fmul, try halfField(b, w, base, 208), sc);
                const hi_shift = try b.imm(.imul, try b.imm(.bit_and, strip, 3), 2);
                break :blk .{ d, try b.fi(.fmul, d, try b.f(32)), lo, try b.imm(.imul, try b.imm(.bit_and, try b.imm(.udiv, strip, 2), 1), 4), @as(?Id, try b.ui(.shift_right_logical, hi, hi_shift)) };
            },
            .gguf_q4_0 => blk: {
                const d = try halfField(b, w, base, 0);
                const addr = try b.ui(.iadd, base, try b.imm(.iadd, try b.imm(.bit_and, j, 15), 2));
                break :blk .{ d, try b.fi(.fmul, d, try b.f(8)), try word4(b, w, addr, false), try b.imm(.imul, try b.imm(.udiv, j, 16), 4), @as(?Id, null) };
            },
            else => unreachable,
        };
        const bits = try b.ui(.shift_right_logical, raw, shift);
        var values: [4]Id = undefined;
        for (&values, 0..) |*v, i| {
            const off: u32 = @intCast(i * 8);
            var q = try b.imm(.bit_and, try b.imm(.shift_right_logical, bits, off), 15);
            if (upper) |hi| {
                const h = try b.imm(.bit_and, try b.imm(.shift_right_logical, hi, off), 3);
                q = try b.ui(.bit_or, q, try b.imm(.shift_left_logical, h, 4));
            }
            v.* = try b.fi(.fsub, try b.fi(.fmul, scale, try b.asFloat(q)), bias);
        }
        return values;
    }

    fn emitSlab(b: *SpirvBuilder, group: Id, p: contract.Matmul) !void {
        const out = try b.buffer(.float, 0, false);
        const x = try b.buffer(.float, 1, true);
        const w = try b.buffer(.uint, 2, true);
        const a = try b.floatArray(.workgroup, tm * tk);
        const c = try b.floatArray(.workgroup, tn * tk);
        const v4 = try b.typ(.type_vector, &.{ b.ty_f32, 4 });
        const bindings = try contract.epilogueBindings(p.epilogue);
        var bufs: [ir.max_epilogue_ops]Buffer = undefined;
        for (bufs[0..bindings.len], 4..) |*buf, slot| buf.* = try b.buffer(.float, @intCast(slot), true);
        const zero = try b.f(0);
        const z4 = try b.result(.composite_construct, v4, &.{ zero, zero, zero, zero });
        const groups_n = ceilDiv(p.n, tn);
        const m0 = try b.imm(.imul, try b.imm(.udiv, group, groups_n), tm);
        const n0 = try b.imm(.imul, try b.imm(.umod, group, groups_n), tn);
        const lid = b.local_index;
        const tiles = try b.loopBegin(try b.u(p.k / tk), &.{ .{ .ty = v4, .id = z4 }, .{ .ty = v4, .id = z4 } });
        const k0 = try b.imm(.imul, tiles.index, tk);
        const wk = try b.imm(.imul, try b.imm(.umod, lid, tk / 4), 4);
        const wn = try b.imm(.udiv, lid, tk / 4);
        const w_depth = try b.ui(.iadd, k0, wk);
        for (0..tn * tk / (4 * threads)) |pass| {
            const cn = try b.imm(.iadd, wn, @intCast(pass * threads / (tk / 4)));
            const row = try b.ui(.iadd, n0, cn);
            // Clamp the load for the final channel tile; its output is masked.
            const live = if (p.n % tn == 0) row else try umin(b, row, try b.u(p.n - 1));
            const values = try group4(b, w, p, live, w_depth);
            const dst = try b.ui(.iadd, try b.imm(.imul, wk, tn), cn);
            for (values, 0..) |v, j| try b.writeFloat(c, try b.imm(.iadd, dst, @intCast(j * tn)), v);
        }
        const ax = try b.loopBegin(try b.u(tm * tk / threads), &.{});
        const am = try b.ui(.iadd, try b.imm(.udiv, lid, tk), try b.imm(.imul, ax.index, threads / tk));
        const ak = try b.imm(.umod, lid, tk);
        const ar = try b.ui(.iadd, m0, am);
        const row = if (p.m % tm == 0) ar else try umin(b, ar, try b.u(p.m - 1));
        const at = try b.ui(.iadd, try b.imm(.imul, row, p.k), try b.ui(.iadd, k0, ak));
        try b.writeFloat(a, try b.ui(.iadd, try b.imm(.imul, ak, tm), am), try b.read(x, at));
        try b.loopEnd(ax, &.{});

        try b.workgroupBarrier();
        const nc = try b.imm(.umod, lid, tn / 2);
        const mr = try b.imm(.udiv, lid, tn / 2);
        const dot = try b.loopBegin(try b.u(tk), &.{ .{ .ty = v4, .id = tiles.get(0) }, .{ .ty = v4, .id = tiles.get(1) } });
        const xbase = try b.ui(.iadd, try b.imm(.imul, dot.index, tm), mr);
        const wbase = try b.ui(.iadd, try b.imm(.imul, dot.index, tn), nc);
        var lhs: [4]Id = undefined;
        for (&lhs, 0..) |*v, j| v.* = try b.readFloat(a, try b.imm(.iadd, xbase, @intCast(j * tm / 4)));
        const av = try b.result(.composite_construct, v4, &lhs);
        var next: [2]Id = undefined;
        for (&next, 0..) |*v, j| {
            const bv = try b.readFloat(c, try b.imm(.iadd, wbase, @intCast(j * tn / 2)));
            const weights = try b.result(.composite_construct, v4, &.{ bv, bv, bv, bv });
            v.* = try b.ext(v4, .fma, &.{ av, weights, dot.get(j) });
        }
        try b.loopEnd(dot, &next);
        try b.workgroupBarrier();
        try b.loopEnd(tiles, &.{ dot.get(0), dot.get(1) });
        for (0..2) |j| {
            const n = try b.ui(.iadd, n0, try b.imm(.iadd, nc, @intCast(j * tn / 2)));
            const col_live = if (p.n % tn == 0) null else try b.ifBegin(try b.cmp(.ult, n, try b.u(p.n)));
            for (0..4) |i| {
                const m = try b.ui(.iadd, m0, try b.imm(.iadd, mr, @intCast(i * tm / 4)));
                const row_live = if (p.m % tm == 0) null else try b.ifBegin(try b.cmp(.ult, m, try b.u(p.m)));
                const index = try b.ui(.iadd, try b.imm(.imul, m, p.n), n);
                const v = try b.result(.composite_extract, b.ty_f32, &.{ tiles.get(j), @intCast(i) });
                try b.write(out, index, try applyBoundEpilogue(b, p.epilogue, bindings, bufs[0..bindings.len], v, index, n));
                if (row_live) |l| try b.ifEnd(l);
            }
            if (col_live) |l| try b.ifEnd(l);
        }
    }
};

fn emitMatmul(b: *SpirvBuilder, group: Id, mm: MatmulGeometry, p: contract.Matmul) !void {
    const out = try b.buffer(.float, 0, false);
    const x = try b.buffer(.float, 1, true);
    const w = try linearWeights(b, p.codec_id, p.k, p.n);
    const x_size = mm.m * mm.k;
    const w_size = mm.n * mm.k;
    const scratch = try b.floatArray(.workgroup, x_size + w_size);
    const zero = try b.f(0);
    const lid = b.local_index;
    const active = try b.ifBegin(try b.cmp(.ult, group, try b.u(mm.groups)));
    const m_base = try b.imm(.imul, try b.imm(.udiv, group, mm.groups_n), mm.m);
    const n_base = try b.imm(.imul, try b.imm(.umod, group, mm.groups_n), mm.n);
    const row = try b.imm(.udiv, lid, mm.n);
    const col = try b.imm(.umod, lid, mm.n);
    const tiles = try b.loopBegin(try b.u(ceilDiv(p.k, mm.k)), &.{.{ .ty = b.ty_f32, .id = zero }});
    const k_base = try b.imm(.imul, tiles.index, mm.k);
    const k_count = if (p.k % mm.k == 0) try b.u(mm.k) else try umin(b, try b.u(mm.k), try b.ui(.isub, try b.u(p.k), k_base));
    const lanes = mm.m * mm.n;

    // Multiple invocations decode once per tile and share values with every
    // output row. Write the weight slab transposed in scratch so lanes with
    // adjacent output columns read adjacent weights during accumulation.
    const wb = try b.loopBegin(try b.u(ceilDiv(w_size, lanes)), &.{});
    const wi = try b.ui(.iadd, try b.imm(.imul, wb.index, lanes), lid);
    const w_load = if (w_size % lanes != 0) try b.ifBegin(try b.cmp(.ult, wi, try b.u(w_size))) else null;
    const tiled_codec = quant_codec.exl3Rate(p.codec_id) != null;
    const wk = if (tiled_codec) try b.imm(.udiv, wi, mm.n) else try b.imm(.umod, wi, mm.k);
    const wn = if (tiled_codec) try b.imm(.umod, wi, mm.n) else try b.imm(.udiv, wi, mm.k);
    const wr = try b.ui(.iadd, n_base, wn);
    const wj = try b.ui(.iadd, k_base, wk);
    const w_inside = try tileLoadGuard(b, wk, k_count, p.k % mm.k != 0, wr, p.n, p.n % mm.n != 0);
    var weight = try w.at(b, wr, wj, null);
    if (w_inside) |valid| weight = try b.ifResult(valid, .float, weight, zero);
    const w_offset = if (tiled_codec) wi else try b.ui(.iadd, try b.imm(.imul, wk, mm.n), wn);
    try b.writeFloat(scratch, try b.imm(.iadd, w_offset, x_size), weight);
    if (w_load) |load| try b.ifEnd(load);
    try b.loopEnd(wb, &.{});

    const xb = try b.loopBegin(try b.u(ceilDiv(x_size, lanes)), &.{});
    const xi = try b.ui(.iadd, try b.imm(.imul, xb.index, lanes), lid);
    const x_load = if (x_size % lanes != 0) try b.ifBegin(try b.cmp(.ult, xi, try b.u(x_size))) else null;
    const xk = try b.imm(.umod, xi, mm.k);
    const xr = try b.ui(.iadd, m_base, try b.imm(.udiv, xi, mm.k));
    const xj = try b.ui(.iadd, k_base, xk);
    const x_inside = try tileLoadGuard(b, xk, k_count, p.k % mm.k != 0, xr, p.m, p.m % mm.m != 0);
    const x_off = try b.ui(.iadd, try b.imm(.imul, xr, p.k), xj);
    var activation = try b.read(x, x_off);
    if (x_inside) |valid| activation = try b.ifResult(valid, .float, activation, zero);
    try b.writeFloat(scratch, xi, activation);
    if (x_load) |load| try b.ifEnd(load);
    try b.loopEnd(xb, &.{});

    try b.workgroupBarrier();
    const dot = try b.loopBegin(k_count, &.{.{ .ty = b.ty_f32, .id = tiles.get(0) }});
    const x_index = try b.ui(.iadd, try b.imm(.imul, row, mm.k), dot.index);
    const w_index = try b.ui(.iadd, try b.imm(.iadd, col, x_size), try b.imm(.imul, dot.index, mm.n));
    const dot_next = try b.xf(.fma, &.{ try b.readFloat(scratch, x_index), try b.readFloat(scratch, w_index), dot.get(0) });
    try b.loopEnd(dot, &.{dot_next});
    try b.workgroupBarrier();
    try b.loopEnd(tiles, &.{dot.get(0)});

    const dst_row = try b.ui(.iadd, m_base, row);
    const dst_col = try b.ui(.iadd, n_base, col);
    const dst_valid = try tileLoadGuard(b, dst_col, try b.u(p.n), p.n % mm.n != 0, dst_row, p.m, p.m % mm.m != 0);
    const i = try b.ui(.iadd, try b.imm(.imul, dst_row, p.n), dst_col);
    try b.write(out, i, try applyEpilogue(b, p.epilogue, tiles.get(0), i, dst_col));
    if (dst_valid) |valid| try b.ifEnd(valid);
    try b.ifEnd(active);
}

/// Avoid both a dynamic bounds branch and duplicate indexing when a tile
/// dimension divides the full shape. Any present guard encloses the loads.
fn tileLoadGuard(b: *SpirvBuilder, col: Id, limit: Id, check_cols: bool, row: Id, rows: u32, check_rows: bool) !?Selection {
    if (!check_cols and !check_rows) return null;
    const valid = if (check_cols) try b.cmp(.ult, col, limit) else try b.cmp(.ult, row, try b.u(rows));
    const pred = if (check_cols and check_rows) try b.cmp(.logical_and, valid, try b.cmp(.ult, row, try b.u(rows))) else valid;
    return try b.ifBegin(pred);
}

/// Portable per-output schedule for small or untiled matrices and matvecs.
fn emitLinear(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, k: u32, n: u32, codec: contract.CodecId, chain: ir.EpilogueChain, matrix: bool) !void {
    const w = try linearWeights(b, codec, k, n);
    const channel = if (matrix) try b.imm(.umod, i, n) else i;
    const base = if (matrix) try b.imm(.imul, try b.imm(.udiv, i, n), k) else try b.u(0);
    const sum = try projection(b, x, w, base, channel, null);
    try b.write(out, i, try applyEpilogue(b, chain, sum, i, channel));
}

fn linearWeights(b: *SpirvBuilder, codec: contract.CodecId, k: u32, n: u32) !Weights {
    return .{ .buf = try b.buffer(if (codec == .f32) .float else .uint, 2, true), .codec = codec, .k = k, .n = n };
}

fn projection(b: *SpirvBuilder, x: Buffer, w: Weights, base: Id, channel: Id, expert: ?Id) !Id {
    const loop = try b.loopBegin(try b.u(w.k), &.{.{ .ty = b.ty_f32, .id = try b.f(0) }});
    const weight = try w.at(b, channel, loop.index, expert);
    const sum = try matvecAccumulate(b, x, try b.ui(.iadd, base, loop.index), weight, loop.get(0));
    try b.loopEnd(loop, &.{sum});
    return loop.get(0);
}

fn emitGroupedMatmul(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.GroupedMatmul) !void {
    const w = try linearWeights(b, p.codec_id, p.k, p.n);
    const indices = try b.buffer(.uint, 3, true);
    const projected_row = try b.imm(.udiv, i, p.n);
    const channel = try b.imm(.umod, i, p.n);
    const zero = try b.f(0);
    if (p.weighted_reduce) {
        const route_weights = try b.buffer(.float, 4, true);
        const xb = try b.imm(.imul, projected_row, p.k);
        const route_base = try b.imm(.imul, projected_row, p.top_k);
        const routes = try b.loopBegin(try b.u(p.top_k), &.{.{ .ty = b.ty_f32, .id = zero }});
        const r = try b.ui(.iadd, route_base, routes.index);
        const expert = try b.read(indices, r);
        const valid = try b.ifBegin(try b.cmp(.ult, expert, try b.u(p.experts)));
        const raw = try projection(b, x, w, xb, channel, expert);
        const sum = try b.xf(.fma, &.{ raw, try b.read(route_weights, r), routes.get(0) });
        const next = try b.ifResult(valid, .float, sum, routes.get(0));
        try b.loopEnd(routes, &.{next});
        try b.write(out, i, routes.get(0));
    } else {
        const xb = try b.imm(.imul, try b.imm(.udiv, projected_row, p.top_k), p.k);
        const expert = try b.read(indices, projected_row);
        const valid = try b.ifBegin(try b.cmp(.ult, expert, try b.u(p.experts)));
        const raw = try projection(b, x, w, xb, channel, expert);
        try b.write(out, i, try b.ifResult(valid, .float, raw, zero));
    }
}

const Spatial = struct {
    in_h: u32,
    in_w: u32,
    kh: u32,
    kw: u32,
    stride: [2]u32,
    pad: [2]u32,
    oh: u32,
    ow: u32,

    const Sample = struct { valid: Id, offset: Id };

    fn locate(p: Spatial, b: *SpirvBuilder, site: Id, tap: Id) !Sample {
        const oy = try b.imm(.udiv, site, p.ow);
        const ox = try b.imm(.umod, site, p.ow);
        const ky = try b.imm(.udiv, tap, p.kw);
        const kx = try b.imm(.umod, tap, p.kw);
        const py = try b.ui(.iadd, try b.imm(.imul, oy, p.stride[0]), ky);
        const px = try b.ui(.iadd, try b.imm(.imul, ox, p.stride[1]), kx);
        const y = try b.imm(.isub, py, p.pad[0]);
        const x = try b.imm(.isub, px, p.pad[1]);
        // When the subtraction underflows, the padded coordinate is invalid.
        const lower = try b.cmp(.logical_and, try b.cmp(.uge, py, try b.u(p.pad[0])), try b.cmp(.uge, px, try b.u(p.pad[1])));
        const upper = try b.cmp(.logical_and, try b.cmp(.ult, y, try b.u(p.in_h)), try b.cmp(.ult, x, try b.u(p.in_w)));
        return .{ .valid = try b.cmp(.logical_and, lower, upper), .offset = try b.ui(.iadd, try b.imm(.imul, y, p.in_w), x) };
    }
};

fn spatial(p: anytype, shape: [2]u32) Spatial {
    return .{ .in_h = p.in_h, .in_w = p.in_w, .kh = p.kh, .kw = p.kw, .stride = p.stride, .pad = p.pad, .oh = shape[0], .ow = shape[1] };
}

fn emitConv(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.Conv2d) !void {
    const w = try b.buffer(.float, 2, true);
    const s = spatial(p, try p.outShape());
    const area = s.oh * s.ow;
    const kernel_area = s.kh * s.kw;
    const channel_stride = p.in_c / p.groups;
    const filters = channel_stride * kernel_area;
    const out_plane = try b.imm(.udiv, i, area);
    const channel = try b.imm(.umod, out_plane, p.out_c);
    const xy = try b.imm(.umod, i, area);
    const batch = try b.imm(.udiv, out_plane, p.out_c);
    const group = try b.imm(.udiv, channel, p.out_c / p.groups);
    const first = try b.ui(.iadd, try b.imm(.imul, batch, p.in_c), try b.imm(.imul, group, channel_stride));
    const wb = try b.imm(.imul, channel, filters);
    const loop = try b.loopBegin(try b.u(filters), &.{.{ .ty = b.ty_f32, .id = try b.f(0) }});
    const tile = try b.imm(.umod, loop.index, kernel_area);
    const sample = try s.locate(b, xy, tile);
    const inside = try b.ifBegin(sample.valid);
    const c = try b.ui(.iadd, first, try b.imm(.udiv, loop.index, kernel_area));
    const xb = try b.imm(.imul, c, p.in_h * p.in_w);
    const value = try b.read(x, try b.ui(.iadd, xb, sample.offset));
    const filter = try b.read(w, try b.ui(.iadd, wb, loop.index));
    const sum = try b.xf(.fma, &.{ value, filter, loop.get(0) });
    const next = try b.ifResult(inside, .float, sum, loop.get(0));
    try b.loopEnd(loop, &.{next});
    try b.write(out, i, try applyEpilogue(b, p.epilogue, loop.get(0), i, channel));
}

fn fftWindow(b: *SpirvBuilder, p: contract.Fft, j: Id) !Id {
    const n = p.attr.fft_len;
    if (p.attr.window == .none or n == 1) return b.f(1);
    // sin²(pi*j/N) equals periodic Hann. Reflect into [0, N/2] to
    // avoid loss of precision near either endpoint (especially in iSTFT).
    const folded = try b.choose(.uint, try b.cmp(.ugt, j, try b.u(n / 2)), try b.ui(.isub, try b.u(n), j), j);
    const theta = try b.fi(.fmul, try b.asFloat(folded), try b.f(std.math.pi / @as(f32, @floatFromInt(n))));
    const s = try b.xf(.sin, &.{theta});
    return b.choose(.float, try b.cmp(.iequal, j, try b.u(0)), try b.f(0), try b.fi(.fmul, s, s));
}

/// Each stage visits every pair across all contiguous radix-2 blocks once,
/// overwriting the pair after reading both inputs.
fn fftButterflies(b: *SpirvBuilder, p: contract.Fft, l: contract.Fft.Layout) !void {
    const state = b.private_state;
    var half: u32 = 1;
    while (half < l.radix2_len) : (half *= 2) {
        const butterfly = try b.loopBegin(try b.u(l.n / 2), &.{});
        const j = try b.imm(.umod, butterfly.index, half);
        // Each block has half butterflies, but occupies 2*half samples.
        const block = try b.ui(.isub, butterfly.index, j);
        const left = try b.ui(.iadd, try b.imm(.imul, block, 2), j);
        const base = try b.imm(.imul, left, 2);
        const other = try b.imm(.iadd, base, half * 2);
        const ai = try b.imm(.iadd, base, 1);
        const ci = try b.imm(.iadd, other, 1);
        const a_re = try b.readFloat(state, base);
        const a_im = try b.readFloat(state, ai);
        const c_re = try b.readFloat(state, other);
        const c_im = try b.readFloat(state, ci);
        const twiddled: [2]Id = if (half == 1) .{ c_re, c_im } else blk: {
            const sign: f32 = if (p.attr.inverse) 1 else -1;
            const angle = try b.fi(.fmul, try b.asFloat(j), try b.f(sign * std.math.pi / @as(f32, @floatFromInt(half))));
            const cos = try b.xf(.cos, &.{angle});
            const sin = try b.xf(.sin, &.{angle});
            break :blk .{
                try b.fi(.fsub, try b.fi(.fmul, c_re, cos), try b.fi(.fmul, c_im, sin)),
                try b.fi(.fadd, try b.fi(.fmul, c_re, sin), try b.fi(.fmul, c_im, cos)),
            };
        };
        try b.writeFloat(state, base, try b.fi(.fadd, a_re, twiddled[0]));
        try b.writeFloat(state, ai, try b.fi(.fadd, a_im, twiddled[1]));
        try b.writeFloat(state, other, try b.fi(.fsub, a_re, twiddled[0]));
        try b.writeFloat(state, ci, try b.fi(.fsub, a_im, twiddled[1]));
        try b.loopEnd(butterfly, &.{});
    }
}

fn fftLoadFrame(b: *SpirvBuilder, x: Buffer, p: contract.Fft, l: contract.Fft.Layout, base: Id) !void {
    const state = b.private_state;
    const load = try b.loopBegin(try b.u(l.n), &.{});
    const j = load.index;
    const zero = try b.f(0);
    var re: Id = undefined;
    var im: Id = undefined;
    if (p.attr.inverse) {
        const negative = if (p.attr.real_input) try b.cmp(.uge, j, try b.u(l.bins)) else null;
        const bin = if (negative) |mirror|
            try b.choose(.uint, mirror, try b.ui(.isub, try b.u(l.n), j), j)
        else
            j;
        const freq = try b.ui(.iadd, base, try b.imm(.imul, bin, 2));
        re = try b.read(x, freq);
        im = try b.read(x, try b.imm(.iadd, freq, 1));
        if (negative) |mirror| {
            // Mirror the negative frequencies and make the self-conjugate
            // DC/Nyquist bins real, including the N=1 DC-only transform.
            im = try b.choose(.float, mirror, try b.negate(im), im);
            const self = try b.cmp(.iequal, try b.imm(.umod, j, @max(1, l.n / 2)), try b.u(0));
            im = try b.choose(.float, self, zero, im);
        }
    } else {
        const time = try b.ui(.iadd, base, try b.imm(.imul, j, l.components));
        const window = try fftWindow(b, p, j);
        re = try b.fi(.fmul, try b.read(x, time), window);
        im = if (p.attr.real_input) zero else try b.fi(.fmul, try b.read(x, try b.imm(.iadd, time, 1)), window);
    }
    // Group by residue modulo the odd radix, then reverse bits within each block.
    const inner = if (l.odd_radix == 1) j else try b.imm(.udiv, j, l.odd_radix);
    // Avoid a shift by 32 on the length-one path.
    const rev = if (l.radix2_len == 1) inner else try b.imm(.shift_right_logical, try b.result(.bit_reverse, b.ty_u32, &.{inner}), 32 - @as(u32, @ctz(l.radix2_len)));
    const sample = if (l.odd_radix == 1) rev else try b.ui(.iadd, try b.imm(.imul, try b.imm(.umod, j, l.odd_radix), l.radix2_len), rev);
    const slot = try b.imm(.imul, sample, 2);
    try b.writeFloat(state, slot, re);
    try b.writeFloat(state, try b.imm(.iadd, slot, 1), im);
    try b.loopEnd(load, &.{});
}

/// Join the same inner bin from each radix-2 block, with the phase for
/// that block's input residue. Read without overwriting the block spectra.
fn fftJoin(b: *SpirvBuilder, p: contract.Fft, l: contract.Fft.Layout, k: Id) ![2]Id {
    const state = b.private_state;
    const inner = try b.imm(.imul, try b.imm(.umod, k, l.radix2_len), 2);
    const zero = try b.f(0);
    const residue = try b.loopBegin(try b.u(l.odd_radix), &.{
        .{ .ty = b.ty_f32, .id = zero },
        .{ .ty = b.ty_f32, .id = zero },
    });
    const slot = try b.ui(.iadd, try b.imm(.imul, residue.index, l.radix2_len * 2), inner);
    const re = try b.readFloat(state, slot);
    const im = try b.readFloat(state, try b.imm(.iadd, slot, 1));
    const phase = try b.imm(.umod, try b.ui(.imul, residue.index, k), l.n);
    const sign: f32 = if (p.attr.inverse) 1 else -1;
    const angle = try b.fi(.fmul, try b.asFloat(phase), try b.f(sign * 2 * std.math.pi / @as(f32, @floatFromInt(l.n))));
    const cos = try b.xf(.cos, &.{angle});
    const sin = try b.xf(.sin, &.{angle});
    const rot_re = try b.fi(.fsub, try b.fi(.fmul, re, cos), try b.fi(.fmul, im, sin));
    const rot_im = try b.fi(.fadd, try b.fi(.fmul, re, sin), try b.fi(.fmul, im, cos));
    try b.loopEnd(residue, &.{ try b.fi(.fadd, residue.get(0), rot_re), try b.fi(.fadd, residue.get(1), rot_im) });
    return .{ residue.get(0), residue.get(1) };
}

fn fftNormalize(b: *SpirvBuilder, out: Buffer, p: contract.Fft, l: contract.Fft.Layout, batch_base: Id) !void {
    const time = try b.loopBegin(try b.u(l.signal_len), &.{});
    const t = time.index;
    const quotient = try b.imm(.udiv, t, l.hop);
    const last = try b.choose(.uint, try b.cmp(.ult, quotient, try b.u(p.frames)), quotient, try b.u(p.frames - 1));
    const delta = try b.ui(.isub, t, try b.imm(.imul, last, l.hop));
    const covered = try b.cmp(.ult, delta, try b.u(l.n));
    const active = try b.ifBegin(covered);
    // Only enumerate frames whose windows contain t. Going backwards from
    // the latest frame, the window index advances by hop for each such frame.
    const available = try b.imm(.iadd, try b.imm(.udiv, try b.ui(.isub, try b.u(l.n - 1), delta), l.hop), 1);
    const previous = try b.imm(.iadd, last, 1);
    const count = try b.choose(.uint, try b.cmp(.ult, available, previous), available, previous);
    const zero = try b.f(0);
    const norm = if (p.attr.window == .none or l.n == 1) try b.asFloat(count) else blk: {
        const overlap = try b.loopBegin(count, &.{.{ .ty = b.ty_f32, .id = zero }});
        const j = try b.ui(.iadd, delta, try b.imm(.imul, overlap.index, l.hop));
        const w = try fftWindow(b, p, j);
        const next = try b.xf(.fma, &.{ w, w, overlap.get(0) });
        try b.loopEnd(overlap, &.{next});
        break :blk overlap.get(0);
    };
    const nonzero = try b.ifBegin(try b.cmp(.ford_gt, norm, zero));
    const sample = try b.ui(.iadd, batch_base, try b.imm(.imul, t, l.components));
    for (0..l.components) |c| {
        const at = try b.imm(.iadd, sample, @intCast(c));
        try b.write(out, at, try b.fi(.fdiv, try b.read(out, at), norm));
    }
    try b.ifEnd(nonzero);
    try b.ifEnd(active);
    try b.loopEnd(time, &.{});
}

fn emitFft(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.Fft) !void {
    const l = try p.layout();
    const state = b.private_state;
    const words = l.bins * 2;
    if (!p.attr.inverse) {
        const batch = try b.imm(.udiv, i, p.frames);
        const frame = try b.imm(.umod, i, p.frames);
        const start = try b.ui(.iadd, try b.imm(.imul, batch, l.signal_len), try b.imm(.imul, frame, l.hop));
        try fftLoadFrame(b, x, p, l, try b.imm(.imul, start, l.components));
        try fftButterflies(b, p, l);
        const freq_base = try b.imm(.imul, i, words);
        if (l.odd_radix == 1) {
            const store = try b.loopBegin(try b.u(words), &.{});
            const at = try b.ui(.iadd, freq_base, store.index);
            try b.write(out, at, try b.readFloat(state, store.index));
            try b.loopEnd(store, &.{});
        } else {
            const store = try b.loopBegin(try b.u(l.bins), &.{});
            const value = try fftJoin(b, p, l, store.index);
            const at = try b.ui(.iadd, freq_base, try b.imm(.imul, store.index, 2));
            try b.write(out, at, value[0]);
            try b.write(out, try b.imm(.iadd, at, 1), value[1]);
            try b.loopEnd(store, &.{});
        }
        return;
    }

    // One invocation owns this whole batch, so overlap-add needs no atomics
    // or inter-invocation synchronization. Slot 0 is read as well as written.
    const signal_words = l.signal_len * l.components;
    const batch_base = try b.imm(.imul, i, signal_words);
    const zero = try b.f(0);
    const init = try b.loopBegin(try b.u(signal_words), &.{});
    try b.write(out, try b.ui(.iadd, batch_base, init.index), zero);
    try b.loopEnd(init, &.{});

    const frame = try b.loopBegin(try b.u(p.frames), &.{});
    const global_frame = try b.ui(.iadd, try b.imm(.imul, i, p.frames), frame.index);
    try fftLoadFrame(b, x, p, l, try b.imm(.imul, global_frame, words));
    try fftButterflies(b, p, l);
    const frame_sample = try b.imm(.imul, frame.index, l.hop);
    const start = try b.ui(.iadd, batch_base, try b.imm(.imul, frame_sample, l.components));
    const store = try b.loopBegin(try b.u(l.n), &.{});
    const w = try fftWindow(b, p, store.index);
    const contribution = try b.ifBegin(try b.cmp(.ford_gt, w, zero));
    const sample = try b.ui(.iadd, start, try b.imm(.imul, store.index, l.components));
    const slot = if (l.odd_radix == 1) try b.imm(.imul, store.index, 2) else undefined;
    const joined = if (l.odd_radix != 1) try fftJoin(b, p, l, store.index) else undefined;
    const scale = try b.f(1 / @as(f32, @floatFromInt(l.n)));
    for (0..l.components) |c| {
        const at = try b.imm(.iadd, sample, @intCast(c));
        const value = if (l.odd_radix == 1) try b.readFloat(state, try b.imm(.iadd, slot, @intCast(c))) else joined[c];
        const scaled = try b.fi(.fmul, value, scale);
        try b.write(out, at, try b.xf(.fma, &.{ scaled, w, try b.read(out, at) }));
    }
    try b.ifEnd(contribution);
    try b.loopEnd(store, &.{});
    try b.loopEnd(frame, &.{});
    try fftNormalize(b, out, p, l, batch_base);
}

/// Unflatten the active, slow-to-fast spatial axes of a plane.
fn spatialCoords(b: *SpirvBuilder, site: Id, dims: []const u32) ![3]Id {
    var result: [3]Id = undefined;
    var rest = site;
    var d = dims.len;
    while (d > 1) {
        d -= 1;
        result[d] = try b.imm(.umod, rest, dims[d]);
        rest = try b.imm(.udiv, rest, dims[d]);
    }
    result[0] = rest;
    return result;
}

fn emitConvNd(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.ConvNd) !void {
    const l = try p.layout();
    const rank = p.attr.spatial_rank;
    const w = try b.buffer(.float, 2, true);
    const in_group = p.in_c / p.attr.groups;
    const out_group = p.out_c / p.attr.groups;
    const plane = try b.imm(.udiv, i, l.out_plane);
    const oc = try b.imm(.umod, plane, p.out_c);
    const batch = try b.imm(.udiv, plane, p.out_c);
    const group = try b.imm(.udiv, oc, out_group);
    const oc_in_group = if (p.attr.transposed) try b.imm(.umod, oc, out_group) else undefined;
    const first_ic = try b.imm(.imul, group, in_group);
    const outputs = try spatialCoords(b, try b.imm(.umod, i, l.out_plane), l.out_spatial[0..rank]);

    const taps = in_group * l.kernel_plane;
    const loop = try b.loopBegin(try b.u(taps), &.{.{ .ty = b.ty_f32, .id = try b.f(0) }});
    const tap = try b.imm(.umod, loop.index, l.kernel_plane);
    const kernels = try spatialCoords(b, tap, l.kernel[0..rank]);
    var input_site: Id = try b.u(0);
    var valid: ?Id = null;
    for (0..rank) |d| {
        const stride = p.attr.strides[d];
        const k = try b.imm(.imul, kernels[d], p.attr.dilations[d]);
        const positive = if (p.attr.transposed)
            try b.imm(.iadd, outputs[d], p.attr.pads[d])
        else
            try b.ui(.iadd, try b.imm(.imul, outputs[d], stride), k);
        const negative = if (p.attr.transposed) k else try b.u(p.attr.pads[d]);
        const nonnegative = try b.cmp(.uge, positive, negative);
        const v = try b.ui(.isub, positive, negative);
        const pos = if (p.attr.transposed and stride != 1) try b.imm(.udiv, v, stride) else v;
        var inside = try b.cmp(.logical_and, nonnegative, try b.cmp(.ult, pos, try b.u(l.in_spatial[d])));
        if (p.attr.transposed and stride != 1) {
            const on_stride = try b.cmp(.iequal, try b.imm(.umod, v, stride), try b.u(0));
            inside = try b.cmp(.logical_and, inside, on_stride);
        }
        valid = if (valid) |prev| try b.cmp(.logical_and, prev, inside) else inside;
        input_site = try b.ui(.iadd, try b.imm(.imul, input_site, l.in_spatial[d]), pos);
    }

    // No speculative loads for padded or off-stride taps. The transposed
    // filter's outer axis is the global input channel, not the output channel.
    const check = try b.ifBegin(valid.?);
    const ic = try b.ui(.iadd, first_ic, try b.imm(.udiv, loop.index, l.kernel_plane));
    const input_plane = try b.ui(.iadd, try b.imm(.imul, batch, p.in_c), ic);
    const input_idx = try b.ui(.iadd, try b.imm(.imul, input_plane, l.in_plane), input_site);
    const weight_idx = if (p.attr.transposed) blk: {
        const pair = try b.ui(.iadd, try b.imm(.imul, ic, out_group), oc_in_group);
        break :blk try b.ui(.iadd, try b.imm(.imul, pair, l.kernel_plane), tap);
    } else try b.ui(.iadd, try b.imm(.imul, oc, taps), loop.index);
    const sum = try b.xf(.fma, &.{ try b.read(x, input_idx), try b.read(w, weight_idx), loop.get(0) });
    const next = try b.ifResult(check, .float, sum, loop.get(0));
    try b.loopEnd(loop, &.{next});
    try b.write(out, i, try applyEpilogue(b, p.epilogue, loop.get(0), i, oc));
}

fn emitScatterAdd(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.ScatterAdd) !void {
    const update = try b.buffer(.float, 2, true);
    const indices = try b.buffer(.uint, 3, true);
    const outer = try b.imm(.udiv, i, p.width * p.inner);
    const lane = try b.imm(.umod, i, p.inner);
    const target = try b.imm(.umod, try b.imm(.udiv, i, p.inner), p.width);
    const outer_updates = try b.imm(.imul, outer, p.updates);
    const loop = try b.loopBegin(try b.u(p.updates), &.{.{ .ty = b.ty_f32, .id = try b.read(x, i) }});
    const j = try b.ui(.iadd, outer_updates, loop.index);
    const u = try b.ui(.iadd, try b.imm(.imul, j, p.inner), lane);
    const bits = try b.read(indices, if (p.shared_indices) j else u);
    const signed = try b.result(.bitcast, b.ty_i32, &.{bits});
    const negative = try b.cmp(.slt, signed, try b.literal(b.ty_i32, 0));
    const wrapped = try b.choose(.uint, negative, try b.imm(.iadd, bits, p.width), bits);
    // Any index still negative has an unsigned representation too large to
    // equal target. Out-of-range positive indices are likewise ignored.
    const match = try b.ifBegin(try b.cmp(.iequal, wrapped, target));
    const sum = try b.fi(.fadd, loop.get(0), try b.read(update, u));
    try b.decorate(sum, .no_contraction, &.{});
    const next = try b.ifResult(match, .float, sum, loop.get(0));
    try b.loopEnd(loop, &.{next});
    try b.write(out, i, loop.get(0));
}

fn emitLoopRegion(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.LoopRegion) !void {
    const rhs = if (p.invariantCount() != 0) try b.buffer(.float, 2, true) else undefined;
    const loop = try b.loopBegin(try b.u(p.trips), &.{.{ .ty = b.ty_f32, .id = try b.read(x, i) }});
    var value = loop.get(0);
    var invariant: u32 = 0;
    for (p.steps[0..p.step_count]) |step| switch (step) {
        .unary => |op| value = try unary(b, op, value),
        .binary => |op| {
            const j = try b.imm(.iadd, i, invariant * p.width);
            value = try binary(b, op, value, try b.read(rhs, j));
            switch (op) {
                .add, .sub, .mul, .div => try b.decorate(value, .no_contraction, &.{}),
                else => {},
            }
            invariant += 1;
        },
    };
    try b.loopEnd(loop, &.{value});
    try b.write(out, i, loop.get(0));
}

fn resampleCoord(b: *SpirvBuilder, o: Id, input: u32, output: u32, attr: ir.ViewAttr) !Id {
    if (input == 1 or (attr.coordinate_mode == .align_corners and output == 1)) return b.f(0);
    const x = try b.asFloat(o);
    const ni = try b.f(@floatFromInt(input));
    const no = try b.f(@floatFromInt(output));
    const half = try b.f(0.5);
    const upper = try b.f(@floatFromInt(input - 1));
    const coord = switch (attr.coordinate_mode) {
        .asymmetric => try b.fi(.fdiv, try b.fi(.fmul, x, ni), no),
        .half_pixel => try b.fi(.fsub, try b.fi(.fdiv, try b.fi(.fmul, try b.fi(.fadd, x, half), ni), no), half),
        .align_corners => try b.fi(.fdiv, try b.fi(.fmul, x, upper), try b.f(@floatFromInt(output - 1))),
    };
    return b.xf(.fclamp, &.{ coord, try b.f(0), upper });
}

fn nearestCoord(b: *SpirvBuilder, j: Id, input: u32, output: u32, attr: ir.ViewAttr) !Id {
    if (input == 1) return b.u(0);
    // Layout bounds 2*input*output, so the rational fits in u32.
    const rational: struct { num: Id, den: u32 } = switch (attr.coordinate_mode) {
        .asymmetric => .{ .num = try b.imm(.imul, j, input), .den = output },
        .half_pixel => blk: {
            const twice_center = try b.imm(.iadd, try b.imm(.imul, j, 2), 1);
            const center = try b.imm(.imul, twice_center, input);
            const out = try b.u(output);
            const clamped = try b.choose(.uint, try b.cmp(.ugt, center, out), center, out);
            break :blk .{ .num = try b.ui(.isub, clamped, out), .den = 2 * output };
        },
        .align_corners => .{ .num = try b.imm(.imul, j, input - 1), .den = @max(output - 1, 1) },
    };
    const q = try b.imm(.udiv, rational.num, rational.den);
    const rounded = if (attr.nearest_mode == .floor) q else blk: {
        const r = try b.imm(.umod, rational.num, rational.den);
        const increment = switch (attr.nearest_mode) {
            .floor => unreachable,
            .ceil => try b.cmp(.ugt, r, try b.u(0)),
            .round_prefer_floor, .round_prefer_ceil => try b.cmp(
                if (attr.nearest_mode == .round_prefer_floor) .ugt else .uge,
                r,
                try b.ui(.isub, try b.u(rational.den), r),
            ),
        };
        break :blk try b.choose(.uint, increment, try b.imm(.iadd, q, 1), q);
    };
    const last = try b.u(input - 1);
    return b.choose(.uint, try b.cmp(.ult, rounded, last), rounded, last);
}

fn emitUpsampleNd(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.UpsampleNd) !void {
    const l = try p.layout();
    const rank = p.spatial_rank;
    const base = try b.imm(.imul, try b.imm(.udiv, i, l.out_plane), l.in_plane);
    const coords = try spatialCoords(b, try b.imm(.umod, i, l.out_plane), l.output[0..rank]);
    var offset = base;
    var next_offset: [3]Id = undefined;
    var fractions: [3]Id = undefined;
    var stride = l.in_plane;
    for (0..rank) |d| {
        stride /= l.input[d];
        if (p.attr.kind == .upsample_nearest) {
            const nearest = try nearestCoord(b, coords[d], l.input[d], l.output[d], p.attr);
            offset = try b.ui(.iadd, offset, try b.imm(.imul, nearest, stride));
            continue;
        }
        const coord = try resampleCoord(b, coords[d], l.input[d], l.output[d], p.attr);
        const lo = try b.xf(.floor, &.{coord});
        offset = try b.ui(.iadd, offset, try b.imm(.imul, try b.asUint(lo), stride));
        // Ceil is already in bounds and equals floor at integral sites.
        const hi = try b.xf(.ceil, &.{coord});
        const step = try b.asUint(try b.fi(.fsub, hi, lo));
        next_offset[d] = try b.imm(.imul, step, stride);
        fractions[d] = try b.fi(.fsub, coord, lo);
    }
    if (p.attr.kind == .upsample_nearest) {
        try b.write(out, i, try b.read(x, offset));
        return;
    }

    // Bits select the neighboring samples along each axis (fast axis in
    // bit zero). Reduce adjacent pairs with weighted linear interpolation.
    var corners: [8]Id = undefined;
    var count = @as(usize, 1) << @intCast(rank);
    for (corners[0..count], 0..) |*corner, mask| {
        var j = offset;
        for (0..rank) |d| {
            if ((mask >> @intCast(rank - 1 - d)) & 1 != 0) j = try b.ui(.iadd, j, next_offset[d]);
        }
        corner.* = try b.read(x, j);
    }
    var d = rank;
    while (d != 0) {
        d -= 1;
        count /= 2;
        const alpha = fractions[d];
        const beta = try b.fi(.fsub, try b.f(1), alpha);
        const exact = try b.cmp(.ford_equal, alpha, try b.f(0));
        for (0..count) |j| {
            const a = corners[2 * j];
            const c = corners[2 * j + 1];
            const sum = try b.fi(.fadd, try b.fi(.fmul, a, beta), try b.fi(.fmul, c, alpha));
            corners[j] = try b.choose(.float, exact, a, sum);
        }
    }
    try b.write(out, i, corners[0]);
}

fn emitMaxPool(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.Reduce) !void {
    const pool = p.pool.?;
    const s = spatial(pool, try pool.outShape());
    const area = s.oh * s.ow;
    const site = try b.imm(.umod, i, area);
    const xb = try b.imm(.imul, try b.imm(.udiv, i, area), p.width);
    const loop = try b.loopBegin(try b.u(s.kh * s.kw), &.{.{ .ty = b.ty_f32, .id = try b.f(-std.math.inf(f32)) }});
    const sample = try s.locate(b, site, loop.index);
    const inside = try b.ifBegin(sample.valid);
    const value = try b.read(x, try b.ui(.iadd, xb, sample.offset));
    const best = try b.xf(.fmax, &.{ value, loop.get(0) });
    const next = try b.ifResult(inside, .float, best, loop.get(0));
    try b.loopEnd(loop, &.{next});
    try b.write(out, i, loop.get(0));
}

const Accumulate = enum { sum, square, max, sumexp };
fn fold(b: *SpirvBuilder, x: Buffer, base: Id, width: Id, mode: Accumulate, offset: Id, stride: u32) !Id {
    const loop = try b.loopBegin(width, &.{.{ .ty = b.ty_f32, .id = try b.f(if (mode == .max) -std.math.inf(f32) else 0) }});
    const j = if (stride == 1) loop.index else try b.imm(.imul, loop.index, stride);
    const v = try b.read(x, try b.ui(.iadd, base, j));
    const sum = loop.get(0);
    const next = switch (mode) {
        .sum => try b.fi(.fadd, sum, v),
        .square => blk: {
            const d = try b.fi(.fsub, v, offset);
            break :blk try b.xf(.fma, &.{ d, d, sum });
        },
        .max => try b.xf(.fmax, &.{ sum, v }),
        .sumexp => try b.fi(.fadd, sum, try b.xf(.exp, &.{try b.fi(.fsub, v, offset)})),
    };
    try b.loopEnd(loop, &.{next});
    return sum;
}

const argmax_lanes = 128;
fn argmaxDispatch(p: contract.Reduce) contract.Dispatch {
    return .{ .groups = workgroupGrid(p.rows), .local = .{ argmax_lanes, 1, 1 } };
}

fn emitArgmax(b: *SpirvBuilder, row: Id, p: contract.Reduce) !void {
    const out = try b.buffer(.uint, 0, false);
    const x = try b.buffer(.float, 1, true);
    const scores = try b.floatArray(.workgroup, argmax_lanes);
    const indices = try b.scalarArray(b.ty_u32, .workgroup, argmax_lanes);
    const lane = b.local_index;
    const base = try b.imm(.imul, row, p.width);
    const live = try b.ifBegin(try b.cmp(.ult, row, try b.u(p.rows)));
    const stop = try b.u(p.width);
    const steps = if (p.width % argmax_lanes == 0) try b.u(p.width / argmax_lanes) else try b.choose(.uint, try b.cmp(.ult, lane, try b.u(p.width % argmax_lanes)), try b.u(ceilDiv(p.width, argmax_lanes)), try b.u(p.width / argmax_lanes));
    const loop = try b.loopBegin(steps, &.{
        .{ .ty = b.ty_f32, .id = try b.f(-std.math.inf(f32)) },
        .{ .ty = b.ty_u32, .id = stop },
    });
    const j = try b.ui(.iadd, lane, try b.imm(.imul, loop.index, argmax_lanes));
    const v = try b.read(x, try b.ui(.iadd, base, j));
    const better = try b.cmp(.ford_gt, v, loop.get(0));
    const top = try b.choose(.float, better, v, loop.get(0));
    const first = try b.choose(.uint, better, j, loop.get(1));
    try b.loopEnd(loop, &.{ top, first });
    const own = try b.floatAddress(indices, lane);
    try b.writeFloat(scores, lane, loop.get(0));
    try b.instruction(.store, &.{ own, loop.get(1) });
    var stride: u32 = argmax_lanes / 2;
    while (stride != 0) : (stride /= 2) {
        try b.workgroupBarrier();
        const active = try b.ifBegin(try b.cmp(.ult, lane, try b.u(stride)));
        const peer = try b.imm(.iadd, lane, stride);
        const va = try b.readFloat(scores, lane);
        const vb = try b.readFloat(scores, peer);
        const ia = try b.result(.load, b.ty_u32, &.{own});
        const ib = try b.result(.load, b.ty_u32, &.{try b.floatAddress(indices, peer)});
        const tie = try b.cmp(.logical_and, try b.cmp(.ford_equal, va, vb), try b.cmp(.ult, ib, ia));
        const take = try b.cmp(.logical_or, try b.cmp(.ford_gt, vb, va), tie);
        const idx = try b.choose(.uint, take, ib, ia);
        if (stride == 1) {
            try b.write(out, row, try b.choose(.uint, try b.cmp(.iequal, idx, stop), try b.u(0), idx));
        } else {
            try b.writeFloat(scores, lane, try b.choose(.float, take, vb, va));
            try b.instruction(.store, &.{ own, idx });
        }
        try b.ifEnd(active);
    }
    try b.ifEnd(live);
}

fn emitReduce(b: *SpirvBuilder, row: Id, out: Buffer, x: Buffer, p: contract.Reduce) !void {
    if (p.kind == .max_pool2d) return emitMaxPool(b, row, out, x, p);
    const width = try b.u(p.width);
    const base = try b.ui(.imul, row, width);
    const denom = try b.f(@floatFromInt(p.width));
    const zero = try b.f(0);
    switch (p.kind) {
        .global_avg_pool => try b.write(out, row, try b.fi(.fdiv, try fold(b, x, base, width, .sum, zero, 1), denom)),
        .argmax => {
            const loop = try b.loopBegin(width, &.{
                .{ .ty = b.ty_f32, .id = try b.f(-std.math.inf(f32)) },
                .{ .ty = b.ty_u32, .id = try b.u(0) },
            });
            const v = try b.read(x, try b.ui(.iadd, base, loop.index));
            const better = try b.cmp(.ford_gt, v, loop.get(0));
            const top = try b.choose(.float, better, v, loop.get(0));
            const first = try b.choose(.uint, better, loop.index, loop.get(1));
            try b.loopEnd(loop, &.{ top, first });
            try b.write(out, row, loop.get(1));
        },
        .rmsnorm, .layernorm => {
            const mean = if (p.kind == .layernorm) try b.fi(.fdiv, try fold(b, x, base, width, .sum, zero, 1), denom) else zero;
            const var_sum = try fold(b, x, base, width, .square, mean, 1);
            const inv = try b.xf(.rsqrt, &.{try b.fi(.fadd, try b.fi(.fdiv, var_sum, denom), try b.f(p.eps))});
            const loop = try b.loopBegin(width, &.{});
            const index = try b.ui(.iadd, base, loop.index);
            const centered = try b.fi(.fsub, try b.read(x, index), mean);
            try b.write(out, index, try b.fi(.fmul, centered, inv));
            try b.loopEnd(loop, &.{});
        },
        .softmax => {
            const top = try fold(b, x, base, width, .max, zero, 1);
            const sum = try fold(b, x, base, width, .sumexp, top, 1);
            const loop = try b.loopBegin(width, &.{});
            const index = try b.ui(.iadd, base, loop.index);
            const v = try b.xf(.exp, &.{try b.fi(.fsub, try b.read(x, index), top)});
            try b.write(out, index, try b.fi(.fdiv, v, sum));
            try b.loopEnd(loop, &.{});
        },
        .max_pool2d => unreachable,
    }
}

fn umin(b: *SpirvBuilder, x: Id, y: Id) !Id {
    return b.choose(.uint, try b.cmp(.ult, x, y), x, y);
}

/// `(m,l)` is the max and the sum of exp shifted by that max. Each
/// invocation owns its entire output vector and can use it in place for o.
const Softmax = struct {
    fn initial(b: *SpirvBuilder) ![2]Value {
        return .{
            .{ .ty = b.ty_f32, .id = try b.f(-std.math.inf(f32)) },
            .{ .ty = b.ty_f32, .id = try b.f(0) },
        };
    }

    fn clear(b: *SpirvBuilder, out: Buffer, base: Id, dim: Id) !void {
        const zero = try b.f(0);
        const lanes = try b.loopBegin(dim, &.{});
        try b.write(out, try b.ui(.iadd, base, lanes.index), zero);
        try b.loopEnd(lanes, &.{});
    }

    fn shiftedExp(b: *SpirvBuilder, score: Id, top: Id) !Id {
        // Equal infinities must not produce inf-inf. Their shift is zero.
        const same = try b.cmp(.ford_equal, score, top);
        const shift = try b.choose(.float, same, try b.f(0), try b.fi(.fsub, score, top));
        return b.xf(.exp, &.{shift});
    }

    fn mergeWeights(b: *SpirvBuilder, m: Id, l: Id, incoming: Id) !struct { top: Id, old: Id, new: Id } {
        const top = try b.xf(.fmax, &.{ m, incoming });
        const empty = try b.cmp(.ford_equal, l, try b.f(0));
        return .{
            .top = top,
            .old = try b.choose(.float, empty, try b.f(0), try shiftedExp(b, m, top)),
            .new = try shiftedExp(b, incoming, top),
        };
    }

    fn normalize(b: *SpirvBuilder, out: Buffer, base: Id, dim: Id, l: Id) !void {
        const empty = try b.cmp(.ford_equal, l, try b.f(0));
        const denom = try b.choose(.float, empty, try b.f(1), l);
        const lanes = try b.loopBegin(dim, &.{});
        const dst = try b.ui(.iadd, base, lanes.index);
        try b.write(out, dst, try b.fi(.fdiv, try b.read(out, dst), denom));
        try b.loopEnd(lanes, &.{});
    }
};

const attention_tile = 8;

fn emitAttention(b: *SpirvBuilder, item: Id, out: Buffer, q: Buffer, p: contract.Attention) !void {
    if (p.pass == .combine) return emitAttentionCombine(b, item, out, q, p);
    const partial = p.pass == .partial;
    const qh = if (partial) try b.imm(.udiv, item, p.splits) else item;
    const qb = try b.imm(.imul, qh, p.head_dim);
    const ob = if (partial) try b.imm(.imul, item, p.head_dim + 2) else qb;
    const h = try b.imm(.umod, qh, p.q_heads);
    const kv_head = try b.imm(.udiv, h, p.q_heads / p.kv_heads);
    const dim = try b.u(p.head_dim);
    const zero = try b.f(0);
    const k: Weights = .{
        .buf = try b.buffer(if (p.kv_codec == .f32) .float else .uint, 2, true),
        .codec = p.kv_codec,
        .k = p.head_dim,
        .n = p.tokens * p.kv_heads,
    };
    var v = k;
    v.buf = try b.buffer(if (p.kv_codec == .f32) .float else .uint, 3, true);

    const visible = if (p.causal) blk: {
        const query = try b.imm(.udiv, qh, p.q_heads);
        break :blk try umin(b, try b.u(p.tokens), try b.imm(.iadd, query, p.query_base + 1));
    } else try b.u(p.tokens);
    const start, const keys = if (partial) blk: {
        const split = try b.imm(.umod, item, p.splits);
        const share = p.tokens / p.splits;
        const remainder = try b.u(p.tokens % p.splits);
        const first = try b.ui(.iadd, try b.imm(.imul, split, share), try umin(b, split, remainder));
        const extra = try b.choose(.uint, try b.cmp(.ult, split, remainder), try b.u(1), try b.u(0));
        const last = try b.ui(.iadd, try b.imm(.iadd, first, share), extra);
        const end = try umin(b, visible, last);
        const nonempty = try b.cmp(.ult, first, end);
        const count = try b.choose(.uint, nonempty, try b.ui(.isub, end, first), try b.u(0));
        break :blk .{ first, count };
    } else .{ try b.u(0), visible };

    // A tile stores only eight scores plus the lane's output numerator.
    // Update the online maximum once per tile and never spill the output
    // accumulator to a shared storage buffer during the key loop.
    const state = b.private_state;
    const clear = try b.loopBegin(dim, &.{});
    try b.writeFloat(state, clear.index, zero);
    try b.loopEnd(clear, &.{});
    // Packed cache validation bounds tokens by the 32-bit byte budget;
    // even the smallest supported element spans at least two bytes per row.
    const tiles = try b.imm(.udiv, try b.imm(.iadd, keys, attention_tile - 1), attention_tile);
    const tile = try b.loopBegin(tiles, &try Softmax.initial(b));
    const offset = try b.imm(.imul, tile.index, attention_tile);
    const first = try b.ui(.iadd, start, offset);
    const span = try umin(b, try b.ui(.isub, keys, offset), try b.u(attention_tile));
    const scores = try b.loopBegin(span, &.{.{ .ty = b.ty_f32, .id = tile.get(0) }});
    const t = try b.ui(.iadd, first, scores.index);
    const row = try b.ui(.iadd, try b.imm(.imul, t, p.kv_heads), kv_head);
    const dot = try b.loopBegin(dim, &.{.{ .ty = b.ty_f32, .id = zero }});
    const qi = try b.read(q, try b.ui(.iadd, qb, dot.index));
    const ki = try k.at(b, row, dot.index, null);
    try b.loopEnd(dot, &.{try b.xf(.fma, &.{ qi, ki, dot.get(0) })});
    const score = try b.fi(.fmul, dot.get(0), try b.f(p.factor()));
    try b.writeFloat(state, try b.ui(.iadd, dim, scores.index), score);
    try b.loopEnd(scores, &.{try b.xf(.fmax, &.{ score, scores.get(0) })});
    const top = scores.get(0);
    const first_tile = try b.cmp(.iequal, tile.index, try b.u(0));
    const retain = try b.choose(.float, first_tile, zero, try Softmax.shiftedExp(b, tile.get(0), top));
    const values = try b.loopBegin(span, &.{.{ .ty = b.ty_f32, .id = try b.fi(.fmul, tile.get(1), retain) }});
    const w = try Softmax.shiftedExp(b, try b.readFloat(state, try b.ui(.iadd, dim, values.index)), top);
    const first_value = try b.cmp(.iequal, values.index, try b.u(0));
    const factor = try b.choose(.float, first_value, retain, try b.f(1));
    const tv = try b.ui(.iadd, first, values.index);
    const rowv = try b.ui(.iadd, try b.imm(.imul, tv, p.kv_heads), kv_head);
    const lanes = try b.loopBegin(dim, &.{});
    const old = try b.fi(.fmul, try b.readFloat(state, lanes.index), factor);
    const vi = try v.at(b, rowv, lanes.index, null);
    try b.writeFloat(state, lanes.index, try b.xf(.fma, &.{ w, vi, old }));
    try b.loopEnd(lanes, &.{});
    try b.loopEnd(values, &.{try b.fi(.fadd, values.get(0), w)});
    try b.loopEnd(tile, &.{ top, values.get(0) });
    const out_lanes = try b.loopBegin(dim, &.{});
    const accum = try b.readFloat(state, out_lanes.index);
    const result = if (partial) accum else blk: {
        const empty = try b.cmp(.ford_equal, tile.get(1), zero);
        const den = try b.choose(.float, empty, try b.f(1), tile.get(1));
        break :blk try b.fi(.fdiv, accum, den);
    };
    try b.write(out, try b.ui(.iadd, ob, out_lanes.index), result);
    try b.loopEnd(out_lanes, &.{});
    if (partial) {
        try b.write(out, try b.imm(.iadd, ob, p.head_dim), tile.get(0));
        try b.write(out, try b.imm(.iadd, ob, p.head_dim + 1), tile.get(1));
    }
}

fn emitAttentionCombine(b: *SpirvBuilder, qh: Id, out: Buffer, parts: Buffer, p: contract.Attention) !void {
    const stride = p.head_dim + 2;
    const pb = try b.imm(.imul, qh, p.splits * stride);
    const ob = try b.imm(.imul, qh, p.head_dim);
    const dim = try b.u(p.head_dim);
    try Softmax.clear(b, out, ob, dim);
    const splits = try b.loopBegin(try b.u(p.splits), &try Softmax.initial(b));
    const src = try b.ui(.iadd, pb, try b.imm(.imul, splits.index, stride));
    const l = try b.read(parts, try b.imm(.iadd, src, p.head_dim + 1));
    const active = try b.ifBegin(try b.cmp(.ford_gt, l, try b.f(0)));
    const m = try b.read(parts, try b.imm(.iadd, src, p.head_dim));
    const mix = try Softmax.mergeWeights(b, splits.get(0), splits.get(1), m);
    const lanes = try b.loopBegin(dim, &.{});
    const dst = try b.ui(.iadd, ob, lanes.index);
    const a = try b.fi(.fmul, try b.read(out, dst), mix.old);
    const o = try b.read(parts, try b.ui(.iadd, src, lanes.index));
    try b.write(out, dst, try b.xf(.fma, &.{ mix.new, o, a }));
    try b.loopEnd(lanes, &.{});
    const inc_l = try b.fi(.fmul, l, mix.new);
    const next_l = try b.xf(.fma, &.{ splits.get(1), mix.old, inc_l });
    const merge_from = b.current_label;
    try b.ifEnd(active);
    const top = try b.result(.merge_value, b.ty_f32, &.{ mix.top, merge_from, splits.get(0), active.from });
    const sum = try b.result(.merge_value, b.ty_f32, &.{ next_l, merge_from, splits.get(1), active.from });
    try b.loopEnd(splits, &.{ top, sum });
    try Softmax.normalize(b, out, ob, dim, splits.get(1));
}

// Single invocation per query head. Its disjoint output row doubles as the
// accumulator, so the portable path has no private variable-sized arrays.
fn readKv(b: *SpirvBuilder, buf: Buffer, at: Id, ty: contract.KvDType) !Id {
    if (ty == .f32) return b.read(buf, at);
    const word = try b.read(buf, try b.imm(.udiv, at, 2));
    const shift = try b.imm(.imul, try b.imm(.bit_and, at, 1), 16);
    const bits = try b.ui(.shift_right_logical, word, shift);
    return if (ty == .f16) unpackHalf(b, bits) else b.result(.bitcast, b.ty_f32, &.{try b.imm(.shift_left_logical, bits, 16)});
}

fn emitSdpa(b: *SpirvBuilder, h: Id, out: Buffer, q: Buffer, p: contract.Sdpa) !void {
    const kind: BufferKind = if (p.kv_dtype == .f32) .float else .uint;
    const k = try b.buffer(kind, 2, true);
    const v = try b.buffer(kind, 3, true);
    const h_kv = try b.imm(.udiv, h, p.q_heads / p.kv_heads);
    const qb = try b.imm(.imul, h, p.head_dim);
    const dim = try b.u(p.head_dim);
    const dv = try b.u(p.valueWidth());
    const ob = try b.imm(.imul, h, p.valueWidth());
    const zero = try b.f(0);
    const clear = try b.loopBegin(dv, &.{});
    try b.write(out, try b.ui(.iadd, ob, clear.index), zero);
    try b.loopEnd(clear, &.{});
    const capacity = try b.u(p.keyCount());
    const keys = if (p.position_slot) blk: {
        const position = try b.buffer(.uint, 4, true);
        const pos = try b.read(position, try b.u(0));
        const last = try b.u(p.tokens - 1);
        const clamped = try b.choose(.uint, try b.cmp(.ult, pos, last), pos, last);
        break :blk try b.imm(.iadd, clamped, 1);
    } else if (p.runtime_visible) blk: {
        const requested = try b.pushU32();
        break :blk try b.choose(.uint, try b.cmp(.ult, requested, capacity), requested, capacity);
    } else capacity;
    const count = if (p.sliding_window == 0) keys else blk: {
        const window = try b.u(p.sliding_window);
        break :blk try b.choose(.uint, try b.cmp(.ult, keys, window), keys, window);
    };
    const first = try b.ui(.isub, keys, count);
    const tok = try b.loopBegin(count, &.{
        .{ .ty = b.ty_f32, .id = try b.f(-std.math.inf(f32)) },
        .{ .ty = b.ty_f32, .id = zero },
    });
    const t = try b.ui(.iadd, first, tok.index);
    const row = try b.ui(.iadd, try b.imm(.imul, t, p.kv_heads), h_kv);
    const kb = try b.imm(.imul, row, p.head_dim);
    const vb = try b.imm(.imul, row, p.valueWidth());
    const dot = try b.loopBegin(dim, &.{.{ .ty = b.ty_f32, .id = zero }});
    const qi = try b.read(q, try b.ui(.iadd, qb, dot.index));
    const ki = try readKv(b, k, try b.ui(.iadd, kb, dot.index), p.kv_dtype);
    try b.loopEnd(dot, &.{try b.xf(.fma, &.{ qi, ki, dot.get(0) })});
    const score = try b.fi(.fmul, dot.get(0), try b.f(p.factor()));
    const top = try b.xf(.fmax, &.{ score, tok.get(0) });
    const old = try b.xf(.exp, &.{try b.fi(.fsub, tok.get(0), top)});
    const w = try b.xf(.exp, &.{try b.fi(.fsub, score, top)});
    const acc = try b.loopBegin(dv, &.{});
    const dst = try b.ui(.iadd, ob, acc.index);
    const a = try b.fi(.fmul, try b.read(out, dst), old);
    const vi = try readKv(b, v, try b.ui(.iadd, vb, acc.index), p.kv_dtype);
    try b.write(out, dst, try b.xf(.fma, &.{ w, vi, a }));
    try b.loopEnd(acc, &.{});
    try b.loopEnd(tok, &.{ top, try b.xf(.fma, &.{ tok.get(1), old, w }) });
    const denominator = if (p.runtime_visible)
        try b.choose(.float, try b.cmp(.iequal, keys, try b.u(0)), try b.f(1), tok.get(1))
    else
        tok.get(1);
    const normalize = try b.loopBegin(dv, &.{});
    const dst_i = try b.ui(.iadd, ob, normalize.index);
    try b.write(out, dst_i, try b.fi(.fdiv, try b.read(out, dst_i), denominator));
    try b.loopEnd(normalize, &.{});
}
