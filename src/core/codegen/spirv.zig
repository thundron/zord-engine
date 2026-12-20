//! Direct SPIR-V 1.3, Vulkan 1.1 compute. Only Shader capability is needed:
//! half and quantized values are unpacked from u32 storage, not optional types.
const std = @import("std");
const contract = @import("msl.zig");
pub const KernelSpec = contract.KernelSpec;
const ir = contract.ir;
const Allocator = std.mem.Allocator;
const Error = contract.Error || Allocator.Error;
const Id = u32;

pub const entry_point = contract.entry_point;
pub const local_size = [3]u32{ 64, 1, 1 };

pub fn dispatch(spec: KernelSpec) contract.Error!contract.Dispatch {
    const n = try workItems(spec);
    return .{ .groups = .{ n / local_size[0] + @intFromBool(n % local_size[0] != 0), 1, 1 }, .local = local_size };
}

fn workItems(spec: KernelSpec) contract.Error!u32 {
    const n = try spec.outputLen();
    return switch (spec) {
        .probe_bandwidth => n / 4 + @intFromBool(n % 4 != 0),
        .reduce_norm => |p| if (p.kind == .max_pool2d) n else p.rows,
        .sdpa_decode => |p| p.q_heads,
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
    composite_construct = 80,
    composite_extract = 81,
    copy_object = 83,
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
    umod = 137,
    logical_and = 167,
    select = 169,
    iequal = 170,
    ugt = 172,
    uge = 174,
    ult = 176,
    ford_equal = 180,
    ford_lt = 184,
    ford_gt = 186,
    shift_right_logical = 194,
    shift_left_logical = 196,
    bit_or = 197,
    bit_xor = 198,
    bit_and = 199,
    phi = 245,
    loop_merge = 246,
    selection_merge = 247,
    label = 248,
    branch = 249,
    branch_conditional = 250,
    ret = 253,
};

const Ext = enum(u32) {
    abs = 4,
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

const Storage = enum(u32) { input = 1, push_constant = 9, storage_buffer = 12 };
const Decoration = enum(u32) {
    block = 2,
    array_stride = 6,
    built_in = 11,
    non_writable = 24,
    binding = 33,
    descriptor_set = 34,
    offset = 35,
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
const Value = struct { ty: Id, id: Id };
const ConstantKey = struct { ty: Id, bits: u32 };
const Loop = struct {
    header: Id,
    continuing: Id,
    end: Id,
    index: Id,
    next_index: Id,
    slots: [2]struct { ty: Id, id: Id, next: Id } = undefined,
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
    invocation: Id = undefined,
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
    fn start(b: *SpirvBuilder) !Id {
        try b.preamble.ins(b.allocator, .capability, &.{1}, &.{}); // Shader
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
        b.invocation = try b.declResult(.variable, input_ptr, &.{@backingInt(Storage.input)});
        try b.decorate(b.invocation, .built_in, &.{28}); // GlobalInvocationId
        b.buffer_f32 = try b.makeBufferType(b.ty_f32);
        b.buffer_u32 = try b.makeBufferType(b.ty_u32);
        const main = b.id();
        try b.preamble.string(b.allocator, .entry_point, &.{ 5, main }, entry_point, &.{b.invocation}); // GLCompute
        try b.preamble.ins(b.allocator, .execution_mode, &.{ main, 17 }, &local_size); // LocalSize
        try b.instruction(.function, &.{ b.ty_void, main, 0, b.ty_function });
        try b.label(b.id());
        const ids = try b.result(.load, b.ty_v3u, &.{b.invocation});
        return b.result(.composite_extract, b.ty_u32, &.{ ids, 0 });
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
        return b.result(.phi, b.typeOf(scalar), &.{ yes, body, no, s.from });
    }

    /// Structured counted loop with loop-carried SSA values. IDs used on the
    /// back edge are reserved up front and defined in the continue block.
    fn loopBegin(b: *SpirvBuilder, limit: Id, initial: []const Value) !Loop {
        const pre = b.current_label;
        var l: Loop = .{ .header = b.id(), .continuing = b.id(), .end = b.id(), .index = b.id(), .next_index = b.id(), .count = initial.len };
        const body = b.id();
        try b.instruction(.branch, &.{l.header});
        try b.label(l.header);
        try b.instruction(.phi, &.{ b.ty_u32, l.index, try b.u(0), pre, l.next_index, l.continuing });
        for (initial, l.slots[0..initial.len]) |v, *slot| {
            slot.* = .{ .ty = v.ty, .id = b.id(), .next = b.id() };
            try b.instruction(.phi, &.{ v.ty, slot.id, v.id, pre, slot.next, l.continuing });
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
    const count = try workItems(spec);
    var b: SpirvBuilder = .{ .allocator = allocator };
    defer b.deinit();
    const i = try b.start();
    const guard = try b.ifBegin(try b.cmp(.ult, i, try b.u(count)));
    if (spec == .probe_bandwidth) {
        try emitBandwidth(&b, i, spec.probe_bandwidth);
        try b.ifEnd(guard);
        return b.finish();
    }
    const out = try b.buffer(if (spec == .reduce_norm and spec.reduce_norm.kind == .argmax) .uint else .float, 0, false);
    const x = try b.buffer(.float, 1, true);
    switch (spec) {
        .probe_bandwidth => unreachable,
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
        .reduce_norm => |p| try emitReduce(&b, i, out, x, p),
        .gather => |p| {
            const indices = try b.buffer(.uint, 3, true);
            const row = try b.read(indices, try b.imm(.udiv, i, p.width));
            const selection = try b.ifBegin(try b.cmp(.ult, row, try b.u(p.rows)));
            const index = try b.ui(.iadd, try b.imm(.imul, row, p.width), try b.imm(.umod, i, p.width));
            const value = try b.ifResult(selection, .float, try b.read(x, index), try b.f(0));
            try b.write(out, i, value);
        },
        .sdpa_decode => |p| try emitSdpa(&b, i, out, x, p),
    }
    try b.ifEnd(guard);
    return b.finish();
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

fn emitElementwise(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, p: contract.Elementwise) !void {
    const a = try b.read(x, i);
    const v = switch (p.op) {
        .unary => |kind| try unary(b, kind, a),
        .binary => |kind| blk: {
            const rhs = try b.buffer(.float, 2, true);
            const j = if (p.rhs_period != 0) try b.imm(.umod, i, p.rhs_period) else i;
            const c = try b.read(rhs, j);
            break :blk switch (kind) {
                .add => try b.fi(.fadd, a, c),
                .sub => try b.fi(.fsub, a, c),
                .mul => try b.fi(.fmul, a, c),
                .div => try b.fi(.fdiv, a, c),
                .min => try b.xf(.fmin, &.{ a, c }),
                .max => try b.xf(.fmax, &.{ a, c }),
                .pow => try b.xf(.pow, &.{ a, c }),
            };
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

fn weightValue(b: *SpirvBuilder, w: Buffer, codec: contract.CodecId, k: u32, row: Id, j: Id) !Id {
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
            const group_offset = try b.imm(.imul, try b.imm(.udiv, g, 2), 32);
            const byte_offset = try b.ui(.iadd, group_offset, try b.imm(.iadd, try b.imm(.umod, i, 32), 16));
            const raw = try byteField(b, w, base, byte_offset);
            const shift = try b.imm(.imul, try b.imm(.umod, g, 2), 4);
            const q = try b.imm(.bit_and, try b.ui(.shift_right_logical, raw, shift), 15);
            const scale = try b.fi(.fmul, try halfField(b, w, base, 0), try b.asFloat(sc));
            const min = try b.fi(.fmul, try halfField(b, w, base, 2), try b.asFloat(mn));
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

/// Portable per-output schedule. The Metal emitter uses the tile/split hints
/// to distribute this same contraction across lanes and workgroups.
fn emitLinear(b: *SpirvBuilder, i: Id, out: Buffer, x: Buffer, k: u32, n: u32, codec: contract.CodecId, chain: ir.EpilogueChain, matrix: bool) !void {
    const w = try b.buffer(if (codec == .f32) .float else .uint, 2, true);
    const channel = if (matrix) try b.imm(.umod, i, n) else i;
    const base = if (matrix) try b.imm(.imul, try b.imm(.udiv, i, n), k) else try b.u(0);
    const loop = try b.loopBegin(try b.u(k), &.{.{ .ty = b.ty_f32, .id = try b.f(0) }});
    const act = try b.read(x, try b.ui(.iadd, base, loop.index));
    const weight = try weightValue(b, w, codec, k, channel, loop.index);
    const sum = try b.xf(.fma, &.{ act, weight, loop.get(0) });
    try b.loopEnd(loop, &.{sum});
    try b.write(out, i, try applyEpilogue(b, chain, loop.get(0), i, channel));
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
fn fold(b: *SpirvBuilder, x: Buffer, base: Id, width: Id, mode: Accumulate, offset: Id) !Id {
    const loop = try b.loopBegin(width, &.{.{ .ty = b.ty_f32, .id = try b.f(if (mode == .max) -std.math.inf(f32) else 0) }});
    const v = try b.read(x, try b.ui(.iadd, base, loop.index));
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

fn emitReduce(b: *SpirvBuilder, row: Id, out: Buffer, x: Buffer, p: contract.Reduce) !void {
    if (p.kind == .max_pool2d) return emitMaxPool(b, row, out, x, p);
    const width = try b.u(p.width);
    const base = try b.ui(.imul, row, width);
    const denom = try b.f(@floatFromInt(p.width));
    const zero = try b.f(0);
    switch (p.kind) {
        .global_avg_pool => try b.write(out, row, try b.fi(.fdiv, try fold(b, x, base, width, .sum, zero), denom)),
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
            const mean = if (p.kind == .layernorm) try b.fi(.fdiv, try fold(b, x, base, width, .sum, zero), denom) else zero;
            const var_sum = try fold(b, x, base, width, .square, mean);
            const inv = try b.xf(.rsqrt, &.{try b.fi(.fadd, try b.fi(.fdiv, var_sum, denom), try b.f(p.eps))});
            const loop = try b.loopBegin(width, &.{});
            const index = try b.ui(.iadd, base, loop.index);
            const centered = try b.fi(.fsub, try b.read(x, index), mean);
            try b.write(out, index, try b.fi(.fmul, centered, inv));
            try b.loopEnd(loop, &.{});
        },
        .softmax => {
            const top = try fold(b, x, base, width, .max, zero);
            const sum = try fold(b, x, base, width, .sumexp, top);
            const loop = try b.loopBegin(width, &.{});
            const index = try b.ui(.iadd, base, loop.index);
            const v = try b.xf(.exp, &.{try b.fi(.fsub, try b.read(x, index), top)});
            try b.write(out, index, try b.fi(.fdiv, v, sum));
            try b.loopEnd(loop, &.{});
        },
        .max_pool2d => unreachable,
    }
}

// Single invocation per query head. Its disjoint output row doubles as the
// accumulator, so the portable path has no private variable-sized arrays.
fn emitSdpa(b: *SpirvBuilder, h: Id, out: Buffer, q: Buffer, p: contract.Sdpa) !void {
    const k = try b.buffer(.float, 2, true);
    const v = try b.buffer(.float, 3, true);
    const h_kv = try b.imm(.udiv, h, p.q_heads / p.kv_heads);
    const qb = try b.imm(.imul, h, p.head_dim);
    const dim = try b.u(p.head_dim);
    const zero = try b.f(0);
    const clear = try b.loopBegin(dim, &.{});
    try b.write(out, try b.ui(.iadd, qb, clear.index), zero);
    try b.loopEnd(clear, &.{});
    const capacity = try b.u(p.keyCount());
    const keys = if (p.runtime_visible) blk: {
        const requested = try b.pushU32();
        break :blk try b.choose(.uint, try b.cmp(.ult, requested, capacity), requested, capacity);
    } else capacity;
    const tok = try b.loopBegin(keys, &.{
        .{ .ty = b.ty_f32, .id = try b.f(-std.math.inf(f32)) },
        .{ .ty = b.ty_f32, .id = zero },
    });
    const kb = try b.imm(.imul, try b.ui(.iadd, try b.imm(.imul, tok.index, p.kv_heads), h_kv), p.head_dim);
    const dot = try b.loopBegin(dim, &.{.{ .ty = b.ty_f32, .id = zero }});
    const qi = try b.read(q, try b.ui(.iadd, qb, dot.index));
    const ki = try b.read(k, try b.ui(.iadd, kb, dot.index));
    try b.loopEnd(dot, &.{try b.xf(.fma, &.{ qi, ki, dot.get(0) })});
    const score = try b.fi(.fmul, dot.get(0), try b.f(p.factor()));
    const top = try b.xf(.fmax, &.{ score, tok.get(0) });
    const old = try b.xf(.exp, &.{try b.fi(.fsub, tok.get(0), top)});
    const w = try b.xf(.exp, &.{try b.fi(.fsub, score, top)});
    const acc = try b.loopBegin(dim, &.{});
    const dst = try b.ui(.iadd, qb, acc.index);
    const a = try b.fi(.fmul, try b.read(out, dst), old);
    const vi = try b.read(v, try b.ui(.iadd, kb, acc.index));
    try b.write(out, dst, try b.xf(.fma, &.{ w, vi, a }));
    try b.loopEnd(acc, &.{});
    try b.loopEnd(tok, &.{ top, try b.xf(.fma, &.{ tok.get(1), old, w }) });
    const denominator = if (p.runtime_visible)
        try b.choose(.float, try b.cmp(.iequal, keys, try b.u(0)), try b.f(1), tok.get(1))
    else
        tok.get(1);
    const normalize = try b.loopBegin(dim, &.{});
    const dst_i = try b.ui(.iadd, qb, normalize.index);
    try b.write(out, dst_i, try b.fi(.fdiv, try b.read(out, dst_i), denominator));
    try b.loopEnd(normalize, &.{});
}
