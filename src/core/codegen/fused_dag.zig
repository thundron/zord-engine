//! Bounded tensor-expression SSA. Instructions produce virtual flat F32
//! tensors; only the declared roots are materialized. Indices describe actual
//! coordinates, not strides into another dispatch's scratch memory. Outputs
//! occupy the first bindings and cannot overlap any input or one another.
//! Packed 16-bit inputs on word-addressed storage must be padded to a full word.
const std = @import("std");
const ir = @import("zord_core").ir;

pub const Error = error{ InvalidShape, UnsupportedKernel };
const budget = 1024;
pub const EmitError = Error || std.mem.Allocator.Error;
pub const IndexOp = enum { add, sub, mul, div, mod };
pub const capacity = 128;
pub const bindings = 12;
pub const max_outputs = 4;
pub const Ref = u8;
pub const ReduceKind = enum { sum, max };
pub const LoadType = enum { f32, bf16, f16, u32 };
pub const Instruction = struct {
    len: u32,
    op: union(enum) {
        load: struct { binding: u8, dtype: LoadType },
        unary: struct { op: ir.UnaryKind, x: Ref },
        binary: struct { op: ir.BinaryKind, x: Ref, y: Ref },
        cast: struct { dtype: ir.DType, x: Ref },
        select: struct { cond: Ref, yes: Ref, no: Ref },
        broadcast: struct { x: Ref, repeat: u32 },
        slice: struct { x: Ref, width: u32, start: u32, count: u32 },
        gather: struct { x: Ref, indices: u8, width: u32, count: u32, inner: u32, signed: bool = false, per_row: bool = false },
        concat: struct { x: Ref, y: Ref, left: u32, right: u32 },
        reduce: struct { x: Ref, kind: ReduceKind, width: u32, inner: u32 },
    },
};

/// Optional layer-major batch. Strides are in elements of each binding's
/// storage type; zero broadcasts an input binding to every row.
pub const Batch = struct {
    rows: u32 = 1,
    strides: [bindings]u32 = @splat(0),

    pub fn validate(b: Batch, p: *const Dag, l: Dag.Layout) Error!u32 {
        if (b.rows == 0) return error.InvalidShape;
        if (b.rows == 1) return p.workItems();
        for (l.sizes[0..p.binding_count], l.types[0..p.binding_count], b.strides[0..p.binding_count], 0..) |size, ty, stride, slot| {
            const n = size / @as(usize, if (ty == .f16 or ty == .bf16) 2 else 4);
            if (stride == 0 and slot < p.output_count) return error.InvalidShape;
            if (stride != 0 and (stride < n or @as(u64, b.rows - 1) * stride + n > std.math.maxInt(u32))) return error.InvalidShape;
        }
        return std.math.mul(u32, b.rows, p.workItems()) catch error.InvalidShape;
    }
};

pub const Dag = struct {
    len: u8 = 0,
    output_count: u8 = 0,
    binding_count: u8 = 0,
    outputs: [max_outputs]Ref = @splat(0),
    instructions: [capacity]Instruction = undefined,

    pub fn ops(p: *const Dag) []const Instruction {
        return p.instructions[0..p.len];
    }

    pub fn roots(p: *const Dag) []const Ref {
        return p.outputs[0..p.output_count];
    }

    pub fn workItems(p: *const Dag) u32 {
        var n: u32 = 0;
        for (p.roots()) |r| n = @max(n, p.instructions[r].len);
        return n;
    }

    pub const Layout = struct {
        sizes: [bindings]usize = @splat(0),
        types: [bindings]LoadType = @splat(.f32),

        fn add(l: *Layout, p: *const Dag, binding: u8, dtype: LoadType, n: u32) Error!void {
            if (binding < p.output_count or binding >= p.binding_count) return error.InvalidShape;
            if (l.sizes[binding] != 0 and l.types[binding] != dtype) return error.InvalidShape;
            l.types[binding] = dtype;
            const bytes = std.math.cast(usize, @as(u64, n) * @as(u64, if (dtype == .f16 or dtype == .bf16) 2 else 4)) orelse return error.InvalidShape;
            l.sizes[binding] = @max(l.sizes[binding], bytes);
        }
    };

    /// In addition to typing and bounds, bound the expansion of a shared
    /// expression under incompatible index maps and nested serial reductions.
    /// A compiler can leave a region edge materialized if this check fails.
    pub fn layout(p: *const Dag) Error!Layout {
        if (p.len == 0 or p.len > capacity or p.output_count == 0 or p.output_count > max_outputs or
            p.binding_count <= p.output_count or p.binding_count > bindings) return error.InvalidShape;
        var result: Layout = .{};
        var cost: [capacity]u32 = undefined;
        for (p.ops(), 0..) |inst, j| {
            const n = inst.len;
            if (n == 0) return error.InvalidShape;
            const prior = p.instructions[0..j];
            // Checked references use < j before indexing either table.
            cost[j] = 1 + switch (inst.op) {
                .load => |v| blk: {
                    try result.add(p, v.binding, v.dtype, n);
                    break :blk @as(u32, 0);
                },
                .unary => |v| try same(prior, &cost, v.x, n),
                .cast => |v| blk: {
                    if (v.dtype != .f32 and v.dtype != .f16 and v.dtype != .bf16) return error.InvalidShape;
                    break :blk try same(prior, &cost, v.x, n);
                },
                .binary => |v| blk: {
                    const x = try same(prior, &cost, v.x, n);
                    break :blk if (v.x == v.y) x else x + try same(prior, &cost, v.y, n);
                },
                .select => |v| (try same(prior, &cost, v.cond, n)) +
                    (if (v.yes == v.cond) @as(u32, 0) else try same(prior, &cost, v.yes, n)) +
                    (if (v.no == v.cond or v.no == v.yes) @as(u32, 0) else try same(prior, &cost, v.no, n)),
                .broadcast => |v| blk: {
                    if (v.x >= j or v.repeat == 0) return error.InvalidShape;
                    break :blk cost[v.x];
                },
                .slice => |v| blk: {
                    if (v.x >= j or v.count == 0 or v.start >= v.width or v.count > v.width - v.start or n % v.count != 0 or
                        @as(u64, n / v.count) * v.width != prior[v.x].len) return error.InvalidShape;
                    break :blk cost[v.x];
                },
                .gather => |v| blk: {
                    if (v.x >= j or v.width == 0 or v.count == 0 or v.inner == 0 or
                        @as(u64, v.count) * v.inner > n or n % (v.count * v.inner) != 0 or
                        @as(u64, n / v.count) * v.width != prior[v.x].len or (v.signed and v.width > std.math.maxInt(i32))) return error.InvalidShape;
                    try result.add(p, v.indices, .u32, if (v.per_row) n / v.inner else v.count);
                    break :blk cost[v.x];
                },
                .concat => |v| blk: {
                    if (v.x >= j or v.y >= j or v.left == 0 or v.right == 0 or @as(u64, v.left) + v.right > n) return error.InvalidShape;
                    const width = v.left + v.right;
                    if (n % width != 0 or n / width * v.left != prior[v.x].len or n / width * v.right != prior[v.y].len) return error.InvalidShape;
                    break :blk cost[v.x] + cost[v.y];
                },
                .reduce => |v| blk: {
                    if (v.x >= j or v.width == 0 or v.inner == 0 or n % v.inner != 0 or @as(u64, n) * v.width != prior[v.x].len) return error.InvalidShape;
                    if (v.width > budget / cost[v.x]) return error.InvalidShape;
                    break :blk cost[v.x] * v.width;
                },
            };
            if (cost[j] > budget) return error.InvalidShape;
        }
        var total: u32 = 0;
        for (p.roots(), 0..) |r, i| {
            if (r >= p.len) return error.InvalidShape;
            total += cost[r];
            result.sizes[i] = std.math.cast(usize, @as(u64, p.instructions[r].len) * 4) orelse return error.InvalidShape;
        }
        if (total > budget) return error.InvalidShape;
        for (result.sizes[0..p.binding_count]) |size| if (size == 0) return error.InvalidShape;
        return result;
    }
};

/// Emit/evaluate only the backward slice of a root. Cache values by tensor
/// and coordinate, with reduction-body values scoped to their loop.
pub fn Evaluate(comptime E: type) type {
    return struct {
        const Self = @This();
        const I = E.Index;
        const F = E.Float;
        emitter: *E,
        dag: *const Dag,
        seen: [budget]struct { r: Ref, i: I, v: F } = undefined,
        used: usize = 0,

        fn at(s: *Self, op: IndexOp, i: I, k: u32) EmitError!I {
            return switch (op) {
                .add, .sub => if (k == 0) i else s.emitter.imm(op, i, k),
                .mul, .div => if (k == 1) i else s.emitter.imm(op, i, k),
                .mod => if (k == 1) s.emitter.index(0) else s.emitter.imm(op, i, k),
            };
        }

        pub fn eval(s: *Self, r: Ref, i: I) EmitError!F {
            for (s.seen[0..s.used]) |entry| {
                if (entry.r == r and (if (E.symbolic) entry.i == i else @reduce(.And, entry.i == i))) return entry.v;
            }
            const inst = s.dag.instructions[r];
            const e = s.emitter;
            const value = switch (inst.op) {
                .load => |v| try e.load(v.binding, v.dtype, i),
                .unary => |v| try e.unaryOp(v.op, try s.eval(v.x, i)),
                .binary => |v| try e.binaryOp(v.op, try s.eval(v.x, i), try s.eval(v.y, i)),
                .cast => |v| try e.castOp(v.dtype, try s.eval(v.x, i)),
                .select => |v| try e.where(try s.eval(v.cond, i), try s.eval(v.yes, i), try s.eval(v.no, i)),
                .broadcast => |v| blk: {
                    const len = s.dag.instructions[v.x].len;
                    const a = if (len == 1) try e.index(0) else try s.at(.div, i, v.repeat);
                    break :blk try s.eval(v.x, if (len == 1 or (inst.len - 1) / v.repeat < len) a else try s.at(.mod, a, len));
                },
                .slice => |v| blk: {
                    const col = if (inst.len == v.count) i else try s.at(.mod, i, v.count);
                    const row = if (inst.len == v.count) try e.index(0) else try s.at(.mul, try s.at(.div, i, v.count), v.width);
                    break :blk try s.eval(v.x, try s.at(.add, try e.ix(.add, row, col), v.start));
                },
                .gather => |v| blk: {
                    const item = try s.at(.div, i, v.inner);
                    const col = if (v.per_row or inst.len / v.inner == v.count) item else try s.at(.mod, item, v.count);
                    var at_index = try e.loadIndex(v.indices, col);
                    if (v.signed) at_index = try e.chooseIndex(try e.lt(at_index, 0x80000000), at_index, try s.at(.add, at_index, v.width));
                    const valid = try e.lt(at_index, v.width);
                    const slot = try e.chooseIndex(valid, at_index, try e.index(0));
                    const row = try s.at(.mul, try s.at(.div, item, v.count), v.width);
                    const step = try s.at(.mul, try e.ix(.add, row, slot), v.inner);
                    const x = try s.eval(v.x, if (v.inner == 1) step else try e.ix(.add, step, try s.at(.mod, i, v.inner)));
                    break :blk try e.chooseFloat(valid, x, try e.literal(0));
                },
                .concat => |v| blk: {
                    const width = v.left + v.right;
                    const row = try s.at(.div, i, width);
                    const col = try s.at(.mod, i, width);
                    const left = try e.lt(col, v.left);
                    const zero = try e.index(0);
                    const li = try e.ix(.add, try s.at(.mul, row, v.left), try e.chooseIndex(left, col, zero));
                    const ri = try e.ix(.add, try s.at(.mul, row, v.right), try e.chooseIndex(left, zero, try s.at(.sub, col, v.left)));
                    break :blk try e.chooseFloat(left, try s.eval(v.x, li), try s.eval(v.y, ri));
                },
                .reduce => |v| blk: {
                    const base = if (v.inner == 1) try s.at(.mul, i, v.width) else try e.ix(.add, try s.at(.mul, try s.at(.div, i, v.inner), v.width * v.inner), try s.at(.mod, i, v.inner));
                    const initial = try e.literal(if (v.kind == .sum) 0 else -std.math.inf(f32));
                    const accum: ir.BinaryKind = if (v.kind == .sum) .add else .max;
                    const saved = s.used;
                    if (E.symbolic) {
                        const loop = try e.loopBegin(v.width, initial);
                        const x = try s.eval(v.x, try e.ix(.add, base, try s.at(.mul, loop.index, v.inner)));
                        try e.loopEnd(loop, try e.binaryOp(accum, loop.acc, x));
                        s.used = saved;
                        break :blk loop.acc;
                    } else {
                        var acc = initial;
                        for (0..v.width) |j| {
                            const x = try s.eval(v.x, try s.at(.add, base, @as(u32, @intCast(j)) * v.inner));
                            acc = try e.binaryOp(accum, acc, x);
                            s.used = saved;
                        }
                        break :blk acc;
                    }
                },
            };
            if (s.used == s.seen.len) return error.InvalidShape;
            s.seen[s.used] = .{ .r = r, .i = i, .v = value };
            s.used += 1;
            return value;
        }
    };
}

fn same(prior: []const Instruction, cost: *const [capacity]u32, r: Ref, n: u32) Error!u32 {
    if (r >= prior.len or prior[r].len != n) return error.InvalidShape;
    return cost[r];
}
