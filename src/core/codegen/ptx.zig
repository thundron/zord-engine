//! Direct, freestanding PTX lowering of the shared v2 CodegenSpec.
//!
//! `emitCodegen` returns allocator-owned, NUL-terminated PTX for the driver's
//! module loader. Get the block/grid and positional argument list from
//! `describeCodegen` with the same spec/options; launch `entry_point` with
//! zero dynamic shared memory. The returned parameter slots are in signature
//! order: pass the address of a host-side u64 device-address value per slot,
//! omitting holes (e.g. gather uses 0,1,3). All actual device addresses are
//! at least 4-byte aligned. No output may alias input. Convolution uses NCHW /
//! grouped weights (OI for forward, IO for transposed, then spatial axes).
//! Inverse FFT reads and writes slot 0 during overlap-add.
//! Matrices/KV are little-endian and use the exact shared codec payloads (no
//! inter-row or trailing padding required). X/Q and outputs are FP32 except
//! where the shared contract specifies raw u32. I2_S uses the shared packed
//! ternary payload, not the container's tensor-wide scale; use an epilogue or
//! external scaling when required. NVFP4 uses the shared 16-value/9-byte
//! blocks; any external tensor-wide scale is not part of this layout either.
//! EXL3 payloads remain in their stored basis; transforms/scales are separate
//! operations. These are FP32-FMA schedules with software weight decoding,
//! not native low-precision matrix instructions. Transcendentals use PTX
//! approximations; reduction order need not match other backends bitwise.
//! SDPA decode's optional slot 4 is a device pointer to one u32, not an inline
//! parameter. Split-K partial output is the shared [query,head,split,dim+2]
//! scratch ABI; complete the partial launch before launching combine with
//! that scratch in slot 1. Neither module loading nor launching is done here.
const std = @import("std");
const contract = @import("msl.zig");
const quant = @import("zord_core").quant_codec;

pub const KernelSpec = contract.KernelSpec;
pub const CodegenSpec = contract.CodegenSpec;
pub const Dispatch = contract.Dispatch;
pub const entry_point = contract.entry_point;
pub const Error = contract.Error || error{UnsupportedTarget};
const EmitError = Error || std.mem.Allocator.Error;

/// The core capability record has no numeric compute capability fields yet.
/// Pass queried (or explicitly pinned) CUDA major/minor, not a SKU string.
/// The generic 10.0 target was introduced in ISA 8.6. Emitting it as
/// ISA 8.5 is invalid even for baseline instructions. Other post-baseline
/// targets and architecture-specific suffix targets are not selected.
pub const Options = struct {
    sm_major: u8,
    sm_minor: u8,

    fn version(self: Options) Error!u8 {
        switch (self.sm_major) {
            7 => switch (self.sm_minor) {
                0, 2, 5 => return 5,
                else => {},
            },
            8 => switch (self.sm_minor) {
                0, 6, 7, 9 => return 5,
                else => {},
            },
            9 => if (self.sm_minor == 0) return 5,
            10 => if (self.sm_minor == 0) return 6,
            else => {},
        }
        return error.UnsupportedTarget;
    }
};

pub const Launch = struct {
    dispatch: Dispatch,
    slots: [4 + contract.ir.max_epilogue_ops]u8 = @splat(0),
    slot_count: u8 = 0,
    static_shared_bytes: u32 = 0,

    pub fn parameterSlots(self: *const Launch) []const u8 {
        return self.slots[0..self.slot_count];
    }
};

const warp_size = 32;
const scalar_block = 128;
const warp_block = 128;

fn ceilDiv(x: u32, y: u32) u32 {
    return x / y + @intFromBool(x % y != 0);
}

fn grid(blocks: u32) [3]u32 {
    // CUDA grid.x is at least 2^31-1. Split large grids into at most four
    // bands; rounded CTA indices still fit u32 (up to 2^32-1).
    const x = @min(blocks, 1 << 30);
    return .{ x, ceilDiv(blocks, x), 1 };
}

const Tile = struct {
    m: u32,
    n: u32,
    k: u32,
    groups_n: u32,

    fn choose(p: contract.Matmul) ?Tile {
        const m = @min(p.m, p.tile_m, 32);
        const n = @min(p.n, p.tile_n, 32);
        const k = @min(p.k, p.tile_k, 32);
        if (m < 2 or n < 2 or k < 8) return null;
        return .{ .m = m, .n = n, .k = k, .groups_n = ceilDiv(p.n, n) };
    }
};

fn matvecSplits(p: contract.Matvec) u32 {
    // Intra-CTA split-K; no intermediate output or atomic addition. Clamp
    // tuning requests to useful work and the architectural CTA size.
    return @min(p.split_k, ceilDiv(p.k, warp_size), 32 / p.rows_per_wg);
}

const Plan = struct {
    launch: Launch,
    output: u32,
    blocks: u32,

    fn init(spec: CodegenSpec, options: Options) Error!Plan {
        _ = try options.version();
        const output = try spec.outputLen();
        var block: u32 = scalar_block;
        var blocks = ceilDiv(output, block);
        var mask: u8 = 0b0011;
        var shared: u32 = 0;
        switch (spec) {
            .matvec_quant => |p| {
                try checkCodec(p.codec_id);
                const splits = matvecSplits(p);
                block = p.rows_per_wg * splits * warp_size;
                blocks = ceilDiv(output, p.rows_per_wg);
                if (splits > 1) shared = block / warp_size * 4;
                mask = 0b0111;
            },
            .matmul_tiled => |p| {
                try checkCodec(p.codec_id);
                if (Tile.choose(p)) |t| {
                    block = t.m * t.n;
                    blocks = ceilDiv(p.m, t.m) * t.groups_n;
                    shared = 4 * (t.m + t.n) * t.k;
                } else {
                    block = warp_block;
                    blocks = ceilDiv(output, block / warp_size);
                }
                mask = 0b0111;
            },
            .grouped_matmul => |p| {
                try checkCodec(p.codec_id);
                block = warp_block;
                blocks = ceilDiv(output, block / warp_size);
                mask = if (p.weighted_reduce) 0b11111 else 0b01111;
            },
            .conv2d_direct, .conv_nd => mask = 0b0111,
            .fft => |p| {
                // One private FFT array per active thread. A warp-sized CTA
                // limits per-CTA local memory pressure for long transforms.
                block = warp_size;
                blocks = ceilDiv((try p.layout()).work_items, block);
            },
            .scatter_add => mask = 0b1111,
            .loop_region => |p| if (p.invariantCount() != 0) {
                mask = 0b0111;
            },
            .upsample_nd => {},
            .elementwise => |p| {
                // log/exp alone cannot lower pow for signed bases or the
                // full set of special cases in the shared operator.
                if (p.op == .binary and p.op.binary == .pow) return error.UnsupportedKernel;
                if (p.op != .unary) mask = 0b0111;
            },
            .reduce_norm => |p| {
                if (p.kind == .max_pool2d) return error.UnsupportedKernel;
                block = warp_block;
                blocks = ceilDiv(p.rows, block / warp_size);
            },
            .scan_linear => |p| {
                block = warp_block;
                blocks = ceilDiv(p.channels, block / warp_size);
                mask = 0b1111;
            },
            .orth_transform => |p| {
                block = warp_block;
                blocks = ceilDiv(p.rows, block / warp_size);
            },
            .sdpa_decode => |p| {
                if (p.kv_dtype != .f32) return error.UnsupportedCodec;
                if (p.head_dim > 1024 or p.valueWidth() > 1024) return error.InvalidShape;
                block = warp_size;
                blocks = p.q_heads;
                mask = if (p.runtime_visible or p.position_slot) 0b11111 else 0b01111;
            },
            .sdpa => |p| {
                block = warp_size;
                blocks = p.queries * p.q_heads * (if (p.pass == .partial) p.splits else @as(u32, 1));
                if (p.pass != .combine) mask = 0b1111;
            },
            .gather => mask = 0b1011,
            .tensor => |t| switch (t) {
                .copy, .u32_to_f32, .reduce_sum, .reduce_max => {},
                .decode => |p| try checkCodec(p.codec_id),
                .gather_rows => |p| {
                    try checkCodec(p.codec_id);
                    mask = 0b1011;
                },
                .gather_last, .cache_append => {
                    if (t == .cache_append and (t.cache_append.dtype != .f32 or t.cache_append.rows != 1)) return error.UnsupportedKernel;
                    mask = 0b1011;
                    blocks = ceilDiv(t.workItems(output), block);
                },
                .concat_last => mask = 0b0111,
            },
            .probe_bandwidth, .probe_fma => {},
        }
        var launch: Launch = .{
            .dispatch = .{ .groups = grid(blocks), .local = .{ block, 1, 1 } },
            .static_shared_bytes = shared,
        };
        for (0..5) |slot| {
            if ((mask & (@as(u8, 1) << @as(u3, @intCast(slot)))) == 0) continue;
            launch.slots[launch.slot_count] = @intCast(slot);
            launch.slot_count += 1;
        }
        const ep = try contract.epilogueBindings(spec.epilogue());
        for (0..ep.len) |i| {
            launch.slots[launch.slot_count] = @intCast(4 + i);
            launch.slot_count += 1;
        }
        return .{ .launch = launch, .output = output, .blocks = blocks };
    }
};

pub fn describeCodegen(spec: CodegenSpec, options: Options) Error!Launch {
    return (try Plan.init(spec, options)).launch;
}

pub fn dispatchCodegen(spec: CodegenSpec, options: Options) Error!Dispatch {
    return (try describeCodegen(spec, options)).dispatch;
}

pub fn dispatch(spec: KernelSpec, options: Options) Error!Dispatch {
    return dispatchCodegen(spec.codegen(), options);
}

pub fn emit(allocator: std.mem.Allocator, spec: KernelSpec, options: Options) EmitError![:0]u8 {
    return emitCodegen(allocator, spec.codegen(), options);
}

pub fn emitCodegen(allocator: std.mem.Allocator, spec: CodegenSpec, options: Options) EmitError![:0]u8 {
    const plan = try Plan.init(spec, options);
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.print(".version 8.{d}\n.target sm_{d}{d}\n.address_size 64\n\n", .{ try options.version(), options.sm_major, options.sm_minor });
    if (weights(spec)) |w| try emitWeight(&s, w);
    try s.print(".visible .entry {s}(\n", .{entry_point});
    for (plan.launch.parameterSlots(), 0..) |slot, i| try s.print("    .param .u64 .ptr .global .align 4 p{d}{s}\n", .{ slot, if (i + 1 == plan.launch.slot_count) "" else "," });
    try s.print(").reqntid {d}, 1, 1\n{{\n", .{plan.launch.dispatch.local[0]});
    // Each template owns r0..r27, f0..f14, p0..p7. Helpers reserve r28/r29
    // and f15 (shuffles), a (memory), and h (half conversion). r0 starts as
    // the flattened CTA index; r1 is the CTA thread index; r2 is the lane.
    try s.print(
        \\    .reg .b32 %r<30>;
        \\    .reg .b64 %buf<{d}>, %a, %wide, %smem;
        \\    .reg .b16 %h;
        \\    .reg .f32 %f<16>;
        \\    .reg .pred %p<8>;
        \\
    , .{4 + contract.ir.max_epilogue_ops});
    if (plan.launch.static_shared_bytes != 0) try s.print("    .shared .align 4 .b8 scratch[{d}];\n", .{plan.launch.static_shared_bytes});
    try emitPrivateRegisters(&s, spec);
    for (plan.launch.parameterSlots()) |slot| try s.print("    ld.param.u64 %buf{d}, [p{d}];\n", .{ slot, slot });
    try s.write(
        \\    mov.u32 %r0, %ctaid.x;
        \\    mov.u32 %r1, %tid.x;
        \\    mov.u32 %r2, %laneid;
        \\
    );
    if (plan.launch.dispatch.groups[1] > 1) try s.print(
        \\    mov.u32 %r3, %ctaid.y;
        \\    mad.lo.u32 %r0, %r3, {d}, %r0;
        \\    setp.ge.u32 %p0, %r0, {d};
        \\    @%p0 bra DONE;
        \\
    , .{ plan.launch.dispatch.groups[0], plan.blocks });
    switch (spec) {
        .matvec_quant => |p| try emitMatvec(&s, p),
        .matmul_tiled => |p| if (Tile.choose(p)) |t| try emitMatmul(&s, p, t) else try emitWarpMatmul(&s, p, plan.output),
        .grouped_matmul => |p| try emitGrouped(&s, p, plan.output),
        .elementwise => |p| try emitElementwise(&s, p),
        .conv2d_direct => |p| try emitConv(&s, p, plan.output),
        .conv_nd => |p| try emitConvNd(&s, p),
        .fft => |p| try emitFft(&s, p),
        .scatter_add => |p| try emitScatterAdd(&s, p, plan.output),
        .loop_region => |p| try emitLoopRegion(&s, p),
        .upsample_nd => |p| try emitUpsampleNd(&s, p),
        .reduce_norm => |p| try emitReduce(&s, p),
        .orth_transform => |p| try emitOrth(&s, p),
        .scan_linear => |p| try emitScan(&s, p),
        .sdpa_decode => |p| try emitAttention(&s, Attention.initDecode(p)),
        .sdpa => |p| if (p.pass == .combine) try emitCombine(&s, p) else try emitAttention(&s, Attention.init(p)),
        .gather => |p| try emitGather(&s, p.rows, p.width, plan.output),
        .tensor => |t| try emitTensor(&s, t, plan.output),
        .probe_bandwidth => |n| try emitCopy(&s, n, false),
        .probe_fma => |p| try emitFmaProbe(&s, p),
    }
    try s.write("DONE:\n    ret;\n}\n");
    return s.bytes.toOwnedSliceSentinel(allocator, 0);
}

const dag = contract.fused_dag;

pub fn dispatchDag(p: *const dag.Dag, options: Options) Error!Dispatch {
    _ = try options.version();
    _ = try p.layout();
    for (p.ops()) |inst| if (inst.op == .binary and inst.op.binary.op == .pow) return error.UnsupportedKernel;
    return .{ .groups = grid(ceilDiv(p.workItems(), scalar_block)), .local = .{ scalar_block, 1, 1 } };
}

pub fn emitDag(allocator: std.mem.Allocator, p: *const dag.Dag, options: Options) EmitError![:0]u8 {
    const launch = try dispatchDag(p, options);
    var body: Source = .{ .allocator = allocator };
    defer body.bytes.deinit(allocator);
    var e: DagPtx = .{ .s = &body };
    var walker: dag.Evaluate(DagPtx) = .{ .emitter = &e, .dag = p };
    var slot: usize = 0;
    while (slot < p.output_count) {
        const n = p.instructions[p.outputs[slot]].len;
        const done = slot;
        try body.print("    setp.ge.u32 %p0, %di0, {d};\n    @%p0 bra DAG_OUT_{d};\n", .{ n, done });
        walker.used = 0;
        while (slot < p.output_count and p.instructions[p.outputs[slot]].len == n) : (slot += 1) {
            const v = try walker.eval(p.outputs[slot], 0);
            try body.print("    mul.wide.u32 %a, %di0, 4;\n    add.u64 %a, %buf{d}, %a;\n    st.global.f32 [%a], %df{d};\n", .{ slot, v });
        }
        try body.print("DAG_OUT_{d}:\n", .{done});
    }
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.print(".version 8.{d}\n.target sm_{d}{d}\n.address_size 64\n.visible .entry {s}(\n", .{
        try options.version(), options.sm_major, options.sm_minor, entry_point,
    });
    for (0..p.binding_count) |i| try s.print("    .param .u64 .ptr .global .align 4 p{d}{s}\n", .{ i, if (i + 1 == p.binding_count) "" else "," });
    try s.print(
        \\).reqntid {d}, 1, 1
        \\{{
        \\    .reg .b32 %di<{d}>, %r<30>;
        \\    .reg .b64 %buf<{d}>, %a;
        \\    .reg .b16 %h;
        \\    .reg .f32 %df<{d}>, %f<16>;
        \\    .reg .pred %dp<{d}>, %p<8>;
        \\
    , .{ launch.local[0], e.next, p.binding_count, e.next, e.next });
    for (0..p.binding_count) |i| try s.print("    ld.param.u64 %buf{d}, [p{d}];\n", .{ i, i });
    try s.print("    mov.u32 %r0, %ctaid.x;\n    mov.u32 %r1, %tid.x;\n    mad.lo.u32 %di0, %r0, {d}, %r1;\n", .{launch.local[0]});
    try s.write(body.bytes.items);
    try s.write("    ret;\n}\n");
    return s.bytes.toOwnedSliceSentinel(allocator, 0);
}

const DagPtx = struct {
    pub const Index = u32;
    pub const Float = u32;
    pub const symbolic = true;
    const Loop = struct { index: Index, acc: Float, width: u32 };
    s: *Source,
    next: u32 = 1,

    fn temp(e: *DagPtx) u32 {
        defer e.next += 1;
        return e.next;
    }
    fn opcode(op: dag.IndexOp) []const u8 {
        return switch (op) {
            .add => "add",
            .sub => "sub",
            .mul => "mul.lo",
            .div => "div",
            .mod => "rem",
        };
    }
    pub fn index(e: *DagPtx, n: u32) !Index {
        const r = e.temp();
        try e.s.print("    mov.u32 %di{d}, {d};\n", .{ r, n });
        return r;
    }
    pub fn imm(e: *DagPtx, op: dag.IndexOp, x: Index, k: u32) !Index {
        const r = e.temp();
        try e.s.print("    {s}.u32 %di{d}, %di{d}, {d};\n", .{ opcode(op), r, x, k });
        return r;
    }
    pub fn ix(e: *DagPtx, op: dag.IndexOp, x: Index, y: Index) !Index {
        const r = e.temp();
        try e.s.print("    {s}.u32 %di{d}, %di{d}, %di{d};\n", .{ opcode(op), r, x, y });
        return r;
    }
    pub fn lt(e: *DagPtx, x: Index, k: u32) !u32 {
        const r = e.temp();
        try e.s.print("    setp.lt.u32 %dp{d}, %di{d}, {d};\n", .{ r, x, k });
        return r;
    }
    pub fn chooseIndex(e: *DagPtx, p: u32, yes: Index, no: Index) !Index {
        const r = e.temp();
        try e.s.print("    selp.u32 %di{d}, %di{d}, %di{d}, %dp{d};\n", .{ r, yes, no, p });
        return r;
    }
    pub fn chooseFloat(e: *DagPtx, p: u32, yes: Float, no: Float) !Float {
        const r = e.temp();
        try e.s.print("    selp.f32 %df{d}, %df{d}, %df{d}, %dp{d};\n", .{ r, yes, no, p });
        return r;
    }
    fn address(e: *DagPtx, slot: u8, i: Index, bytes: u32) !void {
        try e.s.print("    mul.wide.u32 %a, %di{d}, {d};\n    add.u64 %a, %buf{d}, %a;\n", .{ i, bytes, slot });
    }
    pub fn loadIndex(e: *DagPtx, slot: u8, i: Index) !Index {
        const r = e.temp();
        try e.address(slot, i, 4);
        try e.s.print("    ld.global.u32 %di{d}, [%a];\n", .{r});
        return r;
    }
    pub fn load(e: *DagPtx, slot: u8, ty: dag.LoadType, i: Index) !Float {
        const r = e.temp();
        try e.address(slot, i, if (ty == .f16 or ty == .bf16) 2 else 4);
        switch (ty) {
            .f32 => try e.s.print("    ld.global.f32 %df{d}, [%a];\n", .{r}),
            .f16 => try e.s.print("    ld.global.b16 %h, [%a];\n    cvt.f32.f16 %df{d}, %h;\n", .{r}),
            .bf16 => try e.s.print("    ld.global.u16 %r20, [%a];\n    shl.b32 %r20, %r20, 16;\n    mov.b32 %df{d}, %r20;\n", .{r}),
            .u32 => try e.s.print("    ld.global.u32 %r20, [%a];\n    cvt.rn.f32.u32 %df{d}, %r20;\n", .{r}),
        }
        return r;
    }
    pub fn literal(e: *DagPtx, x: f32) !Float {
        const r = e.temp();
        try e.s.print("    mov.f32 %df{d}, 0f{x:0>8};\n", .{ r, bits(x) });
        return r;
    }
    pub fn unaryOp(e: *DagPtx, op: contract.ir.UnaryKind, x: Float) !Float {
        if (op == .cast) return x;
        const r = e.temp();
        try e.s.print("    mov.f32 %f0, %df{d};\n", .{x});
        try unary(e.s, op);
        try e.s.print("    mov.f32 %df{d}, %f0;\n", .{r});
        return r;
    }
    pub fn binaryOp(e: *DagPtx, op: contract.ir.BinaryKind, x: Float, y: Float) !Float {
        const r = e.temp();
        try e.s.print("    {s}.f32 %df{d}, %df{d}, %df{d};\n", .{ switch (op) {
            .add => "add.rn",
            .sub => "sub.rn",
            .mul => "mul.rn",
            .div => "div.rn",
            .min => "min",
            .max => "max",
            .pow => return error.UnsupportedKernel,
        }, r, x, y });
        return r;
    }
    pub fn castOp(e: *DagPtx, ty: contract.ir.DType, x: Float) !Float {
        if (ty == .f32) return x;
        const r = e.temp();
        if (ty == .f16) {
            try e.s.print("    cvt.rn.f16.f32 %h, %df{d};\n    cvt.f32.f16 %df{d}, %h;\n", .{ x, r });
        } else {
            try e.s.print(
                \\    mov.b32 %r20, %df{d};
                \\    and.b32 %r21, %r20, 0x7fffffff;
                \\    setp.gt.u32 %p4, %r21, 0x7f800000;
                \\    bfe.u32 %r21, %r20, 16, 1;
                \\    @!%p4 add.u32 %r20, %r20, 0x7fff;
                \\    @!%p4 add.u32 %r20, %r20, %r21;
                \\    @%p4 or.b32 %r20, %r20, 0x00400000;
                \\    and.b32 %r20, %r20, 0xffff0000;
                \\    mov.b32 %df{d}, %r20;
                \\
            , .{ x, r });
        }
        return r;
    }
    pub fn where(e: *DagPtx, cond: Float, yes: Float, no: Float) !Float {
        const p = e.temp();
        try e.s.print("    setp.neu.f32 %dp{d}, %df{d}, 0f00000000;\n", .{ p, cond });
        return e.chooseFloat(p, yes, no);
    }
    pub fn loopBegin(e: *DagPtx, width: u32, initial: Float) !Loop {
        const i = try e.index(0);
        const acc = e.temp();
        try e.s.print("    mov.f32 %df{d}, %df{d};\nDAG_LOOP_{d}:\n", .{ acc, initial, i });
        return .{ .index = i, .acc = acc, .width = width };
    }
    pub fn loopEnd(e: *DagPtx, loop: Loop, value: Float) !void {
        try e.s.print("    mov.f32 %df{d}, %df{d};\n    add.u32 %di{d}, %di{d}, 1;\n", .{ loop.acc, value, loop.index, loop.index });
        const p = try e.lt(loop.index, loop.width);
        try e.s.print("    @%dp{d} bra DAG_LOOP_{d};\n", .{ p, loop.index });
    }
};

pub fn dispatchLbf11Pack(spec: contract.Lbf11Pack, options: Options) Error!Dispatch {
    _ = try options.version();
    return .{ .groups = grid(ceilDiv(try spec.blocks(), scalar_block)), .local = .{ scalar_block, 1, 1 } };
}

/// Positional arguments are the output records and raw BF16 input (slots 0,1).
pub fn emitLbf11Pack(allocator: std.mem.Allocator, spec: contract.Lbf11Pack, options: Options) EmitError![:0]u8 {
    _ = try dispatchLbf11Pack(spec, options);
    var s: Source = .{ .allocator = allocator };
    defer s.bytes.deinit(allocator);
    try s.print(
        \\.version 8.{d}
        \\.target sm_{d}{d}
        \\.address_size 64
        \\.visible .entry zord_kernel(
        \\    .param .u64 .ptr .global .align 4 p0,
        \\    .param .u64 .ptr .global .align 4 p1
        \\).reqntid {d}, 1, 1
        \\{{
        \\    .reg .b64 %in, %out, %a;
        \\    .reg .b32 %r<16>;
        \\    .reg .pred %p<3>;
        \\    mov.u32 %r0, %ctaid.x;
        \\    mov.u32 %r1, %tid.x;
        \\    mad.lo.u32 %r0, %r0, {d}, %r1;
        \\    setp.ge.u32 %p0, %r0, {d};
        \\    @%p0 bra DONE;
        \\    ld.param.u64 %out, [p0];
        \\    ld.param.u64 %in, [p1];
        \\    mad.wide.u32 %out, %r0, 68, %out;
        \\    mad.wide.u32 %in, %r0, 64, %in;
        \\
    , .{ try options.version(), options.sm_major, options.sm_minor, scalar_block, scalar_block, try spec.blocks() });
    try s.write(
        \\    mov.u32 %r1, 0;
        \\    mov.u32 %r2, 255;
        \\    mov.u32 %r3, 0;
        \\BOUNDS:
        \\    mad.wide.u32 %a, %r1, 2, %in;
        \\    ld.global.u16 %r4, [%a];
        \\    bfe.u32 %r4, %r4, 7, 8;
        \\    min.u32 %r2, %r2, %r4;
        \\    max.u32 %r3, %r3, %r4;
        \\    add.u32 %r1, %r1, 1;
        \\    setp.lt.u32 %p0, %r1, 32;
        \\    @%p0 bra BOUNDS;
        \\    min.u32 %r5, %r2, 249;
        \\    mov.u32 %r6, 32;
        \\    sub.u32 %r3, %r3, %r2;
        \\    setp.le.u32 %p0, %r3, 6;
        \\    @%p0 bra SIZE;
        \\    mov.u32 %r1, 0;
        \\    mov.u32 %r6, 0;
        \\WINDOWS:
        \\    mad.wide.u32 %a, %r1, 2, %in;
        \\    ld.global.u16 %r7, [%a];
        \\    bfe.u32 %r7, %r7, 7, 8;
        \\    max.u32 %r7, %r7, 6;
        \\    sub.u32 %r7, %r7, 6;
        \\    max.u32 %r7, %r7, %r2;
        \\    mov.u32 %r8, 0;
        \\    mov.u32 %r9, 0;
        \\SCORE:
        \\    mad.wide.u32 %a, %r8, 2, %in;
        \\    ld.global.u16 %r4, [%a];
        \\    bfe.u32 %r4, %r4, 7, 8;
        \\    sub.u32 %r4, %r4, %r7;
        \\    setp.le.u32 %p0, %r4, 6;
        \\    @%p0 add.u32 %r9, %r9, 1;
        \\    add.u32 %r8, %r8, 1;
        \\    setp.lt.u32 %p0, %r8, 32;
        \\    @%p0 bra SCORE;
        \\    setp.gt.u32 %p0, %r9, %r6;
        \\    setp.eq.u32 %p1, %r9, %r6;
        \\    setp.lt.and.u32 %p2, %r7, %r5, %p1;
        \\    or.pred %p0, %p0, %p2;
        \\    @%p0 mov.u32 %r5, %r7;
        \\    @%p0 mov.u32 %r6, %r9;
        \\    add.u32 %r1, %r1, 1;
        \\    setp.lt.u32 %p0, %r1, 32;
        \\    @%p0 bra WINDOWS;
        \\SIZE:
        \\    sub.u32 %r6, 77, %r6;
        \\    min.u32 %r0, %r6, 64;
        \\    st.global.u32 [%out], %r0;
        \\    add.u64 %out, %out, 4;
        \\    mov.u32 %r1, 0;
        \\    setp.ge.u32 %p0, %r6, 64;
        \\    @%p0 bra RAW;
        \\    st.global.u8 [%out+12], %r5;
        \\    mov.u32 %r8, 45;
        \\    mov.u32 %r10, 0;
        \\    mov.u32 %r11, 0;
        \\    mov.u32 %r12, 0;
        \\PACK:
        \\    mad.wide.u32 %a, %r1, 2, %in;
        \\    ld.global.u16 %r4, [%a];
        \\    bfe.u32 %r7, %r4, 7, 8;
        \\    sub.u32 %r6, %r7, %r5;
        \\    setp.gt.u32 %p0, %r6, 6;
        \\    @%p0 mad.wide.u32 %a, %r8, 1, %out;
        \\    @%p0 st.global.u8 [%a], %r7;
        \\    @%p0 add.u32 %r8, %r8, 1;
        \\    @%p0 mov.u32 %r6, 7;
        \\    bfe.u32 %r13, %r6, 0, 1;
        \\    bfe.u32 %r14, %r6, 1, 1;
        \\    bfe.u32 %r15, %r6, 2, 1;
        \\    shl.b32 %r13, %r13, %r1;
        \\    shl.b32 %r14, %r14, %r1;
        \\    shl.b32 %r15, %r15, %r1;
        \\    or.b32 %r10, %r10, %r13;
        \\    or.b32 %r11, %r11, %r14;
        \\    or.b32 %r12, %r12, %r15;
        \\    shr.u32 %r7, %r4, 8;
        \\    and.b32 %r7, %r7, 128;
        \\    and.b32 %r4, %r4, 127;
        \\    or.b32 %r4, %r4, %r7;
        \\    mad.wide.u32 %a, %r1, 1, %out;
        \\    st.global.u8 [%a+13], %r4;
        \\    add.u32 %r1, %r1, 1;
        \\    setp.lt.u32 %p0, %r1, 32;
        \\    @%p0 bra PACK;
        \\    st.global.u32 [%out], %r10;
        \\    st.global.u32 [%out+4], %r11;
        \\    st.global.u32 [%out+8], %r12;
        \\    bra DONE;
        \\RAW:
        \\    mad.wide.u32 %a, %r1, 4, %in;
        \\    ld.global.u32 %r4, [%a];
        \\    mad.wide.u32 %a, %r1, 4, %out;
        \\    st.global.u32 [%a], %r4;
        \\    add.u32 %r1, %r1, 1;
        \\    setp.lt.u32 %p0, %r1, 16;
        \\    @%p0 bra RAW;
        \\DONE:
        \\    ret;
        \\}
        \\
    );
    return s.bytes.toOwnedSliceSentinel(allocator, 0);
}

const Source = struct {
    allocator: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,

    fn write(s: *Source, text: []const u8) std.mem.Allocator.Error!void {
        try s.bytes.appendSlice(s.allocator, text);
    }

    fn print(s: *Source, comptime fmt: []const u8, args: anytype) std.mem.Allocator.Error!void {
        try s.bytes.print(s.allocator, fmt, args);
    }

    fn scalarIndex(s: *Source, count: u32) !void {
        return s.threadIndex(scalar_block, count);
    }

    fn threadIndex(s: *Source, block: u32, count: u32) !void {
        return s.print(
            \\    mad.lo.u32 %r0, %r0, {d}, %r1;
            \\    setp.ge.u32 %p0, %r0, {d};
            \\    @%p0 bra DONE;
            \\
        , .{ block, count });
    }

    fn warpIndex(s: *Source, count: u32) !void {
        return s.print(
            \\    shr.u32 %r3, %r1, 5;
            \\    mad.lo.u32 %r0, %r0, {d}, %r3;
            \\    setp.ge.u32 %p0, %r0, {d};
            \\    @%p0 bra DONE;
            \\
        , .{ warp_block / warp_size, count });
    }

    fn load(s: *Source, comptime ty: []const u8, dst: []const u8, slot: u8, idx: []const u8) !void {
        try s.print("    mad.wide.u32 %a, {s}, 4, %buf{d};\n    ld.global.{s} {s}, [%a];\n", .{ idx, slot, ty, dst });
    }

    fn store(s: *Source, comptime ty: []const u8, value: []const u8, idx: []const u8) !void {
        try s.print("    mad.wide.u32 %a, {s}, 4, %buf0;\n    st.global.{s} [%a], {s};\n", .{ idx, ty, value });
    }

    fn literal(s: *Source, dst: []const u8, value: f32) !void {
        try s.print("    mov.f32 {s}, 0f{x:0>8};\n", .{ dst, bits(value) });
    }

    fn shuffle(s: *Source, dst: []const u8, src: []const u8, stride: u32) !void {
        try s.print(
            \\    mov.b32 %r28, {s};
            \\    shfl.sync.bfly.b32 %r29, %r28, {d}, 31, 0xffffffff;
            \\    mov.b32 {s}, %r29;
            \\
        , .{ src, stride, dst });
    }

    fn warpFold(s: *Source, reg: []const u8, comptime op: []const u8) !void {
        for ([_]u32{ 16, 8, 4, 2, 1 }) |stride| {
            try s.shuffle("%f15", reg, stride);
            try s.print("    " ++ op ++ ".f32 {s}, {s}, %f15;\n", .{ reg, reg });
        }
    }

    fn weight(s: *Source, dst: []const u8, slot: u8, row: []const u8, col: []const u8) !void {
        try s.print(
            \\    {{
            \\        .param .b64 wp;
            \\        .param .b32 wr, wc, wv;
            \\        st.param.b64 [wp], %buf{d};
            \\        st.param.b32 [wr], {s};
            \\        st.param.b32 [wc], {s};
            \\        call (wv), zord_weight, (wp, wr, wc);
            \\        ld.param.f32 {s}, [wv];
            \\    }}
            \\
        , .{ slot, row, col, dst });
    }
};

fn bits(x: f32) u32 {
    return @bitCast(x);
}

const WeightSpec = struct { codec: contract.CodecId, k: u32, n: u32 };

fn weights(spec: CodegenSpec) ?WeightSpec {
    return switch (spec) {
        .matvec_quant => |p| .{ .codec = p.codec_id, .k = p.k, .n = p.n },
        .matmul_tiled => |p| .{ .codec = p.codec_id, .k = p.k, .n = p.n },
        .grouped_matmul => |p| .{ .codec = p.codec_id, .k = p.k, .n = p.n },
        .sdpa_decode => |p| .{ .codec = .f32, .k = p.head_dim, .n = 0 },
        .sdpa => |p| if (p.pass == .combine) null else .{ .codec = p.kv_codec, .k = p.head_dim, .n = 0 },
        .gather => |p| .{ .codec = .f32, .k = p.width, .n = p.rows },
        .tensor => |t| switch (t) {
            .decode => |p| .{ .codec = p.codec_id, .k = p.width, .n = p.rows },
            .gather_rows => |p| .{ .codec = p.codec_id, .k = p.width, .n = p.rows },
            else => null,
        },
        else => null,
    };
}

fn checkCodec(codec: contract.CodecId) Error!void {
    switch (codec) {
        .f32, .f16, .bf16, .lbf11, .gguf_q4_k, .gguf_q4_0, .gguf_q8_0, .fp8_e4m3, .fp8_e5m2, .nvfp4_e2m1, .ternary_i2_s => {},
        else => if (quant.exl3Rate(codec) == null) return error.UnsupportedCodec,
    }
}

fn emitWeight(s: *Source, w: WeightSpec) !void {
    try s.write(
        \\.func (.param .b32 result) zord_weight(.param .b64 ptr, .param .b32 row, .param .b32 col)
        \\{
        \\    .reg .b64 %base, %a;
        \\    .reg .b32 %r<16>;
        \\    .reg .f32 %f<5>;
        \\    .reg .b16 %h;
        \\    .reg .pred %p<3>;
        \\    ld.param.u64 %base, [ptr];
        \\    ld.param.u32 %r0, [row];
        \\    ld.param.u32 %r1, [col];
        \\
    );
    if (quant.exl3Rate(w.codec)) |rate| {
        try emitTrellis(s, w, rate);
    } else switch (w.codec) {
        .lbf11 => try emitLbf11Weight(s, w.k),
        .f32, .f16, .bf16 => {
            try s.print(
                \\    mad.lo.u32 %r2, %r0, {d}, %r1;
                \\    mad.wide.u32 %a, %r2, {d}, %base;
                \\
            , .{ w.k, if (w.codec == .f32) @as(u32, 4) else 2 });
            try s.write(switch (w.codec) {
                .f32 => "    ld.global.f32 %f0, [%a];\n",
                .f16 => "    ld.global.b16 %h, [%a];\n    cvt.f32.f16 %f0, %h;\n",
                .bf16 => "    ld.global.u16 %r2, [%a];\n    shl.b32 %r2, %r2, 16;\n    mov.b32 %f0, %r2;\n",
                else => unreachable,
            });
        },
        else => {
            const geom = try contract.geometry(w.codec);
            const row_bytes = geom.rowBytes(w.k) catch return error.InvalidShape;
            try s.print(
                \\    div.u32 %r2, %r1, {d};
                \\    mul.lo.u32 %r2, %r2, {d};
                \\    mad.lo.u32 %r2, %r0, {d}, %r2;
                \\    rem.u32 %r3, %r1, {d};
                \\    mad.wide.u32 %base, %r2, 1, %base;
                \\
            , .{ geom.block_elems, geom.block_bytes, row_bytes, geom.block_elems });
            switch (w.codec) {
                .gguf_q4_0 => try s.write(
                    \\    and.b32 %r4, %r3, 15;
                    \\    mad.wide.u32 %a, %r4, 1, %base;
                    \\    ld.global.u8 %r4, [%a+2];
                    \\    shr.u32 %r5, %r3, 4;
                    \\    shl.b32 %r5, %r5, 2;
                    \\    bfe.u32 %r4, %r4, %r5, 4;
                    \\    sub.s32 %r4, %r4, 8;
                    \\    cvt.rn.f32.s32 %f1, %r4;
                    \\    ld.global.b16 %h, [%base];
                    \\    cvt.f32.f16 %f0, %h;
                    \\    mul.f32 %f0, %f0, %f1;
                    \\
                ),
                .gguf_q8_0 => try s.write(
                    \\    mad.wide.u32 %a, %r3, 1, %base;
                    \\    ld.global.s8 %r4, [%a+2];
                    \\    cvt.rn.f32.s32 %f1, %r4;
                    \\    ld.global.b16 %h, [%base];
                    \\    cvt.f32.f16 %f0, %h;
                    \\    mul.f32 %f0, %f0, %f1;
                    \\
                ),
                .gguf_q4_k => try s.write(q4k_source),
                .fp8_e4m3, .nvfp4_e2m1 => {
                    try s.write(e4m3_source);
                    if (w.codec == .nvfp4_e2m1) try s.write(nvfp4_source);
                },
                .fp8_e5m2 => try s.write(
                    \\    ld.global.u8 %r4, [%base];
                    \\    shl.b32 %r4, %r4, 8;
                    \\    cvt.u16.u32 %h, %r4;
                    \\    cvt.f32.f16 %f0, %h;
                    \\
                ),
                .ternary_i2_s => try s.write(
                    \\    and.b32 %r4, %r3, 31;
                    \\    mad.wide.u32 %a, %r4, 1, %base;
                    \\    ld.global.u8 %r4, [%a];
                    \\    shr.u32 %r5, %r3, 5;
                    \\    shl.b32 %r5, %r5, 1;
                    \\    sub.u32 %r5, 6, %r5;
                    \\    bfe.u32 %r4, %r4, %r5, 2;
                    \\    setp.eq.u32 %p0, %r4, 3;
                    \\    sub.s32 %r4, %r4, 1;
                    \\    cvt.rn.f32.s32 %f0, %r4;
                    \\    @%p0 mov.f32 %f0, 0f7fc00000;
                    \\
                ),
                else => unreachable,
            }
        },
    }
    try s.write("    st.param.f32 [result], %f0;\n    ret;\n}\n\n");
}

fn emitLbf11Weight(s: *Source, k: u32) !void {
    try s.print(
        \\    shr.u32 %r2, %r1, 5;
        \\    mad.lo.u32 %r2, %r0, {d}, %r2;
        \\    mad.wide.u32 %a, %r2, 4, %base;
        \\    ld.global.u32 %r4, [%a];
        \\    ld.global.u32 %r5, [%a+4];
        \\    sub.u32 %r5, %r5, %r4;
        \\    and.b32 %r3, %r1, 31;
        \\    setp.eq.u32 %p0, %r5, 64;
        \\    @%p0 bra LBF_RAW;
        \\
    , .{k / 32});
    try s.write(
        \\    and.b32 %r6, %r4, 3;
        \\    shl.b32 %r6, %r6, 3;
        \\    and.b32 %r5, %r4, 0xfffffffc;
        \\    mad.wide.u32 %a, %r5, 1, %base;
        \\    ld.global.u32 %r7, [%a];
        \\    ld.global.u32 %r8, [%a+4];
        \\    ld.global.u32 %r9, [%a+8];
        \\    ld.global.u32 %r10, [%a+12];
        \\    shf.r.wrap.b32 %r7, %r7, %r8, %r6;
        \\    shf.r.wrap.b32 %r8, %r8, %r9, %r6;
        \\    shf.r.wrap.b32 %r9, %r9, %r10, %r6;
        \\    bfe.u32 %r10, %r7, %r3, 1;
        \\    bfe.u32 %r11, %r8, %r3, 1;
        \\    bfe.u32 %r12, %r9, %r3, 1;
        \\    mad.lo.u32 %r10, %r11, 2, %r10;
        \\    mad.lo.u32 %r10, %r12, 4, %r10;
        \\    mad.wide.u32 %a, %r4, 1, %base;
        \\    setp.eq.u32 %p1, %r10, 7;
        \\    @!%p1 ld.global.u8 %r11, [%a+12];
        \\    @!%p1 add.u32 %r10, %r10, %r11;
        \\    @%p1 and.b32 %r11, %r7, %r8;
        \\    @%p1 and.b32 %r11, %r11, %r9;
        \\    @%p1 bfe.u32 %r11, %r11, 0, %r3;
        \\    @%p1 popc.b32 %r11, %r11;
        \\    @%p1 add.u64 %a, %a, 45;
        \\    @%p1 cvt.u64.u32 %base, %r11;
        \\    @%p1 add.u64 %a, %a, %base;
        \\    @%p1 ld.global.u8 %r10, [%a];
        \\    @%p1 sub.u64 %a, %a, %base;
        \\    @%p1 sub.u64 %a, %a, 45;
        \\    cvt.u64.u32 %base, %r3;
        \\    add.u64 %a, %a, %base;
        \\    ld.global.u8 %r11, [%a+13];
        \\    and.b32 %r12, %r11, 128;
        \\    and.b32 %r11, %r11, 127;
        \\    shl.b32 %r12, %r12, 24;
        \\    shl.b32 %r11, %r11, 16;
        \\    shl.b32 %r10, %r10, 23;
        \\    or.b32 %r10, %r10, %r11;
        \\    or.b32 %r10, %r10, %r12;
        \\    bra LBF_END;
        \\LBF_RAW:
        \\    mad.lo.u32 %r4, %r3, 2, %r4;
        \\    mad.wide.u32 %a, %r4, 1, %base;
        \\    ld.global.u8 %r10, [%a];
        \\    ld.global.u8 %r11, [%a+1];
        \\    shl.b32 %r10, %r10, 16;
        \\    shl.b32 %r11, %r11, 24;
        \\    or.b32 %r10, %r10, %r11;
        \\LBF_END:
        \\    mov.b32 %f0, %r10;
        \\
    );
}

// Four scale/min pairs use low six bits; four more take their low nibbles
// from the tail bytes and their high bits from the corresponding first pair.
const q4k_source =
    \\    shr.u32 %r4, %r3, 5;
    \\    and.b32 %r5, %r4, 3;
    \\    mad.wide.u32 %a, %r5, 1, %base;
    \\    ld.global.u8 %r6, [%a+4];
    \\    ld.global.u8 %r7, [%a+8];
    \\    setp.lt.u32 %p0, %r4, 4;
    \\    @%p0 bra Q4K_FIRST;
    \\    ld.global.u8 %r8, [%a+12];
    \\    bfe.u32 %r6, %r6, 6, 2;
    \\    bfe.u32 %r7, %r7, 6, 2;
    \\    and.b32 %r9, %r8, 15;
    \\    shr.u32 %r8, %r8, 4;
    \\    mad.lo.u32 %r6, %r6, 16, %r9;
    \\    mad.lo.u32 %r7, %r7, 16, %r8;
    \\    bra Q4K_PAYLOAD;
    \\Q4K_FIRST:
    \\    and.b32 %r6, %r6, 63;
    \\    and.b32 %r7, %r7, 63;
    \\Q4K_PAYLOAD:
    \\    and.b32 %r5, %r3, 31;
    \\    and.b32 %r8, %r3, 192;
    \\    shr.u32 %r8, %r8, 1;
    \\    add.u32 %r8, %r8, %r5;
    \\    mad.wide.u32 %a, %r8, 1, %base;
    \\    ld.global.u8 %r9, [%a+16];
    \\    and.b32 %r5, %r4, 1;
    \\    shl.b32 %r5, %r5, 2;
    \\    bfe.u32 %r9, %r9, %r5, 4;
    \\    ld.global.b16 %h, [%base];
    \\    cvt.f32.f16 %f1, %h;
    \\    ld.global.b16 %h, [%base+2];
    \\    cvt.f32.f16 %f2, %h;
    \\    cvt.rn.f32.u32 %f3, %r6;
    \\    cvt.rn.f32.u32 %f4, %r7;
    \\    cvt.rn.f32.u32 %f0, %r9;
    \\    mul.f32 %f1, %f1, %f3;
    \\    mul.f32 %f2, %f2, %f4;
    \\    mul.rn.f32 %f0, %f0, %f1;
    \\    sub.rn.f32 %f0, %f0, %f2;
    \\
;

const e4m3_source =
    \\    ld.global.u8 %r4, [%base];
    \\    bfe.u32 %r5, %r4, 3, 4;
    \\    and.b32 %r6, %r4, 7;
    \\    setp.eq.u32 %p0, %r5, 0;
    \\    add.u32 %r7, %r5, 120;
    \\    shl.b32 %r7, %r7, 23;
    \\    mad.lo.u32 %r7, %r6, 1048576, %r7;
    \\    cvt.rn.f32.u32 %f1, %r6;
    \\    mul.f32 %f1, %f1, 0f3b000000;
    \\    @%p0 mov.b32 %r7, %f1;
    \\    and.b32 %r8, %r4, 127;
    \\    setp.eq.u32 %p0, %r8, 127;
    \\    @%p0 mov.b32 %r7, 0x7fc00000;
    \\    and.b32 %r8, %r4, 128;
    \\    shl.b32 %r8, %r8, 24;
    \\    or.b32 %r7, %r7, %r8;
    \\    mov.b32 %f0, %r7;
    \\
;

const nvfp4_source =
    \\    shr.u32 %r4, %r3, 1;
    \\    mad.wide.u32 %a, %r4, 1, %base;
    \\    ld.global.u8 %r4, [%a+1];
    \\    and.b32 %r5, %r3, 1;
    \\    shl.b32 %r5, %r5, 2;
    \\    bfe.u32 %r4, %r4, %r5, 4;
    \\    and.b32 %r5, %r4, 7;
    \\    cvt.rn.f32.u32 %f1, %r5;
    \\    mul.f32 %f1, %f1, 0f3f000000;
    \\    bfe.u32 %r6, %r5, 1, 1;
    \\    and.b32 %r7, %r5, 1;
    \\    add.u32 %r7, %r7, 2;
    \\    shl.b32 %r7, %r7, %r6;
    \\    setp.ge.u32 %p0, %r5, 4;
    \\    @%p0 cvt.rn.f32.u32 %f1, %r7;
    \\    // Attach signs after multiplication, including zero and reserved scale.
    \\    and.b32 %r4, %r4, 8;
    \\    shl.b32 %r4, %r4, 28;
    \\    xor.b32 %r8, %r8, %r4;
    \\    abs.f32 %f0, %f0;
    \\    mul.f32 %f0, %f0, %f1;
    \\    mov.b32 %r7, %f0;
    \\    and.b32 %r7, %r7, 0x7fffffff;
    \\    or.b32 %r7, %r7, %r8;
    \\    mov.b32 %f0, %r7;
    \\
;

fn emitTrellis(s: *Source, w: WeightSpec, rate: u32) !void {
    // Tiles are [expert,K/16,N/16], stored as 32-bit little-endian words.
    // The logical row already includes expert*N. Invert lane/element placement
    // to recover the sixteen-bit circular state, then apply mul1 and half-round.
    try s.print(
        \\    shr.u32 %r2, %r0, 4;
        \\    div.u32 %r3, %r2, {d};
        \\    rem.u32 %r2, %r2, {d};
        \\    shr.u32 %r4, %r1, 4;
        \\    mad.lo.u32 %r3, %r3, {d}, %r4;
        \\    mad.lo.u32 %r3, %r3, {d}, %r2;
        \\    mad.wide.u32 %base, %r3, {d}, %base;
        \\    and.b32 %r4, %r0, 7;
        \\    bfe.u32 %r5, %r1, 1, 2;
        \\    mad.lo.u32 %r4, %r4, 4, %r5;
        \\    and.b32 %r5, %r0, 8;
        \\    shr.u32 %r5, %r5, 1;
        \\    and.b32 %r6, %r1, 8;
        \\    shr.u32 %r6, %r6, 2;
        \\    or.b32 %r5, %r5, %r6;
        \\    and.b32 %r6, %r1, 1;
        \\    or.b32 %r5, %r5, %r6;
        \\    add.u32 %r5, %r5, 1;
        \\    mul.lo.u32 %r5, %r5, {d};
        \\    shr.u32 %r5, %r5, 1;
        \\    mad.lo.u32 %r5, %r4, {d}, %r5;
        \\    add.u32 %r5, %r5, {d};
        \\    rem.u32 %r5, %r5, {d};
        \\    shr.u32 %r6, %r5, 5;
        \\    and.b32 %r7, %r5, 31;
        \\    mad.wide.u32 %a, %r6, 4, %base;
        \\    ld.global.b32 %r8, [%a];
        \\    shl.b32 %r8, %r8, %r7;
        \\    shr.u32 %r8, %r8, 16;
        \\    setp.le.u32 %p0, %r7, 16;
        \\    @%p0 bra TRELLIS_MIX;
        \\    add.u32 %r6, %r6, 1;
        \\    rem.u32 %r6, %r6, {d};
        \\    mad.wide.u32 %a, %r6, 4, %base;
        \\    ld.global.b32 %r9, [%a];
        \\    sub.u32 %r7, 48, %r7;
        \\    shr.u32 %r9, %r9, %r7;
        \\    or.b32 %r8, %r8, %r9;
        \\TRELLIS_MIX:
        \\    mul.lo.u32 %r8, %r8, 0x83dcd12d;
        \\    and.b32 %r9, %r8, 0x00ff00ff;
        \\    shr.u32 %r8, %r8, 8;
        \\    and.b32 %r8, %r8, 0x00ff00ff;
        \\    add.u32 %r8, %r8, %r9;
        \\    and.b32 %r9, %r8, 65535;
        \\    shr.u32 %r8, %r8, 16;
        \\    add.u32 %r8, %r8, %r9;
        \\    add.u32 %r8, %r8, 1024;
        \\    mad.lo.s32 %r8, %r8, 1774, -2721792;
        \\    cvt.rn.f32.s32 %f0, %r8;
        \\    mul.f32 %f0, %f0, 0f36800000;
        \\    cvt.rn.f16.f32 %h, %f0;
        \\    cvt.f32.f16 %f0, %h;
        \\
    , .{ w.n / 16, w.n / 16, w.k / 16, w.n / 16, 16 * rate, rate, 4 * rate, 128 * rate - 16, 128 * rate, 4 * rate });
}

/// Strided lane projection: r4=weight row, r5=X base, r6=first K,
/// f0=sum. A saturating increment avoids wrapping valid large u32 shapes.
fn dot(s: *Source, k: u32, stride: u32) !void {
    try s.print(
        \\    mov.f32 %f0, 0f00000000;
        \\DOT_K:
        \\    setp.ge.u32 %p0, %r6, {d};
        \\    @%p0 bra DOT_DONE;
        \\    add.u32 %r7, %r5, %r6;
        \\
    , .{k});
    try s.load("f32", "%f1", 1, "%r7");
    try s.weight("%f2", 2, "%r4", "%r6");
    try s.print(
        \\    fma.rn.f32 %f0, %f1, %f2, %f0;
        \\    sub.u32 %r8, {d}, %r6;
        \\    min.u32 %r8, %r8, {d};
        \\    add.u32 %r6, %r6, %r8;
        \\    bra DOT_K;
        \\DOT_DONE:
        \\
    , .{ k, stride });
    try s.warpFold("%f0", "add.rn");
}

fn emitMatvec(s: *Source, p: contract.Matvec) !void {
    const splits = matvecSplits(p);
    try s.print(
        \\    shr.u32 %r9, %r1, 5;
        \\    div.u32 %r10, %r9, {d};
        \\    cvt.u64.u32 %wide, %r10;
        \\    mad.wide.u32 %wide, %r0, {d}, %wide;
        \\    cvt.u32.u64 %r0, %wide;
        \\    setp.ge.u64 %p7, %wide, {d};
        \\    mov.f32 %f0, 0f00000000;
        \\    @%p7 bra MV_PARTIAL;
        \\    mov.u32 %r4, %r0;
        \\    mov.u32 %r5, 0;
        \\    rem.u32 %r11, %r9, {d};
        \\    mad.lo.u32 %r6, %r11, 32, %r2;
        \\
    , .{ splits, p.rows_per_wg, p.n, splits });
    try dot(s, p.k, splits * warp_size);
    try s.write("MV_PARTIAL:\n    setp.eq.u32 %p1, %r2, 0;\n");
    if (splits > 1) {
        try s.print(
            \\    mov.u64 %smem, scratch;
            \\    mad.wide.u32 %a, %r9, 4, %smem;
            \\    @%p1 st.shared.f32 [%a], %f0;
            \\    bar.sync 0;
            \\    @!%p1 bra DONE;
            \\    @%p7 bra DONE;
            \\    rem.u32 %r11, %r9, {d};
            \\    setp.ne.u32 %p1, %r11, 0;
            \\    @%p1 bra DONE;
            \\    add.u32 %r10, %r9, 1;
            \\    add.u32 %r11, %r9, {d};
            \\MV_MERGE:
            \\    mad.wide.u32 %a, %r10, 4, %smem;
            \\    ld.shared.f32 %f1, [%a];
            \\    add.rn.f32 %f0, %f0, %f1;
            \\    add.u32 %r10, %r10, 1;
            \\    setp.lt.u32 %p0, %r10, %r11;
            \\    @%p0 bra MV_MERGE;
            \\
        , .{ splits, splits });
    } else try s.write("    @!%p1 bra DONE;\n    @%p7 bra DONE;\n");
    try finish(s, p.epilogue, "%r0");
}

fn emitWarpMatmul(s: *Source, p: contract.Matmul, count: u32) !void {
    try s.warpIndex(count);
    try s.print(
        \\    rem.u32 %r4, %r0, {d};
        \\    div.u32 %r5, %r0, {d};
        \\    mul.lo.u32 %r5, %r5, {d};
        \\    mov.u32 %r6, %r2;
        \\
    , .{ p.n, p.n, p.k });
    try dot(s, p.k, warp_size);
    try s.write("    setp.ne.u32 %p0, %r2, 0;\n    @%p0 bra DONE;\n");
    try finish(s, p.epilogue, "%r4");
}

fn emitGrouped(s: *Source, p: contract.GroupedMatmul, count: u32) !void {
    try s.warpIndex(count);
    try s.print(
        \\    rem.u32 %r10, %r0, {d};
        \\    div.u32 %r11, %r0, {d};
        \\
    , .{ p.n, p.n });
    if (p.weighted_reduce) try s.print(
        \\    mul.lo.u32 %r5, %r11, {d};
        \\    mul.lo.u32 %r11, %r11, {d};
        \\    add.u32 %r12, %r11, {d};
        \\
    , .{ p.k, p.top_k, p.top_k }) else try s.print(
        \\    div.u32 %r5, %r11, {d};
        \\    mul.lo.u32 %r5, %r5, {d};
        \\    add.u32 %r12, %r11, 1;
        \\
    , .{ p.top_k, p.k });
    try s.write("    mov.f32 %f3, 0f00000000;\nROUTE:\n");
    try s.load("u32", "%r13", 3, "%r11");
    try s.print(
        \\    setp.ge.u32 %p0, %r13, {d};
        \\    @%p0 bra ROUTE_NEXT;
        \\    mad.lo.u32 %r4, %r13, {d}, %r10;
        \\    mov.u32 %r6, %r2;
        \\
    , .{ p.experts, p.n });
    try dot(s, p.k, warp_size);
    if (p.weighted_reduce) {
        try s.load("f32", "%f4", 4, "%r11");
        try s.write("    fma.rn.f32 %f3, %f0, %f4, %f3;\n");
    } else try s.write("    mov.f32 %f3, %f0;\n");
    try s.write(
        \\ROUTE_NEXT:
        \\    add.u32 %r11, %r11, 1;
        \\    setp.lt.u32 %p0, %r11, %r12;
        \\    @%p0 bra ROUTE;
        \\    setp.ne.u32 %p0, %r2, 0;
        \\    @%p0 bra DONE;
        \\
    );
    try s.store("f32", "%f3", "%r0");
}

fn emitMatmul(s: *Source, p: contract.Matmul, t: Tile) !void {
    const x_size = t.m * t.k;
    const w_size = t.n * t.k;
    const lanes = t.m * t.n;
    // CTA fills two shared slabs; W is transposed so that adjacent outputs
    // access adjacent shared weights. No thread exits before the last barrier.
    try s.print(
        \\    div.u32 %r3, %r0, {d};
        \\    rem.u32 %r4, %r0, {d};
        \\    mul.lo.u32 %r3, %r3, {d};
        \\    mul.lo.u32 %r4, %r4, {d};
        \\    sub.u32 %r5, {d}, %r3;
        \\    sub.u32 %r6, {d}, %r4;
        \\    div.u32 %r15, %r1, {d};
        \\    rem.u32 %r16, %r1, {d};
        \\    mov.u64 %smem, scratch;
        \\    mov.u32 %r7, 0;
        \\    mov.f32 %f0, 0f00000000;
        \\GEMM_TILE:
        \\    sub.u32 %r8, {d}, %r7;
        \\    min.u32 %r8, %r8, {d};
        \\    mov.u32 %r9, %r1;
        \\GEMM_LOAD_X:
        \\    setp.ge.u32 %p0, %r9, {d};
        \\    @%p0 bra GEMM_X_DONE;
        \\    div.u32 %r10, %r9, {d};
        \\    rem.u32 %r12, %r9, {d};
        \\    mov.f32 %f1, 0f00000000;
        \\    setp.ge.u32 %p0, %r10, %r5;
        \\    setp.ge.or.u32 %p0, %r12, %r8, %p0;
        \\    @%p0 bra GEMM_X_STORE;
        \\    add.u32 %r13, %r3, %r10;
        \\    add.u32 %r14, %r7, %r12;
        \\    mad.lo.u32 %r13, %r13, {d}, %r14;
        \\
    , .{ t.groups_n, t.groups_n, t.m, t.n, p.m, p.n, t.n, t.n, p.k, t.k, x_size, t.k, t.k, p.k });
    try s.load("f32", "%f1", 1, "%r13");
    try s.print(
        \\GEMM_X_STORE:
        \\    mad.wide.u32 %a, %r9, 4, %smem;
        \\    st.shared.f32 [%a], %f1;
        \\    add.u32 %r9, %r9, {d};
        \\    bra GEMM_LOAD_X;
        \\GEMM_X_DONE:
        \\    mov.u32 %r9, %r1;
        \\GEMM_LOAD_W:
        \\    setp.ge.u32 %p0, %r9, {d};
        \\    @%p0 bra GEMM_W_DONE;
        \\    rem.u32 %r11, %r9, {d};
        \\    div.u32 %r12, %r9, {d};
        \\    mov.f32 %f1, 0f00000000;
        \\    setp.ge.u32 %p0, %r11, %r6;
        \\    setp.ge.or.u32 %p0, %r12, %r8, %p0;
        \\    @%p0 bra GEMM_W_STORE;
        \\    add.u32 %r13, %r4, %r11;
        \\    add.u32 %r14, %r7, %r12;
        \\
    , .{ lanes, w_size, t.n, t.n });
    try s.weight("%f1", 2, "%r13", "%r14");
    try s.print(
        \\GEMM_W_STORE:
        \\    mad.wide.u32 %a, %r9, 4, %smem;
        \\    st.shared.f32 [%a+{d}], %f1;
        \\    add.u32 %r9, %r9, {d};
        \\    bra GEMM_LOAD_W;
        \\GEMM_W_DONE:
        \\    bar.sync 0;
        \\    mov.u32 %r12, 0;
        \\GEMM_DOT:
        \\    mad.lo.u32 %r13, %r15, {d}, %r12;
        \\    mad.lo.u32 %r14, %r12, {d}, %r16;
        \\    mad.wide.u32 %a, %r13, 4, %smem;
        \\    ld.shared.f32 %f1, [%a];
        \\    mad.wide.u32 %a, %r14, 4, %smem;
        \\    ld.shared.f32 %f2, [%a+{d}];
        \\    fma.rn.f32 %f0, %f1, %f2, %f0;
        \\    add.u32 %r12, %r12, 1;
        \\    setp.lt.u32 %p0, %r12, %r8;
        \\    @%p0 bra GEMM_DOT;
        \\    bar.sync 0;
        \\    add.u32 %r7, %r7, %r8;
        \\    setp.lt.u32 %p0, %r7, {d};
        \\    @%p0 bra GEMM_TILE;
        \\    setp.ge.u32 %p0, %r15, %r5;
        \\    setp.ge.or.u32 %p0, %r16, %r6, %p0;
        \\    @%p0 bra DONE;
        \\    add.u32 %r15, %r15, %r3;
        \\    add.u32 %r16, %r16, %r4;
        \\    mad.lo.u32 %r0, %r15, {d}, %r16;
        \\
    , .{ x_size * 4, lanes, t.k, t.n, x_size * 4, p.k, p.n });
    try finish(s, p.epilogue, "%r16");
}

fn emitConv(s: *Source, p: contract.Conv2d, count: u32) !void {
    const oh, const ow = try p.outShape();
    const area = oh * ow;
    const taps = p.kh * p.kw;
    const group_in = p.in_c / p.groups;
    const filters = group_in * taps;
    try s.scalarIndex(count);
    try s.print(
        \\    div.u32 %r3, %r0, {d};
        \\    rem.u32 %r4, %r3, {d};
        \\    div.u32 %r3, %r3, {d};
        \\    div.u32 %r5, %r4, {d};
        \\    mul.lo.u32 %r5, %r5, {d};
        \\    mad.lo.u32 %r5, %r3, {d}, %r5;
        \\    rem.u32 %r6, %r0, {d};
        \\    div.u32 %r7, %r6, {d};
        \\    rem.u32 %r6, %r6, {d};
        \\    mul.lo.u32 %r7, %r7, {d};
        \\    mul.lo.u32 %r6, %r6, {d};
        \\    mul.lo.u32 %r8, %r4, {d};
        \\    mov.u32 %r9, 0;
        \\    mov.f32 %f0, 0f00000000;
        \\CONV_TAP:
        \\    rem.u32 %r10, %r9, {d};
        \\    div.u32 %r11, %r10, {d};
        \\    rem.u32 %r12, %r10, {d};
        \\    add.u32 %r11, %r11, %r7;
        \\    add.u32 %r12, %r12, %r6;
        \\    sub.u32 %r11, %r11, {d};
        \\    sub.u32 %r12, %r12, {d};
        \\    setp.ge.u32 %p0, %r11, {d};
        \\    setp.ge.or.u32 %p0, %r12, {d}, %p0;
        \\    @%p0 bra CONV_NEXT;
        \\    div.u32 %r13, %r9, {d};
        \\    add.u32 %r13, %r5, %r13;
        \\    mad.lo.u32 %r11, %r11, {d}, %r12;
        \\    mad.lo.u32 %r13, %r13, {d}, %r11;
        \\    add.u32 %r14, %r8, %r9;
        \\
    , .{ area, p.out_c, p.out_c, p.out_c / p.groups, group_in, p.in_c, area, ow, ow, p.stride[0], p.stride[1], filters, taps, p.kw, p.kw, p.pad[0], p.pad[1], p.in_h, p.in_w, taps, p.in_w, p.in_h * p.in_w });
    try s.load("f32", "%f1", 1, "%r13");
    try s.load("f32", "%f2", 2, "%r14");
    try s.print(
        \\    fma.rn.f32 %f0, %f1, %f2, %f0;
        \\CONV_NEXT:
        \\    add.u32 %r9, %r9, 1;
        \\    setp.lt.u32 %p0, %r9, {d};
        \\    @%p0 bra CONV_TAP;
        \\
    , .{filters});
    try finish(s, p.epilogue, "%r4");
}

fn emitConvNd(s: *Source, p: contract.ConvNd) !void {
    const l = try p.layout();
    const group_in = p.in_c / p.attr.groups;
    const group_out = p.out_c / p.attr.groups;
    const taps = group_in * l.kernel_plane;
    try s.scalarIndex(l.output_len);
    // r4 = output channel for the epilogue, r5 = first input channel
    // (including batch), r6 = output position, r7 = weight channel/base.
    try s.print(
        \\    div.u32 %r3, %r0, {d};
        \\    rem.u32 %r4, %r3, {d};
        \\    div.u32 %r3, %r3, {d};
        \\    div.u32 %r5, %r4, {d};
        \\    mul.lo.u32 %r5, %r5, {d};
        \\    mad.lo.u32 %r5, %r3, {d}, %r5;
        \\    rem.u32 %r6, %r0, {d};
        \\
    , .{ l.out_plane, p.out_c, p.out_c, group_out, group_in, p.in_c, l.out_plane });
    if (p.attr.transposed) try s.print(
        \\    div.u32 %r7, %r4, {d};
        \\    mul.lo.u32 %r7, %r7, {d};
        \\    rem.u32 %r8, %r4, {d};
        \\
    , .{ group_out, group_in, group_out }) else try s.print(
        \\    mul.lo.u32 %r7, %r4, {d};
        \\
    , .{taps});
    const rank = p.attr.spatial_rank;
    const out_coord = [_][]const u8{ "%r12", "%r13", "%r14" };
    const k_coord = [_][]const u8{ "%r15", "%r16", "%r17" };
    var axis = rank;
    while (axis > 0) {
        axis -= 1;
        try s.print("    rem.u32 {s}, %r6, {d};\n    div.u32 %r6, %r6, {d};\n", .{ out_coord[axis], l.out_spatial[axis], l.out_spatial[axis] });
        if (p.attr.transposed) try s.print("    add.s32 {s}, {s}, {d};\n", .{ out_coord[axis], out_coord[axis], p.attr.pads[axis] }) else try s.print(
            "    mul.lo.s32 {s}, {s}, {d};\n    sub.s32 {s}, {s}, {d};\n",
            .{ out_coord[axis], out_coord[axis], p.attr.strides[axis], out_coord[axis], out_coord[axis], p.attr.pads[axis] },
        );
    }
    try s.print(
        \\    mov.f32 %f0, 0f00000000;
        \\    mov.u32 %r9, 0;
        \\CONV_ND_TAP:
        \\    rem.u32 %r10, %r9, {d};
        \\    mov.u32 %r11, %r10;
        \\
    , .{l.kernel_plane});
    axis = rank;
    while (axis > 0) {
        axis -= 1;
        try s.print("    rem.u32 {s}, %r11, {d};\n    div.u32 %r11, %r11, {d};\n", .{ k_coord[axis], l.kernel[axis], l.kernel[axis] });
    }
    try s.print("    div.u32 %r18, %r9, {d};\n    add.u32 %r19, %r5, %r18;\n", .{l.kernel_plane});
    for (0..rank) |d| {
        try s.print("    mul.lo.s32 %r6, {s}, {d};\n", .{ k_coord[d], p.attr.dilations[d] });
        if (p.attr.transposed) {
            // Gather only taps whose inverse stride maps to an input pixel.
            try s.print(
                \\    sub.s32 %r6, {s}, %r6;
                \\    setp.lt.s32 %p0, %r6, 0;
                \\    @%p0 bra CONV_ND_NEXT;
                \\    rem.u32 %r11, %r6, {d};
                \\    setp.ne.u32 %p0, %r11, 0;
                \\    @%p0 bra CONV_ND_NEXT;
                \\    div.u32 %r6, %r6, {d};
                \\
            , .{ out_coord[d], p.attr.strides[d], p.attr.strides[d] });
        } else try s.print("    add.s32 %r6, {s}, %r6;\n", .{out_coord[d]});
        // Forward coordinates are bounded signed values; the unsigned
        // comparison also rejects negative coordinates in one instruction.
        try s.print(
            \\    setp.ge.u32 %p0, %r6, {d};
            \\    @%p0 bra CONV_ND_NEXT;
            \\    mad.lo.u32 %r19, %r19, {d}, %r6;
            \\
        , .{ l.in_spatial[d], l.in_spatial[d] });
    }
    if (p.attr.transposed) try s.print(
        \\    add.u32 %r18, %r7, %r18;
        \\    mad.lo.u32 %r18, %r18, {d}, %r8;
        \\    mad.lo.u32 %r18, %r18, {d}, %r10;
        \\
    , .{ group_out, l.kernel_plane }) else try s.write("    add.u32 %r18, %r7, %r9;\n");
    try s.load("f32", "%f1", 1, "%r19");
    try s.load("f32", "%f2", 2, "%r18");
    try s.print(
        \\    fma.rn.f32 %f0, %f1, %f2, %f0;
        \\CONV_ND_NEXT:
        \\    add.u32 %r9, %r9, 1;
        \\    setp.lt.u32 %p0, %r9, {d};
        \\    @%p0 bra CONV_ND_TAP;
        \\
    , .{taps});
    try finish(s, p.epilogue, "%r4");
}

/// Periodic Hann = sin(pi*i/N)^2. Use its symmetry to avoid subtraction
/// of close floats at either edge. N=1 is the identity by contract.
fn fftWindow(s: *Source, p: contract.Fft, dst: []const u8, sample: []const u8) !void {
    const n = p.attr.fft_len;
    if (p.attr.window == .none or n == 1) return s.literal(dst, 1);
    try s.print(
        \\    sub.u32 %r14, {d}, {s};
        \\    min.u32 %r14, %r14, {s};
        \\    cvt.rn.f32.u32 {s}, %r14;
        \\    mul.rn.f32 {s}, {s}, 0f{x:0>8};
        \\    sin.approx.f32 {s}, {s};
        \\    mul.rn.f32 {s}, {s}, {s};
        \\
    , .{ n, sample, sample, dst, dst, dst, bits(std.math.pi / @as(f32, @floatFromInt(n))), dst, dst, dst, dst, dst });
}

/// Map natural-order r6 to r7: split by residue, then bit-reverse within
/// each contiguous radix-2 block for DIT butterflies.
fn fftLoadIndex(s: *Source, l: contract.Fft.Layout) !void {
    const r = l.radix2_len;
    if (r == 1) return s.write("    mov.u32 %r7, 0;\n");
    const mixed = l.odd_radix != 1;
    if (mixed) try s.print("    div.u32 %r7, %r6, {d};\n", .{l.odd_radix});
    try s.print("    brev.b32 %r7, {s};\n    shr.u32 %r7, %r7, {d};\n", .{ if (mixed) "%r7" else "%r6", 32 - @as(u32, @ctz(r)) });
    if (mixed) try s.print("    rem.u32 %r8, %r6, {d};\n    mad.lo.u32 %r7, %r8, {d}, %r7;\n", .{ l.odd_radix, r });
}

/// In-place radix-2 DIT. Each stage divides the radix-2 block size, so the
/// same pair indexing covers all N/2 pairs without crossing blocks.
fn fftButterflies(s: *Source, l: contract.Fft.Layout, inverse: bool) !void {
    if (l.radix2_len == 1) return;
    try s.print(
        \\    mov.u32 %r11, 2;
        \\FFT_STAGE:
        \\    shr.u32 %r12, %r11, 1;
        \\    sub.u32 %r13, %r12, 1;
        \\    cvt.rn.f32.u32 %f10, %r11;
        \\    div.rn.f32 %f10, 0f{x:0>8}, %f10;
        \\    mov.u32 %r6, 0;
        \\FFT_BUTTERFLY:
        \\    and.b32 %r7, %r6, %r13;
        \\    sub.u32 %r8, %r6, %r7;
        \\    mad.lo.u32 %r8, %r8, 2, %r7;
        \\    add.u32 %r9, %r8, %r12;
        \\    cvt.rn.f32.u32 %f6, %r7;
        \\    mul.rn.f32 %f6, %f6, %f10;
        \\    sin.approx.f32 %f7, %f6;
        \\    cos.approx.f32 %f6, %f6;
        \\    mad.wide.u32 %a, %r8, 8, %fft;
        \\    mad.wide.u32 %wide, %r9, 8, %fft;
        \\    ld.local.f32 %f0, [%a];
        \\    ld.local.f32 %f1, [%a+4];
        \\    ld.local.f32 %f2, [%wide];
        \\    ld.local.f32 %f3, [%wide+4];
        \\    mul.rn.f32 %f4, %f3, %f7;
        \\    neg.f32 %f4, %f4;
        \\    fma.rn.f32 %f4, %f2, %f6, %f4;
        \\    mul.rn.f32 %f5, %f3, %f6;
        \\    fma.rn.f32 %f5, %f2, %f7, %f5;
        \\    add.rn.f32 %f8, %f0, %f4;
        \\    add.rn.f32 %f9, %f1, %f5;
        \\    sub.rn.f32 %f0, %f0, %f4;
        \\    sub.rn.f32 %f1, %f1, %f5;
        \\    st.local.f32 [%a], %f8;
        \\    st.local.f32 [%a+4], %f9;
        \\    st.local.f32 [%wide], %f0;
        \\    st.local.f32 [%wide+4], %f1;
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra FFT_BUTTERFLY;
        \\    shl.b32 %r11, %r11, 1;
        \\    setp.le.u32 %p0, %r11, {d};
        \\    @%p0 bra FFT_STAGE;
        \\
    , .{ bits(if (inverse) 2 * std.math.pi else -2 * std.math.pi), l.n / 2, l.radix2_len });
}

/// Read bin/sample k (r6) into f0/f1. The odd-radix join rotates each
/// block's k % R by its residue phase exp(±2πi*(o*k % N)/N).
fn fftRead(s: *Source, p: contract.Fft, l: contract.Fft.Layout) !void {
    const complex_output = !p.attr.inverse or !p.attr.real_input;
    if (l.odd_radix == 1) {
        try s.write("    mad.wide.u32 %a, %r6, 8, %fft;\n    ld.local.f32 %f0, [%a];\n");
        if (complex_output) try s.write("    ld.local.f32 %f1, [%a+4];\n");
        return;
    }
    const tau: f64 = if (p.attr.inverse) 2 * std.math.pi else -2 * std.math.pi;
    try s.literal("%f0", 0);
    if (complex_output) try s.literal("%f1", 0);
    try s.print(
        \\    and.b32 %r8, %r6, {d};
        \\    mov.u32 %r7, 0;
        \\FFT_JOIN:
        \\    mad.lo.u32 %r9, %r7, {d}, %r8;
        \\    mad.wide.u32 %a, %r9, 8, %fft;
        \\    ld.local.f32 %f2, [%a];
        \\    ld.local.f32 %f3, [%a+4];
        \\    mul.lo.u32 %r9, %r7, %r6;
        \\    rem.u32 %r9, %r9, {d};
        \\    cvt.rn.f32.u32 %f6, %r9;
        \\    mul.rn.f32 %f6, %f6, 0f{x:0>8};
        \\    sin.approx.f32 %f7, %f6;
        \\    cos.approx.f32 %f6, %f6;
        \\    mul.rn.f32 %f4, %f3, %f7;
        \\    neg.f32 %f4, %f4;
        \\    fma.rn.f32 %f4, %f2, %f6, %f4;
        \\    add.rn.f32 %f0, %f0, %f4;
        \\
    , .{ l.radix2_len - 1, l.radix2_len, l.n, bits(@floatCast(tau / @as(f64, @floatFromInt(l.n)))) });
    if (complex_output) try s.write(
        \\    mul.rn.f32 %f5, %f3, %f6;
        \\    fma.rn.f32 %f5, %f2, %f7, %f5;
        \\    add.rn.f32 %f1, %f1, %f5;
        \\
    );
    try s.print(
        \\    add.u32 %r7, %r7, 1;
        \\    setp.lt.u32 %p0, %r7, {d};
        \\    @%p0 bra FFT_JOIN;
        \\
    , .{l.odd_radix});
}

fn emitFft(s: *Source, p: contract.Fft) !void {
    const l = try p.layout();
    try s.threadIndex(warp_size, l.work_items);
    try s.write("    mov.u64 %fft, fft_data;\n");
    if (p.attr.inverse) return emitIfft(s, p, l);
    try s.print(
        \\    div.u32 %r3, %r0, {d};
        \\    rem.u32 %r5, %r0, {d};
        \\    mul.lo.u32 %r5, %r5, {d};
        \\    mad.lo.u32 %r3, %r3, {d}, %r5;
        \\    mul.lo.u32 %r3, %r3, {d};
        \\    mul.lo.u32 %r4, %r0, {d};
        \\    mov.u32 %r6, 0;
        \\FFT_LOAD:
        \\    mad.lo.u32 %r8, %r6, {d}, %r3;
        \\
    , .{ p.frames, p.frames, l.hop, l.signal_len, l.components, 2 * l.bins, l.components });
    try s.load("f32", "%f0", 1, "%r8");
    if (p.attr.real_input) try s.literal("%f1", 0) else try s.write("    ld.global.f32 %f1, [%a+4];\n");
    if (p.attr.window == .hann and l.n != 1) {
        try fftWindow(s, p, "%f2", "%r6");
        try s.write("    mul.rn.f32 %f0, %f0, %f2;\n");
        if (!p.attr.real_input) try s.write("    mul.rn.f32 %f1, %f1, %f2;\n");
    }
    try fftLoadIndex(s, l);
    try s.print(
        \\    mad.wide.u32 %a, %r7, 8, %fft;
        \\    st.local.f32 [%a], %f0;
        \\    st.local.f32 [%a+4], %f1;
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra FFT_LOAD;
        \\
    , .{l.n});
    try fftButterflies(s, l, false);
    try s.write("    mov.u32 %r6, 0;\nFFT_STORE:\n");
    try fftRead(s, p, l);
    try s.print(
        \\    mad.lo.u32 %r8, %r6, 2, %r4;
        \\    mad.wide.u32 %a, %r8, 4, %buf0;
        \\    st.global.f32 [%a], %f0;
        \\    st.global.f32 [%a+4], %f1;
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra FFT_STORE;
        \\
    , .{l.bins});
}

fn emitIfft(s: *Source, p: contract.Fft, l: contract.Fft.Layout) !void {
    const words = l.signal_len * l.components;
    try s.print(
        \\    mul.lo.u32 %r3, %r0, {d};
        \\    mov.u32 %r6, 0;
        \\    mov.f32 %f0, 0f00000000;
        \\IFFT_ZERO:
        \\    add.u32 %r7, %r3, %r6;
        \\    mad.wide.u32 %a, %r7, 4, %buf0;
        \\    st.global.f32 [%a], %f0;
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra IFFT_ZERO;
        \\    mov.u32 %r4, 0;
        \\IFFT_FRAME:
        \\    mul.lo.u32 %r5, %r4, {d};
        \\    mad.lo.u32 %r10, %r0, {d}, %r4;
        \\    mul.lo.u32 %r10, %r10, {d};
        \\    mov.u32 %r6, 0;
        \\IFFT_LOAD:
        \\    mov.u32 %r7, %r6;
        \\
    , .{ words, words, l.hop, p.frames, 2 * l.bins });
    if (p.attr.real_input) try s.print(
        \\    setp.ge.u32 %p1, %r6, {d};
        \\    @%p1 sub.u32 %r7, {d}, %r6;
        \\
    , .{ l.bins, l.n });
    try s.write(
        \\    mad.lo.u32 %r8, %r7, 2, %r10;
        \\    mad.wide.u32 %a, %r8, 4, %buf1;
        \\    ld.global.f32 %f0, [%a];
        \\    ld.global.f32 %f1, [%a+4];
        \\
    );
    if (p.attr.real_input) {
        try s.write("    @%p1 neg.f32 %f1, %f1;\n    setp.eq.u32 %p2, %r6, 0;\n");
        // Self-conjugate bins have no imaginary component in a real spectrum.
        if (l.n != 1) try s.print("    setp.eq.or.u32 %p2, %r6, {d}, %p2;\n", .{l.n / 2});
        try s.write("    @%p2 mov.f32 %f1, 0f00000000;\n");
    }
    try fftLoadIndex(s, l);
    try s.print(
        \\    mad.wide.u32 %a, %r7, 8, %fft;
        \\    st.local.f32 [%a], %f0;
        \\    st.local.f32 [%a+4], %f1;
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra IFFT_LOAD;
        \\
    , .{l.n});
    try fftButterflies(s, l, true);
    const scale = bits(1 / @as(f32, @floatFromInt(l.n)));
    try s.write("    mov.u32 %r6, 0;\nIFFT_ADD:\n");
    try fftRead(s, p, l);
    try s.print("    mul.rn.f32 %f0, %f0, 0f{x:0>8};\n", .{scale});
    if (!p.attr.real_input) try s.print("    mul.rn.f32 %f1, %f1, 0f{x:0>8};\n", .{scale});
    if (p.attr.window == .hann and l.n != 1) {
        try fftWindow(s, p, "%f2", "%r6");
        try s.write("    mul.rn.f32 %f0, %f0, %f2;\n");
        if (!p.attr.real_input) try s.write("    mul.rn.f32 %f1, %f1, %f2;\n");
    }
    try s.print(
        \\    add.u32 %r8, %r5, %r6;
        \\    mad.lo.u32 %r8, %r8, {d}, %r3;
        \\    mad.wide.u32 %a, %r8, 4, %buf0;
        \\    ld.global.f32 %f2, [%a];
        \\    add.rn.f32 %f0, %f0, %f2;
        \\    st.global.f32 [%a], %f0;
        \\
    , .{l.components});
    if (!p.attr.real_input) try s.write(
        \\    ld.global.f32 %f3, [%a+4];
        \\    add.rn.f32 %f1, %f1, %f3;
        \\    st.global.f32 [%a+4], %f1;
        \\
    );
    try s.print(
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra IFFT_ADD;
        \\    add.u32 %r4, %r4, 1;
        \\    setp.lt.u32 %p0, %r4, {d};
        \\    @%p0 bra IFFT_FRAME;
        \\
    , .{ l.n, p.frames });
    try ifftNormalize(s, p, l);
}

/// Recompute the denominator from only the covering frames. This needs no
/// per-signal scratch and costs O(signal_len + frames*N), even with gaps.
fn ifftNormalize(s: *Source, p: contract.Fft, l: contract.Fft.Layout) !void {
    try s.print(
        \\    mov.u32 %r6, 0;
        \\IFFT_NORMALIZE:
        \\    mov.u32 %r7, 0;
        \\    setp.ge.u32 %p0, %r6, {d};
        \\    @%p0 sub.u32 %r7, %r6, {d};
        \\    @%p0 div.u32 %r7, %r7, {d};
        \\    @%p0 add.u32 %r7, %r7, 1;
        \\    div.u32 %r9, %r6, {d};
        \\    add.u32 %r9, %r9, 1;
        \\    min.u32 %r9, %r9, {d};
        \\
    , .{ l.n, l.n, l.hop, l.hop, p.frames });
    if (p.attr.window == .hann and l.n != 1) {
        try s.print(
            \\    mov.f32 %f2, 0f00000000;
            \\    setp.ge.u32 %p0, %r7, %r9;
            \\    @%p0 bra IFFT_NORM_WRITE;
            \\IFFT_NORM_TAP:
            \\    mul.lo.u32 %r11, %r7, {d};
            \\    sub.u32 %r11, %r6, %r11;
            \\
        , .{l.hop});
        try fftWindow(s, p, "%f3", "%r11");
        try s.write(
            \\    fma.rn.f32 %f2, %f3, %f3, %f2;
            \\    add.u32 %r7, %r7, 1;
            \\    setp.lt.u32 %p0, %r7, %r9;
            \\    @%p0 bra IFFT_NORM_TAP;
            \\IFFT_NORM_WRITE:
            \\
        );
    } else try s.write(
        \\    sub.u32 %r9, %r9, %r7;
        \\    cvt.rn.f32.u32 %f2, %r9;
        \\
    );
    try s.print(
        \\    mad.lo.u32 %r8, %r6, {d}, %r3;
        \\    mad.wide.u32 %a, %r8, 4, %buf0;
        \\    setp.eq.f32 %p0, %f2, 0f00000000;
        \\    ld.global.f32 %f0, [%a];
        \\    @%p0 mov.f32 %f0, 0f00000000;
        \\    @!%p0 div.rn.f32 %f0, %f0, %f2;
        \\    st.global.f32 [%a], %f0;
        \\
    , .{l.components});
    if (!p.attr.real_input) try s.write(
        \\    ld.global.f32 %f1, [%a+4];
        \\    @%p0 mov.f32 %f1, 0f00000000;
        \\    @!%p0 div.rn.f32 %f1, %f1, %f2;
        \\    st.global.f32 [%a+4], %f1;
        \\
    );
    try s.print(
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra IFFT_NORMALIZE;
        \\
    , .{l.signal_len});
}

/// PTX base-two transcendental operations are approximate; do not mark the
/// rest of the computation FTZ or enable contraction implicitly.
fn exp(s: *Source, dst: []const u8, src: []const u8) !void {
    try s.print("    mul.rn.f32 {s}, {s}, 0f{x:0>8};\n    ex2.approx.f32 {s}, {s};\n", .{ dst, src, bits(std.math.log2e), dst, dst });
}

fn log(s: *Source, dst: []const u8, src: []const u8) !void {
    try s.print("    lg2.approx.f32 {s}, {s};\n    mul.rn.f32 {s}, {s}, 0f{x:0>8};\n", .{ dst, src, dst, dst, bits(std.math.ln2) });
}

fn shiftedExp(s: *Source, dst: []const u8, score: []const u8, top: []const u8) !void {
    // Equal signed infinities are equal logits, not inf-inf.
    try s.print(
        \\    setp.eq.f32 %p4, {s}, {s};
        \\    sub.rn.f32 {s}, {s}, {s};
        \\    @%p4 mov.f32 {s}, 0f00000000;
        \\
    , .{ score, top, dst, score, top, dst });
    try exp(s, dst, dst);
}

fn unary(s: *Source, op: contract.ir.UnaryKind) !void {
    switch (op) {
        .cast => {},
        .neg, .abs, .sqrt, .rsqrt, .sin, .cos => try s.print("    {s}.f32 %f0, %f0;\n", .{switch (op) {
            .neg => "neg",
            .abs => "abs",
            .sqrt => "sqrt.rn",
            .rsqrt => "rsqrt.approx",
            .sin => "sin.approx",
            .cos => "cos.approx",
            else => unreachable,
        }}),
        .exp => try exp(s, "%f0", "%f0"),
        .log => try log(s, "%f0", "%f0"),
        .relu => try s.write("    max.f32 %f0, %f0, 0f00000000;\n"),
        .sigmoid, .silu => {
            try s.write("    neg.f32 %f1, %f0;\n");
            try exp(s, "%f1", "%f1");
            try s.print("    add.rn.f32 %f1, %f1, 0f3f800000;\n    div.rn.f32 %f0, {s}, %f1;\n", .{if (op == .silu) "%f0" else "0f3f800000"});
        },
        .tanh => {
            // Avoid cancellation near zero and overflow at either infinity;
            // native tanh is not available on all supported compute targets.
            try s.write("    abs.f32 %f1, %f0;\n    mul.rn.f32 %f2, %f1, 0fc0000000;\n");
            try exp(s, "%f2", "%f2");
            try s.print(
                \\    sub.rn.f32 %f3, 0f3f800000, %f2;
                \\    add.rn.f32 %f2, 0f3f800000, %f2;
                \\    div.rn.f32 %f3, %f3, %f2;
                \\    setp.lt.f32 %p4, %f1, 0f3e000000;
                \\    mul.rn.f32 %f2, %f1, %f1;
                \\    fma.rn.f32 %f4, %f2, 0f{x:0>8}, 0f{x:0>8};
                \\    mul.rn.f32 %f2, %f2, %f1;
                \\    @%p4 fma.rn.f32 %f3, %f4, %f2, %f1;
                \\
            , .{ bits(2.0 / 15.0), bits(-1.0 / 3.0) });
            try signFrom(s, "%f3", "%f0", "%f0");
        },
        .softplus => {
            try s.write("    abs.f32 %f1, %f0;\n    neg.f32 %f1, %f1;\n");
            try exp(s, "%f1", "%f1");
            try s.print(
                \\    setp.lt.f32 %p4, %f1, 0f{x:0>8};
                \\    add.rn.f32 %f2, %f1, 0f3f800000;
                \\
            , .{bits(1e-4)});
            try log(s, "%f2", "%f2");
            try s.write(
                \\    selp.f32 %f1, %f1, %f2, %p4;
                \\    max.f32 %f0, %f0, 0f00000000;
                \\    add.rn.f32 %f0, %f0, %f1;
                \\
            );
        },
        .erf, .gelu => {
            if (op == .gelu) try s.print("    mov.f32 %f5, %f0;\n    mul.rn.f32 %f0, %f0, 0f{x:0>8};\n", .{bits(0.7071067812)});
            try s.print(
                \\    abs.f32 %f1, %f0;
                \\    fma.rn.f32 %f2, %f1, 0f{x:0>8}, 0f3f800000;
                \\    div.rn.f32 %f2, 0f3f800000, %f2;
                \\    fma.rn.f32 %f3, %f2, 0f{x:0>8}, 0f{x:0>8};
                \\    fma.rn.f32 %f3, %f3, %f2, 0f{x:0>8};
                \\    fma.rn.f32 %f3, %f3, %f2, 0f{x:0>8};
                \\    fma.rn.f32 %f3, %f3, %f2, 0f{x:0>8};
                \\    mul.rn.f32 %f3, %f3, %f2;
                \\    mul.rn.f32 %f1, %f1, %f1;
                \\    neg.f32 %f1, %f1;
                \\
            , .{ bits(0.3275911), bits(1.061405429), bits(-1.453152027), bits(1.421413741), bits(-0.284496736), bits(0.254829592) });
            try exp(s, "%f1", "%f1");
            try s.write(
                \\    neg.f32 %f3, %f3;
                \\    fma.rn.f32 %f3, %f3, %f1, 0f3f800000;
                \\    setp.eq.f32 %p4, %f0, 0f00000000;
                \\    @%p4 mov.f32 %f3, 0f00000000;
                \\
            );
            try signFrom(s, "%f3", "%f0", "%f0");
            if (op == .gelu) try s.write(
                \\    add.rn.f32 %f0, %f0, 0f3f800000;
                \\    mul.rn.f32 %f5, %f5, 0f3f000000;
                \\    mul.rn.f32 %f0, %f0, %f5;
                \\
            );
        },
    }
}

fn signFrom(s: *Source, mag: []const u8, sign: []const u8, dst: []const u8) !void {
    try s.print(
        \\    mov.b32 %r20, {s};
        \\    mov.b32 %r21, {s};
        \\    and.b32 %r20, %r20, 0x7fffffff;
        \\    and.b32 %r21, %r21, 0x80000000;
        \\    or.b32 %r20, %r20, %r21;
        \\    mov.b32 {s}, %r20;
        \\
    , .{ mag, sign, dst });
}

fn finish(s: *Source, ep: contract.EpilogueChain, channel: []const u8) !void {
    const bindings = try contract.epilogueBindings(ep);
    for (ep.slice()) |op| switch (op) {
        .unary => |u| try unary(s, u),
        .add_bias, .add_residual, .mul_scale => |id| {
            try s.load("f32", "%f1", @intCast(bindings.index(id).? + 4), if (op == .add_residual) "%r0" else channel);
            try s.print("    {s}.rn.f32 %f0, %f0, %f1;\n", .{if (op == .mul_scale) "mul" else "add"});
        },
        .clamp => |p| try s.print(
            \\    max.f32 %f0, %f0, 0f{x:0>8};
            \\    min.f32 %f0, %f0, 0f{x:0>8};
            \\
        , .{ bits(p.lo), bits(p.hi) }),
        .softcap => |f| {
            try s.print("    div.rn.f32 %f0, %f0, 0f{x:0>8};\n", .{bits(f)});
            try unary(s, .tanh);
            try s.print("    mul.rn.f32 %f0, %f0, 0f{x:0>8};\n", .{bits(f)});
        },
        .cast => |dtype| switch (dtype) {
            .f32 => {},
            .f16 => try s.write("    cvt.rn.f16.f32 %h, %f0;\n    cvt.f32.f16 %f0, %h;\n"),
            .bf16 => try s.write(
                \\    mov.b32 %r20, %f0;
                \\    and.b32 %r21, %r20, 0x7fffffff;
                \\    setp.gt.u32 %p4, %r21, 0x7f800000;
                \\    bfe.u32 %r21, %r20, 16, 1;
                \\    @!%p4 add.u32 %r20, %r20, 0x7fff;
                \\    @!%p4 add.u32 %r20, %r20, %r21;
                \\    @%p4 or.b32 %r20, %r20, 0x00400000;
                \\    and.b32 %r20, %r20, 0xffff0000;
                \\    mov.b32 %f0, %r20;
                \\
            ),
            else => unreachable,
        },
        .orth_transform => {}, // Only .none is legal in an epilogue.
        .quant_pack => unreachable,
    };
    try s.store("f32", "%f0", "%r0");
}

fn binary(s: *Source, op: contract.ir.BinaryKind) !void {
    try s.print("    {s}.f32 %f0, %f0, %f1;\n", .{switch (op) {
        .add => "add.rn",
        .sub => "sub.rn",
        .mul => "mul.rn",
        .div => "div.rn",
        .max => "max",
        .min => "min",
        .pow => unreachable,
    }});
}

fn emitLoopRegion(s: *Source, p: contract.LoopRegion) !void {
    try s.scalarIndex(p.width);
    try s.load("f32", "%f0", 1, "%r0");
    if (p.trips != 0) {
        try s.write("    mov.u32 %r3, 0;\nLOOP_REGION_BODY:\n");
        var invariant: u32 = 0;
        for (p.steps[0..p.step_count]) |step| switch (step) {
            .unary => |op| try unary(s, op),
            .binary => |op| {
                try s.print("    add.u32 %r4, %r0, {d};\n", .{invariant * p.width});
                try s.load("f32", "%f1", 2, "%r4");
                try binary(s, op);
                invariant += 1;
            },
        };
        try s.print(
            \\    add.u32 %r3, %r3, 1;
            \\    setp.lt.u32 %p0, %r3, {d};
            \\    @%p0 bra LOOP_REGION_BODY;
            \\
        , .{p.trips});
    }
    try s.store("f32", "%f0", "%r0");
}

fn emitScatterAdd(s: *Source, p: contract.ScatterAdd, count: u32) !void {
    try s.scalarIndex(count);
    try s.load("f32", "%f0", 1, "%r0");
    try s.print(
        \\    div.u32 %r3, %r0, {d};
        \\    rem.u32 %r4, %r3, {d};
        \\    div.u32 %r3, %r3, {d};
        \\    mul.lo.u32 %r3, %r3, {d};
        \\    rem.u32 %r5, %r0, {d};
        \\    mov.u32 %r6, 0;
        \\SCATTER_ADD_UPDATE:
        \\    add.u32 %r7, %r3, %r6;
        \\    mad.lo.u32 %r8, %r7, {d}, %r5;
        \\
    , .{ p.inner, p.width, p.width, p.updates, p.inner, p.inner });
    try s.load("s32", "%r9", 3, if (p.shared_indices) "%r7" else "%r8");
    // Adding the positive width once cannot overflow signed i32 when
    // the index is negative. Equality with this lane also checks bounds.
    try s.print(
        \\    setp.lt.s32 %p0, %r9, 0;
        \\    @%p0 add.s32 %r9, %r9, {d};
        \\    setp.ne.u32 %p0, %r9, %r4;
        \\    @%p0 bra SCATTER_ADD_NEXT;
        \\
    , .{p.width});
    try s.load("f32", "%f1", 2, "%r8");
    try s.print(
        \\    add.rn.f32 %f0, %f0, %f1;
        \\SCATTER_ADD_NEXT:
        \\    add.u32 %r6, %r6, 1;
        \\    setp.lt.u32 %p0, %r6, {d};
        \\    @%p0 bra SCATTER_ADD_UPDATE;
        \\
    , .{p.updates});
    try s.store("f32", "%f0", "%r0");
}

/// Exact nearest coordinate for output index r4. Layout bounds 2*I*O,
/// so both the numerator and denominator fit in u32 even for half-pixel.
fn upsampleNearestAxis(s: *Source, attr: contract.ir.ViewAttr, in: u32, out: u32, dst: []const u8) !void {
    const den = switch (attr.coordinate_mode) {
        .asymmetric => blk: {
            try s.print("    mul.lo.u32 %r5, %r4, {d};\n", .{in});
            break :blk out;
        },
        .half_pixel => blk: {
            try s.print(
                \\    mad.lo.u32 %r5, %r4, 2, 1;
                \\    mul.lo.u32 %r5, %r5, {d};
                \\    max.u32 %r5, %r5, {d};
                \\    sub.u32 %r5, %r5, {d};
                \\
            , .{ in, out, out });
            break :blk 2 * out;
        },
        .align_corners => blk: {
            try s.print("    mul.lo.u32 %r5, %r4, {d};\n", .{in - 1});
            break :blk @max(1, out - 1);
        },
    };
    try s.print("    div.u32 {s}, %r5, {d};\n", .{ dst, den });
    if (attr.nearest_mode != .floor) {
        try s.print("    rem.u32 %r5, %r5, {d};\n", .{den});
        switch (attr.nearest_mode) {
            .floor => unreachable,
            .ceil => try s.write("    setp.ne.u32 %p0, %r5, 0;\n"),
            .round_prefer_floor, .round_prefer_ceil => {
                try s.print("    sub.u32 %r6, {d}, %r5;\n    setp.{s}.u32 %p0, %r5, %r6;\n", .{
                    den, if (attr.nearest_mode == .round_prefer_floor) "gt" else "ge",
                });
            },
        }
        try s.print("    @%p0 add.u32 {s}, {s}, 1;\n", .{ dst, dst });
    }
    try s.print("    min.u32 {s}, {s}, {d};\n", .{ dst, dst, in - 1 });
}

fn emitUpsampleNd(s: *Source, p: contract.UpsampleNd) !void {
    const l = try p.layout();
    const rank = p.spatial_rank;
    const linear = p.attr.kind == .upsample_linear;
    const low = [_][]const u8{ "%r10", "%r11", "%r12" };
    const delta = [_][]const u8{ "%r13", "%r14", "%r15" };
    const w_lo = [_][]const u8{ "%f4", "%f5", "%f6" };
    const w_hi = [_][]const u8{ "%f7", "%f8", "%f9" };
    try s.scalarIndex(l.output_len);
    try s.print("    div.u32 %r8, %r0, {d};\n    rem.u32 %r3, %r0, {d};\n", .{ l.out_plane, l.out_plane });
    var axis = rank;
    while (axis > 0) {
        axis -= 1;
        const in = l.input[axis];
        const out = l.output[axis];
        try s.print("    rem.u32 %r4, %r3, {d};\n    div.u32 %r3, %r3, {d};\n", .{ out, out });
        if (!linear) {
            try upsampleNearestAxis(s, p.attr, in, out, low[axis]);
            continue;
        }
        // Keep the linear coordinate rational until the lower index and
        // interpolation fraction are extracted. This path uses 64-bit math.
        const den = switch (p.attr.coordinate_mode) {
            .asymmetric => blk: {
                try s.print("    mul.wide.u32 %wide, %r4, {d};\n", .{in});
                break :blk out;
            },
            .half_pixel => blk: {
                try s.print(
                    \\    mov.s64 %wide, {d};
                    \\    mad.wide.u32 %wide, %r4, {d}, %wide;
                    \\    max.s64 %wide, %wide, 0;
                    \\
                , .{ @as(i64, in) - out, 2 * in });
                break :blk 2 * out;
            },
            .align_corners => blk: {
                try s.print("    mul.wide.u32 %wide, %r4, {d};\n", .{in - 1});
                break :blk @max(1, out - 1);
            },
        };
        try s.print(
            \\    min.u64 %wide, %wide, {d};
            \\    div.u64 %a, %wide, {d};
            \\    cvt.u32.u64 {s}, %a;
            \\
        , .{ @as(u64, in - 1) * den, den, low[axis] });
        try s.print(
            \\    mul.wide.u32 %a, {s}, {d};
            \\    sub.u64 %wide, %wide, %a;
            \\    cvt.u32.u64 %r5, %wide;
            \\
        , .{ low[axis], den });
        try s.print(
            \\    setp.lt.u32 %p0, {s}, {d};
            \\    selp.u32 {s}, 1, 0, %p0;
            \\    cvt.rn.f32.u32 {s}, %r5;
            \\    div.rn.f32 {s}, {s}, 0f{x:0>8};
            \\    sub.rn.f32 {s}, 0f3f800000, {s};
            \\
        , .{ low[axis], in - 1, delta[axis], w_hi[axis], w_hi[axis], w_hi[axis], bits(@floatFromInt(den)), w_lo[axis], w_hi[axis] });
    }
    for (0..rank) |d| try s.print("    mad.lo.u32 %r8, %r8, {d}, {s};\n", .{ l.input[d], low[d] });
    if (!linear) {
        try s.load("f32", "%f0", 1, "%r8");
    } else {
        var strides: [3]u32 = undefined;
        var stride: u32 = 1;
        axis = rank;
        while (axis > 0) {
            axis -= 1;
            strides[axis] = stride;
            stride *= l.input[axis];
        }
        try s.literal("%f0", 0);
        for (0..@as(u8, 1) << @as(u3, @intCast(rank))) |corner| {
            var idx: []const u8 = "%r8";
            for (0..rank) |d| {
                const high = corner & (@as(usize, 1) << @intCast(d)) != 0;
                if (high) {
                    try s.print("    mad.lo.u32 %r16, {s}, {d}, {s};\n", .{ delta[d], strides[d], idx });
                    idx = "%r16";
                }
                const weight = if (high) w_hi[d] else w_lo[d];
                if (d == 0) try s.print("    mov.f32 %f2, {s};\n", .{weight}) else try s.print("    mul.rn.f32 %f2, %f2, {s};\n", .{weight});
            }
            try s.load("f32", "%f1", 1, idx);
            try s.write("    fma.rn.f32 %f0, %f1, %f2, %f0;\n");
        }
    }
    try s.store("f32", "%f0", "%r0");
}

fn emitElementwise(s: *Source, p: contract.Elementwise) !void {
    try s.scalarIndex(p.count);
    const lhs = p.lhsBroadcast();
    try s.print("    div.u32 %r3, %r0, {d};\n    rem.u32 %r3, %r3, {d};\n", .{ lhs.repeat, lhs.period });
    try s.load("f32", "%f0", 1, "%r3");
    switch (p.op) {
        .unary => |op| try unary(s, op),
        .binary => |op| {
            const rhs = p.rhsBroadcast();
            try s.print("    div.u32 %r3, %r0, {d};\n    rem.u32 %r3, %r3, {d};\n", .{ rhs.repeat, rhs.period });
            try s.load("f32", "%f1", 2, "%r3");
            try binary(s, op);
        },
        .rope => |width| {
            try s.print(
                \\    rem.u32 %r3, %r0, {d};
                \\    and.b32 %r3, %r3, 0xfffffffe;
                \\    xor.b32 %r4, %r0, 1;
                \\    and.b32 %r5, %r0, 1;
                \\    setp.eq.u32 %p0, %r5, 0;
                \\
            , .{width});
            try s.load("f32", "%f1", 2, "%r3");
            try s.write("    add.u32 %r3, %r3, 1;\n");
            try s.load("f32", "%f2", 2, "%r3");
            try s.load("f32", "%f3", 1, "%r4");
            try s.write(
                \\    @%p0 neg.f32 %f3, %f3;
                \\    mul.rn.f32 %f0, %f0, %f1;
                \\    fma.rn.f32 %f0, %f2, %f3, %f0;
                \\
            );
        },
        .swiglu => {
            try unary(s, .silu);
            try s.load("f32", "%f1", 2, "%r0");
            try s.write("    mul.rn.f32 %f0, %f0, %f1;\n");
        },
    }
    try s.print("    rem.u32 %r3, %r0, {d};\n", .{if (p.channels == 0) p.count else p.channels});
    try finish(s, p.epilogue, "%r3");
}

fn emitGather(s: *Source, rows: u32, width: u32, count: u32) !void {
    try s.scalarIndex(count);
    try s.print("    div.u32 %r3, %r0, {d};\n    rem.u32 %r4, %r0, {d};\n", .{ width, width });
    try s.load("u32", "%r3", 3, "%r3");
    try s.print(
        \\    mov.f32 %f0, 0f00000000;
        \\    setp.ge.u32 %p0, %r3, {d};
        \\    @%p0 bra GATHER_WRITE;
        \\
    , .{rows});
    try s.weight("%f0", 1, "%r3", "%r4");
    try s.write("GATHER_WRITE:\n");
    try s.store("f32", "%f0", "%r0");
}

fn emitCopy(s: *Source, count: u32, convert: bool) !void {
    try s.scalarIndex(count);
    try s.load("u32", "%r3", 1, "%r0");
    if (convert) {
        try s.write("    cvt.rn.f32.u32 %f0, %r3;\n");
        try s.store("f32", "%f0", "%r0");
    } else try s.store("u32", "%r3", "%r0");
}

fn emitFmaProbe(s: *Source, p: contract.ProbeFma) !void {
    try s.scalarIndex(p.count);
    try s.load("f32", "%f0", 1, "%r0");
    try s.print(
        \\    mov.u32 %r3, 0;
        \\PROBE_FMA:
        \\    fma.rn.f32 %f0, %f0, 0f{x:0>8}, 0f{x:0>8};
        \\    add.u32 %r3, %r3, 1;
        \\    setp.lt.u32 %p0, %r3, {d};
        \\    @%p0 bra PROBE_FMA;
        \\
    , .{ bits(0.99991), bits(0.00017), p.iterations });
    try s.store("f32", "%f0", "%r0");
}

fn emitTensor(s: *Source, t: contract.Tensor, count: u32) !void {
    switch (t) {
        .copy, .u32_to_f32 => try emitCopy(s, count, t == .u32_to_f32),
        .decode => |p| {
            try s.scalarIndex(count);
            try s.print("    div.u32 %r3, %r0, {d};\n    rem.u32 %r4, %r0, {d};\n", .{ p.width, p.width });
            try s.weight("%f0", 1, "%r3", "%r4");
            try s.store("f32", "%f0", "%r0");
        },
        .gather_rows => |p| try emitGather(s, p.rows, p.width, count),
        .gather_last => |p| {
            try s.scalarIndex(count);
            try s.print(
                \\    div.u32 %r3, %r0, {d};
                \\    rem.u32 %r4, %r3, {d};
                \\
            , .{ p.inner, p.count });
            try s.load("u32", "%r4", 3, "%r4");
            if (p.signed) try s.print("    setp.lt.s32 %p0, %r4, 0;\n    @%p0 add.u32 %r4, %r4, {d};\n", .{p.width});
            try s.print(
                \\    mov.f32 %f0, 0f00000000;
                \\    setp.ge.u32 %p0, %r4, {d};
                \\    @%p0 bra LAST_WRITE;
                \\    div.u32 %r3, %r3, {d};
                \\    mad.lo.u32 %r3, %r3, {d}, %r4;
                \\    rem.u32 %r4, %r0, {d};
                \\    mad.lo.u32 %r3, %r3, {d}, %r4;
                \\
            , .{ p.width, p.count, p.width, p.inner, p.inner });
            try s.load("f32", "%f0", 1, "%r3");
            try s.write("LAST_WRITE:\n");
            try s.store("f32", "%f0", "%r0");
        },
        .concat_last => |p| {
            try s.scalarIndex(count);
            try s.print(
                \\    div.u32 %r3, %r0, {d};
                \\    rem.u32 %r4, %r0, {d};
                \\    setp.ge.u32 %p0, %r4, {d};
                \\    @%p0 bra CONCAT_RIGHT;
                \\    mad.lo.u32 %r5, %r3, {d}, %r4;
                \\
            , .{ p.left + p.right, p.left + p.right, p.left, p.left });
            try s.load("f32", "%f0", 1, "%r5");
            try s.print(
                \\    bra CONCAT_WRITE;
                \\CONCAT_RIGHT:
                \\    sub.u32 %r4, %r4, {d};
                \\    mad.lo.u32 %r5, %r3, {d}, %r4;
                \\
            , .{ p.left, p.right });
            try s.load("f32", "%f0", 2, "%r5");
            try s.write("CONCAT_WRITE:\n");
            try s.store("f32", "%f0", "%r0");
        },
        .reduce_sum, .reduce_max => |p| {
            const maximum = t == .reduce_max;
            try s.scalarIndex(count);
            try s.print(
                \\    div.u32 %r3, %r0, {d};
                \\    rem.u32 %r4, %r0, {d};
                \\    mad.lo.u32 %r3, %r3, {d}, %r4;
                \\    mov.u32 %r4, 0;
                \\    mov.f32 %f0, 0f{x:0>8};
                \\TENSOR_REDUCE:
                \\    mad.lo.u32 %r5, %r4, {d}, %r3;
                \\
            , .{ p.inner, p.inner, p.width * p.inner, bits(if (maximum) -std.math.inf(f32) else 0), p.inner });
            try s.load("f32", "%f1", 1, "%r5");
            try s.print(
                \\    {s}.f32 %f0, %f0, %f1;
                \\    add.u32 %r4, %r4, 1;
                \\    setp.lt.u32 %p0, %r4, {d};
                \\    @%p0 bra TENSOR_REDUCE;
                \\
            , .{ if (maximum) "max" else "add.rn", p.width });
            try s.store("f32", "%f0", "%r0");
        },
        .cache_append => |p| {
            try s.scalarIndex(p.width);
            try s.load("u32", "%r3", 3, "0");
            try s.print("    rem.u32 %r3, %r3, {d};\n    mad.lo.u32 %r3, %r3, {d}, %r0;\n", .{ p.capacity, p.width });
            try s.load("f32", "%f0", 1, "%r0");
            try s.store("f32", "%f0", "%r3");
        },
    }
}

const Fold = enum { sum, square, maximum, sumexp, first, write_norm, write_exp };

fn reduceLoop(s: *Source, width: u32, mode: Fold) !void {
    // All lanes execute each collective, including lanes with no elements.
    const label = @tagName(mode);
    try s.print(
        \\    mov.u32 %r4, %r2;
        \\RED_{s}:
        \\    setp.ge.u32 %p0, %r4, {d};
        \\    @%p0 bra RED_{s}_DONE;
        \\    add.u32 %r5, %r3, %r4;
        \\
    , .{ label, width, label });
    try s.load("f32", "%f2", 1, "%r5");
    switch (mode) {
        .sum => try s.write("    add.rn.f32 %f1, %f1, %f2;\n"),
        .square => try s.write("    sub.rn.f32 %f2, %f2, %f0;\n    fma.rn.f32 %f1, %f2, %f2, %f1;\n"),
        .maximum => try s.write("    max.f32 %f1, %f1, %f2;\n"),
        .sumexp, .write_exp => {
            try shiftedExp(s, "%f2", "%f2", "%f0");
            if (mode == .sumexp) try s.write("    add.rn.f32 %f1, %f1, %f2;\n") else {
                try s.write("    div.rn.f32 %f2, %f2, %f1;\n");
                try s.store("f32", "%f2", "%r5");
            }
        },
        .first => try s.write("    setp.eq.f32 %p0, %f2, %f0;\n    @%p0 min.u32 %r7, %r7, %r4;\n"),
        .write_norm => {
            try s.write("    sub.rn.f32 %f2, %f2, %f0;\n    mul.rn.f32 %f2, %f2, %f1;\n");
            try s.store("f32", "%f2", "%r5");
        },
    }
    try s.print(
        \\    sub.u32 %r6, {d}, %r4;
        \\    min.u32 %r6, %r6, 32;
        \\    add.u32 %r4, %r4, %r6;
        \\    bra RED_{s};
        \\RED_{s}_DONE:
        \\
    , .{ width, label, label });
}

fn emitReduce(s: *Source, p: contract.Reduce) !void {
    try s.warpIndex(p.rows);
    try s.print("    mul.lo.u32 %r3, %r0, {d};\n", .{p.width});
    const width_bits = bits(@floatFromInt(p.width));
    switch (p.kind) {
        .rmsnorm, .layernorm => {
            try s.literal("%f0", 0);
            if (p.kind == .layernorm) {
                try s.literal("%f1", 0);
                try reduceLoop(s, p.width, .sum);
                try s.warpFold("%f1", "add.rn");
                try s.print("    div.rn.f32 %f0, %f1, 0f{x:0>8};\n", .{width_bits});
            }
            try s.literal("%f1", 0);
            try reduceLoop(s, p.width, .square);
            try s.warpFold("%f1", "add.rn");
            try s.print(
                \\    div.rn.f32 %f1, %f1, 0f{x:0>8};
                \\    add.rn.f32 %f1, %f1, 0f{x:0>8};
                \\    rsqrt.approx.f32 %f1, %f1;
                \\
            , .{ width_bits, bits(p.eps) });
            try reduceLoop(s, p.width, .write_norm);
        },
        .global_avg_pool => {
            try s.literal("%f1", 0);
            try reduceLoop(s, p.width, .sum);
            try s.warpFold("%f1", "add.rn");
            try s.print("    setp.ne.u32 %p0, %r2, 0;\n    @%p0 bra DONE;\n    div.rn.f32 %f1, %f1, 0f{x:0>8};\n", .{width_bits});
            try s.store("f32", "%f1", "%r0");
        },
        .softmax, .argmax => {
            try s.literal("%f1", -std.math.inf(f32));
            try reduceLoop(s, p.width, .maximum);
            try s.warpFold("%f1", "max");
            try s.write("    mov.f32 %f0, %f1;\n");
            if (p.kind == .softmax) {
                try s.literal("%f1", 0);
                try reduceLoop(s, p.width, .sumexp);
                try s.warpFold("%f1", "add.rn");
                try reduceLoop(s, p.width, .write_exp);
            } else {
                try s.print("    mov.u32 %r7, {d};\n", .{p.width});
                try reduceLoop(s, p.width, .first);
                for ([_]u32{ 16, 8, 4, 2, 1 }) |stride| try s.print(
                    \\    shfl.sync.bfly.b32 %r8, %r7, {d}, 31, 0xffffffff;
                    \\    min.u32 %r7, %r7, %r8;
                    \\
                , .{stride});
                try s.print(
                    \\    setp.ne.u32 %p0, %r2, 0;
                    \\    @%p0 bra DONE;
                    \\    setp.eq.u32 %p0, %r7, {d};
                    \\    @%p0 mov.u32 %r7, 0;
                    \\
                , .{p.width});
                try s.store("u32", "%r7", "%r0");
            }
        },
        .max_pool2d => unreachable,
    }
}

fn emitPrivateRegisters(s: *Source, spec: CodegenSpec) !void {
    if (spec == .fft) {
        try s.print("    .reg .b64 %fft;\n    .local .align 8 .b8 fft_data[{d}];\n", .{8 * spec.fft.attr.fft_len});
        return;
    }
    const width = switch (spec) {
        .scan_linear => |p| p.state_width,
        .orth_transform => |p| p.width(),
        .sdpa_decode => |p| p.head_dim,
        .sdpa => |p| p.head_dim,
        else => return,
    };
    const acc_width = if (spec == .sdpa_decode) spec.sdpa_decode.valueWidth() else width;
    try s.print("    .reg .f32 %acc<{d}>;\n", .{ceilDiv(acc_width, warp_size)});
    if (spec == .sdpa_decode or (spec == .sdpa and spec.sdpa.pass != .combine))
        try s.print("    .reg .f32 %query<{d}>;\n", .{ceilDiv(width, warp_size)});
}

fn zeroAccum(s: *Source, width: u32) !void {
    for (0..ceilDiv(width, warp_size)) |c| try s.print("    mov.f32 %acc{d}, 0f00000000;\n", .{c});
}

/// Iterate register slabs rather than allocating per-thread local memory.
/// Only the final ragged slab needs divergent masking, and no collective is
/// emitted inside its guard. %r9 is the component index within this row.
fn chunkBegin(s: *Source, width: u32, chunk: usize, comptime label: []const u8) !void {
    try s.print("    add.u32 %r9, %r2, {d};\n", .{chunk * warp_size});
    if ((chunk + 1) * warp_size > width) try s.print(
        \\    setp.ge.u32 %p2, %r9, {d};
        \\    @%p2 bra {s}_TAIL;
        \\
    , .{ width, label });
}

fn chunkEnd(s: *Source, width: u32, chunk: usize, comptime label: []const u8) !void {
    if ((chunk + 1) * warp_size > width) try s.print("{s}_TAIL:\n", .{label});
}

fn emitOrth(s: *Source, p: contract.OrthTransform) !void {
    const width = p.width();
    const slabs = width / warp_size;
    try s.warpIndex(p.rows);
    try s.print("    mad.lo.u32 %r3, %r0, {d}, %r2;\n", .{width});
    for (0..slabs) |c| {
        try s.print("    add.u32 %r4, %r3, {d};\n", .{c * warp_size});
        try s.load("f32", "%f0", 1, "%r4");
        try s.print("    mov.f32 %acc{d}, %f0;\n", .{c});
    }
    for ([_]u32{ 1, 2, 4, 8, 16 }) |stride| {
        try s.print("    and.b32 %r4, %r2, {d};\n    setp.ne.u32 %p0, %r4, 0;\n", .{stride});
        for (0..slabs) |c| {
            try s.print("    mov.f32 %f0, %acc{d};\n", .{c});
            try s.shuffle("%f1", "%f0", stride);
            try s.print(
                \\    @%p0 sub.rn.f32 %acc{d}, %f1, %f0;
                \\    @!%p0 add.rn.f32 %acc{d}, %f0, %f1;
                \\
            , .{ c, c });
        }
    }
    // The high index bits pair the registers held by the same lane.
    var stride: u32 = 1;
    while (stride < slabs) : (stride *= 2) for (0..slabs) |c| {
        if (c & stride != 0) continue;
        try s.print(
            \\    sub.rn.f32 %f0, %acc{d}, %acc{d};
            \\    add.rn.f32 %acc{d}, %acc{d}, %acc{d};
            \\    mov.f32 %acc{d}, %f0;
            \\
        , .{ c, c + stride, c, c, c + stride, c + stride });
    };
    const norm: f32 = 1 / @sqrt(@as(f32, @floatFromInt(width)));
    for (0..slabs) |c| {
        try s.print("    add.u32 %r4, %r3, {d};\n    mul.rn.f32 %f0, %acc{d}, 0f{x:0>8};\n", .{ c * warp_size, c, bits(norm) });
        try s.store("f32", "%f0", "%r4");
    }
}

fn emitScan(s: *Source, p: contract.ScanLinear) !void {
    const width = p.state_width;
    const chunks = ceilDiv(width, warp_size);
    try s.warpIndex(p.channels);
    try zeroAccum(s, width);
    try s.write("    mov.u32 %r3, 0;\nSCAN_STEP:\n");
    if (p.reverse) try s.print("    sub.u32 %r4, {d}, %r3;\n", .{p.steps - 1}) else try s.write("    mov.u32 %r4, %r3;\n");
    try s.print("    mad.lo.u32 %r5, %r4, {d}, %r0;\n", .{p.channels});
    try s.literal("%f0", 0);
    if (p.delta_rule) {
        try s.print("    mul.lo.u32 %r6, %r4, {d};\n", .{width});
        try s.literal("%f2", 0);
        for (0..chunks) |c| {
            try chunkBegin(s, width, c, "SCAN_PREDICT");
            try s.write("    add.u32 %r7, %r6, %r9;\n");
            try s.load("f32", "%f4", 1, "%r7");
            try s.print("    fma.rn.f32 %f2, %acc{d}, %f4, %f2;\n", .{c});
            try chunkEnd(s, width, c, "SCAN_PREDICT");
        }
        try s.warpFold("%f2", "add.rn");
        try s.load("f32", "%f1", 2, "%r5");
        try s.load("f32", "%f3", 3, "%r4");
        try s.write("    sub.rn.f32 %f1, %f1, %f2;\n");
        for (0..chunks) |c| {
            try chunkBegin(s, width, c, "SCAN_DELTA");
            try s.write("    add.u32 %r7, %r6, %r9;\n");
            try s.load("f32", "%f4", 1, "%r7");
            try s.print(
                \\    mul.rn.f32 %f5, %f3, %acc{d};
                \\    fma.rn.f32 %acc{d}, %f4, %f1, %f5;
                \\    fma.rn.f32 %f0, %acc{d}, %f4, %f0;
                \\
            , .{ c, c, c });
            try chunkEnd(s, width, c, "SCAN_DELTA");
        }
        try s.warpFold("%f0", "add.rn");
    } else {
        try s.print("    mul.lo.u32 %r6, %r5, {d};\n", .{width * 3});
        try s.load("f32", "%f1", 1, "%r5");
        for (0..chunks) |c| {
            try chunkBegin(s, width, c, "SCAN_ABCD");
            try s.write(
                \\    mad.lo.u32 %r7, %r9, 3, %r6;
                \\    mad.wide.u32 %a, %r7, 4, %buf2;
                \\    ld.global.f32 %f3, [%a];
                \\    ld.global.f32 %f4, [%a+4];
                \\    ld.global.f32 %f5, [%a+8];
                \\    mul.rn.f32 %f4, %f4, %f1;
                \\
            );
            try s.print("    fma.rn.f32 %acc{d}, %f3, %acc{d}, %f4;\n    fma.rn.f32 %f0, %f5, %acc{d}, %f0;\n", .{ c, c, c });
            try chunkEnd(s, width, c, "SCAN_ABCD");
        }
        try s.warpFold("%f0", "add.rn");
        try s.load("f32", "%f3", 3, "%r0");
        try s.write("    fma.rn.f32 %f0, %f3, %f1, %f0;\n");
    }
    try s.print(
        \\    mad.wide.u32 %a, %r5, 4, %buf0;
        \\    setp.eq.u32 %p0, %r2, 0;
        \\    @%p0 st.global.f32 [%a], %f0;
        \\    add.u32 %r3, %r3, 1;
        \\    setp.lt.u32 %p0, %r3, {d};
        \\    @%p0 bra SCAN_STEP;
        \\
    , .{p.steps});
}

const Attention = struct {
    dim: u32,
    value_dim: u32,
    window: u32 = 0,
    q_heads: u32,
    kv_heads: u32,
    tokens: u32,
    causal_base: ?u32 = null,
    splits: u32 = 1,
    partial: bool = false,
    runtime: enum { none, count, position } = .none,
    scale: f32,

    fn init(p: contract.Attention) Attention {
        return .{
            .dim = p.head_dim,
            .value_dim = p.head_dim,
            .q_heads = p.q_heads,
            .kv_heads = p.kv_heads,
            .tokens = p.tokens,
            .causal_base = if (p.causal) p.query_base else null,
            .splits = p.splits,
            .partial = p.pass == .partial,
            .scale = p.factor(),
        };
    }

    fn initDecode(p: contract.Sdpa) Attention {
        return .{
            .dim = p.head_dim,
            .value_dim = p.valueWidth(),
            .window = p.sliding_window,
            .q_heads = p.q_heads,
            .kv_heads = p.kv_heads,
            .tokens = p.keyCount(),
            .runtime = if (p.position_slot) .position else if (p.runtime_visible) .count else .none,
            .scale = p.factor(),
        };
    }
};

fn attentionMerge(s: *Source, comptime partials: bool) !void {
    // f1=old max, f2=old sum, f3=incoming max, f7=incoming sum (combine).
    // f5/f6 rescale old/incoming numerators to the new shared maximum.
    try s.write("    max.f32 %f4, %f1, %f3;\n");
    try shiftedExp(s, "%f5", "%f1", "%f4");
    try shiftedExp(s, "%f6", "%f3", "%f4");
    try s.write(
        \\    setp.eq.f32 %p0, %f2, 0f00000000;
        \\    @%p0 mov.f32 %f5, 0f00000000;
        \\    mov.f32 %f1, %f4;
        \\
    );
    if (partials) try s.write("    mul.rn.f32 %f7, %f7, %f6;\n    fma.rn.f32 %f2, %f2, %f5, %f7;\n") else try s.write("    fma.rn.f32 %f2, %f2, %f5, %f6;\n");
}

fn attentionWrite(s: *Source, width: u32, partial: bool) !void {
    if (!partial) try s.write("    setp.eq.f32 %p0, %f2, 0f00000000;\n    @%p0 mov.f32 %f2, 0f3f800000;\n");
    for (0..ceilDiv(width, warp_size)) |c| {
        try chunkBegin(s, width, c, "ATTN_WRITE");
        try s.write("    add.u32 %r11, %r5, %r9;\n");
        if (partial) try s.print("    mov.f32 %f0, %acc{d};\n", .{c}) else try s.print("    div.rn.f32 %f0, %acc{d}, %f2;\n", .{c});
        try s.store("f32", "%f0", "%r11");
        try chunkEnd(s, width, c, "ATTN_WRITE");
    }
    if (partial) try s.print(
        \\    setp.ne.u32 %p0, %r2, 0;
        \\    @%p0 bra DONE;
        \\    add.u32 %r11, %r5, {d};
        \\    mad.wide.u32 %a, %r11, 4, %buf0;
        \\    st.global.f32 [%a], %f1;
        \\    st.global.f32 [%a+4], %f2;
        \\
    , .{width});
}

fn emitAttention(s: *Source, p: Attention) !void {
    const chunks = ceilDiv(p.dim, warp_size);
    if (p.partial) {
        const share = p.tokens / p.splits;
        const extra = p.tokens % p.splits;
        try s.print(
            \\    div.u32 %r3, %r0, {d};
            \\    rem.u32 %r12, %r0, {d};
            \\    mul.lo.u32 %r5, %r0, {d};
            \\    min.u32 %r7, %r12, {d};
            \\    mad.lo.u32 %r7, %r12, {d}, %r7;
            \\    add.u32 %r8, %r7, {d};
            \\    setp.lt.u32 %p0, %r12, {d};
            \\    @%p0 add.u32 %r8, %r8, 1;
            \\
        , .{ p.splits, p.splits, p.dim + 2, extra, share, share, extra });
    } else try s.print(
        \\    mov.u32 %r3, %r0;
        \\    mul.lo.u32 %r5, %r0, {d};
        \\    mov.u32 %r7, 0;
        \\    mov.u32 %r8, {d};
        \\
    , .{ p.value_dim, p.tokens });
    if (p.causal_base) |base| try s.print(
        \\    div.u32 %r11, %r3, {d};
        \\    add.u32 %r11, %r11, {d};
        \\    min.u32 %r8, %r8, %r11;
        \\
    , .{ p.q_heads, base + 1 });
    if (p.runtime != .none) {
        try s.load("u32", "%r11", 4, "0");
        if (p.runtime == .position) try s.print("    min.u32 %r11, %r11, {d};\n    add.u32 %r8, %r11, 1;\n", .{p.tokens - 1}) else try s.write("    min.u32 %r8, %r8, %r11;\n");
    }
    if (p.window != 0) try s.print("    min.u32 %r7, %r8, {d};\n    sub.u32 %r7, %r8, %r7;\n", .{p.window});
    try s.print(
        \\    mul.lo.u32 %r4, %r3, {d};
        \\    rem.u32 %r6, %r3, {d};
        \\    div.u32 %r6, %r6, {d};
        \\
    , .{ p.dim, p.q_heads, p.q_heads / p.kv_heads });
    for (0..chunks) |c| {
        try chunkBegin(s, p.dim, c, "ATTN_Q");
        try s.write("    add.u32 %r11, %r4, %r9;\n");
        try s.load("f32", "%f0", 1, "%r11");
        try s.print("    mov.f32 %query{d}, %f0;\n", .{c});
        try chunkEnd(s, p.dim, c, "ATTN_Q");
    }
    try zeroAccum(s, p.value_dim);
    try s.literal("%f1", -std.math.inf(f32));
    try s.literal("%f2", 0);
    try s.print(
        \\ATTN_KEY:
        \\    setp.ge.u32 %p0, %r7, %r8;
        \\    @%p0 bra ATTN_DONE;
        \\    mad.lo.u32 %r10, %r7, {d}, %r6;
        \\    mov.f32 %f0, 0f00000000;
        \\
    , .{p.kv_heads});
    for (0..chunks) |c| {
        try chunkBegin(s, p.dim, c, "ATTN_K");
        try s.weight("%f7", 2, "%r10", "%r9");
        try s.print("    fma.rn.f32 %f0, %f7, %query{d}, %f0;\n", .{c});
        try chunkEnd(s, p.dim, c, "ATTN_K");
    }
    try s.warpFold("%f0", "add.rn");
    try s.print("    mul.rn.f32 %f3, %f0, 0f{x:0>8};\n", .{bits(p.scale)});
    try attentionMerge(s, false);
    for (0..ceilDiv(p.value_dim, warp_size)) |c| {
        try chunkBegin(s, p.value_dim, c, "ATTN_V");
        if (p.value_dim == p.dim) {
            try s.weight("%f7", 3, "%r10", "%r9");
        } else {
            try s.print("    mad.lo.u32 %r11, %r10, {d}, %r9;\n", .{p.value_dim});
            try s.load("f32", "%f7", 3, "%r11");
        }
        try s.print(
            \\    mul.rn.f32 %f0, %acc{d}, %f5;
            \\    fma.rn.f32 %acc{d}, %f7, %f6, %f0;
            \\
        , .{ c, c });
        try chunkEnd(s, p.value_dim, c, "ATTN_V");
    }
    try s.write("    add.u32 %r7, %r7, 1;\n    bra ATTN_KEY;\nATTN_DONE:\n");
    try attentionWrite(s, p.value_dim, p.partial);
}

fn emitCombine(s: *Source, p: contract.Attention) !void {
    const width = p.head_dim;
    const stride = width + 2;
    try s.print(
        \\    mul.lo.u32 %r5, %r0, {d};
        \\    mul.lo.u32 %r4, %r0, {d};
        \\    mov.u32 %r7, 0;
        \\
    , .{ width, p.splits * stride });
    try zeroAccum(s, width);
    try s.literal("%f1", -std.math.inf(f32));
    try s.literal("%f2", 0);
    try s.print(
        \\ATTN_SPLIT:
        \\    mad.lo.u32 %r8, %r7, {d}, %r4;
        \\    add.u32 %r10, %r8, {d};
        \\    mad.wide.u32 %a, %r10, 4, %buf1;
        \\    ld.global.f32 %f7, [%a+4];
        \\    setp.eq.f32 %p0, %f7, 0f00000000;
        \\    @%p0 bra ATTN_NEXT_SPLIT;
        \\    ld.global.f32 %f3, [%a];
        \\
    , .{ stride, width });
    try attentionMerge(s, true);
    for (0..ceilDiv(width, warp_size)) |c| {
        try chunkBegin(s, width, c, "ATTN_COMBINE");
        try s.write("    add.u32 %r11, %r8, %r9;\n");
        try s.load("f32", "%f7", 1, "%r11");
        try s.print(
            \\    mul.rn.f32 %f0, %acc{d}, %f5;
            \\    fma.rn.f32 %acc{d}, %f7, %f6, %f0;
            \\
        , .{ c, c });
        try chunkEnd(s, width, c, "ATTN_COMBINE");
    }
    try s.print(
        \\ATTN_NEXT_SPLIT:
        \\    add.u32 %r7, %r7, 1;
        \\    setp.lt.u32 %p0, %r7, {d};
        \\    @%p0 bra ATTN_SPLIT;
        \\
    , .{p.splits});
    try attentionWrite(s, width, false);
}
