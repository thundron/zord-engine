//! EXL3 Metal ABI descriptor layout. No Metal driver dependency.
//!
//! All launch sizes below are *threadgroups*, not total threads. Requires
//! 32-lane SIMDgroups, 512 threads per group, and 16 KiB of static threadgroup
//! memory. Compile the MSL with `-fno-fast-math` to preserve reduction order.
//! Activations use raw BF16 bits (`u16`); temporaries, router weights and
//! the shared expert contribution use `f32`. Outputs must not alias inputs.
//!
//! Bind the same read-only buffer for all tensors referenced by a Matrix;
//! offsets are byte offsets from the bound buffer's 4-byte-aligned base
//! (e.g. the whole shard at buffer offset zero, including any safetensors
//! header/padding). All tensor bytes are native little-endian checkpoint
//! bytes. No rearrangement, alignment fix, rate bucketing or F16 metadata
//! conversion is required. In particular, several real routed shards have
//! unaligned tensor starts. Offsets must fit in u32 (0xffffffff reserved).
//! The host validates dtype, shape, and each full range before dispatch.
//! Records and params use natural u32 alignment.
//!
//! `exl3_project` uses positive K, N divisible by 128:
//!   buf(0) x: u16[K], buf(1) weights: raw shard bytes,
//!   buf(2) params: ProjectionParams, buf(3) y: u16[N].
//!   groups=(N/128,1,1), threads=(K>=512 ? 512 : 256,1,1).
//!   For common dense 4 and 5 bpw shapes, the same entrypoint selects a
//!   fixed-shape FP16 path without changing buffers or accumulation order.
//! `exl3_project_group` uses the same bindings, replacing params with a
//!   ProjectionGroup. All 1–3 matrices share a shard and input width; outputs
//!   are concatenated per row. Bind x[rows][input_width], y[rows][output_width].
//!   groups=(output_width/128,ceil(rows/2),1), same group width as projection.
//!   The native 2048-wide dense path shares ring loads/decodes across pairs
//!   of prompt rows while preserving each row's original accumulation order.
//! For K=4096, N=2048 and `Matrix.alignedF16Layout()`, an alternative splits
//! the projection into the same four K slices but schedules them separately:
//! `exl3_out_dot` binds x, weights, dots: f32[4][2048], ProjectionParams.
//!   groups=(16,4,1), threads=(256,1,1).
//! `exl3_out_finish` binds dots, weights, y, ProjectionParams.
//!   groups=(16,1,1), threads=(32,1,1). Reduces slices in ascending order.
//!
//! Routed MoE: one row, packed gate_up, K == output width, K and I positive
//! multiples of 128, I <= 2048. Expert descriptors are indexed by global
//! expert ID; no CPU readback or host-side selection of expert resources.
//! Use the same MoeParams for all passes; encode the passes in order with
//! the usual write-to-read synchronization for shared scratch buffers.
//!
//! `exl3_moe_gate`:
//!   buf(0) x: u16[K], buf(1) ids: u32[8], buf(2) weights: raw shard bytes,
//!   buf(3) experts: Expert[expert_count], buf(4) params: MoeParams,
//!   buf(5) dots: f32[8][parts][2*I] (output scratch).
//!   groups=(I/32,8,parts), threads=(128,1,1); parts=min(K/128,4).
//! `exl3_moe_down`:
//!   buf(0) dots, buf(1) ids, buf(2) weights, buf(3) experts, buf(4) params,
//!   buf(5) router_weights: f32[8], buf(6) rows: f32[8][K] (output scratch).
//!   groups=(K/128,8,1), threads=(256,1,1).
//! `exl3_moe_merge`:
//!   buf(0) rows, buf(1) shared: f32[K], buf(2) params, buf(3) y: u16[K].
//!   groups=(K/128,1,1), threads=(128,1,1). Adds shared only if flags & 1
//!   (otherwise bind any valid buffer at 1). Rounds once after summing.
//! An ID >= expert_count (e.g. 0xffffffff) contributes zero, even if its
//! route weight is NaN. Real IDs may be repeated; route order is preserved.
//!
//! Optional Qwen4 shared expert: fixed K=2048, I=512, single row. All three
//! matrices refer to the same shard and must pass `Matrix.alignedF16Layout`.
//! Each descriptor has its own rate and input signs (no fused packing).
//! `exl3_shared_dot`:
//!   buf(0) x: u16[K], buf(1) dense shard, buf(2) SharedParams,
//!   buf(3) scalar-gate weight: u16[K], buf(4) dots: f32[8193] (scratch).
//!   groups=(129,1,1), threads=(128,1,1).
//! `exl3_shared_down`:
//!   buf(0) dots, buf(1) dense shard, buf(2) SharedParams, buf(3) y: f32[K].
//!   groups=(16,1,1), threads=(512,1,1). The result already includes the
//!   scalar sigmoid gate; pass it directly as buf(1) to `exl3_moe_merge`.
//!   Route dots scratch can be reused if its lifetimes do not overlap.

pub const missing_offset: u32 = 0xffffffff;

pub const DType = enum(u32) {
    f16 = 0,
    bf16 = 1,
    f32 = 2,
};

pub fn format(suh: DType, svh: DType, scale: DType, bias: DType) u32 {
    return @backingInt(suh) | (@backingInt(svh) << 2) |
        (@backingInt(scale) << 4) | (@backingInt(bias) << 6);
}

/// N is 2*I for gate_up and K for down. Trellis is raw int16/uint16
/// [input_width/16][output_width/16][8*rate_x2] [bit patterns only],
/// and rate_x2 is one of 2,3,4,5,6,7,8,10,12,14,16.
/// `suh` is one element per input and `svh`, `scale`, `bias` per output.
/// `scale`/`bias` missing means one/zero, respectively.
pub const Matrix = extern struct {
    trellis: u32,
    suh: u32,
    svh: u32,
    scale: u32 = missing_offset,
    bias: u32 = missing_offset,
    rate_x2: u32,
    formats: u32 = 0,

    /// Layout required by the aligned FP16 kernels, independent of the rate.
    /// The caller validates the rate, projection shapes, shard and bounds.
    pub fn alignedF16Layout(self: Matrix) bool {
        return self.formats == 0 and self.bias == missing_offset and
            (self.trellis & 3) == 0 and ((self.suh | self.svh | self.scale) & 1) == 0;
    }
};

pub const ProjectionParams = extern struct {
    k: u32,
    n: u32,
    matrix: Matrix,
};

pub const ProjectionGroup = extern struct {
    rows: u32,
    count: u32,
    input_width: u32,
    output_width: u32,
    projections: [3]ProjectionParams,
};

pub const Expert = extern struct {
    gate_up: Matrix,
    down: Matrix,
};

pub const SharedParams = extern struct {
    gate: Matrix,
    up: Matrix,
    down: Matrix,

    pub const dot_count = 8193;
    pub const dot_groups = 129;
    pub const down_groups = 16;
};

pub const MoeParams = extern struct {
    k: u32,
    i: u32,
    expert_count: u32,
    flags: u32 = 0,

    pub const add_shared: u32 = 1;
    pub const top_k = 8;

    pub fn parts(self: MoeParams) u32 {
        return @min(self.k / 128, 4);
    }
};

comptime {
    if (@sizeOf(Matrix) != 28 or @sizeOf(ProjectionParams) != 36 or
        @sizeOf(ProjectionGroup) != 124 or @sizeOf(Expert) != 56 or @sizeOf(MoeParams) != 16 or @sizeOf(SharedParams) != 84)
        @compileError("EXL3 Metal ABI layout changed");
}

test "EXL3 Metal ABI encodes fields in shader order" {
    const std = @import("std");
    const matrix: Matrix = .{
        .trellis = 101,
        .suh = 43,
        .svh = 68,
        .rate_x2 = 5,
        .formats = format(.f16, .bf16, .f32, .f32),
    };
    const projection: ProjectionParams = .{ .k = 2048, .n = 512, .matrix = matrix };
    const words = std.mem.bytesAsValue([9]u32, std.mem.asBytes(&projection)).*;
    try std.testing.expectEqual([_]u32{ 2048, 512, 101, 43, 68, 0xffffffff, 0xffffffff, 5, 0xa4 }, words);
    const moe: MoeParams = .{ .k = 2048, .i = 512, .expert_count = 256, .flags = MoeParams.add_shared };
    const moe_words = std.mem.bytesAsValue([4]u32, std.mem.asBytes(&moe)).*;
    try std.testing.expectEqual([_]u32{ 2048, 512, 256, 1 }, moe_words);
    try std.testing.expectEqual(@as(u32, 4), moe.parts());
}

test "EXL3 aligned FP16 layout accepts both 4 and 5 bpw without relaxing metadata constraints" {
    const expect = @import("std").testing.expect;
    for ([_]u32{ 8, 10 }) |rate| {
        var matrix: Matrix = .{ .trellis = 0, .suh = 2, .svh = 4, .scale = 6, .rate_x2 = rate };
        try expect(matrix.alignedF16Layout());
        matrix.trellis = 2;
        try expect(!matrix.alignedF16Layout());
        matrix.trellis = 4;
        matrix.scale = missing_offset;
        try expect(!matrix.alignedF16Layout());
        matrix.scale = 6;
        matrix.bias = 8;
        try expect(!matrix.alignedF16Layout());
        matrix.bias = missing_offset;
        matrix.formats = format(.f16, .bf16, .f16, .f16);
        try expect(!matrix.alignedF16Layout());
    }
}
