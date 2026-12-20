const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vk");
const dispatch_api = @import("dispatch.zig");
const common = @import("common.zig");
const alloc = common.allocator;
const io = common.io;
const report = common.report;
const max_bindings = common.max_bindings;
const lanes = common.lanes;

pub const Kernel = enum {
    fwht,
    swiglu,
    rms,
    qmm,
    exl3_had,
    exl3_qmm,
    exl3_quant,
    gdn,
    exl3_qmm_rows4,
    exl3_qmm_rows9,
    exl3_fused1,
    exl3_fused4,
    exl3_fused8,
    exl3_qmm_bias,
    exl3_qmm_rows4_bias,
    exl3_qmm_rows9_bias,
    exl3_fused1_bias,
    exl3_fused4_bias,
    exl3_fused8_bias,
    exl3_dense_dot_r3,
    exl3_dense_dot_r4,
    exl3_dense_dot_r5,
    exl3_dense_dot_r6,
    exl3_dense_dot_r7,
    exl3_dense_dot_r8,
    exl3_dense_dot_r10,
    exl3_dense_finish,
    exl3_dense_finish_bias,
    rmsnorm,
    rope_mrope,
    sdpa_decode,
    gemv_bf16,
    qmm_dense_affine,
    hc_gated_residual,
    hc_gated_residual_batch,
    hc_gated_residual_concat,
    swiglu_split,
    round_bf16,
    pointwise,
    gdn_batch,
    kv_append,
    vec_ops,
    topk_router,
    tensor_copy,
    gdn_conv,
    feature_mix,
    mla_pack,
    sdpa_stream,
    rmsnorm_gemv_bf16,
    rmsnorm_qmm_affine,
    fused_moe_in_sram_affine,
    lm_head_argmax,
    lm_head_argmax_final,
    lm_head_argmax_bf16,
    lm_head_argmax_q6,
    lm_head_argmax_q8,
    lm_head_logits,
    lm_head_logits_bf16,
    lm_head_logits_q6,
    lm_head_logits_q8,
    lm_head_quantize_q6,
    lm_head_quantize_q8,
    fused_moe_in_sram_exl3,
    fused_moe_in_sram_exl3_split,
    fused_moe_indexed_affine,
    indexed_exl3_had,
    indexed_exl3_dot,
    indexed_exl3_activate,
    indexed_exl3_down,
    indexed_exl3_reduce,
    exl3_fused1_r3,
    exl3_fused1_r4,
    exl3_fused1_r5,
    exl3_fused1_r6,
    exl3_fused1_r7,
    exl3_fused1_r8,
    exl3_fused1_r10,
    exl3_fused4_r3,
    exl3_fused4_r4,
    exl3_fused4_r5,
    exl3_fused4_r6,
    exl3_fused4_r7,
    exl3_fused4_r8,
    exl3_fused4_r10,
    exl3_fused8_r3,
    exl3_fused8_r4,
    exl3_fused8_r5,
    exl3_fused8_r6,
    exl3_fused8_r7,
    exl3_fused8_r8,
    exl3_fused8_r10,
    exl3_fused1_bias_r3,
    exl3_fused1_bias_r4,
    exl3_fused1_bias_r5,
    exl3_fused1_bias_r6,
    exl3_fused1_bias_r7,
    exl3_fused1_bias_r8,
    exl3_fused1_bias_r10,
    exl3_fused4_bias_r3,
    exl3_fused4_bias_r4,
    exl3_fused4_bias_r5,
    exl3_fused4_bias_r6,
    exl3_fused4_bias_r7,
    exl3_fused4_bias_r8,
    exl3_fused4_bias_r10,
    exl3_fused8_bias_r3,
    exl3_fused8_bias_r4,
    exl3_fused8_bias_r5,
    exl3_fused8_bias_r6,
    exl3_fused8_bias_r7,
    exl3_fused8_bias_r8,
    exl3_fused8_bias_r10,
    deepseek_v41_attention,
    qwen_hc_norm,
    qwen_hc_down,
    qwen_hc_up,
    qwen_hc_residual,
    qwen_nano_qsa_prepare,
    qwen_nano_qsa_decode,
    qwen_nano_qsa_prepare_q8,
    qwen_nano_qsa_decode_q8,
    qwen_nano_qsa_prepare_q4,
    qwen_nano_qsa_decode_q4,
    qwen_nano_gdn_prepare,
    qwen_nano_gdn_recur,
    qwen_nano_gdn_rms,
    qwen_nano_gdn_recur_rms,
    qwen_nano_gdn_step,
    qwen_nano_gdn_sequence,
    qwen_hc_residual_norm,
    lm_head_argmax_rows,
    lm_head_argmax_rows_final,
    lm_head_argmax_rows_bf16,
    lm_head_argmax_rows_q6,
    lm_head_argmax_rows_q8,
    gemv_bf16_rows,
    indexed_exl3_reduce_shared,
    indexed_exl3_reduce_shared_dot,
    exl3_dense_dot_rows_r3,
    exl3_dense_dot_rows_r4,
    exl3_dense_dot_rows_r5,
    exl3_dense_dot_rows_r6,
    exl3_dense_dot_rows_r7,
    exl3_dense_dot_rows_r8,
    exl3_dense_dot_rows_r10,
    exl3_dense_multi_dot,
    exl3_dense_multi_dot_rows,
    exl3_dense_multi_side_dot,
    exl3_dense_multi_side_dot_rows,
    exl3_dense_multi_finish,
    qwen_hc_down_single,
    qwen_hc_down_simd32,
    qwen_hc_up_single,
    indexed_exl3_dot_single,
    indexed_exl3_dot_had_single,
    indexed_exl3_down_single,
    exl3_dense_dot_r2,
    exl3_dense_dot_r12,
    exl3_dense_dot_rows_r2,
    exl3_dense_dot_rows_r12,
    exl3_fused1_r2,
    exl3_fused1_r12,
    exl3_fused4_r2,
    exl3_fused4_r12,
    exl3_fused8_r2,
    exl3_fused8_r12,
    exl3_fused1_bias_r2,
    exl3_fused1_bias_r12,
    exl3_fused4_bias_r2,
    exl3_fused4_bias_r12,
    exl3_fused8_bias_r2,
    exl3_fused8_bias_r12,
};
pub const deepseek_v41_push_bytes = 8 * @sizeOf(u32);
const deepseek_v41_lanes = 32;
const KvAppendPush = extern struct { key_words: u32, value_words: u32, pos: u32 };
const VecPush = extern struct { count: u32, width: u32, streams: u32, op: u32, modes: u32, index: u32 };
const RouterPush = extern struct { experts: u32, top_k: u32, mode: u32, normalize: u32, stride: u32 };
const CopyPush = extern struct { count: u32, width: u32, src_stride: u32, dst_stride: u32, src_start: u32, dst_start: u32, clear: u32 };
const ConvPush = extern struct { width: u32, taps: u32, has_history: u32, mode: u32, dilation: u32 };
const FeaturePush = extern struct { width: u32, signed_sqrt: u32, round_bf16: u32 };
const MlaPush = extern struct { count: u32, heads: u32, nope: u32, rope: u32, value: u32 };
const PointwisePush = extern struct { count: u32, width: u32, stride: u32, start: u32, modes: u32, op: u32 };
const Exl3BatchPush = extern struct { qmm: common.Exl3Push, rows: u32, rounding: u32 = 0 };
const IndexedExl3Push = extern struct { moe: common.IndexedMoePush, parts: u32 };
const ArgmaxRowsPush = extern struct { head: common.ArgmaxPush, rows: u32, pair_stride: u32 };
const GdnPush = extern struct { dk: u32, dv: u32, hv: u32, repeat_factor: u32, precision: u32 };
// Fixed resident layout shared with qwen_nano.glsl and qwen4_vulkan.zig.
const Nano = struct {
    const q_heads = 16;
    const kv_heads = 2;
    const qsa_dim = 256;
    const rotary = 64;
    const q_width = q_heads * qsa_dim;
    const kv_width = kv_heads * qsa_dim;
    const gdn_dim = 128;
    const gdn_heads = 32;
    const gdn_y = gdn_heads * gdn_dim;
    const gdn_qkv = 2 * 16 * gdn_dim + gdn_y;
    const gdn_packed = gdn_qkv + 2 * gdn_heads;
};

pub const NanoKv = enum(u8) {
    bf16 = 16, // Keep the original cache: one BF16-rounded FP32 word per value.
    q8 = 8,
    q4 = 4,

    pub fn fromBits(bits: u8) error{InvalidKvBits}!NanoKv {
        return switch (bits) {
            16 => .bf16,
            8 => .q8,
            4 => .q4,
            else => error.InvalidKvBits,
        };
    }

    /// Bytes per token in one K or V buffer. Packed heads match Metal:
    /// one BF16 scale per 32 values, followed by Q8 bytes or Q4 nibbles.
    pub fn tokenBytes(self: NanoKv) usize {
        return switch (self) {
            .bf16 => Nano.kv_width * @sizeOf(f32),
            .q8, .q4 => Nano.kv_width * (@as(usize, @backingInt(self))) / 8 + Nano.kv_width / 32 * @sizeOf(u16),
        };
    }

    fn prepareKernel(self: NanoKv) Kernel {
        return switch (self) {
            .bf16 => .qwen_nano_qsa_prepare,
            .q8 => .qwen_nano_qsa_prepare_q8,
            .q4 => .qwen_nano_qsa_prepare_q4,
        };
    }

    fn decodeKernel(self: NanoKv) Kernel {
        return switch (self) {
            .bf16 => .qwen_nano_qsa_decode,
            .q8 => .qwen_nano_qsa_decode_q8,
            .q4 => .qwen_nano_qsa_decode_q4,
        };
    }
};

const SpecTable = std.enums.EnumArray(Kernel, Spec);
const fixed_exl3_rates = @import("build_options").exl3_fixed_rates;
const fused_exl3_kernels = [_]Kernel{ .exl3_fused1, .exl3_fused4, .exl3_fused8, .exl3_fused1_bias, .exl3_fused4_bias, .exl3_fused8_bias };
const DenseExl3Push = extern struct { qmm: common.Exl3Push, parts: u32, rounding: u32 };
const DenseExl3RowsPush = extern struct { dense: DenseExl3Push, rows: u32 };
const DenseExl3MultiPush = extern struct { group: DenseExl3RowsPush, n0: u32, n1: u32, swiglu: u32, side_cols: u32 };
const GemvRowsPush = extern struct { gemv: common.GemvPush, rows: u32 };
const dense_exl3_kernels = denseExl3Kernels("exl3_dense_dot");
const dense_exl3_rows_kernels = denseExl3Kernels("exl3_dense_dot_rows");

fn denseExl3Kernels(comptime prefix: []const u8) [fixed_exl3_rates.len]Kernel {
    var result: [fixed_exl3_rates.len]Kernel = undefined;
    for (fixed_exl3_rates, &result) |rate, *kernel|
        kernel.* = @field(Kernel, prefix ++ exl3RateSuffix(rate));
    return result;
}
const fixed_exl3_kernels = blk: {
    var result: [fused_exl3_kernels.len][fixed_exl3_rates.len]Kernel = undefined;
    for (fused_exl3_kernels, &result) |base, *variants| {
        for (fixed_exl3_rates, variants) |rate, *kernel| {
            kernel.* = @field(Kernel, @tagName(base) ++ exl3RateSuffix(rate));
        }
    }
    break :blk result;
};
const specs = addFixedExl3Specs(SpecTable.initDefault(.{ .filename = "", .bindings = 0, .push_bytes = 0 }, .{
    .fwht = .{ .filename = "fwht64_signed.spv", .bindings = 3, .push_bytes = 0 },
    .swiglu = .{ .filename = "fused_swiglu.spv", .bindings = 2, .push_bytes = @sizeOf(u32) },
    .rms = .{ .filename = "fused_rmsnorm_gated_sigmoid.spv", .bindings = 4, .push_bytes = @sizeOf(common.RmsPush) },
    .qmm = .{ .filename = "qmm_herow2_affine.spv", .bindings = 5, .push_bytes = @sizeOf(common.QmmPush) },
    .exl3_had = .{ .filename = "exl3_had128.spv", .bindings = 3, .push_bytes = @sizeOf(u32) },
    .exl3_qmm = .{ .filename = "exl3_mul1_qmm.spv", .bindings = 5, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_quant = .{ .filename = "exl3_quantize_tiles.spv", .bindings = 4, .push_bytes = @sizeOf(u32) },
    .gdn = .{ .filename = "gdn_decode_step.spv", .bindings = 5, .push_bytes = @sizeOf(GdnPush) },
    .exl3_qmm_rows4 = .{ .filename = "exl3_mul1_qmm_rows4.spv", .bindings = 5, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_qmm_rows9 = .{ .filename = "exl3_mul1_qmm_rows9.spv", .bindings = 5, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_fused1 = .{ .filename = "exl3_mul1_qmm_fused1.spv", .bindings = 6, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_fused4 = .{ .filename = "exl3_mul1_qmm_fused4.spv", .bindings = 6, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_fused8 = .{ .filename = "exl3_mul1_qmm_fused8.spv", .bindings = 6, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_qmm_bias = .{ .filename = "exl3_mul1_qmm_bias.spv", .bindings = 6, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_qmm_rows4_bias = .{ .filename = "exl3_mul1_qmm_rows4_bias.spv", .bindings = 6, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_qmm_rows9_bias = .{ .filename = "exl3_mul1_qmm_rows9_bias.spv", .bindings = 6, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_fused1_bias = .{ .filename = "exl3_mul1_qmm_fused1_bias.spv", .bindings = 7, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_fused4_bias = .{ .filename = "exl3_mul1_qmm_fused4_bias.spv", .bindings = 7, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_fused8_bias = .{ .filename = "exl3_mul1_qmm_fused8_bias.spv", .bindings = 7, .push_bytes = @sizeOf(Exl3BatchPush) },
    .exl3_dense_finish = .{ .filename = "exl3_mul1_qmm_dense_finish.spv", .bindings = 4, .push_bytes = @sizeOf(DenseExl3Push) },
    .exl3_dense_finish_bias = .{ .filename = "exl3_mul1_qmm_dense_finish_bias.spv", .bindings = 5, .push_bytes = @sizeOf(DenseExl3Push) },
    .exl3_dense_multi_dot = .{ .filename = "exl3_mul1_qmm_dense_multi_dot_r8.spv", .bindings = 8, .push_bytes = @sizeOf(DenseExl3MultiPush) },
    .exl3_dense_multi_dot_rows = .{ .filename = "exl3_mul1_qmm_dense_multi_dot_rows_r8.spv", .bindings = 8, .push_bytes = @sizeOf(DenseExl3MultiPush) },
    .exl3_dense_multi_side_dot = .{ .filename = "exl3_mul1_qmm_dense_multi_side_dot_r8.spv", .bindings = 10, .push_bytes = @sizeOf(DenseExl3MultiPush) },
    .exl3_dense_multi_side_dot_rows = .{ .filename = "exl3_mul1_qmm_dense_multi_side_dot_rows_r8.spv", .bindings = 10, .push_bytes = @sizeOf(DenseExl3MultiPush) },
    .exl3_dense_multi_finish = .{ .filename = "exl3_mul1_qmm_dense_multi_finish.spv", .bindings = 10, .push_bytes = @sizeOf(DenseExl3MultiPush) },
    .rmsnorm = .{ .filename = "rmsnorm.spv", .bindings = 3, .push_bytes = @sizeOf(common.RmsNormPush) },
    .rope_mrope = .{ .filename = "rope_mrope.spv", .bindings = 4, .push_bytes = @sizeOf(common.RopePush) },
    .sdpa_decode = .{ .filename = "sdpa_decode.spv", .bindings = 4, .push_bytes = @sizeOf(common.SdpaPush) },
    .gemv_bf16 = .{ .filename = "gemv_bf16.spv", .bindings = 3, .push_bytes = @sizeOf(common.GemvPush) },
    .gemv_bf16_rows = .{ .filename = "gemv_bf16_rows.spv", .bindings = 3, .push_bytes = @sizeOf(GemvRowsPush) },
    .qmm_dense_affine = .{ .filename = "qmm_dense_affine.spv", .bindings = 5, .push_bytes = @sizeOf(common.DensePush) },
    .hc_gated_residual = .{ .filename = "hc_gated_residual.spv", .bindings = 6, .push_bytes = @sizeOf(common.HcPush) },
    .hc_gated_residual_batch = .{ .filename = "hc_gated_residual_batch.spv", .bindings = 8, .push_bytes = @sizeOf(common.HcBatchPush) },
    .hc_gated_residual_concat = .{ .filename = "hc_gated_residual_concat.spv", .bindings = 7, .push_bytes = @sizeOf(common.HcBatchPush) },
    .swiglu_split = .{ .filename = "fused_swiglu_split.spv", .bindings = 3, .push_bytes = @sizeOf(u32) },
    .round_bf16 = .{ .filename = "round_bf16.spv", .bindings = 2, .push_bytes = @sizeOf(u32) },
    .pointwise = .{ .filename = "pointwise.spv", .bindings = 3, .push_bytes = @sizeOf(PointwisePush) },
    .gdn_batch = .{ .filename = "gdn_decode_step_batch.spv", .bindings = 8, .push_bytes = @sizeOf(GdnPush) },
    .kv_append = .{ .filename = "kv_append.spv", .bindings = 4, .push_bytes = @sizeOf(KvAppendPush) },
    .vec_ops = .{ .filename = "vec_ops.spv", .bindings = 4, .push_bytes = @sizeOf(VecPush) },
    .topk_router = .{ .filename = "topk_router.spv", .bindings = 4, .push_bytes = @sizeOf(RouterPush) },
    .tensor_copy = .{ .filename = "tensor_copy.spv", .bindings = 2, .push_bytes = @sizeOf(CopyPush) },
    .gdn_conv = .{ .filename = "gdn_conv.spv", .bindings = 5, .push_bytes = @sizeOf(ConvPush) },
    .feature_mix = .{ .filename = "feature_mix.spv", .bindings = 4, .push_bytes = @sizeOf(FeaturePush) },
    .mla_pack = .{ .filename = "mla_pack.spv", .bindings = 4, .push_bytes = @sizeOf(MlaPush) },
    .sdpa_stream = .{ .filename = "sdpa_stream.spv", .bindings = 5, .push_bytes = @sizeOf(common.SdpaStreamPush) },
    .rmsnorm_gemv_bf16 = .{ .filename = "rmsnorm_gemv_bf16.spv", .bindings = 4, .push_bytes = @sizeOf(common.RmsGemvPush) },
    .rmsnorm_qmm_affine = .{ .filename = "rmsnorm_qmm_affine.spv", .bindings = 6, .push_bytes = @sizeOf(common.RmsQmmPush) },
    .fused_moe_in_sram_affine = .{ .filename = "fused_moe_in_sram_affine.spv", .bindings = 10, .push_bytes = @sizeOf(common.ExpertPush) },
    .lm_head_argmax = .{ .filename = "lm_head_argmax.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_argmax_final = .{ .filename = "lm_head_argmax_final.spv", .bindings = 2, .push_bytes = @sizeOf(u32) },
    .lm_head_argmax_bf16 = .{ .filename = "lm_head_argmax_bf16.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_argmax_q6 = .{ .filename = "lm_head_argmax_q6.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_argmax_q8 = .{ .filename = "lm_head_argmax_q8.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_logits = .{ .filename = "lm_head_logits.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_logits_bf16 = .{ .filename = "lm_head_logits_bf16.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_logits_q6 = .{ .filename = "lm_head_logits_q6.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_logits_q8 = .{ .filename = "lm_head_logits_q8.spv", .bindings = 5, .push_bytes = @sizeOf(common.ArgmaxPush) },
    .lm_head_quantize_q6 = .{ .filename = "lm_head_quantize_q6.spv", .bindings = 5, .push_bytes = @sizeOf(u32) },
    .lm_head_quantize_q8 = .{ .filename = "lm_head_quantize_q8.spv", .bindings = 5, .push_bytes = @sizeOf(u32) },
    .fused_moe_in_sram_exl3 = .{ .filename = "fused_moe_in_sram_exl3.spv", .bindings = 10, .push_bytes = @sizeOf(common.Exl3ExpertPush) },
    .fused_moe_in_sram_exl3_split = .{ .filename = "fused_moe_in_sram_exl3_split.spv", .bindings = 14, .push_bytes = @sizeOf(common.Exl3ExpertPush) },
    .fused_moe_indexed_affine = .{ .filename = "fused_moe_indexed_affine.spv", .bindings = 9, .push_bytes = @sizeOf(common.IndexedMoePush) },
    .indexed_exl3_had = .{ .filename = "indexed_exl3_had.spv", .bindings = 7, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_dot = .{ .filename = "indexed_exl3_dot.spv", .bindings = 7, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_activate = .{ .filename = "indexed_exl3_activate.spv", .bindings = 7, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_down = .{ .filename = "indexed_exl3_down.spv", .bindings = 8, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_dot_single = .{ .filename = "indexed_exl3_dot_single.spv", .bindings = 7, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_dot_had_single = .{ .filename = "indexed_exl3_dot_had_single.spv", .bindings = 7, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_down_single = .{ .filename = "indexed_exl3_down_single.spv", .bindings = 8, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_reduce = .{ .filename = "indexed_exl3_reduce.spv", .bindings = 2, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_reduce_shared = .{ .filename = "indexed_exl3_reduce_shared.spv", .bindings = 4, .push_bytes = @sizeOf(IndexedExl3Push) },
    .indexed_exl3_reduce_shared_dot = .{ .filename = "indexed_exl3_reduce_shared_dot.spv", .bindings = 6, .push_bytes = @sizeOf(IndexedExl3Push) },
    .deepseek_v41_attention = .{ .filename = "deepseek_v41_attention.spv", .bindings = 6, .push_bytes = deepseek_v41_push_bytes },
    .qwen_hc_norm = .{ .filename = "qwen_hc_norm.spv", .bindings = 3, .push_bytes = 0 },
    .qwen_hc_down = .{ .filename = "qwen_hc_down.spv", .bindings = 4, .push_bytes = @sizeOf(u32) },
    .qwen_hc_up = .{ .filename = "qwen_hc_up.spv", .bindings = 4, .push_bytes = @sizeOf(u32) },
    .qwen_hc_down_single = .{ .filename = "qwen_hc_down_single.spv", .bindings = 4, .push_bytes = @sizeOf(u32) },
    .qwen_hc_down_simd32 = .{ .filename = "qwen_hc_down_simd32.spv", .bindings = 4, .push_bytes = @sizeOf(u32) },
    .qwen_hc_up_single = .{ .filename = "qwen_hc_up_single.spv", .bindings = 4, .push_bytes = @sizeOf(u32) },
    .qwen_hc_residual = .{ .filename = "qwen_hc_residual.spv", .bindings = 3, .push_bytes = 0 },
    .qwen_nano_qsa_prepare = .{ .filename = "qwen_nano_qsa_prepare.spv", .bindings = 8, .push_bytes = @sizeOf(u32) },
    .qwen_nano_qsa_decode = .{ .filename = "qwen_nano_qsa_decode.spv", .bindings = 6, .push_bytes = @sizeOf(u32) },
    .qwen_nano_qsa_prepare_q8 = .{ .filename = "qwen_nano_qsa_prepare_q8.spv", .bindings = 8, .push_bytes = @sizeOf(u32) },
    .qwen_nano_qsa_decode_q8 = .{ .filename = "qwen_nano_qsa_decode_q8.spv", .bindings = 6, .push_bytes = @sizeOf(u32) },
    .qwen_nano_qsa_prepare_q4 = .{ .filename = "qwen_nano_qsa_prepare_q4.spv", .bindings = 8, .push_bytes = @sizeOf(u32) },
    .qwen_nano_qsa_decode_q4 = .{ .filename = "qwen_nano_qsa_decode_q4.spv", .bindings = 6, .push_bytes = @sizeOf(u32) },
    .qwen_nano_gdn_prepare = .{ .filename = "qwen_nano_gdn_prepare.spv", .bindings = 8, .push_bytes = @sizeOf(u32) },
    .qwen_nano_gdn_recur = .{ .filename = "qwen_nano_gdn_recur.spv", .bindings = 3, .push_bytes = @sizeOf(u32) },
    .qwen_nano_gdn_rms = .{ .filename = "qwen_nano_gdn_rms.spv", .bindings = 4, .push_bytes = @sizeOf(common.RmsPush) },
    .qwen_nano_gdn_recur_rms = .{ .filename = "qwen_nano_gdn_recur_rms.spv", .bindings = 6, .push_bytes = @sizeOf(u32) },
    .qwen_nano_gdn_step = .{ .filename = "qwen_nano_gdn_step.spv", .bindings = 11, .push_bytes = @sizeOf(u32) },
    .qwen_nano_gdn_sequence = .{ .filename = "qwen_nano_gdn_sequence.spv", .bindings = 11, .push_bytes = 2 * @sizeOf(u32) },
    .qwen_hc_residual_norm = .{ .filename = "qwen_hc_residual_norm.spv", .bindings = 5, .push_bytes = 0 },
    .lm_head_argmax_rows = .{ .filename = "lm_head_argmax_rows.spv", .bindings = 5, .push_bytes = @sizeOf(ArgmaxRowsPush) },
    .lm_head_argmax_rows_final = .{ .filename = "lm_head_argmax_rows_final.spv", .bindings = 2, .push_bytes = @sizeOf(u32) },
    .lm_head_argmax_rows_bf16 = .{ .filename = "lm_head_argmax_rows_bf16.spv", .bindings = 5, .push_bytes = @sizeOf(ArgmaxRowsPush) },
    .lm_head_argmax_rows_q6 = .{ .filename = "lm_head_argmax_rows_q6.spv", .bindings = 5, .push_bytes = @sizeOf(ArgmaxRowsPush) },
    .lm_head_argmax_rows_q8 = .{ .filename = "lm_head_argmax_rows_q8.spv", .bindings = 5, .push_bytes = @sizeOf(ArgmaxRowsPush) },
}));
const Spec = struct { filename: []const u8, bindings: u32, push_bytes: u32 };

fn exl3RateSuffix(comptime rate: u32) []const u8 {
    const r: u8 = @intCast(rate);
    if (r >= 10) return &.{ '_', 'r', '0' + r / 10, '0' + r % 10 };
    return &.{ '_', 'r', '0' + r };
}

fn addFixedExl3Specs(base_specs: SpecTable) SpecTable {
    var table = base_specs;
    for (fused_exl3_kernels, fixed_exl3_kernels) |base, variants| {
        for (variants, fixed_exl3_rates) |kernel, rate| {
            var spec = table.get(base);
            spec.filename = spec.filename[0 .. spec.filename.len - ".spv".len] ++ exl3RateSuffix(rate) ++ ".spv";
            table.set(kernel, spec);
        }
    }
    for (dense_exl3_kernels, dense_exl3_rows_kernels, fixed_exl3_rates) |kernel, rows_kernel, rate| {
        table.set(kernel, .{
            .filename = "exl3_mul1_qmm_dense_dot" ++ exl3RateSuffix(rate) ++ ".spv",
            .bindings = 4,
            .push_bytes = @sizeOf(DenseExl3Push),
        });
        table.set(rows_kernel, .{
            .filename = "exl3_mul1_qmm_dense_dot_rows" ++ exl3RateSuffix(rate) ++ ".spv",
            .bindings = 4,
            .push_bytes = @sizeOf(DenseExl3RowsPush),
        });
    }
    for (table.values) |spec| if (spec.filename.len == 0) @compileError("Missing Vulkan shader spec");
    return table;
}
const moe_stages = [_]Kernel{ .fwht, .qmm, .swiglu, .fwht, .qmm };
const pipeline_count = specs.values.len;
const required_pipeline_count = @backingInt(Kernel.exl3_quant); // remaining pipelines are loaded on demand
const quant_length = 256;
const quant_suffixes = 1024;
const quant_trace_bytes = quant_length * quant_suffixes * @sizeOf(u16);
const quant_lanes = 256;
// Each tile needs 512 KiB of trace. Leave room below 64 MiB for the
// chunk's inputs and outputs, and clamp again to the device limits below.
const quant_chunk_tiles = 127;
const signs_bytes = lanes * @sizeOf(f32);
// Per-recording cap bounds descriptor/command metadata even if a caller
// forgets to end a batch. No descriptor sets are updated after recording.
const batch_max_dispatches = 65536;
const batch_sets_per_pool = 256;
const storage_usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
const transfer_usage = vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
const compute_stage = vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
const transfer_stage = vk.VK_PIPELINE_STAGE_TRANSFER_BIT;
const host_stage = vk.VK_PIPELINE_STAGE_HOST_BIT;
const portability_enumeration = "VK_KHR_portability_enumeration";
const portability_subset = "VK_KHR_portability_subset";
const cooperative_matrix = "VK_KHR_cooperative_matrix";
const driver_env = "VK_ICD_FILENAMES";
const api_1_1 = (1 << 22) | (1 << 12);

fn info(comptime T: type, stype: vk.VkStructureType) T {
    var result = std.mem.zeroes(T);
    result.sType = stype;
    return result;
}

fn check(result: vk.VkResult, operation: []const u8) common.Failure!void {
    if (result != vk.VK_SUCCESS) return report("{s} failed (VkResult {d})", .{ operation, result });
}

fn enumerate(comptime T: type, query: anytype, prefix: anytype) ![]T {
    for (0..8) |_| {
        var count: u32 = 0;
        try check(@call(.auto, query, prefix ++ .{ &count, null }), @typeName(T));
        if (count == 0) return &.{};
        const list = try alloc.alloc(T, count);
        errdefer alloc.free(list);
        const result = @call(.auto, query, prefix ++ .{ &count, list.ptr });
        if (result == vk.VK_INCOMPLETE) {
            alloc.free(list);
            continue;
        }
        try check(result, @typeName(T));
        return try alloc.realloc(list, count);
    }
    return report("Vulkan enumeration did not stabilize: {s}", .{@typeName(T)});
}

fn hasExtension(extensions: []const vk.VkExtensionProperties, name: []const u8) bool {
    for (extensions) |ext| {
        if (std.mem.eql(u8, std.mem.sliceTo(&ext.extensionName, 0), name)) return true;
    }
    return false;
}

const Candidate = struct {
    device: vk.VkPhysicalDevice,
    properties: vk.VkPhysicalDeviceProperties,
    memory: vk.VkPhysicalDeviceMemoryProperties,
    subgroup_size: u32,
    family: u32,
    timestamp_bits: u32,
    score: u8,

    fn better(_: void, a: Candidate, b: Candidate) bool {
        return a.score > b.score;
    }

    fn probe(instance_api: *const dispatch_api.Instance, device: vk.VkPhysicalDevice) !?Candidate {
        var subgroup = info(vk.VkPhysicalDeviceSubgroupProperties, vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
        var props = info(vk.VkPhysicalDeviceProperties2, vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        props.pNext = &subgroup;
        instance_api.vkGetPhysicalDeviceProperties2(device, &props);
        // SPIR-V classifies OpGroupNonUniformShuffleXor as Shuffle, not ShuffleRelative.
        const required = vk.VK_SUBGROUP_FEATURE_BASIC_BIT | vk.VK_SUBGROUP_FEATURE_SHUFFLE_BIT | vk.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        const limits = props.properties.limits;
        if (props.properties.apiVersion < api_1_1 or
            subgroup.supportedStages & vk.VK_SHADER_STAGE_COMPUTE_BIT == 0 or
            subgroup.supportedOperations & required != required or
            !std.math.isPowerOfTwo(subgroup.subgroupSize) or
            limits.maxComputeWorkGroupInvocations < lanes or limits.maxComputeWorkGroupSize[0] < lanes or
            limits.maxPerStageDescriptorStorageBuffers < common.required_bindings or
            limits.maxDescriptorSetStorageBuffers < common.required_bindings)
            return null;

        var memory: vk.VkPhysicalDeviceMemoryProperties = undefined;
        instance_api.vkGetPhysicalDeviceMemoryProperties(device, &memory);
        for (memory.memoryTypes[0..memory.memoryTypeCount]) |mem| {
            if (usableMemory(mem.propertyFlags) and mem.propertyFlags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0) break;
        } else return null;

        var count: u32 = 0;
        instance_api.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, null);
        if (count == 0) return null;
        const families = try alloc.alloc(vk.VkQueueFamilyProperties, count);
        defer alloc.free(families);
        instance_api.vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.ptr);
        var family: ?u32 = null;
        for (families[0..count], 0..) |q, i| {
            if (q.queueCount == 0 or q.queueFlags & vk.VK_QUEUE_COMPUTE_BIT == 0) continue;
            const dedicated = q.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT == 0;
            if (family == null or dedicated) family = @intCast(i);
            if (dedicated) break;
        }
        const selected = family orelse return null;
        return .{
            .device = device,
            .properties = props.properties,
            .memory = memory,
            .subgroup_size = subgroup.subgroupSize,
            .family = selected,
            .timestamp_bits = families[selected].timestampValidBits,
            .score = switch (props.properties.deviceType) {
                vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 4,
                vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 3,
                vk.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 2,
                vk.VK_PHYSICAL_DEVICE_TYPE_CPU => 1,
                else => 0,
            },
        };
    }
};

fn deviceCaps(instance_api: *const dispatch_api.Instance, physical: vk.VkPhysicalDevice, extensions: []const vk.VkExtensionProperties) u32 {
    if (!hasExtension(extensions, cooperative_matrix)) return 0;
    if (@hasDecl(vk, "VkPhysicalDeviceCooperativeMatrixFeaturesKHR")) {
        var coop = info(vk.VkPhysicalDeviceCooperativeMatrixFeaturesKHR, vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
        var features = info(vk.VkPhysicalDeviceFeatures2, vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
        features.pNext = &coop;
        instance_api.vkGetPhysicalDeviceFeatures2(physical, &features);
        var stages = info(vk.VkPhysicalDeviceCooperativeMatrixPropertiesKHR, vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR);
        var properties = info(vk.VkPhysicalDeviceProperties2, vk.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        properties.pNext = &stages;
        instance_api.vkGetPhysicalDeviceProperties2(physical, &properties);
        if (coop.cooperativeMatrix != 0 and stages.cooperativeMatrixSupportedStages & vk.VK_SHADER_STAGE_COMPUTE_BIT != 0)
            return 3;
    }
    return 1;
}

const Pipeline = struct {
    set_layout: vk.VkDescriptorSetLayout = nil(vk.VkDescriptorSetLayout),
    layout: vk.VkPipelineLayout = nil(vk.VkPipelineLayout),
    pipeline: vk.VkPipeline = nil(vk.VkPipeline),
    set: vk.VkDescriptorSet = nil(vk.VkDescriptorSet),

    fn destroy(p: Pipeline, api: *const dispatch_api.Device, device: vk.VkDevice) void {
        if (p.pipeline != nil(vk.VkPipeline)) api.vkDestroyPipeline(device, p.pipeline, null);
        if (p.layout != nil(vk.VkPipelineLayout)) api.vkDestroyPipelineLayout(device, p.layout, null);
        if (p.set_layout != nil(vk.VkDescriptorSetLayout)) api.vkDestroyDescriptorSetLayout(device, p.set_layout, null);
    }
};

fn nil(comptime T: type) T {
    return std.mem.zeroes(T);
}

fn usableMemory(flags: vk.VkMemoryPropertyFlags) bool {
    const special = vk.VK_MEMORY_PROPERTY_PROTECTED_BIT | vk.VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
        (if (@hasDecl(vk, "VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD")) vk.VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD else 0);
    return flags & special == 0;
}

const Placement = enum { host, local, resident, mapped_resident };
const resident_block_bytes = 64 * 1024 * 1024;
const resident_pool_max = resident_block_bytes / 2;
const resident_retry_min = 1024 * 1024;

const MemoryChoice = struct {
    index: u32,
    flags: vk.VkMemoryPropertyFlags,
    heap_size: vk.VkDeviceSize,
    score: u8,

    fn better(_: void, a: MemoryChoice, b: MemoryChoice) bool {
        return a.score > b.score or (a.score == b.score and a.index < b.index);
    }
};

const ResidentLayout = struct {
    size: vk.VkDeviceSize,
    alignment: vk.VkDeviceSize,

    fn forMemory(req: vk.VkMemoryRequirements, flags: vk.VkMemoryPropertyFlags, atom_size: vk.VkDeviceSize) ResidentLayout {
        const visible = flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0;
        const coherent = flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT != 0;
        const atom = if (visible and !coherent) atom_size else 1;
        return .{
            .size = std.mem.alignForward(vk.VkDeviceSize, req.size, atom),
            .alignment = @max(req.alignment, atom),
        };
    }
};

const Region = struct {
    start: vk.VkDeviceSize,
    end: vk.VkDeviceSize,
    next: ?*Region = null,

    fn size(r: *const Region) vk.VkDeviceSize {
        return r.end - r.start;
    }
};

const ResidentBlock = struct {
    memory_type: u32,
    memory: vk.VkDeviceMemory = nil(vk.VkDeviceMemory),
    next: ?*ResidentBlock = null,
    free: ?*Region,
    free_bound: vk.VkDeviceSize, // upper bound on the largest free region; refreshed on a miss
    live: usize = 0,

    const Fit = struct { region: *Region, offset: vk.VkDeviceSize };

    fn init(allocator: std.mem.Allocator, memory_type: u32, bytes: vk.VkDeviceSize) !ResidentBlock {
        const free = try allocator.create(Region);
        free.* = .{ .start = 0, .end = bytes };
        return .{ .memory_type = memory_type, .free = free, .free_bound = bytes };
    }

    fn reserve(block: *ResidentBlock, allocator: std.mem.Allocator, size: vk.VkDeviceSize, alignment: vk.VkDeviceSize) !?Fit {
        if (block.free_bound < size) return null;
        var largest_free: vk.VkDeviceSize = 0;
        var link = &block.free;
        while (link.*) |r| : (link = &r.next) {
            largest_free = @max(largest_free, r.size());
            const offset = std.mem.alignForward(vk.VkDeviceSize, r.start, alignment);
            if (offset > r.end or size > r.end - offset) continue;
            const start = r.start;
            const end = offset + size;
            // Include the leading alignment gap in the reservation; it returns
            // to the free list on release. A release must never allocate.
            const used = if (end == r.end) r else try allocator.create(Region);
            if (used == r) link.* = r.next else r.start = end;
            used.* = .{ .start = start, .end = end };
            block.live += 1;
            if (block.free == null) block.free_bound = 0;
            return .{ .region = used, .offset = offset };
        }
        block.free_bound = largest_free;
        return null;
    }

    fn release(block: *ResidentBlock, allocator: std.mem.Allocator, used: *Region) void {
        var link = &block.free;
        var prev: ?*Region = null;
        while (link.*) |r| : (link = &r.next) {
            if (r.start >= used.start) break;
            prev = r;
        }
        used.next = link.*;
        link.* = used;
        if (used.next) |right| {
            std.debug.assert(used.end <= right.start);
            if (used.end == right.start) {
                used.end = right.end;
                used.next = right.next;
                allocator.destroy(right);
            }
        }
        var merged = used;
        if (prev) |left| {
            std.debug.assert(left.end <= used.start);
            if (left.end == used.start) {
                left.end = used.end;
                left.next = used.next;
                allocator.destroy(used);
                merged = left;
            }
        }
        block.free_bound = @max(block.free_bound, merged.size());
        block.live -= 1;
    }

    fn destroyRegions(block: *ResidentBlock, allocator: std.mem.Allocator) void {
        std.debug.assert(block.live == 0);
        while (block.free) |r| {
            block.free = r.next;
            allocator.destroy(r);
        }
    }
};

const Buffer = struct {
    buffer: vk.VkBuffer = nil(vk.VkBuffer),
    memory: vk.VkDeviceMemory = nil(vk.VkDeviceMemory),
    capacity: usize = 0,
    mapped: ?[*]u8 = null,
    flags: vk.VkMemoryPropertyFlags = 0,
    offset: vk.VkDeviceSize = 0, // VkDeviceMemory binding/mapping offset, not a VkBuffer offset
    block: ?*ResidentBlock = null,
    region: ?*Region = null,

    fn hostVisible(b: Buffer) bool {
        return b.flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0;
    }

    fn coherent(b: Buffer) bool {
        return b.flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT != 0;
    }

    fn mappedRange(b: Buffer) vk.VkMappedMemoryRange {
        var range = info(vk.VkMappedMemoryRange, vk.VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
        range.memory = b.memory;
        // Pooled noncoherent spans have distinct, atom-aligned ranges.
        // For standalone allocations WHOLE_SIZE also covers a partial last atom.
        range.offset = b.offset;
        range.size = if (b.region) |r| r.end - b.offset else std.math.maxInt(vk.VkDeviceSize);
        return range;
    }

    fn useRegion(b: *Buffer, block: *ResidentBlock, fit: ResidentBlock.Fit) void {
        b.block = block;
        b.region = fit.region;
        b.memory = block.memory;
        b.offset = fit.offset;
    }

    fn bind(b: Buffer, bytes: usize) vk.VkDescriptorBufferInfo {
        std.debug.assert(bytes != 0 and bytes <= b.capacity);
        return .{ .buffer = b.buffer, .offset = 0, .range = bytes };
    }
};

const Resident = struct {
    storage: Buffer,
    bytes: usize, // logical size; storage capacity includes padding to a uint32
    parent: u64 = 0,
    view_offset: usize = 0,
    views: usize = 0,
    tensor_slab: bool = false,

    fn bindWeight(self: Resident, padded: usize) vk.VkDescriptorBufferInfo {
        return .{ .buffer = self.storage.buffer, .offset = self.view_offset, .range = padded };
    }
};

pub const Input = struct {
    ptr: ?[*]const u8,
    bytes: usize,
    raw_bytes: usize = 0, // metadata: only read this many bytes, then zero-pad
};

const ShaderCode = []align(@alignOf(u32)) u8;
const Code = [required_pipeline_count]ShaderCode;

fn embeddedShader(filename: []const u8) !ShaderCode {
    if (@import("build_options").embed_shaders) {
        @setEvalBranchQuota(5000);
        inline for (specs.values) |spec| {
            if (std.mem.eql(u8, spec.filename, filename)) {
                const bytes = @import("spirv").shader(spec.filename);
                const aligned = try alloc.alignedAlloc(u8, .of(u32), bytes.len);
                @memcpy(aligned, bytes);
                return aligned;
            }
        }
    }
    return report("Embedded SPIR-V unavailable: {s}", .{filename});
}

fn readShader(directory: ?[]const u8, filename: []const u8) !ShaderCode {
    const data = if (directory) |dir| blk: {
        const path = try std.fs.path.join(alloc, &.{ dir, filename });
        defer alloc.free(path);
        break :blk std.Io.Dir.cwd().readFileAllocOptions(io, path, alloc, .limited(64 * 1024 * 1024 + 1), .of(u32), null) catch |err|
            return report("Cannot read SPIR-V {s}: {s}", .{ path, @errorName(err) });
    } else try embeddedShader(filename);
    errdefer alloc.free(data);
    if (data.len < 20 or data.len % 4 != 0 or std.mem.readInt(u32, data[0..4], .little) != 0x07230203)
        return report("Invalid SPIR-V: {s}", .{filename});
    if (builtin.cpu.arch.endian() == .big) {
        for (std.mem.bytesAsSlice(u32, data)) |*word| word.* = @byteSwap(word.*);
    }
    return data;
}

fn readShaders(directory: ?[]const u8) !Code {
    var code: Code = undefined;
    var loaded: usize = 0;
    errdefer for (code[0..loaded]) |data| alloc.free(data);
    for (specs.values[0..required_pipeline_count], &code) |spec, *data| {
        data.* = try readShader(directory, spec.filename);
        loaded += 1;
    }
    return code;
}

extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
extern "c" fn unsetenv([*:0]const u8) c_int;

fn fallbackAvailable(fallback: [:0]const u8) bool {
    for ([_][*:0]const u8{ "VK_DRIVER_FILES", driver_env, "VK_ADD_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE" }) |name| {
        if (std.c.getenv(name) != null) return false;
    }
    const stat = std.Io.Dir.cwd().statFile(io, fallback, .{}) catch return false;
    return stat.kind == .file;
}

pub fn open(directory: []const u8) !*State {
    return openSource(directory, false);
}

/// The executable uses embedded SPIR-V, and does not silently select a CPU ICD.
pub fn openEmbedded() !*State {
    return openSource(null, true);
}

fn openSource(directory: ?[]const u8, require_gpu: bool) !*State {
    const code = try readShaders(directory);
    defer for (code) |data| alloc.free(data);
    return State.probe(directory, &code, require_gpu) catch |original| {
        if (builtin.os.tag != .macos or original == error.OutOfMemory) return original;
        const fallback: [:0]const u8 = @import("build_options").fallback_icd ++ "";
        if (!fallbackAvailable(fallback)) return original;
        common.ensureError(original);
        var saved: [1024]u8 = undefined;
        const message = std.mem.span(common.lastError());
        @memcpy(saved[0..message.len], message);
        // Do not change discovery if the caller supplied a loader override.
        // The global runtime lock guards this temporary override against our own
        // concurrent init calls; an external application can set its ICD itself.
        if (setenv(driver_env, fallback, 0) != 0) return original;
        defer {
            if (std.c.getenv(driver_env)) |current| {
                if (std.mem.eql(u8, std.mem.span(current), fallback)) _ = unsetenv(driver_env);
            }
        }
        common.clearError();
        return State.probe(directory, &code, require_gpu) catch |err| {
            common.ensureError(err);
            var detail: [1024]u8 = undefined;
            const text = std.mem.span(common.lastError());
            @memcpy(detail[0..text.len], text);
            return report("{s}; MoltenVK fallback: {s}", .{ saved[0..message.len], detail[0..text.len] });
        };
    };
}

const DescriptorKey = struct {
    kernel: Kernel,
    bindings: [max_bindings]vk.VkDescriptorBufferInfo,

    const Context = struct {
        pub fn hash(_: Context, key: DescriptorKey) u64 {
            var h = std.hash.Wyhash.init(@backingInt(key.kernel));
            for (key.bindings[0..specs.get(key.kernel).bindings]) |b| {
                h.update(std.mem.asBytes(&b.buffer));
                h.update(std.mem.asBytes(&b.offset));
                h.update(std.mem.asBytes(&b.range));
            }
            return h.final();
        }

        pub fn eql(_: Context, a: DescriptorKey, b: DescriptorKey) bool {
            if (a.kernel != b.kernel) return false;
            const n = specs.get(a.kernel).bindings;
            for (a.bindings[0..n], b.bindings[0..n]) |l, r|
                if (l.buffer != r.buffer or l.offset != r.offset or l.range != r.range) return false;
            return true;
        }
    };
};

/// Static graph bindings. Build before decoding and destroy before releasing
/// any referenced buffer. Push constants and dispatch geometry are not cached.
pub const BatchBindings = struct {
    pools: std.ArrayList(vk.VkDescriptorPool) = .empty,
    sets: std.HashMapUnmanaged(DescriptorKey, vk.VkDescriptorSet, DescriptorKey.Context, 80) = .empty,
    used: u32 = batch_sets_per_pool,
    sealed: bool = false,

    pub fn deinit(self: *BatchBindings, state: *State) void {
        // State retains ownership of in-flight pools until it can wait idle.
        if (!state.pending) for (self.pools.items) |pool| {
            const index = std.mem.indexOfScalar(vk.VkDescriptorPool, state.binding_pools.items, pool).?;
            _ = state.binding_pools.swapRemove(index);
            state.device_api.vkDestroyDescriptorPool(state.device, pool, null);
        };
        self.pools.deinit(alloc);
        self.sets.deinit(alloc);
        self.* = .{};
    }

    fn get(self: *BatchBindings, state: *State, kernel: Kernel, buffers: []const vk.VkDescriptorBufferInfo) !vk.VkDescriptorSet {
        var key: DescriptorKey = .{ .kernel = kernel, .bindings = @splat(nil(vk.VkDescriptorBufferInfo)) };
        @memcpy(key.bindings[0..buffers.len], buffers);
        if (self.sets.get(key)) |set| return set;
        if (self.sealed) return report("Missing pre-bound Vulkan descriptor set for {s}", .{specs.get(kernel).filename});
        try self.sets.ensureUnusedCapacity(alloc, 1);
        if (self.used == batch_sets_per_pool) {
            try self.pools.ensureUnusedCapacity(alloc, 1);
            try state.binding_pools.ensureUnusedCapacity(alloc, 1);
            const pool = try state.createBatchPool();
            state.binding_pools.appendAssumeCapacity(pool);
            self.pools.appendAssumeCapacity(pool);
            self.used = 0;
        }
        var request = info(vk.VkDescriptorSetAllocateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        request.descriptorPool = self.pools.items[self.pools.items.len - 1];
        request.descriptorSetCount = 1;
        request.pSetLayouts = &state.pipelines[@backingInt(kernel)].set_layout;
        var set: vk.VkDescriptorSet = undefined;
        try state.checkRun(state.device_api.vkAllocateDescriptorSets(state.device, &request, &set), "vkAllocateDescriptorSets (static batch)");
        self.used += 1;
        state.updateSet(set, buffers);
        self.sets.putAssumeCapacityNoClobber(key, set);
        return set;
    }
};

pub const RecordedBatch = struct {
    command: vk.VkCommandBuffer = null,
    dispatches: u32 = 0,
    barriers: u32 = 0,

    pub fn deinit(self: *RecordedBatch, state: *State) void {
        // If a wait failed, the command pool owns this buffer until teardown.
        if (self.command != null and !state.pending)
            state.device_api.vkFreeCommandBuffers(state.device, state.command_pool, 1, &self.command);
        self.* = .{};
    }
};

pub const BatchTiming = struct {
    io: std.Io,
    descriptor_ns: i96 = 0,
    submit_ns: i96 = 0,
    wait_ns: i96 = 0,
    descriptor_allocations: u32 = 0,
    descriptor_updates: u32 = 0,
};

fn measuredNs(clock_io: std.Io, start: std.Io.Clock.Timestamp) i96 {
    return start.untilNow(clock_io).raw.toNanoseconds();
}

pub const State = struct {
    directory: ?[]u8,
    loader: ?dispatch_api.Loader = null,
    instance_api: dispatch_api.Instance = undefined,
    device_api: dispatch_api.Device = undefined,
    instance: vk.VkInstance = null,
    device: vk.VkDevice = null,
    queue: vk.VkQueue = null,
    queue_family: u32 = 0,
    timestamp_bits: u32 = 0,
    timestamp_pool: vk.VkQueryPool = nil(vk.VkQueryPool),
    timestamp_capacity: u32 = 0,
    timestamp_count: u32 = 0,
    mvk_direct_bindings: bool = false,
    batch_timing: ?*BatchTiming = null,
    batch_bindings: ?*BatchBindings = null,
    batch_probe: bool = false,
    binding_pools: std.ArrayList(vk.VkDescriptorPool) = .empty,
    properties: vk.VkPhysicalDeviceProperties = undefined,
    memory: vk.VkPhysicalDeviceMemoryProperties = undefined,
    caps: u32 = 0,
    subgroup_size: u32 = 0,
    descriptor_pool: vk.VkDescriptorPool = nil(vk.VkDescriptorPool),
    command_pool: vk.VkCommandPool = nil(vk.VkCommandPool),
    command: vk.VkCommandBuffer = null,
    fence: vk.VkFence = nil(vk.VkFence),
    pipelines: [pipeline_count]Pipeline = @splat(.{}),
    solo: [max_bindings + 1]Buffer = @splat(.{}), // EXL3 reuses six host slots across two stages
    exl3_rotated: Buffer = .{},
    quant_trace: Buffer = .{},
    moe_sets: [moe_stages.len]vk.VkDescriptorSet = @splat(nil(vk.VkDescriptorSet)),
    moe: [6]Buffer = @splat(.{}), // input, rotated input, gate/up, hidden, rotated hidden, output
    staging: Buffer = .{},
    resident: std.AutoHashMapUnmanaged(u64, Resident) = .empty,
    resident_blocks: [vk.VK_MAX_MEMORY_TYPES]?*ResidentBlock = @splat(null),
    memory_count: u32 = 0,
    pending: bool = false,
    broken: bool = false,
    orphaned_upload: Buffer = .{}, // kept alive if the upload's fence wait failed
    batch_pools: std.ArrayList(vk.VkDescriptorPool) = .empty,
    batch_pool_index: usize = 0,
    batch_pool_used: u32 = 0,
    batch_recording: bool = false,
    batch_dispatches: u32 = 0,
    batch_barriers: u32 = 0,
    batch_barrier_at: u32 = 0,
    batch_rotated: Buffer = .{},
    batch_old_rotated: std.ArrayList(Buffer) = .empty,
    total_submits: u64 = 0,
    total_batched_dispatches: u64 = 0,

    pub fn deviceLocalBytes(self: *const State) u64 {
        // Sum heaps, not memory types: several types can refer to the same heap.
        var bytes: u64 = 0;
        for (self.memory.memoryHeaps[0..self.memory.memoryHeapCount]) |heap| {
            if (heap.flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0) bytes +|= heap.size;
        }
        return bytes;
    }

    pub fn storageBufferRange(self: *const State) u32 {
        return self.properties.limits.maxStorageBufferRange;
    }

    pub fn residentCount(self: *const State) usize {
        return self.resident.count();
    }

    fn probe(directory: ?[]const u8, code: *const Code, require_gpu: bool) !*State {
        const self = try alloc.create(State);
        errdefer alloc.destroy(self);
        self.* = .{ .directory = if (directory) |dir| try alloc.dupe(u8, dir) else null };
        errdefer self.destroyResources();
        self.loader = try dispatch_api.Loader.open();
        try self.openDevice(require_gpu);
        try self.setup(code);
        return self;
    }

    fn openDevice(self: *State, require_gpu: bool) !void {
        const loader = self.loader.?;
        const global = try loader.global();
        var version: u32 = 0;
        try check(global.vkEnumerateInstanceVersion(&version), "vkEnumerateInstanceVersion");
        if (version < api_1_1) return report("Vulkan 1.1 loader required", .{});

        const extensions = try enumerate(vk.VkExtensionProperties, global.vkEnumerateInstanceExtensionProperties, .{@as([*c]const u8, null)});
        defer alloc.free(extensions);
        var app = info(vk.VkApplicationInfo, vk.VK_STRUCTURE_TYPE_APPLICATION_INFO);
        app.pApplicationName = "zord_vk";
        app.apiVersion = api_1_1;
        var create = info(vk.VkInstanceCreateInfo, vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        create.pApplicationInfo = &app;
        var ext_names: [2][*c]const u8 = undefined;
        create.ppEnabledExtensionNames = &ext_names;
        if (hasExtension(extensions, portability_enumeration)) {
            // Value defined by VK_KHR_portability_enumeration.
            create.flags = 1;
            ext_names[create.enabledExtensionCount] = portability_enumeration;
            create.enabledExtensionCount += 1;
        }
        const can_set_mvk = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64 and
            @hasDecl(vk, "VkLayerSettingsCreateInfoEXT");
        var settings: if (can_set_mvk) vk.VkLayerSettingsCreateInfoEXT else void = undefined;
        var setting: if (can_set_mvk) vk.VkLayerSettingEXT else void = undefined;
        const argument_buffers: vk.VkBool32 = vk.VK_FALSE;
        if (can_set_mvk) {
            const layer_settings = "VK_EXT_layer_settings";
            const option = "MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS";
            // Short, descriptor-heavy compute dispatches are faster with
            // direct bindings on Apple Silicon. Keep this instance-local and
            // respect an explicit MoltenVK environment override.
            if (std.c.getenv(option)) |value| {
                self.mvk_direct_bindings = std.mem.eql(u8, std.mem.span(value), "0");
            } else if (hasExtension(extensions, layer_settings)) {
                setting = .{
                    .pLayerName = "MoltenVK",
                    .pSettingName = option,
                    .type = vk.VK_LAYER_SETTING_TYPE_BOOL32_EXT,
                    .valueCount = 1,
                    .pValues = &argument_buffers,
                };
                settings = info(vk.VkLayerSettingsCreateInfoEXT, vk.VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT);
                settings.settingCount = 1;
                settings.pSettings = &setting;
                create.pNext = &settings;
                self.mvk_direct_bindings = true;
                ext_names[create.enabledExtensionCount] = layer_settings;
                create.enabledExtensionCount += 1;
            }
        }
        var instance: vk.VkInstance = null;
        try check(global.vkCreateInstance(&create, null, &instance), "vkCreateInstance");
        self.instance_api = loader.instance(instance) catch |err| {
            const destroy: vk.PFN_vkDestroyInstance = @ptrCast(loader.get_instance_proc(instance, "vkDestroyInstance"));
            if (destroy) |proc| proc(instance, null);
            return err;
        };
        self.instance = instance;

        const physical = try enumerate(vk.VkPhysicalDevice, self.instance_api.vkEnumeratePhysicalDevices, .{self.instance});
        defer alloc.free(physical);
        var candidates: std.ArrayList(Candidate) = .empty;
        defer candidates.deinit(alloc);
        for (physical) |pd| {
            if (try Candidate.probe(&self.instance_api, pd)) |candidate| {
                if (require_gpu) switch (candidate.properties.deviceType) {
                    vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, vk.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => {},
                    else => continue,
                };
                try candidates.append(alloc, candidate);
            }
        }
        if (candidates.items.len == 0)
            return report("No Vulkan 1.1 compute {s} with BASIC, SHUFFLE and ARITHMETIC subgroups", .{if (require_gpu) "GPU" else "device"});
        std.mem.sort(Candidate, candidates.items, {}, Candidate.better);
        var creation_result: vk.VkResult = vk.VK_ERROR_INITIALIZATION_FAILED;
        for (candidates.items) |candidate| {
            const device_exts = try enumerate(vk.VkExtensionProperties, self.instance_api.vkEnumerateDeviceExtensionProperties, .{ candidate.device, @as([*c]const u8, null) });
            defer alloc.free(device_exts);
            const priority: f32 = 1;
            var queue = info(vk.VkDeviceQueueCreateInfo, vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
            queue.queueFamilyIndex = candidate.family;
            queue.queueCount = 1;
            queue.pQueuePriorities = &priority;
            var device = info(vk.VkDeviceCreateInfo, vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
            device.queueCreateInfoCount = 1;
            device.pQueueCreateInfos = &queue;
            const device_ext_names = [_][*c]const u8{portability_subset};
            if (hasExtension(device_exts, portability_subset)) {
                device.enabledExtensionCount = device_ext_names.len;
                device.ppEnabledExtensionNames = &device_ext_names;
            }
            var result: vk.VkDevice = null;
            creation_result = self.instance_api.vkCreateDevice(candidate.device, &device, null, &result);
            if (creation_result != vk.VK_SUCCESS) continue;
            self.device_api = self.instance_api.device(result) catch |err| {
                const destroy: vk.PFN_vkDestroyDevice = @ptrCast(self.instance_api.vkGetDeviceProcAddr(result, "vkDestroyDevice"));
                if (destroy) |proc| proc(result, null);
                return err;
            };
            self.device = result;
            self.caps = deviceCaps(&self.instance_api, candidate.device, device_exts);
            self.subgroup_size = candidate.subgroup_size;
            self.properties = candidate.properties;
            self.memory = candidate.memory;
            self.queue_family = candidate.family;
            self.timestamp_bits = candidate.timestamp_bits;
            self.device_api.vkGetDeviceQueue(self.device, self.queue_family, 0, &self.queue);
            return;
        }
        return check(creation_result, "vkCreateDevice");
    }

    fn setup(self: *State, code: *const Code) !void {
        var pool_size = vk.VkDescriptorPoolSize{ .type = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 0 };
        for (specs.values) |spec| pool_size.descriptorCount += spec.bindings;
        for (moe_stages) |stage| pool_size.descriptorCount += specs.get(stage).bindings;
        var pool = info(vk.VkDescriptorPoolCreateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool.maxSets = pipeline_count + moe_stages.len;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &pool_size;
        try check(self.device_api.vkCreateDescriptorPool(self.device, &pool, null, &self.descriptor_pool), "vkCreateDescriptorPool");
        var sets = info(vk.VkDescriptorSetAllocateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        sets.descriptorPool = self.descriptor_pool;
        sets.descriptorSetCount = 1;
        for (specs.values[0..required_pipeline_count], self.pipelines[0..required_pipeline_count], code) |spec, *p, data| {
            p.* = try self.createPipeline(spec, data);
        }
        var moe_layouts: [moe_stages.len]vk.VkDescriptorSetLayout = undefined;
        for (&moe_layouts, moe_stages) |*layout, kernel| layout.* = self.pipelines[@backingInt(kernel)].set_layout;
        sets.descriptorSetCount = moe_layouts.len;
        sets.pSetLayouts = &moe_layouts;
        try check(self.device_api.vkAllocateDescriptorSets(self.device, &sets, &self.moe_sets), "vkAllocateDescriptorSets (MoE)");

        var commands = info(vk.VkCommandPoolCreateInfo, vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        commands.flags = vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commands.queueFamilyIndex = self.queue_family;
        try check(self.device_api.vkCreateCommandPool(self.device, &commands, null, &self.command_pool), "vkCreateCommandPool");
        var command = info(vk.VkCommandBufferAllocateInfo, vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        command.commandPool = self.command_pool;
        command.level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command.commandBufferCount = 1;
        try check(self.device_api.vkAllocateCommandBuffers(self.device, &command, &self.command), "vkAllocateCommandBuffers");
        const fence = info(vk.VkFenceCreateInfo, vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        try check(self.device_api.vkCreateFence(self.device, &fence, null, &self.fence), "vkCreateFence");
    }

    fn createPipeline(self: *State, spec: Spec, data: ShaderCode) !Pipeline {
        var p: Pipeline = .{};
        errdefer p.destroy(&self.device_api, self.device);
        var bindings: [max_bindings]vk.VkDescriptorSetLayoutBinding = @splat(nil(vk.VkDescriptorSetLayoutBinding));
        for (bindings[0..spec.bindings], 0..) |*binding, i| {
            binding.binding = @intCast(i);
            binding.descriptorType = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT;
        }
        var set_layout = info(vk.VkDescriptorSetLayoutCreateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        set_layout.bindingCount = spec.bindings;
        set_layout.pBindings = &bindings;
        try self.checkRun(self.device_api.vkCreateDescriptorSetLayout(self.device, &set_layout, null, &p.set_layout), "vkCreateDescriptorSetLayout");
        const push = vk.VkPushConstantRange{ .stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = spec.push_bytes };
        var layout = info(vk.VkPipelineLayoutCreateInfo, vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &p.set_layout;
        layout.pushConstantRangeCount = @intFromBool(spec.push_bytes != 0);
        layout.pPushConstantRanges = if (spec.push_bytes != 0) &push else null;
        try self.checkRun(self.device_api.vkCreatePipelineLayout(self.device, &layout, null, &p.layout), "vkCreatePipelineLayout");
        var shader = info(vk.VkShaderModuleCreateInfo, vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        shader.codeSize = data.len;
        shader.pCode = @ptrCast(data.ptr);
        var module = nil(vk.VkShaderModule);
        try self.checkRun(self.device_api.vkCreateShaderModule(self.device, &shader, null, &module), spec.filename);
        defer self.device_api.vkDestroyShaderModule(self.device, module, null);
        var pipeline = info(vk.VkComputePipelineCreateInfo, vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        pipeline.stage = info(vk.VkPipelineShaderStageCreateInfo, vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        pipeline.stage.stage = vk.VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = module;
        pipeline.stage.pName = "main";
        pipeline.layout = p.layout;
        pipeline.basePipelineIndex = -1;
        try self.checkRun(self.device_api.vkCreateComputePipelines(self.device, nil(vk.VkPipelineCache), 1, &pipeline, null, &p.pipeline), spec.filename);
        // Allocate last so a failed lazy load never consumes descriptor sets.
        var sets = info(vk.VkDescriptorSetAllocateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        sets.descriptorPool = self.descriptor_pool;
        sets.descriptorSetCount = 1;
        sets.pSetLayouts = &p.set_layout;
        try self.checkRun(self.device_api.vkAllocateDescriptorSets(self.device, &sets, &p.set), "vkAllocateDescriptorSets");
        return p;
    }

    pub fn close(self: *State) !void {
        if (self.pending) {
            // A wait failure other than device loss can leave work in flight.
            // Never destroy resources until work is done or the device is lost.
            const result = self.device_api.vkDeviceWaitIdle(self.device);
            if (result != vk.VK_ERROR_DEVICE_LOST) try check(result, "vkDeviceWaitIdle");
            self.pending = false;
        }
        self.destroyResources();
        alloc.destroy(self);
    }

    fn destroyResources(self: *State) void {
        std.debug.assert(!self.pending);
        if (self.device != null) {
            if (self.fence != nil(vk.VkFence)) self.device_api.vkDestroyFence(self.device, self.fence, null);
            if (self.command_pool != nil(vk.VkCommandPool)) self.device_api.vkDestroyCommandPool(self.device, self.command_pool, null);
            if (self.timestamp_pool != nil(vk.VkQueryPool)) self.device_api.vkDestroyQueryPool(self.device, self.timestamp_pool, null);
            if (self.descriptor_pool != nil(vk.VkDescriptorPool)) self.device_api.vkDestroyDescriptorPool(self.device, self.descriptor_pool, null);
            for (self.batch_pools.items) |pool| self.device_api.vkDestroyDescriptorPool(self.device, pool, null);
            self.batch_pools.deinit(alloc);
            for (self.binding_pools.items) |pool| self.device_api.vkDestroyDescriptorPool(self.device, pool, null);
            self.binding_pools.deinit(alloc);
            self.destroyBuffer(&self.batch_rotated);
            self.clearOldBatchScratch();
            for (self.pipelines) |pipeline| pipeline.destroy(&self.device_api, self.device);
            for (&self.solo) |*buffer| self.destroyBuffer(buffer);
            self.destroyBuffer(&self.exl3_rotated);
            self.destroyBuffer(&self.quant_trace);
            for (&self.moe) |*buffer| self.destroyBuffer(buffer);
            self.destroyBuffer(&self.staging);
            self.destroyBuffer(&self.orphaned_upload);
            var buffers = self.resident.valueIterator();
            while (buffers.next()) |entry| if (entry.parent == 0) self.destroyBuffer(&entry.storage);
            for (self.resident_blocks) |block| std.debug.assert(block == null);
            std.debug.assert(self.memory_count == 0);
            self.device_api.vkDestroyDevice(self.device, null);
        }
        self.resident.deinit(alloc);
        if (self.instance != null) self.instance_api.vkDestroyInstance(self.instance, null);
        if (self.loader) |*loader| loader.close();
        if (self.directory) |directory| alloc.free(directory);
    }

    fn checkRun(self: *State, result: vk.VkResult, label: []const u8) common.Failure!void {
        if (result == vk.VK_ERROR_DEVICE_LOST) self.broken = true;
        return check(result, label);
    }

    fn allocateMemory(self: *State, ai: *const vk.VkMemoryAllocateInfo, output: *vk.VkDeviceMemory) vk.VkResult {
        // The limit counts live VkDeviceMemory objects, not buffer bindings.
        if (self.memory_count >= self.properties.limits.maxMemoryAllocationCount) return vk.VK_ERROR_TOO_MANY_OBJECTS;
        var memory: vk.VkDeviceMemory = undefined;
        const result = self.device_api.vkAllocateMemory(self.device, ai, null, &memory);
        if (result == vk.VK_SUCCESS) {
            output.* = memory;
            self.memory_count += 1;
        }
        return result;
    }

    fn releaseMemory(self: *State, memory: vk.VkDeviceMemory) void {
        self.device_api.vkFreeMemory(self.device, memory, null);
        self.memory_count -= 1;
    }

    fn outOfMemory(result: vk.VkResult) bool {
        return result == vk.VK_ERROR_OUT_OF_DEVICE_MEMORY or result == vk.VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    fn allocationPressure(result: vk.VkResult) bool {
        return outOfMemory(result) or result == vk.VK_ERROR_TOO_MANY_OBJECTS;
    }

    fn addResidentBlock(self: *State, b: *Buffer, memory_type: u32, block_bytes: vk.VkDeviceSize, size: vk.VkDeviceSize, alignment: vk.VkDeviceSize) !vk.VkResult {
        // Every block contains only ordinary buffers (no images or other resource
        // classes), so bindings need no additional bufferImageGranularity gaps.
        var keep = false;
        const block = try alloc.create(ResidentBlock);
        defer if (!keep) alloc.destroy(block);
        block.* = try ResidentBlock.init(alloc, memory_type, block_bytes);
        defer if (!keep) block.destroyRegions(alloc);
        const fit = (try block.reserve(alloc, size, alignment)).?;
        defer if (!keep) block.release(alloc, fit.region);
        var ai = info(vk.VkMemoryAllocateInfo, vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        ai.memoryTypeIndex = memory_type;
        ai.allocationSize = block_bytes;
        const result = self.allocateMemory(&ai, &block.memory);
        if (result != vk.VK_SUCCESS) return result;
        block.next = self.resident_blocks[memory_type];
        self.resident_blocks[memory_type] = block;
        b.useRegion(block, fit);
        keep = true;
        return vk.VK_SUCCESS;
    }

    fn allocateResidentRegion(self: *State, b: *Buffer, ranked: []const MemoryChoice, req: vk.VkMemoryRequirements) !vk.VkResult {
        const atom = self.properties.limits.nonCoherentAtomSize;
        // Reuse before trying to grow. In particular, once a preferred heap
        // fills, don't retry several failed allocations there for every weight
        // while a compatible fallback block still has room.
        for (ranked) |choice| {
            const layout = ResidentLayout.forMemory(req, choice.flags, atom);
            if (layout.size > resident_pool_max) continue;
            var node = self.resident_blocks[choice.index];
            while (node) |block| : (node = block.next) {
                if (try block.reserve(alloc, layout.size, layout.alignment)) |fit| {
                    b.useRegion(block, fit);
                    b.flags = choice.flags;
                    return vk.VK_SUCCESS;
                }
            }
        }
        if (self.memory_count >= self.properties.limits.maxMemoryAllocationCount) return vk.VK_ERROR_TOO_MANY_OBJECTS;
        var result: vk.VkResult = vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        for (ranked) |choice| {
            const layout = ResidentLayout.forMemory(req, choice.flags, atom);
            if (layout.size > resident_pool_max) continue;
            // Don't grab a full-size block on a tiny heap (e.g. a discrete GPU
            // BAR). On pressure try smaller blocks before changing memory type.
            var block_bytes = @min(resident_block_bytes, choice.heap_size / 8);
            const retry_min = @min(block_bytes, @max(layout.size, resident_retry_min));
            while (block_bytes > layout.size) {
                result = try self.addResidentBlock(b, choice.index, block_bytes, layout.size, layout.alignment);
                if (result == vk.VK_SUCCESS) b.flags = choice.flags;
                if (!outOfMemory(result)) return result;
                if (block_bytes == retry_min) break;
                block_bytes = @max(block_bytes / 2, retry_min);
            }
        }
        return result;
    }

    fn releaseResidentRegion(self: *State, block: *ResidentBlock, region: *Region) void {
        block.release(alloc, region);
        if (block.live != 0) return;
        // No empty caches: return the entire block to the driver as soon as its
        // last resident is destroyed, even during upload error unwinding.
        var link = &self.resident_blocks[block.memory_type];
        while (link.* != block) link = &link.*.?.next;
        link.* = block.next;
        block.destroyRegions(alloc);
        self.releaseMemory(block.memory);
        alloc.destroy(block);
    }

    fn allocateBuffer(self: *State, bytes: usize, usage: vk.VkBufferUsageFlags, placement: Placement) !Buffer {
        var desc = info(vk.VkBufferCreateInfo, vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        desc.size = bytes;
        desc.usage = usage;
        desc.sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE;
        var buffer: vk.VkBuffer = undefined;
        try self.checkRun(self.device_api.vkCreateBuffer(self.device, &desc, null, &buffer), "vkCreateBuffer");
        var b: Buffer = .{ .capacity = bytes, .buffer = buffer };
        errdefer self.destroyBuffer(&b);

        var req_info = info(vk.VkBufferMemoryRequirementsInfo2, vk.VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2);
        req_info.buffer = buffer;
        var reqs = info(vk.VkMemoryRequirements2, vk.VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2);
        var dedicated = info(vk.VkMemoryDedicatedRequirements, vk.VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS);
        reqs.pNext = &dedicated;
        self.device_api.vkGetBufferMemoryRequirements2(self.device, &req_info, &reqs);
        const req = reqs.memoryRequirements;

        var choices: [vk.VK_MAX_MEMORY_TYPES]MemoryChoice = undefined;
        var choice_count: usize = 0;
        for (self.memory.memoryTypes[0..self.memory.memoryTypeCount], 0..) |mt, i| {
            const flags = mt.propertyFlags;
            const heap_size = self.memory.memoryHeaps[mt.heapIndex].size;
            if (req.memoryTypeBits & (@as(u32, 1) << @as(u5, @intCast(i))) == 0 or
                !usableMemory(flags) or req.size > heap_size)
                continue;
            const visible = flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT != 0;
            const local = flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0;
            const coherent = flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT != 0;
            const cached = flags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT != 0;
            if ((placement == .host or placement == .mapped_resident) and !visible) continue;
            const score: u8 = (if (placement != .host and local) @as(u8, 8) else 0) +
                (if (placement == .resident and visible) @as(u8, 4) else 0) +
                (if (placement != .local and coherent) @as(u8, 2) else 0) + @intFromBool(placement != .local and cached);
            choices[choice_count] = .{ .index = @intCast(i), .flags = flags, .heap_size = heap_size, .score = score };
            choice_count += 1;
        }
        if (choice_count == 0) return report("No suitable Vulkan buffer memory type", .{});
        const ranked = choices[0..choice_count];
        std.mem.sort(MemoryChoice, ranked, {}, MemoryChoice.better);

        var result: vk.VkResult = vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
        if (placement == .resident and dedicated.requiresDedicatedAllocation == 0 and req.size <= resident_pool_max) {
            // A mere dedication preference must not give thousands of small
            // weights their own VkDeviceMemory objects.
            result = try self.allocateResidentRegion(&b, ranked, req);
        }
        if (allocationPressure(result)) {
            var ai = info(vk.VkMemoryAllocateInfo, vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
            var dedicated_ai = info(vk.VkMemoryDedicatedAllocateInfo, vk.VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
            if (dedicated.requiresDedicatedAllocation != 0 or dedicated.prefersDedicatedAllocation != 0 or
                (placement == .resident and req.size > resident_pool_max))
            {
                dedicated_ai.buffer = buffer;
                ai.pNext = &dedicated_ai;
            }
            ai.allocationSize = req.size;
            for (ranked) |choice| {
                ai.memoryTypeIndex = choice.index;
                result = self.allocateMemory(&ai, &b.memory);
                if (result == vk.VK_SUCCESS) b.flags = choice.flags;
                if (!outOfMemory(result)) break;
            }
        }
        if (result == vk.VK_ERROR_TOO_MANY_OBJECTS) return report("Vulkan memory allocation limit reached", .{});
        try self.checkRun(result, "vkAllocateMemory");
        try self.checkRun(self.device_api.vkBindBufferMemory(self.device, b.buffer, b.memory, b.offset), "vkBindBufferMemory");
        if (placement == .host or placement == .mapped_resident) try self.map(&b);
        return b;
    }

    fn map(self: *State, b: *Buffer) !void {
        std.debug.assert(b.mapped == null and b.hostVisible());
        var mem: ?*anyopaque = null;
        // State calls are serialized, and resident spans are only mapped while
        // copying, so a shared VkDeviceMemory is never mapped twice at once.
        const range = b.mappedRange();
        try self.checkRun(self.device_api.vkMapMemory(self.device, range.memory, range.offset, range.size, 0, &mem), "vkMapMemory");
        b.mapped = @ptrCast(mem);
    }

    fn unmap(self: *State, b: *Buffer) void {
        if (b.mapped != null) {
            self.device_api.vkUnmapMemory(self.device, b.memory);
            b.mapped = null;
        }
    }

    fn destroyBuffer(self: *State, b: *Buffer) void {
        self.unmap(b);
        if (b.buffer != nil(vk.VkBuffer)) self.device_api.vkDestroyBuffer(self.device, b.buffer, null);
        if (b.block) |block| {
            self.releaseResidentRegion(block, b.region.?);
        } else if (b.memory != nil(vk.VkDeviceMemory)) {
            self.releaseMemory(b.memory);
        }
        b.* = .{};
    }

    fn ensureBuffer(self: *State, b: *Buffer, bytes: usize, usage: vk.VkBufferUsageFlags, placement: Placement) !void {
        if (b.capacity >= bytes) return;
        const fresh = try self.allocateBuffer(bytes, usage, placement);
        self.destroyBuffer(b);
        b.* = fresh;
    }

    fn flush(self: *State, b: Buffer) !void {
        if (!b.coherent()) {
            const range = b.mappedRange();
            try self.checkRun(self.device_api.vkFlushMappedMemoryRanges(self.device, 1, &range), "vkFlushMappedMemoryRanges");
        }
    }

    fn invalidate(self: *State, b: Buffer) !void {
        if (!b.coherent()) {
            const range = b.mappedRange();
            try self.checkRun(self.device_api.vkInvalidateMappedMemoryRanges(self.device, 1, &range), "vkInvalidateMappedMemoryRanges");
        }
    }

    pub fn checkRange(self: *const State, bytes: usize) common.Failure!void {
        if (bytes == 0 or bytes > self.storageBufferRange())
            return report("Tensor exceeds Vulkan storage buffer range", .{});
    }

    fn checkGroups(self: *const State, x: u32, y: u32) common.Failure!void {
        const limit = self.properties.limits.maxComputeWorkGroupCount;
        if (x == 0 or y == 0 or x > limit[0] or y > limit[1]) return report("Dispatch exceeds Vulkan workgroup limits", .{});
    }

    fn requireIdle(self: *const State) common.Failure!void {
        if (self.pending) return report("Vulkan work is pending", .{});
        if (self.batch_recording) return report("Vulkan batch recording is active", .{});
    }

    fn reset(self: *State) !void {
        try self.requireIdle();
        try self.resetCommand();
    }

    fn resetCommand(self: *State) !void {
        std.debug.assert(!self.pending);
        try self.checkRun(self.device_api.vkResetCommandBuffer(self.command, 0), "vkResetCommandBuffer");
    }

    fn begin(self: *State) !void {
        return self.beginCommand(false);
    }

    fn beginCommand(self: *State, reusable: bool) !void {
        var start = info(vk.VkCommandBufferBeginInfo, vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        if (!reusable) start.flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        try self.checkRun(self.device_api.vkBeginCommandBuffer(self.command, &start), "vkBeginCommandBuffer");
    }

    fn barrier(self: *State, src_stage: vk.VkPipelineStageFlags, dst_stage: vk.VkPipelineStageFlags, src_access: vk.VkAccessFlags, dst_access: vk.VkAccessFlags) void {
        var memory = info(vk.VkMemoryBarrier, vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        memory.srcAccessMask = src_access;
        memory.dstAccessMask = dst_access;
        self.device_api.vkCmdPipelineBarrier(self.command, src_stage, dst_stage, 0, 1, &memory, 0, null, 0, null);
        if (self.batch_recording) self.batch_barriers += 1;
    }

    fn submit(self: *State) !void {
        try self.checkRun(self.device_api.vkEndCommandBuffer(self.command), "vkEndCommandBuffer");
        return self.queueAndWait(self.command, if (self.batch_recording) self.batch_dispatches else 0);
    }

    fn queueAndWait(self: *State, command: vk.VkCommandBuffer, dispatches: u32) !void {
        try self.checkRun(self.device_api.vkResetFences(self.device, 1, &self.fence), "vkResetFences");
        var submission = info(vk.VkSubmitInfo, vk.VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submission.commandBufferCount = 1;
        submission.pCommandBuffers = &command;
        const timing = if (self.batch_recording) self.batch_timing else null;
        const submit_start = if (timing) |t| std.Io.Clock.Timestamp.now(t.io, .awake) else undefined;
        const submitted = self.device_api.vkQueueSubmit(self.queue, 1, &submission, self.fence);
        if (timing) |t| t.submit_ns += measuredNs(t.io, submit_start);
        if (submitted != vk.VK_SUCCESS) self.broken = true;
        try check(submitted, "vkQueueSubmit");
        self.total_submits +|= 1;
        self.total_batched_dispatches +|= dispatches;
        self.pending = true;
        const wait_start = if (timing) |t| std.Io.Clock.Timestamp.now(t.io, .awake) else undefined;
        const waited = self.device_api.vkWaitForFences(self.device, 1, &self.fence, vk.VK_TRUE, std.math.maxInt(u64));
        if (timing) |t| t.wait_ns += measuredNs(t.io, wait_start);
        self.pending = waited != vk.VK_SUCCESS and waited != vk.VK_ERROR_DEVICE_LOST;
        if (waited != vk.VK_SUCCESS) self.broken = true;
        try check(waited, "vkWaitForFences");
    }

    fn record(self: *State, kernel: Kernel, set: vk.VkDescriptorSet, buffers: []const vk.VkDescriptorBufferInfo, x: u32, y: u32, push: ?*const anyopaque) void {
        self.recordGrid(kernel, set, buffers, x, y, 1, push);
    }

    fn recordGrid(self: *State, kernel: Kernel, set: vk.VkDescriptorSet, buffers: []const vk.VkDescriptorBufferInfo, x: u32, y: u32, z: u32, push: ?*const anyopaque) void {
        std.debug.assert(buffers.len == specs.get(kernel).bindings);
        self.updateSet(set, buffers);
        self.dispatchBound(kernel, set, x, y, z, push);
    }

    fn updateSet(self: *State, set: vk.VkDescriptorSet, buffers: []const vk.VkDescriptorBufferInfo) void {
        var writes: [max_bindings]vk.VkWriteDescriptorSet = undefined;
        for (writes[0..buffers.len], buffers, 0..) |*write, *buffer, i| {
            write.* = info(vk.VkWriteDescriptorSet, vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            write.dstSet = set;
            write.dstBinding = @intCast(i);
            write.descriptorCount = 1;
            write.descriptorType = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = buffer;
        }
        // Record each stage with its own set: updating an already-bound set
        // without UPDATE_AFTER_BIND would invalidate this command buffer.
        const timing = if (self.batch_recording) self.batch_timing else null;
        const update_start = if (timing) |t| std.Io.Clock.Timestamp.now(t.io, .awake) else undefined;
        self.device_api.vkUpdateDescriptorSets(self.device, @intCast(buffers.len), &writes, 0, null);
        if (timing) |t| {
            t.descriptor_ns += measuredNs(t.io, update_start);
            t.descriptor_updates += 1;
        }
    }

    fn dispatchBound(self: *State, kernel: Kernel, set: vk.VkDescriptorSet, x: u32, y: u32, z: u32, push: ?*const anyopaque) void {
        const pipeline = self.pipelines[@backingInt(kernel)];
        const spec = specs.get(kernel);
        self.device_api.vkCmdBindPipeline(self.command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
        self.device_api.vkCmdBindDescriptorSets(self.command, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout, 0, 1, &set, 0, null);
        if (spec.push_bytes != 0) self.device_api.vkCmdPushConstants(self.command, pipeline.layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, spec.push_bytes, push);
        self.device_api.vkCmdDispatch(self.command, x, y, z);
    }

    fn ensurePipeline(self: *State, kernel: Kernel) !void {
        const pipe = &self.pipelines[@backingInt(kernel)];
        if (pipe.pipeline != nil(vk.VkPipeline)) return;
        const spec = specs.get(kernel);
        const limits = self.properties.limits;
        if (spec.bindings > limits.maxPerStageDescriptorStorageBuffers or spec.bindings > limits.maxDescriptorSetStorageBuffers)
            return report("Vulkan device has too few storage bindings for {s}", .{spec.filename});
        const code = try readShader(self.directory, spec.filename);
        defer alloc.free(code);
        pipe.* = try self.createPipeline(spec, code);
    }

    /// Validate the dedicated DeepSeek attention context's fixed capacities.
    pub fn prepareDeepseekV41Attention(self: *State, heads: u32, capacities: [6]usize) !void {
        try self.requireIdle();
        try self.checkGroups(heads, 1);
        const limits = self.properties.limits;
        if (limits.maxComputeWorkGroupInvocations < deepseek_v41_lanes or
            limits.maxComputeWorkGroupSize[0] < deepseek_v41_lanes or
            limits.maxComputeSharedMemorySize < (deepseek_v41_lanes + 2) * @sizeOf(f32) or
            limits.maxPushConstantsSize < deepseek_v41_push_bytes)
            return report("Vulkan device does not support DeepSeek V4.1 attention", .{});
        for (capacities) |bytes| try self.checkRange(bytes);
        try self.ensurePipeline(.deepseek_v41_attention);
    }

    pub fn batchDeepseekV41Attention(self: *State, ids: [6]u64, capacities: [6]usize, heads: u32, push: *const anyopaque) !void {
        try self.requireBatch();
        try rejectAlias(ids[5], ids[0..5]);
        // Push constants describe the live ranges; the descriptors describe
        // the full mapped slots and remain valid across subsequent tokens.
        var bindings: [6]vk.VkDescriptorBufferInfo = undefined;
        for (ids, capacities, &bindings) |id, bytes, *binding| binding.* = try self.bindTensor(id, bytes);
        try self.batchRecord(.deepseek_v41_attention, &bindings, heads, 1, 1, push);
    }

    pub fn dispatch(self: *State, kernel: Kernel, inputs: []const Input, out: ?[*]u8, out_bytes: usize, x: u32, y: u32, push: ?*const anyopaque) !void {
        return self.dispatchGrid(kernel, inputs, &.{}, out, out_bytes, x, y, 1, push);
    }

    pub fn dispatchDense(self: *State, kernel: Kernel, inputs: []const Input, resident: []const vk.VkDescriptorBufferInfo, out: ?[*]u8, out_bytes: usize, n: u32, m: u32, push: *const anyopaque) !void {
        // Split large output vocabularies across X/Z without changing row order.
        const limit = self.properties.limits.maxComputeWorkGroupCount[0];
        const z = (n - 1) / limit + 1;
        const x = (n - 1) / z + 1;
        return self.dispatchGrid(kernel, inputs, resident, out, out_bytes, x, m, z, push);
    }

    fn dispatchGrid(self: *State, kernel: Kernel, inputs: []const Input, resident: []const vk.VkDescriptorBufferInfo, out: ?[*]u8, out_bytes: usize, x: u32, y: u32, z: u32, push: ?*const anyopaque) !void {
        try self.requireIdle();
        const output_slot = inputs.len + resident.len;
        var src: [max_bindings - 1][]const u8 = undefined;
        try self.checkGroups(x, y);
        if (z > self.properties.limits.maxComputeWorkGroupCount[2]) return report("Dispatch exceeds Vulkan workgroup limits", .{});
        try self.checkRange(out_bytes);
        const dst = try common.writeSpan(out, out_bytes);
        for (inputs, src[0..inputs.len]) |input, *span| {
            try self.checkRange(input.bytes);
            span.* = try common.readSpan(input.ptr, if (input.raw_bytes != 0) input.raw_bytes else input.bytes);
        }
        try self.ensurePipeline(kernel);
        try self.reset();
        var bindings: [max_bindings]vk.VkDescriptorBufferInfo = undefined;
        for (inputs, src[0..inputs.len], self.solo[0..inputs.len], bindings[0..inputs.len]) |input, span, *buffer, *binding| {
            try self.ensureBuffer(buffer, input.bytes, storage_usage, .host);
            const mapped = buffer.mapped.?[0..input.bytes];
            @memcpy(mapped[0..span.len], span);
            @memset(mapped[span.len..], 0);
            try self.flush(buffer.*);
            binding.* = buffer.bind(input.bytes);
        }
        @memcpy(bindings[inputs.len..output_slot], resident);
        const output = &self.solo[output_slot];
        try self.ensureBuffer(output, out_bytes, storage_usage, .host);
        bindings[output_slot] = output.bind(out_bytes);
        try self.begin();
        self.recordGrid(kernel, self.pipelines[@backingInt(kernel)].set, bindings[0 .. output_slot + 1], x, y, z, push);
        self.barrier(compute_stage, host_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT);
        try self.submit();
        try self.invalidate(output.*);
        @memcpy(dst, output.mapped.?[0..out_bytes]);
    }

    fn paddedRange(self: *const State, bytes: usize) !usize {
        try self.checkRange(bytes);
        const padded = try common.wordBytes((@as(u64, bytes) + 3) / 4);
        try self.checkRange(padded);
        return padded;
    }

    pub const ResidentInit = enum { upload, zeroed, uninitialized, mapped };

    pub fn createResident(self: *State, handle: u64, bytes: usize, source: ?[*]const u8, init: ResidentInit) !void {
        const padded = try self.paddedRange(bytes);
        const upload = init == .upload;
        if (init != .uninitialized) try self.requireIdle();
        const input = if (upload) try common.readSpan(source, bytes) else &.{};
        try self.resident.ensureUnusedCapacity(alloc, 1);
        var storage = try self.allocateBuffer(padded, storage_usage | transfer_usage, if (init == .mapped) .mapped_resident else .resident);
        errdefer {
            if (self.pending) self.orphaned_upload = storage else self.destroyBuffer(&storage);
        }
        if (init == .uninitialized or init == .mapped) {
            // The caller must write the logical bytes before the first read.
        } else if (storage.hostVisible()) {
            try self.map(&storage);
            defer self.unmap(&storage);
            const span = storage.mapped.?[0..padded];
            @memcpy(span[0..input.len], input);
            @memset(span[input.len..], 0);
            try self.flush(storage);
        } else {
            try self.reset();
            if (upload) {
                try self.ensureBuffer(&self.staging, padded, transfer_usage, .host);
                const span = self.staging.mapped.?[0..padded];
                @memcpy(span[0..bytes], input);
                @memset(span[bytes..], 0);
                try self.flush(self.staging);
                try self.begin();
                const copy = vk.VkBufferCopy{ .srcOffset = 0, .dstOffset = 0, .size = padded };
                self.device_api.vkCmdCopyBuffer(self.command, self.staging.buffer, storage.buffer, 1, &copy);
            } else {
                try self.begin();
                self.device_api.vkCmdFillBuffer(self.command, storage.buffer, 0, padded, 0);
            }
            // Make GPU writes available to later compute and download submissions.
            self.afterTransferWrite();
            try self.submit();
        }
        self.resident.putAssumeCapacityNoClobber(handle, .{ .storage = storage, .bytes = bytes });
    }

    fn lookup(self: *State, handle: u64, bytes: usize) common.Failure!*Resident {
        const entry = self.resident.getPtr(handle) orelse return report("Invalid Vulkan resident handle", .{});
        if (bytes > entry.bytes) return report("Resident buffer is too small", .{});
        return entry;
    }

    fn residentBinding(self: *State, handle: u64, bytes: usize, padded: usize) !vk.VkDescriptorBufferInfo {
        try self.checkRange(padded);
        const entry = try self.lookup(handle, bytes);
        if (!entry.tensor_slab and (entry.parent != 0 or entry.views != 0))
            return report("Vulkan slab views are read-only weight bindings", .{});
        if (entry.tensor_slab) return entry.bindWeight(if (entry.parent == 0) entry.bytes else padded);
        return entry.storage.bind(padded);
    }

    pub fn storageBufferAlignment(self: *const State) usize {
        return @intCast(self.properties.limits.minStorageBufferOffsetAlignment);
    }

    pub fn createWeightView(self: *State, id: u64, base: u64, bytes: usize, offset: usize) !void {
        return self.createView(id, base, bytes, offset, false);
    }

    pub fn createTensorView(self: *State, id: u64, base: u64, bytes: usize, offset: usize) !void {
        if ((bytes | offset) % 4 != 0) return report("Tensor view is not word aligned", .{});
        return self.createView(id, base, bytes, offset, true);
    }

    fn createView(self: *State, id: u64, base: u64, bytes: usize, offset: usize, tensor: bool) !void {
        try self.requireIdle();
        const padded = try self.paddedRange(bytes);
        if (offset % self.storageBufferAlignment() != 0) return report("Vulkan view offset is misaligned", .{});
        try self.resident.ensureUnusedCapacity(alloc, 1);
        const entry = try self.lookup(base, offset);
        if (entry.parent != 0 or padded > entry.bytes - offset) return report("Vulkan view exceeds its base slab", .{});
        if (entry.views != 0 and entry.tensor_slab != tensor) return report("Cannot mix weight and tensor views", .{});
        if (tensor and entry.bytes % 4 != 0) return report("Tensor slab is not word aligned", .{});
        const buffer = entry.storage.buffer;
        entry.views += 1;
        entry.tensor_slab = tensor;
        self.resident.putAssumeCapacityNoClobber(id, .{
            .storage = .{ .buffer = buffer },
            .bytes = bytes,
            .parent = base,
            .view_offset = offset,
            .tensor_slab = tensor,
        });
    }

    pub fn weightBinding(self: *State, handle: u64, bytes: usize) !vk.VkDescriptorBufferInfo {
        const entry = try self.lookup(handle, bytes);
        if (entry.bytes != bytes)
            return report("Resident weight size mismatch: expected {d} bytes, got {d}", .{ bytes, entry.bytes });
        return entry.bindWeight(try self.paddedRange(bytes));
    }

    fn weightPrefixBinding(self: *State, handle: u64, bytes: usize) !vk.VkDescriptorBufferInfo {
        return (try self.lookup(handle, bytes)).bindWeight(try self.paddedRange(bytes));
    }

    pub const AffineMeta = struct { binding: vk.VkDescriptorBufferInfo, mode: u32 };

    pub fn affineMetaBinding(self: *State, handle: u64, half_bytes: usize) !AffineMeta {
        const entry = try self.lookup(handle, half_bytes);
        if (entry.bytes == half_bytes) return .{ .binding = entry.bindWeight(try self.paddedRange(half_bytes)), .mode = 0 };
        if (entry.bytes == try common.wordBytes(half_bytes / 2)) return .{ .binding = entry.bindWeight(entry.bytes), .mode = 2 };
        return report("Resident affine metadata size mismatch: expected packed FP16 or FP32", .{});
    }

    pub fn download(self: *State, handle: u64, out: ?[*]u8, bytes: usize) !void {
        if (bytes == 0) return report("Download size must be positive", .{});
        try self.readResident(handle, out, bytes, 0);
    }

    const TransferRange = struct {
        start: usize,
        bytes: usize,
        inner: usize,

        fn at(offset: usize, bytes: usize) TransferRange {
            // Caller validated offset + bytes against a buffer whose padded
            // length fits usize. Keep staging copies aligned to a uint32.
            const start = std.mem.alignBackward(usize, offset, 4);
            const end = std.mem.alignForward(usize, offset + bytes, 4);
            return .{ .start = start, .bytes = end - start, .inner = offset - start };
        }
    };

    fn subrange(self: *State, handle: u64, bytes: usize, offset: usize) !*Resident {
        try self.requireIdle();
        const entry = try self.lookup(handle, offset);
        if (entry.parent != 0) return report("Weight views are descriptor-only", .{});
        if (bytes > entry.bytes - offset) return report("Resident byte range is out of bounds", .{});
        return entry;
    }

    fn afterTransferWrite(self: *State) void {
        self.barrier(transfer_stage, compute_stage | transfer_stage, vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_TRANSFER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT);
    }

    fn copyToStaging(self: *State, b: Buffer, r: TransferRange) !void {
        try self.reset();
        try self.ensureBuffer(&self.staging, r.bytes, transfer_usage, .host);
        try self.begin();
        const copy = vk.VkBufferCopy{ .srcOffset = r.start, .dstOffset = 0, .size = r.bytes };
        self.device_api.vkCmdCopyBuffer(self.command, b.buffer, self.staging.buffer, 1, &copy);
        self.barrier(transfer_stage, host_stage, vk.VK_ACCESS_TRANSFER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT);
        try self.submit();
        try self.invalidate(self.staging);
    }

    pub fn readResident(self: *State, handle: u64, out: ?[*]u8, bytes: usize, offset: usize) !void {
        const b = &(try self.subrange(handle, bytes, offset)).storage;
        if (bytes == 0) return;
        const dst = try common.writeSpan(out, bytes);
        if (b.hostVisible()) {
            const temporary = b.mapped == null;
            if (temporary) try self.map(b);
            defer if (temporary) self.unmap(b);
            try self.invalidate(b.*);
            @memcpy(dst, b.mapped.?[offset..][0..bytes]);
        } else {
            const r = TransferRange.at(offset, bytes);
            try self.copyToStaging(b.*, r);
            @memcpy(dst, self.staging.mapped.?[r.inner..][0..bytes]);
        }
    }

    pub fn writeResident(self: *State, handle: u64, src: ?[*]const u8, bytes: usize, offset: usize) !void {
        const entry = try self.subrange(handle, bytes, offset);
        if (entry.views != 0 and !entry.tensor_slab) return report("Cannot modify a Vulkan slab with live weight views", .{});
        if (bytes == 0) return;
        const b = &entry.storage;
        const input = try common.readSpan(src, bytes);
        if (b.hostVisible()) {
            const temporary = b.mapped == null;
            if (temporary) try self.map(b);
            defer if (temporary) self.unmap(b);
            // Preserve any GPU-written neighbors in a noncoherent atom.
            if (offset != 0 or bytes != entry.bytes) try self.invalidate(b.*);
            @memcpy(b.mapped.?[offset..][0..bytes], input);
            if (offset + bytes == entry.bytes) @memset(b.mapped.?[entry.bytes..b.capacity], 0);
            try self.flush(b.*);
        } else {
            const r = TransferRange.at(offset, bytes);
            if (r.inner != 0 or (r.bytes != bytes and offset + bytes != entry.bytes)) {
                // Unaligned partial writes preserve the surrounding bytes of
                // each copied word. A write ending at the logical extent may
                // zero the padding without reading it back first.
                try self.copyToStaging(b.*, r);
            } else {
                try self.ensureBuffer(&self.staging, r.bytes, transfer_usage, .host);
            }
            const staged = self.staging.mapped.?[0..r.bytes];
            @memcpy(staged[r.inner..][0..bytes], input);
            if (offset + bytes == entry.bytes) @memset(staged[r.inner + bytes ..], 0);
            try self.flush(self.staging);
            try self.reset();
            try self.begin();
            const copy = vk.VkBufferCopy{ .srcOffset = 0, .dstOffset = r.start, .size = r.bytes };
            self.device_api.vkCmdCopyBuffer(self.command, self.staging.buffer, b.buffer, 1, &copy);
            self.afterTransferWrite();
            try self.submit();
        }
    }

    pub fn freeResident(self: *State, handle: u64) !void {
        try self.requireIdle();
        const live = try self.lookup(handle, 0);
        if (live.views != 0) return report("Cannot release a Vulkan slab with live weight views", .{});
        var entry = self.resident.fetchRemove(handle).?;
        if (entry.value.parent != 0) {
            self.resident.getPtr(entry.value.parent).?.views -= 1;
        } else self.destroyBuffer(&entry.value.storage);
    }

    pub fn moeForward(self: *State, handles: [7]u64, x: ?[*]const u8, out: ?[*]u8, m: u32, h: u32, i: u32, gu_bits: u32, dn_bits: u32, group: u32) !void {
        try self.requireIdle();
        if (h % lanes != 0 or i % lanes != 0) return report("MoE H and I must be multiples of 64", .{});
        const gu = try common.Qmm.shape(m, i * 2, h, group, gu_bits);
        const dn = try common.Qmm.shape(m, h, i, group, dn_bits);
        const widths = [_]usize{ gu.x_bytes, gu.x_bytes, gu.out_bytes, dn.x_bytes, dn.x_bytes, dn.out_bytes };
        for (widths) |bytes| try self.checkRange(bytes);
        const input_groups: u32 = @intCast(gu.x_bytes / (lanes * @sizeOf(f32)));
        const hidden_groups: u32 = @intCast(dn.x_bytes / (lanes * @sizeOf(f32)));
        const swiglu_groups = common.swigluGroups(i);
        try self.checkGroups(input_groups, 1);
        try self.checkGroups(gu.push.out, m);
        try self.checkGroups(swiglu_groups, m);
        try self.checkGroups(hidden_groups, 1);
        try self.checkGroups(dn.push.out, m);

        const gate_w = try self.weightPrefixBinding(handles[0], gu.weights_bytes);
        const gate_s = try self.weightPrefixBinding(handles[1], gu.meta_bytes);
        const gate_b = try self.weightPrefixBinding(handles[2], gu.meta_bytes);
        const down_w = try self.weightPrefixBinding(handles[3], dn.weights_bytes);
        const down_s = try self.weightPrefixBinding(handles[4], dn.meta_bytes);
        const down_b = try self.weightPrefixBinding(handles[5], dn.meta_bytes);
        const signs = try self.weightPrefixBinding(handles[6], signs_bytes);
        const input = try common.readSpan(x, gu.x_bytes);
        const output = try common.writeSpan(out, dn.out_bytes);

        try self.reset();
        var bindings: [widths.len]vk.VkDescriptorBufferInfo = undefined;
        for (widths, &self.moe, &bindings, 0..) |bytes, *buffer, *binding, slot| {
            const placement: Placement = if (slot == 0 or slot == widths.len - 1) .host else .local;
            try self.ensureBuffer(buffer, bytes, storage_usage, placement);
            binding.* = buffer.bind(bytes);
        }
        @memcpy(self.moe[0].mapped.?[0..input.len], input);
        try self.flush(self.moe[0]);

        // One command buffer and one submit; no host access between dispatches.
        try self.begin();
        self.record(.fwht, self.moe_sets[0], &.{ bindings[0], signs, bindings[1] }, input_groups, 1, null);
        self.betweenStages();
        self.record(.qmm, self.moe_sets[1], &.{ bindings[1], gate_w, gate_s, gate_b, bindings[2] }, gu.push.out, m, &gu.push);
        self.betweenStages();
        self.record(.swiglu, self.moe_sets[2], &.{ bindings[2], bindings[3] }, swiglu_groups, m, &i);
        self.betweenStages();
        self.record(.fwht, self.moe_sets[3], &.{ bindings[3], signs, bindings[4] }, hidden_groups, 1, null);
        self.betweenStages();
        self.record(.qmm, self.moe_sets[4], &.{ bindings[4], down_w, down_s, down_b, bindings[5] }, dn.push.out, m, &dn.push);
        self.barrier(compute_stage, host_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT);
        try self.submit();
        try self.invalidate(self.moe[5]);
        @memcpy(output, self.moe[5].mapped.?[0..output.len]);
    }

    pub const Exl3Weights = union(enum) { host: [4]?[*]const u8, resident: [4]u64, persistent: [4]u64 };
    pub const Exl3Io = union(enum) {
        host: struct { x: ?[*]const u8, out: ?[*]u8 },
        resident: struct { x: u64, out: u64 },
    };

    fn writeSolo(self: *State, slot: usize, input: []const u8) !vk.VkDescriptorBufferInfo {
        return self.writeSoloPadded(slot, input, input.len);
    }

    fn writeSoloPadded(self: *State, slot: usize, input: []const u8, bytes: usize) !vk.VkDescriptorBufferInfo {
        try self.checkRange(bytes);
        const b = &self.solo[slot];
        try self.ensureBuffer(b, bytes, storage_usage, .host);
        @memcpy(b.mapped.?[0..input.len], input);
        @memset(b.mapped.?[input.len..bytes], 0);
        try self.flush(b.*);
        return b.bind(bytes);
    }

    pub fn lmHeadArgmax(self: *State, inputs: []const Input, out: ?[*]u8, push: common.ArgmaxPush) !void {
        try self.requireIdle();
        const dst = try common.writeSpan(out, 4);
        const count = push.groups(false);
        const bytes = try common.wordBytes(@as(u64, count) * 2);
        try self.checkRange(bytes);
        const grid = self.batchDenseGrid(count);
        if (grid.z > self.properties.limits.maxComputeWorkGroupCount[2]) return report("Argmax exceeds dispatch limits", .{});
        try self.ensurePipeline(.lm_head_argmax);
        try self.ensurePipeline(.lm_head_argmax_final);
        try self.reset();
        var bindings: [5]vk.VkDescriptorBufferInfo = undefined;
        for (inputs, bindings[0..inputs.len], 0..) |input, *binding, i| {
            const src = try common.readSpan(input.ptr, if (input.raw_bytes == 0) input.bytes else input.raw_bytes);
            binding.* = try self.writeSoloPadded(i, src, input.bytes);
        }
        if (inputs.len == 2) {
            bindings[2] = bindings[0];
            bindings[3] = bindings[0];
        }
        try self.ensureBuffer(&self.solo[4], bytes, storage_usage, .host);
        try self.ensureBuffer(&self.solo[5], 4, storage_usage, .host);
        bindings[4] = self.solo[4].bind(bytes);
        try self.begin();
        self.recordGrid(.lm_head_argmax, self.pipelines[@backingInt(Kernel.lm_head_argmax)].set, &bindings, grid.x, 1, grid.z, &push);
        self.betweenStages();
        self.record(.lm_head_argmax_final, self.pipelines[@backingInt(Kernel.lm_head_argmax_final)].set, &.{ bindings[4], self.solo[5].bind(4) }, 1, 1, &count);
        self.barrier(compute_stage, host_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT);
        try self.submit();
        try self.invalidate(self.solo[5]);
        @memcpy(dst, self.solo[5].mapped.?[0..4]);
    }

    pub fn gdnDecodeStep(
        self: *State,
        input: [7]?[*]const u8,
        state_in: ?[*]const u8,
        out: ?[*]u8,
        state_out: ?[*]u8,
        batch: u32,
        hk: u32,
        hv: u32,
        dk: u32,
        dv: u32,
        precision: u32,
    ) !void {
        try self.requireIdle();
        if (hv % hk != 0 or dk > 1024) return report("unsupported GDN dimensions", .{});
        if (precision >= 64 or precision & 3 == 3 or (precision >> 2) & 3 == 3 or (precision >> 4) == 3)
            return report("unsupported GDN precision", .{});
        const head_count = @as(u64, batch) * hv;
        const ab_bytes = try common.wordBytes(head_count);
        const qk_bytes = try common.wordBytes(@as(u64, batch) * hk * dk);
        const param_bytes = try common.wordBytes(hv);
        const out_words = head_count * dv;
        const out_bytes = try common.wordBytes(out_words);
        const state_bytes = try common.wordBytes(out_words * dk);
        const packed_bytes = try common.wordBytes(out_words + 2 * head_count + 2 * @as(u64, hv));
        const groups_y: u32 = @intCast(head_count);
        try self.checkGroups(dv, groups_y);
        try self.checkRange(qk_bytes);
        try self.checkRange(packed_bytes);
        try self.checkRange(state_bytes);

        const widths = [_]usize{ qk_bytes, qk_bytes, out_bytes, ab_bytes, ab_bytes, param_bytes, param_bytes };
        var src: [widths.len][]const u8 = undefined;
        for (input, widths, &src) |ptr, width, *span| span.* = try common.readSpan(ptr, width);
        const state_src: []const u8 = if (state_in) |ptr| try common.readSpan(ptr, state_bytes) else &.{};
        const dst = try common.writeSpan(out, out_bytes);
        const state_dst = try common.writeSpan(state_out, state_bytes);

        const pipe = &self.pipelines[@backingInt(Kernel.gdn)];
        if (pipe.pipeline == nil(vk.VkPipeline)) {
            const spec = specs.get(.gdn);
            const data = try readShader(self.directory, spec.filename);
            defer alloc.free(data);
            pipe.* = try self.createPipeline(spec, data);
        }
        try self.reset();
        const q = try self.writeSolo(0, src[0]);
        const k = try self.writeSolo(1, src[1]);
        const packed_input = &self.solo[2];
        const rec = &self.solo[3];
        const y = &self.solo[4];
        try self.ensureBuffer(packed_input, packed_bytes, storage_usage, .host);
        try self.ensureBuffer(rec, state_bytes, storage_usage, .host);
        try self.ensureBuffer(y, out_bytes, storage_usage, .host);

        var offset: usize = 0;
        for (src[2..]) |span| {
            @memcpy(packed_input.mapped.?[offset..][0..span.len], span);
            offset += span.len;
        }
        try self.flush(packed_input.*);
        const mapped_state = rec.mapped.?[0..state_bytes];
        if (state_src.len != 0) @memcpy(mapped_state, state_src) else @memset(mapped_state, 0);
        try self.flush(rec.*);

        const push = GdnPush{ .dk = dk, .dv = dv, .hv = hv, .repeat_factor = hv / hk, .precision = precision };
        try self.begin();
        self.record(.gdn, pipe.set, &.{
            q, k, packed_input.bind(packed_bytes), rec.bind(state_bytes), y.bind(out_bytes),
        }, dv, groups_y, &push);
        self.barrier(compute_stage, host_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT);
        try self.submit();
        try self.invalidate(y.*);
        try self.invalidate(rec.*);
        @memcpy(dst, y.mapped.?[0..out_bytes]);
        @memcpy(state_dst, mapped_state);
    }

    fn exl3DescriptorLimit(self: *const State) u32 {
        const limits = self.properties.limits;
        return @min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers);
    }

    fn exl3FusedKernel(self: *const State, rows: u32, rate: u32, packed_offset: vk.VkDeviceSize, bias: bool) ?Kernel {
        const tile: usize = switch (rows) {
            1 => 0,
            2...4 => 1,
            5...8 => 2,
            else => return null,
        };
        const variant = tile + @as(usize, if (bias) 3 else 0);
        const rate_index = std.mem.indexOfScalar(u32, fixed_exl3_rates, rate);
        const kernel = if (rate_index) |i| fixed_exl3_kernels[variant][i] else fused_exl3_kernels[variant];
        // Match packed_tiles, rotated, and exchange in exl3_mul1_qmm.comp.
        // Leave the legacy gate unchanged for dynamically rated shaders.
        const shared_bytes = if (rate_index != null)
            4 * 8 * 16 * rate + common.exl3_block * @sizeOf(f32) * @as(u32, switch (tile) {
                0 => 2, // scalar rotation and exchange
                1 => 8, // one vec4 row pack and exchange
                else => 12, // two vec4 row packs and exchange
            })
        else
            14 * 1024;
        const limits = self.properties.limits;
        // A slab view is legal at the device's storage-offset granularity,
        // but vector loads additionally need a 16-byte aligned trellis base.
        if (packed_offset % 16 != 0 or self.exl3DescriptorLimit() < specs.get(kernel).bindings or
            limits.maxComputeWorkGroupInvocations < common.exl3_block or limits.maxComputeWorkGroupSize[0] < common.exl3_block or
            limits.maxComputeSharedMemorySize < shared_bytes) return null;
        return kernel;
    }

    fn exl3FallbackPlan(rows: u32, bias: bool) struct { kernel: Kernel, row_groups: u32 } {
        const tile_rows: u32 = if (rows == 1) 1 else if (rows > 4 and rows <= 9) 9 else 4;
        return .{
            .kernel = switch (tile_rows) {
                9 => if (bias) .exl3_qmm_rows9_bias else .exl3_qmm_rows9,
                4 => if (bias) .exl3_qmm_rows4_bias else .exl3_qmm_rows4,
                else => if (bias) .exl3_qmm_bias else .exl3_qmm,
            },
            .row_groups = (rows - 1) / tile_rows + 1,
        };
    }

    pub fn exl3Forward(self: *State, weights: Exl3Weights, data: Exl3Io, shape: common.Exl3, m: u32) !void {
        try self.requireIdle();
        const k = shape.push.in;
        const out_groups = shape.push.out / common.exl3_block;
        try self.checkRange(shape.x_bytes);
        try self.checkRange(shape.out_bytes);
        for (shape.weights_bytes) |bytes| if (bytes != 0) try self.checkRange(bytes);

        // Validate pointers, logical handle sizes and aliases before allocating scratch.
        var dst: []u8 = &.{};
        var src: []const u8 = &.{};
        var x: vk.VkDescriptorBufferInfo = undefined;
        var out: vk.VkDescriptorBufferInfo = undefined;
        switch (data) {
            .host => |ptr| {
                dst = try common.writeSpan(ptr.out, shape.out_bytes);
                src = try common.readSpan(ptr.x, shape.x_bytes);
            },
            .resident => |h| {
                if (h.out == h.x) return report("EXL3 resident output must not alias an input", .{});
                x = try self.residentBinding(h.x, shape.x_bytes, shape.x_bytes);
                out = try self.residentBinding(h.out, shape.out_bytes, shape.out_bytes);
            },
        }
        var w_src: [4][]const u8 = @splat(&.{});
        var w: [4]vk.VkDescriptorBufferInfo = undefined;
        for (shape.weights_bytes, 0..) |bytes, j| {
            if (bytes == 0) continue;
            switch (weights) {
                .host => |p| w_src[j] = try common.readSpan(p[j], bytes),
                .resident => |h| {
                    if (data == .resident and data.resident.out == h[j])
                        return report("EXL3 resident output must not alias an input", .{});
                    w[j] = try self.residentBinding(h[j], bytes, bytes);
                },
                .persistent => |h| w[j] = try self.weightBinding(h[j], bytes),
            }
        }

        const dense = self.denseExl3Plan(shape, m, false);
        const fused = self.exl3FusedKernel(m, shape.push.rate_x2, if (weights == .host) 0 else w[0].offset, false);
        const fallback = exl3FallbackPlan(m, false);
        const qmm = fused orelse fallback.kernel;
        if (dense) |plan| {
            try self.ensurePipeline(plan.dot);
            try self.ensurePipeline(plan.finish);
        } else {
            try self.checkGroups(out_groups, if (fused != null) 1 else fallback.row_groups);
            if (fused == null) try self.checkGroups(k / common.exl3_block, m);
            try self.ensurePipeline(qmm);
        }
        try self.reset();
        if (dense) |plan| {
            try self.ensureBuffer(&self.exl3_rotated, plan.dots_bytes, storage_usage, .local);
        } else if (fused == null) try self.ensureBuffer(&self.exl3_rotated, shape.x_bytes, storage_usage, .local);
        const output = &self.solo[5];
        if (data == .host) {
            x = try self.writeSolo(0, src);
            try self.ensureBuffer(output, shape.out_bytes, storage_usage, .host);
            out = output.bind(shape.out_bytes);
        }
        if (weights == .host) for (w_src, 1.., &w) |span, slot, *binding| {
            if (span.len != 0) binding.* = try self.writeSolo(slot, span);
        };
        if (shape.push.use_out_scales == 0) w[3] = w[2]; // valid dummy descriptor, never read

        try self.begin();
        const batch_push = Exl3BatchPush{ .qmm = shape.push, .rows = m };
        const pipe = self.pipelines[@backingInt(qmm)];
        if (dense) |plan| {
            const sets = [2]vk.VkDescriptorSet{ self.pipelines[@backingInt(plan.dot)].set, self.pipelines[@backingInt(plan.finish)].set };
            try self.recordDenseExl3(plan, sets, self.exl3_rotated, shape.push, 0, .{ x, w[0], w[1], w[2], w[3], out, w[2] });
        } else if (fused != null) {
            self.record(qmm, pipe.set, &.{ x, w[0], w[1], w[2], w[3], out }, out_groups, 1, &batch_push);
        } else {
            const xh = self.exl3_rotated.bind(shape.x_bytes);
            self.record(.exl3_had, self.pipelines[@backingInt(Kernel.exl3_had)].set, &.{ x, w[1], xh }, k / common.exl3_block, m, &k);
            self.betweenStages();
            self.record(qmm, pipe.set, &.{ xh, w[0], w[2], w[3], out }, out_groups, fallback.row_groups, &batch_push);
        }
        if (data == .resident) {
            self.afterComputeWrites();
        } else {
            self.barrier(compute_stage, host_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_HOST_READ_BIT);
        }
        try self.submit();
        if (data == .host) {
            try self.invalidate(output.*);
            @memcpy(dst, output.mapped.?[0..dst.len]);
        }
    }

    pub fn exl3QuantizeTiles(self: *State, tiles: [*]const f32, packed_words: [*]i16, states: [*]u16, count: u32, rate_x2: u32) !void {
        try self.requireIdle();
        const x_stride = quant_length * @sizeOf(f32);
        const packed_stride = @as(usize, rate_x2) * 4 * @sizeOf(u32);
        const state_stride = quant_length * @sizeOf(u16);
        const src = try common.readSpan(@ptrCast(tiles), try quantBytes(count, x_stride));
        const packed_dst = try common.writeSpan(@ptrCast(packed_words), try quantBytes(count, packed_stride));
        const states_dst = try common.writeSpan(@ptrCast(states), try quantBytes(count, state_stride));
        for (tiles[0 .. src.len / @sizeOf(f32)]) |value| {
            if (!std.math.isFinite(value)) return report("EXL3 quantization requires finite float32 targets", .{});
        }

        const limits = self.properties.limits;
        if (limits.maxComputeSharedMemorySize < 2 * quant_suffixes * (@sizeOf(f32) + @sizeOf(u32)))
            return report("EXL3 quantization requires 16 KiB of workgroup memory", .{});
        if (limits.maxComputeWorkGroupInvocations < quant_lanes or limits.maxComputeWorkGroupSize[0] < quant_lanes)
            return report("EXL3 quantization requires 256 invocations per workgroup", .{});
        const chunk = @min(count, quant_chunk_tiles, limits.maxStorageBufferRange / quant_trace_bytes, limits.maxComputeWorkGroupCount[0]);
        try self.checkGroups(chunk, 1);
        const pipe = &self.pipelines[@backingInt(Kernel.exl3_quant)];
        if (pipe.pipeline == nil(vk.VkPipeline)) {
            const spec = specs.get(.exl3_quant);
            const data = try readShader(self.directory, spec.filename);
            defer alloc.free(data);
            pipe.* = try self.createPipeline(spec, data);
        }

        try self.reset();
        const trace_capacity = @as(usize, chunk) * quant_trace_bytes;
        if (self.quant_trace.capacity < trace_capacity) {
            // Release old storage before growth to stay within the trace cap.
            // reset() means no prior work is pending.
            self.destroyBuffer(&self.quant_trace);
            self.quant_trace = try self.allocateBuffer(trace_capacity, storage_usage, .local);
        }
        var start: usize = 0;
        while (start < count) {
            if (start != 0) try self.reset();
            const n: usize = @min(chunk, count - start);
            const x_bytes = n * x_stride;
            const packed_bytes = n * packed_stride;
            const state_bytes = n * state_stride;
            const x = try self.writeSolo(0, src[start * x_stride ..][0..x_bytes]);
            const packed_out = &self.solo[1];
            const state_out = &self.solo[2];
            try self.ensureBuffer(packed_out, packed_bytes, storage_usage, .host);
            try self.ensureBuffer(state_out, state_bytes, storage_usage, .host);

            try self.begin();
            self.record(.exl3_quant, pipe.set, &.{ x, self.quant_trace.bind(n * quant_trace_bytes), packed_out.bind(packed_bytes), state_out.bind(state_bytes) }, @intCast(n), 1, &rate_x2);
            // The trace is reused in the next chunk; packed/state writes go to the host.
            self.barrier(compute_stage, compute_stage | host_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_HOST_READ_BIT);
            try self.submit();
            try self.invalidate(packed_out.*);
            try self.invalidate(state_out.*);
            copyHalves(packed_dst[start * packed_stride ..][0..packed_bytes], packed_out.mapped.?[0..packed_bytes]);
            copyHalves(states_dst[start * state_stride ..][0..state_bytes], state_out.mapped.?[0..state_bytes]);
            start += n;
        }
    }

    fn quantBytes(count: u32, stride: usize) !usize {
        return std.math.mul(usize, count, stride) catch return report("EXL3 quantization size overflow", .{});
    }

    fn copyHalves(dst: []u8, src: []const u8) void {
        if (builtin.cpu.arch.endian() == .little) {
            @memcpy(dst, src);
        } else {
            for (0..dst.len / 4) |i| {
                dst[i * 4 ..][0..2].* = src[i * 4 + 2 ..][0..2].*;
                dst[i * 4 + 2 ..][0..2].* = src[i * 4 ..][0..2].*;
            }
        }
    }

    fn afterComputeWrites(self: *State) void {
        self.barrier(compute_stage, compute_stage | host_stage | transfer_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT | vk.VK_ACCESS_HOST_READ_BIT | vk.VK_ACCESS_TRANSFER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT);
    }

    fn clearOldBatchScratch(self: *State) void {
        for (self.batch_old_rotated.items) |*b| self.destroyBuffer(b);
        self.batch_old_rotated.clearAndFree(alloc);
    }

    /// Returns false if the selected device/queue cannot timestamp compute.
    pub fn prepareTimestamps(self: *State, capacity: u32) !bool {
        try self.requireIdle();
        const limits = self.properties.limits;
        if (self.timestamp_bits == 0 or limits.timestampComputeAndGraphics == 0 or
            !std.math.isFinite(limits.timestampPeriod) or limits.timestampPeriod <= 0) return false;
        if (capacity <= self.timestamp_capacity) return true;
        var ci = info(vk.VkQueryPoolCreateInfo, vk.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        ci.queryType = vk.VK_QUERY_TYPE_TIMESTAMP;
        ci.queryCount = capacity;
        var pool = nil(vk.VkQueryPool);
        try self.checkRun(self.device_api.vkCreateQueryPool(self.device, &ci, null, &pool), "vkCreateQueryPool");
        if (self.timestamp_pool != nil(vk.VkQueryPool)) self.device_api.vkDestroyQueryPool(self.device, self.timestamp_pool, null);
        self.timestamp_pool = pool;
        self.timestamp_capacity = capacity;
        return true;
    }

    pub fn beginTimestamps(self: *State) !void {
        try self.requireBatch();
        self.timestamp_count = 0;
        self.device_api.vkCmdResetQueryPool(self.command, self.timestamp_pool, 0, self.timestamp_capacity);
        try self.writeTimestamp(vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }

    pub fn markTimestamp(self: *State) !void {
        try self.writeTimestamp(vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    fn writeTimestamp(self: *State, stage: vk.VkPipelineStageFlagBits) !void {
        try self.requireBatch();
        if (self.timestamp_count >= self.timestamp_capacity) return report("Vulkan timestamp pool exhausted", .{});
        self.device_api.vkCmdWriteTimestamp(self.command, stage, self.timestamp_pool, self.timestamp_count);
        self.timestamp_count += 1;
    }

    /// Converts adjacent query pairs into milliseconds, handling counter wrap.
    pub fn timestampIntervals(self: *State, ticks: []u64, ms: []f64) !void {
        try self.requireIdle();
        if (ticks.len != self.timestamp_count or ticks.len != ms.len + 1 or self.timestamp_bits == 0)
            return report("Invalid Vulkan timestamp interval count", .{});
        const flags = vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT;
        try self.checkRun(self.device_api.vkGetQueryPoolResults(self.device, self.timestamp_pool, 0, self.timestamp_count, ticks.len * @sizeOf(u64), ticks.ptr, @sizeOf(u64), flags), "vkGetQueryPoolResults");
        const mask = @as(u64, std.math.maxInt(u64)) >> @as(u6, @intCast(64 - self.timestamp_bits));
        const ms_per_tick = @as(f64, self.properties.limits.timestampPeriod) / 1e6;
        for (ticks[0 .. ticks.len - 1], ticks[1..], ms) |left, right, *result|
            result.* = @as(f64, @floatFromInt((right -% left) & mask)) * ms_per_tick;
    }

    pub fn batchBegin(self: *State) !void {
        return self.beginBatch(null, false, false);
    }

    /// Validate the graph and provision internal scratch without allocating
    /// descriptors. The caller must abort, never submit, this batch.
    pub fn batchBeginProbe(self: *State) !void {
        return self.beginBatch(null, true, false);
    }

    pub fn batchBeginBound(self: *State, bindings: *BatchBindings) !void {
        return self.beginBatch(bindings, false, false);
    }

    pub fn recordBound(self: *State, bindings: *BatchBindings, context: anytype, comptime encode: anytype) !RecordedBatch {
        try self.requireIdle();
        if (!bindings.sealed) return report("Expected a sealed Vulkan binding cache", .{});
        var ci = info(vk.VkCommandBufferAllocateInfo, vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ci.commandPool = self.command_pool;
        ci.level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ci.commandBufferCount = 1;
        var record_batch: RecordedBatch = .{};
        try self.checkRun(self.device_api.vkAllocateCommandBuffers(self.device, &ci, &record_batch.command), "vkAllocateCommandBuffers (static batch)");
        errdefer record_batch.deinit(self);
        const saved = self.command;
        self.command = record_batch.command;
        defer self.command = saved;
        try self.beginBatch(bindings, false, true);
        defer self.finishBatch();
        try encode(context);
        if (self.batch_dispatches == 0) return report("Cannot record an empty static Vulkan batch", .{});
        self.afterComputeWrites();
        try self.checkRun(self.device_api.vkEndCommandBuffer(self.command), "vkEndCommandBuffer (static batch)");
        record_batch.dispatches = self.batch_dispatches;
        record_batch.barriers = self.batch_barriers;
        return record_batch;
    }

    pub fn submitRecorded(self: *State, batch: RecordedBatch) !void {
        try self.requireIdle();
        if (batch.command == null) return report("Missing static Vulkan command buffer", .{});
        try self.queueAndWait(batch.command, batch.dispatches);
    }

    pub fn batchUseBindings(self: *State, bindings: *BatchBindings) !void {
        try self.requireBatch();
        if (self.batch_bindings == null or !bindings.sealed) return report("Expected a sealed Vulkan binding cache", .{});
        self.batch_bindings = bindings;
    }

    pub const ResidentCopy = struct { source: u64, target: u64, source_offset: usize = 0, target_offset: usize = 0, bytes: usize };

    /// Resident-to-resident copies between compute stages. Both execution
    /// dependencies are required even when a preceding dispatch only read a target.
    pub fn batchCopyResidents(self: *State, copies: []const ResidentCopy) !void {
        try self.requireBatch();
        if (copies.len == 0) return;
        self.afterComputeWrites();
        for (copies) |entry| {
            if (entry.source == entry.target or entry.bytes == 0 or (entry.source_offset | entry.target_offset | entry.bytes) % 4 != 0)
                return report("Invalid Vulkan batch buffer copy", .{});
            const src = try self.lookup(entry.source, std.math.add(usize, entry.source_offset, entry.bytes) catch return report("Vulkan batch copy exceeds source", .{}));
            const dst = try self.lookup(entry.target, std.math.add(usize, entry.target_offset, entry.bytes) catch return report("Vulkan batch copy exceeds destination", .{}));
            if ((src.parent != 0 and !src.tensor_slab) or (!dst.tensor_slab and (dst.parent != 0 or dst.views != 0)))
                return report("Cannot batch copy Vulkan weight views", .{});
            const from = src.view_offset + entry.source_offset;
            const to = dst.view_offset + entry.target_offset;
            if (src.storage.buffer == dst.storage.buffer and from < to + entry.bytes and to < from + entry.bytes)
                return report("Overlapping Vulkan batch buffer copy", .{});
            const region = vk.VkBufferCopy{ .srcOffset = from, .dstOffset = to, .size = entry.bytes };
            self.device_api.vkCmdCopyBuffer(self.command, src.storage.buffer, dst.storage.buffer, 1, &region);
        }
        self.afterTransferWrite();
        self.batch_barrier_at = self.batch_dispatches;
    }

    fn beginBatch(self: *State, bindings: ?*BatchBindings, probe_only: bool, reusable: bool) !void {
        try self.reset();
        self.clearOldBatchScratch();
        if (bindings == null and !probe_only) for (self.batch_pools.items) |pool| {
            try self.checkRun(self.device_api.vkResetDescriptorPool(self.device, pool, 0), "vkResetDescriptorPool (batch)");
        };
        try self.beginCommand(reusable);
        self.batch_dispatches = 0;
        self.batch_barriers = 0;
        self.batch_barrier_at = 0;
        self.batch_pool_index = 0;
        self.batch_pool_used = 0;
        self.batch_bindings = bindings;
        self.batch_probe = probe_only;
        self.batch_recording = true;
    }

    fn requireBatch(self: *const State) common.Failure!void {
        if (!self.batch_recording) return report("No Vulkan batch is recording", .{});
    }

    pub fn batchBarrier(self: *State) !void {
        try self.requireBatch();
        if (self.batch_barrier_at == self.batch_dispatches) return;
        self.barrier(compute_stage, compute_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT);
        self.batch_barrier_at = self.batch_dispatches;
    }

    pub fn batchSubmit(self: *State) !void {
        try self.requireBatch();
        if (self.batch_probe) return report("Cannot submit a Vulkan descriptor probe", .{});
        if (self.batch_dispatches == 0) return self.batchAbort();
        defer self.finishBatch();
        self.afterComputeWrites();
        // A successful submission is synchronous. On a failed wait we keep
        // the descriptor pool and scratch alive until close waits for idle.
        try self.submit();
        self.clearOldBatchScratch();
    }

    pub fn batchAbort(self: *State) !void {
        if (!self.batch_recording) return;
        defer self.finishBatch();
        try self.resetCommand();
        self.clearOldBatchScratch();
    }

    fn finishBatch(self: *State) void {
        self.batch_recording = false;
        self.batch_bindings = null;
        self.batch_probe = false;
    }

    fn createBatchPool(self: *State) !vk.VkDescriptorPool {
        const size = vk.VkDescriptorPoolSize{
            .type = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = batch_sets_per_pool * max_bindings,
        };
        var pool = info(vk.VkDescriptorPoolCreateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool.maxSets = batch_sets_per_pool;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &size;
        var slab = nil(vk.VkDescriptorPool);
        try self.checkRun(self.device_api.vkCreateDescriptorPool(self.device, &pool, null, &slab), "vkCreateDescriptorPool (batch)");
        return slab;
    }

    fn batchSets(self: *State, kernels: []const Kernel, sets: []vk.VkDescriptorSet) !void {
        try self.requireBatch();
        var layouts: [3]vk.VkDescriptorSetLayout = undefined;
        std.debug.assert(kernels.len == sets.len and kernels.len <= layouts.len);
        if (kernels.len > batch_max_dispatches - self.batch_dispatches)
            return report("Vulkan batch exceeds {d} dispatches", .{batch_max_dispatches});
        for (kernels, layouts[0..kernels.len]) |kernel, *layout| {
            if (self.batch_bindings) |cache| {
                if (cache.sealed and self.pipelines[@backingInt(kernel)].pipeline == nil(vk.VkPipeline))
                    return report("Vulkan static batch uses an unprepared pipeline", .{});
            }
            try self.ensurePipeline(kernel);
            layout.* = self.pipelines[@backingInt(kernel)].set_layout;
        }
        if (self.batch_bindings != null or self.batch_probe) {
            @memset(sets, nil(vk.VkDescriptorSet));
            return;
        }
        // Grow in slabs; keep a multi-stage op in one allocation so a
        // descriptor allocation failure cannot leave a partial recording.
        const next_pool = kernels.len > batch_sets_per_pool - self.batch_pool_used;
        const index = self.batch_pool_index + @intFromBool(next_pool);
        if (index == self.batch_pools.items.len) {
            try self.batch_pools.ensureUnusedCapacity(alloc, 1);
            self.batch_pools.appendAssumeCapacity(try self.createBatchPool());
        }
        var request = info(vk.VkDescriptorSetAllocateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        request.descriptorPool = self.batch_pools.items[index];
        request.descriptorSetCount = @intCast(kernels.len);
        request.pSetLayouts = &layouts;
        const timing = self.batch_timing;
        const allocation_start = if (timing) |t| std.Io.Clock.Timestamp.now(t.io, .awake) else undefined;
        try self.checkRun(self.device_api.vkAllocateDescriptorSets(self.device, &request, sets.ptr), "vkAllocateDescriptorSets (batch)");
        if (timing) |t| {
            t.descriptor_ns += measuredNs(t.io, allocation_start);
            t.descriptor_allocations += 1;
        }
        self.batch_pool_index = index;
        self.batch_pool_used = (if (next_pool) @as(u32, 0) else self.batch_pool_used) + request.descriptorSetCount;
    }

    fn batchDenseGrid(self: *const State, n: u32) struct { x: u32, z: u32 } {
        const limit = self.properties.limits.maxComputeWorkGroupCount[0];
        const z = (n - 1) / limit + 1;
        return .{ .x = (n - 1) / z + 1, .z = z };
    }

    fn batchRecord(self: *State, kernel: Kernel, bindings: []const vk.VkDescriptorBufferInfo, x: u32, y: u32, z: u32, push: *const anyopaque) !void {
        try self.checkGroups(x, y);
        if (z > self.properties.limits.maxComputeWorkGroupCount[2]) return report("Dispatch exceeds Vulkan workgroup limits", .{});
        var set: [1]vk.VkDescriptorSet = undefined;
        try self.batchSets(&.{kernel}, &set);
        try self.recordBatchGrid(kernel, set[0], bindings, x, y, z, push);
        self.batch_dispatches += 1;
    }

    fn recordBatchGrid(self: *State, kernel: Kernel, set: vk.VkDescriptorSet, bindings: []const vk.VkDescriptorBufferInfo, x: u32, y: u32, z: u32, push: *const anyopaque) !void {
        if (self.batch_probe) return;
        if (self.batch_bindings) |cache| {
            const bound = try cache.get(self, kernel, bindings);
            self.dispatchBound(kernel, bound, x, y, z, push);
        } else self.recordGrid(kernel, set, bindings, x, y, z, push);
    }

    fn bindTensor(self: *State, handle: u64, bytes: usize) !vk.VkDescriptorBufferInfo {
        return self.residentBinding(handle, bytes, bytes);
    }

    fn rejectAlias(output: u64, inputs: []const u64) common.Failure!void {
        for (inputs) |input| if (input == output)
            return report("Vulkan batch output must not alias this input", .{});
    }

    pub fn batchGemv(self: *State, x: u64, w: u64, y: u64, b: u32, k: u32, n: u32) !void {
        return self.batchGemvRound(x, w, y, b, k, n, false);
    }

    pub fn batchGemvRound(self: *State, x: u64, w: u64, y: u64, b: u32, k: u32, n: u32, round_bf16: bool) !void {
        try self.requireBatch();
        try rejectAlias(y, &.{ x, w });
        const weights = try self.weightBinding(w, try common.tensorBytes(&.{ n, (k + 1) / 2 }));
        const push = common.GemvPush{ .out = n, .in = k, .scalar_weights = common.scalarWeightLoads(weights.offset), .round_bf16 = @intFromBool(round_bf16) };
        const grid = self.batchDenseGrid(n);
        const bindings = [_]vk.VkDescriptorBufferInfo{
            try self.bindTensor(x, try common.tensorBytes(&.{ b, k })),
            weights,
            try self.bindTensor(y, try common.tensorBytes(&.{ b, n })),
        };
        if (b == 1) return self.batchRecord(.gemv_bf16, &bindings, grid.x, 1, grid.z, &push);
        const tiled = GemvRowsPush{ .gemv = push, .rows = b };
        try self.batchRecord(.gemv_bf16_rows, &bindings, grid.x, (b - 1) / 4 + 1, grid.z, &tiled);
    }

    pub const QmmMeta = enum { fp16, bf16, fp32, infer_fp16_or_fp32 };

    fn batchMeta(self: *State, id: u64, shape: common.Qmm, meta: QmmMeta) !AffineMeta {
        return switch (meta) {
            .fp16 => .{ .binding = try self.weightBinding(id, shape.meta_bytes), .mode = 0 },
            .bf16 => .{ .binding = try self.weightBinding(id, shape.meta_bytes), .mode = 1 },
            .fp32 => .{ .binding = try self.weightBinding(id, try common.wordBytes(shape.meta_bytes / 2)), .mode = 2 },
            .infer_fp16_or_fp32 => self.affineMetaBinding(id, shape.meta_bytes),
        };
    }

    /// Quantize a BF16 shard directly into resident, row-major group-64 affine
    /// weights. Downloads only a validity flag; the caller owns the buffers.
    pub fn quantizeLmHead(self: *State, raw: u64, k: u32, shard: common.ArgmaxShard) !void {
        try self.requireIdle();
        const kernel: Kernel = switch (shard.bits) {
            6 => .lm_head_quantize_q6,
            8 => .lm_head_quantize_q8,
            else => return report("lm_head quantization requires 6 or 8 bits", .{}),
        };
        if (shard.group != common.lm_head_group or shard.scale_mode != 1 or shard.bias_mode != 1)
            return report("lm_head quantization requires group-64 BF16 metadata", .{});
        if (shard.out == 0 or k == 0) return report("Invalid lm_head quantization dimensions", .{});
        const shape = try common.Qmm.shapePacked(1, shard.out, k, shard.group, shard.bits);
        try rejectAlias(shard.weights, &.{ raw, shard.scales, shard.biases });
        try rejectAlias(shard.scales, &.{ raw, shard.biases });
        try rejectAlias(shard.biases, &.{raw});
        const groups: u32 = @intCast(shape.meta_bytes / 2);
        const grid = self.batchDenseGrid((groups - 1) / 2 + 1);
        const bindings = [_]vk.VkDescriptorBufferInfo{
            try self.weightBinding(raw, try common.tensorBytes(&.{ shard.out, k / 2 })),
            try self.bindTensor(shard.weights, shape.weights_bytes),
            try self.residentBinding(shard.scales, shape.meta_bytes, shape.padded_meta_bytes),
            try self.residentBinding(shard.biases, shape.meta_bytes, shape.padded_meta_bytes),
            try self.writeSolo(0, &.{ 0, 0, 0, 0 }),
        };
        try self.batchBegin();
        errdefer self.batchAbort() catch {};
        try self.batchRecord(kernel, &bindings, grid.x, 1, grid.z, &groups);
        try self.batchSubmit();
        try self.invalidate(self.solo[0]);
        if (std.mem.readInt(u32, self.solo[0].mapped.?[0..4], .little) != 0) return error.NonFiniteHeadWeight;
    }

    const HeadStage = struct {
        push: common.ArgmaxPush,
        bindings: [5]vk.VkDescriptorBufferInfo,
        vectorized: bool,

        fn kernel(stage: HeadStage, logits: bool) Kernel {
            if (!stage.vectorized) return if (logits) .lm_head_logits else .lm_head_argmax;
            return switch (stage.push.bits) {
                0 => if (logits) .lm_head_logits_bf16 else .lm_head_argmax_bf16,
                6 => if (logits) .lm_head_logits_q6 else .lm_head_argmax_q6,
                8 => if (logits) .lm_head_logits_q8 else .lm_head_argmax_q8,
                else => unreachable,
            };
        }
    };

    fn lmHeadStage(self: *State, inp: vk.VkDescriptorBufferInfo, p: common.ArgmaxPush, shard: common.ArgmaxShard) !HeadStage {
        var stage: HeadStage = .{ .push = p, .bindings = undefined, .vectorized = false };
        stage.bindings[0] = inp;
        if (try p.shape()) |shape| {
            const scale = try self.batchMeta(shard.scales, shape, try explicitMeta(shard.scale_mode));
            const bias = try self.batchMeta(shard.biases, shape, try explicitMeta(shard.bias_mode));
            stage.push.scale_mode = scale.mode;
            stage.push.bias_mode = bias.mode;
            stage.bindings[1] = try self.weightBinding(shard.weights, shape.weights_bytes);
            stage.bindings[2] = scale.binding;
            stage.bindings[3] = bias.binding;
            stage.vectorized = (p.bits == 6 or p.bits == 8) and p.group == common.lm_head_group and scale.mode == 1 and bias.mode == 1;
        } else {
            const weights = try self.weightBinding(shard.weights, try common.tensorBytes(&.{ shard.out, (p.in + 1) / 2 }));
            stage.bindings[1] = weights;
            stage.bindings[2] = inp;
            stage.bindings[3] = inp;
            stage.vectorized = p.in % 8 == 0 and common.scalarWeightLoads(weights.offset) == 0;
        }
        const threads = common.argmax_vector_threads;
        const limits = self.properties.limits;
        stage.vectorized = stage.vectorized and inp.offset % 16 == 0 and
            limits.maxComputeWorkGroupInvocations >= threads and limits.maxComputeWorkGroupSize[0] >= threads and
            self.subgroup_size != 0 and threads % self.subgroup_size == 0;
        return stage;
    }

    pub fn batchLmHeadLogits(self: *State, x: u64, y: u64, k: u32, rounding: u32, shard: common.ArgmaxShard) !void {
        try self.requireBatch();
        try rejectAlias(y, &.{ x, shard.weights, shard.scales, shard.biases });
        var stage = try self.lmHeadStage(try self.bindTensor(x, try common.wordBytes(k)), .{
            .out = shard.out,
            .in = k,
            .bits = shard.bits,
            .group = shard.group,
            .rounding = rounding,
        }, shard);
        stage.bindings[4] = try self.bindTensor(y, try common.wordBytes(shard.out));
        const grid = self.batchDenseGrid(stage.push.groups(stage.vectorized));
        try self.batchRecord(stage.kernel(true), &stage.bindings, grid.x, 1, grid.z, &stage.push);
    }

    pub fn batchLmHeadArgmax(self: *State, x: u64, y: u64, k: u32, rounding: u32, shards: []const common.ArgmaxShard) !void {
        return self.batchLmHeadArgmaxRows(x, y, 1, k, rounding, shards);
    }

    pub fn batchLmHeadArgmaxRows(self: *State, x: u64, y: u64, rows: u32, k: u32, rounding: u32, shards: []const common.ArgmaxShard) !void {
        try self.requireBatch();
        if (rows == 0 or shards.len == 0 or shards.len >= batch_max_dispatches) return report("Invalid lm_head batch dimensions", .{});
        try rejectAlias(y, &.{x});
        const inp = try self.bindTensor(x, try common.tensorBytes(&.{ rows, k }));
        const out = try self.bindTensor(y, try common.wordBytes(rows));
        // A fixed stack buffer covers the resident text graph. Preserve the
        // generic API for callers with a larger number of shards.
        var stack: [64]HeadStage = undefined;
        if (shards.len > stack.len and self.batch_bindings != null)
            return report("Static Vulkan lm_head exceeds stack shard limit", .{});
        const stages = if (shards.len <= stack.len) stack[0..shards.len] else try alloc.alloc(HeadStage, shards.len);
        defer if (shards.len > stack.len) alloc.free(stages);
        var tokens: u32 = 0;
        var count: u32 = 0;
        for (shards, stages) |shard, *stage| {
            if (@as(u64, tokens) + shard.out > std.math.maxInt(i32)) return report("lm_head vocabulary exceeds int32", .{});
            try rejectAlias(y, &.{ shard.weights, shard.scales, shard.biases });
            stage.* = try self.lmHeadStage(inp, .{
                .out = shard.out,
                .in = k,
                .bits = shard.bits,
                .group = shard.group,
                .rounding = rounding,
                .token_offset = tokens,
                .pair_offset = count,
            }, shard);
            tokens += shard.out;
            count += stage.push.groups(stage.vectorized);
        }
        const bytes = try common.tensorBytes(&.{ rows, count, 2 });
        try self.checkRange(bytes);
        try self.ensureBatchRotated(bytes);
        const pairs = self.batch_rotated.bind(bytes);
        // Shares the internal scratch arena with EXL3 input rotation.
        try self.batchBarrier();
        for (stages) |*stage| {
            const grid = self.batchDenseGrid(stage.push.groups(stage.vectorized));
            stage.bindings[4] = pairs;
            if (rows == 1) {
                try self.batchRecord(stage.kernel(false), &stage.bindings, grid.x, 1, grid.z, &stage.push);
            } else {
                const kernel: Kernel = switch (stage.kernel(false)) {
                    .lm_head_argmax_bf16 => .lm_head_argmax_rows_bf16,
                    .lm_head_argmax_q6 => .lm_head_argmax_rows_q6,
                    .lm_head_argmax_q8 => .lm_head_argmax_rows_q8,
                    else => .lm_head_argmax_rows,
                };
                const push = ArgmaxRowsPush{ .head = stage.push, .rows = rows, .pair_stride = count };
                try self.batchRecord(kernel, &stage.bindings, grid.x, (rows - 1) / 4 + 1, grid.z, &push);
            }
        }
        self.betweenStages();
        try self.batchRecord(if (rows == 1) .lm_head_argmax_final else .lm_head_argmax_rows_final, &.{ pairs, out }, 1, rows, 1, &count);
    }

    pub fn batchQmm(self: *State, ids: [5]u64, b: u32, k: u32, n: u32, bits: u32, group: u32, meta: QmmMeta) !void {
        try self.requireBatch();
        if (bits != 2 and bits != 3 and bits != 4 and bits != 6 and bits != 8)
            return report("Dense QMM bits must be 2, 3, 4, 6 or 8", .{});
        const shape = try common.Qmm.shapePacked(b, n, k, group, bits);
        try rejectAlias(ids[4], ids[0..4]);
        const scale = try self.batchMeta(ids[2], shape, meta);
        const bias = try self.batchMeta(ids[3], shape, meta);
        const weights = try self.weightBinding(ids[1], shape.weights_bytes);
        const push = common.DensePush{
            .qmm = shape.push,
            .scale_mode = scale.mode,
            .bias_mode = bias.mode,
            .scalar_weights = common.scalarWeightLoads(weights.offset),
        };
        const grid = self.batchDenseGrid(n);
        try self.batchRecord(.qmm_dense_affine, &.{
            try self.bindTensor(ids[0], shape.x_bytes),
            weights,
            scale.binding,
            bias.binding,
            try self.bindTensor(ids[4], shape.out_bytes),
        }, grid.x, b, grid.z, &push);
    }

    pub fn supportsRmsProjection(self: *const State) bool {
        const limits = self.properties.limits;
        return @min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers) >= 6 and
            limits.maxComputeSharedMemorySize >= (4 * lanes + 1) * @sizeOf(f32);
    }

    pub fn supportsFusedMoe(self: *const State) bool {
        const limits = self.properties.limits;
        return @min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers) >= 10 and
            limits.maxComputeSharedMemorySize >= 2048 * @sizeOf(f32) and
            limits.maxComputeWorkGroupInvocations >= 128 and limits.maxComputeWorkGroupSize[0] >= 128 and
            self.subgroup_size != 0 and 128 % self.subgroup_size == 0;
    }

    pub fn batchRmsGemv(self: *State, ids: [4]u64, b: u32, push: common.RmsGemvPush) !void {
        try self.requireBatch();
        if (!self.supportsRmsProjection()) return report("Device does not support fused RMS projections", .{});
        const k = push.in;
        const n = push.out;
        try common.validateRmsProjection(k, push.eps, push.add_one, push.round_mode);
        try rejectAlias(ids[3], ids[0..3]);
        const grid = self.batchDenseGrid((n - 1) / common.rms_tile + 1);
        try self.batchRecord(.rmsnorm_gemv_bf16, &.{
            try self.bindTensor(ids[0], try common.tensorBytes(&.{ b, k })),
            try self.weightBinding(ids[1], try common.wordBytes(k)),
            try self.weightBinding(ids[2], try common.tensorBytes(&.{ n, (k + 1) / 2 })),
            try self.bindTensor(ids[3], try common.tensorBytes(&.{ b, n })),
        }, grid.x, b, grid.z, &push);
    }

    fn explicitMeta(mode: u32) !QmmMeta {
        return switch (mode) {
            0 => .fp16,
            1 => .bf16,
            2 => .fp32,
            3 => .infer_fp16_or_fp32,
            else => report("Affine metadata must be FP16, BF16 or FP32", .{}),
        };
    }

    pub fn batchRmsQmm(self: *State, ids: [6]u64, b: u32, push: common.RmsQmmPush) !void {
        try self.requireBatch();
        if (!self.supportsRmsProjection()) return report("Device does not support fused RMS projections", .{});
        const p = push.rms;
        try common.validateRmsProjection(p.in, p.eps, p.add_one, p.round_mode);
        if (push.bits != 4 and push.bits != 6 and push.bits != 8)
            return report("Fused RMS QMM bits must be 4, 6 or 8", .{});
        const shape = try common.Qmm.shapePacked(b, p.out, p.in, push.group, push.bits);
        try rejectAlias(ids[5], ids[0..5]);
        const grid = self.batchDenseGrid((p.out - 1) / common.rms_tile + 1);
        const sc = try self.batchMeta(ids[3], shape, try explicitMeta(push.scale_mode));
        const bi = try self.batchMeta(ids[4], shape, try explicitMeta(push.bias_mode));
        var resolved = push;
        resolved.scale_mode = sc.mode;
        resolved.bias_mode = bi.mode;
        try self.batchRecord(.rmsnorm_qmm_affine, &.{
            try self.bindTensor(ids[0], shape.x_bytes),
            try self.weightBinding(ids[1], try common.wordBytes(p.in)),
            try self.weightBinding(ids[2], shape.weights_bytes),
            sc.binding,
            bi.binding,
            try self.bindTensor(ids[5], shape.out_bytes),
        }, grid.x, b, grid.z, &resolved);
    }

    pub fn fusedMoe(self: *State, inputs: [9]Input, out: ?[*]u8, out_bytes: usize, push: common.ExpertPush) !void {
        if (!self.supportsFusedMoe()) return report("Device does not support the fused SRAM expert", .{});
        try self.dispatch(.fused_moe_in_sram_affine, &inputs, out, out_bytes, 1, 1, &push);
    }

    pub fn batchFusedMoe(self: *State, ids: [10]u64, push: common.ExpertPush) !void {
        try self.requireBatch();
        if (!self.supportsFusedMoe()) return report("Device does not support the fused SRAM expert", .{});
        const gu, const dn = try push.shapes();
        try rejectAlias(ids[9], ids[0..9]);
        const x = try self.bindTensor(ids[0], gu.x_bytes);
        const gs = try self.batchMeta(ids[2], gu, try explicitMeta(push.gu.scale_mode));
        const gb = try self.batchMeta(ids[3], gu, try explicitMeta(push.gu.bias_mode));
        const ds = try self.batchMeta(ids[5], dn, try explicitMeta(push.dn.scale_mode));
        const db = try self.batchMeta(ids[6], dn, try explicitMeta(push.dn.bias_mode));
        var resolved = push;
        resolved.gu.scale_mode = gs.mode;
        resolved.gu.bias_mode = gb.mode;
        resolved.dn.scale_mode = ds.mode;
        resolved.dn.bias_mode = db.mode;
        try self.batchRecord(.fused_moe_in_sram_affine, &.{
            x,
            try self.weightBinding(ids[1], gu.weights_bytes),
            gs.binding,
            gb.binding,
            try self.weightBinding(ids[4], dn.weights_bytes),
            ds.binding,
            db.binding,
            if (push.flags & common.ExpertPush.rotate != 0) try self.weightBinding(ids[7], 64 * @sizeOf(f32)) else x,
            if (push.flags & common.ExpertPush.weighted != 0) try self.bindTensor(ids[8], try common.wordBytes(@as(u64, push.rank) + 1)) else x,
            try self.bindTensor(ids[9], dn.out_bytes),
        }, 1, 1, 1, &resolved);
    }

    pub fn supportsFusedExl3(self: *const State, split: bool) bool {
        const limits = self.properties.limits;
        const kernel = exl3ExpertKernel(split);
        return @min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers) >= specs.get(kernel).bindings and
            limits.maxComputeSharedMemorySize >= (2048 + 4 * 128) * @sizeOf(f32) and
            limits.maxComputeWorkGroupInvocations >= 128 and limits.maxComputeWorkGroupSize[0] >= 128;
    }

    pub fn exl3ExpertKernel(split: bool) Kernel {
        return if (split) .fused_moe_in_sram_exl3_split else .fused_moe_in_sram_exl3;
    }

    // IDs: x; gate/up (trellis, suh, svh, scales); down (same order);
    // router, y; optional separate up (same four weight handles).
    pub fn batchFusedExl3(self: *State, ids: [15]u64, push: common.Exl3ExpertPush) !void {
        try self.requireBatch();
        const p = common.Exl3ExpertPush;
        const shape = try push.shapes();
        const split = shape.up != null;
        if (!self.supportsFusedExl3(split)) return report("Device does not support this fused EXL3 SRAM expert", .{});
        try rejectAlias(ids[10], ids[0..10]);
        if (split) try rejectAlias(ids[10], ids[11..15]);
        const x = try self.bindTensor(ids[0], shape.gu.x_bytes);
        const guh = try self.weightBinding(ids[2], shape.gu.weights_bytes[1]);
        const guv = try self.weightBinding(ids[3], shape.gu.weights_bytes[2]);
        const dnv = try self.weightBinding(ids[7], shape.dn.weights_bytes[2]);
        const y = try self.bindTensor(ids[10], shape.dn.out_bytes);
        var bindings: [14]vk.VkDescriptorBufferInfo = undefined;
        bindings[1] = try self.weightBinding(ids[1], shape.gu.weights_bytes[0]);
        bindings[2] = guv;
        bindings[3] = if (push.flags & p.gu_scaled != 0) try self.weightBinding(ids[4], shape.gu.weights_bytes[3]) else guv;
        bindings[4] = try self.weightBinding(ids[5], shape.dn.weights_bytes[0]);
        bindings[5] = try self.weightBinding(ids[6], shape.dn.weights_bytes[1]);
        bindings[6] = dnv;
        bindings[7] = if (push.flags & p.dn_scaled != 0) try self.weightBinding(ids[8], shape.dn.weights_bytes[3]) else dnv;
        bindings[8] = if (push.flags & p.weighted != 0) try self.bindTensor(ids[9], try common.wordBytes(@as(u64, push.rank) + 1)) else x;
        var uph = guh;
        if (shape.up) |up| {
            uph = try self.weightBinding(ids[12], up.weights_bytes[1]);
            const upv = try self.weightBinding(ids[13], up.weights_bytes[2]);
            bindings[10] = try self.weightBinding(ids[11], up.weights_bytes[0]);
            bindings[11] = upv;
            bindings[12] = if (push.flags & p.up_scaled != 0) try self.weightBinding(ids[14], up.weights_bytes[3]) else upv;
            bindings[13] = y;
        } else bindings[9] = y;
        const bytes = shape.gu.x_bytes;
        const extra = if (split and ids[2] != ids[12]) std.mem.alignForward(usize, bytes, @intCast(self.properties.limits.minStorageBufferOffsetAlignment)) else 0;
        try self.checkRange(bytes + extra);
        try self.ensureBatchRotated(bytes + extra);
        const xh = self.batch_rotated.bind(bytes);
        bindings[0] = xh;
        try self.batchBarrier();
        try self.batchRecord(.exl3_had, &.{ x, guh, xh }, push.in / common.exl3_block, 1, 1, &push.in);
        if (split) {
            var xup = xh;
            if (extra != 0) {
                xup.offset = extra;
                try self.batchRecord(.exl3_had, &.{ x, uph, xup }, push.in / common.exl3_block, 1, 1, &push.in);
            }
            bindings[9] = xup;
        }
        self.betweenStages();
        try self.batchRecord(exl3ExpertKernel(split), bindings[0..if (split) 14 else 10], 1, 1, 1, &push);
    }

    pub fn supportsIndexedMoe(self: *const State, exl3: bool) bool {
        const limits = self.properties.limits;
        const kernel: Kernel = if (exl3) .indexed_exl3_down else .fused_moe_indexed_affine;
        return @min(limits.maxPerStageDescriptorStorageBuffers, limits.maxDescriptorSetStorageBuffers) >= specs.get(kernel).bindings and
            limits.maxComputeSharedMemorySize >= (if (exl3) @as(u32, 3 * common.exl3_block) else 2048) * @sizeOf(f32) and
            limits.maxComputeWorkGroupInvocations >= 128 and limits.maxComputeWorkGroupSize[0] >= 128 and
            (exl3 or (self.subgroup_size != 0 and 128 % self.subgroup_size == 0));
    }

    fn wordSlab(self: *State, id: u64) !vk.VkDescriptorBufferInfo {
        const bytes = (try self.lookup(id, 0)).bytes;
        if (bytes % 4 != 0) return report("Indexed MoE slab must contain whole words", .{});
        return self.weightBinding(id, bytes);
    }

    // x, gate slab, down slab, optional up slab, LUT, GPU top-k ids/weights,
    // y, optional HERO signs. The LUT is read only by shaders; no host route
    // readback. Independent EXL3 route rows are reduced in original rank order.
    pub fn batchIndexedMoe(self: *State, ids: [9]u64, config: common.IndexedMoePush, exl3: bool) !void {
        return self.batchIndexedMoeImpl(ids, config, exl3, 1, null);
    }

    pub fn batchIndexedExl3Rows(self: *State, ids: [9]u64, config: common.IndexedMoePush, m: u32) !void {
        return self.batchIndexedMoeImpl(ids, config, true, m, null);
    }

    const SharedDownDot = struct {
        rows: u32,
        width: u32,
        dots: u64,
        signs: u64,
        scales: u64,
    };
    const SharedMoeBindings = struct {
        values: [2]vk.VkDescriptorBufferInfo,
        metadata: ?[2]vk.VkDescriptorBufferInfo = null,
    };

    // Qwen's shared-expert output (or unfinished projection) and router gate.
    pub fn batchIndexedExl3Shared(self: *State, ids: [9]u64, config: common.IndexedMoePush, m: u32, shared_out: u64, logits: u64, dot: ?SharedDownDot) !void {
        try config.validate(true);
        try rejectAlias(ids[7], &.{ shared_out, logits });
        var shared: SharedMoeBindings = .{ .values = .{
            try self.bindTensor(shared_out, try common.tensorBytes(&.{ m, if (dot == null) 1 else 2, config.out })),
            try self.bindTensor(logits, try common.tensorBytes(&.{ m, config.experts + 1 })),
        } };
        if (dot) |d| {
            if (d.rows != m or d.width != config.out or d.dots != shared_out)
                return report("Shared EXL3 dot does not match the routed output shape", .{});
            try rejectAlias(ids[7], &.{ d.signs, d.scales });
            const bytes = try common.wordBytes(config.out);
            shared.metadata = .{ try self.weightBinding(d.signs, bytes), try self.weightBinding(d.scales, bytes) };
        }
        return self.batchIndexedMoeImpl(ids, config, true, m, shared);
    }

    fn batchIndexedMoeImpl(self: *State, ids: [9]u64, config: common.IndexedMoePush, exl3: bool, m: u32, shared: ?SharedMoeBindings) !void {
        try self.requireBatch();
        if (m == 0 or m > 64) return report("Invalid indexed MoE row count", .{});
        if (!self.supportsIndexedMoe(exl3)) return report("Device does not support indexed MoE", .{});
        try config.validate(exl3);
        try rejectAlias(ids[7], ids[0..7]);
        try rejectAlias(ids[7], ids[8..9]);
        const split = config.flags & common.IndexedMoePush.split != 0;
        const rotate = config.flags & common.IndexedMoePush.rotate != 0;
        const x_bytes = try common.tensorBytes(&.{ m, config.in });
        const route_bytes = try common.tensorBytes(&.{ m, config.top_k });
        const gate = try self.wordSlab(ids[1]);
        const bindings: [9]vk.VkDescriptorBufferInfo = .{
            try self.bindTensor(ids[0], x_bytes),
            gate,
            try self.wordSlab(ids[2]),
            if (split) try self.wordSlab(ids[3]) else gate,
            try self.weightBinding(ids[4], try common.tensorBytes(&.{ config.experts, common.IndexedMoePush.lut_words })),
            try self.bindTensor(ids[5], route_bytes),
            try self.bindTensor(ids[6], route_bytes),
            try self.bindTensor(ids[7], try common.tensorBytes(&.{ m, config.out })),
            if (rotate) try self.weightBinding(ids[8], signs_bytes) else gate,
        };
        if (exl3) return self.batchIndexedExl3(bindings, config, split, m, shared);
        if (config.top_k > batch_max_dispatches - self.batch_dispatches) return report("Too many indexed MoE dispatches in batch", .{});
        var push = config;
        while (push.rank < push.top_k) : (push.rank += 1) {
            try self.batchBarrier();
            try self.batchRecord(.fused_moe_indexed_affine, &bindings, 1, 1, 1, &push);
        }
    }

    const IndexedExl3Scratch = struct {
        rotated: usize,
        mid: usize,
        dots: usize,
        rows: usize,
        offset: usize,
        bytes: usize,

        fn layout(config: common.IndexedMoePush, m: u32, planes: u32, parts: u32, alignment: usize) !IndexedExl3Scratch {
            // Scratch is FP32, independent of the per-expert trellis rates.
            const routes = m * config.top_k;
            const rotated_size = try common.tensorBytes(&.{ routes, planes, config.in });
            const mid_size = try common.tensorBytes(&.{ routes, config.intermediate });
            const route_map = if (m == 1) 0 else @max(rotated_size, mid_size) + try common.tensorBytes(&.{ routes, 4 });
            const rotated = @max(rotated_size, route_map);
            const mid = @max(mid_size, route_map);
            const dots = try common.tensorBytes(&.{ routes, parts, 2, config.intermediate });
            const rows = try common.tensorBytes(&.{ routes, config.out + 1 });
            // Alternate two non-overlapping scratch spans across stages.
            const offset = std.mem.alignForward(usize, @max(rotated, mid), alignment);
            return .{ .rotated = rotated, .mid = mid, .dots = dots, .rows = rows, .offset = offset, .bytes = offset + @max(dots, rows) };
        }
    };

    fn batchIndexedExl3(self: *State, bindings: [9]vk.VkDescriptorBufferInfo, config: common.IndexedMoePush, split: bool, m: u32, shared: ?SharedMoeBindings) !void {
        if (5 > batch_max_dispatches - self.batch_dispatches) return report("Too many indexed EXL3 dispatches in batch", .{});
        const block = common.exl3_block;
        const planes: u32 = if (split) 2 else 1;
        // Independent, balanced K slices boost occupancy for narrow gate/up.
        const parts = @min(4, (config.in + 511) / 512);
        var push = IndexedExl3Push{ .moe = config, .parts = parts };
        if (m > 1) push.moe.rank = m;
        const routes = m * config.top_k;
        const scratch = try IndexedExl3Scratch.layout(config, m, planes, parts, self.storageBufferAlignment());
        try self.checkRange(scratch.bytes);
        try self.ensureBatchRotated(scratch.bytes);
        const rotated = self.batch_rotated.bind(scratch.rotated);
        const mid = self.batch_rotated.bind(scratch.mid);
        var dots = self.batch_rotated.bind(scratch.dots);
        var rows = self.batch_rotated.bind(scratch.rows);
        dots.offset = scratch.offset;
        rows.offset = scratch.offset;
        const weights = bindings[1..6].*;
        // The deferred shared dot writes its own buffer, independent of this
        // Hadamard. Its entry barrier already made inputs and scratch ready.
        if (shared == null or shared.?.metadata == null) try self.batchBarrier();
        const fused_had = m == 1 and !split and config.in == 2048 and parts == 4 and
            builtin.os.tag == .macos and self.properties.vendorID == 0x106b and self.subgroup_size == 32 and
            self.properties.limits.maxComputeSharedMemorySize >= 4096;
        if (fused_had) {
            try self.batchRecord(.indexed_exl3_dot_had_single, &(.{bindings[0]} ++ weights ++ .{dots}), 2 * config.intermediate / 64, routes, parts, &push);
        } else {
            try self.batchRecord(.indexed_exl3_had, &(.{bindings[0]} ++ weights ++ .{rotated}), config.in / block, routes, planes, &push);
            try self.batchBarrier();
            try self.batchRecord(if (m == 1) .indexed_exl3_dot_single else .indexed_exl3_dot, &(.{rotated} ++ weights ++ .{dots}), 2 * config.intermediate / 64, routes, parts, &push);
        }
        try self.batchBarrier();
        try self.batchRecord(.indexed_exl3_activate, &(.{dots} ++ weights ++ .{mid}), config.intermediate / block, routes, 1, &push);
        try self.batchBarrier();
        try self.batchRecord(if (m == 1) .indexed_exl3_down_single else .indexed_exl3_down, &(.{mid} ++ weights ++ .{ rows, bindings[6] }), config.out / block, routes, 1, &push);
        try self.batchBarrier();
        const output = .{ rows, bindings[7] };
        if (shared) |extra| {
            if (extra.metadata) |metadata| {
                try self.batchRecord(.indexed_exl3_reduce_shared_dot, &(output ++ extra.values ++ metadata), config.out / block, m, 1, &push);
            } else {
                try self.batchRecord(.indexed_exl3_reduce_shared, &(output ++ extra.values), config.out / block, m, 1, &push);
            }
        } else {
            try self.batchRecord(.indexed_exl3_reduce, &output, config.out / block, m, 1, &push);
        }
    }

    pub fn batchRmsNorm(self: *State, x: u64, w: u64, y: u64, rows: u32, cols: u32, eps: f32, add_one: u32, per_row: bool) !void {
        return self.batchRmsNormRound(x, w, y, rows, cols, eps, add_one, per_row, false);
    }

    pub fn batchRmsNormRound(self: *State, x: u64, w: u64, y: u64, rows: u32, cols: u32, eps: f32, add_one: u32, per_row: bool, round_bf16: bool) !void {
        try self.requireBatch();
        // The shader finishes its row reduction before the output loop;
        // each lane then overwrites only the elements it reads itself.
        try rejectAlias(y, &.{w});
        const bytes = try common.tensorBytes(&.{ rows, cols });
        const push = common.RmsNormPush{ .width = cols, .eps = eps, .add_one = add_one, .weight_stride = if (per_row) cols else 0, .round_bf16 = @intFromBool(round_bf16) };
        try self.batchRecord(.rmsnorm, &.{
            try self.bindTensor(x, bytes),
            try self.weightBinding(w, if (per_row) bytes else try common.wordBytes(cols)),
            try self.bindTensor(y, bytes),
        }, rows, 1, 1, &push);
    }

    pub fn batchHc(self: *State, ids: [8]u64, b: u32, hidden: u32, eps: f32, with_inj: bool, concat: bool, modes: [3]u32) !void {
        try self.requireBatch();
        const width_bytes = try common.tensorBytes(&.{ 4, hidden });
        const norm_bytes = (try self.lookup(ids[1], 0)).bytes;
        const shared_norm_bytes = try common.wordBytes(hidden);
        if (norm_bytes != shared_norm_bytes and norm_bytes != width_bytes)
            return report("HC norm must contain hidden or 4*hidden FP32 elements", .{});
        const down_bytes = (try self.lookup(ids[2], 0)).bytes;
        const rank = (down_bytes / width_bytes) -| (if (concat) @as(usize, 4) else 0);
        if (rank == 0 or rank > 1024 or down_bytes % width_bytes != 0)
            return report("HC down weight must be FP32 [rank, 4*hidden] (with four extra rows in concat mode), rank in 1..1024", .{});
        const up_bytes = rank * width_bytes;
        if (concat and (try self.lookup(ids[3], 0)).bytes != up_bytes)
            return report("HC concat requires an up weight of exactly [4*hidden, rank] FP32 elements", .{});
        const h_bytes = try common.tensorBytes(&.{ b, 4, hidden });
        const out_bytes = try common.tensorBytes(&.{ b, hidden });
        const h = try self.bindTensor(ids[0], h_bytes);
        const copy_prev = ids[6] != 0 and ids[6] != ids[0];
        const inputs = ids[0..if (with_inj) 5 else 4];
        try rejectAlias(ids[5], inputs);
        if (copy_prev) {
            try rejectAlias(ids[6], inputs);
            try rejectAlias(ids[6], &.{ids[5]});
        }
        if (with_inj) try rejectAlias(ids[7], ids[0..7]);
        const push = common.HcBatchPush{ .hc = .{
            .hidden = hidden,
            .rank = @intCast(rank),
            .norm_stride = if (norm_bytes == shared_norm_bytes) 0 else hidden,
            .with_inject = @intFromBool(with_inj),
            .input_mode = modes[0],
            .down_mode = modes[1],
            .inject_mode = modes[2],
            .eps = eps,
        }, .copy_prev = @intFromBool(copy_prev) };
        const input = .{ h, try self.weightBinding(ids[1], norm_bytes), try self.weightBinding(ids[2], down_bytes), try self.weightBinding(ids[3], up_bytes) };
        const output = .{
            try self.bindTensor(ids[5], out_bytes),
            if (copy_prev) try self.bindTensor(ids[6], h_bytes) else h,
            if (with_inj) try self.bindTensor(ids[7], try common.tensorBytes(&.{ b, 4 })) else h,
        };
        if (concat) {
            try self.batchRecord(.hc_gated_residual_concat, &(input ++ output), b, 1, 1, &push);
        } else {
            const inject = if (with_inj) try self.weightBinding(ids[4], try common.tensorBytes(&.{ 4, 4, hidden })) else h;
            try self.batchRecord(.hc_gated_residual_batch, &(input ++ .{inject} ++ output), b, 1, 1, &push);
        }
    }

    pub fn reserveBatchScratch(self: *State, bytes: usize) !void {
        try self.requireIdle();
        try self.checkRange(bytes);
        try self.ensureBatchRotated(bytes);
        self.clearOldBatchScratch();
    }

    fn ensureBatchRotated(self: *State, bytes: usize) !void {
        if (self.batch_rotated.capacity >= bytes) return;
        if (self.batch_bindings != null or self.binding_pools.items.len != 0)
            return report("Cannot resize Vulkan scratch referenced by static bindings", .{});
        if (self.batch_rotated.capacity != 0) try self.batch_old_rotated.ensureUnusedCapacity(alloc, 1);
        // Grow geometrically, keeping older scratch alive until it can no
        // longer be referenced by a recorded command.
        const capacity = @max(bytes, @min(@as(usize, self.storageBufferRange()), self.batch_rotated.capacity *| 2));
        const fresh = self.allocateBuffer(capacity, storage_usage, .local) catch |err| blk: {
            if (capacity == bytes or self.broken) return err;
            common.clearError();
            break :blk try self.allocateBuffer(bytes, storage_usage, .local);
        };
        if (self.batch_rotated.capacity != 0) self.batch_old_rotated.appendAssumeCapacity(self.batch_rotated);
        self.batch_rotated = fresh;
    }

    const DenseExl3 = struct {
        dot: Kernel,
        finish: Kernel,
        parts: u32,
        dots_bytes: usize,
        rows: u32 = 1,

        // Workgroup geometry of EXL3_DENSE_DOT in exl3_mul1_qmm.comp.
        const lanes = 128;
        const columns = 64;
        const max_slice = 512;
        // Unlike standalone dot kernels, the bundle uses a binding-selecting
        // load followed by a SIMD32 shuffle of one whole word per lane.
        const bundle_rate = 8;

        fn slice(k: u32) u32 {
            // Wide K has enough independent column tiles with four Had
            // blocks per workgroup; shorter projections keep split-K width.
            return if (k >= 2048) max_slice else 256;
        }
    };

    fn denseExl3Plan(self: *const State, shape: common.Exl3, rows: u32, bias: bool) ?DenseExl3 {
        const k = shape.push.in;
        const n = shape.push.out;
        // Apple SIMD32 owns a complete trellis tile. Other devices use the
        // portable fused or pre-rotated row-tiled kernels.
        if (builtin.os.tag != .macos or self.properties.vendorID != 0x106b or self.subgroup_size != 32 or
            rows == 0 or rows > 64 or k < 512 or n < 512 or @as(u64, k) * n < 512 * 1024) return null;
        const rate_index = std.mem.indexOfScalar(u32, fixed_exl3_rates, shape.push.rate_x2) orelse return null;
        const finish: Kernel = if (bias) .exl3_dense_finish_bias else .exl3_dense_finish;
        const limits = self.properties.limits;
        const parts = (k - 1) / DenseExl3.slice(k) + 1;
        const bytes = @as(u64, n) * parts * rows * @sizeOf(f32);
        if (limits.maxComputeWorkGroupInvocations < DenseExl3.lanes or limits.maxComputeWorkGroupSize[0] < DenseExl3.lanes or
            limits.maxComputeSharedMemorySize < DenseExl3.max_slice * @sizeOf(f32) * @as(u32, if (rows == 1) 1 else 4) or
            limits.maxComputeWorkGroupCount[0] < n / DenseExl3.columns or limits.maxComputeWorkGroupCount[1] < parts or
            limits.maxComputeWorkGroupCount[2] < rows or self.exl3DescriptorLimit() < specs.get(finish).bindings or bytes > limits.maxStorageBufferRange) return null;
        const kernels = if (rows == 1) dense_exl3_kernels else dense_exl3_rows_kernels;
        return .{ .dot = kernels[rate_index], .finish = finish, .parts = parts, .dots_bytes = @intCast(bytes), .rows = rows };
    }

    fn recordDenseExl3(self: *State, plan: DenseExl3, sets: [2]vk.VkDescriptorSet, scratch: Buffer, qmm: common.Exl3Push, rounding: u32, bindings: [7]vk.VkDescriptorBufferInfo) !void {
        const n = qmm.out;
        const dots = scratch.bind(plan.dots_bytes);
        const push = DenseExl3RowsPush{ .dense = .{ .qmm = qmm, .parts = plan.parts, .rounding = rounding }, .rows = plan.rows };
        const dot_rows = (plan.rows - 1) / 4 + 1;
        const input = [_]vk.VkDescriptorBufferInfo{ bindings[0], bindings[1], dots, bindings[2] };
        const epilogue = [_]vk.VkDescriptorBufferInfo{ dots, bindings[3], bindings[4], bindings[5], bindings[6] };
        if (self.batch_recording) {
            try self.recordBatchGrid(plan.dot, sets[0], &input, n / DenseExl3.columns, plan.parts, dot_rows, &push);
            self.betweenStages();
            try self.recordBatchGrid(plan.finish, sets[1], epilogue[0..specs.get(plan.finish).bindings], n / common.exl3_block, 1, plan.rows, &push);
        } else {
            self.recordGrid(plan.dot, sets[0], &input, n / DenseExl3.columns, plan.parts, dot_rows, &push);
            self.betweenStages();
            self.recordGrid(plan.finish, sets[1], epilogue[0..specs.get(plan.finish).bindings], n / common.exl3_block, 1, plan.rows, &push);
        }
    }

    /// Record just the dense shared down dot. The caller owns `dots`, since
    /// the routed stages reuse the ordinary EXL3 scratch before the merge.
    pub fn batchExl3SharedDownDot(self: *State, x: u64, p: anytype, dots: u64, m: u32) !?SharedDownDot {
        try self.requireBatch();
        if (p.scales == 0 or self.exl3DescriptorLimit() < specs.get(.indexed_exl3_reduce_shared_dot).bindings) return null;
        const shape = try common.Exl3.shape(m, p.n, p.k, p.rate, true);
        const plan = self.denseExl3Plan(shape, m, false) orelse return null;
        if (plan.parts != 2) return null;
        try rejectAlias(dots, &.{ x, p.trellis, p.suh, p.svh, p.scales });
        const push = DenseExl3RowsPush{ .dense = .{ .qmm = shape.push, .parts = plan.parts, .rounding = 1 }, .rows = m };
        try self.batchBarrier();
        try self.batchRecord(plan.dot, &.{
            try self.bindTensor(x, shape.x_bytes),
            try self.weightBinding(p.trellis, shape.weights_bytes[0]),
            try self.bindTensor(dots, plan.dots_bytes),
            try self.weightBinding(p.suh, shape.weights_bytes[1]),
        }, p.n / DenseExl3.columns, plan.parts, (m - 1) / 4 + 1, &push);
        return .{ .rows = m, .width = p.n, .dots = dots, .signs = p.svh, .scales = p.scales };
    }

    /// Record a bundle of 4-bpw EXL3 projections in two dispatches.
    /// The caller orders input/scratch reuse before this group; unrelated
    /// dispatches can run between that barrier and the initial dot.
    /// A false return leaves the command stream untouched so the caller can
    /// record each projection at its actual rate (including on Apple SIMD32).
    pub fn batchExl3Group(self: *State, x: u64, projections: anytype, outputs: []const u64, b: u32, swiglu: bool) !bool {
        return self.batchExl3GroupSide(x, projections, outputs, b, swiglu, null);
    }

    pub const SideGemv = struct { weight: u64, out: u64, cols: u32 };

    /// Add disjoint workgroups for an independent, aligned BF16 GEMV.
    pub fn batchExl3GroupSide(self: *State, x: u64, projections: anytype, outputs: []const u64, b: u32, swiglu: bool, side: ?SideGemv) !bool {
        try self.requireBatch();
        if (projections.len < 2 or projections.len > 3 or outputs.len != projections.len or
            self.exl3DescriptorLimit() < specs.get(.exl3_dense_multi_finish).bindings) return false;
        const k = projections[0].k;
        if (swiglu and (projections.len != 2 or projections[0].n != projections[1].n)) return false;
        var n: u32 = 0;
        for (projections) |p| {
            if (p.k != k or p.rate != DenseExl3.bundle_rate or p.n % common.exl3_block != 0) return false;
            n = std.math.add(u32, n, p.n) catch return false;
        }
        const shape = try common.Exl3.shape(b, n, k, DenseExl3.bundle_rate, true);
        const plan = self.denseExl3Plan(shape, b, false) orelse return false;
        const input = try self.bindTensor(x, shape.x_bytes);
        var dot: [10]vk.VkDescriptorBufferInfo = @splat(input);
        var dot_x = n / DenseExl3.columns;
        var dot_y = plan.parts;
        const dot_kernel: Kernel = if (side != null)
            (if (b == 1) .exl3_dense_multi_side_dot else .exl3_dense_multi_side_dot_rows)
        else if (b == 1) .exl3_dense_multi_dot else .exl3_dense_multi_dot_rows;
        if (side) |s| {
            if (s.cols == 0) return false;
            const cols: u64 = @as(u64, dot_x) * dot_y + (s.cols - 1) / 2 + 1;
            if (cols > self.properties.limits.maxComputeWorkGroupCount[0]) return false;
            try rejectAlias(s.out, &.{ x, s.weight });
            try rejectAlias(s.out, outputs);
            dot[8] = try self.weightBinding(s.weight, (try common.tensorBytes(&.{ s.cols, k })) / 2);
            if (dot[8].offset % 16 != 0 or input.offset % 16 != 0) return false;
            dot[9] = try self.bindTensor(s.out, try common.tensorBytes(&.{ b, s.cols }));
            dot_x = @intCast(cols);
            dot_y = 1;
        }
        var finish: [10]vk.VkDescriptorBufferInfo = @splat(input);
        for (projections, outputs, 0..) |p, output, i| {
            const item = try common.Exl3.shape(b, p.n, p.k, p.rate, true);
            if (side) |s| {
                try rejectAlias(s.out, &.{ p.trellis, p.suh, p.svh, p.scales });
                if (!swiglu or i == 0) try rejectAlias(output, &.{s.weight});
            }
            dot[if (i == 0) 1 else 2 + i * 2] = try self.weightBinding(p.trellis, item.weights_bytes[0]);
            dot[3 + i * 2] = try self.weightBinding(p.suh, item.weights_bytes[1]);
            finish[1 + i * 3] = try self.weightBinding(p.svh, item.weights_bytes[2]);
            finish[2 + i * 3] = try self.weightBinding(p.scales, item.weights_bytes[3]);
            if (!swiglu or i == 0) {
                try rejectAlias(output, &.{x});
                for (projections) |weight| try rejectAlias(output, &.{ weight.trellis, weight.suh, weight.svh, weight.scales });
                try rejectAlias(output, outputs[0..i]);
                finish[3 + i * 3] = try self.bindTensor(output, item.out_bytes);
            }
        }
        try self.ensureBatchRotated(plan.dots_bytes);
        const dots = self.batch_rotated.bind(plan.dots_bytes);
        dot[2] = dots;
        finish[0] = dots;
        const push = DenseExl3MultiPush{
            .group = .{ .dense = .{ .qmm = shape.push, .parts = plan.parts, .rounding = 1 }, .rows = b },
            .n0 = projections[0].n,
            .n1 = projections[1].n,
            .swiglu = @intFromBool(swiglu),
            .side_cols = if (side) |s| s.cols else 0,
        };
        try self.batchRecord(dot_kernel, dot[0..specs.get(dot_kernel).bindings], dot_x, dot_y, (b - 1) / 4 + 1, &push);
        try self.batchBarrier();
        const finish_width = if (swiglu) push.n0 else n;
        try self.batchRecord(.exl3_dense_multi_finish, &finish, finish_width / common.exl3_block, 1, b, &push);
        return true;
    }

    pub fn batchExl3(self: *State, ids: [7]u64, b: u32, k: u32, n: u32, rate: u32, rounding: u32) !void {
        try self.requireBatch();
        try rejectAlias(ids[6], ids[0..6]);
        const shape = try common.Exl3.shape(b, n, k, rate, ids[4] != 0);
        const out_groups = n / common.exl3_block;
        const x = try self.bindTensor(ids[0], shape.x_bytes);
        const out = try self.bindTensor(ids[6], shape.out_bytes);
        const w = try self.weightBinding(ids[1], shape.weights_bytes[0]);
        const suh = try self.weightBinding(ids[2], shape.weights_bytes[1]);
        const svh = try self.weightBinding(ids[3], shape.weights_bytes[2]);
        const scales = if (ids[4] == 0) svh else try self.weightBinding(ids[4], shape.weights_bytes[3]);
        const bias = if (ids[5] == 0) null else try self.weightBinding(ids[5], shape.weights_bytes[2]);
        const batch_push = Exl3BatchPush{ .qmm = shape.push, .rows = b, .rounding = rounding };
        if (self.denseExl3Plan(shape, b, bias != null)) |plan| {
            try self.ensureBatchRotated(plan.dots_bytes);
            var sets: [2]vk.VkDescriptorSet = undefined;
            try self.batchSets(&.{ plan.dot, plan.finish }, &sets);
            // Scratch is reused even for projections with disjoint I/O.
            try self.batchBarrier();
            try self.recordDenseExl3(plan, sets, self.batch_rotated, shape.push, rounding, .{ x, w, suh, svh, scales, out, bias orelse svh });
            self.batch_dispatches += sets.len;
            return;
        }
        if (self.exl3FusedKernel(@min(b, 8), rate, w.offset, bias != null)) |kernel| {
            const bindings = [_]vk.VkDescriptorBufferInfo{ x, w, suh, svh, scales, out, bias orelse svh };
            return self.batchRecord(kernel, bindings[0..specs.get(kernel).bindings], out_groups, (b - 1) / 8 + 1, 1, &batch_push);
        }
        // Most devices fuse the epilogue into the original second stage. The
        // baseline five-binding path still works, using pointwise for bias
        // after QMM has already applied the output rounding.
        const qmm_bias = bias != null and self.exl3DescriptorLimit() >= specs.get(.exl3_qmm_bias).bindings;
        const post_bias = bias != null and !qmm_bias;
        const fallback = exl3FallbackPlan(b, qmm_bias);
        try self.checkGroups(k / common.exl3_block, b);
        try self.checkGroups(out_groups, fallback.row_groups);
        const count: u32 = @intCast(shape.out_bytes / @sizeOf(f32));
        const grid = self.elementwiseGrid(count);
        if (post_bias) try self.checkGroups(grid.x, grid.y);
        try self.ensureBatchRotated(shape.x_bytes);
        const xh = self.batch_rotated.bind(shape.x_bytes);
        const kernels = [_]Kernel{ .exl3_had, fallback.kernel, .pointwise };
        var sets: [kernels.len]vk.VkDescriptorSet = undefined;
        const stages: usize = if (post_bias) 3 else 2;
        try self.batchSets(kernels[0..stages], sets[0..stages]);
        // Reusing the internal scratch requires an execution dependency even
        // between EXL3 calls whose caller-visible inputs/outputs are disjoint.
        if (self.batch_dispatches != 0) try self.batchBarrier();
        try self.recordBatchGrid(.exl3_had, sets[0], &.{ x, suh, xh }, k / common.exl3_block, b, 1, &k);
        self.betweenStages();
        const bindings = [_]vk.VkDescriptorBufferInfo{ xh, w, svh, scales, out, bias orelse svh };
        try self.recordBatchGrid(fallback.kernel, sets[1], bindings[0..specs.get(fallback.kernel).bindings], out_groups, fallback.row_groups, 1, &batch_push);
        if (post_bias) {
            self.barrier(compute_stage, compute_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT);
            const push = PointwisePush{ .count = count, .width = n, .stride = 0, .start = 0, .modes = rounding, .op = 4 };
            try self.recordBatchGrid(.pointwise, sets[2], &.{ out, bias.?, out }, grid.x, grid.y, 1, &push);
        }
        self.batch_dispatches += @intCast(stages);
    }

    pub fn batchGdn(self: *State, ids: [8]u64, b: u32, hk: u32, hv: u32, dk: u32, dv: u32, modes: u32) !void {
        try self.requireBatch();
        if (hv % hk != 0 or dk > 1024) return report("Unsupported GDN dimensions", .{});
        if (modes >= 64 or modes & 3 == 3 or (modes >> 2) & 3 == 3 or (modes >> 4) == 3)
            return report("Unsupported GDN precision", .{});
        try rejectAlias(ids[6], ids[0..6]);
        try rejectAlias(ids[6], ids[7..]);
        try rejectAlias(ids[7], ids[0..7]);
        const qk = try common.tensorBytes(&.{ b, hk, dk });
        const gates = try common.tensorBytes(&.{ b, hv });
        const values = try common.tensorBytes(&.{ b, hv, dv });
        const state_bytes = try common.tensorBytes(&.{ b, hv, dv, dk });
        const params = try common.tensorBytes(&.{ 2, hv });
        const push = GdnPush{ .dk = dk, .dv = dv, .hv = hv, .repeat_factor = hv / hk, .precision = modes };
        try self.batchRecord(.gdn_batch, &.{
            try self.bindTensor(ids[0], qk),
            try self.bindTensor(ids[1], qk),
            try self.bindTensor(ids[2], values),
            try self.bindTensor(ids[6], state_bytes),
            try self.bindTensor(ids[7], values),
            try self.bindTensor(ids[3], gates),
            try self.bindTensor(ids[4], gates),
            try self.bindTensor(ids[5], params),
        }, dv, @intCast(gates / 4), 1, &push);
    }

    /// Convolution with a three-token tail, Q/K L2 norm and gate transforms.
    /// ids: raw QKV, taps, previous tail, next tail, packed output, A, B, parameters.
    pub fn batchQwenNanoGdnPrepare(self: *State, ids: [8]u64, reset_state: bool) !void {
        return self.batchQwenNanoGdnPrepareImpl(ids, reset_state, false);
    }

    pub fn batchQwenNanoGdnPrepareBa(self: *State, ids: [7]u64, reset_state: bool) !void {
        return self.batchQwenNanoGdnPrepareImpl(ids[0..6].* ++ .{ ids[5], ids[6] }, reset_state, true);
    }

    fn batchQwenNanoGdnPrepareImpl(self: *State, ids: [8]u64, reset_state: bool, packed_gates: bool) !void {
        try self.requireBatch();
        try rejectAlias(ids[3], ids[0..3]);
        try rejectAlias(ids[4], ids[0..4]);
        try rejectAlias(ids[3], ids[5..]);
        try rejectAlias(ids[4], ids[5..]);
        const word = @sizeOf(f32);
        const raw_bytes = Nano.gdn_qkv * word;
        const tail_bytes = 3 * raw_bytes;
        const gate_bytes = Nano.gdn_heads * word * @as(usize, if (packed_gates) 2 else 1);
        const push: u32 = @as(u32, @intFromBool(reset_state)) | (@as(u32, @intFromBool(packed_gates)) << 1);
        try self.batchRecord(.qwen_nano_gdn_prepare, &.{
            try self.bindTensor(ids[0], raw_bytes),
            try self.weightBinding(ids[1], 4 * raw_bytes),
            try self.bindTensor(ids[2], tail_bytes),
            try self.bindTensor(ids[3], tail_bytes),
            try self.bindTensor(ids[4], Nano.gdn_packed * word),
            try self.bindTensor(ids[5], gate_bytes),
            try self.bindTensor(ids[6], gate_bytes),
            try self.weightBinding(ids[7], 2 * Nano.gdn_heads * word),
        }, Nano.gdn_qkv / Nano.gdn_dim, 1, 1, &push);
    }

    /// ids: packed QKV/gates, recurrent state (in/out), BF16-rounded readout.
    pub fn batchQwenNanoGdnRecur(self: *State, ids: [3]u64, reset_state: bool) !void {
        try self.requireBatch();
        try rejectAlias(ids[1], ids[0..1]);
        try rejectAlias(ids[2], ids[0..2]);
        const word = @sizeOf(f32);
        const push: u32 = @intFromBool(reset_state);
        try self.batchRecord(.qwen_nano_gdn_recur, &.{
            try self.bindTensor(ids[0], Nano.gdn_packed * word),
            try self.bindTensor(ids[1], Nano.gdn_y * Nano.gdn_dim * word),
            try self.bindTensor(ids[2], Nano.gdn_y * word),
        }, Nano.gdn_dim, Nano.gdn_heads, 1, &push);
    }

    pub fn batchQwenNanoGdnRecurRms(self: *State, ids: [6]u64, reset_state: bool) !void {
        return self.batchQwenNanoGdnRecurFrom(ids, ids[1], reset_state);
    }

    /// The branch can consume its parent's recurrent state without copying it.
    pub fn batchQwenNanoGdnRecurFrom(self: *State, ids: [6]u64, previous: u64, reset_state: bool) !void {
        const state_bytes = Nano.gdn_y * Nano.gdn_dim * @sizeOf(f32);
        const limits = self.properties.limits;
        if (limits.maxComputeWorkGroupInvocations < 256 or limits.maxComputeWorkGroupSize[0] < 256 or self.subgroup_size > 64) {
            if (!reset_state and previous != ids[1])
                try self.batchCopyResidents(&.{.{ .source = previous, .target = ids[1], .bytes = state_bytes }});
            try self.batchQwenNanoGdnRecur(.{ ids[0], ids[1], ids[5] }, reset_state);
            try self.batchBarrier();
            return self.batchQwenNanoGdnRms(.{ ids[5], ids[2], ids[3], ids[4] });
        }
        try self.requireBatch();
        try rejectAlias(ids[1], &.{ ids[0], ids[2], ids[3], ids[4] });
        try rejectAlias(ids[4], ids[0..4]);
        try rejectAlias(ids[4], &.{previous});
        const word = @sizeOf(f32);
        const push: u32 = @intFromBool(reset_state);
        try self.batchRecord(.qwen_nano_gdn_recur_rms, &.{
            try self.bindTensor(ids[0], Nano.gdn_packed * word),
            try self.bindTensor(ids[1], state_bytes),
            try self.bindTensor(ids[2], Nano.gdn_y * word),
            try self.bindTensor(ids[3], Nano.gdn_dim * word),
            try self.bindTensor(ids[4], Nano.gdn_y * word),
            try self.bindTensor(previous, state_bytes),
        }, Nano.gdn_heads, 1, 1, &push);
    }

    pub const NanoGdnStep = struct {
        raw: u64,
        taps: u64,
        tail_in: u64,
        tail_out: u64,
        state_in: u64,
        state_out: u64,
        z: u64,
        ba: u64,
        params: u64,
        norm: u64,
        out: u64,
    };

    /// False leaves the command stream untouched for the split fallback.
    pub fn batchQwenNanoGdnStep(self: *State, ids: NanoGdnStep, reset_state: bool) !bool {
        return self.batchQwenNanoGdnRows(ids, reset_state, 1);
    }

    /// Advance consecutive rows with one owner per recurrent head. Only the
    /// final convolution tail is written; input and output tails are distinct.
    pub fn batchQwenNanoGdnRows(self: *State, ids: NanoGdnStep, reset_state: bool, m: u32) !bool {
        try self.requireBatch();
        if (m == 0 or m > 64) return report("Invalid GDN row count", .{});
        const limits = self.properties.limits;
        if (limits.maxComputeWorkGroupInvocations < 256 or limits.maxComputeWorkGroupSize[0] < 256 or
            self.subgroup_size > 64 or limits.maxComputeSharedMemorySize < 4096 or
            self.exl3DescriptorLimit() < specs.get(.qwen_nano_gdn_step).bindings) return false;
        const inputs = [7]u64{ ids.raw, ids.taps, ids.tail_in, ids.z, ids.ba, ids.params, ids.norm };
        try rejectAlias(ids.state_out, &inputs);
        try rejectAlias(ids.tail_out, &(inputs ++ .{ ids.state_out, ids.state_in }));
        try rejectAlias(ids.out, &(inputs ++ .{ ids.state_out, ids.state_in, ids.tail_out }));
        const raw_bytes = Nano.gdn_qkv * @sizeOf(f32);
        const value_bytes = Nano.gdn_y * @sizeOf(f32);
        const state_bytes = value_bytes * Nano.gdn_dim;
        const ba_bytes = 2 * Nano.gdn_heads * @sizeOf(f32);
        const push = [2]u32{ @intFromBool(reset_state), m };
        try self.batchRecord(if (m == 1) .qwen_nano_gdn_step else .qwen_nano_gdn_sequence, &.{
            try self.bindTensor(ids.raw, m * raw_bytes),
            try self.bindTensor(ids.state_out, state_bytes),
            try self.bindTensor(ids.z, m * value_bytes),
            try self.weightBinding(ids.norm, Nano.gdn_dim * @sizeOf(f32)),
            try self.bindTensor(ids.out, m * value_bytes),
            try self.bindTensor(ids.state_in, state_bytes),
            try self.weightBinding(ids.taps, 4 * raw_bytes),
            try self.bindTensor(ids.tail_in, 3 * raw_bytes),
            try self.bindTensor(ids.tail_out, 3 * raw_bytes),
            try self.bindTensor(ids.ba, m * ba_bytes),
            try self.weightBinding(ids.params, ba_bytes),
        }, Nano.gdn_heads, 1, 1, &push);
        return true;
    }

    pub fn batchQwenNanoGdnRms(self: *State, ids: [4]u64) !void {
        return self.batchGatedRmsKernel(.qwen_nano_gdn_rms, ids, Nano.gdn_heads, Nano.gdn_dim, 1e-6);
    }

    pub fn batchGatedRms(self: *State, ids: [4]u64, rows: u32, width: u32, eps: f32) !void {
        return self.batchGatedRmsKernel(.rms, ids, rows, width, eps);
    }

    fn batchGatedRmsKernel(self: *State, kernel: Kernel, ids: [4]u64, rows: u32, width: u32, eps: f32) !void {
        try self.requireBatch();
        if (!std.math.isFinite(eps) or eps < 0) return report("RMS epsilon must be finite and nonnegative", .{});
        try rejectAlias(ids[3], ids[2..3]);
        const bytes = try common.tensorBytes(&.{ rows, width });
        const push = common.RmsPush{ .width = width, .eps = eps };
        try self.batchRecord(kernel, &.{
            try self.bindTensor(ids[0], bytes),                       try self.bindTensor(ids[1], bytes),
            try self.bindTensor(ids[2], try common.wordBytes(width)), try self.bindTensor(ids[3], bytes),
        }, rows, 1, 1, &push);
    }

    pub fn batchRope(self: *State, ids: [4]u64, heads: u32, seq: u32, width: u32, rot: u32, offset: u32) !void {
        try self.requireBatch();
        if (rot % 2 != 0 or offset > width or rot > width - offset)
            return report("RoPE rotation must be even and fit the row", .{});
        try rejectAlias(ids[3], ids[1..3]);
        const bytes = try common.tensorBytes(&.{ heads, seq, width });
        const multi = ids[2] != 0;
        const phase = try self.bindTensor(ids[1], try common.tensorBytes(&.{ if (multi) 3 else 1, seq, rot / 2 }));
        const push = common.RopePush{ .seq = seq, .width = width, .rot_dim = rot, .three_axes = @intFromBool(multi), .offset = offset };
        try self.batchRecord(.rope_mrope, &.{
            try self.bindTensor(ids[0], bytes),                                               phase,
            if (multi) try self.bindTensor(ids[2], try common.wordBytes(rot / 2)) else phase, try self.bindTensor(ids[3], bytes),
        }, (width - rot / 2 - 1) / lanes + 1, heads * seq, 1, &push);
    }

    fn bindPersistentTensor(self: *State, id: u64, min_bytes: usize) !vk.VkDescriptorBufferInfo {
        if (self.batch_bindings == null) return self.bindTensor(id, min_bytes);
        // The shader uses the active length from push constants. Bind the
        // full cache allocation, so the set is independent of position.
        const bytes = (try self.lookup(id, min_bytes)).bytes;
        return self.bindTensor(id, bytes);
    }

    pub fn batchKvAppend(self: *State, ids: [4]u64, heads: u32, dk: u32, dv: u32, pos: u32) !void {
        try self.requireBatch();
        try rejectAlias(ids[2], ids[0..2]);
        try rejectAlias(ids[3], ids[0..3]);
        const kb = try common.tensorBytes(&.{ heads, dk });
        const vb = try common.tensorBytes(&.{ heads, dv });
        const push = KvAppendPush{ .key_words = @intCast(kb / 4), .value_words = @intCast(vb / 4), .pos = pos };
        const grid = self.elementwiseGrid(@max(push.key_words, push.value_words));
        try self.batchRecord(.kv_append, &.{
            try self.bindTensor(ids[0], kb),                                                         try self.bindTensor(ids[1], vb),
            try self.bindPersistentTensor(ids[2], try common.tensorBytes(&.{ pos + 1, heads, dk })), try self.bindPersistentTensor(ids[3], try common.tensorBytes(&.{ pos + 1, heads, dv })),
        }, grid.x, grid.y, 1, &push);
    }

    fn bindNanoCache(self: *State, id: u64, pos: u32, kv: NanoKv) !vk.VkDescriptorBufferInfo {
        const live_bytes = try common.wordBytes((@as(u64, pos) + 1) * @divExact(kv.tokenBytes(), @sizeOf(u32)));
        // Cache descriptors must stay identical as the causal prefix grows.
        const entry = try self.lookup(id, live_bytes);
        return self.residentBinding(id, live_bytes, entry.bytes);
    }

    const qsa_phase_words = Nano.rotary / 2 + 1;

    fn qsaPhaseBytes(m: u32, pitch: u32) !usize {
        if (m == 0 or m > 64 or pitch < qsa_phase_words) return report("Invalid QSA row layout", .{});
        return common.wordBytes(@as(u64, m - 1) * pitch + qsa_phase_words);
    }

    /// ids: interleaved Q/gate, K, V, packed Q/K norm weights, phase, rotated Q, K cache, V cache.
    pub fn batchQwenNanoQsaPrepare(self: *State, ids: [8]u64, pos: u32) !void {
        try self.batchQwenNanoQsaPrepareRows(ids, pos, 1, qsa_phase_words);
    }

    pub fn batchQwenNanoQsaPrepareRows(self: *State, ids: [8]u64, last_pos: u32, m: u32, phase_words: u32) !void {
        return self.batchQwenNanoQsaPrepareRowsWithKv(ids, last_pos, m, phase_words, .bf16);
    }

    /// Rows share one cache but must write distinct positions no greater than
    /// `last_pos`. Each phase slot holds effective scalar or M-RoPE angles
    /// followed by that row's physical causal position (encoded as uint bits).
    pub fn batchQwenNanoQsaPrepareRowsWithKv(self: *State, ids: [8]u64, last_pos: u32, m: u32, phase_words: u32, kv: NanoKv) !void {
        try self.requireBatch();
        const phase_bytes = try qsaPhaseBytes(m, phase_words);
        for (ids[5..], 5..) |id, i| try rejectAlias(id, ids[0..i]);
        const row_words = m * @sizeOf(f32);
        try self.batchRecord(kv.prepareKernel(), &.{
            try self.bindTensor(ids[0], 2 * Nano.q_width * row_words),
            try self.bindTensor(ids[1], Nano.kv_width * row_words),
            try self.bindTensor(ids[2], Nano.kv_width * row_words),
            try self.weightBinding(ids[3], 2 * Nano.qsa_dim * @sizeOf(f32)),
            try self.bindTensor(ids[4], phase_bytes),
            try self.bindTensor(ids[5], Nano.q_width * row_words),
            try self.bindNanoCache(ids[6], last_pos, kv),
            try self.bindNanoCache(ids[7], last_pos, kv),
        }, Nano.q_heads + Nano.kv_heads, m, 1, &phase_words);
    }

    /// ids: rotated Q, K cache, V cache, original interleaved Q/gate, gated context, phase plus position.
    pub fn batchQwenNanoQsaDecode(self: *State, ids: [6]u64, pos: u32) !void {
        try self.batchQwenNanoQsaDecodeRows(ids, pos, 1, qsa_phase_words);
    }

    pub fn batchQwenNanoQsaDecodeRows(self: *State, ids: [6]u64, last_pos: u32, m: u32, phase_words: u32) !void {
        return self.batchQwenNanoQsaDecodeRowsWithKv(ids, last_pos, m, phase_words, .bf16);
    }

    pub fn batchQwenNanoQsaDecodeRowsWithKv(self: *State, ids: [6]u64, last_pos: u32, m: u32, phase_words: u32, kv: NanoKv) !void {
        try self.requireBatch();
        const phase_bytes = try qsaPhaseBytes(m, phase_words);
        try rejectAlias(ids[4], ids[0..4]);
        try rejectAlias(ids[4], ids[5..]);
        const q_bytes = m * Nano.q_width * @sizeOf(f32);
        const keys = try self.bindNanoCache(ids[1], last_pos, kv);
        const values = try self.bindNanoCache(ids[2], last_pos, kv);
        try self.batchRecord(kv.decodeKernel(), &.{
            try self.bindTensor(ids[0], q_bytes),     keys,                                 values,
            try self.bindTensor(ids[3], 2 * q_bytes), try self.bindTensor(ids[4], q_bytes), try self.bindTensor(ids[5], phase_bytes),
        }, Nano.q_heads, m, 1, &phase_words);
    }

    fn sdpaBindings(self: *State, ids: [4]u64, b: u32, push: common.SdpaPush) ![4]vk.VkDescriptorBufferInfo {
        try self.requireBatch();
        if (push.heads % push.kv_heads != 0) return report("Query heads must be a multiple of KV heads", .{});
        if (push.value_width > lanes * 16) return report("SDPA value width exceeds 1024", .{});
        if (!std.math.isFinite(push.scale)) return report("SDPA scale must be finite", .{});
        if (push.token_major > 1 or push.bf16 > 1) return report("Unknown SDPA layout or precision", .{});
        try rejectAlias(ids[3], ids[0..3]);
        return .{
            try self.bindTensor(ids[0], try common.tensorBytes(&.{ b, push.heads, push.width })),
            try self.bindPersistentTensor(ids[1], try common.tensorBytes(&.{ b, push.kv_heads, push.seq, push.width })),
            try self.bindPersistentTensor(ids[2], try common.tensorBytes(&.{ b, push.kv_heads, push.seq, push.value_width })),
            try self.bindTensor(ids[3], try common.tensorBytes(&.{ b, push.heads, push.value_width })),
        };
    }

    pub fn batchSdpa(self: *State, ids: [4]u64, b: u32, push: common.SdpaPush) !void {
        const bindings = try self.sdpaBindings(ids, b, push);
        try self.batchRecord(.sdpa_decode, &bindings, push.heads, b, 1, &push);
    }

    pub fn batchSdpaStream(self: *State, ids: [5]u64, push: common.SdpaStreamPush) !void {
        const p = push.sdpa;
        if (push.first > 1 or push.last > 1 or push.value_pass > p.bf16)
            return report("Invalid streaming SDPA mode", .{});
        const bindings = try self.sdpaBindings(ids[0..4].*, 1, p);
        try rejectAlias(ids[4], ids[0..4]);
        const carry = try self.bindTensor(ids[4], try common.tensorBytes(&.{ p.heads, p.value_width + 2 }));
        try self.batchRecord(.sdpa_stream, &(bindings ++ .{carry}), p.heads, 1, 1, &push);
    }

    pub fn batchVec(self: *State, ids: [4]u64, op: u32, rows: u32, width: u32, streams: u32, modes: u32, index: u32) !void {
        try self.requireBatch();
        if (op > 8 or modes >> 2 > 2 or modes & 3 > 2) return report("Unknown vector operation or precision", .{});
        const bytes = try common.tensorBytes(&.{ rows, streams, width });
        const in_bytes = if (op == 8) blk: {
            if (index == 0) return report("HC stream count must be positive", .{});
            try rejectAlias(ids[3], ids[0..2]);
            break :blk try common.tensorBytes(&.{ rows, streams, width, index });
        } else bytes;
        const a = try self.bindTensor(ids[0], in_bytes);
        const other = switch (op) {
            8 => try self.bindTensor(ids[1], in_bytes),
            0, 3, 4 => try self.bindTensor(ids[1], bytes),
            1 => blk: {
                if (index != 0) try rejectAlias(ids[3], ids[1..2]);
                break :blk try self.bindTensor(ids[1], if (index == 0) bytes else try common.wordBytes(rows));
            },
            2 => blk: {
                if (streams > 1) try rejectAlias(ids[3], ids[1..2]);
                break :blk try self.bindTensor(ids[1], try common.tensorBytes(&.{ rows, width }));
            },
            else => a,
        };
        const gates = switch (op) {
            2, 4, 5 => blk: {
                try rejectAlias(ids[3], ids[2..3]);
                break :blk try self.bindTensor(ids[2], if (op == 2) try common.tensorBytes(&.{ rows, streams }) else try common.wordBytes(@as(u64, index) + 1));
            },
            else => a,
        };
        const push = VecPush{ .count = @intCast(bytes / 4), .width = width, .streams = streams, .op = op, .modes = modes, .index = index };
        const grid = self.elementwiseGrid(push.count);
        try self.batchRecord(.vec_ops, &.{ a, other, gates, try self.bindTensor(ids[3], bytes) }, grid.x, grid.y, 1, &push);
    }

    // Fixed per-row Qwen Nano HC geometry (also used in qwen_hc.glsl).
    const hc_hidden = 2048;
    const hc_streams = 4;
    const hc_width = hc_hidden * hc_streams;
    const hc_rank = 256;

    pub fn batchQwenHcNorm(self: *State, h: u64, weight: u64, normed: u64) !void {
        return self.batchQwenHcNormRows(h, weight, normed, 1);
    }

    pub fn batchQwenHcNormRows(self: *State, h: u64, weight: u64, normed: u64, m: u32) !void {
        try self.requireBatch();
        try rejectAlias(normed, &.{ h, weight });
        try self.batchRecord(.qwen_hc_norm, &.{
            try self.bindTensor(h, try common.tensorBytes(&.{ m, hc_width })),
            try self.weightBinding(weight, hc_width * 2),
            try self.bindTensor(normed, try common.tensorBytes(&.{ m, hc_width / 2 })),
        }, hc_hidden / 256, hc_streams, m, &{});
    }

    pub fn batchQwenHcDown(self: *State, normed: u64, weight: u64, mid: u64, inject: u64, has_inject: bool) !void {
        return self.batchQwenHcDownRows(normed, weight, mid, inject, has_inject, 1);
    }

    pub fn batchQwenHcDownRows(self: *State, normed: u64, weight: u64, mid: u64, inject: u64, has_inject: bool, m: u32) !void {
        try self.requireBatch();
        try rejectAlias(mid, &.{ normed, weight, inject });
        try rejectAlias(inject, &.{ normed, weight });
        const rows: u32 = hc_rank + @as(u32, if (has_inject) hc_streams else 0);
        const w = try self.weightBinding(weight, rows * hc_width * 2);
        if (w.offset % 16 != 0) return report("Qwen HC matrix binding is misaligned", .{});
        const limits = self.properties.limits;
        const simd32 = m == 1 and self.subgroup_size == 32 and rows % 4 == 0 and
            limits.maxComputeWorkGroupInvocations >= 128 and limits.maxComputeWorkGroupSize[0] >= 128;
        const kernel: Kernel = if (simd32) .qwen_hc_down_simd32 else if (m == 1) .qwen_hc_down_single else .qwen_hc_down;
        try self.batchRecord(kernel, &.{
            try self.bindTensor(normed, try common.tensorBytes(&.{ m, hc_width / 2 })),
            w,
            try self.bindTensor(mid, try common.tensorBytes(&.{ m, hc_rank })),
            try self.bindTensor(inject, try common.tensorBytes(&.{ m, hc_streams })),
        }, if (simd32) rows / 4 else rows, (m - 1) / 4 + 1, 1, &m);
    }

    pub fn batchQwenHcUp(self: *State, normed: u64, weight: u64, mid: u64, mix: u64) !void {
        return self.batchQwenHcUpRows(normed, weight, mid, mix, 1);
    }

    pub fn batchQwenHcUpRows(self: *State, normed: u64, weight: u64, mid: u64, mix: u64, m: u32) !void {
        try self.requireBatch();
        try rejectAlias(mix, &.{ normed, weight, mid });
        const w = try self.weightBinding(weight, hc_width * hc_rank * 2);
        if (w.offset % 16 != 0) return report("Qwen HC matrix binding is misaligned", .{});
        try self.batchRecord(if (m == 1) .qwen_hc_up_single else .qwen_hc_up, &.{
            try self.bindTensor(normed, try common.tensorBytes(&.{ m, hc_width / 2 })),
            w,
            try self.bindTensor(mid, try common.tensorBytes(&.{ m, hc_rank })),
            try self.bindTensor(mix, try common.tensorBytes(&.{ m, hc_hidden })),
        }, hc_hidden / 4, (m - 1) / 4 + 1, 1, &m);
    }

    pub fn batchQwenHcResidual(self: *State, h: u64, delta: u64, inject: u64) !void {
        return self.batchQwenHcResidualRows(h, delta, inject, 1);
    }

    pub fn batchQwenHcResidualRows(self: *State, h: u64, delta: u64, inject: u64, m: u32) !void {
        try self.requireBatch();
        try rejectAlias(h, &.{ delta, inject });
        try self.batchRecord(.qwen_hc_residual, &.{
            try self.bindTensor(h, try common.tensorBytes(&.{ m, hc_width })),
            try self.bindTensor(delta, try common.tensorBytes(&.{ m, hc_hidden })),
            try self.bindTensor(inject, try common.tensorBytes(&.{ m, hc_streams })),
        }, hc_width / (4 * 64), m, 1, &{});
    }

    pub fn batchQwenHcResidualNorm(self: *State, h: u64, delta: u64, inject: u64, weight: u64, normed: u64, m: u32) !void {
        try self.requireBatch();
        try rejectAlias(h, &.{ delta, inject, weight, normed });
        try rejectAlias(normed, &.{ delta, inject, weight });
        try self.batchRecord(.qwen_hc_residual_norm, &.{
            try self.bindTensor(h, try common.tensorBytes(&.{ m, hc_width })),
            try self.bindTensor(delta, try common.tensorBytes(&.{ m, hc_hidden })),
            try self.bindTensor(inject, try common.tensorBytes(&.{ m, hc_streams })),
            try self.weightBinding(weight, hc_width * 2),
            try self.bindTensor(normed, try common.tensorBytes(&.{ m, hc_width / 2 })),
        }, 1, hc_streams, m, &{});
    }

    pub fn batchRouter(self: *State, ids: [4]u64, rows: u32, experts: u32, top_k: u32, mode: u32, normalize: u32) !void {
        return self.batchRouterStrided(ids, rows, experts, experts, top_k, mode, normalize);
    }

    pub fn batchRouterStrided(self: *State, ids: [4]u64, rows: u32, experts: u32, stride: u32, top_k: u32, mode: u32, normalize: u32) !void {
        try self.requireBatch();
        if (stride < experts or top_k > experts or mode > 2 or normalize > 2 or (mode == 2) != (ids[1] != 0))
            return report("Invalid Top-K router parameters", .{});
        try rejectAlias(ids[2], ids[0..2]);
        try rejectAlias(ids[3], ids[0..3]);
        const logits = try self.bindTensor(ids[0], try common.tensorBytes(&.{ rows, stride }));
        const out = try common.tensorBytes(&.{ rows, top_k });
        const push = RouterPush{ .experts = experts, .top_k = top_k, .mode = mode, .normalize = normalize, .stride = stride };
        try self.batchRecord(.topk_router, &.{
            logits,                           if (mode == 2) try self.bindTensor(ids[1], try common.wordBytes(experts)) else logits,
            try self.bindTensor(ids[2], out), try self.bindTensor(ids[3], out),
        }, rows, 1, 1, &push);
    }

    pub fn batchCopy(self: *State, src: u64, dst: u64, rows: u32, width: u32, is: u32, os: u32, si: u32, di: u32) !void {
        try self.requireBatch();
        if (os < width or (is != 0 and is < width)) return report("Tensor copy rows overlap", .{});
        try rejectAlias(dst, &.{src});
        const out = try self.bindTensor(dst, try common.wordBytes(@as(u64, rows - 1) * os + di + width));
        const input = if (src == 0) out else try self.bindTensor(src, try common.wordBytes(@as(u64, rows - 1) * is + si + width));
        const count: u32 = @intCast((try common.tensorBytes(&.{ rows, width })) / 4);
        const push = CopyPush{ .count = count, .width = width, .src_stride = is, .dst_stride = os, .src_start = si, .dst_start = di, .clear = @intFromBool(src == 0) };
        const grid = self.elementwiseGrid(count);
        try self.batchRecord(.tensor_copy, &.{ input, out }, grid.x, grid.y, 1, &push);
    }

    pub fn batchGdnConv(self: *State, ids: [5]u64, width: u32, taps: u32, mode: u32, dilation: u32) !void {
        try self.requireBatch();
        if (mode > 2 or (taps > 1 and ids[3] == 0) or (taps == 1 and (ids[2] != 0 or ids[3] != 0)))
            return report("Invalid GDN convolution parameters", .{});
        try rejectAlias(ids[4], ids[0..4]);
        if (ids[3] != 0) try rejectAlias(ids[3], ids[0..3]);
        const x = try self.bindTensor(ids[0], try common.wordBytes(width));
        const history_bytes = try common.tensorBytes(&.{ taps - 1, dilation, width });
        const push = ConvPush{ .width = width, .taps = taps, .has_history = @intFromBool(ids[2] != 0), .mode = mode, .dilation = dilation };
        const grid = self.elementwiseGrid(width);
        try self.batchRecord(.gdn_conv, &.{
            x,                                                                  try self.bindTensor(ids[1], try common.tensorBytes(&.{ taps, width })),
            if (ids[2] == 0) x else try self.bindTensor(ids[2], history_bytes), if (ids[3] == 0) x else try self.bindTensor(ids[3], history_bytes),
            try self.bindTensor(ids[4], try common.wordBytes(width)),
        }, grid.x, grid.y, 1, &push);
    }

    pub fn batchFeatureMix(self: *State, ids: [4]u64, rows: u32, width: u32, signed_sqrt: u32) !void {
        return self.batchFeatureMixRound(ids, rows, width, signed_sqrt, false);
    }

    pub fn batchFeatureMixRound(self: *State, ids: [4]u64, rows: u32, width: u32, signed_sqrt: u32, round_bf16: bool) !void {
        try self.requireBatch();
        if (signed_sqrt > 1) return report("Invalid feature gate mode", .{});
        try rejectAlias(ids[3], ids[0..3]);
        const bytes = try common.tensorBytes(&.{ rows, width });
        const push = FeaturePush{ .width = width, .signed_sqrt = signed_sqrt, .round_bf16 = @intFromBool(round_bf16) };
        try self.batchRecord(.feature_mix, &.{
            try self.bindTensor(ids[0], bytes),                       try self.bindTensor(ids[1], bytes),
            try self.bindTensor(ids[2], try common.wordBytes(width)), try self.bindTensor(ids[3], bytes),
        }, rows, 1, 1, &push);
    }

    pub fn batchFwht(self: *State, ids: [3]u64, count: u32) !void {
        try self.requireBatch();
        if (count % lanes != 0) return report("FWHT requires whole 64-element blocks", .{});
        try rejectAlias(ids[2], ids[0..2]);
        const bytes = try common.wordBytes(count);
        try self.batchRecord(.fwht, &.{
            try self.bindTensor(ids[0], bytes), try self.bindTensor(ids[1], signs_bytes), try self.bindTensor(ids[2], bytes),
        }, count / lanes, 1, 1, &count);
    }

    pub fn batchMlaPack(self: *State, ids: [4]u64, seq: u32, heads: u32, nope: u32, rope: u32, value: u32) !void {
        try self.requireBatch();
        try rejectAlias(ids[2], ids[0..2]);
        try rejectAlias(ids[3], ids[0..3]);
        const count = (try common.tensorBytes(&.{ seq, heads, @max(nope + rope, value) })) / 4;
        const push = MlaPush{ .count = @intCast(count), .heads = heads, .nope = nope, .rope = rope, .value = value };
        const grid = self.elementwiseGrid(push.count);
        try self.batchRecord(.mla_pack, &.{
            try self.bindTensor(ids[0], try common.tensorBytes(&.{ seq, heads, nope + value })),
            try self.bindTensor(ids[1], try common.tensorBytes(&.{ seq, rope })),
            try self.bindTensor(ids[2], try common.tensorBytes(&.{ seq, heads, nope + rope })),
            try self.bindTensor(ids[3], try common.tensorBytes(&.{ seq, heads, value })),
        }, grid.x, grid.y, 1, &push);
    }

    fn elementwiseGrid(self: *const State, count: u32) struct { x: u32, y: u32 } {
        // Split large element counts over X/Y while keeping contiguous indices.
        const groups = (count - 1) / lanes + 1;
        const max_x = self.properties.limits.maxComputeWorkGroupCount[0];
        const y = (groups - 1) / max_x + 1;
        return .{ .x = (groups - 1) / y + 1, .y = y };
    }

    pub fn batchPointwise(self: *State, x: u64, other: u64, out: u64, op: u32, rows: u32, width: u32, stride: u32, start: u32, modes: u32) !void {
        try self.requireBatch();
        if (op > 4) return report("Unknown Vulkan pointwise operation", .{});
        const valid_modes = if (op == 3) (modes & 3) <= 2 and (modes >> 2) <= 2 else modes <= 2;
        if (!valid_modes) return report("Invalid Vulkan pointwise rounding modes", .{});
        if ((op == 1 or op == 2) and other != 0) return report("Unary pointwise operation requires other=0", .{});
        if (op == 2) {
            if (start > stride or width > stride - start) return report("Pointwise slice exceeds row stride", .{});
            if (stride != width) try rejectAlias(out, &.{x});
        } else if (stride != 0 or start != 0) {
            return report("Only pointwise slicing uses stride or start", .{});
        }
        if (op == 4 and rows > 1) try rejectAlias(out, &.{other});
        const out_bytes = try common.tensorBytes(&.{ rows, width });
        const in_bytes = if (op == 2) try common.tensorBytes(&.{ rows, stride }) else out_bytes;
        const x_binding = try self.bindTensor(x, in_bytes);
        const other_binding = switch (op) {
            0, 3 => try self.bindTensor(other, out_bytes),
            4 => try self.bindTensor(other, try common.wordBytes(width)),
            else => x_binding,
        };
        const count: u32 = @intCast(out_bytes / @sizeOf(f32));
        const push = PointwisePush{ .count = count, .width = width, .stride = stride, .start = start, .modes = modes, .op = op };
        const grid = self.elementwiseGrid(count);
        try self.batchRecord(.pointwise, &.{ x_binding, other_binding, try self.bindTensor(out, out_bytes) }, grid.x, grid.y, 1, &push);
    }

    pub fn batchElementwise(self: *State, kernel: Kernel, inputs: []const u64, out: u64, count: u32) !void {
        try self.requireBatch();
        const bytes = try common.wordBytes(count);
        var bindings: [3]vk.VkDescriptorBufferInfo = undefined;
        for (inputs, bindings[0..inputs.len]) |id, *binding| binding.* = try self.bindTensor(id, bytes);
        bindings[inputs.len] = try self.bindTensor(out, bytes);
        // Every invocation exclusively accesses one element per binding, so
        // each output may alias any input.
        const grid = self.elementwiseGrid(count);
        try self.batchRecord(kernel, bindings[0 .. inputs.len + 1], grid.x, grid.y, 1, &count);
    }

    fn betweenStages(self: *State) void {
        self.barrier(compute_stage, compute_stage, vk.VK_ACCESS_SHADER_WRITE_BIT, vk.VK_ACCESS_SHADER_READ_BIT);
    }
};

test "Nano QSA cache formats have distinct compiled prepare and decode shaders" {
    if (!@import("build_options").embed_shaders) return error.SkipZigTest;
    inline for (.{ NanoKv.prepareKernel, NanoKv.decodeKernel }) |kernelFor| {
        var variants: [3]ShaderCode = undefined;
        var loaded: usize = 0;
        defer for (variants[0..loaded]) |data| alloc.free(data);
        for ([_]NanoKv{ .bf16, .q8, .q4 }, &variants) |kv, *data| {
            data.* = try readShader(null, specs.get(kernelFor(kv)).filename);
            loaded += 1;
        }
        try std.testing.expect(!std.mem.eql(u8, variants[0], variants[1]));
        try std.testing.expect(!std.mem.eql(u8, variants[0], variants[2]));
        try std.testing.expect(!std.mem.eql(u8, variants[1], variants[2]));
    }
}

test "EXL3 dense split-K plan checks Apple SIMD32, tail slices and limits" {
    var state: State = undefined;
    state.properties = std.mem.zeroes(vk.VkPhysicalDeviceProperties);
    state.properties.vendorID = 0x106b;
    state.subgroup_size = 32;
    const limits = &state.properties.limits;
    limits.maxComputeWorkGroupInvocations = 128;
    limits.maxComputeWorkGroupSize[0] = 128;
    limits.maxComputeWorkGroupCount[0] = 32;
    limits.maxComputeWorkGroupCount[1] = 3;
    limits.maxComputeWorkGroupCount[2] = 8;
    limits.maxComputeSharedMemorySize = 2048;
    limits.maxPerStageDescriptorStorageBuffers = 5;
    limits.maxDescriptorSetStorageBuffers = 5;
    limits.maxStorageBufferRange = 24 * 1024;
    const shape = try common.Exl3.shape(1, 2048, 640, 8, true);
    const plan = state.denseExl3Plan(shape, 1, true);
    if (builtin.os.tag != .macos) return std.testing.expectEqual(null, plan);
    try std.testing.expectEqual(State.DenseExl3{ .dot = .exl3_dense_dot_r8, .finish = .exl3_dense_finish_bias, .parts = 3, .dots_bytes = 24 * 1024 }, plan.?);
    try std.testing.expectEqual(null, state.denseExl3Plan(shape, 2, true));
    limits.maxComputeSharedMemorySize = 8192;
    limits.maxStorageBufferRange *= 2;
    try std.testing.expectEqual(Kernel.exl3_dense_dot_rows_r8, state.denseExl3Plan(shape, 2, true).?.dot);
    const wide = try common.Exl3.shape(2, 1024, 2048, 8, true);
    limits.maxComputeWorkGroupCount[1] = 4;
    try std.testing.expectEqual(@as(u32, 4), state.denseExl3Plan(wide, 2, true).?.parts);
    limits.maxComputeWorkGroupCount[1] = 3;
    limits.maxComputeSharedMemorySize = 2048;
    limits.maxStorageBufferRange /= 2;
    const small = try common.Exl3.shape(1, 512, 512, 8, true);
    try std.testing.expectEqual(null, state.denseExl3Plan(small, 1, true));
    const dynamic = try common.Exl3.shape(1, 2048, 640, 14, true);
    try std.testing.expectEqual(null, state.denseExl3Plan(dynamic, 1, true));

    limits.maxPerStageDescriptorStorageBuffers = 4;
    try std.testing.expectEqual(null, state.denseExl3Plan(shape, 1, true));
    try std.testing.expectEqual(Kernel.exl3_dense_finish, state.denseExl3Plan(shape, 1, false).?.finish);
    limits.maxStorageBufferRange -= 1;
    try std.testing.expectEqual(null, state.denseExl3Plan(shape, 1, false));
    limits.maxStorageBufferRange += 1;
    limits.maxComputeWorkGroupCount[1] -= 1;
    try std.testing.expectEqual(null, state.denseExl3Plan(shape, 1, false));
    limits.maxComputeWorkGroupCount[1] += 1;
    state.subgroup_size = 64;
    try std.testing.expectEqual(null, state.denseExl3Plan(shape, 1, false));
    state.subgroup_size = 32;
    state.properties.vendorID = 0;
    try std.testing.expectEqual(null, state.denseExl3Plan(shape, 1, false));
}

test "EXL3 fixed-rate plans retain the legacy rate and capability fallbacks" {
    var state: State = undefined;
    state.properties.limits = std.mem.zeroes(vk.VkPhysicalDeviceLimits);
    const limits = &state.properties.limits;
    limits.maxComputeWorkGroupInvocations = 128;
    limits.maxComputeWorkGroupSize[0] = 128;
    limits.maxDescriptorSetStorageBuffers = 7;
    limits.maxPerStageDescriptorStorageBuffers = 7;
    limits.maxComputeSharedMemorySize = 14 * 1024;
    const expect = std.testing.expectEqual;
    try expect(@as(?Kernel, .exl3_fused1_r4), state.exl3FusedKernel(1, 4, 0, false));
    try expect(@as(?Kernel, .exl3_fused4_bias_r5), state.exl3FusedKernel(3, 5, 16, true));
    try expect(@as(?Kernel, .exl3_fused8_r6), state.exl3FusedKernel(5, 6, 0, false));
    try expect(@as(?Kernel, .exl3_fused8_bias_r7), state.exl3FusedKernel(8, 7, 0, true));
    try expect(@as(?Kernel, .exl3_fused8_r8), state.exl3FusedKernel(8, 8, 0, false));
    try expect(@as(?Kernel, .exl3_fused4_r3), state.exl3FusedKernel(4, 3, 0, false));
    try expect(@as(?Kernel, .exl3_fused8_r10), state.exl3FusedKernel(8, 10, 0, false));
    try expect(@as(?Kernel, .exl3_fused8_bias), state.exl3FusedKernel(8, 16, 0, true));
    try expect(null, state.exl3FusedKernel(9, 7, 0, true));
    try expect(null, state.exl3FusedKernel(1, 7, 4, false));
    limits.maxPerStageDescriptorStorageBuffers = 6;
    try expect(null, state.exl3FusedKernel(1, 7, 0, true));
    limits.maxComputeSharedMemorySize = 10 * 1024; // enough for 4 bpw but not 5 bpw at B=8
    try expect(null, state.exl3FusedKernel(8, 10, 0, false));
    try expect(@as(?Kernel, .exl3_fused8_r8), state.exl3FusedKernel(8, 8, 0, false));
    limits.maxComputeSharedMemorySize -= 1;
    try expect(null, state.exl3FusedKernel(8, 8, 0, false));
}

test "Vulkan checkpoint EXL3 standalone routes and scratch still work when the dense bundle declines" {
    defer common.clearError();
    var cache: BatchBindings = .{ .sealed = true };
    var state: State = .{
        .directory = null,
        .properties = std.mem.zeroes(vk.VkPhysicalDeviceProperties),
        .subgroup_size = 32,
        .batch_recording = true,
        .batch_bindings = &cache,
    };
    state.properties.vendorID = 0x106b;
    const limits = &state.properties.limits;
    limits.maxComputeWorkGroupInvocations = 128;
    limits.maxComputeWorkGroupSize[0] = 128;
    limits.maxComputeWorkGroupCount = .{ 65535, 65535, 65535 };
    limits.maxComputeSharedMemorySize = 14 * 1024;
    limits.maxPerStageDescriptorStorageBuffers = 10;
    limits.maxDescriptorSetStorageBuffers = 10;
    limits.maxStorageBufferRange = 256 * 1024 * 1024;
    limits.minStorageBufferOffsetAlignment = 256;
    // Same upper bound prepared by Engine before sealing any bindings.
    const reserve = 64 * (8192 + 4096) * (2048 / 256) * 4;
    state.batch_rotated.capacity = reserve;
    const config: common.IndexedMoePush = .{
        .in = 2048,
        .out = 2048,
        .intermediate = 512,
        .experts = 256,
        .top_k = 8,
        .flags = 0,
        .modes = 0,
    };
    const expect = std.testing.expectEqual;
    const Projection = struct { k: u32 = 2048, n: u32 = 512, rate: u32, trellis: u64 = 0, suh: u64 = 0, svh: u64 = 0, scales: u64 = 0 };
    for ([_]u32{ 1, 64 }) |rows| {
        const scratch = try State.IndexedExl3Scratch.layout(config, rows, 1, 4, state.storageBufferAlignment());
        try expect(0, scratch.offset % state.storageBufferAlignment());
        try expect(@as(usize, rows) * 8 * (2048 + 1) * 4, scratch.rows);
        try expect(@as(usize, rows) * 8 * 4 * 2 * 512 * 4, scratch.dots);
        try expect(if (rows == 1) @as(usize, 8 * 512 * 4) else scratch.rotated, scratch.mid);
        try expect(@as(usize, rows) * 8 * (2048 + @as(usize, if (rows == 1) 0 else 4)) * 4, scratch.rotated);
        try state.ensureBatchRotated(scratch.bytes);
        for ([_]u32{ 6, 8, 10, 12 }) |rate| {
            // Weight bytes depend on rate; activation and split-K scratch do not.
            for ([_][2]u32{ .{ 2048, 8192 }, .{ 4096, 2048 }, .{ 512, 2048 } }) |dims| {
                const k, const n = dims;
                const shape = try common.Exl3.shape(rows, n, k, rate, true);
                try expect(@as(usize, k) * n * rate / 16, shape.weights_bytes[0]);
                try expect([3]usize{ @as(usize, k) * 4, @as(usize, n) * 4, @as(usize, n) * 4 }, shape.weights_bytes[1..4].*);
                try expect(rate, shape.push.rate_x2);
                try state.ensureBatchRotated(shape.x_bytes); // Portable Hadamard fallback.
                if (state.denseExl3Plan(shape, rows, false)) |plan| {
                    const parts: u32 = if (k == 512) 2 else k / 512;
                    try expect(parts, plan.parts);
                    try expect(@as(usize, rows) * n * parts * 4, plan.dots_bytes);
                    try state.ensureBatchRotated(plan.dots_bytes);
                    if (k == 512) try expect(@as(usize, rows) * 2 * config.out * 4, plan.dots_bytes); // Shared-down merge.
                } else try expect(false, builtin.os.tag == .macos);
            }
            if (rate == 8) continue; // Only the 4-bpw bundle may bind tensors.
            // Invalid handles prove that mixed-rate and uniform non-4-bpw
            // bundles decline before binding anything, also with a side GEMV.
            const p: Projection = .{ .rate = rate };
            const p8: Projection = .{ .rate = 8 };
            try expect(false, try state.batchExl3Group(1, &[_]Projection{ p, p }, &.{ 2, 0 }, rows, true));
            try expect(false, try state.batchExl3GroupSide(1, &[_]Projection{ p8, p }, &.{ 2, 3 }, rows, false, .{ .weight = 4, .out = 5, .cols = 64 }));
        }
    }
    try expect(0, state.batch_dispatches);
    try expect(0, state.batch_barriers);
    try expect(0, cache.sets.count());
    try expect(reserve, state.batch_rotated.capacity);
    try std.testing.expectError(error.OperationFailed, state.ensureBatchRotated(reserve + 1));
}

test "Vulkan checkpoint EXL3 indexed descriptors check gate and down ranges separately" {
    defer common.clearError();
    const a = std.testing.allocator;
    var state: State = .{ .directory = null, .properties = std.mem.zeroes(vk.VkPhysicalDeviceProperties) };
    defer state.resident.deinit(a);
    const MiB = 1024 * 1024;
    const gate = 184 * MiB;
    const down = 94 * MiB + MiB / 2;
    const limits = &state.properties.limits;
    limits.maxStorageBufferRange = gate;
    // CPU-only stand-ins: descriptor construction uses sizes and does not
    // dereference the device handles or have to allocate this much memory.
    try state.resident.put(a, 1, .{ .storage = .{}, .bytes = gate });
    try state.resident.put(a, 2, .{ .storage = .{}, .bytes = down });
    try state.resident.put(a, 3, .{ .storage = .{}, .bytes = 7 });
    try std.testing.expectEqual(gate, (try state.wordSlab(1)).range);
    try std.testing.expectEqual(down, (try state.wordSlab(2)).range);
    try std.testing.expectError(error.OperationFailed, state.wordSlab(3));
    limits.maxStorageBufferRange -= 1;
    try std.testing.expectError(error.OperationFailed, state.wordSlab(1));
    try std.testing.expectEqual(down, (try state.wordSlab(2)).range);
}

test "Vulkan checkpoint EXL3 fixed-rate kernel specs match the new shader variants" {
    var state: State = .{ .directory = null, .subgroup_size = 32, .properties = std.mem.zeroes(vk.VkPhysicalDeviceProperties) };
    state.properties.vendorID = 0x106b;
    const limits = &state.properties.limits;
    limits.maxComputeWorkGroupInvocations = 128;
    limits.maxComputeWorkGroupSize[0] = 128;
    limits.maxComputeWorkGroupCount = .{ 256, 256, 64 };
    limits.maxComputeSharedMemorySize = 12 * 1024;
    limits.maxPerStageDescriptorStorageBuffers = 7;
    limits.maxDescriptorSetStorageBuffers = 7;
    limits.maxStorageBufferRange = 256 * 1024 * 1024;
    const expect = std.testing.expectEqual;
    try expect(Kernel.exl3_fused1_r2, state.exl3FusedKernel(1, 2, 0, false).?);
    try expect(Kernel.exl3_fused4_r10, state.exl3FusedKernel(3, 10, 0, false).?);
    try expect(Kernel.exl3_fused8_bias_r12, state.exl3FusedKernel(5, 12, 16, true).?);
    limits.maxComputeSharedMemorySize -= 1;
    try expect(null, state.exl3FusedKernel(5, 12, 16, true));
    try expect(Kernel.exl3_fused8_r10, state.exl3FusedKernel(8, 10, 0, false).?);
    try expect(null, state.exl3FusedKernel(3, 12, 12, false));
    try expect(Kernel.exl3_qmm_rows4, State.exl3FallbackPlan(64, false).kernel);
    try expect(16, State.exl3FallbackPlan(64, false).row_groups);
    for ([_]u32{ 2, 10, 12 }, [_]Kernel{ .exl3_dense_dot_r2, .exl3_dense_dot_r10, .exl3_dense_dot_r12 }, [_]Kernel{ .exl3_dense_dot_rows_r2, .exl3_dense_dot_rows_r10, .exl3_dense_dot_rows_r12 }) |rate, one, many| {
        const shape = try common.Exl3.shape(64, 2048, 512, rate, true);
        if (builtin.os.tag == .macos) {
            try expect(one, state.denseExl3Plan(shape, 1, false).?.dot);
            try expect(many, state.denseExl3Plan(shape, 64, false).?.dot);
        }
        if (@import("build_options").embed_shaders) for ([_]Kernel{ one, many }) |kernel| {
            const code = try readShader(null, specs.get(kernel).filename);
            alloc.free(code);
        };
    }
}

test "Vulkan checkpoint EXL3 fragment windows match circular MSB-first trellis states" {
    // CPU model of the indexed and fixed dense GLSL word-selection formulas,
    // checked against an independent bit-by-bit walk. Cover every fragment,
    // including the initial history wrap and the new 6-bpw third-word loads.
    var prng = std.Random.DefaultPrng.init(0x5eed);
    var storage: [64]u32 = undefined;
    for ([_]usize{ 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16 }) |rate| {
        const ring = storage[0 .. 4 * rate];
        const bits = ring.len * 32;
        for (0..8) |_| {
            for (ring) |*w| w.* = prng.random().int(u32);
            for (0..32) |lane| {
                const start = lane * ring.len;
                const first = start + (if (start < 16) bits else 0) - 16;
                const word = first / 32;
                const shift: u5 = @intCast(first % 32);
                const hi = ring[word];
                const lo = ring[(word + 1) % ring.len];
                const need_third = @as(usize, shift) + ring.len > 48;
                const third = if (need_third) ring[(word + 2) % ring.len] else 0;
                const a = (hi << shift) | ((lo >> 1) >> (31 - shift));
                const b = (lo << shift) | ((third >> 1) >> (31 - shift));
                const c = third << shift;
                if (need_third and rate <= 12) try std.testing.expect(rate == 7 or rate > 8);
                if (rate == 8) {
                    try std.testing.expectEqual((ring[(lane + 31) % 32] << 16) | (ring[lane] >> 16), a);
                    try std.testing.expectEqual(ring[lane] << 16, b);
                }
                for (1..9) |i| {
                    const end = i * rate / 2;
                    const got: u16 = @truncate(if (end <= 16)
                        a >> @as(u5, @intCast(16 - end))
                    else if (end < 48)
                        (a << @as(u5, @intCast(end - 16))) | (b >> @as(u5, @intCast(48 - end)))
                    else if (end == 48)
                        b
                    else
                        (b << @as(u5, @intCast(end - 48))) | (c >> @as(u5, @intCast(80 - end))));
                    const expected_start = ((8 * lane + i) * rate / 2 + bits - 16) % bits;
                    var expected: u16 = 0;
                    for (0..16) |j| {
                        const bit = (expected_start + j) % bits;
                        expected = (expected << 1) | @as(u1, @truncate(ring[bit / 32] >> @as(u5, @intCast(31 - bit % 32))));
                    }
                    try std.testing.expectEqual(expected, got);
                }
            }
        }
    }
}

test "staging spans encompass unaligned byte ranges without crossing padded storage" {
    const Range = State.TransferRange;
    try std.testing.expectEqual(Range{ .start = 0, .bytes = 4, .inner = 0 }, Range.at(0, 4));
    try std.testing.expectEqual(Range{ .start = 4, .bytes = 8, .inner = 1 }, Range.at(5, 6));
    try std.testing.expectEqual(Range{ .start = 8, .bytes = 4, .inner = 3 }, Range.at(11, 1));
    try std.testing.expectEqual(Range{ .start = 8, .bytes = 4, .inner = 1 }, Range.at(9, 1));
}

test "resident ranges respect binding and noncoherent atom alignment" {
    const allocator = std.testing.allocator;
    const req = vk.VkMemoryRequirements{ .size = 68, .alignment = 256, .memoryTypeBits = 1 };
    const layout = ResidentLayout.forMemory(req, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 64);
    try std.testing.expectEqual(128, layout.size);
    try std.testing.expectEqual(256, layout.alignment);
    const wider_atom = ResidentLayout.forMemory(req, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 512);
    try std.testing.expectEqual(512, wider_atom.size);
    try std.testing.expectEqual(512, wider_atom.alignment);
    const coherent_layout = ResidentLayout.forMemory(req, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 512);
    try std.testing.expectEqual(req.size, coherent_layout.size);
    try std.testing.expectEqual(req.alignment, coherent_layout.alignment);

    var block = try ResidentBlock.init(allocator, 0, 1024);
    defer block.destroyRegions(allocator);
    const first = (try block.reserve(allocator, layout.size, layout.alignment)).?;
    defer block.release(allocator, first.region);
    const second = (try block.reserve(allocator, layout.size, layout.alignment)).?;
    defer block.release(allocator, second.region);
    var b: Buffer = .{};
    b.useRegion(&block, first);
    try std.testing.expectEqual(0, b.mappedRange().offset);
    try std.testing.expectEqual(128, b.mappedRange().size);
    b.useRegion(&block, second);
    try std.testing.expectEqual(256, b.mappedRange().offset);
    try std.testing.expectEqual(128, b.mappedRange().size);
    // There are 640 free bytes, but a 512-aligned placement gives only 512.
    try std.testing.expectEqual(null, try block.reserve(allocator, 576, 512));
}

test "resident regions survive a CPU metadata allocation failure" {
    const allocator = std.testing.allocator;
    var block = try ResidentBlock.init(allocator, 0, 1024);
    defer block.destroyRegions(allocator);
    var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, block.reserve(failing.allocator(), 128, 64));
    try std.testing.expectEqual(0, block.live);
    const fit = (try block.reserve(failing.allocator(), 1024, 64)).?;
    defer block.release(allocator, fit.region);
    try std.testing.expectEqual(0, fit.offset);
    try std.testing.expectEqual(null, block.free);
}

test "resident block packs and reuses tens of thousands of regions" {
    const allocator = std.testing.allocator;
    const slots = try allocator.alloc(?ResidentBlock.Fit, 20_000);
    defer allocator.free(slots);
    @memset(slots, null);
    var block = try ResidentBlock.init(allocator, 0, resident_block_bytes);
    defer block.destroyRegions(allocator);
    defer {
        var i = slots.len;
        while (i != 0) {
            i -= 1;
            if (slots[i]) |fit| block.release(allocator, fit.region);
        }
    }
    const bytes = 1024;
    for (slots, 0..) |*slot, i| {
        slot.* = (try block.reserve(allocator, bytes, 256)).?;
        try std.testing.expectEqual(i * bytes, slot.*.?.offset);
    }
    var i = slots.len;
    while (i != 0) {
        i -= 2;
        block.release(allocator, slots[i].?.region);
        slots[i] = null;
    }
    i = 0;
    while (i < slots.len) : (i += 2) {
        slots[i] = (try block.reserve(allocator, bytes, 256)).?;
        try std.testing.expectEqual(i * bytes, slots[i].?.offset);
    }
    // Return odd slots first, then bridge the adjacent holes with each even slot.
    i = slots.len + 1;
    while (i > 1) {
        i -= 2;
        block.release(allocator, slots[i].?.region);
        slots[i] = null;
    }
    i = 0;
    while (i < slots.len) : (i += 2) {
        block.release(allocator, slots[i].?.region);
        slots[i] = null;
    }
    try std.testing.expectEqual(0, block.live);
    try std.testing.expectEqual(0, block.free.?.start);
    try std.testing.expectEqual(resident_block_bytes, block.free.?.end);
    try std.testing.expectEqual(null, block.free.?.next);
}
