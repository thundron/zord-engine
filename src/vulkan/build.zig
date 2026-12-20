const std = @import("std");
const spirv_target = "vulkan1.1";

// Fixed-rate single projections for 1 through 4 bpw (half-bit steps),
// 5 and 6 bpw. Other supported rates keep the dynamic-rate shaders.
const exl3_fixed_rates = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12 };

pub const Options = struct {
    include: ?[]const u8,
    fallback_icd: []const u8,
    glslang: []const u8,

    pub fn parse(b: *std.Build, target: std.Build.ResolvedTarget) Options {
        const host = b.graph.host.result;
        const brew = if (host.cpu.arch == .aarch64) "/opt/homebrew" else "/usr/local";
        const sdk = b.graph.environ_map.get("VULKAN_SDK");
        return .{
            .include = b.option([]const u8, "vulkan-include", "Path to the Vulkan headers (include directory)") orelse
                (if (sdk) |dir| b.pathJoin(&.{ dir, if (host.os.tag == .windows) "Include" else "include" }) else if (host.os.tag == .macos)
                    b.fmt("{s}/opt/vulkan-headers/include", .{brew})
                else
                    null),
            .fallback_icd = b.option([]const u8, "moltenvk-icd", "MoltenVK ICD manifest to try if normal macOS discovery fails") orelse
                b.fmt("{s}/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json", .{if (target.result.cpu.arch == .aarch64) "/opt/homebrew" else "/usr/local"}),
            .glslang = b.option([]const u8, "glslang", "GLSL to SPIR-V compiler") orelse "glslangValidator",
        };
    }
};

pub fn runtimeModule(b: *std.Build, base: std.Build.LazyPath, source: []const u8, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, options: Options, shaders: ?*std.Build.Step.WriteFile) *std.Build.Module {
    const translate = b.addTranslateC(.{
        .root_source_file = base.path(b, "vulkan_headers.h"),
        .target = target,
        .optimize = optimize,
    });
    if (options.include) |dir| translate.addIncludePath(.{ .cwd_relative = dir });
    const root = b.createModule(.{
        .root_source_file = base.path(b, source),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    root.addImport("vk", translate.createModule());
    const cfg = b.addOptions();
    cfg.addOption([]const u8, "fallback_icd", options.fallback_icd);
    cfg.addOption([]const u32, "exl3_fixed_rates", &exl3_fixed_rates);
    cfg.addOption(bool, "embed_shaders", shaders != null);
    root.addOptions("build_options", cfg);
    if (shaders) |files| {
        const embed = files.add("embedded.zig", "pub fn shader(comptime filename: []const u8) []const u8 { return @embedFile(filename); }\n");
        root.addAnonymousImport("spirv", .{ .root_source_file = embed });
    }
    return root;
}

pub fn compileShaders(b: *std.Build, base: std.Build.LazyPath, glslang: []const u8) *std.Build.Step.WriteFile {
    const shader_files = compileBaseShaders(b, base, glslang);
    const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-o" });
    const spv = compile.addOutputFileArg2("deepseek_v41_attention.spv", .{});
    compile.addFileArg(base.path(b, "../shaders/deepseek_v41_attention.comp"));
    _ = shader_files.addCopyFile(spv, "deepseek_v41_attention.spv");
    return shader_files;
}

fn compileBaseShaders(b: *std.Build, base: std.Build.LazyPath, glslang: []const u8) *std.Build.Step.WriteFile {
    const shader_files = b.addWriteFiles();
    const shaders = [_][]const u8{
        "fwht64_signed",          "fused_swiglu",             "fused_rmsnorm_gated_sigmoid", "qmm_herow2_affine",
        "exl3_had128",            "exl3_mul1_qmm",            "exl3_quantize_tiles",         "gdn_decode_step",
        "rmsnorm",                "rope_mrope",               "sdpa_decode",                 "gemv_bf16",
        "qmm_dense_affine",       "hc_gated_residual",        "fused_swiglu_split",          "round_bf16",
        "pointwise",              "kv_append",                "vec_ops",                     "topk_router",
        "tensor_copy",            "gdn_conv",                 "feature_mix",                 "mla_pack",
        "rmsnorm_gemv_bf16",      "rmsnorm_qmm_affine",       "fused_moe_in_sram_affine",    "lm_head_argmax",
        "fused_moe_in_sram_exl3", "fused_moe_indexed_affine", "indexed_exl3_had",            "indexed_exl3_dot",
        "indexed_exl3_activate",  "indexed_exl3_reduce",
    };
    const qwen_hc = [_][]const u8{ "qwen_hc_norm", "qwen_hc_down", "qwen_hc_up", "qwen_hc_residual", "qwen_hc_residual_norm" };
    const qwen_attention = [_][]const u8{ "qwen_nano_qsa_prepare", "qwen_nano_qsa_decode", "qwen_nano_gdn_prepare", "qwen_nano_gdn_recur", "qwen_nano_gdn_recur_rms" };
    for (shaders ++ qwen_hc ++ qwen_attention) |name| {
        const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet" });
        if (std.mem.startsWith(u8, name, "indexed_exl3_")) {
            // Inline and fold the gate/up slab selection out of the K loop.
            compile.addArg("-Os");
            compile.addFileInput(base.path(b, "shaders/indexed_exl3.glsl"));
        }
        compile.addArg("-o");
        const spv = compile.addOutputFileArg2(b.fmt("{s}.spv", .{name}), .{});
        compile.addFileArg(base.path(b, b.fmt("shaders/{s}.comp", .{name})));
        if (std.mem.eql(u8, name, "exl3_mul1_qmm") or std.mem.eql(u8, name, "fused_moe_in_sram_exl3"))
            compile.addFileInput(base.path(b, "shaders/exl3_mul1_decode.glsl"));
        if (std.mem.indexOf(u8, name, "indexed") != null)
            compile.addFileInput(base.path(b, "shaders/indexed_moe.glsl"));
        if (std.mem.eql(u8, name, "gemv_bf16") or std.mem.eql(u8, name, "rmsnorm") or std.mem.eql(u8, name, "feature_mix"))
            compile.addFileInput(base.path(b, "shaders/activation_round.glsl"));
        if (std.mem.startsWith(u8, name, "qwen_hc_"))
            compile.addFileInput(base.path(b, "shaders/qwen_hc.glsl"));
        if (std.mem.startsWith(u8, name, "qwen_nano_"))
            compile.addFileInput(base.path(b, "shaders/qwen_nano.glsl"));
        if (std.mem.eql(u8, name, "qwen_nano_gdn_prepare"))
            compile.addFileInput(base.path(b, "shaders/qwen_nano_gdn_prepare.glsl"));
        _ = shader_files.addCopyFile(spv, b.fmt("{s}.spv", .{name}));
    }

    // Compile separate packed variants: the default QSA kernels keep their
    // original FP32 cache accesses, without branches or unpacking overhead.
    for ([_][]const u8{ "qwen_nano_qsa_prepare", "qwen_nano_qsa_decode" }) |name| {
        for ([_]u8{ 8, 4 }) |bits| {
            const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", b.fmt("-DQSA_KV_BITS={d}", .{bits}), "-o" });
            const filename = b.fmt("{s}_q{d}.spv", .{ name, bits });
            const spv = compile.addOutputFileArg2(filename, .{});
            compile.addFileArg(base.path(b, b.fmt("shaders/{s}.comp", .{name})));
            compile.addFileInput(base.path(b, "shaders/qwen_nano.glsl"));
            compile.addFileInput(base.path(b, "shaders/qwen_nano_qsa_kv.glsl"));
            _ = shader_files.addCopyFile(spv, filename);
        }
    }

    for ([_][]const u8{ "qwen_nano_gdn_step.spv", "qwen_nano_gdn_sequence.spv" }, 0..) |name, i| {
        const fused_gdn = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DGDN_FUSED_PREPARE=1" });
        if (i != 0) fused_gdn.addArg("-DGDN_SEQUENCE=1");
        fused_gdn.addArg("-o");
        const fused_gdn_spv = fused_gdn.addOutputFileArg2(name, .{});
        fused_gdn.addFileArg(base.path(b, "shaders/qwen_nano_gdn_recur_rms.comp"));
        fused_gdn.addFileInput(base.path(b, "shaders/qwen_nano.glsl"));
        fused_gdn.addFileInput(base.path(b, "shaders/qwen_nano_gdn_prepare.glsl"));
        _ = shader_files.addCopyFile(fused_gdn_spv, name);
    }

    const gemv_rows = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", "-DGEMV_ROWS=4", "-o" });
    const gemv_rows_spv = gemv_rows.addOutputFileArg2("gemv_bf16_rows.spv", .{});
    gemv_rows.addFileArg(base.path(b, "shaders/gemv_bf16.comp"));
    gemv_rows.addFileInput(base.path(b, "shaders/activation_round.glsl"));
    _ = shader_files.addCopyFile(gemv_rows_spv, "gemv_bf16_rows.spv");

    const argmax_final = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DARGMAX_FINAL=1", "-o" });
    const argmax_spv = argmax_final.addOutputFileArg2("lm_head_argmax_final.spv", .{});
    argmax_final.addFileArg(base.path(b, "shaders/lm_head_argmax.comp"));
    _ = shader_files.addCopyFile(argmax_spv, "lm_head_argmax_final.spv");
    const batch_argmax_final = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DARGMAX_FINAL=1", "-DHEAD_BATCHED=1", "-o" });
    const batch_argmax_spv = batch_argmax_final.addOutputFileArg2("lm_head_argmax_rows_final.spv", .{});
    batch_argmax_final.addFileArg(base.path(b, "shaders/lm_head_argmax.comp"));
    _ = shader_files.addCopyFile(batch_argmax_spv, "lm_head_argmax_rows_final.spv");
    for ([_][]const u8{ "", "_bf16", "_q6", "_q8" }, [_][]const u8{ "", "-DHEAD_BITS=0", "-DHEAD_BITS=6", "-DHEAD_BITS=8" }) |suffix, bits| {
        const rows_name = b.fmt("lm_head_argmax_rows{s}.spv", .{suffix});
        const batch_cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DHEAD_BATCHED=1" });
        if (bits.len != 0) batch_cmd.addArg(bits);
        batch_cmd.addArg("-o");
        const rows_spv = batch_cmd.addOutputFileArg2(rows_name, .{});
        batch_cmd.addFileArg(base.path(b, "shaders/lm_head_argmax.comp"));
        _ = shader_files.addCopyFile(rows_spv, rows_name);
        for ([_]bool{ false, true }) |logits| {
            if (!logits and bits.len == 0) continue; // Generic argmax is built above.
            const name = b.fmt("lm_head_{s}{s}.spv", .{ if (logits) "logits" else "argmax", suffix });
            const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet" });
            if (bits.len != 0) cmd.addArg(bits);
            if (logits) cmd.addArg("-DHEAD_LOGITS=1");
            cmd.addArg("-o");
            const spv = cmd.addOutputFileArg2(name, .{});
            cmd.addFileArg(base.path(b, "shaders/lm_head_argmax.comp"));
            _ = shader_files.addCopyFile(spv, name);
        }
        if (std.mem.eql(u8, suffix, "_q6") or std.mem.eql(u8, suffix, "_q8")) {
            const name = b.fmt("lm_head_quantize{s}.spv", .{suffix});
            const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", bits, "-o" });
            const spv = cmd.addOutputFileArg2(name, .{});
            cmd.addFileArg(base.path(b, "shaders/lm_head_quantize.comp"));
            _ = shader_files.addCopyFile(spv, name);
        }
    }

    const exl3_split = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DEXL3_SPLIT=1", "-o" });
    const split_spv = exl3_split.addOutputFileArg2("fused_moe_in_sram_exl3_split.spv", .{});
    exl3_split.addFileArg(base.path(b, "shaders/fused_moe_in_sram_exl3.comp"));
    exl3_split.addFileInput(base.path(b, "shaders/exl3_mul1_decode.glsl"));
    _ = shader_files.addCopyFile(split_spv, "fused_moe_in_sram_exl3_split.spv");

    const indexed_down = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", "-DINDEXED_EXL3_DOWN=1", "-o" });
    const indexed_down_spv = indexed_down.addOutputFileArg2("indexed_exl3_down.spv", .{});
    indexed_down.addFileArg(base.path(b, "shaders/indexed_exl3_dot.comp"));
    indexed_down.addFileInput(base.path(b, "shaders/indexed_exl3.glsl"));
    indexed_down.addFileInput(base.path(b, "shaders/indexed_moe.glsl"));
    _ = shader_files.addCopyFile(indexed_down_spv, "indexed_exl3_down.spv");

    const shared_reduce = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", "-DINDEXED_EXL3_SHARED=1", "-o" });
    const shared_reduce_spv = shared_reduce.addOutputFileArg2("indexed_exl3_reduce_shared.spv", .{});
    shared_reduce.addFileArg(base.path(b, "shaders/indexed_exl3_reduce.comp"));
    shared_reduce.addFileInput(base.path(b, "shaders/indexed_exl3.glsl"));
    shared_reduce.addFileInput(base.path(b, "shaders/indexed_moe.glsl"));
    shared_reduce.addFileInput(base.path(b, "shaders/activation_round.glsl"));
    _ = shader_files.addCopyFile(shared_reduce_spv, "indexed_exl3_reduce_shared.spv");

    const shared_dot_reduce = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", "-DINDEXED_EXL3_SHARED=1", "-DINDEXED_EXL3_SHARED_DOT=1", "-o" });
    const shared_dot_reduce_spv = shared_dot_reduce.addOutputFileArg2("indexed_exl3_reduce_shared_dot.spv", .{});
    shared_dot_reduce.addFileArg(base.path(b, "shaders/indexed_exl3_reduce.comp"));
    for ([_][]const u8{ "indexed_exl3.glsl", "indexed_moe.glsl", "activation_round.glsl", "exl3_dense_had.glsl" }) |dep|
        shared_dot_reduce.addFileInput(base.path(b, b.fmt("shaders/{s}", .{dep})));
    _ = shader_files.addCopyFile(shared_dot_reduce_spv, "indexed_exl3_reduce_shared_dot.spv");

    for ([_][]const u8{ "qwen_hc_down", "qwen_hc_up", "indexed_exl3_dot", "indexed_exl3_down" }, 0..) |name, i| {
        const hc = i < 2;
        const down = i == 3;
        const cmd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", if (hc) "-DQWEN_HC_SINGLE=1" else "-DINDEXED_EXL3_SINGLE=1" });
        if (down) cmd.addArg("-DINDEXED_EXL3_DOWN=1");
        cmd.addArg("-o");
        const filename = b.fmt("{s}_single.spv", .{name});
        const spv = cmd.addOutputFileArg2(filename, .{});
        cmd.addFileArg(base.path(b, b.fmt("shaders/{s}.comp", .{if (down) "indexed_exl3_dot" else name})));
        if (hc) {
            cmd.addFileInput(base.path(b, "shaders/qwen_hc.glsl"));
        } else {
            cmd.addFileInput(base.path(b, "shaders/indexed_exl3.glsl"));
            cmd.addFileInput(base.path(b, "shaders/indexed_moe.glsl"));
        }
        _ = shader_files.addCopyFile(spv, filename);
    }

    const hc_down_simd = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", "-DQWEN_HC_SIMD32=1", "-o" });
    const hc_down_simd_spv = hc_down_simd.addOutputFileArg2("qwen_hc_down_simd32.spv", .{});
    hc_down_simd.addFileArg(base.path(b, "shaders/qwen_hc_down.comp"));
    hc_down_simd.addFileInput(base.path(b, "shaders/qwen_hc.glsl"));
    _ = shader_files.addCopyFile(hc_down_simd_spv, "qwen_hc_down_simd32.spv");

    const indexed_dot_had = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-Os", "-DINDEXED_EXL3_SINGLE=1", "-DINDEXED_EXL3_FUSED_HAD=1", "-o" });
    const indexed_dot_had_spv = indexed_dot_had.addOutputFileArg2("indexed_exl3_dot_had_single.spv", .{});
    indexed_dot_had.addFileArg(base.path(b, "shaders/indexed_exl3_dot.comp"));
    indexed_dot_had.addFileInput(base.path(b, "shaders/indexed_exl3.glsl"));
    indexed_dot_had.addFileInput(base.path(b, "shaders/indexed_moe.glsl"));
    _ = shader_files.addCopyFile(indexed_dot_had_spv, "indexed_exl3_dot_had_single.spv");

    const batch_gdn = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DGDN_BATCH=1", "-o" });
    const gdn_spv = batch_gdn.addOutputFileArg2("gdn_decode_step_batch.spv", .{});
    batch_gdn.addFileArg(base.path(b, "shaders/gdn_decode_step.comp"));
    _ = shader_files.addCopyFile(gdn_spv, "gdn_decode_step_batch.spv");

    const gdn_rms = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DQWEN_NANO_GDN_RMS=1", "-o" });
    const gdn_rms_spv = gdn_rms.addOutputFileArg2("qwen_nano_gdn_rms.spv", .{});
    gdn_rms.addFileArg(base.path(b, "shaders/fused_rmsnorm_gated_sigmoid.comp"));
    gdn_rms.addFileInput(base.path(b, "shaders/qwen_nano.glsl"));
    _ = shader_files.addCopyFile(gdn_rms_spv, "qwen_nano_gdn_rms.spv");

    const stream_sdpa = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DSDPA_STREAM=1", "-o" });
    const stream_spv = stream_sdpa.addOutputFileArg2("sdpa_stream.spv", .{});
    stream_sdpa.addFileArg(base.path(b, "shaders/sdpa_decode.comp"));
    _ = shader_files.addCopyFile(stream_spv, "sdpa_stream.spv");

    const batch_hc = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DHC_BATCH=1", "-o" });
    const hc_spv = batch_hc.addOutputFileArg2("hc_gated_residual_batch.spv", .{});
    batch_hc.addFileArg(base.path(b, "shaders/hc_gated_residual.comp"));
    _ = shader_files.addCopyFile(hc_spv, "hc_gated_residual_batch.spv");

    const concat_hc = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DHC_BATCH=1", "-DHC_CONCAT=1", "-o" });
    const concat_hc_spv = concat_hc.addOutputFileArg2("hc_gated_residual_concat.spv", .{});
    concat_hc.addFileArg(base.path(b, "shaders/hc_gated_residual.comp"));
    _ = shader_files.addCopyFile(concat_hc_spv, "hc_gated_residual_concat.spv");

    // The basic single-row EXL3 variant is already compiled above. The
    // others specialize the row tile and avoid a bias descriptor when unused.
    for ([_][]const u8{ "", "rows4", "rows9", "fused1", "fused4", "fused8" }, [_][]const u8{ "-DEXL3_ROWS=1", "-DEXL3_ROWS=4", "-DEXL3_ROWS=9", "-DEXL3_FUSED_ROWS=1", "-DEXL3_FUSED_ROWS=4", "-DEXL3_FUSED_ROWS=8" }) |variant, flag| {
        for ([_]bool{ false, true }) |bias| {
            if (variant.len == 0 and !bias) continue;
            addExl3Shader(b, base, shader_files, glslang, spirv_target, variant, flag, bias, 0);
            if (std.mem.startsWith(u8, variant, "fused")) {
                for (exl3_fixed_rates) |rate| addExl3Shader(b, base, shader_files, glslang, spirv_target, variant, flag, bias, rate);
            }
        }
    }
    for (exl3_fixed_rates) |rate| {
        addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_dot", "-DEXL3_DENSE_DOT=1", false, rate);
        addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_dot_rows", "-DEXL3_DENSE_DOT=1", false, rate);
    }
    for ([_]bool{ false, true }) |bias| {
        addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_finish", "-DEXL3_DENSE_FINISH=1", bias, 0);
    }
    // The multi-projection dot uses the one-word-per-lane shuffle at 4 bpw.
    // Other rates use individual projection kernels.
    addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_multi_dot", "-DEXL3_DENSE_DOT=1", false, 8);
    addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_multi_dot_rows", "-DEXL3_DENSE_DOT=1", false, 8);
    addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_multi_side_dot", "-DEXL3_DENSE_DOT=1", false, 8);
    addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_multi_side_dot_rows", "-DEXL3_DENSE_DOT=1", false, 8);
    addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_multi_finish", "-DEXL3_DENSE_FINISH=1", false, 0);
    return shader_files;
}

fn addExl3Shader(b: *std.Build, base: std.Build.LazyPath, shaders: *std.Build.Step.WriteFile, glslang: []const u8, target: []const u8, variant: []const u8, flag: []const u8, bias: bool, rate: u32) void {
    const name = b.fmt("exl3_mul1_qmm{s}{s}{s}{s}.spv", .{
        if (variant.len > 0) "_" else "", variant,
        if (bias) "_bias" else "",        if (rate == 0) "" else b.fmt("_r{d}", .{rate}),
    });
    const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", target, "--quiet", flag });
    if (bias) compile.addArg("-DEXL3_BIAS=1");
    if (std.mem.startsWith(u8, variant, "dense_multi_")) compile.addArg("-DEXL3_DENSE_MULTI=1");
    if (std.mem.startsWith(u8, variant, "dense_multi_side_")) compile.addArg("-DEXL3_DENSE_SIDE=1");
    if (std.mem.endsWith(u8, variant, "_dot_rows")) compile.addArg("-DEXL3_DENSE_ROWS=4");
    if (rate != 0) {
        // Inline the window helper and fold the eight literal state offsets
        // ahead of driver compilation, instead of relying on driver unrolls.
        compile.addArgs(&.{ "-Os", b.fmt("-DEXL3_RATE_X2={d}", .{rate}) });
    }
    compile.addArg("-o");
    const spv = compile.addOutputFileArg2(name, .{});
    compile.addFileArg(base.path(b, "shaders/exl3_mul1_qmm.comp"));
    if (std.mem.startsWith(u8, variant, "dense_"))
        compile.addFileInput(base.path(b, "shaders/exl3_dense_had.glsl"));
    compile.addFileInput(base.path(b, "shaders/exl3_mul1_decode.glsl"));
    _ = shaders.addCopyFile(spv, name);
}
