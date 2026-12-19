const std = @import("std");
const spirv_target = "vulkan1.1";

// Fixed-rate small batches: 1.5, 2, 2.5, 3, 3.5, 4 and 5 bpw. Other rates
// use the dynamic-rate shaders; both share the same push constants.
const exl3_fixed_rates = [_]u32{ 3, 4, 5, 6, 7, 8, 10 };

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
    const qwen_hc = [_][]const u8{ "qwen_hc_norm", "qwen_hc_down", "qwen_hc_up", "qwen_hc_residual" };
    const qwen_attention = [_][]const u8{ "qwen_nano_qsa_prepare", "qwen_nano_qsa_decode", "qwen_nano_gdn_prepare", "qwen_nano_gdn_recur" };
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
        _ = shader_files.addCopyFile(spv, b.fmt("{s}.spv", .{name}));
    }

    const argmax_final = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DARGMAX_FINAL=1", "-o" });
    const argmax_spv = argmax_final.addOutputFileArg2("lm_head_argmax_final.spv", .{});
    argmax_final.addFileArg(base.path(b, "shaders/lm_head_argmax.comp"));
    _ = shader_files.addCopyFile(argmax_spv, "lm_head_argmax_final.spv");
    for ([_][]const u8{ "", "_bf16", "_q6", "_q8" }, [_][]const u8{ "", "-DHEAD_BITS=0", "-DHEAD_BITS=6", "-DHEAD_BITS=8" }) |suffix, bits| {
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
    }
    for ([_]bool{ false, true }) |bias| {
        addExl3Shader(b, base, shader_files, glslang, spirv_target, "dense_finish", "-DEXL3_DENSE_FINISH=1", bias, 0);
    }
    return shader_files;
}

fn addExl3Shader(b: *std.Build, base: std.Build.LazyPath, shaders: *std.Build.Step.WriteFile, glslang: []const u8, target: []const u8, variant: []const u8, flag: []const u8, bias: bool, rate: u32) void {
    const name = b.fmt("exl3_mul1_qmm{s}{s}{s}{s}.spv", .{
        if (variant.len > 0) "_" else "", variant,
        if (bias) "_bias" else "",        if (rate == 0) "" else b.fmt("_r{d}", .{rate}),
    });
    const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", target, "--quiet", flag });
    if (bias) compile.addArg("-DEXL3_BIAS=1");
    if (rate != 0) {
        // Inline the window helper and fold the eight literal state offsets
        // ahead of driver compilation, instead of relying on driver unrolls.
        compile.addArgs(&.{ "-Os", b.fmt("-DEXL3_RATE_X2={d}", .{rate}) });
    }
    compile.addArg("-o");
    const spv = compile.addOutputFileArg2(name, .{});
    compile.addFileArg(base.path(b, "shaders/exl3_mul1_qmm.comp"));
    compile.addFileInput(base.path(b, "shaders/exl3_mul1_decode.glsl"));
    _ = shaders.addCopyFile(spv, name);
}
