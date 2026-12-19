const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const os = target.result.os.tag;
    const brew = if (target.result.cpu.arch == .aarch64) "/opt/homebrew" else "/usr/local";
    const sdk = b.graph.environ_map.get("VULKAN_SDK");
    const include = b.option([]const u8, "vulkan-include", "Path to the Vulkan headers (include directory)") orelse
        (if (sdk) |dir| b.pathJoin(&.{ dir, if (os == .windows) "Include" else "include" }) else if (os == .macos)
            b.fmt("{s}/opt/vulkan-headers/include", .{brew})
        else
            null);
    const loader = b.option([]const u8, "vulkan-lib", "Path to the Vulkan loader (library directory)") orelse
        (if (sdk) |dir| b.pathJoin(&.{ dir, if (os == .windows) "Lib" else "lib" }) else if (os == .macos)
            b.fmt("{s}/opt/vulkan-loader/lib", .{brew})
        else
            null);
    const fallback_icd = b.option([]const u8, "moltenvk-icd", "MoltenVK ICD manifest to try if normal macOS discovery fails") orelse
        b.fmt("{s}/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json", .{brew});
    const glslang = b.option([]const u8, "glslang", "GLSL to SPIR-V compiler") orelse "glslangValidator";
    const spirv_target = "vulkan1.1";

    const translate = b.addTranslateC(.{
        .root_source_file = b.path("vulkan_headers.h"),
        .target = target,
        .optimize = optimize,
    });
    if (include) |dir| translate.addIncludePath(.{ .cwd_relative = dir });

    const root = b.createModule(.{
        .root_source_file = b.path("src/zord_vk.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    root.addImport("vk", translate.createModule());
    const options = b.addOptions();
    options.addOption([]const u8, "fallback_icd", fallback_icd);
    root.addOptions("build_options", options);
    if (loader) |dir| {
        root.addLibraryPath(.{ .cwd_relative = dir });
        if (os == .macos) root.addRPath(.{ .cwd_relative = dir });
    }
    root.linkSystemLibrary(if (os == .windows) "vulkan-1" else "vulkan", .{
        .use_pkg_config = if (loader != null) .no else .yes,
    });
    const lib = b.addLibrary(.{ .name = "zord_vk", .linkage = .dynamic, .root_module = root });
    const install = b.getInstallStep();
    install.dependOn(&b.addInstallArtifact(lib, .{ .dest_dir = .{ .override = .lib } }).step);

    const tests = b.addTest(.{ .root_module = root });
    const test_step = b.step("test", "Run CPU-only Vulkan allocator tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);

    const smoke_root = b.createModule(.{
        .root_source_file = b.path("tests/batch_smoke.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const shader_files = b.addWriteFiles();
    const smoke_options = b.addOptions();
    smoke_options.addOptionPathDirectory("shader_dir", shader_files.getDirectory());
    smoke_root.addOptions("build_options", smoke_options);
    smoke_root.linkLibrary(lib);
    const smoke = b.addRunArtifact(b.addTest(.{ .root_module = smoke_root }));
    b.step("test-gpu", "Run tiny Vulkan batch ABI smoke tests").dependOn(&smoke.step);

    const shaders = [_][]const u8{
        "fwht64_signed",          "fused_swiglu",             "fused_rmsnorm_gated_sigmoid", "qmm_herow2_affine",
        "exl3_had128",            "exl3_mul1_qmm",            "exl3_quantize_tiles",         "gdn_decode_step",
        "rmsnorm",                "rope_mrope",               "sdpa_decode",                 "gemv_bf16",
        "qmm_dense_affine",       "hc_gated_residual",        "fused_swiglu_split",          "round_bf16",
        "pointwise",              "kv_append",                "vec_ops",                     "topk_router",
        "tensor_copy",            "gdn_conv",                 "feature_mix",                 "mla_pack",
        "rmsnorm_gemv_bf16",      "rmsnorm_qmm_affine",       "fused_moe_in_sram_affine",    "lm_head_argmax",
        "fused_moe_in_sram_exl3", "fused_moe_indexed_affine", "fused_moe_indexed_exl3",      "indexed_exl3_had",
    };
    for (shaders) |name| {
        const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-o" });
        const spv = compile.addOutputFileArg2(b.fmt("{s}.spv", .{name}), .{});
        compile.addFileArg(b.path(b.fmt("shaders/{s}.comp", .{name})));
        if (std.mem.eql(u8, name, "exl3_mul1_qmm") or std.mem.eql(u8, name, "fused_moe_in_sram_exl3") or
            std.mem.eql(u8, name, "fused_moe_indexed_exl3"))
            compile.addFileInput(b.path("shaders/exl3_mul1_decode.glsl"));
        if (std.mem.indexOf(u8, name, "indexed") != null)
            compile.addFileInput(b.path("shaders/indexed_moe.glsl"));
        _ = shader_files.addCopyFile(spv, b.fmt("{s}.spv", .{name}));
    }

    const argmax_final = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DARGMAX_FINAL=1", "-o" });
    const argmax_spv = argmax_final.addOutputFileArg2("lm_head_argmax_final.spv", .{});
    argmax_final.addFileArg(b.path("shaders/lm_head_argmax.comp"));
    _ = shader_files.addCopyFile(argmax_spv, "lm_head_argmax_final.spv");

    const exl3_split = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DEXL3_SPLIT=1", "-o" });
    const split_spv = exl3_split.addOutputFileArg2("fused_moe_in_sram_exl3_split.spv", .{});
    exl3_split.addFileArg(b.path("shaders/fused_moe_in_sram_exl3.comp"));
    exl3_split.addFileInput(b.path("shaders/exl3_mul1_decode.glsl"));
    _ = shader_files.addCopyFile(split_spv, "fused_moe_in_sram_exl3_split.spv");

    const batch_gdn = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DGDN_BATCH=1", "-o" });
    const gdn_spv = batch_gdn.addOutputFileArg2("gdn_decode_step_batch.spv", .{});
    batch_gdn.addFileArg(b.path("shaders/gdn_decode_step.comp"));
    _ = shader_files.addCopyFile(gdn_spv, "gdn_decode_step_batch.spv");

    const stream_sdpa = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DSDPA_STREAM=1", "-o" });
    const stream_spv = stream_sdpa.addOutputFileArg2("sdpa_stream.spv", .{});
    stream_sdpa.addFileArg(b.path("shaders/sdpa_decode.comp"));
    _ = shader_files.addCopyFile(stream_spv, "sdpa_stream.spv");

    const batch_hc = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", "-DHC_BATCH=1", "-o" });
    const hc_spv = batch_hc.addOutputFileArg2("hc_gated_residual_batch.spv", .{});
    batch_hc.addFileArg(b.path("shaders/hc_gated_residual.comp"));
    _ = shader_files.addCopyFile(hc_spv, "hc_gated_residual_batch.spv");

    // The basic single-row EXL3 variant is already compiled above. The
    // others specialize the row tile and avoid a bias descriptor when unused.
    for ([_][]const u8{ "", "rows4", "rows9", "fused1", "fused4", "fused8" }, [_][]const u8{ "-DEXL3_ROWS=1", "-DEXL3_ROWS=4", "-DEXL3_ROWS=9", "-DEXL3_FUSED_ROWS=1", "-DEXL3_FUSED_ROWS=4", "-DEXL3_FUSED_ROWS=8" }) |variant, flag| {
        for ([_]bool{ false, true }) |bias| {
            if (variant.len == 0 and !bias) continue;
            const name = b.fmt("exl3_mul1_qmm{s}{s}{s}.spv", .{
                if (variant.len > 0) "_" else "", variant, if (bias) "_bias" else "",
            });
            const compile = b.addSystemCommand(&.{ glslang, "-V", "--target-env", spirv_target, "--quiet", flag });
            if (bias) compile.addArg("-DEXL3_BIAS=1");
            compile.addArg("-o");
            const spv = compile.addOutputFileArg2(name, .{});
            compile.addFileArg(b.path("shaders/exl3_mul1_qmm.comp"));
            compile.addFileInput(b.path("shaders/exl3_mul1_decode.glsl"));
            _ = shader_files.addCopyFile(spv, name);
        }
    }
    b.installDirectory(.{
        .source_dir = shader_files.getDirectory(),
        .install_dir = .prefix,
        .install_subdir = "spv",
    });
}
