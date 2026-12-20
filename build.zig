const std = @import("std");
const builtin = @import("builtin");
const vk_build = @import("src/vulkan/build.zig");

pub fn build(b: *std.Build) void {
    if (!std.mem.eql(u8, builtin.zig_version_string, "0.17.1")) @panic("zord-engine requires Zig 0.17.1");
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const os = target.result.os.tag;
    addUefi(b, if (os == .uefi) target else b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .uefi }), optimize);
    if (os == .uefi) return;
    if (os != .macos and os != .linux and os != .windows)
        @panic("the native engine supports macOS, Linux and Windows targets");
    if (target.result.cpu.arch.endian() != .little)
        @panic("native checkpoint and device-buffer ingestion requires a little-endian target");
    const enable_metal = os == .macos and target.result.cpu.arch == .aarch64;
    const enable_vulkan = b.option(bool, "vulkan", "Build the native Vulkan backend (requires Vulkan headers and glslangValidator)") orelse true;
    const io = b.createModule(.{
        .root_source_file = b.path("src/io/zord_io.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const options = b.addOptions();
    options.addOption(bool, "vulkan_enabled", enable_vulkan);
    const runtime: ?*std.Build.Module = if (enable_vulkan) blk: {
        const vk_options = vk_build.Options.parse(b, target);
        const path = b.path("src/vulkan");
        const shaders = vk_build.compileShaders(b, path, vk_options.glslang);
        break :blk vk_build.runtimeModule(b, path, "src/native.zig", target, optimize, vk_options, shaders);
    } else null;
    const library: ?std.Build.LazyPath = if (enable_metal) metalLibrary(b) else null;
    const modules: Modules = .{ .target = target, .optimize = optimize, .io = io, .options = options, .vulkan = runtime, .metal = library };

    addV2(b, target, optimize);

    const root = modules.create(b, "src/main.zig");
    const exe = b.addExecutable(.{ .name = "zord-engine", .root_module = root, .version = std.SemanticVersion.parse(@import("src/version.zig").number) catch unreachable });
    b.installArtifact(exe);
    // Same native artifact, also invoked as the interactive command. Installing
    // a copy avoids symbolic-link permissions on Windows.
    b.getInstallStep().dependOn(&b.addInstallFileWithDir(exe.getEmittedBin(), .bin, if (os == .windows) "zord-chat.exe" else "zord-chat").step);

    const filters = if (b.option([]const u8, "test-filter", "Run native tests whose names contain this text")) |filter|
        b.dupeStrings(&.{filter})
    else
        &.{};
    const unit = b.addTest(.{ .root_module = modules.create(b, if (enable_metal) "src/tests.zig" else "src/platform_test.zig"), .filters = filters });
    const compile_tests = b.step("test-compile", "Compile native unit tests without running them");
    compile_tests.dependOn(&unit.step);
    const unit_tests = b.step("test", "Run native unit tests");
    unit_tests.dependOn(runTests(b, unit));
    if (runtime) |vk_module| {
        const vk_unit = b.addTest(.{ .root_module = vk_module, .filters = filters });
        compile_tests.dependOn(&vk_unit.step);
        unit_tests.dependOn(runTests(b, vk_unit));
        var gpu_modules = modules;
        gpu_modules.metal = null;
        const gpu = b.addTest(.{ .root_module = gpu_modules.create(b, "src/vulkan_test.zig"), .filters = filters });
        const quant_gpu = b.addTest(.{ .root_module = modules.create(b, "src/quantize_vulkan_test.zig"), .filters = filters });
        compile_tests.dependOn(&gpu.step);
        compile_tests.dependOn(&quant_gpu.step);
        b.step("test-vulkan", "Run native Vulkan tests on an actual GPU/ICD").dependOn(runTests(b, gpu));
        b.step("test-vulkan-quantize", "Compare the Vulkan trellis encoder to the Zig reference").dependOn(runTests(b, quant_gpu));
        if (enable_metal) {
            const parity = b.addTest(.{ .root_module = modules.create(b, "src/vulkan_metal_parity_test.zig"), .filters = filters });
            compile_tests.dependOn(&parity.step);
            b.step("test-gpu-parity", "Compare Qwen4 synthetic attention on Metal and Vulkan").dependOn(runTests(b, parity));
        }
    }
}

fn addV2(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const v2 = b.createModule(.{ .root_source_file = b.path("src/v2_root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    v2.addImport("v2", v2);
    v2.addImport("zord_core", v2);
    linkV2Frameworks(v2, target);

    const main = v2EntryModule(b, target, optimize, false);
    const lib = b.step("libzord", "Build and install the static and shared C ABI libraries");
    for ([_]std.builtin.LinkMode{ .static, .dynamic }) |linkage| {
        const artifact = b.addLibrary(.{ .name = "zord", .root_module = main, .linkage = linkage });
        // A C link driver won't inject Zig's f128/i128 compiler helpers.
        if (linkage == .static) artifact.bundle_compiler_rt = true;
        if (linkage == .static and target.result.os.tag == .windows and target.result.abi == .gnu) {
            // GNU consumers use the archive spelling also used on ELF/Mach-O.
            lib.dependOn(&b.addInstallLibFile(artifact.getEmittedBin(), "libzord.a").step);
        } else {
            lib.dependOn(&b.addInstallArtifact(artifact, .{}).step);
        }
    }
    lib.dependOn(&b.addInstallHeaderFile(b.path("abi/zord_abi.h"), "zord_abi.h").step);
    const exe = b.addExecutable(.{ .name = "zord-v2", .root_module = main });
    b.step("v2", "Build and install the ZordIR v2 engine").dependOn(&b.addInstallArtifact(exe, .{}).step);

    const test_v2 = b.step("test-v2", "Run the ZordIR core, codegen, frontend, HAL and integration tests");
    test_v2.dependOn(runTests(b, b.addTest(.{ .root_module = main })));
    b.step("test-cabi", "Run the C ABI contract and execution tests").dependOn(runTests(b, b.addTest(.{
        .root_module = v2,
        .filters = &.{"C ABI"},
    })));
    b.step("test-ptx", "Run the PTX code generator and fixture inventory tests").dependOn(runTests(b, b.addTest(.{
        .root_module = v2EntryModule(b, target, optimize, true),
        .filters = &.{"core.codegen.ptx_test.test."},
    })));
    if (target.result.os.tag == .linux) {
        b.step("linux-hcq-compile", "Compile the direct-ring Linux PAL and HCQ HAL tests without running them").dependOn(&b.addTest(.{
            .root_module = v2,
            .filters = &.{ "Linux PAL", "Linux HCQ" },
        }).step);
    }

    const gate = b.addExecutable(.{ .name = "zord-invariants", .root_module = b.createModule(.{
        .root_source_file = b.path("src/invariants.zig"),
        .target = b.graph.host,
    }) });
    const run = b.addRunArtifact(gate);
    run.setCwd(b.path("."));
    run.has_side_effects = true;
    b.step("check-invariants", "Check the freestanding core boundary").dependOn(&run.step);
}

fn v2EntryModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, test_ptx: bool) *std.Build.Module {
    const root = b.createModule(.{ .root_source_file = b.path("src/v2_main.zig"), .target = target, .optimize = optimize, .link_libc = true });
    root.addImport("v2", root);
    root.addImport("zord_core", root);
    const options = b.addOptions();
    options.addOption(bool, "test_ptx", test_ptx);
    root.addOptions("v2_entry_options", options);
    linkV2Frameworks(root, target);
    return root;
}

fn linkV2Frameworks(module: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.os.tag != .macos) return;
    module.linkFramework("Metal", .{});
    module.linkFramework("Foundation", .{});
    module.linkFramework("IOKit", .{});
    module.linkSystemLibrary("objc", .{});
}

fn addUefi(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{
        .root_source_file = b.path("src/zord_os_entry.zig"),
        .target = target,
        .optimize = if (optimize == .debug) .small else optimize,
        .link_libc = false,
    });
    root.addImport("zord_core", root);
    const exe = b.addExecutable(.{ .name = "zord-os", .root_module = root });
    b.step("uefi", "Build and install the freestanding ZordOS EFI application").dependOn(&b.addInstallArtifact(exe, .{}).step);
}

fn runTests(b: *std.Build, suite: *std.Build.Step.Compile) *std.Build.Step {
    const run = b.addRunArtifact(suite);
    // Live fixtures are selected through getenv(), and GPU/ICD availability
    // is not part of the Zig compile cache key. Reuse the binary, not a result.
    run.has_side_effects = true;
    return &run.step;
}

fn metalLibrary(b: *std.Build) std.Build.LazyPath {
    const stages = compileMetal(b, "src/shaders/zord_qwen4.metal", "qwen4.air");
    const exl3 = compileMetal(b, "src/shaders/exl3.metal", "exl3.air");
    const qsa = compileMetal(b, "src/shaders/qsa_online.metal", "qsa.air");
    const quant = compileMetal(b, "src/shaders/quantize_head.metal", "quant.air");
    const exl3_quant = compileMetal(b, "src/shaders/exl3_quantize.metal", "exl3-quantize.air");
    const flash = compileMetal(b, "src/shaders/deepseek_v41_attention.metal", "flash-v41.air");
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
    link.addFileArg(stages);
    link.addFileArg(exl3);
    link.addFileArg(qsa);
    link.addFileArg(quant);
    link.addFileArg(exl3_quant);
    link.addFileArg(flash);
    link.addArg("-o");
    return link.addOutputFileArg("zord_qwen4.metallib");
}

fn compileMetal(b: *std.Build, path: []const u8, name: []const u8) std.Build.LazyPath {
    const compile = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fno-fast-math", "-O3", "-Werror", "-c" });
    compile.addFileArg(b.path(path));
    compile.addArg("-o");
    return compile.addOutputFileArg(name);
}

const Modules = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    io: *std.Build.Module,
    options: *std.Build.Step.Options,
    vulkan: ?*std.Build.Module,
    metal: ?std.Build.LazyPath,

    fn create(self: Modules, b: *std.Build, source: []const u8) *std.Build.Module {
        const root = b.createModule(.{ .root_source_file = b.path(source), .target = self.target, .optimize = self.optimize, .link_libc = true });
        root.addImport("zord_io", self.io);
        root.addOptions("native_options", self.options);
        if (self.vulkan) |module| root.addImport("vulkan_runtime", module);
        if (self.metal) |library| {
            root.linkFramework("Metal", .{});
            root.linkFramework("Foundation", .{});
            root.linkSystemLibrary("objc", .{});
            root.addAnonymousImport("zord_qwen4.metallib", .{ .root_source_file = library });
        }
        return root;
    }
};
