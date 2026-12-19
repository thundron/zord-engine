const std = @import("std");
const builtin = @import("builtin");

pub fn build(b: *std.Build) void {
    if (!std.mem.eql(u8, builtin.zig_version_string, "0.17.1")) @panic("zord-engine requires Zig 0.17.1");
    const target = b.standardTargetOptions(.{});
    if (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64)
        @panic("the native Metal engine requires Apple Silicon macOS");
    const optimize = b.standardOptimizeOption(.{});
    const io = b.createModule(.{
        .root_source_file = b.path("zord_engine/zig_io/src/zord_io.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const stages = compileMetal(b, "src/shaders/zord_qwen4.metal", "qwen4.air");
    const exl3 = compileMetal(b, "src/shaders/exl3.metal", "exl3.air");
    const qsa = compileMetal(b, "src/shaders/qsa_online.metal", "qsa.air");
    const quant = compileMetal(b, "src/shaders/quantize_head.metal", "quant.air");
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib" });
    link.addFileArg(stages);
    link.addFileArg(exl3);
    link.addFileArg(qsa);
    link.addFileArg(quant);
    link.addArg("-o");
    const library = link.addOutputFileArg("zord_qwen4.metallib");

    const root = nativeModule(b, "src/main.zig", target, optimize, io, library);
    const exe = b.addExecutable(.{ .name = "zord-engine", .root_module = root, .version = .{ .major = 1, .minor = 21, .patch = 1 } });
    b.installArtifact(exe);

    const unit = b.addTest(.{ .root_module = nativeModule(b, "src/tests.zig", target, optimize, io, library) });
    b.step("test", "Run native Zig and Metal tests").dependOn(&b.addRunArtifact(unit).step);
}

fn compileMetal(b: *std.Build, path: []const u8, name: []const u8) std.Build.LazyPath {
    const compile = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fno-fast-math", "-O3", "-Werror", "-c" });
    compile.addFileArg(b.path(path));
    compile.addArg("-o");
    return compile.addOutputFileArg(name);
}

fn nativeModule(b: *std.Build, source: []const u8, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, io: *std.Build.Module, library: std.Build.LazyPath) *std.Build.Module {
    const root = b.createModule(.{ .root_source_file = b.path(source), .target = target, .optimize = optimize, .link_libc = true });
    root.linkFramework("Metal", .{});
    root.linkFramework("Foundation", .{});
    root.linkSystemLibrary("objc", .{});
    root.addImport("zord_io", io);
    root.addAnonymousImport("zord_qwen4.metallib", .{ .root_source_file = library });
    return root;
}
