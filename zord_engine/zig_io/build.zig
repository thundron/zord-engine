const std = @import("std");

pub fn build(b: *std.Build) void {
    const root = b.createModule(.{
        .root_source_file = b.path("src/zord_io.zig"),
        .target = b.standardTargetOptions(.{}),
        .optimize = b.standardOptimizeOption(.{}),
        .link_libc = true, // POSIX pread, clock_gettime, and pthreads; no C sources.
    });
    const lib = b.addLibrary(.{ .name = "zord_io", .linkage = .dynamic, .root_module = root });
    b.getInstallStep().dependOn(&b.addInstallArtifact(lib, .{ .dest_dir = .{ .override = .lib } }).step);
    const test_run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test", "Run native Zig I/O tests").dependOn(&test_run.step);
}
