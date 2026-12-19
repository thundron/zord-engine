const std = @import("std");
const builtin = @import("builtin");

pub fn peakRssBytes() ?u64 {
    if (comptime builtin.os.tag != .macos and builtin.os.tag != .linux) return null;
    var usage: std.c.rusage = undefined;
    if (std.c.getrusage(0, &usage) != 0 or usage.maxrss < 0) return null;
    return @as(u64, @intCast(usage.maxrss)) * @as(u64, if (builtin.os.tag == .linux) 1024 else 1);
}
