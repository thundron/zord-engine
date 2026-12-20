//! Synchronous range jobs on a matrix-local set of CPU workers. The caller
//! participates, and all jobs finish before their borrowed context expires.
const std = @import("std");
const builtin = @import("builtin");
const io = std.Io.Threaded.global_single_threaded.io();
const Workers = @This();

threads: []std.Thread = &.{},
spawned: usize = 0,
mutex: std.Io.Mutex = .init,
ready: std.Io.Condition = .init,
done: std.Io.Condition = .init,
generation: usize = 0,
pending: usize = 0,
stopping: bool = false,
job: Job = undefined,

const Job = struct {
    context: *const anyopaque,
    task: *const fn (*const anyopaque, usize, usize, usize) void,
    count: usize,
    participants: usize,

    fn execute(self: Job, id: usize) void {
        const width = self.count / self.participants;
        const extra = self.count % self.participants;
        const start = id * width + @min(id, extra);
        self.task(self.context, id, start, start + width + @intFromBool(id < extra));
    }
};

pub fn init(self: *Workers, a: std.mem.Allocator, requested: usize, limit: usize) !void {
    self.* = .{};
    if (builtin.single_threaded or requested == 1 or limit <= 1) return;
    const cpus = std.Thread.getCpuCount() catch 1;
    const count = @min(limit, if (requested == 0) cpus else @min(requested, cpus));
    if (count <= 1) return;
    self.threads = try a.alloc(std.Thread, count - 1);
    errdefer self.deinit(a);
    for (self.threads, 1..) |*thread, id| {
        thread.* = try std.Thread.spawn(.{}, work, .{ self, id });
        self.spawned += 1;
    }
}

pub fn deinit(self: *Workers, a: std.mem.Allocator) void {
    if (self.threads.len == 0) return;
    self.mutex.lockUncancelable(io);
    self.stopping = true;
    self.ready.broadcast(io);
    self.mutex.unlock(io);
    for (self.threads[0..self.spawned]) |thread| thread.join();
    a.free(self.threads);
}

pub fn size(self: *const Workers) usize {
    return self.spawned + 1;
}

pub fn run(self: *Workers, count: usize, context: anytype, comptime task: fn (@TypeOf(context), usize, usize, usize) void) void {
    if (count == 0) return;
    const participants = @min(count, self.size());
    if (participants == 1) return task(context, 0, 0, count);

    const execute = struct {
        fn call(raw: *const anyopaque, id: usize, start: usize, end: usize) void {
            const ctx: *const @TypeOf(context) = @ptrCast(@alignCast(raw));
            task(ctx.*, id, start, end);
        }
    }.call;
    const job: Job = .{ .context = @ptrCast(&context), .task = execute, .count = count, .participants = participants };
    self.mutex.lockUncancelable(io);
    self.job = job;
    self.pending = participants - 1;
    self.generation +%= 1;
    self.ready.broadcast(io);
    self.mutex.unlock(io);

    job.execute(0);
    self.mutex.lockUncancelable(io);
    while (self.pending != 0) self.done.waitUncancelable(io, &self.mutex);
    self.mutex.unlock(io);
}

fn work(self: *Workers, id: usize) void {
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    var seen: usize = 0;
    while (true) {
        while (!self.stopping and seen == self.generation) self.ready.waitUncancelable(io, &self.mutex);
        if (self.stopping) return;
        seen = self.generation;
        const job = self.job;
        if (id >= job.participants) continue;
        self.mutex.unlock(io);
        job.execute(id);
        self.mutex.lockUncancelable(io);
        self.pending -= 1;
        if (self.pending == 0) self.done.signal(io);
    }
}
