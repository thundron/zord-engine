//! Bounded FIFO admission for an iteration-level, single-owner inference loop.
//! Caller-owned tickets stay alive until their slot has been released. GPU state
//! is owned by the loop, not by HTTP workers; callbacks never run under this lock.
const std = @import("std");

pub const max_slots = 16;
pub const buckets: [8]f64 = .{ 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1 };

pub const Metrics = struct {
    active: usize = 0,
    queued: usize = 0,
    requests: usize = 0,
    rejected: usize = 0,
    generated: usize = 0,
    batch_size: usize = 0,
    prefix_hits: usize = 0,
    ttft_count: usize = 0,
    tpot_count: usize = 0,
    ttft_sum: f64 = 0,
    tpot_sum: f64 = 0,
    ttft_buckets: [8]usize = @splat(0),
    tpot_buckets: [8]usize = @splat(0),
};

pub const Ticket = struct {
    next: ?*Ticket = null,
    phase: enum { new, pending, active, finished } = .new,
    cancelled: bool = false,
    failure: ?anyerror = null,
};

pub const Scheduler = struct {
    io: std.Io,
    slots: usize,
    max_queue: usize,
    lock: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    changed: std.Io.Condition = .init,
    stopping: bool = false,
    head: ?*Ticket = null,
    tail: ?*Ticket = null,
    state: Metrics = .{},

    pub fn init(io: std.Io, slots: usize, max_queue: usize) Scheduler {
        std.debug.assert(slots != 0 and slots <= max_slots);
        return .{ .io = io, .slots = slots, .max_queue = max_queue };
    }

    pub fn submit(self: *Scheduler, ticket: *Ticket) !void {
        self.acquire();
        defer self.release();
        std.debug.assert(ticket.phase == .new);
        if (self.stopping) return error.ShuttingDown;
        self.state.requests += 1;
        // A request entitled to an idle slot need not consume a queue entry,
        // even if the owner thread hasn't woken up to perform admission yet.
        if (self.state.queued >= self.max_queue +| (self.slots - self.state.active)) {
            self.state.rejected += 1;
            return error.QueueFull;
        }
        if (self.tail) |tail| tail.next = ticket else self.head = ticket;
        self.tail = ticket;
        ticket.phase = .pending;
        self.state.queued += 1;
        self.wake.signal(self.io);
    }

    /// Inference owner calls at an iteration boundary with a free slot.
    pub fn take(self: *Scheduler) ?*Ticket {
        self.acquire();
        defer self.release();
        while (self.state.active < self.slots) {
            const first = self.head orelse return null;
            self.head = first.next;
            if (self.head == null) self.tail = null;
            first.next = null;
            self.state.queued -= 1;
            if (first.cancelled or self.stopping) {
                first.failure = if (self.stopping) error.ShuttingDown else error.Canceled;
                first.phase = .finished;
                self.changed.broadcast(self.io);
                continue;
            }
            first.phase = .active;
            self.state.active += 1;
            return first;
        }
        return null;
    }

    /// True if more work might be admitted. Call only when no slots are active.
    pub fn waitForWork(self: *Scheduler) bool {
        self.acquire();
        defer self.release();
        while (self.head == null and !self.stopping) self.wake.waitUncancelable(self.io, &self.lock);
        return self.head != null;
    }

    pub fn finish(self: *Scheduler, ticket: *Ticket, failure: ?anyerror) void {
        self.acquire();
        defer self.release();
        std.debug.assert(ticket.phase == .active);
        ticket.failure = failure;
        ticket.phase = .finished;
        self.state.active -= 1;
        self.changed.broadcast(self.io);
    }

    pub fn cancelled(self: *Scheduler, ticket: *const Ticket) bool {
        self.acquire();
        defer self.release();
        return self.stopping or ticket.cancelled;
    }

    pub fn shutdown(self: *Scheduler) void {
        self.acquire();
        defer self.release();
        self.stopping = true;
        self.wake.signal(self.io);
    }

    pub fn metrics(self: *Scheduler) Metrics {
        self.acquire();
        defer self.release();
        // Submissions promised a free lane aren't waiting behind active jobs.
        var snapshot = self.state;
        snapshot.queued -|= self.slots - snapshot.active;
        return snapshot;
    }

    pub fn setBatchSize(self: *Scheduler, size: usize) void {
        self.acquire();
        defer self.release();
        self.state.batch_size = size;
    }

    pub fn recordPrefixHit(self: *Scheduler) void {
        self.acquire();
        defer self.release();
        self.state.prefix_hits += 1;
    }

    pub fn recordToken(self: *Scheduler, first: bool, seconds: f64) void {
        self.acquire();
        defer self.release();
        self.state.generated += 1;
        if (first) {
            self.state.ttft_count += 1;
            self.state.ttft_sum += seconds;
            observe(&self.state.ttft_buckets, seconds);
        } else {
            self.state.tpot_count += 1;
            self.state.tpot_sum += seconds;
            observe(&self.state.tpot_buckets, seconds);
        }
    }

    pub fn acquire(self: *Scheduler) void {
        self.lock.lockUncancelable(self.io);
    }
    pub fn release(self: *Scheduler) void {
        self.lock.unlock(self.io);
    }
    pub fn waitChangedLocked(self: *Scheduler) void {
        self.changed.waitUncancelable(self.io, &self.lock);
    }
    pub fn signalChangedLocked(self: *Scheduler) void {
        self.changed.broadcast(self.io);
    }
};

fn observe(counts: *[buckets.len]usize, seconds: f64) void {
    for (buckets, counts) |bound, *count| if (seconds <= bound) {
        count.* += 1;
    };
}

test "bounded FIFO admission and replacement without touching other slots" {
    var s = Scheduler.init(std.testing.io, 2, 1);
    var a: Ticket = .{};
    var b: Ticket = .{};
    var c: Ticket = .{};
    var d: Ticket = .{};
    try s.submit(&a);
    try s.submit(&b);
    try s.submit(&c);
    try std.testing.expectError(error.QueueFull, s.submit(&d));
    try std.testing.expectEqual(@as(usize, 1), s.metrics().queued);
    try std.testing.expect(s.take().? == &a);
    try std.testing.expect(s.take().? == &b);
    try std.testing.expect(s.take() == null);
    s.finish(&a, null);
    try std.testing.expect(s.take().? == &c);
    try std.testing.expect(b.phase == .active);
    s.recordToken(true, 0.009);
    s.recordToken(false, 0.015);
    const stats = s.metrics();
    try std.testing.expectEqual(@as(usize, 2), stats.active);
    try std.testing.expectEqual(@as(usize, 2), stats.generated);
    try std.testing.expectEqual(@as(usize, 1), stats.ttft_buckets[1]);
    try std.testing.expectEqual(@as(usize, 0), stats.tpot_buckets[1]);
    s.finish(&b, null);
    s.finish(&c, null);
    s.shutdown();
    try std.testing.expect(!s.waitForWork());
}

test "shutdown returns pending tickets without occupying a slot" {
    var s = Scheduler.init(std.testing.io, 1, 0);
    var a: Ticket = .{};
    try s.submit(&a);
    s.shutdown();
    try std.testing.expect(s.waitForWork());
    try std.testing.expect(s.take() == null);
    try std.testing.expectEqual(error.ShuttingDown, a.failure.?);
    try std.testing.expectEqual(Ticket{ .phase = .finished, .failure = error.ShuttingDown }, a);
}
