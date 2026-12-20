//! Measured schedule winners, portable snapshots, and a caller-clock tuning budget.
const std = @import("std");
const schedule = @import("schedule.zig");
const caps = @import("caps.zig");

pub const ShapeKey = schedule.ShapeKey;
pub const ScheduleCandidate = schedule.ScheduleCandidate;
pub const HardwareFingerprint = caps.HardwareFingerprint;

pub const VerificationPolicy = enum {
    fast_approx,
    strict_0ulp,

    pub const max_abs_default: f64 = 1e-4;

    pub fn accepts(policy: VerificationPolicy, evidence: Evidence) bool {
        return evidence.valid() and switch (policy) {
            .fast_approx => evidence.max_abs <= max_abs_default,
            .strict_0ulp => evidence.bit_exact,
        };
    }
};

pub const Evidence = struct {
    max_abs: f64,
    bit_exact: bool,

    fn valid(self: Evidence) bool {
        return std.math.isFinite(self.max_abs) and self.max_abs >= 0 and (!self.bit_exact or self.max_abs == 0);
    }

    /// Compare to a trusted reference for the same inputs. Do not ignore
    /// signed zero or NaN payload differences for strict comparisons. For
    /// approximate comparisons only bit-identical nonfinite values can match.
    pub fn compare(reference: []const f32, observed: []const f32) ?Evidence {
        if (reference.len == 0 or reference.len != observed.len) return null;
        var result: Evidence = .{ .max_abs = 0, .bit_exact = true };
        for (reference, observed) |a, b| {
            if (@as(u32, @bitCast(a)) == @as(u32, @bitCast(b))) continue;
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return null;
            result.bit_exact = false;
            result.max_abs = @max(result.max_abs, @abs(@as(f64, a) - @as(f64, b)));
        }
        return result;
    }
};

pub const MeasuredVerdict = struct {
    candidate: ScheduleCandidate,
    median_us: f64,
    evidence: ?Evidence = null,
};

const CacheKey = struct {
    shape: ShapeKey,
    fingerprint: HardwareFingerprint,
};

const KeyContext = struct {
    pub fn hash(_: KeyContext, key: CacheKey) u64 {
        var h = std.hash.Fnv1a_64.init();
        h.update(&key.shape.toBytes());
        h.update(&encodeFingerprint(key.fingerprint));
        return h.final();
    }

    pub fn eql(_: KeyContext, a: CacheKey, b: CacheKey) bool {
        return a.shape.eql(b.shape) and std.mem.eql(u8, &encodeFingerprint(a.fingerprint), &encodeFingerprint(b.fingerprint));
    }
};

// Snapshots: magic, u32 version, u32 count, fixed-size records, CRC-32 of
// all preceding bytes. Integers and f64 bit patterns use little endian.
// v2 appends a verification tag and f64 max_abs; v1 loads as unverified.
const magic = "ZVCH";
const format_version: u32 = 2;
const header_size = 12;
const fingerprint_size = 29;
const fingerprint_offset = ShapeKey.encoded_size;
const candidate_offset = fingerprint_offset + fingerprint_size;
const timing_offset = candidate_offset + ScheduleCandidate.encoded_size;
const evidence_offset = timing_offset + 8;
const Record = [evidence_offset + 9]u8;
const checksum_size = @sizeOf(u32);
const max_entries = 1_000_000;

pub const VerdictCache = struct {
    allocator: std.mem.Allocator,
    entries: std.HashMapUnmanaged(CacheKey, MeasuredVerdict, KeyContext, std.hash_map.default_max_load_percentage) = .empty,

    pub fn init(allocator: std.mem.Allocator) VerdictCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *VerdictCache) void {
        self.entries.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn count(self: *const VerdictCache) usize {
        return self.entries.count();
    }

    pub fn get(self: *const VerdictCache, shape: ShapeKey, fingerprint: HardwareFingerprint) ?MeasuredVerdict {
        return self.entries.get(.{ .shape = shape, .fingerprint = fingerprint });
    }

    /// A caller requiring a verified result must use this accessor, not get.
    pub fn getVerified(self: *const VerdictCache, shape: ShapeKey, fingerprint: HardwareFingerprint, policy: VerificationPolicy) ?MeasuredVerdict {
        const winner = self.get(shape, fingerprint) orelse return null;
        return if (policy.accepts(winner.evidence orelse return null)) winner else null;
    }

    /// Insert a measured candidate or replace an existing winner only on a strict improvement.
    pub fn put(self: *VerdictCache, shape: ShapeKey, fingerprint: HardwareFingerprint, verdict: MeasuredVerdict) !void {
        if (!validTiming(verdict.median_us)) return error.InvalidVerdictTiming;
        if (!verdict.candidate.fitsShape(shape)) return error.InvalidVerdictCandidate;
        if (verdict.evidence) |e| if (!e.valid()) return error.InvalidVerdictEvidence;
        const key: CacheKey = .{ .shape = shape, .fingerprint = fingerprint };
        if (self.entries.getPtr(key)) |winner| {
            if (verdict.median_us < winner.median_us) winner.* = verdict;
            return;
        }
        if (self.count() >= max_entries) return error.InvalidCacheCount;
        try self.entries.put(self.allocator, key, verdict);
    }

    /// Return an owned snapshot. Records are sorted in wire order, independent of insertion order.
    pub fn toBytes(self: *const VerdictCache, allocator: std.mem.Allocator) ![]u8 {
        const n = self.count();
        if (n > max_entries) return error.InvalidCacheCount;
        const end = header_size + n * @sizeOf(Record);
        const bytes = try allocator.alloc(u8, end + checksum_size);
        bytes[0..4].* = magic.*;
        std.mem.writeInt(u32, bytes[4..8], format_version, .little);
        std.mem.writeInt(u32, bytes[8..12], @intCast(n), .little);
        const records = std.mem.bytesAsSlice(Record, bytes[header_size..end]);
        var it = self.entries.iterator();
        for (records) |*record| {
            const entry = it.next().?;
            record.* = encodeRecord(entry.key_ptr.*, entry.value_ptr.*);
        }
        std.mem.sortUnstable(Record, records, {}, recordLessThan);
        writeChecksum(bytes);
        return bytes;
    }

    /// Replace the cache only after the entire buffer is validated and decoded.
    /// Rejects duplicate keys, trailing bytes, unknown codes and invalid verdicts.
    pub fn fromBytes(self: *VerdictCache, bytes: []const u8) !void {
        if (bytes.len < header_size + checksum_size) return error.InvalidCacheLength;
        if (!std.mem.eql(u8, bytes[0..4], magic)) return error.InvalidCacheMagic;
        const stride: usize = switch (std.mem.readInt(u32, bytes[4..8], .little)) {
            1 => evidence_offset,
            format_version => @sizeOf(Record),
            else => return error.UnsupportedCacheVersion,
        };
        const n = std.mem.readInt(u32, bytes[8..12], .little);
        if (n > max_entries) return error.InvalidCacheCount;
        const end = header_size + @as(usize, n) * stride;
        if (bytes.len != end + checksum_size) return error.InvalidCacheLength;
        if (std.mem.readInt(u32, bytes[end..][0..checksum_size], .little) != std.hash.Crc32.hash(bytes[0..end]))
            return error.CorruptCacheChecksum;

        var next = VerdictCache.init(self.allocator);
        defer next.deinit();
        for (0..n) |i| {
            const decoded = decodeRecord(bytes[header_size + i * stride ..][0..stride]) orelse return error.InvalidCacheRecord;
            const slot = try next.entries.getOrPut(next.allocator, decoded.key);
            if (slot.found_existing) return error.InvalidCacheRecord;
            slot.value_ptr.* = decoded.verdict;
        }
        std.mem.swap(@TypeOf(self.entries), &self.entries, &next.entries);
    }
};

fn validTiming(median_us: f64) bool {
    return std.math.isFinite(median_us) and median_us > 0;
}

fn encodeFingerprint(fingerprint: HardwareFingerprint) [fingerprint_size]u8 {
    var bytes: [fingerprint_size]u8 = undefined;
    // Snapshot v1 uses the capability layer's numeric backend discriminants;
    // additions may append codes but must not renumber existing ones.
    bytes[0] = @backingInt(fingerprint.backend);
    std.mem.writeInt(u32, bytes[1..5], fingerprint.device_index, .little);
    std.mem.writeInt(u64, bytes[5..13], fingerprint.arch_hash, .little);
    std.mem.writeInt(u64, bytes[13..21], fingerprint.driver_hash, .little);
    std.mem.writeInt(u64, bytes[21..29], fingerprint.compiler_hash, .little);
    return bytes;
}

fn decodeFingerprint(bytes: *const [fingerprint_size]u8) ?HardwareFingerprint {
    return .{
        .backend = std.enums.fromInt(caps.BackendKind, bytes[0]) orelse return null,
        .device_index = std.mem.readInt(u32, bytes[1..5], .little),
        .arch_hash = std.mem.readInt(u64, bytes[5..13], .little),
        .driver_hash = std.mem.readInt(u64, bytes[13..21], .little),
        .compiler_hash = std.mem.readInt(u64, bytes[21..29], .little),
    };
}

fn encodeRecord(key: CacheKey, verdict: MeasuredVerdict) Record {
    var record: Record = undefined;
    record[0..fingerprint_offset].* = key.shape.toBytes();
    record[fingerprint_offset..candidate_offset].* = encodeFingerprint(key.fingerprint);
    record[candidate_offset..timing_offset].* = verdict.candidate.toBytes();
    std.mem.writeInt(u64, record[timing_offset..evidence_offset], @bitCast(verdict.median_us), .little);
    record[evidence_offset..].* = @splat(0);
    if (verdict.evidence) |e| {
        record[evidence_offset] = if (e.bit_exact) 2 else 1;
        std.mem.writeInt(u64, record[evidence_offset + 1 ..], @bitCast(e.max_abs), .little);
    }
    return record;
}

fn decodeRecord(record: []const u8) ?struct { key: CacheKey, verdict: MeasuredVerdict } {
    const shape = ShapeKey.fromBytes(record[0..fingerprint_offset]) orelse return null;
    const fingerprint = decodeFingerprint(record[fingerprint_offset..candidate_offset]) orelse return null;
    const candidate = ScheduleCandidate.fromBytes(record[candidate_offset..timing_offset]) orelse return null;
    const median_us: f64 = @bitCast(std.mem.readInt(u64, record[timing_offset..evidence_offset][0..8], .little));
    if (!validTiming(median_us) or !candidate.fitsShape(shape)) return null;
    const evidence: ?Evidence = if (record.len == evidence_offset) null else blk: {
        const payload = std.mem.readInt(u64, record[evidence_offset + 1 ..][0..8], .little);
        switch (record[evidence_offset]) {
            0 => if (payload == 0) break :blk null else return null,
            1, 2 => |tag| {
                const e: Evidence = .{ .max_abs = @bitCast(payload), .bit_exact = tag == 2 };
                if (!e.valid()) return null;
                break :blk e;
            },
            else => return null,
        }
    };
    return .{
        .key = .{ .shape = shape, .fingerprint = fingerprint },
        .verdict = .{ .candidate = candidate, .median_us = median_us, .evidence = evidence },
    };
}

fn recordLessThan(_: void, a: Record, b: Record) bool {
    return std.mem.order(u8, &a, &b) == .lt;
}

fn writeChecksum(bytes: []u8) void {
    const end = bytes.len - checksum_size;
    std.mem.writeInt(u32, bytes[end..][0..checksum_size], std.hash.Crc32.hash(bytes[0..end]), .little);
}

/// Caller-driven idle tuner. No threads, allocations, clocks or GPU calls.
/// Serialize access to this state and the cache (as with VerdictCache.put).
/// A request is issued only when the caller says the device is idle; complete
/// all work for that request before submitting its timing. Calling next(false)
/// invalidates an in-flight request and restarts the quartet on the next idle
/// window. Pending jobs use caller-owned queue storage for the refiner's life.
pub const IdleRefiner = struct {
    pub const Job = struct {
        shape: ShapeKey,
        fingerprint: HardwareFingerprint,
        candidate: ScheduleCandidate,
        policy: VerificationPolicy = .fast_approx,
        heat: u64 = 1,

        fn same(a: Job, b: Job) bool {
            return a.shape.eql(b.shape) and std.meta.eql(a.fingerprint, b.fingerprint) and std.meta.eql(a.candidate, b.candidate);
        }

        fn merge(self: *Job, other: Job) void {
            self.heat +|= other.heat;
            if (other.policy == .strict_0ulp) self.policy = .strict_0ulp;
        }
    };

    pub const Arm = enum { baseline, challenger };
    const order = [4]Arm{ .baseline, .challenger, .challenger, .baseline };
    pub const Request = struct {
        ticket: u64,
        arm: Arm,
        shape: ShapeKey,
        fingerprint: HardwareFingerprint,
        candidate: ScheduleCandidate,
    };
    pub const Outcome = enum { pending, stale, invalid_sample, verification_failed, noisy, not_faster, promoted };

    const Series = struct {
        job: Job,
        baseline: MeasuredVerdict,
        samples: [4]f64 = undefined,
        times: [4]u64 = undefined,
        clocked: bool = false,
        completed: usize = 0,
        evidence: Evidence = .{ .max_abs = 0, .bit_exact = true },
    };

    queue: []Job,
    pending: usize = 0,
    active: ?Series = null,
    in_flight: ?u64 = null,
    ticket: u64 = 0,

    pub const min_fractional_gain: f64 = 0.02;
    pub const max_residual_fraction: f64 = 0.03;

    pub fn init(queue: []Job) IdleRefiner {
        return .{ .queue = queue };
    }

    /// Most frequently observed classes run first; equal heat is FIFO.
    /// Duplicate observations merge without consuming another queue slot.
    pub fn enqueue(self: *IdleRefiner, job: Job) error{ InvalidJob, QueueFull }!void {
        if (job.heat == 0 or !job.candidate.fitsShape(job.shape)) return error.InvalidJob;
        if (self.active) |*series| if (series.job.same(job)) {
            series.job.merge(job);
            return;
        };
        for (self.queue[0..self.pending]) |*waiting| if (waiting.same(job)) {
            waiting.merge(job);
            return;
        };
        if (self.pending == self.queue.len) return error.QueueFull;
        self.queue[self.pending] = job;
        self.pending += 1;
    }

    pub fn next(self: *IdleRefiner, cache: *const VerdictCache, idle: bool) ?Request {
        if (!idle) {
            self.in_flight = null;
            if (self.active) |*series| {
                series.completed = 0;
                series.evidence = .{ .max_abs = 0, .bit_exact = true };
            }
            return null;
        }
        if (self.in_flight != null) return null;
        while (self.active == null and self.pending != 0) {
            var hottest: usize = 0;
            for (self.queue[0..self.pending], 0..) |job, i| {
                if (job.heat > self.queue[hottest].heat) hottest = i;
            }
            const job = self.queue[hottest];
            self.pending -= 1;
            std.mem.copyForwards(Job, self.queue[hottest..self.pending], self.queue[hottest + 1 .. self.pending + 1]);
            const baseline = cache.get(job.shape, job.fingerprint) orelse continue;
            if (std.meta.eql(job.candidate, baseline.candidate)) continue;
            self.active = .{ .job = job, .baseline = baseline };
        }
        const series = if (self.active) |*s| s else return null;
        const arm = order[series.completed];
        self.ticket +%= 1;
        self.in_flight = self.ticket;
        return .{
            .ticket = self.ticket,
            .arm = arm,
            .shape = series.job.shape,
            .fingerprint = series.job.fingerprint,
            .candidate = if (arm == .baseline) series.baseline.candidate else series.job.candidate,
        };
    }

    /// Report a timing for an evenly spaced run. B samples must carry
    /// evidence against a trusted output, not the potentially approximate
    /// baseline. A failed sample drops the job.
    pub fn record(self: *IdleRefiner, cache: *VerdictCache, ticket: u64, us: f64, evidence: ?Evidence) Outcome {
        return self.recordAt(cache, ticket, us, null, evidence);
    }

    /// Report a timing at the measured run's midpoint, in caller-defined
    /// monotonic ticks. Use this for all four readings if runs are not evenly
    /// spaced. Only relative ticks are used, so an arbitrary epoch is fine.
    pub fn recordTimed(self: *IdleRefiner, cache: *VerdictCache, ticket: u64, us: f64, midpoint_ticks: u64, evidence: ?Evidence) Outcome {
        return self.recordAt(cache, ticket, us, midpoint_ticks, evidence);
    }

    fn recordAt(self: *IdleRefiner, cache: *VerdictCache, ticket: u64, us: f64, midpoint: ?u64, evidence: ?Evidence) Outcome {
        if (self.in_flight != ticket) return .stale;
        self.in_flight = null;
        const series = &self.active.?;
        const i = series.completed;
        const timed = midpoint != null;
        const at: u64 = midpoint orelse @intCast(i);
        if (!validTiming(us) or (i != 0 and (timed != series.clocked or at <= series.times[i - 1]))) {
            self.active = null;
            return .invalid_sample;
        }
        if (order[series.completed] == .challenger) {
            const e: Evidence = evidence orelse .{ .max_abs = std.math.inf(f64), .bit_exact = false };
            if (!series.job.policy.accepts(e)) {
                self.active = null;
                return .verification_failed;
            }
            series.evidence.max_abs = @max(series.evidence.max_abs, e.max_abs);
            series.evidence.bit_exact = series.evidence.bit_exact and e.bit_exact;
        }
        series.samples[i] = us;
        series.times[i] = at;
        series.clocked = timed;
        series.completed += 1;
        if (series.completed != order.len) return .pending;
        const finished = series.*;
        self.active = null;
        if (!finished.job.policy.accepts(finished.evidence)) return .verification_failed;
        const a0, const b0, const b1, const a1 = finished.samples;
        const t0, const t1, const t2, const t3 = finished.times;
        const span: f64 = @floatFromInt(t3 - t0);
        // Interpolate A at the B timestamps. This cancels additive linear
        // drift, including uneven spacing if the caller supplied timestamps.
        const a_at_b0 = a0 + (a1 - a0) * (@as(f64, @floatFromInt(t1 - t0)) / span);
        const a_at_b1 = a0 + (a1 - a0) * (@as(f64, @floatFromInt(t2 - t0)) / span);
        const a = a_at_b0 * 0.5 + a_at_b1 * 0.5;
        const b = b0 * 0.5 + b1 * 0.5;
        // Reject inconsistency between the two drift-corrected comparisons.
        if (!validTiming(a) or @abs((a_at_b0 - b0) - (a_at_b1 - b1)) > a * max_residual_fraction) return .noisy;
        if (b >= a * (1 - min_fractional_gain) or !validTiming(b)) return .not_faster;
        const key: CacheKey = .{ .shape = finished.job.shape, .fingerprint = finished.job.fingerprint };
        const slot = cache.entries.getPtr(key) orelse return .stale;
        if (!std.meta.eql(slot.*, finished.baseline)) return .stale;
        // Replace the whole verdict in one serialized transaction. Fresh A
        // timings, not a historical median from different conditions, are
        // the comparison baseline. An intervening winner is never clobbered.
        slot.* = .{ .candidate = finished.job.candidate, .median_us = b, .evidence = finished.evidence };
        return .promoted;
    }
};

pub const TuningBudget = struct {
    remaining_ms: u64,
    last_ms: u64,

    pub const default_ms: u64 = 60_000;
    pub const max_ms: u64 = 120_000;
    pub const class_floor_ms: u64 = 100;

    /// Use timestamps from the same monotonic time source, expressed in milliseconds.
    /// A zero budget disables tuning. Backward samples never refund elapsed time.
    pub fn start(now_ms: u64, budget_ms: u64) TuningBudget {
        return .{ .remaining_ms = @min(budget_ms, max_ms), .last_ms = now_ms };
    }

    pub fn remainingMs(self: *TuningBudget, now_ms: u64) u64 {
        if (now_ms > self.last_ms) {
            self.remaining_ms -|= now_ms - self.last_ms;
            self.last_ms = now_ms;
        }
        return self.remaining_ms;
    }

    pub fn exhausted(self: *TuningBudget, now_ms: u64) bool {
        return self.remainingMs(now_ms) == 0;
    }

    /// Advisory time limit for the current cache miss. The count includes the
    /// current class. Reserve an affordable minimum for each other class.
    /// This does not consume time; the next timestamp accounts for actual work.
    pub fn allocatePerClassMs(self: *TuningBudget, now_ms: u64, unseen_classes_left: u64, class_weight_share: f64) u64 {
        const remaining = self.remainingMs(now_ms);
        if (unseen_classes_left == 0 or remaining == 0) return 0;
        if (unseen_classes_left == 1) return remaining;
        const floor = @min(class_floor_ms, remaining / unseen_classes_left);
        const available = remaining - floor * (unseen_classes_left - 1);
        const weight = if (std.math.isFinite(class_weight_share)) std.math.clamp(class_weight_share, 0, 1) else 0;
        const weighted: u64 = @intFromFloat(@as(f64, @floatFromInt(remaining)) * weight);
        return @min(available, @max(@max(1, floor), weighted));
    }
};

const testing = std.testing;
const example_shape: ShapeKey = .{ .template = .matmul_tiled, .m = 32, .n = 64, .k = 128 };
const example_fingerprint: HardwareFingerprint = .{
    .backend = .cpu,
    .device_index = 0x0102_0304,
    .arch_hash = 0x0506_0708_090a_0b0c,
    .driver_hash = 2,
    .compiler_hash = 3,
};
const example_verdict: MeasuredVerdict = .{
    .candidate = .{ .template = .matmul_tiled, .tile_m = 8, .tile_n = 5, .tile_k = 7, .staging = .shared },
    .median_us = 16.25,
};

test "round trip separates full shape and fingerprint keys, and has canonical snapshot order" {
    var a = VerdictCache.init(testing.allocator);
    defer a.deinit();
    var b = VerdictCache.init(testing.allocator);
    defer b.deinit();
    var other_fingerprint = example_fingerprint;
    other_fingerprint.driver_hash += 1;
    var other_shape = example_shape;
    other_shape.epilogue_hash = 1;
    var other_verdict = example_verdict;
    other_verdict.median_us = 50;
    try a.put(example_shape, example_fingerprint, example_verdict);
    try a.put(example_shape, other_fingerprint, other_verdict);
    try a.put(other_shape, example_fingerprint, other_verdict);
    try b.put(other_shape, example_fingerprint, other_verdict);
    try b.put(example_shape, other_fingerprint, other_verdict);
    try b.put(example_shape, example_fingerprint, example_verdict);
    const bytes = try a.toBytes(testing.allocator);
    defer testing.allocator.free(bytes);
    const reordered = try b.toBytes(testing.allocator);
    defer testing.allocator.free(reordered);
    try testing.expectEqualSlices(u8, bytes, reordered);
    try testing.expectEqualSlices(u8, "ZVCH\x02\x00\x00\x00\x03\x00\x00\x00", bytes[0..header_size]);
    try testing.expectEqualSlices(u8, &.{ 0, 4, 3, 2, 1, 0x0c, 0x0b, 0x0a, 9, 8, 7, 6, 5 }, bytes[header_size + fingerprint_offset ..][0..13]);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0, 0x40, 0x30, 0x40 }, bytes[header_size + timing_offset ..][0..8]);

    var loaded = VerdictCache.init(testing.allocator);
    defer loaded.deinit();
    try loaded.fromBytes(bytes);
    try testing.expectEqual(@as(usize, 3), loaded.count());
    try testing.expectEqualDeep(example_verdict, loaded.get(example_shape, example_fingerprint).?);
    try testing.expectEqualDeep(other_verdict, loaded.get(example_shape, other_fingerprint).?);
    try testing.expectEqualDeep(other_verdict, loaded.get(other_shape, example_fingerprint).?);
    try testing.expect(loaded.get(other_shape, other_fingerprint) == null);
}

test "v1 snapshots load as unverified, and v2 rejects malformed verification tags" {
    var cache = VerdictCache.init(testing.allocator);
    defer cache.deinit();
    const record = encodeRecord(.{ .shape = example_shape, .fingerprint = example_fingerprint }, example_verdict);
    var legacy: [header_size + evidence_offset + checksum_size]u8 = undefined;
    legacy[0..header_size].* = "ZVCH\x01\x00\x00\x00\x01\x00\x00\x00".*;
    legacy[header_size..][0..evidence_offset].* = record[0..evidence_offset].*;
    writeChecksum(&legacy);
    try cache.fromBytes(&legacy);
    try testing.expectEqualDeep(example_verdict, cache.get(example_shape, example_fingerprint).?);
    try testing.expect(cache.getVerified(example_shape, example_fingerprint, .fast_approx) == null);
    const v2 = try cache.toBytes(testing.allocator);
    defer testing.allocator.free(v2);
    v2[header_size + evidence_offset] = 3;
    writeChecksum(v2);
    try testing.expectError(error.InvalidCacheRecord, cache.fromBytes(v2));
    try testing.expectEqualDeep(example_verdict, cache.get(example_shape, example_fingerprint).?);
}

test "only faster valid measurements replace winners" {
    var cache = VerdictCache.init(testing.allocator);
    defer cache.deinit();
    try cache.put(example_shape, example_fingerprint, example_verdict);
    var challenger = example_verdict;
    challenger.candidate.tile_n += 1;
    try cache.put(example_shape, example_fingerprint, challenger);
    challenger.median_us += 1;
    try cache.put(example_shape, example_fingerprint, challenger);
    try testing.expectEqualDeep(example_verdict, cache.get(example_shape, example_fingerprint).?);
    challenger.median_us -= 2;
    try cache.put(example_shape, example_fingerprint, challenger);
    try testing.expectEqualDeep(challenger, cache.get(example_shape, example_fingerprint).?);
    var bad = challenger;
    for ([_]f64{ 0, -0.0, -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |timing| {
        bad.median_us = timing;
        try testing.expectError(error.InvalidVerdictTiming, cache.put(example_shape, example_fingerprint, bad));
    }
    bad = challenger;
    bad.candidate.template = .reduce_warp;
    try testing.expectError(error.InvalidVerdictCandidate, cache.put(example_shape, example_fingerprint, bad));
    try testing.expectEqualDeep(challenger, cache.get(example_shape, example_fingerprint).?);
}

test "invalid snapshots are transactional, including checksum-valid malformed records" {
    var cache = VerdictCache.init(testing.allocator);
    defer cache.deinit();
    try cache.put(example_shape, example_fingerprint, example_verdict);
    const bytes = try cache.toBytes(testing.allocator);
    defer testing.allocator.free(bytes);
    var changed: [header_size + @sizeOf(Record) + checksum_size + 1]u8 = undefined;
    try testing.expectError(error.InvalidCacheLength, cache.fromBytes(bytes[0 .. header_size - 1]));
    try testing.expectError(error.InvalidCacheLength, cache.fromBytes(bytes[0 .. bytes.len - 1]));
    @memcpy(changed[0..bytes.len], bytes);
    changed[bytes.len] = 0;
    try testing.expectError(error.InvalidCacheLength, cache.fromBytes(&changed));
    changed[0] ^= 1;
    try testing.expectError(error.InvalidCacheMagic, cache.fromBytes(changed[0..bytes.len]));
    changed[0] ^= 1;
    changed[4] ^= 1;
    try testing.expectError(error.UnsupportedCacheVersion, cache.fromBytes(changed[0..bytes.len]));
    @memcpy(changed[0..bytes.len], bytes);
    std.mem.writeInt(u32, changed[8..12], max_entries + 1, .little);
    try testing.expectError(error.InvalidCacheCount, cache.fromBytes(changed[0..bytes.len]));
    @memcpy(changed[0..bytes.len], bytes);
    changed[header_size] = 0xff;
    try testing.expectError(error.CorruptCacheChecksum, cache.fromBytes(changed[0..bytes.len]));
    for ([_]usize{ 0, 1, fingerprint_offset, candidate_offset, candidate_offset + 1 }) |offset| {
        @memcpy(changed[0..bytes.len], bytes);
        changed[header_size + offset] = 0xff;
        writeChecksum(changed[0..bytes.len]);
        try testing.expectError(error.InvalidCacheRecord, cache.fromBytes(changed[0..bytes.len]));
    }
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |timing| {
        @memcpy(changed[0..bytes.len], bytes);
        std.mem.writeInt(u64, changed[header_size + timing_offset ..][0..8], @bitCast(timing), .little);
        writeChecksum(changed[0..bytes.len]);
        try testing.expectError(error.InvalidCacheRecord, cache.fromBytes(changed[0..bytes.len]));
    }
    var duplicate: [header_size + 2 * @sizeOf(Record) + checksum_size]u8 = undefined;
    duplicate[0..header_size].* = bytes[0..header_size].*;
    std.mem.writeInt(u32, duplicate[8..12], 2, .little);
    const record = bytes[header_size..][0..@sizeOf(Record)];
    duplicate[header_size..][0..@sizeOf(Record)].* = record.*;
    duplicate[header_size + @sizeOf(Record) ..][0..@sizeOf(Record)].* = record.*;
    std.mem.writeInt(u64, duplicate[header_size + @sizeOf(Record) + timing_offset ..][0..8], @bitCast(@as(f64, 42)), .little);
    writeChecksum(&duplicate);
    try testing.expectError(error.InvalidCacheRecord, cache.fromBytes(&duplicate));
    try testing.expectEqual(@as(usize, 1), cache.count());
    try testing.expectEqualDeep(example_verdict, cache.get(example_shape, example_fingerprint).?);

    var empty = VerdictCache.init(testing.allocator);
    defer empty.deinit();
    const empty_bytes = try empty.toBytes(testing.allocator);
    defer testing.allocator.free(empty_bytes);
    try cache.fromBytes(empty_bytes);
    try testing.expectEqual(@as(usize, 0), cache.count());
}

test "a measured finalist survives a snapshot even when it was not ranked first" {
    const u32_value = caps.Tracked(u32).init;
    const flag = caps.Tracked(bool).init;
    const roof = caps.Tracked(f64).init;
    const device: caps.DeviceCaps = .{
        .fingerprint = example_fingerprint,
        .compute_units = u32_value(7, .queried),
        .warp_size = u32_value(3, .queried),
        .max_workgroup_threads = u32_value(27, .pinned),
        .shared_mem_bytes = u32_value(807, .queried),
        .vram_bytes = caps.Tracked(u64).init(0, .queried),
        .unified_memory = flag(true, .queried),
        .supports_fp16 = flag(false, .queried),
        .supports_bf16 = flag(false, .queried),
        .supports_int_dot4 = flag(false, .queried),
        .supports_hw_fp8 = flag(false, .queried),
        .supports_hw_fp4 = flag(false, .queried),
        .supports_subgroups = flag(true, .queried),
        .supports_external_mem_p2p = flag(false, .queried),
        .dram_bw_gbs = roof(19, .measured),
        .l2_bw_gbs = roof(0, .measured),
        .shared_bw_gbs = roof(0, .measured),
        .launch_overhead_us = roof(0.75, .measured),
        .graph_launch_overhead_us = roof(0, .measured),
        .fp16_tflops = roof(0, .measured),
    };
    const finalists = try schedule.generate(testing.allocator, &device, example_shape, 3);
    defer testing.allocator.free(finalists);
    try testing.expectEqual(@as(usize, 3), finalists.len);
    var cold = VerdictCache.init(testing.allocator);
    defer cold.deinit();
    try testing.expect(cold.get(example_shape, device.fingerprint) == null);
    try cold.put(example_shape, device.fingerprint, .{ .candidate = finalists[0].candidate, .median_us = 15 });
    const measured: MeasuredVerdict = .{ .candidate = finalists[2].candidate, .median_us = 12 };
    try cold.put(example_shape, device.fingerprint, measured);
    const bytes = try cold.toBytes(testing.allocator);
    defer testing.allocator.free(bytes);
    var warm = VerdictCache.init(testing.allocator);
    defer warm.deinit();
    try warm.fromBytes(bytes);
    const loaded = warm.get(example_shape, device.fingerprint).?;
    try testing.expectEqualDeep(measured, loaded);
    try testing.expectEqualDeep(finalists[2].estimate, try schedule.estimate(&device, example_shape, loaded.candidate));
    var changed = device.fingerprint;
    changed.compiler_hash += 1;
    try testing.expect(warm.get(example_shape, changed) == null);
}

test "cold tuning budget clamps, expires and never refunds elapsed time" {
    var capped = TuningBudget.start(1000, std.math.maxInt(u64));
    try testing.expectEqual(TuningBudget.max_ms, capped.remainingMs(1000));
    try testing.expectEqual(TuningBudget.max_ms - 1500, capped.remainingMs(2500));
    try testing.expectEqual(TuningBudget.max_ms - 1500, capped.remainingMs(510));
    try testing.expectEqual(TuningBudget.max_ms - 1600, capped.remainingMs(2600));
    try testing.expect(capped.exhausted(std.math.maxInt(u64)));
    try testing.expect(capped.exhausted(0));
    var disabled = TuningBudget.start(0, 0);
    try testing.expect(disabled.exhausted(0));
    try testing.expectEqual(@as(u64, 0), disabled.allocatePerClassMs(1, 5, 0.5));
}

test "class advice is bounded by the budget and reserves an affordable floor" {
    var budget = TuningBudget.start(42, 1200);
    try testing.expectEqual(@as(u64, 0), budget.allocatePerClassMs(42, 0, 0.5));
    try testing.expectEqual(@as(u64, 1200), budget.allocatePerClassMs(42, 1, -3));
    try testing.expectEqual(@as(u64, 600), budget.allocatePerClassMs(42, 4, 0.5));
    try testing.expectEqual(@as(u64, 900), budget.allocatePerClassMs(42, 4, 2));
    try testing.expectEqual(@as(u64, 100), budget.allocatePerClassMs(42, 4, std.math.nan(f64)));
    try testing.expectEqual(@as(u64, 25), budget.allocatePerClassMs(1142, 4, 1));
    try testing.expectEqual(@as(u64, 1), budget.allocatePerClassMs(1240, std.math.maxInt(u64), 0));
    try testing.expectEqual(@as(u64, 0), budget.allocatePerClassMs(1242, 1, 1));
}
