//! Live btop-style terminal dashboard and crisp timestamped plain/JSON logger
//! for `zord-engine serve`, built on `libjarv`'s Apache-2.0 `term` module.
const std = @import("std");
const builtin = @import("builtin");
const term = @import("jarv_term");
const sampling = @import("sampling.zig");
const api = @import("http_api.zig");
const Writer = std.Io.Writer;

pub const LogFormat = enum { auto, tui, plain, json };

pub const LiveStage = enum(u8) {
    idle = 0,
    vision = 1,
    prefill = 2,
    decode = 3,
};

/// Lock-free atomic telemetry updated on the inference thread (~1 ns/update)
/// and sampled every ~200 ms by the live TUI monitor.
pub const LiveTelemetry = struct {
    stage: std.atomic.Value(u8) = .init(@intFromEnum(LiveStage.idle)),
    active_requests: std.atomic.Value(u32) = .init(0),
    vision_done: std.atomic.Value(u32) = .init(0),
    vision_total: std.atomic.Value(u32) = .init(0),
    prompt_tokens: std.atomic.Value(usize) = .init(0),
    prefix_matched: std.atomic.Value(usize) = .init(0),
    prefill_done: std.atomic.Value(usize) = .init(0),
    prefill_total: std.atomic.Value(usize) = .init(0),
    generated_tokens: std.atomic.Value(usize) = .init(0),
    requested_max_tokens: std.atomic.Value(usize) = .init(0),
    spec_accepted: std.atomic.Value(usize) = .init(0),
    spec_proposed: std.atomic.Value(usize) = .init(0),
    in_think: std.atomic.Value(bool) = .init(false),
    think_tokens: std.atomic.Value(usize) = .init(0),
    loop_broken: std.atomic.Value(bool) = .init(false),
    stage_start_ms: std.atomic.Value(i64) = .init(0),

    pub const Snapshot = struct {
        stage: LiveStage,
        active_requests: u32,
        vision_done: u32,
        vision_total: u32,
        prompt_tokens: usize,
        prefix_matched: usize,
        prefill_done: usize,
        prefill_total: usize,
        generated_tokens: usize,
        requested_max_tokens: usize,
        spec_accepted: usize,
        spec_proposed: usize,
        in_think: bool,
        think_tokens: usize,
        loop_broken: bool,
        stage_elapsed_s: f64,
    };

    pub fn beginVision(self: *LiveTelemetry, total: usize) void {
        self.vision_done.store(0, .monotonic);
        self.vision_total.store(@intCast(@min(total, std.math.maxInt(u32))), .monotonic);
        self.stage_start_ms.store(nowMs(), .monotonic);
        self.stage.store(@intFromEnum(LiveStage.vision), .release);
    }

    pub fn endVision(self: *LiveTelemetry, total: usize) void {
        self.vision_done.store(@intCast(@min(total, std.math.maxInt(u32))), .monotonic);
    }

    pub fn beginPrefill(self: *LiveTelemetry, prompt_tokens: usize, prefix_matched: usize, max_tokens: usize) void {
        self.prompt_tokens.store(prompt_tokens, .monotonic);
        self.prefix_matched.store(prefix_matched, .monotonic);
        self.prefill_done.store(0, .monotonic);
        self.prefill_total.store(prompt_tokens -| prefix_matched, .monotonic);
        self.generated_tokens.store(0, .monotonic);
        self.requested_max_tokens.store(max_tokens, .monotonic);
        self.spec_accepted.store(0, .monotonic);
        self.spec_proposed.store(0, .monotonic);
        self.think_tokens.store(0, .monotonic);
        self.in_think.store(false, .monotonic);
        self.loop_broken.store(false, .monotonic);
        self.stage_start_ms.store(nowMs(), .monotonic);
        self.stage.store(@intFromEnum(LiveStage.prefill), .release);
    }

    pub fn addPrefill(self: *LiveTelemetry, tokens: usize) void {
        _ = self.prefill_done.fetchAdd(tokens, .monotonic);
    }

    pub fn beginDecode(self: *LiveTelemetry, in_think: bool) void {
        self.in_think.store(in_think, .monotonic);
        self.stage_start_ms.store(nowMs(), .monotonic);
        self.stage.store(@intFromEnum(LiveStage.decode), .release);
    }

    pub fn recordToken(self: *LiveTelemetry, in_think: bool, loop_broken: bool) void {
        _ = self.generated_tokens.fetchAdd(1, .monotonic);
        self.in_think.store(in_think, .monotonic);
        if (in_think) _ = self.think_tokens.fetchAdd(1, .monotonic);
        if (loop_broken) self.loop_broken.store(true, .monotonic);
    }

    pub fn recordSpec(self: *LiveTelemetry, accepted: usize, proposed: usize) void {
        _ = self.spec_accepted.fetchAdd(accepted, .monotonic);
        _ = self.spec_proposed.fetchAdd(proposed, .monotonic);
    }

    pub fn finishRequest(self: *LiveTelemetry) void {
        const prev = self.active_requests.fetchSub(1, .acq_rel);
        if (prev <= 1) {
            self.stage.store(@intFromEnum(LiveStage.idle), .release);
        }
    }

    pub fn snapshot(self: *const LiveTelemetry) Snapshot {
        const start = self.stage_start_ms.load(.monotonic);
        const now = nowMs();
        const elapsed_ms: f64 = if (start > 0 and now >= start) @floatFromInt(now - start) else 0.0;
        return .{
            .stage = @enumFromInt(self.stage.load(.acquire)),
            .active_requests = self.active_requests.load(.acquire),
            .vision_done = self.vision_done.load(.monotonic),
            .vision_total = self.vision_total.load(.monotonic),
            .prompt_tokens = self.prompt_tokens.load(.monotonic),
            .prefix_matched = self.prefix_matched.load(.monotonic),
            .prefill_done = self.prefill_done.load(.monotonic),
            .prefill_total = self.prefill_total.load(.monotonic),
            .generated_tokens = self.generated_tokens.load(.monotonic),
            .requested_max_tokens = self.requested_max_tokens.load(.monotonic),
            .spec_accepted = self.spec_accepted.load(.monotonic),
            .spec_proposed = self.spec_proposed.load(.monotonic),
            .in_think = self.in_think.load(.monotonic),
            .think_tokens = self.think_tokens.load(.monotonic),
            .loop_broken = self.loop_broken.load(.monotonic),
            .stage_elapsed_s = elapsed_ms / 1000.0,
        };
    }
};

pub const StartupInfo = struct {
    version: []const u8,
    backend: []const u8,
    model: []const u8,
    model_path: ?[]const u8 = null,
    listening: []const u8,
    max_context: usize = 0,
    max_batch_size: usize = 1,
    prefix_cache_size: usize = 0,
    prefix_cache_mb: usize = 0,
    prefill_chunk: usize = 256,
    workers: usize = 64,
    config_source: []const u8 = "CLI",
    vision_enabled: bool = false,
    lm_head_bits: u8 = 16,
    kv_bits: u8 = 16,
    speculation: []const u8 = "off",
    think_loop_breaker: bool = true,
    default_sampling: ?sampling.Options = null,
};

pub const EventKind = enum {
    ready,
    req,
    done,
    guard,
    cancel,
    err,
    shutdown,

    fn symbol(self: EventKind) []const u8 {
        return switch (self) {
            .ready => "●",
            .req => "+",
            .done => "✓",
            .guard => "⚠",
            .cancel => "-",
            .err => "✖",
            .shutdown => "●",
        };
    }

    fn label(self: EventKind) []const u8 {
        return switch (self) {
            .ready => "READY ",
            .req => "REQ   ",
            .done => "DONE  ",
            .guard => "GUARD ",
            .cancel => "CANCEL",
            .err => "ERR   ",
            .shutdown => "STOP  ",
        };
    }

    fn tone(self: EventKind) term.Color {
        return switch (self) {
            .ready, .done => .green,
            .req => .cyan,
            .guard, .cancel => .yellow,
            .err => .red,
            .shutdown => .gray,
        };
    }
};

pub const EventLine = struct {
    epoch_secs: i64 = 0,
    kind: EventKind = .ready,
    len: usize = 0,
    body: [224]u8 = undefined,

    pub fn text(self: *const EventLine) []const u8 {
        return self.body[0..self.len];
    }

    pub fn writeFormatted(self: *const EventLine, writer: *Writer, color: bool) Writer.Error!void {
        if (color) try writer.writeAll(term.ansiCode(.gray));
        try writer.writeByte('[');
        try term.writeClock(writer, self.epoch_secs);
        try writer.writeByte(']');
        if (color) try writer.writeAll(term.ansiCode(.reset));
        try writer.writeByte(' ');
        if (color) try writer.writeAll(term.ansiCode(self.kind.tone()));
        try writer.writeAll(self.kind.symbol());
        try writer.writeByte(' ');
        try writer.writeAll(self.kind.label());
        if (color) try writer.writeAll(term.ansiCode(.reset));
        try writer.writeByte(' ');
        try writer.writeAll(self.text());
    }
};

pub const RingHistory = struct {
    const cap = 32;
    data: [cap]f64 = @splat(0.0),
    len: usize = 0,
    head: usize = 0,

    pub fn push(self: *RingHistory, val: f64) void {
        if (!std.math.isFinite(val) or val < 0.0) return;
        self.data[self.head] = val;
        self.head = (self.head + 1) % cap;
        if (self.len < cap) self.len += 1;
    }

    pub fn ordered(self: *const RingHistory, out: *[cap]f64) []const f64 {
        if (self.len == 0) return out[0..0];
        const start = if (self.len < cap) 0 else self.head;
        for (0..self.len) |i| {
            out[i] = self.data[(start + i) % cap];
        }
        return out[0..self.len];
    }

    pub fn latest(self: *const RingHistory) f64 {
        if (self.len == 0) return 0.0;
        return self.data[(self.head + cap - 1) % cap];
    }
};

pub const Totals = struct {
    completed: usize = 0,
    cancelled: usize = 0,
    errors: usize = 0,
    prompt_tokens: u64 = 0,
    prefix_matched_tokens: u64 = 0,
    prefilled_tokens: u64 = 0,
    generated_tokens: u64 = 0,
    visual_hits: u64 = 0,
    visual_misses: u64 = 0,
    spec_accepted: u64 = 0,
    spec_proposed: u64 = 0,
    loop_breaks: u64 = 0,
};

pub fn round2(v: f64) f64 {
    if (!std.math.isFinite(v)) return 0.0;
    return @round(v * 100.0) / 100.0;
}

pub fn round3(v: f64) f64 {
    if (!std.math.isFinite(v)) return 0.0;
    return @round(v * 1000.0) / 1000.0;
}

pub fn resolveFormat(requested: LogFormat) LogFormat {
    const info = term.query();
    return switch (requested) {
        .auto => if (info.is_tty) .tui else .plain,
        .tui => if (info.is_tty) .tui else .plain,
        .plain => .plain,
        .json => .json,
    };
}

pub fn nowSecs() i64 {
    if (builtin.link_libc and builtin.os.tag != .windows) {
        return @intCast(cTime(null));
    }
    return 0;
}

pub fn nowMs() i64 {
    if (builtin.link_libc and builtin.os.tag != .windows) {
        var ts: std.posix.timespec = undefined;
        if (cClockGettime(monotonicClockId(), &ts) == 0) {
            return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
        }
    }
    return nowSecs() * 1000;
}

extern "c" fn time(tloc: ?*std.c.time_t) std.c.time_t;
fn cTime(tloc: ?*std.c.time_t) std.c.time_t {
    return time(tloc);
}

extern "c" fn clock_gettime(clk_id: c_int, tp: *std.posix.timespec) c_int;
fn cClockGettime(clk_id: c_int, tp: *std.posix.timespec) c_int {
    return clock_gettime(clk_id, tp);
}

var g_sigwinch_resized = std.atomic.Value(bool).init(false);

fn onSigwinch(_: std.posix.SIG) callconv(.c) void {
    g_sigwinch_resized.store(true, .release);
}

fn installSigwinch() void {
    if (builtin.os.tag == .windows) return;
    var act: std.posix.Sigaction = .{
        .handler = .{ .handler = onSigwinch },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(std.posix.SIG.WINCH, &act, null);
}

fn monotonicClockId() c_int {
    return if (builtin.os.tag.isDarwin()) 6 else 1; // CLOCK_MONOTONIC
}

pub const Monitor = struct {
    const max_events = 64;

    io: std.Io,
    mode: LogFormat,
    color: bool,
    startup: StartupInfo,
    live: ?*const LiveTelemetry,
    started_ms: i64,
    lock: std.Io.Mutex = .init,
    req_seq: std.atomic.Value(u64) = .init(0),
    paused: std.atomic.Value(bool) = .init(false),
    totals: Totals = .{},
    prefill_tps: RingHistory = .{},
    decode_tps: RingHistory = .{},
    events: [max_events]EventLine = undefined,
    event_count: usize = 0,
    event_head: usize = 0,
    url_storage: [128]u8 = undefined,
    url_len: usize = 0,

    pub fn init(io: std.Io, mode: LogFormat, startup: StartupInfo, live: ?*const LiveTelemetry) Monitor {
        const info = term.query();
        var m: Monitor = .{
            .io = io,
            .mode = mode,
            .color = info.supports_color,
            .startup = startup,
            .live = live,
            .started_ms = nowMs(),
        };
        const n = @min(startup.listening.len, m.url_storage.len);
        @memcpy(m.url_storage[0..n], startup.listening[0..n]);
        m.url_len = n;
        m.startup.listening = m.url_storage[0..n];
        return m;
    }

    pub fn nextRequestId(self: *Monitor) u64 {
        return self.req_seq.fetchAdd(1, .monotonic) + 1;
    }

    pub fn emitStartup(self: *Monitor) void {
        var body_buf: [224]u8 = undefined;
        var bw = Writer.fixed(&body_buf);
        bw.print("{s} · {s} · {s} · ctx=", .{ self.startup.model, self.startup.backend, self.startup.listening }) catch {};
        writeCompactCount(&bw, self.startup.max_context) catch {};
        bw.print(" · batch={d} · prefix={d}", .{ self.startup.max_batch_size, self.startup.prefix_cache_size }) catch {};
        if (self.startup.vision_enabled) bw.writeAll(" · vision") catch {};
        if (!std.mem.eql(u8, self.startup.speculation, "off")) bw.print(" · spec={s}", .{self.startup.speculation}) catch {};
        if (self.startup.lm_head_bits != 16) bw.print(" · lm={d}b", .{self.startup.lm_head_bits}) catch {};
        if (self.startup.kv_bits != 16) bw.print(" · kv={d}b", .{self.startup.kv_bits}) catch {};
        _ = self.pushEvent(.ready, bw.buffered());

        if (self.mode == .plain) {
            self.writePlainStartup();
        }
    }

    fn writePlainStartup(self: *Monitor) void {
        var buf: [1024]u8 = undefined;
        var w = Writer.fixed(&buf);
        const ev = self.latestEvent() orelse return;
        ev.writeFormatted(&w, self.color) catch return;
        w.writeByte('\n') catch return;
        if (self.startup.default_sampling) |s| {
            w.writeAll("                  ") catch {};
            if (self.color) w.writeAll(term.ansiCode(.dim)) catch {};
            w.print("sampling: temp={d:.2} top_p={d:.2} top_k={d}  ({s})", .{
                round2(s.temperature), round2(s.top_p), s.top_k, self.startup.config_source,
            }) catch {};
            if (self.color) w.writeAll(term.ansiCode(.reset)) catch {};
            w.writeByte('\n') catch {};
        }
        writeStderr(w.buffered());
    }

    pub fn recordRequest(self: *Monitor, req_id: u64, method: []const u8, path: []const u8, obs: api.Observation.Start) void {
        var body_buf: [224]u8 = undefined;
        var bw = Writer.fixed(&body_buf);
        bw.print("#{d} {s} {s}  prompt=", .{ req_id, method, path }) catch {};
        writeCommaInt(&bw, obs.inference.prompt_tokens) catch {};
        if (obs.inference.prefix_matched_tokens > 0) {
            const pct: f64 = if (obs.inference.prompt_tokens > 0)
                100.0 * @as(f64, @floatFromInt(obs.inference.prefix_matched_tokens)) / @as(f64, @floatFromInt(obs.inference.prompt_tokens))
            else
                0.0;
            bw.writeAll(" (prefix ") catch {};
            writeCommaInt(&bw, obs.inference.prefix_matched_tokens) catch {};
            bw.print(" · {d:.0}%)", .{pct}) catch {};
        }
        bw.writeAll("  max=") catch {};
        writeCompactCount(&bw, obs.inference.max_tokens) catch {};
        if (obs.stream) bw.writeAll(" · stream") catch {};
        if (obs.tools) bw.writeAll(" · tools") catch {};
        if (obs.thinking) {
            if (obs.reasoning_effort) |eff|
                bw.print(" · think:{s}", .{eff}) catch {}
            else
                bw.writeAll(" · think") catch {};
        }
        const ev = self.pushEvent(.req, bw.buffered());
        if (self.mode == .plain) emitPlainEvent(ev, self.color);
    }

    pub fn recordComplete(
        self: *Monitor,
        req_id: u64,
        method: []const u8,
        path: []const u8,
        obs: api.Observation,
        disconnect: bool,
        err: ?anyerror,
    ) void {
        const status = @backingInt(obs.status);
        const is_cancel = disconnect or (if (err) |e| e == error.Canceled else false);
        const is_err = !is_cancel and (status >= 400 or err != null or obs.failure != null);
        const kind: EventKind = if (is_cancel) .cancel else if (is_err) .err else if (obs.think_loop_broken) .guard else .done;

        self.lock.lockUncancelable(self.io);
        if (is_cancel) {
            self.totals.cancelled += 1;
        } else if (is_err) {
            self.totals.errors += 1;
        } else {
            self.totals.completed += 1;
        }
        self.totals.prompt_tokens += obs.prompt_tokens;
        self.totals.prefix_matched_tokens += obs.prefix_matched_tokens;
        self.totals.prefilled_tokens += obs.prefilled_tokens;
        self.totals.generated_tokens += obs.generated;
        self.totals.visual_hits += obs.visual_cache_hits;
        self.totals.visual_misses += obs.visual_cache_misses;
        self.totals.spec_accepted += obs.spec_accepted;
        self.totals.spec_proposed += obs.spec_proposed;
        if (obs.think_loop_broken) self.totals.loop_breaks += 1;
        if (obs.prefill_tok_per_s > 0.0) self.prefill_tps.push(obs.prefill_tok_per_s);
        if (obs.decode_tps > 0.0) self.decode_tps.push(obs.decode_tps);
        self.lock.unlock(self.io);

        var body_buf: [224]u8 = undefined;
        var bw = Writer.fixed(&body_buf);
        if (req_id > 0) {
            bw.print("#{d} ", .{req_id}) catch {};
        } else {
            bw.print("{s} {s} ", .{ method, path }) catch {};
        }
        if (is_err) {
            const code = obs.failure orelse if (err) |e| @errorName(e) else "error";
            bw.print("HTTP {d} ({s})", .{ status, code }) catch {};
        } else if (is_cancel) {
            bw.print("{s} after ", .{if (disconnect) "client disconnect" else "cancelled"}) catch {};
            writeCommaInt(&bw, obs.generated) catch {};
            bw.writeAll(" tok") catch {};
        } else {
            writeCommaInt(&bw, obs.generated) catch {};
            bw.print(" tok @ {d:.1} tok/s", .{obs.decode_tps}) catch {};
            if (obs.prefill_tok_per_s > 0.0) {
                bw.print(" · pre {d:.0}/s (", .{obs.prefill_tok_per_s}) catch {};
                term.writeDuration(&bw, obs.prefill_elapsed) catch {};
                bw.writeByte(')') catch {};
            }
            if (obs.visual_cache_hits > 0 or obs.visual_cache_misses > 0) {
                bw.print(" · vis {d}h/{d}m", .{ obs.visual_cache_hits, obs.visual_cache_misses }) catch {};
            }
            if (obs.spec_proposed > 0) {
                const acc_pct = 100.0 * @as(f64, @floatFromInt(obs.spec_accepted)) / @as(f64, @floatFromInt(obs.spec_proposed));
                bw.print(" · spec {d:.0}%", .{acc_pct}) catch {};
            }
            if (obs.tool_calls > 0) bw.print(" · tools={d}", .{obs.tool_calls}) catch {};
            if (obs.think_loop_broken) bw.writeAll(" · loop-broken") catch {};
            bw.writeAll(" · ttft ") catch {};
            term.writeDuration(&bw, obs.ttft) catch {};
        }
        const ev = self.pushEvent(kind, bw.buffered());
        if (self.mode == .plain) emitPlainEvent(ev, self.color);
    }

    pub fn emitShutdown(self: *Monitor, completed: usize, cancelled: usize, errors: usize) void {
        var body_buf: [224]u8 = undefined;
        var bw = Writer.fixed(&body_buf);
        bw.print("shutdown · completed={d} cancelled={d} errors={d}", .{ completed, cancelled, errors }) catch {};
        const ev = self.pushEvent(.shutdown, bw.buffered());
        if (self.mode == .plain or self.mode == .tui) {
            emitPlainEvent(ev, self.color);
        }
    }

    pub fn clearEvents(self: *Monitor) void {
        self.lock.lockUncancelable(self.io);
        defer self.lock.unlock(self.io);
        self.event_count = 0;
        self.event_head = 0;
    }

    fn pushEvent(self: *Monitor, kind: EventKind, body: []const u8) EventLine {
        var ev: EventLine = .{
            .epoch_secs = nowSecs(),
            .kind = kind,
            .len = @min(body.len, 224),
        };
        @memcpy(ev.body[0..ev.len], body[0..ev.len]);
        self.lock.lockUncancelable(self.io);
        self.events[self.event_head] = ev;
        self.event_head = (self.event_head + 1) % max_events;
        if (self.event_count < max_events) self.event_count += 1;
        self.lock.unlock(self.io);
        return ev;
    }

    fn latestEvent(self: *Monitor) ?EventLine {
        self.lock.lockUncancelable(self.io);
        defer self.lock.unlock(self.io);
        if (self.event_count == 0) return null;
        return self.events[(self.event_head + max_events - 1) % max_events];
    }

    /// Run the interactive alternate-screen dashboard loop until `stopping` becomes true.
    /// Restores screen, cursor, and raw mode cleanly on exit.
    pub fn runTuiLoop(self: *Monitor, stopping: *std.atomic.Value(bool)) void {
        installSigwinch();
        var out_buf: [16384]u8 = undefined;
        var stdout = std.Io.File.stdout().writerStreaming(self.io, &out_buf);
        var alt = term.AlternateScreen.init(&stdout.interface) catch return;
        defer {
            stdout.interface.writeAll("\x1b[?7h") catch {};
            alt.deinit() catch {};
            stdout.interface.flush() catch {};
        }
        var hidden = term.CursorHidden.init(&stdout.interface) catch return;
        defer {
            hidden.deinit() catch {};
            stdout.interface.flush() catch {};
        }
        var raw = term.RawModeGuard.init();
        defer raw.deinit();
        stdout.interface.flush() catch {};

        var frame_buf: [32768]u8 = undefined;
        var prev_cols: usize = 0;
        var prev_rows: usize = 0;
        while (!stopping.load(.acquire)) {
            const resized_sig = g_sigwinch_resized.swap(false, .acq_rel);
            const info = term.query();
            const cols: usize = if (info.width > 0) info.width else 100;
            const rows: usize = if (info.height > 0) info.height else 28;
            const size_changed = resized_sig or cols != prev_cols or rows != prev_rows;
            if (!self.paused.load(.acquire) or size_changed) {
                prev_cols = cols;
                prev_rows = rows;
                var fw = Writer.fixed(&frame_buf);
                self.renderCurrentFrame(&fw, cols, rows, info.supports_color) catch {};
                // Synchronized paint + disable auto-wrap so painting column `cols` on
                // row `rows` never scrolls; clear entire screen on resize to wipe reflow.
                stdout.interface.writeAll("\x1b[?2026h\x1b[?7l") catch break;
                if (size_changed) stdout.interface.writeAll("\x1b[2J") catch break;
                stdout.interface.writeAll("\x1b[H") catch break;
                var lines = std.mem.splitScalar(u8, fw.buffered(), '\n');
                var row_idx: usize = 0;
                while (lines.next()) |line| : (row_idx += 1) {
                    if (row_idx >= rows) break;
                    if (row_idx > 0) stdout.interface.writeAll("\r\n") catch break;
                    stdout.interface.writeAll(line) catch break;
                    stdout.interface.writeAll("\x1b[K") catch break;
                }
                stdout.interface.writeAll("\x1b[J\x1b[?7h\x1b[?2026l") catch break;
                stdout.interface.flush() catch break;
            }
            if (term.readKeyTimeout(80)) |key| {
                switch (key) {
                    'q', 'Q', 3 => { // q or Ctrl-C
                        stopping.store(true, .release);
                        break;
                    },
                    'p', 'P' => {
                        const prev = self.paused.load(.acquire);
                        self.paused.store(!prev, .release);
                    },
                    'c', 'C' => self.clearEvents(),
                    else => {},
                }
            }
        }
    }

    pub fn renderCurrentFrame(self: *Monitor, writer: *Writer, cols: usize, rows: usize, color: bool) Writer.Error!void {
        const snap: LiveTelemetry.Snapshot = if (self.live) |l| l.snapshot() else .{
            .stage = .idle,
            .active_requests = 0,
            .vision_done = 0,
            .vision_total = 0,
            .prompt_tokens = 0,
            .prefix_matched = 0,
            .prefill_done = 0,
            .prefill_total = 0,
            .generated_tokens = 0,
            .requested_max_tokens = 0,
            .spec_accepted = 0,
            .spec_proposed = 0,
            .in_think = false,
            .think_tokens = 0,
            .loop_broken = false,
            .stage_elapsed_s = 0.0,
        };

        var totals: Totals = undefined;
        var pre_series: [RingHistory.cap]f64 = undefined;
        var dec_series: [RingHistory.cap]f64 = undefined;
        var pre_len: usize = 0;
        var dec_len: usize = 0;
        var ev_copy: [max_events]EventLine = undefined;
        var ev_len: usize = 0;

        self.lock.lockUncancelable(self.io);
        totals = self.totals;
        pre_len = self.prefill_tps.ordered(&pre_series).len;
        dec_len = self.decode_tps.ordered(&dec_series).len;
        ev_len = self.event_count;
        for (0..ev_len) |i| {
            // Newest first (doomswarm order)
            const idx = (self.event_head + max_events - 1 - i) % max_events;
            ev_copy[i] = self.events[idx];
        }
        self.lock.unlock(self.io);

        const now = nowMs();
        const uptime_s: f64 = if (now >= self.started_ms) @as(f64, @floatFromInt(now - self.started_ms)) / 1000.0 else 0.0;
        return renderFrame(
            writer,
            self.startup,
            snap,
            totals,
            pre_series[0..pre_len],
            dec_series[0..dec_len],
            ev_copy[0..ev_len],
            uptime_s,
            cols,
            rows,
            color,
            self.paused.load(.acquire),
        );
    }
};

/// Pure dashboard frame renderer (unit-tested without a live TTY).
/// Responsively adapts to ANY `(cols_in, rows_in)` and strictly emits exact
/// `height` lines of visible width `width` so resizing never clips or wraps.
pub fn renderFrame(
    writer: *Writer,
    info: StartupInfo,
    snap: LiveTelemetry.Snapshot,
    totals: Totals,
    prefill_series: []const f64,
    decode_series: []const f64,
    events: []const EventLine,
    uptime_s: f64,
    cols_in: usize,
    rows_in: usize,
    color: bool,
    paused: bool,
) Writer.Error!void {
    const width = std.math.clamp(cols_in, 20, 240);
    const height = std.math.clamp(rows_in, 6, 120);
    var line_buf: [512]u8 = undefined;
    var title_buf: [160]u8 = undefined;
    var emitted_rows: usize = 0;

    const compact_header = height < 10;
    const header_rows: usize = if (compact_header) 3 else 5;
    const show_active = height >= header_rows + 4 + 1;
    const active_rows: usize = if (show_active) 4 else 0;
    const show_cache = height >= header_rows + active_rows + 3 + 3 + 1;
    const cache_rows: usize = if (show_cache) 3 else 0;
    const fixed_rows = header_rows + active_rows + cache_rows + 1;
    const show_events = height >= fixed_rows + 3;
    const ev_box_rows: usize = if (show_events) height - fixed_rows else 0;

    // 1. Header box (5 rows, or 3 compact rows on very short terminals)
    {
        var tw = Writer.fixed(&title_buf);
        tw.print(" ZORD-ENGINE {s} · {s} ", .{ info.version, info.model }) catch {};
        try term.writeBoxTop(writer, tw.buffered(), width, color);
        try writer.writeByte('\n');
        emitted_rows += 1;

        // Line 1: backend · uptime · url · feature pills
        var lw = Writer.fixed(&line_buf);
        lw.print(" {s} · up ", .{info.backend}) catch {};
        term.writeDuration(&lw, uptime_s) catch {};
        lw.print(" · {s}", .{info.listening}) catch {};
        if (info.vision_enabled) writePill(&lw, "VISION", .cyan, color);
        if (!std.mem.eql(u8, info.speculation, "off")) writePill(&lw, info.speculation, .magenta, color);
        if (info.prefix_cache_size > 0) {
            var pb: [24]u8 = undefined;
            const ptxt = std.fmt.bufPrint(&pb, "PREFIX {d}", .{info.prefix_cache_size}) catch "PREFIX";
            writePill(&lw, ptxt, .blue, color);
        }
        if (info.think_loop_breaker) writePill(&lw, "GUARD", .green, color);
        if (info.lm_head_bits != 16) {
            var lb: [16]u8 = undefined;
            const ltxt = std.fmt.bufPrint(&lb, "LM{d}", .{info.lm_head_bits}) catch "LM";
            writePill(&lw, ltxt, .yellow, color);
        }
        try writeBoxRowEllipsis(writer, lw.buffered(), width, color);
        try writer.writeByte('\n');
        emitted_rows += 1;

        if (!compact_header) {
            // Line 2: Throughput sparklines & totals
            lw = Writer.fixed(&line_buf);
            const last_pre = if (prefill_series.len > 0) prefill_series[prefill_series.len - 1] else 0.0;
            const last_dec = if (decode_series.len > 0) decode_series[decode_series.len - 1] else 0.0;
            lw.print(" Prefill {d:.0} tok/s ", .{last_pre}) catch {};
            if (prefill_series.len > 0) term.writeSparkline(&lw, prefill_series, 10) catch {} else lw.writeAll("··········") catch {};
            lw.print("   Decode {d:.1} tok/s ", .{last_dec}) catch {};
            if (decode_series.len > 0) term.writeSparkline(&lw, decode_series, 10) catch {} else lw.writeAll("··········") catch {};
            lw.print("   Req {d} ok · {d} cancel · {d} err", .{ totals.completed, totals.cancelled, totals.errors }) catch {};
            try writeBoxRowEllipsis(writer, lw.buffered(), width, color);
            try writer.writeByte('\n');
            emitted_rows += 1;

            // Line 3: Config + default sampling
            lw = Writer.fixed(&line_buf);
            if (color) lw.writeAll(term.ansiCode(.dim)) catch {};
            lw.writeAll(" ctx=") catch {};
            writeCompactCount(&lw, info.max_context) catch {};
            lw.print(" · batch={d} · chunk={d} · kv={d}b", .{ info.max_batch_size, info.prefill_chunk, info.kv_bits }) catch {};
            if (info.default_sampling) |s| {
                lw.print(" · temp={d:.2} top_p={d:.2} top_k={d}", .{ round2(s.temperature), round2(s.top_p), s.top_k }) catch {};
            }
            lw.print(" · cfg={s}", .{info.config_source}) catch {};
            if (color) lw.writeAll(term.ansiCode(.reset)) catch {};
            try writeBoxRowEllipsis(writer, lw.buffered(), width, color);
            try writer.writeByte('\n');
            emitted_rows += 1;
        }

        try term.writeBoxBottom(writer, width, color);
        try writer.writeByte('\n');
        emitted_rows += 1;
    }

    // 2. Active Inference box (4 rows)
    if (show_active) {
        var tw = Writer.fixed(&title_buf);
        tw.print(" ACTIVE INFERENCE ({d}/{d} slots) ", .{ snap.active_requests, @max(info.max_batch_size, 1) }) catch {};
        try term.writeBoxTop(writer, tw.buffered(), width, color);
        try writer.writeByte('\n');

        var lw1 = Writer.fixed(&line_buf);
        var line2_buf: [512]u8 = undefined;
        var lw2 = Writer.fixed(&line2_buf);

        switch (snap.stage) {
            .idle => {
                if (color) lw1.writeAll(term.ansiCode(.gray)) catch {};
                lw1.print(" ○ IDLE   waiting for requests on {s}", .{info.listening}) catch {};
                if (color) lw1.writeAll(term.ansiCode(.reset)) catch {};
            },
            .vision => {
                if (color) lw1.writeAll(term.ansiCode(.cyan)) catch {};
                lw1.writeAll(" 👁 VISION  ") catch {};
                if (color) lw1.writeAll(term.ansiCode(.reset)) catch {};
                term.writeMeterBar(&lw1, @floatFromInt(snap.vision_done), @floatFromInt(@max(snap.vision_total, 1)), 16) catch {};
                lw1.print(" {d}/{d} media   elapsed ", .{ snap.vision_done, snap.vision_total }) catch {};
                term.writeDuration(&lw1, snap.stage_elapsed_s) catch {};
            },
            .prefill => {
                const total = @max(snap.prefill_total, 1);
                const done = @min(snap.prefill_done, total);
                const pct = 100.0 * @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(total));
                const tps: f64 = if (snap.stage_elapsed_s > 0.05) @as(f64, @floatFromInt(done)) / snap.stage_elapsed_s else 0.0;
                const eta_s: f64 = if (tps > 1.0 and total > done) @as(f64, @floatFromInt(total - done)) / tps else 0.0;
                if (color) lw1.writeAll(term.ansiCode(.yellow)) catch {};
                lw1.writeAll(" ⚡ PREFILL ") catch {};
                if (color) lw1.writeAll(term.ansiCode(.reset)) catch {};
                term.writeMeterBar(&lw1, @floatFromInt(done), @floatFromInt(total), 16) catch {};
                lw1.print(" {d:5.1}%   {d:.0} tok/s", .{ pct, tps }) catch {};
                if (eta_s > 0.5) {
                    lw1.writeAll("   ETA ") catch {};
                    term.writeDuration(&lw1, eta_s) catch {};
                }
                lw2.writeAll("           prompt ") catch {};
                writeCommaInt(&lw2, snap.prompt_tokens) catch {};
                lw2.writeAll(" tok · prefix hit ") catch {};
                writeCommaInt(&lw2, snap.prefix_matched) catch {};
                lw2.writeAll(" · new ") catch {};
                writeCommaInt(&lw2, done) catch {};
                lw2.writeByte('/') catch {};
                writeCommaInt(&lw2, snap.prefill_total) catch {};
            },
            .decode => {
                const tps: f64 = if (snap.stage_elapsed_s > 0.05) @as(f64, @floatFromInt(snap.generated_tokens)) / snap.stage_elapsed_s else 0.0;
                if (color) lw1.writeAll(term.ansiCode(.green)) catch {};
                lw1.writeAll(" ▶ DECODE  ") catch {};
                if (color) lw1.writeAll(term.ansiCode(.reset)) catch {};
                writeCommaInt(&lw1, snap.generated_tokens) catch {};
                lw1.writeByte('/') catch {};
                writeCompactCount(&lw1, snap.requested_max_tokens) catch {};
                lw1.print(" tok   {d:.1} tok/s   elapsed ", .{tps}) catch {};
                term.writeDuration(&lw1, snap.stage_elapsed_s) catch {};
                if (snap.in_think) {
                    writePill(&lw1, "THINKING", .magenta, color);
                } else {
                    writePill(&lw1, "OUTPUT", .green, color);
                }
                if (snap.loop_broken) writePill(&lw1, "LOOP-BROKEN", .yellow, color);

                lw2.writeAll("           prompt ") catch {};
                writeCommaInt(&lw2, snap.prompt_tokens) catch {};
                if (snap.think_tokens > 0) {
                    lw2.writeAll(" · think ") catch {};
                    writeCommaInt(&lw2, snap.think_tokens) catch {};
                }
                if (snap.spec_proposed > 0) {
                    const acc = 100.0 * @as(f64, @floatFromInt(snap.spec_accepted)) / @as(f64, @floatFromInt(snap.spec_proposed));
                    lw2.print(" · spec {d}/{d} ({d:.0}%)", .{ snap.spec_accepted, snap.spec_proposed, acc }) catch {};
                }
            },
        }

        try writeBoxRowEllipsis(writer, lw1.buffered(), width, color);
        try writer.writeByte('\n');
        try writeBoxRowEllipsis(writer, lw2.buffered(), width, color);
        try writer.writeByte('\n');
        try term.writeBoxBottom(writer, width, color);
        try writer.writeByte('\n');
        emitted_rows += 4;
    }

    // 3. Cache & Totals box (3 rows)
    if (show_cache) {
        try term.writeBoxTop(writer, " CACHE & TOTALS ", width, color);
        try writer.writeByte('\n');
        var lw = Writer.fixed(&line_buf);
        const prefix_pct: f64 = if (totals.prompt_tokens > 0)
            100.0 * @as(f64, @floatFromInt(totals.prefix_matched_tokens)) / @as(f64, @floatFromInt(totals.prompt_tokens))
        else
            0.0;
        lw.print(" Prefix hit {d:.0}% (", .{prefix_pct}) catch {};
        writeCompactCount(&lw, totals.prefix_matched_tokens) catch {};
        lw.writeByte('/') catch {};
        writeCompactCount(&lw, totals.prompt_tokens) catch {};
        lw.print(") · Vision {d}h/{d}m · Gen ", .{ totals.visual_hits, totals.visual_misses }) catch {};
        writeCompactCount(&lw, totals.generated_tokens) catch {};
        if (totals.spec_proposed > 0) {
            const acc = 100.0 * @as(f64, @floatFromInt(totals.spec_accepted)) / @as(f64, @floatFromInt(totals.spec_proposed));
            lw.print(" · Spec {d:.0}% ({d}/{d})", .{ acc, totals.spec_accepted, totals.spec_proposed }) catch {};
        }
        if (totals.loop_breaks > 0) lw.print(" · Guard {d}", .{totals.loop_breaks}) catch {};
        try writeBoxRowEllipsis(writer, lw.buffered(), width, color);
        try writer.writeByte('\n');
        try term.writeBoxBottom(writer, width, color);
        try writer.writeByte('\n');
        emitted_rows += 3;
    }

    // 4. Live Events box (fills remaining rows above 1-line footer)
    if (show_events and ev_box_rows >= 3) {
        const ev_inner_rows = ev_box_rows - 2;
        try term.writeBoxTop(writer, " LIVE EVENTS ", width, color);
        try writer.writeByte('\n');
        for (0..ev_inner_rows) |i| {
            var lw = Writer.fixed(&line_buf);
            if (events.len == 0 and i == 0) {
                if (color) lw.writeAll(term.ansiCode(.gray)) catch {};
                lw.writeAll(" (no events yet)") catch {};
                if (color) lw.writeAll(term.ansiCode(.reset)) catch {};
            } else if (i < events.len) {
                lw.writeByte(' ') catch {};
                events[i].writeFormatted(&lw, color) catch {};
            }
            try writeBoxRowEllipsis(writer, lw.buffered(), width, color);
            try writer.writeByte('\n');
        }
        try term.writeBoxBottom(writer, width, color);
        try writer.writeByte('\n');
        emitted_rows += ev_box_rows;
    }

    while (emitted_rows + 1 < height) : (emitted_rows += 1) {
        try term.fitWrite(writer, "", width);
        try writer.writeByte('\n');
    }

    // 5. Footer
    {
        var lw = Writer.fixed(&line_buf);
        lw.writeAll("[q / Ctrl-C] Quit  [p] Pause  [c] Clear") catch {};
        if (paused) {
            lw.writeAll("  ") catch {};
            if (color) lw.writeAll(term.ansiCode(.yellow)) catch {};
            lw.writeAll("PAUSED") catch {};
            if (color) lw.writeAll(term.ansiCode(.reset)) catch {};
        }
        lw.writeAll("   ") catch {};
        if (color) lw.writeAll(term.ansiCode(if (paused) .yellow else .green)) catch {};
        lw.writeAll(if (paused) "● PAUSED" else "● LIVE") catch {};
        if (color) lw.writeAll(term.ansiCode(.reset)) catch {};
        try term.fitWrite(writer, lw.buffered(), width);
    }
}

fn writeBoxRowEllipsis(writer: *Writer, content: []const u8, width: usize, color: bool) Writer.Error!void {
    if (width < 2) return;
    const inner = width - 2;
    if (inner <= 2 or term.visibleWidth(content) <= inner -| 1) {
        return term.writeBoxRow(writer, content, width, color);
    }
    var trunc_buf: [576]u8 = undefined;
    var tw = Writer.fixed(&trunc_buf);
    term.fitWrite(&tw, content, inner - 2) catch return term.writeBoxRow(writer, content, width, color);
    tw.writeAll("… ") catch return term.writeBoxRow(writer, content, width, color);
    return term.writeBoxRow(writer, tw.buffered(), width, color);
}

fn writePill(writer: *Writer, text: []const u8, tone: term.Color, color: bool) void {
    writer.writeByte(' ') catch return;
    if (color) writer.writeAll(term.ansiCode(tone)) catch return;
    writer.writeByte('[') catch return;
    writer.writeAll(text) catch return;
    writer.writeByte(']') catch return;
    if (color) writer.writeAll(term.ansiCode(.reset)) catch return;
}

fn emitPlainEvent(ev: EventLine, color: bool) void {
    var buf: [384]u8 = undefined;
    var w = Writer.fixed(&buf);
    ev.writeFormatted(&w, color) catch return;
    w.writeByte('\n') catch return;
    writeStderr(w.buffered());
}

fn writeStderr(bytes: []const u8) void {
    std.debug.print("{s}", .{bytes});
}

fn writeCommaInt(writer: *Writer, n: anytype) Writer.Error!void {
    var digits: [32]u8 = undefined;
    const raw = std.fmt.bufPrint(&digits, "{d}", .{n}) catch return;
    for (raw, 0..) |ch, i| {
        if (i > 0 and (raw.len - i) % 3 == 0) try writer.writeByte(',');
        try writer.writeByte(ch);
    }
}

fn writeCompactCount(writer: *Writer, n: anytype) Writer.Error!void {
    const v: u64 = @intCast(n);
    if (v >= 1_000_000 and v % 1_000_000 == 0) {
        try writer.print("{d}M", .{v / 1_000_000});
    } else if (v >= 1_048_576 and v % 1_048_576 == 0) {
        try writer.print("{d}M", .{v / 1_048_576});
    } else if (v >= 10_000) {
        try writer.print("{d:.1}k", .{@as(f64, @floatFromInt(v)) / 1000.0});
    } else {
        try writeCommaInt(writer, v);
    }
}

test "tui_monitor renders aligned frame across idle, prefill, and decode stages" {
    const t = std.testing;
    var buf: [16384]u8 = undefined;
    const startup: StartupInfo = .{
        .version = "1.27.4",
        .backend = "metal",
        .model = "Qwen4-35B-A3B-Megazord-Nano-EXL3",
        .listening = "http://127.0.0.1:8090",
        .max_context = 1048576,
        .max_batch_size = 1,
        .prefix_cache_size = 8,
        .vision_enabled = true,
        .lm_head_bits = 8,
        .speculation = "sam",
        .default_sampling = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20 },
    };
    var ev: EventLine = .{ .epoch_secs = 50474, .kind = .done };
    const msg = "#1 8,901 tok @ 49.7 tok/s · pre 379/s (2m02s) · spec 64%";
    @memcpy(ev.body[0..msg.len], msg);
    ev.len = msg.len;

    const snap: LiveTelemetry.Snapshot = .{
        .stage = .prefill,
        .active_requests = 1,
        .vision_done = 15,
        .vision_total = 15,
        .prompt_tokens = 55502,
        .prefix_matched = 28071,
        .prefill_done = 14000,
        .prefill_total = 27431,
        .generated_tokens = 0,
        .requested_max_tokens = 32768,
        .spec_accepted = 0,
        .spec_proposed = 0,
        .in_think = false,
        .think_tokens = 0,
        .loop_broken = false,
        .stage_elapsed_s = 50.0,
    };
    const totals: Totals = .{
        .completed = 1,
        .prompt_tokens = 46500,
        .prefix_matched_tokens = 28071,
        .generated_tokens = 8901,
        .visual_hits = 15,
        .visual_misses = 15,
        .spec_accepted = 640,
        .spec_proposed = 1000,
        .loop_breaks = 1,
    };

    var w = Writer.fixed(&buf);
    try renderFrame(
        &w,
        startup,
        snap,
        totals,
        &.{ 320.0, 379.0 },
        &.{ 47.7, 49.7 },
        &.{ev},
        125.0,
        96,
        22,
        false,
        false,
    );
    const out = w.buffered();
    try t.expect(std.mem.indexOf(u8, out, "ZORD-ENGINE 1.27.4") != null);
    try t.expect(std.mem.indexOf(u8, out, "PREFILL") != null);
    try t.expect(std.mem.indexOf(u8, out, "55,502") != null);
    try t.expect(std.mem.indexOf(u8, out, "temp=1.00 top_p=0.95 top_k=20") != null);
    try t.expect(std.mem.indexOf(u8, out, "Spec 64%") != null);
    var lines = std.mem.splitScalar(u8, out, '\n');
    var count: usize = 0;
    while (lines.next()) |line| {
        try t.expectEqual(@as(usize, 96), term.visibleWidth(line));
        count += 1;
    }
    try t.expectEqual(@as(usize, 22), count);

    for ([_][2]usize{ .{ 40, 8 }, .{ 60, 14 }, .{ 80, 15 }, .{ 126, 18 } }) |dims| {
        var rbuf: [16384]u8 = undefined;
        var rw = Writer.fixed(&rbuf);
        try renderFrame(&rw, startup, snap, totals, &.{379.0}, &.{49.7}, &.{ev}, 125.0, dims[0], dims[1], false, false);
        const rout = rw.buffered();
        try t.expect(std.mem.indexOf(u8, rout, "[q / Ctrl-C]") != null);
        var rlines = std.mem.splitScalar(u8, rout, '\n');
        var rcount: usize = 0;
        while (rlines.next()) |line| {
            try t.expectEqual(dims[0], term.visibleWidth(line));
            rcount += 1;
        }
        try t.expectEqual(dims[1], rcount);
    }
}
