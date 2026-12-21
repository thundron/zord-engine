//! Bounded, one-request-per-connection HTTP/1.x transport for the shared service.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("http_api.zig");
const serving = @import("service.zig");
const tui_monitor = @import("tui_monitor.zig");
const version = @import("version.zig").number;
const net = std.Io.net;
const Allocator = std.mem.Allocator;

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    workers: usize = 24,
    quiet: bool = false,
    log_format: tui_monitor.LogFormat = .auto,
    config_source: []const u8 = "built-in defaults",
};

pub const max_head_bytes = 16 * 1024;
pub const max_body_bytes = 1024 * 1024;
// Includes chunk framing, extensions, trailers and the request head.
const max_wire_bytes = 2 * max_body_bytes + max_head_bytes;
const has_signals = builtin.os.tag == .linux or builtin.os.tag.isDarwin() or
    builtin.os.tag == .freebsd or builtin.os.tag == .netbsd or builtin.os.tag == .openbsd or builtin.os.tag == .dragonfly;
var stopping: std.atomic.Value(bool) = .init(false);
var running: std.atomic.Value(bool) = .init(false);

fn onSignal(_: std.posix.SIG) callconv(.c) void {
    stopping.store(true, .monotonic);
}

/// The allocator is shared by the workers and must be thread-safe (e.g. smp_allocator).
/// On supported POSIX hosts this function temporarily owns SIGINT and SIGTERM.
pub fn run(io: std.Io, a: Allocator, service: anytype, options: Options) !void {
    if (options.workers == 0 or options.workers > 256) return error.InvalidWorkerCount;
    if (running.swap(true, .acq_rel)) return error.HttpServerAlreadyRunning;
    defer running.store(false, .release);
    stopping.store(false, .monotonic);
    var old_int: if (has_signals) std.posix.Sigaction else void = undefined;
    var old_term: if (has_signals) std.posix.Sigaction else void = undefined;
    if (has_signals) {
        const action: std.posix.Sigaction = .{
            .handler = .{ .handler = onSignal },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(.INT, &action, &old_int);
        std.posix.sigaction(.TERM, &action, &old_term);
    }
    defer if (has_signals) {
        std.posix.sigaction(.TERM, &old_term, null);
        std.posix.sigaction(.INT, &old_int, null);
    };

    const host = if (std.mem.eql(u8, options.host, "localhost")) "127.0.0.1" else options.host;
    const addr = try net.IpAddress.parse(host, options.port);
    var listener = try addr.listen(io, .{ .reuse_address = true, .kernel_backlog = @intCast(options.workers) });
    defer listener.deinit(io);

    const pending = try a.alloc(net.Stream, options.workers);
    defer a.free(pending);
    var queue: std.Io.Queue(net.Stream) = .init(pending);
    var group: std.Io.Group = .init;
    const Worker = PoolWorker(@TypeOf(service));
    const Service = switch (@typeInfo(@TypeOf(service))) {
        .pointer => |p| p.child,
        else => @TypeOf(service),
    };
    const resolved_format = tui_monitor.resolveFormat(options.log_format);
    var url_buf: [128]u8 = undefined;
    const url = std.fmt.bufPrint(&url_buf, "http://{f}", .{listener.socket.address}) catch unreachable;
    const startup_info: tui_monitor.StartupInfo = .{
        .version = version,
        .backend = service.backend,
        .model = service.model_id,
        .model_path = if (comptime @hasField(Service, "model")) service.model.options.root else null,
        .listening = url,
        .max_context = if (comptime @hasField(Service, "model")) service.model.options.context else 0,
        .max_batch_size = if (comptime @hasField(Service, "model")) service.model.slots else 0,
        .prefix_cache_size = if (comptime @hasField(Service, "model")) service.model.options.prefix_cache_size else 0,
        .prefix_cache_mb = if (comptime @hasField(Service, "model")) service.model.options.prefix_cache_mb else 0,
        .prefill_chunk = if (comptime @hasField(Service, "prefill_chunk")) service.prefill_chunk else serving.default_prefill_chunk,
        .workers = options.workers,
        .config_source = options.config_source,
        .vision_enabled = if (comptime @hasField(Service, "model")) service.model.options.vision_enabled else false,
        .lm_head_bits = if (comptime @hasField(Service, "model")) service.model.options.bits else 16,
        .kv_bits = if (comptime @hasField(Service, "model")) service.model.options.kv_bits else 16,
        .speculation = if (comptime @hasField(Service, "model")) @tagName(service.model.options.speculation) else "off",
        .think_loop_breaker = if (comptime @hasField(Service, "think_loop_breaker")) service.think_loop_breaker else true,
        .default_sampling = if (comptime @hasDecl(Service, "defaultSampling")) service.defaultSampling() else null,
    };
    var monitor = tui_monitor.Monitor.init(
        io,
        resolved_format,
        startup_info,
        if (comptime @hasField(Service, "live")) &service.live else null,
    );
    var tui_thread: ?std.Thread = null;
    var counters: Lifecycle = .{
        .format = resolved_format,
        .monitor = if (!options.quiet and resolved_format != .json) &monitor else null,
    };
    var ctx: Worker = .{ .io = io, .allocator = a, .queue = &queue, .service = service, .lifecycle = if (options.quiet) null else &counters };
    var started = false;
    defer {
        stopping.store(true, .monotonic);
        if (tui_thread) |t| {
            t.join();
            tui_thread = null;
        }
        queue.close(io);
        if (comptime @hasDecl(Service, "shutdown")) service.shutdown();
        group.cancel(io);
        while (queue.getOneUncancelable(io)) |stream| stream.close(io) else |_| {}
        if (started and !options.quiet) {
            const done = counters.completed.load(.monotonic);
            const canc = counters.cancelled.load(.monotonic);
            const errs = counters.errors.load(.monotonic);
            if (counters.monitor) |mon| {
                mon.emitShutdown(done, canc, errs);
            } else logEvent("shutdown", .{
                .completed = done,
                .cancelled = canc,
                .errors = errs,
            });
        }
    }
    for (0..options.workers) |_| try group.concurrent(io, Worker.work, .{&ctx});
    started = true;
    if (!options.quiet) {
        if (counters.monitor) |mon| {
            mon.emitStartup();
            if (resolved_format == .tui) {
                tui_thread = std.Thread.spawn(.{}, tui_monitor.Monitor.runTuiLoop, .{ mon, &stopping }) catch null;
            }
        } else logEvent("startup", .{
            .version = startup_info.version,
            .backend = startup_info.backend,
            .model = startup_info.model,
            .model_path = startup_info.model_path,
            .max_context = startup_info.max_context,
            .default_sampling = if (startup_info.default_sampling) |s| roundedSampling(s) else null,
            .max_batch_size = startup_info.max_batch_size,
            .prefix_cache_size = startup_info.prefix_cache_size,
            .prefix_cache_mb = startup_info.prefix_cache_mb,
            .prefill_chunk = startup_info.prefill_chunk,
            .listening = startup_info.listening,
            .workers = startup_info.workers,
            .config_source = startup_info.config_source,
        });
    }

    while (!stopping.load(.monotonic)) {
        if (has_signals) {
            // Exactly one acceptor owns the descriptor. Polling permits a signal
            // delivered to any thread to wake the accept loop within 200 ms.
            var fds = [_]std.posix.pollfd{.{ .fd = listener.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
            if (try std.posix.poll(&fds, 200) == 0) continue;
            if (stopping.load(.monotonic)) break;
        }
        const stream = listener.accept(io) catch |err| switch (err) {
            error.ConnectionAborted => continue,
            error.Canceled => break,
            else => return err,
        };
        const n = queue.putUncancelable(io, &.{stream}, 0) catch unreachable;
        if (n == 0) {
            defer stream.close(io);
            var buf: [1024]u8 = undefined;
            var writer = ConnectionWriter.init(io, stream, &buf, .fromMilliseconds(200));
            api.sendRawError(&writer.interface, .unavailable) catch {};
            if (!options.quiet) counters.record(0, "-", "-", .{ .status = .service_unavailable }, false, null);
        }
    }
}

fn logEvent(event: []const u8, data: anytype) void {
    std.debug.print("zord-engine {s} {f}\n", .{ event, std.json.fmt(data, .{}) });
}

fn roundedSampling(s: @import("sampling.zig").Options) struct {
    temperature: f64,
    top_p: f64,
    top_k: usize,
    min_p: f64,
    presence_penalty: f64,
    frequency_penalty: f64,
    repetition_penalty: f64,
} {
    return .{
        .temperature = tui_monitor.round3(s.temperature),
        .top_p = tui_monitor.round3(s.top_p),
        .top_k = s.top_k,
        .min_p = tui_monitor.round3(s.min_p),
        .presence_penalty = tui_monitor.round3(s.presence_penalty),
        .frequency_penalty = tui_monitor.round3(s.frequency_penalty),
        .repetition_penalty = tui_monitor.round3(s.repetition_penalty),
    };
}

const Lifecycle = struct {
    completed: std.atomic.Value(usize) = .init(0),
    cancelled: std.atomic.Value(usize) = .init(0),
    errors: std.atomic.Value(usize) = .init(0),
    format: tui_monitor.LogFormat = .json,
    monitor: ?*tui_monitor.Monitor = null,
    writer: ?*std.Io.Writer = null,

    fn log(self: *const Lifecycle, event: []const u8, data: anytype) void {
        if (self.writer) |w| {
            w.print("zord-engine {s} {f}\n", .{ event, std.json.fmt(data, .{}) }) catch return;
            w.flush() catch {};
        } else logEvent(event, data);
    }

    fn record(self: *Lifecycle, req_id: u64, method: []const u8, path: []const u8, obs: api.Observation, disconnect: bool, err: ?anyerror) void {
        const status = @backingInt(obs.status);
        const event = if (disconnect or (if (err) |e| e == error.Canceled else false)) blk: {
            _ = self.cancelled.fetchAdd(1, .monotonic);
            break :blk if (disconnect) "cancelled (client disconnect)" else "cancelled";
        } else if (status >= 400 or err != null or obs.failure != null) blk: {
            _ = self.errors.fetchAdd(1, .monotonic);
            break :blk "error";
        } else blk: {
            _ = self.completed.fetchAdd(1, .monotonic);
            break :blk "complete";
        };
        if (self.monitor) |mon| {
            mon.recordComplete(req_id, method, path, obs, disconnect, err);
            return;
        }
        self.log(event, .{
            .method = method,
            .path = path,
            .status = status,
            .prompt_tokens = obs.prompt_tokens,
            .prefix_cache_hit = obs.prefix_matched_tokens != 0,
            .prefix_matched_tokens = obs.prefix_matched_tokens,
            .prefix_cache_skipped = obs.prefix_cache_skipped,
            .visual_cache_hits = obs.visual_cache_hits,
            .visual_cache_misses = obs.visual_cache_misses,
            .prefilled_tokens = obs.prefilled_tokens,
            .prefill_ms = tui_monitor.round2(obs.prefill_elapsed * 1000),
            .prefill_tok_per_s = tui_monitor.round2(obs.prefill_tok_per_s),
            .requested_max_tokens = obs.requested_max_tokens,
            .finish_reason = obs.finish_reason,
            .ttft_ms = tui_monitor.round2(obs.ttft * 1000),
            .generated_tokens = obs.generated,
            .decode_tok_per_s = tui_monitor.round2(obs.decode_tps),
            .spec_accepted = obs.spec_accepted,
            .spec_proposed = obs.spec_proposed,
            .tool_calls = obs.tool_calls,
            .think_loop_broken = obs.think_loop_broken,
            .failure = obs.failure orelse if (err) |e| @errorName(e) else null,
        });
    }
};

const RequestLog = struct {
    lifecycle: *Lifecycle,
    req_id: u64,
    method: []const u8,
    path: []const u8,

    fn start(ctx: *const anyopaque, obs: api.Observation.Start) void {
        const self: *const RequestLog = @ptrCast(@alignCast(ctx));
        if (self.lifecycle.monitor) |mon| {
            mon.recordRequest(self.req_id, self.method, self.path, obs);
            return;
        }
        self.lifecycle.log("request", .{
            .method = self.method,
            .path = self.path,
            .prompt_tokens = obs.inference.prompt_tokens,
            .prefix_matched_tokens = obs.inference.prefix_matched_tokens,
            .max_tokens = obs.inference.max_tokens,
            .stream = obs.stream,
            .tools = obs.tools,
            .thinking = obs.thinking,
            .reasoning_effort = obs.reasoning_effort,
            .sampling = roundedSampling(obs.sampling),
        });
    }
};

fn PoolWorker(comptime Service: type) type {
    return struct {
        io: std.Io,
        allocator: Allocator,
        queue: *std.Io.Queue(net.Stream),
        service: Service,
        lifecycle: ?*Lifecycle,

        fn work(self: *@This()) std.Io.Cancelable!void {
            while (!stopping.load(.monotonic)) {
                const stream = self.queue.getOne(self.io) catch |err| switch (err) {
                    error.Closed => break,
                    error.Canceled => return error.Canceled,
                };
                defer stream.close(self.io);
                if (stopping.load(.monotonic)) break;
                serveStreamImpl(self.io, self.allocator, self.service, stream, self.lifecycle) catch {
                    // A client abort only ends this exchange; keep the worker.
                    if (stopping.load(.monotonic)) return error.Canceled;
                };
            }
        }
    };
}

/// The worker keeps the socket open until the service has released its ticket.
/// The inference thread only peeks; the HTTP worker is the sole reader/writer.
const Peer = struct {
    fd: net.Socket.Handle,
    disconnected: std.atomic.Value(bool) = .init(false),
    control: serving.Control = .{ .probe = probe },

    fn cancel(self: *Peer) void {
        self.disconnected.store(true, .release);
        self.control.peer_disconnected.store(true, .release);
        self.control.cancelled.store(true, .release);
    }

    fn probe(ctx: ?*anyopaque) bool {
        const self: *Peer = @ptrCast(@alignCast(ctx.?));
        if (self.disconnected.load(.acquire)) return true;
        if (!has_signals) return false;
        const poll = std.posix.POLL;
        const rdhup = if (builtin.os.tag == .linux) 0x2000 else 0; // Linux POLLRDHUP.
        var fds = [_]std.posix.pollfd{.{ .fd = self.fd, .events = poll.IN | poll.HUP | poll.ERR | rdhup, .revents = 0 }};
        if ((std.posix.poll(&fds, 0) catch return false) == 0) return false;
        const ready = fds[0].revents;
        if (ready & (poll.HUP | poll.ERR | poll.NVAL | rdhup) == 0) {
            if (ready & poll.IN == 0) return false;
            var byte: [1]u8 = undefined;
            const flags = std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT;
            const got = if (builtin.link_libc)
                std.c.recv(self.fd, &byte, byte.len, flags)
            else if (builtin.os.tag == .linux)
                std.os.linux.recvfrom(self.fd, &byte, byte.len, flags, null, null)
            else
                return false;
            if (got != 0) switch (std.posix.errno(got)) {
                .CONNRESET, .CONNABORTED, .NOTCONN, .PIPE, .TIMEDOUT => {},
                else => return false,
            };
        }
        self.cancel();
        return true;
    }
};

/// One real socket exchange; the caller owns the stream and closes it afterwards.
pub fn serveStream(io: std.Io, a: Allocator, service: anytype, stream: net.Stream) !void {
    return serveStreamImpl(io, a, service, stream, null);
}

fn serveStreamImpl(io: std.Io, a: Allocator, service: anytype, stream: net.Stream, lifecycle: ?*Lifecycle) !void {
    var peer: Peer = .{ .fd = stream.socket.handle };
    peer.control.ctx = &peer;
    var read_buf: [max_head_bytes]u8 = undefined;
    var write_buf: [4096]u8 = undefined;
    var reader = ConnectionReader.init(io, stream, &read_buf);
    var writer = ConnectionWriter.init(io, stream, &write_buf, .fromSeconds(10));
    writer.peer = &peer;
    var http: std.http.Server = .init(&reader.interface, &writer.interface);
    return serveHttpImpl(io, a, service, &http, &peer, lifecycle);
}

const ConnectionReader = struct {
    interface: std.Io.Reader,
    io: std.Io,
    stream: net.Stream,
    deadline: std.Io.Clock.Timestamp,
    remaining: usize = max_wire_bytes,

    fn init(io: std.Io, stream: net.Stream, buffer: []u8) ConnectionReader {
        return .{
            .interface = .{ .vtable = &.{ .stream = read }, .buffer = buffer, .seek = 0, .end = 0 },
            .io = io,
            .stream = stream,
            .deadline = .fromNow(io, .{ .raw = .fromSeconds(20), .clock = .awake }),
        };
    }

    fn read(r: *std.Io.Reader, out: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self: *ConnectionReader = @alignCast(@fieldParentPtr("interface", r));
        if (self.remaining == 0) return error.ReadFailed;
        if (self.deadline.durationFromNow(self.io).raw.nanoseconds <= 0) return error.ReadFailed;
        const dest = limit.slice(try out.writableSliceGreedy(1));
        var vec = [_][]u8{dest[0..@min(dest.len, self.remaining)]};
        const op: std.Io.Operation = .{ .net_read = .{ .socket_handle = self.stream.socket.handle, .data = &vec } };
        const result = operateTimed(self.io, op, .{ .deadline = self.deadline }) catch return error.ReadFailed;
        const got = result.net_read catch return error.ReadFailed;
        if (got.data_len == 0) return error.EndOfStream;
        self.remaining -= got.data_len;
        out.advance(got.data_len);
        return got.data_len;
    }
};

const ConnectionWriter = struct {
    interface: std.Io.Writer,
    io: std.Io,
    stream: net.Stream,
    timeout: std.Io.Duration,
    peer: ?*Peer = null,

    fn failed(self: *ConnectionWriter, err: anyerror) error{WriteFailed} {
        if (self.peer) |peer| switch (err) {
            error.BrokenPipe, error.ConnectionResetByPeer, error.SocketUnconnected, error.ConnectionTimedOut => peer.cancel(),
            else => {},
        };
        return error.WriteFailed;
    }

    fn init(io: std.Io, stream: net.Stream, buffer: []u8, timeout: std.Io.Duration) ConnectionWriter {
        return .{ .interface = .{ .vtable = &.{ .drain = drain }, .buffer = buffer }, .io = io, .stream = stream, .timeout = timeout };
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *ConnectionWriter = @alignCast(@fieldParentPtr("interface", w));
        const buffered = w.buffered();
        const src = if (buffered.len > 0) buffered else src: {
            for (data[0 .. data.len - 1]) |bytes| if (bytes.len != 0) break :src bytes;
            if (splat != 0 and data[data.len - 1].len != 0) break :src data[data.len - 1];
            return 0;
        };
        // Bounded send after polling writable; keep the individual write modest
        // for std.Io.Threaded's POSIX poll-then-send implementation while avoiding
        // excessive batch round-trips on large SSE tool-call payloads.
        const op: std.Io.Operation = .{ .net_write = .{
            .socket_handle = self.stream.socket.handle,
            .header = &.{},
            .data = &.{src[0..@min(src.len, 16384)]},
            .splat = 1,
        } };
        const result = operateTimed(self.io, op, .{ .duration = .{ .raw = self.timeout, .clock = .awake } }) catch |err| return self.failed(err);
        const n = result.net_write catch |err| return self.failed(err);
        if (n == 0) return self.failed(error.BrokenPipe);
        return w.consume(n);
    }
};

fn operateTimed(io: std.Io, op: std.Io.Operation, timeout: std.Io.Timeout) !std.Io.Operation.Result {
    // Explicitly cancel failed waits so backends with asynchronous socket I/O
    // do not retain references to this operation's buffers after a timeout.
    var storage: [1]std.Io.Operation.Storage = undefined;
    var batch: std.Io.Batch = .init(&storage);
    batch.addAt(0, op);
    errdefer batch.cancel(io);
    try batch.awaitConcurrent(io, timeout);
    return batch.next().?.result;
}

/// Single-exchange HTTP seam; `http`'s input buffer bounds the request head.
pub fn serveHttp(io: std.Io, allocator: Allocator, service: anytype, http: *std.http.Server) !void {
    return serveHttpImpl(io, allocator, service, http, null, null);
}

/// The supplied log writer is used by one thread at a time during this exchange.
pub fn serveHttpLogged(io: std.Io, allocator: Allocator, service: anytype, http: *std.http.Server, writer: *std.Io.Writer) !void {
    var lifecycle: Lifecycle = .{ .writer = writer };
    return serveHttpImpl(io, allocator, service, http, null, &lifecycle);
}

fn serveHttpImpl(io: std.Io, allocator: Allocator, service: anytype, http: *std.http.Server, peer: ?*Peer, lifecycle: ?*Lifecycle) !void {
    var req = http.receiveHead() catch |err| {
        if (err == error.HttpConnectionClosing) return;
        const failure: api.Failure = if (err == error.HttpHeadersOversize) .headers_too_large else .bad_framing;
        if (lifecycle) |log| log.record(0, "-", "-", .{ .status = failure.status, .failure = failure.code }, false, null);
        return api.sendRawError(http.out, failure);
    };
    const path = req.head.target[0 .. std.mem.findScalar(u8, req.head.target, '?') orelse req.head.target.len];
    const method = @tagName(req.head.method);
    // Parsing the body and sending the response may overwrite the head buffer.
    var log_buf: [max_head_bytes]u8 = undefined;
    const log_path = if (lifecycle != null and path.len <= log_buf.len and std.unicode.utf8ValidateSlice(path)) blk: {
        @memcpy(log_buf[0..path.len], path);
        break :blk log_buf[0..path.len];
    } else "-";
    const req_id: u64 = if (lifecycle) |log| (if (log.monitor) |mon| mon.nextRequestId() else 0) else 0;
    const request_log: ?RequestLog = if (lifecycle) |log| .{ .lifecycle = log, .req_id = req_id, .method = method, .path = log_path } else null;
    var observation: api.Observation = .{};
    if (request_log) |*log| observation.on_start = .{ .context = log, .notify = RequestLog.start };
    var failure: ?anyerror = null;
    defer if (lifecycle) |log| log.record(req_id, method, log_path, observation, if (peer) |p| p.disconnected.load(.acquire) else false, failure);
    return serveRequest(io, allocator, service, &req, path, if (peer) |p| &p.control else null, &observation) catch |err| {
        failure = err;
        return err;
    };
}

fn observedError(req: *std.http.Server.Request, style: api.ErrorStyle, obs: *api.Observation, failure: api.Failure) !void {
    obs.status = failure.status;
    obs.failure = failure.code;
    return api.sendError(req, style, failure);
}

fn serveRequest(io: std.Io, allocator: Allocator, service: anytype, req: *std.http.Server.Request, path: []const u8, control: ?*serving.Control, obs: *api.Observation) !void {
    if (req.head_buffer.len > max_head_bytes) {
        obs.status = .request_header_fields_too_large;
        return api.sendRawError(req.server.out, .headers_too_large);
    }
    const expect = req.head.expect;
    req.head.expect = null; // Only send 100 after validating framing and routing.
    if (!validFraming(req)) return observedError(req, .openai, obs, .bad_framing);
    const route = api.Route.parse(path) orelse return observedError(req, .openai, obs, .not_found);
    const style = route.errorStyle();
    if (route.method() != req.head.method) {
        obs.status = .method_not_allowed;
        return api.methodError(req, style, route.method());
    }
    if (req.head.transfer_compression != .identity) return observedError(req, style, obs, .unsupported_encoding);
    if ((req.head.content_length orelse 0) > max_body_bytes) return observedError(req, style, obs, .body_too_large);
    if (expect) |value| {
        if (!std.ascii.eqlIgnoreCase(value, "100-continue")) return observedError(req, style, obs, .expectation_failed);
    }
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = if (route.method() == .POST) readBody(a, req, expect != null) catch |err| switch (err) {
        error.WriteFailed => return error.WriteFailed,
        error.OutOfMemory => return observedError(req, style, obs, .internal),
        error.StreamTooLong => return observedError(req, style, obs, .body_too_large),
        error.ReadFailed => return observedError(req, style, obs, .bad_framing),
    } else "";
    try api.handle(io, a, service, req, route, body, control, obs);
}

fn readBody(a: Allocator, req: *std.http.Server.Request, expect: bool) ![]const u8 {
    if (expect) {
        try req.server.out.writeAll("HTTP/1.1 100 Continue\r\nX-Powered-By: " ++ api.powered_by ++ "\r\n\r\n");
        try req.server.out.flush();
    }
    const reader = req.server.reader.in;
    if (req.head.transfer_encoding == .chunked) return readChunked(a, reader);
    const len: usize = @intCast(req.head.content_length orelse 0);
    if (len == 0) return "";
    const body = try a.alloc(u8, len);
    reader.readSliceAll(body) catch return error.ReadFailed;
    return body;
}

// Parse chunk lengths before consuming chunk data. HTTP's std reader doesn't
// give callers a hook for checking the declared length or framing overhead.
fn readChunked(a: Allocator, r: *std.Io.Reader) error{ OutOfMemory, ReadFailed, StreamTooLong }![]const u8 {
    var body: std.ArrayList(u8) = .empty;
    var line_buffer: [1024]u8 = undefined;
    var framing: usize = 0;
    for (0..4096) |_| {
        const line = try boundedLine(r, &line_buffer);
        framing += line.len + 2;
        if (framing > 64 * 1024) return error.ReadFailed;
        const digits = line[0 .. std.mem.findScalar(u8, line, ';') orelse line.len];
        if (digits.len == 0) return error.ReadFailed;
        var len: usize = 0;
        for (digits) |c| {
            const digit = std.fmt.charToDigit(c, 16) catch return error.ReadFailed;
            // len is checked before the next iteration, so this cannot overflow.
            len = len * 16 + digit;
            if (len > max_body_bytes - body.items.len) return error.StreamTooLong;
        }
        if (len == 0) {
            for (0..64) |_| {
                const trailer = try boundedLine(r, &line_buffer);
                framing += trailer.len + 2;
                if (framing > 64 * 1024) return error.ReadFailed;
                if (trailer.len == 0) return body.items;
                if (!validHeaderLine(trailer)) return error.ReadFailed;
            }
            return error.ReadFailed;
        }
        const dest = try body.addManyAsSlice(a, len);
        r.readSliceAll(dest) catch return error.ReadFailed;
        if ((r.takeByte() catch return error.ReadFailed) != '\r' or
            (r.takeByte() catch return error.ReadFailed) != '\n') return error.ReadFailed;
    }
    return error.ReadFailed;
}

fn boundedLine(r: *std.Io.Reader, buffer: []u8) error{ReadFailed}![]const u8 {
    for (buffer, 0..) |*slot, i| {
        const b = r.takeByte() catch return error.ReadFailed;
        if (b == '\r') {
            if ((r.takeByte() catch return error.ReadFailed) != '\n') return error.ReadFailed;
            return buffer[0..i];
        }
        if ((b < ' ' and b != '\t') or b == 127) return error.ReadFailed;
        slot.* = b;
    }
    return error.ReadFailed;
}

fn validHeaderLine(line: []const u8) bool {
    const colon = std.mem.findScalar(u8, line, ':') orelse return false;
    if (colon == 0) return false;
    for (line[0..colon]) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.findScalar(u8, "!#$%&'*+-.^_`|~", c) == null) return false;
    for (line[colon + 1 ..]) |c| if ((c < ' ' and c != '\t') or c == 127) return false;
    return true;
}

fn validFraming(req: *const std.http.Server.Request) bool {
    // Do not accept framing that an intermediary could interpret differently.
    if (req.head.transfer_encoding != .none and req.head.content_length != null) return false;
    if (req.head.version == .@"HTTP/1.0" and req.head.transfer_encoding == .chunked) return false;
    const target = req.head.target;
    if (target.len == 0 or target[0] != '/') return false;
    for (target) |c| if (c <= ' ' or c == 127) return false;
    var lines = std.mem.splitSequence(u8, req.head_buffer, "\r\n");
    _ = lines.next();
    var saw_te = false;
    var saw_expect = false;
    while (lines.next()) |line| {
        if (line.len == 0) break;
        if (!validHeaderLine(line)) return false;
        const colon = std.mem.findScalar(u8, line, ':').?;
        const name = line[0..colon];
        const value = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            for (value) |c| if (!std.ascii.isDigit(c)) return false;
        } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
            if (saw_te or !std.ascii.eqlIgnoreCase(value, "chunked") or req.head.transfer_encoding != .chunked) return false;
            saw_te = true;
        } else if (std.ascii.eqlIgnoreCase(name, "expect")) {
            if (saw_expect) return false;
            saw_expect = true;
        }
    }
    return true;
}
