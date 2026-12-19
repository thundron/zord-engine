//! Bounded, one-request-per-connection HTTP/1.x transport for the shared service.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("http_api.zig");
const net = std.Io.net;
const Allocator = std.mem.Allocator;

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    workers: usize = 24,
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
    var ctx: Worker = .{ .io = io, .allocator = a, .queue = &queue, .service = service };
    defer {
        stopping.store(true, .monotonic);
        queue.close(io);
        const Service = switch (@typeInfo(@TypeOf(service))) {
            .pointer => |p| p.child,
            else => @TypeOf(service),
        };
        if (comptime @hasDecl(Service, "shutdown")) service.shutdown();
        group.cancel(io);
        while (queue.getOneUncancelable(io)) |stream| stream.close(io) else |_| {}
    }
    for (0..options.workers) |_| try group.concurrent(io, Worker.work, .{&ctx});
    std.log.info("zord-engine HTTP listening on {f} ({d} workers)", .{ listener.socket.address, options.workers });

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
        }
    }
}

fn PoolWorker(comptime Service: type) type {
    return struct {
        io: std.Io,
        allocator: Allocator,
        queue: *std.Io.Queue(net.Stream),
        service: Service,

        fn work(self: *@This()) std.Io.Cancelable!void {
            while (!stopping.load(.monotonic)) {
                const stream = self.queue.getOne(self.io) catch |err| switch (err) {
                    error.Closed => break,
                    error.Canceled => return error.Canceled,
                };
                defer stream.close(self.io);
                if (stopping.load(.monotonic)) break;
                var read_buf: [max_head_bytes]u8 = undefined;
                var write_buf: [4096]u8 = undefined;
                var reader = ConnectionReader.init(self.io, stream, &read_buf);
                var writer = ConnectionWriter.init(self.io, stream, &write_buf, .fromSeconds(10));
                var http: std.http.Server = .init(&reader.interface, &writer.interface);
                serveHttp(self.io, self.allocator, self.service, &http) catch |err| {
                    if (err == error.Canceled or
                        (if (writer.err) |e| e == error.Canceled else false) or
                        (if (reader.err) |e| e == error.Canceled else false)) return error.Canceled;
                    if (err != error.WriteFailed) std.log.debug("HTTP connection: {s}", .{@errorName(err)});
                };
            }
        }
    };
}

const ConnectionReader = struct {
    interface: std.Io.Reader,
    io: std.Io,
    stream: net.Stream,
    deadline: std.Io.Clock.Timestamp,
    remaining: usize = max_wire_bytes,
    err: ?anyerror = null,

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
        const result = operateTimed(self.io, op, .{ .deadline = self.deadline }) catch |err| {
            self.err = err;
            return error.ReadFailed;
        };
        const got = result.net_read catch |err| {
            self.err = err;
            return error.ReadFailed;
        };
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
    err: ?anyerror = null,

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
        // Bounded send after polling writable; keep the individual write small
        // for std.Io.Threaded's POSIX poll-then-send implementation.
        const op: std.Io.Operation = .{ .net_write = .{
            .socket_handle = self.stream.socket.handle,
            .header = &.{},
            .data = &.{src[0..@min(src.len, 1024)]},
            .splat = 1,
        } };
        const result = operateTimed(self.io, op, .{ .duration = .{ .raw = self.timeout, .clock = .awake } }) catch |err| {
            self.err = err;
            return error.WriteFailed;
        };
        const n = result.net_write catch |err| {
            self.err = err;
            return error.WriteFailed;
        };
        if (n == 0) return error.WriteFailed;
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
    var req = http.receiveHead() catch |err| switch (err) {
        error.HttpConnectionClosing => return,
        error.HttpHeadersOversize => return api.sendRawError(http.out, .headers_too_large),
        else => return api.sendRawError(http.out, .bad_framing),
    };
    if (req.head_buffer.len > max_head_bytes) return api.sendRawError(http.out, .headers_too_large);
    const expect = req.head.expect;
    req.head.expect = null; // Only send 100 after validating framing and routing.
    if (!validFraming(&req)) return api.sendError(&req, .openai, .bad_framing);
    const path = req.head.target[0 .. std.mem.findScalar(u8, req.head.target, '?') orelse req.head.target.len];
    const route = api.Route.parse(path) orelse return api.sendError(&req, .openai, .not_found);
    const style = route.errorStyle();
    if (route.method() != req.head.method) return api.methodError(&req, style, route.method());
    if (req.head.transfer_compression != .identity) return api.sendError(&req, style, .unsupported_encoding);
    if ((req.head.content_length orelse 0) > max_body_bytes) return api.sendError(&req, style, .body_too_large);
    if (expect) |value| {
        if (!std.ascii.eqlIgnoreCase(value, "100-continue")) return api.sendError(&req, style, .expectation_failed);
    }
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = if (route.method() == .POST) readBody(a, &req, expect != null) catch |err| switch (err) {
        error.WriteFailed => return error.WriteFailed,
        error.OutOfMemory => return api.sendError(&req, style, .internal),
        error.StreamTooLong => return api.sendError(&req, style, .body_too_large),
        error.ReadFailed => return api.sendError(&req, style, .bad_framing),
    } else "";
    try api.handle(io, a, service, &req, route, body);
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
