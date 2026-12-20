//! Interactive chat frontend. The service owns inference and expands any visual slot.
const std = @import("std");
const builtin = @import("builtin");
const qwen4_config = @import("qwen4_config.zig");
const chat_prompt = @import("chat_prompt.zig");
const service_api = @import("service.zig");
const Message = chat_prompt.Message;
const Media = chat_prompt.Media;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Reader = std.Io.Reader;

pub const Options = struct {
    prompt: ?[]const u8 = null,
    max_tokens: usize = 4096,
    thinking: bool = false,
};

const help =
    "/image PATH                 Attach a PNG, JPEG or PPM to the next turn\n" ++
    "/video DIR|FRAME1,FRAME2     Attach up to 64 ordered image frames (Qwen4)\n" ++
    "/think [on|off]              Show or change thinking mode\n" ++
    "/max-tokens N                Set the generation token limit\n" ++
    "/stats                      Show the last successful turn's statistics\n" ++
    "/reset                      Clear the conversation and attachments\n" ++
    "/quit                       Exit (EOF also exits)\n" ++
    "Use // to send text starting with /. The latest attachment stays active until replaced or reset.\n";
const whitespace = " \t\r\n";
const max_frames = 64;
const line_buffer_size = 64 * 1024;

/// A supplied prompt is one-shot and doesn't read stdin. Otherwise, each line is
/// a turn or command. The service may use the request and sink until generate returns.
pub fn run(io: std.Io, a: Allocator, out: *Writer, service: anytype, options: Options) !void {
    if (options.max_tokens == 0) return error.InvalidArguments;
    if (options.prompt) |prompt| {
        if (std.mem.trim(u8, prompt, whitespace).len == 0) return error.EmptyPrompt;
        var history: History = .{};
        defer history.reset(a);
        var turn: Turn = .{ .terminal = true };
        history.turn(a, out, service, options, prompt, &turn) catch |err| {
            if (@as(anyerror, err) == error.ContextLengthExceeded) try turn.writeContext(out);
            return err;
        };
        return;
    }
    var buffer: [line_buffer_size]u8 = undefined;
    var stdin = std.Io.File.stdin().readerStreaming(io, &buffer);
    try interactive(io, a, &stdin.interface, out, service, options, true);
}

fn interactive(io: std.Io, a: Allocator, in: *Reader, out: *Writer, service: anytype, initial: Options, terminal: bool) !void {
    var history: History = .{};
    defer history.reset(a);
    var options = initial;
    try out.writeAll("Interactive chat. Type /help for commands. Ctrl+C cancels generation.\n");
    while (true) {
        try out.writeAll("You: ");
        try out.flush();
        const line = in.takeDelimiter('\n') catch |err| switch (err) {
            error.ReadFailed => return err,
            error.StreamTooLong => {
                try out.writeAll("Input line is too long.\n");
                _ = in.discardDelimiterInclusive('\n') catch |discard_err| switch (discard_err) {
                    error.EndOfStream => return out.flush(),
                    error.ReadFailed => return discard_err,
                };
                continue;
            },
        } orelse {
            try out.writeByte('\n');
            return out.flush();
        };
        const trimmed = std.mem.trim(u8, line, whitespace);
        if (trimmed.len == 0) continue;
        var prompt = std.mem.trimEnd(u8, line, "\r");
        if (trimmed[0] == '/') {
            if (std.mem.startsWith(u8, trimmed, "//")) {
                prompt = trimmed[1..];
            } else {
                if (try history.command(io, a, out, &options, trimmed[1..])) return out.flush();
                continue;
            }
        }
        var turn: Turn = .{ .terminal = terminal, .show_label = true };
        history.turn(a, out, service, options, prompt, &turn) catch |err| switch (@as(anyerror, err)) {
            error.WriteFailed, error.OutOfMemory, error.TerminalRestoreFailed => return err,
            error.Canceled => try out.writeAll("\nGeneration canceled.\n"),
            error.ContextLengthExceeded => {
                try out.writeAll("\nGeneration failed: ContextLengthExceeded\n");
                try turn.writeContext(out);
            },
            else => try out.print("\nGeneration failed: {s}\n", .{@errorName(err)}),
        };
    }
}

const Turn = struct {
    terminal: bool = false,
    show_label: bool = false,
    control: service_api.Control = .{},
    usage: service_api.ContextUsage = .{},

    fn writeContext(self: *const Turn, out: *Writer) Writer.Error!void {
        if (self.usage.max_context == 0) return;
        try self.usage.format(out);
        try out.writeByte('\n');
        try out.flush();
    }
};

const Terminal = if (builtin.os.tag == .windows) WindowsTerminal else PosixTerminal;

// Own the process's console controls only while generate borrows the request.
// Signal handlers do not touch the request, its allocator, or any Zig I/O.
const PosixTerminal = struct {
    const posix = std.posix;
    const signals = [_]posix.SIG{ .INT, .TERM, .HUP, .QUIT, .TSTP };
    const Phase = enum(u8) { idle, changing, ready, terminating };
    var phase: std.atomic.Value(Phase) = .init(.idle);
    var interrupted: std.atomic.Value(bool) = .init(false);
    var pending: std.atomic.Value(u32) = .init(0);
    var saved: ?posix.termios = null;
    var previous: [signals.len]posix.Sigaction = undefined;

    fn readMode() !?posix.termios {
        var mode: posix.termios = undefined;
        while (true) switch (posix.errno(posix.system.tcgetattr(posix.STDIN_FILENO, &mode))) {
            .SUCCESS => return mode,
            .INTR => continue,
            .BADF, .NODEV, .NOTTY => return null,
            else => return error.TerminalModeUnavailable,
        };
    }

    // Also called by the fatal signal handler: only use async-signal-safe POSIX
    // operations. Blocking SIGTTOU lets us restore even if the TTY is no longer
    // in the foreground (for example during shell job control).
    fn setMode(mode: *const posix.termios) bool {
        var block = posix.sigemptyset();
        posix.sigaddset(&block, .TTOU);
        var old: posix.sigset_t = undefined;
        posix.sigprocmask(posix.SIG.BLOCK, &block, &old);
        defer posix.sigprocmask(posix.SIG.SETMASK, &old, null);
        while (true) switch (posix.errno(posix.system.tcsetattr(posix.STDIN_FILENO, .NOW, mode))) {
            .SUCCESS => return true,
            .INTR => continue,
            else => return false,
        };
    }

    fn restore() bool {
        if (saved) |*mode| return setMode(mode);
        return true;
    }

    fn cancelled(_: ?*anyopaque) bool {
        return interrupted.load(.acquire) or pending.load(.acquire) != 0;
    }

    fn onSignal(sig: posix.SIG) callconv(.c) void {
        if (sig == .INT) {
            interrupted.store(true, .release);
            return;
        }
        if (sig == .TSTP) {
            // After cancellation, restore and suspend, unless we're terminating.
            _ = pending.cmpxchgStrong(0, @backingInt(sig), .release, .monotonic);
            return;
        }
        pending.store(@backingInt(sig), .release);
        // If a terminal change is in progress, that owner restores and replays
        // the signal. Otherwise, a fatal signal can restore even if generation
        // is blocked in a backend or waiting on stdout.
        if (phase.cmpxchgStrong(.ready, .terminating, .acq_rel, .acquire) != null) return;
        const old = for (signals, previous) |s, action| {
            if (s == sig) break action;
        } else unreachable;
        if (old.handler.handler != posix.SIG.DFL) {
            phase.store(.ready, .release);
            return;
        }
        _ = restore();
        posix.sigaction(sig, &old, null);
        var unblock = posix.sigemptyset();
        posix.sigaddset(&unblock, sig);
        posix.sigprocmask(posix.SIG.UNBLOCK, &unblock, null);
        posix.raise(sig) catch {};
        if (builtin.link_libc) std.c._exit(@as(c_int, @intCast(@backingInt(sig))) + 128);
        std.process.exit(@as(u8, @intCast(@backingInt(sig))) + 128);
    }

    fn begin() !PosixTerminal {
        if (phase.cmpxchgStrong(.idle, .changing, .acq_rel, .acquire) != null) return error.ChatTerminalBusy;
        saved = readMode() catch |err| {
            phase.store(.idle, .release);
            return err;
        };
        interrupted.store(false, .monotonic);
        pending.store(0, .monotonic);
        var mask = posix.sigemptyset();
        for (signals) |sig| posix.sigaddset(&mask, sig);
        const action: posix.Sigaction = .{ .handler = .{ .handler = onSignal }, .mask = mask, .flags = 0 };
        for (signals, &previous) |sig, *old| {
            posix.sigaction(sig, &action, old);
            if (sig != .INT and old.handler.handler == posix.SIG.IGN) posix.sigaction(sig, old, null);
        }
        const guard: PosixTerminal = .{};
        if (saved) |mode| {
            var quiet = mode;
            quiet.lflag.ECHO = false;
            quiet.lflag.ECHONL = false;
            if (!setMode(&quiet)) {
                _ = try guard.end();
                return error.TerminalModeUnavailable;
            }
        }
        phase.store(.ready, .release);
        return guard;
    }

    fn end(_: PosixTerminal) !bool {
        while (phase.cmpxchgStrong(.ready, .changing, .acq_rel, .acquire)) |current| switch (current) {
            .terminating => std.atomic.spinLoopHint(),
            .changing => break,
            .idle, .ready => unreachable,
        };
        const restored = restore();
        for (signals, &previous) |sig, *old| posix.sigaction(sig, old, null);
        const signal = pending.load(.acquire);
        // Restore the original OS behavior, including the exit status for a
        // terminating signal or suspension until SIGCONT for SIGTSTP.
        defer phase.store(.idle, .release);
        if (signal != 0) try posix.raise(@fromBackingInt(@intCast(signal)));
        if (!restored) return error.TerminalRestoreFailed;
        return signal != 0 or interrupted.load(.acquire);
    }
};

const WindowsTerminal = struct {
    const win = std.os.windows;
    const Console = struct { handle: win.HANDLE, mode: u32 };
    const echo_input: u32 = 0x0004;
    extern "kernel32" fn GetConsoleMode(win.HANDLE, *u32) callconv(.winapi) win.BOOL;
    extern "kernel32" fn SetConsoleMode(win.HANDLE, u32) callconv(.winapi) win.BOOL;
    extern "kernel32" fn SetConsoleCtrlHandler(*const fn (u32) callconv(.winapi) win.BOOL, win.BOOL) callconv(.winapi) win.BOOL;

    var active: std.atomic.Value(bool) = .init(false);
    var interrupted: std.atomic.Value(bool) = .init(false);
    var console_lock: std.atomic.Mutex = .unlocked;
    var console: ?Console = null;

    fn cancelled(_: ?*anyopaque) bool {
        return interrupted.load(.acquire);
    }

    fn restore() bool {
        if (console) |c| {
            if (!SetConsoleMode(c.handle, c.mode).toBool()) return false;
            console = null;
        }
        return true;
    }

    fn onEvent(event: u32) callconv(.winapi) win.BOOL {
        interrupted.store(true, .release);
        if (event == 0 or event == 1) return .TRUE; // Ctrl+C or Ctrl+Break
        // A console-close, logoff or shutdown event can terminate us when this
        // returns; try to restore before passing it on to the default handler.
        while (!console_lock.tryLock()) std.atomic.spinLoopHint();
        defer console_lock.unlock();
        _ = restore();
        return .FALSE;
    }

    fn begin() !WindowsTerminal {
        if (active.swap(true, .acq_rel)) return error.ChatTerminalBusy;
        errdefer active.store(false, .release);
        interrupted.store(false, .monotonic);
        if (!SetConsoleCtrlHandler(onEvent, .TRUE).toBool()) return error.TerminalModeUnavailable;
        errdefer _ = SetConsoleCtrlHandler(onEvent, .FALSE);
        while (!console_lock.tryLock()) std.atomic.spinLoopHint();
        defer console_lock.unlock();
        const handle = std.Io.File.stdin().handle;
        var mode: u32 = undefined;
        if (GetConsoleMode(handle, &mode).toBool() and (mode & echo_input) != 0) {
            if (!SetConsoleMode(handle, mode & ~echo_input).toBool()) return error.TerminalModeUnavailable;
            console = .{ .handle = handle, .mode = mode };
        }
        return .{};
    }

    fn end(_: WindowsTerminal) !bool {
        defer active.store(false, .release);
        while (!console_lock.tryLock()) std.atomic.spinLoopHint();
        const restored = restore();
        console_lock.unlock();
        if (!SetConsoleCtrlHandler(onEvent, .FALSE).toBool() or !restored) return error.TerminalRestoreFailed;
        return interrupted.load(.acquire);
    }
};

const Stats = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: enum { stop, length },
    ttft: f64,
    elapsed: f64,
    accepted: usize,
    proposed: usize,

    fn write(self: Stats, out: *Writer) !void {
        const decode = self.elapsed - self.ttft;
        const rate = if (decode > 0) @as(f64, @floatFromInt(self.completion_tokens -| 1)) / decode else 0;
        try out.print("Last turn: {d} prompt tokens, {d} completion tokens ({s}), TTFT {d:.1} ms, elapsed {d:.3} s, {d:.2} tokens/s", .{
            self.prompt_tokens, self.completion_tokens, @tagName(self.finish_reason), self.ttft * 1000, self.elapsed, rate,
        });
        if (self.proposed != 0) try out.print(", speculative {d}/{d} accepted", .{ self.accepted, self.proposed });
        if (@import("observability.zig").peakRssBytes()) |bytes| try out.print(", peak RSS {d:.3} GB", .{@as(f64, @floatFromInt(bytes)) / 1e9});
        try out.writeByte('\n');
    }
};

const Stream = struct {
    out: *Writer,
    wrote: bool = false,
    control: ?*service_api.Control = null,

    fn write(context: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *Stream = @ptrCast(@alignCast(context));
        if (self.control) |control| if (control.isCancelled()) return error.Canceled;
        if (bytes.len == 0) return;
        try self.out.writeAll(bytes);
        try self.out.flush();
        self.wrote = true;
    }
};

const History = struct {
    messages: std.ArrayList(Message) = .empty,
    active: ?usize = null,
    pending: ?Media = null,
    stats: ?Stats = null,

    fn reset(self: *History, a: Allocator) void {
        for (self.messages.items) |m| {
            a.free(m.content);
            if (m.media) |media| freeMedia(a, media);
        }
        self.messages.deinit(a);
        if (self.pending) |media| freeMedia(a, media);
        self.* = .{};
    }

    // Build a borrowed request in a per-turn arena. Commit history only after
    // generation succeeds, leaving the old active attachment intact on failure.
    fn turn(self: *History, a: Allocator, out: *Writer, service: anytype, options: Options, prompt: []const u8, state: *Turn) !void {
        var turn_arena = std.heap.ArenaAllocator.init(a);
        defer turn_arena.deinit();
        const tmp = turn_arena.allocator();
        const user_index = self.messages.items.len;
        const messages = try tmp.alloc(Message, user_index + 1);
        @memcpy(messages[0..user_index], self.messages.items);
        if (self.pending != null) if (self.active) |i| {
            messages[i].media = null;
        };
        messages[user_index] = .{ .role = .user, .content = prompt, .media = self.pending };

        try self.messages.ensureUnusedCapacity(a, 2);
        const owned_prompt = try a.dupe(u8, prompt);
        errdefer a.free(owned_prompt);
        const Service = switch (@typeInfo(@TypeOf(service))) {
            .pointer => |p| p.child,
            else => @TypeOf(service),
        };
        const Request = @typeInfo(@TypeOf(Service.generate)).@"fn".param_types[2].?;
        var request: Request = .{ .messages = messages, .max_tokens = options.max_tokens, .thinking = options.thinking };
        if (@hasField(Request, "control")) request.control = &state.control;
        if (@hasField(Request, "context_usage")) request.context_usage = &state.usage;
        var stream: Stream = .{ .out = out, .control = &state.control };
        const terminal = if (state.terminal) try Terminal.begin() else null;
        if (terminal != null) state.control.probe = Terminal.cancelled;
        // Keep all errors, including writes, as values until console cleanup.
        const generation = blk: {
            if (state.show_label) {
                out.writeAll("Assistant: ") catch |err| break :blk err;
                out.flush() catch |err| break :blk err;
            }
            if (state.control.isCancelled()) break :blk error.Canceled;
            break :blk service.generate(tmp, request, .{ .context = &stream, .write = Stream.write });
        };
        if (terminal) |guard| {
            if (try guard.end()) state.control.cancelled.store(true, .release);
            state.control.probe = null;
        }
        const result = try generation;
        if (state.control.isCancelled()) return error.Canceled;
        if (!stream.wrote) try out.writeAll(result.text);
        try out.writeByte('\n');
        try out.flush();
        const answer = try a.dupe(u8, answerText(result.text, options.thinking));

        if (self.pending != null) {
            if (self.active) |i| {
                freeMedia(a, self.messages.items[i].media.?);
                self.messages.items[i].media = null;
            }
            self.active = user_index;
        }
        self.messages.appendAssumeCapacity(.{ .role = .user, .content = owned_prompt, .media = self.pending });
        self.messages.appendAssumeCapacity(.{ .role = .assistant, .content = answer });
        self.pending = null;
        self.stats = .{
            .prompt_tokens = result.prompt_tokens,
            .completion_tokens = result.completion_tokens,
            .finish_reason = switch (result.finish_reason) {
                .stop => .stop,
                .length => .length,
            },
            .ttft = result.stats.ttft,
            .elapsed = result.stats.elapsed,
            .accepted = result.stats.accepted,
            .proposed = result.stats.proposed,
        };
    }

    fn command(self: *History, io: std.Io, a: Allocator, out: *Writer, options: *Options, line: []const u8) !bool {
        const end = std.mem.indexOfAny(u8, line, whitespace) orelse line.len;
        const cmd = line[0..end];
        const arg = std.mem.trim(u8, line[end..], whitespace);
        if (std.mem.eql(u8, cmd, "image") or std.mem.eql(u8, cmd, "video")) {
            const video = std.mem.eql(u8, cmd, "video");
            if (arg.len == 0) {
                try out.writeAll(if (video) "Usage: /video DIR|FRAME1,FRAME2,...\n" else "Usage: /image PATH\n");
                return false;
            }
            const media = loadAttachment(io, a, video, arg) catch |err| switch (err) {
                error.Canceled, error.OutOfMemory => return err,
                else => {
                    try out.print("Could not stage attachment: {s}\n", .{@errorName(err)});
                    return false;
                },
            };
            if (self.pending) |old| freeMedia(a, old);
            self.pending = media;
            if (media == .video) {
                try out.print("Staged {d} video frame(s). Enter a prompt.\n", .{media.video.len});
            } else try out.writeAll("Staged image. Enter a prompt.\n");
        } else if (std.mem.eql(u8, cmd, "think")) {
            if (std.mem.eql(u8, arg, "on")) {
                options.thinking = true;
            } else if (std.mem.eql(u8, arg, "off")) {
                options.thinking = false;
            } else if (arg.len != 0) {
                try out.writeAll("Usage: /think [on|off]\n");
                return false;
            }
            try out.print("Thinking: {s}\n", .{if (options.thinking) "on" else "off"});
        } else if (std.mem.eql(u8, cmd, "max-tokens")) {
            const limit = parseTokenLimit(arg) orelse {
                try out.writeAll("Usage: /max-tokens N (1..262143)\n");
                return false;
            };
            options.max_tokens = limit;
            try out.print("Max tokens: {d}\n", .{limit});
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "quit")) {
            return true;
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "reset")) {
            self.reset(a);
            try out.writeAll("Conversation reset.\n");
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "stats")) {
            if (self.stats) |stats| try stats.write(out) else try out.writeAll("No completed turns.\n");
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "help")) {
            try out.writeAll(help);
        } else try out.writeAll("Unknown command or invalid arguments. Type /help for commands.\n");
        return false;
    }
};

fn parseTokenLimit(arg: []const u8) ?usize {
    if (arg.len == 0) return null;
    for (arg) |c| if (!std.ascii.isDigit(c)) return null;
    const n = std.fmt.parseInt(usize, arg, 10) catch return null;
    // Keep the command's range aligned with the CLI flag.
    return if (n != 0 and n < qwen4_config.max_context) n else null;
}

fn answerText(text: []const u8, thinking: bool) []const u8 {
    const close = "</think>";
    if (thinking) {
        // Both models prefill <think>; the generated stream normally starts
        // inside that tag. Don't replay reasoning as the next turn's answer.
        if (std.mem.indexOf(u8, text, close)) |i| return std.mem.trimStart(u8, text[i + close.len ..], whitespace);
        if (std.mem.startsWith(u8, text, "<think>")) return "";
    }
    return text;
}

fn freeMedia(a: Allocator, media: Media) void {
    switch (media) {
        .image => |path| a.free(path),
        .video => |frames| {
            for (frames) |path| a.free(path);
            a.free(frames);
        },
    }
}

fn requireFile(io: std.Io, path: []const u8) !void {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidMediaPath;
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    if (stat.kind != .file) return error.NotRegularFile;
}

fn isFrameName(path: []const u8) bool {
    const ext = std.fs.path.extension(path);
    for ([_][]const u8{ ".png", ".jpg", ".jpeg", ".ppm", ".pnm" }) |allowed| {
        if (std.ascii.eqlIgnoreCase(ext, allowed)) return true;
    }
    return false;
}

fn byPath(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn loadAttachment(io: std.Io, a: Allocator, video: bool, path: []const u8) !Media {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidMediaPath;
    if (!video) {
        try requireFile(io, path);
        return .{ .image = try a.dupe(u8, path) };
    }
    var frames: std.ArrayList([]const u8) = .empty;
    defer frames.deinit(a);
    errdefer for (frames.items) |frame| a.free(frame);

    if (std.mem.indexOfScalar(u8, path, ',') != null) {
        var paths = std.mem.splitScalar(u8, path, ',');
        while (paths.next()) |item| {
            const frame = std.mem.trim(u8, item, whitespace);
            if (frames.items.len >= max_frames) return error.TooManyVideoFrames;
            try requireFile(io, frame);
            try frames.ensureUnusedCapacity(a, 1);
            frames.appendAssumeCapacity(try a.dupe(u8, frame));
        }
    } else if (std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true })) |dir| {
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (!isFrameName(entry.name)) continue;
            // Some filesystems don't provide directory-entry types.
            if (entry.kind != .file and entry.kind != .unknown) continue;
            if (entry.kind == .unknown and (try dir.statFile(io, entry.name, .{ .follow_symlinks = false })).kind != .file) continue;
            if (frames.items.len >= max_frames) return error.TooManyVideoFrames;
            try frames.ensureUnusedCapacity(a, 1);
            frames.appendAssumeCapacity(try std.fs.path.join(a, &.{ path, entry.name }));
        }
        std.mem.sort([]const u8, frames.items, {}, byPath);
    } else |err| switch (err) {
        error.NotDir => {
            try requireFile(io, path);
            try frames.ensureUnusedCapacity(a, 1);
            frames.appendAssumeCapacity(try a.dupe(u8, path));
        },
        else => return err,
    }
    if (frames.items.len == 0) return error.EmptyVideoFrames;
    return .{ .video = try frames.toOwnedSlice(a) };
}

const Fake = struct {
    calls: usize = 0,
    verify: ?*const fn (usize, Request) anyerror!void = null,
    after_first_chunk: ?*const fn (usize, Request) anyerror!void = null,
    after_stream: ?*const fn (usize, Request) void = null,

    const Request = struct {
        messages: []const Message,
        max_tokens: usize,
        temperature: f32 = 0,
        top_p: f32 = 1,
        top_k: usize = 0,
        stop: []const []const u8 = &.{},
        tools: ?[]const u8 = null,
        json_object: bool = false,
        thinking: bool = false,
        control: ?*service_api.Control = null,
        context_usage: ?*service_api.ContextUsage = null,
    };
    const Sink = struct {
        context: *anyopaque,
        write: *const fn (*anyopaque, []const u8) anyerror!void,
    };
    const Result = struct {
        text: []const u8,
        prompt_tokens: usize = 8,
        completion_tokens: usize = 2,
        finish_reason: enum { stop, length } = .stop,
        stats: struct { ttft: f64 = 0.125, elapsed: f64 = 0.5, accepted: usize = 1, proposed: usize = 2 } = .{},
    };

    fn generate(self: *Fake, a: Allocator, req: Request, sink: ?Sink) !Result {
        defer self.calls += 1;
        if (self.verify) |verify| try verify(self.calls, req);
        const native = try chat_prompt.format(a, .qwen4, req.messages, req.thinking, req.tools, req.json_object);
        defer a.free(native);
        try std.testing.expect(std.mem.endsWith(u8, native, if (req.thinking) "<think>" else "<think></think>"));
        if (sink) |stream| {
            try stream.write(stream.context, "");
            try stream.write(stream.context, "live");
            if (self.after_first_chunk) |after| try after(self.calls, req);
            try stream.write(stream.context, " answer");
        }
        if (self.after_stream) |after| after(self.calls, req);
        return .{ .text = if (req.thinking) "reasoning</think> final answer" else "live answer" };
    }
};

test "one-shot streams once and does not prompt for stdin" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var service: Fake = .{ .verify = struct {
        fn check(call: usize, request: Fake.Request) !void {
            try t.expectEqual(@as(usize, 0), call);
            try t.expectEqual(@as(usize, 13), request.max_tokens);
            try t.expect(request.thinking);
            try t.expectEqual(@as(usize, 1), request.messages.len);
            try t.expectEqualStrings("/quit", request.messages[0].content);
        }
    }.check };
    try run(t.io, t.allocator, &out.writer, &service, .{ .prompt = "/quit", .thinking = true, .max_tokens = 13 });
    try t.expectEqualStrings("live answer\n", out.written());
}

test "interactive history and stats reset, quit and unterminated EOF" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var in = Reader.fixed("/stats\r\nHello\r\n//Follow\n/stats\n/reset\n/stats\nEOF turn");
    var service: Fake = .{ .verify = struct {
        fn check(call: usize, request: Fake.Request) !void {
            const messages = request.messages;
            switch (call) {
                0 => try t.expectEqualStrings("Hello", messages[0].content),
                1 => {
                    try t.expectEqual(@as(usize, 3), messages.len);
                    try t.expectEqualStrings("Hello", messages[0].content);
                    try t.expectEqual(chat_prompt.Role.assistant, messages[1].role);
                    try t.expectEqualStrings("final answer", messages[1].content);
                    try t.expectEqualStrings("/Follow", messages[2].content);
                },
                2 => {
                    try t.expectEqual(@as(usize, 1), messages.len);
                    try t.expectEqualStrings("EOF turn", messages[0].content);
                },
                else => return error.UnexpectedRequest,
            }
        }
    }.check };
    try interactive(t.io, t.allocator, &in, &out.writer, &service, .{ .thinking = true }, false);
    try t.expectEqual(@as(usize, 3), service.calls);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, out.written(), "No completed turns."));
    try t.expect(std.mem.indexOf(u8, out.written(), "TTFT 125.0 ms, elapsed 0.500 s, 2.67 tokens/s, speculative 1/2 accepted") != null);
    var quit = Reader.fixed("/quit\nnot a turn\n");
    try interactive(t.io, t.allocator, &quit, &out.writer, &service, .{}, false);
    try t.expectEqual(@as(usize, 3), service.calls);
}

test "server chat slash commands change subsequent requests, not history" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var in = Reader.fixed("/think\nfirst\n/think on\n/max-tokens 12\nsecond\n/think maybe\n" ++
        "/max-tokens 0\n/max-tokens -1\n/max-tokens 1048576\n/max-tokens 2 3\n/max-tokens\n" ++
        "/max-tokens 999999999999999999999999\nthird\n/think off\nlast\n/quit\n");
    var service: Fake = .{ .verify = struct {
        fn check(call: usize, request: Fake.Request) !void {
            try t.expectEqual(2 * call + 1, request.messages.len);
            const prompt = request.messages[2 * call].content;
            const expected = [_][]const u8{ "first", "second", "third", "last" };
            try t.expectEqualStrings(expected[call], prompt);
            try t.expectEqual(@as(usize, if (call == 0) 4096 else 12), request.max_tokens);
            try t.expectEqual(call == 1 or call == 2, request.thinking);
        }
    }.check };
    try interactive(t.io, t.allocator, &in, &out.writer, &service, .{}, false);
    try t.expectEqual(@as(usize, 4), service.calls);
    try t.expect(std.mem.indexOf(u8, out.written(), "Generation failed") == null);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, out.written(), "Thinking: off\n"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, out.written(), "Thinking: on\n"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, out.written(), "Usage: /think"));
    try t.expectEqual(@as(usize, 6), std.mem.count(u8, out.written(), "Usage: /max-tokens"));
}

test "server chat cancellation reprompts without recording the streamed turn" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var in = Reader.fixed("first\ncancel me\n/stats\nnext\n/quit\n");
    var service: Fake = .{
        .verify = struct {
            fn check(call: usize, request: Fake.Request) !void {
                try t.expect(!request.control.?.isCancelled());
                try t.expectEqual(@as(usize, if (call == 0) 1 else 3), request.messages.len);
                try t.expectEqualStrings("first", request.messages[0].content);
                if (call == 2) {
                    try t.expectEqualStrings("live answer", request.messages[1].content);
                    try t.expectEqualStrings("next", request.messages[2].content);
                }
            }
        }.check,
        .after_first_chunk = struct {
            fn interrupt(call: usize, request: Fake.Request) !void {
                if (call != 1) return;
                if (builtin.os.tag == .windows) {
                    request.control.?.cancelled.store(true, .release);
                } else {
                    try std.posix.raise(.INT);
                }
                try t.expect(request.control.?.isCancelled());
                // The next stream write must fail rather than print a second chunk.
            }
        }.interrupt,
    };
    try interactive(t.io, t.allocator, &in, &out.writer, &service, .{}, builtin.os.tag != .windows);
    try t.expectEqual(@as(usize, 3), service.calls);
    try t.expect(std.mem.indexOf(u8, out.written(), "Generation failed") == null);
    try t.expect(std.mem.indexOf(u8, out.written(), "Assistant: live\nGeneration canceled.\nYou: Last turn:") != null);
}

test "server chat context rejection reports budget and preserves history" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var in = Reader.fixed("too long\nshort\n/quit\n");
    var service: Fake = .{ .verify = struct {
        fn check(call: usize, request: Fake.Request) !void {
            try t.expectEqual(@as(usize, 1), request.messages.len);
            if (call == 0) {
                request.context_usage.?.* = .{ .prompt_tokens = 13, .requested_max_tokens = request.max_tokens, .max_context = 12 };
                return error.ContextLengthExceeded;
            }
            try t.expectEqualStrings("short", request.messages[0].content);
        }
    }.check };
    try interactive(t.io, t.allocator, &in, &out.writer, &service, .{}, false);
    try t.expectEqual(@as(usize, 2), service.calls);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, out.written(), "Generation failed"));
    try t.expect(std.mem.indexOf(u8, out.written(), "prompt_tokens (13) >= max_context (12); requested_max_tokens (4096)") != null);
}

test "stream callback flushes each nonempty chunk before returning" {
    const t = std.testing;
    const Probe = struct {
        bytes: [128]u8 = undefined,
        writer: Writer,
        flushes: usize = 0,

        fn drain(_: *Writer, _: []const []const u8, _: usize) Writer.Error!usize {
            return error.WriteFailed;
        }

        fn flush(w: *Writer) Writer.Error!void {
            const self: *@This() = @fieldParentPtr("writer", w);
            self.flushes += 1;
        }
    };
    var probe: Probe = .{ .writer = .{ .buffer = undefined, .vtable = &.{ .drain = Probe.drain, .flush = Probe.flush } } };
    probe.writer.buffer = &probe.bytes;
    var stream: Stream = .{ .out = &probe.writer };
    try Stream.write(&stream, "");
    try t.expectEqual(@as(usize, 0), probe.flushes);
    try Stream.write(&stream, "one");
    try t.expectEqual(@as(usize, 1), probe.flushes);
    try Stream.write(&stream, "two");
    try t.expectEqual(@as(usize, 2), probe.flushes);
    try t.expectEqualStrings("onetwo", probe.writer.buffer[0..probe.writer.end]);
}

test "overlong stdin lines are discarded without losing the next turn" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "stdin", .data = "1234567890123456\nOK\n/quit\n" });
    const file = try tmp.dir.openFile(t.io, "stdin", .{});
    defer file.close(t.io);
    var buffer: [8]u8 = undefined;
    var in = file.readerStreaming(t.io, &buffer);
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var service: Fake = .{ .verify = struct {
        fn check(_: usize, request: Fake.Request) !void {
            try t.expectEqual(@as(usize, 1), request.messages.len);
            try t.expectEqualStrings("OK", request.messages[0].content);
        }
    }.check };
    try interactive(t.io, t.allocator, &in.interface, &out.writer, &service, .{}, false);
    try t.expectEqual(@as(usize, 1), service.calls);
    try t.expect(std.mem.indexOf(u8, out.written(), "Input line is too long.") != null);
}

test "video directory order is lexical; explicit lists keep supplied order" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "03.JPG", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "02.png", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "notes.txt", .data = "" });
    var path_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const n = try tmp.dir.realPath(t.io, &path_buffer);
    const dir = path_buffer[0..n];
    const sorted = try loadAttachment(t.io, t.allocator, true, dir);
    defer freeMedia(t.allocator, sorted);
    try t.expectEqual(@as(usize, 2), sorted.video.len);
    try t.expectEqualStrings("02.png", std.fs.path.basename(sorted.video[0]));
    try t.expectEqualStrings("03.JPG", std.fs.path.basename(sorted.video[1]));
    const csv = try std.fmt.allocPrint(t.allocator, "{s}, {s}", .{ sorted.video[1], sorted.video[0] });
    defer t.allocator.free(csv);
    const explicit = try loadAttachment(t.io, t.allocator, true, csv);
    defer freeMedia(t.allocator, explicit);
    try t.expectEqualStrings(sorted.video[1], explicit.video[0]);
    try t.expectEqualStrings(sorted.video[0], explicit.video[1]);
    try t.expectError(error.NotRegularFile, loadAttachment(t.io, t.allocator, false, dir));
}

test "server chat failure or late cancellation preserves pending visual replacement" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var history: History = .{ .pending = .{ .image = try t.allocator.dupe(u8, "first.png") } };
    defer history.reset(t.allocator);
    var service: Fake = .{
        .verify = struct {
            fn check(call: usize, request: Fake.Request) !void {
                const m = request.messages;
                switch (call) {
                    0 => try t.expectEqualStrings("first.png", m[0].media.?.image),
                    1, 2, 3 => {
                        try t.expectEqual(@as(usize, 3), m.len);
                        try t.expectEqualStrings("first question", m[0].content);
                        try t.expect(m[0].media == null);
                        try t.expectEqualStrings("second.png", m[2].media.?.image);
                        if (call == 1) return error.ModelRejected;
                    },
                    4 => {
                        try t.expectEqual(@as(usize, 5), m.len);
                        try t.expect(m[0].media == null and m[4].media == null);
                        try t.expectEqualStrings("second.png", m[2].media.?.image);
                    },
                    else => return error.UnexpectedRequest,
                }
            }
        }.check,
        .after_stream = struct {
            fn interrupt(call: usize, request: Fake.Request) void {
                // Simulate cancellation racing with a successful generate return.
                if (call == 2) request.control.?.cancelled.store(true, .release);
            }
        }.interrupt,
    };
    var state: Turn = .{};
    try history.turn(t.allocator, &out.writer, &service, .{}, "first question", &state);
    history.pending = .{ .image = try t.allocator.dupe(u8, "second.png") };
    try t.expectError(error.ModelRejected, history.turn(t.allocator, &out.writer, &service, .{}, "failed question", &state));
    try t.expectError(error.Canceled, history.turn(t.allocator, &out.writer, &service, .{}, "canceled question", &state));
    state = .{};
    try t.expectEqual(@as(usize, 2), history.messages.items.len);
    try t.expectEqualStrings("first.png", history.messages.items[0].media.?.image);
    try t.expectEqualStrings("second.png", history.pending.?.image);
    try history.turn(t.allocator, &out.writer, &service, .{}, "second question", &state);
    try t.expect(history.pending == null);
    try history.turn(t.allocator, &out.writer, &service, .{}, "follow-up", &state);
}
