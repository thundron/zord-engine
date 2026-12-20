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
    system: ?[]const u8 = null,
    max_tokens: usize = 4096,
    thinking: bool = false,
    temperature: ?f32 = null,
    ansi: bool = false,
};

const help =
    "/image PATH                 Attach a PNG, JPEG or PPM to the next turn (drag-and-drop paths supported)\n" ++
    "/video DIR|FRAME1,FRAME2     Attach up to 64 ordered image frames (Qwen4)\n" ++
    "/system [TEXT|off]           Show, set, or clear the system prompt\n" ++
    "/temp [N]                    Show or change sampling temperature (0 = greedy)\n" ++
    "/think [on|off]              Show or change thinking mode\n" ++
    "/max-tokens N                Set the generation token limit\n" ++
    "/undo                        Remove the last turn from conversation history\n" ++
    "/retry                       Regenerate the last assistant response\n" ++
    "/context                     Show last turn's context window usage\n" ++
    "/stats                       Show the last successful turn's statistics\n" ++
    "/reset                       Clear the conversation and attachments\n" ++
    "/quit | /exit                Exit (EOF also exits)\n" ++
    "Multi-line: paste directly, end a line with \\, or wrap a block in \"\"\". Use // to send text starting with /.\n";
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

const paste_start = "\x1b[200~";
const paste_end = "\x1b[201~";
const paste_enable = "\x1b[?2004h";
const paste_disable = "\x1b[?2004l";
const ansi_dim = "\x1b[2m";
const ansi_reset = "\x1b[0m";

const ReadPrompt = union(enum) {
    eof,
    too_long,
    line: []u8,
};

fn readPrompt(a: Allocator, in: *Reader, out: *Writer, interactive_tty: bool) !ReadPrompt {
    const raw = in.takeDelimiter('\n') catch |err| switch (err) {
        error.ReadFailed => return err,
        error.StreamTooLong => {
            try out.writeAll("Input line is too long.\n");
            _ = in.discardDelimiterInclusive('\n') catch |discard_err| switch (discard_err) {
                error.EndOfStream => return .eof,
                error.ReadFailed => return discard_err,
            };
            return .too_long;
        },
    } orelse return .eof;

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    const first = std.mem.trimEnd(u8, raw, "\r");

    // 1. Bracketed paste (\x1b[200~ ... \x1b[201~) collapses multi-line pastes into one prompt.
    if (std.mem.find(u8, first, paste_start)) |start_idx| {
        const after_start = first[start_idx + paste_start.len ..];
        try buf.appendSlice(a, first[0..start_idx]);
        if (std.mem.find(u8, after_start, paste_end)) |end_idx| {
            try buf.appendSlice(a, after_start[0..end_idx]);
            try buf.appendSlice(a, after_start[end_idx + paste_end.len ..]);
            return .{ .line = try buf.toOwnedSlice(a) };
        }
        try buf.appendSlice(a, after_start);
        while (true) {
            const next_raw = in.takeDelimiter('\n') catch |err| switch (err) {
                error.ReadFailed => return err,
                error.StreamTooLong => return .too_long,
            } orelse break;
            const next = std.mem.trimEnd(u8, next_raw, "\r");
            try buf.append(a, '\n');
            if (std.mem.find(u8, next, paste_end)) |end_idx| {
                try buf.appendSlice(a, next[0..end_idx]);
                try buf.appendSlice(a, next[end_idx + paste_end.len ..]);
                break;
            }
            try buf.appendSlice(a, next);
        }
        return .{ .line = try buf.toOwnedSlice(a) };
    }

    // 2. Triple-quote fenced multi-line block (""").
    const trimmed_first = std.mem.trim(u8, first, " \t");
    if (std.mem.startsWith(u8, trimmed_first, "\"\"\"")) {
        const rest = trimmed_first[3..];
        if (rest.len >= 3 and std.mem.endsWith(u8, rest, "\"\"\"")) {
            return .{ .line = try a.dupe(u8, rest[0 .. rest.len - 3]) };
        }
        if (rest.len != 0) try buf.appendSlice(a, rest);
        while (true) {
            if (interactive_tty) {
                try out.writeAll("... ");
                try out.flush();
            }
            const next_raw = in.takeDelimiter('\n') catch |err| switch (err) {
                error.ReadFailed => return err,
                error.StreamTooLong => return .too_long,
            } orelse break;
            const next = std.mem.trimEnd(u8, next_raw, "\r");
            if (std.mem.eql(u8, std.mem.trim(u8, next, " \t"), "\"\"\"")) break;
            if (buf.items.len != 0) try buf.append(a, '\n');
            try buf.appendSlice(a, next);
        }
        return .{ .line = try buf.toOwnedSlice(a) };
    }

    // 3. Trailing backslash (\) line continuation.
    if (first.len > 0 and first[first.len - 1] == '\\') {
        try buf.appendSlice(a, first[0 .. first.len - 1]);
        while (true) {
            if (interactive_tty) {
                try out.writeAll("... ");
                try out.flush();
            }
            const next_raw = in.takeDelimiter('\n') catch |err| switch (err) {
                error.ReadFailed => return err,
                error.StreamTooLong => return .too_long,
            } orelse break;
            const next = std.mem.trimEnd(u8, next_raw, "\r");
            try buf.append(a, '\n');
            if (next.len > 0 and next[next.len - 1] == '\\') {
                try buf.appendSlice(a, next[0 .. next.len - 1]);
                continue;
            }
            try buf.appendSlice(a, next);
            break;
        }
        return .{ .line = try buf.toOwnedSlice(a) };
    }

    return .{ .line = try a.dupe(u8, first) };
}

fn interactive(io: std.Io, a: Allocator, in: *Reader, out: *Writer, service: anytype, initial: Options, terminal: bool) !void {
    var history: History = .{};
    defer history.reset(a);
    var options = initial;
    if (initial.system) |sys| history.system = try a.dupe(u8, sys);
    const use_paste = terminal and options.ansi and builtin.os.tag != .windows;
    defer if (use_paste) {
        out.writeAll(paste_disable) catch {};
        out.flush() catch {};
    };
    try out.writeAll("Interactive chat. Type /help for commands. Ctrl+C cancels generation.\n");
    while (true) {
        if (use_paste) try out.writeAll(paste_enable);
        try out.writeAll("You: ");
        try out.flush();
        const read = try readPrompt(a, in, out, terminal);
        if (use_paste) {
            try out.writeAll(paste_disable);
            try out.flush();
        }
        const owned_line = switch (read) {
            .eof => {
                try out.writeByte('\n');
                return out.flush();
            },
            .too_long => continue,
            .line => |s| s,
        };
        defer a.free(owned_line);
        const trimmed = std.mem.trim(u8, owned_line, whitespace);
        if (trimmed.len == 0) continue;
        var prompt: []const u8 = owned_line;
        var retry_buf: ?[]u8 = null;
        defer if (retry_buf) |rb| a.free(rb);
        if (trimmed[0] == '/' and std.mem.indexOfScalar(u8, owned_line, '\n') == null) {
            if (std.mem.startsWith(u8, trimmed, "//")) {
                prompt = trimmed[1..];
            } else {
                switch (try history.command(io, a, out, &options, trimmed[1..])) {
                    .quit => return out.flush(),
                    .handled => continue,
                    .retry => |last_prompt| {
                        retry_buf = last_prompt;
                        prompt = last_prompt;
                    },
                }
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
    dim_think: bool = false,
    in_think: bool = false,
    think_done: bool = false,
    tail: [7]u8 = undefined,
    tail_len: usize = 0,

    const close_tag = "</think>";

    fn write(context: *anyopaque, bytes: []const u8) anyerror!void {
        const self: *Stream = @ptrCast(@alignCast(context));
        if (self.control) |control| if (control.isCancelled()) return error.Canceled;
        if (bytes.len == 0) return;
        if (!self.dim_think or self.think_done) {
            try self.out.writeAll(bytes);
            try self.out.flush();
            self.wrote = true;
            return;
        }
        if (!self.in_think) {
            try self.out.writeAll(ansi_dim ++ "<think>\n");
            self.in_think = true;
        }
        // Scan tail + bytes for "</think>" across arbitrary chunk splits.
        var combined_buf: [512]u8 = undefined;
        var rest = bytes;
        while (rest.len > 0) {
            const take = @min(rest.len, combined_buf.len - self.tail_len);
            @memcpy(combined_buf[0..self.tail_len], self.tail[0..self.tail_len]);
            @memcpy(combined_buf[self.tail_len..][0..take], rest[0..take]);
            const slice = combined_buf[0 .. self.tail_len + take];
            rest = rest[take..];
            if (std.mem.find(u8, slice, close_tag)) |idx| {
                try self.out.writeAll(slice[0..idx]);
                try self.out.writeAll("\n</think>" ++ ansi_reset ++ "\n");
                const after = std.mem.trimStart(u8, slice[idx + close_tag.len ..], " \t\r\n");
                if (after.len > 0) try self.out.writeAll(after);
                if (rest.len > 0) try self.out.writeAll(rest);
                self.tail_len = 0;
                self.in_think = false;
                self.think_done = true;
                break;
            }
            const keep = @min(slice.len, self.tail.len);
            const flush_len = slice.len - keep;
            if (flush_len > 0) try self.out.writeAll(slice[0..flush_len]);
            @memcpy(self.tail[0..keep], slice[flush_len..]);
            self.tail_len = keep;
        }
        try self.out.flush();
        self.wrote = true;
    }

    fn finish(self: *Stream) Writer.Error!void {
        if (self.tail_len > 0) {
            try self.out.writeAll(self.tail[0..self.tail_len]);
            self.tail_len = 0;
        }
        if (self.in_think) {
            try self.out.writeAll(ansi_reset);
            self.in_think = false;
        }
    }
};

const CommandAction = union(enum) {
    handled,
    quit,
    retry: []u8,
};

const History = struct {
    system: ?[]u8 = null,
    messages: std.ArrayList(Message) = .empty,
    active: ?usize = null,
    pending: ?Media = null,
    stats: ?Stats = null,
    last_usage: ?service_api.ContextUsage = null,

    fn reset(self: *History, a: Allocator) void {
        if (self.system) |sys| a.free(sys);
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
        const sys_text: ?[]const u8 = self.system orelse options.system;
        const sys_offset: usize = if (sys_text != null) 1 else 0;
        const user_index = self.messages.items.len;
        const messages = try tmp.alloc(Message, sys_offset + user_index + 1);
        if (sys_text) |sys| messages[0] = .{ .role = .system, .content = sys };
        @memcpy(messages[sys_offset .. sys_offset + user_index], self.messages.items);
        if (self.pending != null) if (self.active) |i| {
            messages[sys_offset + i].media = null;
        };
        messages[sys_offset + user_index] = .{ .role = .user, .content = prompt, .media = self.pending };

        try self.messages.ensureUnusedCapacity(a, 2);
        const owned_prompt = try a.dupe(u8, prompt);
        errdefer a.free(owned_prompt);
        const Service = switch (@typeInfo(@TypeOf(service))) {
            .pointer => |p| p.child,
            else => @TypeOf(service),
        };
        const Request = @typeInfo(@TypeOf(Service.generate)).@"fn".param_types[2].?;
        var request: Request = .{ .messages = messages, .max_tokens = options.max_tokens, .thinking = options.thinking };
        if (@hasDecl(Service, "defaultSampling")) {
            const s = service.defaultSampling();
            if (@hasField(Request, "temperature")) request.temperature = s.temperature;
            if (@hasField(Request, "top_p")) request.top_p = s.top_p;
            if (@hasField(Request, "top_k")) request.top_k = s.top_k;
            if (@hasField(Request, "min_p")) request.min_p = s.min_p;
            if (@hasField(Request, "presence_penalty")) request.presence_penalty = s.presence_penalty;
            if (@hasField(Request, "frequency_penalty")) request.frequency_penalty = s.frequency_penalty;
            if (@hasField(Request, "repetition_penalty")) request.repetition_penalty = s.repetition_penalty;
        }
        if (options.temperature) |temp| if (@hasField(Request, "temperature")) {
            request.temperature = temp;
        };
        if (@hasField(Request, "control")) request.control = &state.control;
        if (@hasField(Request, "context_usage")) request.context_usage = &state.usage;
        var stream: Stream = .{
            .out = out,
            .control = &state.control,
            .dim_think = options.thinking and options.ansi and state.show_label,
        };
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
        stream.finish() catch {};
        const result = try generation;
        if (state.control.isCancelled()) return error.Canceled;
        if (!stream.wrote) try out.writeAll(result.text);
        try out.writeByte('\n');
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
        const turn_stats: Stats = .{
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
        self.stats = turn_stats;
        if (state.usage.max_context != 0) self.last_usage = state.usage;
        if (options.ansi and state.terminal and state.show_label) {
            const decode = turn_stats.elapsed - turn_stats.ttft;
            const rate = if (decode > 0) @as(f64, @floatFromInt(turn_stats.completion_tokens -| 1)) / decode else 0;
            try out.print(ansi_dim ++ "[{d} prompt + {d} gen | TTFT {d:.0} ms | {d:.1} tok/s]" ++ ansi_reset ++ "\n", .{
                turn_stats.prompt_tokens, turn_stats.completion_tokens, turn_stats.ttft * 1000, rate,
            });
        }
        try out.flush();
    }

    fn command(self: *History, io: std.Io, a: Allocator, out: *Writer, options: *Options, line: []const u8) !CommandAction {
        const end = std.mem.indexOfAny(u8, line, whitespace) orelse line.len;
        const cmd = line[0..end];
        const arg = std.mem.trim(u8, line[end..], whitespace);
        if (std.mem.eql(u8, cmd, "image") or std.mem.eql(u8, cmd, "video")) {
            const video = std.mem.eql(u8, cmd, "video");
            if (arg.len == 0) {
                try out.writeAll(if (video) "Usage: /video DIR|FRAME1,FRAME2,...\n" else "Usage: /image PATH\n");
                return .handled;
            }
            const media = loadAttachment(io, a, video, arg) catch |err| switch (err) {
                error.Canceled, error.OutOfMemory => return err,
                else => {
                    try out.print("Could not stage attachment: {s}\n", .{@errorName(err)});
                    return .handled;
                },
            };
            if (self.pending) |old| freeMedia(a, old);
            self.pending = media;
            if (media == .video) {
                try out.print("Staged {d} video frame(s). Enter a prompt.\n", .{media.video.len});
            } else try out.writeAll("Staged image. Enter a prompt.\n");
        } else if (std.mem.eql(u8, cmd, "system")) {
            if (arg.len == 0) {
                if (self.system) |sys| {
                    try out.print("System prompt: {s}\n", .{sys});
                } else try out.writeAll("System prompt: (none)\n");
            } else if (std.mem.eql(u8, arg, "off") or std.mem.eql(u8, arg, "clear")) {
                if (self.system) |old| a.free(old);
                self.system = null;
                options.system = null;
                try out.writeAll("System prompt cleared.\n");
            } else {
                const copy = try a.dupe(u8, arg);
                if (self.system) |old| a.free(old);
                self.system = copy;
                try out.writeAll("System prompt updated.\n");
            }
        } else if (std.mem.eql(u8, cmd, "temp") or std.mem.eql(u8, cmd, "temperature")) {
            if (arg.len == 0) {
                if (options.temperature) |t| {
                    try out.print("Temperature: {d:.3}\n", .{t});
                } else try out.writeAll("Temperature: model default\n");
            } else {
                const parsed = std.fmt.parseFloat(f32, arg) catch {
                    try out.writeAll("Usage: /temp [N] (finite >= 0)\n");
                    return .handled;
                };
                if (!std.math.isFinite(parsed) or parsed < 0) {
                    try out.writeAll("Usage: /temp [N] (finite >= 0)\n");
                    return .handled;
                }
                options.temperature = parsed;
                try out.print("Temperature: {d:.3}\n", .{parsed});
            }
        } else if (std.mem.eql(u8, cmd, "think")) {
            if (std.mem.eql(u8, arg, "on")) {
                options.thinking = true;
            } else if (std.mem.eql(u8, arg, "off")) {
                options.thinking = false;
            } else if (arg.len != 0) {
                try out.writeAll("Usage: /think [on|off]\n");
                return .handled;
            }
            try out.print("Thinking: {s}\n", .{if (options.thinking) "on" else "off"});
        } else if (std.mem.eql(u8, cmd, "max-tokens")) {
            const limit = parseTokenLimit(arg) orelse {
                try out.writeAll("Usage: /max-tokens N (1..262143)\n");
                return .handled;
            };
            options.max_tokens = limit;
            try out.print("Max tokens: {d}\n", .{limit});
        } else if (arg.len == 0 and (std.mem.eql(u8, cmd, "undo") or std.mem.eql(u8, cmd, "retry"))) {
            const is_retry = std.mem.eql(u8, cmd, "retry");
            if (self.messages.items.len < 2) {
                try out.writeAll("No completed turns to undo.\n");
                return .handled;
            }
            const assistant_msg = self.messages.pop().?;
            const user_msg = self.messages.pop().?;
            a.free(assistant_msg.content);
            if (assistant_msg.media) |m| freeMedia(a, m);
            if (self.active) |idx| if (idx >= self.messages.items.len) {
                self.active = null;
            };
            if (is_retry) {
                if (user_msg.media) |m| {
                    if (self.pending) |old| freeMedia(a, old);
                    self.pending = m;
                }
                return .{ .retry = @constCast(user_msg.content) };
            }
            a.free(user_msg.content);
            if (user_msg.media) |m| freeMedia(a, m);
            try out.writeAll("Removed last turn.\n");
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "context")) {
            if (self.last_usage) |u| {
                try u.format(out);
                try out.writeByte('\n');
            } else if (self.stats) |s| {
                try out.print("Context: {d} prompt + {d} completion = {d} tokens\n", .{
                    s.prompt_tokens, s.completion_tokens, s.prompt_tokens + s.completion_tokens,
                });
            } else try out.writeAll("No completed turns.\n");
        } else if (arg.len == 0 and (std.mem.eql(u8, cmd, "quit") or std.mem.eql(u8, cmd, "exit"))) {
            return .quit;
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "reset")) {
            const saved_sys = self.system;
            self.system = null;
            self.reset(a);
            self.system = saved_sys;
            try out.writeAll("Conversation reset.\n");
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "stats")) {
            if (self.stats) |stats| try stats.write(out) else try out.writeAll("No completed turns.\n");
        } else if (arg.len == 0 and std.mem.eql(u8, cmd, "help")) {
            try out.writeAll(help);
        } else try out.writeAll("Unknown command or invalid arguments. Type /help for commands.\n");
        return .handled;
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

fn unescapePath(a: Allocator, raw: []const u8) ![]u8 {
    var s = std.mem.trim(u8, raw, whitespace);
    if (s.len >= 2 and ((s[0] == '\'' and s[s.len - 1] == '\'') or (s[0] == '"' and s[s.len - 1] == '"'))) {
        return a.dupe(u8, s[1 .. s.len - 1]);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        if (builtin.os.tag != .windows and s[i] == '\\' and i + 1 < s.len) {
            const next = s[i + 1];
            if (next == ' ' or next == '\\' or next == '\'' or next == '"' or next == '(' or next == ')' or next == '[' or next == ']') {
                try out.append(a, next);
                i += 1;
                continue;
            }
        }
        try out.append(a, s[i]);
    }
    return out.toOwnedSlice(a);
}

fn loadAttachment(io: std.Io, a: Allocator, video: bool, raw_path: []const u8) !Media {
    const path = try unescapePath(a, raw_path);
    defer a.free(path);
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidMediaPath;
    if (!video) {
        try requireFile(io, path);
        return .{ .image = try a.dupe(u8, path) };
    }
    var frames: std.ArrayList([]const u8) = .empty;
    defer frames.deinit(a);
    errdefer for (frames.items) |frame| a.free(frame);

    if (std.mem.indexOfScalar(u8, raw_path, ',') != null) {
        var paths = std.mem.splitScalar(u8, raw_path, ',');
        while (paths.next()) |item| {
            const frame = try unescapePath(a, item);
            errdefer a.free(frame);
            if (frames.items.len >= max_frames) return error.TooManyVideoFrames;
            try requireFile(io, frame);
            try frames.ensureUnusedCapacity(a, 1);
            frames.appendAssumeCapacity(frame);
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

test "chat multi-line paste, blocks, slash commands (/system /temp /undo /retry /context /exit), dim thinking, and escaped paths" {
    const t = std.testing;
    const a = t.allocator;

    // 1. Multi-line input: bracketed paste, """ fence, and trailing \ continuation
    {
        var out: Writer.Allocating = .init(a);
        defer out.deinit();
        var in = Reader.fixed(
            paste_start ++ "line one\nline two" ++ paste_end ++ "\n" ++
                "\"\"\"\nfn main() {}\nreturn 0;\n\"\"\"\n" ++
                "hello \\\nworld\n",
        );
        const p1 = try readPrompt(a, &in, &out.writer, false);
        defer a.free(p1.line);
        try t.expectEqualStrings("line one\nline two", p1.line);

        const p2 = try readPrompt(a, &in, &out.writer, false);
        defer a.free(p2.line);
        try t.expectEqualStrings("fn main() {}\nreturn 0;", p2.line);

        const p3 = try readPrompt(a, &in, &out.writer, false);
        defer a.free(p3.line);
        try t.expectEqualStrings("hello \nworld", p3.line);
    }

    // 2. Dimmed <think>...</think> streaming across arbitrary chunk splits
    {
        var out: Writer.Allocating = .init(a);
        defer out.deinit();
        var s: Stream = .{ .out = &out.writer, .dim_think = true };
        try Stream.write(&s, "step 1</th");
        try Stream.write(&s, "ink>\n\nFinal answer!");
        try s.finish();
        try t.expectEqualStrings(ansi_dim ++ "<think>\nstep 1\n</think>" ++ ansi_reset ++ "\nFinal answer!", out.written());
    }

    // 3. Drag-and-drop path unescaping
    {
        const q1 = try unescapePath(a, "'/tmp/my photo.png'");
        defer a.free(q1);
        try t.expectEqualStrings("/tmp/my photo.png", q1);
        const q2 = try unescapePath(a, "\"/tmp/my photo.png\"");
        defer a.free(q2);
        try t.expectEqualStrings("/tmp/my photo.png", q2);
        if (builtin.os.tag != .windows) {
            const q3 = try unescapePath(a, "/tmp/my\\ photo\\ \\(1\\).png");
            defer a.free(q3);
            try t.expectEqualStrings("/tmp/my photo (1).png", q3);
        }
    }

    // 4. Interactive /system, /temp, /context, /undo, /retry, /exit
    {
        var out: Writer.Allocating = .init(a);
        defer out.deinit();
        var in = Reader.fixed("/system Be brief.\n/temp 0.6\nhello\n/context\n/retry\n/undo\n/exit\nignored\n");
        var service: Fake = .{ .verify = struct {
            fn check(call: usize, req: Fake.Request) !void {
                try t.expectEqual(@as(f32, 0.6), req.temperature);
                try t.expectEqual(@as(usize, 2), req.messages.len);
                try t.expectEqual(chat_prompt.Role.system, req.messages[0].role);
                try t.expectEqualStrings("Be brief.", req.messages[0].content);
                try t.expectEqualStrings("hello", req.messages[1].content);
                try t.expect(call <= 1);
            }
        }.check };
        try interactive(t.io, a, &in, &out.writer, &service, .{}, false);
        try t.expectEqual(@as(usize, 2), service.calls);
        try t.expect(std.mem.find(u8, out.written(), "System prompt updated.") != null);
        try t.expect(std.mem.find(u8, out.written(), "Temperature: 0.600") != null);
        try t.expect(std.mem.find(u8, out.written(), "Context: 8 prompt + 2 completion = 10 tokens") != null);
        try t.expect(std.mem.find(u8, out.written(), "Removed last turn.") != null);
    }
}
