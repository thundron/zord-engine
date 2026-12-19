//! Interactive chat frontend. The service owns inference and expands any visual slot.
const std = @import("std");
const chat_prompt = @import("chat_prompt.zig");
const Message = chat_prompt.Message;
const Media = chat_prompt.Media;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Reader = std.Io.Reader;

pub const Options = struct {
    prompt: ?[]const u8 = null,
    max_tokens: usize = 64,
    thinking: bool = false,
};

const help =
    "/image PATH                 Attach a PNG, JPEG or PPM to the next turn\n" ++
    "/video DIR|FRAME1,FRAME2     Attach up to 64 ordered image frames (Qwen4)\n" ++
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
        try history.turn(a, out, service, options, prompt);
        return;
    }
    var buffer: [line_buffer_size]u8 = undefined;
    var stdin = std.Io.File.stdin().readerStreaming(io, &buffer);
    try interactive(io, a, &stdin.interface, out, service, options);
}

fn interactive(io: std.Io, a: Allocator, in: *Reader, out: *Writer, service: anytype, options: Options) !void {
    var history: History = .{};
    defer history.reset(a);
    try out.writeAll("Interactive chat. Type /help for commands.\n");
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
                if (try history.command(io, a, out, trimmed[1..])) return out.flush();
                continue;
            }
        }
        try out.writeAll("Assistant: ");
        try out.flush();
        history.turn(a, out, service, options, prompt) catch |err| switch (@as(anyerror, err)) {
            error.WriteFailed, error.Canceled, error.OutOfMemory => return err,
            else => try out.print("\nGeneration failed: {s}\n", .{@errorName(err)}),
        };
    }
}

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

    fn write(context: *anyopaque, bytes: []const u8) anyerror!void {
        if (bytes.len == 0) return;
        const self: *Stream = @ptrCast(@alignCast(context));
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
    fn turn(self: *History, a: Allocator, out: *Writer, service: anytype, options: Options, prompt: []const u8) !void {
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
        var stream: Stream = .{ .out = out };
        const result = try service.generate(tmp, .{
            .messages = messages,
            .max_tokens = options.max_tokens,
            .thinking = options.thinking,
        }, .{ .context = &stream, .write = Stream.write });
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

    fn command(self: *History, io: std.Io, a: Allocator, out: *Writer, line: []const u8) !bool {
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
            try stream.write(stream.context, " answer");
        }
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
    try interactive(t.io, t.allocator, &in, &out.writer, &service, .{ .thinking = true });
    try t.expectEqual(@as(usize, 3), service.calls);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, out.written(), "No completed turns."));
    try t.expect(std.mem.indexOf(u8, out.written(), "TTFT 125.0 ms, elapsed 0.500 s, 2.67 tokens/s, speculative 1/2 accepted") != null);
    var quit = Reader.fixed("/quit\nnot a turn\n");
    try interactive(t.io, t.allocator, &quit, &out.writer, &service, .{});
    try t.expectEqual(@as(usize, 3), service.calls);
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
    try interactive(t.io, t.allocator, &in.interface, &out.writer, &service, .{});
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

test "failed generation preserves history and pending replacement; follow-ups keep one visual" {
    const t = std.testing;
    var out: Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var history: History = .{ .pending = .{ .image = try t.allocator.dupe(u8, "first.png") } };
    defer history.reset(t.allocator);
    var service: Fake = .{ .verify = struct {
        fn check(call: usize, request: Fake.Request) !void {
            const m = request.messages;
            switch (call) {
                0 => try t.expectEqualStrings("first.png", m[0].media.?.image),
                1, 2 => {
                    try t.expectEqual(@as(usize, 3), m.len);
                    try t.expectEqualStrings("first question", m[0].content);
                    try t.expect(m[0].media == null);
                    try t.expectEqualStrings("second.png", m[2].media.?.image);
                    if (call == 1) return error.ModelRejected;
                },
                3 => {
                    try t.expectEqual(@as(usize, 5), m.len);
                    try t.expect(m[0].media == null and m[4].media == null);
                    try t.expectEqualStrings("second.png", m[2].media.?.image);
                },
                else => return error.UnexpectedRequest,
            }
        }
    }.check };
    try history.turn(t.allocator, &out.writer, &service, .{}, "first question");
    history.pending = .{ .image = try t.allocator.dupe(u8, "second.png") };
    try t.expectError(error.ModelRejected, history.turn(t.allocator, &out.writer, &service, .{}, "failed question"));
    try t.expectEqual(@as(usize, 2), history.messages.items.len);
    try t.expectEqualStrings("first.png", history.messages.items[0].media.?.image);
    try t.expectEqualStrings("second.png", history.pending.?.image);
    try history.turn(t.allocator, &out.writer, &service, .{}, "second question");
    try t.expect(history.pending == null);
    try history.turn(t.allocator, &out.writer, &service, .{}, "follow-up");
}
