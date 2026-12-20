//! Host-side tokenizer loading, chat prompt rendering, and OpenAI-compatible
//! HTTP/1.1 serving for ZordIR v2 sessions (`zord-v2 serve` and `zord-v2 chat`).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const net = Io.net;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const v2 = @import("v2");
const ValueId = v2.ir.ValueId;

pub const EosSet = struct {
    ids: [8]u32 = undefined,
    len: usize = 0,

    pub fn contains(self: EosSet, id: u32) bool {
        for (self.ids[0..self.len]) |eos| if (eos == id) return true;
        return false;
    }

    pub fn add(self: *EosSet, id: u32) void {
        if (self.len >= self.ids.len or self.contains(id)) return;
        self.ids[self.len] = id;
        self.len += 1;
    }
};

pub const LoadedTokenizer = struct {
    tok: Tokenizer,
    eos: EosSet,

    pub fn deinit(self: *LoadedTokenizer) void {
        self.tok.deinit();
    }

    pub fn load(a: Allocator, io: Io, model_path: []const u8, explicit_path: ?[]const u8) !LoadedTokenizer {
        const path = try resolveTokenizerPath(a, io, model_path, explicit_path);
        defer a.free(path);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 * 1024 * 1024));
        defer a.free(bytes);
        var tok = try Tokenizer.init(a, bytes);
        errdefer tok.deinit();
        var eos: EosSet = .{};
        for ([_][]const u8{ "<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "</s>", "<|eot_id|>" }) |marker| {
            const ids = tok.encode(a, marker) catch continue;
            defer a.free(ids);
            if (ids.len == 1) eos.add(ids[0]);
        }
        return .{ .tok = tok, .eos = eos };
    }
};

fn resolveTokenizerPath(a: Allocator, io: Io, model_path: []const u8, explicit_path: ?[]const u8) ![]u8 {
    if (explicit_path) |p| {
        const st = try Io.Dir.cwd().statFile(io, p, .{});
        if (st.kind == .directory) return std.fs.path.join(a, &.{ p, "tokenizer.json" });
        return a.dupe(u8, p);
    }
    const st = Io.Dir.cwd().statFile(io, model_path, .{}) catch return error.TokenizerNotFound;
    const base_dir = if (st.kind == .directory) model_path else (std.fs.path.dirname(model_path) orelse ".");
    const candidate = try std.fs.path.join(a, &.{ base_dir, "tokenizer.json" });
    Io.Dir.cwd().access(io, candidate, .{}) catch {
        a.free(candidate);
        return error.TokenizerNotFound;
    };
    return candidate;
}

pub const Message = struct {
    role: []const u8,
    content: []const u8,
};

pub fn renderChatMl(a: Allocator, messages: []const Message) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (messages) |m| {
        try out.appendSlice(a, "<|im_start|>");
        try out.appendSlice(a, m.role);
        try out.append(a, '\n');
        try out.appendSlice(a, m.content);
        try out.appendSlice(a, "<|im_end|>\n");
    }
    try out.appendSlice(a, "<|im_start|>assistant\n");
    return out.toOwnedSlice(a);
}

pub const ServeOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    model_id: []const u8,
    max_context: u32,
};

pub fn generateText(
    a: Allocator,
    session: *v2.runtime.Session,
    token_id: ValueId,
    position_id: ?ValueId,
    tok: *const LoadedTokenizer,
    prompt_text: []const u8,
    max_tokens: u32,
    max_context: u32,
) !struct { text: []u8, prompt_tokens: usize, completion_tokens: usize, finish_reason: []const u8 } {
    const prompt_ids = try tok.tok.encode(a, prompt_text);
    defer a.free(prompt_ids);
    if (prompt_ids.len == 0) return error.EmptyPrompt;
    if (prompt_ids.len >= max_context) return error.ContextExceeded;

    session.reset();
    _ = try session.prefill(prompt_ids);
    const budget: usize = @min(@as(usize, max_tokens), @as(usize, max_context) - prompt_ids.len);
    var gen: std.ArrayList(u32) = .empty;
    defer gen.deinit(a);

    var finish_reason: []const u8 = "length";
    var next = try session.greedyToken();
    var step_idx: usize = 0;
    while (step_idx < budget) : (step_idx += 1) {
        if (tok.eos.contains(next)) {
            finish_reason = "stop";
            break;
        }
        try gen.append(a, next);
        if (step_idx + 1 >= budget) break;
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, next, .little);
        try session.upload(token_id, &bytes);
        if (position_id) |pos_id| {
            std.mem.writeInt(u32, &bytes, @intCast(prompt_ids.len + step_idx), .little);
            try session.upload(pos_id, &bytes);
        }
        _ = try session.step();
        next = try session.greedyToken();
    }
    const text = try tok.tok.decode(a, gen.items);
    return .{
        .text = text,
        .prompt_tokens = prompt_ids.len,
        .completion_tokens = gen.items.len,
        .finish_reason = finish_reason,
    };
}

pub fn runChat(
    a: Allocator,
    io: Io,
    out: *Io.Writer,
    session: *v2.runtime.Session,
    token_id: ValueId,
    position_id: ?ValueId,
    tok: *const LoadedTokenizer,
    prompt: ?[]const u8,
    max_tokens: u32,
    max_context: u32,
) !void {
    if (prompt) |user_text| {
        const rendered = try renderChatMl(a, &.{.{ .role = "user", .content = user_text }});
        defer a.free(rendered);
        const res = try generateText(a, session, token_id, position_id, tok, rendered, max_tokens, max_context);
        defer a.free(res.text);
        try out.writeAll(res.text);
        if (res.text.len == 0 or res.text[res.text.len - 1] != '\n') try out.writeByte('\n');
        return;
    }

    var history: std.ArrayList(Message) = .empty;
    defer {
        for (history.items) |m| a.free(m.content);
        history.deinit(a);
    }
    var in_buf: [4096]u8 = undefined;
    var stdin = Io.File.stdin().readerStreaming(io, &in_buf);
    while (true) {
        try out.writeAll("> ");
        try out.flush();
        const line = (try stdin.interface.takeDelimiter('\n')) orelse break;
        const trimmed = std.mem.trim(u8, line, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "/exit") or std.mem.eql(u8, trimmed, "/quit")) break;
        try history.append(a, .{ .role = "user", .content = try a.dupe(u8, trimmed) });
        const rendered = try renderChatMl(a, history.items);
        defer a.free(rendered);
        const res = try generateText(a, session, token_id, position_id, tok, rendered, max_tokens, max_context);
        try history.append(a, .{ .role = "assistant", .content = res.text });
        try out.writeAll(res.text);
        if (res.text.len == 0 or res.text[res.text.len - 1] != '\n') try out.writeByte('\n');
        try out.flush();
    }
}

pub fn runServer(
    a: Allocator,
    io: Io,
    out: *Io.Writer,
    session: *v2.runtime.Session,
    token_id: ValueId,
    position_id: ?ValueId,
    tok: *const LoadedTokenizer,
    opt: ServeOptions,
) !void {
    const host = if (std.mem.eql(u8, opt.host, "localhost")) "127.0.0.1" else opt.host;
    const addr = try net.IpAddress.parse(host, opt.port);
    var listener = try addr.listen(io, .{ .reuse_address = true, .kernel_backlog = 32 });
    defer listener.deinit(io);
    try out.print("zord-v2 serving {s} on http://{s}:{d}\n", .{ opt.model_id, host, opt.port });
    try out.flush();

    while (true) {
        var stream = listener.accept(io) catch continue;
        defer stream.close(io);
        handleConnection(a, io, &stream, session, token_id, position_id, tok, opt) catch {};
    }
}

fn handleConnection(
    a: Allocator,
    io: Io,
    stream: *net.Stream,
    session: *v2.runtime.Session,
    token_id: ValueId,
    position_id: ?ValueId,
    tok: *const LoadedTokenizer,
    opt: ServeOptions,
) !void {
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    var writer = stream.writer(io, &wbuf);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);

    // Read HTTP headers
    var header_end: ?usize = null;
    while (raw.items.len < 64 * 1024) {
        var chunk: [2048]u8 = undefined;
        const n = reader.interface.readSliceShort(&chunk) catch break;
        if (n == 0) break;
        try raw.appendSlice(a, chunk[0..n]);
        if (std.mem.find(u8, raw.items, "\r\n\r\n")) |idx| {
            header_end = idx + 4;
            break;
        }
    }
    const body_start = header_end orelse return;
    const head = raw.items[0..body_start];
    var content_len: usize = 0;
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const req_line = lines.next() orelse return;
    while (lines.next()) |hdr| {
        if (std.ascii.startsWithIgnoreCase(hdr, "content-length:")) {
            const val = std.mem.trim(u8, hdr["content-length:".len..], " \t");
            content_len = std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    if (content_len > 2 * 1024 * 1024) {
        try sendJson(&writer.interface, "413 Payload Too Large", "{\"error\":\"payload too large\"}");
        return;
    }
    while (raw.items.len < body_start + content_len) {
        var chunk: [4096]u8 = undefined;
        const want = @min(chunk.len, body_start + content_len - raw.items.len);
        const n = reader.interface.readSliceShort(chunk[0..want]) catch break;
        if (n == 0) break;
        try raw.appendSlice(a, chunk[0..n]);
    }
    const body = raw.items[body_start..@min(raw.items.len, body_start + content_len)];

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method = parts.next() orelse return;
    const path = parts.next() orelse return;

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        try sendJson(&writer.interface, "200 OK", "{\"status\":\"ok\",\"engine\":\"zord-v2\"}");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"object\":\"list\",\"data\":[{\"id\":\"");
        try appendJsonEscaped(a, &buf, opt.model_id);
        try buf.appendSlice(a, "\",\"object\":\"model\",\"owned_by\":\"zord-v2\"}]}");
        try sendJson(&writer.interface, "200 OK", buf.items);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) {
        const parsed = parseChatRequest(a, body) catch {
            try sendJson(&writer.interface, "400 Bad Request", "{\"error\":\"invalid chat request\"}");
            return;
        };
        defer parsed.deinit(a);
        const prompt_text = try renderChatMl(a, parsed.messages);
        defer a.free(prompt_text);
        const res = generateText(a, session, token_id, position_id, tok, prompt_text, parsed.max_tokens, opt.max_context) catch |err| {
            var eb: std.ArrayList(u8) = .empty;
            defer eb.deinit(a);
            try eb.appendSlice(a, "{\"error\":\"");
            try eb.appendSlice(a, @errorName(err));
            try eb.appendSlice(a, "\"}");
            try sendJson(&writer.interface, "400 Bad Request", eb.items);
            return;
        };
        defer a.free(res.text);

        if (parsed.stream) {
            try sendSseResponse(a, &writer.interface, opt.model_id, res.text, res.finish_reason);
        } else {
            const resp = try formatChatResponse(a, opt.model_id, res.text, res.prompt_tokens, res.completion_tokens, res.finish_reason);
            defer a.free(resp);
            try sendJson(&writer.interface, "200 OK", resp);
        }
        return;
    }
    try sendJson(&writer.interface, "404 Not Found", "{\"error\":\"not found\"}");
}

const ChatRequest = struct {
    messages: []Message,
    max_tokens: u32,
    stream: bool,

    fn deinit(self: ChatRequest, a: Allocator) void {
        for (self.messages) |m| {
            a.free(m.role);
            a.free(m.content);
        }
        a.free(self.messages);
    }
};

fn parseChatRequest(a: Allocator, body: []const u8) !ChatRequest {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    const obj = parsed.value.object;
    const msgs_val = obj.get("messages") orelse return error.InvalidRequest;
    if (msgs_val != .array or msgs_val.array.items.len == 0) return error.InvalidRequest;

    var msgs: std.ArrayList(Message) = .empty;
    errdefer {
        for (msgs.items) |m| {
            a.free(m.role);
            a.free(m.content);
        }
        msgs.deinit(a);
    }
    for (msgs_val.array.items) |item| {
        if (item != .object) return error.InvalidRequest;
        const role_v = item.object.get("role") orelse return error.InvalidRequest;
        const content_v = item.object.get("content") orelse return error.InvalidRequest;
        if (role_v != .string or content_v != .string) return error.InvalidRequest;
        try msgs.append(a, .{
            .role = try a.dupe(u8, role_v.string),
            .content = try a.dupe(u8, content_v.string),
        });
    }
    var max_tokens: u32 = 256;
    if (obj.get("max_tokens") orelse obj.get("max_completion_tokens")) |mt| {
        if (mt == .integer and mt.integer > 0) max_tokens = @intCast(@min(mt.integer, 65536));
    }
    const stream = if (obj.get("stream")) |s| (s == .bool and s.bool) else false;
    return .{ .messages = try msgs.toOwnedSlice(a), .max_tokens = max_tokens, .stream = stream };
}

fn appendJsonEscaped(a: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => {
                var tmp: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c}) catch unreachable;
                try out.appendSlice(a, esc);
            },
            else => try out.append(a, c),
        }
    }
}

pub fn formatChatResponse(
    a: Allocator,
    model_id: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"id\":\"chatcmpl-zordv2\",\"object\":\"chat.completion\",\"model\":\"");
    try appendJsonEscaped(a, &out, model_id);
    try out.appendSlice(a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
    try appendJsonEscaped(a, &out, text);
    try out.appendSlice(a, "\"},\"finish_reason\":\"");
    try out.appendSlice(a, finish_reason);
    var tail: [160]u8 = undefined;
    const usage_json = std.fmt.bufPrint(&tail, "\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
    }) catch unreachable;
    try out.appendSlice(a, usage_json);
    return out.toOwnedSlice(a);
}

fn sendJson(w: *Io.Writer, status: []const u8, body: []const u8) !void {
    try w.print("HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len });
    try w.writeAll(body);
    try w.flush();
}

fn sendSseResponse(a: Allocator, w: *Io.Writer, model_id: []const u8, text: []const u8, finish_reason: []const u8) !void {
    try w.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    var chunk: std.ArrayList(u8) = .empty;
    defer chunk.deinit(a);
    try chunk.appendSlice(a, "data: {\"id\":\"chatcmpl-zordv2\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    try appendJsonEscaped(a, &chunk, model_id);
    try chunk.appendSlice(a, "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"");
    try appendJsonEscaped(a, &chunk, text);
    try chunk.appendSlice(a, "\"},\"finish_reason\":null}]}\n\n");
    try chunk.appendSlice(a, "data: {\"id\":\"chatcmpl-zordv2\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    try appendJsonEscaped(a, &chunk, model_id);
    try chunk.appendSlice(a, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
    try chunk.appendSlice(a, finish_reason);
    try chunk.appendSlice(a, "\"}]}\n\ndata: [DONE]\n\n");
    try w.writeAll(chunk.items);
    try w.flush();
}

test "v2 serve parses chat requests, renders ChatML, and formats valid JSON" {
    const a = std.testing.allocator;
    const req = try parseChatRequest(a, "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\\nworld\"}],\"max_tokens\":64,\"stream\":false}");
    defer req.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), req.messages.len);
    try std.testing.expectEqual(@as(u32, 64), req.max_tokens);
    try std.testing.expect(!req.stream);

    const rendered = try renderChatMl(a, req.messages);
    defer a.free(rendered);
    try std.testing.expectEqualStrings("<|im_start|>user\nHello\nworld<|im_end|>\n<|im_start|>assistant\n", rendered);

    const resp = try formatChatResponse(a, "demo-model", "Hi \"there\"", 5, 3, "stop");
    defer a.free(resp);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, resp, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("Hi \"there\"", parsed.value.object.get("choices").?.array.items[0].object.get("message").?.object.get("content").?.string);
}
