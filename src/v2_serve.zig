//! Host-side tokenizer loading, chat prompt rendering, sampling, prefix reuse,
//! and OpenAI-compatible HTTP/1.1 serving for ZordIR v2 sessions (`zord-v2 serve` and `zord-v2 chat`).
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

pub const Sampling = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    seed: u64 = 0,
};

pub const Candidate = struct {
    id: u32,
    val: f32,
};

pub fn sampleToken(a: Allocator, logits: []const f32, params: Sampling, rng: *std.Random.DefaultPrng) !u32 {
    if (logits.len == 0) return error.EmptyLogits;
    var best_id: u32 = 0;
    var max_logit: f32 = -std.math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > max_logit) {
            max_logit = v;
            best_id = @intCast(i);
        }
    }
    if (params.temperature <= 0.0 or !std.math.isFinite(max_logit)) return best_id;

    const inv_t: f32 = 1.0 / params.temperature;
    const min_p_thresh: f32 = if (params.min_p > 0.0 and params.min_p < 1.0)
        max_logit + params.temperature * @log(params.min_p)
    else
        -std.math.inf(f32);

    var cands: std.ArrayList(Candidate) = .empty;
    defer cands.deinit(a);
    try cands.ensureTotalCapacity(a, @min(logits.len, 256));
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) continue;
        if (v < min_p_thresh) continue;
        try cands.append(a, .{ .id = @intCast(i), .val = v });
    }
    if (cands.items.len == 0) return best_id;

    if (params.top_k > 0 or (params.top_p > 0.0 and params.top_p < 1.0)) {
        std.mem.sort(Candidate, cands.items, {}, struct {
            fn desc(_: void, lhs: Candidate, rhs: Candidate) bool {
                if (lhs.val == rhs.val) return lhs.id < rhs.id;
                return lhs.val > rhs.val;
            }
        }.desc);
    }
    var n = cands.items.len;
    if (params.top_k > 0 and params.top_k < n) n = params.top_k;

    var sum: f64 = 0.0;
    for (cands.items[0..n]) |*c| {
        const p: f32 = @exp((c.val - max_logit) * inv_t);
        c.val = p;
        sum += p;
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum)) return best_id;

    if (params.top_p > 0.0 and params.top_p < 1.0) {
        const cutoff: f64 = @as(f64, params.top_p) * sum;
        var acc: f64 = 0.0;
        var keep: usize = 0;
        for (cands.items[0..n]) |c| {
            acc += c.val;
            keep += 1;
            if (acc >= cutoff) break;
        }
        n = @max(keep, 1);
        sum = acc;
    }

    const r: f64 = @as(f64, rng.random().float(f32)) * sum;
    var acc: f64 = 0.0;
    for (cands.items[0..n]) |c| {
        acc += c.val;
        if (acc >= r) return c.id;
    }
    return cands.items[n - 1].id;
}

/// Tracks the exact token sequence committed into a Session's KV/recurrent state
/// so multi-turn chats and shared-prefix API requests avoid redundant prefill.
pub const PrefixTracker = struct {
    tokens: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *PrefixTracker, a: Allocator) void {
        self.tokens.deinit(a);
    }

    pub fn clear(self: *PrefixTracker) void {
        self.tokens.clearRetainingCapacity();
    }

    pub fn commonPrefixLen(self: *const PrefixTracker, prompt_ids: []const u32) usize {
        const limit = @min(self.tokens.items.len, prompt_ids.len);
        var i: usize = 0;
        while (i < limit and self.tokens.items[i] == prompt_ids[i]) : (i += 1) {}
        return i;
    }

    /// Align `session` to reuse the longest valid prefix of `prompt_ids`, then
    /// prefill only the uncached suffix. Returns how many prompt tokens were reused.
    pub fn prefillAligned(
        self: *PrefixTracker,
        a: Allocator,
        session: *v2.runtime.Session,
        prompt_ids: []const u32,
    ) !usize {
        if (prompt_ids.len == 0) return error.EmptyPrompt;
        const common = self.commonPrefixLen(prompt_ids);
        var reused: usize = 0;

        if (common > 0 and common == self.tokens.items.len and common < prompt_ids.len and session.currentPosition() == common) {
            // Exact strict extension: safe for both positional KV and recurrent/GDN models.
            reused = common;
        } else if (session.canRewind() and common > 0 and session.currentPosition() >= self.tokens.items.len) {
            // Partial match on a KV-only model: rewind to shared prefix (keep >=1 suffix token for logits).
            const target = @min(common, prompt_ids.len - 1);
            if (target > 0 and target <= session.currentPosition()) {
                session.rewind(target) catch {
                    session.reset();
                    self.clear();
                };
                if (session.currentPosition() == target) {
                    self.tokens.shrinkRetainingCapacity(target);
                    reused = target;
                }
            } else {
                session.reset();
                self.clear();
            }
        } else {
            session.reset();
            self.clear();
        }

        const suffix = prompt_ids[reused..];
        _ = session.prefill(suffix) catch |err| {
            session.reset();
            self.clear();
            return err;
        };
        self.tokens.appendSlice(a, suffix) catch |err| {
            session.reset();
            self.clear();
            return err;
        };
        return reused;
    }
};

pub const ServeOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    model_id: []const u8,
    max_context: u32,
    sampling: Sampling = .{},
};

pub const GenerationResult = struct {
    text: []u8,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_reason: []const u8,
    elapsed_ns: u64,
};

pub const DeltaCallback = *const fn (ctx: *anyopaque, piece: []const u8) anyerror!void;

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Return the longest valid UTF-8 prefix of `s` that does not end with a
/// replacement character emitted for an incomplete multi-byte token sequence.
fn safeUtf8PrefixLen(s: []const u8) usize {
    const repl = "\xef\xbf\xbd";
    if (std.mem.endsWith(u8, s, repl)) return s.len - repl.len;
    return s.len;
}

pub fn generateStream(
    a: Allocator,
    session: *v2.runtime.Session,
    inputs: v2.runtime.SequenceInputs,
    tok: *const LoadedTokenizer,
    tracker: ?*PrefixTracker,
    prompt_text: []const u8,
    max_tokens: u32,
    max_context: u32,
    sampling: Sampling,
    on_delta: ?DeltaCallback,
    on_ctx: ?*anyopaque,
) !GenerationResult {
    const prompt_ids = try tok.tok.encode(a, prompt_text);
    defer a.free(prompt_ids);
    if (prompt_ids.len == 0) return error.EmptyPrompt;
    if (prompt_ids.len >= max_context) return error.ContextExceeded;

    const start_ns = nowNs();
    const cached_tokens: usize = if (tracker) |tr|
        try tr.prefillAligned(a, session, prompt_ids)
    else blk: {
        session.reset();
        _ = try session.prefill(prompt_ids);
        break :blk 0;
    };

    const budget: usize = @min(@as(usize, max_tokens), @as(usize, max_context) - prompt_ids.len);
    var gen: std.ArrayList(u32) = .empty;
    defer gen.deinit(a);

    var logits_buf: []f32 = &.{};
    defer if (logits_buf.len != 0) a.free(logits_buf);
    if (sampling.temperature > 0.0) {
        logits_buf = try a.alloc(f32, inputs.vocab);
    }
    var rng = std.Random.DefaultPrng.init(if (sampling.seed != 0) sampling.seed else start_ns);

    var finish_reason: []const u8 = "length";
    var emitted_len: usize = 0;
    var next = try selectNextToken(a, session, inputs.logits, logits_buf, sampling, &rng);
    var step_idx: usize = 0;
    while (step_idx < budget) : (step_idx += 1) {
        if (tok.eos.contains(next)) {
            finish_reason = "stop";
            break;
        }
        try gen.append(a, next);

        if (on_delta) |cb| {
            const decoded = try tok.tok.decode(a, gen.items);
            defer a.free(decoded);
            const safe_end = safeUtf8PrefixLen(decoded);
            if (safe_end > emitted_len) {
                cb(on_ctx.?, decoded[emitted_len..safe_end]) catch {
                    finish_reason = "stop";
                    break;
                };
                emitted_len = safe_end;
            }
        }

        if (step_idx + 1 >= budget) break;
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, next, .little);
        try session.upload(inputs.token, &bytes);
        if (inputs.position) |pos_id| {
            std.mem.writeInt(u32, &bytes, @intCast(prompt_ids.len + step_idx), .little);
            try session.upload(pos_id, &bytes);
        }
        _ = session.step() catch |err| {
            if (tracker) |tr| tr.clear();
            session.reset();
            return err;
        };
        if (tracker) |tr| {
            tr.tokens.append(a, next) catch {
                tr.clear();
                session.reset();
            };
        }
        next = try selectNextToken(a, session, inputs.logits, logits_buf, sampling, &rng);
    }

    const text = try tok.tok.decode(a, gen.items);
    errdefer a.free(text);
    if (on_delta) |cb| {
        if (text.len > emitted_len) {
            cb(on_ctx.?, text[emitted_len..]) catch {};
        }
    }
    return .{
        .text = text,
        .prompt_tokens = prompt_ids.len,
        .cached_tokens = cached_tokens,
        .completion_tokens = gen.items.len,
        .finish_reason = finish_reason,
        .elapsed_ns = nowNs() -| start_ns,
    };
}

fn selectNextToken(
    a: Allocator,
    session: *v2.runtime.Session,
    logits_id: ValueId,
    logits_buf: []f32,
    sampling: Sampling,
    rng: *std.Random.DefaultPrng,
) !u32 {
    if (sampling.temperature <= 0.0) {
        return session.greedyToken();
    }
    try session.download(logits_id, std.mem.sliceAsBytes(logits_buf));
    return sampleToken(a, logits_buf, sampling, rng);
}

pub fn generateText(
    a: Allocator,
    session: *v2.runtime.Session,
    inputs: v2.runtime.SequenceInputs,
    tok: *const LoadedTokenizer,
    prompt_text: []const u8,
    max_tokens: u32,
    max_context: u32,
) !GenerationResult {
    return generateStream(a, session, inputs, tok, null, prompt_text, max_tokens, max_context, .{}, null, null);
}

const StdoutSink = struct {
    out: *Io.Writer,
    wrote_any: bool = false,
    last_byte: u8 = 0,

    fn emit(ctx: *anyopaque, piece: []const u8) !void {
        const self: *StdoutSink = @ptrCast(@alignCast(ctx));
        if (piece.len == 0) return;
        try self.out.writeAll(piece);
        try self.out.flush();
        self.wrote_any = true;
        self.last_byte = piece[piece.len - 1];
    }
};

pub fn runChat(
    a: Allocator,
    io: Io,
    out: *Io.Writer,
    session: *v2.runtime.Session,
    inputs: v2.runtime.SequenceInputs,
    tok: *const LoadedTokenizer,
    prompt: ?[]const u8,
    max_tokens: u32,
    max_context: u32,
    initial_sampling: Sampling,
) !void {
    var tracker: PrefixTracker = .{};
    defer tracker.deinit(a);
    var sampling = initial_sampling;

    if (prompt) |user_text| {
        const rendered = try renderChatMl(a, &.{.{ .role = "user", .content = user_text }});
        defer a.free(rendered);
        var sink: StdoutSink = .{ .out = out };
        const res = try generateStream(a, session, inputs, tok, &tracker, rendered, max_tokens, max_context, sampling, StdoutSink.emit, &sink);
        defer a.free(res.text);
        if (!sink.wrote_any or sink.last_byte != '\n') try out.writeByte('\n');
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
        if (std.mem.eql(u8, trimmed, "/reset")) {
            for (history.items) |m| a.free(m.content);
            history.clearRetainingCapacity();
            tracker.clear();
            session.reset();
            try out.writeAll("conversation reset\n");
            try out.flush();
            continue;
        }
        if (std.mem.startsWith(u8, trimmed, "/temp")) {
            const arg = std.mem.trim(u8, trimmed["/temp".len..], " \t");
            if (arg.len == 0) {
                try out.print("temperature={d:.2}\n", .{sampling.temperature});
            } else if (std.fmt.parseFloat(f32, arg)) |t| {
                if (std.math.isFinite(t) and t >= 0.0) {
                    sampling.temperature = t;
                    try out.print("temperature={d:.2}\n", .{sampling.temperature});
                } else {
                    try out.writeAll("invalid temperature\n");
                }
            } else |_| {
                try out.writeAll("invalid temperature\n");
            }
            try out.flush();
            continue;
        }
        try history.append(a, .{ .role = "user", .content = try a.dupe(u8, trimmed) });
        const rendered = try renderChatMl(a, history.items);
        defer a.free(rendered);
        var sink: StdoutSink = .{ .out = out };
        const res = try generateStream(a, session, inputs, tok, &tracker, rendered, max_tokens, max_context, sampling, StdoutSink.emit, &sink);
        try history.append(a, .{ .role = "assistant", .content = res.text });
        if (!sink.wrote_any or sink.last_byte != '\n') try out.writeByte('\n');
        const secs: f64 = @as(f64, @floatFromInt(@max(res.elapsed_ns, 1))) / 1e9;
        const tps: f64 = @as(f64, @floatFromInt(res.completion_tokens)) / secs;
        try out.print("[{d} tok | {d:.1} tok/s | cached {d}/{d}]\n", .{
            res.completion_tokens, tps, res.cached_tokens, res.prompt_tokens,
        });
        try out.flush();
    }
}

pub fn runServer(
    a: Allocator,
    io: Io,
    out: *Io.Writer,
    session: *v2.runtime.Session,
    inputs: v2.runtime.SequenceInputs,
    tok: *const LoadedTokenizer,
    opt: ServeOptions,
) !void {
    const host = if (std.mem.eql(u8, opt.host, "localhost")) "127.0.0.1" else opt.host;
    const addr = try net.IpAddress.parse(host, opt.port);
    var listener = try addr.listen(io, .{ .reuse_address = true, .kernel_backlog = 32 });
    defer listener.deinit(io);
    try out.print("zord-v2 serving {s} on http://{s}:{d}\n", .{ opt.model_id, host, opt.port });
    try out.flush();

    var tracker: PrefixTracker = .{};
    defer tracker.deinit(a);

    while (true) {
        var stream = listener.accept(io) catch continue;
        defer stream.close(io);
        handleConnection(a, io, &stream, session, inputs, tok, &tracker, opt) catch {};
    }
}

const SseSink = struct {
    a: Allocator,
    w: *Io.Writer,
    model_id: []const u8,
    sent_role: bool = false,

    fn emit(ctx: *anyopaque, piece: []const u8) !void {
        const self: *SseSink = @ptrCast(@alignCast(ctx));
        if (piece.len == 0) return;
        var chunk: std.ArrayList(u8) = .empty;
        defer chunk.deinit(self.a);
        try chunk.appendSlice(self.a, "data: {\"id\":\"chatcmpl-zordv2\",\"object\":\"chat.completion.chunk\",\"model\":\"");
        try appendJsonEscaped(self.a, &chunk, self.model_id);
        if (!self.sent_role) {
            try chunk.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"");
            self.sent_role = true;
        } else {
            try chunk.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
        }
        try appendJsonEscaped(self.a, &chunk, piece);
        try chunk.appendSlice(self.a, "\"},\"finish_reason\":null}]}\n\n");
        try self.w.writeAll(chunk.items);
        try self.w.flush();
    }
};

fn handleConnection(
    a: Allocator,
    io: Io,
    stream: *net.Stream,
    session: *v2.runtime.Session,
    inputs: v2.runtime.SequenceInputs,
    tok: *const LoadedTokenizer,
    tracker: *PrefixTracker,
    opt: ServeOptions,
) !void {
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    var writer = stream.writer(io, &wbuf);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(a);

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
        const parsed = parseChatRequest(a, body, opt.sampling) catch {
            try sendJson(&writer.interface, "400 Bad Request", "{\"error\":\"invalid chat request\"}");
            return;
        };
        defer parsed.deinit(a);
        const prompt_text = try renderChatMl(a, parsed.messages);
        defer a.free(prompt_text);

        if (parsed.stream) {
            try writer.interface.writeAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            try writer.interface.flush();
            var sink: SseSink = .{ .a = a, .w = &writer.interface, .model_id = opt.model_id };
            const res = generateStream(a, session, inputs, tok, tracker, prompt_text, parsed.max_tokens, opt.max_context, parsed.sampling, SseSink.emit, &sink) catch |err| {
                var eb: std.ArrayList(u8) = .empty;
                defer eb.deinit(a);
                try eb.appendSlice(a, "data: {\"error\":\"");
                try eb.appendSlice(a, @errorName(err));
                try eb.appendSlice(a, "\"}\n\ndata: [DONE]\n\n");
                writer.interface.writeAll(eb.items) catch {};
                writer.interface.flush() catch {};
                return;
            };
            defer a.free(res.text);
            try sendSseDone(a, &writer.interface, opt.model_id, res.finish_reason);
        } else {
            const res = generateStream(a, session, inputs, tok, tracker, prompt_text, parsed.max_tokens, opt.max_context, parsed.sampling, null, null) catch |err| {
                var eb: std.ArrayList(u8) = .empty;
                defer eb.deinit(a);
                try eb.appendSlice(a, "{\"error\":\"");
                try eb.appendSlice(a, @errorName(err));
                try eb.appendSlice(a, "\"}");
                try sendJson(&writer.interface, "400 Bad Request", eb.items);
                return;
            };
            defer a.free(res.text);
            const resp = try formatChatResponse(a, opt.model_id, res.text, res.prompt_tokens, res.cached_tokens, res.completion_tokens, res.finish_reason);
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
    sampling: Sampling,

    fn deinit(self: ChatRequest, a: Allocator) void {
        for (self.messages) |m| {
            a.free(m.role);
            a.free(m.content);
        }
        a.free(self.messages);
    }
};

fn jsonNumberAsF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn parseChatRequest(a: Allocator, body: []const u8, defaults: Sampling) !ChatRequest {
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
    var sampling = defaults;
    if (obj.get("temperature")) |v| {
        if (jsonNumberAsF32(v)) |t| if (std.math.isFinite(t) and t >= 0.0) {
            sampling.temperature = t;
        };
    }
    if (obj.get("top_p")) |v| {
        if (jsonNumberAsF32(v)) |p| if (std.math.isFinite(p) and p > 0.0 and p <= 1.0) {
            sampling.top_p = p;
        };
    }
    if (obj.get("min_p")) |v| {
        if (jsonNumberAsF32(v)) |p| if (std.math.isFinite(p) and p >= 0.0 and p <= 1.0) {
            sampling.min_p = p;
        };
    }
    if (obj.get("top_k")) |v| {
        if (v == .integer and v.integer >= 0) sampling.top_k = @intCast(@min(v.integer, 1_000_000));
    }
    if (obj.get("seed")) |v| {
        if (v == .integer and v.integer >= 0) sampling.seed = @intCast(v.integer);
    }
    return .{ .messages = try msgs.toOwnedSlice(a), .max_tokens = max_tokens, .stream = stream, .sampling = sampling };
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
    cached_tokens: usize,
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
    var tail: [256]u8 = undefined;
    const usage_json = std.fmt.bufPrint(&tail, "\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}}}", .{
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens,
    }) catch unreachable;
    try out.appendSlice(a, usage_json);
    return out.toOwnedSlice(a);
}

fn sendJson(w: *Io.Writer, status: []const u8, body: []const u8) !void {
    try w.print("HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status, body.len });
    try w.writeAll(body);
    try w.flush();
}

fn sendSseDone(a: Allocator, w: *Io.Writer, model_id: []const u8, finish_reason: []const u8) !void {
    var chunk: std.ArrayList(u8) = .empty;
    defer chunk.deinit(a);
    try chunk.appendSlice(a, "data: {\"id\":\"chatcmpl-zordv2\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    try appendJsonEscaped(a, &chunk, model_id);
    try chunk.appendSlice(a, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
    try appendJsonEscaped(a, &chunk, finish_reason);
    try chunk.appendSlice(a, "\"}]}\n\ndata: [DONE]\n\n");
    try w.writeAll(chunk.items);
    try w.flush();
}

test "renderChatMl formats multi-turn conversation" {
    const a = std.testing.allocator;
    const out = try renderChatMl(a, &.{
        .{ .role = "system", .content = "Be brief." },
        .{ .role = "user", .content = "Hi" },
    });
    defer a.free(out);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        out,
    );
}

test "parseChatRequest parses OpenAI body with sampling parameters" {
    const a = std.testing.allocator;
    const req = try parseChatRequest(
        a,
        "{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":64,\"stream\":true,\"temperature\":0.7,\"top_p\":0.9,\"top_k\":20,\"min_p\":0.05,\"seed\":123}",
        .{},
    );
    defer req.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), req.messages.len);
    try std.testing.expectEqualStrings("user", req.messages[0].role);
    try std.testing.expectEqualStrings("hello", req.messages[0].content);
    try std.testing.expectEqual(@as(u32, 64), req.max_tokens);
    try std.testing.expect(req.stream);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), req.sampling.temperature, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), req.sampling.top_p, 1e-5);
    try std.testing.expectEqual(@as(u32, 20), req.sampling.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), req.sampling.min_p, 1e-5);
    try std.testing.expectEqual(@as(u64, 123), req.sampling.seed);
}

test "sampleToken greedy and top-k/min-p deterministic sampling" {
    const a = std.testing.allocator;
    const logits = [_]f32{ -2.0, 0.5, 4.0, 3.8, -10.0 };
    var rng1 = std.Random.DefaultPrng.init(42);
    const greedy = try sampleToken(a, &logits, .{ .temperature = 0.0 }, &rng1);
    try std.testing.expectEqual(@as(u32, 2), greedy);

    // With top_k = 1, even positive temperature must always return argmax.
    const top1 = try sampleToken(a, &logits, .{ .temperature = 1.5, .top_k = 1 }, &rng1);
    try std.testing.expectEqual(@as(u32, 2), top1);

    // Same seed + params -> identical sequence.
    var rng_a = std.Random.DefaultPrng.init(99);
    var rng_b = std.Random.DefaultPrng.init(99);
    const s_params: Sampling = .{ .temperature = 0.8, .top_p = 0.9, .top_k = 3, .min_p = 0.05 };
    for (0..8) |_| {
        const ta = try sampleToken(a, &logits, s_params, &rng_a);
        const tb = try sampleToken(a, &logits, s_params, &rng_b);
        try std.testing.expectEqual(ta, tb);
        try std.testing.expect(ta == 1 or ta == 2 or ta == 3);
    }
}

test "PrefixTracker computes common prefix lengths" {
    const a = std.testing.allocator;
    var tracker: PrefixTracker = .{};
    defer tracker.deinit(a);
    try tracker.tokens.appendSlice(a, &.{ 10, 20, 30, 40 });
    try std.testing.expectEqual(@as(usize, 4), tracker.commonPrefixLen(&.{ 10, 20, 30, 40, 50 }));
    try std.testing.expectEqual(@as(usize, 2), tracker.commonPrefixLen(&.{ 10, 20, 99 }));
    try std.testing.expectEqual(@as(usize, 0), tracker.commonPrefixLen(&.{ 99, 20 }));
}

test "formatChatResponse escapes JSON and includes cached_tokens" {
    const a = std.testing.allocator;
    const json = try formatChatResponse(a, "demo", "line1\n\"ok\"", 12, 8, 4, "stop");
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const content = parsed.value.object.get("choices").?.array.items[0].object.get("message").?.object.get("content").?.string;
    try std.testing.expectEqualStrings("line1\n\"ok\"", content);
    const cached = parsed.value.object.get("usage").?.object.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer;
    try std.testing.expectEqual(@as(i64, 8), cached);
}
