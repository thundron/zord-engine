const std = @import("std");
const version = @import("version.zig");
const server = @import("server.zig");
const Message = @import("chat_prompt.zig").Message;
const Allocator = std.mem.Allocator;
const testing = std.testing;
const Value = std.json.Value;

const StandIn = struct {
    model_id: []const u8 = "test-model",
    backend: []const u8 = "test-backend",
    model_family: []const u8 = "qwen4",

    const Request = struct {
        messages: []const Message,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        stop: []const []const u8,
        tools: ?[]const u8,
        json_object: bool,
        thinking: bool,
    };
    const Sink = struct { context: *anyopaque, write: *const fn (*anyopaque, []const u8) anyerror!void };
    const Result = struct { text: []const u8, prompt_tokens: usize = 7, completion_tokens: usize = 2, finish_reason: enum { stop, length } = .stop, stats: void = {} };

    pub fn generate(_: StandIn, _: Allocator, r: Request, sink: ?Sink) !Result {
        const last = r.messages[r.messages.len - 1];
        if (last.media) |media| switch (media) {
            .image => |uri| if (!std.mem.startsWith(u8, uri, "data:image/png;base64,")) return error.TestUnexpectedMedia,
            .video => |frames| if (frames.len != 2 or !std.mem.startsWith(u8, frames[0], "data:image/png;base64,")) return error.TestUnexpectedMedia,
        };
        if (std.mem.eql(u8, last.content, "busy")) return error.QueueFull;
        if (std.mem.eql(u8, last.content, "context")) return error.ContextLengthExceeded;
        if (std.mem.eql(u8, last.content, "zero")) return .{ .text = "zero callbacks", .completion_tokens = 0 };
        if (std.mem.eql(u8, last.content, "options")) {
            if (r.messages.len != 2 or r.messages[0].role != .developer or !std.mem.eql(u8, r.messages[0].content, "rules") or
                r.max_tokens != 5 or r.temperature != 0.25 or r.top_p != 0.5 or r.top_k != 4 or r.stop.len != 1 or
                !std.mem.eql(u8, r.stop[0], "END") or !r.thinking) return error.TestWrongOptions;
        }
        if (r.json_object) return .{ .text = if (std.mem.eql(u8, last.content, "bad json")) "not JSON" else "```json\n{\"ok\":true}\n```" };
        if (r.tools != null) {
            if (sink != null or std.mem.find(u8, r.tools.?, "weather") == null) return error.TestWrongTools;
            if (std.mem.eql(u8, last.content, "deepseek")) return .{ .text = "<｜DSML｜ calls><｜DSML｜ invoke name=\"weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>" };
            if (std.mem.eql(u8, last.content, "bad tool")) return .{ .text = "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>" };
            return .{ .text = "<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>" };
        }
        if (sink) |s| {
            try s.write(s.context, "hello ");
            if (std.mem.eql(u8, last.content, "fail midstream")) return error.TestInternalError;
            try s.write(s.context, "\xf0\x9f");
            try s.write(s.context, "\x98\x80");
        }
        return .{ .text = "hello 😀", .finish_reason = if (r.max_tokens == 1) .length else .stop };
    }

    pub fn embed(_: StandIn, _: Allocator, input: []const u8) !struct { embedding: []const f32, prompt_tokens: usize } {
        if (std.mem.eql(u8, input, "busy")) return error.QueueFull;
        return .{ .embedding = &.{ 1, -2.5 }, .prompt_tokens = input.len };
    }

    pub fn metrics(_: StandIn) struct {
        active: usize = 1,
        queued: usize = 2,
        requests: usize = 3,
        rejected: usize = 4,
        generated: usize = 5,
        batch_size: usize = 2,
        prefix_hits: usize = 7,
        ttft_count: usize = 6,
        tpot_count: usize = 8,
        ttft_sum: f64 = 0.25,
        tpot_sum: f64 = 0.5,
        ttft_buckets: [8]usize = .{ 1, 2, 4, 5, 6, 6, 6, 6 },
        tpot_buckets: [8]usize = .{ 1, 2, 4, 5, 6, 7, 8, 8 },
    } {
        return .{};
    }
};

// Stand-alone real socket probe: zig build-exe src/server_test.zig, then run it;
// the ephemeral port is logged on stderr, and SIGINT/SIGTERM end the process.
pub fn main(init: std.process.Init) !void {
    try server.run(init.io, std.heap.smp_allocator, StandIn{}, .{ .port = 0, .workers = 2 });
}

const Exchange = struct {
    wire: []const u8,
    const delimiter = "\r\n\r\n";

    fn deinit(e: Exchange) void {
        testing.allocator.free(e.wire);
    }

    fn headers(e: Exchange) []const u8 {
        const end = std.mem.findLast(u8, e.wire, "HTTP/1.") orelse 0;
        return e.wire[end .. std.mem.findPos(u8, e.wire, end, delimiter) orelse e.wire.len];
    }

    fn status(e: Exchange, code: []const u8) !void {
        try testing.expectEqualStrings(code, e.headers()[9..12]);
        try contains(e.headers(), "X-Powered-By: " ++ version.powered_by);
    }

    fn decode(e: Exchange, a: Allocator) ![]const u8 {
        // Interim responses have their own bounded headers and no body.
        const h = e.headers();
        const start = @intFromPtr(h.ptr) - @intFromPtr(e.wire.ptr);
        const bytes = e.wire[start + h.len + delimiter.len ..];
        if (std.mem.find(u8, h, "transfer-encoding: chunked") == null) return bytes;
        var cur = bytes;
        var out: std.ArrayList(u8) = .empty;
        while (true) {
            const nl = std.mem.find(u8, cur, "\r\n") orelse return error.Truncated;
            const n = try std.fmt.parseInt(usize, cur[0..nl], 16);
            cur = cur[nl + 2 ..];
            if (n > cur.len or cur.len - n < 2) return error.Truncated;
            try testing.expectEqualStrings("\r\n", cur[n..][0..2]);
            if (n == 0) {
                try testing.expectEqual(@as(usize, 2), cur.len);
                return out.items;
            }
            try out.appendSlice(a, cur[0..n]);
            cur = cur[n + 2 ..];
        }
    }

    fn json(e: Exchange, a: Allocator) !Value {
        return std.json.parseFromSliceLeaky(Value, a, try e.decode(a), .{});
    }
};

fn contains(text: []const u8, needle: []const u8) !void {
    if (std.mem.find(u8, text, needle) == null) {
        std.debug.print("missing '{s}' in:\n{s}\n", .{ needle, text });
        return error.TestExpectedEqual;
    }
}

fn no(text: []const u8, needle: []const u8) !void {
    try testing.expect(std.mem.find(u8, text, needle) == null);
}

fn raw(request: []const u8) !Exchange {
    var r = std.Io.Reader.fixed(request);
    // receiveHead uses the reader's buffer size as an upper bound.
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    var http: std.http.Server = .init(&r, &w.writer);
    http.reader.max_head_len = @min(http.reader.max_head_len, server.max_head_bytes);
    try server.serveHttp(testing.io, testing.allocator, StandIn{}, &http);
    return .{ .wire = try w.toOwnedSlice() };
}

fn post(path: []const u8, body: []const u8) !Exchange {
    const request = try std.fmt.allocPrint(testing.allocator, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ path, body.len, body });
    defer testing.allocator.free(request);
    return raw(request);
}

fn get(comptime path: []const u8) !Exchange {
    return raw("GET " ++ path ++ " HTTP/1.1\r\nHost: localhost\r\n\r\n");
}

fn field(v: Value, name: []const u8) Value {
    return v.object.get(name) orelse .null;
}

const chat_path = "/v1/chat/completions";
const responses_path = "/v1/responses";
const anthropic_path = "/v1/messages";

test "models, health, and Prometheus histograms" {
    const models = try get("/v1/models?ignored=1");
    defer models.deinit();
    try models.status("200");
    try contains(models.wire, "\"id\":\"test-model\"");
    const health = try get("/health");
    defer health.deinit();
    try health.status("200");
    try contains(health.wire, "\"backend\":\"test-backend\"");
    try contains(health.wire, "\"version\":\"" ++ version.number ++ "\"");
    try contains(health.wire, "\"active_requests\":1");
    try contains(health.wire, "\"queued_requests\":2");
    const metrics = try get("/metrics");
    defer metrics.deinit();
    try metrics.status("200");
    try contains(metrics.wire, "# TYPE zord_engine_active_requests gauge\n");
    try contains(metrics.wire, "zord_engine_ttft_seconds_bucket{le=\"0.025\"} 4\n");
    try contains(metrics.wire, "zord_engine_tpot_seconds_bucket{le=\"+Inf\"} 8\n");
    try contains(metrics.wire, "zord_engine_tpot_seconds_sum 0.5\n");
}

test "chat request mapping and JSON completion" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const exchange = try post(chat_path,
        \\{"model":"local","messages":[{"role":"developer","content":"rules"},{"role":"user","content":[{"type":"text","text":"options"}]}],"max_completion_tokens":5,"temperature":0.25,"top_p":0.5,"top_k":4,"stop":"END","thinking":true}
    );
    defer exchange.deinit();
    try exchange.status("200");
    const obj = try exchange.json(arena.allocator());
    try testing.expectEqualStrings("chat.completion", field(obj, "object").string);
    const first = field(obj, "choices").array.items[0];
    try testing.expectEqualStrings("hello 😀", field(field(first, "message"), "content").string);
    try testing.expectEqualStrings("stop", field(first, "finish_reason").string);
    try testing.expectEqual(@as(i64, 9), field(field(obj, "usage"), "total_tokens").integer);
}

test "response and Anthropic nonstreaming schemas" {
    const responses = try post(responses_path,
        \\{"instructions":"brief","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}],"max_output_tokens":1,"store":false}
    );
    defer responses.deinit();
    try responses.status("200");
    try contains(responses.wire, "\"status\":\"incomplete\"");
    try contains(responses.wire, "\"incomplete_details\":{\"reason\":\"max_output_tokens\"}");
    try contains(responses.wire, "\"type\":\"output_text\",\"text\":\"hello 😀\",\"annotations\":[]");
    const messages = try post(anthropic_path,
        \\{"system":[{"type":"text","text":"brief"}],"messages":[{"role":"user","content":"hello"}],"max_tokens":32}
    );
    defer messages.deinit();
    try messages.status("200");
    try contains(messages.wire, "\"stop_reason\":\"end_turn\"");
    try contains(messages.wire, "\"input_tokens\":7,\"output_tokens\":2");
}

test "embedding batch and little endian FP32 base64" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const e = try post("/v1/embeddings", "{\"input\":[\"abc\",\"abcd\"],\"encoding_format\":\"base64\"}");
    defer e.deinit();
    try e.status("200");
    const obj = try e.json(arena.allocator());
    const rows = field(obj, "data").array.items;
    try testing.expectEqual(@as(usize, 2), rows.len);
    try testing.expectEqual(@as(i64, 1), field(rows[1], "index").integer);
    try testing.expectEqualStrings("AACAPwAAIMA=", field(rows[0], "embedding").string);
    try testing.expectEqual(@as(i64, 7), field(field(obj, "usage"), "total_tokens").integer);
    const floats = try post("/v1/embeddings", "{\"input\":\"abc\"}");
    defer floats.deinit();
    try floats.status("200");
    const row = field(try floats.json(arena.allocator()), "data").array.items[0];
    try testing.expectEqual(@as(f64, -2.5), field(row, "embedding").array.items[1].float);
}

test "SSE Chat, Responses and Anthropic have distinct lifecycle and valid UTF-8" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const chat = try post(chat_path, "{\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}");
    defer chat.deinit();
    try chat.status("200");
    try contains(chat.headers(), "Content-Type: text/event-stream");
    const c = try chat.decode(a);
    try contains(c, "\"role\":\"assistant\"");
    try contains(c, "\"content\":\"😀\"");
    try contains(c, "\"delta\":{},\"finish_reason\":\"stop\"");
    try contains(c, "\"choices\":[],\"usage\":{\"prompt_tokens\":7");
    try testing.expect(std.mem.endsWith(u8, c, "data: [DONE]\n\n"));
    try no(c, "event:");
    const responses = try post(responses_path, "{\"stream\":true,\"input\":\"hello\",\"max_output_tokens\":1}");
    defer responses.deinit();
    try responses.status("200");
    const r = try responses.decode(a);
    try contains(r, "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0");
    try contains(r, "event: response.in_progress");
    try contains(r, "event: response.output_item.added");
    try contains(r, "event: response.content_part.added");
    try contains(r, "event: response.output_text.delta");
    try contains(r, "\"delta\":\"😀\"");
    try contains(r, "event: response.output_text.done");
    try contains(r, "event: response.incomplete");
    try no(r, "[DONE]");
    const messages = try post(anthropic_path, "{\"stream\":true,\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}");
    defer messages.deinit();
    try messages.status("200");
    const m = try messages.decode(a);
    try contains(m, "event: message_start");
    try contains(m, "event: content_block_start");
    try contains(m, "event: content_block_delta");
    try contains(m, "\"type\":\"text_delta\",\"text\":\"😀\"");
    try contains(m, "event: content_block_stop");
    try contains(m, "\"stop_reason\":\"max_tokens\"");
    try testing.expect(std.mem.endsWith(u8, m, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"));
    try no(m, "[DONE]");
}

test "zero-callback SSE completion, errors before headers, and SSE-only errors after headers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const zero = try post(responses_path, "{\"stream\":true,\"input\":\"zero\"}");
    defer zero.deinit();
    try zero.status("200");
    const z = try zero.decode(a);
    try contains(z, "\"delta\":\"zero callbacks\"");
    try contains(z, "event: response.completed");
    const full = try post(anthropic_path, "{\"stream\":true,\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"busy\"}]}");
    defer full.deinit();
    try full.status("503");
    try contains(full.headers(), "Retry-After: 1");
    try contains(full.wire, "\"type\":\"overloaded_error\"");
    try no(full.wire, "text/event-stream");
    const failed = try post(responses_path, "{\"stream\":true,\"input\":\"fail midstream\"}");
    defer failed.deinit();
    try failed.status("200");
    const f = try failed.decode(a);
    try contains(f, "event: error\ndata:");
    try no(f, "HTTP/1.1 500");
    try no(f, "response.completed");
}

test "JSON mode buffers to validate output, custom tool streams validate call arguments" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try post(chat_path, "{\"stream\":true,\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}");
    defer ok.deinit();
    try ok.status("200");
    try contains(try ok.decode(a), "\"content\":\"{\\\"ok\\\":true}\"");
    const invalid = try post(chat_path, "{\"stream\":true,\"response_format\":{\"type\":\"json_object\"},\"messages\":[{\"role\":\"user\",\"content\":\"bad json\"}]}");
    defer invalid.deinit();
    try invalid.status("502");
    try no(invalid.wire, "text/event-stream");
    const chat = try post(chat_path, "{\"messages\":[{\"role\":\"user\",\"content\":\"deepseek\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\",\"parameters\":{}}}],\"tool_choice\":\"required\"}");
    defer chat.deinit();
    try chat.status("200");
    try contains(chat.wire, "\"finish_reason\":\"tool_calls\"");
    try contains(chat.wire, "\"arguments\":\"{\\\"city\\\":\\\"Paris\\\"}\"");
    const anthropic = try post(anthropic_path, "{\"stream\":true,\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"tools\":[{\"name\":\"weather\",\"input_schema\":{}}]}");
    defer anthropic.deinit();
    try anthropic.status("200");
    const m = try anthropic.decode(a);
    try contains(m, "\"input\":{}");
    try contains(m, "\"type\":\"input_json_delta\"");
    try contains(m, "\"stop_reason\":\"tool_use\"");
    const bad_tool = try post(chat_path, "{\"messages\":[{\"role\":\"user\",\"content\":\"bad tool\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\"}}]}");
    defer bad_tool.deinit();
    try bad_tool.status("502");
}

test "typed HTTP framing, validation, and unsupported media errors" {
    const cases = [_]struct { request: []const u8, status: []const u8, evidence: []const u8 }{
        .{ .request = "GET /unknown HTTP/1.1\r\n\r\n", .status = "404", .evidence = "not_found" },
        .{ .request = "GET /v1/messages HTTP/1.1\r\n\r\n", .status = "405", .evidence = "Allow: POST" },
        .{ .request = "GET /health HTTP/1.1\r\nMissingColon\r\n\r\n", .status = "400", .evidence = "invalid_request" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 1048577\r\n\r\n", .status = "413", .evidence = "body_too_large" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 10\r\n\r\n{}", .status = "400", .evidence = "truncated HTTP" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n", .status = "400", .evidence = "invalid_request" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 2\r\nExpect: something-else\r\n\r\n{}", .status = "417", .evidence = "unsupported_expectation" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\n\r\n{}", .status = "415", .evidence = "unsupported_encoding" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nF\r\n{\"input\":\"abc\"}\r\n0\r\n\r\n", .status = "200", .evidence = "embedding" },
        .{ .request = "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 15\r\nExpect: 100-continue\r\n\r\n{\"input\":\"abc\"}", .status = "200", .evidence = "100 Continue\r\nX-Powered-By: " ++ version.powered_by },
    };
    for (cases) |c| {
        const e = try raw(c.request);
        defer e.deinit();
        try e.status(c.status);
        try contains(e.wire, c.evidence);
    }
    const duplicate = try post(chat_path, "{\"stream\":false,\"stream\":true}");
    defer duplicate.deinit();
    try duplicate.status("400");
    try contains(duplicate.wire, "invalid_json");
    const media = try post(chat_path, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"/etc/passwd\"}}]}]}");
    defer media.deinit();
    try media.status("400");
    try contains(media.wire, "does not read client paths or fetch URLs");
    const context = try post(responses_path, "{\"input\":\"context\"}");
    defer context.deinit();
    try context.status("400");
    try contains(context.wire, "context_length_exceeded");
    const missing = try post(responses_path, "{\"model\":\"missing\",\"input\":\"hello\"}");
    defer missing.deinit();
    try missing.status("404");
    try contains(missing.wire, "model_not_found");
    const busy = try post("/v1/embeddings", "{\"input\":[\"hello\",\"busy\"]}");
    defer busy.deinit();
    try busy.status("503");
}

test "HTTP vision accepts inline data for images and video frames, never remote URLs" {
    const image = try post("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}},{\"type\":\"text\",\"text\":\"image\"}]}]}");
    defer image.deinit();
    try image.status("200");
    const video = try post("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"frames\":[\"data:image/png;base64,AAAA\",\"data:image/png;base64,BBBB\"]}},{\"type\":\"text\",\"text\":\"video\"}]}]}");
    defer video.deinit();
    try video.status("200");
    const remote = try post("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.invalid/a.png\"}}]}]}");
    defer remote.deinit();
    try remote.status("400");
}

test "bounded framing is independent of request buffering" {
    var filler: [server.max_head_bytes]u8 = undefined;
    @memset(&filler, 'a');
    const oversized_head = try std.fmt.allocPrint(testing.allocator, "GET /health HTTP/1.1\r\nX-Long: {s}\r\n\r\n", .{&filler});
    defer testing.allocator.free(oversized_head);
    const head = try raw(oversized_head);
    defer head.deinit();
    try head.status("431");
    const oversized_chunk = try raw("POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n100001\r\n");
    defer oversized_chunk.deinit();
    try oversized_chunk.status("413");
    const truncated = try raw("POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nF\r\n{\"input\":\"abc\"}\r\n");
    defer truncated.deinit();
    try truncated.status("400");
    const trailer = try raw("POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nF;q=1\r\n{\"input\":\"abc\"}\r\n0\r\nX-Trailer: ok\r\n\r\n");
    defer trailer.deinit();
    try trailer.status("200");
}

test "worker pool options compile against the concrete service seam" {
    try testing.expectError(error.InvalidWorkerCount, server.run(testing.io, testing.allocator, StandIn{}, .{ .workers = 0 }));
}
