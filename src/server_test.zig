const std = @import("std");
const version = @import("version.zig");
const server = @import("server.zig");
const serving = @import("service.zig");
const prompt = @import("chat_prompt.zig");
const Allocator = std.mem.Allocator;
const testing = std.testing;
const Value = std.json.Value;

test {
    _ = @import("inference_backend.zig");
    _ = @import("user_config.zig");
}

const StandIn = struct {
    model_id: []const u8 = "test-model",
    backend: []const u8 = "test-backend",
    model_family: []const u8 = "qwen4",
    default_sampling: sampling.Options = .{},
    expected_sampling: ?sampling.Options = null,

    const sampling = @import("sampling.zig");
    const Request = serving.Request;
    const Sink = serving.Sink;
    const Result = struct {
        text: []const u8,
        prompt_tokens: usize = 7,
        completion_tokens: usize = 2,
        finish_reason: serving.Finish = .stop,
        stats: serving.Stats = .{},
    };

    pub fn defaultSampling(self: StandIn) sampling.Options {
        return self.default_sampling;
    }

    pub fn vocabSize(_: StandIn) usize {
        return 256;
    }

    pub fn generate(self: StandIn, a: Allocator, r: Request, sink: ?Sink) !Result {
        if (self.expected_sampling) |expected| try testing.expectEqual(expected, r.samplingOptions());
        const last = r.messages[r.messages.len - 1];
        if (std.mem.eql(u8, last.content, "think loop")) return .{
            .text = "plan 😀</think>answer",
            .stats = .{ .think_loop_broken = true },
        };
        if (std.mem.eql(u8, last.content, "verify replay")) {
            const formatted = try prompt.formatWithEffort(a, .qwen4, r.messages, r.thinking, r.reasoning_effort, r.tools, r.json_object);
            defer a.free(formatted);
            try contains(formatted, "<|im_start|>assistant\n<think>first\nsecond</think>answer<|im_end|>\n");
        }
        if (last.media) |media| switch (media) {
            .image => |uri| if (!std.mem.startsWith(u8, uri, "data:image/png;base64,")) return error.TestUnexpectedMedia,
            .video => |frames| if (frames.len != 2 or !std.mem.startsWith(u8, frames[0], "data:image/png;base64,")) return error.TestUnexpectedMedia,
        };
        if (std.mem.eql(u8, last.content, "busy")) return error.QueueFull;
        if (std.mem.eql(u8, last.content, "context")) {
            if (r.context_usage) |ctx| ctx.* = .{ .prompt_tokens = 16384, .max_context = 16384, .requested_max_tokens = r.max_tokens };
            return error.ContextLengthExceeded;
        }
        if (std.mem.eql(u8, last.content, "zero")) return .{ .text = "zero callbacks", .completion_tokens = 0 };
        if (std.mem.eql(u8, last.content, "options")) {
            if (r.messages.len != 2 or r.messages[0].role != .developer or !std.mem.eql(u8, r.messages[0].content, "rules") or
                r.max_tokens != 5 or r.temperature != 0.25 or r.top_p != 0.5 or r.top_k != 4 or r.stop.len != 1 or
                !std.mem.eql(u8, r.stop[0], "END") or !r.thinking) return error.TestWrongOptions;
            return .{ .text = "</think>hello 😀" };
        }
        if (r.json_object) return .{ .text = if (std.mem.eql(u8, last.content, "bad json")) "not JSON" else "```json\n{\"ok\":true}\n```" };
        if (r.tools) |tools| {
            if (std.mem.find(u8, tools, "weather") == null) return error.TestWrongTools;
            const qwen = "<tool_call><function=weather><parameter=city>Paris</parameter></function></tool_call>";
            const deepseek = "<｜DSML｜ calls><｜DSML｜ invoke name=\"weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
            const bad = "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>";
            const explicit = "<think>plan 😀</think>Checking " ++ qwen ++ " Done.";
            const implicit = "plan 😀</think>Checking " ++ qwen ++ " Done.";
            const text = if (std.mem.eql(u8, last.content, "deepseek")) deepseek else if (std.mem.eql(u8, last.content, "bad tool")) bad else if (std.mem.eql(u8, last.content, "thinking tools")) blk: {
                if (!r.thinking or r.reasoning_effort != .high) return error.TestWrongOptions;
                break :blk implicit;
            } else if (std.mem.eql(u8, last.content, "explicit reasoning")) blk: {
                if (!r.thinking) return error.TestWrongOptions;
                break :blk explicit;
            } else if (std.mem.eql(u8, last.content, "no reasoning")) blk: {
                if (r.thinking or r.reasoning_effort != .none) return error.TestWrongOptions;
                break :blk qwen;
            } else qwen;
            if (sink) |s| {
                try (s.start orelse return error.TestMissingStart)(s.context);
                try (s.idle orelse return error.TestMissingIdle)(s.context);
                for (text) |byte| try s.write(s.context, &.{byte});
            }
            return .{ .text = text, .completion_tokens = 20 };
        }
        if (sink) |s| {
            try s.write(s.context, "hello ");
            if (std.mem.eql(u8, last.content, "fail midstream")) return error.TestInternalError;
            try s.write(s.context, "\xf0\x9f");
            try s.write(s.context, "\x98\x80");
        }
        return .{ .text = "hello 😀", .finish_reason = if (r.max_tokens == 1) .length else .stop };
    }

    pub fn countTokens(_: StandIn, _: Allocator, text: []const u8) !usize {
        // Keep this deliberately different from a byte or whitespace count.
        try testing.expectEqualStrings("plan 😀", text);
        return 3;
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
    return rawWith(StandIn{}, request);
}

fn rawWith(service: anytype, request: []const u8) !Exchange {
    return rawWithLog(service, request, null);
}

fn rawWithLog(service: anytype, request: []const u8, log: ?*std.Io.Writer) !Exchange {
    var r = std.Io.Reader.fixed(request);
    // receiveHead uses the reader's buffer size as an upper bound.
    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    var http: std.http.Server = .init(&r, &w.writer);
    http.reader.max_head_len = @min(http.reader.max_head_len, server.max_head_bytes);
    if (log) |writer| {
        try server.serveHttpLogged(testing.io, testing.allocator, service, &http, writer);
    } else try server.serveHttp(testing.io, testing.allocator, service, &http);
    return .{ .wire = try w.toOwnedSlice() };
}

fn post(path: []const u8, body: []const u8) !Exchange {
    return postWith(StandIn{}, path, body);
}

fn postWith(service: anytype, path: []const u8, body: []const u8) !Exchange {
    const request = try postRequest(testing.allocator, path, body);
    defer testing.allocator.free(request);
    return rawWith(service, request);
}

fn postRequest(a: Allocator, path: []const u8, body: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ path, body.len, body });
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

test "server models, health, and Prometheus histograms" {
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

test "server chat request mapping and JSON completion" {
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

test "all generation routes inherit each sampling setting and validate explicit overrides" {
    const defaults: StandIn.sampling.Options = .{
        .temperature = 1,
        .top_k = 20,
        .top_p = 0.95,
        .min_p = 0.02,
        .presence_penalty = 0.5,
        .frequency_penalty = -0.5,
        .repetition_penalty = 1.1,
    };
    const cases = .{
        .{ chat_path, "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]" },
        .{ responses_path, "{\"input\":\"hello\"" },
        .{ anthropic_path, "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":4" },
    };
    inline for (cases) |case| {
        var fake: StandIn = .{ .default_sampling = defaults, .expected_sampling = defaults };
        const omitted = try postWith(fake, case[0], case[1] ++ "}");
        defer omitted.deinit();
        try omitted.status("200");

        fake.expected_sampling.?.temperature = 0;
        const greedy = try postWith(fake, case[0], case[1] ++ ",\"temperature\":0}");
        defer greedy.deinit();
        try greedy.status("200");

        fake.expected_sampling = .{ .temperature = 100, .top_k = 256, .min_p = 1, .presence_penalty = -2, .frequency_penalty = 2, .repetition_penalty = 0.01 };
        const explicit = try postWith(fake, case[0], case[1] ++ ",\"temperature\":100,\"top_k\":256,\"top_p\":1,\"min_p\":1,\"presence_penalty\":-2,\"frequency_penalty\":2,\"repetition_penalty\":0.01}");
        defer explicit.deinit();
        try explicit.status("200");

        for ([_][]const u8{
            "\"temperature\":-0.01",      "\"temperature\":100.1",    "\"top_k\":257",               "\"top_k\":2.5",              "\"top_p\":0",
            "\"min_p\":-0.01",            "\"min_p\":1.01",           "\"presence_penalty\":2.01",   "\"presence_penalty\":\"1\"", "\"frequency_penalty\":-2.01",
            "\"frequency_penalty\":true", "\"repetition_penalty\":0", "\"repetition_penalty\":2.01",
        }) |invalid| {
            const body = try std.fmt.allocPrint(testing.allocator, "{s},{s}}}", .{ case[1], invalid });
            defer testing.allocator.free(body);
            const e = try postWith(fake, case[0], body);
            defer e.deinit();
            try e.status("400");
        }
    }
}

test "server complete log surfaces a broken think loop without exposing the delimiter" {
    var log: std.Io.Writer.Allocating = .init(testing.allocator);
    defer log.deinit();
    const req = try postRequest(testing.allocator, chat_path,
        \\{"messages":[{"role":"user","content":"think loop"}],"enable_thinking":true}
    );
    defer testing.allocator.free(req);
    const response = try rawWithLog(StandIn{}, req, &log.writer);
    defer response.deinit();
    try response.status("200");
    try contains(response.wire, "\"reasoning_content\":\"plan 😀\"");
    try contains(response.wire, "\"content\":\"answer\"");
    try no(response.wire, "</think>");
    try contains(log.written(), "zord-engine complete ");
    try contains(log.written(), "\"think_loop_broken\":true");
}

test "server response and Anthropic nonstreaming schemas" {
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

test "server embedding batch and little endian FP32 base64" {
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

test "server SSE Chat, Responses and Anthropic have distinct lifecycle and valid UTF-8" {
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

test "server zero-callback SSE completion, errors before headers, and SSE-only errors after headers" {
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

test "server JSON mode buffers to validate output, custom tool streams validate call arguments" {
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

test "server typed HTTP framing, validation, and unsupported media errors" {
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
    try contains(context.wire, "prompt_tokens (16384)");
    try contains(context.wire, "requested_max_tokens (4096)");
    try contains(context.wire, "max_context (16384)");
    const missing = try post(responses_path, "{\"model\":\"missing\",\"input\":\"hello\"}");
    defer missing.deinit();
    try missing.status("404");
    try contains(missing.wire, "model_not_found");
    const busy = try post("/v1/embeddings", "{\"input\":[\"hello\",\"busy\"]}");
    defer busy.deinit();
    try busy.status("503");
}

test "server HTTP vision accepts inline data for images and video frames, never remote URLs" {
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

test "server bounded framing is independent of request buffering" {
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

test "server worker pool options compile against the concrete service seam" {
    try testing.expectError(error.InvalidWorkerCount, server.run(testing.io, testing.allocator, StandIn{}, .{ .workers = 0 }));
}

const weather = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"weather\"}}]";

test "server tool SSE emits keepalive, split UTF-8 reasoning, content, and live indexed calls" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const live = try post(chat_path, "{\"stream\":true,\"stream_options\":{\"include_usage\":true},\"reasoning_effort\":\"high\",\"messages\":[{\"role\":\"user\",\"content\":\"thinking tools\"}]," ++ weather ++ "}");
    defer live.deinit();
    try live.status("200");
    const wire = try live.decode(a);
    try contains(wire, ": keepalive\n\n");
    try no(wire, "<think>");
    try no(wire, "<tool_call>");
    try no(wire, "<function=");
    var content: std.ArrayList(u8) = .empty;
    var reasoning: std.ArrayList(u8) = .empty;
    var count: usize = 0;
    var stopped = false;
    var saw_usage = false;
    var lines = std.mem.splitScalar(u8, wire, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: {")) continue;
        const value = try std.json.parseFromSliceLeaky(Value, a, line[6..], .{});
        const choices = field(value, "choices").array.items;
        const usage = field(value, "usage");
        if (choices.len == 0) {
            try testing.expect(stopped and !saw_usage);
            try testing.expectEqual(@as(i64, 3), field(field(usage, "completion_tokens_details"), "reasoning_tokens").integer);
            try testing.expectEqual(@as(i64, 20), field(usage, "completion_tokens").integer);
            saw_usage = true;
            continue;
        }
        try testing.expect(!stopped and usage == .null);
        const choice = choices[0];
        const delta = field(choice, "delta");
        const text = field(delta, "content");
        const thought = field(delta, "reasoning_content");
        if (text == .string) try content.appendSlice(a, text.string);
        if (thought == .string) try reasoning.appendSlice(a, thought.string);
        const calls = field(delta, "tool_calls");
        if (calls == .array) for (calls.array.items) |call| {
            try testing.expectEqualStrings("Checking ", content.items);
            try testing.expectEqualStrings("plan 😀", reasoning.items);
            try testing.expectEqual(@as(i64, @intCast(count)), field(call, "index").integer);
            try testing.expect(std.mem.startsWith(u8, field(call, "id").string, "call_"));
            try testing.expectEqualStrings("function", field(call, "type").string);
            const function = field(call, "function");
            try testing.expectEqualStrings("weather", field(function, "name").string);
            try testing.expectEqualStrings("{\"city\":\"Paris\"}", field(function, "arguments").string);
            count += 1;
        };
        const finish_reason = field(choice, "finish_reason");
        if (finish_reason == .string) {
            try testing.expectEqualStrings("tool_calls", finish_reason.string);
            try testing.expectEqual(@as(usize, 1), count);
            stopped = true;
        }
    }
    try testing.expect(stopped and saw_usage);
    try testing.expectEqualStrings("Checking  Done.", content.items);
    try testing.expect(std.mem.endsWith(u8, wire, "data: [DONE]\n\n"));

    const full = try post(chat_path, "{\"enable_thinking\":true,\"messages\":[{\"role\":\"user\",\"content\":\"explicit reasoning\"}]," ++ weather ++ "}");
    defer full.deinit();
    try full.status("200");
    const full_json = try full.json(a);
    const msg = field(field(full_json, "choices").array.items[0], "message");
    const usage = field(full_json, "usage");
    try testing.expectEqual(@as(i64, 3), field(field(usage, "completion_tokens_details"), "reasoning_tokens").integer);
    try testing.expectEqual(@as(i64, 20), field(usage, "completion_tokens").integer);
    try testing.expectEqualStrings("plan 😀", field(msg, "reasoning_content").string);
    try testing.expectEqualStrings("Checking  Done.", field(msg, "content").string);
    try testing.expectEqual(@as(usize, 1), field(msg, "tool_calls").array.items.len);

    const disabled = try post(chat_path, "{\"reasoning_effort\":\"none\",\"messages\":[{\"role\":\"user\",\"content\":\"no reasoning\"}]," ++ weather ++ "}");
    defer disabled.deinit();
    try disabled.status("200");
    try no(disabled.wire, "reasoning_content");
    try testing.expectEqual(@as(i64, 0), field(field(field(try disabled.json(a), "usage"), "completion_tokens_details"), "reasoning_tokens").integer);

    const invalid = try post(chat_path,
        \\{"reasoning_effort":"extreme","messages":[{"role":"user","content":"hi"}]}
    );
    defer invalid.deinit();
    try invalid.status("400");
    try contains(invalid.wire, "reasoning_effort");
}

test "server replays assistant reasoning across Chat Completions, Responses and Messages" {
    const chat_messages =
        \\{"messages":[{"role":"user","content":"first question"},{"role":"assistant","content":"answer","reasoning_content":"  first\nsecond\n","reasoning":"ignored"},{"role":"user","content":"verify replay"}]}
    ;
    const chat_alias =
        \\{"messages":[{"role":"user","content":"first question"},{"role":"assistant","content":"answer","reasoning_content":null,"reasoning":" first\nsecond "},{"role":"user","content":"verify replay"}]}
    ;
    const anthropic_messages =
        \\{"max_tokens":32,"messages":[{"role":"user","content":"first question"},{"role":"assistant","content":[{"type":"thinking","thinking":"  first","signature":"sig"},{"type":"thinking","thinking":"second\n"},{"type":"text","text":"answer"}]},{"role":"user","content":"verify replay"}]}
    ;
    const response_items =
        \\{"input":[{"role":"user","content":"first question"},{"role":"assistant","content":"answer","reasoning":" first\nsecond "},{"role":"user","content":"verify replay"}]}
    ;
    const cases = .{
        .{ chat_path, chat_messages },           .{ chat_path, chat_alias },
        .{ anthropic_path, anthropic_messages }, .{ responses_path, response_items },
    };
    inline for (cases) |item| {
        const response = try post(item[0], item[1]);
        defer response.deinit();
        try response.status("200");
        try contains(response.wire, "hello");
    }

    const bad = try post(chat_path,
        \\{"messages":[{"role":"assistant","content":"answer","reasoning_content":[]},{"role":"user","content":"verify replay"}]}
    );
    defer bad.deinit();
    try bad.status("400");
    try contains(bad.wire, "reasoning_content");
}

test "server Responses defaults to 4096 max_output_tokens" {
    const response = try post(responses_path, "{\"input\":\"hello\"}");
    defer response.deinit();
    try response.status("200");
    try contains(response.wire, "\"max_output_tokens\":4096");
}

test "server logs request start and completion with the default clamped to context" {
    const message = [_]prompt.Message{.{ .role = .user, .content = "Hi" }};
    const formatted = try prompt.format(testing.allocator, .qwen4, &message, false, null, false);
    defer testing.allocator.free(formatted);
    const context = formatted.len + 3;
    const s = try serving.Service.open(testing.io, std.heap.smp_allocator, .{ .synthetic = true, .context = context, .slots = 1 }, 0);
    defer s.close();
    s.prefill_chunk = 1;
    var log: std.Io.Writer.Allocating = .init(testing.allocator);
    defer log.deinit();
    const request = try postRequest(testing.allocator, chat_path ++ "?ignored=1",
        \\{"messages":[{"role":"user","content":"Hi"}]}
    );
    defer testing.allocator.free(request);
    const clamped = try rawWithLog(s, request, &log.writer);
    defer clamped.deinit();
    try clamped.status("200");
    try contains(clamped.wire, "\"completion_tokens\":3");
    try contains(clamped.wire, "\"finish_reason\":\"length\"");

    var lines = std.mem.tokenizeScalar(u8, log.written(), '\n');
    const start_prefix = "zord-engine request ";
    const start = lines.next().?;
    try testing.expect(std.mem.startsWith(u8, start, start_prefix));
    const complete_prefix = "zord-engine complete ";
    const complete = lines.next().?;
    try testing.expect(std.mem.startsWith(u8, complete, complete_prefix));
    try testing.expectEqual(null, lines.next());
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const start_json = try std.json.parseFromSliceLeaky(Value, a, start[start_prefix.len..], .{});
    const complete_json = try std.json.parseFromSliceLeaky(Value, a, complete[complete_prefix.len..], .{});
    for ([_]Value{ start_json, complete_json }) |event| {
        try testing.expectEqualStrings("POST", field(event, "method").string);
        try testing.expectEqualStrings(chat_path, field(event, "path").string);
        try testing.expectEqual(@as(i64, @intCast(formatted.len)), field(event, "prompt_tokens").integer);
        try testing.expectEqual(@as(i64, 0), field(event, "prefix_matched_tokens").integer);
    }
    try testing.expectEqual(@as(i64, 3), field(start_json, "max_tokens").integer);
    try testing.expect(!field(start_json, "stream").bool);
    try testing.expect(!field(start_json, "tools").bool);
    try testing.expect(!field(start_json, "thinking").bool);
    try testing.expectEqual(.null, std.meta.activeTag(start_json.object.get("reasoning_effort").?));
    try testing.expect(!field(complete_json, "prefix_cache_hit").bool);
    const rate = field(complete_json, "prefill_tok_per_s");
    try testing.expect(switch (rate) {
        .float => rate.float > 0,
        .integer => rate.integer > 0,
        else => false,
    });
    try testing.expectEqual(@as(i64, 4096), field(complete_json, "requested_max_tokens").integer);
    try testing.expectEqualStrings("length", field(complete_json, "finish_reason").string);

    log.writer.end = 0;
    const oversized_request = try postRequest(a, chat_path, "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," ++ weather ++ "}");
    const too_long = try rawWithLog(s, oversized_request, &log.writer);
    defer too_long.deinit();
    try too_long.status("400");
    try no(too_long.wire, "text/event-stream");
    try contains(too_long.wire, "context_length_exceeded");
    try contains(too_long.wire, "requested_max_tokens (4096)");
    const expected = try std.fmt.allocPrint(testing.allocator, "max_context ({d})", .{context});
    defer testing.allocator.free(expected);
    try contains(too_long.wire, expected);
    try no(log.written(), "zord-engine request ");
    const error_prefix = "zord-engine error ";
    try testing.expect(std.mem.startsWith(u8, log.written(), error_prefix));
    const rejected = try std.json.parseFromSliceLeaky(Value, a, log.written()[error_prefix.len..], .{});
    try testing.expectEqual(@as(i64, 4096), field(rejected, "requested_max_tokens").integer);
    try testing.expectEqual(.null, field(rejected, "finish_reason"));
    try testing.expectEqualStrings("context_length_exceeded", field(rejected, "failure").string);
}

test "server logs xhigh thinking and reports reasoning tokens at the length limit" {
    const service = try serving.Service.open(testing.io, std.heap.smp_allocator, .{ .synthetic = true, .context = 256, .slots = 1 }, 0);
    defer service.close();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var log: std.Io.Writer.Allocating = .init(testing.allocator);
    defer log.deinit();
    const wire = try postRequest(a, chat_path,
        \\{"reasoning_effort":"xhigh","max_tokens":3,"messages":[{"role":"user","content":"Hi"}]}
    );
    const response = try rawWithLog(service, wire, &log.writer);
    defer response.deinit();
    try response.status("200");
    const result = try response.json(a);
    const choice = field(result, "choices").array.items[0];
    try testing.expectEqualStrings("length", field(choice, "finish_reason").string);
    try testing.expectEqual(@as(usize, 3), field(field(choice, "message"), "reasoning_content").string.len);
    try testing.expectEqual(@as(i64, 3), field(field(field(result, "usage"), "completion_tokens_details"), "reasoning_tokens").integer);
    const prefix = "zord-engine request ";
    var lines = std.mem.splitScalar(u8, log.written(), '\n');
    const line = lines.next().?;
    try testing.expect(std.mem.startsWith(u8, line, prefix));
    const start = try std.json.parseFromSliceLeaky(Value, a, line[prefix.len..], .{});
    try testing.expect(field(start, "thinking").bool);
    try testing.expectEqualStrings("xhigh", field(start, "reasoning_effort").string);
}

test "server checkpoint templates receive reasoning effort alongside tools" {
    const a = testing.allocator;
    const messages: []const prompt.Message = &.{.{ .role = .user, .content = "Weather?" }};
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"weather\"}}]";
    const qwen = try prompt.formatWithEffort(a, .qwen4, messages, true, .minimal, tools, false);
    defer a.free(qwen);
    try contains(qwen, "Reasoning effort is set to low.");
    try contains(qwen, "<tool_call>");
    try testing.expect(std.mem.endsWith(u8, qwen, "<think>"));
    const deepseek = try prompt.formatWithEffort(a, .deepseek_v4, messages, true, .medium, tools, false);
    defer a.free(deepseek);
    try contains(deepseek, "Reasoning Effort: 50");
    try contains(deepseek, "<｜DSML｜ calls>");
    try testing.expect(std.mem.endsWith(u8, deepseek, "<think>"));
}

test "server missing model, config, tokenizer, HPLE and vision diagnostics identify the exact path" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const scratch = arena.allocator();
    var diagnostics: std.Io.Writer.Allocating = .init(a);
    defer diagnostics.deinit();
    const missing_root = try std.fs.path.join(scratch, &.{ root, "missing-model" });
    try testing.expectError(error.FileNotFound, serving.checkModelPathsWithDiagnostics(io, a, .{ .root = missing_root }, &diagnostics.writer));
    try contains(diagnostics.writer.buffered(), missing_root);
    try contains(diagnostics.writer.buffered(), "--model DIR");
    for ([_]struct { file: []const u8, hint: []const u8 }{
        .{ .file = "config.json", .hint = "--model DIR" },
        .{ .file = "tokenizer.json", .hint = "--tokenizer DIR or FILE" },
        .{ .file = "weights.hple", .hint = "--hple PATH" },
        .{ .file = "vision.safetensors", .hint = "install the vision weights" },
    }) |item| {
        diagnostics.writer.end = 0;
        const path = try std.fs.path.join(scratch, &.{ root, item.file });
        const opt: serving.Options = .{
            .root = root,
            .hple = if (std.mem.endsWith(u8, item.file, ".hple")) path else null,
            .vision_enabled = std.mem.eql(u8, item.file, "vision.safetensors"),
        };
        try testing.expectError(error.FileNotFound, serving.checkModelPathsWithDiagnostics(io, a, opt, &diagnostics.writer));
        try contains(diagnostics.writer.buffered(), path);
        try contains(diagnostics.writer.buffered(), item.hint);
        try tmp.dir.writeFile(io, .{ .sub_path = item.file, .data = "{}" });
    }
}

// Delay the inference owner at a prefill boundary, not the HTTP worker. This
// simulates a long backend operation without model weights or GPU timings.
const GatedService = struct {
    model_id: []const u8 = "synthetic",
    model_family: []const u8 = "qwen4",
    backend: []const u8 = "cpu",
    inner: *serving.Service,
    release: std.atomic.Value(bool) = .init(false),
    at_boundary: std.atomic.Value(bool) = .init(false),
    failure: ?anyerror = null,

    const Probe = struct {
        gate: *GatedService,
        caller: std.Thread.Id,
        peer: *serving.Control,
        checks: usize = 0,

        fn check(ctx: ?*anyopaque) bool {
            const self: *Probe = @ptrCast(@alignCast(ctx.?));
            if (self.peer.isCancelled()) return true;
            if (std.Thread.getCurrentId() == self.caller) return false;
            self.checks += 1;
            if (self.checks == 6) {
                self.gate.at_boundary.store(true, .release);
                while (!self.gate.release.load(.acquire)) {
                    std.Io.sleep(testing.io, .fromMilliseconds(2), .awake) catch unreachable;
                }
            }
            return self.peer.isCancelled();
        }
    };

    pub fn generate(self: *GatedService, a: Allocator, request: serving.Request, sink: ?serving.Sink) !serving.Result {
        var r = request;
        var probe: Probe = .{ .gate = self, .caller = std.Thread.getCurrentId(), .peer = r.control.? };
        var control: serving.Control = .{ .probe = Probe.check, .ctx = &probe };
        r.control = &control;
        return self.inner.generate(a, r, sink);
    }

    pub fn countTokens(self: *GatedService, a: Allocator, text: []const u8) !usize {
        return self.inner.countTokens(a, text);
    }

    pub fn embed(self: *GatedService, a: Allocator, input: []const u8) !serving.Embedding {
        return self.inner.embed(a, input);
    }

    pub fn metrics(self: *GatedService) serving.Metrics {
        return self.inner.metrics();
    }

    fn exchange(self: *GatedService, stream: std.Io.net.Stream) void {
        defer stream.close(testing.io);
        server.serveStream(testing.io, std.heap.smp_allocator, self, stream) catch |err| {
            self.failure = err;
        };
    }
};

fn awaitWire(stream: std.Io.net.Stream, a: Allocator, needle: []const u8) ![]u8 {
    const io = testing.io;
    const deadline = std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromSeconds(6), .clock = .awake });
    var wire: std.ArrayList(u8) = .empty;
    errdefer wire.deinit(a);
    while (std.mem.find(u8, wire.items, needle) == null) {
        var buf: [1024]u8 = undefined;
        var vec = [_][]u8{&buf};
        var storage: [1]std.Io.Operation.Storage = undefined;
        var batch: std.Io.Batch = .init(&storage);
        defer batch.cancel(io);
        batch.addAt(0, .{ .net_read = .{ .socket_handle = stream.socket.handle, .data = &vec } });
        try batch.awaitConcurrent(io, .{ .deadline = deadline });
        const read = try batch.next().?.result.net_read;
        if (read.data_len == 0) return error.EndOfStream;
        try wire.appendSlice(a, buf[0..read.data_len]);
    }
    return wire.toOwnedSlice(a);
}

fn waitQueued(engine: *serving.Service, expected: usize) !void {
    const io = testing.io;
    const deadline = std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromSeconds(2), .clock = .awake });
    while (engine.metrics().queued != expected) {
        if (deadline.durationFromNow(io).raw.nanoseconds <= 0) return error.QueueStateTimeout;
        try std.Io.sleep(io, .fromMilliseconds(2), .awake);
    }
}

test "server real socket receives tool headers and timed prefill heartbeat then releases disconnected lane" {
    if (!@import("builtin").os.tag.isDarwin() and @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const io = testing.io;
    const a = testing.allocator;
    const engine = try serving.Service.open(io, std.heap.smp_allocator, .{ .synthetic = true, .slots = 1 }, 1);
    defer engine.close();
    engine.prefill_chunk = 1;
    var gate: GatedService = .{ .inner = engine };
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try addr.listen(io, .{});
    defer listener.deinit(io);
    const client = try listener.socket.address.connect(io, .{ .mode = .stream });
    var closed = false;
    defer if (!closed) client.close(io);
    const accepted = try listener.accept(io);
    const worker = std.Thread.spawn(.{}, GatedService.exchange, .{ &gate, accepted }) catch |err| {
        accepted.close(io);
        return err;
    };
    var joined = false;
    defer if (!joined) {
        if (!closed) {
            client.close(io);
            closed = true;
        }
        gate.release.store(true, .release);
        worker.join();
    };
    const request = try postRequest(a, chat_path, "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]," ++ weather ++ "}");
    defer a.free(request);
    var tx = client.writer(io, &.{});
    try tx.interface.writeAll(request);
    const headers = try awaitWire(client, a, ": keepalive\n\n");
    defer a.free(headers);
    try contains(headers, "HTTP/1.1 200 OK");
    try contains(headers, "Content-Type: text/event-stream");
    try no(headers, "[DONE]");
    try testing.expect(gate.at_boundary.load(.acquire));
    try testing.expectEqual(@as(usize, 1), engine.metrics().active);
    try testing.expectEqual(@as(usize, 0), engine.metrics().generated);

    // The active lane is still blocked. Abandon a second client while it is
    // queued; its ticket must be unlinked without waiting for the active lane.
    {
        var queued: GatedService = .{ .inner = engine, .release = .init(true) };
        const queued_client = try listener.socket.address.connect(io, .{ .mode = .stream });
        var queued_closed = false;
        defer if (!queued_closed) queued_client.close(io);
        const queued_socket = try listener.accept(io);
        const queued_worker = std.Thread.spawn(.{}, GatedService.exchange, .{ &queued, queued_socket }) catch |err| {
            queued_socket.close(io);
            return err;
        };
        var queued_joined = false;
        defer if (!queued_joined) {
            if (!queued_closed) {
                queued_client.close(io);
                queued_closed = true;
            }
            gate.release.store(true, .release);
            queued_worker.join();
        };
        var queued_tx = queued_client.writer(io, &.{});
        try queued_tx.interface.writeAll(request);
        try waitQueued(engine, 1);
        queued_client.close(io);
        queued_closed = true;
        try waitQueued(engine, 0);
        queued_worker.join();
        queued_joined = true;
        try testing.expectEqual(@as(?anyerror, error.Canceled), queued.failure);
        try testing.expectEqual(@as(usize, 1), engine.metrics().active);
    }

    client.close(io);
    closed = true;
    gate.release.store(true, .release);
    worker.join();
    joined = true;
    try testing.expectEqual(@as(?anyerror, error.Canceled), gate.failure);
    try testing.expectEqual(@as(usize, 0), engine.metrics().active);
    try testing.expectEqual(@as(usize, 0), engine.metrics().generated);
    const next = try engine.generate(a, .{ .messages = &.{.{ .role = .user, .content = "next" }}, .max_tokens = 1 }, null);
    defer a.free(next.text);
    try testing.expectEqual(@as(usize, 1), next.completion_tokens);
}

test "server-side cancellation after SSE start still terminates HTTP/1.1 chunked framing cleanly" {
    const api = @import("http_api.zig");
    const a = testing.allocator;
    const ServerCancelService = struct {
        model_id: []const u8 = "local",
        backend: []const u8 = "synthetic",
        model_family: []const u8 = "qwen4_moe",

        pub fn metrics(_: *@This()) serving.Metrics {
            return .{};
        }

        pub fn embed(_: *@This(), _: std.mem.Allocator, _: []const u8) !serving.Embedding {
            return error.EmbeddingsUnsupported;
        }

        pub fn countTokens(_: *@This(), _: std.mem.Allocator, text: []const u8) !usize {
            return text.len;
        }

        pub fn generate(_: *@This(), _: std.mem.Allocator, req: serving.Request, sink: ?serving.Sink) !serving.Result {
            if (sink) |s| try s.write(s.context, "partial response ");
            // Simulate server-initiated cancellation (e.g. shutdown or timeout)
            // while the client socket is still open (peer_disconnected == false).
            if (req.control) |c| c.cancelled.store(true, .release);
            return error.Canceled;
        }
    };
    var svc: ServerCancelService = .{};
    const req_bytes = try postRequest(a, chat_path, "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer a.free(req_bytes);
    var in_reader = std.Io.Reader.fixed(req_bytes);
    var out_buf: [8192]u8 = undefined;
    var out_writer = std.Io.Writer.fixed(&out_buf);
    var http: std.http.Server = .init(&in_reader, &out_writer);
    var control: serving.Control = .{};
    var head_req = try http.receiveHead();
    var obs: api.Observation = .{};
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const body_start = std.mem.find(u8, req_bytes, "\r\n\r\n").? + 4;
    try testing.expectError(error.Canceled, api.handle(testing.io, arena.allocator(), &svc, &head_req, .chat, req_bytes[body_start..], &control, &obs));
    const wire = out_writer.buffered();
    try contains(wire, "HTTP/1.1 200 OK");
    try contains(wire, "transfer-encoding: chunked");
    try contains(wire, "partial response ");
    try contains(wire, "\"code\":\"canceled\"");
    // Must end with valid HTTP/1.1 zero-length terminating chunk so clients never see Invalid EOF state.
    try testing.expect(std.mem.endsWith(u8, wire, "0\r\n\r\n"));
}
