//! API validation, service adaptation, and response encoding.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const chat_prompt = @import("chat_prompt.zig");
const Message = chat_prompt.Message;
const Media = chat_prompt.Media;
const Part = chat_prompt.Part;
const ReasoningEffort = chat_prompt.ReasoningEffort;
const release = @import("version.zig");
const inference = @import("service.zig");
const sampling = @import("sampling.zig");
const HttpRequest = std.http.Server.Request;
const Writer = std.Io.Writer;
const eql = std.mem.eql;

pub const powered_by = release.powered_by;
const powered: std.http.Header = .{ .name = "X-Powered-By", .value = powered_by };
const json_type: std.http.Header = .{ .name = "Content-Type", .value = "application/json" };
const sse_headers = [_]std.http.Header{ powered, .{ .name = "Content-Type", .value = "text/event-stream" }, .{ .name = "Cache-Control", .value = "no-cache" } };
const max_messages = 512;
// The service clamps after tokenizing; a large requested limit does not
// increase allocation or execution beyond the loaded context window.
const max_tokens = @min(std.math.maxInt(usize), std.math.maxInt(i64));
const max_batch = 128;
const max_tools = 64;

pub const Observation = struct {
    status: std.http.Status = .ok,
    prompt_tokens: usize = 0,
    prefix_matched_tokens: usize = 0,
    prefix_cache_skipped: ?inference.PrefixBudgetSkip = null,
    visual_cache_hits: usize = 0,
    visual_cache_misses: usize = 0,
    prefilled_tokens: usize = 0,
    prefill_elapsed: f64 = 0,
    prefill_tok_per_s: f64 = 0,
    requested_max_tokens: ?usize = null,
    finish_reason: ?[]const u8 = null,
    ttft: f64 = 0,
    generated: usize = 0,
    decode_tps: f64 = 0,
    spec_accepted: usize = 0,
    spec_proposed: usize = 0,
    tool_calls: usize = 0,
    think_loop_broken: bool = false,
    failure: ?[]const u8 = null,
    on_start: ?StartObserver = null,

    pub const Start = struct {
        inference: inference.Start,
        stream: bool,
        tools: bool,
        thinking: bool,
        reasoning_effort: ?[]const u8,
        sampling: sampling.Options,
    };
    pub const StartObserver = struct {
        context: *const anyopaque,
        notify: *const fn (*const anyopaque, Start) void,
    };

    fn reject(obs: *Observation, req: *HttpRequest, style: ErrorStyle, f: Failure) !void {
        obs.status = f.status;
        obs.failure = f.code;
        try sendError(req, style, f);
    }
};

pub const ErrorStyle = enum { openai, anthropic };
pub const Route = enum {
    chat,
    responses,
    embeddings,
    messages,
    models,
    health,
    metrics,

    pub fn parse(path: []const u8) ?Route {
        const paths = .{
            .{ "/v1/chat/completions", .chat }, .{ "/v1/responses", .responses },
            .{ "/v1/embeddings", .embeddings }, .{ "/v1/messages", .messages },
            .{ "/v1/models", .models },         .{ "/health", .health },
            .{ "/metrics", .metrics },
        };
        inline for (paths) |pair| if (eql(u8, path, pair[0])) return pair[1];
        return null;
    }

    pub fn method(r: Route) std.http.Method {
        return switch (r) {
            .models, .health, .metrics => .GET,
            else => .POST,
        };
    }

    pub fn errorStyle(r: Route) ErrorStyle {
        return if (r == .messages) .anthropic else .openai;
    }
};

pub const Failure = struct {
    status: std.http.Status,
    code: []const u8,
    message: []const u8,
    param: ?[]const u8 = null,

    pub const bad_framing: Failure = .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid or truncated HTTP request." };
    pub const headers_too_large: Failure = .{ .status = .request_header_fields_too_large, .code = "headers_too_large", .message = "Request headers exceed the size limit." };
    pub const body_too_large: Failure = .{ .status = .payload_too_large, .code = "body_too_large", .message = "Request body exceeds the size limit." };
    pub const unsupported_encoding: Failure = .{ .status = .unsupported_media_type, .code = "unsupported_encoding", .message = "Compressed HTTP request bodies are not supported." };
    pub const expectation_failed: Failure = .{ .status = .expectation_failed, .code = "unsupported_expectation", .message = "Only Expect: 100-continue is supported." };
    pub const not_found: Failure = .{ .status = .not_found, .code = "not_found", .message = "Unknown endpoint." };
    pub const unavailable: Failure = .{ .status = .service_unavailable, .code = "queue_full", .message = "The server is busy; please retry." };
    pub const internal: Failure = .{ .status = .internal_server_error, .code = "internal_error", .message = "The server could not complete the request." };
    const invalid_json: Failure = .{ .status = .bad_request, .code = "invalid_json", .message = "Expected a bounded JSON object without duplicate keys." };
    const invalid_output: Failure = .{ .status = .bad_gateway, .code = "invalid_model_output", .message = "The model did not produce valid output for the requested format." };
    const model_missing: Failure = .{ .status = .not_found, .code = "model_not_found", .message = "The requested model is not loaded.", .param = "model" };

    fn write(f: Failure, style: ErrorStyle, w: *Writer) Writer.Error!void {
        switch (style) {
            .openai => try std.json.Stringify.value(.{ .@"error" = .{
                .message = f.message,
                .type = if (@backingInt(f.status) < 500) "invalid_request_error" else "server_error",
                .param = f.param,
                .code = f.code,
            } }, .{}, w),
            .anthropic => try std.json.Stringify.value(.{ .type = "error", .@"error" = .{
                .type = switch (f.status) {
                    .service_unavailable => "overloaded_error",
                    .not_found => "not_found_error",
                    .payload_too_large => "request_too_large",
                    else => if (@backingInt(f.status) < 500) "invalid_request_error" else "api_error",
                },
                .message = f.message,
                .code = if (eql(u8, f.code, "context_length_exceeded")) f.code else null,
            } }, .{ .emit_null_optional_fields = false }, w),
        }
    }
};

pub fn sendRawError(w: *Writer, f: Failure) Writer.Error!void {
    var buf: [1024]u8 = undefined;
    var body: Writer = .fixed(&buf);
    try f.write(.openai, &body);
    try w.print("HTTP/1.1 {d} {s}\r\nConnection: close\r\nX-Powered-By: " ++ powered_by ++ "\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n{s}\r\n{s}", .{
        @backingInt(f.status),                                              f.status.phrase() orelse "", body.end,
        if (f.status == .service_unavailable) "Retry-After: 1\r\n" else "", body.buffered(),
    });
    try w.flush();
}

pub fn sendError(req: *HttpRequest, style: ErrorStyle, f: Failure) !void {
    try errorWithHeader(req, style, f, if (f.status == .service_unavailable) .{ .name = "Retry-After", .value = "1" } else null);
}

pub fn methodError(req: *HttpRequest, style: ErrorStyle, allowed: std.http.Method) !void {
    try errorWithHeader(req, style, .{ .status = .method_not_allowed, .code = "method_not_allowed", .message = "HTTP method not allowed for this endpoint." }, .{ .name = "Allow", .value = @tagName(allowed) });
}

fn errorWithHeader(req: *HttpRequest, style: ErrorStyle, f: Failure, extra: ?std.http.Header) !void {
    var buf: [1024]u8 = undefined;
    var body: Writer = .fixed(&buf);
    try f.write(style, &body);
    const headers = [_]std.http.Header{ powered, json_type, extra orelse powered };
    try req.respond(body.buffered(), .{ .status = f.status, .version = req.head.version, .keep_alive = false, .extra_headers = headers[0..if (extra == null) 2 else 3] });
}

fn jsonResponse(a: Allocator, req: *HttpRequest, payload: anytype) !void {
    const bytes = try std.json.Stringify.valueAlloc(a, payload, .{});
    try req.respond(bytes, .{ .version = req.head.version, .keep_alive = false, .extra_headers = &.{ powered, json_type } });
}

fn serviceFailure(err: anyerror, usage: inference.ContextUsage, detail: []u8) Failure {
    return switch (err) {
        error.QueueFull, error.ShuttingDown => .unavailable,
        error.InvalidContextLength, error.ContextLengthExceeded, error.PromptTooLong, error.SequenceTooLong, error.ContextFull => blk: {
            var f: Failure = .{
                .status = .bad_request,
                .code = "context_length_exceeded",
                .message = "The input and output token budget exceed the model context window.",
            };
            if (usage.max_context != 0) {
                var w: Writer = .fixed(detail);
                w.print("{s} ", .{f.message}) catch break :blk f;
                usage.format(&w) catch break :blk f;
                f.message = w.buffered();
            }
            break :blk f;
        },
        error.InvalidRequest => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid request." },
        error.EmptyPrompt, error.EmptyInput => .{ .status = .bad_request, .code = "invalid_request", .message = "Prompt or input must not be empty." },
        error.InvalidMaxTokens => .{ .status = .bad_request, .code = "invalid_request", .message = "max_tokens must be greater than zero." },
        error.InvalidStopSequence => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid stop sequence (must be non-empty valid UTF-8 <= 256 bytes)." },
        error.TooManyStopSequences => .{ .status = .bad_request, .code = "invalid_request", .message = "Too many stop sequences (maximum 16)." },
        error.InvalidSamplingParameters => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid sampling parameters." },
        error.ExplicitChatControlToken => .{ .status = .bad_request, .code = "invalid_request", .message = "Message content contains a literal chat control token." },
        error.InvalidUtf8 => .{ .status = .bad_request, .code = "invalid_request", .message = "Request text contains invalid UTF-8." },
        error.InvalidToolJson => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid tools JSON payload." },
        error.InvalidToolName => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid tool or parameter name." },
        error.InvalidToolCalls => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid assistant tool_calls field." },
        error.InvalidToolArguments => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid tool call arguments JSON." },
        error.InvalidToolResult => .{ .status = .bad_request, .code = "invalid_request", .message = "Invalid tool result message." },
        error.InvalidMediaRole => .{ .status = .bad_request, .code = "invalid_request", .message = "Media attachments are only allowed on user or tool messages." },
        error.TooManyMediaAttachments => .{ .status = .bad_request, .code = "invalid_request", .message = "Too many media attachments in request." },
        error.EmptyMediaPath => .{ .status = .bad_request, .code = "invalid_request", .message = "Media attachment path must not be empty." },
        error.EmptyVideoFrames => .{ .status = .bad_request, .code = "invalid_request", .message = "Video attachment must include at least one frame." },
        error.MultipleMediaAttachments => .{
            .status = .bad_request,
            .code = "unsupported_feature",
            .message = "This model supports at most one media attachment per request.",
        },
        error.DeepSeekVideoUnsupported => .{
            .status = .bad_request,
            .code = "unsupported_feature",
            .message = "DeepSeek supports still images, not video.",
        },
        error.Unsupported, error.UnsupportedMedia, error.UnsupportedMediaSource, error.UnsupportedVisionOption, error.UnsupportedImageFormat, error.InvalidImage, error.ImageLimitExceeded, error.InvalidMediaData, error.InvalidVideoFrameCount, error.InvalidVisionPlaceholder, error.EmbeddingsUnsupported, error.UnsupportedEmbeddings => .{
            .status = .bad_request,
            .code = "unsupported_feature",
            .message = "The model does not support this request.",
        },
        else => blk: {
            if (err != error.Canceled and err != error.WriteFailed) std.log.debug("HTTP service error: {s}", .{@errorName(err)});
            break :blk .internal;
        },
    };
}

fn object(v: Value) ?std.json.ObjectMap {
    return if (v == .object) v.object else null;
}
fn field(v: Value, name: []const u8) Value {
    return if (object(v)) |o| o.get(name) orelse .null else .null;
}
fn string(v: Value) ?[]const u8 {
    return if (v == .string) v.string else null;
}
fn is(v: Value, s: []const u8) bool {
    return if (string(v)) |text| eql(u8, text, s) else false;
}

/// The std parser is iterative but the prompt/JSON writer is not. Keep both
/// nesting and per-request allocation bounded before materializing a Value.
fn boundedJson(bytes: []const u8) bool {
    var depth: usize = 0;
    var structures: usize = 0;
    var in_string = false;
    var escaped = false;
    for (bytes) |c| {
        if (in_string) {
            if (escaped) escaped = false else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
        } else switch (c) {
            '"' => in_string = true,
            '{', '[' => {
                depth += 1;
                structures += 1;
                if (depth > 48) return false;
            },
            '}', ']' => depth -|= 1,
            ',', ':' => structures += 1,
            else => {},
        }
        if (structures > 32768) return false;
    }
    return true;
}

fn parseJson(a: Allocator, bytes: []const u8) !Value {
    if (!boundedJson(bytes)) return error.InvalidRequest;
    return std.json.parseFromSliceLeaky(Value, a, bytes, .{ .duplicate_field_behavior = .@"error" });
}

const Generation = inference.Request;

const ToolSpec = struct {
    names: []const []const u8 = &.{},
    raw: ?[]const u8 = null,
    required: bool = false,
    parallel: bool = true,
    named: ?[]const u8 = null,

    fn has(self: ToolSpec, name: []const u8) bool {
        for (self.names) |known| if (eql(u8, known, name)) return true;
        return false;
    }
};

const GenerationOptions = struct {
    request: Generation,
    stream: bool,
    include_usage: bool,
    tool_spec: ToolSpec,
};

const Validator = struct {
    a: Allocator,
    issue: Failure = .invalid_json,
    media_count: usize = 0,
    sampling_defaults: sampling.Options = .{},
    vocab: usize = 524288,

    fn fail(v: *Validator, param: []const u8, message: []const u8) error{InvalidRequest} {
        v.issue = .{ .status = .bad_request, .code = "invalid_request", .message = message, .param = param };
        return error.InvalidRequest;
    }

    fn unsupported(v: *Validator, param: []const u8) error{InvalidRequest} {
        return v.fail(param, "This API feature is not supported by this server.");
    }

    fn flag(v: *Validator, req: Value, key: []const u8, default: bool) !bool {
        return switch (field(req, key)) {
            .null => default,
            .bool => |b| b,
            else => v.fail(key, "Expected a boolean."),
        };
    }

    fn count(v: *Validator, req: Value, key: []const u8, default: usize, lo: usize, hi: usize) !usize {
        switch (field(req, key)) {
            .null => return default,
            .integer => |n| if (n >= lo and n <= hi) return @intCast(n),
            else => {},
        }
        return v.fail(key, "Expected an integer within the supported range.");
    }

    fn samplingNumber(v: *Validator, req: Value, comptime key: []const u8) !f32 {
        const n: f64 = switch (field(req, key)) {
            .null => return @field(v.sampling_defaults, key),
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => return v.fail(key, "Expected a number."),
        };
        if (!@field(sampling.float_ranges, key).contains(n)) return v.fail(key, "Number outside the supported range.");
        return @floatCast(n);
    }

    fn checkModel(v: *Validator, data: Value, model: []const u8) !void {
        const model_value = field(data, "model");
        if (model_value == .null) return;
        const requested = string(model_value) orelse return v.fail("model", "Expected a model ID string.");
        if (!eql(u8, requested, model) and !eql(u8, requested, "local")) {
            v.issue = .model_missing;
            return error.InvalidRequest;
        }
    }

    fn stopList(v: *Validator, data: Value, key: []const u8) ![]const []const u8 {
        const val = field(data, key);
        if (val == .null) return &.{};
        const is_chat_stop = eql(u8, key, "stop");
        if (is_chat_stop) if (string(val)) |s| {
            if (s.len == 0 or s.len > 256) return v.fail(key, "Invalid stop sequence length.");
            const out = try v.a.alloc([]const u8, 1);
            out[0] = s;
            return out;
        };
        const limit: usize = if (is_chat_stop) 4 else 16;
        if (val != .array or val.array.items.len > limit) return v.fail(key, "Expected a bounded array of stop sequences.");
        const out = try v.a.alloc([]const u8, val.array.items.len);
        for (val.array.items, out) |item, *s| {
            s.* = string(item) orelse return v.fail(key, "Expected a stop sequence string.");
            if (s.len == 0 or s.len > 256) return v.fail(key, "Invalid stop sequence length.");
        }
        return out;
    }

    fn appendText(v: *Validator, list: *std.ArrayList(u8), bytes: []const u8) !void {
        try list.appendSlice(v.a, bytes);
    }

    fn optionalReasoning(v: *Validator, val: Value, param: []const u8) !?[]const u8 {
        if (val == .null) return null;
        const text = string(val) orelse return v.fail(param, "Expected a reasoning text string or null.");
        return if (text.len == 0) null else text;
    }

    fn appendReasoning(v: *Validator, list: *std.ArrayList(u8), text: []const u8) !void {
        if (text.len == 0) return;
        if (list.items.len != 0) try list.append(v.a, '\n');
        try v.appendText(list, text);
    }

    const Content = struct { text: []const u8 = "", parts: []const Part = &.{} };

    fn contentParts(v: *Validator, content: Value, route: Route, param: []const u8, allow_media: bool, reasoning_out: ?*std.ArrayList(u8)) !Content {
        if (string(content)) |text| return .{ .text = text };
        if (content != .array or content.array.items.len == 0 or content.array.items.len > max_messages) return v.fail(param, "Expected text or a non-empty array of content blocks.");
        var text: std.ArrayList(u8) = .empty;
        var parts: std.ArrayList(Part) = .empty;
        for (content.array.items) |part| {
            const kind = field(part, "type");
            if (is(kind, "text") or (route == .responses and (is(kind, "input_text") or is(kind, "output_text")))) {
                const bytes = string(field(part, "text")) orelse return v.fail(param, "Expected text in each text block.");
                if (allow_media) try parts.append(v.a, .{ .text = bytes }) else try v.appendText(&text, bytes);
            } else if (route == .responses and is(kind, "reasoning_text")) {
                const dst = reasoning_out orelse return v.fail(param, "Unsupported content block for this role.");
                if (try v.optionalReasoning(field(part, "text"), param)) |thought| try v.appendReasoning(dst, thought);
            } else {
                if (!allow_media) return v.fail(param, "Unsupported content block for this role.");
                const media = try v.mediaPart(part, route, param);
                try parts.append(v.a, .{ .media = media });
            }
        }
        return if (allow_media) v.orderedContent(parts.items) else .{ .text = text.items };
    }

    fn orderedContent(v: *Validator, parts: []const Part) !Content {
        for (parts) |part| if (part == .media) return .{ .parts = parts };
        // Keep plain-text requests in the legacy representation.
        if (parts.len == 1) return .{ .text = parts[0].text };
        var text: std.ArrayList(u8) = .empty;
        for (parts) |part| try v.appendText(&text, part.text);
        return .{ .text = text.items };
    }

    fn addMedia(v: *Validator, param: []const u8) !void {
        if (v.media_count == chat_prompt.max_media_attachments) return v.fail(param, std.fmt.comptimePrint("Too many media attachments (maximum {d} per request).", .{chat_prompt.max_media_attachments}));
        v.media_count += 1;
    }

    fn mediaPart(v: *Validator, part: Value, route: Route, param: []const u8) !Media {
        const kind = field(part, "type");
        if (route == .messages and is(kind, "image")) {
            try v.addMedia(param);
            const source = field(part, "source");
            if (!is(field(source, "type"), "base64")) return v.fail(param, "Expected an inline base64 image source.");
            const mime = string(field(source, "media_type")) orelse return v.fail(param, "Expected media_type.");
            const bytes = string(field(source, "data")) orelse return v.fail(param, "Expected base64 image data.");
            if (!eql(u8, mime, "image/png") and !eql(u8, mime, "image/jpeg") and !eql(u8, mime, "image/x-portable-pixmap")) return v.fail(param, "Unsupported image media type.");
            const uri = try std.fmt.allocPrint(v.a, "data:{s};base64,{s}", .{ mime, bytes });
            return .{ .image = try v.inlineImage(.{ .string = uri }, param) };
        }
        if ((route == .chat or route == .responses) and (is(kind, "image_url") or (route == .responses and is(kind, "input_image")))) {
            try v.addMedia(param);
            const val = field(part, "image_url");
            return .{ .image = try v.inlineImage(if (val == .object) field(val, "url") else val, param) };
        }
        if ((route == .chat or route == .responses) and is(kind, "video_url")) {
            try v.addMedia(param);
            const val = field(part, "video_url");
            const frames = if (val == .array) val else field(val, "frames");
            if (frames != .array or frames.array.items.len == 0 or frames.array.items.len > 64)
                return v.fail(param, "Video needs one to 64 inline image frames, not a URL or container.");
            const result = try v.a.alloc([]const u8, frames.array.items.len);
            for (frames.array.items, result) |frame, *item| item.* = try v.inlineImage(frame, param);
            return .{ .video = result };
        }
        return v.fail(param, "Unsupported content block type.");
    }

    fn inlineImage(v: *Validator, value: Value, param: []const u8) ![]const u8 {
        const uri = string(value) orelse return v.fail(param, "Expected a base64 inline PNG, JPEG or PPM image data URL.");
        for ([_][]const u8{ "data:image/png;base64,", "data:image/jpeg;base64,", "data:image/x-portable-pixmap;base64," }) |prefix| {
            if (uri.len > prefix.len and std.mem.startsWith(u8, uri, prefix)) return uri;
        }
        return v.fail(param, "Only inline base64 image data URLs are allowed. The server does not read client paths or fetch URLs.");
    }

    fn appendMessage(v: *Validator, msgs: *std.ArrayList(Message), message: Message) !void {
        if (msgs.items.len >= max_messages) return v.fail("messages", "Too many message or tool-result entries.");
        try msgs.append(v.a, message);
    }

    fn responsesReasoning(v: *Validator, entry: Value, reasoning: *std.ArrayList(u8)) !void {
        // Only cleartext content is replayable as native model reasoning.
        // An ID, encrypted content, or a summary alone need not contain it.
        const content = field(entry, "content");
        if (content == .null) return;
        if (content != .array or content.array.items.len > max_messages)
            return v.fail("input", "Expected a bounded array of reasoning_text blocks in reasoning content.");
        for (content.array.items) |part| {
            if (!is(field(part, "type"), "reasoning_text")) return v.fail("input", "Expected a reasoning_text block.");
            if (try v.optionalReasoning(field(part, "text"), "input")) |text| try v.appendReasoning(reasoning, text);
        }
    }

    fn flushResponsesReasoning(v: *Validator, msgs: *std.ArrayList(Message), reasoning: *std.ArrayList(u8)) !void {
        if (reasoning.items.len == 0) return;
        try v.appendMessage(msgs, .{ .role = .assistant, .content = "", .reasoning_content = reasoning.items });
        reasoning.* = .empty;
    }

    // Replay historical calls so their output items have the native tool context.
    // This does not enable generating tool calls on the Responses route.
    fn responsesCalls(v: *Validator, msgs: *std.ArrayList(Message), entries: []const Value, reasoning: *std.ArrayList(u8)) !void {
        if (entries.len > max_tools) return v.fail("input", "Too many function calls in one turn.");
        const calls = try v.a.alloc(ChatTool, entries.len);
        for (entries, calls) |entry, *call| {
            const id = string(field(entry, "call_id")) orelse "";
            const name = string(field(entry, "name")) orelse "";
            const args = string(field(entry, "arguments")) orelse return v.fail("input", "Expected a function arguments string.");
            if (id.len == 0 or name.len == 0) return v.fail("input", "Expected a call_id and name in function_call.");
            call.* = .{ .id = id, .function = .{ .name = name, .arguments = args } };
        }
        try v.appendMessage(msgs, .{
            .role = .assistant,
            .content = "",
            .reasoning_content = if (reasoning.items.len != 0) reasoning.items else null,
            .tool_calls = try std.json.Stringify.valueAlloc(v.a, calls, .{}),
        });
        reasoning.* = .empty;
    }

    fn messageList(v: *Validator, data: Value, route: Route) ![]const Message {
        const key: []const u8 = if (route == .responses) "input" else "messages";
        v.media_count = 0;
        var msgs: std.ArrayList(Message) = .empty;
        switch (route) {
            .messages, .responses => {
                const instructions_key: []const u8 = if (route == .messages) "system" else "instructions";
                const system = field(data, instructions_key);
                if (system != .null) {
                    const text = if (route == .messages) (try v.contentParts(system, route, instructions_key, false, null)).text else string(system) orelse return v.fail(instructions_key, "Expected an instruction string.");
                    try v.appendMessage(&msgs, .{ .role = .system, .content = text });
                }
            },
            else => {},
        }
        const input = field(data, key);
        if (route == .responses) if (string(input)) |text| {
            if (text.len == 0) return v.fail(key, "Expected non-empty input.");
            try v.appendMessage(&msgs, .{ .role = .user, .content = text });
            return msgs.items;
        };
        if (input != .array or input.array.items.len == 0 or input.array.items.len > max_messages)
            return v.fail(key, "Expected a non-empty bounded message array.");
        var response_reasoning: std.ArrayList(u8) = .empty;
        const entries = input.array.items;
        var i: usize = 0;
        while (i < entries.len) {
            const entry = entries[i];
            i += 1;
            const kind = field(entry, "type");
            if (route == .responses) {
                if (is(kind, "reasoning")) {
                    try v.responsesReasoning(entry, &response_reasoning);
                    continue;
                }
                if (is(kind, "function_call")) {
                    const start = i - 1;
                    while (i < entries.len and is(field(entries[i], "type"), "function_call")) : (i += 1) {}
                    try v.responsesCalls(&msgs, entries[start..i], &response_reasoning);
                    continue;
                }
                if (is(kind, "function_call_output")) {
                    const id = string(field(entry, "call_id")) orelse "";
                    if (id.len == 0) return v.fail(key, "Expected a call_id in function_call_output.");
                    const output = try v.contentParts(field(entry, "output"), route, key, true, null);
                    try v.flushResponsesReasoning(&msgs, &response_reasoning);
                    try v.appendMessage(&msgs, .{ .role = .tool, .tool_call_id = id, .content = output.text, .parts = output.parts });
                    continue;
                }
                if (kind != .null and !is(kind, "message")) return v.unsupported(key);
            }
            const role_name = string(field(entry, "role")) orelse return v.fail(key, "Each message must have a role.");
            const role = std.meta.stringToEnum(@FieldType(Message, "role"), role_name) orelse return v.fail(key, "Unknown message role.");
            if (route == .messages and role != .user and role != .assistant) return v.fail(key, "Anthropic messages must use the user or assistant role.");
            if (route == .responses and role == .tool) return v.unsupported(key);
            const content = field(entry, "content");
            if (route == .messages and content == .array) {
                try v.anthropicMessage(&msgs, role, content.array.items);
                continue;
            }
            var calls: ?[]const u8 = null;
            var call_id: ?[]const u8 = null;
            if (route == .chat) {
                const raw_calls = field(entry, "tool_calls");
                if (raw_calls != .null) {
                    if (role != .assistant or raw_calls != .array or raw_calls.array.items.len == 0 or raw_calls.array.items.len > max_tools)
                        return v.fail(key, "Expected tool calls on an assistant message.");
                    for (raw_calls.array.items) |call| {
                        if (!is(field(call, "type"), "function") or !nonemptyString(field(call, "id")) or
                            !nonemptyString(field(field(call, "function"), "name")) or string(field(field(call, "function"), "arguments")) == null)
                            return v.fail(key, "Expected a function tool call with an ID, name and arguments string.");
                    }
                    calls = try std.json.Stringify.valueAlloc(v.a, raw_calls, .{});
                }
                if (role == .tool) {
                    call_id = string(field(entry, "tool_call_id"));
                    if (call_id == null or call_id.?.len == 0) return v.fail(key, "Expected tool_call_id on tool messages.");
                }
            }
            var reasoning: ?[]const u8 = null;
            if ((route == .chat or route == .responses) and role == .assistant) {
                const preferred = try v.optionalReasoning(field(entry, "reasoning_content"), "reasoning_content");
                const fallback = try v.optionalReasoning(field(entry, "reasoning"), "reasoning");
                reasoning = preferred orelse fallback;
            }
            const response_assistant = route == .responses and role == .assistant;
            // Pair preceding Responses reasoning items with their assistant message.
            // Don't carry them through a user or system boundary into a later turn.
            if (route == .responses and !response_assistant) try v.flushResponsesReasoning(&msgs, &response_reasoning);
            const parsed: Content = if (content == .null and (calls != null or reasoning != null or (response_assistant and response_reasoning.items.len != 0)))
                .{}
            else
                try v.contentParts(content, route, key, role == .user or role == .tool, if (response_assistant) &response_reasoning else null);
            if (response_assistant and response_reasoning.items.len != 0) {
                reasoning = response_reasoning.items;
                response_reasoning = .empty;
            }
            try v.appendMessage(&msgs, .{ .role = role, .content = parsed.text, .reasoning_content = reasoning, .parts = parsed.parts, .tool_calls = calls, .tool_call_id = call_id });
        }
        try v.flushResponsesReasoning(&msgs, &response_reasoning);
        return msgs.items;
    }

    fn appendAnthropicUser(v: *Validator, msgs: *std.ArrayList(Message), ordered: []const Part) !void {
        const parsed = try v.orderedContent(ordered);
        if (parsed.text.len != 0 or parsed.parts.len != 0)
            try v.appendMessage(msgs, .{ .role = .user, .content = parsed.text, .parts = parsed.parts });
    }

    fn anthropicMessage(v: *Validator, msgs: *std.ArrayList(Message), role: @FieldType(Message, "role"), parts: []const Value) !void {
        if (parts.len == 0 or parts.len > max_messages) return v.fail("messages", "Expected a non-empty bounded content array.");
        var text: std.ArrayList(u8) = .empty;
        var reasoning: std.ArrayList(u8) = .empty;
        var calls: std.ArrayList(ChatTool) = .empty;
        var ordered: std.ArrayList(Part) = .empty;
        for (parts) |part| {
            const kind = field(part, "type");
            if (is(kind, "text")) {
                const bytes = string(field(part, "text")) orelse return v.fail("messages", "Expected text in each text block.");
                if (role == .user) try ordered.append(v.a, .{ .text = bytes }) else try v.appendText(&text, bytes);
            } else if (role == .user and is(kind, "image")) {
                const media = try v.mediaPart(part, .messages, "messages");
                try ordered.append(v.a, .{ .media = media });
            } else if (role == .assistant and is(kind, "thinking")) {
                try v.appendReasoning(&reasoning, string(field(part, "thinking")) orelse return v.fail("messages", "Expected text in each thinking block."));
            } else if (role == .assistant and is(kind, "tool_use")) {
                const id = string(field(part, "id")) orelse "";
                const name = string(field(part, "name")) orelse "";
                const args = field(part, "input");
                if (id.len == 0 or name.len == 0 or args != .object or calls.items.len >= max_tools)
                    return v.fail("messages", "Expected a tool_use ID, name and input object.");
                try calls.append(v.a, .{ .id = id, .function = .{ .name = name, .arguments = try std.json.Stringify.valueAlloc(v.a, args, .{}) } });
            } else if (role == .user and is(kind, "tool_result")) {
                const id = string(field(part, "tool_use_id")) orelse "";
                if (id.len == 0) return v.fail("messages", "Expected a tool_use_id in tool_result.");
                try v.appendAnthropicUser(msgs, ordered.items);
                ordered = .empty;
                const result = field(part, "content");
                const parsed: Content = if (result == .null) .{} else try v.contentParts(result, .messages, "messages", true, null);
                try v.appendMessage(msgs, .{ .role = .tool, .tool_call_id = id, .content = parsed.text, .parts = parsed.parts });
            } else {
                return v.fail("messages", "Unsupported content block for this role.");
            }
        }
        if (role == .user) return v.appendAnthropicUser(msgs, ordered.items);
        try v.appendMessage(msgs, .{
            .role = role,
            .content = text.items,
            .reasoning_content = if (reasoning.items.len == 0) null else reasoning.items,
            .tool_calls = if (calls.items.len == 0) null else try std.json.Stringify.valueAlloc(v.a, calls.items, .{}),
        });
    }

    fn toolSpec(v: *Validator, data: Value, route: Route) !ToolSpec {
        const raw = field(data, "tools");
        const choice = field(data, "tool_choice");
        const none = is(choice, "none") or is(field(choice, "type"), "none");
        if (raw == .null or (raw == .array and raw.array.items.len == 0)) {
            if (choice != .null and !none and !is(choice, "auto") and !is(field(choice, "type"), "auto"))
                return v.fail("tool_choice", "This tool choice requires tools.");
            return .{};
        }
        if (route == .responses) return v.unsupported("tools");
        if (raw != .array or raw.array.items.len > max_tools) return v.fail("tools", "Expected a bounded array of function tools.");
        const names = try v.a.alloc([]const u8, raw.array.items.len);
        const Normalized = struct { type: []const u8 = "function", function: struct { name: []const u8, description: ?[]const u8, parameters: Value } };
        const definitions = try v.a.alloc(Normalized, names.len);
        for (raw.array.items, names, definitions, 0..) |tool, *name, *definition, i| {
            const def = if (route == .chat) field(tool, "function") else tool;
            const typ = field(tool, "type");
            if ((route == .chat and !is(typ, "function")) or (route == .messages and typ != .null and !is(typ, "custom")))
                return v.unsupported("tools");
            name.* = string(field(def, "name")) orelse return v.fail("tools", "Every function tool must have a name.");
            if (name.len == 0 or name.len > 64) return v.fail("tools", "Function names must have 1–64 characters.");
            for (name.*) |c| if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '-') return v.fail("tools", "Invalid character in function name.");
            for (names[0..i]) |previous| if (eql(u8, previous, name.*)) return v.fail("tools", "Duplicate function name.");
            const schema = field(def, if (route == .chat) "parameters" else "input_schema");
            if (schema != .object and !(route == .chat and schema == .null)) return v.fail("tools", "Expected a tool parameter schema object.");
            if (try v.flag(def, "strict", false)) return v.unsupported("tools.function.strict");
            definition.* = .{ .function = .{ .name = name.*, .description = string(field(def, "description")), .parameters = if (schema == .null) .{ .object = .empty } else schema } };
        }
        if (none) return .{};
        var spec: ToolSpec = .{ .names = names };
        spec.parallel = if (route == .chat) try v.flag(data, "parallel_tool_calls", true) else !try v.flag(choice, "disable_parallel_tool_use", false);
        if (choice == .null or is(choice, "auto") or is(field(choice, "type"), "auto")) {
            // Default: the model may answer directly instead of calling a tool.
        } else if ((route == .chat and is(choice, "required")) or (route == .messages and is(field(choice, "type"), "any"))) {
            spec.required = true;
        } else if ((route == .chat and is(field(choice, "type"), "function")) or (route == .messages and is(field(choice, "type"), "tool"))) {
            const name = string(field(if (route == .chat) field(choice, "function") else choice, "name")) orelse "";
            if (!spec.has(name)) return v.fail("tool_choice", "Named tool choice must refer to a declared function.");
            spec.named = name;
            spec.required = true;
            spec.parallel = false;
        } else return v.fail("tool_choice", "Invalid tool choice.");
        const selected = if (spec.named) |name| for (definitions, 0..) |d, i| {
            if (eql(u8, d.function.name, name)) break definitions[i .. i + 1];
        } else unreachable else definitions;
        spec.raw = try std.json.Stringify.valueAlloc(v.a, selected, .{ .emit_null_optional_fields = false });
        return spec;
    }

    fn effort(v: *Validator, val: Value, param: []const u8) !?ReasoningEffort {
        if (val == .null) return null;
        if (string(val)) |level| {
            if (eql(u8, level, "off")) return .none;
            if (std.meta.stringToEnum(ReasoningEffort, level)) |e| return e;
        }
        return v.fail(param, "Expected one of none, off, minimal, low, medium, high, or xhigh.");
    }

    const ThinkingMode = struct { enabled: bool, effort: ?ReasoningEffort };

    fn thinkingMode(v: *Validator, data: Value, route: Route) !ThinkingMode {
        const legacy: ?bool = switch (field(data, "thinking")) {
            .null => null,
            .bool => |enabled| if (route == .chat) enabled else return v.unsupported("thinking"),
            .object => |obj| if (route == .messages and is(obj.get("type") orelse .null, "disabled")) false else return v.unsupported("thinking"),
            else => return v.unsupported("thinking"),
        };
        const reasoning = field(data, "reasoning");
        const nested = if (route == .responses and reasoning != .null) blk: {
            const obj = object(reasoning) orelse return v.fail("reasoning", "Expected a reasoning options object.");
            for (obj.keys()) |key| if (!eql(u8, key, "effort")) return v.unsupported("reasoning");
            break :blk try v.effort(field(reasoning, "effort"), "reasoning.effort");
        } else null;
        const requested = (try v.effort(field(data, "reasoning_effort"), "reasoning_effort")) orelse nested;
        // Precedence for the boolean: enable_thinking > reasoning_effort >
        // reasoning.effort > legacy thinking. An effort level is a prompt hint,
        // not a hard budget; explicitly enabling with "none" uses the default hint.
        return .{ .enabled = try v.flag(data, "enable_thinking", if (requested) |e| e != .none else legacy orelse false), .effort = requested };
    }

    fn generation(v: *Validator, data: Value, route: Route) !GenerationOptions {
        const key: []const u8 = switch (route) {
            .chat => if (field(data, "max_completion_tokens") == .null) "max_tokens" else "max_completion_tokens",
            .messages => "max_tokens",
            .responses => "max_output_tokens",
            else => unreachable,
        };
        if (route == .messages and field(data, key) == .null) return v.fail(key, "max_tokens is required.");
        const n = try v.count(data, key, 4096, 1, max_tokens);
        const thinking = try v.thinkingMode(data, route);
        const fmt = switch (route) {
            .chat => field(data, "response_format"),
            .responses => field(field(data, "text"), "format"),
            else => .null,
        };
        const json_mode = is(field(fmt, "type"), "json_object");
        if (fmt != .null and !json_mode and !is(field(fmt, "type"), "text")) return v.unsupported("response_format");
        if (route == .chat) {
            if (try v.count(data, "n", 1, 1, 1) != 1) unreachable;
            if (try v.flag(data, "logprobs", false)) return v.unsupported("logprobs");
            if (try v.flag(data, "store", false)) return v.unsupported("store");
            for ([_][]const u8{ "seed", "logit_bias", "functions", "function_call", "modalities", "audio" }) |option|
                if (field(data, option) != .null) return v.unsupported(option);
        }
        if (route == .responses) {
            for ([_][]const u8{ "previous_response_id", "conversation", "prompt" }) |option|
                if (field(data, option) != .null) return v.unsupported(option);
            if (try v.flag(data, "store", false)) return v.unsupported("store");
            const truncation = field(data, "truncation");
            if (truncation != .null and !is(truncation, "disabled")) return v.unsupported("truncation");
            if (try v.flag(data, "background", false)) return v.unsupported("background");
        }
        const spec = try v.toolSpec(data, route);
        if (spec.raw != null and json_mode) return v.fail("response_format", "JSON object mode and active tools cannot be combined.");
        if (thinking.enabled and json_mode) return v.fail("thinking", "Thinking cannot be combined with JSON object mode.");
        const stream_options = field(data, "stream_options");
        if (stream_options != .null and (route != .chat or stream_options != .object)) return v.unsupported("stream_options");
        var messages = try v.messageList(data, route);
        if (messages.len == 0) return v.fail("messages", "Expected non-empty messages.");
        if (spec.required or !spec.parallel) {
            const guide = if (spec.named) |name| try std.fmt.allocPrint(v.a, "Call the available function {s} exactly once in this turn.", .{name}) else if (spec.required)
                (if (spec.parallel) "Call at least one of the available functions in this turn." else "Call exactly one of the available functions in this turn.")
            else
                "Call at most one function in this turn.";
            const extended = try v.a.alloc(Message, messages.len + 1);
            extended[0] = .{ .role = .system, .content = guide };
            @memcpy(extended[1..], messages);
            messages = extended;
        }
        return .{
            .request = .{
                .messages = messages,
                .max_tokens = n,
                .temperature = try v.samplingNumber(data, "temperature"),
                .top_p = try v.samplingNumber(data, "top_p"),
                .top_k = try v.count(data, "top_k", v.sampling_defaults.top_k, 0, v.vocab),
                .min_p = try v.samplingNumber(data, "min_p"),
                .presence_penalty = try v.samplingNumber(data, "presence_penalty"),
                .frequency_penalty = try v.samplingNumber(data, "frequency_penalty"),
                .repetition_penalty = try v.samplingNumber(data, "repetition_penalty"),
                .stop = try v.stopList(data, if (route == .messages) "stop_sequences" else "stop"),
                .tools = spec.raw,
                .json_object = json_mode,
                .thinking = thinking.enabled,
                .reasoning_effort = thinking.effort,
            },
            .stream = try v.flag(data, "stream", false),
            .include_usage = try v.flag(stream_options, "include_usage", false),
            .tool_spec = spec,
        };
    }
};

fn nonemptyString(val: Value) bool {
    return if (string(val)) |s| s.len != 0 else false;
}

const ChatTool = struct {
    id: []const u8,
    type: []const u8 = "function",
    function: struct { name: []const u8, arguments: []const u8 },
};

const Tokens = struct {
    input: usize = 0,
    output: usize = 0,
    reasoning: usize = 0,

    fn chat(t: Tokens) struct {
        prompt_tokens: usize,
        completion_tokens: usize,
        total_tokens: usize,
        completion_tokens_details: struct { reasoning_tokens: usize },
    } {
        return .{
            .prompt_tokens = t.input,
            .completion_tokens = t.output,
            .total_tokens = t.input +| t.output,
            .completion_tokens_details = .{ .reasoning_tokens = t.reasoning },
        };
    }
    fn messages(t: Tokens) struct { input_tokens: usize, output_tokens: usize } {
        return .{ .input_tokens = t.input, .output_tokens = t.output };
    }
    fn responses(t: Tokens) struct {
        input_tokens: usize,
        output_tokens: usize,
        total_tokens: usize,
        input_tokens_details: struct { cached_tokens: usize = 0 } = .{},
        output_tokens_details: struct { reasoning_tokens: usize = 0 } = .{},
    } {
        return .{
            .input_tokens = t.input,
            .output_tokens = t.output,
            .total_tokens = t.input +| t.output,
            .output_tokens_details = .{ .reasoning_tokens = t.reasoning },
        };
    }
};

const Finish = enum { stop, length };
const Meta = struct {
    id: []const u8,
    output_id: []const u8,
    created: i64,
    model: []const u8,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,

    var next: std.atomic.Value(u64) = .init(0);

    fn init(io: std.Io, a: Allocator, model: []const u8, route: Route, opts: Generation) !Meta {
        const now = std.Io.Clock.real.now(io);
        const sequence = next.fetchAdd(1, .monotonic);
        const prefix: []const u8 = switch (route) {
            .chat => "chatcmpl-",
            .responses => "resp_",
            .messages => "msg_",
            else => unreachable,
        };
        return .{
            .id = try std.fmt.allocPrint(a, "{s}{x}_{x}", .{ prefix, now.nanoseconds, sequence }),
            .output_id = if (route == .responses) try std.fmt.allocPrint(a, "msg_{x}_{x}", .{ now.nanoseconds, sequence }) else "",
            .created = @intCast(@divFloor(now.nanoseconds, std.time.ns_per_s)),
            .model = model,
            .max_output_tokens = opts.max_tokens,
            .temperature = opts.temperature,
            .top_p = opts.top_p,
        };
    }
};

const TextBlock = struct {
    type: []const u8 = "output_text",
    text: []const u8,
    annotations: [0]struct {} = .{},
    logprobs: [0]struct {} = .{},
};
const ReasoningTextBlock = struct { type: []const u8 = "reasoning_text", text: []const u8 };
const OutputItem = struct {
    id: []const u8,
    status: []const u8,
    kind: SegmentKind,
    text: ?[]const u8 = null,

    pub fn jsonStringify(item: OutputItem, jw: anytype) !void {
        switch (item.kind) {
            .text => {
                const content: []const TextBlock = if (item.text) |t| &.{.{ .text = t }} else &.{};
                try jw.write(.{ .id = item.id, .type = "message", .role = "assistant", .status = item.status, .content = content });
            },
            .reasoning => {
                const content: []const ReasoningTextBlock = if (item.text) |t| &.{.{ .text = t }} else &.{};
                try jw.write(.{ .id = item.id, .type = "reasoning", .status = item.status, .summary = [0]struct {}{}, .content = content });
            },
        }
    }
};

fn responseObject(meta: Meta, status: []const u8, output: []const OutputItem, usage: ?@typeInfo(@TypeOf(Tokens.responses)).@"fn".return_type.?, incomplete: bool) ResponseObject {
    return .{
        .id = meta.id,
        .created_at = meta.created,
        .model = meta.model,
        .status = status,
        .output = output,
        .usage = usage,
        .incomplete_details = if (incomplete) .{ .reason = "max_output_tokens" } else null,
        .max_output_tokens = meta.max_output_tokens,
        .temperature = meta.temperature,
        .top_p = meta.top_p,
    };
}
const ResponseUsage = @typeInfo(@TypeOf(Tokens.responses)).@"fn".return_type.?;
const ResponseObject = struct {
    id: []const u8,
    object: []const u8 = "response",
    created_at: i64,
    model: []const u8,
    status: []const u8,
    output: []const OutputItem,
    usage: ?ResponseUsage,
    incomplete_details: ?struct { reason: []const u8 },
    @"error": ?u8 = null,
    instructions: ?u8 = null,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    parallel_tool_calls: bool = false,
    tool_choice: []const u8 = "none",
    tools: [0]struct {} = .{},
    store: bool = false,
    metadata: Value = .{ .object = .empty },
};

const ToolCall = struct { id: []const u8, name: []const u8, input: Value, arguments: []const u8 };
const SegmentKind = enum { text, reasoning };
const Segment = struct {
    kind: SegmentKind,
    id: []const u8,
    bytes: std.ArrayList(u8) = .empty,

    fn item(s: Segment, status: []const u8, include_text: bool) OutputItem {
        return .{ .id = s.id, .status = status, .kind = s.kind, .text = if (include_text) s.bytes.items else null };
    }
};
const Block = union(enum) { segment: Segment, tool: usize };
const Output = struct {
    blocks: []const Block,
    calls: []const ToolCall,
    segment_open: bool,

    fn joined(output: Output, a: Allocator, kind: SegmentKind) ![]const u8 {
        var first: ?[]const u8 = null;
        var out: std.ArrayList(u8) = .empty;
        for (output.blocks) |block| switch (block) {
            .segment => |s| if (s.kind == kind) {
                if (first) |prefix| {
                    if (out.items.len == 0) try out.appendSlice(a, prefix);
                    try out.appendSlice(a, s.bytes.items);
                } else first = s.bytes.items;
            },
            .tool => {},
        };
        return if (out.items.len != 0) out.items else first orelse "";
    }

    fn countReasoningTokens(output: Output, a: Allocator, service: anytype) !usize {
        // Tokenize each isolated reasoning span. Do not count the think tags,
        // answer text or tool markup, or merge tokens across separate spans.
        var count: usize = 0;
        for (output.blocks) |block| switch (block) {
            .segment => |s| if (s.kind == .reasoning) {
                count += try service.countTokens(a, s.bytes.items);
            },
            .tool => {},
        };
        return count;
    }

    fn responseItems(output: Output, a: Allocator, status: []const u8) ![]const OutputItem {
        const items = try a.alloc(OutputItem, output.blocks.len);
        for (items, output.blocks, 0..) |*item, block, i| {
            item.* = block.segment.item(if (output.segment_open and i + 1 == items.len) status else "completed", true);
        }
        return items;
    }
};
const whitespace = " \t\r\n";
fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, whitespace);
}
fn starts(s: []const u8, prefix: []const u8) bool {
    return std.mem.startsWith(u8, s, prefix);
}

const CallData = struct { name: []const u8, args: Value };

fn jsonCall(a: Allocator, raw: Value) !CallData {
    const fn_field = field(raw, "function");
    const call = if (fn_field == .null) raw else fn_field;
    const name = string(field(call, "name")) orelse return error.InvalidModelOutput;
    var args = field(call, "arguments");
    if (string(args)) |s| args = try modelJson(a, s);
    return .{ .name = name, .args = args };
}

fn modelJson(a: Allocator, raw: []const u8) !Value {
    return parseJson(a, raw) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidModelOutput,
    };
}

fn schemaString(definitions: Value, name: []const u8, key: []const u8) bool {
    if (definitions != .array) return false;
    for (definitions.array.items) |tool| {
        const def = field(tool, "function");
        if (!is(field(def, "name"), name)) continue;
        return is(field(field(field(field(def, "parameters"), "properties"), key), "type"), "string");
    }
    return false;
}

const open_think = "<think>";
const close_think = "</think>";
const open_qwen = "<tool_call>";
const close_qwen = "</tool_call>";
const open_ds = "<｜DSML｜ calls>";
const close_ds = "</｜DSML｜ calls>";
const open_invoke = "<｜DSML｜ invoke name=\"";
const close_invoke = "</｜DSML｜ invoke>";
const open_function = "<function=";
const close_function = "</function>";
const reserved_tool = [_][]const u8{ "<tool_call", "</tool_call", "<｜DSML｜", "</｜DSML｜", "<｜tool▁call" };
const json_fence = "```json";
const close_fence = "```";
const max_markup = 1024 * 1024;

fn jsonOutput(a: Allocator, raw: []const u8) ![]const u8 {
    if (!std.unicode.utf8ValidateSlice(raw)) return error.InvalidModelOutput;
    var text = trim(raw);
    if (starts(text, open_think)) {
        const end = std.mem.find(u8, text, close_think) orelse return error.InvalidModelOutput;
        text = trim(text[end + close_think.len ..]);
    } else if (starts(text, close_think)) {
        text = trim(text[close_think.len..]);
    }
    if (starts(text, json_fence) and std.mem.endsWith(u8, text, close_fence) and text.len > json_fence.len + close_fence.len)
        text = trim(text[json_fence.len .. text.len - close_fence.len]);
    if ((try modelJson(a, text)) != .object) return error.InvalidModelOutput;
    return text;
}

// Find an object boundary without rescanning unfinished input on every token.
// Syntax and object contents are validated by the bounded JSON parser after that.
const JsonBoundary = struct {
    pos: usize = 0,
    depth: usize = 0,
    quoted: bool = false,
    escaped: bool = false,

    fn advance(b: *JsonBoundary, bytes: []const u8) error{InvalidModelOutput}!?usize {
        while (b.pos < bytes.len) {
            if (b.pos == max_markup) return error.InvalidModelOutput;
            const c = bytes[b.pos];
            b.pos += 1;
            if (b.quoted) {
                if (b.escaped) b.escaped = false else if (c == '\\') {
                    b.escaped = true;
                } else if (c == '"') b.quoted = false;
                continue;
            }
            switch (c) {
                '"' => b.quoted = true,
                '{', '[' => {
                    b.depth += 1;
                    if (b.depth > 48) return error.InvalidModelOutput;
                },
                '}', ']' => {
                    b.depth -= 1;
                    if (b.depth == 0) return b.pos;
                },
                else => {},
            }
        }
        return null;
    }
};

// One parser for live and buffered output. Only an incomplete UTF-8 character,
// possible tag/legacy envelope, or current tool field needs to wait for input.
// Slices retained in the output must not reference the reusable pending buffer.
const OutputParser = struct {
    const Phase = enum {
        probe,
        probe_fence,
        probe_json,
        probe_fence_end,
        plain,
        qwen_body,
        qwen_json,
        qwen_end,
        ds_body,
        call_name,
        call_item,
        parameter_head,
        parameter_mode,
        parameter_data,
    };
    const Tag = enum { think, end_think, qwen, deepseek };

    a: Allocator,
    meta: Meta,
    spec: ToolSpec,
    expose_reasoning: bool,
    reasoning: bool,
    phase: Phase,
    sse: ?*Sse = null,
    obs: *Observation,
    pending: std.ArrayList(u8) = .empty,
    head: usize = 0,
    scanned: usize = 0,
    blocks: std.ArrayList(Block) = .empty,
    calls: std.ArrayList(ToolCall) = .empty,
    segment_open: bool = false,
    trim_leading: bool = false,
    after_tool: bool = false,
    saw_answer: bool = false,
    json: JsonBoundary = .{},
    legacy_offset: usize = 0,
    legacy_calls: Value = .null,
    deepseek: bool = false,
    group_call_offset: usize = 0,
    call: CallData = undefined,
    args: std.json.ObjectMap = .empty,
    parameter: []const u8 = undefined,
    force_string: bool = false,
    definitions: ?Value = null,
    wrote_bytes: bool = false,
    callback_error: ?anyerror = null,

    fn init(a: Allocator, meta: Meta, opts: GenerationOptions, family: []const u8, sse: ?*Sse, obs: *Observation) OutputParser {
        // Both native templates end in an open <think> when thinking is enabled.
        const implicit = opts.request.thinking and (starts(family, "qwen4") or starts(family, "deepseek_v4"));
        return .{
            .a = a,
            .meta = meta,
            .spec = opts.tool_spec,
            .sse = sse,
            .obs = obs,
            .expose_reasoning = opts.request.thinking,
            .reasoning = implicit,
            .phase = if (opts.tool_spec.raw != null and !implicit) .probe else .plain,
        };
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const p: *OutputParser = @ptrCast(@alignCast(ctx));
        if (p.callback_error) |err| return err;
        if (bytes.len == 0) return;
        p.wrote_bytes = true;
        p.feed(bytes) catch |err| {
            p.callback_error = err;
            return err;
        };
    }

    fn start(ctx: *anyopaque) anyerror!void {
        const p: *OutputParser = @ptrCast(@alignCast(ctx));
        if (p.callback_error) |err| return err;
        p.sse.?.start() catch |err| {
            p.callback_error = err;
            return err;
        };
    }

    fn idle(ctx: *anyopaque) anyerror!void {
        const p: *OutputParser = @ptrCast(@alignCast(ctx));
        if (p.callback_error) |err| return err;
        p.sse.?.keepalive() catch |err| {
            p.callback_error = err;
            return err;
        };
    }

    fn feed(p: *OutputParser, bytes: []const u8) !void {
        try p.pending.appendSlice(p.a, bytes);
        try p.drain(false);
        if (p.head != 0) {
            const rest = p.pending.items[p.head..];
            @memmove(p.pending.items[0..rest.len], rest);
            p.pending.items.len = rest.len;
            p.head = 0;
        }
    }

    fn remaining(p: *const OutputParser) []const u8 {
        return p.pending.items[p.head..];
    }

    fn consume(p: *OutputParser, n: usize) void {
        p.head += n;
        p.scanned = 0;
    }

    fn skipSpace(p: *OutputParser) void {
        const bytes = p.remaining();
        p.consume(bytes.len - std.mem.trimStart(u8, bytes, whitespace).len);
    }

    fn copyValid(p: *OutputParser, bytes: []const u8) ![]const u8 {
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidModelOutput;
        return p.a.dupe(u8, bytes);
    }

    fn endSegment(p: *OutputParser) !void {
        if (!p.segment_open) return;
        const index = p.blocks.items.len - 1;
        if (p.sse) |s| try s.endSegment(index, p.blocks.items[index].segment, "completed");
        p.segment_open = false;
    }

    fn newSegment(p: *OutputParser, kind: SegmentKind) !*Segment {
        try p.endSegment();
        const index = p.blocks.items.len;
        const id = if (p.meta.output_id.len == 0) "" else switch (kind) {
            .text => if (index == 0) p.meta.output_id else try std.fmt.allocPrint(p.a, "{s}_{d}", .{ p.meta.output_id, index }),
            .reasoning => try std.fmt.allocPrint(p.a, "rs_{s}_{d}", .{ p.meta.id, index }),
        };
        try p.blocks.append(p.a, .{ .segment = .{ .kind = kind, .id = id } });
        const s = &p.blocks.items[index].segment;
        if (p.sse) |stream| try stream.beginSegment(index, s.*);
        p.segment_open = true;
        return s;
    }

    fn emit(p: *OutputParser, kind: SegmentKind, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        const current = if (p.segment_open) &p.blocks.items[p.blocks.items.len - 1].segment else null;
        const s = if (current != null and current.?.kind == kind) current.? else try p.newSegment(kind);
        try s.bytes.appendSlice(p.a, bytes);
        if (p.sse) |stream| try stream.delta(p.blocks.items.len - 1, s.*, bytes);
    }

    fn prose(p: *OutputParser, bytes: []const u8, complete: bool) !usize {
        var end: usize = 0;
        while (end < bytes.len) {
            const n = std.unicode.utf8ByteSequenceLength(bytes[end]) catch return error.InvalidModelOutput;
            if (n > bytes.len - end) {
                if (complete) return error.InvalidModelOutput;
                break;
            }
            if (!std.unicode.utf8ValidateSlice(bytes[end..][0..n])) return error.InvalidModelOutput;
            end += n;
        }
        if (p.reasoning) {
            if (p.expose_reasoning) try p.emit(.reasoning, bytes[0..end]);
        } else {
            const text = if (p.trim_leading) std.mem.trimStart(u8, bytes[0..end], whitespace) else bytes[0..end];
            if (p.after_tool and trim(text).len == 0) {
                // The next non-space character may just be split mid-codepoint.
                if (end < bytes.len) return 0;
            } else if (text.len != 0) {
                p.trim_leading = false;
                p.after_tool = false;
                p.saw_answer = true;
                try p.emit(.text, text);
            }
        }
        return end;
    }

    fn emitCall(p: *OutputParser, call: CallData) !void {
        const i = p.calls.items.len;
        if (!p.spec.has(call.name) or call.args != .object or i >= max_tools or (!p.spec.parallel and i != 0))
            return error.InvalidModelOutput;
        if (p.spec.named) |forced| if (!eql(u8, forced, call.name)) return error.InvalidModelOutput;
        const tool: ToolCall = .{
            .id = try std.fmt.allocPrint(p.a, "call_{s}_{d}", .{ p.meta.id, i }),
            .name = call.name,
            .input = call.args,
            .arguments = try std.json.Stringify.valueAlloc(p.a, call.args, .{}),
        };
        try p.endSegment();
        try p.calls.append(p.a, tool);
        try p.blocks.append(p.a, .{ .tool = i });
        p.obs.tool_calls = p.calls.items.len;
        p.saw_answer = true;
        p.trim_leading = false;
        p.after_tool = true;
        if (p.sse) |stream| try stream.tool(p.blocks.items.len - 1, i, tool);
    }

    fn emitEnvelope(p: *OutputParser, items: Value) !void {
        if (items != .array or items.array.items.len == 0) return error.InvalidModelOutput;
        for (items.array.items) |item| try p.emitCall(try jsonCall(p.a, item));
    }

    fn tag(p: *OutputParser, t: Tag) !void {
        switch (t) {
            .think => {
                if (!p.reasoning and p.expose_reasoning) try p.endSegment();
                p.reasoning = true;
                p.after_tool = false;
            },
            .end_think => {
                if (p.reasoning and p.expose_reasoning) try p.endSegment();
                p.reasoning = false;
                p.trim_leading = !p.saw_answer;
                if (p.spec.raw != null and !p.saw_answer) p.phase = .probe;
            },
            .qwen => {
                try p.endSegment();
                p.deepseek = false;
                p.phase = .qwen_body;
            },
            .deepseek => {
                try p.endSegment();
                p.deepseek = true;
                p.group_call_offset = p.calls.items.len;
                p.phase = .ds_body;
            },
        }
    }

    // Searches resume near the previous boundary, not from the start of a
    // potentially large argument. delimiters can span callbacks.
    fn until(p: *OutputParser, delim: []const u8) !?[]const u8 {
        const bytes = p.remaining();
        if (std.mem.findPos(u8, bytes, p.scanned, delim)) |at| {
            if (at > max_markup) return error.InvalidModelOutput;
            p.consume(at + delim.len);
            return bytes[0..at];
        }
        if (bytes.len > max_markup + delim.len) return error.InvalidModelOutput;
        p.scanned = bytes.len -| (delim.len - 1);
        return null;
    }

    fn waitFor(eof: bool) error{InvalidModelOutput}!void {
        if (eof) return error.InvalidModelOutput;
    }

    fn oneOf(bytes: []const u8, first: []const u8, second: []const u8) !?bool {
        if (starts(bytes, first)) return true;
        if (starts(bytes, second)) return false;
        if (starts(first, bytes) or starts(second, bytes)) return null;
        return error.InvalidModelOutput;
    }

    fn drain(p: *OutputParser, eof: bool) anyerror!void {
        parse: while (true) switch (p.phase) {
            .probe => {
                // Legacy unmarked JSON is special only at the start of the answer.
                p.skipSpace();
                const bytes = p.remaining();
                if (starts(bytes, "{")) {
                    p.legacy_offset = 0;
                    p.json = .{};
                    p.phase = .probe_json;
                } else if (starts(bytes, json_fence)) {
                    p.scanned = json_fence.len;
                    p.phase = .probe_fence;
                } else if (!eof and starts(json_fence, bytes)) return else p.phase = .plain;
            },
            .probe_fence => {
                const bytes = p.remaining();
                const skipped = p.scanned;
                p.scanned = bytes.len - std.mem.trimStart(u8, bytes[skipped..], whitespace).len;
                if (p.scanned == bytes.len and !eof and bytes.len < max_markup) return;
                if (starts(bytes[p.scanned..], "{") and p.scanned < max_markup) {
                    p.legacy_offset = p.scanned;
                    p.json = .{ .pos = p.scanned };
                    p.phase = .probe_json;
                } else p.phase = .plain;
            },
            .probe_json, .qwen_json => {
                const strict = p.phase == .qwen_json;
                const bytes = p.remaining();
                const end = p.json.advance(bytes) catch |err| {
                    if (strict) return err;
                    p.phase = .plain;
                    continue :parse;
                } orelse {
                    if (!eof or strict) return waitFor(eof);
                    p.phase = .plain;
                    continue :parse;
                };
                const raw = try p.copyValid(bytes[if (strict) 0 else p.legacy_offset..end]);
                const value = modelJson(p.a, raw) catch |err| {
                    if (strict or err == error.OutOfMemory) return err;
                    p.phase = .plain;
                    continue :parse;
                };
                if (strict) {
                    p.call = try jsonCall(p.a, value);
                    p.consume(end);
                    p.phase = .qwen_end;
                } else {
                    const items = field(value, "tool_calls");
                    if (items == .null) {
                        p.phase = .plain;
                    } else if (p.legacy_offset != 0) {
                        p.legacy_calls = items;
                        p.scanned = end;
                        p.phase = .probe_fence_end;
                    } else {
                        try p.emitEnvelope(items);
                        p.consume(end);
                        p.phase = .plain;
                    }
                }
            },
            .probe_fence_end => {
                const bytes = p.remaining();
                p.scanned = bytes.len - std.mem.trimStart(u8, bytes[p.scanned..], whitespace).len;
                const rest = bytes[p.scanned..];
                if (starts(rest, close_fence)) {
                    try p.emitEnvelope(p.legacy_calls);
                    p.consume(p.scanned + close_fence.len);
                    p.phase = .plain;
                } else if (!eof and bytes.len < max_markup and starts(close_fence, rest)) return else p.phase = .plain;
            },
            .plain => {
                const bytes = p.remaining();
                var from: usize = 0;
                if (p.after_tool) {
                    const nonspace = bytes.len - std.mem.trimStart(u8, bytes[p.scanned..], whitespace).len;
                    if (nonspace == bytes.len and !eof and bytes.len < max_markup) {
                        p.scanned = nonspace;
                        return;
                    }
                    if (nonspace == bytes.len and (eof or bytes.len >= max_markup)) {
                        p.consume(nonspace);
                        return;
                    }
                    from = nonspace;
                    p.scanned = 0;
                }
                while (std.mem.findScalarPos(u8, bytes, from, '<')) |i| {
                    const rest = bytes[i..];
                    var partial = false;
                    inline for (.{ .{ open_think, Tag.think }, .{ close_think, Tag.end_think }, .{ open_qwen, Tag.qwen }, .{ open_ds, Tag.deepseek } }) |marker| {
                        if ((marker[1] == .think or marker[1] == .end_think) or (!p.reasoning and p.spec.raw != null)) {
                            if (starts(rest, marker[0])) {
                                _ = try p.prose(bytes[0..i], true);
                                p.consume(i + marker[0].len);
                                try p.tag(marker[1]);
                                continue :parse;
                            }
                            partial = partial or starts(marker[0], rest);
                        }
                    }
                    if (!p.reasoning and p.spec.raw != null) {
                        for (reserved_tool) |prefix| {
                            // A complete reserved prefix can still be part of a split opener.
                            if (starts(rest, prefix) and (eof or !partial)) return error.InvalidModelOutput;
                            partial = partial or starts(prefix, rest);
                        }
                    }
                    if (partial and !eof) {
                        if (p.after_tool and trim(bytes[0..i]).len == 0) return;
                        _ = try p.prose(bytes[0..i], true);
                        p.consume(i);
                        return;
                    }
                    from = i + 1;
                }
                p.consume(try p.prose(bytes, eof));
                return;
            },
            .qwen_body => {
                p.skipSpace();
                const bytes = p.remaining();
                const xml = try oneOf(bytes, open_function, "{") orelse return waitFor(eof);
                if (xml) {
                    if (p.definitions == null) p.definitions = try modelJson(p.a, p.spec.raw.?);
                    p.consume(open_function.len);
                    p.phase = .call_name;
                } else {
                    p.json = .{};
                    p.phase = .qwen_json;
                }
            },
            .qwen_end => {
                p.skipSpace();
                const bytes = p.remaining();
                if (!starts(bytes, close_qwen)) {
                    if (!starts(close_qwen, bytes)) return error.InvalidModelOutput;
                    return waitFor(eof);
                }
                p.consume(close_qwen.len);
                try p.emitCall(p.call);
                p.phase = .plain;
            },
            .ds_body => {
                p.skipSpace();
                const invoke = try oneOf(p.remaining(), open_invoke, close_ds) orelse return waitFor(eof);
                if (invoke) {
                    p.consume(open_invoke.len);
                    p.phase = .call_name;
                } else {
                    if (p.calls.items.len == p.group_call_offset) return error.InvalidModelOutput;
                    p.consume(close_ds.len);
                    p.phase = .plain;
                }
            },
            .call_name => {
                const name = trim(try p.until(if (p.deepseek) "\">" else ">") orelse return waitFor(eof));
                if (!p.spec.has(name)) return error.InvalidModelOutput;
                p.call.name = try p.copyValid(name);
                p.args = .empty;
                p.phase = .call_item;
            },
            .call_item => {
                p.skipSpace();
                const open_parameter: []const u8 = if (p.deepseek) "<｜DSML｜ parameter name=\"" else "<parameter=";
                const close: []const u8 = if (p.deepseek) close_invoke else close_function;
                const parameter = try oneOf(p.remaining(), open_parameter, close) orelse return waitFor(eof);
                if (parameter) {
                    p.consume(open_parameter.len);
                    p.phase = .parameter_head;
                } else {
                    p.consume(close.len);
                    p.call.args = .{ .object = p.args };
                    if (p.deepseek) try p.emitCall(p.call);
                    p.phase = if (p.deepseek) .ds_body else .qwen_end;
                }
            },
            .parameter_head => {
                const name = trim(try p.until(if (p.deepseek) "\" string=\"" else ">") orelse return waitFor(eof));
                if (name.len == 0 or p.args.count() >= max_messages) return error.InvalidModelOutput;
                p.parameter = try p.copyValid(name);
                if (p.deepseek) {
                    p.phase = .parameter_mode;
                } else {
                    p.force_string = schemaString(p.definitions.?, p.call.name, p.parameter);
                    p.phase = .parameter_data;
                }
            },
            .parameter_mode => {
                const mode = try p.until("\">") orelse return waitFor(eof);
                if (!eql(u8, mode, "true") and !eql(u8, mode, "false")) return error.InvalidModelOutput;
                p.force_string = eql(u8, mode, "true");
                p.phase = .parameter_data;
            },
            .parameter_data => {
                const raw = try p.until(if (p.deepseek) "</｜DSML｜ parameter>" else "</parameter>") orelse return waitFor(eof);
                const val = try p.copyValid(if (p.deepseek) raw else trim(raw));
                const parsed: Value = if (p.force_string) .{ .string = val } else modelJson(p.a, trim(val)) catch |err| fallback: {
                    if (err == error.OutOfMemory or p.deepseek) return err;
                    break :fallback .{ .string = val };
                };
                const gop = try p.args.getOrPut(p.a, p.parameter);
                if (gop.found_existing) return error.InvalidModelOutput;
                gop.value_ptr.* = parsed;
                p.phase = .call_item;
            },
        };
    }

    fn finish(p: *OutputParser) !Output {
        try p.drain(true);
        if (p.spec.required and p.calls.items.len == 0) return error.InvalidModelOutput;
        if (p.blocks.items.len == 0) _ = try p.newSegment(.text);
        return .{ .blocks = p.blocks.items, .calls = p.calls.items, .segment_open = p.segment_open };
    }
};

const AnthropicBlock = union(enum) {
    text: []const u8,
    thinking: []const u8,
    tool: ToolCall,

    pub fn jsonStringify(self: AnthropicBlock, jw: anytype) !void {
        switch (self) {
            .text => |text| try jw.write(.{ .type = "text", .text = text }),
            .thinking => |text| try jw.write(.{ .type = "thinking", .thinking = text }),
            .tool => |call| try jw.write(.{ .type = "tool_use", .id = call.id, .name = call.name, .input = call.input }),
        }
    }
};

fn anthropicObject(meta: Meta, content: []const AnthropicBlock, reason: ?[]const u8, usage: Tokens) AnthropicObject {
    return .{ .id = meta.id, .model = meta.model, .content = content, .stop_reason = reason, .usage = usage.messages() };
}
const AnthropicObject = struct {
    id: []const u8,
    type: []const u8 = "message",
    role: []const u8 = "assistant",
    model: []const u8,
    content: []const AnthropicBlock,
    stop_reason: ?[]const u8,
    stop_sequence: ?[]const u8 = null,
    usage: @typeInfo(@TypeOf(Tokens.messages)).@"fn".return_type.?,
};

fn anthropicStop(finish: Finish, calls: bool) []const u8 {
    return if (calls) "tool_use" else if (finish == .length) "max_tokens" else "end_turn";
}
fn chatStop(finish: Finish, calls: bool) []const u8 {
    return if (calls) "tool_calls" else @tagName(finish);
}

fn nonStreaming(a: Allocator, req: *HttpRequest, route: Route, meta: Meta, output: Output, finish: Finish, tokens: Tokens) !void {
    switch (route) {
        .chat => {
            const calls = try a.alloc(ChatTool, output.calls.len);
            for (calls, output.calls) |*dest, src| dest.* = .{ .id = src.id, .function = .{ .name = src.name, .arguments = src.arguments } };
            const text = try output.joined(a, .text);
            const reasoning = try output.joined(a, .reasoning);
            const ChatMessage = struct {
                role: []const u8 = "assistant",
                content: ?[]const u8,
                tool_calls: ?[]const ChatTool = null,
                reasoning_content: ?[]const u8 = null,

                pub fn jsonStringify(msg: @This(), jw: anytype) !void {
                    try jw.beginObject();
                    try jw.objectField("role");
                    try jw.write(msg.role);
                    try jw.objectField("content");
                    try jw.write(msg.content);
                    try jw.objectField("tool_calls");
                    try jw.write(msg.tool_calls);
                    if (msg.reasoning_content) |value| {
                        try jw.objectField("reasoning_content");
                        try jw.write(value);
                    }
                    try jw.endObject();
                }
            };
            const Choice = struct { index: usize = 0, message: ChatMessage, finish_reason: []const u8 };
            try jsonResponse(a, req, .{
                .id = meta.id,
                .object = "chat.completion",
                .created = meta.created,
                .model = meta.model,
                .choices = &[_]Choice{.{
                    .message = .{
                        .content = if (text.len == 0 and (calls.len != 0 or reasoning.len != 0)) null else text,
                        .tool_calls = if (calls.len == 0) null else calls,
                        .reasoning_content = if (reasoning.len == 0) null else reasoning,
                    },
                    .finish_reason = chatStop(finish, calls.len != 0),
                }},
                .usage = tokens.chat(),
            });
        },
        .responses => {
            const status = if (finish == .length) "incomplete" else "completed";
            try jsonResponse(a, req, responseObject(meta, status, try output.responseItems(a, status), tokens.responses(), finish == .length));
        },
        .messages => {
            const blocks = try a.alloc(AnthropicBlock, output.blocks.len);
            for (blocks, output.blocks) |*dest, src| dest.* = switch (src) {
                .segment => |s| switch (s.kind) {
                    .text => .{ .text = s.bytes.items },
                    .reasoning => .{ .thinking = s.bytes.items },
                },
                .tool => |i| .{ .tool = output.calls[i] },
            };
            try jsonResponse(a, req, anthropicObject(meta, blocks, anthropicStop(finish, output.calls.len != 0), tokens));
        },
        else => unreachable,
    }
}

const Sse = struct {
    req: *HttpRequest,
    route: Route,
    meta: Meta,
    include_usage: bool,
    usage: *const inference.ContextUsage,
    control: ?*inference.Control,
    obs: *Observation,
    body: ?std.http.BodyWriter = null,
    buffer: [4096]u8 = undefined,
    started: bool = false,
    sequence: usize = 0,

    fn event(s: *Sse, name: ?[]const u8, base: anytype, value: anytype) !void {
        const body = &s.body.?;
        if (name) |n| try body.writer.print("event: {s}\n", .{n});
        try body.writer.writeAll("data: ");
        var jws: std.json.Stringify = .{ .writer = &body.writer };
        try jws.beginObject();
        inline for (.{ base, value }) |fields| {
            inline for (@typeInfo(@TypeOf(fields)).@"struct".field_names) |key| {
                try jws.objectField(key);
                try jws.write(@field(fields, key));
            }
        }
        try jws.endObject();
        try body.writer.writeAll("\n\n");
        try body.writer.flush();
        try body.flush();
    }

    fn responsesEvent(s: *Sse, comptime name: []const u8, value: anytype) !void {
        const seq = s.sequence;
        s.sequence += 1;
        try s.event(name, .{ .type = name, .sequence_number = seq }, value);
    }

    fn anthropicEvent(s: *Sse, comptime name: []const u8, value: anytype) !void {
        try s.event(name, .{ .type = name }, value);
    }

    fn chatChunk(s: *Sse, choices: anytype, usage: ?@typeInfo(@TypeOf(Tokens.chat)).@"fn".return_type.?) !void {
        const base = .{
            .id = s.meta.id,
            .object = "chat.completion.chunk",
            .created = s.meta.created,
            .model = s.meta.model,
            .choices = choices,
        };
        if (s.include_usage) {
            try s.event(null, base, .{ .usage = usage });
        } else {
            try s.event(null, base, .{});
        }
    }

    fn chatDelta(s: *Sse, value: anytype, reason: ?[]const u8) !void {
        try s.chatChunk(&[_]struct { index: usize = 0, delta: @TypeOf(value), finish_reason: ?[]const u8, logprobs: ?u8 = null }{.{
            .delta = value,
            .finish_reason = reason,
        }}, null);
    }

    fn start(s: *Sse) !void {
        if (s.control) |control| if (control.isCancelled()) return error.Canceled;
        if (s.started) return;
        s.started = true; // Even failed headers must never be attempted twice.
        const version = s.req.head.version;
        s.body = try s.req.respondStreaming(&s.buffer, .{ .respond_options = .{
            .version = version,
            .keep_alive = false,
            .transfer_encoding = if (version == .@"HTTP/1.0") .none else .chunked,
            .extra_headers = &sse_headers,
        } });
        s.obs.status = .ok;
        switch (s.route) {
            .chat => try s.chatDelta(.{ .role = "assistant", .content = "" }, null),
            .responses => {
                const resp = responseObject(s.meta, "in_progress", &.{}, null, false);
                try s.responsesEvent("response.created", .{ .response = resp });
                try s.responsesEvent("response.in_progress", .{ .response = resp });
            },
            .messages => try s.anthropicEvent("message_start", .{ .message = anthropicObject(s.meta, &.{}, null, .{ .input = s.usage.prompt_tokens }) }),
            else => unreachable,
        }
    }

    fn keepalive(s: *Sse) !void {
        try s.start();
        const body = &s.body.?;
        try body.writer.writeAll(": keepalive\n\n");
        try body.writer.flush();
        try body.flush();
    }

    fn beginSegment(s: *Sse, index: usize, seg: Segment) !void {
        try s.start();
        switch (s.route) {
            .chat => {},
            .responses => {
                try s.responsesEvent("response.output_item.added", .{ .output_index = index, .item = seg.item("in_progress", false) });
                if (seg.kind == .text)
                    try s.responsesEvent("response.content_part.added", .{ .item_id = seg.id, .output_index = index, .content_index = 0, .part = TextBlock{ .text = "" } });
            },
            .messages => switch (seg.kind) {
                .text => try s.anthropicEvent("content_block_start", .{ .index = index, .content_block = .{ .type = "text", .text = "" } }),
                .reasoning => try s.anthropicEvent("content_block_start", .{ .index = index, .content_block = .{ .type = "thinking", .thinking = "" } }),
            },
            else => unreachable,
        }
    }

    fn delta(s: *Sse, index: usize, seg: Segment, bytes: []const u8) !void {
        switch (s.route) {
            .chat => switch (seg.kind) {
                .text => try s.chatDelta(.{ .content = bytes }, null),
                .reasoning => try s.chatDelta(.{ .reasoning_content = bytes }, null),
            },
            .responses => switch (seg.kind) {
                .text => try s.responsesEvent("response.output_text.delta", .{ .item_id = seg.id, .output_index = index, .content_index = 0, .delta = bytes, .logprobs = [0]struct {}{} }),
                .reasoning => try s.responsesEvent("response.reasoning_text.delta", .{ .item_id = seg.id, .output_index = index, .content_index = 0, .delta = bytes }),
            },
            .messages => switch (seg.kind) {
                .text => try s.anthropicEvent("content_block_delta", .{ .index = index, .delta = .{ .type = "text_delta", .text = bytes } }),
                .reasoning => try s.anthropicEvent("content_block_delta", .{ .index = index, .delta = .{ .type = "thinking_delta", .thinking = bytes } }),
            },
            else => unreachable,
        }
    }

    fn endSegment(s: *Sse, index: usize, seg: Segment, status: []const u8) !void {
        switch (s.route) {
            .chat => {},
            .responses => {
                const text = seg.bytes.items;
                switch (seg.kind) {
                    .text => {
                        try s.responsesEvent("response.output_text.done", .{ .item_id = seg.id, .output_index = index, .content_index = 0, .text = text, .logprobs = [0]struct {}{} });
                        try s.responsesEvent("response.content_part.done", .{ .item_id = seg.id, .output_index = index, .content_index = 0, .part = TextBlock{ .text = text } });
                    },
                    .reasoning => try s.responsesEvent("response.reasoning_text.done", .{ .item_id = seg.id, .output_index = index, .content_index = 0, .text = text }),
                }
                try s.responsesEvent("response.output_item.done", .{ .output_index = index, .item = seg.item(status, true) });
            },
            .messages => try s.anthropicEvent("content_block_stop", .{ .index = index }),
            else => unreachable,
        }
    }

    fn tool(s: *Sse, block_index: usize, call_index: usize, call: ToolCall) !void {
        try s.start();
        switch (s.route) {
            .chat => {
                const Indexed = struct { index: usize, id: []const u8, type: []const u8 = "function", function: struct { name: []const u8, arguments: []const u8 } };
                try s.chatDelta(.{ .tool_calls = &[_]Indexed{.{ .index = call_index, .id = call.id, .function = .{ .name = call.name, .arguments = call.arguments } }} }, null);
            },
            .messages => {
                try s.anthropicEvent("content_block_start", .{ .index = block_index, .content_block = .{ .type = "tool_use", .id = call.id, .name = call.name, .input = Value{ .object = .empty } } });
                try s.anthropicEvent("content_block_delta", .{ .index = block_index, .delta = .{ .type = "input_json_delta", .partial_json = call.arguments } });
                try s.anthropicEvent("content_block_stop", .{ .index = block_index });
            },
            else => unreachable,
        }
    }

    fn fail(s: *Sse, failure: Failure) !void {
        if (!s.started) return s.obs.reject(s.req, s.route.errorStyle(), failure);
        s.obs.failure = failure.code;
        const body = if (s.body) |*b| b else return error.WriteFailed;
        switch (s.route) {
            .chat => {
                try body.writer.writeAll("data: ");
                try failure.write(.openai, &body.writer);
                try body.writer.writeAll("\n\n");
            },
            .responses => try s.responsesEvent("error", .{ .code = failure.code, .message = failure.message, .param = failure.param }),
            .messages => {
                try body.writer.writeAll("event: error\ndata: ");
                try failure.write(.anthropic, &body.writer);
                try body.writer.writeAll("\n\n");
            },
            else => unreachable,
        }
        try body.end();
    }

    fn finish(s: *Sse, a: Allocator, output: Output, reason: Finish, tokens: Tokens) !void {
        try s.start();
        const status = if (reason == .length) "incomplete" else "completed";
        if (output.segment_open)
            try s.endSegment(output.blocks.len - 1, output.blocks[output.blocks.len - 1].segment, status);
        switch (s.route) {
            .chat => {
                try s.chatDelta(Value{ .object = .empty }, chatStop(reason, output.calls.len != 0));
                if (s.include_usage) try s.chatChunk([0]struct {}{}, tokens.chat());
                try s.body.?.writer.writeAll("data: [DONE]\n\n");
            },
            .responses => {
                const items = try output.responseItems(a, status);
                const resp = responseObject(s.meta, status, items, tokens.responses(), reason == .length);
                if (reason == .length) {
                    try s.responsesEvent("response.incomplete", .{ .response = resp });
                } else {
                    try s.responsesEvent("response.completed", .{ .response = resp });
                }
            },
            .messages => {
                try s.anthropicEvent("message_delta", .{ .delta = .{ .stop_reason = anthropicStop(reason, output.calls.len != 0), .stop_sequence = @as(?[]const u8, null) }, .usage = tokens.messages() });
                try s.anthropicEvent("message_stop", .{});
            },
            else => unreachable,
        }
        try s.body.?.end();
    }
};

fn generationFailure(sse: *Sse, err: anyerror) !void {
    if (err == error.Canceled) {
        sse.obs.failure = "canceled";
        if (!sse.started) {
            sse.obs.status = .service_unavailable;
        } else if (sse.control == null or !sse.control.?.isPeerDisconnected()) {
            // Only skip the terminating SSE error/EOF chunk when the peer itself
            // closed the socket. Server-side cancellation must still finish chunked
            // framing so HTTP/1.1 clients do not see an invalid EOF state.
            sse.fail(.{ .status = .service_unavailable, .code = "canceled", .message = "The generation was canceled." }) catch {};
        }
        return err;
    }
    if (err == error.WriteFailed) {
        sse.obs.failure = "write_failed";
        if (!sse.started) sse.obs.status = .internal_server_error;
        return err;
    }
    var detail: [384]u8 = undefined;
    try sse.fail(if (err == error.InvalidModelOutput) .invalid_output else if (err == error.OutOfMemory) .internal else serviceFailure(err, sse.usage.*, &detail));
}

fn finishOutput(parser: *OutputParser, json_mode: bool, result: []const u8) !Output {
    if (json_mode) {
        try parser.emit(.text, try jsonOutput(parser.a, result));
    } else if (!parser.wrote_bytes) {
        // A stand-in (or an empty generation) may never call write. Once any
        // bytes have arrived, only the incremental parser owns the output.
        try parser.feed(result);
    }
    return parser.finish();
}

fn ServiceType(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .pointer => |p| p.child,
        else => T,
    };
}

fn observeGeneration(obs: *Observation, prompt: usize, generated: usize, stats: inference.Stats, finish: ?inference.Finish) void {
    obs.prompt_tokens = prompt;
    obs.prefix_matched_tokens = stats.prefix_matched_tokens;
    obs.prefix_cache_skipped = stats.prefix_cache_skipped;
    obs.visual_cache_hits = stats.visual_cache_hits;
    obs.visual_cache_misses = stats.visual_cache_misses;
    obs.prefilled_tokens = stats.prefilled_tokens;
    obs.think_loop_broken = stats.think_loop_broken;
    obs.prefill_elapsed = stats.prefill_elapsed;
    obs.prefill_tok_per_s = if (stats.prefill_elapsed > 0) @as(f64, @floatFromInt(stats.prefilled_tokens)) / stats.prefill_elapsed else 0;
    obs.finish_reason = if (finish) |f| @tagName(f) else null;
    obs.ttft = stats.ttft;
    obs.generated = generated;
    obs.spec_accepted = stats.accepted;
    obs.spec_proposed = stats.proposed;
    const decode = stats.elapsed - stats.ttft;
    obs.decode_tps = if (decode > 0) @as(f64, @floatFromInt(generated -| 1)) / decode else 0;
}

const GenerationStart = struct {
    observer: Observation.StartObserver,
    stream: bool,
    tools: bool,
    thinking: bool,
    reasoning_effort: ?[]const u8,
    sampling: sampling.Options,

    fn notify(ctx: *const anyopaque, start: inference.Start) void {
        const self: *const GenerationStart = @ptrCast(@alignCast(ctx));
        self.observer.notify(self.observer.context, .{
            .inference = start,
            .stream = self.stream,
            .tools = self.tools,
            .thinking = self.thinking,
            .reasoning_effort = self.reasoning_effort,
            .sampling = self.sampling,
        });
    }
};

fn serveGeneration(io: std.Io, a: Allocator, service: anytype, req: *HttpRequest, route: Route, opts: GenerationOptions, control: ?*inference.Control, obs: *Observation) !void {
    const r = opts.request;
    obs.requested_max_tokens = r.max_tokens;
    const meta = try Meta.init(io, a, service.model_id, route, r);
    var usage: inference.ContextUsage = .{};
    var sse: Sse = .{ .route = route, .req = req, .meta = meta, .include_usage = opts.include_usage, .usage = &usage, .control = control, .obs = obs };
    var parser = OutputParser.init(a, meta, opts, service.model_family, if (opts.stream) &sse else null, obs);
    var progress: inference.Progress = .{};
    var request = r;
    request.control = control;
    request.context_usage = &usage;
    request.progress = &progress;
    const effective_effort = ReasoningEffort.effective(r.thinking, r.reasoning_effort);
    const start: ?GenerationStart = if (obs.on_start) |observer| .{
        .observer = observer,
        .stream = opts.stream,
        .tools = r.tools != null,
        .thinking = r.thinking,
        .sampling = r.samplingOptions(),
        .reasoning_effort = if (!r.thinking and r.reasoning_effort == null) null else if (starts(service.model_family, "qwen4")) effective_effort.qwenEffort() else @tagName(effective_effort),
    } else null;
    if (start) |*event| request.on_start = .{ .context = event, .notify = GenerationStart.notify };
    const result = service.generate(a, request, if (opts.stream and !r.json_object) .{
        .context = &parser,
        .write = OutputParser.write,
        .start = if (r.tools != null) OutputParser.start else null,
        .idle = OutputParser.idle,
    } else null) catch |err| {
        observeGeneration(obs, usage.prompt_tokens, progress.completion_tokens, progress.stats, progress.finish_reason);
        return generationFailure(&sse, parser.callback_error orelse err);
    };
    var tokens: Tokens = .{ .input = result.prompt_tokens, .output = result.completion_tokens };
    const reason: Finish = switch (result.finish_reason) {
        .stop => .stop,
        .length => .length,
    };
    observeGeneration(obs, tokens.input, tokens.output, result.stats, result.finish_reason);
    if (parser.callback_error) |err| return generationFailure(&sse, err);
    const output = finishOutput(&parser, r.json_object, result.text) catch |err| return generationFailure(&sse, err);
    obs.finish_reason = chatStop(reason, output.calls.len != 0);
    if (route == .responses or (route == .chat and (!opts.stream or opts.include_usage))) {
        tokens.reasoning = output.countReasoningTokens(a, service) catch |err| return generationFailure(&sse, err);
    }
    if (opts.stream) return sse.finish(a, output, reason, tokens) catch |err| generationFailure(&sse, err);
    try nonStreaming(a, req, route, meta, output, reason, tokens);
}

fn serveEmbedding(v: *Validator, service: anytype, req: *HttpRequest, data: Value, control: ?*inference.Control, obs: *Observation) !void {
    const raw = field(data, "input");
    var single: [1]Value = .{raw};
    const inputs = switch (raw) {
        .string => &single,
        .array => raw.array.items,
        else => return v.fail("input", "Expected a non-empty string or an array of non-empty strings."),
    };
    if (inputs.len == 0 or inputs.len > max_batch) return v.fail("input", "Embedding batch size exceeds the supported range.");
    for (inputs) |input| if (!nonemptyString(input)) return v.fail("input", "Only non-empty string inputs are supported.");
    const encoding = field(data, "encoding_format");
    const base64 = is(encoding, "base64");
    if (encoding != .null and !base64 and !is(encoding, "float")) return v.fail("encoding_format", "Expected 'float' or 'base64'.");
    if (field(data, "dimensions") != .null) return v.unsupported("dimensions");
    const Entry = struct { object: []const u8 = "embedding", index: usize, embedding: Value };
    const rows = try v.a.alloc(Entry, inputs.len);
    const Service = ServiceType(@TypeOf(service));
    for (inputs, rows, 0..) |input, *row, index| {
        var usage: inference.ContextUsage = .{};
        const result = (if (@hasDecl(Service, "embedControlled"))
            service.embedControlled(v.a, input.string, control, &usage)
        else
            service.embed(v.a, input.string)) catch |err| {
            obs.prompt_tokens +|= usage.prompt_tokens;
            if (err == error.Canceled) {
                obs.status = .service_unavailable;
                return err;
            }
            var detail: [384]u8 = undefined;
            return obs.reject(req, .openai, serviceFailure(err, usage, &detail));
        };
        obs.prompt_tokens +|= result.prompt_tokens;
        for (result.embedding) |f| if (!std.math.isFinite(f)) return obs.reject(req, .openai, .invalid_output);
        row.* = .{ .index = index, .embedding = if (base64) .{ .string = try floatBase64(v.a, result.embedding) } else blk: {
            var floats = std.json.Array.init(v.a);
            try floats.ensureTotalCapacity(result.embedding.len);
            for (result.embedding) |f| floats.appendAssumeCapacity(.{ .float = f });
            break :blk .{ .array = floats };
        } };
    }
    try jsonResponse(v.a, req, .{ .object = "list", .model = service.model_id, .data = rows, .usage = .{ .prompt_tokens = obs.prompt_tokens, .total_tokens = obs.prompt_tokens } });
}

fn floatBase64(a: Allocator, floats: []const f32) ![]const u8 {
    const bytes = try a.alloc(u8, floats.len * 4);
    for (floats, 0..) |f, i| std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(f), .little);
    const encoder = std.base64.standard.Encoder;
    return encoder.encode(try a.alloc(u8, encoder.calcSize(bytes.len)), bytes);
}

const buckets = [_][]const u8{ "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1" };
fn histogram(w: *Writer, name: []const u8, count: usize, sum: f64, counts: [8]usize) !void {
    try w.print("# TYPE {s} histogram\n", .{name});
    for (buckets, counts) |bound, n| try w.print("{s}_bucket{{le=\"{s}\"}} {d}\n", .{ name, bound, n });
    try w.print("{s}_bucket{{le=\"+Inf\"}} {d}\n{s}_count {d}\n{s}_sum {d}\n", .{ name, count, name, count, name, sum });
}

fn metric(w: *Writer, name: []const u8, kind: []const u8, n: usize) !void {
    try w.print("# TYPE zord_engine_{s} {s}\nzord_engine_{s} {d}\n", .{ name, kind, name, n });
}

fn serveMetrics(req: *HttpRequest, m: anytype) !void {
    var buf: [4096]u8 = undefined;
    var w: Writer = .fixed(&buf);
    try metric(&w, "active_requests", "gauge", m.active);
    try metric(&w, "queued_requests", "gauge", m.queued);
    try metric(&w, "requests_total", "counter", m.requests);
    try metric(&w, "rejected_requests_total", "counter", m.rejected);
    try metric(&w, "generated_tokens_total", "counter", m.generated);
    try metric(&w, "active_batch_size", "gauge", m.batch_size);
    try metric(&w, "prefix_cache_hits_total", "counter", m.prefix_hits);
    try histogram(&w, "zord_engine_ttft_seconds", m.ttft_count, m.ttft_sum, m.ttft_buckets);
    try histogram(&w, "zord_engine_tpot_seconds", m.tpot_count, m.tpot_sum, m.tpot_buckets);
    try req.respond(w.buffered(), .{ .version = req.head.version, .keep_alive = false, .extra_headers = &.{ powered, .{ .name = "Content-Type", .value = "text/plain; version=0.0.4; charset=utf-8" } } });
}

pub fn handle(io: std.Io, a: Allocator, service: anytype, req: *HttpRequest, route: Route, body: []const u8, control: ?*inference.Control, obs: *Observation) !void {
    return handleRequest(io, a, service, req, route, body, control, obs) catch |err| switch (err) {
        error.OutOfMemory => obs.reject(req, route.errorStyle(), .internal),
        else => {
            if (obs.failure == null) obs.failure = switch (err) {
                error.Canceled => "canceled",
                error.WriteFailed => "write_failed",
                else => "internal_error",
            };
            return err;
        },
    };
}

fn handleRequest(io: std.Io, a: Allocator, service: anytype, req: *HttpRequest, route: Route, body: []const u8, control: ?*inference.Control, obs: *Observation) !void {
    switch (route) {
        .health => {
            const m = service.metrics();
            return jsonResponse(a, req, .{ .status = "ok", .version = release.number, .model = service.model_id, .backend = service.backend, .model_family = service.model_family, .active_requests = m.active, .queued_requests = m.queued });
        },
        .models => return jsonResponse(a, req, .{ .object = "list", .data = .{.{ .id = service.model_id, .object = "model", .created = 0, .owned_by = "zord-engine" }} }),
        .metrics => return serveMetrics(req, service.metrics()),
        else => {},
    }
    const style = route.errorStyle();
    const data = parseJson(a, body) catch |err| return obs.reject(req, style, if (err == error.OutOfMemory) .internal else .invalid_json);
    if (data != .object) return obs.reject(req, style, .invalid_json);
    var v: Validator = .{ .a = a };
    v.checkModel(data, service.model_id) catch return obs.reject(req, style, v.issue);
    if (route == .embeddings) {
        return serveEmbedding(&v, service, req, data, control, obs) catch |err| switch (err) {
            error.InvalidRequest => obs.reject(req, style, v.issue),
            else => err,
        };
    }
    const Service = ServiceType(@TypeOf(service));
    if (comptime @hasDecl(Service, "defaultSampling")) v.sampling_defaults = service.defaultSampling();
    if (comptime @hasDecl(Service, "vocabSize")) v.vocab = service.vocabSize();
    const opts = v.generation(data, route) catch |err| return obs.reject(req, style, if (err == error.OutOfMemory) .internal else v.issue);
    try serveGeneration(io, a, service, req, route, opts, control, obs);
}

fn testParser(a: Allocator, family: []const u8, thinking: bool, obs: *Observation) !OutputParser {
    var v: Validator = .{ .a = a };
    const request = try parseJson(a,
        \\{"messages":[{"role":"user","content":"Weather?"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"properties":{"city":{"type":"string"}}}}}]}
    );
    var opts = try v.generation(request, .chat);
    opts.request.thinking = thinking;
    return .init(a, .{ .id = "test", .output_id = "", .created = 0, .model = "test", .max_output_tokens = 20, .temperature = 0, .top_p = 1 }, opts, family, null, obs);
}

test "server HTTP parser separates implicit reasoning and split UTF-8 before live Qwen and DeepSeek calls" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var obs: Observation = .{};
    var p = try testParser(a, "qwen4_moe", true, &obs);
    try p.feed("think \xf0\x9f");
    try t.expectEqualStrings("think ", p.blocks.items[0].segment.bytes.items);
    try p.feed("\x98\x80</th");
    try p.feed("ink>Check<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"</tool_call>😀\"}}");
    try t.expectEqual(@as(usize, 0), p.calls.items.len);
    try p.feed("</tool_call>");
    try t.expectEqual(@as(usize, 1), obs.tool_calls);
    try p.feed(" <｜DSML｜ calls>");
    const invoke = "<｜DSML｜ invoke name=\"weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">X</｜DSML｜ invoke>Y</｜DSML｜ parameter></｜DSML｜ invoke>";
    for (invoke) |byte| try p.feed(&.{byte});
    try t.expectEqual(@as(usize, 2), obs.tool_calls); // The outer group has not closed yet.
    try p.feed("</｜DSML｜ calls> \xf0\x9f");
    try p.feed("\x98\x80 done");
    const output = try p.finish();
    try t.expectEqualStrings("think 😀", try output.joined(a, .reasoning));
    try t.expectEqualStrings("Check 😀 done", try output.joined(a, .text));
    try t.expectEqualStrings("</tool_call>😀", field(output.calls[0].input, "city").string);
    try t.expectEqualStrings("X</｜DSML｜ invoke>Y", field(output.calls[1].input, "city").string);
    try t.expectEqualStrings("call_test_0", output.calls[0].id);
    try t.expectEqualStrings("call_test_1", output.calls[1].id);

    p = try testParser(a, "deepseek_v4", true, &obs);
    const ds = try finishOutput(&p, false, "implicit</think>answer");
    try t.expectEqualStrings("implicit", try ds.joined(a, .reasoning));
    try t.expectEqualStrings("answer", try ds.joined(a, .text));
}

test "server HTTP parser accepts legacy tool envelopes without delaying ordinary prose or replaying output" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var obs: Observation = .{};
    var p = try testParser(a, "qwen4", false, &obs);
    const envelope = "```json\n{\"tool_calls\":[{\"function\":{\"name\":\"weather\",\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\"}}]}\n```";
    for (envelope) |byte| try OutputParser.write(&p, &.{byte});
    try t.expectEqual(@as(usize, 1), p.calls.items.len);
    const output = try finishOutput(&p, false, envelope);
    try t.expectEqualStrings("Rome", field(output.calls[0].input, "city").string);
    try t.expectEqualStrings("", try output.joined(a, .text));

    p = try testParser(a, "qwen4", false, &obs);
    try OutputParser.write(&p, "A sentence with <");
    try t.expectEqualStrings("A sentence with ", p.blocks.items[0].segment.bytes.items);
    try OutputParser.write(&p, " math.");
    const prose = try finishOutput(&p, false, "different result.text is not replayed");
    try t.expectEqualStrings("A sentence with < math.", try prose.joined(a, .text));

    p = try testParser(a, "qwen4", false, &obs);
    try OutputParser.write(&p, "{\"normal\":");
    try t.expectEqual(@as(usize, 0), p.blocks.items.len);
    try OutputParser.write(&p, "true}");
    try t.expectEqualStrings("{\"normal\":true}", p.blocks.items[0].segment.bytes.items);
}

test "server HTTP parser rejects truncated tool blocks and keeps JSON object mode literal" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var obs: Observation = .{};
    var p = try testParser(a, "qwen4", false, &obs);
    try p.feed("<tool_call><function=weather><parameter=city>1984</parameter></function>");
    try t.expectEqual(@as(usize, 0), p.calls.items.len);
    try t.expectError(error.InvalidModelOutput, p.finish());

    p = try testParser(a, "qwen4", false, &obs);
    try p.feed("<tool_call><function=weather><parameter=city>1984</parameter></function></tool_call>");
    const markup = try p.finish();
    try t.expectEqualStrings("1984", field(markup.calls[0].input, "city").string);

    const literal = "{\"tag\":\"<think>inside JSON</think>\"}";
    try t.expectEqualStrings(literal, try jsonOutput(a, "```json\n" ++ literal ++ "\n```"));
    try t.expectError(error.InvalidModelOutput, jsonOutput(a, "```json\n[]\n```"));
}

test "server HTTP chat input replays assistant reasoning and function calls separately from the answer" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    const data = try parseJson(a,
        \\{"messages":[
        \\  {"role":"user","content":"Weather?","reasoning_content":false},
        \\  {"role":"assistant","content":null,"reasoning_content":"plan 😀","reasoning":"ignored",
        \\   "tool_calls":[{"type":"function","id":"call_0","function":{"name":"weather","arguments":"{}"}}]},
        \\  {"role":"tool","tool_call_id":"call_0","content":"sunny"},
        \\  {"role":"assistant","content":"Sunny!","reasoning_content":null,"reasoning":"fallback"},
        \\  {"role":"assistant","content":"More","reasoning_content":"","reasoning":"also fallback"},
        \\  {"role":"assistant","content":"Done","reasoning_content":"","reasoning":null},
        \\  {"role":"assistant","content":"Legacy"},
        \\  {"role":"assistant","content":null,"reasoning_content":"thought only","tool_calls":null}
        \\]}
    );
    const opts = try v.generation(data, .chat);
    const msgs = opts.request.messages;
    try t.expectEqual(@as(usize, 8), msgs.len);
    try t.expectEqual(null, msgs[0].reasoning_content);
    try t.expectEqualStrings("plan 😀", msgs[1].reasoning_content.?);
    try t.expectEqualStrings("", msgs[1].content);
    const calls = try parseJson(a, msgs[1].tool_calls.?);
    try t.expectEqualStrings("call_0", field(calls.array.items[0], "id").string);
    try t.expectEqualStrings("call_0", msgs[2].tool_call_id.?);
    try t.expectEqualStrings("sunny", msgs[2].content);
    try t.expectEqualStrings("fallback", msgs[3].reasoning_content.?);
    try t.expectEqualStrings("Sunny!", msgs[3].content);
    try t.expectEqualStrings("also fallback", msgs[4].reasoning_content.?);
    try t.expectEqual(null, msgs[5].reasoning_content);
    try t.expectEqual(null, msgs[6].reasoning_content);
    try t.expectEqualStrings("thought only", msgs[7].reasoning_content.?);
    try t.expectEqualStrings("", msgs[7].content);
    try t.expect(!opts.request.thinking); // Replaying history doesn't enable new thinking.
}

test "server HTTP chat input rejects non-string assistant reasoning even on the unused alias" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    const cases = [_]struct { extra: []const u8, param: []const u8 }{
        .{ .extra = "\"reasoning_content\":42", .param = "reasoning_content" },
        .{ .extra = "\"reasoning_content\":{}", .param = "reasoning_content" },
        .{ .extra = "\"reasoning\":[]", .param = "reasoning" },
        .{ .extra = "\"reasoning_content\":\"preferred\",\"reasoning\":false", .param = "reasoning" },
    };
    for (cases) |case| {
        const body = try std.fmt.allocPrint(a, "{{\"messages\":[{{\"role\":\"assistant\",\"content\":\"test\",{s}}}]}}", .{case.extra});
        try t.expectError(error.InvalidRequest, v.generation(try parseJson(a, body), .chat));
        try t.expectEqual(.bad_request, v.issue.status);
        try t.expectEqualStrings(case.param, v.issue.param.?);
        try t.expectEqualStrings("Expected a reasoning text string or null.", v.issue.message);
    }
}

test "server HTTP Anthropic input joins thinking blocks without including answers or tool data" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    const data = try parseJson(a,
        \\{"max_tokens":32,"messages":[
        \\  {"role":"user","content":"Weather?"},
        \\  {"role":"assistant","content":[{"type":"thinking","thinking":""},
        \\    {"type":"thinking","thinking":"first","signature":"opaque"},
        \\    {"type":"text","text":"Checking"},
        \\    {"type":"thinking","thinking":""},
        \\    {"type":"thinking","thinking":"second 😀"},
        \\    {"type":"tool_use","id":"tool_0","name":"weather","input":{"city":"Rome"}}]},
        \\  {"role":"user","content":[{"type":"tool_result","tool_use_id":"tool_0","content":"sunny"}]},
        \\  {"role":"assistant","content":[{"type":"thinking","thinking":""},{"type":"text","text":"Sunny!"}]}
        \\]}
    );
    const msgs = (try v.generation(data, .messages)).request.messages;
    try t.expectEqual(@as(usize, 4), msgs.len);
    try t.expectEqualStrings("first\nsecond 😀", msgs[1].reasoning_content.?);
    try t.expectEqualStrings("Checking", msgs[1].content);
    const calls = try parseJson(a, msgs[1].tool_calls.?);
    try t.expectEqualStrings("tool_0", field(calls.array.items[0], "id").string);
    try t.expectEqual(.tool, msgs[2].role);
    try t.expectEqualStrings("tool_0", msgs[2].tool_call_id.?);
    try t.expectEqualStrings("sunny", msgs[2].content);
    try t.expectEqual(null, msgs[3].reasoning_content);
    try t.expectEqualStrings("Sunny!", msgs[3].content);

    const bad = try parseJson(a,
        \\{"max_tokens":32,"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":true}]}]}
    );
    try t.expectError(error.InvalidRequest, v.generation(bad, .messages));
    try t.expectEqual(.bad_request, v.issue.status);
    try t.expectEqualStrings("Expected text in each thinking block.", v.issue.message);
}

test "server HTTP Responses input replays cleartext reasoning items without crossing turns" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    const data = try parseJson(a,
        \\{"input":[
        \\  {"role":"user","content":[{"type":"input_text","text":"First?"}]},
        \\  {"type":"reasoning","id":"rs_0","status":"completed","summary":[],
        \\   "content":[{"type":"reasoning_text","text":"plan"},{"type":"reasoning_text","text":""}]},
        \\  {"type":"reasoning","id":"rs_1","status":"completed","summary":[],
        \\   "content":[{"type":"reasoning_text","text":null},{"type":"reasoning_text","text":"evaluate"}]},
        \\  {"type":"message","id":"msg_0","role":"assistant","status":"completed",
        \\   "content":[{"type":"reasoning_text","text":"check"},{"type":"output_text","text":"First!","annotations":[]}]},
        \\  {"type":"reasoning","content":[{"type":"reasoning_text","text":"unfinished thought"}]},
        \\  {"role":"user","content":"Second?"},
        \\  {"type":"reasoning","id":"rs_2","summary":[{"type":"summary_text","text":"not raw reasoning"}],"encrypted_content":"opaque"},
        \\  {"type":"reasoning","content":null},
        \\  {"type":"reasoning","content":[]},
        \\  {"role":"assistant","content":"Second!"},
        \\  {"type":"reasoning","content":[{"type":"reasoning_text","text":"last"}]}
        \\]}
    );
    const msgs = (try v.generation(data, .responses)).request.messages;
    try t.expectEqual(@as(usize, 6), msgs.len);
    try t.expectEqualStrings("First?", msgs[0].content);
    try t.expectEqualStrings("First!", msgs[1].content);
    try t.expectEqualStrings("plan\nevaluate\ncheck", msgs[1].reasoning_content.?);
    try t.expectEqual(.assistant, msgs[2].role);
    try t.expectEqualStrings("", msgs[2].content);
    try t.expectEqualStrings("unfinished thought", msgs[2].reasoning_content.?);
    try t.expectEqual(.user, msgs[3].role);
    try t.expectEqual(null, msgs[3].reasoning_content);
    try t.expectEqualStrings("Second!", msgs[4].content);
    try t.expectEqual(null, msgs[4].reasoning_content);
    try t.expectEqual(.assistant, msgs[5].role);
    try t.expectEqualStrings("last", msgs[5].reasoning_content.?);
}

test "server HTTP Responses input rejects malformed reasoning content" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    const entries = [_][]const u8{
        \\{"type":"reasoning","content":"not a block array"}
        ,
        \\{"type":"reasoning","content":[{"type":"summary_text","text":"not reasoning_text"}]}
        ,
        \\{"type":"reasoning","content":[{"type":"reasoning_text","text":true}]}
        ,
        \\{"role":"assistant","content":[{"type":"reasoning_text","text":{}}]}
        ,
        \\{"role":"user","content":[{"type":"reasoning_text","text":"assistant only"}]}
        ,
    };
    for (entries) |entry| {
        const body = try std.fmt.allocPrint(a, "{{\"input\":[{s}]}}", .{entry});
        try t.expectError(error.InvalidRequest, v.generation(try parseJson(a, body), .responses));
        try t.expectEqual(.bad_request, v.issue.status);
        try t.expectEqualStrings("input", v.issue.param.?);
    }
}

const test_media_prefix = "data:image/png;base64,";

fn writeTestMediaPart(w: *Writer, route: Route, bytes: []const u8, video: bool) !void {
    switch (route) {
        .chat => if (video)
            try w.print("{{\"type\":\"video_url\",\"video_url\":{{\"frames\":[\"" ++ test_media_prefix ++ "{s}\",\"" ++ test_media_prefix ++ "Ag==\"]}}}}", .{bytes})
        else
            try w.print("{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"" ++ test_media_prefix ++ "{s}\"}}}}", .{bytes}),
        .responses => try w.print("{{\"type\":\"input_image\",\"image_url\":\"" ++ test_media_prefix ++ "{s}\"}}", .{bytes}),
        .messages => try w.print("{{\"type\":\"image\",\"source\":{{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"{s}\"}}}}", .{bytes}),
        else => unreachable,
    }
}

fn writeTestMixedContent(w: *Writer, route: Route, first: []const u8, data: []const u8, video: bool, user: bool) !void {
    const kind = if (route == .responses) "input_text" else "text";
    try w.print("[{{\"type\":\"{s}\",\"text\":\"{s}\"}},", .{ kind, first });
    try writeTestMediaPart(w, route, data, video);
    if (user) {
        try w.print(",{{\"type\":\"{s}\",\"text\":\"between\"}},", .{kind});
        try writeTestMediaPart(w, route, "AQ==", route == .chat);
    }
    try w.print(",{{\"type\":\"{s}\",\"text\":\"after\"}}]", .{kind});
}

fn writeTestMediaRequest(w: *Writer, route: Route, outputs: usize) !void {
    try w.writeAll(switch (route) {
        .chat => "{\"messages\":[",
        .responses => "{\"input\":[",
        .messages => "{\"max_tokens\":32,\"messages\":[",
        else => unreachable,
    });
    try w.writeAll("{\"role\":\"user\",\"content\":");
    try writeTestMixedContent(w, route, "before", "AA==", false, true);
    try w.writeAll("},");
    if (route == .chat) try w.writeAll("{\"role\":\"assistant\",\"tool_calls\":[");
    if (route == .messages) try w.writeAll("{\"role\":\"assistant\",\"content\":[");
    for (0..outputs) |i| {
        if (i != 0) try w.writeByte(',');
        // Request order is authoritative for media even when call IDs are reversed.
        const id = outputs - 1 - i;
        switch (route) {
            .chat => try w.print("{{\"id\":\"t{d}\",\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"arguments\":\"{{}}\"}}}}", .{id}),
            .responses => try w.print("{{\"type\":\"function_call\",\"call_id\":\"t{d}\",\"name\":\"lookup\",\"arguments\":\"{{}}\"}}", .{id}),
            .messages => try w.print("{{\"type\":\"tool_use\",\"id\":\"t{d}\",\"name\":\"lookup\",\"input\":{{}}}}", .{id}),
            else => unreachable,
        }
    }
    if (route != .responses) try w.writeAll("]}");
    try w.writeByte(',');
    if (route == .messages) try w.writeAll("{\"role\":\"user\",\"content\":[");
    for (0..outputs) |i| {
        if (i != 0) try w.writeByte(',');
        switch (route) {
            .chat => try w.print("{{\"role\":\"tool\",\"tool_call_id\":\"t{d}\",\"content\":", .{i}),
            .responses => try w.print("{{\"type\":\"function_call_output\",\"call_id\":\"t{d}\",\"output\":", .{i}),
            .messages => try w.print("{{\"type\":\"tool_result\",\"tool_use_id\":\"t{d}\",\"content\":", .{i}),
            else => unreachable,
        }
        var label: [16]u8 = undefined;
        const first = try std.fmt.bufPrint(&label, "result{d}", .{i});
        var encoded: [4]u8 = undefined;
        const data = std.base64.standard.Encoder.encode(&encoded, &.{@intCast(i + 10)});
        try writeTestMixedContent(w, route, first, data, route == .chat and i % 2 != 0, false);
        try w.writeByte('}');
    }
    if (route == .messages) try w.writeAll("]}");
    try w.writeAll("]}");
}

test "server HTTP preserves ordered user media and six tool outputs in each protocol" {
    const t = std.testing;
    for ([_]Route{ .chat, .responses, .messages }) |route| {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var json: Writer.Allocating = .init(a);
        try writeTestMediaRequest(&json.writer, route, 6);
        var v: Validator = .{ .a = a };
        const opts = try v.generation(try parseJson(a, json.written()), route);
        const messages = opts.request.messages;
        try t.expectEqual(@as(usize, 8), messages.len);
        try t.expectEqual(chat_prompt.Role.user, messages[0].role);
        try t.expectEqual(chat_prompt.Role.assistant, messages[1].role);
        try t.expectEqual(@as(usize, 5), messages[0].parts.len);
        const media = try chat_prompt.collectMedia(a, messages);
        try t.expectEqual(@as(usize, 8), media.len);
        try t.expectEqualStrings(test_media_prefix ++ "AA==", media[0].image);
        const second = if (route == .chat) media[1].video[0] else media[1].image;
        try t.expectEqualStrings(test_media_prefix ++ "AQ==", second);
        if (route == .chat) try t.expectEqualStrings(test_media_prefix ++ "Ag==", media[1].video[1]);
        const prompt = try chat_prompt.format(a, .qwen4, messages, false, null, false);
        const second_marker = if (route == .chat) chat_prompt.qwen_video else chat_prompt.qwen_image;
        var want: Writer.Allocating = .init(a);
        try want.writer.print("<|im_start|>user\nbefore{s}between{s}after<|im_end|>\n", .{ chat_prompt.qwen_image, second_marker });
        try t.expect(std.mem.indexOf(u8, prompt, want.written()) != null);
        want.clearRetainingCapacity();
        for (messages[2..], media[2..], 0..) |msg, attachment, i| {
            try t.expectEqual(chat_prompt.Role.tool, msg.role);
            var id: [8]u8 = undefined;
            try t.expectEqualStrings(try std.fmt.bufPrint(&id, "t{d}", .{i}), msg.tool_call_id.?);
            try t.expectEqual(@as(usize, 3), msg.parts.len);
            const video = route == .chat and i % 2 != 0;
            var encoded: [4]u8 = undefined;
            const data = std.base64.standard.Encoder.encode(&encoded, &.{@intCast(i + 10)});
            const uri = if (video) attachment.video[0] else attachment.image;
            try t.expectEqualStrings(data, uri[test_media_prefix.len..]);
            const marker = if (video) chat_prompt.qwen_video else chat_prompt.qwen_image;
            try want.writer.print("<|im_start|>tool\nresult{d}{s}after\n<|im_end|>\n", .{ i, marker });
        }
        try want.writer.writeAll("<|im_start|>assistant\n<think></think>");
        try t.expect(std.mem.endsWith(u8, prompt, want.written()));
        try t.expect(std.mem.indexOf(u8, prompt, test_media_prefix) == null);
    }
}

test "server HTTP enforces a request-wide media count in all three protocols" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var json: Writer.Allocating = .init(a);
    for ([_]Route{ .chat, .responses, .messages }) |route| {
        var v: Validator = .{ .a = a };
        json.clearRetainingCapacity();
        try writeTestMediaRequest(&json.writer, route, 30);
        const messages = try v.messageList(try parseJson(a, json.written()), route);
        try t.expectEqual(@as(usize, 32), (try chat_prompt.collectMedia(a, messages)).len);
        json.clearRetainingCapacity();
        try writeTestMediaRequest(&json.writer, route, 31);
        try t.expectError(error.InvalidRequest, v.messageList(try parseJson(a, json.written()), route));
        try t.expectEqualStrings(if (route == .responses) "input" else "messages", v.issue.param.?);
        try t.expectEqualStrings("Too many media attachments (maximum 32 per request).", v.issue.message);
    }
}

test "server HTTP rejects ineligible media roles and malformed tool output content" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { route: Route, json: []const u8 }{
        .{ .route = .chat, .json = "{\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"data:image/png;base64,AA==\"}]}]}" },
        .{ .route = .chat, .json = "{\"messages\":[{\"role\":\"tool\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"data:image/png;base64,AA==\"}]}]}" },
        .{ .route = .responses, .json = "{\"input\":[{\"role\":\"developer\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,AA==\"}]}]}" },
        .{ .route = .responses, .json = "{\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"t0\",\"output\":[{\"type\":\"input_image\",\"image_url\":\"https://example.com/image.png\"}]}]}" },
        .{ .route = .responses, .json = "{\"input\":[{\"type\":\"function_call_output\",\"output\":\"missing ID\"}]}" },
        .{ .route = .messages, .json = "{\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AA==\"}}]}]}" },
        .{ .route = .messages, .json = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t0\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\"}]}]}]}" },
    };
    for (cases) |case| {
        var v: Validator = .{ .a = a };
        try t.expectError(error.InvalidRequest, v.messageList(try parseJson(a, case.json), case.route));
    }
}

test "server HTTP reasoning effort validates levels and an explicit boolean takes precedence" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    for ([_][]const u8{ "minimal", "low", "medium", "high", "xhigh" }) |level| {
        const body = try std.fmt.allocPrint(a, "{{\"reasoning_effort\":\"{s}\",\"thinking\":false}}", .{level});
        const mode = try v.thinkingMode(try parseJson(a, body), .chat);
        try t.expect(mode.enabled);
        try t.expectEqualStrings(level, @tagName(mode.effort.?));
    }
    try t.expect(!(try v.thinkingMode(try parseJson(a, "{\"enable_thinking\":false,\"reasoning_effort\":\"xhigh\"}"), .chat)).enabled);
    try t.expect((try v.thinkingMode(try parseJson(a, "{\"enable_thinking\":true,\"reasoning_effort\":\"none\"}"), .chat)).enabled);
    try t.expect(!(try v.thinkingMode(try parseJson(a, "{\"reasoning_effort\":\"none\",\"thinking\":true}"), .chat)).enabled);
    const nested = try v.thinkingMode(try parseJson(a, "{\"reasoning\":{\"effort\":\"xhigh\"}}"), .responses);
    try t.expect(nested.enabled);
    try t.expectEqual(.xhigh, nested.effort.?);
    const off = try v.thinkingMode(try parseJson(a, "{\"reasoning_effort\":\"off\",\"reasoning\":{\"effort\":\"xhigh\"}}"), .responses);
    try t.expect(!off.enabled);
    try t.expectEqual(.none, off.effort.?);
    const override = try v.thinkingMode(try parseJson(a, "{\"enable_thinking\":true,\"reasoning\":{\"effort\":\"off\"}}"), .responses);
    try t.expect(override.enabled);
    try t.expectEqual(.none, override.effort.?);
    try t.expectError(error.InvalidRequest, v.thinkingMode(try parseJson(a, "{\"reasoning_effort\":\"extreme\"}"), .chat));
    try t.expectEqualStrings("reasoning_effort", v.issue.param.?);
}

test "server HTTP xhigh and off respect JSON object mode compatibility" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Validator = .{ .a = a };
    const base =
        \\{"messages":[{"role":"user","content":"Return JSON"}],"response_format":{"type":"json_object"},
    ;
    const xhigh = try parseJson(a, base ++ "\"reasoning_effort\":\"xhigh\"}");
    try t.expectError(error.InvalidRequest, v.generation(xhigh, .chat));
    try t.expectEqualStrings("thinking", v.issue.param.?);

    const disabled = try parseJson(a, base ++ "\"reasoning_effort\":\"xhigh\",\"enable_thinking\":false}");
    const disabled_request = (try v.generation(disabled, .chat)).request;
    try t.expect(disabled_request.json_object);
    try t.expect(!disabled_request.thinking);
    try t.expectEqual(.xhigh, disabled_request.reasoning_effort.?);

    const off = try parseJson(a, base ++ "\"reasoning_effort\":\"off\",\"thinking\":true}");
    const off_request = (try v.generation(off, .chat)).request;
    try t.expect(off_request.json_object);
    try t.expect(!off_request.thinking);
    try t.expectEqual(.none, off_request.reasoning_effort.?);
}

test "server HTTP observation distinguishes context rejection before and after SSE commitment" {
    const t = std.testing;
    for ([_]bool{ false, true }) |committed| {
        var r = std.Io.Reader.fixed("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        var w: Writer.Allocating = .init(t.allocator);
        defer w.deinit();
        var http: std.http.Server = .init(&r, &w.writer);
        var req = try http.receiveHead();
        var obs: Observation = .{};
        const usage: inference.ContextUsage = .{ .prompt_tokens = 41, .max_context = 40, .requested_max_tokens = 3 };
        var sse: Sse = .{
            .req = &req,
            .route = .chat,
            .meta = .{ .id = "test", .output_id = "", .created = 0, .model = "test", .max_output_tokens = 3, .temperature = 0, .top_p = 1 },
            .include_usage = false,
            .usage = &usage,
            .control = null,
            .obs = &obs,
        };
        if (committed) try sse.keepalive();
        observeGeneration(&obs, usage.prompt_tokens, 3, .{ .prefix_matched_tokens = 20, .prefilled_tokens = 21, .prefill_elapsed = 0.0625, .ttft = 0.125, .elapsed = 0.375 }, null);
        try generationFailure(&sse, error.ContextLengthExceeded);
        try t.expectEqual(if (committed) std.http.Status.ok else .bad_request, obs.status);
        try t.expectEqualStrings("context_length_exceeded", obs.failure.?);
        try t.expectEqual(usage.prompt_tokens, obs.prompt_tokens);
        try t.expectEqual(@as(usize, 3), obs.generated);
        try t.expectEqual(@as(f64, 8), obs.decode_tps);
        try t.expectEqual(@as(usize, 20), obs.prefix_matched_tokens);
        try t.expectEqual(@as(f64, 336), obs.prefill_tok_per_s);
        try t.expectEqual(null, obs.finish_reason);
        const wire = w.written();
        try t.expect(starts(wire, if (committed) "HTTP/1.1 200 " else "HTTP/1.1 400 "));
        try t.expectEqual(committed, std.mem.find(u8, wire, ": keepalive\n\n") != null);
        try t.expectEqual(committed, std.mem.find(u8, wire, "data: {\"error\"") != null);
        try t.expect(std.mem.find(u8, wire, "context_length_exceeded") != null);
        try t.expect(std.mem.find(u8, wire, "41") != null);
    }
}
