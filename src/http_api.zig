//! API validation, service adaptation, and response encoding. No runtime/model dependencies.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Message = @import("chat_prompt.zig").Message;
const Media = @import("chat_prompt.zig").Media;
const release = @import("version.zig");
const HttpRequest = std.http.Server.Request;
const Writer = std.Io.Writer;
const eql = std.mem.eql;

pub const powered_by = release.powered_by;
const powered: std.http.Header = .{ .name = "X-Powered-By", .value = powered_by };
const json_type: std.http.Header = .{ .name = "Content-Type", .value = "application/json" };
const sse_headers = [_]std.http.Header{ powered, .{ .name = "Content-Type", .value = "text/event-stream" }, .{ .name = "Cache-Control", .value = "no-cache" } };
const max_messages = 512;
const max_tokens = 32768;
const max_batch = 128;
const max_tools = 64;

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
            } }, .{}, w),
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
    const bytes = std.json.Stringify.valueAlloc(a, payload, .{}) catch return sendError(req, .openai, .internal);
    try req.respond(bytes, .{ .version = req.head.version, .keep_alive = false, .extra_headers = &.{ powered, json_type } });
}

fn serviceFailure(err: anyerror) Failure {
    return switch (err) {
        error.QueueFull, error.ShuttingDown => .unavailable,
        error.InvalidContextLength, error.ContextLengthExceeded, error.PromptTooLong, error.SequenceTooLong, error.ContextFull => .{
            .status = .bad_request,
            .code = "context_length_exceeded",
            .message = "The input and output token budget exceed the model context window.",
        },
        error.InvalidRequest, error.EmptyPrompt, error.EmptyInput, error.InvalidMaxTokens, error.InvalidStopSequence, error.TooManyStopSequences, error.InvalidSamplingParameters, error.ExplicitChatControlToken, error.InvalidUtf8, error.InvalidToolJson, error.InvalidToolName, error.InvalidToolCalls, error.InvalidToolArguments, error.InvalidToolResult => .{
            .status = .bad_request,
            .code = "invalid_request",
            .message = "The model could not accept this request.",
        },
        error.Unsupported, error.UnsupportedMedia, error.UnsupportedMediaSource, error.UnsupportedVisionOption, error.UnsupportedImageFormat, error.InvalidImage, error.ImageLimitExceeded, error.InvalidMediaData, error.InvalidVideoFrameCount, error.MultipleMediaAttachments, error.InvalidVisionPlaceholder, error.DeepSeekVideoUnsupported, error.EmbeddingsUnsupported, error.UnsupportedEmbeddings => .{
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

const Generation = struct {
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

    fn number(v: *Validator, req: Value, key: []const u8, default: f32, lo: f32, hi: f32) !f32 {
        const n: f64 = switch (field(req, key)) {
            .null => return default,
            .integer => |i| @floatFromInt(i),
            .float => |f| f,
            else => return v.fail(key, "Expected a number."),
        };
        if (!(n >= lo and n <= hi)) return v.fail(key, "Number outside the supported range.");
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

    fn textContent(v: *Validator, content: Value, route: Route, param: []const u8) ![]const u8 {
        return v.contentParts(content, route, param, null);
    }

    fn contentParts(v: *Validator, content: Value, route: Route, param: []const u8, media_out: ?*?Media) ![]const u8 {
        if (string(content)) |text| return text;
        if (content != .array or content.array.items.len == 0 or content.array.items.len > max_messages) return v.fail(param, "Expected text or a non-empty array of content blocks.");
        var text: std.ArrayList(u8) = .empty;
        for (content.array.items) |part| {
            const kind = field(part, "type");
            if (is(kind, "text") or (route == .responses and (is(kind, "input_text") or is(kind, "output_text")))) {
                try v.appendText(&text, string(field(part, "text")) orelse return v.fail(param, "Expected text in each text block."));
                continue;
            }
            const dst = media_out orelse return v.fail(param, "Unsupported content block for this role.");
            if (dst.* != null) return v.fail(param, "Only one media attachment is supported per request.");
            if (is(kind, "image_url") or (route == .responses and is(kind, "input_image"))) {
                const val = field(part, "image_url");
                dst.* = .{ .image = try v.inlineImage(if (val == .object) field(val, "url") else val, param) };
            } else if (is(kind, "video_url")) {
                const val = field(part, "video_url");
                const frames = if (val == .array) val else field(val, "frames");
                if (frames != .array or frames.array.items.len == 0 or frames.array.items.len > 64)
                    return v.fail(param, "Video needs one to 64 inline image frames, not a URL or container.");
                const result = try v.a.alloc([]const u8, frames.array.items.len);
                for (frames.array.items, result) |frame, *item| item.* = try v.inlineImage(frame, param);
                dst.* = .{ .video = result };
            } else return v.fail(param, "Unsupported content block type.");
        }
        return text.items;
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

    fn messageList(v: *Validator, data: Value, route: Route) ![]const Message {
        const key: []const u8 = if (route == .responses) "input" else "messages";
        var msgs: std.ArrayList(Message) = .empty;
        switch (route) {
            .messages, .responses => {
                const instructions_key: []const u8 = if (route == .messages) "system" else "instructions";
                const system = field(data, instructions_key);
                if (system != .null) {
                    const text = if (route == .messages) try v.textContent(system, route, instructions_key) else string(system) orelse return v.fail(instructions_key, "Expected an instruction string.");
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
        for (input.array.items) |entry| {
            const kind = field(entry, "type");
            if (route == .responses and kind != .null and !is(kind, "message")) return v.unsupported(key);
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
            var media: ?Media = null;
            const text = if (calls != null and content == .null) "" else try v.contentParts(content, route, key, if (role == .user) &media else null);
            try v.appendMessage(&msgs, .{ .role = role, .content = text, .media = media, .tool_calls = calls, .tool_call_id = call_id });
        }
        return msgs.items;
    }

    fn anthropicMessage(v: *Validator, msgs: *std.ArrayList(Message), role: @FieldType(Message, "role"), parts: []const Value) !void {
        if (parts.len == 0 or parts.len > max_messages) return v.fail("messages", "Expected a non-empty bounded content array.");
        var text: std.ArrayList(u8) = .empty;
        var calls: std.ArrayList(ChatTool) = .empty;
        var media: ?Media = null;
        for (parts) |part| {
            const kind = field(part, "type");
            if (is(kind, "text")) {
                try v.appendText(&text, string(field(part, "text")) orelse return v.fail("messages", "Expected text in each text block."));
            } else if (role == .user and is(kind, "image")) {
                const source = field(part, "source");
                if (media != null or !is(field(source, "type"), "base64")) return v.fail("messages", "Expected a single inline base64 image source.");
                const mime = string(field(source, "media_type")) orelse return v.fail("messages", "Expected media_type.");
                const bytes = string(field(source, "data")) orelse return v.fail("messages", "Expected base64 image data.");
                if (!eql(u8, mime, "image/png") and !eql(u8, mime, "image/jpeg") and !eql(u8, mime, "image/x-portable-pixmap")) return v.fail("messages", "Unsupported image media type.");
                const uri = try std.fmt.allocPrint(v.a, "data:{s};base64,{s}", .{ mime, bytes });
                media = .{ .image = try v.inlineImage(.{ .string = uri }, "messages") };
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
                if (text.items.len > 0 or media != null) {
                    try v.appendMessage(msgs, .{ .role = .user, .content = text.items, .media = media });
                    text = .empty;
                    media = null;
                }
                const result = field(part, "content");
                try v.appendMessage(msgs, .{ .role = .tool, .tool_call_id = id, .content = if (result == .null) "" else try v.textContent(result, .messages, "messages") });
            } else {
                return v.fail("messages", "Unsupported content block for this role.");
            }
        }
        if (role == .assistant or text.items.len > 0 or media != null)
            try v.appendMessage(msgs, .{ .role = role, .content = text.items, .media = media, .tool_calls = if (calls.items.len == 0) null else try std.json.Stringify.valueAlloc(v.a, calls.items, .{}) });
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

    fn generation(v: *Validator, data: Value, route: Route) !GenerationOptions {
        const key: []const u8 = switch (route) {
            .chat => if (field(data, "max_completion_tokens") == .null) "max_tokens" else "max_completion_tokens",
            .messages => "max_tokens",
            .responses => "max_output_tokens",
            else => unreachable,
        };
        if (route == .messages and field(data, key) == .null) return v.fail(key, "max_tokens is required.");
        const n = try v.count(data, key, 256, 1, max_tokens);
        var thinking = try v.flag(data, "enable_thinking", false);
        if (field(data, "thinking") != .null) {
            const val = field(data, "thinking");
            if (val == .bool and route == .chat) {
                thinking = val.bool;
            } else if (!(route == .messages and is(field(val, "type"), "disabled"))) return v.unsupported("thinking");
        }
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
            for ([_][]const u8{ "presence_penalty", "frequency_penalty" }) |option|
                if (try v.number(data, option, 0, 0, 0) != 0) unreachable;
        }
        if (route == .responses) {
            for ([_][]const u8{ "previous_response_id", "conversation", "reasoning", "prompt" }) |option|
                if (field(data, option) != .null) return v.unsupported(option);
            if (try v.flag(data, "store", false)) return v.unsupported("store");
            const truncation = field(data, "truncation");
            if (truncation != .null and !is(truncation, "disabled")) return v.unsupported("truncation");
            if (try v.flag(data, "background", false)) return v.unsupported("background");
        }
        const spec = try v.toolSpec(data, route);
        if (spec.raw != null and json_mode) return v.fail("response_format", "JSON object mode and active tools cannot be combined.");
        if (thinking and (json_mode or spec.raw != null)) return v.fail("thinking", "Thinking cannot be combined with structured output.");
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
        const top_p = try v.number(data, "top_p", 1, 0, 1);
        if (top_p <= 0) return v.fail("top_p", "top_p must be greater than zero.");
        return .{
            .request = .{
                .messages = messages,
                .max_tokens = n,
                .temperature = try v.number(data, "temperature", 0, 0, if (route == .messages) 1 else 2),
                .top_p = top_p,
                .top_k = try v.count(data, "top_k", 0, 0, 524288),
                .stop = try v.stopList(data, if (route == .messages) "stop_sequences" else "stop"),
                .tools = spec.raw,
                .json_object = json_mode,
                .thinking = thinking,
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

    fn chat(t: Tokens) struct { prompt_tokens: usize, completion_tokens: usize, total_tokens: usize } {
        return .{ .prompt_tokens = t.input, .completion_tokens = t.output, .total_tokens = t.input +| t.output };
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
        return .{ .input_tokens = t.input, .output_tokens = t.output, .total_tokens = t.input +| t.output };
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
const OutputItem = struct {
    id: []const u8,
    type: []const u8 = "message",
    role: []const u8 = "assistant",
    status: []const u8,
    content: []const TextBlock,
};

fn outputItem(meta: Meta, status: []const u8, content: []const TextBlock) OutputItem {
    return .{ .id = meta.output_id, .status = status, .content = content };
}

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
const Output = struct { text: []const u8, calls: []const ToolCall = &.{} };
const whitespace = " \t\r\n";
fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, whitespace);
}
fn starts(s: []const u8, prefix: []const u8) bool {
    return std.mem.startsWith(u8, s, prefix);
}

fn parseToolCall(a: Allocator, meta: Meta, spec: ToolSpec, calls: *std.ArrayList(ToolCall), name: []const u8, args: Value) !void {
    if (!spec.has(name) or args != .object or calls.items.len >= max_tools or (!spec.parallel and calls.items.len > 0))
        return error.InvalidModelOutput;
    if (spec.named) |forced| if (!eql(u8, forced, name)) return error.InvalidModelOutput;
    try calls.append(a, .{
        .id = try std.fmt.allocPrint(a, "call_{s}_{d}", .{ meta.id, calls.items.len }),
        .name = name,
        .input = args,
        .arguments = try std.json.Stringify.valueAlloc(a, args, .{}),
    });
}

fn parseJsonCall(a: Allocator, meta: Meta, spec: ToolSpec, calls: *std.ArrayList(ToolCall), raw: Value) !void {
    const fn_field = field(raw, "function");
    const call = if (fn_field == .null) raw else fn_field;
    const name = string(field(call, "name")) orelse return error.InvalidModelOutput;
    var args = field(call, "arguments");
    if (string(args)) |s| args = try parseJson(a, s);
    try parseToolCall(a, meta, spec, calls, name, args);
}

const Cursor = struct {
    rest: []const u8,

    fn skip(self: *Cursor, s: []const u8) !void {
        if (!starts(self.rest, s)) return error.InvalidModelOutput;
        self.rest = self.rest[s.len..];
    }

    fn until(self: *Cursor, delim: []const u8) ![]const u8 {
        const end = std.mem.find(u8, self.rest, delim) orelse return error.InvalidModelOutput;
        const result = self.rest[0..end];
        self.rest = self.rest[end + delim.len ..];
        return result;
    }

    fn ws(self: *Cursor) void {
        self.rest = std.mem.trimStart(u8, self.rest, whitespace);
    }
};

fn schemaString(definitions: Value, name: []const u8, key: []const u8) bool {
    if (definitions != .array) return false;
    for (definitions.array.items) |tool| {
        const def = field(tool, "function");
        if (!is(field(def, "name"), name)) continue;
        return is(field(field(field(field(def, "parameters"), "properties"), key), "type"), "string");
    }
    return false;
}

fn markupCall(a: Allocator, meta: Meta, spec: ToolSpec, defs: Value, calls: *std.ArrayList(ToolCall), cur: *Cursor, deepseek: bool) !void {
    try cur.skip(if (deepseek) "<｜DSML｜ invoke name=\"" else "<function=");
    const name = trim(try cur.until(if (deepseek) "\">" else ">"));
    const close = if (deepseek) "</｜DSML｜ invoke>" else "</function>";
    var args: std.json.ObjectMap = .empty;
    cur.ws();
    while (!starts(cur.rest, close)) {
        try cur.skip(if (deepseek) "<｜DSML｜ parameter name=\"" else "<parameter=");
        const key = trim(try cur.until(if (deepseek) "\" string=\"" else ">"));
        const force_string = if (deepseek) blk: {
            const mode = try cur.until("\">");
            if (eql(u8, mode, "true")) break :blk true;
            if (!eql(u8, mode, "false")) return error.InvalidModelOutput;
            break :blk false;
        } else schemaString(defs, name, key);
        const raw = try cur.until(if (deepseek) "</｜DSML｜ parameter>" else "</parameter>");
        const val = if (deepseek) raw else trim(raw);
        const parsed: Value = if (force_string) .{ .string = val } else parseJson(a, trim(val)) catch |err| fallback: {
            if (err == error.OutOfMemory or deepseek) return err;
            break :fallback .{ .string = val };
        };
        const gop = try args.getOrPut(a, key);
        if (key.len == 0 or gop.found_existing or args.count() > max_messages) return error.InvalidModelOutput;
        gop.value_ptr.* = parsed;
        cur.ws();
    }
    try cur.skip(close);
    try parseToolCall(a, meta, spec, calls, name, .{ .object = args });
}

fn structuredOutput(a: Allocator, meta: Meta, opts: GenerationOptions, raw: []const u8) !Output {
    if (!std.unicode.utf8ValidateSlice(raw)) return error.InvalidModelOutput;
    const spec = opts.tool_spec;
    if (spec.raw == null and !opts.request.json_object) return .{ .text = raw };
    var text = trim(raw);
    if (starts(text, "<think>")) {
        const end = std.mem.find(u8, text, "</think>") orelse return error.InvalidModelOutput;
        text = trim(text[end + "</think>".len ..]);
    } else if (starts(text, "</think>")) {
        text = trim(text["</think>".len..]);
    }
    if (starts(text, "```json") and std.mem.endsWith(u8, text, "```") and text.len > "```json```".len)
        text = trim(text["```json".len .. text.len - 3]);
    if (opts.request.json_object) {
        if ((try parseJson(a, text)) != .object) return error.InvalidModelOutput;
        return .{ .text = text };
    }
    var calls: std.ArrayList(ToolCall) = .empty;
    if (starts(text, "{")) {
        const envelope: Value = parseJson(a, text) catch |err| blk: {
            if (err == error.OutOfMemory) return err;
            break :blk .null;
        };
        const items = field(envelope, "tool_calls");
        if (items != .null) {
            if (items != .array or items.array.items.len == 0) return error.InvalidModelOutput;
            for (items.array.items) |item| try parseJsonCall(a, meta, spec, &calls, item);
            return .{ .text = "", .calls = calls.items };
        }
    }
    const open_qwen = "<tool_call>";
    const close_qwen = "</tool_call>";
    const open_ds = "<｜DSML｜ calls>";
    const close_ds = "</｜DSML｜ calls>";
    var plain: std.ArrayList(u8) = .empty;
    var cur: Cursor = .{ .rest = text };
    var defs: ?Value = null;
    while (true) {
        const q = std.mem.find(u8, cur.rest, open_qwen) orelse cur.rest.len;
        const d = std.mem.find(u8, cur.rest, open_ds) orelse cur.rest.len;
        const first = @min(q, d);
        try plain.appendSlice(a, cur.rest[0..first]);
        if (first == cur.rest.len) break;
        cur.rest = cur.rest[first..];
        if (q < d) {
            try cur.skip(open_qwen);
            cur.ws();
            if (starts(cur.rest, "{")) {
                // A closing marker inside a JSON string does not end this block.
                var scanner = std.json.Scanner.initCompleteInput(a, cur.rest[0..@min(cur.rest.len, 1024 * 1024)]);
                defer scanner.deinit();
                try scanner.skipValue();
                try parseJsonCall(a, meta, spec, &calls, try parseJson(a, cur.rest[0..scanner.cursor]));
                cur.rest = cur.rest[scanner.cursor..];
                cur.ws();
                try cur.skip(close_qwen);
            } else {
                if (defs == null) defs = try parseJson(a, spec.raw.?);
                try markupCall(a, meta, spec, defs.?, &calls, &cur, false);
                cur.ws();
                try cur.skip(close_qwen);
            }
        } else {
            try cur.skip(open_ds);
            cur.ws();
            const count = calls.items.len;
            while (!starts(cur.rest, close_ds)) {
                try markupCall(a, meta, spec, .null, &calls, &cur, true);
                cur.ws();
            }
            if (count == calls.items.len) return error.InvalidModelOutput;
            try cur.skip(close_ds);
        }
    }
    if (spec.required and calls.items.len == 0) return error.InvalidModelOutput;
    if (std.mem.find(u8, plain.items, "</tool_call") != null or std.mem.find(u8, plain.items, "<｜DSML｜") != null or
        std.mem.find(u8, plain.items, "</｜DSML｜") != null or std.mem.find(u8, plain.items, "<｜tool▁call") != null or
        std.mem.find(u8, plain.items, "<tool_call") != null) return error.InvalidModelOutput;
    return .{ .text = trim(plain.items), .calls = calls.items };
}

const AnthropicBlock = union(enum) {
    text: []const u8,
    tool: ToolCall,

    pub fn jsonStringify(self: AnthropicBlock, jw: anytype) !void {
        switch (self) {
            .text => |text| try jw.write(.{ .type = "text", .text = text }),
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
            const ChatMessage = struct { role: []const u8 = "assistant", content: ?[]const u8, tool_calls: ?[]const ChatTool = null };
            const Choice = struct { index: usize = 0, message: ChatMessage, finish_reason: []const u8 };
            try jsonResponse(a, req, .{
                .id = meta.id,
                .object = "chat.completion",
                .created = meta.created,
                .model = meta.model,
                .choices = &[_]Choice{.{
                    .message = .{ .content = if (calls.len != 0 and output.text.len == 0) null else output.text, .tool_calls = if (calls.len == 0) null else calls },
                    .finish_reason = chatStop(finish, calls.len != 0),
                }},
                .usage = tokens.chat(),
            });
        },
        .responses => {
            const status = if (finish == .length) "incomplete" else "completed";
            const item = outputItem(meta, status, &.{.{ .text = output.text }});
            try jsonResponse(a, req, responseObject(meta, status, &.{item}, tokens.responses(), finish == .length));
        },
        .messages => {
            const include_text: usize = @intFromBool(output.text.len != 0 or output.calls.len == 0);
            const blocks = try a.alloc(AnthropicBlock, output.calls.len + include_text);
            if (include_text != 0) blocks[0] = .{ .text = output.text };
            for (blocks[include_text..], output.calls) |*b, call| b.* = .{ .tool = call };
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
    body: ?std.http.BodyWriter = null,
    buffer: [4096]u8 = undefined,
    started: bool = false,
    text_started: bool = false,
    emitted_text: bool = false,
    sequence: usize = 0,
    partial: [4]u8 = undefined,
    partial_len: usize = 0,
    callback_error: ?anyerror = null,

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
        if (s.started) return;
        s.started = true; // Even failed headers must never be attempted twice.
        const version = s.req.head.version;
        s.body = try s.req.respondStreaming(&s.buffer, .{ .respond_options = .{
            .version = version,
            .keep_alive = false,
            .transfer_encoding = if (version == .@"HTTP/1.0") .none else .chunked,
            .extra_headers = &sse_headers,
        } });
        switch (s.route) {
            .chat => try s.chatDelta(.{ .role = "assistant", .content = "" }, null),
            .responses => {
                const resp = responseObject(s.meta, "in_progress", &.{}, null, false);
                try s.responsesEvent("response.created", .{ .response = resp });
                try s.responsesEvent("response.in_progress", .{ .response = resp });
                try s.responsesEvent("response.output_item.added", .{ .output_index = 0, .item = outputItem(s.meta, "in_progress", &.{}) });
                try s.responsesEvent("response.content_part.added", .{ .item_id = s.meta.output_id, .output_index = 0, .content_index = 0, .part = TextBlock{ .text = "" } });
            },
            .messages => try s.anthropicEvent("message_start", .{ .message = anthropicObject(s.meta, &.{}, null, .{}) }),
            else => unreachable,
        }
    }

    fn startText(s: *Sse) !void {
        if (s.text_started) return;
        s.text_started = true;
        try s.anthropicEvent("content_block_start", .{ .index = 0, .content_block = .{ .type = "text", .text = "" } });
    }

    fn delta(s: *Sse, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        try s.start();
        s.emitted_text = true;
        switch (s.route) {
            .chat => try s.chatDelta(.{ .content = bytes }, null),
            .responses => try s.responsesEvent("response.output_text.delta", .{ .item_id = s.meta.output_id, .output_index = 0, .content_index = 0, .delta = bytes, .logprobs = [0]struct {}{} }),
            .messages => {
                try s.startText();
                try s.anthropicEvent("content_block_delta", .{ .index = 0, .delta = .{ .type = "text_delta", .text = bytes } });
            },
            else => unreachable,
        }
    }

    fn write(ctx: *anyopaque, bytes: []const u8) anyerror!void {
        const s: *Sse = @ptrCast(@alignCast(ctx));
        if (s.callback_error) |err| return err;
        s.feed(bytes) catch |err| {
            s.callback_error = err;
            return err;
        };
    }

    fn feed(s: *Sse, input: []const u8) !void {
        var bytes = input;
        if (s.partial_len != 0) {
            const n = std.unicode.utf8ByteSequenceLength(s.partial[0]) catch return error.InvalidModelOutput;
            const take = @min(n - s.partial_len, bytes.len);
            @memcpy(s.partial[s.partial_len..][0..take], bytes[0..take]);
            s.partial_len += take;
            if (s.partial_len < n) return;
            if (!std.unicode.utf8ValidateSlice(s.partial[0..n])) return error.InvalidModelOutput;
            try s.delta(s.partial[0..n]);
            s.partial_len = 0;
            bytes = bytes[take..];
        }
        var end: usize = 0;
        while (end < bytes.len) {
            const n = std.unicode.utf8ByteSequenceLength(bytes[end]) catch return error.InvalidModelOutput;
            if (n > bytes.len - end) {
                @memcpy(s.partial[0 .. bytes.len - end], bytes[end..]);
                s.partial_len = bytes.len - end;
                break;
            }
            if (!std.unicode.utf8ValidateSlice(bytes[end..][0..n])) return error.InvalidModelOutput;
            end += n;
        }
        try s.delta(bytes[0..end]);
    }

    fn fail(s: *Sse, failure: Failure) !void {
        if (!s.started) return sendError(s.req, s.route.errorStyle(), failure);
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

    fn finish(s: *Sse, output: Output, reason: Finish, tokens: Tokens) !void {
        if (!std.unicode.utf8ValidateSlice(output.text) or s.partial_len != 0) return s.fail(.invalid_output);
        try s.start();
        if (!s.emitted_text) try s.delta(output.text);
        switch (s.route) {
            .chat => {
                for (output.calls, 0..) |call, i| {
                    const Indexed = struct { index: usize, id: []const u8, type: []const u8 = "function", function: struct { name: []const u8, arguments: []const u8 } };
                    try s.chatDelta(.{ .tool_calls = &[_]Indexed{.{ .index = i, .id = call.id, .function = .{ .name = call.name, .arguments = call.arguments } }} }, null);
                }
                try s.chatDelta(Value{ .object = .empty }, chatStop(reason, output.calls.len != 0));
                if (s.include_usage) try s.chatChunk([0]struct {}{}, tokens.chat());
                try s.body.?.writer.writeAll("data: [DONE]\n\n");
            },
            .responses => {
                const text = output.text;
                const part: TextBlock = .{ .text = text };
                const status = if (reason == .length) "incomplete" else "completed";
                const item = outputItem(s.meta, status, &.{part});
                try s.responsesEvent("response.output_text.done", .{ .item_id = s.meta.output_id, .output_index = 0, .content_index = 0, .text = text, .logprobs = [0]struct {}{} });
                try s.responsesEvent("response.content_part.done", .{ .item_id = s.meta.output_id, .output_index = 0, .content_index = 0, .part = part });
                try s.responsesEvent("response.output_item.done", .{ .output_index = 0, .item = item });
                const resp = responseObject(s.meta, status, &.{item}, tokens.responses(), reason == .length);
                if (reason == .length) {
                    try s.responsesEvent("response.incomplete", .{ .response = resp });
                } else {
                    try s.responsesEvent("response.completed", .{ .response = resp });
                }
            },
            .messages => {
                if (output.calls.len == 0) try s.startText();
                if (s.text_started) try s.anthropicEvent("content_block_stop", .{ .index = 0 });
                for (output.calls, 0..) |call, i| {
                    const index = i + @intFromBool(s.text_started);
                    try s.anthropicEvent("content_block_start", .{ .index = index, .content_block = .{ .type = "tool_use", .id = call.id, .name = call.name, .input = Value{ .object = .empty } } });
                    try s.anthropicEvent("content_block_delta", .{ .index = index, .delta = .{ .type = "input_json_delta", .partial_json = call.arguments } });
                    try s.anthropicEvent("content_block_stop", .{ .index = index });
                }
                try s.anthropicEvent("message_delta", .{ .delta = .{ .stop_reason = anthropicStop(reason, output.calls.len != 0), .stop_sequence = @as(?[]const u8, null) }, .usage = tokens.messages() });
                try s.anthropicEvent("message_stop", .{});
            },
            else => unreachable,
        }
        try s.body.?.end();
    }
};

fn serveGeneration(io: std.Io, a: Allocator, service: anytype, req: *HttpRequest, route: Route, opts: GenerationOptions) !void {
    const style = route.errorStyle();
    const meta = Meta.init(io, a, service.model_id, route, opts.request) catch return sendError(req, style, .internal);
    var sse: Sse = .{ .route = route, .req = req, .meta = meta, .include_usage = opts.include_usage };
    const r = opts.request;
    const ctx: *anyopaque = &sse;
    const callback: *const fn (*anyopaque, []const u8) anyerror!void = Sse.write;
    const result = service.generate(a, .{
        .messages = r.messages,
        .max_tokens = r.max_tokens,
        .temperature = r.temperature,
        .top_p = r.top_p,
        .top_k = r.top_k,
        .stop = r.stop,
        .tools = r.tools,
        .json_object = r.json_object,
        .thinking = r.thinking,
    }, if (opts.stream and !r.json_object and r.tools == null) .{ .context = ctx, .write = callback } else null) catch |err| {
        const callback_err = sse.callback_error orelse err;
        if (callback_err == error.WriteFailed or callback_err == error.Canceled) return callback_err;
        const failure: Failure = if (callback_err == error.InvalidModelOutput) .invalid_output else serviceFailure(err);
        if (opts.stream) return sse.fail(failure);
        return sendError(req, style, failure);
    };
    if (sse.callback_error) |err| {
        if (err == error.WriteFailed) return err;
        return sse.fail(.invalid_output);
    }
    const tokens: Tokens = .{ .input = result.prompt_tokens, .output = result.completion_tokens };
    const reason: Finish = switch (result.finish_reason) {
        .stop => .stop,
        .length => .length,
    };
    const output = structuredOutput(a, meta, opts, result.text) catch |err| {
        const failure: Failure = if (err == error.OutOfMemory) .internal else .invalid_output;
        if (opts.stream) return sse.fail(failure);
        return sendError(req, style, failure);
    };
    if (opts.stream) return sse.finish(output, reason, tokens);
    try nonStreaming(a, req, route, meta, output, reason, tokens);
}

fn serveEmbedding(v: *Validator, service: anytype, req: *HttpRequest, data: Value) !void {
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
    var tokens: usize = 0;
    for (inputs, rows, 0..) |input, *row, index| {
        const result = service.embed(v.a, input.string) catch |err| {
            if (err == error.Canceled) return err;
            return sendError(req, .openai, serviceFailure(err));
        };
        tokens +|= result.prompt_tokens;
        for (result.embedding) |f| if (!std.math.isFinite(f)) return sendError(req, .openai, .invalid_output);
        row.* = .{ .index = index, .embedding = if (base64) .{ .string = try floatBase64(v.a, result.embedding) } else blk: {
            var floats = std.json.Array.init(v.a);
            try floats.ensureTotalCapacity(result.embedding.len);
            for (result.embedding) |f| floats.appendAssumeCapacity(.{ .float = f });
            break :blk .{ .array = floats };
        } };
    }
    try jsonResponse(v.a, req, .{ .object = "list", .model = service.model_id, .data = rows, .usage = .{ .prompt_tokens = tokens, .total_tokens = tokens } });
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

pub fn handle(io: std.Io, a: Allocator, service: anytype, req: *HttpRequest, route: Route, body: []const u8) !void {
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
    const data = parseJson(a, body) catch |err| return sendError(req, style, if (err == error.OutOfMemory) .internal else .invalid_json);
    if (data != .object) return sendError(req, style, .invalid_json);
    var v: Validator = .{ .a = a };
    v.checkModel(data, service.model_id) catch return sendError(req, style, v.issue);
    if (route == .embeddings) {
        return serveEmbedding(&v, service, req, data) catch |err| switch (err) {
            error.InvalidRequest => sendError(req, style, v.issue),
            error.OutOfMemory => sendError(req, style, .internal),
            else => err,
        };
    }
    const opts = v.generation(data, route) catch |err| return sendError(req, style, if (err == error.OutOfMemory) .internal else v.issue);
    try serveGeneration(io, a, service, req, route, opts);
}
