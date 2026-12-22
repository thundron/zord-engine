//! Native prompt rendering for the Qwen4 and DeepSeek V4.1 checkpoint templates.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const Value = std.json.Value;

pub const Family = enum { qwen4, deepseek_v4 };
pub const ReasoningEffort = enum {
    none,
    minimal,
    low,
    medium,
    high,
    xhigh,

    pub fn effective(thinking: bool, requested: ?ReasoningEffort) ReasoningEffort {
        if (!thinking) return .none;
        const effort = requested orelse .high;
        return if (effort == .none) .high else effort;
    }

    pub fn qwenEffort(effort: ReasoningEffort) []const u8 {
        return switch (effort) {
            .none => "off",
            .minimal, .low => "low",
            .medium, .high => "high",
            .xhigh => "xhigh",
        };
    }

    fn flashScore(effort: ReasoningEffort) u8 {
        return switch (effort) {
            .none => 0,
            .minimal => 10,
            .low => 30,
            .medium => 50,
            .high => 75,
            .xhigh => 100,
        };
    }
};
pub const Role = enum { system, developer, user, assistant, tool };
pub const Media = union(enum) { image: []const u8, video: []const []const u8 };
pub const Part = union(enum) { text: []const u8, media: Media };
pub const max_media_attachments = 32;

pub const Message = struct {
    role: Role,
    content: []const u8,
    /// Historical assistant reasoning, separate from the final answer in `content`.
    reasoning_content: ?[]const u8 = null,
    /// Legacy attachment prepended to `content` when `parts` is empty.
    media: ?Media = null,
    /// When nonempty, replaces both `content` and legacy `media`.
    parts: []const Part = &.{},
    /// OpenAI-shaped JSON array. `function.arguments` may be an object or JSON string.
    tool_calls: ?[]const u8 = null,
    tool_call_id: ?[]const u8 = null,
};

pub const qwen_image = "<|vision_start|><|image_pad|><|vision_end|>";
pub const qwen_video = "<|vision_start|><|video_pad|><|vision_end|>";
pub const deepseek_image = "<｜deepseek_image｜>";
const json_instruction = "When not calling a tool, output exactly one valid JSON object, without prose or code fences.";
const whitespace = " \t\r\n\x0b\x0c";

/// Returns caller-owned text for a tokenizer that recognizes literal control tokens.
/// The backend expands visual placeholders in place; paths are not rendered.
/// `tools` is an OpenAI-shaped JSON array. JSON object mode adds a prompt instruction;
/// it does not constrain decoding. Assistant content is the final answer, not reasoning.
pub fn format(a: Allocator, family: Family, messages: []const Message, thinking: bool, tools: ?[]const u8, json_object: bool) ![]u8 {
    return formatWithEffort(a, family, messages, thinking, null, tools, json_object);
}

/// One contiguous slice of a rendered chat prompt, tagged with whether the
/// tokenizer may match literal special/control tokens (`allow_special = true`
/// for structural template delimiters and media markers, `false` for user/tool/
/// assistant payloads and tool JSON so literal `<think>` or `<|...>` text is
/// preserved verbatim without injecting control token IDs or rejecting requests).
pub const Segment = struct {
    text: []const u8,
    allow_special: bool,
};

pub const SegmentedPrompt = struct {
    storage: []u8,
    segments: []Segment,

    pub fn deinit(self: SegmentedPrompt, a: Allocator) void {
        a.free(self.segments);
        a.free(self.storage);
    }
};

// Bytes 0xFE and 0xFF are invalid UTF-8 and therefore guaranteed absent from
// every validated payload string and chat template. Used internally to delimit
// allow_special=false spans before splitting into Segments.
const seg_begin: u8 = 0xfe;
const seg_end: u8 = 0xff;

fn writePayload(w: *Writer, text: []const u8, mark_payloads: bool) !void {
    if (text.len == 0) return;
    if (mark_payloads) try w.writeByte(seg_begin);
    try w.writeAll(text);
    if (mark_payloads) try w.writeByte(seg_end);
}

fn splitMarkedSegments(a: Allocator, storage: []u8) !SegmentedPrompt {
    var segs: std.ArrayList(Segment) = .empty;
    errdefer segs.deinit(a);
    var in_payload = false;
    var start: usize = 0;
    for (storage, 0..) |b, i| {
        if (b == seg_begin or b == seg_end) {
            if (i > start) {
                try segs.append(a, .{ .text = storage[start..i], .allow_special = !in_payload });
            }
            in_payload = (b == seg_begin);
            start = i + 1;
        }
    }
    if (start < storage.len) {
        try segs.append(a, .{ .text = storage[start..], .allow_special = !in_payload });
    }
    return .{ .storage = storage, .segments = try segs.toOwnedSlice(a) };
}

/// The effort is a template instruction, not a separate decoding token budget.
/// `thinking` controls whether the template actually opens a reasoning block.
pub fn formatWithEffort(a: Allocator, family: Family, messages: []const Message, thinking: bool, effort: ?ReasoningEffort, tools: ?[]const u8, json_object: bool) ![]u8 {
    return formatInternal(a, family, messages, thinking, effort, tools, json_object, false);
}

/// Segment-wise prompt formatting that allows arbitrary UTF-8 payloads (including
/// code/tool outputs containing literal `<think>`, `<tool_call>`, or `<|...|>`).
/// Structural template delimiters have `allow_special = true`; payloads have `false`.
pub fn formatSegmentsWithEffort(a: Allocator, family: Family, messages: []const Message, thinking: bool, effort: ?ReasoningEffort, tools: ?[]const u8, json_object: bool) !SegmentedPrompt {
    const marked = try formatInternal(a, family, messages, thinking, effort, tools, json_object, true);
    errdefer a.free(marked);
    return splitMarkedSegments(a, marked);
}

fn formatInternal(a: Allocator, family: Family, messages: []const Message, thinking: bool, effort: ?ReasoningEffort, tools: ?[]const u8, json_object: bool, allow_control_in_payload: bool) ![]u8 {
    const thinking_effort = ReasoningEffort.effective(thinking, effort);
    var scratch = std.heap.ArenaAllocator.init(a);
    defer scratch.deinit();
    const tmp = scratch.allocator();
    const media = try collectMedia(tmp, messages);
    if (family == .deepseek_v4) for (media) |attachment| {
        if (attachment == .video) return error.DeepSeekVideoUnsupported;
    };
    for (messages) |message| {
        if (message.tool_calls != null and message.role != .assistant) return error.InvalidToolCalls;
        try validateContent(tmp, family, message, allow_control_in_payload);
        if (message.role == .assistant) {
            if (message.reasoning_content) |reasoning| try validateData(family, reasoning, allow_control_in_payload);
        }
    }
    const definitions = try jsonArray(tmp, tools);
    var output: Writer.Allocating = .init(a);
    defer output.deinit();
    switch (family) {
        .qwen4 => try renderQwen(tmp, &output.writer, messages, thinking_effort, definitions, json_object, allow_control_in_payload),
        .deepseek_v4 => try renderDeepSeek(tmp, &output.writer, messages, thinking_effort, definitions, json_object, allow_control_in_payload),
    }
    return output.toOwnedSlice();
}

/// Collect attachments in rendered placeholder order. The returned slice is
/// caller-owned; attachment sources are borrowed from the messages.
pub fn collectMedia(a: Allocator, messages: []const Message) ![]const Media {
    var collected: [max_media_attachments]Media = undefined;
    var count: usize = 0;
    for (messages) |m| {
        if (m.parts.len == 0) {
            if (m.media) |media| try collectOne(&collected, &count, m.role, media);
        } else {
            for (m.parts) |part| if (part == .media) try collectOne(&collected, &count, m.role, part.media);
        }
    }
    return if (count == 0) &.{} else try a.dupe(Media, collected[0..count]);
}

fn collectOne(collected: *[max_media_attachments]Media, count: *usize, role: Role, media: Media) !void {
    if (role != .user and role != .tool) return error.InvalidMediaRole;
    if (count.* == max_media_attachments) return error.TooManyMediaAttachments;
    switch (media) {
        .image => |path| if (path.len == 0) return error.EmptyMediaPath,
        .video => |frames| {
            if (frames.len == 0) return error.EmptyVideoFrames;
            for (frames) |path| if (path.len == 0) return error.EmptyMediaPath;
        },
    }
    collected[count.*] = media;
    count.* += 1;
}

fn hasMedia(m: Message) bool {
    if (m.parts.len == 0) return m.media != null;
    for (m.parts) |part| if (part == .media) return true;
    return false;
}

fn joinText(a: Allocator, parts: []const Part) ![]const u8 {
    if (parts.len == 1) return parts[0].text;
    var text: std.ArrayList(u8) = .empty;
    for (parts) |part| try text.appendSlice(a, part.text);
    return text.items;
}

fn validateContent(a: Allocator, family: Family, m: Message, utf8_only: bool) !void {
    if (m.parts.len == 0) return validateData(family, m.content, utf8_only);
    var i: usize = 0;
    while (i < m.parts.len) {
        if (m.parts[i] == .media) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < m.parts.len and m.parts[i] == .text) : (i += 1) {}
        // Adjacent text is emitted without separators: reject control tokens
        // that are spelled across more than one text part, too.
        try validateData(family, try joinText(a, m.parts[start..i]), utf8_only);
    }
}

// A flat prompt cannot carry the Qwen Python encoder's `allow_special=false`
// boundaries. Reject explicit control spellings when flat-rendering; segmented
// tokenization validates UTF-8 only and encodes payload segments with allow_special=false.
fn validateData(family: Family, text: []const u8, utf8_only: bool) !void {
    if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
    if (utf8_only) return;
    const controls: []const []const u8 = switch (family) {
        .qwen4 => &.{ "<|", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<tts_" },
        .deepseek_v4 => &.{ "<｜", "</｜", "<think>", "</think>", "<tool_result>", "</tool_result>" },
    };
    for (controls) |control| if (std.mem.indexOf(u8, text, control) != null) return error.ExplicitChatControlToken;
}

fn jsonArray(a: Allocator, text: ?[]const u8) ![]const Value {
    const json = text orelse return &.{};
    const values = try std.json.parseFromSliceLeaky(Value, a, json, .{ .allocate = .alloc_if_needed, .parse_numbers = false });
    return if (values == .array) values.array.items else error.InvalidToolJson;
}

fn member(object: Value, name: []const u8) ?Value {
    return if (object == .object) object.object.get(name) else null;
}

fn string(value: ?Value) ?[]const u8 {
    const v = value orelse return null;
    return if (v == .string) v.string else null;
}

fn functionObject(tool: Value) !Value {
    const function = member(tool, "function") orelse tool;
    if (function != .object) return error.InvalidToolJson;
    return function;
}

fn namePart(name: []const u8) ![]const u8 {
    if (name.len == 0) return error.InvalidToolName;
    for (name) |byte| if (byte <= ' ' or byte == '"' or byte == '\'' or byte == '<' or byte == '>' or byte == '=') return error.InvalidToolName;
    return name;
}

fn toolName(a: Allocator, family: Family, tool: Value, function: Value) ![]const u8 {
    const name = try namePart(string(member(function, "name")) orelse return error.InvalidToolName);
    if (family == .qwen4) return name;
    const namespace = member(tool, "namespace") orelse member(function, "namespace") orelse return name;
    if (namespace == .null) return name;
    const ns = try namePart(string(namespace) orelse string(member(namespace, "name")) orelse return error.InvalidToolName);
    if (std.mem.indexOf(u8, ns, "::") != null) return error.InvalidToolName;
    if (std.mem.indexOf(u8, name, "::")) |i| {
        if (!std.mem.eql(u8, name[0..i], ns) or i + 2 == name.len or std.mem.indexOf(u8, name[i + 2 ..], "::") != null) return error.InvalidToolName;
        return name;
    }
    return std.fmt.allocPrint(a, "{s}::{s}", .{ ns, name });
}

fn validateJson(family: Family, value: Value, depth: usize, utf8_only: bool) error{ InvalidUtf8, ExplicitChatControlToken, ToolJsonTooDeep }!void {
    if (depth > 128) return error.ToolJsonTooDeep;
    switch (value) {
        .string => |text| try validateData(family, text, utf8_only),
        .array => |values| for (values.items) |v| try validateJson(family, v, depth + 1, utf8_only),
        .object => |object| for (object.keys(), object.values()) |k, v| {
            try validateData(family, k, utf8_only);
            try validateJson(family, v, depth + 1, utf8_only);
        },
        else => {},
    }
}

fn writeDefinitions(a: Allocator, w: *Writer, family: Family, tools: []const Value, mark_payloads: bool) !void {
    for (tools) |tool| {
        try validateJson(family, tool, 0, mark_payloads);
        const function = try functionObject(tool);
        const name = try toolName(a, family, tool, function);
        if (mark_payloads) try w.writeByte(seg_begin);
        switch (family) {
            .qwen4 => {
                if (std.mem.eql(u8, string(member(tool, "type")) orelse "", "function") and member(tool, "function") != null) {
                    try std.json.Stringify.value(tool, .{}, w);
                } else {
                    try std.json.Stringify.value(.{ .type = "function", .function = function }, .{}, w);
                }
            },
            .deepseek_v4 => {
                var schema: std.json.ObjectMap = .empty;
                for (function.object.keys(), function.object.values()) |k, v| {
                    if (std.mem.eql(u8, k, "namespace")) continue;
                    try schema.put(a, k, if (std.mem.eql(u8, k, "name")) .{ .string = name } else v);
                }
                const namespace = member(tool, "namespace") orelse member(function, "namespace") orelse .null;
                if (string(member(namespace, "description"))) |prefix| {
                    const description = string(member(function, "description")) orelse "";
                    try schema.put(a, "description", .{ .string = try std.fmt.allocPrint(a, "{s}\n{s}", .{ prefix, description }) });
                }
                try std.json.Stringify.value(Value{ .object = schema }, .{}, w);
            },
        }
        if (mark_payloads) try w.writeByte(seg_end);
        try w.writeByte('\n');
    }
}

fn writeCalls(a: Allocator, w: *Writer, family: Family, calls: []const Value, mark_payloads: bool) !void {
    if (calls.len == 0) return;
    if (family == .deepseek_v4) try w.writeAll("\n\n<｜DSML｜ calls>\n");
    for (calls) |call| {
        const function = try functionObject(call);
        const name = try toolName(a, family, call, function);
        const raw_args = member(function, "arguments") orelse .null;
        const args: Value = if (raw_args == .string and std.mem.trim(u8, raw_args.string, whitespace).len != 0)
            try std.json.parseFromSliceLeaky(Value, a, raw_args.string, .{ .parse_numbers = false })
        else if (raw_args == .string) .null else raw_args;
        if (args != .object and args != .null) return error.InvalidToolArguments;
        try validateJson(family, args, 0, mark_payloads);
        switch (family) {
            .qwen4 => try w.print("<tool_call>\n<function={s}>\n", .{name}),
            .deepseek_v4 => try w.print("<｜DSML｜ invoke name=\"{s}\">\n", .{name}),
        }
        if (args == .object) for (args.object.keys(), args.object.values()) |key, value| {
            _ = try namePart(key);
            switch (family) {
                .qwen4 => try w.print("<parameter={s}>\n", .{key}),
                .deepseek_v4 => try w.print("<｜DSML｜ parameter name=\"{s}\" string=\"{s}\">", .{ key, if (value == .string) "true" else "false" }),
            }
            if (value == .string) {
                try writePayload(w, value.string, mark_payloads);
            } else {
                if (mark_payloads) try w.writeByte(seg_begin);
                try std.json.Stringify.value(value, .{}, w);
                if (mark_payloads) try w.writeByte(seg_end);
            }
            try w.writeAll(if (family == .qwen4) "\n</parameter>\n" else "</｜DSML｜ parameter>\n");
        };
        if (family == .deepseek_v4 and (args == .null or args.object.count() == 0)) try w.writeByte('\n');
        try w.writeAll(if (family == .qwen4) "</function>\n</tool_call>" else "</｜DSML｜ invoke>\n");
    }
    if (family == .deepseek_v4) try w.writeAll("</｜DSML｜ calls>");
}

const OrderedTool = struct { message: Message, position: usize };
fn callPosition(calls: []const Value, id: ?[]const u8) ?usize {
    const target = id orelse return null;
    for (calls, 0..) |call, i| {
        const call_id = string(member(call, "id")) orelse string(member(member(call, "function") orelse .null, "id")) orelse continue;
        if (std.mem.eql(u8, call_id, target)) return i;
    }
    return null;
}

fn byPosition(_: void, a: OrderedTool, b: OrderedTool) bool {
    return a.position < b.position;
}

const qwen_tools_intro = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const qwen_tools_suffix = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

fn writeContent(w: *Writer, family: Family, m: Message, mark_payloads: bool) !void {
    if (m.parts.len != 0) {
        for (m.parts) |part| switch (part) {
            .text => |text| try writePayload(w, text, mark_payloads),
            .media => |media| try w.writeAll(mediaMarker(family, media)),
        };
    } else {
        if (m.media) |media| {
            try w.writeAll(mediaMarker(family, media));
            if (family == .deepseek_v4 and m.content.len != 0) try w.writeAll("\n\n");
        }
        try writePayload(w, m.content, mark_payloads);
    }
}

fn mediaMarker(family: Family, media: Media) []const u8 {
    return switch (family) {
        .qwen4 => if (media == .image) qwen_image else qwen_video,
        .deepseek_v4 => deepseek_image,
    };
}

fn renderQwen(a: Allocator, w: *Writer, messages: []const Message, effort: ReasoningEffort, tools: []const Value, json_object: bool, mark_payloads: bool) !void {
    const thinking = effort != .none;
    try w.print("<|im_start|>system\nReasoning effort is set to {s}.", .{effort.qwenEffort()});
    if (tools.len != 0) {
        try w.writeAll(qwen_tools_intro);
        try writeDefinitions(a, w, .qwen4, tools, mark_payloads);
        try w.writeAll(qwen_tools_suffix);
    }
    if (json_object) {
        try w.writeAll("\n\n");
        try w.writeAll(json_instruction);
    }
    try w.writeAll("<|im_end|>\n");

    var calls: []const Value = &.{};
    var i: usize = 0;
    while (i < messages.len) {
        const m = messages[i];
        if (m.role == .tool) {
            const start = i;
            while (i < messages.len and messages[i].role == .tool) : (i += 1) {}
            const run = messages[start..i];
            const ordered = try a.alloc(OrderedTool, run.len);
            var resolved = true;
            for (run, ordered) |tool, *entry| {
                const position = callPosition(calls, tool.tool_call_id);
                // Keep media-bearing runs in request order to match collectMedia.
                if (position == null or hasMedia(tool)) resolved = false;
                entry.* = .{ .message = tool, .position = position orelse 0 };
            }
            if (resolved) std.mem.sort(OrderedTool, ordered, {}, byPosition);
            for (ordered) |tool| {
                try w.writeAll("<|im_start|>tool\n");
                try writeContent(w, .qwen4, tool.message, mark_payloads);
                try w.writeAll("\n<|im_end|>\n");
            }
            continue;
        }
        i += 1;
        try w.print("<|im_start|>{s}\n", .{if (m.role == .developer) "system" else @tagName(m.role)});
        if (m.role == .assistant) {
            try w.writeAll("<think>");
            try writePayload(w, std.mem.trim(u8, m.reasoning_content orelse "", whitespace), mark_payloads);
            try w.writeAll("</think>");
            const text = if (m.parts.len != 0) try joinText(a, m.parts) else m.content;
            try writePayload(w, std.mem.trim(u8, text, whitespace), mark_payloads);
            calls = try jsonArray(a, m.tool_calls);
            try writeCalls(a, w, .qwen4, calls, mark_payloads);
        } else try writeContent(w, .qwen4, m, mark_payloads);
        try w.writeAll("<|im_end|>\n");
    }
    try w.writeAll(if (thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>");
}

const ds_tools_intro =
    "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n" ++
    "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n" ++
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n" ++
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n" ++
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n" ++
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
const ds_tools_suffix = "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

fn isSystem(m: Message) bool {
    return m.role == .system or m.role == .developer;
}

fn writeDsSystemRules(a: Allocator, w: *Writer, tools: []const Value, json_object: bool, mark_payloads: bool) !void {
    if (tools.len != 0) {
        try w.writeAll(ds_tools_intro);
        try writeDefinitions(a, w, .deepseek_v4, tools, mark_payloads);
        try w.writeAll(ds_tools_suffix);
    }
    if (json_object) {
        try w.writeAll("\n\n");
        try w.writeAll(json_instruction);
    }
}

fn nextAssistant(messages: []const Message, i: usize) bool {
    return i == messages.len or messages[i].role == .assistant;
}

fn renderDeepSeek(a: Allocator, w: *Writer, messages: []const Message, effort: ReasoningEffort, tools: []const Value, json_object: bool, mark_payloads: bool) !void {
    const thinking = effort != .none;
    try w.writeAll("<｜begin▁of▁sentence｜>");
    const leading_system = messages.len != 0 and isSystem(messages[0]);
    const synthetic_system = !leading_system and (tools.len != 0 or json_object);
    if (thinking or leading_system or synthetic_system) try w.writeAll("<｜System｜>");
    if (thinking) try w.print("Reasoning Effort: {d} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", .{effort.flashScore()});
    if (synthetic_system) try writeDsSystemRules(a, w, tools, json_object, mark_payloads);

    // For turns without supplied reasoning, retain the native template's tag transitions.
    var last_user: usize = 0;
    for (messages, 0..) |m, i| if (m.role == .user or (i > 0 and isSystem(m))) {
        last_user = i;
    };
    const keep_thinking = tools.len != 0;
    var opened_thinking = false;
    var calls: []const Value = &.{};
    var i: usize = 0;
    while (i < messages.len) {
        const m = messages[i];
        const transition_allowed = !isSystem(m) or i != 0;
        var turn_end = i;
        switch (m.role) {
            .system, .developer => {
                if (i > 0) try w.writeAll("<｜System｜>");
                try writeContent(w, .deepseek_v4, m, mark_payloads);
                if (i == 0) try writeDsSystemRules(a, w, tools, json_object, mark_payloads);
                i += 1;
            },
            .user, .tool => {
                const start = i;
                while (i < messages.len and (messages[i].role == .user or messages[i].role == .tool)) : (i += 1) {}
                turn_end = i - 1;
                const run = messages[start..i];
                try w.writeAll("<｜User｜>");
                var ordered: std.ArrayList(OrderedTool) = .empty;
                var sort_tools = true;
                for (run) |item| if (item.role == .tool) {
                    if (hasMedia(item)) sort_tools = false;
                    try ordered.append(a, .{ .message = item, .position = callPosition(calls, item.tool_call_id) orelse 0 });
                };
                if (sort_tools) std.mem.sort(OrderedTool, ordered.items, {}, byPosition);
                var tool_index: usize = 0;
                for (run, 0..) |item, j| {
                    if (j != 0) try w.writeAll("\n\n");
                    if (item.role == .tool) {
                        try w.writeAll("<tool_result>");
                        try writeContent(w, .deepseek_v4, ordered.items[tool_index].message, mark_payloads);
                        try w.writeAll("</tool_result>");
                        tool_index += 1;
                    } else try writeContent(w, .deepseek_v4, item, mark_payloads);
                }
            },
            .assistant => {
                if (m.reasoning_content) |reasoning| {
                    if (!opened_thinking) try w.writeAll("<think>");
                    try writePayload(w, std.mem.trim(u8, reasoning, whitespace), mark_payloads);
                }
                if (opened_thinking or m.reasoning_content != null) try w.writeAll("</think>");
                opened_thinking = false;
                try writeContent(w, .deepseek_v4, m, mark_payloads);
                const new_calls = try jsonArray(a, m.tool_calls);
                if (new_calls.len != 0) calls = new_calls;
                try writeCalls(a, w, .deepseek_v4, new_calls, mark_payloads);
                try w.writeAll("<｜end▁of▁sentence｜>");
                i += 1;
                continue;
            },
        }
        if (transition_allowed and nextAssistant(messages, i)) {
            opened_thinking = (i < messages.len and messages[i].reasoning_content != null) or
                (thinking and (keep_thinking or turn_end >= last_user));
            try w.writeAll(if (opened_thinking) "<｜Assistant｜><think>" else "<｜Assistant｜></think>");
        }
    }
}

test "Qwen4 checkpoint template: roles, tight think tags and media in turn" {
    const t = std.testing;
    const messages = [_]Message{
        .{ .role = .developer, .content = "Be concise." },
        .{ .role = .user, .content = "Describe this.", .media = .{ .image = "never-leak.jpg" } },
        .{ .role = .assistant, .content = "  A fox.\n" },
        .{ .role = .user, .content = "What color?" },
    };
    const off = try format(t.allocator, .qwen4, &messages, false, null, false);
    defer t.allocator.free(off);
    try t.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
            "<|im_start|>system\nBe concise.<|im_end|>\n" ++
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this.<|im_end|>\n" ++
            "<|im_start|>assistant\n<think></think>A fox.<|im_end|>\n" ++
            "<|im_start|>user\nWhat color?<|im_end|>\n<|im_start|>assistant\n<think></think>",
        off,
    );
    const on = try format(t.allocator, .qwen4, &.{.{ .role = .user, .content = "", .media = .{ .video = &.{ "1.jpg", "2.jpg" } } }}, true, null, false);
    defer t.allocator.free(on);
    try t.expectEqualStrings("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n" ++ qwen_video ++ "<|im_end|>\n<|im_start|>assistant\n<think>", on);
}

test "Qwen4 maps efforts to native hints and generation prefixes" {
    const t = std.testing;
    const cases = [_]struct { thinking: bool, effort: ?ReasoningEffort, hint: []const u8 }{
        .{ .thinking = true, .effort = null, .hint = "high" },
        .{ .thinking = true, .effort = .xhigh, .hint = "xhigh" },
        .{ .thinking = true, .effort = .high, .hint = "high" },
        .{ .thinking = true, .effort = .medium, .hint = "high" },
        .{ .thinking = true, .effort = .low, .hint = "low" },
        .{ .thinking = true, .effort = .minimal, .hint = "low" },
        .{ .thinking = true, .effort = .none, .hint = "high" },
        .{ .thinking = false, .effort = .none, .hint = "off" },
        .{ .thinking = false, .effort = .xhigh, .hint = "off" },
        .{ .thinking = false, .effort = null, .hint = "off" },
    };
    for (cases) |case| {
        const prompt = try formatWithEffort(t.allocator, .qwen4, &.{}, case.thinking, case.effort, null, false);
        defer t.allocator.free(prompt);
        const expected = try std.fmt.allocPrint(t.allocator, "<|im_start|>system\nReasoning effort is set to {s}.<|im_end|>\n<|im_start|>assistant\n<think>{s}", .{
            case.hint, if (std.mem.eql(u8, case.hint, "off")) "</think>" else "",
        });
        defer t.allocator.free(expected);
        try t.expectEqualStrings(expected, prompt);
    }
}

test "Qwen4 history places trimmed reasoning before final text and calls" {
    const t = std.testing;
    const messages = [_]Message{
        .{ .role = .assistant, .content = " \tanswer\n", .reasoning_content = " \t\r\nplan 🦊\nstep two\x0b\x0c " },
        .{ .role = .assistant, .content = "", .reasoning_content = "find it", .tool_calls = "[{\"function\":{\"name\":\"lookup\"}}]" },
        .{ .role = .assistant, .content = "empty", .reasoning_content = " \r\n " },
        .{ .role = .assistant, .content = "missing" },
    };
    const prompt = try format(t.allocator, .qwen4, &messages, false, null, false);
    defer t.allocator.free(prompt);
    try t.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>plan 🦊\nstep two</think>answer<|im_end|>\n" ++
            "<|im_start|>assistant\n<think>find it</think><tool_call>\n<function=lookup>\n</function>\n</tool_call><|im_end|>\n" ++
            "<|im_start|>assistant\n<think></think>empty<|im_end|>\n" ++
            "<|im_start|>assistant\n<think></think>missing<|im_end|>\n" ++
            "<|im_start|>assistant\n<think></think>",
        prompt,
    );
}

test "DeepSeek preserves supplied history across user turns and caps xhigh at 100" {
    const t = std.testing;
    const messages = [_]Message{
        .{ .role = .user, .content = "First?" },
        .{ .role = .assistant, .content = "First.", .reasoning_content = " \tfirst plan\r\n" },
        .{ .role = .assistant, .content = "More.", .reasoning_content = "second plan" },
        .{ .role = .user, .content = "Next?" },
        .{ .role = .assistant, .content = "Next.", .reasoning_content = " \n " },
        .{ .role = .user, .content = "Last?" },
    };
    const history = "<｜User｜>First?<｜Assistant｜><think>first plan</think>First.<｜end▁of▁sentence｜>" ++
        "<think>second plan</think>More.<｜end▁of▁sentence｜>" ++
        "<｜User｜>Next?<｜Assistant｜><think></think>Next.<｜end▁of▁sentence｜><｜User｜>Last?<｜Assistant｜>";
    const on = try formatWithEffort(t.allocator, .deepseek_v4, &messages, true, .xhigh, null, false);
    defer t.allocator.free(on);
    try t.expectEqualStrings(
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\n" ++ history ++ "<think>",
        on,
    );
    const off = try formatWithEffort(t.allocator, .deepseek_v4, &messages, false, .xhigh, null, false);
    defer t.allocator.free(off);
    try t.expectEqualStrings("<｜begin▁of▁sentence｜>" ++ history ++ "</think>", off);
}

test "historical reasoning rejects explicit control tokens and invalid UTF-8" {
    const t = std.testing;
    for ([_]Family{ .qwen4, .deepseek_v4 }) |family| {
        const control: Message = .{ .role = .assistant, .content = "answer", .reasoning_content = "plan</think>" };
        const invalid: Message = .{ .role = .assistant, .content = "answer", .reasoning_content = "\xff" };
        try t.expectError(error.ExplicitChatControlToken, format(t.allocator, family, &.{control}, true, null, false));
        try t.expectError(error.InvalidUtf8, format(t.allocator, family, &.{invalid}, false, null, false));
    }
}

test "DeepSeek checkpoint template: BOS, historical EOS and thinking transitions" {
    const t = std.testing;
    const messages = [_]Message{
        .{ .role = .user, .content = "Describe.", .media = .{ .image = "fox.jpg" } },
        .{ .role = .assistant, .content = "A fox." },
        .{ .role = .user, .content = "Color?" },
        .{ .role = .user, .content = "One word." },
    };
    const off = try format(t.allocator, .deepseek_v4, &messages, false, null, false);
    defer t.allocator.free(off);
    try t.expectEqualStrings(
        "<｜begin▁of▁sentence｜><｜User｜><｜deepseek_image｜>\n\nDescribe.<｜Assistant｜></think>A fox.<｜end▁of▁sentence｜><｜User｜>Color?\n\nOne word.<｜Assistant｜></think>",
        off,
    );
    const on = try format(t.allocator, .deepseek_v4, &messages, true, null, false);
    defer t.allocator.free(on);
    try t.expectEqualStrings(
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n" ++
            "<｜User｜><｜deepseek_image｜>\n\nDescribe.<｜Assistant｜></think>A fox.<｜end▁of▁sentence｜><｜User｜>Color?\n\nOne word.<｜Assistant｜><think>",
        on,
    );
}

test "native tool blocks, string arguments, tool-result ordering and JSON hint" {
    const t = std.testing;
    const messages = [_]Message{
        .{ .role = .user, .content = "Weather?" },
        .{ .role = .assistant, .content = "", .reasoning_content = " \ncheck weather\t", .tool_calls =
        \\[ {"id":"first","function":{"name":"weather","arguments":"{\"location\":\"Rome\",\"days\":3}"}},
        \\  {"id":"second","function":{"name":"weather","arguments":{}}} ]
        },
        .{ .role = .tool, .tool_call_id = "second", .content = "rain" },
        .{ .role = .tool, .tool_call_id = "first", .content = "sun" },
    };
    const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"weather\"}}]";
    const qwen = try format(t.allocator, .qwen4, &messages, false, tools, true);
    defer t.allocator.free(qwen);
    try t.expect(std.mem.indexOf(u8, qwen, "<tools>\n{\"type\":\"function\"") != null);
    try t.expect(std.mem.indexOf(u8, qwen, json_instruction) != null);
    try t.expect(std.mem.indexOf(u8, qwen, "<function=weather>\n<parameter=location>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>") != null);
    try t.expect(std.mem.indexOf(u8, qwen, "<|im_start|>tool\nsun\n<|im_end|>\n<|im_start|>tool\nrain") != null);
    const ds = try format(t.allocator, .deepseek_v4, &messages, true, tools, true);
    defer t.allocator.free(ds);
    try t.expect(std.mem.indexOf(u8, ds, "Available Tool Schemas\n\n{\"name\":\"weather\"}") != null);
    try t.expect(std.mem.indexOf(u8, ds, "<｜Assistant｜><think>check weather</think>\n\n<｜DSML｜ calls>") != null);
    try t.expect(std.mem.indexOf(u8, ds, "<｜DSML｜ parameter name=\"location\" string=\"true\">Rome</｜DSML｜ parameter>") != null);
    try t.expect(std.mem.indexOf(u8, ds, "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>") != null);
    try t.expect(std.mem.endsWith(u8, ds, "<｜User｜><tool_result>sun</tool_result>\n\n<tool_result>rain</tool_result><｜Assistant｜><think>"));
}

test "reject explicit control tokens and DeepSeek video" {
    const t = std.testing;
    const image: Message = .{ .role = .user, .content = "hello", .media = .{ .image = "x.jpg" } };
    const video: Message = .{ .role = .user, .content = "hello", .media = .{ .video = &.{"x.jpg"} } };
    try t.expectError(error.DeepSeekVideoUnsupported, format(t.allocator, .deepseek_v4, &.{video}, false, null, false));
    try t.expectError(error.ExplicitChatControlToken, format(t.allocator, .qwen4, &.{.{ .role = .user, .content = qwen_image }}, false, null, false));
    try t.expectError(error.ExplicitChatControlToken, format(t.allocator, .deepseek_v4, &.{.{ .role = .user, .content = deepseek_image }}, false, null, false));
    try t.expectError(error.ExplicitChatControlToken, format(t.allocator, .qwen4, &.{image}, false, "[{\"name\":\"f\",\"description\":\"\\u003c|image_pad|>\"}]", false));
    const split: Message = .{ .role = .tool, .content = "", .parts = &.{ .{ .text = "<thi" }, .{ .text = "nk>" } } };
    for ([_]Family{ .qwen4, .deepseek_v4 }) |family|
        try t.expectError(error.ExplicitChatControlToken, format(t.allocator, family, &.{split}, false, null, false));
}

test "ordered parts supersede legacy fields and collect user and tool media in prompt order" {
    const t = std.testing;
    const messages: []const Message = &.{
        .{ .role = .user, .content = "<|ignored", .media = .{ .image = "" }, .parts = &.{
            .{ .text = "before" },
            .{ .media = .{ .image = "one.jpg" } },
            .{ .text = "between" },
            .{ .media = .{ .video = &.{ "two.jpg", "three.jpg" } } },
            .{ .text = "after" },
        } },
        .{ .role = .tool, .content = "result", .media = .{ .image = "four.jpg" } },
    };
    const media = try collectMedia(t.allocator, messages);
    defer t.allocator.free(media);
    try t.expectEqual(@as(usize, 3), media.len);
    try t.expectEqualStrings("one.jpg", media[0].image);
    try t.expectEqualStrings("two.jpg", media[1].video[0]);
    try t.expectEqualStrings("three.jpg", media[1].video[1]);
    try t.expectEqualStrings("four.jpg", media[2].image);
    const actual = try format(t.allocator, .qwen4, messages, false, null, false);
    defer t.allocator.free(actual);
    try t.expect(std.mem.endsWith(u8, actual, "<|im_start|>user\nbefore" ++ qwen_image ++ "between" ++ qwen_video ++ "after<|im_end|>\n" ++
        "<|im_start|>tool\n" ++ qwen_image ++ "result\n<|im_end|>\n<|im_start|>assistant\n<think></think>"));
}

test "DeepSeek renders an ordered single image inside user content or a tool result" {
    const t = std.testing;
    const parts: []const Part = &.{ .{ .text = "before" }, .{ .media = .{ .image = "gone.jpg" } }, .{ .text = "after" } };
    const user = try format(t.allocator, .deepseek_v4, &.{.{ .role = .user, .content = "", .parts = parts }}, false, null, false);
    defer t.allocator.free(user);
    try t.expectEqualStrings("<｜begin▁of▁sentence｜><｜User｜>before" ++ deepseek_image ++ "after<｜Assistant｜></think>", user);
    const tool = try format(t.allocator, .deepseek_v4, &.{.{ .role = .tool, .content = "", .parts = parts }}, false, null, false);
    defer t.allocator.free(tool);
    try t.expectEqualStrings("<｜begin▁of▁sentence｜><｜User｜><tool_result>before" ++ deepseek_image ++ "after</tool_result><｜Assistant｜></think>", tool);
}

test "collectMedia enforces 32 attachments across roles and validates sources" {
    const t = std.testing;
    const image: Part = .{ .media = .{ .image = "photo.jpg" } };
    const parts: [max_media_attachments]Part = @splat(image);
    const messages = [_]Message{
        .{ .role = .user, .content = "", .parts = parts[0..16] },
        .{ .role = .tool, .content = "", .parts = parts[16..] },
        .{ .role = .user, .content = "", .media = image.media },
    };
    const media = try collectMedia(t.allocator, messages[0..2]);
    defer t.allocator.free(media);
    try t.expectEqual(max_media_attachments, media.len);
    try t.expectError(error.TooManyMediaAttachments, collectMedia(t.allocator, &messages));
    try t.expectError(error.TooManyMediaAttachments, format(t.allocator, .qwen4, &messages, false, null, false));
    for ([_]Role{ .system, .developer, .assistant }) |role| {
        try t.expectError(error.InvalidMediaRole, collectMedia(t.allocator, &.{.{ .role = role, .content = "", .parts = &.{image} }}));
        try t.expectError(error.InvalidMediaRole, collectMedia(t.allocator, &.{.{ .role = role, .content = "", .media = image.media }}));
    }
    try t.expectError(error.EmptyVideoFrames, collectMedia(t.allocator, &.{.{ .role = .user, .content = "", .media = .{ .video = &.{} } }}));
    try t.expectError(error.EmptyMediaPath, collectMedia(t.allocator, &.{.{ .role = .tool, .content = "", .media = .{ .video = &.{""} } }}));
}

test "formatSegmentsWithEffort isolates literal control tokens in tool/user payloads as allow_special=false" {
    const t = std.testing;
    const msgs = [_]Message{
        .{ .role = .user, .content = "run --help" },
        .{ .role = .tool, .content = "--think-budget N  Max reasoning tokens inside <think>...</think> and <|im_end|>" },
    };
    const segs = try formatSegmentsWithEffort(t.allocator, .qwen4, &msgs, false, null, null, false);
    defer segs.deinit(t.allocator);

    var found_payload = false;
    var found_structural = false;
    for (segs.segments) |seg| {
        if (!seg.allow_special and std.mem.indexOf(u8, seg.text, "<think>...</think>") != null) {
            found_payload = true;
        }
        if (seg.allow_special and std.mem.indexOf(u8, seg.text, "<|im_start|>tool") != null) {
            found_structural = true;
        }
    }
    try t.expect(found_payload);
    try t.expect(found_structural);
}
