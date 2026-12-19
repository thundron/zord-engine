//! Identify the model family without assuming a specific checkpoint layout.
const std = @import("std");
const deepseek = @import("deepseek_config.zig");

pub const Family = enum { qwen4_moe, deepseek_v4 };
pub const Info = struct { family: Family, profile: deepseek.Profile };

pub fn identify(a: std.mem.Allocator, json: []const u8) !Info {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{ .parse_numbers = false });
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidModelConfig;
    const root = parsed.value.object;
    const outer = try familyOf(root);
    const inner = if (root.get("text_config")) |text| blk: {
        if (text != .object) return error.InvalidModelConfig;
        break :blk try familyOf(text.object);
    } else null;
    if (outer != null and inner != null and outer.? != inner.?) return error.ConflictingModelTypes;
    const profile = try deepseek.profileFromValue(parsed.value);
    const explicit = outer orelse inner;
    if (explicit == .qwen4_moe and profile != .other) return error.ConflictingModelTypes;
    // Legacy standalone configs did not require model_type; a characteristic
    // MLA export or a recognized architecture can still identify DeepSeek.
    const family = explicit orelse (if (profile != .other) Family.deepseek_v4 else Family.qwen4_moe);
    return .{ .family = family, .profile = profile };
}

fn familyOf(object: std.json.ObjectMap) !?Family {
    const value = object.get("model_type") orelse return null;
    if (value != .string) return error.InvalidModelConfig;
    const tag = value.string;
    const eql = std.mem.eql;
    if (eql(u8, tag, "qwen4_moe") or eql(u8, tag, "qwen4_moe_text")) return .qwen4_moe;
    if (eql(u8, tag, "deepseek_v4") or eql(u8, tag, "deepseek_v41") or eql(u8, tag, "deepseek_v41_text")) return .deepseek_v4;
    return error.UnsupportedModelType;
}

test "family tags distinguish Qwen4 and both Flash config names" {
    const t = std.testing;
    const check = struct {
        fn call(json: []const u8, want: Family) !void {
            try t.expectEqual(want, (try identify(t.allocator, json)).family);
        }
    }.call;
    try check("{}", .qwen4_moe);
    try check("{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}", .qwen4_moe);
    try check("{\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}", .qwen4_moe);
    try check("{\"model_type\":\"deepseek_v4\"}", .deepseek_v4);
    try check("{\"model_type\":\"deepseek_v41\",\"text_config\":{\"model_type\":\"deepseek_v41_text\"}}", .deepseek_v4);
    try check("{\"architectures\":[\"DeepseekV41ForCausalLM\"]}", .deepseek_v4);
}

test "malformed, unsupported, or ambiguous family tags do not fall back" {
    const t = std.testing;
    try t.expectError(error.InvalidModelConfig, identify(t.allocator, "[]"));
    try t.expectError(error.InvalidModelConfig, identify(t.allocator, "{\"text_config\":[]}"));
    try t.expectError(error.InvalidModelConfig, identify(t.allocator, "{\"model_type\":null}"));
    try t.expectError(error.UnsupportedModelType, identify(t.allocator, "{\"model_type\":\"other\"}"));
    try t.expectError(error.ConflictingModelTypes, identify(t.allocator, "{\"model_type\":\"qwen4_moe\",\"text_config\":{\"model_type\":\"deepseek_v4\"}}"));
}
