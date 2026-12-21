//! Persistent settings shared by `serve` and `chat`. The caller supplies an
//! arena for the path, file contents, and parsed JSON; environment values are
//! borrowed from the process environment map.
const std = @import("std");
const backend = @import("inference_backend.zig");
const sampling = @import("sampling.zig");
const qwen4_config = @import("qwen4_config.zig");
const tui_monitor = @import("tui_monitor.zig");
const Allocator = std.mem.Allocator;
const Env = std.process.Environ.Map;
const Writer = std.Io.Writer;
const max_file_bytes = 64 * 1024;

pub const Settings = struct {
    model: ?[]const u8 = null,
    tokenizer: ?[]const u8 = null,
    hple: ?[]const u8 = null,
    backend: ?backend.Device = null,
    host: ?[]const u8 = null,
    port: ?u16 = null,
    max_context: ?usize = null,
    max_batch_size: ?usize = null,
    lm_head_bits: ?u8 = null,
    kv_bits: ?u8 = null,
    speculative: ?backend.Speculation = null,
    vision: ?bool = null,
    think_loop_breaker: ?bool = null,
    prefill_chunk: ?usize = null,
    quiet: ?bool = null,
    log_format: ?tui_monitor.LogFormat = null,
    workers: ?usize = null,
    max_queue_depth: ?usize = null,
    prefix_cache_size: ?usize = null,
    prefix_cache_mb: ?usize = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    frequency_penalty: ?f32 = null,
    repetition_penalty: ?f32 = null,

    pub fn samplingOverrides(settings: Settings) sampling.Overrides {
        var overrides: sampling.Overrides = .{};
        inline for (@typeInfo(sampling.Overrides).@"struct".field_names) |name| {
            @field(overrides, name) = @field(settings, name);
        }
        return overrides;
    }

    pub fn overlay(lower: Settings, higher: Settings) Settings {
        var merged = lower;
        inline for (@typeInfo(Settings).@"struct".field_names) |name| {
            if (@field(higher, name)) |value| @field(merged, name) = value;
        }
        return merged;
    }

    pub fn setText(self: *Settings, comptime field: Field, text: []const u8) error{InvalidSetting}!void {
        const T = ValueType(field);
        if (@typeInfo(T) == .float) {
            const n = std.fmt.parseFloat(f64, text) catch return error.InvalidSetting;
            return self.setNumber(field, n);
        }
        const value: T = switch (@typeInfo(T)) {
            .pointer => text,
            .int => std.fmt.parseInt(T, text, 10) catch return error.InvalidSetting,
            .@"enum" => std.meta.stringToEnum(T, text) orelse return error.InvalidSetting,
            .bool => blk: {
                if (std.ascii.eqlIgnoreCase(text, "true") or std.mem.eql(u8, text, "1")) break :blk true;
                if (std.ascii.eqlIgnoreCase(text, "false") or std.mem.eql(u8, text, "0")) break :blk false;
                return error.InvalidSetting;
            },
            else => unreachable,
        };
        try self.set(field, value);
    }

    fn setJson(self: *Settings, comptime field: Field, json: std.json.Value) error{InvalidSetting}!void {
        const T = ValueType(field);
        // Unlike the standard typed parser, do not accept quoted numbers,
        // integer-valued floats, or null in place of a setting.
        switch (@typeInfo(T)) {
            .int => try self.set(field, switch (json) {
                .integer => |value| std.math.cast(T, value) orelse return error.InvalidSetting,
                else => return error.InvalidSetting,
            }),
            .float => try self.setNumber(field, switch (json) {
                .integer => |value| @floatFromInt(value),
                .float => |value| value,
                else => return error.InvalidSetting,
            }),
            .bool => try self.set(field, switch (json) {
                .bool => |value| value,
                else => return error.InvalidSetting,
            }),
            .pointer, .@"enum" => try self.setText(field, switch (json) {
                .string => |value| value,
                else => return error.InvalidSetting,
            }),
            else => unreachable,
        }
    }

    fn setNumber(self: *Settings, comptime field: Field, value: f64) error{InvalidSetting}!void {
        if (!@field(sampling.float_ranges, @tagName(field)).contains(value)) return error.InvalidSetting;
        @field(self, @tagName(field)) = @floatCast(value);
    }

    fn set(self: *Settings, comptime field: Field, value: ValueType(field)) error{InvalidSetting}!void {
        const valid = switch (field) {
            .model, .tokenizer, .hple, .host => value.len != 0 and std.mem.findScalar(u8, value, 0) == null,
            .max_context => value >= 2 and value <= qwen4_config.max_context,
            .max_batch_size => value >= 1 and value <= 16,
            .lm_head_bits => value == 6 or value == 8 or value == 16,
            .kv_bits => value == 4 or value == 8 or value == 16,
            .prefill_chunk => value >= 1 and value <= 256,
            .workers => value >= 1 and value <= 128,
            .max_queue_depth => value <= 4096,
            .prefix_cache_size => value <= 64,
            .prefix_cache_mb => value >= backend.min_prefix_cache_mb and value <= backend.max_prefix_cache_mb,
            .port, .backend, .speculative, .vision, .think_loop_breaker, .quiet, .log_format, .top_k => true, // top_k is bounded by the loaded vocabulary.
            .temperature, .top_p, .min_p, .presence_penalty, .frequency_penalty, .repetition_penalty => unreachable,
        };
        if (!valid) return error.InvalidSetting;
        @field(self, @tagName(field)) = value;
    }
};

pub const Field = std.meta.FieldEnum(Settings);

fn ValueType(comptime field: Field) type {
    return @typeInfo(@FieldType(Settings, @tagName(field))).optional.child;
}

pub const File = struct {
    path: ?[]const u8 = null,
    settings: Settings = .{},
};

fn filePath(a: Allocator, env: *const Env) !?[]const u8 {
    if (env.get("XDG_CONFIG_HOME")) |xdg| {
        if (std.fs.path.isAbsolute(xdg)) return try std.fs.path.join(a, &.{ xdg, "zord-engine", "config.json" });
    }
    const home = env.get("HOME") orelse return null;
    if (home.len == 0) return null;
    return try std.fs.path.join(a, &.{ home, ".config", "zord-engine", "config.json" });
}

pub fn loadFile(io: std.Io, a: Allocator, env: *const Env, diag: *Writer) !File {
    const path = (try filePath(a, env)) orelse return .{};
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(max_file_bytes)) catch |err| switch (err) {
        error.FileNotFound => return .{},
        else => {
            diag.print("zord-engine: cannot read config '{s}': {s}\n", .{ path, @errorName(err) }) catch {};
            return err;
        },
    };
    const json = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch |err| {
        diag.print("zord-engine: invalid config '{s}': {s}\n", .{ path, @errorName(err) }) catch {};
        return err;
    };
    if (json != .object) {
        diag.print("zord-engine: invalid config '{s}': expected a JSON object\n", .{path}) catch {};
        return error.InvalidUserConfig;
    }
    var result: File = .{ .path = path };
    var it = json.object.iterator();
    while (it.next()) |entry| {
        const key = entry.key_ptr.*;
        const field = std.meta.stringToEnum(Field, key) orelse {
            diag.print("zord-engine: invalid config '{s}': unknown setting '{s}'\n", .{ path, key }) catch {};
            return error.InvalidUserConfig;
        };
        switch (field) {
            inline else => |f| result.settings.setJson(f, entry.value_ptr.*) catch {
                diag.print("zord-engine: invalid config '{s}': invalid value for '{s}'\n", .{ path, key }) catch {};
                return error.InvalidUserConfig;
            },
        }
    }
    return result;
}

fn envName(comptime field: Field) ?[]const u8 {
    return switch (field) {
        .model => "ZORD_MODEL",
        .tokenizer => "ZORD_TOKENIZER",
        .hple => "ZORD_HPLE",
        .backend => "ZORD_BACKEND",
        .host => "ZORD_HOST",
        .port => "ZORD_PORT",
        .max_context => "ZORD_MAX_CONTEXT",
        .max_batch_size => "ZORD_MAX_BATCH_SIZE",
        .lm_head_bits => "ZORD_LM_HEAD_BITS",
        .kv_bits => "ZORD_KV_BITS",
        .speculative => "ZORD_SPECULATIVE",
        .vision => "ZORD_VISION",
        .think_loop_breaker => "ZORD_THINK_LOOP_BREAKER",
        .prefill_chunk => "ZORD_PREFILL_CHUNK",
        .quiet => "ZORD_QUIET",
        .log_format => "ZORD_LOG_FORMAT",
        .prefix_cache_mb => "ZORD_PREFIX_CACHE_MB",
        .temperature => "ZORD_TEMPERATURE",
        .top_p => "ZORD_TOP_P",
        .top_k => "ZORD_TOP_K",
        .min_p => "ZORD_MIN_P",
        .presence_penalty => "ZORD_PRESENCE_PENALTY",
        .frequency_penalty => "ZORD_FREQUENCY_PENALTY",
        .repetition_penalty => "ZORD_REPETITION_PENALTY",
        .workers, .max_queue_depth, .prefix_cache_size => null,
    };
}

pub fn loadEnv(env: *const Env, cli: Settings, serving: bool, synthetic: bool, diag: *Writer) !struct { settings: Settings, used: bool } {
    var settings: Settings = .{};
    var used = false;
    inline for (@typeInfo(Field).@"enum".field_names) |name| {
        const field = @field(Field, name);
        if (comptime envName(field)) |key| {
            const applies = switch (field) {
                .model, .tokenizer, .hple => !synthetic,
                .host, .port, .max_batch_size, .quiet => serving,
                else => true,
            };
            if (applies and @field(cli, name) == null) {
                if (env.get(key)) |text| {
                    settings.setText(field, text) catch {
                        diag.print("zord-engine: invalid environment setting {s}\n", .{key}) catch {};
                        return error.InvalidEnvironmentSetting;
                    };
                    used = true;
                }
            }
        }
    }
    return .{ .settings = settings, .used = used };
}

test "server config uses absolute XDG, otherwise HOME, and ignores a missing file" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: Env = .init(t.allocator);
    defer env.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const home = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    var diag: Writer = .failing;

    try t.expectEqual(null, (try loadFile(t.io, a, &env, &diag)).path);
    try env.put("HOME", home);
    try env.put("XDG_CONFIG_HOME", "relative-xdg");
    try t.expectEqual(null, (try loadFile(t.io, a, &env, &diag)).path);
    try tmp.dir.createDirPath(t.io, ".config/zord-engine");
    try tmp.dir.writeFile(t.io, .{ .sub_path = ".config/zord-engine/config.json", .data = "{\"port\":7777}" });
    const fallback = try loadFile(t.io, a, &env, &diag);
    try t.expectEqualStrings(try std.fs.path.join(a, &.{ home, ".config", "zord-engine", "config.json" }), fallback.path.?);
    try t.expectEqual(@as(?u16, 7777), fallback.settings.port);
    try env.put("XDG_CONFIG_HOME", "");
    try t.expectEqualStrings(fallback.path.?, (try loadFile(t.io, a, &env, &diag)).path.?);

    try env.put("XDG_CONFIG_HOME", home);
    try t.expectEqual(null, (try loadFile(t.io, a, &env, &diag)).path); // Do not fall back if an absolute XDG path is set.
    try tmp.dir.createDirPath(t.io, "zord-engine");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "zord-engine/config.json", .data = "{\"port\":0,\"vision\":false,\"think_loop_breaker\":false}" });
    const xdg = try loadFile(t.io, a, &env, &diag);
    try t.expectEqualStrings(try std.fs.path.join(a, &.{ home, "zord-engine", "config.json" }), xdg.path.?);
    try t.expectEqual(@as(?u16, 0), xdg.settings.port);
    try t.expectEqual(@as(?bool, false), xdg.settings.vision);
    try t.expectEqual(@as(?bool, false), xdg.settings.think_loop_breaker);
}

test "server config rejects bad JSON types, bounds, and keys with the exact path" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: Env = .init(t.allocator);
    defer env.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const home = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    try env.put("XDG_CONFIG_HOME", home);
    try tmp.dir.createDirPath(t.io, "zord-engine");
    const path = (try filePath(a, &env)).?;
    for ([_][]const u8{
        "[]",
        "{\"port\":\"8000\"}",
        "{\"port\":8000.0}",
        "{\"vision\":1}",
        "{\"think_loop_breaker\":\"false\"}",
        "{\"model\":null}",
        "{\"prefill_chunk\":257}",
        "{\"prefill_chunk\":0}",
        "{\"prefix_cache_mb\":63}",
        "{\"prefix_cache_mb\":131073}",
        "{\"prefix_cache_mb\":\"64\"}",
        "{\"unknown\":1}",
    }) |bytes| {
        var diag: Writer.Allocating = .init(t.allocator);
        defer diag.deinit();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "zord-engine/config.json", .data = bytes });
        try t.expectError(error.InvalidUserConfig, loadFile(t.io, a, &env, &diag.writer));
        try t.expect(std.mem.find(u8, diag.written(), path) != null);
    }
    var diag: Writer.Allocating = .init(t.allocator);
    defer diag.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "zord-engine/config.json", .data = "{\"port\":1,\"port\":2}" });
    try t.expectError(error.DuplicateField, loadFile(t.io, a, &env, &diag.writer));
    try t.expect(std.mem.find(u8, diag.written(), path) != null);

    diag.clearRetainingCapacity();
    const oversized = try a.alloc(u8, max_file_bytes + 1);
    @memset(oversized, ' ');
    try tmp.dir.writeFile(t.io, .{ .sub_path = "zord-engine/config.json", .data = oversized });
    try t.expectError(error.StreamTooLong, loadFile(t.io, a, &env, &diag.writer));
    try t.expect(std.mem.find(u8, diag.written(), path) != null);
}

test "server environment ignores overridden or mode-inapplicable settings" {
    const t = std.testing;
    var env: Env = .init(t.allocator);
    defer env.deinit();
    try env.put("ZORD_PORT", "bad");
    try env.put("ZORD_VISION", "0");
    var diag: Writer = .failing;
    const serve = try loadEnv(&env, .{ .port = 0 }, true, false, &diag);
    try t.expectEqual(null, serve.settings.port);
    try t.expectEqual(@as(?bool, false), serve.settings.vision);
    try t.expect(serve.used);
    const overlay = (Settings{ .port = 8000, .vision = true }).overlay(serve.settings).overlay(.{ .port = 0 });
    try t.expectEqual(@as(?u16, 0), overlay.port);
    try t.expectEqual(@as(?bool, false), overlay.vision);
    const chat = try loadEnv(&env, .{ .vision = true }, false, false, &diag);
    try t.expect(!chat.used);
    try t.expectError(error.InvalidEnvironmentSetting, loadEnv(&env, .{}, true, false, &diag));
}

test "think loop breaker environment parses booleans and skips CLI overrides" {
    const t = std.testing;
    var env: Env = .init(t.allocator);
    defer env.deinit();
    const key = "ZORD_THINK_LOOP_BREAKER";
    var diag: Writer.Allocating = .init(t.allocator);
    defer diag.deinit();
    try t.expectEqual(null, (try loadEnv(&env, .{}, true, false, &diag.writer)).settings.think_loop_breaker);
    try env.put(key, "0");
    const disabled = try loadEnv(&env, .{}, true, false, &diag.writer);
    try t.expect(disabled.used);
    try t.expectEqual(@as(?bool, false), disabled.settings.think_loop_breaker);
    try env.put(key, "bad");
    const overridden = try loadEnv(&env, .{ .think_loop_breaker = false }, true, false, &diag.writer);
    try t.expect(!overridden.used);
    try t.expectEqual(null, overridden.settings.think_loop_breaker);
    try t.expectEqual(0, diag.written().len);
    try t.expectError(error.InvalidEnvironmentSetting, loadEnv(&env, .{}, true, false, &diag.writer));
    try t.expect(std.mem.find(u8, diag.written(), key) != null);
}

test "prefix cache budget environment validates serve and chat values and ignores CLI overrides" {
    const t = std.testing;
    var env: Env = .init(t.allocator);
    defer env.deinit();
    const key = "ZORD_PREFIX_CACHE_MB";
    var diag: Writer.Allocating = .init(t.allocator);
    defer diag.deinit();
    for ([_][]const u8{ "63", "131073", "bad" }) |text| {
        try env.put(key, text);
        try t.expectError(error.InvalidEnvironmentSetting, loadEnv(&env, .{}, true, false, &diag.writer));
        try t.expect(std.mem.find(u8, diag.written(), key) != null);
        diag.clearRetainingCapacity();
        try t.expectError(error.InvalidEnvironmentSetting, loadEnv(&env, .{}, false, false, &diag.writer));
        try t.expect(std.mem.find(u8, diag.written(), key) != null);
        diag.clearRetainingCapacity();
        const overridden = try loadEnv(&env, .{ .prefix_cache_mb = 64 }, true, false, &diag.writer);
        try t.expect(!overridden.used);
        try t.expectEqual(null, overridden.settings.prefix_cache_mb);
        try t.expectEqual(0, diag.written().len);
    }
    try env.put(key, "131072");
    const serve = try loadEnv(&env, .{}, true, false, &diag.writer);
    try t.expect(serve.used);
    try t.expectEqual(@as(?usize, 131_072), serve.settings.prefix_cache_mb);
    const chat = try loadEnv(&env, .{}, false, false, &diag.writer);
    try t.expect(chat.used);
    try t.expectEqual(@as(?usize, 131_072), chat.settings.prefix_cache_mb);
}
