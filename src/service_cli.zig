const std = @import("std");
const qwen4_config = @import("qwen4_config.zig");
const service = @import("service.zig");
const server = @import("server.zig");
const chat = @import("chat.zig");
const user_config = @import("user_config.zig");

pub const Mode = enum { chat, serve };
pub const usage =
    \\  zord-engine serve [--host 127.0.0.1] [--port 8000] [--workers 64] [--quiet|--no-quiet]
    \\                    [--log-format auto|tui|plain|json | --plain | --json]
    \\                    [--max-queue-depth 32] [--max-batch-size 1..16]
    \\  zord-engine chat [--prompt TEXT] [--system TEXT] [--max-tokens 4096] [--thinking]
    \\  Both: [--model DIR] [--tokenizer DIR|FILE] [--hple FILE] [--vision|--no-vision]
    \\        [--backend auto|metal|vulkan] [--lm-head-bits 16|8|6] [--kv-bits 16|8|4]
    \\        [--speculative off|sam|tree|cascade] [--max-context 2..1048576]
    \\        [--prefill-chunk 1..256] (default 256)
    \\        [--prefix-cache-size 0..N] [--prefix-cache-mb 64..131072] (MiB, default 4096)
    \\        [--temperature N] [--top-p N] [--top-k K] [--min-p N]
    \\        [--presence-penalty N] [--frequency-penalty N] [--repetition-penalty N]
    \\        [--think-loop-breaker|--no-think-loop-breaker] (default on)
    \\        or --synthetic | --synthetic-deepseek
    \\  CLI options override ZORD_* environment settings and zord-engine/config.json
    \\  in $XDG_CONFIG_HOME (if absolute) or $HOME/.config. The JSON file uses
    \\  snake_case keys and booleans such as "vision": false.
    \\
;

pub const chat_usage =
    \\Usage: zord-chat [--model DIR] [--tokenizer DIR|FILE] [--hple FILE] [--vision|--no-vision]
    \\                 [--prompt TEXT] [--system TEXT] [--max-tokens 4096] [--thinking]
    \\                 [--backend auto|metal|vulkan] [--lm-head-bits 16|8|6] [--kv-bits 16|8|4]
    \\                 [--max-context 2..1048576] [--prefill-chunk 1..256]
    \\                 [--prefix-cache-size N] [--prefix-cache-mb 64..131072]
    \\                 [--temperature N] [--top-p N] [--top-k K] [--min-p N]
    \\                 [--presence-penalty N] [--frequency-penalty N] [--repetition-penalty N]
    \\                 [--think-loop-breaker|--no-think-loop-breaker] [--version | --help]
    \\
;

pub fn execute(init: std.process.Init, out: *std.Io.Writer, mode: Mode, args: []const []const u8) !void {
    if (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")))
        return out.writeAll(if (mode == .chat) chat_usage else usage);
    var arena = std.heap.ArenaAllocator.init(init.gpa);
    defer arena.deinit();
    const opt = blk: {
        var err_buf: [1024]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(init.io, &err_buf);
        defer stderr.interface.flush() catch {};
        break :blk try resolve(init.io, arena.allocator(), init.environ_map, &stderr.interface, mode, args);
    };
    const a = std.heap.smp_allocator;
    const engine = try service.Service.open(init.io, a, opt.model, opt.max_queue);
    defer engine.close();
    engine.prefill_chunk = opt.prefill_chunk;
    engine.think_loop_breaker = opt.think_loop_breaker;
    switch (mode) {
        .chat => try chat.run(init.io, a, out, engine, opt.chat_options),
        .serve => try server.run(init.io, a, engine, opt.server_options),
    }
}

const Cli = struct {
    model: service.Options = .{},
    chat_options: chat.Options = .{},
    server_options: server.Options = .{ .workers = 64 },
    max_queue: usize = 32,
    prefill_chunk: usize = service.default_prefill_chunk,
    think_loop_breaker: bool = true,
};

fn resolve(io: std.Io, a: std.mem.Allocator, env: *const std.process.Environ.Map, diag: *std.Io.Writer, mode: Mode, argv: []const []const u8) !Cli {
    const cli = try Arguments.parse(mode, argv);
    const synthetic = cli.synthetic or cli.synthetic_deepseek;
    const file = try user_config.loadFile(io, a, env, diag);
    const environment = try user_config.loadEnv(env, cli.settings, mode == .serve, synthetic, diag);
    const settings = file.settings.overlay(environment.settings).overlay(cli.settings);

    var opt: Cli = .{ .chat_options = cli.chat_options };
    // Synthetic flags take precedence over a configured model and its files.
    // Explicit tokenizer/HPLE flags still reach Service.open for validation.
    opt.model.root = if (synthetic) null else settings.model orelse return error.InvalidArguments;
    opt.model.tokenizer = if (synthetic) cli.settings.tokenizer else settings.tokenizer;
    opt.model.hple = if (synthetic) cli.settings.hple else settings.hple;
    opt.model.synthetic = cli.synthetic;
    opt.model.synthetic_deepseek = cli.synthetic_deepseek;
    opt.model.backend = settings.backend orelse opt.model.backend;
    opt.model.bits = settings.lm_head_bits orelse opt.model.bits;
    opt.model.kv_bits = settings.kv_bits orelse opt.model.kv_bits;
    opt.model.context = settings.max_context orelse opt.model.context;
    opt.model.speculation = settings.speculative orelse opt.model.speculation;
    opt.model.vision_enabled = settings.vision orelse opt.model.vision_enabled;
    opt.prefill_chunk = settings.prefill_chunk orelse opt.prefill_chunk;
    opt.think_loop_breaker = settings.think_loop_breaker orelse opt.think_loop_breaker;
    opt.model.sampling_overrides = settings.samplingOverrides();
    opt.model.prefix_cache_size = settings.prefix_cache_size orelse opt.model.prefix_cache_size;
    opt.model.prefix_cache_mb = settings.prefix_cache_mb orelse opt.model.prefix_cache_mb;
    switch (mode) {
        .chat => {
            opt.model.slots = 1;
            opt.model.auto_prefix_cache = settings.prefix_cache_size == null;
            opt.chat_options.ansi = env.get("NO_COLOR") == null;
        },
        .serve => {
            opt.model.slots = settings.max_batch_size orelse opt.model.slots;
            opt.server_options.host = settings.host orelse opt.server_options.host;
            opt.server_options.port = settings.port orelse opt.server_options.port;
            opt.server_options.workers = settings.workers orelse opt.server_options.workers;
            opt.server_options.quiet = settings.quiet orelse opt.server_options.quiet;
            opt.server_options.log_format = settings.log_format orelse opt.server_options.log_format;
            opt.max_queue = settings.max_queue_depth orelse opt.max_queue;
            opt.server_options.config_source = file.path orelse if (environment.used) "environment" else if (argv.len != 0) "CLI" else "defaults";
        },
    }
    return opt;
}

const Arguments = struct {
    settings: user_config.Settings = .{},
    chat_options: chat.Options = .{},
    synthetic: bool = false,
    synthetic_deepseek: bool = false,

    const Flag = enum {
        model,
        tokenizer,
        hple,
        vision,
        @"no-vision",
        @"think-loop-breaker",
        @"no-think-loop-breaker",
        backend,
        @"lm-head-bits",
        @"kv-bits",
        speculative,
        @"max-context",
        synthetic,
        @"synthetic-deepseek",
        prompt,
        system,
        @"max-tokens",
        thinking,
        host,
        port,
        workers,
        @"max-queue-depth",
        @"max-batch-size",
        @"prefix-cache-size",
        @"prefix-cache-mb",
        @"prefill-chunk",
        quiet,
        @"no-quiet",
        @"log-format",
        plain,
        json,
        temperature,
        @"top-p",
        @"top-k",
        @"min-p",
        @"presence-penalty",
        @"frequency-penalty",
        @"repetition-penalty",

        fn setting(comptime flag: Flag) user_config.Field {
            return switch (flag) {
                .model, .tokenizer, .hple, .backend, .speculative, .host, .port, .workers => @field(user_config.Field, @tagName(flag)),
                .@"lm-head-bits" => .lm_head_bits,
                .@"kv-bits" => .kv_bits,
                .@"max-context" => .max_context,
                .@"max-queue-depth" => .max_queue_depth,
                .@"max-batch-size" => .max_batch_size,
                .@"prefix-cache-size" => .prefix_cache_size,
                .@"prefix-cache-mb" => .prefix_cache_mb,
                .@"prefill-chunk" => .prefill_chunk,
                .@"log-format" => .log_format,
                .temperature => .temperature,
                .@"top-p" => .top_p,
                .@"top-k" => .top_k,
                .@"min-p" => .min_p,
                .@"presence-penalty" => .presence_penalty,
                .@"frequency-penalty" => .frequency_penalty,
                .@"repetition-penalty" => .repetition_penalty,
                else => unreachable,
            };
        }
    };

    fn parse(mode: Mode, args: []const []const u8) !Arguments {
        var self: Arguments = .{};
        var seen: std.EnumSet(Flag) = .empty;
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (!std.mem.startsWith(u8, arg, "--")) return error.InvalidArguments;
            const flag = std.meta.stringToEnum(Flag, arg[2..]) orelse return error.InvalidArguments;
            if (seen.contains(flag)) return error.InvalidArguments;
            seen.insert(flag);
            switch (flag) {
                .prompt, .system, .@"max-tokens", .thinking => if (mode != .chat) return error.InvalidArguments,
                .host, .port, .workers, .@"max-queue-depth", .@"max-batch-size", .quiet, .@"no-quiet", .@"log-format", .plain, .json => if (mode != .serve) return error.InvalidArguments,
                else => {},
            }
            switch (flag) {
                .vision, .@"no-vision" => {
                    if (self.settings.vision != null) return error.InvalidArguments;
                    self.settings.vision = flag == .vision;
                },
                .@"think-loop-breaker", .@"no-think-loop-breaker" => {
                    if (self.settings.think_loop_breaker != null) return error.InvalidArguments;
                    self.settings.think_loop_breaker = flag == .@"think-loop-breaker";
                },
                .quiet, .@"no-quiet" => {
                    if (self.settings.quiet != null) return error.InvalidArguments;
                    self.settings.quiet = flag == .quiet;
                },
                .plain, .json => {
                    if (self.settings.log_format != null) return error.InvalidArguments;
                    self.settings.log_format = if (flag == .plain) .plain else .json;
                },
                .synthetic => self.synthetic = true,
                .@"synthetic-deepseek" => self.synthetic_deepseek = true,
                .thinking => self.chat_options.thinking = true,
                else => {
                    i += 1;
                    if (i == args.len) return error.InvalidArguments;
                    const value = args[i];
                    if (flag != .prompt and flag != .system and (value.len == 0 or std.mem.startsWith(u8, value, "--"))) return error.InvalidArguments;
                    switch (flag) {
                        .prompt => self.chat_options.prompt = value,
                        .system => self.chat_options.system = value,
                        .@"max-tokens" => {
                            const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidArguments;
                            if (n == 0 or n >= qwen4_config.max_context) return error.InvalidArguments;
                            self.chat_options.max_tokens = n;
                        },
                        .@"log-format" => {
                            if (self.settings.log_format != null) return error.InvalidArguments;
                            self.settings.setText(.log_format, value) catch return error.InvalidArguments;
                        },
                        .vision, .@"no-vision", .@"think-loop-breaker", .@"no-think-loop-breaker", .quiet, .@"no-quiet", .plain, .json, .synthetic, .@"synthetic-deepseek", .thinking => unreachable,
                        inline else => |f| self.settings.setText(f.setting(), value) catch return error.InvalidArguments,
                    }
                },
            }
        }
        const source = @as(usize, @intFromBool(self.settings.model != null)) + @intFromBool(self.synthetic) + @intFromBool(self.synthetic_deepseek);
        if (source > 1) return error.InvalidArguments;
        return self;
    }
};

test "server and chat mode options do not cross and model source is unique" {
    const t = std.testing;
    var env: std.process.Environ.Map = .init(t.allocator);
    defer env.deinit();
    var diag: std.Io.Writer = .failing;
    const s = try resolve(t.io, t.allocator, &env, &diag, .serve, &.{ "--synthetic", "--port", "0", "--max-queue-depth", "0" });
    try t.expectEqual(@as(u16, 0), s.server_options.port);
    try t.expectEqual(@as(usize, 0), s.max_queue);
    try t.expectEqual(@as(usize, 256), s.prefill_chunk);
    try t.expectEqual(4096, s.model.prefix_cache_mb);
    try t.expectEqual(false, s.server_options.quiet);
    try t.expectEqualStrings("CLI", s.server_options.config_source);
    try env.put("ZORD_MODEL", "env/model");
    const env_only = try resolve(t.io, t.allocator, &env, &diag, .serve, &.{});
    try t.expectEqualStrings("env/model", env_only.model.root.?);
    try t.expectEqualStrings("environment", env_only.server_options.config_source);
    try t.expect((try resolve(t.io, t.allocator, &env, &diag, .serve, &.{"--quiet"})).server_options.quiet);
    env.clearRetainingCapacity();
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--synthetic", "--thinking" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.chat, &.{ "--synthetic", "--quiet" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.chat, &.{ "--synthetic", "--model", "/tmp/model" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--synthetic", "--synthetic" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--vision", "--no-vision" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--quiet", "--no-quiet" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--prefill-chunk", "0" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--prefill-chunk", "257" }));
    try t.expectError(error.InvalidArguments, resolve(t.io, t.allocator, &env, &diag, .serve, &.{}));
    const c = try resolve(t.io, t.allocator, &env, &diag, .chat, &.{ "--synthetic", "--max-context", "32", "--max-tokens", "128", "--prefill-chunk", "1" });
    try t.expectEqual(@as(usize, 128), c.chat_options.max_tokens);
    try t.expectEqual(@as(usize, 1), c.prefill_chunk);
    const long_ctx = try resolve(t.io, t.allocator, &env, &diag, .serve, &.{ "--model", "m", "--max-context", "1048576", "--kv-bits", "4" });
    try t.expectEqual(@as(usize, 1_048_576), long_ctx.model.context);
    try t.expectEqual(@as(u8, 4), long_ctx.model.kv_bits);
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--model", "m", "--kv-bits", "6" }));
}

test "think loop breaker defaults on and has mutually exclusive overrides in both modes" {
    const t = std.testing;
    var env: std.process.Environ.Map = .init(t.allocator);
    defer env.deinit();
    var diag: std.Io.Writer = .failing;
    for ([_]Mode{ .serve, .chat }) |mode| {
        try t.expect((try resolve(t.io, t.allocator, &env, &diag, mode, &.{"--synthetic"})).think_loop_breaker);
        try t.expect(!(try resolve(t.io, t.allocator, &env, &diag, mode, &.{ "--synthetic", "--no-think-loop-breaker" })).think_loop_breaker);
        try t.expectError(error.InvalidArguments, Arguments.parse(mode, &.{ "--think-loop-breaker", "--no-think-loop-breaker" }));
        try t.expectError(error.InvalidArguments, Arguments.parse(mode, &.{ "--no-think-loop-breaker", "--think-loop-breaker" }));
        try t.expectError(error.InvalidArguments, Arguments.parse(mode, &.{ "--no-think-loop-breaker", "--no-think-loop-breaker" }));
    }
}

test "prefix cache budget flag works in both serve and chat modes with inclusive MiB bounds" {
    const t = std.testing;
    const chat_pc = try Arguments.parse(.chat, &.{ "--prefix-cache-size", "4", "--prefix-cache-mb", "64" });
    try t.expectEqual(@as(?usize, 4), chat_pc.settings.prefix_cache_size);
    try t.expectEqual(@as(?usize, 64), chat_pc.settings.prefix_cache_mb);
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{"--prefix-cache-mb"}));
    for ([_][]const u8{ "63", "131073", "bad" }) |value| {
        try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--prefix-cache-mb", value }));
    }
    const low = try Arguments.parse(.serve, &.{ "--prefix-cache-size", "2", "--prefix-cache-mb", "64" });
    try t.expectEqual(@as(?usize, 2), low.settings.prefix_cache_size);
    try t.expectEqual(@as(?usize, 64), low.settings.prefix_cache_mb);
    const high = try Arguments.parse(.serve, &.{ "--prefix-cache-mb", "131072" });
    try t.expectEqual(@as(?usize, 131_072), high.settings.prefix_cache_mb);
}

test "server precedence is CLI over environment over the persistent file over defaults" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var env: std.process.Environ.Map = .init(t.allocator);
    defer env.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    try env.put("XDG_CONFIG_HOME", root);
    try tmp.dir.createDirPath(t.io, "zord-engine");
    try tmp.dir.writeFile(t.io, .{
        .sub_path = "zord-engine/config.json",
        .data =
        \\{"model":"file/model", "tokenizer":"file/tokenizer", "hple":"file/head",
        \\ "backend":"vulkan", "host":"127.0.0.2", "port":8100, "max_context":256,
        \\ "max_batch_size":4, "lm_head_bits":8, "kv_bits":8, "speculative":"tree", "vision":true,
        \\ "prefill_chunk":24, "quiet":true, "think_loop_breaker":false, "workers":7, "max_queue_depth":3,
        \\ "prefix_cache_size":2, "prefix_cache_mb":64, "temperature":1, "top_p":0.95,
        \\ "top_k":20, "min_p":0.05, "presence_penalty":0.5, "frequency_penalty":-0.25, "repetition_penalty":1.1}
        ,
    });
    var diag: std.Io.Writer.Allocating = .init(t.allocator);
    defer diag.deinit();
    const f = try resolve(t.io, a, &env, &diag.writer, .serve, &.{});
    try t.expectEqualStrings("file/model", f.model.root.?);
    try t.expectEqualStrings("file/tokenizer", f.model.tokenizer.?);
    try t.expectEqualStrings("file/head", f.model.hple.?);
    try t.expectEqual(.vulkan, f.model.backend);
    try t.expectEqualStrings("127.0.0.2", f.server_options.host);
    try t.expectEqual(8100, f.server_options.port);
    try t.expectEqual(256, f.model.context);
    try t.expectEqual(@as(?usize, 4), f.model.slots);
    try t.expectEqual(8, f.model.bits);
    try t.expectEqual(8, f.model.kv_bits);
    try t.expectEqual(.tree, f.model.speculation);
    try t.expect(f.model.vision_enabled);
    try t.expectEqual(24, f.prefill_chunk);
    try t.expect(f.server_options.quiet);
    try t.expect(!f.think_loop_breaker);
    try t.expectEqual(7, f.server_options.workers);
    try t.expectEqual(3, f.max_queue);
    try t.expectEqual(2, f.model.prefix_cache_size);
    try t.expectEqual(64, f.model.prefix_cache_mb);
    const Overrides = @TypeOf(f.model.sampling_overrides);
    try t.expectEqual(Overrides{ .temperature = 1, .top_p = 0.95, .top_k = 20, .min_p = 0.05, .presence_penalty = 0.5, .frequency_penalty = -0.25, .repetition_penalty = 1.1 }, f.model.sampling_overrides);
    const path = try std.fs.path.join(a, &.{ root, "zord-engine", "config.json" });
    try t.expectEqualStrings(path, f.server_options.config_source);

    for ([_][2][]const u8{
        .{ "ZORD_MODEL", "env/model" },
        .{ "ZORD_TOKENIZER", "env/tokenizer" },
        .{ "ZORD_HPLE", "env/head" },
        .{ "ZORD_BACKEND", "metal" },
        .{ "ZORD_HOST", "127.0.0.3" },
        .{ "ZORD_PORT", "8200" },
        .{ "ZORD_MAX_CONTEXT", "512" },
        .{ "ZORD_MAX_BATCH_SIZE", "2" },
        .{ "ZORD_LM_HEAD_BITS", "6" },
        .{ "ZORD_KV_BITS", "4" },
        .{ "ZORD_SPECULATIVE", "sam" },
        .{ "ZORD_VISION", "false" },
        .{ "ZORD_PREFILL_CHUNK", "64" },
        .{ "ZORD_QUIET", "0" },
        .{ "ZORD_THINK_LOOP_BREAKER", "1" },
        .{ "ZORD_PREFIX_CACHE_MB", "8192" },
        .{ "ZORD_TEMPERATURE", "0.7" },
        .{ "ZORD_TOP_P", "0.9" },
        .{ "ZORD_TOP_K", "50" },
        .{ "ZORD_MIN_P", "0.1" },
        .{ "ZORD_PRESENCE_PENALTY", "-0.25" },
        .{ "ZORD_FREQUENCY_PENALTY", "1" },
        .{ "ZORD_REPETITION_PENALTY", "2" },
    }) |pair| try env.put(pair[0], pair[1]);
    const e = try resolve(t.io, a, &env, &diag.writer, .serve, &.{});
    try t.expectEqualStrings("env/model", e.model.root.?);
    try t.expectEqualStrings("env/tokenizer", e.model.tokenizer.?);
    try t.expectEqualStrings("env/head", e.model.hple.?);
    try t.expectEqual(.metal, e.model.backend);
    try t.expectEqualStrings("127.0.0.3", e.server_options.host);
    try t.expectEqual(8200, e.server_options.port);
    try t.expectEqual(512, e.model.context);
    try t.expectEqual(@as(?usize, 2), e.model.slots);
    try t.expectEqual(6, e.model.bits);
    try t.expectEqual(4, e.model.kv_bits);
    try t.expectEqual(.sam, e.model.speculation);
    try t.expect(!e.model.vision_enabled);
    try t.expectEqual(64, e.prefill_chunk);
    try t.expect(!e.server_options.quiet);
    try t.expect(e.think_loop_breaker);
    try t.expectEqual(7, e.server_options.workers);
    try t.expectEqual(8192, e.model.prefix_cache_mb);
    try t.expectEqual(Overrides{ .temperature = 0.7, .top_p = 0.9, .top_k = 50, .min_p = 0.1, .presence_penalty = -0.25, .frequency_penalty = 1, .repetition_penalty = 2 }, e.model.sampling_overrides);

    try env.put("ZORD_VISION", "true");
    try env.put("ZORD_QUIET", "1");
    try env.put("ZORD_PORT", "not-a-port");
    const c = try resolve(t.io, a, &env, &diag.writer, .serve, &.{
        "--model",                 "cli/model", "--port",             "0",  "--no-vision",         "--no-quiet", "--prefill-chunk",      "256",
        "--prefix-cache-mb",       "16384",     "--temperature",      "0",  "--top-p",             "1",          "--top-k",              "0",
        "--min-p",                 "0",         "--presence-penalty", "-2", "--frequency-penalty", "0",          "--repetition-penalty", "1",
        "--no-think-loop-breaker",
    });
    try t.expectEqualStrings("cli/model", c.model.root.?);
    try t.expectEqualStrings("env/tokenizer", c.model.tokenizer.?);
    try t.expectEqual(0, c.server_options.port);
    try t.expect(!c.model.vision_enabled);
    try t.expect(!c.server_options.quiet);
    try t.expect(!c.think_loop_breaker);
    try t.expectEqual(256, c.prefill_chunk);
    try t.expectEqual(16384, c.model.prefix_cache_mb);
    try t.expectEqual(Overrides{ .temperature = 0, .top_p = 1, .top_k = 0, .min_p = 0, .presence_penalty = -2, .frequency_penalty = 0, .repetition_penalty = 1 }, c.model.sampling_overrides);
    try t.expectEqual(0, diag.written().len);
    try env.put("ZORD_THINK_LOOP_BREAKER", "false");
    const enabled = try resolve(t.io, a, &env, &diag.writer, .serve, &.{ "--port", "0", "--think-loop-breaker" });
    try t.expect(enabled.think_loop_breaker);

    // Chat receives shared settings (including sampling and prefix cache) but never server-only values.
    const ch = try resolve(t.io, a, &env, &diag.writer, .chat, &.{});
    try t.expectEqualStrings("env/model", ch.model.root.?);
    try t.expectEqual(@as(?usize, 1), ch.model.slots);
    try t.expect(!ch.think_loop_breaker);
    try t.expectEqual(512, ch.model.context);
    try t.expectEqual(2, ch.model.prefix_cache_size);
    try t.expectEqual(8192, ch.model.prefix_cache_mb);
    try t.expectEqual(Overrides{ .temperature = 0.7, .top_p = 0.9, .top_k = 50, .min_p = 0.1, .presence_penalty = -0.25, .frequency_penalty = 1, .repetition_penalty = 2 }, ch.model.sampling_overrides);
    const chat_temp = try Arguments.parse(.chat, &.{ "--temperature", "0.5", "--system", "Be concise." });
    try t.expectEqual(@as(?f32, 0.5), chat_temp.settings.temperature);
    try t.expectEqualStrings("Be concise.", chat_temp.chat_options.system.?);
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--top-p", "0" }));
    try t.expectError(error.InvalidArguments, Arguments.parse(.serve, &.{ "--min-p", "NaN" }));
    const synth = try resolve(t.io, a, &env, &diag.writer, .serve, &.{ "--synthetic", "--port", "0" });
    try t.expect(synth.model.synthetic);
    try t.expectEqual(null, synth.model.root);
    try t.expectEqual(null, synth.model.hple);
    try t.expectEqual(null, synth.model.tokenizer);
    try t.expectError(error.InvalidEnvironmentSetting, resolve(t.io, a, &env, &diag.writer, .serve, &.{}));
    try t.expect(std.mem.find(u8, diag.written(), "ZORD_PORT") != null);
}
