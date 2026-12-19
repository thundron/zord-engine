const std = @import("std");
const service = @import("service.zig");
const server = @import("server.zig");
const chat = @import("chat.zig");

pub const Mode = enum { chat, serve };
pub const usage =
    \\  zord-engine serve [--host 127.0.0.1] [--port 8000] [--workers 64]
    \\                    [--max-queue-depth 32] [--max-batch-size 1..16] [--prefix-cache-size 0]
    \\  zord-engine chat [--prompt TEXT] [--max-tokens 64] [--thinking]
    \\  Both: --model DIR [--tokenizer DIR|FILE] [--hple FILE] [--vision]
    \\        [--backend auto|metal|vulkan] [--lm-head-bits 16|8|6]
    \\        [--speculative off|sam|tree|cascade] [--max-context 4096]
    \\        or --synthetic | --synthetic-deepseek
    \\
;

pub fn execute(init: std.process.Init, out: *std.Io.Writer, mode: Mode, args: []const []const u8) !void {
    if (args.len == 1 and std.mem.eql(u8, args[0], "--help")) return out.writeAll(usage);
    const opt = try Cli.parse(mode, args);
    const a = std.heap.smp_allocator;
    const engine = try service.Service.open(init.io, a, opt.model, opt.max_queue);
    defer engine.close();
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

    const Flag = enum {
        model,
        tokenizer,
        hple,
        vision,
        backend,
        @"lm-head-bits",
        speculative,
        @"max-context",
        synthetic,
        @"synthetic-deepseek",
        prompt,
        @"max-tokens",
        thinking,
        host,
        port,
        workers,
        @"max-queue-depth",
        @"max-batch-size",
        @"prefix-cache-size",
    };

    fn parse(mode: Mode, args: []const []const u8) !Cli {
        var self: Cli = .{};
        var seen: std.EnumSet(Flag) = .empty;
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (!std.mem.startsWith(u8, arg, "--")) return error.InvalidArguments;
            const flag = std.meta.stringToEnum(Flag, arg[2..]) orelse return error.InvalidArguments;
            if (seen.contains(flag)) return error.InvalidArguments;
            seen.insert(flag);
            switch (flag) {
                .prompt, .@"max-tokens", .thinking => if (mode != .chat) return error.InvalidArguments,
                .host, .port, .workers, .@"max-queue-depth", .@"max-batch-size", .@"prefix-cache-size" => if (mode != .serve) return error.InvalidArguments,
                else => {},
            }
            switch (flag) {
                .vision => self.model.vision_enabled = true,
                .synthetic => self.model.synthetic = true,
                .@"synthetic-deepseek" => self.model.synthetic_deepseek = true,
                .thinking => self.chat_options.thinking = true,
                else => {
                    i += 1;
                    if (i == args.len) return error.InvalidArguments;
                    const value = args[i];
                    if (flag != .prompt and (value.len == 0 or std.mem.startsWith(u8, value, "--"))) return error.InvalidArguments;
                    switch (flag) {
                        .model => self.model.root = value,
                        .tokenizer => self.model.tokenizer = value,
                        .hple => self.model.hple = value,
                        .backend => self.model.backend = std.meta.stringToEnum(@TypeOf(self.model.backend), value) orelse return error.InvalidArguments,
                        .speculative => self.model.speculation = std.meta.stringToEnum(@TypeOf(self.model.speculation), value) orelse return error.InvalidArguments,
                        .@"lm-head-bits" => {
                            self.model.bits = try number(u8, value, 6, 16);
                            if (self.model.bits != 6 and self.model.bits != 8 and self.model.bits != 16) return error.InvalidArguments;
                        },
                        .@"max-context" => self.model.context = try number(usize, value, 2, 262144),
                        .prompt => self.chat_options.prompt = value,
                        .@"max-tokens" => self.chat_options.max_tokens = try number(usize, value, 1, 262143),
                        .host => self.server_options.host = value,
                        .port => self.server_options.port = try number(u16, value, 0, 65535),
                        .workers => self.server_options.workers = try number(usize, value, 1, 128),
                        .@"max-queue-depth" => self.max_queue = try number(usize, value, 0, 4096),
                        .@"max-batch-size" => self.model.slots = try number(usize, value, 1, 16),
                        .@"prefix-cache-size" => self.model.prefix_cache_size = try number(usize, value, 0, 64),
                        else => unreachable,
                    }
                },
            }
        }
        const source = @as(usize, @intFromBool(self.model.root != null)) + @intFromBool(self.model.synthetic) + @intFromBool(self.model.synthetic_deepseek);
        if (source != 1) return error.InvalidArguments;
        if (mode == .chat) {
            if (self.chat_options.max_tokens >= self.model.context) return error.InvalidArguments;
            self.model.slots = 1;
        }
        return self;
    }
};

fn number(comptime T: type, text: []const u8, low: T, high: T) !T {
    const v = std.fmt.parseInt(T, text, 10) catch return error.InvalidArguments;
    if (v < low or v > high) return error.InvalidArguments;
    return v;
}

test "serve and chat mode options do not cross and model source is unique" {
    const t = std.testing;
    const s = try Cli.parse(.serve, &.{ "--synthetic", "--port", "0", "--max-queue-depth", "0" });
    try t.expectEqual(@as(u16, 0), s.server_options.port);
    try t.expectEqual(@as(usize, 0), s.max_queue);
    try t.expectError(error.InvalidArguments, Cli.parse(.serve, &.{ "--synthetic", "--thinking" }));
    try t.expectError(error.InvalidArguments, Cli.parse(.chat, &.{ "--synthetic", "--model", "/tmp/model" }));
    try t.expectError(error.InvalidArguments, Cli.parse(.serve, &.{ "--synthetic", "--synthetic" }));
}
