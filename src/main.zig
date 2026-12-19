const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");
const checkpoint = @import("qwen4_model.zig");
const config = @import("qwen4_config.zig");
const engine_mod = @import("qwen4_metal.zig");
const Engine = engine_mod.Engine;
const Hple = @import("hple.zig").Hple;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Writer = std.Io.Writer;
const Allocator = std.mem.Allocator;
const Clock = std.Io.Clock.Timestamp;

const version = "1.21.1";
const usage = "zord-engine " ++ version ++ " (pure-zig)\n" ++
    \\Usage:
    \\  zord-engine --version | info | --help
    \\  zord-engine tokenize --tokenizer DIR --prompt TEXT
    \\  zord-engine run --model DIR --hple FILE [--tokenizer DIR]
    \\                  (--prompt TEXT | --prompt-ids ID,ID,...) [--max-tokens 64]
    \\                  [--lm-head-bits 16|8|6] [--print-ids] [--ignore-eos]
    \\                  [--temperature 0] [--top-p 1] [--seed 42] [--no-lookahead] [--serial] [--fused-router]
    \\  zord-engine bench --model DIR --hple FILE [--lm-head-bits 16|8|6]
    \\                    [--prompt-tokens 64 | --prompt-ids ID,ID,...]
    \\                    [--decode-tokens 64] [--warmup 1] [--runs 3] [--seed 42] [--no-lookahead] [--serial] [--fused-router] [--prefill-chunk 1..64] [--vector-prefill]
    \\                    [--profile [--verify-router]] [--batch-size 1|4]
    \\
;

pub fn main(init: std.process.Init) u8 {
    var out_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    mainInner(init, &stdout.interface) catch |err| {
        var err_buf: [4096]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(init.io, &err_buf);
        stderr.interface.print("zord-engine: {s}\n", .{@errorName(err)}) catch {};
        if (err == error.InvalidArguments) stderr.interface.writeAll(usage) catch {};
        stderr.interface.flush() catch {};
        return 1;
    };
    stdout.interface.flush() catch return 1;
    return 0;
}

fn mainInner(init: std.process.Init, out: *Writer) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const a = init.gpa;
    if (args.len < 2) return error.InvalidArguments;
    const cmd = args[1];
    if (eq(cmd, "--help") or eq(cmd, "help")) {
        if (args.len != 2) return error.InvalidArguments;
        return out.writeAll(usage);
    }
    if (eq(cmd, "--version")) {
        if (args.len != 2) return error.InvalidArguments;
        return out.writeAll("zord-engine " ++ version ++ " (pure-zig)\n");
    }
    if (eq(cmd, "info")) {
        if (args.len != 2) return error.InvalidArguments;
        return info(out);
    }
    const mode: Mode = std.meta.stringToEnum(Mode, cmd) orelse return error.InvalidArguments;
    const opt = try Options.parse(mode, args[2..]);
    if (mode == .tokenize) {
        var tokenizer = try openTokenizer(init.io, a, opt.tokenizer.?);
        defer tokenizer.deinit();
        const ids = try tokenizer.encode(a, opt.prompt.?);
        defer a.free(ids);
        return printIds(out, ids);
    }
    const before = Clock.now(init.io, .awake);
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var cfg = try config.Config.load(a, opt.model.?);
    defer cfg.deinit();
    try engine_mod.validateConfig(&cfg);
    var quant = try config.QuantizationConfig.load(a, opt.model.?);
    defer quant.deinit();
    var hple = try Hple.openWithIo(a, init.io, opt.hple.?);
    defer hple.deinit();

    var maybe_tokenizer: ?Tokenizer = null;
    defer if (maybe_tokenizer) |*t| t.deinit();
    if (mode == .run and (opt.tokenizer != null or opt.prompt != null))
        maybe_tokenizer = try openTokenizer(init.io, a, opt.tokenizer orelse opt.model.?);
    var prng = std.Random.DefaultPrng.init(opt.seed);
    const ids = if (opt.prompt_ids) |csv| try parseIds(a, csv) else if (opt.prompt) |prompt|
        try maybe_tokenizer.?.encode(a, prompt)
    else
        try syntheticIds(a, cfg.vocab_size, cfg.eos_token_id, opt.prompt_tokens, prng.random());
    defer a.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;
    for (ids) |id| if (id >= cfg.vocab_size) return error.TokenOutOfRange;
    const count = if (mode == .run) opt.max_tokens else opt.decode_tokens;
    const capacity = try std.math.add(usize, ids.len, count);
    if (capacity > cfg.max_position_embeddings or capacity > 262144) return error.InvalidContextLength;
    const quant_library = if (opt.bits == 16) null else try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
    defer if (quant_library) |library| library.deinit();
    var model = try checkpoint.Model.openWithOptions(a, device, opt.model.?, .{
        .affine_head_bits = if (opt.bits == 16) null else opt.bits,
        .quant_library = quant_library,
    });
    defer model.deinit();
    const load_s = elapsed(init.io, before);
    var engine = try Engine.initBatch(a, device, &model, capacity, opt.bits, opt.batch_size);
    defer engine.deinit();
    engine.lookahead = opt.lookahead;
    engine.concurrent = opt.concurrent and opt.batch_size == 1;
    engine.prefill_chunk = opt.prefill_chunk;
    engine.matrix_prefill = opt.matrix_prefill;
    if ((opt.fused_router or opt.verify_router) and !engine.supportsFusedRouter()) return error.UnsupportedFusedRouter;
    engine.fused_router = opt.fused_router;
    const ready_s = elapsed(init.io, before);

    switch (mode) {
        .run => try run(out, a, opt, ids, &cfg, if (maybe_tokenizer) |*t| t else null, &engine, &hple, prng.random()),
        .bench => {
            try out.print("zord-engine {s}; {s}; lm_head={d} bits; batch={d}; lookahead={any}; concurrent={any}\nmodel load {d:.4} s; total ready {d:.4} s\n", .{ version, device.name(), opt.bits, opt.batch_size, engine.lookahead, engine.concurrent, load_s, ready_s });
            if (opt.batch_size == 1) {
                try bench(out, init.io, opt, ids, &engine, &hple);
            } else {
                try benchBatch(out, init.io, a, opt, ids, cfg.vocab_size, &engine, &hple);
            }
            try reportRss(out);
        },
        .tokenize => unreachable,
    }
}

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

const Mode = enum { run, bench, tokenize };
const Flag = enum {
    model,
    hple,
    tokenizer,
    prompt,
    @"prompt-ids",
    @"prompt-tokens",
    @"max-tokens",
    @"decode-tokens",
    warmup,
    runs,
    @"lm-head-bits",
    @"print-ids",
    @"ignore-eos",
    lookahead,
    @"no-lookahead",
    concurrent,
    serial,
    @"prefill-chunk",
    @"vector-prefill",
    @"fused-router",
    @"verify-router",
    @"batch-size",
    profile,
    temperature,
    @"top-p",
    seed,
};
const Options = struct {
    model: ?[]const u8 = null,
    hple: ?[]const u8 = null,
    tokenizer: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    prompt_ids: ?[]const u8 = null,
    max_tokens: usize = 64,
    prompt_tokens: usize = 64,
    decode_tokens: usize = 64,
    warmup: usize = 1,
    runs: usize = 3,
    bits: u8 = 16,
    print_ids: bool = false,
    ignore_eos: bool = false,
    lookahead: bool = true,
    concurrent: bool = true,
    prefill_chunk: usize = engine_mod.default_prefill_chunk,
    matrix_prefill: bool = true,
    fused_router: bool = false,
    verify_router: bool = false,
    batch_size: usize = 1,
    profile: bool = false,
    temperature: f32 = 0,
    top_p: f32 = 1,
    seed: u64 = 42,

    fn parse(mode: Mode, args: []const [:0]const u8) !Options {
        var self: Options = .{};
        var used: std.EnumSet(Flag) = .empty;
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (!std.mem.startsWith(u8, arg, "--")) return error.InvalidArguments;
            const f = std.meta.stringToEnum(Flag, arg[2..]) orelse return error.InvalidArguments;
            if (!supports(mode, f) or used.contains(f)) return error.InvalidArguments;
            used.insert(f);
            switch (f) {
                .@"print-ids" => self.print_ids = true,
                .@"ignore-eos" => self.ignore_eos = true,
                .lookahead => self.lookahead = true,
                .@"no-lookahead" => self.lookahead = false,
                .concurrent => self.concurrent = true,
                .serial => self.concurrent = false,
                .@"vector-prefill" => self.matrix_prefill = false,
                .@"fused-router" => self.fused_router = true,
                .@"verify-router" => self.verify_router = true,
                .profile => self.profile = true,
                else => {
                    i += 1;
                    if (i == args.len) return error.InvalidArguments;
                    const v = args[i];
                    switch (f) {
                        .model => self.model = v,
                        .hple => self.hple = v,
                        .tokenizer => self.tokenizer = v,
                        .prompt => self.prompt = v,
                        .@"prompt-ids" => self.prompt_ids = v,
                        .@"max-tokens" => self.max_tokens = try int(usize, v, 1, 262143),
                        .@"prompt-tokens" => self.prompt_tokens = try int(usize, v, 1, 262143),
                        .@"prefill-chunk" => self.prefill_chunk = try int(usize, v, 1, engine_mod.max_prefill_chunk),
                        .@"decode-tokens" => self.decode_tokens = try int(usize, v, 1, 262143),
                        .warmup => self.warmup = try int(usize, v, 0, 1000),
                        .runs => self.runs = try int(usize, v, 1, 1000),
                        .@"batch-size" => {
                            self.batch_size = try int(usize, v, 1, engine_mod.batch_width);
                            if (self.batch_size != 1 and self.batch_size != engine_mod.batch_width) return error.InvalidArguments;
                        },
                        .@"lm-head-bits" => {
                            self.bits = try int(u8, v, 6, 16);
                            if (self.bits != 6 and self.bits != 8 and self.bits != 16) return error.InvalidArguments;
                        },
                        .temperature => self.temperature = try finiteFloat(v, 0, 1000),
                        .@"top-p" => {
                            self.top_p = try finiteFloat(v, 0, 1);
                            if (self.top_p == 0) return error.InvalidArguments;
                        },
                        .seed => self.seed = try int(u64, v, 0, std.math.maxInt(u64)),
                        else => unreachable,
                    }
                },
            }
        }
        if (used.contains(.lookahead) and used.contains(.@"no-lookahead")) return error.InvalidArguments;
        if (used.contains(.concurrent) and used.contains(.serial)) return error.InvalidArguments;
        if (self.batch_size != 1 and (self.profile or used.contains(.concurrent) or self.fused_router)) return error.InvalidArguments;
        if (self.verify_router and !self.profile) return error.InvalidArguments;
        switch (mode) {
            .tokenize => if (self.tokenizer == null or self.prompt == null) return error.InvalidArguments,
            .run => if (self.model == null or self.hple == null or (self.prompt == null) == (self.prompt_ids == null)) return error.InvalidArguments,
            .bench => if (self.model == null or self.hple == null or (self.prompt_ids != null and used.contains(.@"prompt-tokens"))) return error.InvalidArguments,
        }
        return self;
    }
};

fn supports(mode: Mode, flag: Flag) bool {
    return switch (flag) {
        .model, .hple, .@"lm-head-bits", .@"prompt-ids", .seed, .lookahead, .@"no-lookahead", .concurrent, .serial, .@"fused-router", .@"vector-prefill" => mode != .tokenize,
        .tokenizer, .prompt => mode != .bench,
        .@"prompt-tokens", .@"decode-tokens", .warmup, .runs, .profile, .@"batch-size", .@"verify-router", .@"prefill-chunk" => mode == .bench,
        .@"max-tokens", .@"print-ids", .@"ignore-eos", .temperature, .@"top-p" => mode == .run,
    };
}

fn int(comptime T: type, text: []const u8, low: T, high: T) !T {
    if (text.len == 0) return error.InvalidArguments;
    for (text) |c| if (!std.ascii.isDigit(c)) return error.InvalidArguments;
    const n = std.fmt.parseInt(T, text, 10) catch return error.InvalidArguments;
    if (n < low or n > high) return error.InvalidArguments;
    return n;
}

fn finiteFloat(text: []const u8, low: f32, high: f32) !f32 {
    const v = std.fmt.parseFloat(f32, text) catch return error.InvalidArguments;
    if (!std.math.isFinite(v) or v < low or v > high) return error.InvalidArguments;
    return v;
}

fn parseIds(a: Allocator, text: []const u8) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(a);
    var fields = std.mem.splitScalar(u8, text, ',');
    while (fields.next()) |field| try list.append(a, try int(u32, std.mem.trim(u8, field, " \t"), 0, std.math.maxInt(u32)));
    return list.toOwnedSlice(a);
}

fn syntheticIds(a: Allocator, vocab: usize, eos: usize, count: usize, rng: std.Random) ![]u32 {
    const ids = try a.alloc(u32, count);
    for (ids) |*slot| {
        const id = rng.intRangeLessThan(usize, 1, vocab);
        slot.* = @intCast(if (id == eos) (id % (vocab - 1)) + 1 else id);
    }
    return ids;
}

fn openTokenizer(io: std.Io, a: Allocator, dir: []const u8) !Tokenizer {
    const path = try std.fs.path.join(a, &.{ dir, "tokenizer.json" });
    defer a.free(path);
    const data = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 * 1024 * 1024));
    defer a.free(data);
    return Tokenizer.init(a, data);
}

fn printIds(out: *Writer, ids: []const u32) !void {
    try out.writeByte('[');
    for (ids, 0..) |id, i| {
        if (i != 0) try out.writeAll(", ");
        try out.print("{d}", .{id});
    }
    try out.writeAll("]\n");
}

fn info(out: *Writer) !void {
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var memory: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", &memory, &len, null, 0) != 0) return error.MemoryInfoUnavailable;
    try out.print("zord-engine {s} (pure-zig)\nZig: {s}\nMetal GPU: {s}\nUnified memory: {d} bytes\nMetal recommended working set: {d} bytes\nMax threadgroup memory: {d} bytes\n", .{
        version, builtin.zig_version_string, device.name(), memory, device.recommendedMaxWorkingSetSize(), device.maxThreadgroupMemory(),
    });
}

const Choice = struct { id: u32, weight: f64 };

fn choiceOrder(_: void, a: Choice, b: Choice) bool {
    return if (a.weight == b.weight) a.id < b.id else a.weight > b.weight;
}

fn sample(choices: []Choice, logits: []const f32, opt: Options, rng: std.Random) !u32 {
    var max: f32 = -std.math.inf(f32);
    for (logits) |v| if (std.math.isFinite(v)) {
        max = @max(max, v);
    };
    if (!std.math.isFinite(max)) return error.InvalidLogits;
    var mass: f64 = 0;
    for (choices, logits, 0..) |*c, v, i| {
        const w = if (std.math.isFinite(v)) @exp((@as(f64, v) - max) / opt.temperature) else 0;
        c.* = .{ .id = @intCast(i), .weight = w };
        mass += w;
    }
    var kept = choices;
    if (opt.top_p < 1) {
        std.mem.sort(Choice, choices, {}, choiceOrder);
        const limit = mass * opt.top_p;
        mass = 0;
        for (choices, 0..) |c, i| {
            mass += c.weight;
            if (mass >= limit) {
                kept = choices[0 .. i + 1];
                break;
            }
        }
    }
    var mark = rng.float(f64) * mass;
    var last_positive: u32 = kept[0].id;
    for (kept) |c| if (c.weight > 0) {
        if (mark < c.weight) return c.id;
        mark -= c.weight;
        last_positive = c.id;
    };
    return last_positive;
}

fn run(out: *Writer, a: Allocator, opt: Options, ids: []const u32, cfg: *const config.Config, tok: ?*const Tokenizer, engine: *Engine, hple: *Hple, rng: std.Random) !void {
    const result = try a.alloc(u32, opt.max_tokens);
    defer a.free(result);
    const output: engine_mod.Output = if (opt.temperature == 0) .greedy else .logits;
    const scratch = try a.alloc(Choice, if (output == .logits) cfg.vocab_size else 0);
    defer a.free(scratch);
    _ = try engine.prefill(hple, ids, output);
    var n: usize = 0;
    for (result) |*slot| {
        const id = if (output == .greedy) engine.winner() else try sample(scratch, engine.logits(), opt, rng);
        slot.* = id;
        n += 1;
        if (n == result.len) break;
        if (!opt.ignore_eos and std.mem.indexOfScalar(usize, cfg.eos_token_ids, id) != null) break;
        _ = try engine.step(hple, id, output);
    }
    if (opt.print_ids or tok == null) return printIds(out, result[0..n]);
    const decoded = try tok.?.decode(a, result[0..n]);
    defer a.free(decoded);
    try out.writeAll(decoded);
    if (!std.mem.endsWith(u8, decoded, "\n")) try out.writeByte('\n');
}

fn bench(out: *Writer, io: std.Io, opt: Options, ids: []const u32, engine: *Engine, hple: *Hple) !void {
    for (0..opt.warmup) |_| {
        engine.reset();
        _ = try engine.prefill(hple, ids[0..@min(ids.len, 8)], .greedy);
        for (0..@min(opt.decode_tokens, 2)) |_| _ = try engine.step(hple, engine.winner(), .greedy);
    }
    var prefill_sum: f64 = 0;
    var decode_sum: f64 = 0;
    var host_sum: f64 = 0;
    var gpu_sum: f64 = 0;
    const prompt_n: f64 = @floatFromInt(ids.len);
    const decode_n: f64 = @floatFromInt(opt.decode_tokens);
    for (0..opt.runs) |i| {
        engine.reset();
        const t0 = Clock.now(io, .awake);
        const prefill_gpu = try engine.prefill(hple, ids, .greedy);
        const prefill_s = elapsed(io, t0);
        const t1 = Clock.now(io, .awake);
        var gpu: f64 = 0;
        for (0..opt.decode_tokens) |_| gpu += try engine.step(hple, engine.winner(), .greedy);
        const host = elapsed(io, t1);
        prefill_sum += prompt_n / prefill_s;
        decode_sum += decode_n / host;
        host_sum += host;
        gpu_sum += gpu;
        try out.print("run {d}: {d:.2} prefill tok/s ({d:.3} ms GPU); {d:.2} decode tok/s; {d:.3} ms/token host, {d:.3} ms/token GPU\n", .{
            i + 1, prompt_n / prefill_s, prefill_gpu * 1000, decode_n / host, host * 1000 / decode_n, gpu * 1000 / decode_n,
        });
        try out.flush();
    }
    const runs: f64 = @floatFromInt(opt.runs);
    try out.print("mean ({d} prompt, {d} decode): {d:.2} prefill tok/s; {d:.2} decode tok/s; {d:.3} ms/token host, {d:.3} ms/token GPU, {d:.3} ms/token outside GPU\n", .{
        ids.len, opt.decode_tokens, prefill_sum / runs, decode_sum / runs, host_sum * 1000 / (runs * decode_n), gpu_sum * 1000 / (runs * decode_n), (host_sum - gpu_sum) * 1000 / (runs * decode_n),
    });
    const replay_count = 8;
    const head_ms = (try engine.replayHead(replay_count)) * 1000 / replay_count;
    const bytes_per_value = @as(f64, @floatFromInt(opt.bits)) / 8 + @as(f64, if (opt.bits == 16) 0 else 4.0 / 64.0);
    const head_mb = bytes_per_value * checkpoint.vocab_size * checkpoint.hidden_size / 1e6;
    if (head_ms > 0) try out.print("head+argmax replay: {d:.3} ms GPU, {d:.1} GB/s logical weight reads\n", .{ head_ms, head_mb / head_ms });
    if (opt.profile) try profile(out, io, opt, ids, engine, hple);
}

const BatchTokens = [engine_mod.batch_width]u32;
fn batchPrefill(engine: *Engine, hple: *Hple, prompts: []const u32, stride: usize, n: usize) !BatchTokens {
    var tokens: BatchTokens = undefined;
    for (&tokens, 0..) |*token, lane| {
        _ = try engine.prefillLane(hple, lane, prompts[stride * lane ..][0..n], .greedy);
        token.* = engine.winner();
    }
    return tokens;
}

fn benchBatch(out: *Writer, io: std.Io, a: Allocator, opt: Options, ids: []const u32, vocab: usize, engine: *Engine, hple: *Hple) !void {
    const width = engine_mod.batch_width;
    const prompts = try a.alloc(u32, ids.len * width);
    defer a.free(prompts);
    for (0..width) |lane| for (prompts[ids.len * lane ..][0..ids.len], 0..) |*id, i| {
        // Equal lengths, distinct prompts, deterministic given the input IDs.
        id.* = if (lane != 0 and i == 0) @intCast((ids[(i + lane) % ids.len] + lane) % vocab) else ids[(i + lane) % ids.len];
    };
    for (0..opt.warmup) |_| {
        engine.reset();
        var tokens = try batchPrefill(engine, hple, prompts, ids.len, @min(ids.len, 8));
        for (0..@min(opt.decode_tokens, 2)) |_| tokens = (try engine.stepBatch(hple, tokens)).tokens;
    }
    var total_host: f64 = 0;
    var total_gpu: f64 = 0;
    var rates: f64 = 0;
    const steps: f64 = @floatFromInt(opt.decode_tokens);
    const emitted = steps * width;
    for (0..opt.runs) |i| {
        engine.reset();
        var tokens = try batchPrefill(engine, hple, prompts, ids.len, ids.len);
        const start = Clock.now(io, .awake);
        var gpu: f64 = 0;
        for (0..opt.decode_tokens) |_| {
            const step = try engine.stepBatch(hple, tokens);
            tokens = step.tokens;
            gpu += step.gpu;
        }
        const host = elapsed(io, start);
        total_host += host;
        total_gpu += gpu;
        rates += emitted / host;
        try out.print("run {d}: {d:.2} aggregate decode tok/s; {d:.3} ms/step wall, {d:.3} ms/step GPU\n", .{ i + 1, emitted / host, host * 1000 / steps, gpu * 1000 / steps });
        try out.flush();
    }
    const runs: f64 = @floatFromInt(opt.runs);
    try out.print("mean (B={d}, {d} prompt, {d} decode per lane): {d:.2} aggregate decode tok/s; {d:.3} ms/step wall, {d:.3} ms/step GPU\n", .{
        width, ids.len, opt.decode_tokens, rates / runs, total_host * 1000 / (runs * steps), total_gpu * 1000 / (runs * steps),
    });
}

fn reportRss(out: *Writer) !void {
    var usage_stats: std.c.rusage = undefined;
    if (std.c.getrusage(0, &usage_stats) == 0)
        try out.print("peak RSS: {d} bytes ({d:.3} GB)\n", .{ usage_stats.maxrss, @as(f64, @floatFromInt(usage_stats.maxrss)) / 1e9 });
}

fn profile(out: *Writer, io: std.Io, opt: Options, ids: []const u32, engine: *Engine, hple: *Hple) !void {
    var report: engine_mod.Profile = .{ .verify_router = opt.verify_router };
    var single: f64 = 0;
    var expected: [3]u32 = undefined;
    const count = @min(opt.decode_tokens, expected.len);
    const lookahead = engine.lookahead;
    engine.lookahead = false;
    defer engine.lookahead = lookahead;
    for (0..opt.runs) |_| {
        engine.reset();
        _ = try engine.prefill(hple, ids, .greedy);
        const first = engine.winner();
        for (expected[0..count]) |*id| {
            single += try engine.step(hple, engine.winner(), .greedy);
            id.* = engine.winner();
        }
        engine.reset();
        _ = try engine.prefill(hple, ids, .greedy);
        if (engine.winner() != first) return error.ProfileReplayMismatch;
        for (expected[0..count]) |id| {
            try engine.profileStep(io, hple, engine.winner(), &report);
            if (engine.winner() != id) return error.ProfileReplayMismatch;
        }
    }
    const rows = opt.runs * count;
    const steps: f64 = @floatFromInt(rows);
    try out.print("profile: {d} paired decode steps at positions {d}..{d} (greedy replay parity {d}/{d})\n", .{ rows, ids.len, ids.len + count - 1, rows, rows });
    try out.writeAll("stage                        calls/step     GPU ms/step    logical GB/s\n");
    var total: f64 = 0;
    for (std.meta.tags(engine_mod.Stage)) |stage| {
        const timing = report.stages.get(stage);
        if (timing.calls == 0) continue;
        total += timing.seconds;
        try out.print("{s:<28} {d:>10} {d:>15.3}", .{ @tagName(stage), timing.calls / rows, timing.seconds * 1000 / steps });
        if (timing.bytes != 0 and timing.seconds > 0) try out.print(" {d:>15.1}", .{@as(f64, @floatFromInt(timing.bytes)) / 1e9 / timing.seconds});
        try out.writeByte('\n');
    }
    try out.print("HPLE lookup: {d:.3} ms/step host (not GPU)\n", .{report.hple_seconds * 1000 / steps});
    try out.print("split stage sum: {d:.3} ms/step GPU; single command buffer: {d:.3} ms/step GPU\n", .{ total * 1000 / steps, single * 1000 / steps });
    try out.writeAll("Split submissions change cache, scheduling, and launch costs; their sum is not a trace of dispatch bubbles.\n");
    if (opt.verify_router) try out.print("router parity: {d} layer instances bitwise identical (expert IDs and weights)\n", .{report.router_matches});
}

fn elapsed(io: std.Io, since: Clock) f64 {
    return @as(f64, @floatFromInt(since.durationTo(Clock.now(io, .awake)).raw.toNanoseconds())) / 1e9;
}

test "CLI validates command-specific arguments, duplicates, and bounds" {
    const t = std.testing;
    const valid = try Options.parse(.run, &.{ "--model", "m", "--hple", "h", "--prompt-ids", "1,2", "--max-tokens", "1", "--lm-head-bits", "6" });
    try t.expectEqual(@as(u8, 6), valid.bits);
    try t.expect(valid.lookahead and valid.concurrent);
    try t.expectError(error.InvalidArguments, Options.parse(.run, &.{ "--model", "m", "--hple", "h", "--prompt-ids", "1", "--prompt", "hi" }));
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--runs", "0" }));
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--print-ids" }));
    try t.expectError(error.InvalidArguments, Options.parse(.tokenize, &.{ "--tokenizer", "t", "--prompt", "text", "--prompt", "other" }));
    try t.expect((try Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--profile" })).profile);
    const batched = try Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--batch-size", "4", "--no-lookahead" });
    try t.expectEqual(@as(usize, 4), batched.batch_size);
    try t.expect(!batched.lookahead);
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--batch-size", "4", "--profile" }));
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--verify-router" }));
    try t.expectError(error.InvalidArguments, Options.parse(.run, &.{ "--model", "m", "--hple", "h", "--prompt-ids", "1", "--profile" }));
    try t.expectError(error.InvalidArguments, parseIds(t.allocator, "1,2,"));
}

test "nucleus sampler retains the highest probability tie in token order" {
    var choices: [3]Choice = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    const id = try sample(&choices, &.{ 99, 99, -42 }, .{ .temperature = 1, .top_p = 0.1 }, rng.random());
    try std.testing.expectEqual(@as(u32, 0), id);
}
