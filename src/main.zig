const std = @import("std");
const builtin = @import("builtin");
const metal = if (has_metal) @import("metal.zig") else struct {};
const checkpoint = if (has_metal) @import("qwen4_model.zig") else struct {};
const shape = @import("qwen4_native.zig");
const config = @import("qwen4_config.zig");
const model_family = @import("model_family.zig");
const vulkan = @import("vulkan.zig");
const quantize_cli = @import("quantize_cli.zig");
const pack_hple = @import("pack_hple.zig");
const kld_cli = @import("kld.zig");
const vision_cli = @import("vision_cli.zig");
const spec_cli = @import("spec_cli.zig");
const service_cli = @import("service_cli.zig");
const serving = @import("service.zig");
const sampling = @import("sampling.zig");
const vk_engine = @import("qwen4_vulkan.zig");
const engine_mod = if (has_metal) @import("qwen4_metal.zig") else struct {};
const Engine = if (has_metal) engine_mod.Engine else opaque {};
const Hple = @import("hple.zig").Hple;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Writer = std.Io.Writer;
const Allocator = std.mem.Allocator;
const Clock = std.Io.Clock.Timestamp;

const version = @import("version.zig").number;
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
const usage = "zord-engine " ++ version ++ " (pure-zig)\n" ++
    \\Usage:
    \\  zord-engine --version | --help
    \\  zord-engine info [--backend auto|metal|vulkan] [--model DIR]
    \\  zord-engine tokenize --tokenizer DIR --prompt TEXT
    \\  zord-engine vision --model DIR (--image FILE | --video FRAME,FRAME,...) --output FILE
    \\  zord-engine run --model DIR --hple FILE [--tokenizer DIR] [--backend auto|metal|vulkan]
    \\                  (--prompt TEXT | --prompt-ids ID,ID,...) [--max-tokens 64]
    \\                  [--lm-head-bits 16|8|6] [--print-ids] [--ignore-eos]
    \\                  [--temperature 0] [--top-p 1] [--seed 42] [--no-lookahead] [--serial] [--fused-router]
    \\                  [--image FILE | --video FRAME,FRAME,...] [--speculative sam|tree [--draft-tokens 4]]
    \\  zord-engine bench --model DIR --hple FILE [--lm-head-bits 16|8|6] [--backend auto|metal|vulkan]
    \\                    [--prompt-tokens 64 | --prompt-ids ID,ID,... | --prompt TEXT [--tokenizer DIR]]
    \\                    [--decode-tokens 64] [--warmup 1] [--runs 3] [--seed 42] [--no-lookahead] [--serial] [--fused-router] [--prefill-chunk 1..256] [--vector-prefill]
    \\                    [--temperature 0] [--top-p 1] (sampling: single lane, no profile/speculation)
    \\                    [--profile [--verify-router]] [--batch-size 1|4] [--speculative sam|tree [--draft-tokens 4]]
    \\
++ service_cli.usage ++ quantize_cli.usage ++ pack_hple.usage ++ kld_cli.usage;

pub fn main(init: std.process.Init) u8 {
    var out_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    mainInner(init, &stdout.interface) catch |err| {
        var err_buf: [4096]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(init.io, &err_buf);
        stderr.interface.print("zord-engine: {s}\n", .{@errorName(err)}) catch {};
        if (err == error.VulkanUnavailable or err == error.OperationFailed) {
            const detail = vulkan.lastError();
            if (detail.len != 0) stderr.interface.print("  {s}\n", .{detail}) catch {};
        }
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
    const invoked = std.fs.path.basename(args[0]);
    if (eq(invoked, "zord-chat") or eq(invoked, "zord-chat.exe")) {
        if (args.len == 2 and (eq(args[1], "--version") or eq(args[1], "-v")))
            return out.writeAll("zord-engine " ++ version ++ " (pure-zig)\n");
        return service_cli.execute(init, out, .chat, args[1..]);
    }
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
    if (eq(cmd, "quantize")) return quantize_cli.execute(a, init.io, out, args[2..]);
    if (eq(cmd, "quantize-batch")) return quantize_cli.executeBatch(a, init.io, out, args[2..]);
    if (eq(cmd, "pack-hple")) return pack_hple.execute(a, init.io, out, args[2..]);
    if (eq(cmd, "eval-kld")) return kld_cli.execute(a, init.io, out, args[2..]);
    if (eq(cmd, "serve")) return service_cli.execute(init, out, .serve, args[2..]);
    if (eq(cmd, "chat")) return service_cli.execute(init, out, .chat, args[2..]);
    const mode: Mode = std.meta.stringToEnum(Mode, cmd) orelse return error.InvalidArguments;
    const opt = try Options.parse(mode, args[2..]);
    if (mode == .tokenize) {
        var tokenizer = try openTokenizer(init.io, a, opt.tokenizer.?);
        defer tokenizer.deinit();
        const ids = try tokenizer.encode(a, opt.prompt.?);
        defer a.free(ids);
        return printIds(out, ids);
    }
    const model = if (opt.model) |dir| try identifyModel(init.io, a, dir) else null;
    if (mode == .vision) {
        try serving.checkVisionPath(init.io, a, opt.model.?);
        return vision_cli.extract(a, init.io, out, opt.model.?, model.?.family, opt.attachment.?, opt.output.?);
    }
    const backend = opt.backend.resolve(builtin.os.tag);
    if (backend == .metal and !has_metal) return error.MetalBackendUnavailable;
    if (mode == .info) {
        switch (backend) {
            .metal => if (has_metal) try infoMetal(out) else unreachable,
            .vulkan => try infoVulkan(out),
        }
        if (model) |m| {
            try out.print("Model family: {s}\n", .{@tagName(m.family)});
            if (m.family == .deepseek_v4) {
                try out.print("DeepSeek layout: {s}; Flash-1214 text reference backend: CPU\n", .{@tagName(m.profile)});
                if (m.profile == .published_v41) {
                    const inventory = try @import("deepseek_checkpoint.zig").FlashInventory.scan(init.io, opt.model.?);
                    try out.print("Flash-1214 EXL3 inventory: {d}/40 dense, {d}/40 routed, head={any}, DSpark={any}\n", .{
                        @popCount(inventory.dense), @popCount(inventory.routed), inventory.head, inventory.dspark or (inventory.mtp_dense and inventory.mtp_native),
                    });
                }
            }
        }
        return;
    }
    if (model) |m| {
        if (m.family == .deepseek_v4) {
            if (m.profile != .published_v41) return error.UnsupportedDeepSeekLayout;
            if (mode != .run) return error.UnsupportedDeepSeekBenchmark;
            return runDeepSeek(init, out, opt);
        }
    }
    switch (backend) {
        .metal => if (has_metal) return runMetal(init, out, mode, opt) else unreachable,
        .vulkan => if (vulkan.enabled) return runVulkan(init, out, mode, opt) else return error.VulkanDisabledAtBuildTime,
    }
}

fn identifyModel(io: std.Io, a: Allocator, dir: []const u8) !model_family.Info {
    const model_dir = std.Io.Dir.cwd().openDir(io, dir, .{}) catch |err| {
        serving.reportPathError("model directory", dir, " (pass --model DIR)", err);
        return err;
    };
    model_dir.close(io);
    const path = try std.Io.Dir.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const RegularFile = @import("safetensors.zig").RegularFile;
    const file = RegularFile.open(a, path) catch |err| {
        serving.reportPathError("model config", path, " (pass --model DIR)", err);
        return err;
    };
    defer file.close();
    if (file.size > config.max_config_len) return error.ConfigTooLarge;
    const json = try file.map();
    defer RegularFile.unmap(json);
    return model_family.identify(a, json);
}

fn runDeepSeek(init: std.process.Init, out: *Writer, opt: Options) !void {
    if (opt.attachment != null or opt.metal_tuning or opt.bits == 8) return error.UnsupportedDeepSeekBackendOption;
    const a = init.gpa;
    const text_bound = if (opt.prompt) |prompt| prompt.len else opt.prompt_ids.?.len;
    const context = @max(2, @min(262144, text_bound +| opt.max_tokens));
    const spec: @import("inference_backend.zig").Speculation = if (opt.speculative_mode) |mode| switch (mode) {
        .sam => .sam,
        .tree => .tree,
    } else .off;
    const backend_opt: serving.Options = .{
        .root = opt.model,
        .hple = opt.hple,
        .tokenizer = opt.tokenizer,
        .backend = std.meta.stringToEnum(@import("inference_backend.zig").Device, @tagName(opt.backend)).?,
        .bits = opt.bits,
        .context = context,
        .slots = 1,
        .speculation = spec,
    };
    try serving.checkModelPaths(init.io, a, backend_opt);
    var model = @import("inference_backend.zig").Backend.init(init.io, a, backend_opt) catch |err| {
        serving.reportBackendOpenError(init.io, a, backend_opt, err);
        return err;
    };
    defer model.deinit();
    const original_eos = model.eos;
    defer model.eos = original_eos;
    if (opt.ignore_eos) model.eos = &.{};
    const ids = if (opt.prompt) |prompt| try model.encode(a, prompt) else try parseIds(a, opt.prompt_ids.?);
    defer a.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;
    if (ids.len > context -| opt.max_tokens) return error.InvalidContextLength;
    const chosen = try a.alloc(u32, opt.max_tokens);
    defer a.free(chosen);
    const candidates = try a.alloc(sampling.Candidate, model.vocab);
    defer a.free(candidates);
    var rng = std.Random.DefaultPrng.init(opt.seed);
    const options: sampling.Options = .{ .temperature = opt.temperature, .top_p = opt.top_p };
    const output: @import("inference_backend.zig").Backend.Output = if (opt.temperature == 0) .greedy else .logits;
    try model.prefill(0, ids, output);
    const sample_work: sampling.Work = .{ .candidates = candidates, .adjusted = &.{} };
    var next = try model.select(0, sample_work, options, rng.random(), null, false);
    var drafter: ?spec_cli.Drafter = if (opt.speculative_mode != null) try spec_cli.Drafter.init(a, @intCast(context), spec_cli.min_match) else null;
    defer if (drafter) |*d| d.deinit();
    if (drafter) |*d| try d.start(ids);
    var count: usize = 0;
    while (count < chosen.len) {
        if (drafter) |*d| {
            const budget = @min(opt.draft_tokens + 1, chosen.len - count);
            const tree = try d.propose(next, budget, model.eos, opt.speculative_mode.?);
            if (tree.count > 1) {
                const accepted = try model.verify(0, &tree, budget);
                @memcpy(chosen[count..][0..accepted.count], accepted.tokens[0..accepted.count]);
                try d.commit(accepted.tokens[0..accepted.count]);
                count += accepted.count;
                if (model.isEos(chosen[count - 1])) break;
                next = accepted.winner;
                continue;
            }
        }
        chosen[count] = next;
        count += 1;
        if (model.isEos(next) or count == chosen.len) break;
        if (drafter) |*d| try d.commit(&.{next});
        try model.step(0, next, output);
        next = try model.select(0, sample_work, options, rng.random(), null, false);
    }
    return printGeneration(out, a, opt, if (model.tok) |*t| t else null, chosen[0..count]);
}

fn runMetal(init: std.process.Init, out: *Writer, mode: Mode, opt: Options) !void {
    const a = init.gpa;
    const before = Clock.now(init.io, .awake);
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    var cfg = try config.Config.load(a, opt.model.?);
    defer cfg.deinit();
    try engine_mod.validateConfig(&cfg);
    var quant = config.QuantizationConfig.load(a, opt.model.?) catch |err| {
        const path = try std.fs.path.join(a, &.{ opt.model.?, "quantization_config.json" });
        defer a.free(path);
        serving.reportPathError("quantization config", path, " (pass --model DIR)", err);
        return err;
    };
    defer quant.deinit();
    var hple = try openHple(init.io, a, opt.hple orelse return error.InvalidArguments);
    defer hple.deinit();

    var prng = std.Random.DefaultPrng.init(opt.seed);
    var prompt = try Prompt.init(init, opt, &cfg, prng.random());
    defer prompt.deinit(a);
    const count = if (mode == .run) opt.max_tokens else opt.decode_tokens;
    const max_context = @min(cfg.max_position_embeddings, config.max_context);
    if (count >= max_context) return error.InvalidContextLength;
    var visual: ?vision_cli.Prepared = if (opt.attachment) |attachment| blk: {
        try serving.checkVisionPath(init.io, a, opt.model.?);
        break :blk try vision_cli.prepare(a, opt.model.?, &cfg, attachment, prompt.ids, max_context - count);
    } else null;
    defer if (visual) |*p| p.deinit(a);
    const ids = if (visual) |p| p.tokens else prompt.ids;
    const capacity = try std.math.add(usize, ids.len, count);
    if (capacity > max_context) return error.InvalidContextLength;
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
    if (opt.speculative_mode != null and !engine.supportsSpeculative()) return error.UnsupportedSpeculativeBackend;
    const ready_s = elapsed(init.io, before);

    switch (mode) {
        .run => {
            if (opt.speculative_mode) |draft| {
                try runSpeculative(out, a, opt, ids, &cfg, prompt.tokenizerPtr(), &engine, &hple, draft);
            } else {
                const output = if (opt.temperature == 0) engine_mod.Output.greedy else engine_mod.Output.logits;
                if (visual) |p| {
                    _ = try engine.prefillVision(&hple, ids, p.prompt(), output);
                } else {
                    _ = try engine.prefill(&hple, ids, output);
                }
                try generate(out, a, opt, &cfg, prompt.tokenizerPtr(), &engine, &hple, prng.random());
            }
        },
        .bench => {
            try out.print("zord-engine {s}; {s}; lm_head={d} bits; batch={d}; lookahead={any}; concurrent={any}\nmodel load {d:.4} s; total ready {d:.4} s\n", .{ version, device.name(), opt.bits, opt.batch_size, engine.lookahead, engine.concurrent, load_s, ready_s });
            if (opt.speculative_mode) |draft| {
                try benchSpeculative(out, init.io, a, opt, ids, &engine, &hple, draft);
            } else if (opt.temperature != 0) {
                try benchSampled(out, init.io, a, opt, ids, cfg.vocab_size, &engine, &hple);
            } else if (opt.batch_size == 1) {
                try bench(out, init.io, opt, ids, &engine, &hple);
            } else {
                try benchBatch(out, init.io, a, opt, ids, cfg.vocab_size, &engine, &hple);
            }
            try reportRss(out);
        },
        .tokenize, .info, .vision => unreachable,
    }
}

fn runVulkan(init: std.process.Init, out: *Writer, mode: Mode, opt: Options) !void {
    if (opt.metal_tuning) return error.UnsupportedVulkanOption;
    const a = init.gpa;
    const before = Clock.now(init.io, .awake);
    var cfg = try config.Config.load(a, opt.model.?);
    defer cfg.deinit();
    try vk_engine.validateConfig(&cfg);
    var hple = try openHple(init.io, a, opt.hple orelse return error.InvalidArguments);
    defer hple.deinit();
    var prng = std.Random.DefaultPrng.init(opt.seed);
    var prompt = try Prompt.init(init, opt, &cfg, prng.random());
    defer prompt.deinit(a);
    const count = if (mode == .run) opt.max_tokens else opt.decode_tokens;
    const max_context = @min(cfg.max_position_embeddings, shape.context_limit);
    var visual: ?vision_cli.Prepared = if (opt.attachment) |attachment| blk: {
        if (count >= max_context) return error.InvalidContextLength;
        try serving.checkVisionPath(init.io, a, opt.model.?);
        break :blk try vision_cli.prepare(a, opt.model.?, &cfg, attachment, prompt.ids, max_context - count);
    } else null;
    defer if (visual) |*p| p.deinit(a);
    const ids = if (visual) |p| p.tokens else prompt.ids;
    const capacity = try std.math.add(usize, ids.len, count);
    if (capacity > max_context) return error.InvalidContextLength;

    var device = try vulkan.Device.init();
    defer device.deinit();
    const model_start = Clock.now(init.io, .awake);
    var engine = try vk_engine.Engine.initBatch(a, &device, opt.model.?, &cfg, capacity, opt.bits, opt.batch_size);
    defer engine.deinit();
    if (opt.speculative_mode != null) try engine.prepareSpeculation();
    if (mode == .run) {
        if (opt.speculative_mode) |draft| {
            try runSpeculative(out, a, opt, prompt.ids, &cfg, prompt.tokenizerPtr(), &engine, &hple, draft);
        } else {
            const output: vk_engine.Output = if (opt.temperature == 0) .greedy else .logits;
            if (visual) |p| {
                try engine.prefillVisionLane(&hple, 0, ids, p.prompt(), output);
            } else {
                try engine.prefill(&hple, ids, output);
            }
            try generate(out, a, opt, &cfg, prompt.tokenizerPtr(), &engine, &hple, prng.random());
        }
    } else {
        try out.print("zord-engine {s}; Vulkan {s}; lm_head={d} bits; batch={d}\nmodel and graph load {d:.4} s; total ready {d:.4} s\n", .{ version, device.name(), opt.bits, opt.batch_size, elapsed(init.io, model_start), elapsed(init.io, before) });
        if (opt.speculative_mode) |draft| {
            try benchSpeculative(out, init.io, a, opt, prompt.ids, &engine, &hple, draft);
        } else if (opt.temperature != 0) {
            try benchSampled(out, init.io, a, opt, prompt.ids, cfg.vocab_size, &engine, &hple);
        } else if (opt.batch_size == 1) {
            try benchVulkan(out, init.io, opt, prompt.ids, &engine, &hple);
        } else {
            try benchVulkanBatch(out, init.io, a, opt, prompt.ids, cfg.vocab_size, &engine, &hple);
        }
        try reportRss(out);
    }
}

const Prompt = struct {
    ids: []u32,
    tokenizer: ?Tokenizer,

    fn init(proc: std.process.Init, opt: Options, cfg: *const config.Config, random: std.Random) !Prompt {
        const a = proc.gpa;
        var tokenizer = if (opt.tokenizer != null or opt.prompt != null)
            try openTokenizer(proc.io, a, opt.tokenizer orelse opt.model.?)
        else
            null;
        errdefer if (tokenizer) |*tok| tok.deinit();
        const ids = if (opt.prompt_ids) |csv| try parseIds(a, csv) else if (opt.prompt) |text|
            try tokenizer.?.encode(a, text)
        else
            try syntheticIds(a, cfg.vocab_size, cfg.eos_token_id, opt.prompt_tokens, random);
        errdefer a.free(ids);
        if (ids.len == 0) return error.EmptyPrompt;
        for (ids) |id| if (id >= cfg.vocab_size) return error.TokenOutOfRange;
        return .{ .ids = ids, .tokenizer = tokenizer };
    }

    fn tokenizerPtr(self: *const Prompt) ?*const Tokenizer {
        return if (self.tokenizer) |*tok| tok else null;
    }

    fn deinit(self: *Prompt, a: Allocator) void {
        a.free(self.ids);
        if (self.tokenizer) |*tok| tok.deinit();
        self.* = undefined;
    }
};

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

const Mode = enum { info, run, bench, tokenize, vision };
const Backend = enum {
    auto,
    metal,
    vulkan,

    const Resolved = enum { metal, vulkan };

    fn resolve(self: Backend, os: std.Target.Os.Tag) Resolved {
        return switch (self) {
            .auto => if (os == .macos) .metal else .vulkan,
            .metal => .metal,
            .vulkan => .vulkan,
        };
    }
};
const Flag = enum {
    backend,
    model,
    output,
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
    image,
    video,
    speculative,
    @"draft-tokens",
};
const Options = struct {
    backend: Backend = .auto,
    model: ?[]const u8 = null,
    output: ?[]const u8 = null,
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
    prefill_chunk: usize = shape.default_prefill_chunk,
    matrix_prefill: bool = true,
    fused_router: bool = false,
    verify_router: bool = false,
    batch_size: usize = 1,
    profile: bool = false,
    temperature: f32 = 0,
    top_p: f32 = 1,
    seed: u64 = 42,
    attachment: ?vision_cli.Attachment = null,
    speculative_mode: ?spec_cli.DraftMode = null,
    draft_tokens: usize = spec_cli.default_k,
    metal_tuning: bool = false,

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
                        .backend => self.backend = std.meta.stringToEnum(Backend, v) orelse return error.InvalidArguments,
                        .model => self.model = v,
                        .output => if (v.len == 0) return error.InvalidArguments else {
                            self.output = v;
                        },
                        .hple => self.hple = v,
                        .tokenizer => self.tokenizer = v,
                        .prompt => self.prompt = v,
                        .@"prompt-ids" => self.prompt_ids = v,
                        .@"max-tokens" => self.max_tokens = try int(usize, v, 1, 262143),
                        .@"prompt-tokens" => self.prompt_tokens = try int(usize, v, 1, 262143),
                        .@"prefill-chunk" => self.prefill_chunk = try int(usize, v, 1, shape.max_prefill_chunk),
                        .@"decode-tokens" => self.decode_tokens = try int(usize, v, 1, 262143),
                        .warmup => self.warmup = try int(usize, v, 0, 1000),
                        .runs => self.runs = try int(usize, v, 1, 1000),
                        .@"batch-size" => {
                            self.batch_size = try int(usize, v, 1, shape.batch_width);
                            if (self.batch_size != 1 and self.batch_size != shape.batch_width) return error.InvalidArguments;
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
                        .image, .video => {
                            if (self.attachment != null or v.len == 0) return error.InvalidArguments;
                            self.attachment = if (f == .image) .{ .image = v } else .{ .video = v };
                        },
                        .speculative => self.speculative_mode = std.meta.stringToEnum(spec_cli.DraftMode, v) orelse return error.InvalidArguments,
                        .@"draft-tokens" => self.draft_tokens = try int(usize, v, 1, spec_cli.max_draft),
                        else => unreachable,
                    }
                },
            }
        }
        if (used.contains(.lookahead) and used.contains(.@"no-lookahead")) return error.InvalidArguments;
        if (used.contains(.concurrent) and used.contains(.serial)) return error.InvalidArguments;
        if (self.batch_size != 1 and (self.profile or used.contains(.concurrent) or self.fused_router)) return error.InvalidArguments;
        if (self.verify_router and !self.profile) return error.InvalidArguments;
        if (self.speculative_mode != null) {
            if (self.attachment != null or self.temperature != 0 or self.profile or self.fused_router or self.batch_size != 1 or self.bits == 6)
                return error.InvalidArguments;
        } else if (used.contains(.@"draft-tokens")) return error.InvalidArguments;
        self.metal_tuning = used.intersectWith(std.EnumSet(Flag).initMany(&.{
            .lookahead, .@"no-lookahead", .concurrent, .serial, .@"fused-router", .@"vector-prefill", .@"prefill-chunk", .@"verify-router",
        })).count() != 0;
        switch (mode) {
            .info => {},
            .vision => if (self.model == null or self.attachment == null or self.output == null) return error.InvalidArguments,
            .tokenize => if (self.tokenizer == null or self.prompt == null) return error.InvalidArguments,
            .run => if (self.model == null or (self.prompt == null) == (self.prompt_ids == null)) return error.InvalidArguments,
            .bench => {
                if (self.temperature != 0 and (self.profile or self.batch_size != 1)) return error.InvalidArguments;
                const provided = @as(u8, @intFromBool(self.prompt != null)) +
                    @as(u8, @intFromBool(self.prompt_ids != null)) +
                    @as(u8, @intFromBool(used.contains(.@"prompt-tokens")));
                if (self.model == null or provided > 1 or (self.tokenizer != null and self.prompt == null)) return error.InvalidArguments;
            },
        }
        return self;
    }
};

fn supports(mode: Mode, flag: Flag) bool {
    if (mode == .info) return flag == .backend or flag == .model;
    if (mode == .vision) return switch (flag) {
        .model, .output, .image, .video => true,
        else => false,
    };
    return switch (flag) {
        .output => false,
        .backend => mode != .tokenize,
        .model, .hple, .@"lm-head-bits", .@"prompt-ids", .seed, .lookahead, .@"no-lookahead", .concurrent, .serial, .@"fused-router", .@"vector-prefill" => mode != .tokenize,
        .tokenizer, .prompt => true,
        .@"prompt-tokens", .@"decode-tokens", .warmup, .runs, .profile, .@"batch-size", .@"verify-router", .@"prefill-chunk" => mode == .bench,
        .temperature, .@"top-p" => mode == .run or mode == .bench,
        .@"max-tokens", .@"print-ids", .@"ignore-eos", .image, .video => mode == .run,
        .speculative, .@"draft-tokens" => mode != .tokenize,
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

fn openHple(io: std.Io, a: Allocator, path: []const u8) !Hple {
    return Hple.openWithIo(a, io, path) catch |err| {
        serving.reportPathError("HPLE", path, " (pass --hple FILE)", err);
        return err;
    };
}

fn openTokenizer(io: std.Io, a: Allocator, dir: []const u8) !Tokenizer {
    const path = try std.fs.path.join(a, &.{ dir, "tokenizer.json" });
    defer a.free(path);
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 * 1024 * 1024)) catch |err| {
        serving.reportPathError("tokenizer", path, " (pass --tokenizer DIR)", err);
        return err;
    };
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

fn infoMetal(out: *Writer) !void {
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

fn infoVulkan(out: *Writer) !void {
    var device = try vulkan.Device.init();
    defer device.deinit();
    try out.print("zord-engine {s} (pure-zig)\nZig: {s}\nVulkan GPU: {s}\nVulkan device-local memory: {d} bytes\n", .{
        version, builtin.zig_version_string, device.name(), device.deviceLocalBytes(),
    });
}

fn sample(choices: []sampling.Candidate, logits: []const f32, opt: Options, rng: std.Random) !u32 {
    return sampling.pick(logits, choices, .{ .temperature = opt.temperature, .top_p = opt.top_p }, rng);
}

/// The backend has already prefetched the prompt and produced a winner/logits.
fn generate(out: *Writer, a: Allocator, opt: Options, cfg: *const config.Config, tok: ?*const Tokenizer, engine: anytype, hple: *Hple, rng: std.Random) !void {
    const result = try a.alloc(u32, opt.max_tokens);
    defer a.free(result);
    const greedy = opt.temperature == 0;
    const scratch = try a.alloc(sampling.Candidate, if (greedy) 0 else cfg.vocab_size);
    defer a.free(scratch);
    var n: usize = 0;
    for (result) |*slot| {
        const id = if (greedy) engine.winner() else try sample(scratch, engine.logits(), opt, rng);
        slot.* = id;
        n += 1;
        if (n == result.len) break;
        if (!opt.ignore_eos and std.mem.indexOfScalar(usize, cfg.eos_token_ids, id) != null) break;
        _ = try engine.step(hple, id, if (greedy) .greedy else .logits);
    }
    try printGeneration(out, a, opt, tok, result[0..n]);
}

fn printGeneration(out: *Writer, a: Allocator, opt: Options, tok: ?*const Tokenizer, tokens: []const u32) !void {
    if (opt.print_ids or tok == null) return printIds(out, tokens);
    const decoded = try tok.?.decode(a, tokens);
    defer a.free(decoded);
    try out.writeAll(decoded);
    if (!std.mem.endsWith(u8, decoded, "\n")) try out.writeByte('\n');
}

fn runSpeculative(out: *Writer, a: Allocator, opt: Options, ids: []const u32, cfg: *const config.Config, tok: ?*const Tokenizer, engine: anytype, hple: *Hple, mode: spec_cli.DraftMode) !void {
    const result = try a.alloc(u32, opt.max_tokens);
    defer a.free(result);
    var drafter = try spec_cli.Drafter.init(a, @intCast(ids.len + result.len), spec_cli.min_match);
    defer drafter.deinit();
    try drafter.start(ids);
    _ = try engine.prefill(hple, ids, .greedy);
    const eos = if (opt.ignore_eos) &.{} else cfg.eos_token_ids;
    const decoded = try spec_cli.decode(&drafter, engine, hple, result, eos, mode, opt.draft_tokens);
    try printGeneration(out, a, opt, tok, result[0..decoded.count]);
}

fn benchSpeculative(out: *Writer, io: std.Io, a: Allocator, opt: Options, ids: []const u32, engine: anytype, hple: *Hple, mode: spec_cli.DraftMode) !void {
    const target = @TypeOf(engine.*);
    const result = try a.alloc(u32, opt.decode_tokens);
    defer a.free(result);
    var drafter = try spec_cli.Drafter.init(a, @intCast(ids.len + result.len), spec_cli.min_match);
    defer drafter.deinit();
    for (0..opt.warmup) |_| {
        engine.reset();
        try drafter.start(ids);
        _ = try engine.prefill(hple, ids, .greedy);
        _ = try spec_cli.decode(&drafter, engine, hple, result, &.{}, mode, opt.draft_tokens);
    }
    var prefill_rates: f64 = 0;
    var decode_rates: f64 = 0;
    var decode_host: f64 = 0;
    var decode_gpu: f64 = 0;
    var stats: @import("speculative.zig").Metrics = .{};
    for (0..opt.runs) |i| {
        engine.reset();
        const start = Clock.now(io, .awake);
        try drafter.start(ids);
        _ = try engine.prefill(hple, ids, .greedy);
        const prefill_s = elapsed(io, start);
        const decode_start = Clock.now(io, .awake);
        const decoded = try spec_cli.decode(&drafter, engine, hple, result, &.{}, mode, opt.draft_tokens);
        const host = elapsed(io, decode_start);
        const prefill_rate = @as(f64, @floatFromInt(ids.len)) / prefill_s;
        const token_rate = @as(f64, @floatFromInt(decoded.count)) / host;
        prefill_rates += prefill_rate;
        decode_rates += token_rate;
        decode_host += host;
        decode_gpu += decoded.gpu;
        spec_cli.addMetrics(&stats, decoded.stats);
        try out.print("run {d}: {d:.2} prefill tok/s; {d:.2} speculative decode tok/s", .{ i + 1, prefill_rate, token_rate });
        if (target.reports_gpu_seconds) try out.print("; {d:.3} ms total decode GPU", .{decoded.gpu * 1000});
        try out.writeByte('\n');
        try out.flush();
    }
    const runs: f64 = @floatFromInt(opt.runs);
    const tokens: f64 = @floatFromInt(stats.target_tokens_committed);
    try out.print("mean ({d} prompt, {d} decode): {d:.2} prefill tok/s; {d:.2} speculative decode tok/s; {d:.3} ms/token wall", .{
        ids.len, result.len, prefill_rates / runs, decode_rates / runs, decode_host * 1000 / tokens,
    });
    if (target.reports_gpu_seconds) try out.print(", {d:.3} ms/token GPU", .{decode_gpu * 1000 / tokens});
    try out.writeByte('\n');
    try spec_cli.report(out, mode, opt.draft_tokens, stats);
}

fn benchSampled(out: *Writer, io: std.Io, a: Allocator, opt: Options, ids: []const u32, vocab: usize, engine: anytype, hple: *Hple) !void {
    const scratch = try a.alloc(sampling.Candidate, vocab);
    defer a.free(scratch);
    var prefill_sum: f64 = 0;
    var decode_sum: f64 = 0;
    for (0..opt.warmup + opt.runs) |i| {
        const warm = i < opt.warmup;
        var rng = std.Random.DefaultPrng.init(opt.seed);
        engine.reset();
        const start = Clock.now(io, .awake);
        _ = try engine.prefill(hple, if (warm) ids[0..@min(ids.len, 8)] else ids, .logits);
        const prefill_s = elapsed(io, start);
        const decode_start = Clock.now(io, .awake);
        const steps = if (warm) @min(opt.decode_tokens, 2) else opt.decode_tokens;
        for (0..steps) |_| {
            const token = try sample(scratch, engine.logits(), opt, rng.random());
            _ = try engine.step(hple, token, .logits);
        }
        if (warm) continue;
        const prefill_rate = @as(f64, @floatFromInt(ids.len)) / prefill_s;
        const decode_rate = @as(f64, @floatFromInt(steps)) / elapsed(io, decode_start);
        prefill_sum += prefill_rate;
        decode_sum += decode_rate;
        try out.print("run {d}: {d:.2} prefill tok/s; {d:.2} sampled decode tok/s (wall)\n", .{ i - opt.warmup + 1, prefill_rate, decode_rate });
        try out.flush();
    }
    const runs: f64 = @floatFromInt(opt.runs);
    try out.print("mean ({d} prompt, {d} decode): {d:.2} prefill tok/s; {d:.2} sampled decode tok/s (wall)\n", .{ ids.len, opt.decode_tokens, prefill_sum / runs, decode_sum / runs });
}

fn benchVulkan(out: *Writer, io: std.Io, opt: Options, ids: []const u32, engine: *vk_engine.Engine, hple: *Hple) !void {
    for (0..opt.warmup) |_| {
        engine.reset();
        _ = try engine.prefill(hple, ids[0..@min(ids.len, 8)], .greedy);
        for (0..@min(opt.decode_tokens, 2)) |_| _ = try engine.step(hple, engine.winner(), .greedy);
    }
    var prefill_rates: f64 = 0;
    var decode_rates: f64 = 0;
    var expected: [3]u32 = undefined;
    const profile_steps = if (opt.profile) @min(opt.decode_tokens, expected.len) else 0;
    var seed: u32 = undefined;
    for (0..opt.runs) |i| {
        engine.reset();
        const start = Clock.now(io, .awake);
        _ = try engine.prefill(hple, ids, .greedy);
        const prefill_rate = @as(f64, @floatFromInt(ids.len)) / elapsed(io, start);
        const decode_start = Clock.now(io, .awake);
        if (i == 0) seed = engine.winner();
        for (0..opt.decode_tokens) |j| {
            try engine.step(hple, engine.winner(), .greedy);
            if (i == 0 and j < profile_steps) expected[j] = engine.winner();
        }
        const decode_rate = @as(f64, @floatFromInt(opt.decode_tokens)) / elapsed(io, decode_start);
        prefill_rates += prefill_rate;
        decode_rates += decode_rate;
        try out.print("run {d}: {d:.2} prefill tok/s; {d:.2} decode tok/s (wall)\n", .{ i + 1, prefill_rate, decode_rate });
        try out.flush();
    }
    const runs: f64 = @floatFromInt(opt.runs);
    try out.print("mean ({d} prompt, {d} decode): {d:.2} prefill tok/s; {d:.2} decode tok/s (wall)\n", .{ ids.len, opt.decode_tokens, prefill_rates / runs, decode_rates / runs });
    if (profile_steps != 0) try profileVulkan(out, io, ids, seed, expected[0..profile_steps], engine, hple);
}

fn profileVulkan(out: *Writer, io: std.Io, ids: []const u32, seed: u32, expected: []const u32, engine: *vk_engine.Engine, hple: *Hple) !void {
    engine.reset();
    try engine.prefill(hple, ids, .greedy);
    if (engine.winner() != seed) return error.ProfileReplayMismatch;
    const stages = std.meta.tags(vk_engine.ProfileStage);
    var stage_ms: [stages.len]f64 = @splat(0);
    var counts: [stages.len]u32 = @splat(0);
    var host_ns: [8]i96 = @splat(0);
    var counters: [4]u64 = @splat(0);
    var gpu_available = false;
    for (expected) |id| {
        const report = try engine.profileStep(io, hple, engine.winner());
        if (engine.winner() != id) return error.ProfileReplayMismatch;
        gpu_available = report.gpu_available;
        for (&stage_ms, &counts, report.gpu_ms, report.occurrences) |*ms, *count, duration, occurrences| {
            ms.* += duration;
            count.* += occurrences;
        }
        const timing = report.timing;
        for (&host_ns, [8]i96{ report.wall_ns, report.input_ns, report.encode_ns, timing.descriptor_ns, report.submit_wait_ns, timing.submit_ns, timing.wait_ns, report.readback_ns }) |*sum, ns| sum.* += ns;
        for (&counters, [4]u64{ report.dispatches, report.submits, timing.descriptor_allocations, timing.descriptor_updates }) |*sum, n| sum.* += n;
    }
    const rows = expected.len;
    const divisor: f64 = @floatFromInt(rows);
    try out.print("Vulkan profile: {d} paired decode steps at positions {d}..{d} (greedy replay parity {d}/{d})\n", .{ rows, ids.len, ids.len + rows - 1, rows, rows });
    if (gpu_available) {
        var gpu_ms: f64 = 0;
        try out.writeAll("stage                        calls/step     GPU ms/step\n");
        for (stages, stage_ms, counts) |stage, ms, count| {
            gpu_ms += ms;
            try out.print("{s:<28} {d:>10} {d:>15.3}\n", .{ @tagName(stage), count / rows, ms / divisor });
        }
        try out.print("GPU timestamp span: {d:.3} ms/step (includes stage synchronization; timestamps can perturb scheduling)\n", .{gpu_ms / divisor});
    } else try out.writeAll("GPU timestamps unavailable for this device/queue; reporting host timings only.\n");
    const labels = [_][]const u8{ "wall", "host input (embedding, HPLE, phase, writes)", "encode", "  descriptor allocation/update API (within encode)", "submit + wait", "  vkQueueSubmit API (within submit + wait)", "  fence wait API (within submit + wait)", "readback" };
    for (labels, host_ns) |label, ns| try out.print("{s}: {d:.3} ms/step\n", .{ label, @as(f64, @floatFromInt(ns)) / (1e6 * divisor) });
    try out.print("{d} dispatches, {d} queue submits, {d} descriptor allocations, {d} descriptor updates across profiled steps\n", .{ counters[0], counters[1], counters[2], counters[3] });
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

const BatchTokens = [shape.batch_width]u32;
fn batchPrefill(engine: *Engine, hple: *Hple, prompts: []const u32, stride: usize, n: usize) !BatchTokens {
    var tokens: BatchTokens = undefined;
    for (&tokens, 0..) |*token, lane| {
        _ = try engine.prefillLane(hple, lane, prompts[stride * lane ..][0..n], .greedy);
        token.* = engine.winner();
    }
    return tokens;
}

fn batchPrompts(a: Allocator, ids: []const u32, vocab: usize) ![]u32 {
    const prompts = try a.alloc(u32, ids.len * shape.batch_width);
    for (0..shape.batch_width) |lane| for (prompts[ids.len * lane ..][0..ids.len], 0..) |*id, i| {
        // Equal lengths, distinct prompts, deterministic given the input IDs.
        id.* = if (lane != 0 and i == 0) @intCast((ids[(i + lane) % ids.len] + lane) % vocab) else ids[(i + lane) % ids.len];
    };
    return prompts;
}

fn vulkanBatchPrefill(engine: *vk_engine.Engine, hple: *Hple, rows: []vk_engine.Engine.Advance, prompts: []const u32, stride: usize, n: usize) !void {
    engine.reset();
    for (rows, 0..) |*row, lane| {
        try engine.prefillLane(hple, lane, prompts[stride * lane ..][0..n], .greedy);
        row.* = .{ .lane = lane, .token = (try engine.sequence(lane)).winner() };
    }
}

fn vulkanBatchStep(engine: *vk_engine.Engine, hple: *Hple, rows: []vk_engine.Engine.Advance) !void {
    try engine.stepActive(hple, rows);
    for (rows) |*row| row.token = (try engine.sequence(row.lane)).winner();
}

fn benchVulkanBatch(out: *Writer, io: std.Io, a: Allocator, opt: Options, ids: []const u32, vocab: usize, engine: *vk_engine.Engine, hple: *Hple) !void {
    const prompts = try batchPrompts(a, ids, vocab);
    defer a.free(prompts);
    var rows: [shape.batch_width]vk_engine.Engine.Advance = undefined;
    for (0..opt.warmup) |_| {
        try vulkanBatchPrefill(engine, hple, &rows, prompts, ids.len, @min(ids.len, 8));
        for (0..@min(opt.decode_tokens, 2)) |_| try vulkanBatchStep(engine, hple, &rows);
    }
    const emitted: f64 = @floatFromInt(opt.decode_tokens * rows.len);
    var rates: f64 = 0;
    for (0..opt.runs) |i| {
        try vulkanBatchPrefill(engine, hple, &rows, prompts, ids.len, ids.len);
        const start = Clock.now(io, .awake);
        for (0..opt.decode_tokens) |_| try vulkanBatchStep(engine, hple, &rows);
        const rate = emitted / elapsed(io, start);
        rates += rate;
        try out.print("run {d}: {d:.2} aggregate decode tok/s (wall)\n", .{ i + 1, rate });
        try out.flush();
    }
    try out.print("mean (B={d}, {d} prompt, {d} decode per lane): {d:.2} aggregate decode tok/s (wall)\n", .{ rows.len, ids.len, opt.decode_tokens, rates / @as(f64, @floatFromInt(opt.runs)) });
}

fn benchBatch(out: *Writer, io: std.Io, a: Allocator, opt: Options, ids: []const u32, vocab: usize, engine: *Engine, hple: *Hple) !void {
    const width = shape.batch_width;
    const prompts = try batchPrompts(a, ids, vocab);
    defer a.free(prompts);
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
    if (@import("observability.zig").peakRssBytes()) |bytes| {
        try out.print("peak RSS: {d} bytes ({d:.3} GB)\n", .{ bytes, @as(f64, @floatFromInt(bytes)) / 1e9 });
    }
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
    try t.expectEqualStrings("code", (try Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--prompt", "code", "--tokenizer", "tok" })).prompt.?);
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--prompt", "code", "--prompt-tokens", "8" }));
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--prompt", "code", "--prompt-ids", "1" }));
    try t.expectError(error.InvalidArguments, Options.parse(.tokenize, &.{ "--tokenizer", "t", "--prompt", "text", "--prompt", "other" }));
    try t.expect((try Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--profile" })).profile);
    const batched = try Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--batch-size", "4", "--no-lookahead" });
    try t.expectEqual(@as(usize, 4), batched.batch_size);
    try t.expect(!batched.lookahead);
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--batch-size", "4", "--profile" }));
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--hple", "h", "--verify-router" }));
    try t.expectError(error.InvalidArguments, Options.parse(.run, &.{ "--model", "m", "--hple", "h", "--prompt-ids", "1", "--profile" }));
    try t.expectError(error.InvalidArguments, parseIds(t.allocator, "1,2,"));
    const spec = try Options.parse(.run, &.{ "--model", "m", "--hple", "h", "--prompt-ids", "1", "--speculative", "tree" });
    try t.expectEqual(spec_cli.DraftMode.tree, spec.speculative_mode.?);
    try t.expectEqual(@as(usize, 4), spec.draft_tokens);
    try t.expectError(error.InvalidArguments, Options.parse(.run, &.{ "--model", "m", "--prompt-ids", "1", "--speculative", "tree", "--image", "x" }));
    try t.expectError(error.InvalidArguments, Options.parse(.run, &.{ "--model", "m", "--prompt-ids", "1", "--speculative", "sam", "--temperature", "0.1" }));
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--draft-tokens", "1" }));
    try t.expectError(error.InvalidArguments, Options.parse(.vision, &.{ "--model", "m", "--image", "x", "--video", "y,z", "--output", "f" }));
    try t.expectEqualStrings("f", (try Options.parse(.vision, &.{ "--model", "m", "--image", "x", "--output", "f" })).output.?);
}

test "backend selection has platform defaults and never rewrites explicit requests" {
    const t = std.testing;
    try t.expectEqual(Backend.Resolved.metal, Backend.auto.resolve(.macos));
    try t.expectEqual(Backend.Resolved.vulkan, Backend.auto.resolve(.linux));
    try t.expectEqual(Backend.Resolved.vulkan, Backend.auto.resolve(.windows));
    const selected = try Options.parse(.info, &.{ "--backend", "vulkan" });
    try t.expectEqual(Backend.Resolved.vulkan, selected.backend.resolve(.macos));
    try t.expectEqual(Backend.Resolved.metal, Backend.metal.resolve(.linux));
    try t.expectError(error.InvalidArguments, Options.parse(.info, &.{ "--backend", "unknown" }));
    try t.expectError(error.InvalidArguments, Options.parse(.info, &.{ "--backend", "auto", "--backend", "metal" }));
    try t.expectEqualStrings("x", (try Options.parse(.info, &.{ "--model", "x" })).model.?);
    try t.expectError(error.InvalidArguments, Options.parse(.info, &.{ "--hple", "x" }));
    try t.expectError(error.InvalidArguments, Options.parse(.tokenize, &.{ "--tokenizer", "t", "--prompt", "hi", "--backend", "auto" }));
}

test "run and bench retain greedy defaults and single-lane bench can opt into sampling" {
    const t = std.testing;
    try t.expectEqual(0, (try Options.parse(.run, &.{ "--model", "m", "--prompt-ids", "1" })).temperature);
    try t.expectEqual(0, (try Options.parse(.bench, &.{ "--model", "m" })).temperature);
    try t.expectEqual(0.5, (try Options.parse(.bench, &.{ "--model", "m", "--temperature", "0.5" })).temperature);
    try t.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "--model", "m", "--temperature", "1", "--profile" }));
}

test "nucleus sampler retains the highest probability tie in token order" {
    var choices: [3]sampling.Candidate = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    const id = try sample(&choices, &.{ 99, 99, -42 }, .{ .temperature = 1, .top_p = 0.1 }, rng.random());
    try std.testing.expectEqual(@as(u32, 0), id);
}
