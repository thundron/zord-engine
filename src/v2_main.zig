const std = @import("std");
const v2 = @import("v2");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;
const ValueId = v2.ir.ValueId;

// libzord uses this src/-rooted entry adapter so the exported functions and
// all relative imports share the same v2 and IR module identity.
const engine = @import("v2_root.zig");
const v2_serve = @import("v2_serve.zig");
pub const ir = engine.ir;
pub const quant_codec = engine.quant_codec;
pub const caps = engine.caps;
pub const pal = engine.pal;
pub const device = engine.device;
pub const host = engine.host;
pub const source = engine.source;
pub const compiler = engine.compiler;
pub const runtime = engine.runtime;
pub const verdict_cache = engine.verdict_cache;

comptime {
    if (@import("builtin").output_mode == .Lib) _ = @import("app/c_abi.zig");
}

test {
    if (@import("v2_entry_options").test_ptx) {
        _ = @import("core/codegen/ptx_test.zig");
    } else {
        _ = engine;
        _ = v2_serve;
    }
}

const usage =
    \\Usage: zord-v2 COMMAND [MODEL | --model MODEL] [OPTIONS]
    \\  probe                     Query the selected device and capability provenance.
    \\  inspect MODEL             Show source format and graph I/O (does not open a device).
    \\  plan | compile MODEL      Print an in-memory compilation summary; no artifact file.
    \\  tune MODEL                Set up a session and report measured tuning statistics.
    \\  run-onnx MODEL            Execute a static ONNX graph and print first output's top 5.
    \\  run-gguf MODEL.gguf       Greedy GGUF prefill and decode; prints generated IDs.
    \\  run | bench MODEL         Select incremental decode or static graph execution.
    \\  chat MODEL                Tokenized single-turn (--prompt) or interactive REPL chat.
    \\  serve MODEL               OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health).
    \\
    \\Options:
    \\  --backend auto|metal|vulkan|cpu  Default auto (not used by inspect).
    \\  --tokenizer DIR|FILE             Hugging Face tokenizer.json (auto-detected if beside model).
    \\  --prompt TEXT                    Text prompt (requires tokenizer; prints decoded text).
    \\  --host ADDR --port N             Server bind address and port for serve (default 127.0.0.1:8000).
    \\  --temperature F --top-p F        Sampling defaults for chat/serve (0.0 = greedy).
    \\  --top-k N --min-p F              Top-k and min-p sampling filters for chat/serve.
    \\  --context N                     Compile-time context capacity (except probe/inspect).
    \\  --attention auto|single          Allow two-pass Split-K, or use one workgroup per head.
    \\  --profile-dispatches             Bench only: print lowered kernel counts and base barriers.
    \\  --prefill-chunk N                Incremental only: 0 auto, 1 streaming, 2–128 tiled.
    \\  --kv-dtype f16|bf16|f32          Incremental attention cache storage (default: f32).
    \\  --decode-mode incremental|replay Safetensors only; default incremental.
    \\  --budget-s N                     Tuning budget (0..120, tune: 60, run/bench: 0).
    \\  --cache FILE                     Load and atomically replace a verdict snapshot.
    \\  --runs N --warmup N              Runs: 1/0 warmups; bench: 3/1. Warmups excluded.
    \\  --logits-out FILE                Last measured result, flat little-endian f32, no header.
    \\  --input-seed N                   Static graph seed (default 42). Floating inputs use
    \\                                   SplitMix64 (advance by 0x9e3779b97f4a7c15 per element),
    \\                                   high byte minus 128, divided by 128, in graph input
    \\                                   order. Integer/bool inputs are zero. Same input each run.
    \\                                   For one symbolic rank-4 ONNX input, unset extents
    \\                                   default to NCHW [1,3,224,224].
    \\  For GGUF, pass the .gguf file itself, not its parent directory.
    \\  --gguf-embedding-norm rms        Add an unweighted embedding RMSNorm.
    \\  --gguf-post-norm-epsilon FLOAT    Override epsilon for post-sublayer RMSNorm.
    \\  --gguf-rope all|swa-only          Restrict RoPE to sliding-window layers (default all).
    \\  --gguf-rope-layout adjacent|split-half (default adjacent).
    \\  --prompt-ids ID,ID,...           GGUF or structural Safetensors prompt (default 0).
    \\  --max-tokens N                    Greedy IDs (default 1; alias --decode-tokens).
    \\                                   No tokenizer or EOS handling. Incremental pp counts
    \\                                   prompt rows; tg counts steps after the first generated
    \\                                   ID. Includes on-device greedy ID readback, not logit dump.
    \\                                   Replay processes prompt size + N - 1 rows per ID, including
    \\                                   causal padding; pp is first replay latency, tg is later
    \\                                   replay throughput (including full-logit readback).
    \\                                   --logits-out writes only the final vocabulary row.
    \\
;

const Backend = enum { auto, metal, vulkan, cpu };
const Attention = enum { auto, single };
const DecodeMode = enum { incremental, replay };
const Command = enum {
    probe,
    inspect,
    plan,
    compile,
    tune,
    @"run-onnx",
    @"run-gguf",
    run,
    bench,
    chat,
    serve,

    fn runs(self: Command) bool {
        return switch (self) {
            .@"run-onnx", .@"run-gguf", .run, .bench, .chat, .serve => true,
            else => false,
        };
    }
};

const Options = struct {
    const Key = enum {
        model,
        backend,
        context,
        attention,
        @"profile-dispatches",
        @"prefill-chunk",
        @"kv-dtype",
        @"decode-mode",
        @"budget-s",
        cache,
        runs,
        warmup,
        @"logits-out",
        seed,
        @"prompt-ids",
        prompt,
        tokenizer,
        host,
        port,
        temperature,
        @"top-p",
        @"top-k",
        @"min-p",
        @"max-tokens",
        @"gguf-embedding-norm",
        @"gguf-post-norm-epsilon",
        @"gguf-rope",
        @"gguf-rope-layout",
    };

    model: ?[]const u8 = null,
    backend: Backend = .auto,
    context: ?u32 = null,
    attention: ?Attention = null,
    profile_dispatches: bool = false,
    prefill_chunk: ?u8 = null,
    kv_dtype: ?v2.compiler.KvDType = null,
    decode_mode: ?DecodeMode = null,
    budget_s: u32,
    cache: ?[]const u8 = null,
    runs: u32,
    warmup: u32,
    logits_out: ?[]const u8 = null,
    seed: ?u64 = null,
    prompt_ids: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    tokenizer: ?[]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8000,
    sampling: v2_serve.Sampling = .{},
    max_tokens: ?u32 = null,
    gguf_decode: v2.source.GgufDecodeOptions = .{},

    fn parse(cmd: Command, args: []const [:0]const u8) !Options {
        var opt: Options = .{
            .budget_s = if (cmd == .tune) 60 else 0,
            .runs = if (cmd == .bench) 3 else 1,
            .warmup = if (cmd == .bench) 1 else 0,
        };
        var seen: std.EnumSet(Key) = .empty;
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (arg.len == 0) return error.InvalidArguments;
            if (arg[0] != '-') {
                if (opt.model != null or cmd == .probe) return error.InvalidArguments;
                opt.model = arg;
                seen.insert(.model);
                continue;
            }
            if (!std.mem.startsWith(u8, arg, "--")) return error.InvalidArguments;
            const key = if (eql(arg, "--decode-tokens")) .@"max-tokens" else if (eql(arg, "--input-seed")) .seed else std.meta.stringToEnum(Key, arg[2..]) orelse return error.InvalidArguments;
            const allowed = switch (key) {
                .model => cmd != .probe,
                .backend => cmd != .inspect,
                .context => cmd != .probe and cmd != .inspect,
                .@"budget-s", .cache => cmd == .tune or cmd.runs(),
                .runs, .warmup, .@"logits-out" => cmd.runs(),
                .seed => cmd.runs() and cmd != .@"run-gguf",
                .@"prompt-ids", .@"max-tokens", .@"prefill-chunk", .attention, .@"kv-dtype" => cmd.runs() and cmd != .@"run-onnx",
                .prompt => cmd == .run or cmd == .@"run-gguf" or cmd == .bench or cmd == .chat,
                .tokenizer => cmd == .run or cmd == .@"run-gguf" or cmd == .bench or cmd == .chat or cmd == .serve,
                .host, .port => cmd == .serve,
                .temperature, .@"top-p", .@"top-k", .@"min-p" => cmd == .chat or cmd == .serve,
                .@"decode-mode" => cmd == .run or cmd == .bench,
                .@"profile-dispatches" => cmd == .bench,
                .@"gguf-embedding-norm", .@"gguf-post-norm-epsilon", .@"gguf-rope", .@"gguf-rope-layout" => cmd != .probe and cmd != .@"run-onnx",
            };
            if (!allowed or seen.contains(key)) return error.InvalidArguments;
            seen.insert(key);
            if (key == .@"profile-dispatches") {
                opt.profile_dispatches = true;
                continue;
            }
            i += 1;
            if (i == args.len) return error.InvalidArguments;
            const val = args[i];
            if (val.len == 0 or val[0] == '-') return error.InvalidArguments;
            switch (key) {
                .model => opt.model = val,
                .backend => opt.backend = std.meta.stringToEnum(Backend, val) orelse return error.InvalidArguments,
                .context => opt.context = try nonzero(u32, val),
                .attention => opt.attention = std.meta.stringToEnum(Attention, val) orelse return error.InvalidArguments,
                .@"profile-dispatches" => unreachable,
                .@"prefill-chunk" => {
                    const n = try decimal(u8, val);
                    if (n > v2.runtime.max_prefill_chunk) return error.InvalidArguments;
                    opt.prefill_chunk = n;
                },
                .@"kv-dtype" => opt.kv_dtype = std.meta.stringToEnum(v2.compiler.KvDType, val) orelse return error.InvalidArguments,
                .@"decode-mode" => opt.decode_mode = std.meta.stringToEnum(DecodeMode, val) orelse return error.InvalidArguments,
                .@"budget-s" => {
                    opt.budget_s = try decimal(u32, val);
                    if (opt.budget_s > 120) return error.InvalidArguments;
                },
                .cache => opt.cache = val,
                .runs => opt.runs = try nonzero(u32, val),
                .warmup => opt.warmup = try decimal(u32, val),
                .@"logits-out" => opt.logits_out = val,
                .seed => opt.seed = try decimal(u64, val),
                .@"prompt-ids" => opt.prompt_ids = val,
                .prompt => opt.prompt = val,
                .tokenizer => opt.tokenizer = val,
                .host => opt.host = val,
                .port => opt.port = try nonzero(u16, val),
                .temperature => {
                    const t = std.fmt.parseFloat(f32, val) catch return error.InvalidArguments;
                    if (!std.math.isFinite(t) or t < 0.0) return error.InvalidArguments;
                    opt.sampling.temperature = t;
                },
                .@"top-p" => {
                    const p = std.fmt.parseFloat(f32, val) catch return error.InvalidArguments;
                    if (!std.math.isFinite(p) or p <= 0.0 or p > 1.0) return error.InvalidArguments;
                    opt.sampling.top_p = p;
                },
                .@"top-k" => opt.sampling.top_k = try decimal(u32, val),
                .@"min-p" => {
                    const p = std.fmt.parseFloat(f32, val) catch return error.InvalidArguments;
                    if (!std.math.isFinite(p) or p < 0.0 or p > 1.0) return error.InvalidArguments;
                    opt.sampling.min_p = p;
                },
                .@"max-tokens" => opt.max_tokens = try nonzero(u32, val),
                .@"gguf-embedding-norm" => opt.gguf_decode.embedding_rms_norm = if (eql(val, "rms")) true else return error.InvalidArguments,
                .@"gguf-post-norm-epsilon" => {
                    const eps = std.fmt.parseFloat(f32, val) catch return error.InvalidArguments;
                    if (!std.math.isFinite(eps) or eps <= 0) return error.InvalidArguments;
                    opt.gguf_decode.post_norm_epsilon = eps;
                },
                .@"gguf-rope" => opt.gguf_decode.rope_swa_only = if (eql(val, "swa-only")) true else if (eql(val, "all")) false else return error.InvalidArguments,
                .@"gguf-rope-layout" => opt.gguf_decode.rope_layout = if (eql(val, "split-half")) .split_half else if (eql(val, "adjacent")) .adjacent else return error.InvalidArguments,
            }
        }
        if (cmd != .probe and opt.model == null) return error.InvalidArguments;
        if (opt.cache) |path| {
            if (eql(path, opt.model.?)) return error.InvalidArguments;
            if (opt.logits_out) |logits| if (eql(path, logits)) return error.InvalidArguments;
        }
        if (opt.logits_out) |path| if (eql(path, opt.model.?)) return error.InvalidArguments;
        return opt;
    }
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn decimal(comptime T: type, text: []const u8) !T {
    if (text.len == 0) return error.InvalidArguments;
    for (text) |c| if (c < '0' or c > '9') return error.InvalidArguments;
    return std.fmt.parseInt(T, text, 10) catch error.InvalidArguments;
}

fn nonzero(comptime T: type, text: []const u8) !T {
    const n = try decimal(T, text);
    if (n == 0) return error.InvalidArguments;
    return n;
}

// Zig's startup code also synthesizes a C `main` for non-C `root.main`
// in a static library. The unexported C-convention stub suppresses that
// synthesis, so a C consumer supplies the sole entry point.
pub const main = if (@import("builtin").output_mode == .Lib) libraryEntryStub else cliMain;
fn libraryEntryStub() callconv(.c) void {}

fn cliMain(init: std.process.Init) u8 {
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(init.io, &buf);
    execute(init, &stdout.interface) catch |err| {
        stdout.interface.flush() catch {};
        var err_buf: [4096]u8 = undefined;
        var stderr = Io.File.stderr().writerStreaming(init.io, &err_buf);
        stderr.interface.print("zord-v2: {s}\n", .{@errorName(err)}) catch {};
        if (err == error.InvalidArguments) stderr.interface.writeAll(usage) catch {};
        if (err == error.NoSafetensorsShards) stderr.interface.writeAll("For GGUF, pass the primary .gguf file directly, not its parent directory.\n") catch {};
        stderr.interface.flush() catch {};
        return if (err == error.InvalidArguments) 2 else 1;
    };
    stdout.interface.flush() catch return 1;
    return 0;
}

fn execute(init: std.process.Init, out: *Writer) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 1 and (eql(args[1], "--help") or eql(args[1], "help"))) {
        if (args.len != 2) return error.InvalidArguments;
        return out.writeAll(usage);
    }
    if (args.len < 2) return error.InvalidArguments;
    const cmd = std.meta.stringToEnum(Command, args[1]) orelse return error.InvalidArguments;
    const opt = try Options.parse(cmd, args[2..]);
    const a = init.gpa;
    if (cmd == .probe) {
        const dev = try openDevice(a, opt.backend);
        defer dev.deinit();
        return printCaps(out, try dev.queryCaps());
    }
    const load_start = nowNs();
    var src = try v2.source.loadWithOptions(a, init.io, opt.model.?, .{
        .onnx_default_shape = &.{ 1, 3, 224, 224 },
        .gguf_decode = opt.gguf_decode,
    });
    defer src.deinit();
    if (cmd == .inspect) return inspect(a, out, &src, nowNs() -| load_start);
    if (src.topology) |topology| if (topology.kind != .text) return error.InspectionOnlyTopology;
    if (opt.cache) |path| try protectSource(a, init.io, opt.model.?, src.paths, path);
    if (opt.logits_out) |path| try protectSource(a, init.io, opt.model.?, src.paths, path);
    if (cmd == .@"run-onnx" and src.format != .onnx) return error.ExpectedOnnx;
    if (cmd == .@"run-gguf" and (src.format != .gguf or src.decode == null)) return error.ExpectedGgufDecode;
    const prefix = if (cmd.runs() and src.format == .safetensors) try PrefixGraph.fromSource(&src) else null;
    const incremental = prefix != null and opt.decode_mode != .replay;
    if (opt.decode_mode != null and prefix == null) return error.InvalidArguments;
    const vocab: ?u32 = if (prefix) |graph| graph.vocab else if (cmd.runs() and src.decode != null) src.decode.?.vocab else null;
    if (cmd.runs()) {
        if (vocab != null and opt.seed != null) return error.InvalidArguments;
        if (vocab == null and (opt.prompt_ids != null or opt.max_tokens != null)) return error.InvalidArguments;
        if ((opt.attention != null or opt.prefill_chunk != null or opt.kv_dtype != null) and src.decode == null and !incremental) return error.InvalidArguments;
    }

    if (opt.prompt != null and opt.prompt_ids != null) return error.InvalidArguments;
    var loaded_tok: ?v2_serve.LoadedTokenizer = if (cmd == .chat or cmd == .serve or opt.prompt != null or opt.tokenizer != null)
        try v2_serve.LoadedTokenizer.load(a, init.io, opt.model.?, opt.tokenizer)
    else
        null;
    defer if (loaded_tok) |*lt| lt.deinit();

    const prompt: []u32 = if (cmd == .chat or cmd == .serve)
        &.{}
    else if (vocab) |n| blk: {
        if (opt.prompt) |text| {
            const ids = try loaded_tok.?.tok.encode(a, text);
            for (ids) |id| if (id >= n) {
                a.free(ids);
                return error.TokenOutsideVocabulary;
            };
            break :blk ids;
        }
        break :blk try parsePrompt(a, opt.prompt_ids orelse "0", n);
    } else &.{};
    defer if (prompt.len != 0) a.free(prompt);
    const tokens = opt.max_tokens orelse if (cmd == .chat) @as(u32, 512) else 1;
    var capacity = opt.context orelse if (cmd == .chat or cmd == .serve) @as(u32, 4096) else 256;
    if (src.decode) |decode| {
        const required = if (cmd.runs() and cmd != .chat and cmd != .serve)
            try std.math.add(u32, std.math.cast(u32, prompt.len) orelse return error.ContextExceeded, tokens - 1)
        else
            0;
        const limit = decode.context orelse std.math.maxInt(u32);
        capacity = opt.context orelse if (cmd == .chat or cmd == .serve) @min(limit, 4096) else if (cmd.runs()) required else @min(limit, 128);
        if (capacity == 0 or capacity > limit or capacity < required) return error.ContextExceeded;
    }

    const prefix_length = if (prefix != null and cmd != .chat and cmd != .serve) try prefixLength(prompt.len, tokens, opt.context) else null;
    if (prefix_length) |n| capacity = opt.context orelse n;
    const sequence = if (incremental) 1 else prefix_length;
    const compile_options: v2.compiler.Options = .{ .context = capacity, .sequence = sequence, .incremental = incremental, .kv_dtype = opt.kv_dtype orelse .f32 };

    const dev = try openDevice(a, opt.backend);
    defer dev.deinit();
    const device_caps = try dev.queryCaps();
    const compile_start = nowNs();
    var program = try v2.compiler.compile(a, &src.graph, device_caps, compile_options);
    defer program.deinit();
    const compile_ns = nowNs() -| compile_start;
    if (cmd == .plan or cmd == .compile) {
        var kernels: usize = 0;
        for (program.kernels) |kernel| {
            if (kernel != null) kernels += 1;
        }
        try out.print("{s}: format={s} backend={s} nodes={d}->{d} values={d}->{d} kernels={d}\n", .{
            @tagName(cmd),                            @tagName(src.format),                    @tagName(device_caps.fingerprint.backend),
            src.graph.nodes.items.len,                program.rewritten.graph.nodes.items.len, src.graph.values.items.len,
            program.rewritten.graph.values.items.len, kernels,
        });
        return out.print("context={d} scratch_bytes={d} scratch_alignment={d} steps={d} placement_nodes={d}\ncompile_ns={d}\n", .{
            capacity,                    program.scratch.arena.bytes, program.scratch.arena.alignment, program.scratch.steps.len,
            program.placement.nodes.len, compile_ns,
        });
    }

    if (opt.profile_dispatches) {
        var histogram: std.StringHashMapUnmanaged(usize) = .empty;
        defer histogram.deinit(a);
        for (program.kernels) |maybe| if (maybe) |k| {
            const name = if (k.expression) |expr| @tagName(expr) else if (k.extra) |extra| @tagName(extra) else if (k.factorized_scan != null) "factorized_scan" else if (k.codegen != null) @tagName(k.codegen.?) else switch (k.spec) {
                .tensor => |t| @tagName(t),
                .elementwise => |e| @tagName(e.op),
                else => @tagName(k.spec),
            };
            const entry = try histogram.getOrPut(a, name);
            if (!entry.found_existing) entry.value_ptr.* = 0;
            entry.value_ptr.* += 1;
        };
        var it = histogram.iterator();
        while (it.next()) |entry| try out.print("kernel {s}: {d}\n", .{ entry.key_ptr.*, entry.value_ptr.* });
    }

    var cache = v2.verdict_cache.VerdictCache.init(a);
    defer cache.deinit();
    if (opt.cache) |path| {
        const start = nowNs();
        try loadCache(a, init.io, &cache, path);
        try out.print("cache_load_ns={d} loaded_entries={d}\n", .{ nowNs() -| start, cache.count() });
    }
    try out.print("format={s} backend={s} compile_ns={d}\n", .{ @tagName(src.format), @tagName(device_caps.fingerprint.backend), compile_ns });
    if (cmd.runs() and (src.decode != null or incremental)) {
        const inputs: v2.runtime.SequenceInputs = if (prefix) |graph|
            .{ .token = graph.token, .position = graph.position, .logits = graph.logits, .vocab = graph.vocab }
        else blk: {
            const d = src.decode.?;
            break :blk .{ .token = d.token, .position = d.position, .logits = d.logits, .vocab = d.vocab };
        };
        if (cmd == .chat or cmd == .serve) {
            const selected_chunk = opt.prefill_chunk orelse 0;
            const prefill_chunk: u8 = if (selected_chunk != 0) selected_chunk else blk: {
                var chunk = defaultPrefillChunk(&src, dev, 64);
                const stride = try v2.compiler.bindingStride(program.scratch.arena.bytes);
                while (chunk > 1 and stride > dev.storageLimit() / chunk) chunk /= 2;
                break :blk chunk;
            };
            var session = try v2.runtime.Session.init(a, dev, &program, &src, .{
                .sequence_inputs = if (src.decode == null) inputs else null,
                .cache = &cache,
                .budget_s = opt.budget_s,
                .prefill_chunk = prefill_chunk,
                .prefill_rows_hint = 64,
                .greedy = true,
                .split_decode = opt.attention != .single,
            });
            defer session.deinit();
            if (cmd == .chat) {
                try v2_serve.runChat(a, init.io, out, &session, inputs, &loaded_tok.?, opt.prompt, tokens, capacity, opt.sampling);
            } else {
                const model_id = std.fs.path.basename(opt.model.?);
                try v2_serve.runServer(a, init.io, out, &session, inputs, &loaded_tok.?, .{
                    .host = opt.host,
                    .port = opt.port,
                    .model_id = model_id,
                    .max_context = capacity,
                    .sampling = opt.sampling,
                });
            }
        } else {
            try runDecode(a, init.io, out, dev, &program, &src, &cache, opt, inputs, prompt, tokens, if (loaded_tok) |*lt| lt else null);
        }
    } else {
        const setup_start = nowNs();
        var session = try v2.runtime.Session.init(a, dev, &program, &src, .{ .cache = &cache, .budget_s = opt.budget_s });
        defer session.deinit();
        try reportSetup(out, &session, nowNs() -| setup_start);
        if (prefix) |graph| {
            try runPrefix(a, init.io, out, &session, graph, opt, prompt, tokens, sequence.?);
        } else if (cmd.runs()) {
            try runStatic(a, init.io, out, &session, &src.graph, opt);
        }
    }
    if (opt.cache) |path| {
        const bytes = try cache.toBytes(a);
        defer a.free(bytes);
        try writeAtomic(init.io, path, bytes);
        try out.print("cache_entries={d}\n", .{cache.count()});
    }
}

fn openDevice(a: Allocator, backend: Backend) !v2.device.Device {
    return v2.runtime.openDevice(a, switch (backend) {
        .auto => .auto,
        .metal => .metal,
        .vulkan => .vulkan,
        .cpu => .cpu,
    });
}

fn reportSetup(out: *Writer, session: *const v2.runtime.Session, setup_ns: u64) !void {
    const tuning = session.tuning;
    try out.print("setup_ns={d} tuning_ns={d} hits={d} measured={d} skipped={d}\n", .{ setup_ns, tuning.elapsed_ns, tuning.hits, tuning.measured, tuning.skipped });
}

fn nowNs() u64 {
    return v2.host.clock.nowNs();
}

fn printCaps(out: *Writer, device_caps: v2.caps.DeviceCaps) !void {
    const fingerprint = device_caps.fingerprint;
    try out.print("backend={s} device_index={d} arch_hash={x} driver_hash={x} compiler_hash={x}\n", .{
        @tagName(fingerprint.backend), fingerprint.device_index,  fingerprint.arch_hash,
        fingerprint.driver_hash,       fingerprint.compiler_hash,
    });
    inline for (.{ "compute_units", "warp_size", "max_workgroup_threads", "shared_mem_bytes", "vram_bytes", "unified_memory", "supports_fp16", "supports_bf16", "supports_int_dot4", "supports_hw_fp8", "supports_hw_fp4", "supports_subgroups", "supports_external_mem_p2p", "dram_bw_gbs", "l2_bw_gbs", "shared_bw_gbs", "launch_overhead_us", "graph_launch_overhead_us", "fp16_tflops" }) |field| {
        const cap = @field(device_caps, field);
        try out.print("{s}={any} ({s})\n", .{ field, cap.value, @tagName(cap.provenance) });
    }
}

fn inspect(a: Allocator, out: *Writer, src: *const v2.source.Source, load_ns: u64) !void {
    const graph = &src.graph;
    try out.print("format={s} nodes={d} values={d} inputs={d} outputs={d}\n", .{
        @tagName(src.format), graph.nodes.items.len, graph.values.items.len, graph.graph_inputs.items.len, graph.graph_outputs.items.len,
    });
    if (src.topology) |topology| {
        const map_start = nowNs();
        var table = try src.mapWeights(a);
        defer table.deinit();
        const bound = try table.verifyBindings();
        const mmap_ns = nowNs() -| map_start;
        var mapped_tensors: usize = 0;
        for (src.bindings) |binding| if (binding == .file_range) {
            mapped_tensors += 1;
        };
        try out.print("topology={s} layers={d} bound_tensors={d} mapped_tensors={d} ssa=verified load_verify_ns={d} mmap_validate_ns={d}\n", .{
            @tagName(topology.kind), topology.layers, bound, mapped_tensors, load_ns, mmap_ns,
        });
    }
    for (graph.graph_inputs.items) |id| try printTensor(out, "input", graph.values.items[id]);
    for (graph.graph_outputs.items) |id| try printTensor(out, "output", graph.values.items[id]);
    if (src.decode) |decode| {
        try out.print("decode token={d} position={d} logits={d} vocab={d}", .{ decode.token, decode.position, decode.logits, decode.vocab });
        if (decode.context) |n| try out.print(" context={d}", .{n});
        try out.writeByte('\n');
    }
}

fn printTensor(out: *Writer, role: []const u8, desc: v2.ir.TensorDesc) !void {
    try out.print("{s} {d}: {s} [", .{ role, desc.id, @tagName(desc.dtype) });
    for (desc.shape.slice(), 0..) |dim, i| {
        if (i != 0) try out.writeByte(',');
        switch (dim) {
            .static => |n| try out.print("{d}", .{n}),
            .symbolic => |sym| try out.print("${d}", .{sym}),
        }
    }
    try out.writeAll("]\n");
}

fn loadCache(a: Allocator, io: Io, cache: *v2.verdict_cache.VerdictCache, path: []const u8) !void {
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer a.free(bytes);
    try cache.fromBytes(bytes);
}

fn matchingStat(x: Io.File.Stat, y: Io.File.Stat) bool {
    return x.inode == y.inode and x.kind == y.kind and x.size == y.size;
}

/// The selected source and all of its shards are read-only, even if an output
/// is spelled using a different relative path or an alias of a source file.
fn protectSource(a: Allocator, io: Io, model_path: []const u8, shards: []const []const u8, dest: []const u8) !void {
    const dir = Io.Dir.cwd();
    const dest_stat = dir.statFile(io, dest, .{}) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    if (dest_stat.kind != .file) return error.InvalidOutputPath;
    const source_stat = try dir.statFile(io, model_path, .{});
    if (matchingStat(dest_stat, source_stat)) return error.ReadOnlyModel;
    for (shards) |path| if (matchingStat(dest_stat, try dir.statFile(io, path, .{}))) return error.ReadOnlyModel;
    if (source_stat.kind == .directory) {
        const path = try std.fs.path.join(a, &.{ model_path, "model.zgraph" });
        defer a.free(path);
        const manifest = dir.statFile(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => return,
            else => return err,
        };
        if (matchingStat(dest_stat, manifest)) return error.ReadOnlyModel;
    }
}

fn writeAtomic(io: Io, path: []const u8, bytes: []const u8) !void {
    var dest = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer dest.deinit(io);
    try dest.file.writeStreamingAll(io, bytes);
    try dest.replace(io);
}

fn parsePrompt(a: Allocator, text: []const u8, vocab: u64) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    var parts = std.mem.splitScalar(u8, text, ',');
    while (parts.next()) |part| {
        const id = try decimal(u32, part);
        if (id >= vocab) return error.TokenOutsideVocabulary;
        try ids.append(a, id);
    }
    return ids.toOwnedSlice(a);
}

const PrefixGraph = struct {
    token: ValueId,
    position: ?ValueId,
    logits: ValueId,
    vocab: u32,

    fn fromSource(src: *const v2.source.Source) !PrefixGraph {
        if (src.format != .safetensors or src.decode != null) return error.ExpectedStructuralSafetensors;
        // The frontend supplies a causal graph with symbolic sequence axis 0;
        // input order is token IDs followed by position IDs, when required.
        const inputs = src.graph.graph_inputs.items;
        const outputs = src.graph.graph_outputs.items;
        if (inputs.len < 1 or inputs.len > 2 or outputs.len != 1) return error.ExpectedStructuralSafetensors;
        const seq: v2.ir.Dim = .{ .symbolic = 0 };
        const values = src.graph.values.items;
        if (inputs.len == 2 and inputs[0] == inputs[1]) return error.InvalidPrefixInput;
        for (inputs) |id| {
            if (id >= values.len) return error.InvalidPrefixInput;
            const desc = values[id];
            if (desc.kind != .input or desc.dtype != .u32 or desc.shape.rank != 1 or !desc.shape.dims[0].eql(seq)) return error.InvalidPrefixInput;
        }
        if (outputs[0] >= values.len) return error.InvalidLogitsShape;
        const desc = values[outputs[0]];
        if (desc.dtype != .f32 or desc.shape.rank != 2 or !desc.shape.dims[0].eql(seq)) return error.InvalidLogitsShape;
        const vocab = switch (desc.shape.dims[1]) {
            .static => |n| std.math.cast(u32, n) orelse return error.InvalidLogitsShape,
            .symbolic => return error.InvalidLogitsShape,
        };
        if (vocab == 0) return error.InvalidLogitsShape;
        return .{ .token = inputs[0], .position = if (inputs.len == 2) inputs[1] else null, .logits = outputs[0], .vocab = vocab };
    }
};

fn prefixLength(prompt_len: usize, tokens: u32, context: ?u32) !u32 {
    if (prompt_len == 0 or tokens == 0) return error.InvalidArguments;
    const len = std.math.cast(u32, prompt_len) orelse return error.ContextExceeded;
    const required = std.math.add(u32, len, tokens - 1) catch return error.ContextExceeded;
    if (context) |cap| if (required > cap) return error.ContextExceeded;
    return required;
}

const Timing = struct {
    steps: u64 = 0,
    wall_ns: u128 = 0,
    submit_host_ns: u128 = 0,
    gpu_samples: u64 = 0,
    gpu_ns: u128 = 0,

    fn add(t: *Timing, measured: v2.device.SubmitTiming, wall_ns: u64) void {
        t.addRows(measured, wall_ns, 1);
    }

    fn addRows(t: *Timing, measured: v2.device.SubmitTiming, wall_ns: u64, rows: usize) void {
        t.steps += rows;
        t.wall_ns += wall_ns;
        t.submit_host_ns += measured.host_ns;
        if (measured.gpu_ns != 0) {
            t.gpu_ns += measured.gpu_ns;
            t.gpu_samples += 1;
        }
    }

    fn print(t: Timing, out: *Writer, label: []const u8, decoding: bool) !void {
        try out.print("{s}: steps={d} wall_ns={d} submit_host_ns={d} gpu_samples={d}", .{ label, t.steps, t.wall_ns, t.submit_host_ns, t.gpu_samples });
        if (t.gpu_samples != 0) try out.print(" gpu_ns={d}", .{t.gpu_ns});
        if (t.steps != 0 and t.wall_ns != 0) {
            const per_second = @as(f64, @floatFromInt(t.steps)) * 1e9 / @as(f64, @floatFromInt(t.wall_ns));
            if (decoding) try out.print(" tok/s={d:.3}", .{per_second}) else try out.print(" latency_ms={d:.6}", .{1000 / per_second});
        }
        try out.writeByte('\n');
    }
};

fn nextInput(state: *u64) f32 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    const n: i16 = @intCast(z >> 56);
    return @as(f32, @floatFromInt(n - 128)) / 128;
}

fn uploadStaticInputs(a: Allocator, session: *v2.runtime.Session, graph: *const v2.ir.Graph, seed: u64) !void {
    var state = seed;
    for (graph.graph_inputs.items) |id| {
        const desc = graph.values.items[id];
        const width = desc.dtype.byteSize() orelse return error.UnsupportedInputType;
        const elems = std.math.cast(usize, desc.shape.staticElems() orelse return error.StaticInputRequired) orelse return error.TensorTooLarge;
        const bytes = try a.alloc(u8, try std.math.mul(usize, elems, width));
        defer a.free(bytes);
        switch (desc.dtype) {
            .f32 => for (0..elems) |i| {
                std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(nextInput(&state)), .little);
            },
            .f16 => for (0..elems) |i| {
                std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(nextInput(&state)))), .little);
            },
            .bf16 => for (0..elems) |i| {
                const bits: u32 = @bitCast(nextInput(&state));
                std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @truncate(bits >> 16), .little);
            },
            .bool_, .i32, .u32, .i16, .u16, .i8, .u8 => @memset(bytes, 0),
            else => return error.UnsupportedInputType,
        }
        try session.upload(id, bytes);
    }
}

const Logits = struct {
    id: ValueId,
    dtype: v2.ir.DType,
    raw: []u8,
    values: []f32,

    fn init(a: Allocator, desc: v2.ir.TensorDesc) !Logits {
        const width: usize = switch (desc.dtype) {
            .f32 => 4,
            .f16, .bf16 => 2,
            else => return error.UnsupportedLogitsType,
        };
        const len = std.math.cast(usize, desc.shape.staticElems() orelse return error.StaticLogitsRequired) orelse return error.TensorTooLarge;
        if (len == 0) return error.EmptyLogits;
        const raw = try a.alloc(u8, try std.math.mul(usize, len, width));
        errdefer a.free(raw);
        return .{ .id = desc.id, .dtype = desc.dtype, .raw = raw, .values = try a.alloc(f32, len) };
    }

    fn deinit(self: Logits, a: Allocator) void {
        a.free(self.values);
        a.free(self.raw);
    }

    fn download(self: Logits, session: *v2.runtime.Session) !void {
        try session.download(self.id, self.raw);
        for (self.values, 0..) |*val, i| {
            val.* = switch (self.dtype) {
                .f32 => @bitCast(std.mem.readInt(u32, self.raw[i * 4 ..][0..4], .little)),
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, self.raw[i * 2 ..][0..2], .little)))),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, self.raw[i * 2 ..][0..2], .little)) << 16),
                else => unreachable,
            };
        }
    }

    fn dump(self: Logits, io: Io, path: []const u8) !void {
        if (self.dtype == .f32) return writeAtomic(io, path, self.raw);
        var dest = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
        defer dest.deinit(io);
        var buf: [8192]u8 = undefined;
        var file = dest.file.writerStreaming(io, &buf);
        for (self.values) |value| try file.interface.writeInt(u32, @bitCast(value), .little);
        try file.interface.flush();
        try dest.replace(io);
    }
};

fn runStatic(a: Allocator, io: Io, out: *Writer, session: *v2.runtime.Session, graph: *const v2.ir.Graph, opt: Options) !void {
    const output = if (graph.graph_outputs.items.len != 0) graph.graph_outputs.items[0] else return error.MissingGraphOutput;
    const logits = try Logits.init(a, graph.values.items[output]);
    defer logits.deinit(a);
    const seed = opt.seed orelse 42;
    try uploadStaticInputs(a, session, graph, seed);
    for (0..opt.warmup) |_| _ = try session.step();
    var timing: Timing = .{};
    for (0..opt.runs) |_| {
        const start = nowNs();
        const sample = try session.step();
        timing.add(sample, nowNs() -| start);
    }
    try logits.download(session);
    if (opt.logits_out) |path| try logits.dump(io, path);
    try out.print("seed={d} runs={d} warmup={d} logits={d} elements={d}\n", .{ seed, opt.runs, opt.warmup, output, logits.values.len });
    try timing.print(out, "graph step", false);
    try printTop5(out, logits.values);
}

fn printTop5(out: *Writer, values: []const f32) !void {
    const Score = struct { id: usize, value: f32 };
    var scores: [5]Score = undefined;
    var len: usize = 0;
    for (values, 0..) |value, id| {
        if (std.math.isNan(value)) continue;
        var at: usize = 0;
        while (at < len and scores[at].value >= value) : (at += 1) {}
        if (at == scores.len) continue;
        len = @min(len + 1, scores.len);
        var j = len - 1;
        while (j > at) : (j -= 1) scores[j] = scores[j - 1];
        scores[at] = .{ .id = id, .value = value };
    }
    if (len == 0) return error.AllLogitsNaN;
    try out.writeAll("top5:");
    for (scores[0..len]) |score| try out.print(" {d}:{d}", .{ score.id, score.value });
    try out.writeByte('\n');
}

fn argmax(values: []const f32) !u32 {
    var best: ?usize = null;
    for (values, 0..) |value, id| {
        if (std.math.isNan(value)) continue;
        if (best == null or value > values[best.?]) best = id;
    }
    return std.math.cast(u32, best orelse return error.AllLogitsNaN) orelse error.TokenOutsideVocabulary;
}

fn runPrefix(
    a: Allocator,
    io: Io,
    out: *Writer,
    session: *v2.runtime.Session,
    graph: PrefixGraph,
    opt: Options,
    prompt: []const u32,
    tokens: u32,
    sequence: u32,
) !void {
    // Native targets are little-endian, matching the runtime buffer ABI.
    const prefix = try a.alloc(u32, sequence);
    defer a.free(prefix);
    const generated = try a.alloc(u32, tokens);
    defer a.free(generated);
    const vocab: usize = graph.vocab;
    const logits = try a.alloc(f32, try std.math.mul(usize, sequence, vocab));
    defer a.free(logits);
    if (graph.position) |id| {
        const positions = try a.alloc(u32, sequence);
        defer a.free(positions);
        for (positions, 0..) |*pos, i| pos.* = @intCast(i);
        try session.upload(id, std.mem.sliceAsBytes(positions));
    }

    var pp: Timing = .{};
    var tg: Timing = .{};
    const iterations = @as(u64, opt.warmup) + opt.runs;
    var run: u64 = 0;
    while (run < iterations) : (run += 1) {
        @memcpy(prefix[0..prompt.len], prompt);
        // Token 0 fills unused rows. Causality keeps them from affecting the
        // current row; successive replays replace padding with generated IDs.
        @memset(prefix[prompt.len..], 0);
        const measured = run >= opt.warmup;
        for (generated, prompt.len - 1..) |*next, row| {
            const start = if (measured) nowNs() else 0;
            try session.upload(graph.token, std.mem.sliceAsBytes(prefix));
            const sample = try session.step();
            try session.download(graph.logits, std.mem.sliceAsBytes(logits));
            next.* = try argmax(logits[row * vocab ..][0..vocab]);
            if (row + 1 < prefix.len) prefix[row + 1] = next.*;
            if (measured) {
                const phase = if (row == prompt.len - 1) &pp else &tg;
                phase.add(sample, nowNs() -| start);
            }
        }
    }
    if (opt.logits_out) |path| try writeAtomic(io, path, std.mem.sliceAsBytes(logits[logits.len - vocab ..]));
    try out.print("mode=full-prefix-replay sequence={d} prompt_tokens={d} runs={d} warmup={d}\nids:", .{ sequence, prompt.len, opt.runs, opt.warmup });
    for (generated) |id| try out.print(" {d}", .{id});
    try out.writeByte('\n');
    try pp.print(out, "pp", false);
    try tg.print(out, "tg", true);
}

fn runDecode(
    a: Allocator,
    io: Io,
    out: *Writer,
    dev: v2.device.Device,
    program: *const v2.compiler.Program,
    src: *const v2.source.Source,
    cache: *v2.verdict_cache.VerdictCache,
    opt: Options,
    decode: v2.runtime.SequenceInputs,
    prompt: []const u32,
    tokens: u32,
    loaded_tok: ?*const v2_serve.LoadedTokenizer,
) !void {
    const generated = try a.alloc(u32, tokens);
    defer a.free(generated);
    var pp: Timing = .{};
    var tg: Timing = .{};
    // Reset sequence state between runs, not weights or prepared kernels.
    const setup_start = nowNs();
    const selected_chunk = opt.prefill_chunk orelse 0;
    const prefill_chunk: u8 = if (selected_chunk != 0) selected_chunk else blk: {
        var chunk = defaultPrefillChunk(src, dev, prompt.len);
        const stride = try v2.compiler.bindingStride(program.scratch.arena.bytes);
        while (chunk > 1 and stride > dev.storageLimit() / chunk) chunk /= 2;
        break :blk chunk;
    };
    var session = try v2.runtime.Session.init(a, dev, program, src, .{
        .sequence_inputs = if (src.decode == null) decode else null,
        .cache = cache,
        .budget_s = opt.budget_s,
        .prefill_chunk = prefill_chunk,
        .prefill_rows_hint = prompt.len,
        .greedy = true,
        .split_decode = opt.attention != .single,
    });
    defer session.deinit();
    try session.preparePrefill(prompt.len);
    try reportSetup(out, &session, nowNs() -| setup_start);
    if (opt.profile_dispatches) {
        var barriers: usize = 0;
        for (session.dispatches[0..session.dispatch_count]) |dispatch| barriers += @intFromBool(dispatch.barrier_before);
        try out.print("base_decode_dispatches={d} base_dependency_barriers={d}\n", .{ session.dispatch_count, barriers });
    }
    try out.flush();
    const iterations = @as(u64, opt.warmup) + opt.runs;
    var i: u64 = 0;
    while (i < iterations) : (i += 1) {
        if (i != 0) session.reset();
        var ignored_pp: Timing = .{};
        var ignored_tg: Timing = .{};
        const measured = i >= opt.warmup;
        try decodeOnce(&session, decode.token, decode.position, prompt, generated, if (measured) &pp else &ignored_pp, if (measured) &tg else &ignored_tg);
    }
    if (opt.logits_out) |path| {
        var desc = program.rewritten.graph.values.items[program.rewritten.value_map[decode.logits]];
        desc.id = decode.logits;
        const logits = try Logits.init(a, desc);
        defer logits.deinit(a);
        try logits.download(&session);
        try logits.dump(io, path);
    }
    try out.print("mode=incremental prompt_tokens={d} prefill_chunk={d} attention={s} runs={d} warmup={d}\n", .{
        prompt.len,                                                        if (session.prefill_plan != null and prompt.len > session.prefill_chunk) session.prefill_chunk else 0,
        if (session.split_kernels.items.len == 0) "single" else "split-k", opt.runs,
        opt.warmup,
    });
    try out.print("decode_dispatches={d} prepared={any} host_gathers={d} prefill_tile_dispatches={d}\nids:", .{
        session.decodeDispatchCount(),                     session.prepared != null, session.mapped_gathers.items.len,
        if (session.prefill_plan) |plan| plan.used else 0,
    });
    for (generated) |id| try out.print(" {d}", .{id});
    try out.writeByte('\n');
    if (loaded_tok) |lt| {
        const text = try lt.tok.decode(a, generated);
        defer a.free(text);
        try out.print("text: {s}\n", .{text});
    }
    try pp.print(out, "pp", true);
    try tg.print(out, "tg", true);
}

fn defaultPrefillChunk(src: *const v2.source.Source, dev: v2.device.Device, len: usize) u8 {
    if (src.decode == null or dev.kind() == .cpu or len <= 8) return 0;
    if (src.format == .gguf and len >= 32) {
        if (dev.kind() == .metal and len > v2.runtime.max_prefill_chunk) return v2.runtime.max_prefill_chunk;
        return if (dev.kind() == .metal and len >= 128) 64 else 32;
    }
    return 8;
}

fn decodeOnce(session: *v2.runtime.Session, token_id: ValueId, position_id: ?ValueId, prompt: []const u32, generated: []u32, pp: *Timing, tg: *Timing) !void {
    const pp_start = nowNs();
    const pp_sample = try session.prefill(prompt);
    generated[0] = try session.greedyToken();
    pp.addRows(pp_sample, nowNs() -| pp_start, prompt.len);
    for (generated[1..], 1..) |*next, i| {
        const start = nowNs();
        const sample = try decodeStep(session, token_id, position_id, generated[i - 1], @intCast(prompt.len + i - 1));
        next.* = try session.greedyToken();
        tg.add(sample, nowNs() -| start);
    }
}

fn decodeStep(session: *v2.runtime.Session, token_id: ValueId, position_id: ?ValueId, token: u32, position: u32) !v2.device.SubmitTiming {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, token, .little);
    try session.upload(token_id, &bytes);
    if (position_id) |id| {
        std.mem.writeInt(u32, &bytes, position, .little);
        try session.upload(id, &bytes);
    }
    return session.step();
}

test "strict options reject duplicates, invalid integers and command mismatches" {
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--model", "n" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--max-tokens", "1", "--decode-tokens", "2" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--runs", "0" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--profile-dispatches" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.bench, &.{ "m", "--profile-dispatches", "--profile-dispatches" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--seed", "0xff" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.inspect, &.{ "m", "--backend", "cpu" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.inspect, &.{ "m.gguf", "--gguf-post-norm-epsilon", "inf" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.inspect, &.{ "m.gguf", "--gguf-rope-layout", "unsupported" }));
    const gguf_opt = try Options.parse(.inspect, &.{ "m.gguf", "--gguf-embedding-norm", "rms", "--gguf-post-norm-epsilon", "1e-8", "--gguf-rope", "swa-only", "--gguf-rope-layout", "split-half" });
    try std.testing.expect(gguf_opt.gguf_decode.embedding_rms_norm and gguf_opt.gguf_decode.rope_swa_only);
    try std.testing.expectEqual(@as(?f32, 1e-8), gguf_opt.gguf_decode.post_norm_epsilon);
    try std.testing.expectEqual(.split_half, gguf_opt.gguf_decode.rope_layout);
    const opt = try Options.parse(.bench, &.{ "--model", "m", "--profile-dispatches", "--backend", "cpu", "--warmup", "0" });
    try std.testing.expect(opt.profile_dispatches);
    try std.testing.expectEqual(Backend.cpu, opt.backend);
    try std.testing.expectEqual(3, opt.runs);
    try std.testing.expectEqual(0, opt.warmup);
}

test "input seed and top-5 tie order are reproducible" {
    var seed: u64 = 0;
    try std.testing.expectEqual(@as(f32, 98.0 / 128.0), nextInput(&seed));
    try std.testing.expectEqual(@as(f32, -18.0 / 128.0), nextInput(&seed));
    var out: Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try printTop5(&out.writer, &.{ 0.25, 3, std.math.nan(f32), 3, -1, 0.5, 2 });
    try std.testing.expectEqualStrings("top5: 1:3 3:3 6:2 5:0.5 0:0.25\n", out.written());
}

test "prompt parsing enforces bounds and argmax breaks ties toward the lowest id" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidArguments, parsePrompt(a, "1,", 3));
    try std.testing.expectError(error.TokenOutsideVocabulary, parsePrompt(a, "1,3", 3));
    const prompt = try parsePrompt(a, "0,2,1", 3);
    defer a.free(prompt);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1 }, prompt);
    try std.testing.expectEqual(1, try argmax(&.{ std.math.nan(f32), 3, 3, 2 }));
    try std.testing.expectError(error.AllLogitsNaN, argmax(&.{std.math.nan(f32)}));
}

test "prefix length is exact even with a larger context" {
    const t = std.testing;
    try t.expectEqual(1, try prefixLength(1, 1, null));
    try t.expectEqual(4, try prefixLength(2, 3, 32));
    try t.expectError(error.ContextExceeded, prefixLength(2, 3, 3));
    try t.expectError(error.ContextExceeded, prefixLength(std.math.maxInt(u32), 2, null));
}

test "prefix replay consumes prior IDs and writes only the final valid row" {
    const t = std.testing;
    const a = t.allocator;
    var src: v2.source.Source = .{ .arena = .init(a), .graph = .init(a), .format = .safetensors };
    defer src.deinit();
    const g = &src.graph;
    try t.expectError(error.ExpectedStructuralSafetensors, PrefixGraph.fromSource(&src));
    var vector: v2.ir.Shape = .fromStatic(&.{1});
    vector.dims[0] = .{ .symbolic = 0 };
    var matrix: v2.ir.Shape = .fromStatic(&.{ 1, 3 });
    matrix.dims[0] = vector.dims[0];
    const token = try g.addValue(.{ .id = undefined, .kind = .input, .dtype = .u32, .shape = vector });
    const position = try g.addValue(.{ .id = undefined, .kind = .input, .dtype = .u32, .shape = vector });
    const embedding = try g.addValue(.{ .id = undefined, .kind = .constant, .dtype = .f32, .shape = .fromStatic(&.{ 3, 3 }) });
    const bias = try g.addValue(.{ .id = undefined, .kind = .constant, .dtype = .f32, .shape = .fromStatic(&.{ 4, 3 }) });
    const x = try g.addValue(.{ .id = undefined, .dtype = .f32, .shape = matrix });
    const y = try g.addValue(.{ .id = undefined, .dtype = .f32, .shape = matrix });
    const output = try g.addValue(.{ .id = undefined, .dtype = .f32, .shape = matrix });
    _ = try g.addNode(.{ .gather = .{} }, &.{ embedding, token }, x);
    _ = try g.addNode(.{ .gather = .{} }, &.{ bias, position }, y);
    _ = try g.addNode(.{ .binary = .add }, &.{ x, y }, output);
    try g.graph_inputs.append(a, token);
    try g.graph_outputs.append(a, output);
    try t.expectEqual(null, (try PrefixGraph.fromSource(&src)).position);
    try g.graph_inputs.append(a, position);
    g.values.items[position].dtype = .i32;
    try t.expectError(error.InvalidPrefixInput, PrefixGraph.fromSource(&src));
    g.values.items[position].dtype = .u32;
    g.values.items[output].shape.dims[1] = .{ .static = 0 };
    try t.expectError(error.InvalidLogitsShape, PrefixGraph.fromSource(&src));
    g.values.items[output].shape = matrix;
    const graph = try PrefixGraph.fromSource(&src);
    src.bindings = &.{
        .none,
        .none,
        .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 3, 0, 0, 0, 0, 3, 0, 3, 0 }) },
        .{ .inline_bytes = std.mem.sliceAsBytes(&[_]f32{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0 }) },
        .none,
        .none,
        .none,
    };

    const dev = try openDevice(a, .cpu);
    defer dev.deinit();
    var program = try v2.compiler.compile(a, g, try dev.queryCaps(), .{ .context = 32, .sequence = 4 });
    defer program.deinit();
    var session = try v2.runtime.Session.init(a, dev, &program, &src, .{});
    defer session.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "logits.bin", .data = "" });
    var buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPathFile(t.io, "logits.bin", &buf)];
    var out: Writer.Allocating = .init(a);
    defer out.deinit();
    try runPrefix(a, t.io, &out.writer, &session, graph, .{ .budget_s = 0, .runs = 2, .warmup = 1, .logits_out = path }, &.{ 0, 1 }, 3, 4);
    try t.expect(std.mem.find(u8, out.written(), "\nids: 2 1 0\npp: steps=2 ") != null);
    try t.expect(std.mem.find(u8, out.written(), "\ntg: steps=4 ") != null);
    const dumped = try tmp.dir.readFileAlloc(t.io, "logits.bin", a, .limited(13));
    defer a.free(dumped);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]f32{ 5, 0, 3 }), dumped);
}
