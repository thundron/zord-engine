const std = @import("std");
const v2 = @import("v2");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;
const ValueId = v2.ir.ValueId;

const usage =
    \\Usage: zord-v2 COMMAND [MODEL | --model MODEL] [OPTIONS]
    \\  probe                     Query the selected device and capability provenance.
    \\  inspect MODEL             Show source format and graph I/O (does not open a device).
    \\  plan | compile MODEL      Print an in-memory compilation summary; no artifact file.
    \\  tune MODEL                Set up a session and report measured tuning statistics.
    \\  run-onnx MODEL            Execute a static ONNX graph and print first output's top 5.
    \\  run-gguf MODEL            Greedy, single-token GGUF decode; prints generated IDs.
    \\  run | bench MODEL         Select the decode or static-graph runner from the source.
    \\
    \\Options:
    \\  --backend auto|metal|vulkan|cpu  Default auto (not used by inspect).
    \\  --context N                     Compile-time context capacity (except probe/inspect).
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
    \\  --prompt-ids ID,ID,...           GGUF prompt (default 0); no tokenizer or EOS handling.
    \\  --max-tokens N                    GGUF generated IDs (default 1; alias --decode-tokens).
    \\                                   pp counts prompt steps; tg counts subsequent decode
    \\                                   steps, excluding the first ID produced by prefill.
    \\
;

const Backend = enum { auto, metal, vulkan, cpu };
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

    fn runs(self: Command) bool {
        return switch (self) {
            .@"run-onnx", .@"run-gguf", .run, .bench => true,
            else => false,
        };
    }
};

const Options = struct {
    const Key = enum {
        model,
        backend,
        context,
        @"budget-s",
        cache,
        runs,
        warmup,
        @"logits-out",
        seed,
        @"prompt-ids",
        @"max-tokens",
    };

    model: ?[]const u8 = null,
    backend: Backend = .auto,
    context: ?u32 = null,
    budget_s: u32,
    cache: ?[]const u8 = null,
    runs: u32,
    warmup: u32,
    logits_out: ?[]const u8 = null,
    seed: ?u64 = null,
    prompt_ids: ?[]const u8 = null,
    max_tokens: ?u32 = null,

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
                .@"prompt-ids", .@"max-tokens" => cmd.runs() and cmd != .@"run-onnx",
            };
            if (!allowed or seen.contains(key)) return error.InvalidArguments;
            seen.insert(key);
            i += 1;
            if (i == args.len) return error.InvalidArguments;
            const val = args[i];
            if (val.len == 0 or val[0] == '-') return error.InvalidArguments;
            switch (key) {
                .model => opt.model = val,
                .backend => opt.backend = std.meta.stringToEnum(Backend, val) orelse return error.InvalidArguments,
                .context => opt.context = try nonzero(u32, val),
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
                .@"max-tokens" => opt.max_tokens = try nonzero(u32, val),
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

pub fn main(init: std.process.Init) u8 {
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(init.io, &buf);
    execute(init, &stdout.interface) catch |err| {
        stdout.interface.flush() catch {};
        var err_buf: [4096]u8 = undefined;
        var stderr = Io.File.stderr().writerStreaming(init.io, &err_buf);
        stderr.interface.print("zord-v2: {s}\n", .{@errorName(err)}) catch {};
        if (err == error.InvalidArguments) stderr.interface.writeAll(usage) catch {};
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
    var src = try v2.source.loadWithOptions(a, init.io, opt.model.?, .{ .onnx_default_shape = &.{ 1, 3, 224, 224 } });
    defer src.deinit();
    if (cmd == .inspect) return inspect(out, &src);
    if (opt.cache) |path| try protectSource(a, init.io, opt.model.?, src.paths, path);
    if (opt.logits_out) |path| try protectSource(a, init.io, opt.model.?, src.paths, path);
    if (cmd == .@"run-onnx" and src.format != .onnx) return error.ExpectedOnnx;
    if (cmd == .@"run-gguf" and (src.format != .gguf or src.decode == null)) return error.ExpectedGgufDecode;
    if (cmd.runs()) {
        if (src.decode != null and opt.seed != null) return error.InvalidArguments;
        if (src.decode == null and (opt.prompt_ids != null or opt.max_tokens != null)) return error.InvalidArguments;
    }

    const prompt = if (cmd.runs() and src.decode != null)
        try parsePrompt(a, opt.prompt_ids orelse "0", src.decode.?.vocab)
    else
        &.{};
    defer if (prompt.len != 0) a.free(prompt);
    const tokens = opt.max_tokens orelse 1;
    var capacity = opt.context orelse 256;
    if (src.decode) |decode| {
        const required = if (cmd.runs())
            try std.math.add(u32, std.math.cast(u32, prompt.len) orelse return error.ContextExceeded, tokens - 1)
        else
            0;
        const limit = decode.context orelse std.math.maxInt(u32);
        capacity = opt.context orelse if (cmd.runs()) required else @min(limit, 128);
        if (capacity == 0 or capacity > limit or capacity < required) return error.ContextExceeded;
    }

    const dev = try openDevice(a, opt.backend);
    defer dev.deinit();
    const caps = try dev.queryCaps();
    const compile_start = nowNs();
    var program = try v2.compiler.compile(a, &src.graph, caps, .{ .context = capacity });
    defer program.deinit();
    const compile_ns = nowNs() -| compile_start;
    if (cmd == .plan or cmd == .compile) {
        var kernels: usize = 0;
        for (program.kernels) |kernel| {
            if (kernel != null) kernels += 1;
        }
        try out.print("{s}: format={s} backend={s} nodes={d}->{d} values={d}->{d} kernels={d}\n", .{
            @tagName(cmd),                            @tagName(src.format),                    @tagName(caps.fingerprint.backend),
            src.graph.nodes.items.len,                program.rewritten.graph.nodes.items.len, src.graph.values.items.len,
            program.rewritten.graph.values.items.len, kernels,
        });
        return out.print("context={d} scratch_bytes={d} scratch_alignment={d} steps={d} placement_nodes={d}\ncompile_ns={d}\n", .{
            capacity,                    program.scratch.arena.bytes, program.scratch.arena.alignment, program.scratch.steps.len,
            program.placement.nodes.len, compile_ns,
        });
    }

    var cache = v2.verdict_cache.VerdictCache.init(a);
    defer cache.deinit();
    if (opt.cache) |path| {
        const start = nowNs();
        try loadCache(a, init.io, &cache, path);
        try out.print("cache_load_ns={d} loaded_entries={d}\n", .{ nowNs() -| start, cache.count() });
    }
    try out.print("format={s} backend={s} compile_ns={d}\n", .{ @tagName(src.format), @tagName(caps.fingerprint.backend), compile_ns });
    if (cmd.runs() and src.decode != null) {
        try runDecode(a, init.io, out, dev, &program, &src, &cache, opt, prompt, tokens);
    } else {
        const setup_start = nowNs();
        var session = try v2.runtime.Session.init(a, dev, &program, &src, .{ .cache = &cache, .budget_s = opt.budget_s });
        defer session.deinit();
        try reportSetup(out, &session, nowNs() -| setup_start);
        if (cmd.runs()) try runStatic(a, init.io, out, &session, &src.graph, opt);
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

fn printCaps(out: *Writer, caps: v2.caps.DeviceCaps) !void {
    try out.print("backend={s} device_index={d} arch_hash={x} driver_hash={x} compiler_hash={x}\n", .{
        @tagName(caps.fingerprint.backend), caps.fingerprint.device_index,  caps.fingerprint.arch_hash,
        caps.fingerprint.driver_hash,       caps.fingerprint.compiler_hash,
    });
    inline for (.{ "compute_units", "warp_size", "max_workgroup_threads", "shared_mem_bytes", "vram_bytes", "unified_memory", "supports_fp16", "supports_bf16", "supports_int_dot4", "supports_hw_fp8", "supports_hw_fp4", "supports_subgroups", "supports_external_mem_p2p", "dram_bw_gbs", "l2_bw_gbs", "shared_bw_gbs", "launch_overhead_us", "graph_launch_overhead_us", "fp16_tflops" }) |field| {
        const cap = @field(caps, field);
        try out.print("{s}={any} ({s})\n", .{ field, cap.value, @tagName(cap.provenance) });
    }
}

fn inspect(out: *Writer, src: *const v2.source.Source) !void {
    const graph = &src.graph;
    try out.print("format={s} nodes={d} values={d} inputs={d} outputs={d}\n", .{
        @tagName(src.format), graph.nodes.items.len, graph.values.items.len, graph.graph_inputs.items.len, graph.graph_outputs.items.len,
    });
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

const Timing = struct {
    steps: u64 = 0,
    wall_ns: u128 = 0,
    submit_host_ns: u128 = 0,
    gpu_samples: u64 = 0,
    gpu_ns: u128 = 0,

    fn add(t: *Timing, measured: v2.device.SubmitTiming, wall_ns: u64) void {
        t.steps += 1;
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

fn runDecode(
    a: Allocator,
    io: Io,
    out: *Writer,
    dev: v2.device.Device,
    program: *const v2.compiler.Program,
    src: *const v2.source.Source,
    cache: *v2.verdict_cache.VerdictCache,
    opt: Options,
    prompt: []const u32,
    tokens: u32,
) !void {
    const decode = src.decode.?;
    const logits = try Logits.init(a, src.graph.values.items[decode.logits]);
    defer logits.deinit(a);
    if (logits.values.len != decode.vocab) return error.InvalidLogitsShape;
    const generated = try a.alloc(u32, tokens);
    defer a.free(generated);
    var pp: Timing = .{};
    var tg: Timing = .{};
    // Reset only logical KV state between runs, not weights or kernel objects.
    const setup_start = nowNs();
    var session = try v2.runtime.Session.init(a, dev, program, src, .{ .cache = cache, .budget_s = opt.budget_s });
    defer session.deinit();
    try reportSetup(out, &session, nowNs() -| setup_start);
    const iterations = @as(u64, opt.warmup) + opt.runs;
    var i: u64 = 0;
    while (i < iterations) : (i += 1) {
        if (i != 0) session.reset();
        var ignored_pp: Timing = .{};
        var ignored_tg: Timing = .{};
        const measured = i >= opt.warmup;
        try decodeOnce(&session, decode.token, decode.position, prompt, logits, generated, if (measured) &pp else &ignored_pp, if (measured) &tg else &ignored_tg);
    }
    if (opt.logits_out) |path| try logits.dump(io, path);
    try out.print("runs={d} warmup={d}\nids:", .{ opt.runs, opt.warmup });
    for (generated) |id| try out.print(" {d}", .{id});
    try out.writeByte('\n');
    try pp.print(out, "pp", true);
    try tg.print(out, "tg", true);
}

fn decodeOnce(session: *v2.runtime.Session, token_id: ValueId, position_id: ValueId, prompt: []const u32, logits: Logits, generated: []u32, pp: *Timing, tg: *Timing) !void {
    for (prompt, 0..) |token, position| {
        const start = nowNs();
        const sample = try decodeStep(session, token_id, position_id, token, @intCast(position));
        if (position == prompt.len - 1) {
            try logits.download(session);
            generated[0] = try argmax(logits.values);
        }
        pp.add(sample, nowNs() -| start);
    }
    for (generated[1..], 1..) |*next, i| {
        const start = nowNs();
        const sample = try decodeStep(session, token_id, position_id, generated[i - 1], @intCast(prompt.len + i - 1));
        try logits.download(session);
        next.* = try argmax(logits.values);
        tg.add(sample, nowNs() -| start);
    }
}

fn decodeStep(session: *v2.runtime.Session, token_id: ValueId, position_id: ValueId, token: u32, position: u32) !v2.device.SubmitTiming {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, token, .little);
    try session.upload(token_id, &bytes);
    std.mem.writeInt(u32, &bytes, position, .little);
    try session.upload(position_id, &bytes);
    return session.step();
}

test "strict options reject duplicates, invalid integers and command mismatches" {
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--model", "n" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--max-tokens", "1", "--decode-tokens", "2" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--runs", "0" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.run, &.{ "m", "--seed", "0xff" }));
    try std.testing.expectError(error.InvalidArguments, Options.parse(.inspect, &.{ "m", "--backend", "cpu" }));
    const opt = try Options.parse(.bench, &.{ "--model", "m", "--backend", "cpu", "--warmup", "0" });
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
