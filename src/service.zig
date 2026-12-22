//! Owns the inference thread and binds protocol-independent jobs to model
//! lanes. Prompt chunks and decode iterations are the only admission points.
const std = @import("std");
const chat = @import("chat_prompt.zig");
const backend_mod = @import("inference_backend.zig");
const scheduler_mod = @import("scheduler.zig");
const sampling = @import("sampling.zig");
const stream = @import("text_stream.zig");
const speculative = @import("speculative.zig");
const vision = @import("vision_cli.zig");
const tui_monitor = @import("tui_monitor.zig");
const Qwen4Encoder = @import("vision.zig").Qwen4Encoder;
const builtin = @import("builtin");
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
const Allocator = std.mem.Allocator;
const Clock = std.Io.Clock.Timestamp;
const Backend = backend_mod.Backend;

pub const Options = backend_mod.Options;
pub const Metrics = scheduler_mod.Metrics;
pub const default_prefill_chunk = 256;
// Qwen4 Vulkan's row matrix takes at most 64 rows per submission.
const vulkan_prefill_chunk = 64;
const keepalive_interval = std.Io.Duration.fromSeconds(3);
const peer_poll_interval = std.Io.Duration.fromMilliseconds(100);

/// The probe must be nonblocking and safe on both the caller and inference threads.
/// Its context lives until generate/embedControlled returns (including cancellation).
pub const Control = struct {
    cancelled: std.atomic.Value(bool) = .init(false),
    peer_disconnected: std.atomic.Value(bool) = .init(false),
    probe: ?*const fn (?*anyopaque) bool = null,
    ctx: ?*anyopaque = null,

    pub fn isCancelled(self: *Control) bool {
        if (self.cancelled.load(.acquire)) return true;
        if (self.probe) |probe| if (probe(self.ctx)) {
            self.cancelled.store(true, .release);
            return true;
        };
        return false;
    }

    pub fn isPeerDisconnected(self: *Control) bool {
        if (self.peer_disconnected.load(.acquire)) return true;
        if (self.probe) |probe| if (probe(self.ctx)) {
            self.peer_disconnected.store(true, .release);
            self.cancelled.store(true, .release);
            return true;
        };
        return false;
    }

    fn cancelProbe(ctx: ?*anyopaque) bool {
        const self: *Control = @ptrCast(@alignCast(ctx.?));
        return self.isCancelled();
    }

    pub fn visionCancelToken(self: *Control) @import("vision.zig").CancelToken {
        return .{ .ctx = self, .check = cancelProbe };
    }
};

pub const ContextUsage = struct {
    prompt_tokens: usize = 0,
    requested_max_tokens: usize = 0,
    max_context: usize = 0,

    pub fn format(self: ContextUsage, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("prompt_tokens ({d}) >= max_context ({d}); requested_max_tokens ({d}). Shorten your prompt or increase --max-context.", .{
            self.prompt_tokens, self.max_context, self.requested_max_tokens,
        });
    }
};

pub const Request = struct {
    messages: []const chat.Message,
    max_tokens: usize = 64,
    temperature: f32 = 0,
    top_p: f32 = 1,
    top_k: usize = 0,
    min_p: f32 = 0,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    repetition_penalty: f32 = 1,
    stop: []const []const u8 = &.{},
    tools: ?[]const u8 = null,
    json_object: bool = false,
    thinking: bool = false,
    reasoning_effort: ?chat.ReasoningEffort = null,
    control: ?*Control = null,
    context_usage: ?*ContextUsage = null,
    progress: ?*Progress = null,
    on_start: ?StartObserver = null,

    pub fn samplingOptions(r: Request) sampling.Options {
        return .{
            .temperature = r.temperature,
            .top_p = r.top_p,
            .top_k = r.top_k,
            .min_p = r.min_p,
            .presence_penalty = r.presence_penalty,
            .frequency_penalty = r.frequency_penalty,
            .repetition_penalty = r.repetition_penalty,
        };
    }
};
pub const Start = struct {
    prompt_tokens: usize,
    prefix_matched_tokens: usize,
    max_tokens: usize,
};
/// Runs once on the inference thread, after prefix restore and before uncached
/// prefill. The context must live through generate() and be safe on that thread.
pub const StartObserver = struct {
    context: *const anyopaque,
    notify: *const fn (*const anyopaque, Start) void,
};
pub const Sink = struct {
    context: *anyopaque,
    write: *const fn (*anyopaque, []const u8) anyerror!void,
    start: ?*const fn (*anyopaque) anyerror!void = null,
    idle: ?*const fn (*anyopaque) anyerror!void = null,
};
pub const PrefixBudgetSkip = Backend.PrefixBudgetSkip;
pub const Stats = struct {
    ttft: f64 = 0,
    elapsed: f64 = 0,
    accepted: usize = 0,
    proposed: usize = 0,
    prefix_matched_tokens: usize = 0,
    prefix_cache_skipped: ?PrefixBudgetSkip = null,
    prefilled_tokens: usize = 0,
    visual_cache_hits: usize = 0,
    visual_cache_misses: usize = 0,
    think_loop_broken: bool = false,
    // Seconds spent processing uncached prefill slices, excluding cache I/O.
    prefill_elapsed: f64 = 0,
};
pub const Finish = enum { stop, length };
pub const Progress = struct { completion_tokens: usize = 0, stats: Stats = .{}, finish_reason: ?Finish = null };
pub const Result = struct {
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: Finish,
    stats: Stats,
};
pub const Embedding = struct { embedding: []const f32, prompt_tokens: usize };

/// Explicit paths for diagnostics belong at the user-facing boundary; the
/// backend also serves programmatic callers which receive the original errors.
const PathError = struct {
    label: []const u8,
    path: []const u8,
    hint: []const u8,
    err: anyerror,

    pub fn format(d: PathError, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (d.err) {
            error.OutOfMemory, error.Canceled => {},
            error.FileNotFound => try writer.print("error: {s} not found at {s}{s}\n", .{ d.label, d.path, d.hint }),
            else => try writer.print("error: cannot open {s} at {s} ({s}){s}\n", .{ d.label, d.path, @errorName(d.err), d.hint }),
        }
    }
};

pub fn reportPathError(label: []const u8, path: []const u8, hint: []const u8, err: anyerror) void {
    std.debug.print("{f}", .{PathError{ .label = label, .path = path, .hint = hint, .err = err }});
}

fn pathFailure(diag: *std.Io.Writer, label: []const u8, path: []const u8, hint: []const u8, err: anyerror) anyerror {
    (PathError{ .label = label, .path = path, .hint = hint, .err = err }).format(diag) catch {};
    return err;
}

fn checkFile(io: std.Io, path: []const u8) !void {
    const dir = std.Io.Dir.cwd();
    const stat = try dir.statFile(io, path, .{});
    if (stat.kind != .file) return error.NotRegularFile;
    const file = try dir.openFile(io, path, .{});
    file.close(io);
}

pub fn checkVisionPath(io: std.Io, a: Allocator, root: []const u8) !void {
    var buf: [1024]u8 = undefined;
    var stderr = std.Io.File.stderr().writerStreaming(io, &buf);
    defer stderr.interface.flush() catch {};
    return checkVisionPathWithDiagnostics(io, a, root, &stderr.interface);
}

fn checkVisionPathWithDiagnostics(io: std.Io, a: Allocator, root: []const u8, diag: *std.Io.Writer) !void {
    const path = try std.fs.path.join(a, &.{ root, "vision.safetensors" });
    defer a.free(path);
    checkFile(io, path) catch |err| return pathFailure(diag, "vision shard", path, " (install the vision weights in --model DIR)", err);
}

pub fn checkModelPaths(io: std.Io, a: Allocator, opt: Options) !void {
    var buf: [1024]u8 = undefined;
    var stderr = std.Io.File.stderr().writerStreaming(io, &buf);
    defer stderr.interface.flush() catch {};
    return checkModelPathsWithDiagnostics(io, a, opt, &stderr.interface);
}

pub fn checkModelPathsWithDiagnostics(io: std.Io, a: Allocator, opt: Options, diag: *std.Io.Writer) !void {
    const root = opt.root orelse return;
    const cwd = std.Io.Dir.cwd();
    const dir = cwd.openDir(io, root, .{}) catch |err| return pathFailure(diag, "model directory", root, " (pass --model DIR)", err);
    dir.close(io);
    const config_path = try std.fs.path.join(a, &.{ root, "config.json" });
    defer a.free(config_path);
    checkFile(io, config_path) catch |err| return pathFailure(diag, "model config", config_path, " (pass --model DIR)", err);
    const tok = opt.tokenizer orelse root;
    const explicit_file = std.mem.endsWith(u8, tok, ".json");
    const tokenizer_path = if (explicit_file) try a.dupe(u8, tok) else try std.fs.path.join(a, &.{ tok, "tokenizer.json" });
    defer a.free(tokenizer_path);
    checkFile(io, tokenizer_path) catch |err| {
        if (err != error.FileNotFound or explicit_file) return pathFailure(diag, "tokenizer", tokenizer_path, " (pass --tokenizer DIR or FILE)", err);
        const alternate = try std.fs.path.join(a, &.{ tok, "tokenizer-compat", "tokenizer.json" });
        defer a.free(alternate);
        checkFile(io, alternate) catch |alt_err| {
            if (alt_err == error.FileNotFound) (PathError{
                .label = "tokenizer",
                .path = tokenizer_path,
                .hint = " (pass --tokenizer DIR or FILE)",
                .err = err,
            }).format(diag) catch {};
            return pathFailure(diag, "tokenizer fallback", alternate, " (pass --tokenizer DIR or FILE)", alt_err);
        };
    };
    if (opt.hple) |path| {
        // Qwen expects a file; DeepSeek expects its directory of layer HPLEs.
        const stat = cwd.statFile(io, path, .{}) catch |err| return pathFailure(diag, "HPLE", path, " (pass --hple PATH)", err);
        if (stat.kind != .directory) checkFile(io, path) catch |err| return pathFailure(diag, "HPLE", path, " (pass --hple PATH)", err);
    }
    if (opt.vision_enabled) try checkVisionPathWithDiagnostics(io, a, root, diag);
}

pub fn reportBackendOpenError(io: std.Io, a: Allocator, opt: Options, err: anyerror) void {
    const root = opt.root orelse return;
    switch (err) {
        error.MissingHple, error.AmbiguousHple => reportPathError("HPLE", root, " (pass --hple FILE)", err),
        error.MissingEngramHple, error.AmbiguousEngramHple => reportPathError("Engram HPLE directory", opt.hple orelse root, " (pass --hple DIR with the layer .hple files)", err),
        error.FileNotFound, error.AccessDenied, error.NotDir, error.IsDir, error.NotRegularFile => {
            // Look for the precise failing resource when the backend selected
            // an HPLE by scanning a directory rather than from an explicit file.
            if (diagnoseSelectedResources(io, a, opt) catch false) return;
            std.debug.print("error: cannot open model resources under {s} ({s}); check --model DIR and --hple PATH\n", .{ root, @errorName(err) });
        },
        else => {},
    }
}

fn diagnoseSelectedResources(io: std.Io, a: Allocator, opt: Options) !bool {
    const root = opt.root.?;
    const cwd = std.Io.Dir.cwd();
    const model_config = @import("qwen4_config.zig");
    const config_path = try std.fs.path.join(a, &.{ root, "config.json" });
    defer a.free(config_path);
    const bytes = cwd.readFileAlloc(io, config_path, a, .limited(model_config.max_config_len)) catch |err| {
        reportPathError("model config", config_path, " (pass --model DIR)", err);
        return true;
    };
    defer a.free(bytes);
    const family = (try @import("model_family.zig").identify(a, bytes)).family;
    if (family == .qwen4_moe) {
        if (has_metal and opt.backend != .vulkan) {
            const quant = try std.fs.path.join(a, &.{ root, "quantization_config.json" });
            defer a.free(quant);
            checkFile(io, quant) catch |err| {
                reportPathError("quantization config", quant, " (pass --model DIR)", err);
                return true;
            };
        }
        if (opt.hple) |path| {
            checkFile(io, path) catch |err| {
                reportPathError("HPLE", path, " (pass --hple FILE)", err);
                return true;
            };
            return false;
        }
    }
    const directory = opt.hple orelse root;
    const dir = cwd.openDir(io, directory, .{ .iterate = true }) catch |err| {
        reportPathError("HPLE directory", directory, " (pass --hple PATH)", err);
        return true;
    };
    defer dir.close(io);
    var scan = dir.iterate();
    while (try scan.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".hple") or (entry.kind != .file and entry.kind != .sym_link)) continue;
        if (family == .deepseek_v4 and !std.mem.startsWith(u8, entry.name, "engram_L")) continue;
        const path = try std.fs.path.join(a, &.{ directory, entry.name });
        defer a.free(path);
        checkFile(io, path) catch |err| {
            reportPathError("HPLE", path, " (check --hple PATH)", err);
            return true;
        };
    }
    return false;
}

pub const Service = struct {
    a: Allocator,
    queue: scheduler_mod.Scheduler,
    backend: []const u8,
    model_id: []const u8,
    model_family: []const u8,
    model: Backend,
    live: tui_monitor.LiveTelemetry = .{},
    thread: ?std.Thread = null,
    running: [scheduler_mod.max_slots]?*Job = @splat(null),
    sample_work: sampling.Work,
    visual_lock: std.Io.Mutex = .init,
    visual_cache: vision.VisualCache = .{},
    visual_encoder: ?Qwen4Encoder = null,
    // Set during CLI setup, before publishing the service to request workers.
    prefill_chunk: usize = default_prefill_chunk,
    think_loop_breaker: bool = true,

    pub fn open(io: std.Io, a: Allocator, opt: Options, max_queue: usize) !*Service {
        try checkModelPaths(io, a, opt);
        var model = Backend.init(io, a, opt) catch |err| {
            reportBackendOpenError(io, a, opt, err);
            return err;
        };
        errdefer model.deinit();
        const self = try a.create(Service);
        errdefer a.destroy(self);
        const candidates = try a.alloc(sampling.Candidate, model.vocab);
        errdefer a.free(candidates);
        const adjusted = try a.alloc(f32, model.vocab);
        errdefer a.free(adjusted);
        self.* = .{
            .a = a,
            .queue = scheduler_mod.Scheduler.init(io, model.slots, max_queue),
            .backend = model.name,
            .model_id = model.model_id,
            .model_family = @tagName(model.model_family),
            .model = model,
            .sample_work = .{ .candidates = candidates, .adjusted = adjusted },
        };
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        return self;
    }

    /// Stop admitting work and join the inference owner. The caller must join
    /// its own request workers before destroying the service.
    pub fn shutdown(self: *Service) void {
        self.queue.shutdown();
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
    }

    pub fn close(self: *Service) void {
        self.shutdown();
        self.visual_cache.deinit(self.a);
        if (self.visual_encoder) |*encoder| encoder.deinit();
        self.a.free(self.sample_work.candidates);
        self.a.free(self.sample_work.adjusted);
        self.model.deinit();
        self.a.destroy(self);
    }

    pub fn metrics(self: *Service) Metrics {
        return self.queue.metrics();
    }

    pub fn defaultSampling(self: *const Service) sampling.Options {
        return self.model.default_sampling;
    }

    pub fn vocabSize(self: *const Service) usize {
        return self.model.vocab;
    }

    /// The caller owns result.text. Each sink delta is valid only for the
    /// callback; returning an error cancels inference and drains the ticket.
    pub fn generate(self: *Service, a: Allocator, request: Request, sink: ?Sink) !Result {
        const started = Clock.now(self.queue.io, .awake);
        _ = self.live.active_requests.fetchAdd(1, .acq_rel);
        defer self.live.finishRequest();
        var local_control: Control = .{};
        const control = request.control orelse &local_control;
        if (control.isCancelled()) return error.Canceled;
        const opts = request.samplingOptions();
        try sampling.validate(opts);
        if (opts.top_k > self.model.vocab) return error.InvalidSamplingParameters;
        if (request.messages.len == 0) return error.EmptyPrompt;
        if (request.max_tokens == 0) return error.InvalidMaxTokens;
        if (request.stop.len > 16) return error.TooManyStopSequences;
        for (request.stop) |s| if (s.len == 0 or s.len > 256 or !std.unicode.utf8ValidateSlice(s)) return error.InvalidStopSequence;
        const media = try chat.collectMedia(a, request.messages);
        defer a.free(media);
        if (media.len != 0 and !self.model.options.vision_enabled) return error.UnsupportedVisionOption;
        if (media.len > 1 and self.model.model_family == .deepseek_v4) return error.MultipleMediaAttachments;
        const prompt_family: chat.Family = switch (self.model.model_family) {
            .qwen4_moe => .qwen4,
            .deepseek_v4 => .deepseek_v4,
        };
        const seg_prompt = try chat.formatSegmentsWithEffort(a, prompt_family, request.messages, request.thinking, request.reasoning_effort, request.tools, request.json_object);
        defer seg_prompt.deinit(a);
        var id_list: std.ArrayList(u32) = .empty;
        defer id_list.deinit(a);
        for (seg_prompt.segments) |seg| {
            const chunk = if (seg.allow_special)
                try self.model.encode(a, seg.text)
            else
                try self.model.encodeNoSpecial(a, seg.text);
            defer a.free(chunk);
            try id_list.appendSlice(a, chunk);
        }
        const text_ids = try id_list.toOwnedSlice(a);
        defer a.free(text_ids);
        if (control.isCancelled()) return error.Canceled;
        var prepared: ?Visual = if (media.len != 0) blk: {
            self.live.beginVision(media.len);
            const vis = self.prepareVisual(text_ids, media, control) catch |err| {
                switch (@as(anyerror, err)) {
                    error.FileNotFound, error.AccessDenied, error.NotDir, error.NotRegularFile => {
                        if (self.model.options.root) |root| checkVisionPath(self.queue.io, a, root) catch {};
                    },
                    else => {},
                }
                return err;
            };
            self.live.endVision(media.len);
            break :blk vis;
        } else null;
        defer if (prepared) |*p| p.deinit(self.a);
        if (control.isCancelled()) return error.Canceled;
        const ids = if (prepared) |p| p.tokens() else text_ids;
        try self.validateIds(ids, request.max_tokens, request.context_usage);
        const limit = @min(request.max_tokens, self.model.options.context - ids.len);
        var job: Job = .{
            .control = control,
            .arena = std.heap.ArenaAllocator.init(self.a),
            .started = started,
            .ids = ids,
            .kind = .{ .generation = .{
                .sampling = opts,
                .limit = limit,
                .stops = request.stop,
                .media = if (prepared) |*p| p else null,
                .streaming = sink != null,
                .on_start = request.on_start,
                .require_thought = request.thinking and self.model.close_think_token != null,
                .in_think = request.thinking and self.model.close_think_token != null,
            } },
        };
        defer job.arena.deinit();
        if (prepared) |p| if (p == .qwen) {
            job.kind.generation.stats.visual_cache_hits = p.qwen.cache_hits;
            job.kind.generation.stats.visual_cache_misses = p.qwen.cache_misses;
        };
        if (sink) |s| if (s.start) |start| start(s.context) catch |err| {
            if (err == error.WriteFailed or err == error.Canceled) control.cancelled.store(true, .release);
            return err;
        };
        const submitted = self.submit(&job, sink);
        const gen = &job.kind.generation;
        if (request.progress) |progress| progress.* = .{ .completion_tokens = gen.count, .stats = gen.stats, .finish_reason = gen.finish };
        try submitted;
        return .{ .text = try a.dupe(u8, gen.text.bytes.items), .prompt_tokens = ids.len, .completion_tokens = gen.count, .finish_reason = gen.finish.?, .stats = gen.stats };
    }

    /// Tokenize an isolated output segment with the loaded model's tokenizer.
    pub fn countTokens(self: *const Service, a: Allocator, text: []const u8) !usize {
        const ids = try self.model.encode(a, text);
        defer a.free(ids);
        return ids.len;
    }

    pub fn embed(self: *Service, a: Allocator, input: []const u8) !Embedding {
        return self.embedControlled(a, input, null, null);
    }

    pub fn embedControlled(self: *Service, a: Allocator, input: []const u8, provided: ?*Control, usage: ?*ContextUsage) !Embedding {
        var local_control: Control = .{};
        const control = provided orelse &local_control;
        if (control.isCancelled()) return error.Canceled;
        const ids = try self.model.encode(a, input);
        defer a.free(ids);
        try self.validateIds(ids, 0, usage);
        var job: Job = .{
            .control = control,
            .arena = std.heap.ArenaAllocator.init(self.a),
            .started = Clock.now(self.queue.io, .awake),
            .ids = ids,
            .kind = .{ .embedding = &.{} },
        };
        defer job.arena.deinit();
        try self.submit(&job, null);
        return .{ .embedding = try a.dupe(f32, job.kind.embedding), .prompt_tokens = ids.len };
    }

    fn validateIds(self: *const Service, ids: []const u32, decode: usize, usage: ?*ContextUsage) !void {
        const context = self.model.options.context;
        if (usage) |u| u.* = .{ .prompt_tokens = ids.len, .requested_max_tokens = decode, .max_context = context };
        if (ids.len == 0) return error.EmptyPrompt;
        if (ids.len > context or (decode != 0 and ids.len == context)) return error.ContextLengthExceeded;
        for (ids) |id| if (id >= self.model.vocab) return error.TokenOutOfRange;
    }

    fn submit(self: *Service, job: *Job, sink: ?Sink) !void {
        if (job.control.isCancelled()) return error.Canceled;
        try self.queue.submit(&job.ticket);
        const io = self.queue.io;
        var last_idle = Clock.now(io, .awake);
        var cursor: usize = 0;
        var callback_failure: ?anyerror = null;
        while (true) {
            if (callback_failure == null and job.control.isCancelled()) callback_failure = error.Canceled;
            self.queue.acquire();
            if (callback_failure != null and job.ticket.phase == .pending) self.unlinkPendingLocked(&job.ticket);
            if (callback_failure == null and job.ticket.phase != .finished) {
                // A tool parser may buffer callbacks without writing to the
                // wire. Send heartbeats on wall time, not token activity.
                if (sink) |s| if (s.idle) |idle| {
                    const now = Clock.now(io, .awake);
                    if (last_idle.durationTo(now).raw.nanoseconds >= keepalive_interval.nanoseconds) {
                        self.queue.release();
                        idle(s.context) catch |err| {
                            callback_failure = err;
                            job.control.cancelled.store(true, .release);
                        };
                        last_idle = Clock.now(io, .awake);
                        continue;
                    }
                };
            }
            if (sink != null and callback_failure == null and cursor < job.chunks.items.len) {
                const next = job.chunks.items[cursor];
                cursor += 1;
                self.queue.release();
                sink.?.write(sink.?.context, next) catch |err| {
                    callback_failure = err;
                    job.control.cancelled.store(true, .release);
                };
                continue;
            }
            if (job.ticket.phase == .finished) {
                self.queue.release();
                if (callback_failure) |err| return err;
                if (job.ticket.failure) |err| return err;
                return;
            }
            const sequence = job.changed.load(.monotonic);
            self.queue.release();
            if (callback_failure != null) {
                // The active lane still owns this stack job. Wait for its release
                // even if the IO task was itself canceled.
                io.futexWaitUncancelable(u32, &job.changed.raw, sequence);
                continue;
            }
            io.futexWaitTimeout(u32, &job.changed.raw, sequence, .{ .duration = .{ .raw = peer_poll_interval, .clock = .awake } }) catch |err| {
                callback_failure = err;
                job.control.cancelled.store(true, .release);
            };
        }
    }

    // Scheduler has no remove operation: update its FIFO under the same lock as
    // take/submit so disconnected queued clients cannot consume admission capacity.
    fn unlinkPendingLocked(self: *Service, ticket: *scheduler_mod.Ticket) void {
        var prev: ?*scheduler_mod.Ticket = null;
        var it = self.queue.head;
        while (it) |p| : (it = p.next) {
            if (p == ticket) {
                if (prev) |before| before.next = p.next else self.queue.head = p.next;
                if (self.queue.tail == p) self.queue.tail = prev;
                self.queue.state.queued -= 1;
                p.next = null;
                p.failure = error.Canceled;
                p.phase = .finished;
                return;
            }
            prev = p;
        }
        unreachable;
    }

    fn notifyLocked(self: *Service, job: *Job) void {
        _ = job.changed.fetchAdd(1, .monotonic);
        self.queue.io.futexWake(u32, &job.changed.raw, 1);
    }

    // Finish and notify atomically with respect to the waiter, which owns the
    // ticket and can free it as soon as it sees .finished.
    fn finish(self: *Service, job: *Job, failure: ?anyerror) void {
        self.queue.acquire();
        defer self.queue.release();
        std.debug.assert(job.ticket.phase == .active);
        job.ticket.failure = failure;
        job.ticket.phase = .finished;
        self.queue.state.active -= 1;
        self.notifyLocked(job);
    }

    fn cancelled(self: *Service, job: *Job) bool {
        return job.control.isCancelled() or self.queue.cancelled(&job.ticket);
    }

    fn releaseSlot(self: *Service, slot: *?*Job, lane: usize, failure: ?anyerror) void {
        const job = slot.*.?;
        slot.* = null;
        if (failure != null) {
            if (job.kind == .generation) job.kind.generation.stats.elapsed = seconds(job.started, Clock.now(self.queue.io, .awake));
            self.model.reset(lane) catch {}; // Admission also resets before reuse.
        }
        self.finish(job, failure);
    }

    fn run(self: *Service) void {
        while (true) {
            for (self.running[0..self.model.slots], 0..) |*slot, lane| {
                if (slot.* != null) continue;
                const ticket = self.queue.take() orelse break;
                const job: *Job = @alignCast(@fieldParentPtr("ticket", ticket));
                if (self.cancelled(job)) {
                    self.finish(job, error.Canceled);
                    continue;
                }
                self.model.reset(lane) catch |err| {
                    self.finish(job, err);
                    continue;
                };
                slot.* = job;
            }
            var work: [scheduler_mod.max_slots]Backend.Advance = undefined;
            var count: usize = 0;
            var active = false;
            for (self.running[0..self.model.slots], 0..) |*slot, lane| {
                const job = slot.* orelse continue;
                const done = if (self.cancelled(job)) error.Canceled else self.tick(job, lane);
                if (done) |finished| {
                    if (!finished) {
                        if (job.advance) |step| {
                            work[count] = step;
                            count += 1;
                            job.advance = null;
                        } else active = true;
                        continue;
                    }
                    self.releaseSlot(slot, lane, null);
                } else |err| self.releaseSlot(slot, lane, err);
            }
            // A later lane's prefill may have run since these decode rows were
            // gathered. Check again before submitting the batch to the backend.
            var live: usize = 0;
            for (work[0..count]) |step| {
                const slot = &self.running[step.lane];
                if (self.cancelled(slot.*.?)) {
                    self.releaseSlot(slot, step.lane, error.Canceled);
                } else {
                    work[live] = step;
                    live += 1;
                }
            }
            count = live;
            const step_error: ?anyerror = blk: {
                if (count == 0) break :blk null;
                self.queue.setBatchSize(count);
                defer self.queue.setBatchSize(0);
                self.model.advance(work[0..count]) catch |err| break :blk err;
                break :blk null;
            };
            for (work[0..count]) |step| {
                const slot = &self.running[step.lane];
                const job = slot.*.?;
                const gen = &job.kind.generation;
                const next = if (self.cancelled(job)) error.Canceled else if (step_error) |err| err else gen.select(&self.model, step.lane, self.sample_work);
                if (next) |token| {
                    gen.next = token;
                    active = true;
                } else |err| self.releaseSlot(slot, step.lane, err);
            }
            if (!active and !self.queue.waitForWork()) return;
        }
    }

    fn tick(self: *Service, job: *Job, lane: usize) !bool {
        const a = job.arena.allocator();
        if (job.cursor < job.ids.len) {
            const out: Backend.Output = switch (job.kind) {
                .embedding => .hidden,
                .generation => |*gen| gen.stepOutput(),
            };
            const media = if (job.kind == .generation) job.kind.generation.media else null;
            const spans = if (media) |p| p.spans() else &.{};
            if (job.cursor == 0) {
                job.cursor = try self.model.restorePrefix(lane, job.ids, spans, out);
                if (job.cursor != 0) self.queue.recordPrefixHit();
                if (job.kind == .generation) {
                    const gen = &job.kind.generation;
                    gen.stats.prefix_matched_tokens = job.cursor;
                    self.live.beginPrefill(job.ids.len, job.cursor, gen.limit);
                    if (gen.on_start) |observer| observer.notify(observer.context, .{
                        .prompt_tokens = job.ids.len,
                        .prefix_matched_tokens = job.cursor,
                        .max_tokens = gen.limit,
                    });
                }
            }
            if (job.cursor < job.ids.len) try self.prefillSlice(job, lane, media, out);
            if (self.cancelled(job)) return error.Canceled;
            if (job.cursor < job.ids.len) return false;
            if (media == null) self.savePrefix(job, lane, &.{}, out);
            switch (job.kind) {
                .embedding => {
                    const h = try self.model.hidden(a, lane);
                    try normalize(h);
                    job.kind.embedding = h;
                    return true;
                },
                .generation => |*gen| {
                    gen.next = try gen.select(&self.model, lane, self.sample_work);
                    self.live.beginDecode(gen.in_think);
                    if (gen.output() == .greedy and gen.media == null and self.model.options.speculation != .off) {
                        gen.draft = try speculative.Drafter.init(a, @intCast(self.model.options.context), 2);
                        try gen.draft.?.start(job.ids);
                    }
                    return false;
                },
            }
        }
        const gen = &job.kind.generation;
        if (gen.draft) |*drafter| {
            if (gen.require_thought or (self.think_loop_breaker and gen.in_think) or gen.force_close_think) {
                // Verification needs an unmasked target winner and would advance
                // past the point where the loop breaker can replace the next token.
                try drafter.prepareAnchor(gen.next);
            } else {
                const budget = @min(5, gen.limit - gen.count);
                const mode = self.model.options.speculation;
                var tree = try drafter.propose(gen.next, budget, self.model.eos, if (mode == .tree) .tree else .sam);
                if (mode == .cascade and tree.count <= 1) tree = try self.model.neuralPropose(lane, gen.next, budget);
                if (tree.count > 1) {
                    self.queue.setBatchSize(1);
                    const verified = verified: {
                        defer self.queue.setBatchSize(0);
                        break :verified try self.model.verify(lane, &tree, budget);
                    };
                    if (self.cancelled(job)) return error.Canceled;
                    gen.stats.accepted += verified.accepted;
                    gen.stats.proposed += verified.proposed;
                    self.live.recordSpec(verified.accepted, verified.proposed);
                    for (verified.tokens[0..verified.count]) |token| if (try self.emit(job, token)) return true;
                    try drafter.commit(verified.tokens[0..verified.count]);
                    gen.next = verified.winner;
                    return false;
                }
            }
        }
        const token = gen.next;
        if (try self.emit(job, token)) return true;
        if (gen.draft) |*draft| try draft.commit(&.{token});
        job.advance = .{ .lane = lane, .token = token, .output = gen.stepOutput() };
        return false;
    }

    fn savePrefix(self: *Service, job: *Job, lane: usize, spans: []const vision.MediaSpan, out: Backend.Output) void {
        // Best effort, but report a budget rejection on the request.
        const outcome = self.model.rememberPrefix(lane, job.ids[0..job.cursor], spans, out) catch .disabled;
        if (outcome == .skipped_budget and job.kind == .generation)
            job.kind.generation.stats.prefix_cache_skipped = outcome.skipped_budget;
    }

    fn prefillSlice(self: *Service, job: *Job, lane: usize, media: ?*const Visual, out: Backend.Output) !void {
        const initial = job.cursor;
        const stats = if (job.kind == .generation) &job.kind.generation.stats else null;
        const start = if (stats != null) Clock.now(self.queue.io, .awake) else undefined;
        defer if (stats) |s| {
            const delta = job.cursor - initial;
            s.prefilled_tokens += delta;
            self.live.addPrefill(delta);
            s.prefill_elapsed += seconds(start, Clock.now(self.queue.io, .awake));
        };
        const end = @min(job.cursor + std.math.clamp(self.prefill_chunk, 1, default_prefill_chunk), job.ids.len);
        if (media) |visual| {
            job.cursor = try self.prefillVisual(job, lane, visual, end, out);
        } else while (job.cursor < end) {
            if (self.cancelled(job)) return error.Canceled;
            // Native GPU dispatches may be smaller than a serving slice.
            // Put a cancellation point at that boundary too.
            const native_end = switch (self.model.data) {
                .metal => @min(end, job.cursor + @import("qwen4_native.zig").max_prefill_chunk),
                .vulkan => @min(end, job.cursor + vulkan_prefill_chunk),
                else => end,
            };
            try self.model.prefill(lane, job.ids[job.cursor..native_end], if (native_end == job.ids.len) out else .none);
            job.cursor = native_end;
        }
    }

    // Expand media before sizing the context: one text placeholder can become
    // many tokens. The encoder has its own image/grid limits; this limit must
    // not hide the actual expanded count from the context error.
    fn prepareVisual(self: *Service, ids: []const u32, media: []const chat.Media, control: *Control) !Visual {
        if (!self.model.options.vision_enabled) return error.UnsupportedVisionOption;
        const root = self.model.options.root.?;
        var sources: [chat.max_media_attachments]vision.Sources = undefined;
        for (media, sources[0..media.len]) |m, *source| source.* = switch (m) {
            .image => |path| .{ .image = path },
            .video => |frames| .{ .video = frames },
        };
        if (self.model.data == .flash_cpu) {
            if (media.len != 1) return error.MultipleMediaAttachments;
            const cfg = self.model.data.flash_cpu.graph.config;
            return .{ .flash = try vision.prepareFlash(self.a, root, cfg, sources[0], ids, std.math.maxInt(usize)) };
        }
        const cfg = self.model.qwenVisionConfig() orelse return error.UnsupportedVisionOption;
        // Concurrent HTTP workers share one LRU. Serialize lookup and miss
        // encoding so the same attachment is never encoded twice concurrently.
        self.visual_lock.lockUncancelable(self.queue.io);
        defer self.visual_lock.unlock(self.queue.io);
        if (control.isCancelled()) return error.Canceled;
        if (self.visual_encoder == null) self.visual_encoder = try Qwen4Encoder.load(self.a, root);
        const hits = self.visual_cache.hits;
        const misses = self.visual_cache.misses;
        // The cache can take ownership of encoded feature buffers, so prepare
        // with the service allocator, not a request arena.
        const p = try vision.prepareManyWithEncoder(self.a, &self.visual_encoder.?, root, cfg, ids, sources[0..media.len], std.math.maxInt(usize), &self.visual_cache, control.visionCancelToken());
        return .{ .qwen = .{
            .prepared = p,
            .cache_hits = self.visual_cache.hits - hits,
            .cache_misses = self.visual_cache.misses - misses,
        } };
    }

    fn prefillVisual(self: *Service, job: *Job, lane: usize, visual: *const Visual, end: usize, out: Backend.Output) !usize {
        if (self.cancelled(job)) return error.Canceled;
        switch (visual.*) {
            .flash => |p| {
                const engine = self.model.data.flash_cpu;
                const width = p.features.width;
                const start = @max(job.cursor, p.image_start);
                const stop = @min(end, p.image_start + p.features.rows);
                const output = if (end == job.ids.len) out else .none;
                if (start < stop) {
                    const features = p.features.values[(start - p.image_start) * width .. (stop - p.image_start) * width];
                    try engine.prefillImage(lane, job.ids[job.cursor..end], start - job.cursor, features, output);
                } else try self.model.prefill(lane, job.ids[job.cursor..end], output);
                return end;
            },
            .qwen => |*q| {
                const p = &q.prepared;
                // End a serving slice at each visual boundary even when prefix
                // caching is disabled, so cached and uncached prefills split
                // at the same boundaries. Also yield between Vulkan slabs.
                const boundary = for (p.media) |span| {
                    if (span.end > job.cursor) break span.end;
                } else job.ids.len;
                const stop = if (self.model.data == .vulkan)
                    @min(end, boundary, job.cursor + vulkan_prefill_chunk)
                else
                    @min(end, boundary);
                const output = if (stop == job.ids.len) out else .none;
                try self.model.prefillVisionSlice(job.arena.allocator(), lane, p, job.cursor, stop, output);
                // The assistant cue is not stable when a client appends a
                // turn. Capture before it, at the end of the last visual span.
                if (stop == p.media[p.media.len - 1].end and self.model.prefixCacheEnabled() and !self.cancelled(job)) {
                    job.cursor = stop;
                    self.savePrefix(job, lane, p.media, output);
                }
                return stop;
            },
        }
    }

    fn emit(self: *Service, job: *Job, token: u32) !bool {
        const gen = &job.kind.generation;
        const a = job.arena.allocator();
        const stamp = Clock.now(self.queue.io, .awake);
        const forced_close = gen.force_close_think and token == self.model.close_think_token.?;
        if (forced_close or !self.model.isEos(token)) {
            const first = gen.count == 0;
            const delay = seconds(if (first) job.started else gen.last.?, stamp);
            if (first) gen.stats.ttft = delay;
            gen.last = stamp;
            self.queue.recordToken(first, delay);
            gen.count += 1;
            var scratch: [1]u8 = undefined;
            const piece = self.model.piece(token, &scratch);
            const chunk = try gen.text.push(a, piece, gen.stops);
            try self.publish(job, chunk);
            if (forced_close) {
                gen.force_close_think = false;
                gen.stats.think_loop_broken = true;
            }
            self.live.recordToken(gen.in_think, forced_close);
            if (!gen.text.stopped and gen.count < gen.limit) {
                gen.noteThoughtToken(token, piece, self.model.close_think_token, self.think_loop_breaker);
                if (gen.sampling.hasPenalties()) {
                    const entry = try gen.token_counts.getOrPut(a, token);
                    if (!entry.found_existing) entry.value_ptr.* = 0;
                    entry.value_ptr.* += 1;
                }
                return false;
            }
            gen.finish = if (gen.text.stopped) .stop else .length;
        } else gen.finish = .stop;
        try self.publish(job, try gen.text.finish(a));
        gen.stats.elapsed = seconds(job.started, stamp);
        return true;
    }

    fn publish(self: *Service, job: *Job, chunk: []const u8) !void {
        if (!job.kind.generation.streaming or chunk.len == 0) return;
        const a = job.arena.allocator();
        const owned = try a.dupe(u8, chunk);
        self.queue.acquire();
        defer self.queue.release();
        try job.chunks.append(a, owned);
        self.notifyLocked(job);
    }
};

const Visual = union(enum) {
    flash: vision.FlashPrepared,
    qwen: struct { prepared: vision.Prepared, cache_hits: usize, cache_misses: usize },

    fn spans(self: *const Visual) []const vision.MediaSpan {
        return switch (self.*) {
            .flash => &.{}, // DeepSeek has no prefix snapshot backend.
            .qwen => |*p| p.prepared.media,
        };
    }

    fn tokens(self: Visual) []const u32 {
        return switch (self) {
            .flash => |p| p.tokens,
            .qwen => |p| p.prepared.tokens,
        };
    }

    fn deinit(self: *Visual, a: Allocator) void {
        switch (self.*) {
            .flash => |*p| p.deinit(a),
            .qwen => |*p| p.prepared.deinit(a),
        }
    }
};

const Job = struct {
    ticket: scheduler_mod.Ticket = .{},
    arena: std.heap.ArenaAllocator,
    started: Clock,
    ids: []const u32,
    control: *Control,
    changed: std.atomic.Value(u32) = .init(0),
    cursor: usize = 0,
    advance: ?Backend.Advance = null,
    chunks: std.ArrayList([]const u8) = .empty,
    kind: union(enum) { generation: Generation, embedding: []const f32 },
};

const Generation = struct {
    sampling: sampling.Options,
    limit: usize,
    stops: []const []const u8,
    media: ?*const Visual,
    streaming: bool,
    on_start: ?StartObserver,
    text: stream.Text = .{},
    next: u32 = undefined,
    count: usize = 0,
    random: std.Random.DefaultPrng = std.Random.DefaultPrng.init(42),
    stats: Stats = .{},
    last: ?Clock = null,
    finish: ?Finish = null,
    draft: ?speculative.Drafter = null,
    token_counts: sampling.TokenCounts = .empty,
    require_thought: bool = false,
    thought_ws_steps: u8 = 0,
    in_think: bool = false,
    force_close_think: bool = false,
    close_prefix: u8 = 0,
    thought: ThoughtRing = .{},

    fn output(self: *const Generation) Backend.Output {
        return if (self.sampling.gpuGreedy()) .greedy else .logits;
    }

    fn stepOutput(self: *const Generation) Backend.Output {
        if (self.force_close_think) return .none; // The next token is already known.
        return if (self.require_thought) .logits else self.output();
    }

    fn select(self: *Generation, model: *Backend, lane: usize, work: sampling.Work) !u32 {
        if (self.force_close_think) return model.close_think_token.?;
        return model.select(lane, work, self.sampling, self.random.random(), &self.token_counts, self.require_thought);
    }

    fn sawCloseThink(self: *Generation, piece: []const u8) bool {
        // Also recognize the textual delimiter if generated as multiple pieces.
        const close = "</think>";
        for (piece) |ch| {
            self.close_prefix = if (ch == close[self.close_prefix]) self.close_prefix + 1 else @intFromBool(ch == '<');
            if (self.close_prefix == close.len) return true;
        }
        return false;
    }

    fn noteThoughtToken(self: *Generation, token: u32, piece: []const u8, close_think: ?u32, loop_breaker: bool) void {
        if (!self.in_think) return;
        if (token == close_think.? or self.sawCloseThink(piece)) {
            self.in_think = false;
            self.require_thought = false;
            return;
        }
        if (self.require_thought) {
            if (self.thought_ws_steps >= 4 or std.mem.trim(u8, piece, " \n\r\t").len != 0) {
                self.require_thought = false;
            } else self.thought_ws_steps += 1;
        }
        if (loop_breaker and self.thought.append(token)) {
            self.in_think = false;
            self.require_thought = false;
            self.force_close_think = true;
        }
    }
};

const ThoughtRing = struct {
    tokens: [256]u32 = undefined,
    next: u8 = 0,
    len: usize = 0,

    fn ago(r: *const ThoughtRing, i: usize) u32 {
        return r.tokens[r.next -% 1 -% @as(u8, @intCast(i))];
    }

    fn append(r: *ThoughtRing, token: u32) bool {
        r.tokens[r.next] = token;
        r.next +%= 1;
        r.len = @min(r.len + 1, r.tokens.len);
        if (r.len < 32) return false;
        periods: for (4..@min(48, r.len / 4) + 1) |period| {
            for (period..4 * period) |i| {
                if (r.ago(i) != r.ago(i - period)) continue :periods;
            }
            return true;
        }
        var hits: usize = 1; // The current tail is its own first occurrence.
        matches: for (1..@min(192, r.len) - 6 + 1) |offset| {
            for (0..6) |i| if (r.ago(i) != r.ago(i + offset)) continue :matches;
            hits += 1;
            if (hits == 6) return true;
        }
        return false;
    }
};

fn seconds(from: Clock, to: Clock) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).raw.toNanoseconds())) / std.time.ns_per_s;
}

fn normalize(v: []f32) !void {
    var norm: f64 = 0;
    for (v) |x| norm += @as(f64, x) * x;
    if (!std.math.isFinite(norm) or norm == 0) return error.InvalidEmbedding;
    norm = @sqrt(norm);
    for (v) |*x| x.* = @floatCast(x.* / norm);
}

test "thinking masks close-think and every EOS until the first non-whitespace token" {
    const t = std.testing;
    var logits: [256]f32 = @splat(-std.math.inf(f32));
    const s = try Service.open(t.io, std.heap.smp_allocator, .{ .synthetic = true }, 0);
    defer s.close();
    s.think_loop_breaker = false; // The startup mask is independent of loop breaking.
    s.model.close_think_token = '>'; // Synthetic pieces are individual bytes.
    s.model.eos = &.{ '!', '?' };
    s.model.data.synthetic.test_logits = &logits;
    logits['T'] = 1;
    logits['!'] = 3;
    logits['?'] = 4;
    var request: Request = .{
        .messages = &.{.{ .role = .user, .content = "Compute 1+2." }},
        .max_tokens = 2,
        .thinking = true,
    };

    logits['>'] = 5;
    const close_after_thought = try s.generate(t.allocator, request, null);
    defer t.allocator.free(close_after_thought.text);
    try t.expectEqualStrings("T>", close_after_thought.text);
    request.thinking = false;
    const close_immediately = try s.generate(t.allocator, request, null);
    defer t.allocator.free(close_immediately.text);
    try t.expectEqualStrings(">>", close_immediately.text);

    logits['>'] = 2;
    request.thinking = true;
    const eos_after_thought = try s.generate(t.allocator, request, null);
    defer t.allocator.free(eos_after_thought.text);
    try t.expectEqualStrings("T", eos_after_thought.text);
    try t.expectEqual(.stop, eos_after_thought.finish_reason);
    request.thinking = false;
    const eos_immediately = try s.generate(t.allocator, request, null);
    defer t.allocator.free(eos_immediately.text);
    try t.expectEqualStrings("", eos_immediately.text);
    try t.expectEqual(.stop, eos_immediately.finish_reason);
}

test "thinking guard gives up after five whitespace tokens" {
    const t = std.testing;
    var logits: [256]f32 = @splat(-std.math.inf(f32));
    const s = try Service.open(t.io, std.heap.smp_allocator, .{ .synthetic = true }, 0);
    defer s.close();
    s.model.close_think_token = '>';
    // Exercise drafter bookkeeping without GPU verification (last-step budget is one).
    s.model.options.speculation = .sam;
    s.model.data.synthetic.test_logits = &logits;
    logits['\t'] = 1;
    logits['>'] = 2;
    const result = try s.generate(t.allocator, .{
        .messages = &.{.{ .role = .user, .content = "Compute 1+2." }},
        .max_tokens = 6,
        .thinking = true,
    }, null);
    defer t.allocator.free(result.text);
    try t.expectEqualStrings("\t\t\t\t\t>", result.text);
}

test "think loop breaker schedules a close before the next generated token, only inside thought" {
    const t = std.testing;
    const s = try Service.open(t.io, std.heap.smp_allocator, .{ .synthetic = true }, 0);
    defer s.close();
    try t.expect(s.think_loop_breaker);
    const exact = "abcdabcdabcdabcdabcdabcdabcdabcd";
    // Same six-token phrase six times with changing continuations. None
    // of the four adjacent chunks preceding the final suffix are identical.
    const near = "ABCDEFaABCDEFbcABCDEFdefABCDEFghijABCDEFklmnoABCDEF";
    const ordinary = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    const cases = [_]struct {
        script: []const u8,
        want: []const u8,
        thinking: bool = true,
        close: ?u32 = '>',
        enabled: bool = true,
        broken: bool = false,
    }{
        .{ .script = exact ++ "?answer", .want = exact ++ ">answer", .broken = true },
        .{ .script = near ++ "?answer", .want = near ++ ">answer", .broken = true },
        .{ .script = exact ++ "?answer", .want = exact ++ "?answer", .enabled = false },
        .{ .script = near ++ "?answer", .want = near ++ "?answer", .enabled = false },
        .{ .script = ordinary ++ ">answer", .want = ordinary ++ ">answer" },
        .{ .script = "Thought>" ++ exact, .want = "Thought>" ++ exact },
        .{ .script = "Thought</think>" ++ exact, .want = "Thought</think>" ++ exact, .close = '~' },
        .{ .script = exact ++ "?answer", .want = exact ++ "?answer", .thinking = false },
        .{ .script = exact ++ "?answer", .want = exact ++ "?answer", .close = null },
        .{ .script = exact, .want = exact }, // no output budget left for an injected delimiter
    };
    for (cases) |case| {
        s.think_loop_breaker = case.enabled;
        s.model.close_think_token = case.close;
        s.model.data.synthetic.test_tokens = case.script;
        const result = try s.generate(t.allocator, .{
            .messages = &.{.{ .role = .user, .content = "Compute 1+2." }},
            .max_tokens = case.script.len,
            .thinking = case.thinking,
        }, null);
        defer t.allocator.free(result.text);
        try t.expectEqualStrings(case.want, result.text);
        try t.expectEqual(case.broken, result.stats.think_loop_broken);
        try t.expectEqual(case.script.len, result.completion_tokens);
    }
}

test "thought ring detects a period of 48 across wrap and ignores stale n-grams" {
    const t = std.testing;
    var ring: ThoughtRing = .{};
    for (0..220) |i| try t.expect(!ring.append(@intCast(1000 + i)));
    // Use a 48-period loop with unique tokens (the near detector sees only 4 copies).
    for (0..191) |i| try t.expect(!ring.append(@intCast(i % 48)));
    try t.expect(ring.append(47));

    ring = .{};
    for (0..300) |i| {
        const token: u32 = if (i % 40 < 6) @intCast(i % 40) else @intCast(1000 + i);
        // Six matches would occupy more than 192 tokens; never trip.
        try t.expect(!ring.append(token));
    }
}

test "greedy penalties count only generated tokens and reset per request" {
    const t = std.testing;
    var logits: [256]f32 = @splat(-std.math.inf(f32));
    logits['A'] = 2.125;
    logits['B'] = 2;
    const s = try Service.open(t.io, std.heap.smp_allocator, .{ .synthetic = true }, 0);
    defer s.close();
    s.model.data.synthetic.test_logits = &logits;
    const request: Request = .{
        .messages = &.{.{ .role = .user, .content = "AAAAAA" }},
        .max_tokens = 5,
        .frequency_penalty = 0.25,
    };
    for (0..2) |_| {
        const result = try s.generate(t.allocator, request, null);
        defer t.allocator.free(result.text);
        try t.expectEqualStrings("ABABA", result.text);
    }
}

test "synthetic Flash cascade proposes neural drafts but returns only canonical target tokens" {
    const t = std.testing;
    const a = std.heap.smp_allocator;
    const base = try Service.open(t.io, a, .{ .synthetic_deepseek = true, .slots = 1, .context = 256 }, 0);
    defer base.close();
    const cascade = try Service.open(t.io, a, .{ .synthetic_deepseek = true, .slots = 1, .context = 256, .speculation = .cascade }, 0);
    defer cascade.close();
    const r: Request = .{ .messages = &.{.{ .role = .user, .content = "Compute 1+2." }}, .max_tokens = 20 };
    const plain = try base.generate(t.allocator, r, null);
    defer t.allocator.free(plain.text);
    const speculative_result = try cascade.generate(t.allocator, r, null);
    defer t.allocator.free(speculative_result.text);
    try t.expectEqualStrings(plain.text, speculative_result.text);
    try t.expectEqual(plain.completion_tokens, speculative_result.completion_tokens);
    try t.expect(speculative_result.stats.proposed > 0);
}

test "service streams decoded text, computes normalized embeddings and records tokens" {
    const t = std.testing;
    const s = try Service.open(t.io, std.heap.smp_allocator, .{ .synthetic = true }, 2);
    defer s.close();
    const Collector = struct {
        list: std.ArrayList(u8) = .empty,
        fn write(ptr: *anyopaque, b: []const u8) !void {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            try c.list.appendSlice(t.allocator, b);
        }
    };
    var collector: Collector = .{};
    defer collector.list.deinit(t.allocator);
    const result = try s.generate(t.allocator, .{ .messages = &.{.{ .role = .user, .content = "Hi" }}, .max_tokens = 4 }, .{ .context = &collector, .write = Collector.write });
    defer t.allocator.free(result.text);
    try t.expectEqualStrings(result.text, collector.list.items);
    try t.expectEqual(@as(usize, 4), result.completion_tokens);
    const embedding = try s.embed(t.allocator, "Hi");
    defer t.allocator.free(embedding.embedding);
    var norm: f32 = 0;
    for (embedding.embedding) |x| norm += x * x;
    try t.expectApproxEqAbs(@as(f32, 1), norm, 0.00001);
    const m = s.metrics();
    try t.expectEqual(@as(usize, 2), m.requests);
    try t.expectEqual(@as(usize, 4), m.generated);
    try t.expectEqual(@as(usize, 1), m.ttft_count);
    try t.expectEqual(@as(usize, 3), m.tpot_count);
}
