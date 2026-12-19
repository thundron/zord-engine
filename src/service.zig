//! Owns the inference thread and binds protocol-independent jobs to model
//! lanes. Prompt chunks and decode iterations are the only admission points.
const std = @import("std");
const chat = @import("chat_prompt.zig");
const backend_mod = @import("inference_backend.zig");
const scheduler_mod = @import("scheduler.zig");
const sampling = @import("sampling.zig");
const stream = @import("text_stream.zig");
const speculative = @import("speculative.zig");
const Allocator = std.mem.Allocator;
const Clock = std.Io.Clock.Timestamp;
const Backend = backend_mod.Backend;

pub const Options = backend_mod.Options;
pub const Metrics = scheduler_mod.Metrics;
pub const Request = struct {
    messages: []const chat.Message,
    max_tokens: usize = 64,
    temperature: f32 = 0,
    top_p: f32 = 1,
    top_k: usize = 0,
    stop: []const []const u8 = &.{},
    tools: ?[]const u8 = null,
    json_object: bool = false,
    thinking: bool = false,
};
pub const Sink = struct {
    context: *anyopaque,
    write: *const fn (*anyopaque, []const u8) anyerror!void,
};
pub const Stats = struct { ttft: f64 = 0, elapsed: f64 = 0, accepted: usize = 0, proposed: usize = 0 };
pub const Finish = enum { stop, length };
pub const Result = struct {
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    finish_reason: Finish,
    stats: Stats,
};
pub const Embedding = struct { embedding: []const f32, prompt_tokens: usize };

pub const Service = struct {
    a: Allocator,
    queue: scheduler_mod.Scheduler,
    backend: []const u8,
    model_id: []const u8,
    model_family: []const u8,
    model: Backend,
    thread: ?std.Thread = null,
    running: [scheduler_mod.max_slots]?*Job = @splat(null),
    candidates: []sampling.Candidate,

    pub fn open(io: std.Io, a: Allocator, opt: Options, max_queue: usize) !*Service {
        var model = try Backend.init(io, a, opt);
        errdefer model.deinit();
        const self = try a.create(Service);
        errdefer a.destroy(self);
        const candidates = try a.alloc(sampling.Candidate, model.vocab);
        errdefer a.free(candidates);
        self.* = .{
            .a = a,
            .queue = scheduler_mod.Scheduler.init(io, model.slots, max_queue),
            .backend = model.name,
            .model_id = model.model_id,
            .model_family = @tagName(model.model_family),
            .model = model,
            .candidates = candidates,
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
        self.a.free(self.candidates);
        self.model.deinit();
        self.a.destroy(self);
    }

    pub fn metrics(self: *Service) Metrics {
        return self.queue.metrics();
    }

    /// The caller owns result.text. Each sink delta is valid only for the
    /// callback; returning an error cancels inference and drains the ticket.
    pub fn generate(self: *Service, a: Allocator, request: Request, sink: ?Sink) !Result {
        const started = Clock.now(self.queue.io, .awake);
        const opts: sampling.Options = .{ .temperature = request.temperature, .top_p = request.top_p, .top_k = request.top_k };
        try sampling.validate(opts);
        if (request.messages.len == 0) return error.EmptyPrompt;
        if (request.max_tokens == 0 or request.max_tokens >= self.model.options.context) return error.InvalidContextLength;
        if (request.stop.len > 16) return error.TooManyStopSequences;
        for (request.stop) |s| if (s.len == 0 or s.len > 256 or !std.unicode.utf8ValidateSlice(s)) return error.InvalidStopSequence;
        const prompt_family: chat.Family = switch (self.model.model_family) {
            .qwen4_moe => .qwen4,
            .deepseek_v4 => .deepseek_v4,
        };
        const prompt = try chat.format(a, prompt_family, request.messages, request.thinking, request.tools, request.json_object);
        defer a.free(prompt);
        const ids = try self.model.encode(a, prompt);
        defer a.free(ids);
        try self.validateIds(ids, request.max_tokens);
        var media: ?chat.Media = null;
        for (request.messages) |message| if (message.media) |attachment| {
            if (media != null) return error.MultipleMediaAttachments;
            media = attachment;
        };
        if (media != null and !self.model.options.vision_enabled) return error.UnsupportedVisionOption;
        var job: Job = .{
            .arena = std.heap.ArenaAllocator.init(self.a),
            .started = started,
            .ids = ids,
            .prompt_tokens = ids.len,
            .kind = .{ .generation = .{ .sampling = opts, .limit = request.max_tokens, .stops = request.stop, .media = media, .streaming = sink != null } },
        };
        defer job.arena.deinit();
        try self.submit(&job, sink);
        const gen = &job.kind.generation;
        return .{ .text = try a.dupe(u8, gen.text.bytes.items), .prompt_tokens = job.prompt_tokens, .completion_tokens = gen.count, .finish_reason = gen.finish, .stats = gen.stats };
    }

    pub fn embed(self: *Service, a: Allocator, input: []const u8) !Embedding {
        const ids = try self.model.encode(a, input);
        defer a.free(ids);
        try self.validateIds(ids, 0);
        var job: Job = .{
            .arena = std.heap.ArenaAllocator.init(self.a),
            .started = Clock.now(self.queue.io, .awake),
            .ids = ids,
            .prompt_tokens = ids.len,
            .kind = .{ .embedding = &.{} },
        };
        defer job.arena.deinit();
        try self.submit(&job, null);
        return .{ .embedding = try a.dupe(f32, job.kind.embedding), .prompt_tokens = job.prompt_tokens };
    }

    fn validateIds(self: *const Service, ids: []const u32, decode: usize) !void {
        if (ids.len == 0) return error.EmptyPrompt;
        if (ids.len > self.model.options.context - decode) return error.InvalidContextLength;
        for (ids) |id| if (id >= self.model.vocab) return error.TokenOutOfRange;
    }

    fn submit(self: *Service, job: *Job, sink: ?Sink) !void {
        try self.queue.submit(&job.ticket);
        self.queue.acquire();
        defer self.queue.release();
        var cursor: usize = 0;
        var callback_failure: ?anyerror = null;
        while (true) {
            if (sink != null and callback_failure == null and cursor < job.chunks.items.len) {
                const next = job.chunks.items[cursor];
                cursor += 1;
                self.queue.release();
                var failure: ?anyerror = null;
                sink.?.write(sink.?.context, next) catch |err| {
                    failure = err;
                };
                self.queue.acquire();
                if (failure) |err| {
                    callback_failure = err;
                    job.ticket.cancelled = true;
                }
                continue;
            }
            if (job.ticket.phase == .finished) {
                if (callback_failure) |err| return err;
                if (job.ticket.failure) |err| return err;
                return;
            }
            self.queue.waitChangedLocked();
        }
    }

    fn run(self: *Service) void {
        while (true) {
            for (self.running[0..self.model.slots], 0..) |*slot, lane| {
                if (slot.* != null) continue;
                const ticket = self.queue.take() orelse break;
                const job: *Job = @alignCast(@fieldParentPtr("ticket", ticket));
                self.model.reset(lane) catch |err| {
                    self.queue.finish(ticket, err);
                    continue;
                };
                slot.* = job;
            }
            var work: [scheduler_mod.max_slots]Backend.Advance = undefined;
            var count: usize = 0;
            var active = false;
            for (self.running[0..self.model.slots], 0..) |*slot, lane| {
                const job = slot.* orelse continue;
                const done = if (self.queue.cancelled(&job.ticket)) error.Canceled else self.tick(job, lane);
                if (done) |finish| {
                    if (!finish) {
                        if (job.advance) |step| {
                            work[count] = step;
                            count += 1;
                            job.advance = null;
                        } else active = true;
                        continue;
                    }
                    self.queue.finish(&job.ticket, null);
                } else |err| self.queue.finish(&job.ticket, err);
                slot.* = null;
            }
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
                const next = if (step_error) |err| err else self.model.select(step.lane, self.candidates, gen.sampling, gen.random.random());
                if (next) |token| {
                    gen.next = token;
                    active = true;
                } else |err| {
                    self.queue.finish(&job.ticket, err);
                    slot.* = null;
                }
            }
            if (!active and !self.queue.waitForWork()) return;
        }
    }

    fn tick(self: *Service, job: *Job, lane: usize) !bool {
        const a = job.arena.allocator();
        if (job.cursor < job.ids.len) {
            const out: Backend.Output = switch (job.kind) {
                .embedding => .hidden,
                .generation => |gen| gen.output(),
            };
            const has_media = job.kind == .generation and job.kind.generation.media != null;
            if (job.cursor == 0 and !has_media) {
                job.cursor = try self.model.restorePrefix(lane, job.ids, out);
                if (job.cursor != 0) self.queue.recordPrefixHit();
            }
            const end = @min(job.cursor + 32, job.ids.len);
            if (has_media) {
                const gen = &job.kind.generation;
                const attachment: @import("vision_cli.zig").Sources = switch (gen.media.?) {
                    .image => |path| .{ .image = path },
                    .video => |frames| .{ .video = frames },
                };
                job.prompt_tokens = try self.model.prefillMedia(a, lane, job.ids, attachment, self.model.options.context - gen.limit, out);
                job.cursor = job.ids.len;
            } else if (job.cursor < end) {
                try self.model.prefill(lane, job.ids[job.cursor..end], if (end == job.ids.len) out else .none);
                job.cursor = end;
            }
            if (job.cursor < job.ids.len) return false;
            if (!has_media) self.model.rememberPrefix(lane, job.ids, out);
            switch (job.kind) {
                .embedding => {
                    const h = try self.model.hidden(a, lane);
                    try normalize(h);
                    job.kind.embedding = h;
                    return true;
                },
                .generation => |*gen| {
                    gen.next = try self.model.select(lane, self.candidates, gen.sampling, gen.random.random());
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
                gen.stats.accepted += verified.accepted;
                gen.stats.proposed += verified.proposed;
                for (verified.tokens[0..verified.count]) |token| if (try self.emit(job, token)) return true;
                try drafter.commit(verified.tokens[0..verified.count]);
                gen.next = verified.winner;
                return false;
            }
        }
        const token = gen.next;
        if (try self.emit(job, token)) return true;
        if (gen.draft) |*draft| try draft.commit(&.{token});
        job.advance = .{ .lane = lane, .token = token, .output = gen.output() };
        return false;
    }

    fn emit(self: *Service, job: *Job, token: u32) !bool {
        const gen = &job.kind.generation;
        const a = job.arena.allocator();
        const stamp = Clock.now(self.queue.io, .awake);
        if (!self.model.isEos(token)) {
            const first = gen.count == 0;
            const delay = seconds(if (first) job.started else gen.last.?, stamp);
            if (first) gen.stats.ttft = delay;
            gen.last = stamp;
            self.queue.recordToken(first, delay);
            gen.count += 1;
            var scratch: [1]u8 = undefined;
            const chunk = try gen.text.push(a, self.model.piece(token, &scratch), gen.stops);
            try self.publish(job, chunk);
            if (!gen.text.stopped and gen.count < gen.limit) return false;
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
        self.queue.signalChangedLocked();
    }
};

const Job = struct {
    ticket: scheduler_mod.Ticket = .{},
    arena: std.heap.ArenaAllocator,
    started: Clock,
    ids: []const u32,
    prompt_tokens: usize,
    cursor: usize = 0,
    advance: ?Backend.Advance = null,
    chunks: std.ArrayList([]const u8) = .empty,
    kind: union(enum) { generation: Generation, embedding: []const f32 },
};

const Generation = struct {
    sampling: sampling.Options,
    limit: usize,
    stops: []const []const u8,
    media: ?chat.Media,
    streaming: bool,
    text: stream.Text = .{},
    next: u32 = undefined,
    count: usize = 0,
    random: std.Random.DefaultPrng = std.Random.DefaultPrng.init(42),
    stats: Stats = .{},
    last: ?Clock = null,
    finish: Finish = .length,
    draft: ?speculative.Drafter = null,

    fn output(self: Generation) Backend.Output {
        return if (self.sampling.temperature == 0 or self.sampling.top_k == 1) .greedy else .logits;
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
