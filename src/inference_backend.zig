const std = @import("std");
const builtin = @import("builtin");
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
const metal = if (has_metal) @import("metal.zig") else struct {};
const metal_engine = if (has_metal) @import("qwen4_metal.zig") else struct {};
const metal_model = if (has_metal) @import("qwen4_model.zig") else struct {};
const vulkan = @import("vulkan.zig");
const vk_engine = @import("qwen4_vulkan.zig");
const config = @import("qwen4_config.zig");
const Hple = @import("hple.zig").Hple;
const tokenizer = @import("tokenizer.zig");
const vision = @import("vision_cli.zig");
const VisionPrompt = @import("qwen4_native.zig").VisionPrompt;
const speculative = @import("speculative.zig");
const family = @import("model_family.zig");
const sampling = @import("sampling.zig");
const flash = @import("deepseek_cpu.zig");
const inference = @import("inference_types.zig");
const Allocator = std.mem.Allocator;

pub const Device = enum { auto, metal, vulkan };
pub const Speculation = enum { off, sam, tree, cascade };
/// Sentinel used only before Backend.init resolves the model's limit. Keeping
/// it above all real limits also permits pre-load CLI token-limit checks.
pub const auto_context = std.math.maxInt(usize);
const legacy_context_limit = 262_144;
const legacy_context_default = 4096;
pub const Options = struct {
    root: ?[]const u8 = null,
    hple: ?[]const u8 = null,
    tokenizer: ?[]const u8 = null,
    backend: Device = .auto,
    synthetic: bool = false,
    synthetic_deepseek: bool = false,
    bits: u8 = 16,
    /// Independent of LM-head precision. Qwen4 supports 16-, 8- and 4-bit KV.
    kv_bits: u8 = 16,
    speculation: Speculation = .off,
    vision_enabled: bool = false,
    slots: ?usize = null,
    context: usize = auto_context,
    prefix_cache_size: usize = 0,
    /// When true, enable a default 2-slot prefix cache on backends that support it (used by chat).
    auto_prefix_cache: bool = false,
    /// Total prefix snapshot and key budget in MiB (64..131072).
    prefix_cache_mb: usize = 4096,
    sampling_overrides: sampling.Overrides = .{},
};

const mib = 1024 * 1024;
pub const min_prefix_cache_mb = 64;
pub const max_prefix_cache_mb = 131_072;

fn prefixCacheBudgetBytes(mb: usize) !u64 {
    if (mb < min_prefix_cache_mb or mb > max_prefix_cache_mb) return error.InvalidPrefixCacheMb;
    return @as(u64, @intCast(mb)) * mib;
}

fn resolveContext(request: usize, limit: usize, default: usize) !usize {
    const n = if (request == auto_context) @min(default, limit) else request;
    if (n < 2 or n > limit) return error.InvalidContextLength;
    return n;
}

pub const Backend = struct {
    a: Allocator,
    /// Resolved options: context is always an actual admission limit.
    options: Options,
    model_id: []const u8,
    model_family: family.Family,
    name: []const u8,
    slots: usize,
    eos: []const usize,
    eos_allocated: bool = false,
    vocab: usize,
    tok: ?tokenizer.Tokenizer = null,
    close_think_token: ?u32 = null,
    default_sampling: sampling.Options = .{},
    data: union(enum) {
        synthetic: Synthetic,
        flash_cpu: *flash.Engine,
        metal: if (has_metal) *Metal else noreturn,
        vulkan: if (vulkan.enabled) *Vulkan else noreturn,
    },

    fn resolveSampling(options: Options, defaults: sampling.Options, vocab: usize) !sampling.Options {
        const resolved = options.sampling_overrides.resolve(defaults);
        try sampling.validate(resolved);
        if (resolved.top_k > vocab) return error.InvalidSamplingParameters;
        return resolved;
    }

    fn loadGeneration(self: *Backend, io: std.Io, root: []const u8, fallback_eos: []const usize) !void {
        const cfg = try GenerationConfig.load(io, self.a, root, self.vocab);
        errdefer if (cfg.eos) |ids| self.a.free(ids);
        self.default_sampling = try resolveSampling(self.options, cfg.sampling, self.vocab);
        self.eos = cfg.eos orelse fallback_eos;
        self.eos_allocated = cfg.eos != null;
    }

    pub fn init(io: std.Io, a: Allocator, requested: Options) !Backend {
        var opt = requested;
        const prefix_budget_bytes = try prefixCacheBudgetBytes(opt.prefix_cache_mb);
        if (opt.context != auto_context) _ = try resolveContext(opt.context, config.max_context, config.max_context);
        if (opt.kv_bits != 16 and opt.kv_bits != 8 and opt.kv_bits != 4) return error.InvalidKvBits;
        if (opt.slots) |n| if (n == 0 or n > 16) return error.InvalidBatchSize;
        if (opt.synthetic_deepseek) {
            if (opt.root != null or opt.hple != null or opt.tokenizer != null or opt.vision_enabled or
                opt.synthetic or opt.bits != 16 or opt.kv_bits != 16 or opt.prefix_cache_size != 0) return error.InvalidSyntheticOptions;
            opt.context = try resolveContext(opt.context, legacy_context_limit, legacy_context_default);
            const n = opt.slots orelse 16;
            const instance = try flash.Engine.fromFixture(a, n, opt.context, opt.speculation == .cascade);
            errdefer instance.deinit(a);
            const name = try flashBackend(instance, a, opt.backend);
            return .{ .a = a, .options = opt, .model_id = "synthetic-deepseek", .model_family = .deepseek_v4, .name = name, .slots = n, .vocab = instance.graph.config.vocab_size, .eos = &.{}, .default_sampling = try resolveSampling(opt, .{}, instance.graph.config.vocab_size), .data = .{ .flash_cpu = instance } };
        }
        if (opt.synthetic) {
            if (opt.root != null or opt.hple != null or opt.tokenizer != null or opt.backend != .auto or opt.vision_enabled or
                opt.speculation != .off or opt.bits != 16 or opt.kv_bits != 16 or opt.prefix_cache_size != 0) return error.InvalidSyntheticOptions;
            opt.context = try resolveContext(opt.context, legacy_context_limit, legacy_context_default);
            return .{ .a = a, .options = opt, .model_id = "synthetic", .model_family = .qwen4_moe, .name = "cpu", .slots = opt.slots orelse 16, .vocab = 256, .eos = &.{}, .default_sampling = try resolveSampling(opt, .{}, 256), .data = .{ .synthetic = .{} } };
        }
        const root = opt.root orelse return error.InvalidArguments;
        const info = try identify(io, a, root);
        if (info.family == .deepseek_v4) {
            if (info.profile != .published_v41) return error.UnsupportedDeepSeekLayout;
            if (opt.prefix_cache_size != 0 or opt.bits == 8 or opt.kv_bits != 16) return error.UnsupportedDeepSeekBackendOption;
            opt.context = try resolveContext(opt.context, legacy_context_limit, legacy_context_default);
            const n = opt.slots orelse 1;
            var tok = try openTokenizer(io, a, opt.tokenizer orelse root);
            errdefer tok.deinit();
            const close_think = try closeThinkToken(&tok, a);
            const instance = try flash.Engine.open(io, a, root, opt.hple, n, opt.context, opt.speculation == .cascade);
            errdefer instance.deinit(a);
            const vocab = instance.graph.config.vocab_size;
            const name = try flashBackend(instance, a, opt.backend);
            var self: Backend = .{
                .a = a,
                .options = opt,
                .model_id = std.fs.path.basename(root),
                .model_family = .deepseek_v4,
                .name = name,
                .slots = n,
                .eos = undefined,
                .vocab = vocab,
                .tok = tok,
                .close_think_token = if (close_think != null and close_think.? < vocab) close_think else null,
                .data = .{ .flash_cpu = instance },
            };
            try self.loadGeneration(io, root, &.{1});
            return self;
        }
        const n: usize = opt.slots orelse (if (opt.speculation != .off or opt.vision_enabled or opt.backend == .vulkan or !has_metal) @as(usize, 1) else 4);
        var self: Backend = .{ .a = a, .options = opt, .model_id = std.fs.path.basename(root), .model_family = info.family, .name = undefined, .slots = n, .vocab = undefined, .eos = undefined, .data = undefined };
        self.tok = try openTokenizer(io, a, opt.tokenizer orelse root);
        errdefer self.tok.?.deinit();
        const close_think = try closeThinkToken(&self.tok.?, a);
        const use_metal = opt.backend == .metal or (opt.backend == .auto and has_metal);
        if (opt.prefix_cache_size == 0 and opt.auto_prefix_cache) opt.prefix_cache_size = 2;
        if (use_metal) {
            if (comptime !has_metal) return error.MetalBackendUnavailable;
            if (opt.speculation == .cascade) return error.MissingNeuralDraftHead;
            if (n != 1 and opt.speculation != .off) return error.UnsupportedBatchOptions;
            self.name = "metal";
            const resources = try Metal.open(io, a, opt, n, @intCast(prefix_budget_bytes));
            self.data = .{ .metal = resources };
            errdefer resources.close(a);
            self.options.context = resources.engines[0].capacity;
            self.vocab = resources.cfg.vocab_size;
            try self.loadGeneration(io, root, resources.cfg.eos_token_ids);
        } else {
            if (!vulkan.enabled) return error.VulkanDisabledAtBuildTime;
            if (opt.speculation == .cascade) return error.MissingNeuralDraftHead;
            if (n != 1 and opt.speculation != .off) return error.UnsupportedBatchOptions;
            self.name = "vulkan";
            // On 32-bit Vulkan targets the budget cannot exceed the host address space.
            const resources = try Vulkan.open(io, a, opt, n, @intCast(@min(prefix_budget_bytes, std.math.maxInt(usize))));
            self.data = .{ .vulkan = resources };
            errdefer resources.close(a);
            self.options.context = resources.engine.capacity;
            self.vocab = resources.cfg.vocab_size;
            try self.loadGeneration(io, root, resources.cfg.eos_token_ids);
        }
        if (close_think) |id| if (id < self.vocab) {
            self.close_think_token = id;
        };
        return self;
    }

    fn closeThinkToken(tok: *const tokenizer.Tokenizer, a: Allocator) !?u32 {
        const close = "</think>";
        const ids = try tok.encode(a, close);
        defer a.free(ids);
        return if (ids.len == 1 and std.mem.eql(u8, tok.piece(ids[0]), close)) ids[0] else null;
    }

    pub fn deinit(self: *Backend) void {
        switch (self.data) {
            .synthetic => {},
            .flash_cpu => |r| r.deinit(self.a),
            .metal => |resources| if (comptime has_metal) resources.close(self.a),
            .vulkan => |resources| if (comptime vulkan.enabled) resources.close(self.a),
        }
        if (self.tok) |*tok| tok.deinit();
        if (self.eos_allocated) self.a.free(self.eos);
        self.* = undefined;
    }

    pub fn encode(self: *const Backend, a: Allocator, text: []const u8) ![]u32 {
        if (self.tok) |*tok| return tok.encode(a, text);
        const ids = try a.alloc(u32, text.len);
        for (text, ids) |byte, *id| id.* = byte;
        return ids;
    }

    pub fn encodeNoSpecial(self: *const Backend, a: Allocator, text: []const u8) ![]u32 {
        if (self.tok) |*tok| return tok.encodeNoSpecial(a, text);
        const ids = try a.alloc(u32, text.len);
        for (text, ids) |byte, *id| id.* = byte;
        return ids;
    }

    pub fn piece(self: *const Backend, id: u32, scratch: *[1]u8) []const u8 {
        if (self.tok) |*tok| return tok.piece(id);
        scratch[0] = @intCast(id);
        return scratch;
    }

    pub fn isEos(self: *const Backend, id: u32) bool {
        return speculative.isEos(self.eos, id);
    }

    pub const Output = inference.Output;

    pub fn reset(self: *Backend, lane: usize) !void {
        switch (self.data) {
            .synthetic => |*s| {
                s.rows[lane] = @splat(0);
                if (builtin.is_test) s.test_decode_step[lane] = 0;
            },
            .flash_cpu => |r| r.reset(lane),
            .metal => |resources| if (comptime has_metal) {
                const target = resources.lane(lane);
                try target.engine.resetLane(target.index);
            },
            .vulkan => |resources| if (comptime vulkan.enabled) try resources.engine.resetLane(lane),
        }
    }

    pub fn prefill(self: *Backend, lane: usize, ids: []const u32, output: Output) !void {
        switch (self.data) {
            .synthetic => |*s| for (ids) |id| s.step(lane, id),
            .flash_cpu => |r| try r.prefill(lane, ids, output),
            .metal => |resources| if (comptime has_metal) {
                const target = resources.lane(lane);
                _ = try target.engine.prefillLane(&resources.hple, target.index, ids, output);
            },
            .vulkan => |resources| if (comptime vulkan.enabled) try resources.engine.prefillLane(&resources.hple, lane, ids, output),
        }
    }

    /// Both Qwen4 device backends use the same CPU vision preparation.
    pub fn qwenVisionConfig(self: *const Backend) ?*const config.Config {
        return switch (self.data) {
            .metal => |r| if (comptime has_metal) &r.cfg else unreachable,
            .vulkan => |r| if (comptime vulkan.enabled) &r.cfg else unreachable,
            else => null,
        };
    }

    pub fn prefillMedia(self: *Backend, a: Allocator, lane: usize, ids: []const u32, attachment: vision.Sources, max_prompt: usize, output: Output) !usize {
        if (!self.options.vision_enabled) return error.UnsupportedVisionOption;
        if (self.data == .flash_cpu) {
            const engine = self.data.flash_cpu;
            var prepared = try vision.prepareFlash(a, self.options.root.?, engine.graph.config, attachment, ids, max_prompt);
            defer prepared.deinit(a);
            try engine.prefillImage(lane, prepared.tokens, prepared.image_start, prepared.features.values, output);
            return prepared.tokens.len;
        }
        const cfg = self.qwenVisionConfig() orelse return error.UnsupportedVisionOption;
        var prepared = try vision.prepareSources(a, self.options.root.?, cfg, attachment, ids, max_prompt);
        defer prepared.deinit(a);
        try self.prefillVisionPrompt(lane, prepared.tokens, prepared.prompt(), output);
        return prepared.tokens.len;
    }

    /// Resume using coordinates from the full request, but send only the
    /// feature rows in this suffix and rebase their indices to the suffix.
    pub fn prefillVisionSlice(self: *Backend, a: Allocator, lane: usize, p: *const vision.Prepared, start: usize, end: usize, output: Output) !void {
        if (self.qwenVisionConfig() == null) return error.UnsupportedVisionOption;
        const prompt = try visionSlicePrompt(a, p, start, end);
        defer a.free(prompt.rows);
        try self.prefillVisionPrompt(lane, p.tokens[start..end], prompt, output);
    }

    fn prefillVisionPrompt(self: *Backend, lane: usize, ids: []const u32, prompt: VisionPrompt, output: Output) !void {
        switch (self.data) {
            .metal => |r| if (comptime has_metal) {
                const target = r.lane(lane);
                _ = try target.engine.prefillVisionLane(&r.hple, target.index, ids, prompt, output);
            },
            .vulkan => |r| if (comptime vulkan.enabled) try r.engine.prefillVisionLane(&r.hple, lane, ids, prompt, output),
            else => return error.UnsupportedVisionOption,
        }
    }

    pub fn step(self: *Backend, lane: usize, token: u32, output: Output) !void {
        switch (self.data) {
            .synthetic => |*s| {
                s.step(lane, token);
                if (builtin.is_test) s.test_decode_step[lane] += 1;
            },
            .flash_cpu => |r| try r.step(lane, token, output),
            .metal => |resources| if (comptime has_metal) {
                const target = resources.lane(lane);
                _ = try target.engine.stepLane(&resources.hple, target.index, token, output);
            },
            .vulkan => |resources| if (comptime vulkan.enabled) try resources.engine.stepLane(&resources.hple, lane, token, output),
        }
    }

    pub fn prefixCacheEnabled(self: *const Backend) bool {
        return self.options.prefix_cache_size != 0;
    }

    /// Entries are private to this backend's immutable model and HPLE file.
    /// A media span keys the replaced rows and their M-RoPE coordinates.
    pub fn restorePrefix(self: *Backend, lane: usize, ids: []const u32, media: []const vision.MediaSpan, output: Output) !usize {
        switch (self.data) {
            .metal => |r| if (comptime has_metal) {
                const target = r.lane(lane);
                return r.prefix.restoreWithMedia(target.engine, target.index, ids, media, output);
            },
            .vulkan => |r| if (comptime vulkan.enabled) {
                return r.prefix.restoreWithMedia(&r.engine, lane, ids, media, output);
            },
            else => {},
        }
        return 0;
    }

    pub const PrefixBudgetSkip = struct { required_bytes: usize, budget_bytes: usize };
    pub const PrefixRememberOutcome = union(enum) {
        disabled,
        reused,
        stored,
        skipped_budget: PrefixBudgetSkip,
    };

    /// Optional cache write: a budget skip does not mutate the cache or the lane.
    pub fn rememberPrefix(self: *Backend, lane: usize, ids: []const u32, media: []const vision.MediaSpan, output: Output) !PrefixRememberOutcome {
        switch (self.data) {
            .metal => |r| if (comptime has_metal) {
                const target = r.lane(lane);
                return r.prefix.rememberWithMedia(self.a, target.engine, target.index, ids, media, output);
            },
            .vulkan => |r| if (comptime vulkan.enabled) {
                return r.prefix.rememberWithMedia(self.a, &r.engine, lane, ids, media, output);
            },
            else => {},
        }
        return .disabled;
    }

    pub const Advance = inference.Advance;

    pub fn advance(self: *Backend, entries: []const Advance) !void {
        if (entries.len == 0) return;
        switch (self.data) {
            .metal => |resources| if (comptime has_metal) {
                _ = try resources.engines[0].stepActive(&resources.hple, entries);
            },
            .vulkan => |resources| if (comptime vulkan.enabled) try resources.engine.stepActive(&resources.hple, entries),
            else => for (entries) |entry| try self.step(entry.lane, entry.token, entry.output),
        }
    }

    /// Evaluate a causal chunk on lane 0 (caller resets lane 0 first) and invoke
    /// `on_row(ctx, pos_in_ids, logits)` for every position in `ids`.
    pub fn evalChunkLogits(
        self: *Backend,
        ids: []const u32,
        ctx: anytype,
        comptime on_row: fn (@TypeOf(ctx), usize, []const f32) anyerror!void,
    ) !void {
        switch (self.data) {
            .metal => |r| if (comptime has_metal) {
                try r.engines[0].evalChunkLogits(&r.hple, ids, ctx, on_row);
            },
            .vulkan => |r| if (comptime vulkan.enabled) {
                for (ids, 0..) |id, pos| {
                    try r.engine.stepLane(&r.hple, 0, id, .logits);
                    const seq = try r.engine.sequence(0);
                    try on_row(ctx, pos, seq.logits());
                }
            },
            .flash_cpu => |r| {
                for (ids, 0..) |id, pos| {
                    try r.step(0, id, .logits);
                    try on_row(ctx, pos, r.lanes[0].logits);
                }
            },
            .synthetic => |*s| {
                var synthetic_logits: [256]f32 = undefined;
                for (ids, 0..) |id, pos| {
                    try self.step(0, id, .logits);
                    s.fillLogits(0, &synthetic_logits);
                    try on_row(ctx, pos, &synthetic_logits);
                }
            },
        }
    }

    pub fn select(self: *Backend, lane: usize, work: sampling.Work, opt: sampling.Options, rng: std.Random, counts: ?*const sampling.TokenCounts, require_thought: bool) !u32 {
        if (!require_thought and opt.gpuGreedy()) switch (self.data) {
            .metal => |r| if (comptime has_metal) {
                const target = r.lane(lane);
                return target.engine.winnerLane(target.index) orelse error.InvalidLogits;
            },
            .vulkan => |r| if (comptime vulkan.enabled) return (try r.engine.sequence(lane)).winner(),
            else => {},
        };
        const mask: ?sampling.Mask = if (require_thought) .{ .close_think = self.close_think_token.?, .eos = self.eos } else null;
        var synthetic_logits: [256]f32 = undefined;
        const raw: []const f32 = switch (self.data) {
            .synthetic => |*s| blk: {
                s.fillLogits(lane, &synthetic_logits);
                break :blk &synthetic_logits;
            },
            .flash_cpu => |r| r.lanes[lane].logits,
            .metal => |r| if (comptime has_metal) blk: {
                const target = r.lane(lane);
                break :blk target.engine.logitsLane(target.index) orelse return error.InvalidLogits;
            } else unreachable,
            .vulkan => |r| if (comptime vulkan.enabled) (try r.engine.sequence(lane)).logits() else unreachable,
        };
        return work.pickAdjusted(raw, opt, rng, counts, mask);
    }

    pub fn hidden(self: *Backend, a: Allocator, lane: usize) ![]f32 {
        return switch (self.data) {
            .synthetic => |*s| a.dupe(f32, &s.rows[lane]),
            .flash_cpu => |r| a.dupe(f32, r.lanes[lane].hidden),
            .metal => |r| if (comptime has_metal) blk: {
                const target = r.lane(lane);
                break :blk a.dupe(f32, target.engine.hiddenStateLane(target.index) orelse return error.HiddenStateUnavailable);
            } else unreachable,
            .vulkan => |r| if (comptime vulkan.enabled) a.dupe(f32, (try r.engine.sequence(lane)).hiddenState() orelse return error.HiddenStateUnavailable) else unreachable,
        };
    }

    pub fn neuralPropose(self: *Backend, lane: usize, anchor: u32, limit: usize) !speculative.CandidateTree {
        return switch (self.data) {
            .flash_cpu => |r| if (self.isEos(anchor)) .{} else r.propose(lane, anchor, limit),
            else => error.MissingNeuralDraftHead,
        };
    }

    pub const Verified = struct {
        tokens: [speculative.max_nodes]u32 = undefined,
        count: usize = 0,
        accepted: usize = 0,
        proposed: usize = 0,
        winner: u32 = undefined,
    };

    pub fn verify(self: *Backend, lane: usize, tree: *const speculative.CandidateTree, limit: usize) !Verified {
        switch (self.data) {
            .flash_cpu => |r| {
                // The scalar backend evaluates matching ancestors serially.
                // It never publishes an unverified draft or mutates a rejected branch.
                try tree.validate();
                var random = std.Random.DefaultPrng.init(0);
                const target_rng = random.random();
                var v: Verified = .{ .winner = try sampling.pick(r.lanes[lane].logits, &.{}, .{}, target_rng), .proposed = tree.count -| 1 };
                var parent: ?speculative.NodeIndex = null;
                while (v.count < limit) {
                    const index = for (tree.nodes(), 0..) |node, i| {
                        if (node.parent == parent and node.token == v.winner) break @as(speculative.NodeIndex, @intCast(i));
                    } else break;
                    v.tokens[v.count] = v.winner;
                    v.count += 1;
                    if (parent != null) v.accepted += 1;
                    if (self.isEos(v.winner)) break;
                    try r.step(lane, v.winner, .greedy);
                    v.winner = try sampling.pick(r.lanes[lane].logits, &.{}, .{}, target_rng);
                    parent = index;
                }
                if (v.count == 0) return error.MissingAnchor;
                return v;
            },
            .metal => |r| if (comptime has_metal) {
                const target = r.lane(lane);
                const res = try target.engine.verifyTree(&r.hple, tree, limit, self.eos);
                return summarize(res);
            } else unreachable,
            .vulkan => |r| if (comptime vulkan.enabled) {
                const target = try r.engine.sequence(lane);
                return summarize(try target.verifyTree(&r.hple, tree, limit, self.eos));
            } else unreachable,
            else => return error.UnsupportedSpeculativeBackend,
        }
    }

    fn summarize(result: speculative.Verification) Verified {
        var v: Verified = .{ .count = result.retained, .accepted = result.retained - 1, .proposed = result.processed - 1, .winner = result.next };
        @memcpy(v.tokens[0..v.count], result.committed());
        return v;
    }
};

/// Borrow positions and features from the full prompt and own only the rebased rows.
fn visionSlicePrompt(a: Allocator, p: *const vision.Prepared, start: usize, end: usize) !VisionPrompt {
    const first = std.sort.partitionPoint(usize, p.rows, start, rowBefore);
    const last = first + std.sort.partitionPoint(usize, p.rows[first..], end, rowBefore);
    const relative = try a.alloc(usize, last - first);
    for (relative, p.rows[first..last]) |*dest, row| dest.* = row - start;
    return .{
        .positions = p.positions.values[start..end],
        .rows = relative,
        .features = p.features.values[first * p.features.width .. last * p.features.width],
    };
}

fn rowBefore(limit: usize, row: usize) bool {
    return row < limit;
}

fn flashBackend(instance: *flash.Engine, a: Allocator, device: Device) ![]const u8 {
    switch (device) {
        .auto => return "cpu",
        .metal => try instance.enableAttention(a, .metal),
        .vulkan => try instance.enableAttention(a, .vulkan),
    }
    return @tagName(device);
}

fn identify(io: std.Io, a: Allocator, path: []const u8) !family.Info {
    const config_path = try std.fs.path.join(a, &.{ path, "config.json" });
    defer a.free(config_path);
    const data = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(config.max_config_len));
    defer a.free(data);
    return family.identify(a, data);
}

fn openTokenizer(io: std.Io, a: Allocator, path_or_dir: []const u8) !tokenizer.Tokenizer {
    const path = if (std.mem.endsWith(u8, path_or_dir, ".json")) try a.dupe(u8, path_or_dir) else try std.fs.path.join(a, &.{ path_or_dir, "tokenizer.json" });
    defer a.free(path);
    const input = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 * 1024 * 1024)) catch |err| switch (err) {
        error.FileNotFound => blk: {
            if (std.mem.eql(u8, path, path_or_dir)) return err;
            const compat = try std.fs.path.join(a, &.{ path_or_dir, "tokenizer-compat", "tokenizer.json" });
            defer a.free(compat);
            break :blk try std.Io.Dir.cwd().readFileAlloc(io, compat, a, .limited(128 * 1024 * 1024));
        },
        else => return err,
    };
    defer a.free(input);
    return tokenizer.Tokenizer.init(a, input);
}

const GenerationConfig = struct {
    sampling: sampling.Options = .{},
    eos: ?[]usize = null,

    fn load(io: std.Io, a: Allocator, root: []const u8, vocab: usize) !GenerationConfig {
        const path = try std.fs.path.join(a, &.{ root, "generation_config.json" });
        defer a.free(path);
        const data = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(config.max_config_len)) catch |err| switch (err) {
            error.FileNotFound => return .{},
            else => return err,
        };
        defer a.free(data);
        const parsed = try std.json.parseFromSlice(std.json.Value, a, data, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidGenerationConfig;
        const fields = parsed.value.object;
        const do_sample = switch (fields.get("do_sample") orelse .null) {
            .null => false,
            .bool => |enabled| enabled,
            else => return error.InvalidGenerationConfig,
        };
        var cfg: GenerationConfig = .{};
        cfg.sampling.temperature = if (do_sample) 1 else 0;
        inline for (@typeInfo(@TypeOf(sampling.float_ranges)).@"struct".field_names) |key| {
            if (fields.get(key)) |val| if (val != .null) {
                const n: f64 = switch (val) {
                    .integer => |x| @floatFromInt(x),
                    .float => |x| x,
                    else => return error.InvalidGenerationConfig,
                };
                if (!@field(sampling.float_ranges, key).contains(n)) return error.InvalidGenerationConfig;
                @field(cfg.sampling, key) = @floatCast(n);
            };
        }
        if (!do_sample) cfg.sampling.temperature = 0;
        cfg.sampling.top_k = switch (fields.get("top_k") orelse .null) {
            .null => 0,
            .integer => |n| if (n >= 0 and n <= vocab) @intCast(n) else return error.InvalidGenerationConfig,
            else => return error.InvalidGenerationConfig,
        };
        const value = fields.get("eos_token_id") orelse return cfg;
        if (value == .null) return cfg;
        const values: []const std.json.Value = if (value == .array) value.array.items else &.{value};
        if (values.len == 0 or values.len > 64) return error.InvalidGenerationConfig;
        const ids = try a.alloc(usize, values.len);
        errdefer a.free(ids);
        for (values, ids) |val, *id| {
            if (val != .integer or val.integer < 0 or val.integer >= vocab) return error.InvalidGenerationConfig;
            id.* = @intCast(val.integer);
        }
        cfg.eos = ids;
        return cfg;
    }
};

test "generation configuration loads sampling defaults with EOS and overlays server settings" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const file = "generation_config.json";
    const vocab = 248_320;
    try t.expectEqual(GenerationConfig{}, try GenerationConfig.load(t.io, t.allocator, root, vocab));
    try tmp.dir.writeFile(t.io, .{ .sub_path = file, .data = "{\"eos_token_id\":17}" });
    {
        const eos_only = try GenerationConfig.load(t.io, t.allocator, root, vocab);
        defer t.allocator.free(eos_only.eos.?);
        try t.expectEqualSlices(usize, &.{17}, eos_only.eos.?);
        try t.expectEqual(sampling.Options{}, eos_only.sampling);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = file, .data =
        \\{"do_sample":true,"temperature":1.0,"top_k":20,"top_p":0.95,"min_p":0.05,
        \\ "presence_penalty":0.5,"frequency_penalty":-0.25,"repetition_penalty":1.2,"eos_token_id":[248046,248044]}
    });
    const cfg = try GenerationConfig.load(t.io, t.allocator, root, vocab);
    defer t.allocator.free(cfg.eos.?);
    try t.expectEqualSlices(usize, &.{ 248046, 248044 }, cfg.eos.?);
    var expected: sampling.Options = .{ .temperature = 1, .top_k = 20, .top_p = 0.95, .min_p = 0.05, .presence_penalty = 0.5, .frequency_penalty = -0.25, .repetition_penalty = 1.2 };
    try t.expectEqual(expected, cfg.sampling);
    expected.temperature = 0;
    expected.top_p = 1;
    expected.presence_penalty = 0;
    const opt: Options = .{ .sampling_overrides = .{ .temperature = 0, .top_p = 1, .presence_penalty = 0 } };
    try t.expectEqual(expected, try Backend.resolveSampling(opt, cfg.sampling, vocab));
    try t.expectError(error.InvalidSamplingParameters, Backend.resolveSampling(.{ .sampling_overrides = .{ .top_k = vocab + 1 } }, cfg.sampling, vocab));

    try tmp.dir.writeFile(t.io, .{ .sub_path = file, .data = "{\"do_sample\":false,\"temperature\":1.0,\"top_k\":20,\"top_p\":0.95}" });
    const greedy = try GenerationConfig.load(t.io, t.allocator, root, vocab);
    try t.expectEqual(sampling.Options{ .top_k = 20, .top_p = 0.95 }, greedy.sampling);
}

fn openHple(io: std.Io, a: Allocator, opt: Options) !Hple {
    if (opt.hple) |path| return Hple.openWithIo(a, io, path);
    const root = opt.root.?;
    var dir = try std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
    defer dir.close(io);
    var scan = dir.iterate();
    var path: ?[]const u8 = null;
    defer if (path) |p| a.free(p);
    while (try scan.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".hple") or (entry.kind != .file and entry.kind != .sym_link)) continue;
        if (path != null) return error.AmbiguousHple;
        path = try std.fs.path.join(a, &.{ root, entry.name });
    }
    return Hple.openWithIo(a, io, path orelse return error.MissingHple);
}

const MetalPrefixCache = if (has_metal) PrefixCacheFor(metal_engine.PrefixSnapshot) else void;
const VulkanPrefixCache = if (vulkan.enabled) PrefixCacheFor(vk_engine.PrefixSnapshot) else void;

// Parameterized so retention can be tested with accounted bytes, not large allocations.
fn PrefixCacheFor(comptime Snapshot: type) type {
    return struct {
        const Self = @This();
        const Entry = struct {
            ids: []u32,
            media: []vision.MediaSpan,
            snapshot: Snapshot,
            output: Backend.Output,
            bytes: usize,
            touched: u64,

            fn deinit(self: *Entry, a: Allocator) void {
                a.free(self.ids);
                a.free(self.media);
                self.snapshot.deinit();
            }
        };
        entries: []?Entry,
        budget: usize,
        used: usize = 0,
        clock: u64 = 0,

        fn init(a: Allocator, n: usize, budget: usize) !Self {
            const entries = try a.alloc(?Entry, n);
            @memset(entries, null);
            return .{ .entries = entries, .budget = budget };
        }
        fn deinit(self: *Self, a: Allocator) void {
            for (self.entries) |*e| if (e.*) |*entry| entry.deinit(a);
            a.free(self.entries);
        }
        fn nextTouch(self: *Self) u64 {
            self.clock +%= 1;
            return self.clock;
        }
        fn restore(self: *Self, engine: anytype, lane: usize, ids: []const u32, output: Backend.Output) !usize {
            return self.restoreWithMedia(engine, lane, ids, &.{}, output);
        }
        fn compatibleOutput(saved: Backend.Output, requested: Backend.Output) bool {
            // Greedy and logits snapshots both retain the same LM-head input.
            return saved == requested or ((saved == .greedy or saved == .logits) and (requested == .greedy or requested == .logits));
        }
        fn restoreWithMedia(self: *Self, engine: anytype, lane: usize, ids: []const u32, media: []const vision.MediaSpan, output: Backend.Output) !usize {
            var best: ?*Entry = null;
            var len: usize = 0;
            for (self.entries) |*slot| if (slot.*) |*entry| {
                const n = entry.ids.len;
                if (n <= len or n > ids.len or (n == ids.len and !compatibleOutput(entry.output, output))) continue;
                if (std.mem.eql(u32, entry.ids, ids[0..n]) and sameMedia(entry.media, media, n)) {
                    best = entry;
                    len = n;
                }
            };
            if (best) |entry| {
                try engine.restoreLane(lane, &entry.snapshot);
                if (len == ids.len and entry.output != output) try engine.projectRestoredHead(lane, output);
                entry.touched = self.nextTouch();
            }
            return len;
        }
        fn sameMedia(saved: []const vision.MediaSpan, request: []const vision.MediaSpan, n: usize) bool {
            // Vision prefill uses different kernels and slab boundaries than
            // plain text; keep the two paths separate even before the first image.
            if ((saved.len == 0) != (request.len == 0) or saved.len > request.len) return false;
            // Do not match into a new vision span, even if the expanded token
            // IDs happen to be identical. Spans after the prefix are irrelevant.
            if (saved.len < request.len and request[saved.len].start < n) return false;
            for (saved, request[0..saved.len]) |x, y| {
                if (x.start != y.start or x.end != y.end or !std.mem.eql(u8, &x.digest, &y.digest)) return false;
            }
            return true;
        }
        fn remember(self: *Self, a: Allocator, engine: anytype, lane: usize, ids: []const u32, output: Backend.Output) !Backend.PrefixRememberOutcome {
            return self.rememberWithMedia(a, engine, lane, ids, &.{}, output);
        }
        fn rememberWithMedia(self: *Self, a: Allocator, engine: anytype, lane: usize, ids: []const u32, media: []const vision.MediaSpan, output: Backend.Output) !Backend.PrefixRememberOutcome {
            if (self.entries.len == 0) return .disabled;
            // Callers capture at complete span boundaries, never mid-image.
            std.debug.assert(media.len == 0 or media[media.len - 1].end <= ids.len);
            for (self.entries) |*slot| if (slot.*) |*entry| {
                if (compatibleOutput(entry.output, output) and std.mem.eql(u32, entry.ids, ids) and sameMedia(entry.media, media, ids.len)) {
                    entry.touched = self.nextTouch();
                    return .reused;
                }
            };
            const token_bytes = try std.math.mul(usize, ids.len, @sizeOf(u32));
            const media_bytes = try std.math.mul(usize, media.len, @sizeOf(vision.MediaSpan));
            const key_bytes = try std.math.add(usize, token_bytes, media_bytes);
            const bytes = try std.math.add(usize, try engine.snapshotBytes(lane), key_bytes);
            if (bytes > self.budget) return .{ .skipped_budget = .{ .required_bytes = bytes, .budget_bytes = self.budget } };
            const i = self.makeRoom(a, bytes);
            const saved = try a.dupe(u32, ids);
            errdefer a.free(saved);
            const saved_media = try a.dupe(vision.MediaSpan, media);
            errdefer a.free(saved_media);
            const snap = try engine.snapshotLane(lane, self.budget - self.used - key_bytes);
            std.debug.assert(snap.byteSize() == bytes - key_bytes);
            self.entries[i] = .{ .ids = saved, .media = saved_media, .snapshot = snap, .output = output, .bytes = bytes, .touched = self.nextTouch() };
            self.used += bytes;
            return .stored;
        }
        fn makeRoom(self: *Self, a: Allocator, bytes: usize) usize {
            const max_used = self.budget - bytes;
            while (true) {
                var empty: ?usize = null;
                var oldest: ?usize = null;
                for (self.entries, 0..) |maybe, j| if (maybe) |entry| {
                    if (oldest == null or entry.touched < self.entries[oldest.?].?.touched) oldest = j;
                } else {
                    empty = j;
                };
                if (empty != null and self.used <= max_used) return empty.?;
                const j = oldest.?;
                self.used -= self.entries[j].?.bytes;
                self.entries[j].?.deinit(a);
                self.entries[j] = null;
            }
        }
    };
}

const Metal = if (has_metal) struct {
    cfg: config.Config,
    hple: Hple,
    device: metal.Device,
    model: metal_model.Model,
    engines: []metal_engine.Engine,
    width: usize,
    prefix: MetalPrefixCache,

    fn open(io: std.Io, a: Allocator, opt: Options, n: usize, prefix_budget_bytes: usize) !*Metal {
        const pool = metal.Pool.init();
        defer pool.deinit();
        const self = try a.create(Metal);
        errdefer a.destroy(self);
        const root = opt.root.?;
        self.cfg = try config.Config.load(a, root);
        errdefer self.cfg.deinit();
        const capacity = try resolveContext(opt.context, @min(config.max_context, self.cfg.max_position_embeddings), config.max_context);
        try metal_engine.validateConfig(&self.cfg);
        var quant = try config.QuantizationConfig.load(a, root);
        defer quant.deinit();
        self.hple = try openHple(io, a, opt);
        errdefer self.hple.deinit();
        self.device = try metal.Device.init();
        errdefer self.device.deinit();
        const quant_library = if (opt.bits == 16) null else try self.device.loadLibrary(@embedFile("zord_qwen4.metallib"));
        defer if (quant_library) |library| library.deinit();
        self.model = try metal_model.Model.openWithOptions(a, self.device, root, .{
            .affine_head_bits = if (opt.bits == 16) null else opt.bits,
            .quant_library = quant_library,
        });
        errdefer self.model.deinit();
        self.width = n;
        self.engines = try a.alloc(metal_engine.Engine, std.math.divCeil(usize, n, self.width) catch unreachable);
        errdefer a.free(self.engines);
        var ready: usize = 0;
        errdefer for (self.engines[0..ready]) |*engine| engine.deinit();
        for (self.engines) |*engine| {
            engine.* = try metal_engine.Engine.initBatchWithKv(a, self.device, &self.model, capacity, opt.bits, self.width, opt.kv_bits);
            ready += 1;
            // Honor a serving slab of up to 256 rows in one engine submission.
            engine.prefill_chunk = metal_engine.max_prefill_chunk;
            if (opt.speculation != .off and !engine.supportsSpeculative()) return error.UnsupportedSpeculativeBackend;
        }
        self.prefix = try MetalPrefixCache.init(a, opt.prefix_cache_size, prefix_budget_bytes);
        return self;
    }
    fn close(self: *Metal, a: Allocator) void {
        self.prefix.deinit(a);
        for (self.engines) |*engine| engine.deinit();
        a.free(self.engines);
        self.model.deinit();
        self.device.deinit();
        self.hple.deinit();
        self.cfg.deinit();
        a.destroy(self);
    }
    fn lane(self: *Metal, n: usize) struct { engine: *metal_engine.Engine, index: usize } {
        return .{ .engine = &self.engines[n / self.width], .index = n % self.width };
    }
} else struct {};

const Vulkan = if (vulkan.enabled) struct {
    cfg: config.Config,
    hple: Hple,
    device: vulkan.Device,
    engine: vk_engine.Engine,
    prefix: VulkanPrefixCache,

    fn open(io: std.Io, a: Allocator, opt: Options, lanes: usize, prefix_budget_bytes: usize) !*Vulkan {
        const self = try a.create(Vulkan);
        errdefer a.destroy(self);
        self.cfg = try config.Config.load(a, opt.root.?);
        errdefer self.cfg.deinit();
        // Vulkan still allocates its KV cache at startup; keep its existing default.
        const capacity = try resolveContext(opt.context, @min(legacy_context_limit, self.cfg.max_position_embeddings), legacy_context_default);
        try vk_engine.validateConfig(&self.cfg);
        self.hple = try openHple(io, a, opt);
        errdefer self.hple.deinit();
        self.device = try vulkan.Device.init();
        errdefer self.device.deinit();
        self.engine = try vk_engine.Engine.initBatchWithKv(a, &self.device, opt.root.?, &self.cfg, capacity, opt.bits, lanes, opt.kv_bits);
        errdefer self.engine.deinit();
        if (opt.speculation != .off) try self.engine.prepareSpeculation();
        self.prefix = try VulkanPrefixCache.init(a, opt.prefix_cache_size, prefix_budget_bytes);
        return self;
    }
    fn close(self: *Vulkan, a: Allocator) void {
        self.prefix.deinit(a);
        self.engine.deinit();
        self.device.deinit();
        self.hple.deinit();
        self.cfg.deinit();
        a.destroy(self);
    }
} else struct {};

test "Qwen4 backend context resolves model defaults without lifting explicit limits" {
    const t = std.testing;
    try t.expectEqual(config.max_context, try resolveContext(auto_context, config.max_context, config.max_context));
    try t.expectEqual(262_144, try resolveContext(auto_context, 262_144, config.max_context));
    try t.expectEqual(1234, try resolveContext(1234, config.max_context, config.max_context));
    try t.expectError(error.InvalidContextLength, resolveContext(config.max_context, 262_144, config.max_context));
    try t.expectError(error.InvalidContextLength, resolveContext(0, config.max_context, config.max_context));
    try t.expectError(error.InvalidContextLength, resolveContext(1, config.max_context, config.max_context));
    try t.expectError(error.InvalidKvBits, Backend.init(t.io, t.allocator, .{ .synthetic = true, .kv_bits = 6 }));
    try t.expectError(error.InvalidSyntheticOptions, Backend.init(t.io, t.allocator, .{ .synthetic = true, .kv_bits = 4 }));
    var backend = try Backend.init(t.io, t.allocator, .{ .synthetic = true });
    defer backend.deinit();
    try t.expectEqual(legacy_context_default, backend.options.context);
}

test "Qwen4 Vulkan backend accepts combined vision, KV precision, and prefix cache options" {
    if (!vulkan.enabled) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    // Identification and tokenization succeed, but Vulkan.open stops at the
    // config parser, before opening weights, HPLE, or a GPU device.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen4_moe","rope_parameters":{"rope_type":"fixture"}}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data =
        \\{"pre_tokenizer":{"type":"ByteLevel"},"decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        \\ "added_tokens":[{"id":1,"content":"</think>","normalized":false}]}
    });
    for ([_]bool{ false, true }) |enabled| {
        for ([_]usize{ 0, 4 }) |prefix_size| {
            for ([_]u8{ 16, 8, 4 }) |bits| {
                try t.expectError(error.UnsupportedRopeType, Backend.init(t.io, t.allocator, .{
                    .root = root,
                    .backend = .vulkan,
                    .vision_enabled = enabled,
                    .prefix_cache_size = prefix_size,
                    .prefix_cache_mb = 64,
                    .kv_bits = bits,
                }));
            }
        }
    }
}

test "Qwen4 vision prefill slices retain absolute coordinates and rebase sparse feature rows" {
    const t = std.testing;
    const a = t.allocator;
    var positions = [_][3]i64{
        .{ 0, 0, 0 }, .{ 1, 1, 1 }, .{ 2, 2, 2 }, .{ 2, 3, 2 },
        .{ 4, 4, 4 }, .{ 5, 5, 5 }, .{ 5, 5, 6 }, .{ 7, 7, 7 },
    };
    var tokens = [_]u32{ 10, 11, 12, 12, 13, 14, 14, 15 };
    var rows = [_]usize{ 2, 3, 5, 6 };
    var features = [_]f32{ 20, 21, 30, 31, 50, 51, 60, 61 };
    const p: vision.Prepared = .{
        .tokens = &tokens,
        .rows = &rows,
        .features = .{ .values = &features, .rows = rows.len, .width = 2 },
        .positions = .{ .values = &positions, .delta = 0 },
        .media = &.{},
    };
    const slice = try visionSlicePrompt(a, &p, 3, 6);
    defer a.free(slice.rows);
    try t.expectEqualSlices([3]i64, &.{ .{ 2, 3, 2 }, .{ 4, 4, 4 }, .{ 5, 5, 5 } }, slice.positions);
    try t.expectEqualSlices(usize, &.{ 0, 2 }, slice.rows);
    try t.expectEqualSlices(f32, &.{ 30, 31, 50, 51 }, slice.features);

    const tail = try visionSlicePrompt(a, &p, 7, 8);
    defer a.free(tail.rows);
    try t.expectEqualSlices([3]i64, &.{.{ 7, 7, 7 }}, tail.positions);
    try t.expectEqual(0, tail.rows.len);
    try t.expectEqual(0, tail.features.len);
}

test "prefix cache budget validates MiB before conversion" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 4096) * mib, try prefixCacheBudgetBytes((Options{}).prefix_cache_mb));
    try t.expectEqual(@as(u64, 64) * mib, try prefixCacheBudgetBytes(64));
    try t.expectEqual(@as(u64, 131072) * mib, try prefixCacheBudgetBytes(131072));
    try t.expectError(error.InvalidPrefixCacheMb, prefixCacheBudgetBytes(63));
    try t.expectError(error.InvalidPrefixCacheMb, prefixCacheBudgetBytes(131073));
    try t.expectError(error.InvalidPrefixCacheMb, Backend.init(t.io, t.allocator, .{ .synthetic = true, .prefix_cache_mb = std.math.maxInt(usize) }));
    var backend = try Backend.init(t.io, t.allocator, .{ .synthetic = true });
    defer backend.deinit();
    try t.expectEqual(.disabled, try backend.rememberPrefix(0, &.{1}, &.{}, .greedy));
}

test "Vulkan prefix cache initializes and dispatches without a device" {
    if (comptime !vulkan.enabled) return error.SkipZigTest;
    const t = std.testing;
    var opt: Options = .{ .backend = .vulkan, .vision_enabled = true, .kv_bits = 8, .prefix_cache_size = 4, .prefix_cache_mb = 64 };
    const budget: usize = @intCast(try prefixCacheBudgetBytes(opt.prefix_cache_mb));
    const media = [_]vision.MediaSpan{.{ .start = 0, .end = 1, .digest = @splat(1) }};
    // An empty cache misses without a GPU. A media write reaches the lane's
    // snapshot validation, and a zero-slot cache never consults the lane.
    var resources: Vulkan = undefined;
    var backend: Backend = .{
        .a = t.allocator,
        .options = opt,
        .model_id = "test",
        .model_family = .qwen4_moe,
        .name = "vulkan",
        .slots = 1,
        .eos = &.{},
        .vocab = 256,
        .data = .{ .vulkan = &resources },
    };
    {
        resources.prefix = try VulkanPrefixCache.init(t.allocator, opt.prefix_cache_size, budget);
        defer resources.prefix.deinit(t.allocator);
        try t.expect(backend.prefixCacheEnabled());
        try t.expectEqual(opt.prefix_cache_size, resources.prefix.entries.len);
        try t.expectEqual(64 * mib, resources.prefix.budget);
        try t.expectEqual(0, resources.prefix.used);
        try t.expectEqual(0, try backend.restorePrefix(0, &.{1}, &.{}, .greedy));
        try t.expectEqual(0, try backend.restorePrefix(0, &.{1}, &media, .greedy));
        try resources.engine.resetLane(0);
        try t.expectError(error.EmptyPrefix, backend.rememberPrefix(0, &.{1}, &media, .greedy));
    }
    opt.prefix_cache_size = 0;
    backend.options = opt;
    resources.prefix = try VulkanPrefixCache.init(t.allocator, opt.prefix_cache_size, budget);
    defer resources.prefix.deinit(t.allocator);
    try t.expect(!backend.prefixCacheEnabled());
    try t.expectEqual(.disabled, try backend.rememberPrefix(0, &.{1}, &media, .greedy));
}

test "prefix cache reprojects a greedy hit only at an exact prompt match" {
    const Snapshot = struct {
        mode: Backend.Output,

        fn byteSize(_: *const @This()) usize {
            return 1;
        }
        fn deinit(_: *@This()) void {}
    };
    const Engine = struct {
        restored: ?Backend.Output = null,
        projected: ?Backend.Output = null,

        fn snapshotBytes(_: *const @This(), _: usize) !usize {
            return 1;
        }
        fn snapshotLane(_: *const @This(), _: usize, _: usize) !Snapshot {
            return .{ .mode = .greedy };
        }
        fn restoreLane(self: *@This(), _: usize, snap: *const Snapshot) !void {
            self.restored = snap.mode;
        }
        fn projectRestoredHead(self: *@This(), _: usize, output: Backend.Output) !void {
            self.projected = output;
        }
    };
    const t = std.testing;
    const a = t.allocator;
    var cache = try PrefixCacheFor(Snapshot).init(a, 2, 1024);
    defer cache.deinit(a);
    var engine: Engine = .{};
    try t.expectEqual(.stored, try cache.remember(a, &engine, 0, &.{1}, .greedy));
    try t.expectEqual(0, try cache.restore(&engine, 0, &.{1}, .hidden));
    try t.expectEqual(null, engine.restored);
    try t.expectEqual(1, try cache.restore(&engine, 0, &.{ 1, 2 }, .logits));
    try t.expectEqual(.greedy, engine.restored.?);
    try t.expectEqual(null, engine.projected);
    try t.expectEqual(.reused, try cache.remember(a, &engine, 0, &.{1}, .logits));
    try t.expectEqual(1, try cache.restore(&engine, 0, &.{1}, .logits));
    try t.expectEqual(.logits, engine.projected.?);
}

test "multimodal prefix cache compares covered spans, not just expanded IDs" {
    const Snapshot = struct {
        fn byteSize(_: *const @This()) usize {
            return 1;
        }
        fn deinit(_: *@This()) void {}
    };
    const Engine = struct {
        fn snapshotBytes(_: @This(), _: usize) !usize {
            return 1;
        }
        fn snapshotLane(_: @This(), _: usize, _: usize) !Snapshot {
            return .{};
        }
        fn restoreLane(_: @This(), _: usize, _: *const Snapshot) !void {}
        fn projectRestoredHead(_: @This(), _: usize, _: Backend.Output) !void {
            return error.UnexpectedHeadProjection;
        }
    };
    const a = std.testing.allocator;
    var cache = try PrefixCacheFor(Snapshot).init(a, 4, 1024);
    defer cache.deinit(a);
    const engine: Engine = .{};
    const original = [_]vision.MediaSpan{
        .{ .start = 1, .end = 3, .digest = @splat(1) },
        .{ .start = 4, .end = 5, .digest = @splat(2) },
    };
    const ids = &.{ 100, 8, 8, 200, 8 };
    const entry_bytes = 1 + ids.len * @sizeOf(u32) + original.len * @sizeOf(vision.MediaSpan);
    cache.budget = entry_bytes - 1;
    const skip = try cache.rememberWithMedia(a, engine, 0, ids, &original, .greedy);
    try std.testing.expectEqual(Backend.PrefixRememberOutcome{ .skipped_budget = .{
        .required_bytes = entry_bytes,
        .budget_bytes = entry_bytes - 1,
    } }, skip);
    try std.testing.expectEqual(0, cache.used);
    cache.budget = entry_bytes;
    try std.testing.expectEqual(.stored, try cache.rememberWithMedia(a, engine, 0, ids, &original, .greedy));
    try std.testing.expectEqual(entry_bytes, cache.used);
    cache.budget = 1024;
    try std.testing.expectEqual(5, try cache.restoreWithMedia(engine, 0, ids, &original, .greedy));
    try std.testing.expectEqual(5, try cache.restoreWithMedia(engine, 0, &.{ 100, 8, 8, 200, 8, 201 }, &original, .logits));
    const added = original ++ [_]vision.MediaSpan{.{ .start = 6, .end = 8, .digest = @splat(3) }};
    try std.testing.expectEqual(5, try cache.restoreWithMedia(engine, 0, &.{ 100, 8, 8, 200, 8, 201, 9, 9 }, &added, .greedy));
    var changed = original;
    changed[1].digest = @splat(4);
    try std.testing.expectEqual(0, try cache.restoreWithMedia(engine, 0, ids, &changed, .greedy));
    try std.testing.expectEqual(0, try cache.restore(engine, 0, ids, .greedy));
    try std.testing.expectEqual(.stored, try cache.rememberWithMedia(a, engine, 0, ids, &changed, .greedy));
    try std.testing.expectEqual(.reused, try cache.rememberWithMedia(a, engine, 0, ids, &original, .greedy));
    // The text-only prefill path is not a vision checkpoint.
    try std.testing.expectEqual(.stored, try cache.remember(a, engine, 0, &.{100}, .greedy));
    try std.testing.expectEqual(0, try cache.restoreWithMedia(engine, 0, &.{ 100, 8, 8 }, original[0..1], .greedy));
}

test "prefix cache byte budget evicts LRU and accepts snapshots above 256 MiB" {
    const MockSnapshot = struct {
        bytes: usize,
        releases: *usize,

        fn byteSize(self: *const @This()) usize {
            return self.bytes;
        }
        fn deinit(self: *@This()) void {
            self.releases.* += 1;
        }
    };
    const MockEngine = struct {
        bytes: usize = 0,
        captures: usize = 0,
        releases: usize = 0,
        restored_bytes: usize = 0,
        projected: ?Backend.Output = null,

        fn snapshotBytes(self: *const @This(), _: usize) !usize {
            return self.bytes;
        }
        fn snapshotLane(self: *@This(), _: usize, limit: usize) !MockSnapshot {
            if (self.bytes > limit) return error.SnapshotBudgetExceeded;
            self.captures += 1;
            return .{ .bytes = self.bytes, .releases = &self.releases };
        }
        fn restoreLane(self: *@This(), _: usize, snap: *const MockSnapshot) !void {
            self.restored_bytes = snap.byteSize();
        }
        fn projectRestoredHead(self: *@This(), _: usize, output: Backend.Output) !void {
            self.projected = output;
        }
    };
    const t = std.testing;
    const a = t.allocator;
    const budget = 704 * mib;
    const key_bytes = @sizeOf(u32);
    var engine: MockEngine = .{ .bytes = 300 * mib };
    var cache = try PrefixCacheFor(MockSnapshot).init(a, 4, budget);
    defer cache.deinit(a);
    try t.expectEqual(.stored, try cache.remember(a, &engine, 0, &.{1}, .greedy));
    try t.expectEqual(.stored, try cache.remember(a, &engine, 0, &.{2}, .greedy));
    try t.expectEqual(2 * (engine.bytes + key_bytes), cache.used);

    // A longer prompt can use a cached prefix even with a different final output mode.
    try t.expectEqual(1, try cache.restore(&engine, 0, &.{ 1, 5 }, .logits));
    try t.expectEqual(engine.bytes, engine.restored_bytes);
    try t.expectEqual(null, engine.projected);
    // Exact hits switch output by projecting the restored hidden state, not
    // by replaying the prompt or taking a second cache slot.
    try t.expectEqual(1, try cache.restore(&engine, 0, &.{1}, .logits));
    try t.expectEqual(.logits, engine.projected.?);
    try t.expectEqual(.reused, try cache.remember(a, &engine, 0, &.{1}, .logits));
    try t.expectEqual(0, try cache.restore(&engine, 0, &.{1}, .hidden));

    // The key tips a snapshot over budget. Skip without capturing or evicting.
    engine.bytes = budget;
    const skip = try cache.remember(a, &engine, 0, &.{3}, .greedy);
    try t.expectEqual(.skipped_budget, std.meta.activeTag(skip));
    try t.expectEqual(budget + key_bytes, skip.skipped_budget.required_bytes);
    try t.expectEqual(budget, skip.skipped_budget.budget_bytes);
    try t.expectEqual(2, engine.captures);
    try t.expectEqual(0, engine.releases);

    // There are free slots, but bytes force eviction of the untouched entry.
    engine.bytes = 404 * mib - 2 * key_bytes;
    try t.expectEqual(.stored, try cache.remember(a, &engine, 0, &.{3}, .greedy));
    try t.expectEqual(1, engine.releases);
    try t.expectEqual(budget, cache.used);
    try t.expectEqual(0, try cache.restore(&engine, 0, &.{2}, .greedy));
    try t.expectEqual(.reused, try cache.remember(a, &engine, 0, &.{1}, .greedy));
    try t.expectEqual(3, engine.captures);

    engine.bytes = budget - key_bytes;
    try t.expectEqual(.stored, try cache.remember(a, &engine, 0, &.{4}, .greedy));
    try t.expectEqual(3, engine.releases);
    try t.expectEqual(budget, cache.used);
}

/// A tiny deterministic recurrent decoder for protocol and queue tests. No
/// checkpoint, GPU, reference Flash tensor, or production performance claims.
const Synthetic = struct {
    rows: [16][16]f32 = @splat(@splat(0)),
    test_logits: if (builtin.is_test) ?*const [256]f32 else void = if (builtin.is_test) null else {},
    test_tokens: if (builtin.is_test) ?[]const u8 else void = if (builtin.is_test) null else {},
    test_decode_step: if (builtin.is_test) [16]usize else void = if (builtin.is_test) @splat(0) else {},

    fn weight(i: usize, j: usize) f32 {
        const seed = std.hash.int(@as(u32, @intCast(i * 257 + j)));
        return @as(f32, @floatFromInt(seed & 1023)) / 512 - 1;
    }
    fn step(self: *Synthetic, lane: usize, id: u32) void {
        const prev = self.rows[lane];
        for (&self.rows[lane], 0..) |*x, j| {
            var v = weight(id, j);
            for (prev, 0..) |p, i| v += p * weight(i, j) * 0.125;
            x.* = std.math.tanh(v);
        }
    }
    fn fillLogits(self: *const Synthetic, lane: usize, logits: *[256]f32) void {
        if (builtin.is_test) {
            if (self.test_logits) |fixed| {
                logits.* = fixed.*;
                return;
            }
            if (self.test_tokens) |script| {
                logits.* = @splat(-std.math.inf(f32));
                logits[script[@min(self.test_decode_step[lane], script.len - 1)]] = 1;
                return;
            }
        }
        logits.* = @splat(-std.math.inf(f32));
        for (32..127) |id| {
            var v: f32 = 0;
            for (self.rows[lane], 0..) |x, j| v += x * weight(id + 256, j);
            logits[id] = v;
        }
    }
};
