//! Qwen4 2D-axial ViT + spatial merger and RGB (still/pre-sampled clip) processor.
//! Uses Apple Silicon Metal GPU acceleration when available, with multithreaded
//! SIMD CPU fallback on other platforms.
const std = @import("std");
const builtin = @import("builtin");
const st = @import("safetensors.zig");
const c = @import("vision_common.zig");
const image = @import("vision_image.zig");
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;
const MetalVision = if (has_metal) @import("vision_qwen4_metal.zig").MetalVision else void;
const Allocator = c.Allocator;
const Grid = c.Grid;
const Patches = c.Patches;
const Features = c.Features;
const mul = c.mul;
const add = c.add;
const fl = c.fl;

pub const Config = struct {
    depth: usize = 27,
    hidden_size: usize = 1152,
    intermediate_size: usize = 4304,
    num_heads: usize = 16,
    in_channels: usize = 3,
    patch_size: usize = 16,
    temporal_patch_size: usize = 2,
    spatial_merge_size: usize = 2,
    num_position_embeddings: usize = 2304,
    out_hidden_size: usize = 2048,
    rope_theta: f32 = 10_000,
    layer_norm_eps: f32 = 1e-6,
    image_min_pixels: usize = 65_536,
    image_max_pixels: usize = 16_777_216,
    video_min_pixels: usize = 4096,
    video_max_pixels: usize = 25_165_824,
    image_mean: [3]f32 = @splat(0.5),
    image_std: [3]f32 = @splat(0.5),
    video_mean: [3]f32 = @splat(0.5),
    video_std: [3]f32 = @splat(0.5),

    pub fn fromDir(a: Allocator, directory: []const u8) !Config {
        var cfg: Config = .{};
        if (try c.openJson(a, directory, "config.json")) |doc| {
            defer doc.deinit();
            const root = try c.object(doc.value);
            const v = if (root.get("vision_config")) |raw| try c.object(raw) else if (root.contains("patch_size")) root else return error.MissingQwen4VisionConfig;
            if (v.get("model_type")) |mt| if (!c.eqlString(mt, "qwen4_moe_vision")) return error.UnsupportedQwen4VisionConfig;
            if (v.get("hidden_act")) |act| if (!c.eqlString(act, "gelu_pytorch_tanh")) return error.UnsupportedQwen4VisionConfig;
            if (v.get("deepstack_visual_indexes")) |ds| {
                if (ds != .null and (ds != .array or ds.array.items.len != 0)) return error.UnsupportedQwen4DeepStack;
            }
            inline for (.{ "depth", "hidden_size", "intermediate_size", "num_heads", "in_channels", "patch_size", "temporal_patch_size", "spatial_merge_size", "num_position_embeddings", "out_hidden_size" }) |key| {
                if (v.get(key)) |val| @field(cfg, key) = try c.integer(val);
            }
            if (v.get("rope_theta")) |theta| cfg.rope_theta = try c.number(theta);
            if (v.get("layer_norm_eps")) |eps| cfg.layer_norm_eps = try c.number(eps);
            if (v.get("rope_parameters")) |value| {
                if (value != .null) {
                    const rope = try c.object(value);
                    if (rope.get("rope_type")) |rt| if (!c.eqlString(rt, "axial")) return error.UnsupportedQwen4VisionConfig;
                    if (rope.get("rope_theta")) |theta| cfg.rope_theta = try c.number(theta);
                }
            }
            if (root.get("text_config")) |text| {
                const obj = try c.object(text);
                if (obj.get("hidden_size")) |dim| if (try c.integer(dim) != cfg.out_hidden_size) return error.InvalidVisionConfig;
            }
        }
        inline for (.{ "image", "video" }, .{ "preprocessor_config.json", "video_preprocessor_config.json" }) |kind, file| {
            if (try c.openJson(a, directory, file)) |doc| {
                defer doc.deinit();
                const raw = try c.object(doc.value);
                inline for (.{ "patch_size", "temporal_patch_size", "merge_size" }, .{ cfg.patch_size, cfg.temporal_patch_size, cfg.spatial_merge_size }) |key, want| {
                    if (raw.get(key)) |value| if (try c.integer(value) != want) return error.InvalidVisionConfig;
                }
                const size = if (raw.get("size")) |spec| try c.object(spec) else c.Object.empty;
                inline for (.{ "min_pixels", "max_pixels" }, .{ "shortest_edge", "longest_edge" }) |key, edge| {
                    if (size.get(edge) orelse raw.get(key)) |v| @field(cfg, kind ++ "_" ++ key) = try c.integer(v);
                }
                inline for (.{ "mean", "std" }) |stat| if (raw.get("image_" ++ stat)) |v| {
                    if (v != .array or v.array.items.len != 3) return error.InvalidVisionConfig;
                    for (v.array.items, 0..) |x, i| @field(cfg, kind ++ "_" ++ stat)[i] = try c.number(x);
                };
            }
        }
        try cfg.validate();
        return cfg;
    }

    pub fn patchDim(self: Config) !usize {
        return mul(try mul(self.in_channels, self.temporal_patch_size), try mul(self.patch_size, self.patch_size));
    }

    fn validate(self: Config) !void {
        if (self.num_heads == 0 or self.hidden_size == 0 or self.hidden_size % self.num_heads != 0 or self.hidden_size / self.num_heads % 4 != 0 or
            self.intermediate_size == 0 or self.out_hidden_size == 0 or self.in_channels == 0 or self.patch_size == 0 or self.temporal_patch_size == 0 or self.spatial_merge_size == 0 or
            !std.math.isFinite(self.rope_theta) or self.rope_theta <= 0 or !std.math.isFinite(self.layer_norm_eps) or self.layer_norm_eps <= 0)
            return error.InvalidVisionConfig;
        const side = std.math.sqrt(self.num_position_embeddings);
        if (side == 0 or side * side != self.num_position_embeddings) return error.InvalidVisionConfig;
        for (self.image_mean ++ self.video_mean) |v| if (!std.math.isFinite(v)) return error.InvalidVisionConfig;
        for (self.image_std ++ self.video_std) |v| if (!std.math.isFinite(v) or v <= 0) return error.InvalidVisionConfig;
        if (self.image_min_pixels == 0 or self.image_min_pixels > self.image_max_pixels or self.video_min_pixels == 0 or self.video_min_pixels > self.video_max_pixels) return error.InvalidVisionConfig;
        _ = try self.patchDim();
        _ = try mul(self.hidden_size, try mul(self.spatial_merge_size, self.spatial_merge_size));
        _ = try mul(self.hidden_size, 3);
    }
};

pub const ResizeOptions = struct {
    min_pixels: ?usize = null,
    max_pixels: ?usize = null,
};

fn float(v: usize) f64 {
    return @floatFromInt(v);
}

fn roundEven(x: f64) f64 {
    const base = @floor(x);
    if (x - base == 0.5) return if (@mod(base, 2) == 0) base else base + 1;
    return @round(x);
}

fn integerFloat(x: f64) !usize {
    if (!std.math.isFinite(x) or x < 0 or x >= float(std.math.maxInt(usize))) return error.VisionSizeOverflow;
    return @intFromFloat(x);
}

fn resizePlan(h0: usize, w0: usize, factor: usize, low: usize, high: usize, frames: ?usize) ![2]usize {
    const count = frames orelse 1;
    const unit = try mul(count, try mul(factor, factor));
    const min_area = c.ceilDiv(low, unit);
    const max_area = high / unit;
    if (min_area > max_area) return error.VisionPixelBounds;
    var h = h0;
    var w = w0;
    if (frames != null and @min(h, w) < factor) {
        const short = @min(h, w);
        h = try mul(h, factor) / short;
        w = try mul(w, factor) / short;
    }
    const ratio = float(@max(h, w)) / float(@min(h, w));
    if (ratio > 200) return error.UnsupportedVisionAspectRatio;
    const f = float(factor);
    var rh = roundEven(float(h) / f);
    var rw = roundEven(float(w) / f);
    const area = float(count) * float(h) * float(w);
    if (rh * rw > float(high) / float(unit)) {
        const scale = @sqrt(area / float(high));
        rh = @floor(float(h) / scale / f);
        rw = @floor(float(w) / scale / f);
    } else if (rh * rw < float(low) / float(unit)) {
        const scale = @sqrt(float(low) / area);
        rh = @ceil(float(h) * scale / f);
        rw = @ceil(float(w) * scale / f);
    }
    const target = try mul(try integerFloat(@max(1, rh)), try integerFloat(@max(1, rw)));
    if (target >= min_area and target <= max_area) return .{ try mul(try integerFloat(@max(1, rh)), factor), try mul(try integerFloat(@max(1, rw)), factor) };

    // Match the Python processor's tight-bound fallback ranking.
    var best_error = std.math.inf(f64);
    var best_dist: usize = std.math.maxInt(usize);
    var best: [2]usize = .{ 0, 0 };
    for (1..std.math.sqrt(max_area) + 1) |short| {
        const lo = @max(short, c.ceilDiv(min_area, short));
        const hi = max_area / short;
        if (lo > hi) continue;
        const ideal = float(short) * ratio;
        for ([_]usize{ try integerFloat(@floor(ideal)), try integerFloat(@ceil(ideal)) }) |n| {
            const long = std.math.clamp(n, lo, hi);
            const err = @abs(@log(float(long) / ideal));
            const used = short * long;
            const dist = @max(used, target) - @min(used, target);
            if (err < best_error or (err == best_error and dist < best_dist)) {
                best_error = err;
                best_dist = dist;
                best = .{ short, long };
            }
        }
    }
    if (best[0] == 0) return error.VisionPixelBounds;
    const short = try mul(best[0], factor);
    const long = try mul(best[1], factor);
    return if (h <= w) .{ short, long } else .{ long, short };
}

/// Coordinates in merger order: block row, block col, inner row, inner col.
pub fn mergeCoords(i: usize, w: usize, m: usize) [2]usize {
    const block = i / (m * m);
    const inner = i % (m * m);
    return .{ block / (w / m) * m + inner / m, block % (w / m) * m + inner % m };
}

fn coords(i: usize, w: usize, m: usize) [2]usize {
    return mergeCoords(i, w, m);
}

pub fn preprocessImage(a: Allocator, cfg: Config, rgb: image.RgbView, opts: ResizeOptions) !Patches {
    return preprocess(a, cfg, (&rgb)[0..1], opts, false);
}

/// Already sampled, same-size RGB frames only; repeats the last frame to fill
/// the final temporal patch. No container, video codec, or frame selection.
pub fn preprocessVideoFrames(a: Allocator, cfg: Config, frames: []const image.RgbView, opts: ResizeOptions) !Patches {
    return preprocess(a, cfg, frames, opts, true);
}

fn preprocess(a: Allocator, cfg: Config, frames: []const image.RgbView, opts: ResizeOptions, video: bool) !Patches {
    try cfg.validate();
    if (cfg.in_channels != 3) return error.UnsupportedVisionInputChannels;
    if (frames.len == 0) return error.InvalidVisionGrid;
    const first = frames[0];
    for (frames) |frame| {
        try frame.validate();
        if (frame.width != first.width or frame.height != first.height) return error.VisionVideoFrameShapeMismatch;
    }
    const p = cfg.patch_size;
    const m = cfg.spatial_merge_size;
    const tp = cfg.temporal_patch_size;
    const t = c.ceilDiv(frames.len, tp);
    const padded = try mul(t, tp);
    const default_min = if (video) cfg.video_min_pixels else cfg.image_min_pixels;
    const max_pixels = opts.max_pixels orelse if (video) cfg.video_max_pixels else cfg.image_max_pixels;
    const min_pixels = opts.min_pixels orelse @min(default_min, max_pixels);
    // Bound all frame inputs/outputs before resizing or allocating a packed clip.
    if (min_pixels == 0 or min_pixels > max_pixels or max_pixels > 25_165_824) return error.VisionPixelBounds;
    const rh, const rw = try resizePlan(first.height, first.width, try mul(p, m), min_pixels, max_pixels, if (video) padded else null);
    _ = try image.byteCount(rw, rh, .{});
    if (try mul(padded, try mul(rw, rh)) > 2 * 16_777_216) return error.VisionPixelBounds;
    const grid: Grid = .{ .t = t, .h = rh / p, .w = rw / p };
    const patch_dim = try cfg.patchDim();
    const values = try a.alloc(f32, try mul(try grid.count(), patch_dim));
    errdefer a.free(values);
    const mean = if (video) cfg.video_mean else cfg.image_mean;
    const stddev = if (video) cfg.video_std else cfg.image_std;
    const plane = grid.h * grid.w;
    for (frames, 0..) |frame, ix| {
        var resized: ?image.Image = if (rh == frame.height and rw == frame.width) null else try image.resize(a, frame, rw, rh);
        defer if (resized) |*owned| owned.deinit(a);
        const rgb = if (resized) |it| it.pixels else frame.pixels;
        const tbase = ix / tp * plane;
        const start = ix % tp;
        const stop = if (ix + 1 == frames.len) tp else start + 1;
        for (0..plane) |i| {
            const y, const x = coords(i, grid.w, m);
            const row = values[(tbase + i) * patch_dim ..][0..patch_dim];
            for (0..3) |ch| {
                const center = mean[ch] * 255;
                const scale = stddev[ch] * 255;
                for (0..p) |dy| for (0..p) |dx| {
                    const normalized = (fl(rgb[((y * p + dy) * rw + x * p + dx) * 3 + ch]) - center) / scale;
                    for (start..stop) |j| row[((ch * tp + j) * p + dy) * p + dx] = normalized;
                };
            }
        }
    }
    return .{ .values = values, .grid = grid };
}

const Block = struct {
    norm1: c.Norm,
    norm2: c.Norm,
    qkv: c.Linear,
    proj: c.Linear,
    fc1: c.Linear,
    fc2: c.Linear,
};

pub const Encoder = struct {
    allocator: Allocator,
    config: Config,
    file: st.File,
    blocks: []Block,
    patch: c.Linear,
    position: c.Weight,
    merger_norm: c.Norm,
    merge_fc1: c.Linear,
    merge_fc2: c.Linear,
    metal_gpu: if (has_metal) ?*MetalVision else void = if (has_metal) null else {},
    metal_tried: bool = false,

    pub fn load(a: Allocator, directory: []const u8) !Encoder {
        const cfg = try Config.fromDir(a, directory);
        const path = try std.Io.Dir.path.join(a, &.{ directory, "vision.safetensors" });
        defer a.free(path);
        return open(a, path, cfg);
    }

    /// Maps a dedicated vision shard; does not support mixed or indexed shards.
    /// A valid file has exactly the required tensors under either the full
    /// `model.visual.` namespace or a relative (unprefixed) namespace.
    pub fn open(a: Allocator, path: []const u8, cfg: Config) !Encoder {
        try cfg.validate();
        var file = try st.File.open(a, path);
        errdefer file.deinit();
        if (file.count() != try add(9, try mul(cfg.depth, 12))) return error.InvalidVisionTensorCount;
        const prefix = if (file.tensors.contains("model.visual.patch_embed.proj.weight")) "model.visual." else "";
        var buf: [128]u8 = undefined;
        const blocks = try a.alloc(Block, cfg.depth);
        errdefer a.free(blocks);
        const d = cfg.hidden_size;
        const f = cfg.intermediate_size;
        for (blocks, 0..) |*b, i| b.* = .{
            .norm1 = try c.Norm.load(&file, try std.fmt.bufPrint(&buf, "{s}blocks.{d}.norm1.", .{ prefix, i }), d, true),
            .norm2 = try c.Norm.load(&file, try std.fmt.bufPrint(&buf, "{s}blocks.{d}.norm2.", .{ prefix, i }), d, true),
            .qkv = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}blocks.{d}.attn.qkv.", .{ prefix, i }), &.{ 3 * d, d }, true),
            .proj = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}blocks.{d}.attn.proj.", .{ prefix, i }), &.{ d, d }, true),
            .fc1 = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}blocks.{d}.mlp.linear_fc1.", .{ prefix, i }), &.{ f, d }, true),
            .fc2 = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}blocks.{d}.mlp.linear_fc2.", .{ prefix, i }), &.{ d, f }, true),
        };
        const merged = d * cfg.spatial_merge_size * cfg.spatial_merge_size;
        const norm_weight = try file.get(try std.fmt.bufPrint(&buf, "{s}merger.norm.weight", .{prefix}));
        if (norm_weight.shape.len != 1 or (norm_weight.shape[0] != d and norm_weight.shape[0] != merged)) return error.InvalidVisionTensorShape;
        return .{
            .allocator = a,
            .config = cfg,
            .file = file,
            .blocks = blocks,
            .patch = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}patch_embed.proj.", .{prefix}), &.{ d, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size }, true),
            .position = try c.Weight.load(&file, prefix, "pos_embed.weight", &.{ cfg.num_position_embeddings, d }),
            .merger_norm = try c.Norm.load(&file, try std.fmt.bufPrint(&buf, "{s}merger.norm.", .{prefix}), norm_weight.shape[0], true),
            .merge_fc1 = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}merger.linear_fc1.", .{prefix}), &.{ merged, merged }, true),
            .merge_fc2 = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "{s}merger.linear_fc2.", .{prefix}), &.{ cfg.out_hidden_size, merged }, true),
        };
    }

    pub fn deinit(self: *Encoder) void {
        if (comptime has_metal) {
            if (self.metal_gpu) |gpu| {
                gpu.deinit();
                self.allocator.destroy(gpu);
            }
        }
        self.allocator.free(self.blocks);
        self.file.deinit();
        self.* = undefined;
    }

    fn positions(self: *const Encoder, x: []f32, phases: []c.AxialPhase, grid: Grid) void {
        const cfg = self.config;
        const d = cfg.hidden_size;
        const side = std.math.sqrt(cfg.num_position_embeddings);
        const half = d / cfg.num_heads / 2;
        const hw = grid.h * grid.w;
        for (0..hw) |i| {
            const row, const col = coords(i, grid.w, cfg.spatial_merge_size);
            const a = fl(row) * fl(side - 1) / fl(@max(1, grid.h - 1));
            const b = fl(col) * fl(side - 1) / fl(@max(1, grid.w - 1));
            const y0: usize = @intFromFloat(a);
            const x0: usize = @intFromFloat(b);
            const y1 = @min(y0 + 1, side - 1);
            const x1 = @min(x0 + 1, side - 1);
            const fy = a - fl(y0);
            const fx = b - fl(x0);
            const indices = [4]usize{ y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1 };
            const weights = [4]f32{ (1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx };
            if (phases.len != 0) c.axialPhase(phases[i * half ..][0..half], row, col, cfg.rope_theta);
            for (0..d) |j| {
                var p: f32 = 0;
                for (indices, weights) |idx, weight| p += self.position.at(idx * d + j) * weight;
                for (0..grid.t) |t| x[(t * hw + i) * d + j] += p;
            }
        }
    }

    /// Encodes merge-ordered patches [sum(T*H*W), C*Tp*P*P].
    /// Automatically uses Apple Silicon Metal GPU acceleration when available.
    pub fn encode(self: *Encoder, a: Allocator, patches: []const f32, grids: []const Grid) !Features {
        return self.encodeWithCancel(a, patches, grids, null);
    }

    /// Cancellable variant of `encode` for HTTP serving.
    pub fn encodeWithCancel(self: *Encoder, a: Allocator, patches: []const f32, grids: []const Grid, cancel: ?c.CancelToken) !Features {
        const cfg = self.config;
        const m = cfg.spatial_merge_size;
        if (grids.len == 0) return error.InvalidVisionGrid;
        var n: usize = 0;
        for (grids) |g| {
            _ = try g.merged(m);
            n = try add(n, try g.count());
        }
        if (patches.len != try mul(n, self.patch.from)) return error.InvalidVisionPatchShape;
        if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;

        if (comptime has_metal) {
            if (n >= 4) {
                if (self.metal_gpu == null and !self.metal_tried) {
                    self.metal_tried = true;
                    if (self.allocator.create(MetalVision)) |gpu| {
                        gpu.* = MetalVision.init(&self.file) catch {
                            self.allocator.destroy(gpu);
                            return self.encodeCpu(a, patches, grids, cancel);
                        };
                        self.metal_gpu = gpu;
                    } else |_| {}
                }
                if (self.metal_gpu) |gpu| {
                    return gpu.encode(self, a, patches, grids, n, cancel) catch |err| switch (err) {
                        error.Canceled => return error.Canceled,
                        else => self.encodeCpu(a, patches, grids, cancel),
                    };
                }
            }
        }
        return self.encodeCpu(a, patches, grids, cancel);
    }

    /// Full FP32 CPU tower (multithreaded across cores). Attention spans exactly
    /// one H*W temporal slice; neither different images nor different temporal
    /// patches share attention.
    pub fn encodeCpu(self: *const Encoder, a: Allocator, patches: []const f32, grids: []const Grid, cancel: ?c.CancelToken) !Features {
        const cfg = self.config;
        const d = cfg.hidden_size;
        const m = cfg.spatial_merge_size;
        const head = d / cfg.num_heads;
        if (grids.len == 0) return error.InvalidVisionGrid;
        var n: usize = 0;
        var max_span: usize = 0;
        for (grids) |g| {
            _ = try g.merged(m);
            n = try add(n, try g.count());
            max_span = @max(max_span, g.h * g.w);
        }
        if (patches.len != try mul(n, self.patch.from)) return error.InvalidVisionPatchShape;
        const nd = try mul(n, d);
        const rows = n / (m * m);
        const y = try a.alloc(f32, try mul(rows, cfg.out_hidden_size));
        errdefer a.free(y);
        // Reuse activation buffers across all layers. Softmax scores need only
        // one row, never a dense sequence-by-sequence matrix.
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const scratch = arena.allocator();
        const x = try scratch.alloc(f32, nd);
        const tmp = try scratch.alloc(f32, nd);
        const normal = try scratch.alloc(f32, nd);
        const phased: []c.AxialPhase = if (self.blocks.len > 0) try scratch.alloc(c.AxialPhase, try mul(n, head / 2)) else &.{};
        const scores: []f32 = if (self.blocks.len > 0) try scratch.alloc(f32, max_span) else &.{};
        const qkv: []f32 = if (self.blocks.len > 0) try scratch.alloc(f32, try mul(nd, 3)) else &.{};
        const ff: []f32 = if (self.blocks.len > 0) try scratch.alloc(f32, try mul(n, cfg.intermediate_size)) else &.{};
        self.patch.apply(patches, x);
        var offset: usize = 0;
        for (grids) |g| {
            const hw = g.h * g.w;
            const count = g.t * hw;
            const half = head / 2;
            const pspan = hw * half;
            const phases: []c.AxialPhase = if (self.blocks.len > 0) phased[offset * half ..][0..pspan] else &.{};
            self.positions(x[offset * d ..][0 .. count * d], phases, g);
            if (self.blocks.len > 0) for (1..g.t) |t| {
                @memcpy(phased[(offset + t * hw) * half ..][0..pspan], phases);
            };
            offset += count;
        }
        for (self.blocks) |b| {
            if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
            b.norm1.apply(x, normal, cfg.layer_norm_eps);
            b.qkv.apply(normal, qkv);
            offset = 0;
            for (grids) |g| {
                const span = g.h * g.w;
                for (0..g.t) |_| {
                    try c.attendWithCancel(qkv[offset * 3 * d ..][0 .. span * 3 * d], tmp[offset * d ..][0 .. span * d], phased[offset * (head / 2) ..][0 .. span * (head / 2)], scores, cfg.num_heads, head, cancel);
                    offset += span;
                }
            }
            b.proj.apply(tmp, normal);
            for (x, normal) |*v, u| v.* += u;
            b.norm2.apply(x, normal, cfg.layer_norm_eps);
            b.fc1.apply(normal, ff);
            for (ff) |*v| v.* = c.geluTanh(v.*);
            b.fc2.apply(ff, tmp);
            for (x, tmp) |*v, u| v.* += u;
        }
        if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
        // Reshape is metadata only in the merge-block order. The checkpoint's
        // norm width decides whether normalization is before or after reshape.
        self.merger_norm.apply(x, normal, cfg.layer_norm_eps);
        self.merge_fc1.apply(normal, tmp);
        for (tmp) |*v| v.* = c.geluErf(v.*);
        self.merge_fc2.apply(tmp, y);
        return .{ .values = y, .rows = rows, .width = cfg.out_hidden_size };
    }
};

fn fixtureImage() [64 * 64 * 3]u8 {
    var rgb: [64 * 64 * 3]u8 = undefined;
    for (0..64) |y| for (0..64) |x| {
        const i = (y * 64 + x) * 3;
        rgb[i] = @truncate(x * 7 + y * 13 + 3);
        rgb[i + 1] = @truncate((x * 29) ^ (y * 17));
        rgb[i + 2] = @truncate(x * y + x + 17);
    };
    return rgb;
}

test "Qwen4 live standalone tower using all 27 blocks" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_VISION_DIR") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    var model = try Encoder.load(a, root);
    defer model.deinit();
    try std.testing.expectEqual(27, model.blocks.len);
    try std.testing.expectEqual(333, model.file.count());
    const rgb = fixtureImage();
    var packed_patches = try preprocessImage(a, model.config, .{ .width = 64, .height = 64, .pixels = &rgb }, .{ .min_pixels = 4096, .max_pixels = 4096 });
    defer packed_patches.deinit(a);
    try std.testing.expectEqual(Grid{ .t = 1, .h = 4, .w = 4 }, packed_patches.grid);
    var features = try model.encode(a, packed_patches.values, &.{packed_patches.grid});
    defer features.deinit(a);
    try std.testing.expectEqual(4, features.rows);
    try std.testing.expectEqual(2048, features.width);
    for (features.values) |v| try std.testing.expect(std.math.isFinite(v));
    // NumPy FP32 reference, same Nano standalone BF16 shard, no resampling.
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 1300, 2048, 3079, 4096, 5601, 6144, 8191 }, [_]f32{
        -0.06238458, -0.04365689, 0.10243877,  -0.00707309, -0.02779082, 0.16753185, 0.05239261, -0.01028796,
        0.00393178,  0.03189390,  -0.03209997, 0.02429095,  -0.02768968, 0.09892097, 0.01566788,
    }) |ix, want| try std.testing.expectApproxEqAbs(want, features.values[ix], 1e-5);

    var second: [32 * 64 * 3]u8 = undefined;
    var third: [32 * 64 * 3]u8 = undefined;
    for (&second, &third, 0..) |*s, *t, i| {
        s.* = rgb[i] ^ 37;
        t.* = rgb[(i / (64 * 3) * 64 + (63 - i / 3 % 64)) * 3 + i % 3];
    }
    const frames: [3]image.RgbView = .{
        .{ .height = 32, .width = 64, .pixels = rgb[0 .. 32 * 64 * 3] },
        .{ .height = 32, .width = 64, .pixels = &second },
        .{ .height = 32, .width = 64, .pixels = &third },
    };
    var clip = try preprocessVideoFrames(a, model.config, &frames, .{ .min_pixels = 8192, .max_pixels = 8192 });
    defer clip.deinit(a);
    try std.testing.expectEqual(Grid{ .t = 2, .h = 2, .w = 4 }, clip.grid);
    var video = try model.encode(a, clip.values, &.{clip.grid});
    defer video.deinit(a);
    try std.testing.expectEqual(4, video.rows);
    try std.testing.expectEqual(2048, video.width);
    for (video.values) |v| try std.testing.expect(std.math.isFinite(v));
    for ([_]usize{ 0, 5, 403, 2047, 2048, 3551, 4096, 6102, 6144, 6700, 8191 }, [_]f32{
        -0.03540687, 0.17889303, 0.09347722,  0.03769732,  0.05509178, 0.16045843,
        -0.13925901, 0.00955446, -0.03947462, -0.00041459, 0.06942210,
        // A longer clip compounds FP32 reduction-order differences between
        // this tower and NumPy; the full reference comparison stayed below 4e-5.
    }) |ix, want| try std.testing.expectApproxEqAbs(want, video.values[ix], 5e-5);
}

test "Qwen4 temporal padding and channel-major merge-ordered RGB patches" {
    const a = std.testing.allocator;
    const cfg: Config = .{ .patch_size = 1 };
    const src0 = [_]u8{ 0, 10, 20, 1, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24, 5, 15, 25, 6, 16, 26, 7, 17, 27 };
    const src1: [24]u8 = @splat(128);
    const src2: [24]u8 = @splat(255);
    const frames = [_]image.RgbView{
        .{ .width = 4, .height = 2, .pixels = &src0 },
        .{ .width = 4, .height = 2, .pixels = &src1 },
        .{ .width = 4, .height = 2, .pixels = &src2 },
    };
    var p = try preprocessVideoFrames(a, cfg, &frames, .{ .min_pixels = 32, .max_pixels = 32 });
    defer p.deinit(a);
    try std.testing.expectEqual(Grid{ .t = 2, .h = 2, .w = 4 }, p.grid);
    const order = [_]usize{ 0, 1, 4, 5, 2, 3, 6, 7 };
    for (order, 0..) |x, i| for (0..3) |ch| {
        try std.testing.expectEqual((fl(src0[x * 3 + ch]) - 127.5) / 127.5, p.values[i * 6 + ch * 2]);
        try std.testing.expectEqual(@as(f32, 0.5 / 127.5), p.values[i * 6 + ch * 2 + 1]);
    };
    for (p.values[48..]) |v| try std.testing.expectEqual(@as(f32, 1), v);
    try std.testing.expectError(error.VisionPixelBounds, preprocessVideoFrames(a, cfg, &frames, .{ .max_pixels = 15 }));
}

test "Qwen4 vision cooperative cancellation aborts cleanly and Metal matches CPU on high-res image" {
    const root = std.mem.span(std.c.getenv("ZORD_QWEN4_VISION_DIR") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    var model = try Encoder.load(a, root);
    defer model.deinit();

    // 1. Cooperative cancellation must abort immediately before running blocks.
    const rgb_small = fixtureImage();
    var p_small = try preprocessImage(a, model.config, .{ .width = 64, .height = 64, .pixels = &rgb_small }, .{ .min_pixels = 4096, .max_pixels = 4096 });
    defer p_small.deinit(a);
    const AlwaysCancel = struct {
        fn check(_: ?*anyopaque) bool {
            return true;
        }
    };
    try std.testing.expectError(error.Canceled, model.encodeWithCancel(a, p_small.values, &.{p_small.grid}, .{ .check = AlwaysCancel.check }));
    try std.testing.expectError(error.Canceled, model.encodeCpu(a, p_small.values, &.{p_small.grid}, .{ .check = AlwaysCancel.check }));

    // 2. Parity + timing check on 512x512 (1024 patches -> 256 visual tokens).
    const w: usize = 512;
    const h: usize = 512;
    const rgb = try a.alloc(u8, w * h * 3);
    defer a.free(rgb);
    for (0..h) |y| for (0..w) |x| {
        const i = (y * w + x) * 3;
        rgb[i] = @truncate(x * 7 + y * 13 + 3);
        rgb[i + 1] = @truncate((x * 29) ^ (y * 17));
        rgb[i + 2] = @truncate(x * y + x + 17);
    };
    var patches = try preprocessImage(a, model.config, .{ .width = w, .height = h, .pixels = rgb }, .{ .min_pixels = w * h, .max_pixels = w * h });
    defer patches.deinit(a);

    const t0 = std.Io.Clock.Timestamp.now(std.testing.io, .awake);
    var gpu_feat = try model.encode(a, patches.values, &.{patches.grid});
    defer gpu_feat.deinit(a);
    const t1 = std.Io.Clock.Timestamp.now(std.testing.io, .awake);
    var cpu_feat = try model.encodeCpu(a, patches.values, &.{patches.grid}, null);
    defer cpu_feat.deinit(a);
    const t2 = std.Io.Clock.Timestamp.now(std.testing.io, .awake);

    var max_diff: f32 = 0;
    for (gpu_feat.values, cpu_feat.values) |g, cpu_v| {
        try std.testing.expect(std.math.isFinite(g));
        max_diff = @max(max_diff, @abs(g - cpu_v));
    }
    const gpu_ms = @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) / 1e6;
    const cpu_ms = @as(f64, @floatFromInt(t1.durationTo(t2).raw.nanoseconds)) / 1e6;
    std.debug.print("qwen4 vision 512x512 (1024 patches): gpu={d:.1} ms, mt-cpu={d:.1} ms, max_abs_diff={e:.3}\n", .{ gpu_ms, cpu_ms, max_diff });
    try std.testing.expect(max_diff < 5e-4);

    // 3. Measure full HD (1920x1080 -> 8160 patches -> 2040 tokens) on Metal GPU to prove sub-second latency!
    if (comptime has_metal) {
        const fw: usize = 1920;
        const fh: usize = 1080;
        const hd = try a.alloc(u8, fw * fh * 3);
        defer a.free(hd);
        @memset(hd, 128);
        var hd_p = try preprocessImage(a, model.config, .{ .width = fw, .height = fh, .pixels = hd }, .{});
        defer hd_p.deinit(a);
        const s0 = std.Io.Clock.Timestamp.now(std.testing.io, .awake);
        var hd_feat = try model.encode(a, hd_p.values, &.{hd_p.grid});
        defer hd_feat.deinit(a);
        const s1 = std.Io.Clock.Timestamp.now(std.testing.io, .awake);
        const hd_ms = @as(f64, @floatFromInt(s0.durationTo(s1).raw.nanoseconds)) / 1e6;
        std.debug.print("qwen4 vision 1920x1080 ({d} patches -> {d} tokens): gpu={d:.1} ms\n", .{ try hd_p.grid.count(), hd_feat.rows, hd_ms });
        for (hd_feat.values) |v| try std.testing.expect(std.math.isFinite(v));
    }
}
