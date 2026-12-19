//! DeepSeek-V4.1-Flash still-image tower, unfold/aligner and learned sentinels.
//! Supports dedicated `vision.safetensors` exports of the original names;
//! does not open the original multi-shard model or prefill the language model.
const std = @import("std");
const st = @import("safetensors.zig");
const c = @import("vision_common.zig");
const image = @import("vision_image.zig");
const Allocator = c.Allocator;
const Grid = c.Grid;
const Patches = c.Patches;
const Features = c.Features;
const add = c.add;
const mul = c.mul;

pub const Config = struct {
    num_hidden_layers: usize = 32,
    hidden_size: usize = 1024,
    num_attention_heads: usize = 16,
    intermediate_size: usize = 2816,
    patch_size: usize = 14,
    rope_theta: f32 = 10_000,
    downsample_ratio: usize = 3,
    max_image_tokens: usize = 1024,
    min_pixels: usize = 295_936,
    max_wh_ratio: ?f32 = null,
    out_hidden_size: usize = 5120,
    rms_norm_eps: f32 = 1e-6,

    pub fn fromDir(a: Allocator, directory: []const u8) !Config {
        var cfg: Config = .{};
        if (try c.openJson(a, directory, "config.json")) |doc| {
            defer doc.deinit();
            const root = try c.object(doc.value);
            const v = if (root.get("vision_config")) |value| try c.object(value) else if (root.contains("patch_size")) root else return error.MissingDeepSeekVisionConfig;
            if (v.get("model_type")) |mt| if (!c.eqlString(mt, "deepseek_v41_vision")) return error.UnsupportedDeepSeekVisionConfig;
            inline for (.{ "num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size", "patch_size", "downsample_ratio", "max_image_tokens", "min_pixels", "out_hidden_size" }) |key| {
                if (v.get(key)) |value| @field(cfg, key) = try c.integer(value);
            }
            inline for (.{ "rope_theta", "rms_norm_eps" }) |key| if (v.get(key)) |value| {
                @field(cfg, key) = try c.number(value);
            };
            if (v.get("max_wh_ratio")) |value| {
                if (value != .null) cfg.max_wh_ratio = try c.number(value);
            }
            if (root.get("text_config")) |text| {
                if ((try c.object(text)).get("hidden_size")) |d| {
                    const width = try c.integer(d);
                    if (v.get("out_hidden_size") != null and width != cfg.out_hidden_size) return error.InvalidVisionConfig;
                    cfg.out_hidden_size = width;
                }
            }
        }
        try cfg.validate();
        return cfg;
    }

    pub fn patchDim(self: Config) !usize {
        return mul(3, try mul(self.patch_size, self.patch_size));
    }

    pub fn outputGrid(self: Config, g: Grid) !Grid {
        if (g.t != 1) return error.DeepSeekVisionStillImagesOnly;
        if (g.h == 0 or g.w == 0 or self.downsample_ratio == 0) return error.InvalidVisionGrid;
        const r = self.downsample_ratio;
        return .{ .t = 1, .h = c.ceilDiv(g.h, r), .w = c.ceilDiv(g.w, r) };
    }

    pub fn imageTokenCount(self: Config, g: Grid) !usize {
        const out = try self.outputGrid(g);
        return add(try mul(out.h, try add(out.w, 1)), 2);
    }

    fn validate(self: Config) !void {
        if (self.hidden_size == 0 or self.num_attention_heads == 0 or self.hidden_size % self.num_attention_heads != 0 or self.hidden_size / self.num_attention_heads % 4 != 0 or
            self.intermediate_size == 0 or self.out_hidden_size == 0 or self.patch_size == 0 or self.downsample_ratio == 0 or self.max_image_tokens < 4 or
            !std.math.isFinite(self.rope_theta) or self.rope_theta <= 0 or !std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0)
            return error.InvalidVisionConfig;
        if (self.max_wh_ratio) |ratio| if (!std.math.isFinite(ratio) or ratio < 1) return error.InvalidVisionConfig;
        _ = try self.patchDim();
        _ = try mul(self.hidden_size, try mul(self.downsample_ratio, self.downsample_ratio));
        _ = try mul(self.hidden_size, 3);
        _ = try mul(self.intermediate_size, 2);
    }
};

fn float(v: usize) f64 {
    return @floatFromInt(v);
}

fn integerFloat(x: f64) !usize {
    if (!std.math.isFinite(x) or x < 0 or x >= float(std.math.maxInt(usize))) return error.VisionSizeOverflow;
    return @intFromFloat(x);
}

fn roundEven(x: f64) f64 {
    const base = @floor(x);
    if (x - base == 0.5) return if (@mod(base, 2) == 0) base else base + 1;
    return @round(x);
}

fn resizePlan(height: usize, width: usize, cfg: Config) !Grid {
    const r = cfg.downsample_ratio;
    const p = cfg.patch_size;
    var h = float(height);
    var w = float(width);
    if (cfg.max_wh_ratio) |max_ratio| w = @min(w, h * max_ratio);
    if (w * h < float(cfg.min_pixels)) {
        const scale = @sqrt(float(cfg.min_pixels) / (w * h));
        h = @floor(h * scale);
        w = @floor(w * scale);
    }
    var g: Grid = .{ .t = 1, .h = try integerFloat(@ceil(h / float(p))), .w = try integerFloat(@ceil(w / float(p))) };
    const cap = cfg.max_image_tokens;
    if (try cfg.imageTokenCount(g) > cap) {
        const aspect = h / w;
        const mw = @sqrt(float(cap - 2) / aspect + 0.25) - 0.5;
        const mh = mw * aspect;
        if (mw < 1) {
            g.h = try mul((cap - 2) / 2, r);
            g.w = r;
        } else if (mh < 1) {
            g.h = r;
            g.w = try mul(cap - 3, r);
        } else {
            const cell = float(try mul(p, r));
            const scale = @min(@floor(mw) * cell / w, @floor(mh) * cell / h);
            g.h = @max(1, try integerFloat(@floor(h * scale / float(p))));
            g.w = @max(1, try integerFloat(@floor(w * scale / float(p))));
        }
    }
    if (try cfg.imageTokenCount(g) > cap) return error.DeepSeekVisionTokenLimit;
    return g;
}

/// Patchify a single RGB image after the reference's aspect-ratio fit,
/// gray padding (127), and BF16 round-to-nearest-even normalization.
pub fn preprocessImage(a: Allocator, cfg: Config, src: image.RgbView) !Patches {
    try cfg.validate();
    try src.validate();
    const grid = try resizePlan(src.height, src.width, cfg);
    const p = cfg.patch_size;
    const h = try mul(grid.h, p);
    const w = try mul(grid.w, p);
    _ = try image.byteCount(w, h, .{});
    const stretch = if (cfg.max_wh_ratio) |ratio| float(src.width) >= float(src.height) * ratio else false;
    var fit_h = h;
    var fit_w = w;
    if (!stretch) {
        if (float(src.width) / float(src.height) >= float(w) / float(h)) {
            fit_h = @max(1, try integerFloat(roundEven(float(src.height) * float(w) / float(src.width))));
        } else {
            fit_w = @max(1, try integerFloat(roundEven(float(src.width) * float(h) / float(src.height))));
        }
    }
    const top = try integerFloat(roundEven(float(h - fit_h) / 2));
    const left = try integerFloat(roundEven(float(w - fit_w) / 2));
    var resized: ?image.Image = if (fit_h != src.height or fit_w != src.width) try image.resize(a, src, fit_w, fit_h) else null;
    defer if (resized) |*r| r.deinit(a);
    const rgb = if (resized) |r| r.pixels else src.pixels;
    const d = try cfg.patchDim();
    const values = try a.alloc(f32, try mul(try grid.count(), d));
    errdefer a.free(values);
    const map = comptime blk: {
        var table: [256]f32 = undefined;
        for (&table, 0..) |*dst, i| {
            const norm = (c.fl(i) / 255 - 0.5) / 0.5;
            const bits: u32 = @bitCast(norm);
            dst.* = @bitCast((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
        }
        break :blk table;
    };
    for (0..grid.h) |gy| for (0..grid.w) |gx| {
        const row = values[(gy * grid.w + gx) * d ..][0..d];
        for (0..3) |ch| for (0..p) |dy| for (0..p) |dx| {
            const y = gy * p + dy;
            const x = gx * p + dx;
            const value = if (y >= top and y - top < fit_h and x >= left and x - left < fit_w) rgb[((y - top) * fit_w + x - left) * 3 + ch] else 127;
            row[(ch * p + dy) * p + dx] = map[value];
        };
    };
    return .{ .values = values, .grid = grid };
}

const Block = struct {
    norm1: c.Norm,
    norm2: c.Norm,
    qkv: c.Linear,
    proj: c.Linear,
    gate_up: c.Linear,
    down: c.Linear,
};

pub const Encoder = struct {
    allocator: Allocator,
    config: Config,
    file: st.File,
    blocks: []Block,
    patch: c.Linear,
    norm: c.Norm,
    align1: c.Linear,
    align2: c.Linear,
    start: c.Weight,
    newline: c.Weight,
    end: c.Weight,

    pub fn load(a: Allocator, directory: []const u8) !Encoder {
        const cfg = try Config.fromDir(a, directory);
        const path = try std.Io.Dir.path.join(a, &.{ directory, "vision.safetensors" });
        defer a.free(path);
        return open(a, path, cfg);
    }

    pub fn open(a: Allocator, path: []const u8, cfg: Config) !Encoder {
        try cfg.validate();
        var file = try st.File.open(a, path);
        errdefer file.deinit();
        if (file.count() != try add(10, try mul(cfg.num_hidden_layers, 8))) return error.InvalidVisionTensorCount;
        const blocks = try a.alloc(Block, cfg.num_hidden_layers);
        errdefer a.free(blocks);
        const d = cfg.hidden_size;
        const f = cfg.intermediate_size;
        const output = cfg.out_hidden_size;
        const r = cfg.downsample_ratio;
        var buf: [128]u8 = undefined;
        for (blocks, 0..) |*b, i| b.* = .{
            .norm1 = try c.Norm.load(&file, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm1.", .{i}), d, false),
            .norm2 = try c.Norm.load(&file, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.norm2.", .{i}), d, false),
            .qkv = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wqkv.", .{i}), &.{ 3 * d, d }, true),
            .proj = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.attn.wo.", .{i}), &.{ d, d }, true),
            .gate_up = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w1.", .{i}), &.{ 2 * f, d }, false),
            .down = try c.Linear.load(&file, try std.fmt.bufPrint(&buf, "vision.blocks.{d}.mlp.w2.", .{i}), &.{ d, f }, false),
        };
        return .{
            .allocator = a,
            .config = cfg,
            .file = file,
            .blocks = blocks,
            .patch = try c.Linear.load(&file, "vision.patch_embed.proj.", &.{ d, try cfg.patchDim() }, true),
            .norm = try c.Norm.load(&file, "vision.norm.", d, false),
            .align1 = try c.Linear.load(&file, "aligner.w1.", &.{ output, d * r * r }, true),
            .align2 = try c.Linear.load(&file, "aligner.w2.", &.{ output, output }, true),
            .start = try c.Weight.load(&file, "", "image_start", &.{output}),
            .newline = try c.Weight.load(&file, "", "image_newline", &.{output}),
            .end = try c.Weight.load(&file, "", "image_end", &.{output}),
        };
    }

    pub fn deinit(self: *Encoder) void {
        self.allocator.free(self.blocks);
        self.file.deinit();
        self.* = undefined;
    }

    /// Merged image features, no sentinels. Patch order is row-major per image.
    pub fn encode(self: *const Encoder, a: Allocator, patches: []const f32, grids: []const Grid) !Features {
        return self.encodeImpl(a, patches, grids, false);
    }

    /// Full language-width spans in image order: START, then each merged row
    /// followed by NEWLINE, then END. Does not insert or prefill LM tokens.
    pub fn encodeImageBlocks(self: *const Encoder, a: Allocator, patches: []const f32, grids: []const Grid) !Features {
        return self.encodeImpl(a, patches, grids, true);
    }

    fn encodeImpl(self: *const Encoder, a: Allocator, patches: []const f32, grids: []const Grid, sentinels: bool) !Features {
        if (grids.len == 0) return error.InvalidVisionGrid;
        const cfg = self.config;
        const width = cfg.out_hidden_size;
        var in_rows: usize = 0;
        var out_rows: usize = 0;
        for (grids) |g| {
            const full_rows = try cfg.imageTokenCount(g);
            if (full_rows > cfg.max_image_tokens) return error.DeepSeekVisionTokenLimit;
            in_rows = try add(in_rows, try g.count());
            out_rows = try add(out_rows, if (sentinels) full_rows else try (try cfg.outputGrid(g)).count());
        }
        if (patches.len != try mul(in_rows, self.patch.from)) return error.InvalidVisionPatchShape;
        const y = try a.alloc(f32, try mul(out_rows, width));
        errdefer a.free(y);
        var input: usize = 0;
        var output: usize = 0;
        for (grids) |g| {
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const n = g.h * g.w * self.patch.from;
            const merged = try cfg.outputGrid(g);
            const oh, const ow = .{ merged.h, merged.w };
            const merged_rows = oh * ow;
            const encoded = if (sentinels) try arena.allocator().alloc(f32, merged_rows * width) else y[output..][0 .. merged_rows * width];
            try self.encodeOne(arena.allocator(), patches[input..][0..n], g, merged, encoded);
            input += n;
            if (sentinels) {
                weightCopy(self.start, y[output..][0..width]);
                output += width;
                for (0..oh) |row| {
                    @memcpy(y[output..][0 .. ow * width], encoded[row * ow * width ..][0 .. ow * width]);
                    output += ow * width;
                    weightCopy(self.newline, y[output..][0..width]);
                    output += width;
                }
                weightCopy(self.end, y[output..][0..width]);
                output += width;
            } else output += merged_rows * width;
        }
        return .{ .values = y, .rows = out_rows, .width = width };
    }

    fn weightCopy(weight: c.Weight, out: []f32) void {
        for (out, 0..) |*v, i| v.* = weight.at(i);
    }

    fn encodeOne(self: *const Encoder, a: Allocator, patches: []const f32, g: Grid, merged: Grid, output: []f32) !void {
        const cfg = self.config;
        const d = cfg.hidden_size;
        const head = d / cfg.num_attention_heads;
        const f = cfg.intermediate_size;
        const n = g.h * g.w;
        const nd = try mul(n, d);
        const x = try a.alloc(f32, nd);
        const norm = try a.alloc(f32, nd);
        self.patch.apply(patches, x);
        if (self.blocks.len > 0) {
            const tmp = try a.alloc(f32, nd);
            const qkv = try a.alloc(f32, try mul(nd, 3));
            const gate_up = try a.alloc(f32, try mul(n, 2 * f));
            const ff = try a.alloc(f32, try mul(n, f));
            const scores = try a.alloc(f32, n);
            const phases = try a.alloc(c.AxialPhase, try mul(n, head / 2));
            for (0..n) |i| c.axialPhase(phases[i * (head / 2) ..][0 .. head / 2], i / g.w, i % g.w, cfg.rope_theta);
            for (self.blocks) |b| {
                b.norm1.apply(x, norm, cfg.rms_norm_eps);
                b.qkv.apply(norm, qkv);
                c.attend(qkv, tmp, phases, scores, cfg.num_attention_heads, head);
                b.proj.apply(tmp, norm);
                for (x, norm) |*v, u| v.* += u;
                b.norm2.apply(x, norm, cfg.rms_norm_eps);
                b.gate_up.apply(norm, gate_up);
                for (0..n) |i| for (0..f) |j| {
                    const gate = gate_up[i * 2 * f + j];
                    const up = gate_up[i * 2 * f + f + j];
                    ff[i * f + j] = c.silu(gate) * up;
                };
                b.down.apply(ff, tmp);
                for (x, tmp) |*v, u| v.* += u;
            }
        }
        self.norm.apply(x, norm, cfg.rms_norm_eps);
        // F.unfold channel/ky/kx within each cell. Zero-padding here is on
        // encoded rows and columns, not on RGB or on the ViT input patches.
        const r = cfg.downsample_ratio;
        const n_out = merged.h * merged.w;
        const unfolded = try a.alloc(f32, try mul(n_out, self.align1.from));
        for (0..merged.h) |y| for (0..merged.w) |x_cell| {
            const dst = unfolded[(y * merged.w + x_cell) * self.align1.from ..][0..self.align1.from];
            for (0..d) |ch| for (0..r) |dy| for (0..r) |dx| {
                const sy = y * r + dy;
                const sx = x_cell * r + dx;
                dst[(ch * r + dy) * r + dx] = if (sy < g.h and sx < g.w) norm[(sy * g.w + sx) * d + ch] else 0;
            };
        };
        const aligned = try a.alloc(f32, output.len);
        self.align1.apply(unfolded, aligned);
        for (aligned) |*v| v.* = c.geluErf(v.*);
        self.align2.apply(aligned, output);
    }
};

test "DeepSeek live standalone tower using all 32 blocks and learned sentinels" {
    const root = std.mem.span(std.c.getenv("ZORD_DEEPSEEK_VISION_DIR") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    var model = try Encoder.load(a, root);
    defer model.deinit();
    try std.testing.expectEqual(32, model.blocks.len);
    try std.testing.expectEqual(266, model.file.count());
    var rgb: [42 * 56 * 3]u8 = undefined;
    for (0..42) |y| for (0..56) |x| {
        const i = (y * 56 + x) * 3;
        rgb[i] = @truncate(x * 7 + y * 13 + 3);
        rgb[i + 1] = @truncate((x * 29) ^ (y * 17));
        rgb[i + 2] = @truncate(x * y + x + 17);
    };
    var cfg = model.config;
    cfg.min_pixels = 0;
    var patches = try preprocessImage(a, cfg, .{ .width = 56, .height = 42, .pixels = &rgb });
    defer patches.deinit(a);
    try std.testing.expectEqual(Grid{ .t = 1, .h = 3, .w = 4 }, patches.grid);
    var f = try model.encodeImageBlocks(a, patches.values, &.{patches.grid});
    defer f.deinit(a);
    try std.testing.expectEqual(5, f.rows);
    try std.testing.expectEqual(5120, f.width);
    for (f.values) |v| try std.testing.expect(std.math.isFinite(v));
    // NumPy FP32 reference on an unmodified DeepSeek-V4.1-Flash-1214
    // vision tensor export, including the non-divisible 3x4 patch grid.
    for ([_]usize{ 0, 5, 5119, 5120, 5121, 5800, 10240, 15123, 15360, 15400, 20480, 25599 }, [_]f32{
        0.0087890625,    0.039306640625,  0.009460449219, -0.009124495089, 0.000041956548, -0.014004070312,
        -0.002181823365, -0.009102791548, 0.01123046875,  0.019653320313,  0.006011962891, 0.03125,
    }) |ix, want| try std.testing.expectApproxEqAbs(want, f.values[ix], 1e-5);
}
