//! Internal CPU kernels and safetensors/config utilities for native vision.
const std = @import("std");
const st = @import("safetensors.zig");
pub const Allocator = std.mem.Allocator;
pub const Value = std.json.Value;
pub const Object = std.json.ObjectMap;

/// Cooperative cancellation hook polled between vision blocks/heads.
pub const CancelToken = struct {
    ctx: ?*anyopaque = null,
    check: *const fn (?*anyopaque) bool,

    pub fn isCancelled(self: CancelToken) bool {
        return self.check(self.ctx);
    }
};

pub const Grid = struct {
    t: usize,
    h: usize,
    w: usize,

    pub fn count(self: Grid) !usize {
        if (self.t == 0 or self.h == 0 or self.w == 0) return error.InvalidVisionGrid;
        return mul(self.t, try mul(self.h, self.w));
    }

    pub fn merged(self: Grid, merge: usize) !Grid {
        _ = try self.count();
        if (merge == 0 or self.h % merge != 0 or self.w % merge != 0) return error.InvalidVisionGrid;
        return .{ .t = self.t, .h = self.h / merge, .w = self.w / merge };
    }
};

pub const Features = struct {
    values: []f32,
    rows: usize,
    width: usize,

    pub fn deinit(self: *Features, allocator: Allocator) void {
        allocator.free(self.values);
        self.* = undefined;
    }
};

pub const Patches = struct {
    values: []f32,
    grid: Grid,

    pub fn deinit(self: *Patches, allocator: Allocator) void {
        allocator.free(self.values);
        self.* = undefined;
    }
};

pub fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.VisionSizeOverflow;
}

pub fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.VisionSizeOverflow;
}

pub fn fl(x: usize) f32 {
    return @floatFromInt(x);
}

pub fn ceilDiv(x: usize, y: usize) usize {
    return x / y + @intFromBool(x % y != 0);
}

pub fn openJson(a: Allocator, directory: []const u8, name: []const u8) !?std.json.Parsed(Value) {
    const path = try std.Io.Dir.path.join(a, &.{ directory, name });
    defer a.free(path);
    const file = st.RegularFile.open(a, path) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer file.close();
    if (file.size > 8 * 1024 * 1024) return error.VisionConfigTooLarge;
    const bytes = try file.map();
    defer st.RegularFile.unmap(bytes);
    return try std.json.parseFromSlice(Value, a, bytes, .{ .allocate = .alloc_always });
}

pub fn object(v: Value) !Object {
    return if (v == .object) v.object else error.InvalidVisionConfig;
}

pub fn integer(v: Value) !usize {
    if (v != .integer) return error.InvalidVisionConfig;
    return std.math.cast(usize, v.integer) orelse error.InvalidVisionConfig;
}

pub fn number(v: Value) !f32 {
    const f: f32 = switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => return error.InvalidVisionConfig,
    };
    if (!std.math.isFinite(f)) return error.InvalidVisionConfig;
    return f;
}

pub fn eqlString(v: Value, s: []const u8) bool {
    return v == .string and std.mem.eql(u8, v.string, s);
}

pub const Weight = struct {
    bytes: []const u8,
    dtype: st.DType,

    pub fn load(file: *const st.File, prefix: []const u8, suffix: []const u8, shape: []const usize) !Weight {
        var name_buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ prefix, suffix });
        const t = try file.get(name);
        if (!std.mem.eql(usize, t.shape, shape)) return error.InvalidVisionTensorShape;
        switch (t.dtype) {
            .bf16, .f16, .f32 => {},
            else => return error.UnsupportedVisionTensorDType,
        }
        return .{ .bytes = t.bytes, .dtype = t.dtype };
    }

    fn readMany(comptime n: comptime_int, comptime dtype: st.DType, bytes: *const [n * dtype.byteSize()]u8) @Vector(n, f32) {
        // Packed little-endian lanes: the real BF16 shard starts on an odd byte.
        const T = if (dtype == .f32) u32 else u16;
        var raw: @Vector(n, T) = @bitCast(bytes.*);
        if (@import("builtin").target.cpu.arch.endian() == .big) raw = @byteSwap(raw);
        return switch (dtype) {
            .bf16 => @bitCast(@as(@Vector(n, u32), raw) << @splat(16)),
            .f16 => @floatCast(@as(@Vector(n, f16), @bitCast(raw))),
            .f32 => @bitCast(raw),
            else => unreachable,
        };
    }

    pub fn at(self: Weight, i: usize) f32 {
        switch (self.dtype) {
            inline .bf16, .f16, .f32 => |dtype| {
                const stride = comptime dtype.byteSize();
                return readMany(1, dtype, self.bytes[i * stride ..][0..stride])[0];
            },
            else => unreachable,
        }
    }
};

pub const Linear = struct {
    weight: Weight,
    bias: ?Weight,
    from: usize,
    to: usize,

    /// Prefix includes trailing dot, with entries named weight and (optional) bias.
    pub fn load(f: *const st.File, prefix: []const u8, shape: []const usize, biased: bool) !Linear {
        var from: usize = 1;
        for (shape[1..]) |d| from = try mul(from, d);
        return .{
            .weight = try Weight.load(f, prefix, "weight", shape),
            .bias = if (biased) try Weight.load(f, prefix, "bias", &.{shape[0]}) else null,
            .from = from,
            .to = shape[0],
        };
    }

    /// Row-major input/output; no aliasing. Decode directly from the mmap, reusing
    /// weights across up to four input rows without materializing FP32 weights.
    /// Automatically parallelizes large GEMMs across CPU threads when worthwhile.
    pub fn apply(self: Linear, x: []const f32, y: []f32) void {
        const n = x.len / self.from;
        std.debug.assert(x.len == n * self.from and y.len == n * self.to);
        if (n == 0 or self.to == 0) return;
        const work = @as(u64, n) * self.to * self.from;
        const max_threads: usize = if (work >= 512 * 1024 and n >= 8)
            @min(@min(std.Thread.getCpuCount() catch 1, 16), n / 4)
        else
            1;
        if (max_threads <= 1) {
            self.applyRange(x, y, 0, n);
            return;
        }
        var handles: [15]std.Thread = undefined;
        var spawned: usize = 0;
        const per = ceilDiv(n, max_threads);
        var start: usize = per;
        while (start < n and spawned < handles.len) : (start += per) {
            const end = @min(start + per, n);
            handles[spawned] = std.Thread.spawn(.{}, Linear.applyRange, .{ self, x, y, start, end }) catch {
                self.applyRange(x, y, start, n);
                start = n;
                break;
            };
            spawned += 1;
        }
        self.applyRange(x, y, 0, @min(per, n));
        for (handles[0..spawned]) |t| t.join();
    }

    fn applyRange(self: Linear, x: []const f32, y: []f32, row_start: usize, row_end: usize) void {
        switch (self.weight.dtype) {
            inline .bf16, .f16, .f32 => |dtype| {
                var i: usize = row_start;
                while (i + 4 <= row_end) : (i += 4) self.tile(4, dtype, x[i * self.from ..], y[i * self.to ..]);
                while (i < row_end) : (i += 1) self.tile(1, dtype, x[i * self.from ..], y[i * self.to ..]);
            },
            else => unreachable,
        }
    }

    fn tile(self: Linear, comptime rows: comptime_int, comptime dtype: st.DType, x: []const f32, y: []f32) void {
        const N = 8;
        const stride = comptime dtype.byteSize();
        for (0..self.to) |j| {
            const w = self.weight.bytes[j * self.from * stride ..][0 .. self.from * stride];
            var acc: [rows]@Vector(N, f32) = @splat(@splat(0));
            var k: usize = 0;
            while (k + N <= self.from) : (k += N) {
                const chunk = Weight.readMany(N, dtype, w[k * stride ..][0 .. N * stride]);
                inline for (0..rows) |i| {
                    const src: @Vector(N, f32) = x[i * self.from + k ..][0..N].*;
                    acc[i] = @mulAdd(@Vector(N, f32), src, chunk, acc[i]);
                }
            }
            var scalar: [rows]f32 = undefined;
            inline for (0..rows) |i| scalar[i] = @reduce(.Add, acc[i]);
            while (k < self.from) : (k += 1) {
                const wk = Weight.readMany(1, dtype, w[k * stride ..][0..stride])[0];
                inline for (0..rows) |i| scalar[i] = @mulAdd(f32, x[i * self.from + k], wk, scalar[i]);
            }
            const b = if (self.bias) |bias| bias.at(j) else 0;
            inline for (0..rows) |i| y[i * self.to + j] = scalar[i] + b;
        }
    }
};

pub const Norm = struct {
    weight: Weight,
    bias: ?Weight,
    width: usize,

    pub fn load(f: *const st.File, prefix: []const u8, width: usize, biased: bool) !Norm {
        return .{
            .weight = try Weight.load(f, prefix, "weight", &.{width}),
            .bias = if (biased) try Weight.load(f, prefix, "bias", &.{width}) else null,
            .width = width,
        };
    }

    /// LayerNorm when biased (Qwen), RMSNorm otherwise (DeepSeek). Can run in place.
    pub fn apply(self: Norm, x: []const f32, y: []f32, eps: f32) void {
        const width = self.width;
        for (0..x.len / width) |i| {
            const src = x[i * width ..][0..width];
            const dst = y[i * width ..][0..width];
            var mean: f32 = 0;
            if (self.bias != null) {
                for (src) |v| mean += v;
                mean /= fl(width);
            }
            var sq: f32 = 0;
            for (src) |v| sq += (v - mean) * (v - mean);
            const inv = 1 / @sqrt(sq / fl(width) + eps);
            for (src, dst, 0..) |v, *out, j| {
                const b = if (self.bias) |bias| bias.at(j) else 0;
                out.* = (v - mean) * inv * self.weight.at(j) + b;
            }
        }
    }
};

pub const AxialPhase = struct {
    cos: f32,
    sin: f32,
};

pub fn axialPhase(dest: []AxialPhase, row: usize, col: usize, theta: f32) void {
    const quarter = dest.len / 2;
    for (dest, 0..) |*phase, i| {
        const pos = if (i < quarter) row else col;
        const angle = fl(pos) / std.math.pow(f32, theta, fl(i % quarter) / fl(quarter));
        phase.* = .{ .cos = @cos(angle), .sin = @sin(angle) };
    }
}

pub fn rotate(head: []f32, phases: []const AxialPhase) void {
    const half = phases.len;
    for (phases, 0..) |p, j| {
        const a = head[j];
        const b = head[j + half];
        head[j] = a * p.cos - b * p.sin;
        head[j + half] = b * p.cos + a * p.sin;
    }
}

fn dot(a: []const f32, b: []const f32) f32 {
    const N = 8;
    var accum: @Vector(N, f32) = @splat(0);
    var i: usize = 0;
    while (i + N <= a.len) : (i += N) {
        const ax: @Vector(N, f32) = a[i..][0..N].*;
        const bx: @Vector(N, f32) = b[i..][0..N].*;
        accum = @mulAdd(@Vector(N, f32), ax, bx, accum);
    }
    var total = @reduce(.Add, accum);
    for (a[i..], b[i..]) |ai, bi| total = @mulAdd(f32, ai, bi, total);
    return total;
}

/// One noncausal attention span, e.g. one temporal patch or one image.
/// qkv is [rows,3,heads,head_dim]; phases is [rows,head_dim/2].
pub fn attend(qkv: []f32, out: []f32, phases: []const AxialPhase, score: []f32, heads: usize, head_dim: usize) void {
    attendWithCancel(qkv, out, phases, score, heads, head_dim, null) catch unreachable;
}

pub fn attendWithCancel(
    qkv: []f32,
    out: []f32,
    phases: []const AxialPhase,
    score: []f32,
    heads: usize,
    head_dim: usize,
    cancel: ?CancelToken,
) error{Canceled}!void {
    const d = heads * head_dim;
    const half = head_dim / 2;
    const rows = out.len / d;
    for (0..rows) |r| {
        const phase = phases[r * half ..][0..half];
        for (0..2 * heads) |h| rotate(qkv[r * 3 * d + h * head_dim ..][0..head_dim], phase);
    }
    if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
    const scale = 1 / @sqrt(fl(head_dim));
    const max_threads: usize = if (rows >= 64 and heads > 1)
        @min(@min(std.Thread.getCpuCount() catch 1, 16), heads)
    else
        1;
    if (max_threads <= 1) {
        const scores = score[0..rows];
        for (0..heads) |h| {
            if (cancel) |tok| if (tok.isCancelled()) return error.Canceled;
            attendHead(qkv, out, scores, d, head_dim, rows, h, scale);
        }
        return;
    }

    const Worker = struct {
        qkv: []const f32,
        out: []f32,
        d: usize,
        head_dim: usize,
        rows: usize,
        scale: f32,
        next_head: std.atomic.Value(usize),
        heads: usize,
        cancel: ?CancelToken,
        aborted: std.atomic.Value(bool) = .init(false),

        fn run(ctx: *@This()) void {
            var local_scores: [4096]f32 = undefined;
            const heap_scores: ?[]f32 = if (ctx.rows > local_scores.len)
                std.heap.smp_allocator.alloc(f32, ctx.rows) catch null
            else
                null;
            defer if (heap_scores) |s| std.heap.smp_allocator.free(s);
            const scores: []f32 = if (heap_scores) |s| s else if (ctx.rows <= local_scores.len) local_scores[0..ctx.rows] else return;
            while (true) {
                if (ctx.cancel) |tok| if (tok.isCancelled()) {
                    ctx.aborted.store(true, .release);
                    return;
                };
                const h = ctx.next_head.fetchAdd(1, .monotonic);
                if (h >= ctx.heads) return;
                attendHead(ctx.qkv, ctx.out, scores, ctx.d, ctx.head_dim, ctx.rows, h, ctx.scale);
            }
        }
    };

    var ctx: Worker = .{
        .qkv = qkv,
        .out = out,
        .d = d,
        .head_dim = head_dim,
        .rows = rows,
        .scale = scale,
        .next_head = .init(0),
        .heads = heads,
        .cancel = cancel,
    };
    var handles: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < max_threads and spawned < handles.len) : (spawned += 1) {
        handles[spawned] = std.Thread.spawn(.{}, Worker.run, .{&ctx}) catch break;
    }
    // Caller thread also processes heads using the caller-provided `score` buffer.
    const scores = score[0..rows];
    while (true) {
        if (cancel) |tok| if (tok.isCancelled()) {
            ctx.aborted.store(true, .release);
            break;
        };
        const h = ctx.next_head.fetchAdd(1, .monotonic);
        if (h >= heads) break;
        attendHead(qkv, out, scores, d, head_dim, rows, h, scale);
    }
    for (handles[0..spawned]) |t| t.join();
    if (ctx.aborted.load(.acquire)) return error.Canceled;
}

fn attendHead(qkv: []const f32, out: []f32, scores: []f32, d: usize, head_dim: usize, rows: usize, h: usize, scale: f32) void {
    const lane = h * head_dim;
    for (0..rows) |i| {
        const q = qkv[i * 3 * d + lane ..][0..head_dim];
        var max_score: f32 = -std.math.inf(f32);
        for (scores, 0..) |*s, j| {
            const k = qkv[j * 3 * d + d + lane ..][0..head_dim];
            s.* = dot(q, k) * scale;
            max_score = @max(max_score, s.*);
        }
        var sum: f32 = 0;
        for (scores) |*s| {
            s.* = @exp(s.* - max_score);
            sum += s.*;
        }
        const y = out[i * d + lane ..][0..head_dim];
        @memset(y, 0);
        for (scores, 0..) |s, j| {
            const v = qkv[j * 3 * d + 2 * d + lane ..][0..head_dim];
            const factor = s / sum;
            for (v, y) |vj, *yj| yj.* = @mulAdd(f32, factor, vj, yj.*);
        }
    }
}

pub fn geluTanh(x: f32) f32 {
    // Numerically stable tanh form, with one exp of a nonpositive argument.
    const a = @as(f32, @sqrt(2.0 / std.math.pi)) * x * (1 + 0.044715 * x * x);
    const e = @exp(-2 * @abs(a));
    return x * (if (a < 0) e else 1) / (1 + e);
}

pub fn geluErf(x: f32) f32 {
    // A&S 7.1.26 erfc approximation (max abs error 1.5e-7).
    const a = @abs(x) * @as(f32, @sqrt(0.5));
    const t = 1 / (1 + 0.3275911 * a);
    const erfc = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * @exp(-a * a);
    return x * (if (x < 0) 0.5 * erfc else 1 - 0.5 * erfc);
}

pub fn silu(x: f32) f32 {
    const e = @exp(-@abs(x));
    return x * (if (x < 0) e else 1) / (1 + e);
}
