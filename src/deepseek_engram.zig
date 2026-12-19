//! File-backed Engram of the Zord MLA export. The HPLE header describes the
//! codec, not the tokenizer or hash profile. Use the paired table and the
//! checkpoint's per-layer `engram.layer_multipliers`; never guess them or
//! reuse Qwen's Nano constants. The published V4.1 hash and signed-square-
//! root gate below are separate and have no file or convolution dependency.
const std = @import("std");
const builtin = @import("builtin");
const config = @import("deepseek_config.zig");
const math = @import("deepseek_math.zig");
const Allocator = std.mem.Allocator;

// Reuse the existing pure Zig HPLE decoder, not a dynamic Python/MLX reader.
comptime {
    _ = @import("zord_io");
}
const FileArg = if (builtin.os.tag == .windows) usize else c_int;
extern fn zord_hple_decode_rows(
    fd: FileArg,
    base: u64,
    row_bytes: usize,
    code_bytes: usize,
    n_blocks: usize,
    block_size: usize,
    bpw_code: u32,
    n_rows: u64,
    signs_ptr: [*]const f32,
    codebook: [*]const f32,
    ids: [*]const i64,
    count: usize,
    out: [*]f32,
) c_int;

const block_size = 128;
const codec_seed = 777;
const max_order = 8;
const max_heads = 128;
const max_header_bytes = 64 * 1024;
const signs = blk: {
    // NumPy default_rng(777).choice([-1., 1.], 128), +1 bits.
    const positive: u128 = 0x5defba75aa0944513a4750183f52a0a3;
    var result: [block_size]f32 = undefined;
    for (&result, 0..) |*sign, i| sign.* = if ((positive >> @as(u7, @intCast(i))) & 1 == 1) 1 else -1;
    break :blk result;
};

const Head = struct { modulus: i64, offset: i64 };

pub const Hash = struct {
    vocab_size: usize,
    eos: u32,
    multipliers: [max_order]i64 = undefined,
    layout: [max_heads]Head = undefined,
    order: usize,
    head_count: usize,
    row_dim: usize,
    num_rows: u64,
    output_width: usize,

    pub fn fromConfig(cfg: *const config.ExportConfig, multipliers: []const i64) !Hash {
        if (multipliers.len != cfg.ngram_size) return error.InvalidEngramHash;
        return init(cfg.vocab_size, cfg.eos_token_id, cfg.ngram_vocab_size_base, cfg.heads_per_ngram, cfg.engram_row_dim, multipliers);
    }

    pub fn init(vocab_size: usize, eos: u32, base_vocab: usize, heads_per_ngram: usize, row_dim: usize, multipliers: []const i64) !Hash {
        if (eos >= vocab_size or vocab_size > std.math.maxInt(u32) or base_vocab < 2 or base_vocab > std.math.maxInt(u32) or
            multipliers.len < 2 or multipliers.len > max_order or heads_per_ngram == 0 or row_dim == 0) return error.InvalidEngramHash;
        const head_count = try math.count(multipliers.len - 1, heads_per_ngram);
        if (head_count > max_heads) return error.InvalidEngramHash;
        var hash: Hash = .{
            .vocab_size = vocab_size,
            .eos = eos,
            .order = multipliers.len,
            .head_count = head_count,
            .row_dim = row_dim,
            .num_rows = 0,
            .output_width = try math.count(head_count, row_dim),
        };
        @memcpy(hash.multipliers[0..multipliers.len], multipliers);
        var candidate: i64 = @intCast(base_vocab);
        var offset: i64 = 0;
        for (hash.layout[0..head_count]) |*head| {
            while (!isPrime(candidate)) : (candidate += 1) {}
            head.* = .{ .modulus = candidate, .offset = offset };
            offset += candidate;
            candidate += 1;
        }
        hash.num_rows = @intCast(offset);
        return hash;
    }

    /// Hash the final token and its causal tail. The current EOS still sees
    /// previous tokens; a strictly previous EOS cuts the context. Tokens
    /// outside the examined suffix do not participate in this operation.
    pub fn rows(self: *const Hash, history: []const u32, output: []i64) !void {
        if (history.len == 0) return error.EmptyHistory;
        if (output.len != self.head_count) return error.InvalidOutputWidth;
        var context: [max_order]u32 = @splat(self.eos);
        const last = history.len - 1;
        if (history[last] >= self.vocab_size) return error.TokenOutOfRange;
        context[0] = history[last];
        for (1..@min(history.len, self.order)) |lag| {
            const token = history[last - lag];
            if (token >= self.vocab_size) return error.TokenOutOfRange;
            if (token == self.eos) break;
            context[lag] = token;
        }
        var mixed = @as(i64, context[0]) *% self.multipliers[0];
        const heads_per = self.head_count / (self.order - 1);
        for (1..self.order) |lag| {
            mixed ^= @as(i64, context[lag]) *% self.multipliers[lag];
            const start = (lag - 1) * heads_per;
            for (output[start..][0..heads_per], self.layout[start..][0..heads_per]) |*dest, head|
                dest.* = @mod(mixed, head.modulus) + head.offset;
        }
    }
};

fn isPrime(n: i64) bool {
    if (n <= 2 or @mod(n, 2) == 0) return n == 2;
    var d: i64 = 3;
    while (d * d <= n) : (d += 2) if (@mod(n, d) == 0) return false;
    return true;
}

const Format = enum(u32) {
    b2 = 20,
    b25 = 25,
    b3 = 30,
    b4 = 40,

    fn get(value: std.json.Value) !Format {
        const v: f64 = switch (value) {
            .integer => |x| @floatFromInt(x),
            .float => |x| x,
            else => return error.InvalidHpleHeader,
        };
        if (v == 2) return .b2;
        if (v == 2.5) return .b25;
        if (v == 3) return .b3;
        if (v == 4) return .b4;
        return error.UnsupportedHpleBitWidth;
    }

    fn codeBytes(self: Format) usize {
        return switch (self) {
            .b2 => 32,
            .b25 => 43,
            .b3 => 48,
            .b4 => 64,
        };
    }

    fn centroids(self: Format) [*]const f32 {
        return switch (self) {
            .b2 => &[_]f32{ -1.5104, -0.4528, 0.4528, 1.5104 },
            .b25 => &[_]f32{ -1.8435, -1.0196, -0.3266, 0.3266, 1.0196, 1.8435 },
            .b3 => &[_]f32{ -2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519 },
            .b4 => &[_]f32{ -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326 },
        };
    }
};

fn uintField(obj: std.json.ObjectMap, name: []const u8) !u64 {
    const v = obj.get(name) orelse return error.InvalidHpleHeader;
    if (v != .integer or v.integer < 0) return error.InvalidHpleHeader;
    return @intCast(v.integer);
}

/// Owns one read-only file and its hash profile. Opening reads only the
/// header; lookup reads the selected rows, not a full-file mmap or preload.
pub const Hple = struct {
    io: std.Io,
    file: ?std.Io.File,
    hash: Hash,
    format: Format,
    base: u64,
    stride: usize,
    blocks: usize,
    code_bytes: usize,

    pub fn open(a: Allocator, io: std.Io, path: []const u8, hash: Hash) !Hple {
        if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false });
        errdefer file.close(io);
        const stat = try file.stat(io);
        if (stat.kind != .file) return error.NotRegularFile;
        var prefix: [12]u8 = undefined;
        if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.TruncatedFile;
        if (!std.mem.eql(u8, prefix[0..8], "HPLE0001")) return error.InvalidHpleMagic;
        const header_bytes = std.mem.readInt(u32, prefix[8..], .little);
        if (header_bytes == 0 or header_bytes > max_header_bytes) return error.InvalidHpleHeader;
        const header_end = @as(u64, prefix.len) + header_bytes;
        if (header_end > stat.size) return error.TruncatedFile;
        const json = try a.alloc(u8, header_bytes);
        defer a.free(json);
        if (try file.readPositionalAll(io, json, prefix.len) != header_bytes) return error.TruncatedFile;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHpleHeader;
        const obj = parsed.value.object;
        const fmt = try Format.get(obj.get("bpw") orelse return error.InvalidHpleHeader);
        if (try uintField(obj, "seed") != codec_seed) return error.UnsupportedHpleSeed;
        if (hash.row_dim < block_size or hash.row_dim % block_size != 0 or try uintField(obj, "block_size") != block_size)
            return error.UnsupportedHpleBlockSize;
        const blocks = hash.row_dim / block_size;
        const code = try math.count(blocks, fmt.codeBytes());
        const scale = try math.count(blocks, 2);
        const stride = try std.math.add(usize, code, scale);
        const base = try uintField(obj, "data_offset");
        if (try uintField(obj, "dim") != hash.row_dim or try uintField(obj, "num_rows") != hash.num_rows or
            try uintField(obj, "n_blocks") != blocks or try uintField(obj, "code_bytes_per_row") != code or
            try uintField(obj, "scale_bytes_per_row") != scale or try uintField(obj, "row_bytes") != stride or
            base < header_end or base % 64 != 0) return error.InvalidHpleLayout;
        const size = try std.math.add(u64, base, try std.math.mul(u64, hash.num_rows, stride));
        if (size > std.math.maxInt(i64) or stat.size > size) return error.InvalidHpleLayout;
        if (stat.size < size) return error.TruncatedFile;
        return .{ .io = io, .file = file, .hash = hash, .format = fmt, .base = base, .stride = stride, .blocks = blocks, .code_bytes = code };
    }

    pub fn deinit(self: *Hple) void {
        if (self.file) |file| file.close(self.io);
        self.file = null;
    }

    /// Decode heads in bigram, trigram, ... order. Destination may contain
    /// partial rows after I/O failure and must not be used in that case.
    pub fn lookup(self: *const Hple, history: []const u32, dest: []f32) !void {
        const file = self.file orelse return error.Closed;
        if (dest.len != self.hash.output_width) return error.InvalidOutputWidth;
        var ids: [max_heads]i64 = undefined;
        try self.hash.rows(history, ids[0..self.hash.head_count]);
        const fd: FileArg = if (builtin.os.tag == .windows) @intFromPtr(file.handle) else file.handle;
        switch (zord_hple_decode_rows(fd, self.base, self.stride, self.code_bytes, self.blocks, block_size, @backingInt(self.format), self.hash.num_rows, &signs, self.format.centroids(), &ids, self.hash.head_count, dest.ptr)) {
            0 => {},
            -1 => return error.TruncatedFile,
            -2 => return error.InvalidHpleRow,
            else => return error.HpleReadFailed,
        }
    }
};

pub const Weights = struct {
    key: math.Matrix, // [4*hidden, embedding_width]
    value: math.Matrix, // [hidden, embedding_width]
    norm_key: []const f32,
    norm_query: []const f32,
    norm_conv: []const f32,
    conv: math.Matrix, // [4*hidden, kernel_size], oldest tap first
};

/// The export's Engram gate and causal dilated depthwise convolution, for
/// one layer/request. A successful call consumes exactly one token. The
/// convolution tail is not reset when a token equals EOS (only hash context
/// resets). This reference state has no speculative rewind.
pub const State = struct {
    allocator: Allocator,
    ring: []f32,
    hidden: usize,
    kernel_size: usize,
    dilation: usize,
    capacity: usize,
    next: usize = 0,
    len: usize = 0,

    pub fn init(a: Allocator, hidden: usize, kernel_size: usize, ngram_size: usize) !State {
        if (kernel_size == 0 or ngram_size < 2) return error.InvalidShape;
        const width = try math.count(config.streams, hidden);
        const capacity = try std.math.mul(usize, kernel_size - 1, ngram_size);
        return .{
            .allocator = a,
            .ring = try a.alloc(f32, try std.math.mul(usize, capacity, width)),
            .hidden = hidden,
            .kernel_size = kernel_size,
            .dilation = ngram_size,
            .capacity = capacity,
        };
    }

    pub fn deinit(self: *State) void {
        self.allocator.free(self.ring);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.next = 0;
        self.len = 0;
    }

    pub fn scratchLen(self: *const State) !usize {
        return std.math.mul(usize, self.hidden, 2 * config.streams + 2);
    }

    /// In-place on `[4, hidden]` residual. All buffers must be disjoint.
    /// `embedding` is the flattened HPLE lookup in hash head order.
    pub fn step(self: *State, w: Weights, embedding: []const f32, residual: []f32, scratch: []f32, eps: f32) !void {
        try math.checkEps(eps);
        const hidden = self.hidden;
        const width = hidden * config.streams;
        if (residual.len != width or scratch.len != try self.scratchLen()) return error.InvalidShape;
        try w.key.check(width, embedding.len);
        try w.value.check(hidden, embedding.len);
        try w.conv.check(width, self.kernel_size);
        for ([_][]const f32{ w.norm_key, w.norm_query, w.norm_conv }) |norm|
            if (norm.len != hidden and norm.len != width) return error.InvalidShape;

        const key = scratch[0..width];
        const gated = scratch[width..][0..width];
        const query = scratch[width * 2 ..][0..hidden];
        const value = scratch[width * 2 + hidden ..];
        w.key.project(embedding, key);
        w.value.project(embedding, value);
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(hidden)));
        for (0..config.streams) |s| {
            const base = s * hidden;
            const k = key[base..][0..hidden];
            const h = residual[base..][0..hidden];
            const g = gated[base..][0..hidden];
            math.rms(k, normSlice(w.norm_key, base, hidden), k, eps);
            math.rms(h, normSlice(w.norm_query, base, hidden), query, eps);
            const prob = math.sigmoid(scale * math.dot(k, query));
            for (g, value, h) |*z, v, *r| {
                z.* = prob * v;
                r.* += z.*;
            }
            math.rms(g, normSlice(w.norm_conv, base, hidden), g, eps);
        }
        for (residual, gated, 0..) |*r, current, c| {
            const kernel = w.conv.row(c);
            var conv: f32 = 0;
            for (kernel, 0..) |tap, j| {
                const delay = (self.kernel_size - 1 - j) * self.dilation;
                if (delay == 0) {
                    conv += tap * current;
                } else if (delay <= self.len) {
                    const index = if (self.next >= delay) self.next - delay else self.capacity - (delay - self.next);
                    conv += tap * self.ring[index * width + c];
                }
            }
            r.* += math.silu(conv);
        }
        if (self.capacity > 0) {
            @memcpy(self.ring[self.next * width ..][0..width], gated);
            self.next = (self.next + 1) % self.capacity;
            self.len = @min(self.len + 1, self.capacity);
        }
    }
};

fn normSlice(weights: []const f32, base: usize, width: usize) []const f32 {
    return if (weights.len == width) weights else weights[base..][0..width];
}

pub const v41_max_order = max_order;

/// The two published 1214 multipliers, generated by NumPy PCG64 with seed
/// 10007 * layer ID and the 99092-entry compressed vocabulary bound.
/// Other checkpoints must supply their own multipliers, not reuse these.
pub fn flash1214Multipliers(layer_id: usize) ?[]const i64 {
    return switch (layer_id) {
        1 => &.{ 76632096046245, 4839876093313, 35959672319349, 73987337458391 },
        14 => &.{ 67716810739261, 51510806800915, 30921347202721, 82619226485591 },
        else => null,
    };
}

/// Layers allocate disjoint prime buckets in config order. Only offsets
/// within this layer's table are used. Caller supplies the tokenizer remap.
pub const V41Hash = struct {
    layout: [max_heads]Head = undefined,
    multipliers: [max_order]i64 = undefined,
    head_count: usize,
    heads_per_ngram: usize,
    order: usize,
    pad: u32,
    compressed_vocab: usize,
    vocab_map: []const u32,

    pub fn init(cfg: config.V41EngramConfig, layer_index: usize, vocab_map: []const u32, multipliers: []const i64) !V41Hash {
        if (layer_index >= cfg.layer_ids.len or cfg.num_embeddings.len != cfg.layer_ids.len or
            cfg.pad_token_id >= vocab_map.len or cfg.compressed_vocab_size == 0 or cfg.compressed_vocab_size > std.math.maxInt(u32) or
            cfg.vocab_size < 2 or cfg.vocab_size > std.math.maxInt(u32) or
            cfg.max_ngram_size < 2 or cfg.max_ngram_size > max_order or
            multipliers.len != cfg.max_ngram_size) return error.InvalidEngramHash;
        const n = try math.count(cfg.max_ngram_size - 1, cfg.n_heads);
        if (n > max_heads) return error.InvalidEngramHash;
        var hash: V41Hash = .{
            .head_count = n,
            .heads_per_ngram = cfg.n_heads,
            .order = cfg.max_ngram_size,
            .pad = cfg.pad_token_id,
            .compressed_vocab = cfg.compressed_vocab_size,
            .vocab_map = vocab_map,
        };
        const product_bound = @divTrunc(std.math.maxInt(i64), @as(i64, @intCast(cfg.compressed_vocab_size)));
        for (hash.multipliers[0..hash.order], multipliers) |*dest, m| {
            if (m <= 0 or m > product_bound or m & 1 == 0) return error.InvalidEngramHash;
            dest.* = m;
        }
        var candidate: i64 = @intCast(cfg.vocab_size);
        for (0..layer_index + 1) |l| {
            var offset: i64 = 0;
            for (hash.layout[0..n]) |*head| {
                while (!isPrime(candidate)) : (candidate += 1) {}
                head.* = .{ .modulus = candidate, .offset = offset };
                offset += candidate;
                candidate += 1;
            }
            if (offset != cfg.num_embeddings[l]) return error.InvalidEngramHash;
        }
        return hash;
    }

    /// Current token first, then causal history newest-first. Missing history
    /// pads with the *remapped* pad ID; EOS is ordinary history, not a reset.
    pub fn rows(self: *const V41Hash, history: []const u32, output: []usize) !void {
        if (history.len == 0) return error.EmptyHistory;
        if (output.len != self.head_count) return error.InvalidOutputWidth;
        var rolling = try self.product(history[0], 0);
        for (1..self.order) |lag| {
            rolling ^= try self.product(if (lag < history.len) history[lag] else self.pad, lag);
            const start = (lag - 1) * self.heads_per_ngram;
            const end = start + self.heads_per_ngram;
            for (output[start..end], self.layout[start..end]) |*dest, h|
                dest.* = @intCast(@mod(rolling, h.modulus) + h.offset);
        }
    }

    fn product(self: *const V41Hash, token: u32, lag: usize) !i64 {
        if (token >= self.vocab_map.len) return error.TokenOutOfRange;
        const mapped = self.vocab_map[token];
        if (mapped >= self.compressed_vocab) return error.InvalidEngramHash;
        return @as(i64, mapped) * self.multipliers[lag];
    }
};

pub const V41Weights = struct {
    multipliers: []const i64,
    table: math.Rows,
    wkv: math.Linear, // [ (4+1) * hidden, (order-1) * heads * head_dim ]
    q_weight: []const f32, // [4, hidden]
    k_weight: []const f32, // [4, hidden]

    pub fn check(self: V41Weights, hidden: usize, c: config.V41EngramConfig, layer_index: usize) !void {
        const width = try math.count(config.streams, hidden);
        if (self.q_weight.len != width or self.k_weight.len != width or
            self.multipliers.len != c.max_ngram_size) return error.InvalidShape;
        try self.table.check(c.num_embeddings[layer_index], c.head_dim);
        try self.wkv.check(try math.count(config.streams + 1, hidden), c.width());
    }

    /// Resolve sparse rows before starting a graph step. Acts on no state.
    pub fn gather(self: V41Weights, hash: *const V41Hash, history: []const u32, embedding: []f32) !void {
        std.debug.assert(embedding.len == hash.head_count * self.table.cols);
        var row_ids: [max_heads]usize = undefined;
        try hash.rows(history, row_ids[0..hash.head_count]);
        for (row_ids[0..hash.head_count], 0..) |row, i|
            try self.table.read(row, embedding[i * self.table.cols ..][0..self.table.cols]);
    }

    /// Inject before attention mHC. The archived V4.1 gate is
    /// sigmoid(sign(dot) * sqrt(max(abs(dot), 1e-6))); no convolution.
    pub fn inject(self: V41Weights, embedding: []const f32, residual: []f32, kv: []f32, eps: f32, p: math.Precision) void {
        const hidden = residual.len / config.streams;
        p.project(self.wkv, embedding, kv);
        const value = kv[residual.len..];
        const scale: f32 = 1 / @sqrt(@as(f32, @floatFromInt(hidden)));
        for (0..config.streams) |stream| {
            const base = stream * hidden;
            const h = residual[base..][0..hidden];
            const k = kv[base..][0..hidden];
            const qw = self.q_weight[base..][0..hidden];
            const kw = self.k_weight[base..][0..hidden];
            var dot: f32 = 0;
            for (h, k, qw, kw) |x, y, q, weight| dot += ((x * q) * weight) * y;
            dot *= (math.rmsInv(h, eps) * math.rmsInv(k, eps)) * scale;
            const mag = @sqrt(@max(@abs(dot), 1e-6));
            const gate = math.sigmoid(if (dot < 0) -mag else mag);
            for (h, value) |*r, x| r.* += gate * x;
        }
        p.cast(residual);
    }
};

const t = std.testing;
test "Engram gated activations and causal dilated ring match a NumPy sequence" {
    const w: Weights = .{
        .key = .{ .rows = 8, .cols = 2, .data = &.{ 1, 0, 0, 2, 1, 1, -1, 0, 1, -1, 0, 1, 0.5, 2, -2, 1 } },
        .value = .{ .rows = 2, .cols = 2, .data = &.{ 1, -1, 0.5, 2 } },
        .norm_key = &.{ 0.1, -0.2 },
        .norm_query = &.{ -0.1, 0.2 },
        .norm_conv = &.{ 0.04, -0.08 },
        .conv = .{ .rows = 8, .cols = 2, .data = &.{ 0.6, -0.2, 0.6, -0.2, 0.6, -0.2, -0.5, -0.2, 0.6, -0.2, 0.6, -0.2, 0.6, -0.2, 0.6, -0.2 } },
    };
    var state = try State.init(t.allocator, 2, 2, 3);
    defer state.deinit();
    var scratch: [20]f32 = undefined;
    const expected = [_][8]f32{
        .{ 0.76910166, -0.92376652, 2.27813800, 4.28556997, -2.7638308, 7.47442958, 0.30383556, 4.16993098 },
        .{ 1.71543654, -0.42891734, 3.94729959, 3.26667184, -1.11515011, 6.07932272, 1.76095454, 2.70763668 },
        .{ 3.71008747, -0.34258824, 5.36343509, 2.48408556, -0.31591485, 5.14441060, 2.48693673, 2.04583639 },
        .{ 5.71634471, -0.58043035, 6.56214609, 1.68004067, 0.53217637, 5.41957004, 3.09941367, 2.41957003 },
        .{ 7.71684510, -1.43532346, 7.86693823, 1.20911280, 1.71900681, 5.20707060, 3.97640330, 2.36619983 },
        .{ 9.66926646, -2.52195805, 9.22347720, 0.93830750, 3.11617829, 4.66240450, 5.00713923, 2.03208408 },
    };
    const original = [_]f32{ 1, -2, 3, 1, -2, 4, 1, 1 };
    for (expected, 0..) |check, i| {
        var residual = original;
        const row: f32 = @floatFromInt(i);
        for (&residual) |*x| x.* += 0.3 * row;
        try state.step(w, &.{ 1 + row, 2 - row }, &residual, &scratch, 1e-6);
        for (check, residual) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
    }
    try t.expectEqual(@as(usize, 3), state.len);
    state.reset();
    var residual = original;
    try t.expectError(error.InvalidShape, state.step(w, &.{ 1, 2 }, &residual, scratch[1..], 1e-6));
    try t.expectEqual(original, residual);
    try state.step(w, &.{ 1, 2 }, &residual, &scratch, 1e-6);
    for (expected[0], residual) |a, b| try t.expectApproxEqAbs(a, b, 2e-6);
}

const fixture_multipliers = [_]i64{ 0x7800000000000011, 0x6500000000000035, 0x4400000000000047 };

test "Engram uses signed wrapping n-gram hashing and strictly previous EOS" {
    const hash = try Hash.init(129280, 1, 11, 2, 256, &fixture_multipliers);
    try t.expectEqual(@as(u64, 60), hash.num_rows);
    const cases = [_]struct { tokens: []const u32, rows: [4]i64 }{
        .{ .tokens = &.{ 42, 12345, 129279 }, .rows = .{ 2, 22, 26, 59 } },
        .{ .tokens = &.{ 42, 12345, 1 }, .rows = .{ 10, 14, 32, 59 } },
        .{ .tokens = &.{ 42, 1, 12345 }, .rows = .{ 7, 13, 26, 43 } },
        .{ .tokens = &.{12345}, .rows = .{ 7, 13, 26, 43 } },
        .{ .tokens = &.{ 1, 42, 12345 }, .rows = .{ 1, 12, 35, 42 } },
    };
    var ids: [4]i64 = undefined;
    for (cases) |c| {
        try hash.rows(c.tokens, &ids);
        try t.expectEqual(c.rows, ids);
    }
    try t.expectError(error.EmptyHistory, hash.rows(&.{}, &ids));
    try t.expectError(error.TokenOutOfRange, hash.rows(&.{ 129280, 42 }, &ids));
    try t.expectError(error.InvalidOutputWidth, hash.rows(&.{42}, ids[1..]));
}

test "Engram opens and reads file-backed multi-block HPLE rows in hash order" {
    const hash = try Hash.init(129280, 1, 11, 2, 256, &fixture_multipliers);
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(t.io, "engram.hple", .{});
    defer file.close(t.io);
    const path = try dir.dir.realPathFileAlloc(t.io, "engram.hple", t.allocator);
    defer t.allocator.free(path);
    const json =
        \\{"num_rows":60,"dim":256,"block_size":128,"n_blocks":2,"bpw":2.5,"seed":777,"code_bytes_per_row":86,"scale_bytes_per_row":4,"row_bytes":90,"data_offset":192}
    ;
    var prefix = "HPLE0001".* ++ [_]u8{ 0, 0, 0, 0 };
    std.mem.writeInt(u32, prefix[8..12], json.len, .little);
    try file.writePositionalAll(t.io, &prefix, 0);
    try file.writePositionalAll(t.io, json, prefix.len);
    try t.expectError(error.TruncatedFile, Hple.open(t.allocator, t.io, path, hash));
    try file.setLength(t.io, 192 + 60 * 90);
    for ([_]u64{ 2, 22, 26, 59 }, 1..) |id, i| {
        var row: [90]u8 = @splat(0);
        const s0: f16 = @floatFromInt(i);
        const s1: f16 = @floatFromInt(i + 4);
        std.mem.writeInt(u16, row[86..88], @bitCast(s0), .little);
        std.mem.writeInt(u16, row[88..90], @bitCast(s1), .little);
        try file.writePositionalAll(t.io, &row, 192 + id * row.len);
    }
    const off = prefix.len + std.mem.indexOf(u8, json, "777").?;
    try file.writePositionalAll(t.io, "778", off);
    try t.expectError(error.UnsupportedHpleSeed, Hple.open(t.allocator, t.io, path, hash));
    try file.writePositionalAll(t.io, "777", off);
    var table = try Hple.open(t.allocator, t.io, path, hash);
    defer table.deinit();
    var out: [4 * 256]f32 = undefined;
    try table.lookup(&.{ 42, 12345, 129279 }, &out);
    for (0..4) |h| for (0..2) |b| {
        const decoded = out[h * 256 + b * 128 ..][0..128];
        const scale: f32 = @floatFromInt(h + 1 + b * 4);
        // All code indices are 0, so inverse Hadamard yields only DC.
        try t.expectApproxEqAbs(-1.8435 * @sqrt(@as(f32, 128)) * scale, decoded[0], 5e-5);
        for (decoded[1..]) |x| try t.expectEqual(@as(f32, 0), @abs(x));
    };
    try file.setLength(t.io, 192);
    try t.expectError(error.TruncatedFile, table.lookup(&.{ 42, 12345, 129279 }, &out));
    table.deinit();
    try t.expectError(error.Closed, table.lookup(&.{42}, &out));
}
