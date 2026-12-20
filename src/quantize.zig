//! Native EXL3 mul1 encoder. This is reduced-state (1024 suffix survivors)
//! Viterbi search, not an exhaustive 65536-state optimum. It first estimates
//! a seam state, then encodes a path constrained to close at that state.
//!
//! `quantizeTiles` takes contiguous [T,256] ring-order values. See `readTileTargets`
//! and `writeTiles` for the standalone CLI file format. These files are **not**
//! checkpoints. `quantizeMatrix` takes row-major [K,N] weights and returns the
//! native EXL3 tensor payloads, with optional input Gram/LDLQ calibration.
//! The trellis search runs on CPU, Metal (Apple Silicon), or a Vulkan compute
//! device. No backend request silently falls back to another backend.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const vulkan = @import("quantize_vulkan.zig");
const Workers = @import("quantize_workers.zig");
const cholesky = @import("quantize_cholesky.zig");

pub const tile_values = 256;
pub const tile_edge = 16;
pub const supported_rates_x2 = [_]u32{ 2, 3, 4, 5, 6, 7, 8, 10, 12 };
pub const Backend = enum { cpu, metal, vulkan };
const has_metal = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub fn validateBackend(backend: Backend) error{UnsupportedBackend}!void {
    switch (backend) {
        .cpu => {},
        .metal => if (!has_metal) return error.UnsupportedBackend,
        .vulkan => if (!vulkan.enabled) return error.UnsupportedBackend,
    }
}

/// The half-bit rate is integer-valued (e.g. 2.5 bpw is 5).
pub fn wordsPerTile(rate_x2: u32) error{UnsupportedRate}!usize {
    for (supported_rates_x2) |rate| if (rate == rate_x2) return 8 * @as(usize, rate);
    return error.UnsupportedRate;
}

pub const Tiles = struct {
    allocator: Allocator,
    rate_x2: u32,
    backend: Backend,
    tile_count: usize,
    /// [tile_count, 8 * rate_x2], bit-identical to EXL3 I16 tensor storage.
    trellis: []u16,
    /// Power ratio (dB) in ring space, measured from packed bytes. Exact
    /// reconstruction gives +inf, zero signal with nonzero error gives -inf.
    sqnr_db: f64,

    pub fn deinit(self: *Tiles) void {
        self.allocator.free(self.trellis);
        self.* = undefined;
    }
};

pub fn quantizeTiles(a: Allocator, targets: []const f32, rate_x2: u32, backend: Backend) !Tiles {
    const words = try wordsPerTile(rate_x2);
    try validateBackend(backend);
    if (targets.len == 0 or targets.len % tile_values != 0) return error.InvalidTileShape;
    for (targets) |target| if (!std.math.isFinite(target)) return error.NonFiniteInput;
    const count = targets.len / tile_values;
    const trellis = try a.alloc(u16, count * words);
    errdefer a.free(trellis);
    var workers: Workers = .{};
    const capacity = if (backend == .metal) @min(count, metal_tile_batch) else count;
    var encoder = try Encoder.init(a, backend, capacity, workers.size());
    defer encoder.deinit(a);
    try encoder.encode(targets, rate_x2, trellis, &workers);
    var quality: Quality = .{};
    for (0..count) |tile| {
        const states = unpack(trellis[tile * words ..][0..words], rate_x2);
        for (targets[tile * tile_values ..][0..tile_values], states) |value, state|
            quality.add(value, codebook[state]);
    }
    return .{ .allocator = a, .rate_x2 = rate_x2, .backend = backend, .tile_count = count, .trellis = trellis, .sqnr_db = quality.db() };
}

/// Input is raw little-endian IEEE binary32, with no header: exactly 256
/// successive ring samples per tile. The caller owns the returned allocation.
pub fn readTileTargets(a: Allocator, bytes: []const u8) ![]f32 {
    if (bytes.len == 0 or bytes.len % (tile_values * @sizeOf(f32)) != 0) return error.InvalidTileShape;
    const targets = try a.alloc(f32, bytes.len / @sizeOf(f32));
    errdefer a.free(targets);
    for (targets, 0..) |*target, i| {
        target.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(target.*)) return error.NonFiniteInput;
    }
    return targets;
}

pub const tile_magic = "ZEXL3T01";
/// ZEXL3T01: 32-byte header (magic[8], rate_x2:u32, reserved:u32=0,
/// tile_count:u64, sqnr_db:IEEE binary64), followed by the trellis payload
/// in tile-major order (u16 bit patterns). All numeric fields little endian.
/// Within each tile the ring is MSB-first in logical u32 words, serialized
/// low halfword first. No shape, basis, signs, or model metadata are implied.
pub fn writeTiles(writer: *std.Io.Writer, result: Tiles) !void {
    const words = try wordsPerTile(result.rate_x2);
    if (result.tile_count == 0 or result.trellis.len % words != 0 or
        result.trellis.len / words != result.tile_count) return error.InvalidTileShape;
    try writer.writeAll(tile_magic);
    try writer.writeInt(u32, result.rate_x2, .little);
    try writer.writeInt(u32, 0, .little);
    try writer.writeInt(u64, result.tile_count, .little);
    try writer.writeInt(u64, @bitCast(result.sqnr_db), .little);
    if (builtin.cpu.arch.endian() == .little) {
        try writer.writeAll(std.mem.sliceAsBytes(result.trellis));
    } else {
        for (result.trellis) |word| try writer.writeInt(u16, word, .little);
    }
}

/// Decode one or more serialized trellis tiles to FP32 ring-order values.
pub fn dequantizeTiles(trellis: []const u16, rate_x2: u32, targets: []f32) !void {
    const words = try wordsPerTile(rate_x2);
    if (targets.len == 0 or targets.len % tile_values != 0 or trellis.len % words != 0 or
        targets.len / tile_values != trellis.len / words) return error.InvalidTileShape;
    for (0..targets.len / tile_values) |tile| {
        const states = unpack(trellis[tile * words ..][0..words], rate_x2);
        for (targets[tile * tile_values ..][0..tile_values], states) |*value, state| value.* = codebook[state];
    }
}

const suffix_bits = 10;
const suffixes = 1 << suffix_bits;
const suffix_mask = suffixes - 1;
const unreachable_state = 1 << 16;
const trace_entries = tile_values * suffixes;
const warm_half = 32;
const inf = std.math.inf(f32);

/// Match the Metal half FMA exactly, including the single binary16 rounding.
/// Its exact integer numerator fits binary32 before the final cast.
fn mul1(state: u16) f32 {
    const x = @as(u32, state) *% 0x83dcd12d;
    const b = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    const numerator = @as(i32, @intCast(1024 + b)) * 1774 - 1329 * 2048;
    return @as(f16, @floatCast(@as(f32, @floatFromInt(numerator)) * (1.0 / 262144.0)));
}

const codebook: [1 << 16]f32 = blk: {
    @setEvalBranchQuota(1 << 21);
    var table: [1 << 16]f32 = undefined;
    for (&table, 0..) |*value, i| value.* = mul1(@intCast(i));
    break :blk table;
};

fn bitsAt(i: usize, rate_x2: u32) u5 {
    return @intCast((rate_x2 >> 1) + (rate_x2 & i & 1));
}

fn unpack(trellis: []const u16, rate_x2: u32) [tile_values]u16 {
    // Begin with the wrapped 16-bit history, then shift in each emitted group.
    const word_count = trellis.len / 2;
    var shift_register: u32 = trellis[trellis.len - 2];
    var result: [tile_values]u16 = undefined;
    var bit: usize = 0;
    for (&result, 0..) |*state, i| {
        const width = bitsAt(i, rate_x2);
        const shift: u5 = @intCast(bit & 31);
        const index = bit / 32;
        const lo = @as(u32, trellis[2 * index]) | (@as(u32, trellis[2 * index + 1]) << 16);
        const next = if (index + 1 == word_count) 0 else index + 1;
        const hi = @as(u32, trellis[2 * next]) | (@as(u32, trellis[2 * next + 1]) << 16);
        const window = (lo << shift) | ((hi >> 1) >> (31 - shift));
        shift_register = (shift_register << width) | ((window >> 1) >> (31 - width));
        state.* = @truncate(shift_register);
        bit += width;
    }
    return result;
}

const Quality = struct {
    signal: f64 = 0,
    noise: f64 = 0,

    fn add(self: *Quality, expected: f64, actual: f64) void {
        const delta = expected - actual;
        self.noise += delta * delta;
        self.signal += expected * expected;
    }

    fn db(self: Quality) f64 {
        if (self.noise == 0) return std.math.inf(f64);
        return 10 * @log10(self.signal / self.noise);
    }
};

const CpuEncoder = struct {
    trace: []u16,

    fn advance(trace: []u16, old_cost: *const [suffixes]f32, old_full: *const [suffixes]u32, next_cost: *[suffixes]f32, next_full: *[suffixes]u32, width: u5, target: f32, mask: u32, required: u32) void {
        @setFloatMode(.strict);
        const ranks = @as(u32, 1) << width;
        for (0..suffixes) |idx| {
            const q: u32 = @intCast(idx);
            var best_cost = inf;
            var best_full = unreachable_state | q;
            const b = q & (ranks - 1);
            if ((b & mask) == required) {
                for (0..ranks) |rank| {
                    const p = (q >> width) | (@as(u32, @intCast(rank)) << @as(u5, suffix_bits - width));
                    const prev = old_full[p];
                    if (prev >= unreachable_state) continue;
                    const full: u16 = @truncate((prev << width) | b);
                    const delta = target - codebook[full];
                    const cost = old_cost[p] + delta * delta;
                    // A reachable state may have +inf cost from finite inputs.
                    if (best_full >= unreachable_state or cost < best_cost) {
                        best_full = full;
                        best_cost = cost;
                    }
                }
            }
            next_cost[idx] = best_cost;
            next_full[idx] = best_full;
            trace[idx] = @truncate(best_full);
        }
    }

    fn encode(self: CpuEncoder, samples: *const [tile_values]f32, rate_x2: u32, packed_words: []u16) void {
        var cost: [2][suffixes]f32 = undefined;
        var full: [2][suffixes]u32 = undefined;
        @memset(&cost[0], 0);
        for (&full[0], 0..) |*slot, i| slot.* = @intCast(i);

        // Warm across the seam: positions 224..255,0..31; backtrace to 255.
        for (0..2 * warm_half) |t| {
            const i = (tile_values - warm_half + t) % tile_values;
            const bank = t & 1;
            advance(self.trace[t * suffixes ..][0..suffixes], &cost[bank], &full[bank], &cost[bank ^ 1], &full[bank ^ 1], bitsAt(i, rate_x2), samples[i], 0, 0);
        }
        var q: usize = 0;
        for (1..suffixes) |s| if (cost[0][s] < cost[0][q]) {
            q = s;
        };
        var t: usize = 2 * warm_half;
        while (t > warm_half) {
            t -= 1;
            q = (self.trace[t * suffixes + q] >> @as(u4, @intCast(bitsAt(t - warm_half, rate_x2)))) & suffix_mask;
        }
        const initial: u32 = self.trace[(warm_half - 1) * suffixes + q];
        const terminal = initial & suffix_mask;
        @memset(&cost[0], inf);
        @memset(&full[0], unreachable_state);
        cost[0][terminal] = 0;
        full[0][terminal] = initial;

        // Force the last sixteen emitted ring bits to equal the initial state.
        var remaining = packed_words.len * 16;
        for (samples, 0..) |sample, i| {
            const width = bitsAt(i, rate_x2);
            remaining -= width;
            const mask = if (remaining < 16) (@as(u32, 1) << @as(u5, @intCast(@min(16 - remaining, width)))) - 1 else 0;
            const required = (initial >> @as(u5, @intCast(@min(remaining, 16)))) & mask;
            const bank = i & 1;
            advance(self.trace[i * suffixes ..][0..suffixes], &cost[bank], &full[bank], &cost[bank ^ 1], &full[bank ^ 1], width, sample, mask, required);
        }
        std.debug.assert(full[0][terminal] == initial);

        var word: u64 = 0;
        var filled: u5 = 0;
        var cursor = packed_words.len;
        q = terminal;
        t = tile_values;
        while (t > 0) {
            t -= 1;
            const width = bitsAt(t, rate_x2);
            const state: u32 = self.trace[t * suffixes + q];
            q = (state >> width) & suffix_mask;
            word |= @as(u64, state & ((@as(u32, 1) << width) - 1)) << filled;
            const total = @as(usize, filled) + width;
            if (total >= 32) {
                cursor -= 2;
                packed_words[cursor] = @truncate(word);
                packed_words[cursor + 1] = @truncate(word >> 16);
                word >>= 32;
            }
            filled = @truncate(total);
        }
        std.debug.assert(cursor == 0 and q == terminal and filled == 0);
    }
};

// Bound GPU trace scratch to 128 MiB (256 KiB/group with uchar rank traces -> 512 groups).
const metal_tile_batch: usize = 512;
const MetalEncoder = if (has_metal) struct {
    queue: metal.Queue,
    pipeline: metal.Pipeline,
    input: metal.Buffer,
    output: metal.Buffer,
    trace: metal.Buffer,
    capacity: usize,
    trace_tiles: usize,

    fn init(tile_count: usize) !MetalEncoder {
        const pool = metal.Pool.init();
        defer pool.deinit();
        const device = try metal.Device.init();
        defer device.deinit();
        if (device.maxThreadgroupMemory() < 12 * 1024) return error.UnsupportedMetalDevice;
        const library = try device.loadLibrary(@embedFile("zord_qwen4.metallib"));
        defer library.deinit();
        const pipeline = try library.pipeline(device, "exl3_quantize_tiles");
        errdefer pipeline.deinit();
        if (pipeline.maxThreads() < 256) return error.UnsupportedMetalDevice;
        const queue = try device.newQueue();
        errdefer queue.deinit();
        const input = try device.newBuffer(tile_count * tile_values * @sizeOf(f32));
        errdefer input.deinit();
        const output = try device.newBuffer(tile_count * 8 * 12 * @sizeOf(u16));
        errdefer output.deinit();
        const trace_tiles: usize = @min(tile_count, metal_tile_batch);
        const trace = try device.newBuffer(trace_tiles * trace_entries * @sizeOf(u8));
        return .{ .queue = queue, .pipeline = pipeline, .input = input, .output = output, .trace = trace, .capacity = tile_count, .trace_tiles = trace_tiles };
    }

    fn deinit(self: MetalEncoder) void {
        self.trace.deinit();
        self.output.deinit();
        self.input.deinit();
        self.pipeline.deinit();
        self.queue.deinit();
    }

    fn encode(self: MetalEncoder, samples: []const f32, rate_x2: u32, trellis: []u16) !void {
        const words = 8 * @as(usize, rate_x2);
        const count = samples.len / tile_values;
        var start: usize = 0;
        while (start < count) {
            const pool = metal.Pool.init();
            defer pool.deinit();
            const chunk = @min(self.capacity, count - start);
            const input = std.mem.sliceAsBytes(samples[start * tile_values ..][0 .. chunk * tile_values]);
            @memcpy(self.input.contents()[0..input.len], input);
            const cmd = try self.queue.commandBuffer();
            const enc = try cmd.encoder();
            enc.setPipeline(self.pipeline);
            enc.setBuffer(0, self.input.binding());
            enc.setBuffer(1, self.output.binding());
            enc.setBuffer(2, self.trace.binding());
            enc.setBytes(3, std.mem.asBytes(&rate_x2));
            var first: usize = 0;
            while (first < chunk) {
                if (first != 0) enc.barrier();
                const tile_offset: u32 = @intCast(first);
                enc.setBytes(4, std.mem.asBytes(&tile_offset));
                const groups: usize = @min(self.trace_tiles, chunk - first);
                enc.dispatchGroups(.{ .width = groups }, .{ .width = 256 });
                first += groups;
            }
            enc.end();
            _ = try cmd.submitAndWait();
            const dst = std.mem.sliceAsBytes(trellis[start * words ..][0 .. chunk * words]);
            @memcpy(dst, self.output.contents()[0..dst.len]);
            start += chunk;
        }
    }
} else void;

const Encoder = union(enum) {
    cpu: CpuEncoder,
    metal: MetalEncoder,
    vulkan: vulkan.Encoder,

    fn init(a: Allocator, backend: Backend, capacity: usize, workers: usize) !Encoder {
        return switch (backend) {
            .cpu => .{ .cpu = .{ .trace = try a.alloc(u16, workers * trace_entries) } },
            .metal => if (has_metal) .{ .metal = try MetalEncoder.init(capacity) } else error.UnsupportedBackend,
            .vulkan => .{ .vulkan = try vulkan.Encoder.init(a, capacity) },
        };
    }

    fn deinit(self: *Encoder, a: Allocator) void {
        switch (self.*) {
            .cpu => |cpu| a.free(cpu.trace),
            .metal => |gpu| if (has_metal) gpu.deinit() else unreachable,
            .vulkan => |*gpu| gpu.deinit(a),
        }
    }

    const CpuBatch = struct {
        trace: []u16,
        samples: []const f32,
        rate: u32,
        trellis: []u16,

        fn run(self: CpuBatch, id: usize, start: usize, end: usize) void {
            const cpu: CpuEncoder = .{ .trace = self.trace[id * trace_entries ..][0..trace_entries] };
            const words = 8 * @as(usize, self.rate);
            for (start..end) |i| {
                cpu.encode(self.samples[i * tile_values ..][0..tile_values], self.rate, self.trellis[i * words ..][0..words]);
            }
        }
    };

    fn encode(self: *Encoder, samples: []const f32, rate_x2: u32, trellis: []u16, workers: *Workers) !void {
        switch (self.*) {
            .cpu => |cpu| workers.run(samples.len / tile_values, CpuBatch{ .trace = cpu.trace, .samples = samples, .rate = rate_x2, .trellis = trellis }, CpuBatch.run),
            .metal => |gpu| if (has_metal) try gpu.encode(samples, rate_x2, trellis) else unreachable,
            .vulkan => |*gpu| try gpu.encode(samples, rate_x2, trellis),
        }
    }
};

pub const MatrixOptions = struct {
    rate_x2: u32,
    backend: Backend = .cpu,
    seed: u64 = 42,
    apply_out_scales: bool = true,
    /// Total CPU workers including the caller. Zero selects the CPU count;
    /// larger values are capped at the CPU count and useful parallel work.
    threads: usize = 0,
    /// Optional contiguous [K,K] input Gram matrix. Must be finite,
    /// symmetric and positive semidefinite (small damping for singular Grams).
    hessian: ?[]const f32 = null,
};

pub const Matrix = struct {
    allocator: Allocator,
    k: usize,
    n: usize,
    rate_x2: u32,
    backend: Backend,
    /// Native EXL3 tensors: I16 [K/16,N/16,8*rate_x2], then three F16 vectors.
    /// `suh`/`svh` are independent signs. `out_scales` applies after inverse
    /// Hadamard, and is all ones when the scale refit is disabled.
    trellis: []u16,
    suh: []f16,
    svh: []f16,
    out_scales: []f16,
    sqnr_db: f64,

    pub fn deinit(self: *Matrix) void {
        self.allocator.free(self.trellis);
        self.allocator.free(self.suh);
        self.allocator.free(self.svh);
        self.allocator.free(self.out_scales);
        self.* = undefined;
    }
};

fn matrixSize(k: usize, n: usize) !usize {
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.InvalidMatrixShape;
    return std.math.mul(usize, k, n);
}

/// Encode contiguous [K,N] (input-major) weights, with positive axes divisible
/// by 128. With a Gram, the reduced-state search uses the same block-LDLQ
/// feedback as the Python EXL3 quantizer; it does not minimize the full Gram
/// objective globally. Metal accelerates the trellis search; basis changes,
/// LDLQ and per-channel FP16 scale refit use the same CPU workers as CPU encoding.
pub fn quantizeMatrix(a: Allocator, weights: []const f32, k: usize, n: usize, options: MatrixOptions) !Matrix {
    const words = try wordsPerTile(options.rate_x2);
    try validateBackend(options.backend);
    const len = try matrixSize(k, n);
    if (weights.len != len) return error.InvalidMatrixShape;
    for (weights) |weight| if (!std.math.isFinite(weight)) return error.NonFiniteInput;

    const suh = try a.alloc(f16, k);
    errdefer a.free(suh);
    const svh = try a.alloc(f16, n);
    errdefer a.free(svh);
    const out_scales = try a.alloc(f16, n);
    errdefer a.free(out_scales);
    const trellis = try a.alloc(u16, len / tile_values * words);
    errdefer a.free(trellis);
    var prng = std.Random.DefaultPrng.init(options.seed);
    for (suh) |*sign| sign.* = if (prng.random().boolean()) 1 else -1;
    for (svh) |*sign| sign.* = if (prng.random().boolean()) 1 else -1;

    const stripe_tiles = n / tile_edge;
    var workers: Workers = undefined;
    try workers.init(a, options.threads, stripe_tiles);
    defer workers.deinit(a);
    if (options.apply_out_scales) applyRowScales(weights, k, n, suh);
    const gram = if (options.hessian) |input| try Gram.init(a, input, suh, &workers) else null;
    defer if (gram) |g| g.deinit(a);
    const transformed = try a.dupe(f32, weights);
    defer a.free(transformed);
    if (options.apply_out_scales) {
        divideRowMagnitudes(transformed, k, n, suh);
        workers.run(stripe_tiles, Normalize{ .weights = transformed, .n = n }, Normalize.run);
    }
    signedBasis(transformed, n, suh, svh, false, &workers);
    for (transformed) |value| if (!std.math.isFinite(value)) return error.NonFiniteTransformedInput;

    const base = try a.alloc(f32, len);
    defer a.free(base);
    const total_tiles = len / tile_values;
    const non_ldlq_batch_tiles: usize = if (gram == null) @min(total_tiles, 16384) else stripe_tiles;
    const samples = try a.alloc(f32, non_ldlq_batch_tiles * tile_values);
    defer a.free(samples);
    var encoder = try Encoder.init(a, options.backend, non_ldlq_batch_tiles, workers.size());
    defer encoder.deinit(a);
    const feedback = if (gram != null) try a.alloc(f64, len) else null;
    defer if (feedback) |e| a.free(e);

    if (gram == null) {
        // Without LDLQ feedback, all row stripes are independent: batch up to 16K tiles
        // per GPU submission instead of submitting one synchronous command buffer per stripe!
        const row_stripes = k / tile_edge;
        const stripes_per_chunk = @max(@as(usize, 1), non_ldlq_batch_tiles / stripe_tiles);
        var s0: usize = 0;
        while (s0 < row_stripes) {
            const s1 = @min(row_stripes, s0 + stripes_per_chunk);
            const n_stripes = s1 - s0;
            const n_tiles = n_stripes * stripe_tiles;
            var invalid = std.atomic.Value(bool).init(false);
            for (0..n_stripes) |ds| {
                const start = (s0 + ds) * tile_edge;
                workers.run(stripe_tiles, Gather{
                    .transformed = transformed,
                    .n = n,
                    .start = start,
                    .feedback = null,
                    .lower = null,
                    .samples = samples[ds * stripe_tiles * tile_values ..][0 .. stripe_tiles * tile_values],
                    .invalid = &invalid,
                }, Gather.run);
            }
            if (invalid.load(.monotonic)) return error.NonFiniteTransformedInput;
            const chunk_words = trellis[s0 * stripe_tiles * words ..][0 .. n_tiles * words];
            try encoder.encode(samples[0 .. n_tiles * tile_values], options.rate_x2, chunk_words, &workers);
            for (0..n_stripes) |ds| {
                const start = (s0 + ds) * tile_edge;
                const stripe = start * n;
                const stripe_words = chunk_words[ds * stripe_tiles * words ..][0 .. stripe_tiles * words];
                workers.run(stripe_tiles, Decode{
                    .trellis = stripe_words,
                    .rate = options.rate_x2,
                    .output = base[stripe..],
                    .n = n,
                    .transformed = transformed[stripe..],
                    .feedback = null,
                }, Decode.run);
            }
            s0 = s1;
        }
    } else {
        var end = k;
        while (end > 0) {
            const start = end - tile_edge;
            const stripe = start * n;
            var invalid = std.atomic.Value(bool).init(false);
            workers.run(stripe_tiles, Gather{
                .transformed = transformed,
                .n = n,
                .start = start,
                .feedback = feedback,
                .lower = gram.?.lower,
                .samples = samples,
                .invalid = &invalid,
            }, Gather.run);
            if (invalid.load(.monotonic)) return error.NonFiniteTransformedInput;
            const stripe_words = trellis[(start / tile_edge) * stripe_tiles * words ..][0 .. stripe_tiles * words];
            try encoder.encode(samples, options.rate_x2, stripe_words, &workers);
            workers.run(stripe_tiles, Decode{
                .trellis = stripe_words,
                .rate = options.rate_x2,
                .output = base[stripe..],
                .n = n,
                .transformed = transformed[stripe..],
                .feedback = feedback.?[stripe..],
            }, Decode.run);
            end = start;
        }
    }
    signedBasis(base, n, suh, svh, true, &workers);
    if (options.apply_out_scales) {
        workers.run(stripe_tiles, FitScales{ .weights = weights, .base = base, .h = if (gram) |g| g.normalized else null, .scales = out_scales }, FitScales.run);
    } else @memset(out_scales, 1);
    // Preserve row-major reduction order, independently of worker count.
    var quality: Quality = .{};
    for (0..k) |r| {
        for (weights[r * n ..][0..n], base[r * n ..][0..n], out_scales) |w, q, scale| quality.add(w, q * @as(f32, scale));
    }
    return .{
        .allocator = a,
        .k = k,
        .n = n,
        .rate_x2 = options.rate_x2,
        .backend = options.backend,
        .trellis = trellis,
        .suh = suh,
        .svh = svh,
        .out_scales = out_scales,
        .sqnr_db = quality.db(),
    };
}

/// Decode a matrix back to contiguous [K,N] weights using its actual packed
/// tensor payload and FP16 metadata. This is a CPU reference, not a Metal QMM.
pub fn dequantizeMatrix(matrix: Matrix, output: []f32) !void {
    const len = try matrixSize(matrix.k, matrix.n);
    const words = try wordsPerTile(matrix.rate_x2);
    if (output.len != len or matrix.trellis.len != len / tile_values * words or
        matrix.suh.len != matrix.k or matrix.svh.len != matrix.n or matrix.out_scales.len != matrix.n)
        return error.InvalidMatrixShape;
    const tiles = matrix.n / tile_edge;
    const stripe_words = tiles * words;
    for (0..matrix.k / tile_edge) |row| {
        const decode: Decode = .{
            .trellis = matrix.trellis[row * stripe_words ..][0..stripe_words],
            .rate = matrix.rate_x2,
            .output = output[row * tile_edge * matrix.n ..],
            .n = matrix.n,
        };
        decode.run(0, 0, tiles);
    }
    var serial: Workers = .{};
    signedBasis(output, matrix.n, matrix.suh, matrix.svh, true, &serial);
    for (output, 0..) |*value, i| value.* *= matrix.out_scales[i % matrix.n];
}

fn ringIndex(r: usize, c: usize) usize {
    return (c % 8) * 32 + ((r % 8) / 2) * 8 + r % 2 + (r / 8) * 2 + (c / 8) * 4;
}

const ring_order: [tile_edge][tile_edge]usize = blk: {
    var map: [tile_edge][tile_edge]usize = undefined;
    for (0..tile_edge) |r| for (0..tile_edge) |c| {
        map[r][c] = ringIndex(r, c);
    };
    break :blk map;
};

const Gather = struct {
    transformed: []const f32,
    n: usize,
    start: usize,
    feedback: ?[]f64,
    lower: ?[]const f64,
    samples: []f32,
    invalid: *std.atomic.Value(bool),

    fn run(self: Gather, _: usize, first: usize, last: usize) void {
        if (self.lower) |lower| {
            // If Hrot=C*C^T, each block isolates ||C[:,block]^T E||².
            // Sweep backward using the errors of already-quantized rows.
            addFeedback(lower, self.feedback.?, self.transformed.len / self.n, self.n, self.start, self.start + tile_edge, first * tile_edge, last * tile_edge);
        }
        for (first..last) |tile| {
            const samples = self.samples[tile * tile_values ..][0..tile_values];
            for (&ring_order, 0..) |*row, r| {
                const idx = (self.start + r) * self.n + tile * tile_edge;
                const src = self.transformed[idx..][0..tile_edge];
                if (self.feedback) |feedback| {
                    for (src, feedback[idx..][0..tile_edge], row) |value, correction, dest| {
                        const target: f32 = @floatCast(@as(f64, value) + correction);
                        if (!std.math.isFinite(target)) {
                            self.invalid.store(true, .monotonic);
                            return;
                        }
                        samples[dest] = target;
                    }
                } else {
                    for (src, row) |target, dest| samples[dest] = target;
                }
            }
        }
    }
};

const Decode = struct {
    trellis: []const u16,
    rate: u32,
    output: []f32,
    n: usize,
    transformed: []const f32 = &.{},
    feedback: ?[]f64 = null,

    fn run(self: Decode, _: usize, first: usize, last: usize) void {
        const words = 8 * @as(usize, self.rate);
        for (first..last) |tile| {
            const states = unpack(self.trellis[tile * words ..][0..words], self.rate);
            for (&ring_order, 0..) |*row, r| {
                const idx = r * self.n + tile * tile_edge;
                const dst = self.output[idx..][0..tile_edge];
                for (dst, row) |*value, state| value.* = codebook[states[state]];
                if (self.feedback) |feedback| {
                    for (dst, self.transformed[idx..][0..tile_edge], feedback[idx..][0..tile_edge]) |value, target, *err| {
                        err.* = @as(f64, target) - value;
                    }
                }
            }
        }
    }
};

fn applyRowScales(weights: []const f32, k: usize, n: usize, suh: []f16) void {
    var total_sq: f64 = 0;
    var min_rms: f64 = std.math.inf(f64);
    var max_rms: f64 = 0;
    for (0..k) |r| {
        var row_sq: f64 = 0;
        for (weights[r * n ..][0..n]) |v| row_sq += @as(f64, v) * @as(f64, v);
        total_sq += row_sq;
        const rms = @sqrt(row_sq / @as(f64, @floatFromInt(n)));
        if (rms > 0) {
            min_rms = @min(min_rms, rms);
            max_rms = @max(max_rms, rms);
        }
    }
    const global_rms = @sqrt(total_sq / @as(f64, @floatFromInt(k * n)));
    if (global_rms == 0 or max_rms <= min_rms * 1.25) return;
    for (0..k) |r| {
        var row_sq: f64 = 0;
        for (weights[r * n ..][0..n]) |v| row_sq += @as(f64, v) * @as(f64, v);
        const rms = @sqrt(row_sq / @as(f64, @floatFromInt(n)));
        const rel = std.math.clamp(rms / global_rms, 0.125, 8.0);
        const sign: f32 = if (@as(f32, suh[r]) < 0) -1.0 else 1.0;
        suh[r] = @floatCast(sign * @as(f32, @floatCast(rel)));
    }
}

fn divideRowMagnitudes(values: []f32, k: usize, n: usize, suh: []const f16) void {
    for (0..k) |r| {
        const mag = @abs(@as(f32, suh[r]));
        if (mag == 1.0 or mag == 0.0) continue;
        const inv: f32 = 1.0 / mag;
        for (values[r * n ..][0..n]) |*v| v.* *= inv;
    }
}

const Normalize = struct {
    weights: []f32,
    n: usize,

    fn run(self: Normalize, _: usize, first: usize, last: usize) void {
        const k = self.weights.len / self.n;
        for (first..last) |tile| {
            const c = tile * tile_edge;
            var power: [tile_edge]f64 = @splat(0);
            for (0..k) |r| {
                for (&power, self.weights[r * self.n + c ..][0..tile_edge]) |*sum, value| {
                    sum.* += @as(f64, value) * @as(f64, value);
                }
            }
            var inverse: [tile_edge]f64 = undefined;
            for (&inverse, power) |*dst, sum| dst.* = if (sum == 0) 1 else @sqrt(@as(f64, @floatFromInt(k)) / sum);
            for (0..k) |r| {
                for (self.weights[r * self.n + c ..][0..tile_edge], inverse) |*value, scale| {
                    value.* = @floatCast(@as(f64, value.*) * scale);
                }
            }
        }
    }
};

const basis_edge = 128;

// Each 128x128 block is independent on both axes. Preserve butterfly and
// normalization order per element, but walk contiguous columns on either axis.
fn BasisBlock(comptime T: type) type {
    return struct {
        values: []T,
        stride: usize,
        const Block = @This();
        const norm: T = 0.08838834764831844;

        fn row(self: Block, r: usize) *[basis_edge]T {
            return self.values[r * self.stride ..][0..basis_edge];
        }

        fn rows(self: Block) void {
            for (0..basis_edge) |r| {
                const values = self.row(r);
                inline for (0..7) |stage| {
                    const half = 1 << stage;
                    var group: usize = 0;
                    while (group < basis_edge) : (group += 2 * half) {
                        butterfly(T, values[group..][0..half], values[group + half ..][0..half]);
                    }
                }
                for (values) |*value| value.* *= norm;
            }
        }

        fn columns(self: Block) void {
            var half: usize = 1;
            while (half < basis_edge) : (half *= 2) {
                var group: usize = 0;
                while (group < basis_edge) : (group += 2 * half) {
                    for (group..group + half) |r| butterfly(T, self.row(r), self.row(r + half));
                }
            }
            for (0..basis_edge) |r| for (self.row(r)) |*value| {
                value.* *= norm;
            };
        }
    };
}

inline fn butterfly(comptime T: type, left: []T, right: []T) void {
    for (left, right) |*x, *y| {
        const a = x.*;
        const b = y.*;
        x.* = a + b;
        y.* = a - b;
    }
}

const Basis = struct {
    values: []f32,
    n: usize,
    suh: []const f16,
    svh: []const f16,
    inverse: bool,

    fn run(self: Basis, _: usize, first: usize, last: usize) void {
        const blocks = self.n / basis_edge;
        for (first..last) |tile| {
            const r = (tile / blocks) * basis_edge;
            const c = (tile % blocks) * basis_edge;
            const block: BasisBlock(f32) = .{ .values = self.values[r * self.n + c ..], .stride = self.n };
            const signs_r = self.suh[r..][0..basis_edge];
            const signs_c = self.svh[c..][0..basis_edge];
            if (self.inverse) {
                block.rows();
                block.columns();
                for (signs_r, 0..) |sign_r, i| {
                    for (block.row(i), signs_c) |*x, sign_c| x.* *= @as(f32, sign_r) * @as(f32, sign_c);
                }
            } else {
                for (signs_r, 0..) |sign_r, i| {
                    const s: f32 = if (@as(f32, sign_r) < 0) -1.0 else 1.0;
                    for (block.row(i)) |*x| x.* *= s;
                }
                block.columns();
                for (0..basis_edge) |i| {
                    for (block.row(i), signs_c) |*x, sign| x.* *= sign;
                }
                block.rows();
            }
        }
    }
};

fn signedBasis(values: []f32, n: usize, suh: []const f16, svh: []const f16, inverse: bool, workers: *Workers) void {
    workers.run(values.len / (basis_edge * basis_edge), Basis{ .values = values, .n = n, .suh = suh, .svh = svh, .inverse = inverse }, Basis.run);
}

const Gram = struct {
    normalized: []f64,
    lower: []f64,

    fn init(a: Allocator, raw: []const f32, signs: []const f16, workers: *Workers) !?Gram {
        const k = signs.len;
        if (raw.len != try std.math.mul(usize, k, k)) return error.InvalidHessianShape;
        var peak: f64 = 0;
        for (raw) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteHessian;
            peak = @max(peak, @abs(@as(f64, v)));
        }
        // H=c*I (including zero) has no feedback and changes no scale refit.
        var identity = raw[0] >= 0;
        for (raw, 0..) |v, i| if (v != (if (i / k == i % k) raw[0] else 0)) {
            identity = false;
            break;
        };
        if (identity) return null;
        const norm = try a.alloc(f64, raw.len);
        errdefer a.free(norm);
        var asymmetric = std.atomic.Value(bool).init(false);
        workers.run(k, Symmetrize{ .raw = raw, .norm = norm, .k = k, .peak = peak, .invalid = &asymmetric }, Symmetrize.run);
        if (asymmetric.load(.monotonic)) return error.NonSymmetricHessian;
        const rotated = try a.alloc(f64, raw.len);
        defer a.free(rotated);
        workers.run(raw.len / (basis_edge * basis_edge), Rotate{ .norm = norm, .rotated = rotated, .signs = signs }, Rotate.run);
        const lower = try a.alloc(f64, raw.len);
        errdefer a.free(lower);
        if (!cholesky.factor(rotated, k, 0, lower, workers) and !cholesky.factor(rotated, k, 1e-7, lower, workers)) return error.IndefiniteHessian;
        return .{ .normalized = norm, .lower = lower };
    }

    fn deinit(self: Gram, a: Allocator) void {
        a.free(self.normalized);
        a.free(self.lower);
    }
};

const Symmetrize = struct {
    raw: []const f32,
    norm: []f64,
    k: usize,
    peak: f64,
    invalid: *std.atomic.Value(bool),

    fn run(self: Symmetrize, _: usize, first: usize, last: usize) void {
        for (first..last) |r| {
            for (0..r + 1) |c| {
                const x = @as(f64, self.raw[r * self.k + c]) / self.peak;
                const y = @as(f64, self.raw[c * self.k + r]) / self.peak;
                if (@abs(x - y) > 1e-9 + 1e-6 * @max(@abs(x), @abs(y))) {
                    self.invalid.store(true, .monotonic);
                    return;
                }
                const value = (x + y) * 0.5;
                self.norm[r * self.k + c] = value;
                self.norm[c * self.k + r] = value;
            }
        }
    }
};

const Rotate = struct {
    norm: []const f64,
    rotated: []f64,
    signs: []const f16,

    fn run(self: Rotate, _: usize, first: usize, last: usize) void {
        const k = self.signs.len;
        const blocks = k / basis_edge;
        for (first..last) |tile| {
            const r = (tile / blocks) * basis_edge;
            const c = (tile % blocks) * basis_edge;
            const block: BasisBlock(f64) = .{ .values = self.rotated[r * k + c ..], .stride = k };
            for (self.signs[r..][0..basis_edge], 0..) |sign_r, i| {
                for (block.row(i), self.norm[(r + i) * k + c ..][0..basis_edge], self.signs[c..][0..basis_edge]) |*dst, src, sign_c| {
                    dst.* = src * @as(f64, sign_r) * @as(f64, sign_c);
                }
            }
            block.rows();
            block.columns();
        }
    }
};

fn addFeedback(lower: []const f64, feedback: []f64, k: usize, n: usize, start: usize, end: usize, first: usize, last: usize) void {
    @setFloatMode(.strict);
    const width = last - first;
    for (start..end) |r| @memset(feedback[r * n + first ..][0..width], 0);
    // Reuse each row of residuals for all 16 output rows. Each sum still
    // receives products in ascending j order before the triangular solve.
    for (end..k) |j| {
        const src = feedback[j * n + first ..][0..width];
        for (start..end) |r| {
            const value = lower[j * k + r];
            for (feedback[r * n + first ..][0..width], src) |*x, err| x.* += value * err;
        }
    }
    var r = end;
    while (r > start) {
        r -= 1;
        const dst = feedback[r * n + first ..][0..width];
        for (r + 1..end) |j| {
            const value = lower[j * k + r];
            for (dst, feedback[j * n + first ..][0..width]) |*x, correction| x.* -= value * correction;
        }
        const denom = lower[r * k + r];
        for (dst) |*x| x.* /= denom;
    }
}

const FitScales = struct {
    weights: []const f32,
    base: []const f32,
    h: ?[]const f64,
    scales: []f16,
    const columns = tile_edge / 2;
    const V = @Vector(columns, f64);

    fn load(values: []const f32, offset: usize) V {
        const chunk: @Vector(columns, f32) = values[offset..][0..columns].*;
        return @floatCast(chunk);
    }

    fn run(self: FitScales, _: usize, first: usize, last: usize) void {
        @setFloatMode(.strict);
        const n = self.scales.len;
        const k = self.weights.len / n;
        var c = first * tile_edge;
        while (c < last * tile_edge) : (c += columns) {
            var dot: V = @splat(0);
            var norm: V = @splat(0);
            if (self.h) |gram| {
                // SIMD lanes are independent output channels. Batch several
                // Gram rows to reuse each V of base values, without changing
                // addition order for either inner or outer dot products.
                const rows = 4;
                var r: usize = 0;
                while (r < k) : (r += rows) {
                    var weighted: [rows]V = @splat(@splat(0));
                    for (0..k) |j| {
                        const q = load(self.base, j * n + c);
                        inline for (&weighted, 0..) |*sum, i| {
                            const h: V = @splat(gram[(r + i) * k + j]);
                            sum.* += h * q;
                        }
                    }
                    inline for (weighted, 0..) |q, i| {
                        const idx = (r + i) * n + c;
                        dot += load(self.weights, idx) * q;
                        norm += load(self.base, idx) * q;
                    }
                }
            }
            const fallback = norm <= @as(V, @splat(0));
            if (@reduce(.Or, fallback)) {
                // Calibration does not constrain a column in its nullspace.
                var plain_dot: V = @splat(0);
                var plain_norm: V = @splat(0);
                for (0..k) |r| {
                    const q = load(self.base, r * n + c);
                    plain_dot += load(self.weights, r * n + c) * q;
                    plain_norm += q * q;
                }
                dot = @select(f64, fallback, plain_dot, dot);
                norm = @select(f64, fallback, plain_norm, norm);
            }
            for (self.scales[c..][0..columns], @as([columns]f64, dot), @as([columns]f64, norm)) |*scale, d, p| {
                scale.* = if (p > 0) @floatCast(std.math.clamp(d / p, -65504, 65504)) else 0;
            }
        }
    }
};

test "tile file format, shape, rate and backend errors" {
    const a = std.testing.allocator;
    var input: [1024]u8 = @splat(0);
    std.mem.writeInt(u32, input[0..4], @bitCast(@as(f32, 0.75)), .little);
    std.mem.writeInt(u32, input[4..8], @bitCast(@as(f32, -1.5)), .little);
    const targets = try readTileTargets(a, &input);
    defer a.free(targets);
    try std.testing.expectEqualSlices(f32, &.{ 0.75, -1.5, 0 }, targets[0..3]);
    try std.testing.expectError(error.InvalidTileShape, readTileTargets(a, input[1..]));
    std.mem.writeInt(u32, input[0..4], @bitCast(std.math.nan(f32)), .little);
    try std.testing.expectError(error.NonFiniteInput, readTileTargets(a, &input));
    if (!vulkan.enabled) try std.testing.expectError(error.UnsupportedBackend, quantizeTiles(a, targets, 5, .vulkan));
    if (!has_metal) try std.testing.expectError(error.UnsupportedBackend, quantizeTiles(a, targets, 5, .metal));
    for ([_]u32{ 0, 1, 9, 11, 13, 14, 16, std.math.maxInt(u32) }) |rate|
        try std.testing.expectError(error.UnsupportedRate, quantizeTiles(a, targets, rate, .cpu));
    try std.testing.expectError(error.InvalidTileShape, quantizeTiles(a, targets[1..], 5, .cpu));
    try std.testing.expectError(error.InvalidTileShape, quantizeTiles(a, &.{}, 5, .cpu));
    targets[0] = -std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteInput, quantizeTiles(a, targets, 5, .cpu));
    // Hand-built payload: format test is independent of trellis search.
    var words: [40]u16 = @splat(0);
    words[0] = 0x5678;
    words[1] = 0x1234;
    var artifact: std.Io.Writer.Allocating = .init(a);
    defer artifact.deinit();
    try writeTiles(&artifact.writer, .{ .allocator = a, .rate_x2 = 5, .backend = .cpu, .tile_count = 1, .trellis = &words, .sqnr_db = 1 });
    const bytes = artifact.written();
    try std.testing.expectEqual(@as(usize, 112), bytes.len);
    try std.testing.expectEqualSlices(u8, "ZEXL3T01\x05\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00", bytes[0..24]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0x78, 0x56, 0x34, 0x12 }, bytes[24..36]);
}

// Deliberately independent window extraction: derive each position from the
// circular bitstream's logical MSB bit index, not the decoder's shift register.
fn independentState(words: []const u16, rate_x2: u32, i: usize) u16 {
    const bit_count = words.len * 16;
    const end = bit_count + (i + 1) * rate_x2 / 2;
    var state: u16 = 0;
    for (end - 16..end) |b| {
        const bit = b % bit_count;
        const halfword = (bit / 16) ^ 1;
        state = (state << 1) | ((words[halfword] >> @as(u4, @intCast(15 - bit % 16))) & 1);
    }
    return state;
}

fn testSamples(samples: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (samples) |*value| value.* = prng.random().floatNorm(f32);
}

test "CPU trellis SQNR and independent circular decode at every encoder rate" {
    const a = std.testing.allocator;
    var samples: [4 * tile_values]f32 = undefined;
    testSamples(&samples, 71);
    const floors = [_]f64{ 4.4, 7.0, 9.5, 11.8, 14.2, 15, 17, 18, 19 };
    for (supported_rates_x2, floors) |rate, floor| {
        var result = try quantizeTiles(a, &samples, rate, .cpu);
        defer result.deinit();
        const words = try wordsPerTile(rate);
        try std.testing.expectEqual(4 * words, result.trellis.len);
        var decoded: [samples.len]f32 = undefined;
        try dequantizeTiles(result.trellis, rate, &decoded);
        var quality: Quality = .{};
        for (0..4) |tile| {
            for (0..tile_values) |i| {
                const pos = tile * tile_values + i;
                const state = independentState(result.trellis[tile * words ..][0..words], rate, i);
                try std.testing.expectEqual(mul1(state), decoded[pos]);
                quality.add(samples[pos], decoded[pos]);
            }
        }
        try std.testing.expectEqual(result.sqnr_db, quality.db());
        if (result.sqnr_db < floor) std.debug.print(" rate_x2={d}: {d:.3} < {d:.3} dB\n", .{ rate, result.sqnr_db, floor });
        try std.testing.expect(result.sqnr_db >= floor);
    }
}

test "Metal trellis matches CPU across rates, chunks and overflow costs" {
    if (!has_metal) return error.SkipZigTest;
    const a = std.testing.allocator;
    var samples: [17 * tile_values]f32 = undefined;
    testSamples(&samples, 944);
    // Force +INF on each transition in the last tile while input stays finite.
    @memset(samples[16 * tile_values ..], std.math.floatMax(f32));
    var serial: Workers = .{};
    var cpu = try Encoder.init(a, .cpu, 17, serial.size());
    defer cpu.deinit(a);
    var gpu = try Encoder.init(a, .metal, 17, serial.size());
    defer gpu.deinit(a);
    gpu.metal.trace_tiles = 16; // Force two dispatches within a single submission.
    var cpu_words: [17 * 96]u16 = undefined;
    var gpu_words: [17 * 96]u16 = undefined;
    for (supported_rates_x2) |rate| {
        const width = try wordsPerTile(rate);
        const count: usize = if (rate == 5) 17 else 2;
        const batch = if (count == 2) samples[15 * tile_values ..] else &samples;
        try cpu.encode(batch, rate, cpu_words[0 .. count * width], &serial);
        try gpu.encode(batch, rate, gpu_words[0 .. count * width], &serial);
        try std.testing.expectEqualSlices(u16, cpu_words[0 .. count * width], gpu_words[0 .. count * width]);
    }
}

test "matrix payload round trip, scale refit, identity Gram and LDLQ" {
    const a = std.testing.allocator;
    const k = 128;
    const n = 128;
    const weights = try a.alloc(f32, k * n);
    defer a.free(weights);
    testSamples(weights, 74);
    for (0..k) |r| {
        for (0..n) |c| weights[r * n + c] *= @as(f32, @floatFromInt(c)) / 64;
    }
    var scaled = try quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4 });
    defer scaled.deinit();
    try std.testing.expectEqual(@as(f16, 0), scaled.out_scales[0]);
    try std.testing.expect(scaled.sqnr_db > 9.5);
    const decoded = try a.alloc(f32, weights.len);
    defer a.free(decoded);
    try dequantizeMatrix(scaled, decoded);
    var quality: Quality = .{};
    for (weights, decoded) |w, q| quality.add(w, q);
    try std.testing.expectEqual(scaled.sqnr_db, quality.db());

    const gram = try a.alloc(f32, k * k);
    defer a.free(gram);
    @memset(gram, 0);
    for (0..k) |r| gram[r * k + r] = 7;
    var identity = try quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .hessian = gram });
    defer identity.deinit();
    try std.testing.expectEqualSlices(u16, scaled.trellis, identity.trellis);
    try std.testing.expectEqualSlices(f16, scaled.out_scales, identity.out_scales);
    try std.testing.expectError(error.InvalidHessianShape, quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .hessian = gram[1..] }));
    gram[1] = 7;
    try std.testing.expectError(error.NonSymmetricHessian, quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .hessian = gram }));
    gram[1] = 0;
    gram[0] = -7;
    try std.testing.expectError(error.IndefiniteHessian, quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .hessian = gram }));
    gram[0] = std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteHessian, quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .hessian = gram }));
    // An exactly singular rank-one Gram is legal: the damped factor must be
    // finite, with a nonzero diagonal so the feedback solve stays defined.
    @memset(gram, 1);
    var serial: Workers = .{};
    const singular = (try Gram.init(a, gram, scaled.suh, &serial)).?;
    defer singular.deinit(a);
    for (0..k) |r| try std.testing.expect(singular.lower[r * k + r] > 0);

    const features = 20;
    var x: [k * features]f32 = undefined;
    testSamples(&x, 49);
    for (0..k) |r| {
        for (0..k) |c| {
            var dot: f32 = if (r == c) 0.0625 else 0;
            for (0..features) |i| dot += x[r * features + i] * x[c * features + i] / features;
            gram[r * k + c] = dot;
        }
    }
    var raw = try quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .apply_out_scales = false });
    defer raw.deinit();
    var calibrated = try quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .apply_out_scales = false, .hessian = gram });
    defer calibrated.deinit();
    var losses: [2]f64 = @splat(0);
    for ([_]Matrix{ raw, calibrated }, &losses) |matrix, *loss| {
        try dequantizeMatrix(matrix, decoded);
        for (matrix.out_scales) |s| try std.testing.expectEqual(@as(f16, 1), s);
        for (0..features) |i| {
            for (0..n) |c| {
                var dot: f64 = 0;
                for (0..k) |r| dot += (@as(f64, weights[r * n + c]) - decoded[r * n + c]) * x[r * features + i];
                loss.* += dot * dot / features;
            }
        }
        for (weights, decoded) |w, q| {
            const delta = @as(f64, w) - q;
            loss.* += 0.0625 * delta * delta;
        }
    }
    try std.testing.expect(losses[1] < 0.81 * losses[0]);

    var fitted = try quantizeMatrix(a, weights, k, n, .{ .rate_x2 = 4, .hessian = gram });
    defer fitted.deinit();
    var ones: [n]f16 = @splat(1);
    var unscaled = fitted;
    unscaled.out_scales = &ones;
    try dequantizeMatrix(unscaled, decoded);
    try std.testing.expectEqual(@as(f16, 0), fitted.out_scales[0]);
    // Independently refit using calibration feature projections rather than
    // multiplying by the Gram. The emitted scale must round to binary16.
    for ([_]usize{ 1, 23, 71, 127 }) |c| {
        var dot: f64 = 0;
        var power: f64 = 0;
        for (0..features) |i| {
            var ref_proj: f64 = 0;
            var base_proj: f64 = 0;
            for (0..k) |r| {
                ref_proj += @as(f64, weights[r * n + c]) * x[r * features + i];
                base_proj += @as(f64, decoded[r * n + c]) * x[r * features + i];
            }
            dot += ref_proj * base_proj / features;
            power += base_proj * base_proj / features;
        }
        for (0..k) |r| {
            const q: f64 = decoded[r * n + c];
            dot += 0.0625 * @as(f64, weights[r * n + c]) * q;
            power += 0.0625 * q * q;
        }
        try std.testing.expectEqual(@as(f16, @floatCast(dot / power)), fitted.out_scales[c]);
    }
}

test "matrix output is bit-exact across CPU worker counts with and without LDLQ" {
    const a = std.testing.allocator;
    const k = 128;
    const n = 256;
    const weights = try a.alloc(f32, k * n);
    defer a.free(weights);
    testSamples(weights, 112);
    const gram = try a.alloc(f32, k * k);
    defer a.free(gram);
    for (0..k) |r| for (0..k) |c| {
        gram[r * k + c] = if (r == c) 2 else 1;
    };
    for ([_]Backend{ .cpu, .metal }) |backend| {
        if (backend == .metal and !has_metal) continue;
        for ([_]?[]const f32{ null, gram }) |hessian| {
            var options: MatrixOptions = .{ .rate_x2 = 2, .backend = backend, .threads = 1, .hessian = hessian };
            var serial = try quantizeMatrix(a, weights, k, n, options);
            defer serial.deinit();
            options.threads = 3;
            var parallel = try quantizeMatrix(a, weights, k, n, options);
            defer parallel.deinit();
            try std.testing.expectEqualSlices(u16, serial.trellis, parallel.trellis);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(serial.suh), std.mem.sliceAsBytes(parallel.suh));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(serial.svh), std.mem.sliceAsBytes(parallel.svh));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(serial.out_scales), std.mem.sliceAsBytes(parallel.out_scales));
            try std.testing.expectEqual(@as(u64, @bitCast(serial.sqnr_db)), @as(u64, @bitCast(parallel.sqnr_db)));
        }
    }
}

test "native Metal projection round trips every encoder rate without repacking" {
    if (!has_metal) return error.SkipZigTest;
    const abi = @import("exl3.zig");
    const a = std.testing.allocator;
    const k = 128;
    const n = 256;
    const weights = try a.alloc(f32, k * n);
    defer a.free(weights);
    testSamples(weights, 83);
    const decoded = try a.alloc(f32, weights.len);
    defer a.free(decoded);

    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const library = try device.compileLibrary(@embedFile("shaders/exl3.metal"));
    defer library.deinit();
    const pipe = try library.pipeline(device, "exl3_project_group");
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();
    const x = try device.newBuffer(k * k * 2);
    defer x.deinit();
    const y = try device.newBuffer(k * n * 2);
    defer y.deinit();
    // Project every BF16 basis vector so the shader independently decodes all
    // cells of the packed artifact, including every ring seam and Had block.
    const activation = std.mem.bytesAsSlice(u16, x.contents());
    @memset(activation, 0);
    for (0..k) |r| activation[r * k + r] = 0x3f80;
    for (supported_rates_x2) |rate| {
        var matrix = try quantizeMatrix(a, weights, k, n, .{ .rate_x2 = rate, .backend = .metal });
        defer matrix.deinit();
        try dequantizeMatrix(matrix, decoded);
        const weight_bytes = @sizeOf(u16) * (matrix.trellis.len + k + n + n);
        const tensors = try device.newBuffer(weight_bytes);
        defer tensors.deinit();
        const offsets = abi.Matrix{
            .trellis = 0,
            .suh = @intCast(matrix.trellis.len * 2),
            .svh = @intCast((matrix.trellis.len + k) * 2),
            .scale = @intCast((matrix.trellis.len + k + n) * 2),
            .rate_x2 = matrix.rate_x2,
        };
        @memcpy(tensors.contents()[0..offsets.suh], std.mem.sliceAsBytes(matrix.trellis));
        @memcpy(tensors.contents()[offsets.suh..offsets.svh], std.mem.sliceAsBytes(matrix.suh));
        @memcpy(tensors.contents()[offsets.svh..offsets.scale], std.mem.sliceAsBytes(matrix.svh));
        @memcpy(tensors.contents()[offsets.scale..], std.mem.sliceAsBytes(matrix.out_scales));
        const params: abi.ProjectionGroup = .{
            .rows = k,
            .count = 1,
            .input_width = k,
            .output_width = n,
            .projections = @splat(.{ .k = k, .n = n, .matrix = offsets }),
        };
        const cmd = try queue.commandBuffer();
        const enc = try cmd.encoder();
        enc.setPipeline(pipe);
        enc.setBuffer(0, x.binding());
        enc.setBuffer(1, tensors.binding());
        enc.setBytes(2, std.mem.asBytes(&params));
        enc.setBuffer(3, y.binding());
        enc.dispatchGroups(.{ .width = n / 128, .height = k / 2 }, .{ .width = 256 });
        enc.end();
        _ = try cmd.submitAndWait();
        var quality: Quality = .{};
        for (std.mem.bytesAsSlice(u16, y.contents()), decoded, weights) |bits, expected, original| {
            const actual: f32 = @bitCast(@as(u32, bits) << 16);
            // Difference is dominated by final rounding to BF16.
            try std.testing.expectApproxEqAbs(expected, actual, @max(@abs(expected) * 0.004, 1e-5));
            quality.add(original, actual);
        }
        // BF16 rounding has a proportionally larger effect on SQNR at 6 bpw.
        try std.testing.expectApproxEqAbs(matrix.sqnr_db, quality.db(), 0.05);
    }
}
