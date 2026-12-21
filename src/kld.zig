//! Exact full-vocabulary Perplexity and KL-Divergence evaluation (`zord-engine eval-kld`).
//!
//! Reads a token stream (`--tokens FILE.u32` or `--text FILE.txt`), evaluates
//! non-overlapping (or strided) chunks of `--chunk-size` tokens (default 512),
//! and computes FP64-accumulated PPL and optional exact KLD/ΔPPL against a
//! `ZKL1` reference logits file (typically produced from the BF16 base model).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;
const Backend = @import("inference_backend.zig").Backend;
const BackendOptions = @import("inference_backend.zig").Options;
const Device = @import("inference_backend.zig").Device;

pub const usage =
    \\  zord-engine eval-kld --model DIR [--hple FILE] [--tokenizer DIR] [--backend auto|metal|vulkan]
    \\                       [--lm-head-bits 16|8|6] [--kv-bits 16|8|4]
    \\                       (--tokens FILE.u32 | --text FILE.txt)
    \\                       [--chunk-size 512] [--chunks N] [--stride N]
    \\                       [--ref-logits FILE.zkl] [--dump-logits FILE.zkl [--dump-dtype f16|f32]]
    \\                       [--json FILE.json]
    \\
;

pub const zkl_magic = [4]u8{ 'Z', 'K', 'L', '1' };
pub const zkl_version: u32 = 1;

pub const DType = enum(u32) {
    f16 = 1,
    f32 = 2,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f16 => 2,
            .f32 => 4,
        };
    }
};

pub const Header = struct {
    vocab_size: u32,
    chunk_size: u32,
    num_chunks: u32,
    dtype: DType,
    stride_pos: u32,

    pub fn encode(self: Header) [32]u8 {
        var buf: [32]u8 = @splat(0);
        @memcpy(buf[0..4], &zkl_magic);
        std.mem.writeInt(u32, buf[4..8], zkl_version, .little);
        std.mem.writeInt(u32, buf[8..12], self.vocab_size, .little);
        std.mem.writeInt(u32, buf[12..16], self.chunk_size, .little);
        std.mem.writeInt(u32, buf[16..20], self.num_chunks, .little);
        std.mem.writeInt(u32, buf[20..24], @intFromEnum(self.dtype), .little);
        std.mem.writeInt(u32, buf[24..28], self.stride_pos, .little);
        std.mem.writeInt(u32, buf[28..32], 0, .little);
        return buf;
    }

    pub fn decode(buf: [32]u8) !Header {
        if (!std.mem.eql(u8, buf[0..4], &zkl_magic)) return error.InvalidReferenceLogits;
        const ver = std.mem.readInt(u32, buf[4..8], .little);
        if (ver != zkl_version) return error.UnsupportedReferenceVersion;
        const dtype_raw = std.mem.readInt(u32, buf[20..24], .little);
        const dtype: DType = switch (dtype_raw) {
            1 => .f16,
            2 => .f32,
            else => return error.InvalidReferenceLogits,
        };
        const vocab_size = std.mem.readInt(u32, buf[8..12], .little);
        const chunk_size = std.mem.readInt(u32, buf[12..16], .little);
        const num_chunks = std.mem.readInt(u32, buf[16..20], .little);
        const stride_pos = std.mem.readInt(u32, buf[24..28], .little);
        if (vocab_size == 0 or chunk_size < 2 or num_chunks == 0 or stride_pos != chunk_size - 1)
            return error.InvalidReferenceLogits;
        return .{
            .vocab_size = vocab_size,
            .chunk_size = chunk_size,
            .num_chunks = num_chunks,
            .dtype = dtype,
            .stride_pos = stride_pos,
        };
    }
};

pub const RowMetrics = struct {
    nll_q: f64,
    nll_p: f64 = 0,
    kld: f64 = 0,
    top1_match: bool = false,
    top5_match: bool = false,
};

pub const Summary = struct {
    chunks: usize,
    chunk_size: usize,
    positions: usize,
    ppl: f64,
    nll: f64,
    has_ref: bool = false,
    ref_ppl: f64 = 0,
    delta_ppl: f64 = 0,
    delta_ppl_pct: f64 = 0,
    mean_kld: f64 = 0,
    std_kld: f64 = 0,
    se_kld: f64 = 0,
    p50_kld: f64 = 0,
    p95_kld: f64 = 0,
    p99_kld: f64 = 0,
    max_kld: f64 = 0,
    top1_match_pct: f64 = 0,
    top5_match_pct: f64 = 0,
    elapsed_s: f64 = 0,
    tok_per_s: f64 = 0,
};

const LogSoftmaxStats = struct {
    max_val: f32,
    lse: f64,
    argmax: u32,
};

fn computeLogSoftmaxStats(logits: []const f32, mask_like: ?[]const f32) LogSoftmaxStats {
    var max_val: f32 = -std.math.inf(f32);
    var argmax: u32 = 0;
    for (logits, 0..) |v, i| {
        if (mask_like) |m| if (!std.math.isFinite(m[i])) continue;
        if (!std.math.isFinite(v)) continue;
        if (v > max_val) {
            max_val = v;
            argmax = @intCast(i);
        }
    }
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        if (mask_like) |m| if (!std.math.isFinite(m[i])) continue;
        if (!std.math.isFinite(v)) continue;
        sum += @exp(@as(f64, v - max_val));
    }
    return .{
        .max_val = max_val,
        .lse = @as(f64, max_val) + @log(sum),
        .argmax = argmax,
    };
}

/// Evaluate exact NLL (and exact full-vocab KLD + top-1/top-5 agreement if
/// `ref_logits` is provided) for a single next-token prediction position.
pub fn scorePosition(q_logits: []const f32, ref_logits: ?[]const f32, target: u32) RowMetrics {
    const qs = computeLogSoftmaxStats(q_logits, null);
    const nll_q = qs.lse - @as(f64, q_logits[target]);

    if (ref_logits) |p_logits| {
        const ps = computeLogSoftmaxStats(p_logits, q_logits);
        const nll_p = ps.lse - @as(f64, p_logits[target]);

        var kld: f64 = 0.0;
        for (p_logits, q_logits) |pv, qv| {
            if (!std.math.isFinite(pv) or !std.math.isFinite(qv)) continue;
            const log_p = @as(f64, pv) - ps.lse;
            const p = @exp(log_p);
            if (p > 0.0) {
                const log_q = @as(f64, qv) - qs.lse;
                kld += p * (log_p - log_q);
            }
        }
        if (kld < 0.0 and kld > -1e-6) kld = 0.0;

        // Top-5 check: true if argmax(p) is among the top 5 logits of q.
        const ref_top = ps.argmax;
        const q_at_ref = q_logits[ref_top];
        var higher: usize = 0;
        for (q_logits) |qv| {
            if (qv > q_at_ref) {
                higher += 1;
                if (higher >= 5) break;
            }
        }
        return .{
            .nll_q = nll_q,
            .nll_p = nll_p,
            .kld = kld,
            .top1_match = (ps.argmax == qs.argmax),
            .top5_match = (higher < 5),
        };
    }
    return .{ .nll_q = nll_q };
}

pub fn decodeRowF16(src_bytes: []const u8, dst: []f32) void {
    std.debug.assert(src_bytes.len == dst.len * 2);
    for (dst, 0..) |*out, i| {
        const bits = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        out.* = @floatCast(@as(f16, @bitCast(bits)));
    }
}

pub fn decodeRowF32(src_bytes: []const u8, dst: []f32) void {
    std.debug.assert(src_bytes.len == dst.len * 4);
    for (dst, 0..) |*out, i| {
        const bits = std.mem.readInt(u32, src_bytes[i * 4 ..][0..4], .little);
        out.* = @bitCast(bits);
    }
}

/// Center logits by subtracting max(logits) before f16/f32 serialization so
/// f16 never overflows while preserving exact softmax probabilities.
pub fn encodeRowCentered(logits: []const f32, dtype: DType, dst_bytes: []u8) void {
    var max_val: f32 = -std.math.inf(f32);
    for (logits) |v| if (v > max_val) {
        max_val = v;
    };
    switch (dtype) {
        .f16 => {
            std.debug.assert(dst_bytes.len == logits.len * 2);
            for (logits, 0..) |v, i| {
                const shifted = std.math.clamp(v - max_val, -65504.0, 0.0);
                const half: f16 = @floatCast(shifted);
                std.mem.writeInt(u16, dst_bytes[i * 2 ..][0..2], @bitCast(half), .little);
            }
        },
        .f32 => {
            std.debug.assert(dst_bytes.len == logits.len * 4);
            for (logits, 0..) |v, i| {
                const shifted = v - max_val;
                std.mem.writeInt(u32, dst_bytes[i * 4 ..][0..4], @bitCast(shifted), .little);
            }
        },
    }
}

const Options = struct {
    model: ?[]const u8 = null,
    hple: ?[]const u8 = null,
    tokenizer: ?[]const u8 = null,
    backend: Device = .auto,
    synthetic: bool = false,
    synthetic_deepseek: bool = false,
    lm_head_bits: u8 = 16,
    kv_bits: u8 = 16,
    tokens_path: ?[]const u8 = null,
    text_path: ?[]const u8 = null,
    chunk_size: usize = 512,
    chunks: usize = 0,
    stride: usize = 0,
    ref_logits_path: ?[]const u8 = null,
    dump_logits_path: ?[]const u8 = null,
    dump_dtype: DType = .f16,
    json_path: ?[]const u8 = null,

    fn parse(args: []const [:0]const u8) !Options {
        var opt: Options = .{};
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (std.mem.eql(u8, arg, "--synthetic")) {
                opt.synthetic = true;
                continue;
            }
            if (std.mem.eql(u8, arg, "--synthetic-deepseek")) {
                opt.synthetic_deepseek = true;
                continue;
            }
            if (i + 1 >= args.len) return error.InvalidArguments;
            const val = args[i + 1];
            i += 1;
            if (std.mem.eql(u8, arg, "--model")) {
                opt.model = val;
            } else if (std.mem.eql(u8, arg, "--hple")) {
                opt.hple = val;
            } else if (std.mem.eql(u8, arg, "--tokenizer")) {
                opt.tokenizer = val;
            } else if (std.mem.eql(u8, arg, "--backend")) {
                opt.backend = std.meta.stringToEnum(Device, val) orelse return error.InvalidArguments;
            } else if (std.mem.eql(u8, arg, "--lm-head-bits")) {
                const b = std.fmt.parseInt(u8, val, 10) catch return error.InvalidArguments;
                if (b != 16 and b != 8 and b != 6) return error.InvalidArguments;
                opt.lm_head_bits = b;
            } else if (std.mem.eql(u8, arg, "--kv-bits")) {
                const b = std.fmt.parseInt(u8, val, 10) catch return error.InvalidArguments;
                if (b != 16 and b != 8 and b != 4) return error.InvalidArguments;
                opt.kv_bits = b;
            } else if (std.mem.eql(u8, arg, "--tokens")) {
                opt.tokens_path = val;
            } else if (std.mem.eql(u8, arg, "--text")) {
                opt.text_path = val;
            } else if (std.mem.eql(u8, arg, "--chunk-size")) {
                opt.chunk_size = std.fmt.parseInt(usize, val, 10) catch return error.InvalidArguments;
            } else if (std.mem.eql(u8, arg, "--chunks")) {
                opt.chunks = std.fmt.parseInt(usize, val, 10) catch return error.InvalidArguments;
            } else if (std.mem.eql(u8, arg, "--stride")) {
                opt.stride = std.fmt.parseInt(usize, val, 10) catch return error.InvalidArguments;
            } else if (std.mem.eql(u8, arg, "--ref-logits")) {
                opt.ref_logits_path = val;
            } else if (std.mem.eql(u8, arg, "--dump-logits")) {
                opt.dump_logits_path = val;
            } else if (std.mem.eql(u8, arg, "--dump-dtype")) {
                opt.dump_dtype = if (std.mem.eql(u8, val, "f16")) .f16 else if (std.mem.eql(u8, val, "f32")) .f32 else return error.InvalidArguments;
            } else if (std.mem.eql(u8, arg, "--json")) {
                opt.json_path = val;
            } else {
                return error.InvalidArguments;
            }
        }
        if (opt.model == null and !opt.synthetic and !opt.synthetic_deepseek) return error.InvalidArguments;
        if ((opt.tokens_path == null) == (opt.text_path == null)) return error.InvalidArguments;
        if (opt.chunk_size < 2) return error.InvalidArguments;
        if (opt.stride == 0) opt.stride = opt.chunk_size;
        return opt;
    }
};

fn loadTokensU32(a: Allocator, io: Io, path: []const u8) ![]u32 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 * 1024 * 1024));
    defer a.free(raw);
    if (raw.len == 0 or raw.len % 4 != 0) return error.InvalidTokenFile;
    const n = raw.len / 4;
    const ids = try a.alloc(u32, n);
    for (ids, 0..) |*dst, i| {
        dst.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    }
    return ids;
}

const EvalContext = struct {
    vocab: usize,
    chunk_tokens: []const u32,
    ref_reader: ?*Io.Reader,
    ref_dtype: DType,
    ref_raw: []u8,
    ref_f32: []f32,
    dump_writer: ?*Io.Writer,
    dump_dtype: DType,
    dump_raw: []u8,
    nll_q_sum: f64 = 0,
    nll_p_sum: f64 = 0,
    kld_sum: f64 = 0,
    kld_sq_sum: f64 = 0,
    top1_hits: usize = 0,
    top5_hits: usize = 0,
    positions: usize = 0,
    klds: *std.ArrayList(f64),
    a: Allocator,

    fn onRow(self: *EvalContext, pos: usize, q_logits: []const f32) !void {
        if (q_logits.len != self.vocab) return error.InvalidLogits;
        const target = self.chunk_tokens[pos + 1];
        if (target >= self.vocab) return error.TokenOutOfRange;

        if (self.dump_writer) |dw| {
            encodeRowCentered(q_logits, self.dump_dtype, self.dump_raw);
            try dw.writeAll(self.dump_raw);
        }

        const ref_slice: ?[]const f32 = if (self.ref_reader) |rr| blk: {
            try rr.readSliceAll(self.ref_raw);
            switch (self.ref_dtype) {
                .f16 => decodeRowF16(self.ref_raw, self.ref_f32),
                .f32 => decodeRowF32(self.ref_raw, self.ref_f32),
            }
            break :blk self.ref_f32;
        } else null;

        const m = scorePosition(q_logits, ref_slice, target);
        self.nll_q_sum += m.nll_q;
        self.positions += 1;
        if (ref_slice != null) {
            self.nll_p_sum += m.nll_p;
            self.kld_sum += m.kld;
            self.kld_sq_sum += m.kld * m.kld;
            if (m.top1_match) self.top1_hits += 1;
            if (m.top5_match) self.top5_hits += 1;
            try self.klds.append(self.a, m.kld);
        }
    }
};

fn percentile(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 0) return 0;
    const idx_f = p * @as(f64, @floatFromInt(sorted.len - 1));
    const idx: usize = @intFromFloat(@round(idx_f));
    return sorted[@min(idx, sorted.len - 1)];
}

pub fn runEval(a: Allocator, io: Io, backend: *Backend, all_tokens: []const u32, opt: Options, out: *Writer) !Summary {
    if (all_tokens.len < opt.chunk_size) return error.InsufficientTokens;
    const max_chunks = 1 + (all_tokens.len - opt.chunk_size) / opt.stride;
    const num_chunks = if (opt.chunks == 0) max_chunks else @min(opt.chunks, max_chunks);
    if (num_chunks == 0) return error.InsufficientTokens;

    const vocab = backend.vocab;

    // Optional reference logits reader
    var ref_file: ?Io.File = null;
    defer if (ref_file) |f| f.close(io);
    var ref_buf: [64 * 1024]u8 = undefined;
    var ref_reader_storage: Io.File.Reader = undefined;
    var ref_reader: ?*Io.Reader = null;
    var ref_dtype: DType = .f16;
    if (opt.ref_logits_path) |path| {
        const f = try Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false });
        ref_file = f;
        ref_reader_storage = f.readerStreaming(io, &ref_buf);
        var hdr_bytes: [32]u8 = undefined;
        try ref_reader_storage.interface.readSliceAll(&hdr_bytes);
        const hdr = try Header.decode(hdr_bytes);
        if (hdr.vocab_size != vocab) return error.VocabMismatch;
        if (hdr.chunk_size != opt.chunk_size) return error.ChunkSizeMismatch;
        if (hdr.num_chunks < num_chunks) return error.InsufficientReferenceChunks;
        ref_dtype = hdr.dtype;

        // Verify the reference token table matches our evaluated chunks exactly.
        const ref_tok_count: usize = @as(usize, hdr.num_chunks) * @as(usize, hdr.chunk_size);
        const ref_tok_bytes = try a.alloc(u8, ref_tok_count * 4);
        defer a.free(ref_tok_bytes);
        try ref_reader_storage.interface.readSliceAll(ref_tok_bytes);
        for (0..num_chunks) |c| {
            const chunk = all_tokens[c * opt.stride ..][0..opt.chunk_size];
            for (chunk, 0..) |tok, t| {
                const idx = (c * opt.chunk_size + t) * 4;
                const ref_tok = std.mem.readInt(u32, ref_tok_bytes[idx..][0..4], .little);
                if (ref_tok != tok) return error.ReferenceTokenMismatch;
            }
        }
        ref_reader = &ref_reader_storage.interface;
    }

    // Optional dump logits writer
    var dump_atomic: ?Io.File.Atomic = null;
    defer if (dump_atomic) |*da| da.deinit(io);
    var dump_buf: [64 * 1024]u8 = undefined;
    var dump_writer_storage: Io.File.Writer = undefined;
    var dump_writer: ?*Io.Writer = null;
    if (opt.dump_logits_path) |path| {
        dump_atomic = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true, .make_path = true });
        dump_writer_storage = dump_atomic.?.file.writerStreaming(io, &dump_buf);
        const hdr: Header = .{
            .vocab_size = @intCast(vocab),
            .chunk_size = @intCast(opt.chunk_size),
            .num_chunks = @intCast(num_chunks),
            .dtype = opt.dump_dtype,
            .stride_pos = @intCast(opt.chunk_size - 1),
        };
        const enc = hdr.encode();
        try dump_writer_storage.interface.writeAll(&enc);
        var tok_le: [4]u8 = undefined;
        for (0..num_chunks) |c| {
            const chunk = all_tokens[c * opt.stride ..][0..opt.chunk_size];
            for (chunk) |tok| {
                std.mem.writeInt(u32, &tok_le, tok, .little);
                try dump_writer_storage.interface.writeAll(&tok_le);
            }
        }
        dump_writer = &dump_writer_storage.interface;
    }

    const ref_raw: []u8 = if (ref_reader != null) try a.alloc(u8, vocab * ref_dtype.byteSize()) else &.{};
    defer if (ref_raw.len != 0) a.free(ref_raw);
    const ref_f32: []f32 = if (ref_reader != null) try a.alloc(f32, vocab) else &.{};
    defer if (ref_f32.len != 0) a.free(ref_f32);
    const dump_raw: []u8 = if (dump_writer != null) try a.alloc(u8, vocab * opt.dump_dtype.byteSize()) else &.{};
    defer if (dump_raw.len != 0) a.free(dump_raw);

    var klds: std.ArrayList(f64) = .empty;
    defer klds.deinit(a);
    if (ref_reader != null) try klds.ensureTotalCapacity(a, num_chunks * (opt.chunk_size - 1));

    var ctx: EvalContext = .{
        .vocab = vocab,
        .chunk_tokens = &.{},
        .ref_reader = ref_reader,
        .ref_dtype = ref_dtype,
        .ref_raw = ref_raw,
        .ref_f32 = ref_f32,
        .dump_writer = dump_writer,
        .dump_dtype = opt.dump_dtype,
        .dump_raw = dump_raw,
        .klds = &klds,
        .a = a,
    };

    const t0 = Io.Clock.Timestamp.now(io, .awake);
    for (0..num_chunks) |c| {
        const chunk = all_tokens[c * opt.stride ..][0..opt.chunk_size];
        ctx.chunk_tokens = chunk;
        try backend.reset(0);
        try backend.evalChunkLogits(chunk[0 .. opt.chunk_size - 1], &ctx, EvalContext.onRow);
        if ((c + 1) % 8 == 0 or c + 1 == num_chunks) {
            const ppl_so_far = @exp(ctx.nll_q_sum / @as(f64, @floatFromInt(ctx.positions)));
            if (ref_reader != null) {
                const kld_so_far = ctx.kld_sum / @as(f64, @floatFromInt(ctx.positions));
                try out.print("[{d}/{d}] PPL={d:.4} KLD={d:.6} nats\n", .{ c + 1, num_chunks, ppl_so_far, kld_so_far });
            } else {
                try out.print("[{d}/{d}] PPL={d:.4}\n", .{ c + 1, num_chunks, ppl_so_far });
            }
            try out.flush();
        }
    }

    if (dump_writer) |dw| {
        try dw.flush();
        try dump_atomic.?.replace(io);
    }

    const elapsed_ns = t0.durationTo(Io.Clock.Timestamp.now(io, .awake)).raw.toNanoseconds();
    const elapsed_s = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1e9;
    const n_f = @as(f64, @floatFromInt(ctx.positions));
    const nll = ctx.nll_q_sum / n_f;
    const ppl = @exp(nll);

    var summary: Summary = .{
        .chunks = num_chunks,
        .chunk_size = opt.chunk_size,
        .positions = ctx.positions,
        .ppl = ppl,
        .nll = nll,
        .elapsed_s = elapsed_s,
        .tok_per_s = n_f / elapsed_s,
    };

    if (ref_reader != null) {
        const ref_ppl = @exp(ctx.nll_p_sum / n_f);
        const mean_kld = ctx.kld_sum / n_f;
        const variance = @max(0.0, (ctx.kld_sq_sum / n_f) - mean_kld * mean_kld);
        const std_kld = @sqrt(variance);
        std.mem.sort(f64, klds.items, {}, struct {
            fn asc(_: void, lhs: f64, rhs: f64) bool {
                return lhs < rhs;
            }
        }.asc);
        summary.has_ref = true;
        summary.ref_ppl = ref_ppl;
        summary.delta_ppl = ppl - ref_ppl;
        summary.delta_ppl_pct = if (ref_ppl > 0) (ppl - ref_ppl) / ref_ppl * 100.0 else 0.0;
        summary.mean_kld = mean_kld;
        summary.std_kld = std_kld;
        summary.se_kld = std_kld / @sqrt(n_f);
        summary.p50_kld = percentile(klds.items, 0.50);
        summary.p95_kld = percentile(klds.items, 0.95);
        summary.p99_kld = percentile(klds.items, 0.99);
        summary.max_kld = if (klds.items.len != 0) klds.items[klds.items.len - 1] else 0;
        summary.top1_match_pct = 100.0 * @as(f64, @floatFromInt(ctx.top1_hits)) / n_f;
        summary.top5_match_pct = 100.0 * @as(f64, @floatFromInt(ctx.top5_hits)) / n_f;
    }

    return summary;
}

fn writeJsonSummary(a: Allocator, io: Io, path: []const u8, model_id: []const u8, backend_name: []const u8, opt: Options, s: Summary) !void {
    var out_alloc: Io.Writer.Allocating = .init(a);
    defer out_alloc.deinit();
    const w = &out_alloc.writer;
    try w.print(
        \\{{
        \\  "model": "{s}",
        \\  "backend": "{s}",
        \\  "lm_head_bits": {d},
        \\  "kv_bits": {d},
        \\  "chunks": {d},
        \\  "chunk_size": {d},
        \\  "positions": {d},
        \\  "ppl": {d:.6},
        \\  "nll": {d:.6},
        \\  "elapsed_s": {d:.3},
        \\  "tok_per_s": {d:.2}
    , .{ model_id, backend_name, opt.lm_head_bits, opt.kv_bits, s.chunks, s.chunk_size, s.positions, s.ppl, s.nll, s.elapsed_s, s.tok_per_s });
    if (s.has_ref) {
        try w.print(
            \\,
            \\  "ref_ppl": {d:.6},
            \\  "delta_ppl": {d:.6},
            \\  "delta_ppl_pct": {d:.4},
            \\  "mean_kld": {d:.8},
            \\  "std_kld": {d:.8},
            \\  "se_kld": {d:.8},
            \\  "p50_kld": {d:.8},
            \\  "p95_kld": {d:.8},
            \\  "p99_kld": {d:.8},
            \\  "max_kld": {d:.8},
            \\  "top1_match_pct": {d:.4},
            \\  "top5_match_pct": {d:.4}
        , .{ s.ref_ppl, s.delta_ppl, s.delta_ppl_pct, s.mean_kld, s.std_kld, s.se_kld, s.p50_kld, s.p95_kld, s.p99_kld, s.max_kld, s.top1_match_pct, s.top5_match_pct });
    }
    try w.writeAll("\n}\n");
    var atomic = try Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true, .make_path = true });
    defer atomic.deinit(io);
    var fbuf: [4096]u8 = undefined;
    var fw = atomic.file.writerStreaming(io, &fbuf);
    try fw.interface.writeAll(out_alloc.written());
    try fw.interface.flush();
    try atomic.replace(io);
}

pub fn execute(a: Allocator, io: Io, out: *Writer, args: []const [:0]const u8) !void {
    if (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h"))) {
        return out.writeAll(usage);
    }
    const opt = try Options.parse(args);
    var backend = try Backend.init(io, a, .{
        .root = opt.model,
        .hple = opt.hple,
        .tokenizer = opt.tokenizer,
        .backend = opt.backend,
        .synthetic = opt.synthetic,
        .synthetic_deepseek = opt.synthetic_deepseek,
        .bits = opt.lm_head_bits,
        .kv_bits = opt.kv_bits,
        .slots = 1,
        .context = @max(opt.chunk_size + 16, 64),
    });
    defer backend.deinit();

    const tokens: []u32 = if (opt.tokens_path) |path|
        try loadTokensU32(a, io, path)
    else blk: {
        const tok = backend.tok orelse return error.MissingTokenizer;
        const text = try Io.Dir.cwd().readFileAlloc(io, opt.text_path.?, a, .limited(128 * 1024 * 1024));
        defer a.free(text);
        break :blk try tok.encode(a, text);
    };
    defer a.free(tokens);

    const summary = try runEval(a, io, &backend, tokens, opt, out);
    try out.print("Summary: model={s} backend={s} chunks={d}x{d} positions={d} ppl={d:.4} ({d:.1} tok/s)\n", .{
        backend.model_id, backend.name, summary.chunks, summary.chunk_size, summary.positions, summary.ppl, summary.tok_per_s,
    });
    if (summary.has_ref) {
        try out.print("KLD vs ref: ref_ppl={d:.4} delta_ppl={d:.4} ({d:.2}%) mean_kld={d:.6} +- {d:.6} (p50={d:.6} p95={d:.6} p99={d:.6} max={d:.6}) top1={d:.2}% top5={d:.2}%\n", .{
            summary.ref_ppl,   summary.delta_ppl, summary.delta_ppl_pct,
            summary.mean_kld,  summary.se_kld,    summary.p50_kld,
            summary.p95_kld,   summary.p99_kld,   summary.max_kld,
            summary.top1_match_pct, summary.top5_match_pct,
        });
    }
    try out.flush();
    if (opt.json_path) |path| {
        try writeJsonSummary(a, io, path, backend.model_id, backend.name, opt, summary);
    }
}

test "scorePosition exact analytic KLD and zero identity" {
    const t = std.testing;
    const p = [_]f32{ 2.0, 0.0, -1.0, 1.0 };
    const identical = scorePosition(&p, &p, 0);
    try t.expectApproxEqAbs(@as(f64, 0.0), identical.kld, 1e-12);
    try t.expectApproxEqAbs(identical.nll_p, identical.nll_q, 1e-12);
    try t.expect(identical.top1_match);
    try t.expect(identical.top5_match);

    // Analytic 2-class check: p = [0.75, 0.25], q = [0.5, 0.5]
    // KL(p || q) = 0.75 * ln(0.75 / 0.5) + 0.25 * ln(0.25 / 0.5) = 0.75*ln(1.5) + 0.25*ln(0.5)
    const lp = [_]f32{ @log(@as(f32, 0.75)), @log(@as(f32, 0.25)) };
    const lq = [_]f32{ 0.0, 0.0 };
    const m = scorePosition(&lq, &lp, 0);
    const expected = 0.75 * @log(@as(f64, 1.5)) + 0.25 * @log(@as(f64, 0.5));
    try t.expectApproxEqAbs(expected, m.kld, 1e-6);
    try t.expectApproxEqAbs(@log(@as(f64, 2.0)), m.nll_q, 1e-6);
}

test "ZKL1 header and centered f16/f32 encode-decode roundtrip" {
    const t = std.testing;
    const hdr: Header = .{ .vocab_size = 4, .chunk_size = 16, .num_chunks = 2, .dtype = .f16, .stride_pos = 15 };
    const decoded = try Header.decode(hdr.encode());
    try t.expectEqual(hdr, decoded);

    const logits = [_]f32{ 120.5, 118.25, 100.0, 120.0 };
    var raw_f16: [8]u8 = undefined;
    encodeRowCentered(&logits, .f16, &raw_f16);
    var back_f16: [4]f32 = undefined;
    decodeRowF16(&raw_f16, &back_f16);
    const m16 = scorePosition(&logits, &back_f16, 0);
    try t.expect(m16.kld < 1e-5);
    try t.expect(m16.top1_match);

    var raw_f32: [16]u8 = undefined;
    encodeRowCentered(&logits, .f32, &raw_f32);
    var back_f32: [4]f32 = undefined;
    decodeRowF32(&raw_f32, &back_f32);
    const m32 = scorePosition(&logits, &back_f32, 0);
    try t.expect(m32.kld < 1e-10);
}

test "eval-kld synthetic end-to-end dump and zero-KLD verify" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];
    const zkl_path = try std.fs.path.join(t.allocator, &.{ dir, "ref.zkl" });
    defer t.allocator.free(zkl_path);

    var backend = try Backend.init(t.io, t.allocator, .{ .synthetic = true, .slots = 1, .context = 64 });
    defer backend.deinit();

    const tokens = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120 };
    var out_buf: [1024]u8 = undefined;
    var discard = Io.Writer.fixed(&out_buf);

    const dump_summary = try runEval(t.allocator, t.io, &backend, &tokens, .{
        .synthetic = true,
        .chunk_size = 6,
        .chunks = 2,
        .stride = 6,
        .dump_logits_path = zkl_path,
        .dump_dtype = .f16,
    }, &discard);
    try t.expectEqual(@as(usize, 2), dump_summary.chunks);
    try t.expectEqual(@as(usize, 10), dump_summary.positions);
    try t.expect(!dump_summary.has_ref);

    discard = Io.Writer.fixed(&out_buf);
    const cmp_summary = try runEval(t.allocator, t.io, &backend, &tokens, .{
        .synthetic = true,
        .chunk_size = 6,
        .chunks = 2,
        .stride = 6,
        .ref_logits_path = zkl_path,
    }, &discard);
    try t.expect(cmp_summary.has_ref);
    try t.expect(cmp_summary.mean_kld < 1e-4);
    try t.expectApproxEqAbs(@as(f64, 100.0), cmp_summary.top1_match_pct, 1e-6);
    try t.expectApproxEqAbs(dump_summary.ppl, cmp_summary.ppl, 1e-6);
}
