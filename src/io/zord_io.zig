const std = @import("std");
const c = std.c;
const windows = @import("builtin").os.tag == .windows;
// Windows callers pass a kernel HANDLE, not a CRT-local file descriptor.
const File = if (windows) usize else c_int;
const Win = struct {
    const Overlapped = extern struct {
        internal: usize = 0,
        internal_high: usize = 0,
        offset: u32,
        offset_high: u32,
        event: ?*anyopaque = null,
    };
    extern "kernel32" fn ReadFile(*anyopaque, [*]u8, u32, *u32, *Overlapped) callconv(.winapi) c_int;
    extern "kernel32" fn GetOverlappedResult(*anyopaque, *Overlapped, *u32, c_int) callconv(.winapi) c_int;
    extern "kernel32" fn GetLastError() callconv(.winapi) u32;
    extern "kernel32" fn QueryPerformanceCounter(*i64) callconv(.winapi) c_int;
    extern "kernel32" fn QueryPerformanceFrequency(*i64) callconv(.winapi) c_int;
};
const lanes = 8;
const block_len = 128;
const vectors = block_len / lanes;
const V = @Vector(lanes, f32);
const norm: f32 = 1.0 / @sqrt(128.0);
const max_workers = 8;
const stack_size = 128 * 1024;

// Status: 0 success, positive POSIX errno, -1 premature EOF, -2 out-of-range ID.
const invalid: c_int = @backingInt(c.E.INVAL);
const overflow: c_int = @backingInt(c.E.OVERFLOW);
const eof: c_int = -1;
const bad_id: c_int = -2;

export fn zord_io_abi_version() u32 {
    return if (windows) 2 else 1;
}

const Format = enum(u32) {
    b2 = 20,
    b25 = 25,
    b3 = 30,
    b4 = 40,

    fn parse(value: u32) ?Format {
        return switch (value) {
            20 => .b2,
            25 => .b25,
            30 => .b3,
            40 => .b4,
            else => null,
        };
    }

    fn bytes(self: Format) usize {
        return switch (self) {
            .b2 => 32,
            .b25 => 43,
            .b3 => 48,
            .b4 => 64,
        };
    }

    fn levels(comptime self: Format) usize {
        return switch (self) {
            .b2 => 4,
            .b25 => 6,
            .b3 => 8,
            .b4 => 16,
        };
    }
};

fn preadExact(fd: File, base: u64, stride: usize, id: i64, dst: []u8) c_int {
    if (id < 0) return bad_id;
    const relative = std.math.mul(u64, @intCast(id), stride) catch return overflow;
    const start = std.math.add(u64, base, relative) catch return overflow;
    const max_offset = std.math.maxInt(if (windows) i64 else c.off_t);
    if (start > max_offset or dst.len > max_offset - start) return overflow;
    var done: usize = 0;
    while (done < dst.len) {
        // Bound each syscall even for a very large record (Darwin caps at INT_MAX).
        const read_len = @min(dst.len - done, std.math.maxInt(c_int));
        if (windows) {
            const handle: *anyopaque = @ptrFromInt(fd);
            const offset = start + done;
            var ov: Win.Overlapped = .{ .offset = @truncate(offset), .offset_high = @truncate(offset >> 32) };
            var read: u32 = 0;
            if (Win.ReadFile(handle, dst.ptr + done, @intCast(read_len), &read, &ov) == 0) {
                // ERROR_IO_PENDING (997) is possible for overlapped handles.
                if (Win.GetLastError() != 997 or Win.GetOverlappedResult(handle, &ov, &read, 1) == 0) {
                    return if (Win.GetLastError() == 38) eof else @backingInt(c.E.IO);
                }
            }
            if (read == 0) return eof;
            done += read;
        } else {
            const rc = c.pread(fd, dst.ptr + done, read_len, @intCast(start + done));
            if (rc < 0) {
                const err = c.errno(rc);
                if (err == .INTR) continue;
                return @backingInt(err);
            }
            if (rc == 0) return eof;
            done += @intCast(rc);
        }
    }
    return 0;
}

inline fn splat(value: f32) V {
    return @splat(value);
}

// Three butterflies inside each vector, four between vectors. The unrolled
// transform has no intermediate array passes: each stage feeds the next in SSA.
inline fn localButterfly(x: V, comptime step: usize) V {
    const masks = comptime blk: {
        var lo: @Vector(lanes, i32) = undefined;
        var hi: @Vector(lanes, i32) = undefined;
        var add: @Vector(lanes, bool) = undefined;
        for (0..lanes) |i| {
            lo[i] = @intCast(i & ~step);
            hi[i] = @intCast(i | step);
            add[i] = (i & step) == 0;
        }
        break :blk .{ lo, hi, add };
    };
    const lo = @shuffle(f32, x, undefined, masks[0]);
    const hi = @shuffle(f32, x, undefined, masks[1]);
    return @select(f32, masks[2], lo + hi, lo - hi);
}

inline fn fwht(input: [vectors]V) [vectors]V {
    var x: [vectors]V = undefined;
    inline for (0..vectors) |i| {
        x[i] = localButterfly(localButterfly(localButterfly(input[i], 1), 2), 4);
    }
    inline for (.{ 1, 2, 4, 8 }) |step| {
        inline for (0..vectors) |i| {
            if ((i & step) == 0) {
                const a = x[i];
                const b = x[i + step];
                x[i] = a + b;
                x[i + step] = a - b;
            }
        }
    }
    return x;
}

// Each format has a centroid LUT <= 4 KiB. 3-bit uses a 6-bit pair LUT,
// extracting four pairs from the little-endian 24-bit group.
fn lutWidth(comptime fmt: Format) usize {
    return switch (fmt) {
        .b2 => 4,
        .b25 => 3,
        .b3, .b4 => 2,
    };
}

fn lutCount(comptime fmt: Format) usize {
    return if (fmt == .b3) 64 else 256;
}

fn decodeBlock(comptime fmt: Format, lut: *const [lutCount(fmt)][lutWidth(fmt)]f32, bytes: [*]const u8, signs: [*]const f32, scale: f32, out: [*]f32) void {
    var centroids: [block_len]f32 = undefined;
    const width = comptime lutWidth(fmt);
    switch (fmt) {
        .b2, .b4 => for (0..fmt.bytes()) |i| {
            centroids[i * width ..][0..width].* = lut[bytes[i]];
        },
        .b25 => {
            for (0..42) |i| centroids[i * 3 ..][0..3].* = lut[bytes[i]];
            centroids[126..128].* = lut[bytes[42]][0..2].*;
        },
        .b3 => for (0..16) |i| {
            const bits = std.mem.readInt(u24, bytes[i * 3 ..][0..3], .little);
            inline for (0..4) |j| centroids[i * 8 + j * 2 ..][0..2].* = lut[(bits >> (j * 6)) & 63];
        },
    }
    var input: [vectors]V = undefined;
    inline for (0..vectors) |i| input[i] = centroids[i * lanes ..][0..lanes].*;
    const rotated = fwht(input);
    inline for (0..vectors) |i| {
        const sign: V = signs[i * lanes ..][0..lanes].*;
        out[i * lanes ..][0..lanes].* = (rotated[i] * splat(norm) * sign) * splat(scale);
    }
}

fn decodeRows(comptime fmt: Format, fd: File, base: u64, row_bytes: usize, code_bytes: usize, n_blocks: usize, n_rows: u64, signs: [*]const f32, codebook: [*]const f32, ids: []const i64, out: [*]f32) c_int {
    var lut: [lutCount(fmt)][lutWidth(fmt)]f32 = undefined;
    for (&lut, 0..) |*entry, byte| {
        entry.* = switch (fmt) {
            .b2 => .{ codebook[byte & 3], codebook[(byte >> 2) & 3], codebook[(byte >> 4) & 3], codebook[byte >> 6] },
            .b25 => blk: {
                const v = @min(byte, 215); // Match NumPy's corrupt-code clamp.
                break :blk .{ codebook[v % 6], codebook[(v / 6) % 6], codebook[v / 36] };
            },
            .b3 => .{ codebook[byte & 7], codebook[byte >> 3] },
            .b4 => .{ codebook[byte & 15], codebook[byte >> 4] },
        };
    }
    var scratch: [4096]u8 = undefined;
    const row = if (row_bytes <= scratch.len) scratch[0..row_bytes] else std.heap.c_allocator.alloc(u8, row_bytes) catch return @backingInt(c.E.NOMEM);
    defer if (row_bytes > scratch.len) std.heap.c_allocator.free(row);
    for (ids, 0..) |id, i| {
        if (id < 0 or @as(u64, @intCast(id)) >= n_rows) return bad_id;
        const status = preadExact(fd, base, row_bytes, id, row);
        if (status != 0) return status;
        for (0..n_blocks) |block| {
            const half: f16 = @bitCast(std.mem.readInt(u16, row[code_bytes + 2 * block ..][0..2], .little));
            decodeBlock(fmt, &lut, row.ptr + block * fmt.bytes(), signs, @floatCast(half), out + (i * n_blocks + block) * block_len);
        }
    }
    return 0;
}

// Caller owns all buffers and the live fd through return. Output is [count,
// n_blocks * 128] float32. Input slices use native endianness; disk is LE.
export fn zord_hple_decode_rows(fd: File, base: u64, row_bytes: usize, code_bytes: usize, n_blocks: usize, block_size: usize, bpw_code: u32, n_rows: u64, signs: [*]const f32, codebook: [*]const f32, ids: [*]const i64, count: usize, out: [*]f32) c_int {
    const fmt = Format.parse(bpw_code) orelse return invalid;
    if (block_size != block_len or n_blocks == 0) return invalid;
    const rx = std.math.mul(usize, n_blocks, fmt.bytes() + 2) catch return overflow;
    if (row_bytes != rx or code_bytes != rx - n_blocks * 2) return invalid;
    const blocks = std.math.mul(usize, count, n_blocks) catch return overflow;
    _ = std.math.mul(usize, blocks, block_len * @sizeOf(f32)) catch return overflow;
    if (count == 0) return 0;
    return switch (fmt) {
        inline else => |f| decodeRows(f, fd, base, row_bytes, code_bytes, n_blocks, n_rows, signs, codebook, ids[0..count], out),
    };
}

fn pack(comptime fmt: Format, idx: *const [block_len]u8, out: [*]u8) void {
    switch (fmt) {
        .b2 => for (0..32) |i| {
            const g = idx[i * 4 ..][0..4];
            out[i] = g[0] | (g[1] << 2) | (g[2] << 4) | (g[3] << 6);
        },
        .b25 => {
            for (0..42) |i| {
                const g = idx[i * 3 ..][0..3];
                out[i] = g[0] + 6 * g[1] + 36 * g[2];
            }
            out[42] = idx[126] + 6 * idx[127];
        },
        .b3 => for (0..16) |i| {
            var bits: u24 = 0;
            inline for (0..8) |j| bits |= @as(u24, idx[i * 8 + j]) << (j * 3);
            std.mem.writeInt(u24, out[i * 3 ..][0..3], bits, .little);
        },
        .b4 => for (0..64) |i| {
            out[i] = idx[i * 2] | (idx[i * 2 + 1] << 4);
        },
    }
}

const Input = enum(u32) { fp32 = 0, bf16 = 1 };
const U16 = @Vector(lanes, u16);
const U32 = @Vector(lanes, u32);

inline fn load(comptime dtype: Input, data: *const anyopaque, i: usize) V {
    return switch (dtype) {
        .fp32 => @as([*]const f32, @ptrCast(@alignCast(data)))[i..][0..lanes].*,
        .bf16 => blk: {
            const raw: U16 = @as([*]const u16, @ptrCast(@alignCast(data)))[i..][0..lanes].*;
            break :blk @bitCast(@as(U32, raw) << @splat(16));
        },
    };
}

const Encode = struct {
    data: *const anyopaque,
    n_blocks: usize,
    signs: [vectors]V,
    codebook: [*]const f32,
    midpoints: [*]const f32,
    out: [*]u8,
    // One byte per block. The bridge can replay boundary cases in NumPy,
    // whose dense BLAS kernel has a different FP32 accumulation order.
    ambiguous: ?[*]u8,
};

fn encodeBlock(comptime fmt: Format, comptime dtype: Input, ctx: *const Encode, block: usize, codes: [*]u8, scale_bytes: *[2]u8) void {
    const levels = comptime fmt.levels();
    var x: [vectors]V = undefined;
    inline for (0..vectors) |i| x[i] = load(dtype, ctx.data, block * block_len + i * lanes) * ctx.signs[i];
    x = fwht(x);
    var sq = splat(0.0);
    inline for (0..vectors) |i| {
        x[i] *= splat(norm);
        sq += x[i] * x[i];
    }
    const rms = @sqrt(@reduce(.Add, sq) * (1.0 / 128.0) + 1e-12);
    const inv_rms = splat(1.0 / rms);
    var indices: [block_len]u8 = undefined;
    var numerator = splat(0.0);
    var denominator = splat(0.0);
    var near = !std.math.isFinite(rms);
    var margin = splat(10.0);
    // All comparisons are strict (NumPy searchsorted(side="left")).
    // Count thresholds in SIMD lanes; gather the chosen centroids afterwards.
    for (0..vectors) |i| {
        const z = x[i] * inv_rms;
        const I = @Vector(lanes, u8);
        var index: I = @splat(0);
        inline for (0..levels - 1) |m| {
            const mid = splat(ctx.midpoints[m]);
            index += @select(u8, z > mid, @as(I, @splat(1)), @as(I, @splat(0)));
            if (ctx.ambiguous != null) margin = @min(margin, @abs(z - mid));
        }
        // NumPy sorts NaN after all finite midpoints.
        index = @select(u8, z != z, @as(I, @splat(levels - 1)), index);
        indices[i * lanes ..][0..lanes].* = index;
        var q: V = undefined;
        inline for (0..lanes) |j| q[j] = ctx.codebook[index[j]];
        // rms cancels analytically in the gain refit. Use rotated values
        // directly, keeping both accumulators SIMD and storing one FP16 gain.
        numerator += x[i] * q;
        denominator += q * q;
    }
    const gain = @reduce(.Add, numerator) / (@reduce(.Add, denominator) + 1e-12);
    const half: f16 = @floatCast(gain);
    const bits: u16 = @bitCast(half);
    pack(fmt, &indices, codes);
    std.mem.writeInt(u16, scale_bytes, bits, .little);
    if (ctx.ambiguous) |flags| {
        // Guard values sufficiently close to a midpoint that changing the
        // FP32 operation order could affect a code or the persisted scale.
        near = near or @reduce(.Min, margin) <= 1e-5 or !std.math.isFinite(gain) or bits >= 0x7c00;
        if (!near) {
            const rounded: f32 = @floatCast(half);
            const next: f32 = if (gain < rounded)
                @floatCast(@as(f16, @bitCast(bits - 1)))
            else if (bits == 0x7bff) 65536.0 else @floatCast(@as(f16, @bitCast(bits + 1)));
            near = @abs(gain - (rounded + next) * 0.5) <= @max(gain * 3e-6, 1e-30);
        }
        flags[block] = @intFromBool(near);
    }
}

fn encodeRange(comptime fmt: Format, comptime dtype: Input, ctx: *const Encode, start: usize, end: usize) void {
    const row_bytes = ctx.n_blocks * (fmt.bytes() + 2);
    const code_bytes = ctx.n_blocks * fmt.bytes();
    for (start..end) |row| {
        const dst = ctx.out + row * row_bytes;
        for (0..ctx.n_blocks) |block| {
            encodeBlock(fmt, dtype, ctx, row * ctx.n_blocks + block, dst + block * fmt.bytes(), dst[code_bytes + 2 * block ..][0..2]);
        }
    }
}

// The caller participates in the work and joins every spawned worker before
// returning. A failed spawn runs its slice on the caller, never drops work.
fn parallel(comptime run: anytype, ctx: anytype, n: usize, workers: usize) void {
    var threads: [max_workers - 1]std.Thread = undefined;
    var active: usize = 0;
    const width = n / workers;
    for (1..workers) |i| {
        const start = i * width;
        const end = if (i == workers - 1) n else start + width;
        threads[active] = std.Thread.spawn(.{ .stack_size = stack_size }, run, .{ ctx, start, end }) catch {
            run(ctx, start, end);
            continue;
        };
        active += 1;
    }
    run(ctx, 0, if (workers == 1) n else width);
    for (threads[0..active]) |t| t.join();
}

fn encoder(comptime fmt: Format, comptime dtype: Input) type {
    return struct {
        fn run(ctx: *const Encode, start: usize, end: usize) void {
            encodeRange(fmt, dtype, ctx, start, end);
        }
    };
}

// Input: row-major [nr, n_blocks * 128] FP32 (0) or raw BF16 (1).
// Output: [all codes | all LE float16 scales] for each row.
export fn zord_hple_encode_chunk(data: *const anyopaque, input_type: u32, nr: usize, n_blocks: usize, bpw_code: u32, signs: [*]const f32, codebook: [*]const f32, midpoints: [*]const f32, worker_cap: usize, out: [*]u8, ambiguous: ?[*]u8) c_int {
    const fmt = Format.parse(bpw_code) orelse return invalid;
    const dtype: Input = switch (input_type) {
        0 => .fp32,
        1 => .bf16,
        else => return invalid,
    };
    if (n_blocks == 0) return invalid;
    if (nr == 0) return 0;
    const blocks = std.math.mul(usize, nr, n_blocks) catch return overflow;
    _ = std.math.mul(usize, blocks, block_len * @sizeOf(f32)) catch return overflow;
    if (@intFromPtr(data) % (if (dtype == .fp32) @as(usize, 4) else 2) != 0) return invalid;
    var ctx = Encode{ .data = data, .n_blocks = n_blocks, .signs = undefined, .codebook = codebook, .midpoints = midpoints, .out = out, .ambiguous = ambiguous };
    for (&ctx.signs, 0..) |*v, i| v.* = signs[i * lanes ..][0..lanes].*;
    const workers = @min(@max(1, worker_cap), max_workers, nr, @max(1, blocks / 256));
    switch (fmt) {
        inline else => |f| switch (dtype) {
            inline else => |d| parallel(encoder(f, d).run, &ctx, nr, workers),
        },
    }
    return 0;
}

const ReadBatch = struct {
    fd: File,
    base: u64,
    stride: usize,
    ids: []const i64,
    out: [*]u8,
    elapsed_ns: ?[*]u64,
    status: std.atomic.Value(c_int) = .init(0),

    fn nowNs() u64 {
        if (windows) {
            var ticks: i64 = 0;
            var frequency: i64 = 0;
            if (Win.QueryPerformanceCounter(&ticks) == 0 or Win.QueryPerformanceFrequency(&frequency) == 0 or
                ticks < 0 or frequency <= 0) return 0;
            return @intCast(@as(u128, @intCast(ticks)) * 1_000_000_000 / @as(u64, @intCast(frequency)));
        }
        var t: c.timespec = undefined;
        if (c.clock_gettime(.MONOTONIC, &t) != 0) return 0;
        return @as(u64, @intCast(t.sec)) * 1_000_000_000 + @as(u64, @intCast(t.nsec));
    }

    fn run(ctx: *ReadBatch, start: usize, end: usize) void {
        for (start..end) |i| {
            if (ctx.status.load(.monotonic) != 0) return;
            const t0 = if (ctx.elapsed_ns != null) nowNs() else 0;
            const status = preadExact(ctx.fd, ctx.base, ctx.stride, ctx.ids[i], ctx.out[i * ctx.stride ..][0..ctx.stride]);
            if (status != 0) {
                _ = ctx.status.cmpxchgStrong(0, status, .monotonic, .monotonic);
                return;
            }
            if (ctx.elapsed_ns) |ns| ns[i] = nowNs() -| t0;
        }
    }
};

// Writes contiguous records in the order of ids (including duplicates).
// A nonzero status means output is not usable, even if some reads succeeded.
export fn zord_zmoe_pread_batch(fd: File, base: u64, expert_bytes: usize, ids: [*]const i64, count: usize, worker_cap: usize, out: [*]u8, elapsed_ns: ?[*]u64) c_int {
    if (expert_bytes == 0) return invalid;
    if (count == 0) return 0;
    _ = std.math.mul(usize, count, expert_bytes) catch return overflow;
    var ctx = ReadBatch{ .fd = fd, .base = base, .stride = expert_bytes, .ids = ids[0..count], .out = out, .elapsed_ns = elapsed_ns };
    // A caller may use a synchronous Windows file handle. Serialize its reads
    // rather than sharing its file pointer across workers.
    parallel(ReadBatch.run, &ctx, count, if (windows) 1 else @min(@max(1, worker_cap), max_workers, count));
    return ctx.status.load(.monotonic);
}

// A fresh SAM terminal is unique; its suffix link is the longest suffix
// that already existed. Before marking the new end position, read the link's
// latest end position and cache the pair for constant-time draft lookup.
// Marking every suffix individually would be quadratic (e.g. all one token).
// A rooted link-cut tree lazily assigns the whole suffix-link path. SAM
// transition edits are linear in total (expected constant-time hash access);
// exact online endpos maintenance costs amortized logarithmic time per token.
const SAM = struct {
    const root: u32 = 1; // 0 is null for both states and transitions.
    const State = struct {
        len: u32 = 0,
        link: u32 = 0,
        edge: u32 = 0,
        child: [2]u32 = .{ 0, 0 },
        parent: u32 = 0, // Aux-tree parent, or path parent if aux root.
        latest: u32 = 0, // One-based end position; 0 means no occurrence.
        pending: u32 = 0,
    };
    const Edge = struct { token: i32, to: u32, next: u32 };

    alloc: std.mem.Allocator,
    max_tokens: u32,
    states: std.ArrayList(State) = .empty,
    edges: std.ArrayList(Edge) = .empty,
    lookup: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    tokens: std.ArrayList(i32) = .empty,
    last: u32 = root,
    match_len: u32 = 0,
    match_end: u32 = 0,

    fn init(alloc: std.mem.Allocator, max_tokens: u32) !SAM {
        var self: SAM = .{ .alloc = alloc, .max_tokens = max_tokens };
        errdefer self.deinit();
        try self.states.appendSlice(alloc, &.{ .{}, .{} });
        try self.edges.append(alloc, undefined);
        return self;
    }

    fn deinit(self: *SAM) void {
        self.tokens.deinit(self.alloc);
        self.lookup.deinit(self.alloc);
        self.edges.deinit(self.alloc);
        self.states.deinit(self.alloc);
    }

    fn reset(self: *SAM) void {
        self.states.items.len = 2;
        self.states.items[root] = .{};
        self.edges.items.len = 1;
        self.lookup.clearRetainingCapacity();
        self.tokens.clearRetainingCapacity();
        self.last = root;
        self.match_len = 0;
        self.match_end = 0;
    }

    fn key(from: u32, token: i32) u64 {
        return (@as(u64, from) << 32) | @as(u32, @bitCast(token));
    }

    fn addEdge(self: *SAM, from: u32, token: i32, to: u32) !void {
        const id: u32 = @intCast(self.edges.items.len);
        try self.edges.append(self.alloc, .{ .token = token, .to = to, .next = self.states.items[from].edge });
        try self.lookup.put(self.alloc, key(from, token), id);
        self.states.items[from].edge = id;
    }

    fn addState(self: *SAM, len: u32, link: u32, latest: u32) !u32 {
        const id: u32 = @intCast(self.states.items.len);
        try self.states.append(self.alloc, .{ .len = len, .link = link, .parent = link, .latest = latest });
        return id;
    }

    fn apply(states: []State, x: u32, pos: u32) void {
        if (x != 0) {
            states[x].latest = pos;
            states[x].pending = pos;
        }
    }

    fn push(states: []State, x: u32) void {
        if (states[x].pending != 0) {
            for (states[x].child) |y| apply(states, y, states[x].pending);
            states[x].pending = 0;
        }
    }

    fn isAuxRoot(states: []State, x: u32) bool {
        const p = states[x].parent;
        return p == 0 or (states[p].child[0] != x and states[p].child[1] != x);
    }

    fn rotate(states: []State, x: u32) void {
        const p = states[x].parent;
        const g = states[p].parent;
        const side: usize = @intFromBool(states[p].child[1] == x);
        const inner = states[x].child[1 - side];
        if (!isAuxRoot(states, p)) states[g].child[@intFromBool(states[g].child[1] == p)] = x;
        states[x].parent = g;
        states[x].child[1 - side] = p;
        states[p].parent = x;
        states[p].child[side] = inner;
        if (inner != 0) states[inner].parent = p;
    }

    fn splay(states: []State, x: u32) void {
        while (!isAuxRoot(states, x)) {
            const p = states[x].parent;
            if (!isAuxRoot(states, p)) {
                const g = states[p].parent;
                // Push only the nodes whose subtrees change. Tags above g
                // still cover precisely the same set after the rotations.
                push(states, g);
                push(states, p);
                push(states, x);
                rotate(states, if ((states[g].child[0] == p) == (states[p].child[0] == x)) p else x);
            } else {
                push(states, p);
                push(states, x);
            }
            rotate(states, x);
        }
        push(states, x);
    }

    fn expose(states: []State, x: u32) void {
        var below: u32 = 0;
        var y = x;
        while (y != 0) {
            splay(states, y);
            // Old right child retains y as its (now non-auxiliary) path parent.
            states[y].child[1] = below;
            below = y;
            y = states[y].parent;
        }
        splay(states, x);
    }

    fn extendOne(self: *SAM, token: i32) !void {
        try self.tokens.append(self.alloc, token);
        const end: u32 = @intCast(self.tokens.items.len);
        const cur = try self.addState(end, root, end);
        var p = self.last;
        var suffix = root;
        while (p != 0) : (p = self.states.items[p].link) {
            if (self.lookup.get(key(p, token))) |edge| {
                const q = self.edges.items[edge].to;
                const len = self.states.items[p].len + 1;
                if (len == self.states.items[q].len) {
                    suffix = q;
                } else {
                    expose(self.states.items, q);
                    const clone = try self.addState(len, self.states.items[q].link, self.states.items[q].latest);
                    var copy_edge = self.states.items[q].edge;
                    while (copy_edge != 0) {
                        const e = self.edges.items[copy_edge];
                        try self.addEdge(clone, e.token, e.to);
                        copy_edge = e.next;
                    }
                    while (p != 0) : (p = self.states.items[p].link) {
                        const redirect = self.lookup.get(key(p, token)) orelse break;
                        if (self.edges.items[redirect].to != q) break;
                        self.edges.items[redirect].to = clone;
                    }
                    const states = self.states.items;
                    states[states[q].child[0]].parent = 0; // Cut q's old suffix link.
                    states[q].child[0] = 0;
                    states[q].link = clone;
                    states[q].parent = clone;
                    suffix = clone;
                }
                break;
            }
            try self.addEdge(p, token, cur);
        }
        const states = self.states.items;
        if (suffix == root) {
            // Root represents the empty string; its position is not queried.
            self.match_len = 0;
            self.match_end = 0;
        } else {
            expose(states, suffix);
            self.match_len = states[suffix].len;
            self.match_end = states[suffix].latest;
            apply(states, suffix, end);
        }
        states[cur].link = suffix;
        states[cur].parent = suffix;
        self.last = cur;
    }

    fn draft(self: *const SAM, min_match_len: u32, out: []i32) u32 {
        if (self.match_end == 0 or self.match_len < min_match_len) return 0;
        const count = @min(out.len, self.tokens.items.len - self.match_end);
        @memcpy(out[0..count], self.tokens.items[self.match_end..][0..count]);
        return @intCast(count);
    }
};

// Callers own each handle and must serialize access to it. An over-capacity
// extend leaves the handle unchanged; allocation failure resets it to empty.
export fn zord_sam_create(max_tokens: u32) ?*anyopaque {
    if (max_tokens == 0 or max_tokens > (std.math.maxInt(u32) - 1) / 3) return null;
    const alloc = std.heap.c_allocator;
    const sam = alloc.create(SAM) catch return null;
    sam.* = SAM.init(alloc, max_tokens) catch {
        alloc.destroy(sam);
        return null;
    };
    return sam;
}

fn samHandle(raw: *anyopaque) *SAM {
    return @ptrCast(@alignCast(raw));
}

export fn zord_sam_destroy(raw: ?*anyopaque) void {
    const sam = samHandle(raw orelse return);
    const alloc = sam.alloc;
    sam.deinit();
    alloc.destroy(sam);
}

export fn zord_sam_reset(raw: ?*anyopaque) void {
    samHandle(raw orelse return).reset();
}

export fn zord_sam_extend(raw: ?*anyopaque, tokens: [*]const i32, count: u32) i32 {
    const sam = samHandle(raw orelse return invalid);
    if (count > sam.max_tokens - sam.tokens.items.len) return overflow;
    for (tokens[0..count]) |token| sam.extendOne(token) catch {
        sam.reset();
        return @backingInt(c.E.NOMEM);
    };
    return 0;
}

export fn zord_sam_draft(raw: ?*anyopaque, min_match_len: u32, max_k: u32, out: [*]i32) u32 {
    return samHandle(raw orelse return 0).draft(min_match_len, out[0..max_k]);
}

fn exerciseSAM(alloc: std.mem.Allocator) !void {
    var sam = try SAM.init(alloc, 256);
    defer sam.deinit(); // std.testing.allocator verifies every allocation was freed.
    var out: [8]i32 = undefined;
    for (0..3) |_| {
        for ([_]i32{ 1, 2, 1, 2, 1, 3, 1 }) |token| try sam.extendOne(token);
        try std.testing.expectEqual(@as(u32, 0), sam.draft(2, &out));
        const n = sam.draft(1, &out);
        try std.testing.expectEqualSlices(i32, &.{ 3, 1 }, out[0..n]);
        // Force state cloning and hash/edge growth as well as a unary suffix chain.
        for (0..64) |i| try sam.extendOne(@intCast(i % 11));
        sam.reset();
        try std.testing.expectEqual(@as(u32, 0), sam.draft(1, &out));
        for (0..128) |_| try sam.extendOne(-1);
        try std.testing.expectEqual(@as(u32, 1), sam.draft(127, &out));
        sam.reset();
    }
}

test "SAM exact recency, resets, and allocation failure cleanup" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exerciseSAM, .{});
}
