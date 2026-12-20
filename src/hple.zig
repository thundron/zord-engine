//! File-backed HPLE0001 row decoder and Qwen4-35B-A3B Layer-1 PLE lookup.
//! HPLE0001 carries the codec layout, but not the model's hash profile.
//! For a model-specific lookup, pass only the matching table.
const std = @import("std");
const builtin = @import("builtin");

// The shared source declares an `export fn`, not a public Zig declaration.
// Force its emission in this compilation, then call its existing C ABI
// directly. No dynamic library, Python, or duplicate row decoder is needed.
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
    signs: [*]const f32,
    codebook: [*]const f32,
    ids: [*]const i64,
    count: usize,
    out: [*]f32,
) c_int;

const vocab_size = 248_320;
const eos_token_id: u32 = 248_044; // text_config, not generation_config's stop IDs
const multipliers = [3]i64{ 23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071 };
const base_vocab = 10_000_000;
const heads_per_ngram = 8;
const head_count = (multipliers.len - 1) * heads_per_ngram;
const row_dim = 128;
const max_header_len = 64 * 1024;

const Head = struct { modulus: i64, offset: i64 };
const layout = initLayout();
const min_rows: u64 = layout[head_count - 1].offset + layout[head_count - 1].modulus;

fn initLayout() [head_count]Head {
    @setEvalBranchQuota(100_000);
    var result: [head_count]Head = undefined;
    var candidate: i64 = base_vocab;
    var offset: i64 = 0;
    for (&result) |*head| {
        while (!isPrime(candidate)) : (candidate += 1) {}
        head.* = .{ .modulus = candidate, .offset = offset };
        offset += candidate;
        candidate += 1;
    }
    return result;
}

fn isPrime(n: i64) bool {
    if (n <= 2 or @mod(n, 2) == 0) return n == 2;
    var d: i64 = 3;
    while (d * d <= n) : (d += 2) {
        if (@mod(n, d) == 0) return false;
    }
    return true;
}

fn hashRows(history: []const u32) ![head_count]i64 {
    if (history.len == 0) return error.EmptyHistory;
    for (history) |token| if (token >= vocab_size) return error.InvalidToken;

    // This token still sees its causal tail even if it is EOS. Only a strictly
    // previous EOS cuts the context; that slot and all older slots use EOS.
    var context: [multipliers.len]u32 = @splat(eos_token_id);
    const current = history.len - 1;
    context[0] = history[current];
    for (1..@min(history.len, context.len)) |lag| {
        const token = history[current - lag];
        if (token == eos_token_id) break;
        context[lag] = token;
    }

    var rows: [head_count]i64 = undefined;
    var mixed = @as(i64, context[0]) *% multipliers[0];
    for (1..multipliers.len) |lag| {
        mixed ^= @as(i64, context[lag]) *% multipliers[lag];
        const first = (lag - 1) * heads_per_ngram;
        for (first..first + heads_per_ngram) |i| {
            // NumPy's signed int64 remainder with a positive modulus.
            rows[i] = @mod(mixed, layout[i].modulus) + layout[i].offset;
        }
    }
    return rows;
}

const Format = enum(u32) {
    b2 = 20,
    b25 = 25,
    b3 = 30,
    b4 = 40,

    fn parse(value: std.json.Value) !Format {
        const bpw: f64 = switch (value) {
            .integer => |n| @floatFromInt(n),
            .float => |n| n,
            else => return error.InvalidHeader,
        };
        if (bpw == 2) return .b2;
        if (bpw == 2.5) return .b25;
        if (bpw == 3) return .b3;
        if (bpw == 4) return .b4;
        return error.UnsupportedBitWidth;
    }

    fn codeBytes(self: Format) usize {
        return switch (self) {
            .b2 => 32,
            .b25 => 43,
            .b3 => 48,
            .b4 => 64,
        };
    }

    fn codebook(self: Format) [*]const f32 {
        return switch (self) {
            .b2 => &[_]f32{ -1.5104, -0.4528, 0.4528, 1.5104 },
            .b25 => &[_]f32{ -1.8435, -1.0196, -0.3266, 0.3266, 1.0196, 1.8435 },
            .b3 => &[_]f32{ -2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519 },
            .b4 => &[_]f32{
                -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
                0.1284,  0.3880,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326,
            },
        };
    }
};

const codec_seed = 777;
// Bit i represents +1 at i from NumPy default_rng(777).choice([-1., 1.], 128).
const signs = blk: {
    const positive: u128 = 0x5defba75aa0944513a4750183f52a0a3;
    var result: [row_dim]f32 = undefined;
    for (&result, 0..) |*sign, i| sign.* = if ((positive >> @as(u7, @intCast(i))) & 1 == 1) 1 else -1;
    break :blk result;
};

fn uintField(object: std.json.ObjectMap, name: []const u8) !u64 {
    const value = object.get(name) orelse return error.InvalidHeader;
    if (value != .integer or value.integer < 0) return error.InvalidHeader;
    return @intCast(value.integer);
}

/// Owns one read-only file and must not be copied as an owner. No row payload
/// is loaded at open. Concurrent lookups may use separate destinations; close
/// only after all lookups finish.
pub const RowTable = struct {
    file: ?std.Io.File,
    io: std.Io,
    format: Format,
    num_rows: u64,
    data_offset: u64,
    blocks: usize,
    code_bytes: usize,
    stride: usize,

    /// Only seed 777 and block size 128 are supported. The allocator is used
    /// only for the header. The I/O backend must remain live through deinit.
    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !RowTable {
        if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const file = try std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false });
        errdefer file.close(io);
        const stat = try file.stat(io);
        if (stat.kind != .file) return error.NotRegularFile;
        var prefix: [12]u8 = undefined;
        if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.TruncatedFile;
        if (!std.mem.eql(u8, prefix[0..8], "HPLE0001")) return error.InvalidMagic;
        const header_len = std.mem.readInt(u32, prefix[8..12], .little);
        if (header_len == 0 or header_len > max_header_len) return error.InvalidHeader;
        const header_end = @as(u64, prefix.len) + header_len;
        if (header_end > stat.size) return error.TruncatedFile;
        const json = try allocator.alloc(u8, header_len);
        defer allocator.free(json);
        if (try file.readPositionalAll(io, json, prefix.len) != header_len) return error.TruncatedFile;
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return error.InvalidHeader,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHeader;
        const h = parsed.value.object;
        const format = try Format.parse(h.get("bpw") orelse return error.InvalidHeader);
        if (try uintField(h, "seed") != codec_seed) return error.UnsupportedSeed;
        const num_rows = try uintField(h, "num_rows");
        const data_offset = try uintField(h, "data_offset");
        const dim = std.math.cast(usize, try uintField(h, "dim")) orelse return error.InvalidLayout;
        if (num_rows == 0 or dim == 0 or dim % row_dim != 0 or try uintField(h, "block_size") != row_dim)
            return error.InvalidLayout;
        const blocks = dim / row_dim;
        const code_bytes = blocks * format.codeBytes();
        const scale_bytes = blocks * 2;
        const stride = code_bytes + scale_bytes;
        if (try uintField(h, "n_blocks") != blocks or try uintField(h, "code_bytes_per_row") != code_bytes or
            try uintField(h, "scale_bytes_per_row") != scale_bytes or try uintField(h, "row_bytes") != stride or
            data_offset < header_end or data_offset % 64 != 0) return error.InvalidLayout;
        const payload_size = std.math.mul(u64, num_rows, stride) catch return error.InvalidLayout;
        const expected_size = std.math.add(u64, data_offset, payload_size) catch return error.InvalidLayout;
        if (expected_size > std.math.maxInt(i64)) return error.InvalidLayout;
        if (stat.size < expected_size) return error.TruncatedFile;
        if (stat.size != expected_size) return error.InvalidLayout;
        return .{
            .file = file,
            .io = io,
            .format = format,
            .num_rows = num_rows,
            .data_offset = data_offset,
            .blocks = blocks,
            .code_bytes = code_bytes,
            .stride = stride,
        };
    }

    pub fn deinit(self: *RowTable) void {
        if (self.file) |file| file.close(self.io);
        self.file = null;
    }

    /// Decode arbitrary row IDs in the requested order. Dest is a contiguous
    /// [ids.len, dim] buffer, unspecified after an I/O failure.
    pub fn decodeRows(self: *const RowTable, rows: []const i64, dest: []f32) !void {
        const file = self.file orelse return error.Closed;
        if (dest.len % (self.blocks * row_dim) != 0 or dest.len / (self.blocks * row_dim) != rows.len)
            return error.InvalidOutputWidth;
        const fd: FileArg = if (builtin.os.tag == .windows) @intFromPtr(file.handle) else file.handle;
        const status = zord_hple_decode_rows(
            fd,
            self.data_offset,
            self.stride,
            self.code_bytes,
            self.blocks,
            row_dim,
            @backingInt(self.format),
            self.num_rows,
            &signs,
            self.format.codebook(),
            rows.ptr,
            rows.len,
            dest.ptr,
        );
        switch (status) {
            0 => {},
            -1 => return error.TruncatedFile,
            -2 => return error.InvalidRow,
            else => return error.HpleReadFailed,
        }
    }
};

/// Nano-specific hash profile over a width-128 table.
pub const Hple = struct {
    table: RowTable,

    pub const output_width: usize = head_count * row_dim;

    pub fn outputWidth(_: *const Hple) usize {
        return output_width;
    }

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !Hple {
        return openWithIo(allocator, std.Io.Threaded.global_single_threaded.io(), path);
    }

    pub fn openWithIo(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Hple {
        var table = try RowTable.open(allocator, io, path);
        errdefer table.deinit();
        if (table.num_rows < min_rows or table.blocks != 1) return error.InvalidLayout;
        return .{ .table = table };
    }

    pub fn deinit(self: *Hple) void {
        self.table.deinit();
    }

    /// `history` is the absolute prompt prefix from position zero including
    /// the current token. EOS resets are internal; the caller must not strip
    /// EOS or pad the prefix. Writes eight bigram and eight trigram rows.
    pub fn lookup(self: *const Hple, history: []const u32, dest: []f32) !void {
        if (self.table.file == null) return error.Closed;
        if (dest.len != output_width) return error.InvalidOutputWidth;
        const rows = try hashRows(history);
        return self.table.decodeRows(&rows, dest);
    }
};

// Python reference: compute_ple_ngram_ids([42, 12345, 248319], ...)[-1].
const oracle_rows = [head_count]i64{
    2_405_781,   12_053_482,  20_292_718,  31_614_293,
    41_628_850,  54_019_073,  67_637_118,  74_686_419,
    84_536_540,  95_127_132,  102_694_247, 110_482_019,
    127_553_675, 139_641_213, 142_573_135, 154_545_345,
};

test "Nano prime layout, token bounds, and causal EOS resets" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 160_003_086), min_rows);
    try t.expectEqual(oracle_rows, try hashRows(&.{ 42, 12345, 248319 }));
    try t.expectEqual(oracle_rows, try hashRows(&.{ 101, eos_token_id, 42, 12345, 248319 }));
    try t.expectEqual(try hashRows(&.{248319}), try hashRows(&.{ 42, 12345, eos_token_id, 248319 }));
    try t.expectEqual(try hashRows(&.{ 248319, 42 }), try hashRows(&.{ 12345, eos_token_id, 248319, 42 }));
    try t.expect(!std.mem.eql(i64, &try hashRows(&.{eos_token_id}), &try hashRows(&.{ 42, eos_token_id })));
    try t.expect(!std.mem.eql(i64, &try hashRows(&.{ 248046, 42 }), &try hashRows(&.{42})));
    try t.expectError(error.EmptyHistory, hashRows(&.{}));
    try t.expectError(error.InvalidToken, hashRows(&.{vocab_size}));
    try t.expectError(error.InvalidToken, hashRows(&.{ vocab_size, eos_token_id, 42 }));
}

test "open and decode a sparse HPLE fixture, reject malformed and truncated inputs" {
    const t = std.testing;
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    const file = try dir.dir.createFile(t.io, "rows.hple", .{});
    defer file.close(t.io);
    const path = try dir.dir.realPathFileAlloc(t.io, "rows.hple", t.allocator);
    defer t.allocator.free(path);
    try t.expectError(error.TruncatedFile, Hple.open(t.allocator, path));
    try t.expectError(error.InvalidPath, Hple.open(t.allocator, "invalid\x00path"));

    const data_offset = 192;
    const stride = 50;
    const size = min_rows * stride + data_offset;
    const json =
        \\{"num_rows":160003086,"dim":128,"block_size":128,"n_blocks":1,"bpw":3.0,"seed":777,"code_bytes_per_row":48,"scale_bytes_per_row":2,"row_bytes":50,"data_offset":192}
    ;
    var prefix = "HPLE0001".* ++ [4]u8{ 0, 0, 0, 0 };
    std.mem.writeInt(u32, prefix[8..12], json.len, .little);
    try file.writePositionalAll(t.io, &prefix, 0);
    try file.writePositionalAll(t.io, json, prefix.len);
    try t.expectError(error.TruncatedFile, Hple.open(t.allocator, path));
    try file.setLength(t.io, size);
    const seed_offset = prefix.len + std.mem.indexOf(u8, json, "777").?;
    try file.writePositionalAll(t.io, "778", seed_offset);
    try t.expectError(error.UnsupportedSeed, Hple.open(t.allocator, path));
    try file.writePositionalAll(t.io, "777", seed_offset);
    const width_offset = prefix.len + std.mem.indexOf(u8, json, "128").?;
    try file.writePositionalAll(t.io, "127", width_offset);
    try t.expectError(error.InvalidLayout, Hple.open(t.allocator, path));
    try file.writePositionalAll(t.io, "128", width_offset);
    try file.writePositionalAll(t.io, "X", 0);
    try t.expectError(error.InvalidMagic, Hple.open(t.allocator, path));
    try file.writePositionalAll(t.io, "H", 0);

    // Only the selected rows are physically written. All-zero codes decode
    // to DC only; distinct scales make reordering any two heads observable.
    for (oracle_rows, 1..) |row, i| {
        var bytes: [stride]u8 = @splat(0);
        const scale: f16 = @floatFromInt(i);
        std.mem.writeInt(u16, bytes[48..50], @bitCast(scale), .little);
        try file.writePositionalAll(t.io, &bytes, data_offset + @as(u64, @intCast(row)) * stride);
    }
    var hple = try Hple.open(t.allocator, path);
    defer hple.deinit();
    var dest: [Hple.output_width]f32 = undefined;
    try t.expectEqual(dest.len, hple.outputWidth());
    try t.expectError(error.InvalidOutputWidth, hple.lookup(&.{42}, dest[1..]));
    try t.expectError(error.EmptyHistory, hple.lookup(&.{}, &dest));
    try hple.lookup(&.{ 42, 12345, 248319 }, &dest);
    for (0..head_count) |head| {
        const row = dest[head * row_dim ..][0..row_dim];
        const scale: f32 = @floatFromInt(head + 1);
        try t.expectApproxEqAbs(-2.1519 * @sqrt(@as(f32, row_dim)) * scale, row[0], 0.0001);
        for (row[1..]) |value| try t.expectEqual(@as(f32, 0), @abs(value));
    }
    try file.setLength(t.io, data_offset);
    try t.expectError(error.TruncatedFile, hple.lookup(&.{ 42, 12345, 248319 }, &dest));
    hple.deinit();
    try t.expectError(error.Closed, hple.lookup(&.{42}, &dest));
}

test "live Nano HPLE agrees bit-for-bit with the Python runtime Zig-backed reader" {
    // Set ZORD_NANO_HPLE to the live layer_1_ple_3.0bpw.hple. These SHA-256
    // digests were generated from the Python runtime's compute_ple_ngram_ids
    // and HayatePLETable.decode_rows(..., backend="zig"), as LE float32.
    const path = std.c.getenv("ZORD_NANO_HPLE") orelse return error.SkipZigTest;
    var hple = try Hple.open(std.testing.allocator, std.mem.span(path));
    defer hple.deinit();
    const fixtures = [_]struct { history: []const u32, digest: []const u8 }{
        .{ .history = &.{42}, .digest = "51ced6b5a1a6979ed9b6882b97c73b2a89ec4b4ebcad3fd2000b0e4a1bb0579e" },
        .{ .history = &.{ 42, 12345 }, .digest = "6b6c96d5b7a7907681f275c2605a5c61345f46d476ce2a209110d4abf9923ab1" },
        .{ .history = &.{ 42, 12345, 248319 }, .digest = "8b748ed68389b6ebc31419663b22c805c730cded63f2e1af1925faf4122921a5" },
        .{ .history = &.{ 42, 12345, eos_token_id }, .digest = "908b6f444f631f3f12d41f3978a0f1c1f061385e0f73be0131d1f897300a5084" },
        .{ .history = &.{ 42, 12345, eos_token_id, 248319 }, .digest = "c087c0a8f133898f1261f6ee903c51ceb236f8f41592558f9c7fa5c7b1b3292e" },
        .{ .history = &.{ 42, 12345, eos_token_id, 248319, 42 }, .digest = "e92205596224b19236ef96acfedc891aaed76b41079ee8a7c7105eb847897d0e" },
    };
    var dest: [Hple.output_width]f32 = undefined;
    for (fixtures) |fixture| {
        try hple.lookup(fixture.history, &dest);
        var raw: [dest.len * 4]u8 = undefined;
        for (dest, 0..) |value, i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(value), .little);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(&raw, &digest, .{});
        try std.testing.expectEqualStrings(fixture.digest, &std.fmt.bytesToHex(digest, .lower));
    }
}
