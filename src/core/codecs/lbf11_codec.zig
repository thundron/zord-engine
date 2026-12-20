//! LBF11 v1, over raw BF16 bits. A matrix is a stream of 32-value blocks
//! in [row, column] order. Rows must be a multiple of 32; the shape is external.
//! All multibyte fields are little endian, with no alignment gaps:
//!
//!   u32 offsets[blocks + 1]  (absolute byte offsets; final entry is stream size)
//!   block payloads in order
//!
//! A 64-byte payload is verbatim BF16. Shorter payloads start with three
//! u32 exponent-index bitplanes, a base exponent byte, and 32 sign/mantissa
//! bytes (sign in bit 7). Indices 0..6 add to the base; index 7 escapes into
//! the trailing exponent bytes in lane order. AND the planes and popcount the
//! bits below the current lane to find its escape byte. No FP operations are
//! used to encode or reconstruct, even for signaling NaNs and signed zeros.
const std = @import("std");

pub const block_elems = 32;
pub const offset_bytes = 4;
pub const raw_bytes = 2 * block_elems;
pub const base_offset = 12;
pub const field_offset = base_offset + 1;
pub const escape_offset = field_offset + block_elems;
pub const max_base = 249;
/// Parallel encoder scratch: one aligned [u32 length, u8 payload[64]] record
/// per block. Compact these records before using them as matrix weights.
pub const record_bytes = offset_bytes + raw_bytes;

pub const Error = error{InvalidBufferSize};

/// The exact size depends on the data. Use the prefix returned by encode, not
/// the capacity, for storage. SPIR-V bindings need up to 3 trailing pad bytes.
pub fn maxEncodedSize(elements: usize) Error!usize {
    if (elements % block_elems != 0) return error.InvalidBufferSize;
    const blocks = elements / block_elems;
    // Bound blocks before converting to the wire's u32 offsets. Leave room
    // for the sentinel and for an aligned word read at the end of the stream.
    if (blocks > (std.math.maxInt(u32) - offset_bytes - 3) / record_bytes) return error.InvalidBufferSize;
    return blocks * record_bytes + offset_bytes;
}

fn exponent(bits: u16) u8 {
    return @truncate(bits >> 7);
}

fn packBlock(bits: *const [block_elems]u16, out: *[raw_bytes]u8) usize {
    var exps: [block_elems]u8 = undefined;
    for (bits, &exps) |v, *e| e.* = exponent(v);
    const lo = @reduce(.Min, @as(@Vector(block_elems, u8), exps));
    const hi = @reduce(.Max, @as(@Vector(block_elems, u8), exps));
    var base = @min(lo, max_base);
    var hits: usize = block_elems;
    if (hi - lo > 6) {
        // Fit the densest seven consecutive exponents, not the full range:
        // a single outlier should cost one byte, not force a raw block.
        var hist: [256]u8 = @splat(0);
        for (exps) |e| hist[e] += 1;
        var window: usize = 0;
        for (hist[lo..][0..7]) |count| window += count;
        hits = window;
        for (@as(usize, lo) + 1..@min(@as(usize, hi) + 1, max_base + 1)) |start| {
            window -= hist[start - 1];
            window += hist[start + 6];
            if (window > hits) {
                base = @intCast(start);
                hits = window;
            }
        }
    }
    if (escape_offset + block_elems - hits >= raw_bytes) {
        for (bits, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], v, .little);
        return raw_bytes;
    }
    var planes: [3]u32 = @splat(0);
    var tail: usize = escape_offset;
    for (bits, exps, 0..) |v, e, i| {
        const code = if (e >= base and e - base <= 6) e - base else blk: {
            out[tail] = e;
            tail += 1;
            break :blk 7;
        };
        inline for (0..planes.len) |p| planes[p] |= @as(u32, (code >> p) & 1) << @as(u5, @intCast(i));
        out[field_offset + i] = @truncate(((v >> 8) & 0x80) | (v & 0x7f));
    }
    for (planes, 0..) |p, i| std.mem.writeInt(u32, out[4 * i ..][0..4], p, .little);
    out[base_offset] = base;
    return tail;
}

/// Encode BF16 bit patterns, with no f32 conversion. Buffers must not alias.
/// Accepts any destination with enough space (maxEncodedSize always suffices).
pub fn encode(bits: []const u16, dst: []u8) Error![]u8 {
    _ = try maxEncodedSize(bits.len);
    const blocks = bits.len / block_elems;
    var pos = (blocks + 1) * offset_bytes;
    if (dst.len < pos) return error.InvalidBufferSize;
    var payload: [raw_bytes]u8 = undefined;
    for (0..blocks) |i| {
        const len = packBlock(bits[i * block_elems ..][0..block_elems], &payload);
        if (len > dst.len - pos) return error.InvalidBufferSize;
        std.mem.writeInt(u32, dst[i * offset_bytes ..][0..offset_bytes], @intCast(pos), .little);
        @memcpy(dst[pos..][0..len], payload[0..len]);
        pos += len;
    }
    std.mem.writeInt(u32, dst[blocks * offset_bytes ..][0..offset_bytes], @intCast(pos), .little);
    return dst[0..pos];
}

/// Finalize the records produced by a parallel pack kernel. Only the used
/// bytes participate in the bitstream; scratch padding is not copied. The
/// source and destination must not alias. The caller supplies the matrix shape.
pub fn compactRecords(records: []const u8, elements: usize, dst: []u8) Error![]u8 {
    if (records.len != (try maxEncodedSize(elements)) - offset_bytes) return error.InvalidBufferSize;
    const blocks = elements / block_elems;
    var pos = (blocks + 1) * offset_bytes;
    if (dst.len < pos) return error.InvalidBufferSize;
    for (0..blocks) |i| {
        const record = records[i * record_bytes ..][0..record_bytes];
        const len = std.mem.readInt(u32, record[0..offset_bytes], .little);
        if (len > raw_bytes or len > dst.len - pos) return error.InvalidBufferSize;
        const payload = record[offset_bytes..][0..len];
        if (!validBlock(payload)) return error.InvalidBufferSize;
        std.mem.writeInt(u32, dst[i * offset_bytes ..][0..offset_bytes], @intCast(pos), .little);
        @memcpy(dst[pos..][0..len], payload);
        pos += len;
    }
    std.mem.writeInt(u32, dst[blocks * offset_bytes ..][0..offset_bytes], @intCast(pos), .little);
    return dst[0..pos];
}

fn validBlock(payload: []const u8) bool {
    if (payload.len == raw_bytes) return true;
    if (payload.len < escape_offset or payload.len >= raw_bytes or payload[base_offset] > max_base) return false;
    const p = readPlanes(payload);
    return payload.len == escape_offset + @popCount(p[0] & p[1] & p[2]);
}

pub const Stream = struct {
    bytes: []const u8,

    /// Check once before running kernels (including before uploading external
    /// streams to a GPU). Accepts only canonical contiguous offsets, and up
    /// to three bytes of optional padding after the last block.
    pub fn init(src: []const u8, elements: usize) Error!Stream {
        _ = try maxEncodedSize(elements);
        const blocks = elements / block_elems;
        const stream: Stream = .{ .bytes = src };
        var pos = (blocks + 1) * offset_bytes;
        if (src.len < pos or stream.offset(0) != pos) return error.InvalidBufferSize;
        for (1..blocks + 1) |i| {
            const next = stream.offset(i);
            if (next < pos or next > src.len) return error.InvalidBufferSize;
            if (!validBlock(src[pos..next])) return error.InvalidBufferSize;
            pos = next;
        }
        if (src.len - pos > 3) return error.InvalidBufferSize;
        return .{ .bytes = src[0..pos] };
    }

    fn offset(s: Stream, i: usize) usize {
        return std.mem.readInt(u32, s.bytes[i * offset_bytes ..][0..offset_bytes], .little);
    }

    pub fn block(s: Stream, i: usize) []const u8 {
        return s.bytes[s.offset(i)..s.offset(i + 1)];
    }
};

fn readPlanes(src: []const u8) [3]u32 {
    return .{
        std.mem.readInt(u32, src[0..4], .little),
        std.mem.readInt(u32, src[4..8], .little),
        std.mem.readInt(u32, src[8..12], .little),
    };
}

pub fn expand(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Decode a block obtained from a validated stream. Output lane type is u16
/// (native BF16 bits) or f32 (BF16 bits in the high half, low half zero).
pub fn unpackBlock(src: []const u8, dst: anytype) void {
    const T = @TypeOf(dst[0]);
    comptime if (T != u16 and T != f32) @compileError("LBF11 decode requires raw u16 or expanded f32 output");
    if (src.len == raw_bytes) {
        for (0..block_elems) |i| {
            const bits = std.mem.readInt(u16, src[2 * i ..][0..2], .little);
            dst[i] = if (T == u16) bits else expand(bits);
        }
        return;
    }
    var planes = readPlanes(src);
    const base = src[base_offset];
    var tail: usize = escape_offset;
    for (0..block_elems) |i| {
        const field: u16 = src[field_offset + i];
        const code = (planes[0] & 1) | ((planes[1] & 1) << 1) | ((planes[2] & 1) << 2);
        inline for (&planes) |*p| p.* >>= 1;
        const e = if (code != 7) base + code else blk: {
            const e = src[tail];
            tail += 1;
            break :blk e;
        };
        const bits = ((field & 0x80) << 8) | (@as(u16, @intCast(e)) << 7) | (field & 0x7f);
        dst[i] = if (T == u16) bits else expand(bits);
    }
}

pub fn decode(src: []const u8, dst: []u16) Error!void {
    return decodeInto(src, dst);
}

pub fn dequantRow(src: []const u8, dst: []f32) Error!void {
    return decodeInto(src, dst);
}

fn decodeInto(src: []const u8, dst: anytype) Error!void {
    const s = try Stream.init(src, dst.len);
    for (0..dst.len / block_elems) |i| unpackBlock(s.block(i), dst[i * block_elems ..][0..block_elems]);
}

test "parallel scratch records compact to the canonical stream and reject corrupt sizes" {
    const t = std.testing;
    var values: [2 * block_elems]u16 = @splat(0x7f81);
    values[3] = 0xffc7;
    values[31] = 0x8001;
    for (values[block_elems..], 0..) |*x, i| x.* = @intCast(i * 1937);
    var records: [2 * record_bytes]u8 = @splat(0x5a);
    for (0..2) |i| {
        const record = records[i * record_bytes ..][0..record_bytes];
        const len = packBlock(values[i * block_elems ..][0..block_elems], record[offset_bytes..]);
        std.mem.writeInt(u32, record[0..offset_bytes], @intCast(len), .little);
    }
    var expect: [records.len + offset_bytes]u8 = undefined;
    var result: [expect.len]u8 = undefined;
    const stream = try encode(&values, &expect);
    try t.expectEqualSlices(u8, stream, try compactRecords(&records, values.len, result[0..stream.len]));
    try t.expectError(error.InvalidBufferSize, compactRecords(&records, values.len, result[0 .. stream.len - 1]));
    records[0] += 1; // Length can't disagree with the bitplanes' escape count.
    try t.expectError(error.InvalidBufferSize, compactRecords(&records, values.len, &result));
}
