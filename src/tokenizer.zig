//! Native HF byte-level BPE for Qwen4 and DeepSeek-V4.1-Flash-1214.
//! Supports their exact Split + ByteLevel pipelines and standalone ByteLevel,
//! identity normalization, and literal added tokens. Does not apply chat
//! templating, automatic BOS/EOS, padding, or truncation.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;

const qwen_pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

const deepseek_numbers = "\\p{N}{1,3}";
const deepseek_cjk = "[一-龥\u{3040}-ゟ゠-ヿ]+";
const deepseek_words = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";

const Mode = enum { qwen, deepseek, gpt2, unsplit };
const Added = struct { content: []const u8, id: u32, normalized: bool };
const Pair = struct { left: u32, right: u32 };
const Merge = struct { rank: u32, id: u32 };
const IdByPiece = std.StringHashMapUnmanaged(u32);
const BytesById = std.AutoHashMapUnmanaged(u32, []const u8);
const MergeMap = std.AutoHashMapUnmanaged(Pair, Merge);

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    bytes_by_id: BytesById = .empty,
    id_by_piece: IdByPiece = .empty,
    max_piece_len: usize = 0,
    merges: MergeMap = .empty,
    byte_ids: [256]?u32 = @splat(null),
    added: []Added = &.{},
    added_offsets: [257]usize = @splat(0),
    has_added: [2]bool = @splat(false),
    mode: Mode,
    add_prefix_space: bool,

    /// The caller can release json_bytes immediately after init returns.
    /// Rejects tokenizer pipeline options not implemented by this byte-level tokenizer.
    pub fn init(allocator: Allocator, json_bytes: []const u8) !Tokenizer {
        const parsed = try std.json.parseFromSlice(Value, allocator, json_bytes, .{});
        defer parsed.deinit();
        const root = parsed.value;
        if (root != .object) return error.InvalidTokenizer;
        const normalizer = field(root, "normalizer");
        const normalizers = field(normalizer, "normalizers");
        if ((normalizer != .null and !(hasType(normalizer, "Sequence") and
            normalizers == .array and normalizers.array.items.len == 0)) or
            field(root, "truncation") != .null or field(root, "padding") != .null)
            return error.UnsupportedTokenizer;
        const post = field(root, "post_processor");
        if (post != .null and !hasType(post, "ByteLevel")) return error.UnsupportedTokenizer;
        if (!hasType(field(root, "decoder"), "ByteLevel")) return error.UnsupportedTokenizer;
        const pre = field(root, "pre_tokenizer");
        var split_mode: ?Mode = null;
        const byte_level = if (hasType(pre, "Sequence")) blk: {
            const parts = field(pre, "pretokenizers");
            if (parts != .array) return error.UnsupportedTokenizer;
            const items = parts.array.items;
            if (items.len == 2 and try isolatedSplit(items[0], qwen_pattern)) {
                split_mode = .qwen;
            } else if (items.len == 4 and try isolatedSplit(items[0], deepseek_numbers) and
                try isolatedSplit(items[1], deepseek_cjk) and try isolatedSplit(items[2], deepseek_words))
            {
                split_mode = .deepseek;
            } else return error.UnsupportedTokenizer;
            break :blk items[items.len - 1];
        } else pre;
        if (!hasType(byte_level, "ByteLevel")) return error.UnsupportedTokenizer;
        const prefix = try boolField(byte_level, "add_prefix_space", true);
        const use_regex = try boolField(byte_level, "use_regex", true);
        if (split_mode != null and (prefix or use_regex)) return error.UnsupportedTokenizer;

        const model = field(root, "model");
        if (!hasType(model, "BPE") or field(model, "unk_token") != .null or
            !nullOrEmpty(field(model, "continuing_subword_prefix")) or
            !nullOrEmpty(field(model, "end_of_word_suffix")) or
            try boolField(model, "byte_fallback", false)) return error.UnsupportedTokenizer;
        const dropout = field(model, "dropout");
        if (dropout != .null and !(dropout == .integer and dropout.integer == 0) and
            !(dropout == .float and dropout.float == 0)) return error.UnsupportedTokenizer;
        const ignore_merges = try boolField(model, "ignore_merges", false);
        const vocab = field(model, "vocab");
        const merges = field(model, "merges");
        const added = field(root, "added_tokens");
        if (vocab != .object or merges != .array or (added != .null and added != .array))
            return error.InvalidTokenizer;
        const added_len = if (added == .array) added.array.items.len else 0;
        const decode_capacity = std.math.cast(u32, @as(usize, vocab.object.count()) + added_len) orelse
            return error.InvalidTokenizer;

        var self: Tokenizer = .{
            .arena = std.heap.ArenaAllocator.init(allocator),
            .mode = split_mode orelse if (use_regex) .gpt2 else .unsplit,
            .add_prefix_space = prefix,
        };
        errdefer self.arena.deinit();
        const own = self.arena.allocator();
        try self.bytes_by_id.ensureTotalCapacity(own, decode_capacity);
        if (ignore_merges) try self.id_by_piece.ensureTotalCapacity(own, @intCast(vocab.object.count()));

        // The serialized vocabulary is already a hash map. Use it during loading,
        // retaining only decoded strings and numeric merge edges at runtime.
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(allocator);
        var entries = vocab.object.iterator();
        while (entries.next()) |entry| {
            const id = try tokenId(entry.value_ptr.*);
            const key = entry.key_ptr.*;
            if (key.len == 0 or self.bytes_by_id.contains(id)) return error.InvalidTokenizer;
            const mapped = try inverseBytes(allocator, &tmp, key);
            const raw = try own.dupe(u8, if (mapped) tmp.items else key);
            self.bytes_by_id.putAssumeCapacity(id, raw);
            if (mapped) {
                if (raw.len == 1) self.byte_ids[raw[0]] = id;
                if (ignore_merges) {
                    self.id_by_piece.putAssumeCapacity(raw, id);
                    self.max_piece_len = @max(self.max_piece_len, raw.len);
                }
            }
        }

        const merge_count = std.math.cast(u32, merges.array.items.len) orelse return error.InvalidTokenizer;
        try self.merges.ensureTotalCapacity(own, merge_count);
        for (merges.array.items, 0..) |row, rank| {
            const pieces = try mergePieces(row);
            const left = try tokenId(vocab.object.get(pieces[0]) orelse return error.InvalidTokenizer);
            const right = try tokenId(vocab.object.get(pieces[1]) orelse return error.InvalidTokenizer);
            tmp.clearRetainingCapacity();
            try tmp.appendSlice(allocator, pieces[0]);
            try tmp.appendSlice(allocator, pieces[1]);
            const merged = try tokenId(vocab.object.get(tmp.items) orelse return error.InvalidTokenizer);
            self.merges.putAssumeCapacity(.{ .left = left, .right = right }, .{
                .rank = @intCast(rank),
                .id = merged,
            });
        }

        if (added_len != 0) {
            self.added = try own.alloc(Added, added_len);
            for (added.array.items, self.added) |value, *out| {
                const content = field(value, "content");
                const id = try tokenId(field(value, "id"));
                if (content != .string or content.string.len == 0) return error.InvalidTokenizer;
                if (try boolField(value, "single_word", false) or try boolField(value, "lstrip", false) or
                    try boolField(value, "rstrip", false)) return error.UnsupportedTokenizer;
                const normalized = try boolField(value, "normalized", true);
                out.* = .{ .content = try own.dupe(u8, content.string), .id = id, .normalized = normalized };
                self.has_added[@intFromBool(normalized)] = true;
                self.added_offsets[@as(usize, content.string[0]) + 1] += 1;
                const mapped = try inverseBytes(allocator, &tmp, content.string);
                self.bytes_by_id.putAssumeCapacity(id, if (mapped) try own.dupe(u8, tmp.items) else out.content);
            }
            for (1..self.added_offsets.len) |i| self.added_offsets[i] += self.added_offsets[i - 1];
            std.mem.sort(Added, self.added, {}, addedLessThan);
        }
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Encode valid UTF-8, including explicitly present added/special tokens.
    /// The returned slice is owned by the caller and freed with allocator.
    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var work: EncodeWork = .{ .allocator = allocator };
        defer work.deinit();
        try self.encodeAdded(&work, text, false);
        return work.ids.toOwnedSlice(allocator);
    }

    /// Encode plain payload text without matching special/added control tokens
    /// (`allow_special = false`). Prevents user/tool/code content containing
    /// literal `<think>`, `<tool_call>`, or `<|im_end|>` from emitting special IDs.
    pub fn encodeNoSpecial(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var work: EncodeWork = .{ .allocator = allocator };
        defer work.deinit();
        try self.encodePlain(&work, text);
        return work.ids.toOwnedSlice(allocator);
    }

    /// Borrow the raw decoded bytes until deinit. May be partial UTF-8;
    /// append adjacent pieces before validating. Unknown IDs return empty.
    pub fn piece(self: *const Tokenizer, id: u32) []const u8 {
        return self.bytes_by_id.get(id) orelse "";
    }

    /// Decode like AutoTokenizer with skip_special_tokens=false and no cleanup.
    /// Unknown IDs are ignored; incomplete/malformed UTF-8 is replaced, after
    /// joining the bytes of all tokens. The caller frees the returned slice.
    pub fn decode(self: *const Tokenizer, allocator: Allocator, ids: []const u32) ![]u8 {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(allocator);
        for (ids) |id| try bytes.appendSlice(allocator, self.piece(id));
        if (std.unicode.utf8ValidateSlice(bytes.items)) return bytes.toOwnedSlice(allocator);
        return lossyUtf8(allocator, bytes.items);
    }

    fn encodeAdded(self: *const Tokenizer, work: *EncodeWork, text: []const u8, comptime normalized: bool) !void {
        var start: usize = 0;
        var pos: usize = 0;
        if (self.has_added[@intFromBool(normalized)]) {
            while (pos < text.len) {
                const key: usize = text[pos];
                // Longest match at the leftmost position, before pretokenization.
                for (self.added[self.added_offsets[key]..self.added_offsets[key + 1]]) |token| {
                    if (token.normalized != normalized or !std.mem.startsWith(u8, text[pos..], token.content)) continue;
                    if (normalized) try self.encodePlain(work, text[start..pos]) else try self.encodeAdded(work, text[start..pos], true);
                    try work.ids.append(work.allocator, token.id);
                    pos += token.content.len;
                    start = pos;
                    break;
                } else pos += 1;
            }
        }
        if (normalized) try self.encodePlain(work, text[start..]) else try self.encodeAdded(work, text[start..], true);
    }

    fn encodePlain(self: *const Tokenizer, work: *EncodeWork, text: []const u8) !void {
        if (text.len == 0) return;
        var plain = text;
        if (self.add_prefix_space and text[0] != ' ') {
            work.prefixed.clearRetainingCapacity();
            try work.prefixed.append(work.allocator, ' ');
            try work.prefixed.appendSlice(work.allocator, text);
            plain = work.prefixed.items;
        }
        if (self.mode == .deepseek) {
            var splitter: DeepseekPieces = .{ .rest = plain };
            while (splitter.next()) |bytes| try self.encodePiece(work, bytes);
            return;
        }
        while (plain.len > 0) {
            const end = switch (self.mode) {
                .unsplit => plain.len,
                .qwen => nextPiece(plain, .qwen),
                .gpt2 => nextPiece(plain, .gpt2),
                .deepseek => unreachable,
            };
            try self.encodePiece(work, plain[0..end]);
            plain = plain[end..];
        }
    }

    fn encodePiece(self: *const Tokenizer, work: *EncodeWork, bytes: []const u8) !void {
        const alloc = work.allocator;
        // The GPT-2 byte alphabet is bijective: lookup in raw bytes is equivalent
        // to lookup after mapping each byte to its synthetic Unicode code point.
        if (bytes.len <= self.max_piece_len) {
            if (self.id_by_piece.get(bytes)) |id| return work.ids.append(alloc, id);
        }
        if (bytes.len == 1) {
            if (self.byte_ids[bytes[0]]) |id| try work.ids.append(alloc, id);
            return;
        }
        work.nodes.clearRetainingCapacity();
        try work.nodes.ensureTotalCapacity(alloc, bytes.len);
        for (bytes) |b| {
            // No unk/fallback: HF drops bytes absent from an incomplete vocab.
            const id = self.byte_ids[b] orelse continue;
            const i = work.nodes.items.len;
            work.nodes.appendAssumeCapacity(.{ .id = id, .prev = if (i == 0) end_node else i - 1, .next = i + 1 });
        }
        const nodes = work.nodes.items;
        if (nodes.len == 0) return;
        nodes[nodes.len - 1].next = end_node;
        for (0..nodes.len - 1) |i| try self.queueMerge(work, i);

        // Rank first, then the original left position. Only adjacent edges
        // affected by a merge are requeued (O(n log n) for long pieces).
        while (work.queue.pop()) |edge| {
            const left = &nodes[edge.pos];
            if (left.next == end_node) continue; // tail or removed node
            const right = &nodes[left.next];
            const current = self.merges.get(.{ .left = left.id, .right = right.id }) orelse continue;
            if (current.id != edge.merge.id) continue; // stale queue entry, as in HF BPE
            left.id = current.id;
            left.next = right.next;
            right.next = end_node;
            if (left.next != end_node) nodes[left.next].prev = edge.pos;
            if (left.prev != end_node) try self.queueMerge(work, left.prev);
            try self.queueMerge(work, edge.pos);
        }
        var i: usize = 0;
        while (i != end_node) : (i = nodes[i].next) try work.ids.append(alloc, nodes[i].id);
    }

    fn queueMerge(self: *const Tokenizer, work: *EncodeWork, i: usize) !void {
        const nodes = work.nodes.items;
        const next = nodes[i].next;
        if (next == end_node) return;
        if (self.merges.get(.{ .left = nodes[i].id, .right = nodes[next].id })) |merge| {
            try work.queue.push(work.allocator, .{ .merge = merge, .pos = i });
        }
    }
};

const end_node = std.math.maxInt(usize);
const Node = struct { id: u32, prev: usize, next: usize };
const Edge = struct { merge: Merge, pos: usize };
const Queue = std.PriorityQueue(Edge, void, compareEdges);
const EncodeWork = struct {
    allocator: Allocator,
    ids: std.ArrayList(u32) = .empty,
    nodes: std.ArrayList(Node) = .empty,
    queue: Queue = .empty,
    prefixed: std.ArrayList(u8) = .empty,

    fn deinit(self: *EncodeWork) void {
        self.ids.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
        self.queue.deinit(self.allocator);
        self.prefixed.deinit(self.allocator);
    }
};

fn compareEdges(_: void, a: Edge, b: Edge) std.math.Order {
    return if (a.merge.rank == b.merge.rank) std.math.order(a.pos, b.pos) else std.math.order(a.merge.rank, b.merge.rank);
}

fn addedLessThan(_: void, a: Added, b: Added) bool {
    return if (a.content[0] != b.content[0]) a.content[0] < b.content[0] else a.content.len > b.content.len;
}

fn field(value: Value, name: []const u8) Value {
    return if (value == .object) value.object.get(name) orelse .null else .null;
}

fn sameString(value: Value, expected: []const u8) bool {
    return value == .string and std.mem.eql(u8, value.string, expected);
}

fn hasType(value: Value, name: []const u8) bool {
    return sameString(field(value, "type"), name);
}

fn isolatedSplit(split: Value, pattern: []const u8) !bool {
    return hasType(split, "Split") and sameString(field(split, "behavior"), "Isolated") and
        !try boolField(split, "invert", false) and
        sameString(field(field(split, "pattern"), "Regex"), pattern);
}

fn nullOrEmpty(value: Value) bool {
    return value == .null or sameString(value, "");
}

fn boolField(value: Value, key: []const u8, default: bool) !bool {
    const v = field(value, key);
    return switch (v) {
        .null => default,
        .bool => v.bool,
        else => error.InvalidTokenizer,
    };
}

fn tokenId(v: Value) !u32 {
    if (v != .integer) return error.InvalidTokenizer;
    return std.math.cast(u32, v.integer) orelse error.InvalidTokenizer;
}

fn mergePieces(value: Value) ![2][]const u8 {
    switch (value) {
        .string => {
            var parts = std.mem.splitScalar(u8, value.string, ' ');
            const left = parts.next() orelse return error.InvalidTokenizer;
            const right = parts.next() orelse return error.InvalidTokenizer;
            if (left.len == 0 or right.len == 0 or parts.next() != null) return error.InvalidTokenizer;
            return .{ left, right };
        },
        .array => {
            if (value.array.items.len != 2) return error.InvalidTokenizer;
            const a, const b = value.array.items[0..2].*;
            if (a != .string or b != .string) return error.InvalidTokenizer;
            return .{ a.string, b.string };
        },
        else => return error.InvalidTokenizer,
    }
}

fn isVisibleByte(c: u21) bool {
    return (c >= 33 and c <= 126) or (c >= 161 and c <= 172) or (c >= 174 and c <= 255);
}

const extra_bytes = blk: {
    var result: [68]u8 = undefined;
    var i: usize = 0;
    for (0..256) |b| {
        if (!isVisibleByte(@intCast(b))) {
            result[i] = @intCast(b);
            i += 1;
        }
    }
    break :blk result;
};

/// HF ByteLevel falls back to the original token if *any* code point is
/// outside the byte alphabet, rather than only falling back on that character.
fn inverseBytes(allocator: Allocator, tmp: *std.ArrayList(u8), token: []const u8) !bool {
    tmp.clearRetainingCapacity();
    try tmp.ensureTotalCapacity(allocator, token.len);
    var iter = (try std.unicode.Utf8View.init(token)).iterator();
    while (iter.nextCodepoint()) |c| {
        const b = if (isVisibleByte(c)) @as(u8, @intCast(c)) else if (c >= 256 and c - 256 < extra_bytes.len)
            extra_bytes[c - 256]
        else
            return false;
        tmp.appendAssumeCapacity(b);
    }
    return true;
}

fn lossyUtf8(allocator: Allocator, bytes: []const u8) ![]u8 {
    var output: std.ArrayList(u8) = .empty;
    errdefer output.deinit(allocator);
    var i: usize = 0;
    while (i < bytes.len) {
        const first = bytes[i];
        const width: usize = if (first < 0x80) 1 else if (first >= 0xc2 and first <= 0xdf) 2 else if (first >= 0xe0 and first <= 0xef) 3 else if (first >= 0xf0 and first <= 0xf4) 4 else 0;
        var used: usize = 1;
        while (used < width and i + used < bytes.len) : (used += 1) {
            const lo: u8 = if (used == 1 and first == 0xe0) 0xa0 else if (used == 1 and first == 0xf0) 0x90 else 0x80;
            const hi: u8 = if (used == 1 and first == 0xed) 0x9f else if (used == 1 and first == 0xf4) 0x8f else 0xbf;
            const b = bytes[i + used];
            if (b < lo or b > hi) break;
        }
        // One replacement for each maximal prefix of a well-formed sequence.
        try output.appendSlice(allocator, if (used == width) bytes[i..][0..used] else "\u{fffd}");
        i += used;
    }
    return output.toOwnedSlice(allocator);
}

const Kind = enum(u3) { other, letter, mark, number, space, line };
const Char = struct { kind: Kind, len: usize, cp: u21 };

fn charAt(text: []const u8, i: usize) Char {
    if (i == text.len) return .{ .kind = .other, .len = 0, .cp = 0 };
    const first = text[i];
    if (first < 128) return .{
        .len = 1,
        .cp = first,
        .kind = switch (first) {
            'a'...'z', 'A'...'Z' => .letter,
            '0'...'9' => .number,
            '\r', '\n' => .line,
            '\t', 0x0b, 0x0c, ' ' => .space,
            else => .other,
        },
    };
    const len = std.unicode.utf8ByteSequenceLength(first) catch unreachable;
    const cp = std.unicode.utf8Decode(text[i..][0..len]) catch unreachable;
    return .{ .len = len, .kind = unicodeKind(cp), .cp = cp };
}

fn whitespace(k: Kind) bool {
    return k == .space or k == .line;
}

fn letters(k: Kind, comptime mode: Mode) bool {
    return k == .letter or (mode == .qwen and k == .mark);
}

fn punctuation(k: Kind, comptime mode: Mode) bool {
    return !whitespace(k) and !letters(k, mode) and k != .number;
}

fn contraction(text: []const u8, case_insensitive: bool) usize {
    if (text[0] != '\'') return 0;
    if (case_insensitive and std.mem.startsWith(u8, text[1..], "ſ")) return 3;
    for ([_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" }) |ending| {
        if (text.len <= ending.len) continue;
        const slice = text[1..][0..ending.len];
        if (if (case_insensitive) std.ascii.eqlIgnoreCase(slice, ending) else std.mem.eql(u8, slice, ending))
            return 1 + ending.len;
    }
    return 0;
}

/// Ordered alternatives of the exact Split regex, on validated UTF-8.
/// Both patterns cover all input, so Isolated always matches at the cursor.
fn nextPiece(text: []const u8, comptime mode: Mode) usize {
    const contracted = contraction(text, mode == .qwen);
    if (contracted != 0) return contracted;

    const first = charAt(text, 0);
    var pos: usize = 0;
    if (mode == .qwen) {
        // Greedy optional prefix may itself be a combining mark.
        if (first.kind != .letter and first.kind != .number and first.kind != .line and
            letters(charAt(text, first.len).kind, mode)) pos = first.len;
    } else if (text[0] == ' ') pos = 1;
    var cur = charAt(text, pos);
    if (cur.len != 0 and letters(cur.kind, mode)) {
        while (cur.len != 0 and letters(cur.kind, mode)) : (cur = charAt(text, pos)) pos += cur.len;
        return pos;
    }
    if (cur.kind == .number) {
        if (mode == .qwen) return first.len; // a single \p{N}, no prefix
        while (cur.kind == .number) : (cur = charAt(text, pos)) pos += cur.len;
        return pos;
    }

    pos = if (text[0] == ' ') 1 else 0;
    cur = charAt(text, pos);
    if (cur.len != 0 and punctuation(cur.kind, mode)) {
        while (cur.len != 0 and punctuation(cur.kind, mode)) : (cur = charAt(text, pos)) pos += cur.len;
        if (mode == .qwen) while (cur.kind == .line) : (cur = charAt(text, pos)) {
            pos += cur.len;
        };
        return pos;
    }

    pos = 0;
    var last: usize = 0;
    var last_line_end: usize = 0;
    cur = first;
    while (whitespace(cur.kind)) : (cur = charAt(text, pos)) {
        last = pos;
        pos += cur.len;
        if (cur.kind == .line) last_line_end = pos;
    }
    if (mode == .qwen and last_line_end != 0) return last_line_end; // \s*[\r\n]+
    // \s+(?!\S) consumes all trailing whitespace, otherwise backs off one
    // character so the next alternative can attach it to the following piece.
    return if (pos == text.len or last == 0) pos else last;
}

const DeepseekPieces = struct {
    rest: []const u8,
    region_len: usize = 0,

    fn next(self: *DeepseekPieces) ?[]const u8 {
        if (self.rest.len == 0) return null;
        if (self.region_len == 0) self.region_len = deepseekRegion(self.rest);
        const region = self.rest[0..self.region_len];
        var end = deepseekWordMatch(region);
        if (end == 0) {
            // Isolated keeps each maximal gap between regex matches intact.
            end = charAt(region, 0).len;
            while (end < region.len and deepseekWordMatch(region[end..]) == 0) {
                end += charAt(region, end).len;
            }
        }
        const bytes = region[0..end];
        self.region_len -= end;
        self.rest = self.rest[end..];
        return bytes;
    }
};

const DeepseekRegion = enum { number, cjk, other };

fn deepseekRegionKind(c: Char) DeepseekRegion {
    if (c.kind == .number) return .number;
    return switch (c.cp) {
        0x4e00...0x9fa5, 0x3040...0x30ff => .cjk,
        else => .other,
    };
}

/// The numeric and literal CJK classes are disjoint, so their two Isolated
/// splits can be scanned together. The word regex then sees only each region.
fn deepseekRegion(text: []const u8) usize {
    const first = charAt(text, 0);
    const kind = deepseekRegionKind(first);
    var pos = first.len;
    var count: usize = 1;
    while (pos < text.len and (kind != .number or count < 3)) : (count += 1) {
        const next = charAt(text, pos);
        if (deepseekRegionKind(next) != kind) break;
        pos += next.len;
    }
    return pos;
}

fn isLetterOrMark(c: Char) bool {
    return c.kind == .letter or c.kind == .mark;
}

/// Length of an anchored match of DeepSeek's third Split, or zero if none.
fn deepseekWordMatch(text: []const u8) usize {
    const first = charAt(text, 0);
    // The first alternative allows exactly one ASCII punctuation/symbol
    // before an ASCII-letter run (not before arbitrary Unicode letters).
    if (first.cp < 128 and isPunctOrSymbol(first.cp) and text.len > 1 and std.ascii.isAlphabetic(text[1])) {
        var pos: usize = 2;
        while (pos < text.len and std.ascii.isAlphabetic(text[pos])) : (pos += 1) {}
        return pos;
    }

    // The optional prefix can itself be a mark. Greedy choice only holds
    // if a letter/mark follows; otherwise the unprefixed branch can match.
    var pos: usize = 0;
    if (first.kind != .letter and first.kind != .line and !isPunctOrSymbol(first.cp) and
        isLetterOrMark(charAt(text, first.len))) pos = first.len;
    var cur = charAt(text, pos);
    while (isLetterOrMark(cur)) : (cur = charAt(text, pos)) pos += cur.len;
    if (pos != 0) return pos;

    pos = if (first.cp == ' ') 1 else 0;
    cur = charAt(text, pos);
    if (isPunctOrSymbol(cur.cp)) {
        while (isPunctOrSymbol(cur.cp)) : (cur = charAt(text, pos)) pos += cur.len;
        while (cur.kind == .line) : (cur = charAt(text, pos)) pos += cur.len;
        return pos;
    }

    pos = 0;
    var last: usize = 0;
    var last_line_end: usize = 0;
    cur = first;
    while (whitespace(cur.kind)) : (cur = charAt(text, pos)) {
        last = pos;
        pos += cur.len;
        if (cur.kind == .line) last_line_end = pos;
    }
    if (last_line_end != 0) return last_line_end;
    return if (pos == text.len or last == 0) pos else last;
}

const tiny_tokenizer =
    \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},
    \\ "decoder":{"type":"ByteLevel"},
    \\ "added_tokens":[{"id":100,"content":"<x>","normalized":false,"special":true},
    \\                 {"id":101,"content":"<x>!","normalized":false},
    \\                 {"id":4294967295,"content":"Ġ😀"}],
    \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3,"bc":4,"aa":5,
    \\                               "Ã":6,"©":7,"ÿ":8,"â":9,"Ĥ":10,"Ġ":11,"Ā":12},
    \\          "merges":[["b","c"],["a","b"],["a","a"]]}}
;

fn expectEncode(t: *const Tokenizer, alloc: Allocator, text: []const u8, ids: []const u32) !void {
    const actual = try t.encode(alloc, text);
    defer alloc.free(actual);
    try std.testing.expectEqualSlices(u32, ids, actual);
}

fn expectDecode(t: *const Tokenizer, alloc: Allocator, ids: []const u32, text: []const u8) !void {
    const actual = try t.decode(alloc, ids);
    defer alloc.free(actual);
    try std.testing.expectEqualStrings(text, actual);
}

fn tokenizerLifetimeTest(alloc: Allocator) !void {
    var t = blk: {
        const source = try alloc.dupe(u8, tiny_tokenizer);
        defer alloc.free(source);
        break :blk try Tokenizer.init(alloc, source);
    };
    defer t.deinit();
    try expectEncode(&t, alloc, "abcaaaaa<x>!é<x>Ġ😀\x00", &.{ 0, 4, 5, 5, 0, 101, 6, 7, 100, 4294967295, 12 });
    try expectDecode(&t, alloc, &.{ 0, 4, 5, 5, 0, 101, 6, 7, 100, 4294967295, 12 }, "abcaaaaa<x>!é<x>Ġ😀\x00");
    try expectDecode(&t, alloc, &.{ 9, 10, 0, 123456, 8, 6 }, "�a��");
    try expectEncode(&t, alloc, "", &.{});
    try expectDecode(&t, alloc, &.{}, "");
    try std.testing.expectError(error.InvalidUtf8, t.encode(alloc, "\xff"));
}

test "BPE ranks, leftmost ties, added tokens, byte decoder and ownership" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, tokenizerLifetimeTest, .{});
}

test "ignore_merges uses vocabulary hit per pretoken, not arbitrary longest prefix" {
    const config =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":true},
        \\ "decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","ignore_merges":true,
        \\          "vocab":{"Ġ":0,"a":1,"b":2,"Ġab":3,"ab":4,"!":5,"Ġab!":6},"merges":[]}}
    ;
    const alloc = std.testing.allocator;
    var t = try Tokenizer.init(alloc, config);
    defer t.deinit();
    try expectEncode(&t, alloc, "ab! abab", &.{ 3, 5, 0, 1, 2, 1, 2 });
    try expectDecode(&t, alloc, &.{ 3, 5 }, " ab!");
}

test "invalid and unsupported configurations fail rather than silently changing the pipeline" {
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.init(alloc, "[]"));
    try std.testing.expectError(error.UnsupportedTokenizer, Tokenizer.init(alloc, "{\"normalizer\":{\"type\":\"NFC\"}}"));
    const missing_merge =
        \\{"pre_tokenizer":{"type":"ByteLevel"},"decoder":{"type":"ByteLevel"},
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":["a b"]}}
    ;
    try std.testing.expectError(error.InvalidTokenizer, Tokenizer.init(alloc, missing_merge));
}

fn expectPieces(text: []const u8, expected: []const []const u8) !void {
    var rest = text;
    for (expected) |piece| {
        try std.testing.expect(rest.len > 0);
        const end = nextPiece(rest, .qwen);
        try std.testing.expectEqualStrings(piece, rest[0..end]);
        rest = rest[end..];
    }
    try std.testing.expectEqualStrings("", rest);
}

test "Qwen Split alternatives match HF pretoken boundaries" {
    try expectPieces("One'S we'Re it'ſ!\r\n  \t\r\n  x", &.{ "One", "'S", " we", "'Re", " it", "'ſ", "!\r\n", "  \t\r\n", " ", " x" });
    try expectPieces("á́ ́a ٢٣ 𑯀 🐈‍🦺\r→", &.{ "á́", " ́a", " ", "٢", "٣", " 𑯀", " 🐈‍🦺\r", "→" });
    try expectPieces("\t\tword\u{a0}\u{a0}next\u{2028}\u{2029}", &.{ "\t", "\tword", "\u{a0}", "\u{a0}next", "\u{2028}\u{2029}" });
    try expectPieces("#Coding123 ½Ⅳ〇\n\t \n \n end   ", &.{ "#Coding", "1", "2", "3", " ", "½", "Ⅳ", "〇", "\n\t \n \n", " end", "   " });
    try expectPieces("́!́😀́", &.{ "́", "!́", "😀́" });
}

test "DeepSeek Isolated splits match HF boundaries including unmatched gaps" {
    const cases = [_]struct { text: []const u8, pieces: []const []const u8 }{
        .{ .text = "123456789xyz 一二三四二十五 ①②③④½ 𐧰𐧱𐧲𐧳", .pieces = &.{ "123", "456", "789", "xyz", " ", "一二三四二十五", " ", "①②③", "④½", " ", "𐧰𐧱𐧲", "𐧳" } },
        .{ .text = "漢字こんにちは゛\u{3040}・漢", .pieces = &.{ "漢字こんにちは", "゛", "\u{3040}", "・", "漢" } },
        .{ .text = "abc#Foo a#$F! 😃hello\r\n", .pieces = &.{ "abc", "#Foo", " a", "#$", "F", "!", " 😃", "hello", "\r\n" } },
        .{ .text = "⚙️©a-a_b \x00x a\x00b \u{200d}b", .pieces = &.{ "⚙", "️", "©", "a", "-a", "_b", " ", "\x00x", " a", "\x00b", " ", "\u{200d}b" } },
        .{ .text = "a  \u{85}\u{1680}\u{2028}\n  b", .pieces = &.{ "a", "  \u{85}\u{1680}\u{2028}\n", " ", " b" } },
        .{ .text = "\u{0378}\u{200d}\x1c #foó #é 𠀀龦 #foo中文é", .pieces = &.{ "\u{0378}\u{200d}\x1c", " #", "foó", " #", "é", " 𠀀龦", " #", "foo", "中文", "é" } },
    };
    for (cases) |case| {
        var splitter: DeepseekPieces = .{ .rest = case.text };
        for (case.pieces) |expected| try std.testing.expectEqualStrings(expected, splitter.next() orelse return error.MissingPiece);
        try std.testing.expectEqual(@as(?[]const u8, null), splitter.next());
    }
}

test "DeepSeek tokenizer.json IDs from HF DeepSeek-V4.1-Flash-1214" {
    // Keep only the real vocab entries and ranked BPE edges used by these
    // examples. Also put the added tokens in the reduced vocab to preserve
    // their original IDs if the fixture is loaded with HF Tokenizers.
    const config =
        \\{"normalizer":{"type":"Sequence","normalizers":[]},
        \\ "pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\   {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        \\   {"type":"Split","pattern":{"Regex":"[一-龥\u3040-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},
        \\   {"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},
        \\    "behavior":"Isolated","invert":false},
        \\   {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},
        \\ "post_processor":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":false,"use_regex":true},
        \\ "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        \\ "added_tokens":[
        \\   {"id":0,"content":"<｜begin▁of▁sentence｜>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        \\   {"id":128821,"content":"<think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":false},
        \\   {"id":128822,"content":"</think>","single_word":false,"lstrip":false,"rstrip":false,"normalized":true,"special":false},
        \\   {"id":129264,"content":"<｜deepseek_image｜>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}],
        \\ "model":{"type":"BPE",
        \\   "vocab":{"!":3,"#":5,"1":19,"2":20,"3":21,"4":22,"a":67,"c":69,"f":72,"o":81,"x":90,
        \\            "©":105,"¸":119,"¼":123,"Ã":130,"ä":163,"æ":165,"ï":174,"ð":175,"Ċ":201,"č":204,
        \\            "Ġ":223,"Ĥ":227,"ĩ":232,"ĳ":242,"Ĵ":243,"ĵ":244,"Ķ":245,"ĸ":247,"Ļ":250,"Ł":256,
        \\            "Ń":258,"Ġc":274,"ä¸":275,"ï¼":286,"æĸ":417,"ä¸Ń":525,"Ã©":619,"12":736,"æĸĩ":978,
        \\            "af":2797,"ðŁ":3574,"fo":5175,"123":6895,"ï¼ĳ":14771,"ï¼Ĵ":18237,"ä¸Ńæĸĩ":21134,
        \\            "ï¼ĵ":25081,"ï¼Ķ":33095,"Ġcaf":34529,"foo":40897,"ĠcafÃ©":57664,"ðŁĻ":80300,
        \\            "ï¼ĳï¼Ĵ":127167,"<｜begin▁of▁sentence｜>":0,"<think>":128821,"</think>":128822,
        \\            "<｜deepseek_image｜>":129264},
        \\   "merges":[["Ġ","c"],["ä","¸"],["ï","¼"],["æ","ĸ"],["ä¸","Ń"],["Ã","©"],["1","2"],
        \\             ["æĸ","ĩ"],["a","f"],["ð","Ł"],["f","o"],["12","3"],["ï¼","ĳ"],["ï¼","Ĵ"],
        \\             ["ä¸Ń","æĸĩ"],["ï¼","ĵ"],["ï¼","Ķ"],["Ġc","af"],["fo","o"],["Ġcaf","Ã©"],
        \\             ["ðŁ","Ļ"],["ï¼ĳ","ï¼Ĵ"]]}}
    ;
    const alloc = std.testing.allocator;
    var t = try Tokenizer.init(alloc, config);
    defer t.deinit();
    try expectEncode(&t, alloc, "#fooé1234中文!", &.{ 5, 40897, 619, 6895, 22, 21134, 3 });
    const special_text = "<｜begin▁of▁sentence｜>🙂<think> １２３４</think>\r\n";
    const special_ids = &.{ 0, 80300, 227, 128821, 223, 127167, 25081, 33095, 128822, 204, 201 };
    try expectEncode(&t, alloc, special_text, special_ids);
    try expectDecode(&t, alloc, special_ids, special_text);
    try expectEncode(&t, alloc, "x<｜deepseek_image｜> café", &.{ 90, 129264, 57664 });
    try std.testing.expectEqualSlices(u8, "\xf0\x9f\x99", t.piece(80300));
    try std.testing.expectEqualSlices(u8, "\x82", t.piece(227));
    try std.testing.expectEqualStrings("<think>", t.piece(128821));
    try std.testing.expectEqualStrings("", t.piece(999999));
}

test "Qwen tokenizer.json Split and legacy merge rows" {
    const config =
        \\{"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        \\   {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
        \\    "behavior":"Isolated","invert":false},
        \\   {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
        \\ "decoder":{"type":"ByteLevel"},"post_processor":{"type":"ByteLevel"},
        \\ "added_tokens":[{"id":11,"content":"<|end|>","normalized":false,"special":true}],
        \\ "model":{"type":"BPE","ignore_merges":true,
        \\          "vocab":{"Ġ12":0,"Ġ":1,"1":2,"2":3,"#foo":4,"a":5,"b":6,"ab":7},"merges":["a b"]}}
    ;
    const alloc = std.testing.allocator;
    var t = try Tokenizer.init(alloc, config);
    defer t.deinit();
    try expectEncode(&t, alloc, " 12#foo<|end|>aba", &.{ 1, 2, 3, 4, 11, 7, 5 });
    try expectDecode(&t, alloc, &.{ 1, 2, 3, 4, 11, 7, 5 }, " 12#foo<|end|>aba");
}

fn unicodeKind(cp: u21) Kind {
    // Unicode White_Space, excluding the ASCII cases in charAt.
    switch (cp) {
        0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028...0x2029, 0x202f, 0x205f, 0x3000 => return .space,
        else => {},
    }
    var lo: usize = 0;
    var hi: usize = unicode_ranges.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const range = unicode_ranges[mid];
        if (cp < range.lo) hi = mid else if (cp > range.hi) lo = mid + 1 else return range.kind;
    }
    return .other;
}

// Unicode 16.0.0 General_Category P/S, folded into adjacent ranges and
// checked against HF Tokenizers' Oniguruma regex tables. The Unicode license
// below also applies to these ranges.
fn isPunctOrSymbol(cp: u21) bool {
    if (cp < 128) return std.ascii.isPunctuation(@intCast(cp));
    return switch (cp) {
        0xa1...0xa9,
        0xab...0xac,
        0xae...0xb1,
        0xb4,
        0xb6...0xb8,
        0xbb,
        0xbf,
        0xd7,
        0xf7,
        0x2c2...0x2c5,
        0x2d2...0x2df,
        0x2e5...0x2eb,
        0x2ed,
        0x2ef...0x2ff,
        0x375,
        0x37e,
        0x384...0x385,
        0x387,
        0x3f6,
        0x482,
        0x55a...0x55f,
        0x589...0x58a,
        0x58d...0x58f,
        0x5be,
        0x5c0,
        0x5c3,
        0x5c6,
        0x5f3...0x5f4,
        0x606...0x60f,
        0x61b,
        0x61d...0x61f,
        0x66a...0x66d,
        0x6d4,
        0x6de,
        0x6e9,
        0x6fd...0x6fe,
        0x700...0x70d,
        0x7f6...0x7f9,
        0x7fe...0x7ff,
        0x830...0x83e,
        0x85e,
        0x888,
        0x964...0x965,
        0x970,
        0x9f2...0x9f3,
        0x9fa...0x9fb,
        0x9fd,
        0xa76,
        0xaf0...0xaf1,
        0xb70,
        0xbf3...0xbfa,
        0xc77,
        0xc7f,
        0xc84,
        0xd4f,
        0xd79,
        0xdf4,
        0xe3f,
        0xe4f,
        0xe5a...0xe5b,
        0xf01...0xf17,
        0xf1a...0xf1f,
        0xf34,
        0xf36,
        0xf38,
        0xf3a...0xf3d,
        0xf85,
        0xfbe...0xfc5,
        0xfc7...0xfcc,
        0xfce...0xfda,
        0x104a...0x104f,
        0x109e...0x109f,
        0x10fb,
        0x1360...0x1368,
        0x1390...0x1399,
        0x1400,
        0x166d...0x166e,
        0x169b...0x169c,
        0x16eb...0x16ed,
        0x1735...0x1736,
        0x17d4...0x17d6,
        0x17d8...0x17db,
        0x1800...0x180a,
        0x1940,
        0x1944...0x1945,
        0x19de...0x19ff,
        0x1a1e...0x1a1f,
        0x1aa0...0x1aa6,
        0x1aa8...0x1aad,
        0x1b4e...0x1b4f,
        0x1b5a...0x1b6a,
        0x1b74...0x1b7f,
        0x1bfc...0x1bff,
        0x1c3b...0x1c3f,
        0x1c7e...0x1c7f,
        0x1cc0...0x1cc7,
        0x1cd3,
        0x1fbd,
        0x1fbf...0x1fc1,
        0x1fcd...0x1fcf,
        0x1fdd...0x1fdf,
        0x1fed...0x1fef,
        0x1ffd...0x1ffe,
        0x2010...0x2027,
        0x2030...0x205e,
        0x207a...0x207e,
        0x208a...0x208e,
        0x20a0...0x20c0,
        0x2100...0x2101,
        0x2103...0x2106,
        0x2108...0x2109,
        0x2114,
        0x2116...0x2118,
        0x211e...0x2123,
        0x2125,
        0x2127,
        0x2129,
        0x212e,
        0x213a...0x213b,
        0x2140...0x2144,
        0x214a...0x214d,
        0x214f,
        0x218a...0x218b,
        0x2190...0x2429,
        0x2440...0x244a,
        0x249c...0x24e9,
        0x2500...0x2775,
        0x2794...0x2b73,
        0x2b76...0x2b95,
        0x2b97...0x2bff,
        0x2ce5...0x2cea,
        0x2cf9...0x2cfc,
        0x2cfe...0x2cff,
        0x2d70,
        0x2e00...0x2e2e,
        0x2e30...0x2e5d,
        0x2e80...0x2e99,
        0x2e9b...0x2ef3,
        0x2f00...0x2fd5,
        0x2ff0...0x2fff,
        0x3001...0x3004,
        0x3008...0x3020,
        0x3030,
        0x3036...0x3037,
        0x303d...0x303f,
        0x309b...0x309c,
        0x30a0,
        0x30fb,
        0x3190...0x3191,
        0x3196...0x319f,
        0x31c0...0x31e5,
        0x31ef,
        0x3200...0x321e,
        0x322a...0x3247,
        0x3250,
        0x3260...0x327f,
        0x328a...0x32b0,
        0x32c0...0x33ff,
        0x4dc0...0x4dff,
        0xa490...0xa4c6,
        0xa4fe...0xa4ff,
        0xa60d...0xa60f,
        0xa673,
        0xa67e,
        0xa6f2...0xa6f7,
        0xa700...0xa716,
        0xa720...0xa721,
        0xa789...0xa78a,
        0xa828...0xa82b,
        0xa836...0xa839,
        0xa874...0xa877,
        0xa8ce...0xa8cf,
        0xa8f8...0xa8fa,
        0xa8fc,
        0xa92e...0xa92f,
        0xa95f,
        0xa9c1...0xa9cd,
        0xa9de...0xa9df,
        0xaa5c...0xaa5f,
        0xaa77...0xaa79,
        0xaade...0xaadf,
        0xaaf0...0xaaf1,
        0xab5b,
        0xab6a...0xab6b,
        0xabeb,
        0xfb29,
        0xfbb2...0xfbc2,
        0xfd3e...0xfd4f,
        0xfdcf,
        0xfdfc...0xfdff,
        0xfe10...0xfe19,
        0xfe30...0xfe52,
        0xfe54...0xfe66,
        0xfe68...0xfe6b,
        0xff01...0xff0f,
        0xff1a...0xff20,
        0xff3b...0xff40,
        0xff5b...0xff65,
        0xffe0...0xffe6,
        0xffe8...0xffee,
        0xfffc...0xfffd,
        0x10100...0x10102,
        0x10137...0x1013f,
        0x10179...0x10189,
        0x1018c...0x1018e,
        0x10190...0x1019c,
        0x101a0,
        0x101d0...0x101fc,
        0x1039f,
        0x103d0,
        0x1056f,
        0x10857,
        0x10877...0x10878,
        0x1091f,
        0x1093f,
        0x10a50...0x10a58,
        0x10a7f,
        0x10ac8,
        0x10af0...0x10af6,
        0x10b39...0x10b3f,
        0x10b99...0x10b9c,
        0x10d6e,
        0x10d8e...0x10d8f,
        0x10ead,
        0x10f55...0x10f59,
        0x10f86...0x10f89,
        0x11047...0x1104d,
        0x110bb...0x110bc,
        0x110be...0x110c1,
        0x11140...0x11143,
        0x11174...0x11175,
        0x111c5...0x111c8,
        0x111cd,
        0x111db,
        0x111dd...0x111df,
        0x11238...0x1123d,
        0x112a9,
        0x113d4...0x113d5,
        0x113d7...0x113d8,
        0x1144b...0x1144f,
        0x1145a...0x1145b,
        0x1145d,
        0x114c6,
        0x115c1...0x115d7,
        0x11641...0x11643,
        0x11660...0x1166c,
        0x116b9,
        0x1173c...0x1173f,
        0x1183b,
        0x11944...0x11946,
        0x119e2,
        0x11a3f...0x11a46,
        0x11a9a...0x11a9c,
        0x11a9e...0x11aa2,
        0x11b00...0x11b09,
        0x11be1,
        0x11c41...0x11c45,
        0x11c70...0x11c71,
        0x11ef7...0x11ef8,
        0x11f43...0x11f4f,
        0x11fd5...0x11ff1,
        0x11fff,
        0x12470...0x12474,
        0x12ff1...0x12ff2,
        0x16a6e...0x16a6f,
        0x16af5,
        0x16b37...0x16b3f,
        0x16b44...0x16b45,
        0x16d6d...0x16d6f,
        0x16e97...0x16e9a,
        0x16fe2,
        0x1bc9c,
        0x1bc9f,
        0x1cc00...0x1ccef,
        0x1cd00...0x1ceb3,
        0x1cf50...0x1cfc3,
        0x1d000...0x1d0f5,
        0x1d100...0x1d126,
        0x1d129...0x1d164,
        0x1d16a...0x1d16c,
        0x1d183...0x1d184,
        0x1d18c...0x1d1a9,
        0x1d1ae...0x1d1ea,
        0x1d200...0x1d241,
        0x1d245,
        0x1d300...0x1d356,
        0x1d6c1,
        0x1d6db,
        0x1d6fb,
        0x1d715,
        0x1d735,
        0x1d74f,
        0x1d76f,
        0x1d789,
        0x1d7a9,
        0x1d7c3,
        0x1d800...0x1d9ff,
        0x1da37...0x1da3a,
        0x1da6d...0x1da74,
        0x1da76...0x1da83,
        0x1da85...0x1da8b,
        0x1e14f,
        0x1e2ff,
        0x1e5ff,
        0x1e95e...0x1e95f,
        0x1ecac,
        0x1ecb0,
        0x1ed2e,
        0x1eef0...0x1eef1,
        0x1f000...0x1f02b,
        0x1f030...0x1f093,
        0x1f0a0...0x1f0ae,
        0x1f0b1...0x1f0bf,
        0x1f0c1...0x1f0cf,
        0x1f0d1...0x1f0f5,
        0x1f10d...0x1f1ad,
        0x1f1e6...0x1f202,
        0x1f210...0x1f23b,
        0x1f240...0x1f248,
        0x1f250...0x1f251,
        0x1f260...0x1f265,
        0x1f300...0x1f6d7,
        0x1f6dc...0x1f6ec,
        0x1f6f0...0x1f6fc,
        0x1f700...0x1f776,
        0x1f77b...0x1f7d9,
        0x1f7e0...0x1f7eb,
        0x1f7f0,
        0x1f800...0x1f80b,
        0x1f810...0x1f847,
        0x1f850...0x1f859,
        0x1f860...0x1f887,
        0x1f890...0x1f8ad,
        0x1f8b0...0x1f8bb,
        0x1f8c0...0x1f8c1,
        0x1f900...0x1fa53,
        0x1fa60...0x1fa6d,
        0x1fa70...0x1fa7c,
        0x1fa80...0x1fa89,
        0x1fa8f...0x1fac6,
        0x1face...0x1fadc,
        0x1fadf...0x1fae9,
        0x1faf0...0x1faf8,
        0x1fb00...0x1fb92,
        0x1fb94...0x1fbef,
        => true,
        else => false,
    };
}

// Generated from Unicode 16.0.0 UnicodeData.txt (General_Category L/M/N),
// folding adjacent ranges with the same category and excluding ASCII.
// Unicode License v3 — Copyright © 1991-2024 Unicode, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of data files and any associated documentation (the "Data Files") or
// software and any associated documentation (the "Software") to deal in the
// Data Files or Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, and/or sell
// copies of the Data Files or Software, and to permit persons to whom the
// Data Files or Software are furnished to do so, provided that either (a)
// this copyright and permission notice appear with all copies of the Data
// Files or Software, or (b) this copyright and permission notice appear in
// associated Documentation.
//
// THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
// KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
// THIRD PARTY RIGHTS.
// IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
// BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
// OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
// WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
// ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
// FILES OR SOFTWARE.
//
// Except as contained in this notice, the name of a copyright holder shall
// not be used in advertising or otherwise to promote the sale, use or other
// dealings in these Data Files or Software without prior written
// authorization of the copyright holder.
const unicode_ranges = [_]struct { lo: u21, hi: u21, kind: Kind }{
    .{ .lo = 0xaa, .hi = 0xaa, .kind = .letter },
    .{ .lo = 0xb2, .hi = 0xb3, .kind = .number },
    .{ .lo = 0xb5, .hi = 0xb5, .kind = .letter },
    .{ .lo = 0xb9, .hi = 0xb9, .kind = .number },
    .{ .lo = 0xba, .hi = 0xba, .kind = .letter },
    .{ .lo = 0xbc, .hi = 0xbe, .kind = .number },
    .{ .lo = 0xc0, .hi = 0xd6, .kind = .letter },
    .{ .lo = 0xd8, .hi = 0xf6, .kind = .letter },
    .{ .lo = 0xf8, .hi = 0x2c1, .kind = .letter },
    .{ .lo = 0x2c6, .hi = 0x2d1, .kind = .letter },
    .{ .lo = 0x2e0, .hi = 0x2e4, .kind = .letter },
    .{ .lo = 0x2ec, .hi = 0x2ec, .kind = .letter },
    .{ .lo = 0x2ee, .hi = 0x2ee, .kind = .letter },
    .{ .lo = 0x300, .hi = 0x36f, .kind = .mark },
    .{ .lo = 0x370, .hi = 0x374, .kind = .letter },
    .{ .lo = 0x376, .hi = 0x377, .kind = .letter },
    .{ .lo = 0x37a, .hi = 0x37d, .kind = .letter },
    .{ .lo = 0x37f, .hi = 0x37f, .kind = .letter },
    .{ .lo = 0x386, .hi = 0x386, .kind = .letter },
    .{ .lo = 0x388, .hi = 0x38a, .kind = .letter },
    .{ .lo = 0x38c, .hi = 0x38c, .kind = .letter },
    .{ .lo = 0x38e, .hi = 0x3a1, .kind = .letter },
    .{ .lo = 0x3a3, .hi = 0x3f5, .kind = .letter },
    .{ .lo = 0x3f7, .hi = 0x481, .kind = .letter },
    .{ .lo = 0x483, .hi = 0x489, .kind = .mark },
    .{ .lo = 0x48a, .hi = 0x52f, .kind = .letter },
    .{ .lo = 0x531, .hi = 0x556, .kind = .letter },
    .{ .lo = 0x559, .hi = 0x559, .kind = .letter },
    .{ .lo = 0x560, .hi = 0x588, .kind = .letter },
    .{ .lo = 0x591, .hi = 0x5bd, .kind = .mark },
    .{ .lo = 0x5bf, .hi = 0x5bf, .kind = .mark },
    .{ .lo = 0x5c1, .hi = 0x5c2, .kind = .mark },
    .{ .lo = 0x5c4, .hi = 0x5c5, .kind = .mark },
    .{ .lo = 0x5c7, .hi = 0x5c7, .kind = .mark },
    .{ .lo = 0x5d0, .hi = 0x5ea, .kind = .letter },
    .{ .lo = 0x5ef, .hi = 0x5f2, .kind = .letter },
    .{ .lo = 0x610, .hi = 0x61a, .kind = .mark },
    .{ .lo = 0x620, .hi = 0x64a, .kind = .letter },
    .{ .lo = 0x64b, .hi = 0x65f, .kind = .mark },
    .{ .lo = 0x660, .hi = 0x669, .kind = .number },
    .{ .lo = 0x66e, .hi = 0x66f, .kind = .letter },
    .{ .lo = 0x670, .hi = 0x670, .kind = .mark },
    .{ .lo = 0x671, .hi = 0x6d3, .kind = .letter },
    .{ .lo = 0x6d5, .hi = 0x6d5, .kind = .letter },
    .{ .lo = 0x6d6, .hi = 0x6dc, .kind = .mark },
    .{ .lo = 0x6df, .hi = 0x6e4, .kind = .mark },
    .{ .lo = 0x6e5, .hi = 0x6e6, .kind = .letter },
    .{ .lo = 0x6e7, .hi = 0x6e8, .kind = .mark },
    .{ .lo = 0x6ea, .hi = 0x6ed, .kind = .mark },
    .{ .lo = 0x6ee, .hi = 0x6ef, .kind = .letter },
    .{ .lo = 0x6f0, .hi = 0x6f9, .kind = .number },
    .{ .lo = 0x6fa, .hi = 0x6fc, .kind = .letter },
    .{ .lo = 0x6ff, .hi = 0x6ff, .kind = .letter },
    .{ .lo = 0x710, .hi = 0x710, .kind = .letter },
    .{ .lo = 0x711, .hi = 0x711, .kind = .mark },
    .{ .lo = 0x712, .hi = 0x72f, .kind = .letter },
    .{ .lo = 0x730, .hi = 0x74a, .kind = .mark },
    .{ .lo = 0x74d, .hi = 0x7a5, .kind = .letter },
    .{ .lo = 0x7a6, .hi = 0x7b0, .kind = .mark },
    .{ .lo = 0x7b1, .hi = 0x7b1, .kind = .letter },
    .{ .lo = 0x7c0, .hi = 0x7c9, .kind = .number },
    .{ .lo = 0x7ca, .hi = 0x7ea, .kind = .letter },
    .{ .lo = 0x7eb, .hi = 0x7f3, .kind = .mark },
    .{ .lo = 0x7f4, .hi = 0x7f5, .kind = .letter },
    .{ .lo = 0x7fa, .hi = 0x7fa, .kind = .letter },
    .{ .lo = 0x7fd, .hi = 0x7fd, .kind = .mark },
    .{ .lo = 0x800, .hi = 0x815, .kind = .letter },
    .{ .lo = 0x816, .hi = 0x819, .kind = .mark },
    .{ .lo = 0x81a, .hi = 0x81a, .kind = .letter },
    .{ .lo = 0x81b, .hi = 0x823, .kind = .mark },
    .{ .lo = 0x824, .hi = 0x824, .kind = .letter },
    .{ .lo = 0x825, .hi = 0x827, .kind = .mark },
    .{ .lo = 0x828, .hi = 0x828, .kind = .letter },
    .{ .lo = 0x829, .hi = 0x82d, .kind = .mark },
    .{ .lo = 0x840, .hi = 0x858, .kind = .letter },
    .{ .lo = 0x859, .hi = 0x85b, .kind = .mark },
    .{ .lo = 0x860, .hi = 0x86a, .kind = .letter },
    .{ .lo = 0x870, .hi = 0x887, .kind = .letter },
    .{ .lo = 0x889, .hi = 0x88e, .kind = .letter },
    .{ .lo = 0x897, .hi = 0x89f, .kind = .mark },
    .{ .lo = 0x8a0, .hi = 0x8c9, .kind = .letter },
    .{ .lo = 0x8ca, .hi = 0x8e1, .kind = .mark },
    .{ .lo = 0x8e3, .hi = 0x903, .kind = .mark },
    .{ .lo = 0x904, .hi = 0x939, .kind = .letter },
    .{ .lo = 0x93a, .hi = 0x93c, .kind = .mark },
    .{ .lo = 0x93d, .hi = 0x93d, .kind = .letter },
    .{ .lo = 0x93e, .hi = 0x94f, .kind = .mark },
    .{ .lo = 0x950, .hi = 0x950, .kind = .letter },
    .{ .lo = 0x951, .hi = 0x957, .kind = .mark },
    .{ .lo = 0x958, .hi = 0x961, .kind = .letter },
    .{ .lo = 0x962, .hi = 0x963, .kind = .mark },
    .{ .lo = 0x966, .hi = 0x96f, .kind = .number },
    .{ .lo = 0x971, .hi = 0x980, .kind = .letter },
    .{ .lo = 0x981, .hi = 0x983, .kind = .mark },
    .{ .lo = 0x985, .hi = 0x98c, .kind = .letter },
    .{ .lo = 0x98f, .hi = 0x990, .kind = .letter },
    .{ .lo = 0x993, .hi = 0x9a8, .kind = .letter },
    .{ .lo = 0x9aa, .hi = 0x9b0, .kind = .letter },
    .{ .lo = 0x9b2, .hi = 0x9b2, .kind = .letter },
    .{ .lo = 0x9b6, .hi = 0x9b9, .kind = .letter },
    .{ .lo = 0x9bc, .hi = 0x9bc, .kind = .mark },
    .{ .lo = 0x9bd, .hi = 0x9bd, .kind = .letter },
    .{ .lo = 0x9be, .hi = 0x9c4, .kind = .mark },
    .{ .lo = 0x9c7, .hi = 0x9c8, .kind = .mark },
    .{ .lo = 0x9cb, .hi = 0x9cd, .kind = .mark },
    .{ .lo = 0x9ce, .hi = 0x9ce, .kind = .letter },
    .{ .lo = 0x9d7, .hi = 0x9d7, .kind = .mark },
    .{ .lo = 0x9dc, .hi = 0x9dd, .kind = .letter },
    .{ .lo = 0x9df, .hi = 0x9e1, .kind = .letter },
    .{ .lo = 0x9e2, .hi = 0x9e3, .kind = .mark },
    .{ .lo = 0x9e6, .hi = 0x9ef, .kind = .number },
    .{ .lo = 0x9f0, .hi = 0x9f1, .kind = .letter },
    .{ .lo = 0x9f4, .hi = 0x9f9, .kind = .number },
    .{ .lo = 0x9fc, .hi = 0x9fc, .kind = .letter },
    .{ .lo = 0x9fe, .hi = 0x9fe, .kind = .mark },
    .{ .lo = 0xa01, .hi = 0xa03, .kind = .mark },
    .{ .lo = 0xa05, .hi = 0xa0a, .kind = .letter },
    .{ .lo = 0xa0f, .hi = 0xa10, .kind = .letter },
    .{ .lo = 0xa13, .hi = 0xa28, .kind = .letter },
    .{ .lo = 0xa2a, .hi = 0xa30, .kind = .letter },
    .{ .lo = 0xa32, .hi = 0xa33, .kind = .letter },
    .{ .lo = 0xa35, .hi = 0xa36, .kind = .letter },
    .{ .lo = 0xa38, .hi = 0xa39, .kind = .letter },
    .{ .lo = 0xa3c, .hi = 0xa3c, .kind = .mark },
    .{ .lo = 0xa3e, .hi = 0xa42, .kind = .mark },
    .{ .lo = 0xa47, .hi = 0xa48, .kind = .mark },
    .{ .lo = 0xa4b, .hi = 0xa4d, .kind = .mark },
    .{ .lo = 0xa51, .hi = 0xa51, .kind = .mark },
    .{ .lo = 0xa59, .hi = 0xa5c, .kind = .letter },
    .{ .lo = 0xa5e, .hi = 0xa5e, .kind = .letter },
    .{ .lo = 0xa66, .hi = 0xa6f, .kind = .number },
    .{ .lo = 0xa70, .hi = 0xa71, .kind = .mark },
    .{ .lo = 0xa72, .hi = 0xa74, .kind = .letter },
    .{ .lo = 0xa75, .hi = 0xa75, .kind = .mark },
    .{ .lo = 0xa81, .hi = 0xa83, .kind = .mark },
    .{ .lo = 0xa85, .hi = 0xa8d, .kind = .letter },
    .{ .lo = 0xa8f, .hi = 0xa91, .kind = .letter },
    .{ .lo = 0xa93, .hi = 0xaa8, .kind = .letter },
    .{ .lo = 0xaaa, .hi = 0xab0, .kind = .letter },
    .{ .lo = 0xab2, .hi = 0xab3, .kind = .letter },
    .{ .lo = 0xab5, .hi = 0xab9, .kind = .letter },
    .{ .lo = 0xabc, .hi = 0xabc, .kind = .mark },
    .{ .lo = 0xabd, .hi = 0xabd, .kind = .letter },
    .{ .lo = 0xabe, .hi = 0xac5, .kind = .mark },
    .{ .lo = 0xac7, .hi = 0xac9, .kind = .mark },
    .{ .lo = 0xacb, .hi = 0xacd, .kind = .mark },
    .{ .lo = 0xad0, .hi = 0xad0, .kind = .letter },
    .{ .lo = 0xae0, .hi = 0xae1, .kind = .letter },
    .{ .lo = 0xae2, .hi = 0xae3, .kind = .mark },
    .{ .lo = 0xae6, .hi = 0xaef, .kind = .number },
    .{ .lo = 0xaf9, .hi = 0xaf9, .kind = .letter },
    .{ .lo = 0xafa, .hi = 0xaff, .kind = .mark },
    .{ .lo = 0xb01, .hi = 0xb03, .kind = .mark },
    .{ .lo = 0xb05, .hi = 0xb0c, .kind = .letter },
    .{ .lo = 0xb0f, .hi = 0xb10, .kind = .letter },
    .{ .lo = 0xb13, .hi = 0xb28, .kind = .letter },
    .{ .lo = 0xb2a, .hi = 0xb30, .kind = .letter },
    .{ .lo = 0xb32, .hi = 0xb33, .kind = .letter },
    .{ .lo = 0xb35, .hi = 0xb39, .kind = .letter },
    .{ .lo = 0xb3c, .hi = 0xb3c, .kind = .mark },
    .{ .lo = 0xb3d, .hi = 0xb3d, .kind = .letter },
    .{ .lo = 0xb3e, .hi = 0xb44, .kind = .mark },
    .{ .lo = 0xb47, .hi = 0xb48, .kind = .mark },
    .{ .lo = 0xb4b, .hi = 0xb4d, .kind = .mark },
    .{ .lo = 0xb55, .hi = 0xb57, .kind = .mark },
    .{ .lo = 0xb5c, .hi = 0xb5d, .kind = .letter },
    .{ .lo = 0xb5f, .hi = 0xb61, .kind = .letter },
    .{ .lo = 0xb62, .hi = 0xb63, .kind = .mark },
    .{ .lo = 0xb66, .hi = 0xb6f, .kind = .number },
    .{ .lo = 0xb71, .hi = 0xb71, .kind = .letter },
    .{ .lo = 0xb72, .hi = 0xb77, .kind = .number },
    .{ .lo = 0xb82, .hi = 0xb82, .kind = .mark },
    .{ .lo = 0xb83, .hi = 0xb83, .kind = .letter },
    .{ .lo = 0xb85, .hi = 0xb8a, .kind = .letter },
    .{ .lo = 0xb8e, .hi = 0xb90, .kind = .letter },
    .{ .lo = 0xb92, .hi = 0xb95, .kind = .letter },
    .{ .lo = 0xb99, .hi = 0xb9a, .kind = .letter },
    .{ .lo = 0xb9c, .hi = 0xb9c, .kind = .letter },
    .{ .lo = 0xb9e, .hi = 0xb9f, .kind = .letter },
    .{ .lo = 0xba3, .hi = 0xba4, .kind = .letter },
    .{ .lo = 0xba8, .hi = 0xbaa, .kind = .letter },
    .{ .lo = 0xbae, .hi = 0xbb9, .kind = .letter },
    .{ .lo = 0xbbe, .hi = 0xbc2, .kind = .mark },
    .{ .lo = 0xbc6, .hi = 0xbc8, .kind = .mark },
    .{ .lo = 0xbca, .hi = 0xbcd, .kind = .mark },
    .{ .lo = 0xbd0, .hi = 0xbd0, .kind = .letter },
    .{ .lo = 0xbd7, .hi = 0xbd7, .kind = .mark },
    .{ .lo = 0xbe6, .hi = 0xbf2, .kind = .number },
    .{ .lo = 0xc00, .hi = 0xc04, .kind = .mark },
    .{ .lo = 0xc05, .hi = 0xc0c, .kind = .letter },
    .{ .lo = 0xc0e, .hi = 0xc10, .kind = .letter },
    .{ .lo = 0xc12, .hi = 0xc28, .kind = .letter },
    .{ .lo = 0xc2a, .hi = 0xc39, .kind = .letter },
    .{ .lo = 0xc3c, .hi = 0xc3c, .kind = .mark },
    .{ .lo = 0xc3d, .hi = 0xc3d, .kind = .letter },
    .{ .lo = 0xc3e, .hi = 0xc44, .kind = .mark },
    .{ .lo = 0xc46, .hi = 0xc48, .kind = .mark },
    .{ .lo = 0xc4a, .hi = 0xc4d, .kind = .mark },
    .{ .lo = 0xc55, .hi = 0xc56, .kind = .mark },
    .{ .lo = 0xc58, .hi = 0xc5a, .kind = .letter },
    .{ .lo = 0xc5d, .hi = 0xc5d, .kind = .letter },
    .{ .lo = 0xc60, .hi = 0xc61, .kind = .letter },
    .{ .lo = 0xc62, .hi = 0xc63, .kind = .mark },
    .{ .lo = 0xc66, .hi = 0xc6f, .kind = .number },
    .{ .lo = 0xc78, .hi = 0xc7e, .kind = .number },
    .{ .lo = 0xc80, .hi = 0xc80, .kind = .letter },
    .{ .lo = 0xc81, .hi = 0xc83, .kind = .mark },
    .{ .lo = 0xc85, .hi = 0xc8c, .kind = .letter },
    .{ .lo = 0xc8e, .hi = 0xc90, .kind = .letter },
    .{ .lo = 0xc92, .hi = 0xca8, .kind = .letter },
    .{ .lo = 0xcaa, .hi = 0xcb3, .kind = .letter },
    .{ .lo = 0xcb5, .hi = 0xcb9, .kind = .letter },
    .{ .lo = 0xcbc, .hi = 0xcbc, .kind = .mark },
    .{ .lo = 0xcbd, .hi = 0xcbd, .kind = .letter },
    .{ .lo = 0xcbe, .hi = 0xcc4, .kind = .mark },
    .{ .lo = 0xcc6, .hi = 0xcc8, .kind = .mark },
    .{ .lo = 0xcca, .hi = 0xccd, .kind = .mark },
    .{ .lo = 0xcd5, .hi = 0xcd6, .kind = .mark },
    .{ .lo = 0xcdd, .hi = 0xcde, .kind = .letter },
    .{ .lo = 0xce0, .hi = 0xce1, .kind = .letter },
    .{ .lo = 0xce2, .hi = 0xce3, .kind = .mark },
    .{ .lo = 0xce6, .hi = 0xcef, .kind = .number },
    .{ .lo = 0xcf1, .hi = 0xcf2, .kind = .letter },
    .{ .lo = 0xcf3, .hi = 0xcf3, .kind = .mark },
    .{ .lo = 0xd00, .hi = 0xd03, .kind = .mark },
    .{ .lo = 0xd04, .hi = 0xd0c, .kind = .letter },
    .{ .lo = 0xd0e, .hi = 0xd10, .kind = .letter },
    .{ .lo = 0xd12, .hi = 0xd3a, .kind = .letter },
    .{ .lo = 0xd3b, .hi = 0xd3c, .kind = .mark },
    .{ .lo = 0xd3d, .hi = 0xd3d, .kind = .letter },
    .{ .lo = 0xd3e, .hi = 0xd44, .kind = .mark },
    .{ .lo = 0xd46, .hi = 0xd48, .kind = .mark },
    .{ .lo = 0xd4a, .hi = 0xd4d, .kind = .mark },
    .{ .lo = 0xd4e, .hi = 0xd4e, .kind = .letter },
    .{ .lo = 0xd54, .hi = 0xd56, .kind = .letter },
    .{ .lo = 0xd57, .hi = 0xd57, .kind = .mark },
    .{ .lo = 0xd58, .hi = 0xd5e, .kind = .number },
    .{ .lo = 0xd5f, .hi = 0xd61, .kind = .letter },
    .{ .lo = 0xd62, .hi = 0xd63, .kind = .mark },
    .{ .lo = 0xd66, .hi = 0xd78, .kind = .number },
    .{ .lo = 0xd7a, .hi = 0xd7f, .kind = .letter },
    .{ .lo = 0xd81, .hi = 0xd83, .kind = .mark },
    .{ .lo = 0xd85, .hi = 0xd96, .kind = .letter },
    .{ .lo = 0xd9a, .hi = 0xdb1, .kind = .letter },
    .{ .lo = 0xdb3, .hi = 0xdbb, .kind = .letter },
    .{ .lo = 0xdbd, .hi = 0xdbd, .kind = .letter },
    .{ .lo = 0xdc0, .hi = 0xdc6, .kind = .letter },
    .{ .lo = 0xdca, .hi = 0xdca, .kind = .mark },
    .{ .lo = 0xdcf, .hi = 0xdd4, .kind = .mark },
    .{ .lo = 0xdd6, .hi = 0xdd6, .kind = .mark },
    .{ .lo = 0xdd8, .hi = 0xddf, .kind = .mark },
    .{ .lo = 0xde6, .hi = 0xdef, .kind = .number },
    .{ .lo = 0xdf2, .hi = 0xdf3, .kind = .mark },
    .{ .lo = 0xe01, .hi = 0xe30, .kind = .letter },
    .{ .lo = 0xe31, .hi = 0xe31, .kind = .mark },
    .{ .lo = 0xe32, .hi = 0xe33, .kind = .letter },
    .{ .lo = 0xe34, .hi = 0xe3a, .kind = .mark },
    .{ .lo = 0xe40, .hi = 0xe46, .kind = .letter },
    .{ .lo = 0xe47, .hi = 0xe4e, .kind = .mark },
    .{ .lo = 0xe50, .hi = 0xe59, .kind = .number },
    .{ .lo = 0xe81, .hi = 0xe82, .kind = .letter },
    .{ .lo = 0xe84, .hi = 0xe84, .kind = .letter },
    .{ .lo = 0xe86, .hi = 0xe8a, .kind = .letter },
    .{ .lo = 0xe8c, .hi = 0xea3, .kind = .letter },
    .{ .lo = 0xea5, .hi = 0xea5, .kind = .letter },
    .{ .lo = 0xea7, .hi = 0xeb0, .kind = .letter },
    .{ .lo = 0xeb1, .hi = 0xeb1, .kind = .mark },
    .{ .lo = 0xeb2, .hi = 0xeb3, .kind = .letter },
    .{ .lo = 0xeb4, .hi = 0xebc, .kind = .mark },
    .{ .lo = 0xebd, .hi = 0xebd, .kind = .letter },
    .{ .lo = 0xec0, .hi = 0xec4, .kind = .letter },
    .{ .lo = 0xec6, .hi = 0xec6, .kind = .letter },
    .{ .lo = 0xec8, .hi = 0xece, .kind = .mark },
    .{ .lo = 0xed0, .hi = 0xed9, .kind = .number },
    .{ .lo = 0xedc, .hi = 0xedf, .kind = .letter },
    .{ .lo = 0xf00, .hi = 0xf00, .kind = .letter },
    .{ .lo = 0xf18, .hi = 0xf19, .kind = .mark },
    .{ .lo = 0xf20, .hi = 0xf33, .kind = .number },
    .{ .lo = 0xf35, .hi = 0xf35, .kind = .mark },
    .{ .lo = 0xf37, .hi = 0xf37, .kind = .mark },
    .{ .lo = 0xf39, .hi = 0xf39, .kind = .mark },
    .{ .lo = 0xf3e, .hi = 0xf3f, .kind = .mark },
    .{ .lo = 0xf40, .hi = 0xf47, .kind = .letter },
    .{ .lo = 0xf49, .hi = 0xf6c, .kind = .letter },
    .{ .lo = 0xf71, .hi = 0xf84, .kind = .mark },
    .{ .lo = 0xf86, .hi = 0xf87, .kind = .mark },
    .{ .lo = 0xf88, .hi = 0xf8c, .kind = .letter },
    .{ .lo = 0xf8d, .hi = 0xf97, .kind = .mark },
    .{ .lo = 0xf99, .hi = 0xfbc, .kind = .mark },
    .{ .lo = 0xfc6, .hi = 0xfc6, .kind = .mark },
    .{ .lo = 0x1000, .hi = 0x102a, .kind = .letter },
    .{ .lo = 0x102b, .hi = 0x103e, .kind = .mark },
    .{ .lo = 0x103f, .hi = 0x103f, .kind = .letter },
    .{ .lo = 0x1040, .hi = 0x1049, .kind = .number },
    .{ .lo = 0x1050, .hi = 0x1055, .kind = .letter },
    .{ .lo = 0x1056, .hi = 0x1059, .kind = .mark },
    .{ .lo = 0x105a, .hi = 0x105d, .kind = .letter },
    .{ .lo = 0x105e, .hi = 0x1060, .kind = .mark },
    .{ .lo = 0x1061, .hi = 0x1061, .kind = .letter },
    .{ .lo = 0x1062, .hi = 0x1064, .kind = .mark },
    .{ .lo = 0x1065, .hi = 0x1066, .kind = .letter },
    .{ .lo = 0x1067, .hi = 0x106d, .kind = .mark },
    .{ .lo = 0x106e, .hi = 0x1070, .kind = .letter },
    .{ .lo = 0x1071, .hi = 0x1074, .kind = .mark },
    .{ .lo = 0x1075, .hi = 0x1081, .kind = .letter },
    .{ .lo = 0x1082, .hi = 0x108d, .kind = .mark },
    .{ .lo = 0x108e, .hi = 0x108e, .kind = .letter },
    .{ .lo = 0x108f, .hi = 0x108f, .kind = .mark },
    .{ .lo = 0x1090, .hi = 0x1099, .kind = .number },
    .{ .lo = 0x109a, .hi = 0x109d, .kind = .mark },
    .{ .lo = 0x10a0, .hi = 0x10c5, .kind = .letter },
    .{ .lo = 0x10c7, .hi = 0x10c7, .kind = .letter },
    .{ .lo = 0x10cd, .hi = 0x10cd, .kind = .letter },
    .{ .lo = 0x10d0, .hi = 0x10fa, .kind = .letter },
    .{ .lo = 0x10fc, .hi = 0x1248, .kind = .letter },
    .{ .lo = 0x124a, .hi = 0x124d, .kind = .letter },
    .{ .lo = 0x1250, .hi = 0x1256, .kind = .letter },
    .{ .lo = 0x1258, .hi = 0x1258, .kind = .letter },
    .{ .lo = 0x125a, .hi = 0x125d, .kind = .letter },
    .{ .lo = 0x1260, .hi = 0x1288, .kind = .letter },
    .{ .lo = 0x128a, .hi = 0x128d, .kind = .letter },
    .{ .lo = 0x1290, .hi = 0x12b0, .kind = .letter },
    .{ .lo = 0x12b2, .hi = 0x12b5, .kind = .letter },
    .{ .lo = 0x12b8, .hi = 0x12be, .kind = .letter },
    .{ .lo = 0x12c0, .hi = 0x12c0, .kind = .letter },
    .{ .lo = 0x12c2, .hi = 0x12c5, .kind = .letter },
    .{ .lo = 0x12c8, .hi = 0x12d6, .kind = .letter },
    .{ .lo = 0x12d8, .hi = 0x1310, .kind = .letter },
    .{ .lo = 0x1312, .hi = 0x1315, .kind = .letter },
    .{ .lo = 0x1318, .hi = 0x135a, .kind = .letter },
    .{ .lo = 0x135d, .hi = 0x135f, .kind = .mark },
    .{ .lo = 0x1369, .hi = 0x137c, .kind = .number },
    .{ .lo = 0x1380, .hi = 0x138f, .kind = .letter },
    .{ .lo = 0x13a0, .hi = 0x13f5, .kind = .letter },
    .{ .lo = 0x13f8, .hi = 0x13fd, .kind = .letter },
    .{ .lo = 0x1401, .hi = 0x166c, .kind = .letter },
    .{ .lo = 0x166f, .hi = 0x167f, .kind = .letter },
    .{ .lo = 0x1681, .hi = 0x169a, .kind = .letter },
    .{ .lo = 0x16a0, .hi = 0x16ea, .kind = .letter },
    .{ .lo = 0x16ee, .hi = 0x16f0, .kind = .number },
    .{ .lo = 0x16f1, .hi = 0x16f8, .kind = .letter },
    .{ .lo = 0x1700, .hi = 0x1711, .kind = .letter },
    .{ .lo = 0x1712, .hi = 0x1715, .kind = .mark },
    .{ .lo = 0x171f, .hi = 0x1731, .kind = .letter },
    .{ .lo = 0x1732, .hi = 0x1734, .kind = .mark },
    .{ .lo = 0x1740, .hi = 0x1751, .kind = .letter },
    .{ .lo = 0x1752, .hi = 0x1753, .kind = .mark },
    .{ .lo = 0x1760, .hi = 0x176c, .kind = .letter },
    .{ .lo = 0x176e, .hi = 0x1770, .kind = .letter },
    .{ .lo = 0x1772, .hi = 0x1773, .kind = .mark },
    .{ .lo = 0x1780, .hi = 0x17b3, .kind = .letter },
    .{ .lo = 0x17b4, .hi = 0x17d3, .kind = .mark },
    .{ .lo = 0x17d7, .hi = 0x17d7, .kind = .letter },
    .{ .lo = 0x17dc, .hi = 0x17dc, .kind = .letter },
    .{ .lo = 0x17dd, .hi = 0x17dd, .kind = .mark },
    .{ .lo = 0x17e0, .hi = 0x17e9, .kind = .number },
    .{ .lo = 0x17f0, .hi = 0x17f9, .kind = .number },
    .{ .lo = 0x180b, .hi = 0x180d, .kind = .mark },
    .{ .lo = 0x180f, .hi = 0x180f, .kind = .mark },
    .{ .lo = 0x1810, .hi = 0x1819, .kind = .number },
    .{ .lo = 0x1820, .hi = 0x1878, .kind = .letter },
    .{ .lo = 0x1880, .hi = 0x1884, .kind = .letter },
    .{ .lo = 0x1885, .hi = 0x1886, .kind = .mark },
    .{ .lo = 0x1887, .hi = 0x18a8, .kind = .letter },
    .{ .lo = 0x18a9, .hi = 0x18a9, .kind = .mark },
    .{ .lo = 0x18aa, .hi = 0x18aa, .kind = .letter },
    .{ .lo = 0x18b0, .hi = 0x18f5, .kind = .letter },
    .{ .lo = 0x1900, .hi = 0x191e, .kind = .letter },
    .{ .lo = 0x1920, .hi = 0x192b, .kind = .mark },
    .{ .lo = 0x1930, .hi = 0x193b, .kind = .mark },
    .{ .lo = 0x1946, .hi = 0x194f, .kind = .number },
    .{ .lo = 0x1950, .hi = 0x196d, .kind = .letter },
    .{ .lo = 0x1970, .hi = 0x1974, .kind = .letter },
    .{ .lo = 0x1980, .hi = 0x19ab, .kind = .letter },
    .{ .lo = 0x19b0, .hi = 0x19c9, .kind = .letter },
    .{ .lo = 0x19d0, .hi = 0x19da, .kind = .number },
    .{ .lo = 0x1a00, .hi = 0x1a16, .kind = .letter },
    .{ .lo = 0x1a17, .hi = 0x1a1b, .kind = .mark },
    .{ .lo = 0x1a20, .hi = 0x1a54, .kind = .letter },
    .{ .lo = 0x1a55, .hi = 0x1a5e, .kind = .mark },
    .{ .lo = 0x1a60, .hi = 0x1a7c, .kind = .mark },
    .{ .lo = 0x1a7f, .hi = 0x1a7f, .kind = .mark },
    .{ .lo = 0x1a80, .hi = 0x1a89, .kind = .number },
    .{ .lo = 0x1a90, .hi = 0x1a99, .kind = .number },
    .{ .lo = 0x1aa7, .hi = 0x1aa7, .kind = .letter },
    .{ .lo = 0x1ab0, .hi = 0x1ace, .kind = .mark },
    .{ .lo = 0x1b00, .hi = 0x1b04, .kind = .mark },
    .{ .lo = 0x1b05, .hi = 0x1b33, .kind = .letter },
    .{ .lo = 0x1b34, .hi = 0x1b44, .kind = .mark },
    .{ .lo = 0x1b45, .hi = 0x1b4c, .kind = .letter },
    .{ .lo = 0x1b50, .hi = 0x1b59, .kind = .number },
    .{ .lo = 0x1b6b, .hi = 0x1b73, .kind = .mark },
    .{ .lo = 0x1b80, .hi = 0x1b82, .kind = .mark },
    .{ .lo = 0x1b83, .hi = 0x1ba0, .kind = .letter },
    .{ .lo = 0x1ba1, .hi = 0x1bad, .kind = .mark },
    .{ .lo = 0x1bae, .hi = 0x1baf, .kind = .letter },
    .{ .lo = 0x1bb0, .hi = 0x1bb9, .kind = .number },
    .{ .lo = 0x1bba, .hi = 0x1be5, .kind = .letter },
    .{ .lo = 0x1be6, .hi = 0x1bf3, .kind = .mark },
    .{ .lo = 0x1c00, .hi = 0x1c23, .kind = .letter },
    .{ .lo = 0x1c24, .hi = 0x1c37, .kind = .mark },
    .{ .lo = 0x1c40, .hi = 0x1c49, .kind = .number },
    .{ .lo = 0x1c4d, .hi = 0x1c4f, .kind = .letter },
    .{ .lo = 0x1c50, .hi = 0x1c59, .kind = .number },
    .{ .lo = 0x1c5a, .hi = 0x1c7d, .kind = .letter },
    .{ .lo = 0x1c80, .hi = 0x1c8a, .kind = .letter },
    .{ .lo = 0x1c90, .hi = 0x1cba, .kind = .letter },
    .{ .lo = 0x1cbd, .hi = 0x1cbf, .kind = .letter },
    .{ .lo = 0x1cd0, .hi = 0x1cd2, .kind = .mark },
    .{ .lo = 0x1cd4, .hi = 0x1ce8, .kind = .mark },
    .{ .lo = 0x1ce9, .hi = 0x1cec, .kind = .letter },
    .{ .lo = 0x1ced, .hi = 0x1ced, .kind = .mark },
    .{ .lo = 0x1cee, .hi = 0x1cf3, .kind = .letter },
    .{ .lo = 0x1cf4, .hi = 0x1cf4, .kind = .mark },
    .{ .lo = 0x1cf5, .hi = 0x1cf6, .kind = .letter },
    .{ .lo = 0x1cf7, .hi = 0x1cf9, .kind = .mark },
    .{ .lo = 0x1cfa, .hi = 0x1cfa, .kind = .letter },
    .{ .lo = 0x1d00, .hi = 0x1dbf, .kind = .letter },
    .{ .lo = 0x1dc0, .hi = 0x1dff, .kind = .mark },
    .{ .lo = 0x1e00, .hi = 0x1f15, .kind = .letter },
    .{ .lo = 0x1f18, .hi = 0x1f1d, .kind = .letter },
    .{ .lo = 0x1f20, .hi = 0x1f45, .kind = .letter },
    .{ .lo = 0x1f48, .hi = 0x1f4d, .kind = .letter },
    .{ .lo = 0x1f50, .hi = 0x1f57, .kind = .letter },
    .{ .lo = 0x1f59, .hi = 0x1f59, .kind = .letter },
    .{ .lo = 0x1f5b, .hi = 0x1f5b, .kind = .letter },
    .{ .lo = 0x1f5d, .hi = 0x1f5d, .kind = .letter },
    .{ .lo = 0x1f5f, .hi = 0x1f7d, .kind = .letter },
    .{ .lo = 0x1f80, .hi = 0x1fb4, .kind = .letter },
    .{ .lo = 0x1fb6, .hi = 0x1fbc, .kind = .letter },
    .{ .lo = 0x1fbe, .hi = 0x1fbe, .kind = .letter },
    .{ .lo = 0x1fc2, .hi = 0x1fc4, .kind = .letter },
    .{ .lo = 0x1fc6, .hi = 0x1fcc, .kind = .letter },
    .{ .lo = 0x1fd0, .hi = 0x1fd3, .kind = .letter },
    .{ .lo = 0x1fd6, .hi = 0x1fdb, .kind = .letter },
    .{ .lo = 0x1fe0, .hi = 0x1fec, .kind = .letter },
    .{ .lo = 0x1ff2, .hi = 0x1ff4, .kind = .letter },
    .{ .lo = 0x1ff6, .hi = 0x1ffc, .kind = .letter },
    .{ .lo = 0x2070, .hi = 0x2070, .kind = .number },
    .{ .lo = 0x2071, .hi = 0x2071, .kind = .letter },
    .{ .lo = 0x2074, .hi = 0x2079, .kind = .number },
    .{ .lo = 0x207f, .hi = 0x207f, .kind = .letter },
    .{ .lo = 0x2080, .hi = 0x2089, .kind = .number },
    .{ .lo = 0x2090, .hi = 0x209c, .kind = .letter },
    .{ .lo = 0x20d0, .hi = 0x20f0, .kind = .mark },
    .{ .lo = 0x2102, .hi = 0x2102, .kind = .letter },
    .{ .lo = 0x2107, .hi = 0x2107, .kind = .letter },
    .{ .lo = 0x210a, .hi = 0x2113, .kind = .letter },
    .{ .lo = 0x2115, .hi = 0x2115, .kind = .letter },
    .{ .lo = 0x2119, .hi = 0x211d, .kind = .letter },
    .{ .lo = 0x2124, .hi = 0x2124, .kind = .letter },
    .{ .lo = 0x2126, .hi = 0x2126, .kind = .letter },
    .{ .lo = 0x2128, .hi = 0x2128, .kind = .letter },
    .{ .lo = 0x212a, .hi = 0x212d, .kind = .letter },
    .{ .lo = 0x212f, .hi = 0x2139, .kind = .letter },
    .{ .lo = 0x213c, .hi = 0x213f, .kind = .letter },
    .{ .lo = 0x2145, .hi = 0x2149, .kind = .letter },
    .{ .lo = 0x214e, .hi = 0x214e, .kind = .letter },
    .{ .lo = 0x2150, .hi = 0x2182, .kind = .number },
    .{ .lo = 0x2183, .hi = 0x2184, .kind = .letter },
    .{ .lo = 0x2185, .hi = 0x2189, .kind = .number },
    .{ .lo = 0x2460, .hi = 0x249b, .kind = .number },
    .{ .lo = 0x24ea, .hi = 0x24ff, .kind = .number },
    .{ .lo = 0x2776, .hi = 0x2793, .kind = .number },
    .{ .lo = 0x2c00, .hi = 0x2ce4, .kind = .letter },
    .{ .lo = 0x2ceb, .hi = 0x2cee, .kind = .letter },
    .{ .lo = 0x2cef, .hi = 0x2cf1, .kind = .mark },
    .{ .lo = 0x2cf2, .hi = 0x2cf3, .kind = .letter },
    .{ .lo = 0x2cfd, .hi = 0x2cfd, .kind = .number },
    .{ .lo = 0x2d00, .hi = 0x2d25, .kind = .letter },
    .{ .lo = 0x2d27, .hi = 0x2d27, .kind = .letter },
    .{ .lo = 0x2d2d, .hi = 0x2d2d, .kind = .letter },
    .{ .lo = 0x2d30, .hi = 0x2d67, .kind = .letter },
    .{ .lo = 0x2d6f, .hi = 0x2d6f, .kind = .letter },
    .{ .lo = 0x2d7f, .hi = 0x2d7f, .kind = .mark },
    .{ .lo = 0x2d80, .hi = 0x2d96, .kind = .letter },
    .{ .lo = 0x2da0, .hi = 0x2da6, .kind = .letter },
    .{ .lo = 0x2da8, .hi = 0x2dae, .kind = .letter },
    .{ .lo = 0x2db0, .hi = 0x2db6, .kind = .letter },
    .{ .lo = 0x2db8, .hi = 0x2dbe, .kind = .letter },
    .{ .lo = 0x2dc0, .hi = 0x2dc6, .kind = .letter },
    .{ .lo = 0x2dc8, .hi = 0x2dce, .kind = .letter },
    .{ .lo = 0x2dd0, .hi = 0x2dd6, .kind = .letter },
    .{ .lo = 0x2dd8, .hi = 0x2dde, .kind = .letter },
    .{ .lo = 0x2de0, .hi = 0x2dff, .kind = .mark },
    .{ .lo = 0x2e2f, .hi = 0x2e2f, .kind = .letter },
    .{ .lo = 0x3005, .hi = 0x3006, .kind = .letter },
    .{ .lo = 0x3007, .hi = 0x3007, .kind = .number },
    .{ .lo = 0x3021, .hi = 0x3029, .kind = .number },
    .{ .lo = 0x302a, .hi = 0x302f, .kind = .mark },
    .{ .lo = 0x3031, .hi = 0x3035, .kind = .letter },
    .{ .lo = 0x3038, .hi = 0x303a, .kind = .number },
    .{ .lo = 0x303b, .hi = 0x303c, .kind = .letter },
    .{ .lo = 0x3041, .hi = 0x3096, .kind = .letter },
    .{ .lo = 0x3099, .hi = 0x309a, .kind = .mark },
    .{ .lo = 0x309d, .hi = 0x309f, .kind = .letter },
    .{ .lo = 0x30a1, .hi = 0x30fa, .kind = .letter },
    .{ .lo = 0x30fc, .hi = 0x30ff, .kind = .letter },
    .{ .lo = 0x3105, .hi = 0x312f, .kind = .letter },
    .{ .lo = 0x3131, .hi = 0x318e, .kind = .letter },
    .{ .lo = 0x3192, .hi = 0x3195, .kind = .number },
    .{ .lo = 0x31a0, .hi = 0x31bf, .kind = .letter },
    .{ .lo = 0x31f0, .hi = 0x31ff, .kind = .letter },
    .{ .lo = 0x3220, .hi = 0x3229, .kind = .number },
    .{ .lo = 0x3248, .hi = 0x324f, .kind = .number },
    .{ .lo = 0x3251, .hi = 0x325f, .kind = .number },
    .{ .lo = 0x3280, .hi = 0x3289, .kind = .number },
    .{ .lo = 0x32b1, .hi = 0x32bf, .kind = .number },
    .{ .lo = 0x3400, .hi = 0x4dbf, .kind = .letter },
    .{ .lo = 0x4e00, .hi = 0xa48c, .kind = .letter },
    .{ .lo = 0xa4d0, .hi = 0xa4fd, .kind = .letter },
    .{ .lo = 0xa500, .hi = 0xa60c, .kind = .letter },
    .{ .lo = 0xa610, .hi = 0xa61f, .kind = .letter },
    .{ .lo = 0xa620, .hi = 0xa629, .kind = .number },
    .{ .lo = 0xa62a, .hi = 0xa62b, .kind = .letter },
    .{ .lo = 0xa640, .hi = 0xa66e, .kind = .letter },
    .{ .lo = 0xa66f, .hi = 0xa672, .kind = .mark },
    .{ .lo = 0xa674, .hi = 0xa67d, .kind = .mark },
    .{ .lo = 0xa67f, .hi = 0xa69d, .kind = .letter },
    .{ .lo = 0xa69e, .hi = 0xa69f, .kind = .mark },
    .{ .lo = 0xa6a0, .hi = 0xa6e5, .kind = .letter },
    .{ .lo = 0xa6e6, .hi = 0xa6ef, .kind = .number },
    .{ .lo = 0xa6f0, .hi = 0xa6f1, .kind = .mark },
    .{ .lo = 0xa717, .hi = 0xa71f, .kind = .letter },
    .{ .lo = 0xa722, .hi = 0xa788, .kind = .letter },
    .{ .lo = 0xa78b, .hi = 0xa7cd, .kind = .letter },
    .{ .lo = 0xa7d0, .hi = 0xa7d1, .kind = .letter },
    .{ .lo = 0xa7d3, .hi = 0xa7d3, .kind = .letter },
    .{ .lo = 0xa7d5, .hi = 0xa7dc, .kind = .letter },
    .{ .lo = 0xa7f2, .hi = 0xa801, .kind = .letter },
    .{ .lo = 0xa802, .hi = 0xa802, .kind = .mark },
    .{ .lo = 0xa803, .hi = 0xa805, .kind = .letter },
    .{ .lo = 0xa806, .hi = 0xa806, .kind = .mark },
    .{ .lo = 0xa807, .hi = 0xa80a, .kind = .letter },
    .{ .lo = 0xa80b, .hi = 0xa80b, .kind = .mark },
    .{ .lo = 0xa80c, .hi = 0xa822, .kind = .letter },
    .{ .lo = 0xa823, .hi = 0xa827, .kind = .mark },
    .{ .lo = 0xa82c, .hi = 0xa82c, .kind = .mark },
    .{ .lo = 0xa830, .hi = 0xa835, .kind = .number },
    .{ .lo = 0xa840, .hi = 0xa873, .kind = .letter },
    .{ .lo = 0xa880, .hi = 0xa881, .kind = .mark },
    .{ .lo = 0xa882, .hi = 0xa8b3, .kind = .letter },
    .{ .lo = 0xa8b4, .hi = 0xa8c5, .kind = .mark },
    .{ .lo = 0xa8d0, .hi = 0xa8d9, .kind = .number },
    .{ .lo = 0xa8e0, .hi = 0xa8f1, .kind = .mark },
    .{ .lo = 0xa8f2, .hi = 0xa8f7, .kind = .letter },
    .{ .lo = 0xa8fb, .hi = 0xa8fb, .kind = .letter },
    .{ .lo = 0xa8fd, .hi = 0xa8fe, .kind = .letter },
    .{ .lo = 0xa8ff, .hi = 0xa8ff, .kind = .mark },
    .{ .lo = 0xa900, .hi = 0xa909, .kind = .number },
    .{ .lo = 0xa90a, .hi = 0xa925, .kind = .letter },
    .{ .lo = 0xa926, .hi = 0xa92d, .kind = .mark },
    .{ .lo = 0xa930, .hi = 0xa946, .kind = .letter },
    .{ .lo = 0xa947, .hi = 0xa953, .kind = .mark },
    .{ .lo = 0xa960, .hi = 0xa97c, .kind = .letter },
    .{ .lo = 0xa980, .hi = 0xa983, .kind = .mark },
    .{ .lo = 0xa984, .hi = 0xa9b2, .kind = .letter },
    .{ .lo = 0xa9b3, .hi = 0xa9c0, .kind = .mark },
    .{ .lo = 0xa9cf, .hi = 0xa9cf, .kind = .letter },
    .{ .lo = 0xa9d0, .hi = 0xa9d9, .kind = .number },
    .{ .lo = 0xa9e0, .hi = 0xa9e4, .kind = .letter },
    .{ .lo = 0xa9e5, .hi = 0xa9e5, .kind = .mark },
    .{ .lo = 0xa9e6, .hi = 0xa9ef, .kind = .letter },
    .{ .lo = 0xa9f0, .hi = 0xa9f9, .kind = .number },
    .{ .lo = 0xa9fa, .hi = 0xa9fe, .kind = .letter },
    .{ .lo = 0xaa00, .hi = 0xaa28, .kind = .letter },
    .{ .lo = 0xaa29, .hi = 0xaa36, .kind = .mark },
    .{ .lo = 0xaa40, .hi = 0xaa42, .kind = .letter },
    .{ .lo = 0xaa43, .hi = 0xaa43, .kind = .mark },
    .{ .lo = 0xaa44, .hi = 0xaa4b, .kind = .letter },
    .{ .lo = 0xaa4c, .hi = 0xaa4d, .kind = .mark },
    .{ .lo = 0xaa50, .hi = 0xaa59, .kind = .number },
    .{ .lo = 0xaa60, .hi = 0xaa76, .kind = .letter },
    .{ .lo = 0xaa7a, .hi = 0xaa7a, .kind = .letter },
    .{ .lo = 0xaa7b, .hi = 0xaa7d, .kind = .mark },
    .{ .lo = 0xaa7e, .hi = 0xaaaf, .kind = .letter },
    .{ .lo = 0xaab0, .hi = 0xaab0, .kind = .mark },
    .{ .lo = 0xaab1, .hi = 0xaab1, .kind = .letter },
    .{ .lo = 0xaab2, .hi = 0xaab4, .kind = .mark },
    .{ .lo = 0xaab5, .hi = 0xaab6, .kind = .letter },
    .{ .lo = 0xaab7, .hi = 0xaab8, .kind = .mark },
    .{ .lo = 0xaab9, .hi = 0xaabd, .kind = .letter },
    .{ .lo = 0xaabe, .hi = 0xaabf, .kind = .mark },
    .{ .lo = 0xaac0, .hi = 0xaac0, .kind = .letter },
    .{ .lo = 0xaac1, .hi = 0xaac1, .kind = .mark },
    .{ .lo = 0xaac2, .hi = 0xaac2, .kind = .letter },
    .{ .lo = 0xaadb, .hi = 0xaadd, .kind = .letter },
    .{ .lo = 0xaae0, .hi = 0xaaea, .kind = .letter },
    .{ .lo = 0xaaeb, .hi = 0xaaef, .kind = .mark },
    .{ .lo = 0xaaf2, .hi = 0xaaf4, .kind = .letter },
    .{ .lo = 0xaaf5, .hi = 0xaaf6, .kind = .mark },
    .{ .lo = 0xab01, .hi = 0xab06, .kind = .letter },
    .{ .lo = 0xab09, .hi = 0xab0e, .kind = .letter },
    .{ .lo = 0xab11, .hi = 0xab16, .kind = .letter },
    .{ .lo = 0xab20, .hi = 0xab26, .kind = .letter },
    .{ .lo = 0xab28, .hi = 0xab2e, .kind = .letter },
    .{ .lo = 0xab30, .hi = 0xab5a, .kind = .letter },
    .{ .lo = 0xab5c, .hi = 0xab69, .kind = .letter },
    .{ .lo = 0xab70, .hi = 0xabe2, .kind = .letter },
    .{ .lo = 0xabe3, .hi = 0xabea, .kind = .mark },
    .{ .lo = 0xabec, .hi = 0xabed, .kind = .mark },
    .{ .lo = 0xabf0, .hi = 0xabf9, .kind = .number },
    .{ .lo = 0xac00, .hi = 0xd7a3, .kind = .letter },
    .{ .lo = 0xd7b0, .hi = 0xd7c6, .kind = .letter },
    .{ .lo = 0xd7cb, .hi = 0xd7fb, .kind = .letter },
    .{ .lo = 0xf900, .hi = 0xfa6d, .kind = .letter },
    .{ .lo = 0xfa70, .hi = 0xfad9, .kind = .letter },
    .{ .lo = 0xfb00, .hi = 0xfb06, .kind = .letter },
    .{ .lo = 0xfb13, .hi = 0xfb17, .kind = .letter },
    .{ .lo = 0xfb1d, .hi = 0xfb1d, .kind = .letter },
    .{ .lo = 0xfb1e, .hi = 0xfb1e, .kind = .mark },
    .{ .lo = 0xfb1f, .hi = 0xfb28, .kind = .letter },
    .{ .lo = 0xfb2a, .hi = 0xfb36, .kind = .letter },
    .{ .lo = 0xfb38, .hi = 0xfb3c, .kind = .letter },
    .{ .lo = 0xfb3e, .hi = 0xfb3e, .kind = .letter },
    .{ .lo = 0xfb40, .hi = 0xfb41, .kind = .letter },
    .{ .lo = 0xfb43, .hi = 0xfb44, .kind = .letter },
    .{ .lo = 0xfb46, .hi = 0xfbb1, .kind = .letter },
    .{ .lo = 0xfbd3, .hi = 0xfd3d, .kind = .letter },
    .{ .lo = 0xfd50, .hi = 0xfd8f, .kind = .letter },
    .{ .lo = 0xfd92, .hi = 0xfdc7, .kind = .letter },
    .{ .lo = 0xfdf0, .hi = 0xfdfb, .kind = .letter },
    .{ .lo = 0xfe00, .hi = 0xfe0f, .kind = .mark },
    .{ .lo = 0xfe20, .hi = 0xfe2f, .kind = .mark },
    .{ .lo = 0xfe70, .hi = 0xfe74, .kind = .letter },
    .{ .lo = 0xfe76, .hi = 0xfefc, .kind = .letter },
    .{ .lo = 0xff10, .hi = 0xff19, .kind = .number },
    .{ .lo = 0xff21, .hi = 0xff3a, .kind = .letter },
    .{ .lo = 0xff41, .hi = 0xff5a, .kind = .letter },
    .{ .lo = 0xff66, .hi = 0xffbe, .kind = .letter },
    .{ .lo = 0xffc2, .hi = 0xffc7, .kind = .letter },
    .{ .lo = 0xffca, .hi = 0xffcf, .kind = .letter },
    .{ .lo = 0xffd2, .hi = 0xffd7, .kind = .letter },
    .{ .lo = 0xffda, .hi = 0xffdc, .kind = .letter },
    .{ .lo = 0x10000, .hi = 0x1000b, .kind = .letter },
    .{ .lo = 0x1000d, .hi = 0x10026, .kind = .letter },
    .{ .lo = 0x10028, .hi = 0x1003a, .kind = .letter },
    .{ .lo = 0x1003c, .hi = 0x1003d, .kind = .letter },
    .{ .lo = 0x1003f, .hi = 0x1004d, .kind = .letter },
    .{ .lo = 0x10050, .hi = 0x1005d, .kind = .letter },
    .{ .lo = 0x10080, .hi = 0x100fa, .kind = .letter },
    .{ .lo = 0x10107, .hi = 0x10133, .kind = .number },
    .{ .lo = 0x10140, .hi = 0x10178, .kind = .number },
    .{ .lo = 0x1018a, .hi = 0x1018b, .kind = .number },
    .{ .lo = 0x101fd, .hi = 0x101fd, .kind = .mark },
    .{ .lo = 0x10280, .hi = 0x1029c, .kind = .letter },
    .{ .lo = 0x102a0, .hi = 0x102d0, .kind = .letter },
    .{ .lo = 0x102e0, .hi = 0x102e0, .kind = .mark },
    .{ .lo = 0x102e1, .hi = 0x102fb, .kind = .number },
    .{ .lo = 0x10300, .hi = 0x1031f, .kind = .letter },
    .{ .lo = 0x10320, .hi = 0x10323, .kind = .number },
    .{ .lo = 0x1032d, .hi = 0x10340, .kind = .letter },
    .{ .lo = 0x10341, .hi = 0x10341, .kind = .number },
    .{ .lo = 0x10342, .hi = 0x10349, .kind = .letter },
    .{ .lo = 0x1034a, .hi = 0x1034a, .kind = .number },
    .{ .lo = 0x10350, .hi = 0x10375, .kind = .letter },
    .{ .lo = 0x10376, .hi = 0x1037a, .kind = .mark },
    .{ .lo = 0x10380, .hi = 0x1039d, .kind = .letter },
    .{ .lo = 0x103a0, .hi = 0x103c3, .kind = .letter },
    .{ .lo = 0x103c8, .hi = 0x103cf, .kind = .letter },
    .{ .lo = 0x103d1, .hi = 0x103d5, .kind = .number },
    .{ .lo = 0x10400, .hi = 0x1049d, .kind = .letter },
    .{ .lo = 0x104a0, .hi = 0x104a9, .kind = .number },
    .{ .lo = 0x104b0, .hi = 0x104d3, .kind = .letter },
    .{ .lo = 0x104d8, .hi = 0x104fb, .kind = .letter },
    .{ .lo = 0x10500, .hi = 0x10527, .kind = .letter },
    .{ .lo = 0x10530, .hi = 0x10563, .kind = .letter },
    .{ .lo = 0x10570, .hi = 0x1057a, .kind = .letter },
    .{ .lo = 0x1057c, .hi = 0x1058a, .kind = .letter },
    .{ .lo = 0x1058c, .hi = 0x10592, .kind = .letter },
    .{ .lo = 0x10594, .hi = 0x10595, .kind = .letter },
    .{ .lo = 0x10597, .hi = 0x105a1, .kind = .letter },
    .{ .lo = 0x105a3, .hi = 0x105b1, .kind = .letter },
    .{ .lo = 0x105b3, .hi = 0x105b9, .kind = .letter },
    .{ .lo = 0x105bb, .hi = 0x105bc, .kind = .letter },
    .{ .lo = 0x105c0, .hi = 0x105f3, .kind = .letter },
    .{ .lo = 0x10600, .hi = 0x10736, .kind = .letter },
    .{ .lo = 0x10740, .hi = 0x10755, .kind = .letter },
    .{ .lo = 0x10760, .hi = 0x10767, .kind = .letter },
    .{ .lo = 0x10780, .hi = 0x10785, .kind = .letter },
    .{ .lo = 0x10787, .hi = 0x107b0, .kind = .letter },
    .{ .lo = 0x107b2, .hi = 0x107ba, .kind = .letter },
    .{ .lo = 0x10800, .hi = 0x10805, .kind = .letter },
    .{ .lo = 0x10808, .hi = 0x10808, .kind = .letter },
    .{ .lo = 0x1080a, .hi = 0x10835, .kind = .letter },
    .{ .lo = 0x10837, .hi = 0x10838, .kind = .letter },
    .{ .lo = 0x1083c, .hi = 0x1083c, .kind = .letter },
    .{ .lo = 0x1083f, .hi = 0x10855, .kind = .letter },
    .{ .lo = 0x10858, .hi = 0x1085f, .kind = .number },
    .{ .lo = 0x10860, .hi = 0x10876, .kind = .letter },
    .{ .lo = 0x10879, .hi = 0x1087f, .kind = .number },
    .{ .lo = 0x10880, .hi = 0x1089e, .kind = .letter },
    .{ .lo = 0x108a7, .hi = 0x108af, .kind = .number },
    .{ .lo = 0x108e0, .hi = 0x108f2, .kind = .letter },
    .{ .lo = 0x108f4, .hi = 0x108f5, .kind = .letter },
    .{ .lo = 0x108fb, .hi = 0x108ff, .kind = .number },
    .{ .lo = 0x10900, .hi = 0x10915, .kind = .letter },
    .{ .lo = 0x10916, .hi = 0x1091b, .kind = .number },
    .{ .lo = 0x10920, .hi = 0x10939, .kind = .letter },
    .{ .lo = 0x10980, .hi = 0x109b7, .kind = .letter },
    .{ .lo = 0x109bc, .hi = 0x109bd, .kind = .number },
    .{ .lo = 0x109be, .hi = 0x109bf, .kind = .letter },
    .{ .lo = 0x109c0, .hi = 0x109cf, .kind = .number },
    .{ .lo = 0x109d2, .hi = 0x109ff, .kind = .number },
    .{ .lo = 0x10a00, .hi = 0x10a00, .kind = .letter },
    .{ .lo = 0x10a01, .hi = 0x10a03, .kind = .mark },
    .{ .lo = 0x10a05, .hi = 0x10a06, .kind = .mark },
    .{ .lo = 0x10a0c, .hi = 0x10a0f, .kind = .mark },
    .{ .lo = 0x10a10, .hi = 0x10a13, .kind = .letter },
    .{ .lo = 0x10a15, .hi = 0x10a17, .kind = .letter },
    .{ .lo = 0x10a19, .hi = 0x10a35, .kind = .letter },
    .{ .lo = 0x10a38, .hi = 0x10a3a, .kind = .mark },
    .{ .lo = 0x10a3f, .hi = 0x10a3f, .kind = .mark },
    .{ .lo = 0x10a40, .hi = 0x10a48, .kind = .number },
    .{ .lo = 0x10a60, .hi = 0x10a7c, .kind = .letter },
    .{ .lo = 0x10a7d, .hi = 0x10a7e, .kind = .number },
    .{ .lo = 0x10a80, .hi = 0x10a9c, .kind = .letter },
    .{ .lo = 0x10a9d, .hi = 0x10a9f, .kind = .number },
    .{ .lo = 0x10ac0, .hi = 0x10ac7, .kind = .letter },
    .{ .lo = 0x10ac9, .hi = 0x10ae4, .kind = .letter },
    .{ .lo = 0x10ae5, .hi = 0x10ae6, .kind = .mark },
    .{ .lo = 0x10aeb, .hi = 0x10aef, .kind = .number },
    .{ .lo = 0x10b00, .hi = 0x10b35, .kind = .letter },
    .{ .lo = 0x10b40, .hi = 0x10b55, .kind = .letter },
    .{ .lo = 0x10b58, .hi = 0x10b5f, .kind = .number },
    .{ .lo = 0x10b60, .hi = 0x10b72, .kind = .letter },
    .{ .lo = 0x10b78, .hi = 0x10b7f, .kind = .number },
    .{ .lo = 0x10b80, .hi = 0x10b91, .kind = .letter },
    .{ .lo = 0x10ba9, .hi = 0x10baf, .kind = .number },
    .{ .lo = 0x10c00, .hi = 0x10c48, .kind = .letter },
    .{ .lo = 0x10c80, .hi = 0x10cb2, .kind = .letter },
    .{ .lo = 0x10cc0, .hi = 0x10cf2, .kind = .letter },
    .{ .lo = 0x10cfa, .hi = 0x10cff, .kind = .number },
    .{ .lo = 0x10d00, .hi = 0x10d23, .kind = .letter },
    .{ .lo = 0x10d24, .hi = 0x10d27, .kind = .mark },
    .{ .lo = 0x10d30, .hi = 0x10d39, .kind = .number },
    .{ .lo = 0x10d40, .hi = 0x10d49, .kind = .number },
    .{ .lo = 0x10d4a, .hi = 0x10d65, .kind = .letter },
    .{ .lo = 0x10d69, .hi = 0x10d6d, .kind = .mark },
    .{ .lo = 0x10d6f, .hi = 0x10d85, .kind = .letter },
    .{ .lo = 0x10e60, .hi = 0x10e7e, .kind = .number },
    .{ .lo = 0x10e80, .hi = 0x10ea9, .kind = .letter },
    .{ .lo = 0x10eab, .hi = 0x10eac, .kind = .mark },
    .{ .lo = 0x10eb0, .hi = 0x10eb1, .kind = .letter },
    .{ .lo = 0x10ec2, .hi = 0x10ec4, .kind = .letter },
    .{ .lo = 0x10efc, .hi = 0x10eff, .kind = .mark },
    .{ .lo = 0x10f00, .hi = 0x10f1c, .kind = .letter },
    .{ .lo = 0x10f1d, .hi = 0x10f26, .kind = .number },
    .{ .lo = 0x10f27, .hi = 0x10f27, .kind = .letter },
    .{ .lo = 0x10f30, .hi = 0x10f45, .kind = .letter },
    .{ .lo = 0x10f46, .hi = 0x10f50, .kind = .mark },
    .{ .lo = 0x10f51, .hi = 0x10f54, .kind = .number },
    .{ .lo = 0x10f70, .hi = 0x10f81, .kind = .letter },
    .{ .lo = 0x10f82, .hi = 0x10f85, .kind = .mark },
    .{ .lo = 0x10fb0, .hi = 0x10fc4, .kind = .letter },
    .{ .lo = 0x10fc5, .hi = 0x10fcb, .kind = .number },
    .{ .lo = 0x10fe0, .hi = 0x10ff6, .kind = .letter },
    .{ .lo = 0x11000, .hi = 0x11002, .kind = .mark },
    .{ .lo = 0x11003, .hi = 0x11037, .kind = .letter },
    .{ .lo = 0x11038, .hi = 0x11046, .kind = .mark },
    .{ .lo = 0x11052, .hi = 0x1106f, .kind = .number },
    .{ .lo = 0x11070, .hi = 0x11070, .kind = .mark },
    .{ .lo = 0x11071, .hi = 0x11072, .kind = .letter },
    .{ .lo = 0x11073, .hi = 0x11074, .kind = .mark },
    .{ .lo = 0x11075, .hi = 0x11075, .kind = .letter },
    .{ .lo = 0x1107f, .hi = 0x11082, .kind = .mark },
    .{ .lo = 0x11083, .hi = 0x110af, .kind = .letter },
    .{ .lo = 0x110b0, .hi = 0x110ba, .kind = .mark },
    .{ .lo = 0x110c2, .hi = 0x110c2, .kind = .mark },
    .{ .lo = 0x110d0, .hi = 0x110e8, .kind = .letter },
    .{ .lo = 0x110f0, .hi = 0x110f9, .kind = .number },
    .{ .lo = 0x11100, .hi = 0x11102, .kind = .mark },
    .{ .lo = 0x11103, .hi = 0x11126, .kind = .letter },
    .{ .lo = 0x11127, .hi = 0x11134, .kind = .mark },
    .{ .lo = 0x11136, .hi = 0x1113f, .kind = .number },
    .{ .lo = 0x11144, .hi = 0x11144, .kind = .letter },
    .{ .lo = 0x11145, .hi = 0x11146, .kind = .mark },
    .{ .lo = 0x11147, .hi = 0x11147, .kind = .letter },
    .{ .lo = 0x11150, .hi = 0x11172, .kind = .letter },
    .{ .lo = 0x11173, .hi = 0x11173, .kind = .mark },
    .{ .lo = 0x11176, .hi = 0x11176, .kind = .letter },
    .{ .lo = 0x11180, .hi = 0x11182, .kind = .mark },
    .{ .lo = 0x11183, .hi = 0x111b2, .kind = .letter },
    .{ .lo = 0x111b3, .hi = 0x111c0, .kind = .mark },
    .{ .lo = 0x111c1, .hi = 0x111c4, .kind = .letter },
    .{ .lo = 0x111c9, .hi = 0x111cc, .kind = .mark },
    .{ .lo = 0x111ce, .hi = 0x111cf, .kind = .mark },
    .{ .lo = 0x111d0, .hi = 0x111d9, .kind = .number },
    .{ .lo = 0x111da, .hi = 0x111da, .kind = .letter },
    .{ .lo = 0x111dc, .hi = 0x111dc, .kind = .letter },
    .{ .lo = 0x111e1, .hi = 0x111f4, .kind = .number },
    .{ .lo = 0x11200, .hi = 0x11211, .kind = .letter },
    .{ .lo = 0x11213, .hi = 0x1122b, .kind = .letter },
    .{ .lo = 0x1122c, .hi = 0x11237, .kind = .mark },
    .{ .lo = 0x1123e, .hi = 0x1123e, .kind = .mark },
    .{ .lo = 0x1123f, .hi = 0x11240, .kind = .letter },
    .{ .lo = 0x11241, .hi = 0x11241, .kind = .mark },
    .{ .lo = 0x11280, .hi = 0x11286, .kind = .letter },
    .{ .lo = 0x11288, .hi = 0x11288, .kind = .letter },
    .{ .lo = 0x1128a, .hi = 0x1128d, .kind = .letter },
    .{ .lo = 0x1128f, .hi = 0x1129d, .kind = .letter },
    .{ .lo = 0x1129f, .hi = 0x112a8, .kind = .letter },
    .{ .lo = 0x112b0, .hi = 0x112de, .kind = .letter },
    .{ .lo = 0x112df, .hi = 0x112ea, .kind = .mark },
    .{ .lo = 0x112f0, .hi = 0x112f9, .kind = .number },
    .{ .lo = 0x11300, .hi = 0x11303, .kind = .mark },
    .{ .lo = 0x11305, .hi = 0x1130c, .kind = .letter },
    .{ .lo = 0x1130f, .hi = 0x11310, .kind = .letter },
    .{ .lo = 0x11313, .hi = 0x11328, .kind = .letter },
    .{ .lo = 0x1132a, .hi = 0x11330, .kind = .letter },
    .{ .lo = 0x11332, .hi = 0x11333, .kind = .letter },
    .{ .lo = 0x11335, .hi = 0x11339, .kind = .letter },
    .{ .lo = 0x1133b, .hi = 0x1133c, .kind = .mark },
    .{ .lo = 0x1133d, .hi = 0x1133d, .kind = .letter },
    .{ .lo = 0x1133e, .hi = 0x11344, .kind = .mark },
    .{ .lo = 0x11347, .hi = 0x11348, .kind = .mark },
    .{ .lo = 0x1134b, .hi = 0x1134d, .kind = .mark },
    .{ .lo = 0x11350, .hi = 0x11350, .kind = .letter },
    .{ .lo = 0x11357, .hi = 0x11357, .kind = .mark },
    .{ .lo = 0x1135d, .hi = 0x11361, .kind = .letter },
    .{ .lo = 0x11362, .hi = 0x11363, .kind = .mark },
    .{ .lo = 0x11366, .hi = 0x1136c, .kind = .mark },
    .{ .lo = 0x11370, .hi = 0x11374, .kind = .mark },
    .{ .lo = 0x11380, .hi = 0x11389, .kind = .letter },
    .{ .lo = 0x1138b, .hi = 0x1138b, .kind = .letter },
    .{ .lo = 0x1138e, .hi = 0x1138e, .kind = .letter },
    .{ .lo = 0x11390, .hi = 0x113b5, .kind = .letter },
    .{ .lo = 0x113b7, .hi = 0x113b7, .kind = .letter },
    .{ .lo = 0x113b8, .hi = 0x113c0, .kind = .mark },
    .{ .lo = 0x113c2, .hi = 0x113c2, .kind = .mark },
    .{ .lo = 0x113c5, .hi = 0x113c5, .kind = .mark },
    .{ .lo = 0x113c7, .hi = 0x113ca, .kind = .mark },
    .{ .lo = 0x113cc, .hi = 0x113d0, .kind = .mark },
    .{ .lo = 0x113d1, .hi = 0x113d1, .kind = .letter },
    .{ .lo = 0x113d2, .hi = 0x113d2, .kind = .mark },
    .{ .lo = 0x113d3, .hi = 0x113d3, .kind = .letter },
    .{ .lo = 0x113e1, .hi = 0x113e2, .kind = .mark },
    .{ .lo = 0x11400, .hi = 0x11434, .kind = .letter },
    .{ .lo = 0x11435, .hi = 0x11446, .kind = .mark },
    .{ .lo = 0x11447, .hi = 0x1144a, .kind = .letter },
    .{ .lo = 0x11450, .hi = 0x11459, .kind = .number },
    .{ .lo = 0x1145e, .hi = 0x1145e, .kind = .mark },
    .{ .lo = 0x1145f, .hi = 0x11461, .kind = .letter },
    .{ .lo = 0x11480, .hi = 0x114af, .kind = .letter },
    .{ .lo = 0x114b0, .hi = 0x114c3, .kind = .mark },
    .{ .lo = 0x114c4, .hi = 0x114c5, .kind = .letter },
    .{ .lo = 0x114c7, .hi = 0x114c7, .kind = .letter },
    .{ .lo = 0x114d0, .hi = 0x114d9, .kind = .number },
    .{ .lo = 0x11580, .hi = 0x115ae, .kind = .letter },
    .{ .lo = 0x115af, .hi = 0x115b5, .kind = .mark },
    .{ .lo = 0x115b8, .hi = 0x115c0, .kind = .mark },
    .{ .lo = 0x115d8, .hi = 0x115db, .kind = .letter },
    .{ .lo = 0x115dc, .hi = 0x115dd, .kind = .mark },
    .{ .lo = 0x11600, .hi = 0x1162f, .kind = .letter },
    .{ .lo = 0x11630, .hi = 0x11640, .kind = .mark },
    .{ .lo = 0x11644, .hi = 0x11644, .kind = .letter },
    .{ .lo = 0x11650, .hi = 0x11659, .kind = .number },
    .{ .lo = 0x11680, .hi = 0x116aa, .kind = .letter },
    .{ .lo = 0x116ab, .hi = 0x116b7, .kind = .mark },
    .{ .lo = 0x116b8, .hi = 0x116b8, .kind = .letter },
    .{ .lo = 0x116c0, .hi = 0x116c9, .kind = .number },
    .{ .lo = 0x116d0, .hi = 0x116e3, .kind = .number },
    .{ .lo = 0x11700, .hi = 0x1171a, .kind = .letter },
    .{ .lo = 0x1171d, .hi = 0x1172b, .kind = .mark },
    .{ .lo = 0x11730, .hi = 0x1173b, .kind = .number },
    .{ .lo = 0x11740, .hi = 0x11746, .kind = .letter },
    .{ .lo = 0x11800, .hi = 0x1182b, .kind = .letter },
    .{ .lo = 0x1182c, .hi = 0x1183a, .kind = .mark },
    .{ .lo = 0x118a0, .hi = 0x118df, .kind = .letter },
    .{ .lo = 0x118e0, .hi = 0x118f2, .kind = .number },
    .{ .lo = 0x118ff, .hi = 0x11906, .kind = .letter },
    .{ .lo = 0x11909, .hi = 0x11909, .kind = .letter },
    .{ .lo = 0x1190c, .hi = 0x11913, .kind = .letter },
    .{ .lo = 0x11915, .hi = 0x11916, .kind = .letter },
    .{ .lo = 0x11918, .hi = 0x1192f, .kind = .letter },
    .{ .lo = 0x11930, .hi = 0x11935, .kind = .mark },
    .{ .lo = 0x11937, .hi = 0x11938, .kind = .mark },
    .{ .lo = 0x1193b, .hi = 0x1193e, .kind = .mark },
    .{ .lo = 0x1193f, .hi = 0x1193f, .kind = .letter },
    .{ .lo = 0x11940, .hi = 0x11940, .kind = .mark },
    .{ .lo = 0x11941, .hi = 0x11941, .kind = .letter },
    .{ .lo = 0x11942, .hi = 0x11943, .kind = .mark },
    .{ .lo = 0x11950, .hi = 0x11959, .kind = .number },
    .{ .lo = 0x119a0, .hi = 0x119a7, .kind = .letter },
    .{ .lo = 0x119aa, .hi = 0x119d0, .kind = .letter },
    .{ .lo = 0x119d1, .hi = 0x119d7, .kind = .mark },
    .{ .lo = 0x119da, .hi = 0x119e0, .kind = .mark },
    .{ .lo = 0x119e1, .hi = 0x119e1, .kind = .letter },
    .{ .lo = 0x119e3, .hi = 0x119e3, .kind = .letter },
    .{ .lo = 0x119e4, .hi = 0x119e4, .kind = .mark },
    .{ .lo = 0x11a00, .hi = 0x11a00, .kind = .letter },
    .{ .lo = 0x11a01, .hi = 0x11a0a, .kind = .mark },
    .{ .lo = 0x11a0b, .hi = 0x11a32, .kind = .letter },
    .{ .lo = 0x11a33, .hi = 0x11a39, .kind = .mark },
    .{ .lo = 0x11a3a, .hi = 0x11a3a, .kind = .letter },
    .{ .lo = 0x11a3b, .hi = 0x11a3e, .kind = .mark },
    .{ .lo = 0x11a47, .hi = 0x11a47, .kind = .mark },
    .{ .lo = 0x11a50, .hi = 0x11a50, .kind = .letter },
    .{ .lo = 0x11a51, .hi = 0x11a5b, .kind = .mark },
    .{ .lo = 0x11a5c, .hi = 0x11a89, .kind = .letter },
    .{ .lo = 0x11a8a, .hi = 0x11a99, .kind = .mark },
    .{ .lo = 0x11a9d, .hi = 0x11a9d, .kind = .letter },
    .{ .lo = 0x11ab0, .hi = 0x11af8, .kind = .letter },
    .{ .lo = 0x11bc0, .hi = 0x11be0, .kind = .letter },
    .{ .lo = 0x11bf0, .hi = 0x11bf9, .kind = .number },
    .{ .lo = 0x11c00, .hi = 0x11c08, .kind = .letter },
    .{ .lo = 0x11c0a, .hi = 0x11c2e, .kind = .letter },
    .{ .lo = 0x11c2f, .hi = 0x11c36, .kind = .mark },
    .{ .lo = 0x11c38, .hi = 0x11c3f, .kind = .mark },
    .{ .lo = 0x11c40, .hi = 0x11c40, .kind = .letter },
    .{ .lo = 0x11c50, .hi = 0x11c6c, .kind = .number },
    .{ .lo = 0x11c72, .hi = 0x11c8f, .kind = .letter },
    .{ .lo = 0x11c92, .hi = 0x11ca7, .kind = .mark },
    .{ .lo = 0x11ca9, .hi = 0x11cb6, .kind = .mark },
    .{ .lo = 0x11d00, .hi = 0x11d06, .kind = .letter },
    .{ .lo = 0x11d08, .hi = 0x11d09, .kind = .letter },
    .{ .lo = 0x11d0b, .hi = 0x11d30, .kind = .letter },
    .{ .lo = 0x11d31, .hi = 0x11d36, .kind = .mark },
    .{ .lo = 0x11d3a, .hi = 0x11d3a, .kind = .mark },
    .{ .lo = 0x11d3c, .hi = 0x11d3d, .kind = .mark },
    .{ .lo = 0x11d3f, .hi = 0x11d45, .kind = .mark },
    .{ .lo = 0x11d46, .hi = 0x11d46, .kind = .letter },
    .{ .lo = 0x11d47, .hi = 0x11d47, .kind = .mark },
    .{ .lo = 0x11d50, .hi = 0x11d59, .kind = .number },
    .{ .lo = 0x11d60, .hi = 0x11d65, .kind = .letter },
    .{ .lo = 0x11d67, .hi = 0x11d68, .kind = .letter },
    .{ .lo = 0x11d6a, .hi = 0x11d89, .kind = .letter },
    .{ .lo = 0x11d8a, .hi = 0x11d8e, .kind = .mark },
    .{ .lo = 0x11d90, .hi = 0x11d91, .kind = .mark },
    .{ .lo = 0x11d93, .hi = 0x11d97, .kind = .mark },
    .{ .lo = 0x11d98, .hi = 0x11d98, .kind = .letter },
    .{ .lo = 0x11da0, .hi = 0x11da9, .kind = .number },
    .{ .lo = 0x11ee0, .hi = 0x11ef2, .kind = .letter },
    .{ .lo = 0x11ef3, .hi = 0x11ef6, .kind = .mark },
    .{ .lo = 0x11f00, .hi = 0x11f01, .kind = .mark },
    .{ .lo = 0x11f02, .hi = 0x11f02, .kind = .letter },
    .{ .lo = 0x11f03, .hi = 0x11f03, .kind = .mark },
    .{ .lo = 0x11f04, .hi = 0x11f10, .kind = .letter },
    .{ .lo = 0x11f12, .hi = 0x11f33, .kind = .letter },
    .{ .lo = 0x11f34, .hi = 0x11f3a, .kind = .mark },
    .{ .lo = 0x11f3e, .hi = 0x11f42, .kind = .mark },
    .{ .lo = 0x11f50, .hi = 0x11f59, .kind = .number },
    .{ .lo = 0x11f5a, .hi = 0x11f5a, .kind = .mark },
    .{ .lo = 0x11fb0, .hi = 0x11fb0, .kind = .letter },
    .{ .lo = 0x11fc0, .hi = 0x11fd4, .kind = .number },
    .{ .lo = 0x12000, .hi = 0x12399, .kind = .letter },
    .{ .lo = 0x12400, .hi = 0x1246e, .kind = .number },
    .{ .lo = 0x12480, .hi = 0x12543, .kind = .letter },
    .{ .lo = 0x12f90, .hi = 0x12ff0, .kind = .letter },
    .{ .lo = 0x13000, .hi = 0x1342f, .kind = .letter },
    .{ .lo = 0x13440, .hi = 0x13440, .kind = .mark },
    .{ .lo = 0x13441, .hi = 0x13446, .kind = .letter },
    .{ .lo = 0x13447, .hi = 0x13455, .kind = .mark },
    .{ .lo = 0x13460, .hi = 0x143fa, .kind = .letter },
    .{ .lo = 0x14400, .hi = 0x14646, .kind = .letter },
    .{ .lo = 0x16100, .hi = 0x1611d, .kind = .letter },
    .{ .lo = 0x1611e, .hi = 0x1612f, .kind = .mark },
    .{ .lo = 0x16130, .hi = 0x16139, .kind = .number },
    .{ .lo = 0x16800, .hi = 0x16a38, .kind = .letter },
    .{ .lo = 0x16a40, .hi = 0x16a5e, .kind = .letter },
    .{ .lo = 0x16a60, .hi = 0x16a69, .kind = .number },
    .{ .lo = 0x16a70, .hi = 0x16abe, .kind = .letter },
    .{ .lo = 0x16ac0, .hi = 0x16ac9, .kind = .number },
    .{ .lo = 0x16ad0, .hi = 0x16aed, .kind = .letter },
    .{ .lo = 0x16af0, .hi = 0x16af4, .kind = .mark },
    .{ .lo = 0x16b00, .hi = 0x16b2f, .kind = .letter },
    .{ .lo = 0x16b30, .hi = 0x16b36, .kind = .mark },
    .{ .lo = 0x16b40, .hi = 0x16b43, .kind = .letter },
    .{ .lo = 0x16b50, .hi = 0x16b59, .kind = .number },
    .{ .lo = 0x16b5b, .hi = 0x16b61, .kind = .number },
    .{ .lo = 0x16b63, .hi = 0x16b77, .kind = .letter },
    .{ .lo = 0x16b7d, .hi = 0x16b8f, .kind = .letter },
    .{ .lo = 0x16d40, .hi = 0x16d6c, .kind = .letter },
    .{ .lo = 0x16d70, .hi = 0x16d79, .kind = .number },
    .{ .lo = 0x16e40, .hi = 0x16e7f, .kind = .letter },
    .{ .lo = 0x16e80, .hi = 0x16e96, .kind = .number },
    .{ .lo = 0x16f00, .hi = 0x16f4a, .kind = .letter },
    .{ .lo = 0x16f4f, .hi = 0x16f4f, .kind = .mark },
    .{ .lo = 0x16f50, .hi = 0x16f50, .kind = .letter },
    .{ .lo = 0x16f51, .hi = 0x16f87, .kind = .mark },
    .{ .lo = 0x16f8f, .hi = 0x16f92, .kind = .mark },
    .{ .lo = 0x16f93, .hi = 0x16f9f, .kind = .letter },
    .{ .lo = 0x16fe0, .hi = 0x16fe1, .kind = .letter },
    .{ .lo = 0x16fe3, .hi = 0x16fe3, .kind = .letter },
    .{ .lo = 0x16fe4, .hi = 0x16fe4, .kind = .mark },
    .{ .lo = 0x16ff0, .hi = 0x16ff1, .kind = .mark },
    .{ .lo = 0x17000, .hi = 0x187f7, .kind = .letter },
    .{ .lo = 0x18800, .hi = 0x18cd5, .kind = .letter },
    .{ .lo = 0x18cff, .hi = 0x18d08, .kind = .letter },
    .{ .lo = 0x1aff0, .hi = 0x1aff3, .kind = .letter },
    .{ .lo = 0x1aff5, .hi = 0x1affb, .kind = .letter },
    .{ .lo = 0x1affd, .hi = 0x1affe, .kind = .letter },
    .{ .lo = 0x1b000, .hi = 0x1b122, .kind = .letter },
    .{ .lo = 0x1b132, .hi = 0x1b132, .kind = .letter },
    .{ .lo = 0x1b150, .hi = 0x1b152, .kind = .letter },
    .{ .lo = 0x1b155, .hi = 0x1b155, .kind = .letter },
    .{ .lo = 0x1b164, .hi = 0x1b167, .kind = .letter },
    .{ .lo = 0x1b170, .hi = 0x1b2fb, .kind = .letter },
    .{ .lo = 0x1bc00, .hi = 0x1bc6a, .kind = .letter },
    .{ .lo = 0x1bc70, .hi = 0x1bc7c, .kind = .letter },
    .{ .lo = 0x1bc80, .hi = 0x1bc88, .kind = .letter },
    .{ .lo = 0x1bc90, .hi = 0x1bc99, .kind = .letter },
    .{ .lo = 0x1bc9d, .hi = 0x1bc9e, .kind = .mark },
    .{ .lo = 0x1ccf0, .hi = 0x1ccf9, .kind = .number },
    .{ .lo = 0x1cf00, .hi = 0x1cf2d, .kind = .mark },
    .{ .lo = 0x1cf30, .hi = 0x1cf46, .kind = .mark },
    .{ .lo = 0x1d165, .hi = 0x1d169, .kind = .mark },
    .{ .lo = 0x1d16d, .hi = 0x1d172, .kind = .mark },
    .{ .lo = 0x1d17b, .hi = 0x1d182, .kind = .mark },
    .{ .lo = 0x1d185, .hi = 0x1d18b, .kind = .mark },
    .{ .lo = 0x1d1aa, .hi = 0x1d1ad, .kind = .mark },
    .{ .lo = 0x1d242, .hi = 0x1d244, .kind = .mark },
    .{ .lo = 0x1d2c0, .hi = 0x1d2d3, .kind = .number },
    .{ .lo = 0x1d2e0, .hi = 0x1d2f3, .kind = .number },
    .{ .lo = 0x1d360, .hi = 0x1d378, .kind = .number },
    .{ .lo = 0x1d400, .hi = 0x1d454, .kind = .letter },
    .{ .lo = 0x1d456, .hi = 0x1d49c, .kind = .letter },
    .{ .lo = 0x1d49e, .hi = 0x1d49f, .kind = .letter },
    .{ .lo = 0x1d4a2, .hi = 0x1d4a2, .kind = .letter },
    .{ .lo = 0x1d4a5, .hi = 0x1d4a6, .kind = .letter },
    .{ .lo = 0x1d4a9, .hi = 0x1d4ac, .kind = .letter },
    .{ .lo = 0x1d4ae, .hi = 0x1d4b9, .kind = .letter },
    .{ .lo = 0x1d4bb, .hi = 0x1d4bb, .kind = .letter },
    .{ .lo = 0x1d4bd, .hi = 0x1d4c3, .kind = .letter },
    .{ .lo = 0x1d4c5, .hi = 0x1d505, .kind = .letter },
    .{ .lo = 0x1d507, .hi = 0x1d50a, .kind = .letter },
    .{ .lo = 0x1d50d, .hi = 0x1d514, .kind = .letter },
    .{ .lo = 0x1d516, .hi = 0x1d51c, .kind = .letter },
    .{ .lo = 0x1d51e, .hi = 0x1d539, .kind = .letter },
    .{ .lo = 0x1d53b, .hi = 0x1d53e, .kind = .letter },
    .{ .lo = 0x1d540, .hi = 0x1d544, .kind = .letter },
    .{ .lo = 0x1d546, .hi = 0x1d546, .kind = .letter },
    .{ .lo = 0x1d54a, .hi = 0x1d550, .kind = .letter },
    .{ .lo = 0x1d552, .hi = 0x1d6a5, .kind = .letter },
    .{ .lo = 0x1d6a8, .hi = 0x1d6c0, .kind = .letter },
    .{ .lo = 0x1d6c2, .hi = 0x1d6da, .kind = .letter },
    .{ .lo = 0x1d6dc, .hi = 0x1d6fa, .kind = .letter },
    .{ .lo = 0x1d6fc, .hi = 0x1d714, .kind = .letter },
    .{ .lo = 0x1d716, .hi = 0x1d734, .kind = .letter },
    .{ .lo = 0x1d736, .hi = 0x1d74e, .kind = .letter },
    .{ .lo = 0x1d750, .hi = 0x1d76e, .kind = .letter },
    .{ .lo = 0x1d770, .hi = 0x1d788, .kind = .letter },
    .{ .lo = 0x1d78a, .hi = 0x1d7a8, .kind = .letter },
    .{ .lo = 0x1d7aa, .hi = 0x1d7c2, .kind = .letter },
    .{ .lo = 0x1d7c4, .hi = 0x1d7cb, .kind = .letter },
    .{ .lo = 0x1d7ce, .hi = 0x1d7ff, .kind = .number },
    .{ .lo = 0x1da00, .hi = 0x1da36, .kind = .mark },
    .{ .lo = 0x1da3b, .hi = 0x1da6c, .kind = .mark },
    .{ .lo = 0x1da75, .hi = 0x1da75, .kind = .mark },
    .{ .lo = 0x1da84, .hi = 0x1da84, .kind = .mark },
    .{ .lo = 0x1da9b, .hi = 0x1da9f, .kind = .mark },
    .{ .lo = 0x1daa1, .hi = 0x1daaf, .kind = .mark },
    .{ .lo = 0x1df00, .hi = 0x1df1e, .kind = .letter },
    .{ .lo = 0x1df25, .hi = 0x1df2a, .kind = .letter },
    .{ .lo = 0x1e000, .hi = 0x1e006, .kind = .mark },
    .{ .lo = 0x1e008, .hi = 0x1e018, .kind = .mark },
    .{ .lo = 0x1e01b, .hi = 0x1e021, .kind = .mark },
    .{ .lo = 0x1e023, .hi = 0x1e024, .kind = .mark },
    .{ .lo = 0x1e026, .hi = 0x1e02a, .kind = .mark },
    .{ .lo = 0x1e030, .hi = 0x1e06d, .kind = .letter },
    .{ .lo = 0x1e08f, .hi = 0x1e08f, .kind = .mark },
    .{ .lo = 0x1e100, .hi = 0x1e12c, .kind = .letter },
    .{ .lo = 0x1e130, .hi = 0x1e136, .kind = .mark },
    .{ .lo = 0x1e137, .hi = 0x1e13d, .kind = .letter },
    .{ .lo = 0x1e140, .hi = 0x1e149, .kind = .number },
    .{ .lo = 0x1e14e, .hi = 0x1e14e, .kind = .letter },
    .{ .lo = 0x1e290, .hi = 0x1e2ad, .kind = .letter },
    .{ .lo = 0x1e2ae, .hi = 0x1e2ae, .kind = .mark },
    .{ .lo = 0x1e2c0, .hi = 0x1e2eb, .kind = .letter },
    .{ .lo = 0x1e2ec, .hi = 0x1e2ef, .kind = .mark },
    .{ .lo = 0x1e2f0, .hi = 0x1e2f9, .kind = .number },
    .{ .lo = 0x1e4d0, .hi = 0x1e4eb, .kind = .letter },
    .{ .lo = 0x1e4ec, .hi = 0x1e4ef, .kind = .mark },
    .{ .lo = 0x1e4f0, .hi = 0x1e4f9, .kind = .number },
    .{ .lo = 0x1e5d0, .hi = 0x1e5ed, .kind = .letter },
    .{ .lo = 0x1e5ee, .hi = 0x1e5ef, .kind = .mark },
    .{ .lo = 0x1e5f0, .hi = 0x1e5f0, .kind = .letter },
    .{ .lo = 0x1e5f1, .hi = 0x1e5fa, .kind = .number },
    .{ .lo = 0x1e7e0, .hi = 0x1e7e6, .kind = .letter },
    .{ .lo = 0x1e7e8, .hi = 0x1e7eb, .kind = .letter },
    .{ .lo = 0x1e7ed, .hi = 0x1e7ee, .kind = .letter },
    .{ .lo = 0x1e7f0, .hi = 0x1e7fe, .kind = .letter },
    .{ .lo = 0x1e800, .hi = 0x1e8c4, .kind = .letter },
    .{ .lo = 0x1e8c7, .hi = 0x1e8cf, .kind = .number },
    .{ .lo = 0x1e8d0, .hi = 0x1e8d6, .kind = .mark },
    .{ .lo = 0x1e900, .hi = 0x1e943, .kind = .letter },
    .{ .lo = 0x1e944, .hi = 0x1e94a, .kind = .mark },
    .{ .lo = 0x1e94b, .hi = 0x1e94b, .kind = .letter },
    .{ .lo = 0x1e950, .hi = 0x1e959, .kind = .number },
    .{ .lo = 0x1ec71, .hi = 0x1ecab, .kind = .number },
    .{ .lo = 0x1ecad, .hi = 0x1ecaf, .kind = .number },
    .{ .lo = 0x1ecb1, .hi = 0x1ecb4, .kind = .number },
    .{ .lo = 0x1ed01, .hi = 0x1ed2d, .kind = .number },
    .{ .lo = 0x1ed2f, .hi = 0x1ed3d, .kind = .number },
    .{ .lo = 0x1ee00, .hi = 0x1ee03, .kind = .letter },
    .{ .lo = 0x1ee05, .hi = 0x1ee1f, .kind = .letter },
    .{ .lo = 0x1ee21, .hi = 0x1ee22, .kind = .letter },
    .{ .lo = 0x1ee24, .hi = 0x1ee24, .kind = .letter },
    .{ .lo = 0x1ee27, .hi = 0x1ee27, .kind = .letter },
    .{ .lo = 0x1ee29, .hi = 0x1ee32, .kind = .letter },
    .{ .lo = 0x1ee34, .hi = 0x1ee37, .kind = .letter },
    .{ .lo = 0x1ee39, .hi = 0x1ee39, .kind = .letter },
    .{ .lo = 0x1ee3b, .hi = 0x1ee3b, .kind = .letter },
    .{ .lo = 0x1ee42, .hi = 0x1ee42, .kind = .letter },
    .{ .lo = 0x1ee47, .hi = 0x1ee47, .kind = .letter },
    .{ .lo = 0x1ee49, .hi = 0x1ee49, .kind = .letter },
    .{ .lo = 0x1ee4b, .hi = 0x1ee4b, .kind = .letter },
    .{ .lo = 0x1ee4d, .hi = 0x1ee4f, .kind = .letter },
    .{ .lo = 0x1ee51, .hi = 0x1ee52, .kind = .letter },
    .{ .lo = 0x1ee54, .hi = 0x1ee54, .kind = .letter },
    .{ .lo = 0x1ee57, .hi = 0x1ee57, .kind = .letter },
    .{ .lo = 0x1ee59, .hi = 0x1ee59, .kind = .letter },
    .{ .lo = 0x1ee5b, .hi = 0x1ee5b, .kind = .letter },
    .{ .lo = 0x1ee5d, .hi = 0x1ee5d, .kind = .letter },
    .{ .lo = 0x1ee5f, .hi = 0x1ee5f, .kind = .letter },
    .{ .lo = 0x1ee61, .hi = 0x1ee62, .kind = .letter },
    .{ .lo = 0x1ee64, .hi = 0x1ee64, .kind = .letter },
    .{ .lo = 0x1ee67, .hi = 0x1ee6a, .kind = .letter },
    .{ .lo = 0x1ee6c, .hi = 0x1ee72, .kind = .letter },
    .{ .lo = 0x1ee74, .hi = 0x1ee77, .kind = .letter },
    .{ .lo = 0x1ee79, .hi = 0x1ee7c, .kind = .letter },
    .{ .lo = 0x1ee7e, .hi = 0x1ee7e, .kind = .letter },
    .{ .lo = 0x1ee80, .hi = 0x1ee89, .kind = .letter },
    .{ .lo = 0x1ee8b, .hi = 0x1ee9b, .kind = .letter },
    .{ .lo = 0x1eea1, .hi = 0x1eea3, .kind = .letter },
    .{ .lo = 0x1eea5, .hi = 0x1eea9, .kind = .letter },
    .{ .lo = 0x1eeab, .hi = 0x1eebb, .kind = .letter },
    .{ .lo = 0x1f100, .hi = 0x1f10c, .kind = .number },
    .{ .lo = 0x1fbf0, .hi = 0x1fbf9, .kind = .number },
    .{ .lo = 0x20000, .hi = 0x2a6df, .kind = .letter },
    .{ .lo = 0x2a700, .hi = 0x2b739, .kind = .letter },
    .{ .lo = 0x2b740, .hi = 0x2b81d, .kind = .letter },
    .{ .lo = 0x2b820, .hi = 0x2cea1, .kind = .letter },
    .{ .lo = 0x2ceb0, .hi = 0x2ebe0, .kind = .letter },
    .{ .lo = 0x2ebf0, .hi = 0x2ee5d, .kind = .letter },
    .{ .lo = 0x2f800, .hi = 0x2fa1d, .kind = .letter },
    .{ .lo = 0x30000, .hi = 0x3134a, .kind = .letter },
    .{ .lo = 0x31350, .hi = 0x323af, .kind = .letter },
    .{ .lo = 0xe0100, .hi = 0xe01ef, .kind = .mark },
};
