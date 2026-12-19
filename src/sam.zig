//! Native token suffix automaton, ported from zord_engine/zig_io/src/zord_io.zig.
const std = @import("std");

// A fresh SAM terminal is unique; its suffix link is the longest suffix
// that already existed. Before marking the new end position, read the link's
// latest end position and cache the pair for constant-time draft lookup.
// Marking every suffix individually would be quadratic (e.g. all one token).
// A rooted link-cut tree lazily assigns the whole suffix-link path. SAM
// transition edits are linear in total (expected constant-time hash access);
// exact online endpos maintenance costs amortized logarithmic time per token.
pub const Sam = struct {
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
    const Edge = struct { token: u32, to: u32, next: u32 };

    alloc: std.mem.Allocator,
    max_tokens: u32,
    states: std.ArrayList(State) = .empty,
    edges: std.ArrayList(Edge) = .empty,
    lookup: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    last: u32 = root,
    match_len: u32 = 0,
    match_end: u32 = 0,

    /// The index is single-owner and may be reused across prompts with reset.
    pub fn init(alloc: std.mem.Allocator, max_tokens: u32) !Sam {
        if (max_tokens == 0 or max_tokens > (std.math.maxInt(u32) - 1) / 3)
            return error.InvalidCapacity;
        var self: Sam = .{ .alloc = alloc, .max_tokens = max_tokens };
        errdefer self.deinit();
        try self.states.appendSlice(alloc, &.{ .{}, .{} });
        try self.edges.append(alloc, undefined);
        return self;
    }

    pub fn deinit(self: *Sam) void {
        self.tokens.deinit(self.alloc);
        self.lookup.deinit(self.alloc);
        self.edges.deinit(self.alloc);
        self.states.deinit(self.alloc);
    }

    pub fn reset(self: *Sam) void {
        self.states.items.len = 2;
        self.states.items[root] = .{};
        self.edges.items.len = 1;
        self.lookup.clearRetainingCapacity();
        self.tokens.clearRetainingCapacity();
        self.last = root;
        self.match_len = 0;
        self.match_end = 0;
    }

    fn key(from: u32, token: u32) u64 {
        return (@as(u64, from) << 32) | token;
    }

    fn addEdge(self: *Sam, from: u32, token: u32, to: u32) !void {
        const id: u32 = @intCast(self.edges.items.len);
        try self.edges.append(self.alloc, .{ .token = token, .to = to, .next = self.states.items[from].edge });
        try self.lookup.put(self.alloc, key(from, token), id);
        self.states.items[from].edge = id;
    }

    fn addState(self: *Sam, len: u32, link: u32, latest: u32) !u32 {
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

    /// Append committed history. Over-capacity does not change the index.
    /// On allocation failure, the index is reset to empty (as in zord_io).
    pub fn extend(self: *Sam, tokens: []const u32) !void {
        if (tokens.len > self.max_tokens - self.tokens.items.len) return error.CapacityExceeded;
        errdefer self.reset();
        for (tokens) |token| try self.extendOne(token);
    }

    pub fn history(self: *const Sam) []const u32 {
        return self.tokens.items;
    }

    fn extendOne(self: *Sam, token: u32) !void {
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

    /// Copy the continuation after the latest *prior* occurrence of the
    /// longest repeated suffix. The current terminal is never a match.
    pub fn draft(self: *const Sam, min_match_len: u32, out: []u32) usize {
        if (self.match_end == 0 or self.match_len < min_match_len) return 0;
        const count = @min(out.len, self.tokens.items.len - self.match_end);
        @memcpy(out[0..count], self.tokens.items[self.match_end..][0..count]);
        return count;
    }
};

// Deliberately independent: compare suffixes in decreasing length and prior
// end positions in decreasing recency, including overlapping occurrences.
fn reference(history: []const u32, min_match_len: usize, k: usize) []const u32 {
    if (history.len < 2) return &.{};
    var len = history.len - 1;
    while (len >= @max(1, min_match_len)) : (len -= 1) {
        var end = history.len - 1;
        while (end >= len) : (end -= 1) {
            if (std.mem.eql(u32, history[history.len - len ..], history[end - len .. end]))
                return history[end..][0..@min(history.len - end, k)];
        }
    }
    return &.{};
}

test "SAM continuation uses the longest suffix and the latest prior occurrence" {
    var sam = try Sam.init(std.testing.allocator, 128);
    defer sam.deinit();
    const example = [_]u32{ 1, 2, 1, 2, 1, 3, 1 };
    try sam.extend(&example);
    var out: [8]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), sam.draft(2, &out));
    try std.testing.expectEqualSlices(u32, &.{ 3, 1 }, out[0..sam.draft(1, &out)]);
    try std.testing.expectEqual(@as(usize, 0), sam.draft(1, out[0..0]));
    try std.testing.expectError(error.CapacityExceeded, sam.extend(&(@as([122]u32, @splat(1)))));
    try std.testing.expectEqualSlices(u32, &example, sam.history());
    sam.reset();
    const repeated: [128]u32 = @splat(std.math.maxInt(u32));
    try sam.extend(&repeated);
    try std.testing.expectEqualSlices(u32, repeated[0..1], out[0..sam.draft(127, &out)]);
    try std.testing.expectEqual(@as(usize, 0), sam.draft(128, &out));
    try std.testing.expectError(error.InvalidCapacity, Sam.init(std.testing.allocator, 0));
    try std.testing.expectError(error.InvalidCapacity, Sam.init(std.testing.allocator, std.math.maxInt(u32)));
}

test "SAM matches a naive oracle at every prefix" {
    var sam = try Sam.init(std.testing.allocator, 128);
    defer sam.deinit();
    var rng = std.Random.DefaultPrng.init(42);
    var out: [12]u32 = undefined;
    for (1..20) |alphabet| {
        for (0..5) |_| {
            sam.reset();
            for (0..128) |_| {
                try sam.extend(&.{rng.random().uintLessThan(u32, @intCast(alphabet))});
                for (0..10) |min_match_len| {
                    const expected = reference(sam.history(), min_match_len, out.len);
                    try std.testing.expectEqualSlices(u32, expected, out[0..sam.draft(@intCast(min_match_len), &out)]);
                }
            }
        }
    }
}

fn exerciseFailures(allocator: std.mem.Allocator) !void {
    var sam = try Sam.init(allocator, 64);
    defer sam.deinit();
    for ([_]u32{ 1, 2, 2, 3, 2, 3, 1, 1, 3, 1, 3, 2, 3 }) |token| {
        sam.extend(&.{token}) catch |err| {
            try std.testing.expectEqual(@as(usize, 0), sam.history().len);
            var out: [4]u32 = undefined;
            try std.testing.expectEqual(@as(usize, 0), sam.draft(1, &out));
            return err;
        };
    }
}

test "SAM reports allocation failure, resets, and releases allocations" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exerciseFailures, .{});
}
