//! Model-independent candidate planning and greedy acceptance. A prediction
//! at node i is the target's next token *after* i on that branch. Only a
//! backend that actually evaluated the nodes should record a verification.
const std = @import("std");
pub const Sam = @import("sam.zig").Sam;

pub const max_nodes = 8;
pub const NodeIndex = u8;
pub const Node = struct { token: u32, parent: ?NodeIndex = null };
pub const Error = error{
    TooManyCandidates,
    InvalidParent,
    DuplicateEdge,
    InvalidNode,
    EmptyTree,
    MissingAnchor,
    PredictionCountMismatch,
};

/// Topological candidate forest. A root has offset zero in the live context.
/// Unique edges (parent, token) make the greedy path unambiguous.
pub const CandidateTree = struct {
    storage: [max_nodes]Node = undefined,
    count: usize = 0,

    pub fn fromNodes(items: []const Node) Error!CandidateTree {
        if (items.len > max_nodes) return error.TooManyCandidates;
        var self: CandidateTree = .{};
        self.count = items.len;
        @memcpy(self.storage[0..items.len], items);
        try self.validate();
        return self;
    }

    /// Each path includes its root (the first token to consume, not a
    /// prediction from the target). Shared prefixes are stored only once.
    pub fn fromPaths(paths: []const []const u32) Error!CandidateTree {
        var self: CandidateTree = .{};
        for (paths) |path| try self.addPath(path);
        return self;
    }

    fn addPath(self: *CandidateTree, path: []const u32) Error!void {
        var parent: ?NodeIndex = null;
        for (path) |token| {
            parent = self.find(parent, token) orelse blk: {
                if (self.count == max_nodes) return error.TooManyCandidates;
                self.storage[self.count] = .{ .token = token, .parent = parent };
                self.count += 1;
                break :blk @intCast(self.count - 1);
            };
        }
    }

    pub fn nodes(self: *const CandidateTree) []const Node {
        return self.storage[0..self.count];
    }

    pub fn validate(self: *const CandidateTree) Error!void {
        if (self.count > max_nodes) return error.TooManyCandidates;
        for (self.nodes(), 0..) |node, i| {
            if (node.parent) |parent| if (parent >= i) return error.InvalidParent;
            for (self.storage[0..i]) |earlier| {
                if (earlier.parent == node.parent and earlier.token == node.token) return error.DuplicateEdge;
            }
        }
    }

    fn find(self: *const CandidateTree, parent: ?NodeIndex, token: u32) ?NodeIndex {
        for (self.nodes(), 0..) |node, i| {
            if (node.parent == parent and node.token == token) return @intCast(i);
        }
        return null;
    }

    /// Validated inclusive root-to-node indices and hence the exact ancestor
    /// visibility for branch-local HPLE, convolution, recurrent, and KV state.
    pub fn chain(self: *const CandidateTree, node: NodeIndex) Error!Path {
        try self.validate();
        if (node >= self.count) return error.InvalidNode;
        return self.chainUnchecked(node);
    }

    fn chainUnchecked(self: *const CandidateTree, node: NodeIndex) Path {
        var out: Path = .{};
        var at: ?NodeIndex = node;
        while (at) |i| : (at = self.storage[i].parent) {
            out.indices[out.len] = i;
            out.len += 1;
        }
        std.mem.reverse(NodeIndex, out.indices[0..out.len]);
        return out;
    }

    /// Keep the greedy-anchor root and its descendants within the combined
    /// context and emission budget (including the anchor). An EOS can be
    /// verified/committed, but descendants after it must not be evaluated.
    pub fn bounded(self: *const CandidateTree, anchor: u32, max_path: usize, eos: []const usize) Error!CandidateTree {
        try self.validate();
        if (self.count == 0) return error.EmptyTree;
        if (self.find(null, anchor) == null) return error.MissingAnchor;
        if (max_path == 0) return .{};
        var remap: [max_nodes]?NodeIndex = @splat(null);
        var depth: [max_nodes]usize = undefined;
        var out: CandidateTree = .{};
        for (self.nodes(), 0..) |node, i| {
            const parent = if (node.parent) |p| mapped: {
                const target = remap[p] orelse continue;
                if (depth[p] >= max_path or isEos(eos, self.storage[p].token)) continue;
                depth[i] = depth[p] + 1;
                break :mapped target;
            } else root: {
                if (node.token != anchor) continue;
                depth[i] = 1;
                break :root null;
            };
            remap[i] = @intCast(out.count);
            out.storage[out.count] = .{ .token = node.token, .parent = parent };
            out.count += 1;
        }
        return out;
    }

    pub fn greedy(self: *const CandidateTree, anchor: u32, predictions: []const u32, eos: []const usize) Error!Selection {
        try self.validate();
        if (self.count == 0) return error.EmptyTree;
        if (predictions.len != self.count) return error.PredictionCountMismatch;
        var at = self.find(null, anchor) orelse return error.MissingAnchor;
        while (!isEos(eos, self.storage[at].token)) {
            at = self.find(at, predictions[at]) orelse break;
        }
        return .{ .path = self.chainUnchecked(at), .next = predictions[at] };
    }
};

pub const Path = struct {
    indices: [max_nodes]NodeIndex = undefined,
    len: usize = 0,

    pub fn nodes(self: *const Path) []const NodeIndex {
        return self.indices[0..self.len];
    }
};

pub const Selection = struct {
    path: Path,
    /// A pending token only; it is not in the committed state. If the last
    /// retained node is EOS, the caller stops instead of emitting this token.
    next: u32,
};

pub fn isEos(eos: []const usize, token: u32) bool {
    return std.mem.indexOfScalar(usize, eos, token) != null;
}

/// SAM proposes the latest continuation of the longest repeated suffix. Tree
/// mode supplements it with up to two prefix-distinct recent prompt lookups,
/// bounded to 4096 possible starts (as in the Python Qwen4 drafter).
pub const DraftMode = enum { sam, tree };

pub const Drafter = struct {
    sam: Sam,
    min_match_len: u32,
    pending: ?u32 = null,
    ready: bool = false,

    pub fn init(allocator: std.mem.Allocator, capacity: u32, min_match_len: u32) !Drafter {
        if (min_match_len == 0) return error.InvalidMatchLength;
        return .{ .sam = try Sam.init(allocator, capacity), .min_match_len = min_match_len };
    }

    pub fn deinit(self: *Drafter) void {
        self.sam.deinit();
    }

    /// Reset to a new prompt or rebuild from committed tokens after OOM.
    pub fn start(self: *Drafter, prompt: []const u32) !void {
        self.sam.reset();
        self.pending = null;
        self.ready = false;
        try self.sam.extend(prompt);
        self.ready = true;
    }

    /// Index a target anchor without proposing drafts, e.g. while the target
    /// applies a logit mask that speculative verification cannot reproduce.
    pub fn prepareAnchor(self: *Drafter, anchor: u32) !void {
        if (!self.ready) return error.DrafterStartRequired;
        if (self.pending) |pending| {
            if (anchor != pending) return error.PendingAnchorMismatch;
        } else {
            try self.extend(&.{anchor});
            self.pending = anchor;
        }
    }

    /// `max_path` includes the pending greedy anchor. The same anchor can be
    /// proposed repeatedly (for example after failed verification) without
    /// indexing it twice. Only this anchor, never its drafts, enters the SAM.
    /// A root-only tree is a genuine miss; the caller can explicitly advance
    /// one target token and then commit just the anchor to this drafter.
    pub fn propose(self: *Drafter, anchor: u32, max_path: usize, eos: []const usize, mode: DraftMode) !CandidateTree {
        if (max_path == 0) return error.EmptyDraftBudget;
        try self.prepareAnchor(anchor);
        const depth = @min(max_path, max_nodes);
        var path: [max_nodes]u32 = undefined;
        path[0] = anchor;
        if (depth == 1 or isEos(eos, anchor)) return CandidateTree.fromPaths(&.{path[0..1]});
        const drafted = self.sam.draft(self.min_match_len, path[1..depth]);
        var tree = try CandidateTree.fromPaths(&.{throughEos(path[0 .. drafted + 1], eos)});
        if (mode == .tree) addLookups(&tree, self.sam.history(), depth, eos);
        return tree;
    }

    /// Call only after the backend commits. The slice includes the anchor
    /// already indexed by prepareAnchor or propose; rejected rows never enter the index.
    pub fn commit(self: *Drafter, retained: []const u32) !void {
        const anchor = self.pending orelse return error.NoPendingAnchor;
        if (retained.len == 0 or retained[0] != anchor) return error.PendingAnchorMismatch;
        try self.extend(retained[1..]);
        self.pending = null;
    }

    fn extend(self: *Drafter, tokens: []const u32) !void {
        self.sam.extend(tokens) catch |err| {
            if (err == error.OutOfMemory) {
                self.ready = false;
                self.pending = null;
            }
            return err;
        };
    }
};

fn throughEos(tokens: []const u32, eos: []const usize) []const u32 {
    for (tokens, 1..) |token, count| if (isEos(eos, token)) return tokens[0..count];
    return tokens;
}

fn addLookups(tree: *CandidateTree, history: []const u32, max_path: usize, eos: []const usize) void {
    var ngram = @min(6, history.len - 1);
    const begin = history.len -| 4096;
    var alternatives: [2][max_nodes]u32 = undefined;
    var lengths: [2]usize = @splat(0);
    var count: usize = 0;
    while (ngram >= 2) : (ngram -= 1) {
        const needle = history[history.len - ngram ..];
        var offset = history.len - ngram;
        while (offset > begin) {
            offset -= 1;
            if (!std.mem.eql(u32, history[offset..][0..ngram], needle)) continue;
            const tail = history[offset + ngram ..];
            var path: [max_nodes]u32 = undefined;
            path[0] = history[history.len - 1];
            const len = @min(max_path - 1, tail.len) + 1;
            @memcpy(path[1..len], tail[0 .. len - 1]);
            const candidate = throughEos(path[0..len], eos);
            for (alternatives[0..count], lengths[0..count]) |*other, *size| {
                const overlap = @min(candidate.len, size.*);
                if (!std.mem.eql(u32, candidate[0..overlap], other[0..overlap])) continue;
                if (candidate.len > size.*) {
                    @memcpy(other[0..candidate.len], candidate);
                    size.* = candidate.len;
                }
                break;
            } else {
                @memcpy(alternatives[count][0..candidate.len], candidate);
                lengths[count] = candidate.len;
                count += 1;
                if (count == alternatives.len) break;
            }
        }
        if (count == alternatives.len) break;
    }
    for (alternatives[0..count], lengths[0..count]) |*path, len| {
        // A wide tree must respect the verifier's flattened node budget. Any
        // successfully inserted prefix is still a valid candidate path.
        tree.addPath(path[0..len]) catch return;
    }
}

/// Count successful decode work only (not prefill, planning, or discarded
/// submissions). Target calls are submissions, not shader dispatches. A head
/// tile may use padding lanes, but only real model rows count as processed.
pub const Verification = struct {
    tokens: [max_nodes]u32 = undefined,
    retained: usize,
    processed: usize,
    next: u32,
    gpu: f64 = 0,

    pub fn committed(self: *const Verification) []const u32 {
        return self.tokens[0..self.retained];
    }

    pub fn record(self: Verification, metrics: *Metrics) void {
        metrics.recordVerification(self.processed, self.retained);
    }
};

pub const Metrics = struct {
    drafted: usize = 0,
    accepted: usize = 0,
    target_forward_calls: usize = 0,
    target_tokens_processed: usize = 0,
    target_tokens_committed: usize = 0,
    verification_calls: usize = 0,

    pub fn recordVerification(self: *Metrics, processed: usize, retained: usize) void {
        std.debug.assert(processed > 1 and retained >= 1 and retained <= processed);
        self.drafted += processed - 1;
        self.accepted += retained - 1;
        self.target_forward_calls += 1;
        self.verification_calls += 1;
        self.target_tokens_processed += processed;
        self.target_tokens_committed += retained;
    }

    /// Explicit non-verification step (e.g. drafter had no candidate).
    pub fn recordSingle(self: *Metrics) void {
        self.target_forward_calls += 1;
        self.target_tokens_processed += 1;
        self.target_tokens_committed += 1;
    }
};

test "candidate forest deduplicates common prefixes and isolates sibling paths" {
    const tree = try CandidateTree.fromPaths(&.{ &.{ 1, 2, 4 }, &.{ 1, 3, 5 }, &.{ 1, 2 }, &.{ 9, 8 } });
    try std.testing.expectEqual(@as(usize, 7), tree.count);
    const path = try tree.chain(4);
    try std.testing.expectEqualSlices(NodeIndex, &.{ 0, 3, 4 }, path.nodes());
    const selected = try tree.greedy(1, &.{ 3, 4, 99, 5, 6, 8, 4 }, &.{});
    try std.testing.expectEqualSlices(NodeIndex, &.{ 0, 3, 4 }, selected.path.nodes());
    try std.testing.expectEqual(@as(u32, 6), selected.next);
    const rejected = try tree.greedy(1, &.{ 10, 4, 99, 5, 6, 8, 4 }, &.{});
    try std.testing.expectEqualSlices(NodeIndex, &.{0}, rejected.path.nodes());
    try std.testing.expectEqual(@as(u32, 10), rejected.next);
}

test "planning bounds branch depth not width, prunes foreign roots and stops at EOS" {
    const tree = try CandidateTree.fromPaths(&.{ &.{ 1, 2, 4, 5 }, &.{ 0, 1 }, &.{ 1, 3, 5 } });
    const bounded = try tree.bounded(1, 2, &.{2});
    try std.testing.expectEqualSlices(Node, &.{ .{ .token = 1 }, .{ .token = 2, .parent = 0 }, .{ .token = 3, .parent = 0 } }, bounded.nodes());
    const selected = try tree.greedy(1, &.{ 2, 4, 5, 9, 1, 2, 5, 7 }, &.{2});
    try std.testing.expectEqualSlices(NodeIndex, &.{ 0, 1 }, selected.path.nodes());
    try std.testing.expectEqual(@as(u32, 4), selected.next);
    try std.testing.expectEqual(@as(usize, 0), (try tree.bounded(1, 0, &.{})).count);
    try std.testing.expectError(error.MissingAnchor, tree.bounded(2, 2, &.{}));
}

test "planning refuses invalid parents, duplicate edges and inconsistent predictions" {
    try std.testing.expectError(error.InvalidParent, CandidateTree.fromNodes(&.{.{ .token = 0, .parent = 0 }}));
    try std.testing.expectError(error.DuplicateEdge, CandidateTree.fromNodes(&.{ .{ .token = 1 }, .{ .token = 1 } }));
    try std.testing.expectError(error.TooManyCandidates, CandidateTree.fromPaths(&.{&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }}));
    const tree = try CandidateTree.fromPaths(&.{&.{ 1, 2 }});
    try std.testing.expectError(error.InvalidNode, tree.chain(2));
    try std.testing.expectError(error.MissingAnchor, tree.greedy(2, &.{ 2, 3 }, &.{}));
    try std.testing.expectError(error.PredictionCountMismatch, tree.greedy(1, &.{2}, &.{}));
    try std.testing.expectError(error.EmptyTree, (CandidateTree{}).greedy(1, &.{}, &.{}));
}

test "verification metrics distinguish proposed rows, accepted rows and explicit single advances" {
    var metrics: Metrics = .{};
    metrics.recordVerification(6, 3);
    metrics.recordVerification(2, 1);
    metrics.recordSingle();
    try std.testing.expectEqual(Metrics{
        .drafted = 6,
        .accepted = 2,
        .target_forward_calls = 3,
        .target_tokens_processed = 9,
        .target_tokens_committed = 5,
        .verification_calls = 2,
    }, metrics);
}

test "SAM/tree drafter indexes pending anchor once and never learns rejected candidates" {
    var drafter = try Drafter.init(std.testing.allocator, 16, 2);
    defer drafter.deinit();
    const prompt = [_]u32{ 1, 2, 7, 8, 1, 2, 9, 10, 1 };
    try std.testing.expectError(error.DrafterStartRequired, drafter.propose(2, 4, &.{}, .sam));
    try drafter.start(&prompt);
    try std.testing.expectError(error.EmptyDraftBudget, drafter.propose(2, 0, &.{}, .sam));
    const linear = try drafter.propose(2, 4, &.{}, .sam);
    try std.testing.expectEqualSlices(Node, &.{ .{ .token = 2 }, .{ .token = 9, .parent = 0 }, .{ .token = 10, .parent = 1 }, .{ .token = 1, .parent = 2 } }, linear.nodes());
    try std.testing.expectError(error.PendingAnchorMismatch, drafter.propose(3, 4, &.{}, .tree));
    try std.testing.expectError(error.PendingAnchorMismatch, drafter.commit(&.{3}));
    const branches = try drafter.propose(2, 4, &.{9}, .tree);
    try std.testing.expectEqualSlices(Node, &.{ .{ .token = 2 }, .{ .token = 9, .parent = 0 }, .{ .token = 7, .parent = 0 }, .{ .token = 8, .parent = 2 }, .{ .token = 1, .parent = 3 } }, branches.nodes());
    try std.testing.expectEqualSlices(u32, &prompt ++ &[_]u32{2}, drafter.sam.history());
    try drafter.commit(&.{ 2, 7 });
    try std.testing.expectEqualSlices(u32, &prompt ++ &[_]u32{ 2, 7 }, drafter.sam.history());
    try std.testing.expectError(error.NoPendingAnchor, drafter.commit(&.{2}));
    const miss = try drafter.propose(11, 4, &.{}, .tree);
    try std.testing.expectEqualSlices(Node, &.{.{ .token = 11 }}, miss.nodes());
    try drafter.commit(&.{11});
}

test {
    _ = Sam;
}
