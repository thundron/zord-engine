//! Source-only core boundary check. Run from the repository root with
//! `zig run src/invariants.zig`. Family and SKU names are checked even in
//! comments; platform dependencies are checked in code. Tests are checked too.
const std = @import("std");
const Ast = std.zig.Ast;
const Node = Ast.Node.Index;
const Allocator = std.mem.Allocator;

const Rule = enum {
    model_family,
    gpu_sku,
    std_platform_api,
    libc,
    ggml_import,
    invalid_zig,

    fn message(self: Rule) []const u8 {
        return switch (self) {
            .model_family => "model or architecture name",
            .gpu_sku => "GPU SKU",
            .std_platform_api => "std.fs, std.net or std.Thread access",
            .libc => "libc or C import",
            .ggml_import => "ggml import",
            .invalid_zig => "invalid Zig syntax",
        };
    }
};

const Finding = struct {
    offset: usize,
    len: usize,
    rule: Rule,
};

fn record(first: *?Finding, finding: Finding) void {
    if (first.* == null or finding.offset < first.*.?.offset) first.* = finding;
}

fn recordToken(first: *?Finding, tree: Ast, token: Ast.TokenIndex, rule: Rule) void {
    record(first, .{ .offset = tree.tokenStart(token), .len = tree.tokenSlice(token).len, .rule = rule });
}

const models = [_][]const u8{ "llama", "qwen", "deepseek", "gemma", "phi", "whisper", "resnet", "mamba", "mixtral", "mistral", "rwkv" };
const skus = [_][]const u8{
    "m4",         "m4pro",   "m4max",    "m4ultra",
    "5090",       "5090d",   "5090ti",   "rtx",
    "geforcertx", "7900",    "7900xt",   "7900xtx",
    "7900gre",    "rx7900",  "rx7900xt", "rx7900xtx",
    "rx7900gre",  "a100",    "a100sxm",  "a100pcie",
    // Architecture/target identifiers covered by the predecessor check.
    "gfx1100",    "gfx1101", "gfx1102",  "gfx1103",
    "gfx1200",    "rdna3",   "rdna4",    "h100",
    "sm_89",      "sm_90",
};
const ggml_libraries = [_][]const u8{ "ggml", "libggml" };

// Find an ASCII word component, including camel/Pascal case within an
// identifier. Match the entire family before testing boundaries, so names
// with internal capitals (DeepSeek, LLaMA, ResNet) work too.
fn boundary(text: []const u8, i: usize) bool {
    const ascii = std.ascii;
    if (i == 0 or i == text.len) return true;
    const prev = text[i - 1];
    const curr = text[i];
    return !ascii.isAlphanumeric(prev) or !ascii.isAlphanumeric(curr) or
        (ascii.isUpper(curr) and (!ascii.isUpper(prev) or
            (i + 1 < text.len and ascii.isLower(text[i + 1]))));
}

const Match = struct { start: usize, len: usize };

fn findComponent(text: []const u8, names: []const []const u8, version_suffix: bool) ?Match {
    for (0..text.len) |start| {
        if (!boundary(text, start)) continue;
        for (names) |name| {
            const end = start + name.len;
            if (end > text.len or !std.ascii.eqlIgnoreCase(text[start..end], name)) continue;
            if (boundary(text, end) or (version_suffix and std.ascii.isDigit(text[end]) and
                !std.ascii.isDigit(name[name.len - 1]))) return .{ .start = start, .len = name.len };
        }
    }
    return null;
}

fn hasComponent(text: []const u8, names: []const []const u8, version_suffix: bool) bool {
    return findComponent(text, names, version_suffix) != null;
}

fn findModel(text: []const u8) ?Match {
    var first = findComponent(text, &models, true);
    // Long family names do not need separators. The three-letter name can
    // also be an ordinary word fragment (e.g. "spherical").
    for (models) |name| {
        if (name.len <= 3) continue;
        const start = std.ascii.findIgnoreCase(text, name) orelse continue;
        if (first == null or start < first.?.start) first = .{ .start = start, .len = name.len };
    }
    return first;
}

fn checkComment(first: *?Finding, offset: usize, text: []const u8) void {
    if (std.mem.findScalar(u8, text, '/') == null) return;
    if (findModel(text)) |match|
        record(first, .{ .offset = offset + match.start, .len = match.len, .rule = .model_family });
    if (findComponent(text, &skus, true)) |match|
        record(first, .{ .offset = offset + match.start, .len = match.len, .rule = .gpu_sku });
}

fn tokenText(a: Allocator, tree: Ast, token: Ast.TokenIndex) ![]const u8 {
    const raw = tree.tokenSlice(token);
    if (raw.len >= 3 and std.mem.startsWith(u8, raw, "@\""))
        return std.zig.string_literal.parseAlloc(a, raw[1..]);
    if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"')
        return std.zig.string_literal.parseAlloc(a, raw);
    if (tree.tokenTag(token) == .multiline_string_literal_line) return raw[2..];
    return raw;
}

fn ungroup(tree: Ast, expr: Node) Node {
    var node = expr;
    while (tree.nodeTag(node) == .grouped_expression) node = tree.nodeData(node).node_and_token[0];
    return node;
}

// The relevant builtins usually take literal strings. Accept raw multiline
// strings and literal concatenation too, without evaluating arbitrary Zig.
fn staticString(a: Allocator, tree: Ast, expr: Node) Allocator.Error!?[]const u8 {
    const node = ungroup(tree, expr);
    return switch (tree.nodeTag(node)) {
        .string_literal => tokenText(a, tree, tree.nodeMainToken(node)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidLiteral => null,
        },
        .multiline_string_literal => blk: {
            const start, const end = tree.nodeData(node).token_and_token;
            var text: std.ArrayList(u8) = .empty;
            for (start..end + 1) |i| {
                const token: Ast.TokenIndex = @intCast(i);
                if (token != start) try text.append(a, '\n');
                try text.appendSlice(a, tree.tokenSlice(token)[2..]);
            }
            break :blk try text.toOwnedSlice(a);
        },
        .array_cat => blk: {
            const lhs, const rhs = tree.nodeData(node).node_and_node;
            const left = try staticString(a, tree, lhs) orelse break :blk null;
            const right = try staticString(a, tree, rhs) orelse break :blk null;
            break :blk try std.mem.concat(a, u8, &.{ left, right });
        },
        else => null,
    };
}

const eql = std.mem.eql;

fn isStdImport(a: Allocator, tree: Ast, expr: Node) !bool {
    const node = ungroup(tree, expr);
    var buf: [2]Node = undefined;
    const args = tree.builtinCallParams(&buf, node) orelse return false;
    if (args.len != 1 or !eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "@import")) return false;
    return eql(u8, try staticString(a, tree, args[0]) orelse return false, "std");
}

fn namespaceRule(
    a: Allocator,
    tree: Ast,
    aliases: std.StringHashMapUnmanaged(void),
    expr: Node,
    field: []const u8,
) !?Rule {
    const rule: Rule = if (eql(u8, field, "fs") or eql(u8, field, "net") or eql(u8, field, "Thread"))
        .std_platform_api
    else if (eql(u8, field, "c"))
        .libc
    else
        return null;
    const node = ungroup(tree, expr);
    if (tree.nodeTag(node) == .identifier) {
        const name = try tokenText(a, tree, tree.nodeMainToken(node));
        if (eql(u8, name, "std") or aliases.contains(name)) return rule;
    }
    if (try isStdImport(a, tree, node)) return rule;
    return null;
}

fn checkSource(gpa: Allocator, source: [:0]const u8) !?struct { line: usize, column: usize, rule: Rule, text: []const u8 } {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const tree = try Ast.parse(a, source, .{});
    var first: ?Finding = null;

    // Ordinary comments are omitted from Zig's AST tokens and are found in
    // token gaps. Quoted and multiline literal contents remain atomic.
    var prev_end: usize = 0;
    for (tree.tokens.items(.tag), 0..) |tag, i| {
        const token: Ast.TokenIndex = @intCast(i);
        const start = tree.tokenStart(token);
        if (start >= prev_end) checkComment(&first, prev_end, source[prev_end..start]);
        prev_end = start + tree.tokenSlice(token).len;
        if (first != null) break;
        switch (tag) {
            .doc_comment, .container_doc_comment => checkComment(&first, start, tree.tokenSlice(token)),
            .identifier, .string_literal, .multiline_string_literal_line => {
                const text = tokenText(a, tree, token) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidLiteral => {
                        recordToken(&first, tree, token, .invalid_zig);
                        break;
                    },
                };
                if (findModel(text) != null) recordToken(&first, tree, token, .model_family);
                if (hasComponent(text, &skus, true)) recordToken(&first, tree, token, .gpu_sku);
                if (hasComponent(text, &.{"libc"}, false)) recordToken(&first, tree, token, .libc);
                if (tag == .string_literal and token > 0 and tree.tokenTag(token - 1) == .keyword_extern) {
                    if (eql(u8, text, "c")) recordToken(&first, tree, token, .libc);
                    if (hasComponent(text, &ggml_libraries, true)) recordToken(&first, tree, token, .ggml_import);
                }
            },
            .number_literal => {
                const text = tree.tokenSlice(token);
                if (eql(u8, text, "5090") or eql(u8, text, "7900")) recordToken(&first, tree, token, .gpu_sku);
            },
            .builtin => if (eql(u8, tree.tokenSlice(token), "@cImport")) recordToken(&first, tree, token, .libc),
            else => {},
        }
        if (first != null) break;
    }

    if (tree.errors.len != 0) {
        recordToken(&first, tree, tree.errors[0].token, .invalid_zig);
    } else {
        // Recognize direct file-scope aliases without treating unrelated
        // local identifiers in sibling containers as the same binding.
        var aliases: std.StringHashMapUnmanaged(void) = .empty;
        for (tree.rootDecls()) |node| {
            const decl = tree.fullVarDecl(node) orelse continue;
            const init = decl.ast.init_node.unwrap() orelse continue;
            if (tree.tokenTag(decl.ast.mut_token) == .keyword_const and try isStdImport(a, tree, init)) {
                try aliases.put(a, try tokenText(a, tree, decl.ast.mut_token + 1), {});
            }
        }

        for (1..tree.nodes.len) |i| {
            const node: Node = @fromBackingInt(@intCast(i));
            const token = tree.nodeMainToken(node);
            if (tree.nodeTag(node) == .field_access) {
                const base, const member = tree.nodeData(node).node_and_token;
                const field = try tokenText(a, tree, member);
                if (try namespaceRule(a, tree, aliases, base, field)) |rule| recordToken(&first, tree, member, rule);
                continue;
            }
            var buf: [2]Node = undefined;
            const args = tree.builtinCallParams(&buf, node) orelse continue;
            const builtin = tree.tokenSlice(token);
            if (args.len == 2 and eql(u8, builtin, "@field")) {
                const field = try staticString(a, tree, args[1]) orelse continue;
                if (try namespaceRule(a, tree, aliases, args[0], field)) |rule| recordToken(&first, tree, token, rule);
            } else if (args.len == 1 and (eql(u8, builtin, "@import") or eql(u8, builtin, "@cInclude"))) {
                const path = try staticString(a, tree, args[0]) orelse continue;
                if (hasComponent(path, &ggml_libraries, true)) recordToken(&first, tree, token, .ggml_import);
            }
        }
    }

    const finding = first orelse return null;
    const prefix = source[0..finding.offset];
    const line_start = if (std.mem.findScalarLast(u8, prefix, '\n')) |end| end + 1 else 0;
    return .{
        .line = std.mem.count(u8, prefix, "\n") + 1,
        .column = finding.offset - line_start + 1,
        .rule = finding.rule,
        .text = source[finding.offset..][0..finding.len],
    };
}

const core_path = "src/core";

fn checkCore(io: std.Io, a: Allocator) !usize {
    const dir = try std.Io.Dir.cwd().openDir(io, core_path, .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(a);
    defer walker.deinit();
    var count: usize = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind == .sym_link) {
            std.debug.print("{s}/{s}: source boundary must not contain a symbolic link\n", .{ core_path, entry.path });
            return error.CoreCheckFailed;
        }
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.basename, ".zig")) continue;
        const source = entry.dir.readFileAllocOptions(io, entry.basename, a, .limited(16 * 1024 * 1024), .of(u8), 0) catch |err| {
            std.debug.print("{s}/{s}: {s}\n", .{ core_path, entry.path, @errorName(err) });
            return error.CoreCheckFailed;
        };
        defer a.free(source);
        if (try checkSource(a, source)) |finding| {
            std.debug.print("{s}/{s}:{d}:{d}: {s}: {s}\n", .{ core_path, entry.path, finding.line, finding.column, finding.rule.message(), finding.text });
            return error.CoreCheckFailed;
        }
        count += 1;
    }
    if (count == 0) return error.NoZigSourceFiles;
    return count;
}

pub fn main(init: std.process.Init) u8 {
    const count = checkCore(init.io, init.gpa) catch |err| {
        if (err != error.CoreCheckFailed) std.debug.print("{s}: {s}\n", .{ core_path, @errorName(err) });
        return 1;
    };
    std.debug.print("{s}: checked {d} Zig files; 0 violations\n", .{ core_path, count });
    return 0;
}

fn expectRule(rule: Rule, source: [:0]const u8) !void {
    const finding = try checkSource(std.testing.allocator, source);
    try std.testing.expect(finding != null);
    try std.testing.expectEqual(rule, finding.?.rule);
}

test "model and architecture components in identifiers and strings" {
    for ([_][:0]const u8{
        "const hfLLaMA3 = 0;",          "const QWEN2vl = 0;",
        "const decodeDeepSeekV3 = 0;",  "const gemma_2 = 0;",
        "const x = \"Phi-3-mini\";",    "const whisperLarge = 0;",
        "const ResNet50Weights = 0;",   "const Mamba2 = 0;",
        "const x = \"Mixtral-8x7B\";",  "const @\"q\\x77en4\" = 0;",
        "const x =\n\\\\qwen2.5\n;",    "test \"resnet fixture\" {}",
        "const tensorqwenweights = 0;",
    }) |source| try expectRule(.model_family, source);
}

test "GPU SKU components and common suffixes" {
    for ([_][:0]const u8{
        "const x = \"Apple M4Max\";",      "const gpuM4Pro = 0;",
        "const x = \"GeForce RTX 5090\";", "const x = \"rx7900xtx\";",
        "const card_5090d = 1;",           "const x = \"A100sxm4\";",
        "const x = \"GeForceRTX5090\";",   "const x = 7900;",
    }) |source| try expectRule(.gpu_sku, source);
}

test "platform dependencies with Zig spelling variations" {
    for ([_][:0]const u8{
        "const x = std . fs;",                        "const x = std. // comment\n net;",
        "const x = @\"std\".@\"Thre\\x61d\";",        "const x = (@import(\"std\",)).Thread;",
        "const x = @field((std), \"n\" ++ \"et\",);", "const s = @import(\"std\"); const x = s.fs;",
    }) |source| try expectRule(.std_platform_api, source);

    for ([_][:0]const u8{
        "const x = @cImport({});", "extern \"c\" fn puts() void;",
        "const x = std.c;",        "const x = builtin.link_libc;",
    }) |source| try expectRule(.libc, source);

    for ([_][:0]const u8{
        "const x = @import(\"../vendor/ggml-zig/root.zig\");",
        "const x = @import(\"libGGML_backend\");",
        "const x = @import(\"g\\x67ml\",);",
        "const x = @import((\"g\" ++ \"gml\"));",
        "const x = @cInclude(\"third_party/ggml.h\");",
        "const x = @import(\n\\\\ggml/root.zig\n);",
        "extern \"ggml\" fn init() void;",
    }) |source| try expectRule(.ggml_import, source);
}

test "prose about APIs, math names, unrelated members and larger numbers are not violations" {
    const source =
        \\//! No libc or ggml imports here.
        \\/// No host APIs here either.
        \\const std = @import("std"); // std.Thread and @cImport
        \\const x = amplification + spherical + vertex + m4x4 + philosophy;
        \\const y = 0x7900 + 17900 + 45090 + 5090.25;
        \\const z = std.math + other.fs + other.Thread + @field(other, "net");
        \\const w = @import("notggml/math.zig");
        \\const v = "ggml is not imported by this string";
    ;
    try std.testing.expect(try checkSource(std.testing.allocator, source) == null);
}

test "family and target names in ordinary and documentation comments" {
    try expectRule(.model_family, "const n = 0; // Mistral tuning\n");
    try expectRule(.model_family, "//! rwkv\nconst n = 0;");
    try expectRule(.gpu_sku, "/// gfx1103 tuning\nconst n = 0;");
    const finding = (try checkSource(std.testing.allocator, "const n = 1;\n // A100")).?;
    try std.testing.expectEqual(@as(usize, 2), finding.line);
    try std.testing.expectEqual(@as(usize, 5), finding.column);
    try std.testing.expectEqualStrings("A100", finding.text);
}

test "first violation is reported with a source location" {
    const finding = (try checkSource(std.testing.allocator, "// ignored\nconst x = std.fs;\nconst llama = 0;")).?;
    try std.testing.expectEqual(Rule.std_platform_api, finding.rule);
    try std.testing.expectEqual(@as(usize, 2), finding.line);
    try std.testing.expectEqual(@as(usize, 15), finding.column);
    try std.testing.expectEqualStrings("fs", finding.text);
}

test "malformed Zig cannot pass the checker" {
    try expectRule(.invalid_zig, "const = ;");
}

test "actual src/core tree satisfies the invariants" {
    try std.testing.expect(try checkCore(std.testing.io, std.testing.allocator) > 0);
}
