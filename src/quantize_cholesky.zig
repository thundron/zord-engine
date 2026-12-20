const std = @import("std");

const panel_width = 48;
const tile_width = 16;
const lanes = 2;
const Vec = @Vector(lanes, f64);

/// Factor a row-major symmetric Gram matrix into the lower triangle. As in
/// the scalar LDLQ factor, only a successful factor is usable. On failure
/// the lower triangle may contain partial results; the upper triangle is never
/// touched. A retry starts again from `matrix`, which must not overlap `lower`.
pub fn factor(matrix: []const f64, n: usize, damping: f64, lower: []f64, pool: anytype) bool {
    @setFloatMode(.strict);

    // Tile the symmetrization so both matrix orientations stay cache-local.
    var row: usize = 0;
    while (row < n) : (row += tile_width) {
        var col: usize = 0;
        while (col <= row) : (col += tile_width) {
            for (row..@min(row + tile_width, n)) |r| {
                for (col..@min(col + tile_width, r + 1)) |c| {
                    lower[r * n + c] = (matrix[r * n + c] + matrix[c * n + r]) * 0.5;
                }
            }
        }
    }

    // Before each panel, the trailing triangle holds the symmetric input
    // minus each earlier pivot product in ascending order, with a rounding
    // after each multiply and subtract. Finish this panel from those residuals.
    var begin: usize = 0;
    while (begin < n) {
        const end = @min(n, begin + panel_width);
        for (begin..end) |r| {
            const dst = lower[r * n ..][0..n];
            for (begin..r) |c| solveOffDiagonal(dst, lower[c * n ..][0..n], begin, c);
            var value = dst[r];
            for (dst[begin..r]) |x| value -= x * x;
            value += damping;
            if (!(value > 0) or !std.math.isFinite(value)) return false;
            dst[r] = @sqrt(value);
        }
        for (end..n) |r| {
            const dst = lower[r * n ..][0..n];
            for (begin..end) |c| solveOffDiagonal(dst, lower[c * n ..][0..n], begin, c);
        }

        // The entire panel is now final. Workers write disjoint trailing
        // column tiles and read only this panel, so the join is the only
        // synchronization needed before advancing to the next panel.
        const tiles = (n - end + tile_width - 1) / tile_width;
        const count = (tiles + 1) / 2;
        const ctx: Update = .{ .lower = lower, .n = n, .begin = begin, .end = end, .tiles = tiles };
        if (n - end >= 384) {
            pool.run(count, &ctx, Update.run);
        } else {
            Update.run(&ctx, 0, 0, count);
        }
        begin = end;
    }
    return true;
}

fn solveOffDiagonal(dst: []f64, src: []const f64, begin: usize, c: usize) void {
    @setFloatMode(.strict);
    var value = dst[c];
    for (dst[begin..c], src[begin..c]) |x, y| value -= x * y;
    dst[c] = value / src[c];
}

const Update = struct {
    lower: []f64,
    n: usize,
    begin: usize,
    end: usize,
    tiles: usize,

    fn run(ctx: *const Update, _: usize, start: usize, stop: usize) void {
        // Early columns have more rows than late columns. Pair opposite tiles
        // to keep equal-size pool ranges close to equal in work.
        for (start..stop) |i| {
            ctx.updateTile(i);
            const opposite = ctx.tiles - 1 - i;
            if (opposite != i) ctx.updateTile(opposite);
        }
    }

    fn updateTile(ctx: *const Update, tile: usize) void {
        @setFloatMode(.strict);
        const lower = ctx.lower;
        const n = ctx.n;
        const width = ctx.end - ctx.begin;
        const col = ctx.end + tile * tile_width;
        const full = col + tile_width <= n;
        const early_stop = @min(col + tile_width - 1, n);
        // Diagonal fringe: do not touch the upper triangle.
        for (col..early_stop) |r| {
            const xs = lower[r * n + ctx.begin ..][0..width];
            for (col..r + 1) |c| {
                const ys = lower[c * n + ctx.begin ..][0..width];
                const dst = &lower[r * n + c];
                var value = dst.*;
                for (xs, ys) |x, y| value -= x * y;
                dst.* = value;
            }
        }
        if (!full) return;

        // Pack once per tile: each vector is one pivot's coefficients
        // for consecutive destination columns. Keep one independent
        // accumulator per column for the entire panel.
        var packed_cols: [panel_width][tile_width]f64 = undefined;
        for (0..tile_width) |j| {
            const ys = lower[(col + j) * n + ctx.begin ..][0..width];
            for (ys, 0..) |y, k| packed_cols[k][j] = y;
        }
        for (early_stop..n) |r| {
            const xs = lower[r * n + ctx.begin ..][0..width];
            const dst = lower[r * n + col ..][0..tile_width];
            var sums: [tile_width / lanes]Vec = undefined;
            inline for (0..sums.len) |v| sums[v] = dst[v * lanes ..][0..lanes].*;
            for (xs, packed_cols[0..width]) |x, *ys| {
                const xx: Vec = @splat(x);
                inline for (0..sums.len) |v| {
                    const yy: Vec = ys[v * lanes ..][0..lanes].*;
                    sums[v] -= xx * yy;
                }
            }
            inline for (0..sums.len) |v| dst[v * lanes ..][0..lanes].* = sums[v];
        }
    }
};

fn reference(matrix: []const f64, n: usize, damping: f64, lower: []f64) bool {
    @setFloatMode(.strict);
    for (0..n) |r| {
        for (0..r + 1) |c| {
            var value = (matrix[r * n + c] + matrix[c * n + r]) * 0.5;
            for (lower[r * n ..][0..c], lower[c * n ..][0..c]) |x, y| value -= x * y;
            if (r == c) {
                value += damping;
                if (!(value > 0) or !std.math.isFinite(value)) return false;
                lower[r * n + c] = @sqrt(value);
            } else {
                lower[r * n + c] = value / lower[c * n + c];
            }
        }
    }
    return true;
}

const InlinePool = struct {
    calls: usize = 0,

    pub fn run(self: *InlinePool, count: usize, ctx: anytype, comptime task: fn (@TypeOf(ctx), usize, usize, usize) void) void {
        self.calls += 1;
        // Drive nonzero ranges in reverse order to expose dependency mistakes.
        const split = count / 2;
        task(ctx, 1, split, count);
        task(ctx, 0, 0, split);
    }
};

fn expectFactor(matrix: []const f64, n: usize, damping: f64, expected_ok: bool, pool: *InlinePool) !void {
    const a = std.testing.allocator;
    const actual = try a.alloc(f64, n * n);
    defer a.free(actual);
    const expected = try a.alloc(f64, actual.len);
    defer a.free(expected);
    @memset(actual, -0.0);
    @memset(expected, -0.0);
    try std.testing.expectEqual(expected_ok, reference(matrix, n, damping, expected));
    try std.testing.expectEqual(expected_ok, factor(matrix, n, damping, actual, pool));
    for (actual, expected, 0..) |x, y, i| {
        // Failure may leave partial trailing residuals, but never touches the
        // unused upper triangle. On success compare bits, including signed 0.
        if (expected_ok or i % n > i / n) try std.testing.expectEqual(@as(u64, @bitCast(y)), @as(u64, @bitCast(x)));
    }
}

test "exact factor across panel, SIMD tile and worker boundaries" {
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x9cad52dc);
    var pool: InlinePool = .{};
    for ([_]usize{ 0, 1, 2, 47, 48, 49, 63, 64, 65, 97, 433, 449 }) |n| {
        const matrix = try a.alloc(f64, n * n);
        defer a.free(matrix);
        // A diagonally dominant symmetric part with distinct opposing entries.
        // Random mixed signs exercise subtraction order, including cancellation.
        for (matrix, 0..) |*x, i| x.* = if (i / n == i % n)
            @as(f64, @floatFromInt(n)) + 0.5
        else
            2 * rng.random().float(f64) - 1;
        try expectFactor(matrix, n, if (n % 2 == 0) 0 else 1e-7, true, &pool);
    }
    try std.testing.expect(pool.calls > 0);
}

test "singular retry, final damping, signed zero, and nonfinite pivots" {
    const n = panel_width + tile_width;
    const a = std.testing.allocator;
    const matrix = try a.alloc(f64, n * n);
    defer a.free(matrix);
    const lower = try a.alloc(f64, matrix.len);
    defer a.free(lower);
    var pool: InlinePool = .{};
    @memset(matrix, -0.0);
    for (0..n - 1) |i| matrix[i * n + i] = 1;
    // First and last rows share a unit coordinate. The trailing SIMD update
    // cancels the last diagonal to zero before the next panel applies damping.
    matrix[(n - 1) * n] = 1;
    matrix[n - 1] = 1;
    matrix[matrix.len - 1] = 1;
    try std.testing.expect(!factor(matrix, n, 0, lower, &pool));
    try std.testing.expect(factor(matrix, n, 1e-7, lower, &pool));
    const expected = try a.alloc(f64, matrix.len);
    defer a.free(expected);
    try std.testing.expect(reference(matrix, n, 1e-7, expected));
    for (0..n) |r| for (0..r + 1) |c| {
        const i = r * n + c;
        try std.testing.expectEqual(@as(u64, @bitCast(expected[i])), @as(u64, @bitCast(lower[i])));
    };
    try expectFactor(matrix, n, 0, false, &pool);
    for ([_]f64{ 0, std.math.inf(f64), std.math.nan(f64) }) |bad| {
        matrix[matrix.len - 1] = bad;
        try expectFactor(matrix, n, 1e-7, false, &pool);
    }

    // Adding the tiny damping before the subtraction would round it away.
    try expectFactor(&.{ 1, 1e8, 1e8, 1e16 }, 2, 1e-17, true, &pool);
}
