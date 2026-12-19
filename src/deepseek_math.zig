//! Small scalar helpers for the DeepSeek export reference components. Dense
//! matrices are row-major [out, in]. Not a native backend or a BF16 oracle.
const std = @import("std");

pub const Matrix = struct {
    rows: usize,
    cols: usize,
    data: []const f32,

    pub fn check(self: Matrix, rows: usize, cols: usize) !void {
        if (self.rows != rows or self.cols != cols or self.data.len != try count(rows, cols))
            return error.InvalidShape;
    }

    pub fn row(self: Matrix, i: usize) []const f32 {
        return self.data[i * self.cols ..][0..self.cols];
    }

    /// Internal projection, with dimensions validated by the owning component.
    pub fn project(self: Matrix, input: []const f32, output: []f32) void {
        for (output, 0..) |*x, i| x.* = dot(input, self.row(i));
    }
};

pub fn count(rows: usize, cols: usize) !usize {
    if (rows == 0 or cols == 0) return error.InvalidShape;
    return std.math.mul(usize, rows, cols);
}

pub fn dot(a: []const f32, b: []const f32) f32 {
    var acc: f32 = 0;
    for (a, b) |x, y| acc += x * y;
    return acc;
}

pub fn sigmoid(x: f32) f32 {
    // Avoid overflow for large negative logits.
    if (x >= 0) return 1 / (1 + @exp(-x));
    const e = @exp(x);
    return e / (1 + e);
}

pub fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub fn checkEps(eps: f32) !void {
    if (!std.math.isFinite(eps) or eps <= 0) return error.InvalidEpsilon;
}

/// The export uses an offset (1 + weight), including the compressed MLA
/// latent and Q norms. `output` may exactly alias `input`.
pub fn rms(input: []const f32, weight: []const f32, output: []f32, eps: f32) void {
    const inv = 1 / @sqrt(dot(input, input) / @as(f32, @floatFromInt(input.len)) + eps);
    for (input, weight, output) |x, w, *y| y.* = (x * inv) * (1 + w);
}
