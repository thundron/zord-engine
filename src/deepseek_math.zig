//! Host scalar helpers for the two DeepSeek layouts. Dense matrices are
//! row-major [output, input]. Projection/table views do not own storage.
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

/// Borrowed logical [out, in] linear. The optional provider must have
/// validated all storage and must produce the requested contiguous row
/// range without failure or allocation. Inputs/outputs do not alias. This
/// allows a loader to expose packed bytes without the graph knowing codecs.
pub const Linear = struct {
    rows: usize,
    cols: usize,
    storage: union(enum) {
        f32: []const f32,
        bf16_le: []const u8,
        custom: struct {
            ctx: *const anyopaque,
            project: *const fn (ctx: *const anyopaque, first_row: usize, input: []const f32, output: []f32) void,
        },
    },

    pub fn dense(rows: usize, cols: usize, data: []const f32) Linear {
        return .{ .rows = rows, .cols = cols, .storage = .{ .f32 = data } };
    }

    pub fn check(self: Linear, rows: usize, cols: usize) !void {
        if (self.rows != rows or self.cols != cols) return error.InvalidShape;
        const n = try count(rows, cols);
        switch (self.storage) {
            .f32 => |s| if (s.len != n) return error.InvalidShape,
            .bf16_le => |s| if (s.len != try count(2, n)) return error.InvalidShape,
            .custom => {},
        }
    }

    pub fn project(self: Linear, input: []const f32, output: []f32) void {
        std.debug.assert(output.len == self.rows);
        self.projectRows(0, input, output);
    }

    pub fn projectRows(self: Linear, first: usize, input: []const f32, output: []f32) void {
        std.debug.assert(input.len == self.cols and first <= self.rows and output.len <= self.rows - first);
        switch (self.storage) {
            .f32 => |s| for (output, first..) |*out, row| {
                out.* = dot(input, s[row * self.cols ..][0..self.cols]);
            },
            .bf16_le => |s| for (output, first..) |*out, row| {
                const bytes = s[row * self.cols * 2 ..];
                var acc: f32 = 0;
                for (input, 0..) |x, i| acc += x * readBF16(bytes[i * 2 ..][0..2]);
                out.* = acc;
            },
            .custom => |f| f.project(f.ctx, first, input, output),
        }
    }
};

/// Optional projection executor. The unbound path is the scalar oracle;
/// device errors propagate rather than changing numerical mode mid-token.
pub const Projector = struct {
    context: *anyopaque,
    run: *const fn (*anyopaque, Precision, Linear, usize, []const f32, []f32) anyerror!void,

    pub fn project(exec: ?Projector, p: Precision, w: Linear, first: usize, input: []const f32, out: []f32) !void {
        if (exec) |dev| return dev.run(dev.context, p, w, first, input, out);
        w.projectRows(first, input, out);
        p.cast(out);
    }
};

/// Random-access [rows, width] embedding view. The optional provider may
/// fail, and is called before the current token updates any logical state.
/// No file/network operations are defined by the forward graph itself.
pub const Rows = struct {
    rows: usize,
    cols: usize,
    storage: union(enum) {
        f32: []const f32,
        bf16_le: []const u8,
        custom: struct {
            ctx: *const anyopaque,
            read: *const fn (ctx: *const anyopaque, row: usize, output: []f32) anyerror!void,
        },
    },

    pub fn dense(rows: usize, cols: usize, data: []const f32) Rows {
        return .{ .rows = rows, .cols = cols, .storage = .{ .f32 = data } };
    }

    pub fn check(self: Rows, rows: usize, cols: usize) !void {
        if (self.rows != rows or self.cols != cols) return error.InvalidShape;
        const n = try count(rows, cols);
        switch (self.storage) {
            .f32 => |s| if (s.len != n) return error.InvalidShape,
            .bf16_le => |s| if (s.len != try count(2, n)) return error.InvalidShape,
            .custom => {},
        }
    }

    pub fn read(self: Rows, row: usize, output: []f32) !void {
        if (row >= self.rows or output.len != self.cols) return error.InvalidShape;
        switch (self.storage) {
            .f32 => |s| @memcpy(output, s[row * self.cols ..][0..self.cols]),
            .bf16_le => |s| for (output, 0..) |*out, i| {
                out.* = readBF16(s[(row * self.cols + i) * 2 ..][0..2]);
            },
            .custom => |f| try f.read(f.ctx, row, output),
        }
    }
};

fn readBF16(bytes: *const [2]u8) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes, .little)) << 16);
}

/// f32 is the unrounded math oracle, bf16 rounds the graph's activation
/// boundaries. The attention_quantized variants additionally round-trip
/// the attention's FP8 / FP4 buffers as in the archived MLX reference;
/// weight codec and input quantization inside linears remain provider policy.
pub const Precision = enum {
    f32,
    bf16,
    f32_attention_quantized,
    bf16_attention_quantized,

    pub fn quantizesAttention(self: Precision) bool {
        return self == .f32_attention_quantized or self == .bf16_attention_quantized;
    }

    pub fn cast(self: Precision, output: []f32) void {
        if (self == .bf16 or self == .bf16_attention_quantized) for (output) |*x| {
            x.* = roundBF16(x.*);
        };
    }

    pub fn project(self: Precision, w: Linear, input: []const f32, output: []f32) void {
        w.project(input, output);
        self.cast(output);
    }

    pub fn norm(self: Precision, input: []const f32, weight: []const f32, output: []f32, eps: f32) void {
        const inv = rmsInv(input, eps);
        for (input, weight, output) |x, w, *y| y.* = (x * inv) * w;
        self.cast(output);
    }
};

pub const ActivationFormat = enum {
    fp8, // E4M3, UE8M0 scale per 32
    fp4, // E2M1, E4M3 scale per 16
    fp4_e8m0, // E2M1, UE8M0 scale per 32

    pub fn blockSize(self: ActivationFormat) usize {
        return if (self == .fp4) 16 else 32;
    }
};

/// In-place simulated low-precision activation format round-trip. Formats
/// partition each feature row independently. This is not a storage codec.
pub fn quantizeActivation(format: ActivationFormat, values: []f32, p: Precision) void {
    const width = format.blockSize();
    std.debug.assert(values.len % width == 0);
    var start: usize = 0;
    while (start < values.len) : (start += width) {
        const block = values[start..][0..width];
        var maximum: f32 = 0;
        for (block) |v| maximum = @max(maximum, @abs(v));
        const scale = switch (format) {
            .fp8 => pow2Ceil(@max(maximum, 1e-4) / 448),
            .fp4 => roundE4M3(@max(maximum, 6 * 0x1p-9) / 6),
            .fp4_e8m0 => pow2Ceil(@max(maximum, 6 * 0x1p-126) / 6),
        };
        for (block) |*x| {
            const y = x.* / scale;
            x.* = (if (format == .fp8) roundE4M3(y) else roundE2M1(y)) * scale;
        }
    }
    p.cast(values);
}

fn pow2Ceil(x: f32) f32 {
    // Scale operands in this graph are positive normal numbers. Use their
    // exact IEEE exponent rather than ceil(log2(x)) near power-of-two ties.
    const bits: u32 = @bitCast(x);
    const exp = ((bits >> 23) & 255) + @intFromBool(bits & 0x7fffff != 0);
    return @bitCast(exp << 23);
}

fn roundE4M3(x: f32) f32 {
    const a = @min(@abs(x), 448);
    const bits: u32 = @bitCast(a);
    const exponent = @max(@as(i32, @intCast((bits >> 23) & 255)) - (127 + 3), -9);
    const step: f32 = @bitCast(@as(u32, @intCast(exponent + 127)) << 23);
    const scaled = a / step;
    const low = @floor(scaled);
    const frac = scaled - low;
    const odd = @as(u32, @intFromFloat(low)) % 2 == 1;
    const code = if (frac > 0.5 or (frac == 0.5 and odd)) low + 1 else low;
    return std.math.copysign(code * step, x);
}

fn roundE2M1(x: f32) f32 {
    const edges = [_]f32{ 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5 };
    const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const a = @abs(x);
    for (edges, 0..) |edge, i| {
        if (a < edge or (a == edge and i % 2 == 0)) return std.math.copysign(values[i], x);
    }
    return std.math.copysign(values[7], x);
}

pub fn roundBF16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if (bits & 0x7fffffff > 0x7f800000) return @bitCast((bits & 0xffff0000) | 0x00400000);
    return @bitCast((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000);
}

pub fn rmsInv(input: []const f32, eps: f32) f32 {
    return 1 / @sqrt(dot(input, input) / @as(f32, @floatFromInt(input.len)) + eps);
}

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
    const inv = rmsInv(input, eps);
    for (input, weight, output) |x, w, *y| y.* = (x * inv) * (1 + w);
}

test "V4.1 activation formats round midpoint ties to even with independent group scales" {
    const t = std.testing;
    var fp8: [64]f32 = @splat(0);
    fp8[0..6].* = .{ 448, 1.0625, 1.1875, -1.0625, 0x1p-10, 0x1.8p-9 };
    fp8[32..35].* = .{ 896, 2.125, 2.375 };
    quantizeActivation(.fp8, &fp8, .f32);
    try t.expectEqualSlices(f32, &.{ 448, 1, 1.25, -1, 0, 0x1p-8 }, fp8[0..6]);
    try t.expectEqualSlices(f32, &.{ 896, 2, 2.5 }, fp8[32..35]);

    const boundaries = [8]f32{ 6, 0.25, -0.75, 1.25, 1.75, 2.5, 3.5, -5 };
    const expected = [8]f32{ 6, 0, -1, 1, 2, 2, 4, -4 };
    for ([_]ActivationFormat{ .fp4, .fp4_e8m0 }) |format| {
        var fp4: [32]f32 = @splat(0);
        fp4[0..8].* = boundaries;
        quantizeActivation(format, fp4[0..format.blockSize()], .f32);
        try t.expectEqualSlices(f32, &expected, fp4[0..8]);
    }
}
