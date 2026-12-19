//! Byte-level BPE can split a UTF-8 code point or a stop sequence over many
//! tokens. Only publish complete UTF-8, excluding any matched stop string.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Text = struct {
    bytes: std.ArrayList(u8) = .empty,
    published: usize = 0,
    partial: [4]u8 = undefined,
    partial_len: usize = 0,
    stopped: bool = false,

    pub fn push(self: *Text, a: Allocator, raw: []const u8, stops: []const []const u8) ![]const u8 {
        std.debug.assert(!self.stopped);
        for (raw) |byte| {
            self.partial[self.partial_len] = byte;
            self.partial_len += 1;
            try self.drain(a, false);
        }
        const start = self.published;
        var end = self.bytes.items.len;
        for (stops) |stop| {
            if (stop.len == 0) continue;
            if (std.mem.find(u8, self.bytes.items[start..], stop)) |off| {
                end = @min(end, start + off);
                self.stopped = true;
            }
        }
        if (self.stopped) {
            self.bytes.shrinkRetainingCapacity(end);
            self.partial_len = 0;
        } else {
            for (stops) |stop| {
                var len = @min(self.bytes.items.len - start, stop.len -| 1);
                while (len > 0) : (len -= 1) {
                    const suffix = self.bytes.items[self.bytes.items.len - len ..];
                    if (std.mem.eql(u8, suffix, stop[0..len])) {
                        end = @min(end, self.bytes.items.len - len);
                        break;
                    }
                }
            }
        }
        self.published = end;
        return self.bytes.items[start..end];
    }

    pub fn finish(self: *Text, a: Allocator) ![]const u8 {
        try self.drain(a, true);
        const start = self.published;
        self.published = self.bytes.items.len;
        return self.bytes.items[start..];
    }

    fn drain(self: *Text, a: Allocator, final: bool) !void {
        while (self.partial_len != 0) {
            const seq = self.partial[0..self.partial_len];
            const expected = std.unicode.utf8ByteSequenceLength(seq[0]) catch 0;
            const available = @min(seq.len, expected);
            var valid_prefix = expected != 0;
            for (seq[@min(1, available)..available]) |b| valid_prefix = valid_prefix and b & 0xC0 == 0x80;
            if (valid_prefix and available < expected and !final) break;
            const consumed = if (valid_prefix and available == expected and std.unicode.utf8ValidateSlice(seq[0..expected])) ok: {
                try self.bytes.appendSlice(a, seq[0..expected]);
                break :ok expected;
            } else invalid: {
                try self.bytes.appendSlice(a, "\u{fffd}");
                break :invalid @as(usize, 1);
            };
            std.mem.copyForwards(u8, seq[0 .. seq.len - consumed], seq[consumed..]);
            self.partial_len -= consumed;
        }
    }
};

test "UTF-8 and stops are withheld across token boundaries" {
    const a = std.testing.allocator;
    var t: Text = .{};
    defer t.bytes.deinit(a);
    const stops = &.{ "🙂!", "END" };
    try std.testing.expectEqualStrings("a", try t.push(a, "a\xf0\x9f", stops));
    try std.testing.expectEqualStrings("", try t.push(a, "\x99\x82", stops));
    try std.testing.expectEqualStrings("🙂b", try t.push(a, "bEN", stops));
    try std.testing.expectEqualStrings("", try t.push(a, "Dhidden", stops));
    try std.testing.expect(t.stopped);
    try std.testing.expectEqualStrings("a🙂b", t.bytes.items);
}

test "unfinished stop prefixes are emitted at the length limit" {
    const a = std.testing.allocator;
    var t: Text = .{};
    defer t.bytes.deinit(a);
    try std.testing.expectEqualStrings("yes ", try t.push(a, "yes EN\xef", &.{"END"}));
    try std.testing.expectEqualStrings("EN�", try t.finish(a));
}
