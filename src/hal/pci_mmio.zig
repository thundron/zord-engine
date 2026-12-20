//! Transport for an already initialized PCIe command queue. No generic GPU
//! register layout exists: PCI enumeration, GPU initialization, BAR mapping
//! as uncached device memory, and coherent DMA setup are vendor responsibilities.
const std = @import("std");

pub const Bar0 = struct {
    registers: [*]volatile u32,
    words: usize,

    pub fn init(address: usize, bytes: usize) !Bar0 {
        if (address == 0 or address % 4 != 0 or bytes < 4 or bytes % 4 != 0 or
            bytes > std.math.maxInt(usize) - address) return error.InvalidBar;
        return .{ .registers = @ptrFromInt(address), .words = bytes / 4 };
    }

    fn index(self: Bar0, offset: usize) !usize {
        if (offset % 4 != 0 or offset / 4 >= self.words) return error.InvalidRegister;
        return offset / 4;
    }

    pub fn read(self: Bar0, offset: usize) !u32 {
        return self.registers[try self.index(offset)];
    }

    pub fn write(self: Bar0, offset: usize, value: u32) !void {
        self.registers[try self.index(offset)] = value;
    }
};

/// Skeleton for hardware that consumes fixed-width packets, with modulo
/// indices and one reserved slot. Single producer; caller owns DMA memory
/// and must provide the vendor's exact packet format and doorbell protocol.
pub const Queue = struct {
    bar: Bar0,
    memory: []volatile u32,
    packet_words: u32,
    read_index: usize,
    doorbell: usize,
    tail: u32 = 0,

    pub fn submit(self: *Queue, packet: []const u32) !void {
        if (@import("builtin").cpu.arch != .x86_64) return error.UnsupportedArchitecture;
        if (self.packet_words == 0 or packet.len != self.packet_words or
            self.memory.len % self.packet_words != 0 or self.read_index == self.doorbell) return error.InvalidQueue;
        const slots = std.math.cast(u32, self.memory.len / self.packet_words) orelse return error.InvalidQueue;
        if (slots < 2 or self.tail >= slots) return error.InvalidQueue;
        const index = try self.bar.index(self.doorbell);
        const head = try self.bar.read(self.read_index);
        if (head >= slots) return error.InvalidQueue;
        const next = (self.tail + 1) % slots;
        if (next == head) return error.QueueFull;
        const base = @as(usize, self.tail) * self.packet_words;
        for (packet, 0..) |word, i| self.memory[base + i] = word;
        // Make the DMA payload visible before notifying the GPU, including
        // when the caller uses write-combining mappings.
        asm volatile ("sfence" ::: .{ .memory = true });
        self.bar.registers[index] = next;
        self.tail = next;
    }
};

test "command ring bounds, publish order and backpressure" {
    if (@import("builtin").cpu.arch != .x86_64) return error.SkipZigTest;
    var regs = [_]u32{ 0, 0 };
    var payload: [6]u32 = @splat(0);
    const bar = try Bar0.init(@intFromPtr(&regs), @sizeOf(@TypeOf(regs)));
    var queue: Queue = .{ .bar = bar, .memory = &payload, .packet_words = 2, .read_index = 0, .doorbell = 4 };
    try std.testing.expectError(error.InvalidRegister, bar.read(8));
    try queue.submit(&.{ 12, 34 });
    try queue.submit(&.{ 56, 78 });
    try std.testing.expectError(error.QueueFull, queue.submit(&.{ 90, 12 }));
    try std.testing.expectEqualSlices(u32, &.{ 12, 34, 56, 78, 0, 0 }, &payload);
    try std.testing.expectEqual(@as(u32, 2), try bar.read(4));
    try bar.write(0, 1);
    try queue.submit(&.{ 90, 12 });
    try std.testing.expectEqual(@as(u32, 0), try bar.read(4));
}
