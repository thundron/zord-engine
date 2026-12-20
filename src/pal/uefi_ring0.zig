//! Boot-services PAL. All objects are valid only before ExitBootServices.
const std = @import("std");
const uefi = std.os.uefi;
const BootServices = uefi.tables.BootServices;
const BlockIo = uefi.protocol.BlockIo;

pub const Firmware = struct {
    services: *BootServices,
    console: *uefi.protocol.SimpleTextOutput,

    pub fn init() !Firmware {
        return .{
            .services = uefi.system_table.boot_services orelse return error.NoBootServices,
            .console = uefi.system_table.con_out orelse return error.NoConsole,
        };
    }

    pub fn print(self: Firmware, text: []const u8) !void {
        const wide = try std.unicode.utf8ToUtf16LeAllocZ(uefi.pool_allocator, text);
        defer uefi.pool_allocator.free(wide);
        _ = try self.console.outputString(wide);
    }

    pub fn allocPages(self: Firmware, count: usize) !Pages {
        if (count == 0) return error.InvalidPageCount;
        return .{ .services = self.services, .pages = try self.services.allocatePages(.any, .loader_data, count) };
    }

    /// First enumerated block device. Callers with a specific disk should use
    /// the device handle instead of relying on firmware enumeration order.
    pub fn firstBlockDevice(self: Firmware) !?*BlockIo {
        return self.services.locateProtocol(BlockIo, null);
    }
};

pub const Pages = struct {
    services: *BootServices,
    pages: []align(4096) uefi.Page,

    pub fn bytes(self: Pages) []align(4096) u8 {
        return @alignCast(std.mem.sliceAsBytes(self.pages));
    }

    pub fn deinit(self: *Pages) !void {
        try self.services.freePages(self.pages);
        self.* = undefined;
    }
};

pub fn readBlocks(block: *BlockIo, lba: u64, buffer: []u8) !void {
    const media = block.media;
    if (!media.media_present) return error.NoMedia;
    if (buffer.len == 0) return;
    if (media.block_size == 0 or buffer.len % media.block_size != 0 or
        @intFromPtr(buffer.ptr) % @max(media.io_align, 1) != 0) return error.InvalidBlockBuffer;
    const count = buffer.len / media.block_size;
    if (lba > media.last_block or count - 1 > media.last_block - lba) return error.InvalidBlockRange;
    try block.readBlocks(media.media_id, lba, buffer);
}
