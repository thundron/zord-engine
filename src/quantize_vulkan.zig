//! Bridge the standalone EXL3 encoder to the embedded Vulkan trellis shader.
const std = @import("std");
const vulkan = @import("vulkan.zig");
const Allocator = std.mem.Allocator;

pub const enabled = vulkan.enabled;
const tile_values = 256;

pub const Encoder = if (enabled) struct {
    device: vulkan.Device,
    states: []u16,

    pub fn init(a: Allocator, tile_count: usize) !Encoder {
        // The shader ABI returns full states as well as packed words. Only
        // the words are needed here; reuse a bounded discard buffer.
        const chunk: usize = @min(tile_count, 32);
        const states = try a.alloc(u16, chunk * tile_values);
        errdefer a.free(states);
        const device = try vulkan.Device.init();
        return .{ .device = device, .states = states };
    }

    pub fn deinit(self: *Encoder, a: Allocator) void {
        self.device.deinit();
        a.free(self.states);
        self.* = undefined;
    }

    pub fn encode(self: *Encoder, targets: []const f32, rate_x2: u32, trellis: []u16) !void {
        const count = targets.len / tile_values;
        const words = @as(usize, rate_x2) * 8;
        const capacity = self.states.len / tile_values;
        std.debug.assert(capacity > 0 and targets.len % tile_values == 0 and trellis.len == count * words);
        var start: usize = 0;
        while (start < count) {
            const n = @min(capacity, count - start);
            self.device.state.exl3QuantizeTiles(
                targets[start * tile_values ..].ptr,
                @ptrCast(trellis[start * words ..].ptr),
                self.states.ptr,
                @intCast(n),
                rate_x2,
            ) catch |err| {
                vulkan.common.ensureError(err);
                return err;
            };
            start += n;
        }
    }
} else struct {
    pub fn init(_: Allocator, _: usize) !Encoder {
        return error.VulkanDisabledAtBuildTime;
    }
    pub fn deinit(_: *Encoder, _: Allocator) void {}
    pub fn encode(_: *Encoder, _: []const f32, _: u32, _: []u16) !void {
        return error.VulkanDisabledAtBuildTime;
    }
};
