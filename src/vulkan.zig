//! Native Vulkan device and resident buffers. No Python or libzord_vk ABI.
const std = @import("std");
pub const enabled = @import("native_options").vulkan_enabled;
const native = if (enabled) @import("vulkan_runtime") else struct {};
pub const common = if (enabled) native.common else struct {};
pub const BatchTiming = if (enabled) native.runtime.BatchTiming else struct {};
pub const BatchBindings = if (enabled) native.runtime.BatchBindings else struct {};
pub const RecordedBatch = if (enabled) native.runtime.RecordedBatch else struct {};
pub const NanoKv = if (enabled) native.runtime.NanoKv else struct {};

pub const Device = if (enabled) struct {
    state: *native.runtime.State,
    next_id: u64 = 1,

    pub fn init() !Device {
        common.clearError();
        const state = native.runtime.openEmbedded() catch |err| {
            common.ensureError(err);
            return error.VulkanUnavailable;
        };
        return .{ .state = state };
    }

    /// Queue/drivers that cannot synchronize after a submission failure must
    /// leave those resources alive. Log rather than destroying in-flight work.
    pub fn deinit(self: *Device) void {
        self.state.close() catch |err| {
            common.ensureError(err);
            std.log.err("Vulkan teardown: {s}", .{lastError()});
        };
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return std.mem.sliceTo(&self.state.properties.deviceName, 0);
    }

    pub fn deviceLocalBytes(self: *const Device) u64 {
        return self.state.deviceLocalBytes();
    }

    fn next(self: *Device) !u64 {
        const id = self.next_id;
        if (id == 0) return error.VulkanHandleSpaceExhausted;
        self.next_id +%= 1;
        return id;
    }

    pub fn upload(self: *Device, bytes: []const u8) !u64 {
        const id = try self.next();
        try self.state.createResident(id, bytes.len, bytes.ptr, .upload);
        return id;
    }

    pub fn allocate(self: *Device, bytes: usize) !u64 {
        const id = try self.next();
        try self.state.createResident(id, bytes, null, .zeroed);
        return id;
    }

    pub fn allocateUninitialized(self: *Device, bytes: usize) !u64 {
        const id = try self.next();
        try self.state.createResident(id, bytes, null, .uninitialized);
        return id;
    }

    pub fn allocateMapped(self: *Device, bytes: usize) !u64 {
        const id = try self.next();
        try self.state.createResident(id, bytes, null, .mapped);
        return id;
    }

    pub fn view(self: *Device, buffer: u64, bytes: usize, offset: usize) !u64 {
        const id = try self.next();
        try self.state.createWeightView(id, buffer, bytes, offset);
        return id;
    }
} else struct {
    pub fn init() !Device {
        return error.VulkanDisabledAtBuildTime;
    }
    pub fn deinit(_: *Device) void {}
    pub fn name(_: *const Device) []const u8 {
        return "Vulkan disabled at build time";
    }
    pub fn deviceLocalBytes(_: *const Device) u64 {
        return 0;
    }
};

pub fn lastError() []const u8 {
    return if (enabled) std.mem.span(common.lastError()) else "Vulkan disabled at build time";
}
