//! Vulkan 1.1 dispatch. No link-time dependency on a Vulkan loader.
const std = @import("std");
const builtin = @import("builtin");
const vk = @import("vk");
const common = @import("common.zig");
const report = common.report;

const Library = if (builtin.os.tag == .windows) WindowsLibrary else std.DynLib;

// Zig 0.17.1's std.DynLib does not provide a Windows implementation.
const WindowsLibrary = struct {
    const win = std.os.windows;
    handle: win.HANDLE,

    extern "kernel32" fn LoadLibraryExW([*:0]const u16, ?win.HANDLE, u32) callconv(.winapi) ?win.HANDLE;
    const FarProc = *const fn () callconv(.winapi) isize;
    extern "kernel32" fn GetProcAddress(win.HANDLE, [*:0]const u8) callconv(.winapi) ?FarProc;
    extern "kernel32" fn FreeLibrary(win.HANDLE) callconv(.winapi) win.BOOL;

    fn open(_: []const u8) !WindowsLibrary {
        // The driver installs the loader in System32. Never look for an
        // arbitrary vulkan-1.dll in the model directory or working directory.
        const system32_only = 0x00000800; // LOAD_LIBRARY_SEARCH_SYSTEM32
        const handle = LoadLibraryExW(std.unicode.utf8ToUtf16LeStringLiteral("vulkan-1.dll"), null, system32_only) orelse
            return error.FileNotFound;
        return .{ .handle = handle };
    }

    fn lookup(self: *WindowsLibrary, comptime T: type, name: [:0]const u8) ?T {
        return @ptrCast(GetProcAddress(self.handle, name));
    }

    fn close(self: *WindowsLibrary) void {
        _ = FreeLibrary(self.handle);
    }
};

pub const Loader = struct {
    library: Library,
    get_instance_proc: @typeInfo(vk.PFN_vkGetInstanceProcAddr).optional.child,

    pub fn open() !Loader {
        const names: []const []const u8 = switch (builtin.os.tag) {
            .windows => &.{"vulkan-1.dll"},
            .linux => &.{"libvulkan.so.1"},
            .macos => if (builtin.cpu.arch == .aarch64)
                &.{ "libvulkan.1.dylib", "/opt/homebrew/opt/vulkan-loader/lib/libvulkan.1.dylib" }
            else
                &.{ "libvulkan.1.dylib", "/usr/local/opt/vulkan-loader/lib/libvulkan.1.dylib" },
            else => return report("Vulkan is not enabled for this platform", .{}),
        };
        for (names) |name| {
            var library = Library.open(name) catch continue;
            if (library.lookup(@typeInfo(vk.PFN_vkGetInstanceProcAddr).optional.child, "vkGetInstanceProcAddr")) |get_proc|
                return .{ .library = library, .get_instance_proc = get_proc };
            library.close();
        }
        return report("Vulkan loader unavailable: could not load {s} with vkGetInstanceProcAddr", .{names[0]});
    }

    pub fn close(self: *Loader) void {
        self.library.close();
    }

    pub fn global(self: Loader) !Global {
        return load(Global, self.get_instance_proc, @as(vk.VkInstance, null));
    }

    pub fn instance(self: Loader, handle: vk.VkInstance) !Instance {
        return load(Instance, self.get_instance_proc, handle);
    }
};

fn load(comptime T: type, get_proc: anytype, handle: anytype) !T {
    var result: T = undefined;
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        @field(result, name) = @ptrCast(get_proc(handle, name) orelse
            return report("Vulkan 1.1 entry point missing: {s}", .{name}));
    }
    return result;
}

// Translate-C provides the Khronos typedefs, including VKAPI_CALL on Windows.
fn Proc(comptime name: []const u8) type {
    return @typeInfo(@field(vk, "PFN_" ++ name)).optional.child;
}

pub const Global = struct {
    vkEnumerateInstanceVersion: Proc("vkEnumerateInstanceVersion"),
    vkEnumerateInstanceExtensionProperties: Proc("vkEnumerateInstanceExtensionProperties"),
    vkCreateInstance: Proc("vkCreateInstance"),
};

pub const Instance = struct {
    vkDestroyInstance: Proc("vkDestroyInstance"),
    vkEnumeratePhysicalDevices: Proc("vkEnumeratePhysicalDevices"),
    vkGetPhysicalDeviceProperties2: Proc("vkGetPhysicalDeviceProperties2"),
    vkGetPhysicalDeviceFeatures2: Proc("vkGetPhysicalDeviceFeatures2"),
    vkGetPhysicalDeviceMemoryProperties: Proc("vkGetPhysicalDeviceMemoryProperties"),
    vkGetPhysicalDeviceQueueFamilyProperties: Proc("vkGetPhysicalDeviceQueueFamilyProperties"),
    vkEnumerateDeviceExtensionProperties: Proc("vkEnumerateDeviceExtensionProperties"),
    vkCreateDevice: Proc("vkCreateDevice"),
    vkGetDeviceProcAddr: Proc("vkGetDeviceProcAddr"),

    pub fn device(self: Instance, handle: vk.VkDevice) !Device {
        return load(Device, self.vkGetDeviceProcAddr, handle);
    }
};

pub const Device = struct {
    vkAllocateCommandBuffers: Proc("vkAllocateCommandBuffers"),
    vkAllocateDescriptorSets: Proc("vkAllocateDescriptorSets"),
    vkAllocateMemory: Proc("vkAllocateMemory"),
    vkBeginCommandBuffer: Proc("vkBeginCommandBuffer"),
    vkBindBufferMemory: Proc("vkBindBufferMemory"),
    vkCmdBindDescriptorSets: Proc("vkCmdBindDescriptorSets"),
    vkCmdBindPipeline: Proc("vkCmdBindPipeline"),
    vkCmdCopyBuffer: Proc("vkCmdCopyBuffer"),
    vkCmdDispatch: Proc("vkCmdDispatch"),
    vkCmdFillBuffer: Proc("vkCmdFillBuffer"),
    vkCmdPipelineBarrier: Proc("vkCmdPipelineBarrier"),
    vkCmdPushConstants: Proc("vkCmdPushConstants"),
    vkCmdResetQueryPool: Proc("vkCmdResetQueryPool"),
    vkCmdWriteTimestamp: Proc("vkCmdWriteTimestamp"),
    vkCreateBuffer: Proc("vkCreateBuffer"),
    vkCreateCommandPool: Proc("vkCreateCommandPool"),
    vkCreateComputePipelines: Proc("vkCreateComputePipelines"),
    vkCreateDescriptorPool: Proc("vkCreateDescriptorPool"),
    vkCreateDescriptorSetLayout: Proc("vkCreateDescriptorSetLayout"),
    vkCreateFence: Proc("vkCreateFence"),
    vkCreatePipelineLayout: Proc("vkCreatePipelineLayout"),
    vkCreateQueryPool: Proc("vkCreateQueryPool"),
    vkCreateShaderModule: Proc("vkCreateShaderModule"),
    vkDestroyBuffer: Proc("vkDestroyBuffer"),
    vkDestroyCommandPool: Proc("vkDestroyCommandPool"),
    vkDestroyDescriptorPool: Proc("vkDestroyDescriptorPool"),
    vkDestroyDescriptorSetLayout: Proc("vkDestroyDescriptorSetLayout"),
    vkDestroyDevice: Proc("vkDestroyDevice"),
    vkDestroyFence: Proc("vkDestroyFence"),
    vkDestroyPipeline: Proc("vkDestroyPipeline"),
    vkDestroyPipelineLayout: Proc("vkDestroyPipelineLayout"),
    vkDestroyQueryPool: Proc("vkDestroyQueryPool"),
    vkDestroyShaderModule: Proc("vkDestroyShaderModule"),
    vkDeviceWaitIdle: Proc("vkDeviceWaitIdle"),
    vkEndCommandBuffer: Proc("vkEndCommandBuffer"),
    vkFlushMappedMemoryRanges: Proc("vkFlushMappedMemoryRanges"),
    vkFreeCommandBuffers: Proc("vkFreeCommandBuffers"),
    vkFreeMemory: Proc("vkFreeMemory"),
    vkGetBufferMemoryRequirements2: Proc("vkGetBufferMemoryRequirements2"),
    vkGetDeviceQueue: Proc("vkGetDeviceQueue"),
    vkGetQueryPoolResults: Proc("vkGetQueryPoolResults"),
    vkInvalidateMappedMemoryRanges: Proc("vkInvalidateMappedMemoryRanges"),
    vkMapMemory: Proc("vkMapMemory"),
    vkQueueSubmit: Proc("vkQueueSubmit"),
    vkResetCommandBuffer: Proc("vkResetCommandBuffer"),
    vkResetDescriptorPool: Proc("vkResetDescriptorPool"),
    vkResetFences: Proc("vkResetFences"),
    vkUnmapMemory: Proc("vkUnmapMemory"),
    vkUpdateDescriptorSets: Proc("vkUpdateDescriptorSets"),
    vkWaitForFences: Proc("vkWaitForFences"),
};
