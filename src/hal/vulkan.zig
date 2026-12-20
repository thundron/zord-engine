//! Serial, synchronous Vulkan compute HAL. Requires a Vulkan 1.1 loader/ICD,
//! but not SDK headers, generated bindings, shader tools, or link-time Vulkan.
//!
//! Shader ABI: set 0, up to eight storage buffers in binding order, and up to
//! 128 bytes of push constants (zero-padded). Buffer offsets are byte offsets
//! aligned to `minStorageBufferOffsetAlignment`; ranges extend to buffer end.
//! The supplied entry's SPIR-V fixes workgroup dimensions and storage.
//! `launch.grid` counts workgroups; `launch.block` is advisory and dynamic
//! `shared_mem_bytes` is unsupported. Callers supply valid Vulkan SPIR-V for
//! the enabled features and bind every slot statically used by the entry.
//! Set `barrier_before` on consumers of earlier dispatches' writes, including
//! the combine pass of split-K attention.
const std = @import("std");
const builtin = @import("builtin");
const caps = @import("../core/caps.zig");
const hal = @import("device.zig");
const pal = @import("../pal/pal.zig");
const probes = @import("probes.zig");

const minimum_bindings = 8;
const binding_count = 12;
const push_bytes = 128;
const sets_per_pool = 128;
const max_cached_sets = 1024;
const whole_size: u64 = std.math.maxInt(u64);

pub fn init(allocator: std.mem.Allocator, clock: pal.Clock) !hal.Device {
    const names: []const []const u8 = switch (builtin.os.tag) {
        .windows => &.{"vulkan-1.dll"},
        .linux => &.{"libvulkan.so.1"},
        .macos => &.{
            "libvulkan.1.dylib",                                     "libvulkan.dylib",
            "/opt/homebrew/opt/vulkan-loader/lib/libvulkan.1.dylib", "/usr/local/opt/vulkan-loader/lib/libvulkan.1.dylib",
            "libMoltenVK.dylib",                                     "@rpath/MoltenVK.framework/MoltenVK",
            "/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib",     "/usr/local/opt/molten-vk/lib/libMoltenVK.dylib",
        },
        else => return error.BackendUnavailable,
    };
    var failure: anyerror = error.BackendUnavailable;
    for (names) |name| {
        var lib = Library.open(name) catch continue;
        const get_proc = lib.lookup(vk.GetInstanceProcAddr, "vkGetInstanceProcAddr") orelse {
            lib.close();
            continue;
        };
        // open takes ownership even on failure. Trying the next library also
        // covers a macOS loader installed without a discoverable ICD.
        const state = State.open(allocator, clock, lib, get_proc) catch |err| {
            if (err == error.OutOfMemory) return err;
            failure = err;
            continue;
        };
        return state.device();
    }
    return failure;
}

const Library = if (builtin.os.tag == .windows) WindowsLibrary else std.DynLib;
const WindowsLibrary = struct {
    const win = std.os.windows;
    const FarProc = *const fn () callconv(.winapi) isize;
    handle: win.HANDLE,

    extern "kernel32" fn LoadLibraryExW([*:0]const u16, ?win.HANDLE, u32) callconv(.winapi) ?win.HANDLE;
    extern "kernel32" fn GetProcAddress(win.HANDLE, [*:0]const u8) callconv(.winapi) ?FarProc;
    extern "kernel32" fn FreeLibrary(win.HANDLE) callconv(.winapi) win.BOOL;

    fn open(_: []const u8) !WindowsLibrary {
        const system32_only = 0x800; // LOAD_LIBRARY_SEARCH_SYSTEM32
        return .{ .handle = LoadLibraryExW(std.unicode.utf8ToUtf16LeStringLiteral("vulkan-1.dll"), null, system32_only) orelse return error.FileNotFound };
    }
    fn lookup(self: *WindowsLibrary, comptime T: type, name: [:0]const u8) ?T {
        return @ptrCast(GetProcAddress(self.handle, name));
    }
    fn close(self: *WindowsLibrary) void {
        _ = FreeLibrary(self.handle);
    }
};

fn load(comptime T: type, get_proc: anytype, handle: vk.Dispatch) !T {
    var result: T = undefined;
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        @field(result, name) = @ptrCast(get_proc(handle, name) orelse return error.VulkanEntryPointMissing);
    }
    return result;
}

fn enumerate(allocator: std.mem.Allocator, comptime T: type, query: anytype, prefix: anytype) ![]T {
    for (0..8) |_| {
        var count: u32 = 0;
        try check(@call(.auto, query, prefix ++ .{ &count, null }));
        if (count == 0) return &.{};
        const list = try allocator.alloc(T, count);
        errdefer allocator.free(list);
        const result = @call(.auto, query, prefix ++ .{ &count, list.ptr });
        if (result == vk.incomplete) {
            allocator.free(list);
            continue;
        }
        try check(result);
        return allocator.realloc(list, count);
    }
    return error.VulkanEnumerationUnstable;
}

fn check(result: i32) !void {
    return switch (result) {
        0 => {},
        -1, -2 => error.OutOfMemory,
        vk.device_lost => error.DeviceLost,
        -8, -9 => error.UnsupportedVulkan,
        else => error.VulkanFailure,
    };
}

fn hasExtension(extensions: []const vk.Extension, name: []const u8) bool {
    for (extensions) |ext| {
        if (std.mem.eql(u8, std.mem.sliceTo(&ext.name, 0), name)) return true;
    }
    return false;
}

const Candidate = struct {
    handle: vk.Dispatch,
    index: u32,
    properties: vk.Properties,
    subgroup: vk.SubgroupProperties,
    memory: vk.MemoryProperties,
    family: u32,
    timestamp_bits: u32,
    score: u8,

    fn probe(allocator: std.mem.Allocator, api: *const vk.Instance, handle: vk.Dispatch, index: u32) !?Candidate {
        var subgroup: vk.SubgroupProperties = .{};
        var props: vk.Properties2 = .{ .next = &subgroup };
        api.vkGetPhysicalDeviceProperties2(handle, &props);
        const limits = props.properties.limits;
        if (props.properties.api_version < vk.api_1_1 or
            limits.max_per_stage_storage_buffers < minimum_bindings or
            limits.max_set_storage_buffers < minimum_bindings or
            limits.max_per_stage_resources < minimum_bindings or
            limits.max_push_constants < push_bytes)
            return null;

        var memory: vk.MemoryProperties = undefined;
        api.vkGetPhysicalDeviceMemoryProperties(handle, &memory);
        for (memory.types[0..memory.type_count]) |mt| {
            if (isUsable(mt.flags) and mt.flags & vk.host_visible != 0) break;
        } else return null;

        var count: u32 = 0;
        api.vkGetPhysicalDeviceQueueFamilyProperties(handle, &count, null);
        const families = try allocator.alloc(vk.QueueFamily, count);
        defer allocator.free(families);
        api.vkGetPhysicalDeviceQueueFamilyProperties(handle, &count, families.ptr);
        var family: ?u32 = null;
        var best: u8 = 0;
        for (families[0..count], 0..) |q, i| {
            if (q.count == 0 or q.flags & vk.queue_compute == 0) continue;
            const score = @as(u8, @intFromBool(q.timestamp_bits != 0)) * 2 +
                @intFromBool(q.flags & vk.queue_graphics == 0);
            if (family == null or score > best) {
                family = @intCast(i);
                best = score;
            }
        }
        const selected = family orelse return null;
        return .{
            .handle = handle,
            .index = index,
            .properties = props.properties,
            .subgroup = .{ .size = subgroup.size, .stages = subgroup.stages, .operations = subgroup.operations },
            .memory = memory,
            .family = selected,
            .timestamp_bits = families[selected].timestamp_bits,
            .score = switch (props.properties.device_type) {
                vk.device_discrete => 4,
                vk.device_integrated => 3,
                3 => 2, // virtual GPU
                vk.device_cpu => 1,
                else => 0,
            },
        };
    }

    fn better(_: void, a: Candidate, b: Candidate) bool {
        return a.score > b.score or (a.score == b.score and a.index < b.index);
    }
};

fn isUsable(flags: u32) bool {
    // Lazily allocated, protected, and AMD device-coherent/uncached types
    // require usages/features not enabled by this HAL.
    return flags & (0x10 | 0x20 | 0x40 | 0x80) == 0;
}

const Buffer = struct {
    handle: vk.Handle,
    memory: vk.Handle,
    mapped: ?[*]u8,
    coherent: bool,
    bytes: u64,
    allocation_bytes: u64,
};

const DescriptorKey = struct {
    ids: [binding_count]hal.BufferId = @splat(0),
    offsets: [binding_count]u64 = @splat(0),
};

const BoundDescriptors = struct {
    set: vk.Handle = vk.nil,
    mapped: bool = false,
};

const Pipeline = struct {
    handle: vk.Handle,
    uses_push_constants: bool,
};

const ResolvedDispatch = struct {
    pipeline: Pipeline,
    set: vk.Handle,
};

const DescriptorCache = struct {
    pools: std.ArrayList(vk.Handle) = .empty,
    pool_index: usize = 0,
    pool_used: u32 = 0,
    sets: std.AutoHashMapUnmanaged(DescriptorKey, BoundDescriptors) = .empty,
};

const PreparedBatch = struct {
    command: vk.Dispatch = null,
    pools: std.ArrayList(vk.Handle) = .empty,
    // Buffer and kernel IDs come from the same monotonically increasing space.
    resources: std.AutoHashMapUnmanaged(u64, void) = .empty,

    fn deinit(self: *PreparedBatch, state: *State) void {
        if (self.command != null) state.api.vkFreeCommandBuffers(state.logical, state.command_pool, 1, &self.command);
        state.destroyDescriptorPools(&self.pools);
        self.resources.deinit(state.allocator);
    }
};

const State = struct {
    allocator: std.mem.Allocator,
    clock: pal.Clock,
    library: Library,
    instance: vk.Dispatch = null,
    instance_api: vk.Instance = undefined,
    logical: vk.Dispatch = null,
    api: vk.Device = undefined,
    queue: vk.Dispatch = null,
    selected: Candidate = undefined,
    supports_fp16: bool = false,
    supports_bf16: bool = false,
    supports_int_dot4: bool = false,
    supports_local_size_id: bool = false,
    spirv_version: u32 = undefined,
    max_buffer_size: u64 = undefined,
    compute_units: u32 = 0,
    unified_memory: bool = false,
    limits: vk.Limits = undefined,
    cached_caps: ?caps.DeviceCaps = null,
    set_layout: vk.Handle = vk.nil,
    pipeline_layout: vk.Handle = vk.nil,
    command_pool: vk.Handle = vk.nil,
    command: vk.Dispatch = null,
    fence: vk.Handle = vk.nil,
    timestamps: vk.Handle = vk.nil,
    transient_descriptors: DescriptorCache = .{},
    descriptors_dirty: bool = false,
    resolved: std.ArrayList(ResolvedDispatch) = .empty,
    // null means a referenced resource was destroyed before the graph.
    graphs: std.AutoHashMapUnmanaged(hal.GraphId, ?PreparedBatch) = .empty,
    buffers: std.AutoHashMapUnmanaged(hal.BufferId, Buffer) = .empty,
    pipelines: std.AutoHashMapUnmanaged(hal.KernelId, Pipeline) = .empty,
    staging: ?Buffer = null,
    next_id: u64 = 1,
    pending: bool = false,
    broken: bool = false,

    fn device(self: *State) hal.Device {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn open(allocator: std.mem.Allocator, clock: pal.Clock, library: Library, get_proc: vk.GetInstanceProcAddr) !*State {
        const self = allocator.create(State) catch |err| {
            var owned_lib = library;
            owned_lib.close();
            return err;
        };
        self.* = .{ .allocator = allocator, .clock = clock, .library = library };
        errdefer self.close();

        const global = load(vk.Global, get_proc, null) catch return error.BackendUnavailable;
        var version: u32 = 0;
        try check(global.vkEnumerateInstanceVersion(&version));
        if (version < vk.api_1_1) return error.BackendUnavailable;
        const api_version = @min(version, vk.api_1_3);
        const instance_exts = try enumerate(allocator, vk.Extension, global.vkEnumerateInstanceExtensionProperties, .{@as(?[*:0]const u8, null)});
        defer allocator.free(instance_exts);
        var names: [1][*:0]const u8 = undefined;
        const app: vk.ApplicationInfo = .{ .name = "zord HAL", .api_version = api_version };
        const portable = hasExtension(instance_exts, "VK_KHR_portability_enumeration");
        if (portable) names[0] = "VK_KHR_portability_enumeration";
        // VK_EXT_metal_objects is a *device* extension, but this opt-in to
        // exporting its MTLDevice goes on the instance create chain.
        const metal_export: vk.ExportMetalObjectCreateInfo = .{};
        const create: vk.InstanceCreateInfo = .{
            .next = if (builtin.os.tag == .macos) &metal_export else null,
            .flags = @intFromBool(portable), // ENUMERATE_PORTABILITY_BIT_KHR
            .app = &app,
            .extension_count = @intFromBool(portable),
            .extensions = if (portable) &names else null,
        };
        var instance: vk.Dispatch = null;
        const result = global.vkCreateInstance(&create, null, &instance);
        if (result == vk.incompatible_driver) return error.BackendUnavailable;
        try check(result);
        self.instance_api = load(vk.Instance, get_proc, instance) catch |err| {
            if (get_proc(instance, "vkDestroyInstance")) |proc| {
                const destroy: @FieldType(vk.Instance, "vkDestroyInstance") = @ptrCast(proc);
                destroy(instance, null);
            }
            return err;
        };
        self.instance = instance;

        const physical = try enumerate(allocator, vk.Dispatch, self.instance_api.vkEnumeratePhysicalDevices, .{instance});
        defer allocator.free(physical);
        var candidates: std.ArrayList(Candidate) = .empty;
        defer candidates.deinit(allocator);
        for (physical, 0..) |handle, i| {
            if (try Candidate.probe(allocator, &self.instance_api, handle, @intCast(i))) |candidate|
                try candidates.append(allocator, candidate);
        }
        std.mem.sort(Candidate, candidates.items, {}, Candidate.better);
        var failure: anyerror = error.BackendUnavailable;
        for (candidates.items) |candidate| {
            self.openPhysical(candidate, api_version) catch |err| {
                if (err == error.OutOfMemory) return err;
                failure = err;
                continue;
            };
            try self.setup();
            return self;
        }
        return failure;
    }

    fn openPhysical(self: *State, candidate: Candidate, instance_version: u32) !void {
        const pd = candidate.handle;
        const api = &self.instance_api;
        const available = try enumerate(self.allocator, vk.Extension, api.vkEnumerateDeviceExtensionProperties, .{ pd, @as(?[*:0]const u8, null) });
        defer self.allocator.free(available);
        const version = @min(instance_version, candidate.properties.api_version);

        const float_ext = "VK_KHR_shader_float16_int8";
        const maintenance_ext = "VK_KHR_maintenance4";
        const dots_ext = "VK_KHR_shader_integer_dot_product";
        const bf_ext = "VK_KHR_shader_bfloat16";
        const metal_ext = "VK_EXT_metal_objects";
        const portability_ext = "VK_KHR_portability_subset";
        const has_float = version >= vk.api_1_2 or hasExtension(available, float_ext);
        const has_maintenance = version >= vk.api_1_3 or hasExtension(available, maintenance_ext);
        const has_dots = version >= vk.api_1_3 or hasExtension(available, dots_ext);
        const has_bf16 = hasExtension(available, bf_ext);
        const has_metal = builtin.os.tag == .macos and hasExtension(available, metal_ext);

        var storage16: vk.Storage16Features = .{};
        var float16: vk.Float16Features = .{};
        var maintenance: vk.Maintenance4Features = .{};
        var dots: vk.IntegerDotFeatures = .{};
        var bf16: vk.Bfloat16Features = .{};
        var features: vk.Features2 = .{};
        chain(&features.next, &storage16);
        if (has_float) chain(&features.next, &float16);
        if (has_maintenance) chain(&features.next, &maintenance);
        if (has_dots) chain(&features.next, &dots);
        if (has_bf16) chain(&features.next, &bf16);
        api.vkGetPhysicalDeviceFeatures2(pd, &features);
        // Cooperative matrices are not part of this HAL's shader feature set.
        bf16.cooperative_matrix = 0;
        var name_storage: [6][*:0]const u8 = undefined;
        var names: std.ArrayList([*:0]const u8) = .initBuffer(&name_storage);
        if (hasExtension(available, portability_ext)) names.appendAssumeCapacity(portability_ext);
        if (has_metal) names.appendAssumeCapacity(metal_ext);
        if (has_bf16) names.appendAssumeCapacity(bf_ext);
        if (has_float and version < vk.api_1_2) names.appendAssumeCapacity(float_ext);
        if (has_maintenance and version < vk.api_1_3) names.appendAssumeCapacity(maintenance_ext);
        if (has_dots and version < vk.api_1_3) names.appendAssumeCapacity(dots_ext);
        const priority: f32 = 1;
        const queue: vk.DeviceQueueCreateInfo = .{ .family = candidate.family, .count = 1, .priorities = &priority };
        const create: vk.DeviceCreateInfo = .{
            .next = &features,
            .queue_count = 1,
            .queues = &queue,
            .extension_count = @intCast(names.items.len),
            .extensions = names.items.ptr,
        };

        var logical: vk.Dispatch = null;
        try check(api.vkCreateDevice(pd, &create, null, &logical));
        self.api = load(vk.Device, api.vkGetDeviceProcAddr, logical) catch |err| {
            if (api.vkGetDeviceProcAddr(logical, "vkDestroyDevice")) |proc| {
                const destroy: @FieldType(vk.Device, "vkDestroyDevice") = @ptrCast(proc);
                destroy(logical, null);
            }
            return err;
        };
        self.logical = logical;
        self.selected = candidate;
        self.limits = candidate.properties.limits;
        self.api.vkGetDeviceQueue(logical, candidate.family, 0, &self.queue);
        self.supports_fp16 = float16.float16 != 0;
        self.supports_bf16 = bf16.bfloat16_type != 0;
        self.supports_local_size_id = maintenance.maintenance4 != 0;
        self.spirv_version = if (version >= vk.api_1_3) 0x00010600 else if (version >= vk.api_1_2) 0x00010500 else 0x00010300;

        var nv: vk.NvidiaCoreProperties = .{};
        var amd: vk.AmdCoreProperties = .{};
        var amd2: vk.AmdCoreProperties2 = .{};
        var arm: vk.ArmCoreProperties = .{};
        var dot_props: vk.IntegerDotProperties = .{};
        var maintenance_props: vk.Maintenance4Properties = .{};
        var props: vk.Properties2 = .{};
        if (hasExtension(available, "VK_NV_shader_sm_builtins")) chain(&props.next, &nv);
        if (hasExtension(available, "VK_AMD_shader_core_properties")) chain(&props.next, &amd);
        if (hasExtension(available, "VK_AMD_shader_core_properties2")) chain(&props.next, &amd2);
        if (hasExtension(available, "VK_ARM_shader_core_builtins")) chain(&props.next, &arm);
        if (has_dots) chain(&props.next, &dot_props);
        if (has_maintenance) chain(&props.next, &maintenance_props);
        api.vkGetPhysicalDeviceProperties2(pd, &props);
        // Pre-maintenance4 implementations don't report a max buffer size.
        // Use the advertised storage-buffer range as a conservative cap there.
        self.max_buffer_size = if (maintenance_props.max_buffer_size != 0) maintenance_props.max_buffer_size else self.limits.max_storage_range;
        self.supports_int_dot4 = dots.integer_dot != 0 and
            (dot_props.accelerated[3] != 0 or dot_props.accelerated[4] != 0 or dot_props.accelerated[5] != 0);
        self.compute_units = if (amd2.active_cu != 0) amd2.active_cu else if (nv.sm_count != 0) nv.sm_count else if (arm.shader_core_count != 0) arm.shader_core_count else amd.engine_count *| amd.arrays_per_engine *| amd.cu_per_array;
        self.unified_memory = candidate.properties.device_type == vk.device_integrated or candidate.properties.device_type == vk.device_cpu;
        if (has_metal) {
            if (api.vkGetDeviceProcAddr(logical, "vkExportMetalObjectsEXT")) |proc| {
                const export_objects: vk.ExportMetalObjects = @ptrCast(proc);
                var metal: vk.ExportMetalDeviceInfo = .{};
                var info: vk.ExportMetalObjectsInfo = .{ .next = &metal };
                export_objects(logical, &info);
                if (metal.device) |mtl| {
                    const metal_caps = Apple.query(mtl);
                    if (metal_caps.compute_units != 0) self.compute_units = metal_caps.compute_units;
                    if (metal_caps.unified_memory) |uma| self.unified_memory = uma;
                }
            }
        }
    }

    fn storageBindingCount(self: *const State) u32 {
        return @min(binding_count, self.limits.max_per_stage_storage_buffers, self.limits.max_set_storage_buffers, self.limits.max_per_stage_resources);
    }

    fn setup(self: *State) !void {
        const api = &self.api;
        const logical = self.logical;
        var bindings: [binding_count]vk.DescriptorSetLayoutBinding = undefined;
        for (&bindings, 0..) |*binding, i| binding.* = .{ .binding = @intCast(i) };
        const set_info: vk.DescriptorSetLayoutCreateInfo = .{ .binding_count = self.storageBindingCount(), .bindings = &bindings };
        try check(api.vkCreateDescriptorSetLayout(logical, &set_info, null, &self.set_layout));
        const range: vk.PushConstantRange = .{ .stage_flags = vk.compute_shader, .offset = 0, .size = push_bytes };
        const layout_info: vk.PipelineLayoutCreateInfo = .{
            .set_count = 1,
            .sets = &self.set_layout,
            .range_count = 1,
            .ranges = &range,
        };
        try check(api.vkCreatePipelineLayout(logical, &layout_info, null, &self.pipeline_layout));

        const pool_info: vk.CommandPoolCreateInfo = .{ .flags = 2, .family = self.selected.family }; // RESET_COMMAND_BUFFER_BIT
        try check(api.vkCreateCommandPool(logical, &pool_info, null, &self.command_pool));
        const command_info: vk.CommandBufferAllocateInfo = .{ .pool = self.command_pool, .count = 1 };
        try check(api.vkAllocateCommandBuffers(logical, &command_info, &self.command));
        try check(api.vkCreateFence(logical, &.{}, null, &self.fence));
        const period = self.limits.timestamp_period;
        if (self.selected.timestamp_bits > 0 and self.selected.timestamp_bits <= 64 and period > 0 and std.math.isFinite(period)) {
            const info: vk.QueryPoolCreateInfo = .{ .count = 2 };
            try check(api.vkCreateQueryPool(logical, &info, null, &self.timestamps));
        }
    }

    fn close(self: *State) void {
        const a = self.allocator;
        const api = &self.api;
        const logical = self.logical;
        if (logical != null) {
            if (self.pending) {
                const result = api.vkDeviceWaitIdle(logical);
                if (result != 0 and result != vk.device_lost) {
                    // The void deinit contract cannot report a retryable wait
                    // failure. Leave the ownership unit alive rather than free
                    // a possibly in-flight buffer or unload its driver.
                    std.log.err("Vulkan teardown could not establish queue idle (VkResult {d}); preserving in-flight resources", .{result});
                    return;
                }
            }
            // Release command/descriptor references before destroying resources.
            var graphs = self.graphs.valueIterator();
            while (graphs.next()) |entry| if (entry.*) |*graph| graph.deinit(self);
            if (self.command_pool != vk.nil) api.vkDestroyCommandPool(logical, self.command_pool, null);
            if (self.fence != vk.nil) api.vkDestroyFence(logical, self.fence, null);
            if (self.timestamps != vk.nil) api.vkDestroyQueryPool(logical, self.timestamps, null);
            self.destroyDescriptorPools(&self.transient_descriptors.pools);
            var pipelines = self.pipelines.valueIterator();
            while (pipelines.next()) |pipeline| api.vkDestroyPipeline(logical, pipeline.handle, null);
            if (self.pipeline_layout != vk.nil) api.vkDestroyPipelineLayout(logical, self.pipeline_layout, null);
            if (self.set_layout != vk.nil) api.vkDestroyDescriptorSetLayout(logical, self.set_layout, null);
            var buffers = self.buffers.valueIterator();
            while (buffers.next()) |buffer| self.destroyBuffer(buffer.*);
            if (self.staging) |buffer| self.destroyBuffer(buffer);
            api.vkDestroyDevice(logical, null);
        }
        self.graphs.deinit(a);
        self.resolved.deinit(a);
        self.transient_descriptors.sets.deinit(a);
        self.buffers.deinit(a);
        self.pipelines.deinit(a);
        if (self.instance != null) self.instance_api.vkDestroyInstance(self.instance, null);
        self.library.close();
        a.destroy(self);
    }

    fn checkRun(self: *State, result: i32) !void {
        check(result) catch |err| {
            if (err == error.DeviceLost) self.broken = true;
            return err;
        };
    }

    fn usable(self: *const State) !void {
        if (self.broken) return error.DeviceLost;
    }

    fn newId(self: *State) !u64 {
        const id = self.next_id;
        self.next_id = std.math.add(u64, id, 1) catch return error.HandleSpaceExhausted;
        return id;
    }

    fn destroyBuffer(self: *State, buffer: Buffer) void {
        if (buffer.mapped != null) self.api.vkUnmapMemory(self.logical, buffer.memory);
        self.api.vkDestroyBuffer(self.logical, buffer.handle, null);
        self.api.vkFreeMemory(self.logical, buffer.memory, null);
    }

    fn makeBuffer(self: *State, bytes: u64, usage_flags: u32, placement: Placement) !Buffer {
        if (bytes > self.max_buffer_size) return error.InvalidBufferSize;
        const live_allocations = @as(u64, self.buffers.count()) + @intFromBool(self.staging != null);
        if (live_allocations >= self.limits.max_memory_allocations) return error.VulkanAllocationLimit;
        const create: vk.BufferCreateInfo = .{ .size = bytes, .usage = usage_flags };
        var handle: vk.Handle = vk.nil;
        try self.checkRun(self.api.vkCreateBuffer(self.logical, &create, null, &handle));
        errdefer self.api.vkDestroyBuffer(self.logical, handle, null);

        const request: vk.BufferMemoryRequirementsInfo = .{ .buffer = handle };
        var dedicated: vk.MemoryDedicatedRequirements = .{};
        var requirements: vk.MemoryRequirements2 = .{ .next = &dedicated };
        self.api.vkGetBufferMemoryRequirements2(self.logical, &request, &requirements);
        const req = requirements.requirements;
        var choices = req.type_bits;
        var failure: anyerror = error.NoVulkanMemoryType;
        while (choices != 0) {
            var best: ?u32 = null;
            var best_score: u8 = 0;
            for (self.selected.memory.types[0..self.selected.memory.type_count], 0..) |mt, i| {
                if (choices & (@as(u32, 1) << @as(u5, @intCast(i))) == 0 or !isUsable(mt.flags)) continue;
                const score = placement.score(mt.flags) orelse continue;
                if (best == null or score > best_score) {
                    best = @intCast(i);
                    best_score = score;
                }
            }
            const index = best orelse break;
            choices &= ~(@as(u32, 1) << @as(u5, @intCast(index)));
            // Allocation/bind ordering lets a failed candidate be freed safely
            // and retried (e.g. a full host-visible BAR heap).
            const allocation = self.allocateForBuffer(handle, req.size, index, dedicated.required != 0 or dedicated.preferred != 0) catch |err| {
                if (self.broken) return err;
                failure = err;
                continue;
            };
            errdefer {
                if (allocation.mapped != null) self.api.vkUnmapMemory(self.logical, allocation.memory);
                self.api.vkFreeMemory(self.logical, allocation.memory, null);
            }
            try self.checkRun(self.api.vkBindBufferMemory(self.logical, handle, allocation.memory, 0));
            return .{
                .handle = handle,
                .memory = allocation.memory,
                .mapped = allocation.mapped,
                .coherent = allocation.coherent,
                .bytes = bytes,
                .allocation_bytes = req.size,
            };
        }
        return failure;
    }

    const Allocation = struct { memory: vk.Handle, mapped: ?[*]u8, coherent: bool };

    fn allocateForBuffer(self: *State, handle: vk.Handle, bytes: u64, index: u32, dedicated: bool) !Allocation {
        const dedicate: vk.MemoryDedicatedAllocateInfo = .{ .buffer = handle };
        const create: vk.MemoryAllocateInfo = .{ .next = if (dedicated) &dedicate else null, .size = bytes, .memory_type = index };
        var memory: vk.Handle = vk.nil;
        try self.checkRun(self.api.vkAllocateMemory(self.logical, &create, null, &memory));
        errdefer self.api.vkFreeMemory(self.logical, memory, null);
        const flags = self.selected.memory.types[index].flags;
        var ptr: ?*anyopaque = null;
        if (flags & vk.host_visible != 0) {
            try self.checkRun(self.api.vkMapMemory(self.logical, memory, 0, whole_size, 0, &ptr));
        }
        return .{ .memory = memory, .mapped = @ptrCast(ptr), .coherent = flags & vk.host_coherent != 0 };
    }

    fn mapRange(self: *const State, buffer: Buffer, offset: u64, len: u64) vk.MappedMemoryRange {
        const atom = self.limits.noncoherent_atom_size;
        const start = offset - offset % atom;
        const end = offset + len;
        const rounded = end +| ((atom - end % atom) % atom);
        return .{ .memory = buffer.memory, .offset = start, .size = if (rounded >= buffer.allocation_bytes) whole_size else rounded - start };
    }

    fn mappedUpload(self: *State, buffer: Buffer, offset: u64, src: []const u8) !void {
        const range = if (!buffer.coherent) self.mapRange(buffer, offset, src.len) else undefined;
        // Invalidating the affected atoms first preserves neighboring bytes
        // written by the device when this is a partial host overwrite.
        if (!buffer.coherent) try self.checkRun(self.api.vkInvalidateMappedMemoryRanges(self.logical, 1, &range));
        @memcpy(buffer.mapped.?[@intCast(offset)..][0..src.len], src);
        if (!buffer.coherent) try self.checkRun(self.api.vkFlushMappedMemoryRanges(self.logical, 1, &range));
    }

    fn mappedDownload(self: *State, buffer: Buffer, offset: u64, dst: []u8) !void {
        if (!buffer.coherent) {
            const range = self.mapRange(buffer, offset, dst.len);
            try self.checkRun(self.api.vkInvalidateMappedMemoryRanges(self.logical, 1, &range));
        }
        @memcpy(dst, buffer.mapped.?[@intCast(offset)..][0..dst.len]);
    }

    fn stagingBuffer(self: *State, bytes: u64) !Buffer {
        if (self.staging) |buffer| {
            if (buffer.bytes >= bytes) return buffer;
            self.destroyBuffer(buffer);
            self.staging = null;
        }
        const buffer = try self.makeBuffer(bytes, vk.transfer_usage, .readback);
        self.staging = buffer;
        return buffer;
    }

    fn begin(self: *State) !void {
        try self.checkRun(self.api.vkResetCommandBuffer(self.command, 0));
        const info: vk.CommandBufferBeginInfo = .{ .flags = 1 }; // ONE_TIME_SUBMIT_BIT
        try self.checkRun(self.api.vkBeginCommandBuffer(self.command, &info));
    }

    fn submit(self: *State, command: vk.Dispatch) !void {
        try self.checkRun(self.api.vkResetFences(self.logical, 1, &self.fence));
        const request: vk.SubmitInfo = .{ .command_count = 1, .commands = &command };
        try self.checkRun(self.api.vkQueueSubmit(self.queue, 1, &request, self.fence));
        self.pending = true;
        self.checkRun(self.api.vkWaitForFences(self.logical, 1, &self.fence, 1, whole_size)) catch |err| {
            // A failed wait does not transfer resource ownership back to us.
            self.broken = true;
            return err;
        };
        self.pending = false;
    }

    fn barrier(self: *const State, command: vk.Dispatch, src_stage: u32, dst_stage: u32, src_access: u32, dst_access: u32) void {
        const memory: vk.MemoryBarrier = .{ .src = src_access, .dst = dst_access };
        self.api.vkCmdPipelineBarrier(command, src_stage, dst_stage, 0, 1, &memory, 0, null, 0, null);
    }

    fn copy(self: *State, src: vk.Handle, src_offset: u64, dst: vk.Handle, dst_offset: u64, bytes: u64, to_device: bool) !void {
        try self.begin();
        const command = self.command;
        // Also orders earlier queue work when a transfer follows a batch.
        self.barrier(command, vk.compute_stage | vk.transfer_stage, vk.transfer_stage, vk.shader_write | vk.transfer_write, if (to_device) vk.transfer_write else vk.transfer_read);
        const region: vk.BufferCopy = .{ .src_offset = src_offset, .dst_offset = dst_offset, .size = bytes };
        self.api.vkCmdCopyBuffer(command, src, dst, 1, &region);
        if (to_device) {
            self.barrier(command, vk.transfer_stage, vk.compute_stage, vk.transfer_write, vk.shader_read | vk.shader_write);
        } else {
            self.barrier(command, vk.transfer_stage, vk.host_stage, vk.transfer_write, vk.host_read);
        }
        try self.checkRun(self.api.vkEndCommandBuffer(command));
        try self.submit(command);
    }

    fn destroyDescriptorPools(self: *State, pools: *std.ArrayList(vk.Handle)) void {
        for (pools.items) |pool| self.api.vkDestroyDescriptorPool(self.logical, pool, null);
        pools.deinit(self.allocator);
    }

    fn invalidateGraphs(self: *State, resource: u64) void {
        if (self.graphs.count() == 0) return;
        var graphs = self.graphs.valueIterator();
        while (graphs.next()) |entry| {
            if (entry.*) |*graph| {
                if (!graph.resources.contains(resource)) continue;
                graph.deinit(self);
                entry.* = null;
            }
        }
    }

    fn resetDescriptors(self: *State) !void {
        const cache = &self.transient_descriptors;
        if (!self.descriptors_dirty and cache.sets.count() < max_cached_sets) return;
        // No command is pending. Only recycle the transient sets; executable
        // prepared command buffers may still reference their own sets.
        cache.sets.clearRetainingCapacity();
        cache.pool_index = 0;
        cache.pool_used = 0;
        self.descriptors_dirty = true; // also safe if a reset fails mid-loop
        while (cache.pools.items.len > max_cached_sets / sets_per_pool) {
            self.api.vkDestroyDescriptorPool(self.logical, cache.pools.pop().?, null);
        }
        for (cache.pools.items) |pool| try self.checkRun(self.api.vkResetDescriptorPool(self.logical, pool, 0));
        self.descriptors_dirty = false;
    }

    fn descriptorsFor(self: *State, cache: *DescriptorCache, dispatch: hal.DispatchDesc) !BoundDescriptors {
        if (dispatch.buffers.len > self.storageBindingCount()) return error.TooManyBufferBindings;
        if (dispatch.offsets.len != 0 and dispatch.offsets.len != dispatch.buffers.len) return error.InvalidOffsets;
        if (dispatch.buffers.len == 0) return .{};
        var key: DescriptorKey = .{};
        @memcpy(key.ids[0..dispatch.buffers.len], dispatch.buffers);
        @memcpy(key.offsets[0..dispatch.offsets.len], dispatch.offsets);
        if (cache.sets.get(key)) |set| return set;

        var infos: [binding_count]vk.DescriptorBufferInfo = undefined;
        var mapped = false;
        for (dispatch.buffers, 0..) |id, i| {
            const buffer = self.buffers.get(id) orelse return error.InvalidBuffer;
            mapped = mapped or buffer.mapped != null;
            const offset = key.offsets[i];
            if (offset >= buffer.bytes) return error.OffsetOutOfBounds;
            if (offset % self.limits.storage_offset_alignment != 0) return error.UnalignedStorageBufferOffset;
            const range = buffer.bytes - offset;
            if (range > self.limits.max_storage_range) return error.StorageBufferRangeTooLarge;
            infos[i] = .{ .buffer = buffer.handle, .offset = offset, .range = range };
        }
        try cache.sets.ensureUnusedCapacity(self.allocator, 1);
        if (cache.pool_used == sets_per_pool) {
            cache.pool_index += 1;
            cache.pool_used = 0;
        }
        if (cache.pool_index == cache.pools.items.len) {
            try cache.pools.ensureUnusedCapacity(self.allocator, 1);
            const size: vk.DescriptorPoolSize = .{ .count = self.storageBindingCount() * sets_per_pool };
            const create: vk.DescriptorPoolCreateInfo = .{ .max_sets = sets_per_pool, .size_count = 1, .sizes = &size };
            var pool: vk.Handle = vk.nil;
            try self.checkRun(self.api.vkCreateDescriptorPool(self.logical, &create, null, &pool));
            cache.pools.appendAssumeCapacity(pool);
        }
        const request: vk.DescriptorSetAllocateInfo = .{ .pool = cache.pools.items[cache.pool_index], .count = 1, .layouts = &self.set_layout };
        var set: vk.Handle = vk.nil;
        try self.checkRun(self.api.vkAllocateDescriptorSets(self.logical, &request, &set));
        cache.pool_used += 1;
        var writes: [binding_count]vk.WriteDescriptorSet = undefined;
        for (writes[0..dispatch.buffers.len], 0..) |*write, i| {
            write.* = .{ .set = set, .binding = @intCast(i), .buffers = &infos[i] };
        }
        // Unwritten bindings are valid only if the shader does not use them.
        self.api.vkUpdateDescriptorSets(self.logical, @intCast(dispatch.buffers.len), &writes, 0, null);
        const bound: BoundDescriptors = .{ .set = set, .mapped = mapped };
        cache.sets.putAssumeCapacityNoClobber(key, bound);
        return bound;
    }
};

fn chain(next: *?*anyopaque, node: anytype) void {
    node.next = next.*;
    next.* = node;
}

const Placement = enum {
    local,
    shared,
    readback,

    fn score(self: Placement, flags: u32) ?u8 {
        const visible = flags & vk.host_visible != 0;
        const local = flags & vk.device_local != 0;
        const coherent: u8 = @intFromBool(flags & vk.host_coherent != 0);
        const cached: u8 = @intFromBool(flags & vk.host_cached != 0);
        return switch (self) {
            .local => if (local and visible) 12 + coherent * 2 + cached else if (local) 8 else if (visible) 4 + coherent * 2 + cached else null,
            .shared => if (visible) coherent * 4 + @as(u8, @intFromBool(local)) * 2 + cached else null,
            .readback => if (visible) cached * 4 + coherent * 2 + @as(u8, @intFromBool(local)) else null,
        };
    }
};

fn stateOf(ctx: *anyopaque) *State {
    return @ptrCast(@alignCast(ctx));
}

fn kind(_: *anyopaque) caps.BackendKind {
    return .vulkan;
}

fn queried(value: anytype) caps.Tracked(@TypeOf(value)) {
    return .init(value, .queried);
}

fn queryCaps(ctx: *anyopaque) !caps.DeviceCaps {
    const self = stateOf(ctx);
    try self.usable();
    if (self.cached_caps) |cached| return cached;
    // DeviceCaps has no Unknown provenance/nullable CU count. Don't report a
    // guessed count on implementations that expose no applicable query.
    if (self.compute_units == 0) return error.ComputeUnitCountUnavailable;
    const selected = &self.selected;
    const properties = &selected.properties;
    const subgroup = selected.subgroup;
    const subgroup_ops = vk.subgroup_basic | vk.subgroup_arithmetic;
    var bytes: u64 = 0;
    for (selected.memory.heaps[0..selected.memory.heap_count]) |heap| {
        if (heap.flags & vk.device_local != 0) bytes +|= heap.size;
    }
    const roof = try probes.measure(self.device(), .{
        .block_threads = @min(self.limits.max_workgroup_invocations, self.limits.max_workgroup_size[0]),
        .supports_fp16 = self.supports_fp16,
        .shared_mem_bytes = self.limits.max_shared_memory,
    });
    const result: caps.DeviceCaps = .{
        .fingerprint = .{
            .backend = .vulkan,
            .device_index = selected.index,
            .arch_hash = std.hash.Wyhash.hash((@as(u64, properties.vendor_id) << 32) | properties.device_id, std.mem.sliceTo(&properties.name, 0)),
            .driver_hash = (@as(u64, properties.api_version) << 32) | properties.driver_version,
            .compiler_hash = std.hash.Wyhash.hash(0, &properties.pipeline_cache_uuid),
        },
        .compute_units = queried(self.compute_units),
        .warp_size = queried(subgroup.size),
        .max_workgroup_threads = queried(self.limits.max_workgroup_invocations),
        .shared_mem_bytes = queried(self.limits.max_shared_memory),
        .vram_bytes = queried(bytes),
        .unified_memory = queried(self.unified_memory),
        .supports_fp16 = queried(self.supports_fp16),
        .supports_bf16 = queried(self.supports_bf16),
        .supports_int_dot4 = queried(self.supports_int_dot4),
        // The v2 Vulkan feature/interop set exposes neither hardware FP8/FP4
        // instructions nor external-memory import/export through this HAL.
        .supports_hw_fp8 = queried(false),
        .supports_hw_fp4 = queried(false),
        .supports_subgroups = queried(subgroup.stages & vk.compute_shader != 0 and subgroup.operations & subgroup_ops == subgroup_ops),
        .supports_external_mem_p2p = queried(false),
        .storage_buffer_bindings = queried(self.storageBindingCount()),
        .dram_bw_gbs = roof.dram_bw_gbs,
        .l2_bw_gbs = roof.l2_bw_gbs,
        .shared_bw_gbs = roof.shared_bw_gbs,
        .launch_overhead_us = roof.launch_overhead_us,
        .graph_launch_overhead_us = roof.graph_launch_overhead_us,
        .fp16_tflops = roof.fp16_tflops,
    };
    self.cached_caps = result;
    return result;
}

fn cooperativeCaps(ctx: *anyopaque) !caps.CooperativeCaps {
    const self = stateOf(ctx);
    try self.usable();
    const sg = self.selected.subgroup;
    const required = vk.subgroup_basic | vk.subgroup_shuffle;
    return .{ .has_shuffle32 = queried(sg.size == 32 and sg.stages & vk.compute_shader != 0 and sg.operations & required == required) };
}

fn storageLimit(ctx: *anyopaque) u64 {
    const self: *const State = @ptrCast(@alignCast(ctx));
    return @min(self.max_buffer_size, self.limits.max_storage_range);
}

fn allocBuffer(ctx: *anyopaque, bytes: u64, usage: hal.MemoryUsage) !hal.BufferId {
    const self = stateOf(ctx);
    try self.usable();
    if (bytes == 0 or bytes > std.math.maxInt(usize)) return error.InvalidBufferSize;
    const placement: Placement = switch (usage) {
        .device_local => .local,
        .host_shared, .staging_upload => .shared,
        .staging_readback => .readback,
        .external_p2p => return error.UnsupportedMemoryUsage,
    };
    try self.buffers.ensureUnusedCapacity(self.allocator, 1);
    const id = try self.newId();
    const buffer = try self.makeBuffer(bytes, vk.storage_usage | vk.transfer_usage, placement);
    self.buffers.putAssumeCapacityNoClobber(id, buffer);
    return id;
}

fn freeBuffer(ctx: *anyopaque, id: hal.BufferId) void {
    const self = stateOf(ctx);
    if (self.pending) return;
    const buffer = self.buffers.fetchRemove(id) orelse return;
    self.invalidateGraphs(id);
    self.descriptors_dirty = true;
    self.destroyBuffer(buffer.value);
}

fn checkedBuffer(self: *State, id: hal.BufferId, offset: u64, bytes: usize) !Buffer {
    try self.usable();
    const buffer = self.buffers.get(id) orelse return error.InvalidBuffer;
    if (offset > buffer.bytes or bytes > buffer.bytes - offset) return error.OffsetOutOfBounds;
    return buffer;
}

fn upload(ctx: *anyopaque, id: hal.BufferId, offset: u64, src: []const u8) !void {
    const self = stateOf(ctx);
    const buffer = try checkedBuffer(self, id, offset, src.len);
    if (src.len == 0) return;
    if (buffer.mapped != null) return self.mappedUpload(buffer, offset, src);
    const staging = try self.stagingBuffer(src.len);
    try self.mappedUpload(staging, 0, src);
    try self.copy(staging.handle, 0, buffer.handle, offset, src.len, true);
}

fn download(ctx: *anyopaque, id: hal.BufferId, offset: u64, dst: []u8) !void {
    const self = stateOf(ctx);
    const buffer = try checkedBuffer(self, id, offset, dst.len);
    if (dst.len == 0) return;
    if (buffer.mapped != null) return self.mappedDownload(buffer, offset, dst);
    const staging = try self.stagingBuffer(dst.len);
    try self.copy(buffer.handle, offset, staging.handle, 0, dst.len, false);
    try self.mappedDownload(staging, 0, dst);
}

fn spirvNameMatches(encoded: []const u32, name: []const u8) bool {
    var i: usize = 0;
    for (encoded) |word| {
        inline for (0..4) |byte| {
            // SPIR-V literals pack characters low byte first, independently
            // of the host byte order used to represent a u32 word.
            const c: u8 = @truncate(word >> (8 * byte));
            if (c == 0) return i == name.len;
            if (i == name.len or c != name[i]) return false;
            i += 1;
        }
    }
    return false;
}

/// Validate the module header and selected entry. Returns whether the module
/// declares a push-constant variable (conservative for multi-entry modules).
fn spirvUsesPushConstants(words: []const u32, entry: []const u8, max_version: u32, local_size_id: bool) !bool {
    if (words.len < 5 or words[0] != 0x07230203 or words[3] == 0 or words[4] != 0) return error.InvalidSpirv;
    if (words[1] < 0x00010000 or words[1] & 0xff0000ff != 0) return error.InvalidSpirv;
    if (words[1] > max_version) return error.UnsupportedSpirvVersion;
    var has_entry = false;
    var uses_push_constants = false;
    var i: usize = 5;
    while (i < words.len) {
        const n = words[i] >> 16;
        if (n == 0 or n > words.len - i) return error.InvalidSpirv;
        switch (words[i] & 0xffff) {
            15 => { // OpEntryPoint: require the named GLCompute (5) entry.
                if (n < 4) return error.InvalidSpirv;
                if (words[i + 1] == 5 and spirvNameMatches(words[i + 3 .. i + n], entry)) has_entry = true;
            },
            59 => { // OpVariable: result type, result id, storage class.
                if (n < 4) return error.InvalidSpirv;
                if (words[i + 3] == 9) uses_push_constants = true; // PushConstant
            },
            331 => { // OpExecutionModeId: LocalSizeId (38) requires maintenance4.
                if (n < 3) return error.InvalidSpirv;
                if (words[i + 2] == 38 and !local_size_id) return error.UnsupportedLocalSizeId;
            },
            else => {},
        }
        i += n;
    }
    if (!has_entry) return error.InvalidKernelEntry;
    return uses_push_constants;
}

fn compileKernel(ctx: *anyopaque, source: hal.KernelSource) !hal.KernelId {
    const self = stateOf(ctx);
    try self.usable();
    const src = switch (source) {
        .spirv_words => |src| src,
        else => return error.UnsupportedKernelSource,
    };
    if (src.entry.len == 0 or std.mem.indexOfScalar(u8, src.entry, 0) != null) return error.InvalidKernelEntry;
    const uses_push_constants = try spirvUsesPushConstants(src.words, src.entry, self.spirv_version, self.supports_local_size_id);
    const entry = try self.allocator.dupeSentinel(u8, src.entry, 0);
    defer self.allocator.free(entry);
    try self.pipelines.ensureUnusedCapacity(self.allocator, 1);
    const id = try self.newId();
    const module_info: vk.ShaderModuleCreateInfo = .{ .code_size = src.words.len * @sizeOf(u32), .code = src.words.ptr };
    var module: vk.Handle = vk.nil;
    try self.checkRun(self.api.vkCreateShaderModule(self.logical, &module_info, null, &module));
    defer self.api.vkDestroyShaderModule(self.logical, module, null);
    const create: vk.ComputePipelineCreateInfo = .{
        .stage = .{ .module = module, .name = entry.ptr },
        .layout = self.pipeline_layout,
    };
    var pipeline: vk.Handle = vk.nil;
    errdefer if (pipeline != vk.nil) self.api.vkDestroyPipeline(self.logical, pipeline, null);
    try self.checkRun(self.api.vkCreateComputePipelines(self.logical, vk.nil, 1, &create, null, &pipeline));
    self.pipelines.putAssumeCapacityNoClobber(id, .{ .handle = pipeline, .uses_push_constants = uses_push_constants });
    return id;
}

fn destroyKernel(ctx: *anyopaque, id: hal.KernelId) void {
    const self = stateOf(ctx);
    if (self.pending) return;
    const pipeline = self.pipelines.fetchRemove(id) orelse return;
    self.invalidateGraphs(id);
    self.api.vkDestroyPipeline(self.logical, pipeline.value.handle, null);
}

fn submitBatch(ctx: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.SubmitTiming {
    const self = stateOf(ctx);
    try self.usable();
    if (dispatches.len == 0) return .{};
    const start = self.clock.nowNs();
    try self.resetDescriptors();
    const needs_host_visibility = try resolveBatch(self, &self.transient_descriptors, dispatches);
    try self.begin();
    try recordBatch(self, self.command, dispatches, needs_host_visibility, false);
    return submitRecorded(self, self.command, start);
}

fn prepareBatch(ctx: *anyopaque, dispatches: []const hal.DispatchDesc) !hal.GraphId {
    const self = stateOf(ctx);
    try self.usable();
    try self.graphs.ensureUnusedCapacity(self.allocator, 1);
    const id = try self.newId();
    var graph: PreparedBatch = .{};
    errdefer graph.deinit(self);
    if (dispatches.len != 0) {
        var cache: DescriptorCache = .{};
        defer cache.sets.deinit(self.allocator);
        const needs_host_visibility = resolveBatch(self, &cache, dispatches) catch |err| {
            self.destroyDescriptorPools(&cache.pools);
            return err;
        };
        graph.pools = cache.pools;
        for (dispatches) |dispatch| {
            try graph.resources.put(self.allocator, dispatch.kernel, {});
            for (dispatch.buffers) |buffer| try graph.resources.put(self.allocator, buffer, {});
        }
        const allocate: vk.CommandBufferAllocateInfo = .{ .pool = self.command_pool, .count = 1 };
        try self.checkRun(self.api.vkAllocateCommandBuffers(self.logical, &allocate, &graph.command));
        // Recording consumes the borrowed dispatch metadata and push bytes.
        // Unlike the scratch command buffer, this one stays executable after
        // submission. The HAL is synchronous, so no SIMULTANEOUS_USE is needed.
        try self.checkRun(self.api.vkBeginCommandBuffer(graph.command, &.{}));
        try recordBatch(self, graph.command, dispatches, needs_host_visibility, true);
    }
    self.graphs.putAssumeCapacityNoClobber(id, graph);
    return id;
}

fn submitPrepared(ctx: *anyopaque, id: hal.GraphId) !hal.SubmitTiming {
    const self = stateOf(ctx);
    try self.usable();
    const entry = self.graphs.getPtr(id) orelse return error.InvalidGraph;
    const graph = if (entry.*) |*graph| graph else return error.InvalidGraph;
    if (graph.command == null) return .{}; // An empty batch, like submitBatch.
    return submitRecorded(self, graph.command, self.clock.nowNs());
}

fn destroyPrepared(ctx: *anyopaque, id: hal.GraphId) void {
    const self = stateOf(ctx);
    if (self.pending) return;
    var removed = self.graphs.fetchRemove(id) orelse return;
    if (removed.value) |*graph| graph.deinit(self);
}

fn resolveBatch(self: *State, cache: *DescriptorCache, dispatches: []const hal.DispatchDesc) !bool {
    try self.resolved.resize(self.allocator, dispatches.len);
    var needs_host_visibility = false;
    for (dispatches, self.resolved.items) |dispatch, *resolved| {
        const pipeline = self.pipelines.get(dispatch.kernel) orelse return error.InvalidKernel;
        if (dispatch.push_constants.len > push_bytes) return error.PushConstantsTooLarge;
        if (dispatch.launch.shared_mem_bytes != 0) return error.UnsupportedDynamicSharedMemory;
        for (dispatch.launch.grid, self.limits.max_workgroup_count) |count, limit| {
            if (count > limit) return error.DispatchGridTooLarge;
        }
        const bound = try self.descriptorsFor(cache, dispatch);
        needs_host_visibility = needs_host_visibility or bound.mapped;
        resolved.* = .{ .pipeline = pipeline, .set = bound.set };
    }
    return needs_host_visibility;
}

fn recordBatch(self: *State, command: vk.Dispatch, dispatches: []const hal.DispatchDesc, needs_host_visibility: bool, reusable: bool) !void {
    const api = &self.api;
    // The device runs only one batch at a time and consumes its timestamp
    // results before another submit can reset the shared queries.
    if (self.timestamps != vk.nil) {
        api.vkCmdResetQueryPool(command, self.timestamps, 0, 2);
        api.vkCmdWriteTimestamp(command, vk.top_stage, self.timestamps, 0);
    }
    var last_pipeline = vk.nil;
    var last_set = vk.nil;
    var last_push: ?[]const u8 = null;
    for (dispatches, self.resolved.items, 0..) |dispatch, resolved, i| {
        // A replay can consume preceding submissions' shader writes even
        // when there are no intra-batch dependencies before its first node.
        if (dispatch.barrier_before or (reusable and i == 0)) {
            self.barrier(command, vk.compute_stage, vk.compute_stage, vk.shader_write, vk.shader_read | vk.shader_write);
        }
        if (resolved.pipeline.handle != last_pipeline) {
            api.vkCmdBindPipeline(command, vk.compute_bind_point, resolved.pipeline.handle);
            last_pipeline = resolved.pipeline.handle;
        }
        if (resolved.set != vk.nil and resolved.set != last_set) {
            api.vkCmdBindDescriptorSets(command, vk.compute_bind_point, self.pipeline_layout, 0, 1, &resolved.set, 0, null);
            last_set = resolved.set;
        }
        // Static shapes (including generated GEMV and split-K passes) need
        // no push command. All pipelines share one layout, so a recorded
        // value also survives pipeline switches. Preserve zero padding,
        // including when a later dispatch omits constants altogether.
        if (resolved.pipeline.uses_push_constants and (last_push == null or
            !std.mem.eql(u8, last_push.?, dispatch.push_constants)))
        {
            var push: [push_bytes]u8 = @splat(0);
            @memcpy(push[0..dispatch.push_constants.len], dispatch.push_constants);
            api.vkCmdPushConstants(command, self.pipeline_layout, vk.compute_shader, 0, push_bytes, &push);
            last_push = dispatch.push_constants;
        }
        const grid = dispatch.launch.grid;
        api.vkCmdDispatch(command, grid[0], grid[1], grid[2]);
    }
    if (self.timestamps != vk.nil) api.vkCmdWriteTimestamp(command, vk.bottom_stage, self.timestamps, 1);
    // Host visibility is independent of the requested compute→compute
    // barriers. Fence completion alone does not make shader writes visible
    // to mapped host memory; exclude this final dependency from GPU timing.
    if (needs_host_visibility) self.barrier(command, vk.compute_stage, vk.host_stage, vk.shader_write, vk.host_read | vk.host_write);
    try self.checkRun(api.vkEndCommandBuffer(command));
}

fn submitRecorded(self: *State, command: vk.Dispatch, start: u64) !hal.SubmitTiming {
    try self.submit(command);
    var gpu_ns: u64 = 0;
    if (self.timestamps != vk.nil) {
        var values: [2]u64 = undefined;
        const result = self.api.vkGetQueryPoolResults(self.logical, self.timestamps, 0, 2, @sizeOf(@TypeOf(values)), &values, @sizeOf(u64), 1); // QUERY_RESULT_64_BIT
        if (result != vk.not_ready) {
            try self.checkRun(result);
            const bits = self.selected.timestamp_bits;
            const mask = whole_size >> @as(u6, @intCast(64 - bits));
            const ticks = (values[1] -% values[0]) & mask;
            const ns = @as(f64, @floatFromInt(ticks)) * self.limits.timestamp_period;
            gpu_ns = if (ns >= @as(f64, @floatFromInt(whole_size))) whole_size else @intFromFloat(ns);
        }
    }
    return .{ .gpu_ns = gpu_ns, .host_ns = self.clock.nowNs() -| start };
}

const vtable: hal.Device.VTable = .{
    .kind = kind,
    .query_caps = queryCaps,
    .cooperative_caps = cooperativeCaps,
    .storage_limit = storageLimit,
    .alloc_buffer = allocBuffer,
    .free_buffer = freeBuffer,
    .upload = upload,
    .download = download,
    .compile_kernel = compileKernel,
    .destroy_kernel = destroyKernel,
    .submit_batch = submitBatch,
    .prepare_batch = prepareBatch,
    .submit_prepared = submitPrepared,
    .destroy_prepared = destroyPrepared,
    .deinit = deinit,
};

fn deinit(ctx: *anyopaque) void {
    stateOf(ctx).close();
}

const Apple = struct {
    const Obj = *anyopaque;
    const Sel = *opaque {};
    const RegisterSelector = *const fn ([*:0]const u8) callconv(.c) Sel;
    const MsgSend = *const fn () callconv(.c) void;

    const Result = struct { compute_units: u32 = 0, unified_memory: ?bool = null };

    fn query(mtl: Obj) Result {
        // The exported object's registryID is exact even when the default
        // Metal device is different from the chosen VkPhysicalDevice.
        var objc = std.DynLib.open("/usr/lib/libobjc.A.dylib") catch return .{};
        defer objc.close();
        const sel = objc.lookup(RegisterSelector, "sel_registerName") orelse return .{};
        const send = objc.lookup(MsgSend, "objc_msgSend") orelse return .{};
        const responds: *const fn (Obj, Sel, Sel) callconv(.c) u8 = @ptrCast(send);
        const selector = sel("respondsToSelector:");
        const id_selector = sel("registryID");
        const unified_selector = sel("hasUnifiedMemory");
        var result: Result = .{};
        if (responds(mtl, selector, unified_selector) != 0) {
            const get_bool: *const fn (Obj, Sel) callconv(.c) u8 = @ptrCast(send);
            result.unified_memory = get_bool(mtl, unified_selector) != 0;
        }
        if (responds(mtl, selector, id_selector) != 0) {
            const get_id: *const fn (Obj, Sel) callconv(.c) u64 = @ptrCast(send);
            result.compute_units = @import("metal.zig").computeUnitsForRegistryId(get_id(mtl, id_selector)) catch 0;
        }
        return result;
    }
};

// Only the Vulkan ABI used above. Types follow the Khronos Vulkan C headers
// (copyright 2015–2026 The Khronos Group Inc., Apache-2.0 OR MIT). Keep
// externally written structures complete, including unused fields.
const vk = struct {
    const cc: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .winapi else .c;
    const Dispatch = ?*anyopaque;
    const Handle = if (@sizeOf(usize) == 8) ?*opaque {} else u64;
    const nil: Handle = std.mem.zeroes(Handle);
    const AllocCb = ?*const anyopaque;
    const Proc = *const fn () callconv(cc) void;
    const GetInstanceProcAddr = *const fn (Dispatch, [*:0]const u8) callconv(cc) ?Proc;
    const ExportMetalObjects = *const fn (Dispatch, *ExportMetalObjectsInfo) callconv(cc) void;

    const api_1_1 = (1 << 22) | (1 << 12);
    const api_1_2 = (1 << 22) | (2 << 12);
    const api_1_3 = (1 << 22) | (3 << 12);
    const incomplete = 5;
    const not_ready = 1;
    const device_lost = -4;
    const incompatible_driver = -9;
    const device_integrated = 1;
    const device_discrete = 2;
    const device_cpu = 4;
    const queue_graphics = 1;
    const queue_compute = 2;
    const subgroup_basic = 1;
    const subgroup_arithmetic = 4;
    const subgroup_shuffle = 16;
    const compute_shader = 0x20;
    const compute_bind_point = 1;
    const storage_usage = 0x20;
    const transfer_usage = 3;
    const storage_descriptor = 7;
    const device_local = 1;
    const host_visible = 2;
    const host_coherent = 4;
    const host_cached = 8;
    const top_stage = 0x1;
    const compute_stage = 0x800;
    const transfer_stage = 0x1000;
    const bottom_stage = 0x2000;
    const host_stage = 0x4000;
    const shader_read = 0x20;
    const shader_write = 0x40;
    const transfer_read = 0x800;
    const transfer_write = 0x1000;
    const host_read = 0x2000;
    const host_write = 0x4000;

    const Global = struct {
        vkEnumerateInstanceVersion: *const fn (*u32) callconv(cc) i32,
        vkEnumerateInstanceExtensionProperties: *const fn (?[*:0]const u8, *u32, ?[*]Extension) callconv(cc) i32,
        vkCreateInstance: *const fn (*const InstanceCreateInfo, AllocCb, *Dispatch) callconv(cc) i32,
    };
    const Instance = struct {
        vkDestroyInstance: *const fn (Dispatch, AllocCb) callconv(cc) void,
        vkEnumeratePhysicalDevices: *const fn (Dispatch, *u32, ?[*]Dispatch) callconv(cc) i32,
        vkGetPhysicalDeviceProperties2: *const fn (Dispatch, *Properties2) callconv(cc) void,
        vkGetPhysicalDeviceFeatures2: *const fn (Dispatch, *Features2) callconv(cc) void,
        vkGetPhysicalDeviceMemoryProperties: *const fn (Dispatch, *MemoryProperties) callconv(cc) void,
        vkGetPhysicalDeviceQueueFamilyProperties: *const fn (Dispatch, *u32, ?[*]QueueFamily) callconv(cc) void,
        vkEnumerateDeviceExtensionProperties: *const fn (Dispatch, ?[*:0]const u8, *u32, ?[*]Extension) callconv(cc) i32,
        vkCreateDevice: *const fn (Dispatch, *const DeviceCreateInfo, AllocCb, *Dispatch) callconv(cc) i32,
        vkGetDeviceProcAddr: *const fn (Dispatch, [*:0]const u8) callconv(cc) ?Proc,
    };
    const Device = struct {
        vkDestroyDevice: *const fn (Dispatch, AllocCb) callconv(cc) void,
        vkDeviceWaitIdle: *const fn (Dispatch) callconv(cc) i32,
        vkGetDeviceQueue: *const fn (Dispatch, u32, u32, *Dispatch) callconv(cc) void,
        vkCreateDescriptorSetLayout: *const fn (Dispatch, *const DescriptorSetLayoutCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyDescriptorSetLayout: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkCreatePipelineLayout: *const fn (Dispatch, *const PipelineLayoutCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyPipelineLayout: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkCreateDescriptorPool: *const fn (Dispatch, *const DescriptorPoolCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyDescriptorPool: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkResetDescriptorPool: *const fn (Dispatch, Handle, u32) callconv(cc) i32,
        vkAllocateDescriptorSets: *const fn (Dispatch, *const DescriptorSetAllocateInfo, [*c]Handle) callconv(cc) i32,
        vkUpdateDescriptorSets: *const fn (Dispatch, u32, [*c]const WriteDescriptorSet, u32, ?*const anyopaque) callconv(cc) void,
        vkCreateCommandPool: *const fn (Dispatch, *const CommandPoolCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyCommandPool: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkAllocateCommandBuffers: *const fn (Dispatch, *const CommandBufferAllocateInfo, [*c]Dispatch) callconv(cc) i32,
        vkFreeCommandBuffers: *const fn (Dispatch, Handle, u32, [*c]const Dispatch) callconv(cc) void,
        vkResetCommandBuffer: *const fn (Dispatch, u32) callconv(cc) i32,
        vkBeginCommandBuffer: *const fn (Dispatch, *const CommandBufferBeginInfo) callconv(cc) i32,
        vkEndCommandBuffer: *const fn (Dispatch) callconv(cc) i32,
        vkCreateFence: *const fn (Dispatch, *const FenceCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyFence: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkResetFences: *const fn (Dispatch, u32, [*c]const Handle) callconv(cc) i32,
        vkWaitForFences: *const fn (Dispatch, u32, [*c]const Handle, u32, u64) callconv(cc) i32,
        vkQueueSubmit: *const fn (Dispatch, u32, [*c]const SubmitInfo, Handle) callconv(cc) i32,
        vkCreateQueryPool: *const fn (Dispatch, *const QueryPoolCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyQueryPool: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkGetQueryPoolResults: *const fn (Dispatch, Handle, u32, u32, usize, *anyopaque, u64, u32) callconv(cc) i32,
        vkCmdResetQueryPool: *const fn (Dispatch, Handle, u32, u32) callconv(cc) void,
        vkCmdWriteTimestamp: *const fn (Dispatch, u32, Handle, u32) callconv(cc) void,
        vkCreateBuffer: *const fn (Dispatch, *const BufferCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyBuffer: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkGetBufferMemoryRequirements2: *const fn (Dispatch, *const BufferMemoryRequirementsInfo, *MemoryRequirements2) callconv(cc) void,
        vkAllocateMemory: *const fn (Dispatch, *const MemoryAllocateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkFreeMemory: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkBindBufferMemory: *const fn (Dispatch, Handle, Handle, u64) callconv(cc) i32,
        vkMapMemory: *const fn (Dispatch, Handle, u64, u64, u32, *?*anyopaque) callconv(cc) i32,
        vkUnmapMemory: *const fn (Dispatch, Handle) callconv(cc) void,
        vkFlushMappedMemoryRanges: *const fn (Dispatch, u32, [*c]const MappedMemoryRange) callconv(cc) i32,
        vkInvalidateMappedMemoryRanges: *const fn (Dispatch, u32, [*c]const MappedMemoryRange) callconv(cc) i32,
        vkCmdCopyBuffer: *const fn (Dispatch, Handle, Handle, u32, [*c]const BufferCopy) callconv(cc) void,
        vkCreateShaderModule: *const fn (Dispatch, *const ShaderModuleCreateInfo, AllocCb, *Handle) callconv(cc) i32,
        vkDestroyShaderModule: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkCreateComputePipelines: *const fn (Dispatch, Handle, u32, [*c]const ComputePipelineCreateInfo, AllocCb, [*c]Handle) callconv(cc) i32,
        vkDestroyPipeline: *const fn (Dispatch, Handle, AllocCb) callconv(cc) void,
        vkCmdBindPipeline: *const fn (Dispatch, u32, Handle) callconv(cc) void,
        vkCmdBindDescriptorSets: *const fn (Dispatch, u32, Handle, u32, u32, [*c]const Handle, u32, [*c]const u32) callconv(cc) void,
        vkCmdPushConstants: *const fn (Dispatch, Handle, u32, u32, u32, *const anyopaque) callconv(cc) void,
        vkCmdDispatch: *const fn (Dispatch, u32, u32, u32) callconv(cc) void,
        vkCmdPipelineBarrier: *const fn (Dispatch, u32, u32, u32, u32, [*c]const MemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(cc) void,
    };

    const Extension = extern struct { name: [256]u8, spec_version: u32 };
    const ApplicationInfo = extern struct {
        tag: u32 = 0,
        next: ?*const anyopaque = null,
        name: ?[*:0]const u8 = null,
        version: u32 = 0,
        engine_name: ?[*:0]const u8 = null,
        engine_version: u32 = 0,
        api_version: u32,
    };
    const InstanceCreateInfo = extern struct {
        tag: u32 = 1,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        app: ?*const ApplicationInfo = null,
        layer_count: u32 = 0,
        layers: ?[*]const [*:0]const u8 = null,
        extension_count: u32 = 0,
        extensions: ?[*]const [*:0]const u8 = null,
    };
    const ExportMetalObjectCreateInfo = extern struct {
        tag: u32 = 1000311000,
        next: ?*const anyopaque = null,
        object_type: u32 = 1, // METAL_DEVICE_BIT_EXT
    };
    const ExportMetalObjectsInfo = extern struct {
        tag: u32 = 1000311001,
        next: ?*const anyopaque,
    };
    const ExportMetalDeviceInfo = extern struct {
        tag: u32 = 1000311002,
        next: ?*const anyopaque = null,
        device: ?*anyopaque = null,
    };
    const QueueFamily = extern struct { flags: u32, count: u32, timestamp_bits: u32, image_granularity: [3]u32 };
    const MemoryType = extern struct { flags: u32, heap_index: u32 };
    const MemoryHeap = extern struct { size: u64, flags: u32 };
    const MemoryProperties = extern struct {
        type_count: u32,
        types: [32]MemoryType,
        heap_count: u32,
        heaps: [16]MemoryHeap,
    };
    const Properties2 = extern struct {
        tag: u32 = 1000059001,
        next: ?*anyopaque = null,
        properties: Properties = undefined,
    };
    const Properties = extern struct {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        name: [256]u8,
        pipeline_cache_uuid: [16]u8,
        limits: Limits,
        sparse: [5]u32, // VkPhysicalDeviceSparseProperties
    };
    const Limits = extern struct {
        max_image_dimension_1d: u32,
        max_image_dimension_2d: u32,
        max_image_dimension_3d: u32,
        max_image_dimension_cube: u32,
        max_image_array_layers: u32,
        max_texel_buffer_elements: u32,
        max_uniform_buffer_range: u32,
        max_storage_range: u32,
        max_push_constants: u32,
        max_memory_allocations: u32,
        max_sampler_allocations: u32,
        buffer_image_granularity: u64,
        sparse_address_space_size: u64,
        max_bound_descriptor_sets: u32,
        max_per_stage_samplers: u32,
        max_per_stage_uniform_buffers: u32,
        max_per_stage_storage_buffers: u32,
        max_per_stage_sampled_images: u32,
        max_per_stage_storage_images: u32,
        max_per_stage_input_attachments: u32,
        max_per_stage_resources: u32,
        max_set_samplers: u32,
        max_set_uniform_buffers: u32,
        max_set_dynamic_uniform_buffers: u32,
        max_set_storage_buffers: u32,
        max_set_dynamic_storage_buffers: u32,
        max_set_sampled_images: u32,
        max_set_storage_images: u32,
        max_set_input_attachments: u32,
        max_vertex_input_attributes: u32,
        max_vertex_input_bindings: u32,
        max_vertex_input_attribute_offset: u32,
        max_vertex_input_binding_stride: u32,
        max_vertex_output_components: u32,
        max_tessellation_generation_level: u32,
        max_tessellation_patch_size: u32,
        max_tessellation_control_per_vertex_input_components: u32,
        max_tessellation_control_per_vertex_output_components: u32,
        max_tessellation_control_per_patch_output_components: u32,
        max_tessellation_control_total_output_components: u32,
        max_tessellation_evaluation_input_components: u32,
        max_tessellation_evaluation_output_components: u32,
        max_geometry_shader_invocations: u32,
        max_geometry_input_components: u32,
        max_geometry_output_components: u32,
        max_geometry_output_vertices: u32,
        max_geometry_total_output_components: u32,
        max_fragment_input_components: u32,
        max_fragment_output_attachments: u32,
        max_fragment_dual_src_attachments: u32,
        max_fragment_combined_output_resources: u32,
        max_shared_memory: u32,
        max_workgroup_count: [3]u32,
        max_workgroup_invocations: u32,
        max_workgroup_size: [3]u32,
        subpixel_precision_bits: u32,
        subtexel_precision_bits: u32,
        mipmap_precision_bits: u32,
        max_draw_indexed_index_value: u32,
        max_draw_indirect_count: u32,
        max_sampler_lod_bias: f32,
        max_sampler_anisotropy: f32,
        max_viewports: u32,
        max_viewport_dimensions: [2]u32,
        viewport_bounds_range: [2]f32,
        viewport_subpixel_bits: u32,
        min_memory_map_alignment: usize,
        min_texel_buffer_offset_alignment: u64,
        min_uniform_buffer_offset_alignment: u64,
        storage_offset_alignment: u64,
        min_texel_offset: i32,
        max_texel_offset: u32,
        min_texel_gather_offset: i32,
        max_texel_gather_offset: u32,
        min_interpolation_offset: f32,
        max_interpolation_offset: f32,
        subpixel_interpolation_offset_bits: u32,
        max_framebuffer_width: u32,
        max_framebuffer_height: u32,
        max_framebuffer_layers: u32,
        framebuffer_color_sample_counts: u32,
        framebuffer_depth_sample_counts: u32,
        framebuffer_stencil_sample_counts: u32,
        framebuffer_no_attachments_sample_counts: u32,
        max_color_attachments: u32,
        sampled_image_color_sample_counts: u32,
        sampled_image_integer_sample_counts: u32,
        sampled_image_depth_sample_counts: u32,
        sampled_image_stencil_sample_counts: u32,
        storage_image_sample_counts: u32,
        max_sample_mask_words: u32,
        timestamp_compute_and_graphics: u32,
        timestamp_period: f32,
        max_clip_distances: u32,
        max_cull_distances: u32,
        max_combined_clip_and_cull_distances: u32,
        discrete_queue_priorities: u32,
        point_size_range: [2]f32,
        line_width_range: [2]f32,
        point_size_granularity: f32,
        line_width_granularity: f32,
        strict_lines: u32,
        standard_sample_locations: u32,
        optimal_buffer_copy_offset_alignment: u64,
        optimal_buffer_copy_row_pitch_alignment: u64,
        noncoherent_atom_size: u64,
    };
    const SubgroupProperties = extern struct {
        tag: u32 = 1000094000,
        next: ?*anyopaque = null,
        size: u32 = 0,
        stages: u32 = 0,
        operations: u32 = 0,
        quad_all_stages: u32 = 0,
    };
    const NvidiaCoreProperties = extern struct {
        tag: u32 = 1000154001,
        next: ?*anyopaque = null,
        sm_count: u32 = 0,
        warps_per_sm: u32 = 0,
    };
    const AmdCoreProperties = extern struct {
        tag: u32 = 1000185000,
        next: ?*anyopaque = null,
        engine_count: u32 = 0,
        arrays_per_engine: u32 = 0,
        cu_per_array: u32 = 0,
        remaining: [11]u32 = @splat(0),
    };
    const AmdCoreProperties2 = extern struct {
        tag: u32 = 1000227000,
        next: ?*anyopaque = null,
        flags: u32 = 0,
        active_cu: u32 = 0,
    };
    const ArmCoreProperties = extern struct {
        tag: u32 = 1000497001,
        next: ?*anyopaque = null,
        shader_core_mask: u64 = 0,
        shader_core_count: u32 = 0,
        warps_per_core: u32 = 0,
    };
    const IntegerDotProperties = extern struct {
        tag: u32 = 1000280001,
        next: ?*anyopaque = null,
        accelerated: [30]u32 = @splat(0),
    };
    const Features2 = extern struct {
        tag: u32 = 1000059000,
        next: ?*anyopaque = null,
        features: [55]u32 = @splat(0), // VkPhysicalDeviceFeatures (all VkBool32)
    };
    const Storage16Features = extern struct {
        tag: u32 = 1000083000,
        next: ?*anyopaque = null,
        storage_buffer_access: u32 = 0,
        uniform_and_storage_buffer_access: u32 = 0,
        push_constant_access: u32 = 0,
        input_output_access: u32 = 0,
    };
    const Float16Features = extern struct {
        tag: u32 = 1000082000,
        next: ?*anyopaque = null,
        float16: u32 = 0,
        int8: u32 = 0,
    };
    const Maintenance4Features = extern struct {
        tag: u32 = 1000413000,
        next: ?*anyopaque = null,
        maintenance4: u32 = 0,
    };
    const Maintenance4Properties = extern struct {
        tag: u32 = 1000413001,
        next: ?*anyopaque = null,
        max_buffer_size: u64 = 0,
    };
    const IntegerDotFeatures = extern struct {
        tag: u32 = 1000280000,
        next: ?*anyopaque = null,
        integer_dot: u32 = 0,
    };
    const Bfloat16Features = extern struct {
        tag: u32 = 1000141000,
        next: ?*anyopaque = null,
        bfloat16_type: u32 = 0,
        dot_product: u32 = 0,
        cooperative_matrix: u32 = 0,
    };
    const DeviceQueueCreateInfo = extern struct {
        tag: u32 = 2,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        family: u32,
        count: u32,
        priorities: [*c]const f32,
    };
    const DeviceCreateInfo = extern struct {
        tag: u32 = 3,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        queue_count: u32,
        queues: [*c]const DeviceQueueCreateInfo,
        layer_count: u32 = 0,
        layers: ?[*]const [*:0]const u8 = null,
        extension_count: u32 = 0,
        extensions: ?[*]const [*:0]const u8 = null,
        features: ?*const anyopaque = null,
    };
    const DescriptorSetLayoutBinding = extern struct {
        binding: u32,
        descriptor_type: u32 = storage_descriptor,
        count: u32 = 1,
        stage_flags: u32 = compute_shader,
        immutable_samplers: [*c]const Handle = null,
    };
    const DescriptorSetLayoutCreateInfo = extern struct {
        tag: u32 = 32,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        binding_count: u32,
        bindings: [*c]const DescriptorSetLayoutBinding,
    };
    const PushConstantRange = extern struct { stage_flags: u32, offset: u32, size: u32 };
    const PipelineLayoutCreateInfo = extern struct {
        tag: u32 = 30,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        set_count: u32,
        sets: [*c]const Handle,
        range_count: u32,
        ranges: [*c]const PushConstantRange,
    };
    const DescriptorPoolSize = extern struct { descriptor_type: u32 = storage_descriptor, count: u32 };
    const DescriptorPoolCreateInfo = extern struct {
        tag: u32 = 33,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        max_sets: u32,
        size_count: u32,
        sizes: [*c]const DescriptorPoolSize,
    };
    const DescriptorSetAllocateInfo = extern struct {
        tag: u32 = 34,
        next: ?*const anyopaque = null,
        pool: Handle,
        count: u32,
        layouts: [*c]const Handle,
    };
    const DescriptorBufferInfo = extern struct { buffer: Handle, offset: u64, range: u64 };
    const WriteDescriptorSet = extern struct {
        tag: u32 = 35,
        next: ?*const anyopaque = null,
        set: Handle,
        binding: u32,
        array_element: u32 = 0,
        count: u32 = 1,
        descriptor_type: u32 = storage_descriptor,
        images: ?*const anyopaque = null,
        buffers: [*c]const DescriptorBufferInfo,
        texel_views: [*c]const Handle = null,
    };
    const CommandPoolCreateInfo = extern struct {
        tag: u32 = 39,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        family: u32,
    };
    const CommandBufferAllocateInfo = extern struct {
        tag: u32 = 40,
        next: ?*const anyopaque = null,
        pool: Handle,
        level: u32 = 0, // PRIMARY
        count: u32,
    };
    const CommandBufferBeginInfo = extern struct {
        tag: u32 = 42,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        inheritance: ?*const anyopaque = null,
    };
    const FenceCreateInfo = extern struct {
        tag: u32 = 8,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
    };
    const QueryPoolCreateInfo = extern struct {
        tag: u32 = 11,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        query_type: u32 = 2, // TIMESTAMP
        count: u32,
        pipeline_statistics: u32 = 0,
    };
    const SubmitInfo = extern struct {
        tag: u32 = 4,
        next: ?*const anyopaque = null,
        wait_count: u32 = 0,
        waits: [*c]const Handle = null,
        wait_stage_masks: [*c]const u32 = null,
        command_count: u32,
        commands: [*c]const Dispatch,
        signal_count: u32 = 0,
        signals: [*c]const Handle = null,
    };
    const BufferCreateInfo = extern struct {
        tag: u32 = 12,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        size: u64,
        usage: u32,
        sharing_mode: u32 = 0, // EXCLUSIVE
        family_count: u32 = 0,
        families: [*c]const u32 = null,
    };
    const BufferMemoryRequirementsInfo = extern struct {
        tag: u32 = 1000146000,
        next: ?*const anyopaque = null,
        buffer: Handle,
    };
    const MemoryRequirements = extern struct { size: u64, alignment: u64, type_bits: u32 };
    const MemoryRequirements2 = extern struct {
        tag: u32 = 1000146003,
        next: ?*anyopaque = null,
        requirements: MemoryRequirements = undefined,
    };
    const MemoryDedicatedRequirements = extern struct {
        tag: u32 = 1000127000,
        next: ?*anyopaque = null,
        preferred: u32 = 0,
        required: u32 = 0,
    };
    const MemoryDedicatedAllocateInfo = extern struct {
        tag: u32 = 1000127001,
        next: ?*const anyopaque = null,
        image: Handle = nil,
        buffer: Handle,
    };
    const MemoryAllocateInfo = extern struct {
        tag: u32 = 5,
        next: ?*const anyopaque = null,
        size: u64,
        memory_type: u32,
    };
    const MappedMemoryRange = extern struct {
        tag: u32 = 6,
        next: ?*const anyopaque = null,
        memory: Handle,
        offset: u64,
        size: u64,
    };
    const BufferCopy = extern struct { src_offset: u64, dst_offset: u64, size: u64 };
    const MemoryBarrier = extern struct { tag: u32 = 46, next: ?*const anyopaque = null, src: u32, dst: u32 };
    const ShaderModuleCreateInfo = extern struct {
        tag: u32 = 16,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        code_size: usize,
        code: [*]const u32,
    };
    const PipelineShaderStageCreateInfo = extern struct {
        tag: u32 = 18,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        stage: u32 = compute_shader,
        module: Handle,
        name: [*:0]const u8,
        specialization: ?*const anyopaque = null,
    };
    const ComputePipelineCreateInfo = extern struct {
        tag: u32 = 29,
        next: ?*const anyopaque = null,
        flags: u32 = 0,
        stage: PipelineShaderStageCreateInfo,
        layout: Handle,
        base_pipeline: Handle = nil,
        base_index: i32 = -1,
    };
};

// For a focused run, use hal_test.zig's module mappings with this file as root.
test "Vulkan prepared batches capture inputs and survive interleaved submits" {
    const t = std.testing;
    const clock = @import("../pal/host_os.zig").platform().clock;
    const dev = init(t.allocator, clock) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const state = stateOf(dev.ctx);
    const kernel = try dev.compileKernel(.{ .spirv_words = .{ .words = &replay_test_shader, .entry = "main" } });
    defer dev.destroyKernel(kernel);
    const offset = @max(@sizeOf(u32), state.limits.storage_offset_alignment);
    const src = try dev.allocBuffer(offset + @sizeOf(u32), .device_local);
    defer dev.freeBuffer(src);
    const intermediate = try dev.allocBuffer(@sizeOf(u32), .device_local);
    defer dev.freeBuffer(intermediate);
    const dst = try dev.allocBuffer(@sizeOf(u32), .host_shared);
    defer dev.freeBuffer(dst);
    const sentinel: u32 = 0xdeadbeef;
    try dev.upload(dst, 0, std.mem.asBytes(&sentinel));
    var bindings = [_]hal.BufferId{ src, intermediate };
    var offsets = [_]u64{ offset, 0 };
    var delta: u32 = 7;
    const input: hal.DispatchDesc = .{
        .kernel = kernel,
        .buffers = &bindings,
        .offsets = &offsets,
        .push_constants = std.mem.asBytes(&delta),
        .launch = .{},
        .barrier_before = false,
    };
    var output = input;
    output.buffers = &.{ intermediate, dst };
    output.offsets = &.{};
    output.barrier_before = true;
    var batch = [_]hal.DispatchDesc{ input, output };
    batch[1].kernel = 0;
    try t.expectError(error.InvalidKernel, dev.prepareBatch(&batch));
    batch[1] = output;
    const first = (try dev.prepareBatch(&batch)) orelse return error.ExpectedPreparedBatch;
    defer dev.destroyPrepared(first);

    bindings = .{ src, dst };
    delta = 9;
    const second = (try dev.prepareBatch(&.{input})) orelse return error.ExpectedPreparedBatch;
    defer dev.destroyPrepared(second);
    bindings = .{ 0, 0 };
    offsets = .{ 0, 0 };
    delta = 1;
    batch[0].launch.grid = .{ 0, 0, 0 };
    var result: u32 = undefined;
    try dev.download(dst, 0, std.mem.asBytes(&result));
    try t.expectEqual(sentinel, result); // Preparing does not execute the batch.

    const empty = (try dev.prepareBatch(&.{})) orelse return error.ExpectedPreparedBatch;
    defer dev.destroyPrepared(empty);
    try t.expectEqual(hal.SubmitTiming{}, try dev.submitPrepared(empty));

    // Exercise the scratch copy command even on UMA devices, where the normal
    // upload path may use mapped device-local memory instead of staging.
    const staging = try state.stagingBuffer(@sizeOf(u32));
    const source_buffer = state.buffers.get(src).?;
    const dst_buffer = state.buffers.get(dst).?;
    for ([_]u32{ 10, 20 }) |value| {
        try state.mappedUpload(staging, 0, std.mem.asBytes(&value));
        try state.copy(staging.handle, 0, source_buffer.handle, offset, @sizeOf(u32), true);
        _ = try dev.submitPrepared(first);
        try dev.download(dst, 0, std.mem.asBytes(&result));
        try t.expectEqual(value + 14, result);

        _ = try dev.submitBatch(&.{output});
        try state.copy(dst_buffer.handle, 0, staging.handle, 0, @sizeOf(u32), false);
        try state.mappedDownload(staging, 0, std.mem.asBytes(&result));
        try t.expectEqual(value + 8, result);
        state.descriptors_dirty = true;
        try state.resetDescriptors();

        _ = try dev.submitPrepared(second);
        try dev.download(dst, 0, std.mem.asBytes(&result));
        try t.expectEqual(value + 9, result);

        // Omitted constants must reset a preceding dispatch's nonzero value
        // even when it used the same pipeline and compatible layout.
        const produce: hal.DispatchDesc = .{
            .kernel = kernel,
            .buffers = &.{ src, intermediate },
            .offsets = &.{ offset, 0 },
            .push_constants = std.mem.asBytes(&delta),
            .launch = .{},
        };
        var consume = output;
        consume.push_constants = &.{};
        _ = try dev.submitBatch(&.{ produce, consume });
        try dev.download(dst, 0, std.mem.asBytes(&result));
        try t.expectEqual(value + delta, result);
    }
    dev.freeBuffer(intermediate);
    try t.expectError(error.InvalidGraph, dev.submitPrepared(first));
    _ = try dev.submitPrepared(second);
    dev.destroyPrepared(second);
    try t.expectError(error.InvalidGraph, dev.submitPrepared(second));
}

test "Vulkan generated split-K attention stages share aligned scratch in immediate and prepared batches" {
    const t = std.testing;
    const codegen = @import("../core/codegen/spirv.zig");
    const dev = init(t.allocator, @import("../pal/host_os.zig").platform().clock) catch |err| switch (err) {
        error.BackendUnavailable => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const state = stateOf(dev.ctx);
    const dim = 4;
    const heads = 8; // Exercise more than one partial workgroup.
    const tokens = 5;
    const queries = 4;
    const splits = 3;
    var q_data: [queries * heads * dim]f32 = @splat(0);
    var k_data: [tokens * dim]f32 = @splat(0);
    for (0..queries * heads) |qh| q_data[qh * dim] = @as(f32, @floatFromInt(qh % heads)) / 4;
    for (0..tokens) |token| k_data[token * dim] = @floatFromInt(token);
    var v_data: [tokens * dim]f32 = undefined;
    var got: @TypeOf(q_data) = undefined;
    const q = try dev.allocBuffer(@sizeOf(@TypeOf(q_data)), .host_shared);
    defer dev.freeBuffer(q);
    const k = try dev.allocBuffer(@sizeOf(@TypeOf(k_data)), .host_shared);
    defer dev.freeBuffer(k);
    const v = try dev.allocBuffer(@sizeOf(@TypeOf(v_data)), .host_shared);
    defer dev.freeBuffer(v);
    try dev.upload(q, 0, std.mem.asBytes(&q_data));
    try dev.upload(k, 0, std.mem.asBytes(&k_data));

    var spec: codegen.CodegenSpec = .{ .sdpa = .{
        .head_dim = dim,
        .q_heads = heads,
        .kv_heads = 1,
        .queries = queries,
        .tokens = tokens,
        .query_base = 1,
        .kv_codec = .f32,
        .splits = splits,
        .pass = .partial,
    } };
    const alignment = @max(@sizeOf(f32), state.limits.storage_offset_alignment);
    const parts_offset = alignment;
    const parts_bytes = @as(u64, try spec.outputLen()) * @sizeOf(f32);
    const out_offset = std.mem.alignForward(u64, parts_offset + parts_bytes, alignment);
    const arena = try dev.allocBuffer(out_offset + @sizeOf(@TypeOf(got)), .host_shared);
    defer dev.freeBuffer(arena);
    const sentinel: u32 = 0xdeadbeef;
    try dev.upload(arena, 0, std.mem.asBytes(&sentinel));

    var batch: [2]hal.DispatchDesc = undefined;
    var kernels: [2]hal.KernelId = @splat(0);
    defer for (kernels) |id| dev.destroyKernel(id);
    const partial_ids = [_]hal.BufferId{ arena, q, k, v };
    const partial_offsets = [_]u64{ parts_offset, 0, 0, 0 };
    const combine_ids = [_]hal.BufferId{ arena, arena };
    const combine_offsets = [_]u64{ out_offset, parts_offset };
    for (0..batch.len) |i| {
        spec.sdpa.pass = if (i == 0) .partial else .combine;
        const words = try codegen.emitCodegen(t.allocator, spec);
        defer t.allocator.free(words);
        const launch = try codegen.dispatchCodegen(spec);
        kernels[i] = try dev.compileKernel(.{ .spirv_words = .{ .words = words, .entry = codegen.entry_point } });
        try t.expect(!state.pipelines.get(kernels[i]).?.uses_push_constants);
        batch[i] = .{
            .kernel = kernels[i],
            .buffers = if (i == 0) &partial_ids else &combine_ids,
            .offsets = if (i == 0) &partial_offsets else &combine_offsets,
            .launch = .{ .grid = launch.groups, .block = launch.local },
            .barrier_before = i == 1,
        };
    }
    const graph = (try dev.prepareBatch(&batch)) orelse return error.ExpectedPreparedBatch;
    defer dev.destroyPrepared(graph);
    for (0..3) |run| {
        const shift: f32 = @floatFromInt(run * 10);
        for (&v_data, 0..) |*x, i| x.* = shift + @as(f32, @floatFromInt(i));
        try dev.upload(v, 0, std.mem.asBytes(&v_data));
        _ = if (run == 0) try dev.submitBatch(&batch) else try dev.submitPrepared(graph);
        try dev.download(arena, out_offset, std.mem.asBytes(&got));
        // Early queries contain empty splits; the final one spans all keys.
        for (got, 0..) |x, i| {
            const query = i / (heads * dim);
            const q_first = q_data[(i / dim) * dim];
            var sum: f32 = 0;
            var weighted: f32 = 0;
            for (0..query + 2) |token| {
                const w = @exp(q_first * k_data[token * dim] * spec.sdpa.factor());
                sum += w;
                weighted += w * v_data[token * dim + i % dim];
            }
            try t.expectApproxEqAbs(weighted / sum, x, 1e-5);
        }
        var guard: u32 = undefined;
        try dev.download(arena, 0, std.mem.asBytes(&guard));
        try t.expectEqual(sentinel, guard);
    }
}

// glslangValidator --stdin -S comp -V --target-env vulkan1.1 -g0 -Os
// #version 450
// layout(local_size_x=1) in;
// layout(push_constant) uniform Params { uint delta; } p;
// layout(set=0, binding=0, std430) readonly buffer Src { uint src; };
// layout(set=0, binding=1, std430) writeonly buffer Dst { uint dst; };
// void main() { dst = src + p.delta; }
const replay_test_shader = [_]u32{
    0x07230203, 0x00010300, 0x0008000b, 0x0000001d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
    0x00000001, 0x00000001, 0x00000001, 0x00030047, 0x00000007, 0x00000002, 0x00040048, 0x00000007,
    0x00000000, 0x00000019, 0x00050048, 0x00000007, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
    0x00000009, 0x00000019, 0x00040047, 0x00000009, 0x00000021, 0x00000001, 0x00040047, 0x00000009,
    0x00000022, 0x00000000, 0x00030047, 0x0000000c, 0x00000002, 0x00040048, 0x0000000c, 0x00000000,
    0x00000018, 0x00050048, 0x0000000c, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000e,
    0x00000018, 0x00040047, 0x0000000e, 0x00000021, 0x00000000, 0x00040047, 0x0000000e, 0x00000022,
    0x00000000, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x0000001c, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x0003001e, 0x00000007,
    0x00000006, 0x00040020, 0x00000008, 0x0000000c, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
    0x0000000c, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000b,
    0x00000000, 0x0003001e, 0x0000000c, 0x00000006, 0x00040020, 0x0000000d, 0x0000000c, 0x0000000c,
    0x0004003b, 0x0000000d, 0x0000000e, 0x0000000c, 0x00040020, 0x0000000f, 0x0000000c, 0x00000006,
    0x0003001e, 0x00000012, 0x00000006, 0x00040020, 0x00000013, 0x00000009, 0x00000012, 0x0004003b,
    0x00000013, 0x00000014, 0x00000009, 0x00040020, 0x00000015, 0x00000009, 0x00000006, 0x00040017,
    0x0000001a, 0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x0000001b, 0x00000001, 0x0006002c,
    0x0000001a, 0x0000001c, 0x0000001b, 0x0000001b, 0x0000001b, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000e,
    0x0000000b, 0x0004003d, 0x00000006, 0x00000011, 0x00000010, 0x00050041, 0x00000015, 0x00000016,
    0x00000014, 0x0000000b, 0x0004003d, 0x00000006, 0x00000017, 0x00000016, 0x00050080, 0x00000006,
    0x00000018, 0x00000011, 0x00000017, 0x00050041, 0x0000000f, 0x00000019, 0x00000009, 0x0000000b,
    0x0003003e, 0x00000019, 0x00000018, 0x000100fd, 0x00010038,
};
