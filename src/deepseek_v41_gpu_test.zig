//! Standalone Metal test (no model, converter or Qwen metallib):
//!   zig test src/deepseek_v41_gpu_test.zig -lc -lobjc -framework Metal -framework Foundation
//!
//! Vulkan uses the same oracle without the repo's registered Vulkan graph.
//! With VULKAN_INCLUDE and the Vulkan loader configured, run from repo root:
//!   d=$(mktemp -d)
//!   glslangValidator -V --target-env vulkan1.1 -o "$d/attention.spv" src/shaders/deepseek_v41_attention.comp
//!   spirv-val --target-env vulkan1.1 "$d/attention.spv"
//!   zig translate-c -lc -I"$VULKAN_INCLUDE" "$VULKAN_INCLUDE/vulkan/vulkan.h" > "$d/vk.zig"
//!   printf '%s\n' 'test "Vulkan V4.1" { try @import("fixture").testVulkan(@import("vk"), @embedFile("attention.spv")); }' > "$d/test.zig"
//!   zig test -lc -lvulkan --test-filter 'Vulkan V4.1' --dep fixture --dep vk -Mroot="$d/test.zig" -Mfixture=src/deepseek_v41_gpu_test.zig -Mvk="$d/vk.zig"
//! On macOS, point the loader to the MoltenVK manifest via VK_DRIVER_FILES
//! and add loader flags as needed (e.g. -L/opt/homebrew/lib -rpath /opt/homebrew/lib).
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("deepseek_v41_gpu.zig");
const math = @import("deepseek_math.zig");
const metal = @import("metal.zig");
const t = std.testing;

const routes = [_]gpu.Route{
    .{ .raw_start = 4, .raw_count = 3, .selected_first = 0, .selected_count = 4 }, // wrap, mixed and repeated ID
    .{ .raw_start = 1, .raw_count = 1, .selected_first = 0, .selected_count = 0 }, // raw only
    .{ .raw_start = 0, .raw_count = 0, .selected_first = 4, .selected_count = 2 }, // compressed only
    .{ .raw_start = 0xffffffff, .raw_count = 0, .selected_first = 8, .selected_count = 0 }, // sink only
    .{ .raw_start = 0, .raw_count = 1, .selected_first = 6, .selected_count = 2 }, // bad ID after good IDs
    .{ .raw_start = 5, .raw_count = 1, .selected_first = 0, .selected_count = 0 }, // bad raw start
    .{ .raw_start = 0, .raw_count = 0, .selected_first = 0xffffffff, .selected_count = 1 }, // bad list span
    .{ .raw_start = 0, .raw_count = 6, .selected_first = 0, .selected_count = 0 }, // bad raw length
    .{ .raw_start = 0, .raw_count = 1, .selected_first = 7, .selected_count = 0xffffffff }, // bad list count
};
const selected = [_]u32{ 5, 1, 3, 5, 3, 5, 1, 7 };
const Case = enum { short, flash, empty };
const cases = [_]Case{ .short, .flash, .empty };

// Full published 128-row window and 512 selected rows. Leave physical raw
// slot 127 and every even compressed row poisoned to catch unintended reads.
const flash_raw_rows = 129;
const flash_route: gpu.Route = .{ .raw_start = 128, .raw_count = 128, .selected_first = 0, .selected_count = 512 };
const flash_selected: [512]u32 = blk: {
    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(((i * 17 + 3) % 512) * 2 + 1);
    break :blk ids;
};
const flash_visible: [640]u32 = blk: {
    var ids: [640]u32 = undefined;
    ids[0] = 128;
    for (ids[1..128], 0..) |*x, i| x.* = @intCast(i);
    for (ids[128..], flash_selected) |*x, i| x.* = flash_raw_rows + i;
    break :blk ids;
};

// Independent, explicitly enumerated row visibility (compressed row = raw_rows + id).
const visible = [routes.len][]const u32{
    &.{ 4, 0, 1, 10, 6, 8, 10 }, &.{1}, &.{ 8, 10 }, &.{}, &.{}, &.{}, &.{}, &.{}, &.{},
};

const Fixture = struct {
    params: gpu.Params,
    sizes: [6]usize,
    offsets: [6]usize,
    bytes: []align(16) u8,
    case: Case,

    fn init(case: Case, alignment: usize) !Fixture {
        const dim: u32 = switch (case) {
            .short => 67,
            .flash => 512,
            .empty => 64,
        };
        const heads: u32 = if (case == .flash) 64 else 4;
        const p: gpu.Params = .{
            .head_dim = dim,
            .heads = heads,
            .queries = if (case == .short) routes.len else 1,
            .raw_rows = switch (case) {
                .short => 5,
                .flash => flash_raw_rows,
                .empty => 0,
            },
            .compressed_rows = switch (case) {
                .short => 7,
                .flash => 1024,
                .empty => 0,
            },
            .selected_len = switch (case) {
                .short => selected.len,
                .flash => flash_selected.len,
                .empty => 0,
            },
            .scale = 1 / @sqrt(@as(f32, @floatFromInt(dim))),
        };
        const sizes = try p.sizes();
        var offsets: [6]usize = undefined;
        var end: usize = 0;
        for (sizes, &offsets) |size, *offset| {
            offset.* = std.mem.alignForward(usize, end + 16, alignment);
            end = offset.* + size;
        }
        const bytes = try t.allocator.alignedAlloc(u8, .@"16", end + 16);
        const f: Fixture = .{ .params = p, .sizes = sizes, .offsets = offsets, .bytes = bytes, .case = case };
        @memset(bytes, 0xa5);
        const r = f.binding(3);
        switch (case) {
            .empty => @memset(r, 0),
            .flash => {
                @memcpy(r[0..@sizeOf(gpu.Route)], std.mem.asBytes(&flash_route));
                @memcpy(r[@sizeOf(gpu.Route)..], std.mem.asBytes(&flash_selected));
            },
            .short => {
                @memcpy(r[0..@sizeOf(@TypeOf(routes))], std.mem.asBytes(&routes));
                @memcpy(r[@sizeOf(@TypeOf(routes))..], std.mem.asBytes(&selected));
            },
        }

        var prng = std.Random.DefaultPrng.init(371451);
        const random = prng.random();
        const raw, const comp = .{ floatSlice(f.binding(1)), floatSlice(f.binding(2)) };
        @memset(raw, std.math.nan(f32));
        @memset(comp, std.math.nan(f32));
        const active: []const u32 = switch (case) {
            .short => visible[0],
            .flash => &flash_visible,
            .empty => &.{},
        };
        for (active) |id| {
            const row = if (id < p.raw_rows) raw[id * dim ..][0..dim] else comp[(id - p.raw_rows) * dim ..][0..dim];
            for (row) |*x| x.* = @as(f32, @floatFromInt(random.intRangeAtMost(i32, -40, 40))) / 32;
        }
        if (case == .short) {
            // Single raw row at zero dot and zero sink => output = row/2.
            // These are exact halfway cases with even rounding both ways.
            const row = floatSlice(f.binding(1))[dim..][0..dim];
            row[0..4].* = .{ 2.0078125, 2.0234375, -2.0078125, -2.0234375 };
        }
        const q = floatSlice(f.binding(0));
        for (0..p.queries) |token| for (0..heads) |head| {
            const q_row = q[(token * heads + head) * dim ..][0..dim];
            for (q_row) |*x| x.* = @as(f32, @floatFromInt(random.intRangeAtMost(i32, -60, 60))) / 16;
            if (token == 1 and head == 0) @memset(q_row, 0);
            if (head == 2) q_row[0] = 4096; // logits outside unstabilized exp range
            if (head == 3) { // isolate already-rotated tail in a score
                @memset(q_row, 0);
                q_row[dim - 1] = 64;
            }
        };
        for (floatSlice(f.binding(4)), 0..) |*s, head| {
            s.* = switch (head) {
                0 => 0,
                1 => 130,
                2 => -125,
                else => 0.75,
            };
        }
        return f;
    }

    fn deinit(f: Fixture) void {
        t.allocator.free(f.bytes);
    }

    fn binding(f: Fixture, index: usize) []u8 {
        return f.bytes[f.offsets[index]..][0..f.sizes[index]];
    }

    fn check(f: Fixture, got_all: []const u8, mode: gpu.Output) !void {
        const out_offset = f.offsets[5];
        const out_end = out_offset + f.sizes[5];
        try t.expectEqualSlices(u8, f.bytes[0..out_offset], got_all[0..out_offset]);
        try t.expectEqualSlices(u8, f.bytes[out_end..], got_all[out_end..]);
        const got = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(got_all[out_offset..out_end])));
        const p = f.params;
        const dim = p.head_dim;
        const q = floatSlice(f.binding(0));
        const raw = floatSlice(f.binding(1));
        const comp = floatSlice(f.binding(2));
        const sink = floatSlice(f.binding(4));
        for (0..p.queries) |token| for (0..p.heads) |head| {
            const base = (token * p.heads + head) * dim;
            const row_ids = switch (f.case) {
                .short => visible[token],
                .flash => &flash_visible,
                .empty => &.{},
            };
            const actual = got[base..][0..dim];
            if (row_ids.len == 0) {
                for (actual) |x| try t.expectEqual(@as(f32, 0), x);
                continue;
            }
            // Dense f64 stable softmax, including the sink as an explicit score.
            var scores: [flash_visible.len]f64 = undefined;
            var values: [scores.len][]const f32 = undefined;
            var max: f64 = sink[head];
            for (row_ids, scores[0..row_ids.len], values[0..row_ids.len]) |row, *score, *value| {
                value.* = if (row < p.raw_rows) raw[row * dim ..][0..dim] else comp[(row - p.raw_rows) * dim ..][0..dim];
                var dot: f64 = 0;
                for (q[base..][0..dim], value.*) |x, y| dot += @as(f64, x) * @as(f64, y);
                score.* = dot * @as(f64, p.scale);
                max = @max(max, score.*);
            }
            var den = @exp(@as(f64, sink[head]) - max);
            for (scores[0..row_ids.len]) |*w| {
                w.* = @exp(w.* - max);
                den += w.*;
            }
            for (actual, 0..) |x, col| {
                var y: f64 = 0;
                for (scores[0..row_ids.len], values[0..row_ids.len]) |weight, value| y += (weight / den) * value[col];
                const tol = 2e-5;
                try t.expect(std.math.isFinite(x));
                if (mode == .f32) {
                    try t.expectApproxEqAbs(y, @as(f64, x), tol);
                } else {
                    // Allow legitimate reduction error near a BF16 rounding
                    // boundary, but never accept an unrounded representation.
                    try t.expectEqual(x, math.roundBF16(x));
                    try t.expect(x >= math.roundBF16(@floatCast(y - tol)) and x <= math.roundBF16(@floatCast(y + tol)));
                }
            }
            if (token == 1 and head == 0 and mode == .bf16)
                try t.expectEqualSlices(f32, &.{ 1, 1.015625, -1, -1.015625 }, actual[0..4]);
        };
    }
};

fn floatSlice(bytes: []u8) []f32 {
    return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(bytes)));
}

test "V4.1 attention ABI validates widths, strides and 32-bit addressing" {
    var p: gpu.Params = .{ .head_dim = 512, .heads = 4, .queries = 2, .raw_rows = 5, .compressed_rows = 0, .selected_len = 2, .scale = 0.125 };
    try t.expectEqual([6]usize{ 16384, 10240, 4, 40, 16, 16384 }, try p.sizes());
    p.head_dim = 513;
    try t.expectError(error.InvalidV41AttentionParams, p.sizes());
    p.head_dim = 512;
    p.raw_rows = std.math.maxInt(u32);
    try t.expectError(error.Overflow, p.sizes());
    p.raw_rows = 5;
    p.selected_len = std.math.maxInt(u32);
    try t.expectError(error.Overflow, p.sizes());
    p.selected_len = 0;
    p.scale = std.math.nan(f32);
    try t.expectError(error.InvalidV41AttentionParams, p.sizes());
}

test "Metal V4.1 shared indexed attention agrees with dense softmax" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const pool = metal.Pool.init();
    defer pool.deinit();
    const device = try metal.Device.init();
    defer device.deinit();
    const lib = try device.compileLibrary(gpu.metal_source);
    defer lib.deinit();
    const pipe = try lib.pipeline(device, gpu.metal_kernel);
    defer pipe.deinit();
    const queue = try device.newQueue();
    defer queue.deinit();

    for (cases) |case| {
        const f = try Fixture.init(case, 16);
        defer f.deinit();
        const buffer = try device.copyBuffer(f.bytes);
        defer buffer.deinit();
        var offsets: [6]metal.Binding = undefined;
        for (&offsets, f.offsets) |*binding, offset| binding.* = .{ .buffer = buffer, .offset = offset };
        const b: gpu.MetalBindings = .{
            .query = offsets[0],
            .raw = offsets[1],
            .compressed = offsets[2],
            .routes = offsets[3],
            .sink = offsets[4],
            .out = offsets[5],
        };
        for ([_]gpu.Output{ .f32, .bf16 }) |mode| {
            @memset(buffer.contents()[f.offsets[5]..][0..f.sizes[5]], 0xa5);
            var p = f.params;
            p.output = mode;
            const cmd = try queue.commandBuffer();
            const enc = try cmd.encoder();
            var bad = b;
            bad.out = b.query;
            try t.expectError(error.AliasedV41AttentionOutput, gpu.encodeMetal(enc, pipe, p, bad));
            bad = b;
            bad.raw.offset += 1;
            try t.expectError(error.InvalidV41AttentionBuffer, gpu.encodeMetal(enc, pipe, p, bad));
            bad = b;
            bad.routes.offset = buffer.length;
            try t.expectError(error.InvalidV41AttentionBuffer, gpu.encodeMetal(enc, pipe, p, bad));
            try gpu.encodeMetal(enc, pipe, p, b);
            enc.end();
            _ = try cmd.submitAndWait();
            try f.check(buffer.contents(), mode);
        }
    }
}

/// Test-only direct Vulkan harness. `vk` is the C header translated by Zig;
/// the caller supplies glslang's SPIR-V, not an embedded production pipeline.
pub fn testVulkan(comptime vk: type, spirv: []const u8) !void {
    const H = VkHelpers(vk);
    var app = H.info(vk.VkApplicationInfo, vk.VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.apiVersion = (1 << 22) | (1 << 12); // Vulkan 1.1
    var instance_create = H.info(vk.VkInstanceCreateInfo, vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    instance_create.pApplicationInfo = &app;
    const instance_exts = [_][*c]const u8{"VK_KHR_portability_enumeration"};
    if (builtin.os.tag == .macos) {
        instance_create.flags = 1; // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        instance_create.enabledExtensionCount = 1;
        instance_create.ppEnabledExtensionNames = &instance_exts;
    }
    var instance: vk.VkInstance = null;
    try H.check(vk.vkCreateInstance(&instance_create, null, &instance));
    defer vk.vkDestroyInstance(instance, null);

    var count: u32 = 0;
    try H.check(vk.vkEnumeratePhysicalDevices(instance, &count, null));
    const devices = try t.allocator.alloc(vk.VkPhysicalDevice, count);
    defer t.allocator.free(devices);
    try H.check(vk.vkEnumeratePhysicalDevices(instance, &count, devices.ptr));
    var properties: vk.VkPhysicalDeviceProperties = undefined;
    var family: u32 = undefined;
    const physical = for (devices[0..count]) |pd| {
        vk.vkGetPhysicalDeviceProperties(pd, &properties);
        if (properties.apiVersion < app.apiVersion or properties.limits.maxPerStageDescriptorStorageBuffers < 6 or
            (properties.deviceType != vk.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU and
                properties.deviceType != vk.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU and
                properties.deviceType != vk.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)) continue;
        var families_count: u32 = 0;
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &families_count, null);
        const families = try t.allocator.alloc(vk.VkQueueFamilyProperties, families_count);
        defer t.allocator.free(families);
        vk.vkGetPhysicalDeviceQueueFamilyProperties(pd, &families_count, families.ptr);
        for (families[0..families_count], 0..) |props, i| {
            if (props.queueCount != 0 and props.queueFlags & vk.VK_QUEUE_COMPUTE_BIT != 0) {
                family = @intCast(i);
                break;
            }
        } else continue;
        break pd;
    } else return error.NoCompatibleVulkanGpu;
    std.debug.print("\nV4.1 Vulkan GPU: {s}\n", .{std.mem.sliceTo(&properties.deviceName, 0)});

    const priority: f32 = 1;
    var queue_create = H.info(vk.VkDeviceQueueCreateInfo, vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queue_create.queueFamilyIndex = family;
    queue_create.queueCount = 1;
    queue_create.pQueuePriorities = &priority;
    var device_create = H.info(vk.VkDeviceCreateInfo, vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    device_create.queueCreateInfoCount = 1;
    device_create.pQueueCreateInfos = &queue_create;
    const device_exts = [_][*c]const u8{"VK_KHR_portability_subset"};
    if (builtin.os.tag == .macos) {
        device_create.enabledExtensionCount = 1;
        device_create.ppEnabledExtensionNames = &device_exts;
    }
    var device: vk.VkDevice = null;
    try H.check(vk.vkCreateDevice(physical, &device_create, null, &device));
    defer vk.vkDestroyDevice(device, null);
    var queue: vk.VkQueue = null;
    vk.vkGetDeviceQueue(device, family, 0, &queue);

    var bindings: [6]vk.VkDescriptorSetLayoutBinding = @splat(std.mem.zeroes(vk.VkDescriptorSetLayoutBinding));
    for (&bindings, 0..) |*b, i| {
        b.binding = @intCast(i);
        b.descriptorType = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT;
    }
    var set_create = H.info(vk.VkDescriptorSetLayoutCreateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    set_create.bindingCount = bindings.len;
    set_create.pBindings = &bindings;
    var set_layout: vk.VkDescriptorSetLayout = null;
    try H.check(vk.vkCreateDescriptorSetLayout(device, &set_create, null, &set_layout));
    defer vk.vkDestroyDescriptorSetLayout(device, set_layout, null);
    const pool_size: vk.VkDescriptorPoolSize = .{ .type = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = bindings.len };
    var pool_create = H.info(vk.VkDescriptorPoolCreateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    pool_create.maxSets = 1;
    pool_create.poolSizeCount = 1;
    pool_create.pPoolSizes = &pool_size;
    var descriptor_pool: vk.VkDescriptorPool = null;
    try H.check(vk.vkCreateDescriptorPool(device, &pool_create, null, &descriptor_pool));
    defer vk.vkDestroyDescriptorPool(device, descriptor_pool, null);
    var set_alloc = H.info(vk.VkDescriptorSetAllocateInfo, vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    set_alloc.descriptorPool = descriptor_pool;
    set_alloc.descriptorSetCount = 1;
    set_alloc.pSetLayouts = &set_layout;
    var set: vk.VkDescriptorSet = null;
    try H.check(vk.vkAllocateDescriptorSets(device, &set_alloc, &set));

    const push: vk.VkPushConstantRange = .{ .stageFlags = vk.VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = @sizeOf(gpu.Params) };
    var layout_create = H.info(vk.VkPipelineLayoutCreateInfo, vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    layout_create.setLayoutCount = 1;
    layout_create.pSetLayouts = &set_layout;
    layout_create.pushConstantRangeCount = 1;
    layout_create.pPushConstantRanges = &push;
    var layout: vk.VkPipelineLayout = null;
    try H.check(vk.vkCreatePipelineLayout(device, &layout_create, null, &layout));
    defer vk.vkDestroyPipelineLayout(device, layout, null);
    const code = try t.allocator.alignedAlloc(u8, .@"4", spirv.len);
    defer t.allocator.free(code);
    @memcpy(code, spirv);
    var shader_create = H.info(vk.VkShaderModuleCreateInfo, vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    shader_create.codeSize = code.len;
    shader_create.pCode = @ptrCast(code.ptr);
    var shader: vk.VkShaderModule = null;
    try H.check(vk.vkCreateShaderModule(device, &shader_create, null, &shader));
    defer vk.vkDestroyShaderModule(device, shader, null);
    var pipe_create = H.info(vk.VkComputePipelineCreateInfo, vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    pipe_create.stage = H.info(vk.VkPipelineShaderStageCreateInfo, vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    pipe_create.stage.stage = vk.VK_SHADER_STAGE_COMPUTE_BIT;
    pipe_create.stage.module = shader;
    pipe_create.stage.pName = "main";
    pipe_create.layout = layout;
    pipe_create.basePipelineIndex = -1;
    var pipe: vk.VkPipeline = null;
    try H.check(vk.vkCreateComputePipelines(device, null, 1, &pipe_create, null, &pipe));
    defer vk.vkDestroyPipeline(device, pipe, null);

    var cmd_pool_create = H.info(vk.VkCommandPoolCreateInfo, vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cmd_pool_create.flags = vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cmd_pool_create.queueFamilyIndex = family;
    var cmd_pool: vk.VkCommandPool = null;
    try H.check(vk.vkCreateCommandPool(device, &cmd_pool_create, null, &cmd_pool));
    defer vk.vkDestroyCommandPool(device, cmd_pool, null);
    var cmd_alloc = H.info(vk.VkCommandBufferAllocateInfo, vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cmd_alloc.commandPool = cmd_pool;
    cmd_alloc.level = vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = 1;
    var cmd: vk.VkCommandBuffer = null;
    try H.check(vk.vkAllocateCommandBuffers(device, &cmd_alloc, &cmd));

    for (cases) |case| {
        const f = try Fixture.init(case, @max(16, properties.limits.minStorageBufferOffsetAlignment));
        defer f.deinit();
        var buffer_create = H.info(vk.VkBufferCreateInfo, vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        buffer_create.size = f.bytes.len;
        buffer_create.usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        var buffer: vk.VkBuffer = null;
        try H.check(vk.vkCreateBuffer(device, &buffer_create, null, &buffer));
        var memory: vk.VkDeviceMemory = null;
        defer {
            vk.vkDestroyBuffer(device, buffer, null);
            if (memory != null) vk.vkFreeMemory(device, memory, null);
        }
        var requirements: vk.VkMemoryRequirements = undefined;
        vk.vkGetBufferMemoryRequirements(device, buffer, &requirements);
        var memory_props: vk.VkPhysicalDeviceMemoryProperties = undefined;
        vk.vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
        const coherent = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const memory_type = for (memory_props.memoryTypes[0..memory_props.memoryTypeCount], 0..) |m, i| {
            if (m.propertyFlags & coherent == coherent and requirements.memoryTypeBits & (@as(u32, 1) << @intCast(i)) != 0) break i;
        } else return error.NoCoherentVulkanMemory;
        var memory_alloc = H.info(vk.VkMemoryAllocateInfo, vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        memory_alloc.allocationSize = requirements.size;
        memory_alloc.memoryTypeIndex = @intCast(memory_type);
        try H.check(vk.vkAllocateMemory(device, &memory_alloc, null, &memory));
        try H.check(vk.vkBindBufferMemory(device, buffer, memory, 0));
        var mapped: ?*anyopaque = null;
        try H.check(vk.vkMapMemory(device, memory, 0, f.bytes.len, 0, &mapped));
        defer vk.vkUnmapMemory(device, memory);
        const bytes = @as([*]u8, @ptrCast(mapped.?))[0..f.bytes.len];

        var infos: [bindings.len]vk.VkDescriptorBufferInfo = undefined;
        var writes: [bindings.len]vk.VkWriteDescriptorSet = undefined;
        for (f.offsets, f.sizes, &infos, &writes, 0..) |offset, size, *info, *write, i| {
            info.* = .{ .buffer = buffer, .offset = offset, .range = size };
            write.* = H.info(vk.VkWriteDescriptorSet, vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            write.dstSet = set;
            write.dstBinding = @intCast(i);
            write.descriptorCount = 1;
            write.descriptorType = vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = info;
        }
        vk.vkUpdateDescriptorSets(device, writes.len, &writes, 0, null);
        for ([_]gpu.Output{ .f32, .bf16 }) |mode| {
            @memcpy(bytes, f.bytes);
            try H.check(vk.vkResetCommandBuffer(cmd, 0));
            var begin = H.info(vk.VkCommandBufferBeginInfo, vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
            begin.flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            try H.check(vk.vkBeginCommandBuffer(cmd, &begin));
            vk.vkCmdBindPipeline(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vk.vkCmdBindDescriptorSets(cmd, vk.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, null);
            var p = f.params;
            p.output = mode;
            vk.vkCmdPushConstants(cmd, layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(gpu.Params), &p);
            vk.vkCmdDispatch(cmd, p.heads, p.queries, 1);
            var barrier = H.info(vk.VkMemoryBarrier, vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER);
            barrier.srcAccessMask = vk.VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = vk.VK_ACCESS_HOST_READ_BIT;
            vk.vkCmdPipelineBarrier(cmd, vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, null, 0, null);
            try H.check(vk.vkEndCommandBuffer(cmd));
            var submit = H.info(vk.VkSubmitInfo, vk.VK_STRUCTURE_TYPE_SUBMIT_INFO);
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            try H.check(vk.vkQueueSubmit(queue, 1, &submit, null));
            try H.check(vk.vkQueueWaitIdle(queue));
            try f.check(bytes, mode);
        }
    }
}

fn VkHelpers(comptime vk: type) type {
    return struct {
        fn info(comptime T: type, kind: vk.VkStructureType) T {
            var result = std.mem.zeroes(T);
            result.sType = kind;
            return result;
        }

        fn check(result: vk.VkResult) !void {
            if (result != vk.VK_SUCCESS) {
                std.debug.print("Vulkan failure: VkResult {d}\n", .{result});
                return error.VulkanFailure;
            }
        }
    };
}
