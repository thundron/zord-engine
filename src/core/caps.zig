//! Freestanding hardware capability provenance model & heterogeneous machine topology.
//! Every capability is wrapped in Tracked(T) with explicit provenance; silent defaults are forbidden.
const std = @import("std");

pub const Provenance = enum(u8) {
    /// Obtained from driver / runtime / hardware register query.
    queried,
    /// Obtained from an on-silicon microbenchmark probe.
    measured,
    /// Explicitly pinned by user/CLI override.
    pinned,
};

pub fn Tracked(comptime T: type) type {
    return struct {
        value: T,
        provenance: Provenance,

        pub fn init(value: T, provenance: Provenance) @This() {
            return .{ .value = value, .provenance = provenance };
        }
    };
}

pub const BackendKind = enum(u8) {
    cpu,
    metal,
    vulkan,
    cuda_ptx,
    amd_gcn,
    hcq_linux,
    pci_mmio,
};

pub const HardwareFingerprint = struct {
    backend: BackendKind,
    device_index: u32,
    arch_hash: u64,
    driver_hash: u64,
    compiler_hash: u64,

    pub fn hash(self: HardwareFingerprint) u64 {
        var h: u64 = 0xcbf29ce484222325;
        for (std.mem.asBytes(&self)) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        return h;
    }
};

pub const DeviceCaps = struct {
    fingerprint: HardwareFingerprint,
    compute_units: Tracked(u32),
    warp_size: Tracked(u32),
    max_workgroup_threads: Tracked(u32),
    shared_mem_bytes: Tracked(u32),
    vram_bytes: Tracked(u64),
    unified_memory: Tracked(bool),
    supports_fp16: Tracked(bool),
    supports_bf16: Tracked(bool),
    supports_int_dot4: Tracked(bool),
    supports_hw_fp8: Tracked(bool),
    supports_hw_fp4: Tracked(bool),
    supports_subgroups: Tracked(bool),
    supports_external_mem_p2p: Tracked(bool),
    /// Storage slots exposed by the backend's pipeline layout, when queried.
    storage_buffer_bindings: ?Tracked(u32) = null,

    // Measured silicon roofs (populated by hal/probes.zig)
    dram_bw_gbs: Tracked(f64),
    l2_bw_gbs: Tracked(f64),
    shared_bw_gbs: Tracked(f64),
    launch_overhead_us: Tracked(f64),
    graph_launch_overhead_us: Tracked(f64),
    fp16_tflops: Tracked(f64),
};

/// Optional codegen capabilities from a probe, kept separate from the
/// mandatory DeviceCaps fields reported by every backend.
pub const CooperativeCaps = struct {
    has_simdgroup_mma: ?Tracked(bool) = null,
    has_shuffle32: ?Tracked(bool) = null,

    pub fn allowsShuffle32(self: CooperativeCaps) bool {
        return if (self.has_shuffle32) |flag| flag.value else false;
    }

    pub fn allowsSimdgroupMma(self: CooperativeCaps) bool {
        return if (self.has_simdgroup_mma) |flag| flag.value else false;
    }
};

pub const LinkKind = enum(u8) {
    unified_coherent,
    pcie_p2p_dmabuf,
    host_staged,
    nvme_direct,
};

pub const LinkCaps = struct {
    src_device: u32,
    dst_device: u32,
    kind: LinkKind,
    bw_gbs: Tracked(f64),
    latency_us: Tracked(f64),
};

pub const MachineTopology = struct {
    devices: []const DeviceCaps,
    links: []const LinkCaps,
    host_ram_bytes: Tracked(u64),
    host_ram_bw_gbs: Tracked(f64),
    nvme_read_bw_gbs: Tracked(f64),
    cpu_cores: Tracked(u32),
    cpu_simd_bits: Tracked(u32),
};
