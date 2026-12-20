//! Root module for zord-engine v2 freestanding core, PAL, HAL, frontends, and codegen.
pub const ir = @import("core/ir.zig");
pub const quant_codec = @import("core/quant_codec.zig");
pub const caps = @import("core/caps.zig");
pub const pal = @import("pal/pal.zig");
pub const device = @import("hal/device.zig");
pub const host = @import("pal/host_os.zig");
pub const source = @import("v2_source.zig");
pub const compiler = @import("v2_compiler.zig");
pub const runtime = @import("v2_runtime.zig");
pub const verdict_cache = @import("core/verdict_cache.zig");

test {
    _ = ir;
    _ = quant_codec;
    _ = caps;
    _ = pal;
    _ = device;
    _ = @import("core/core_test.zig");
    _ = @import("core/codegen/codegen_test.zig");
    _ = @import("frontends/frontends_test.zig");
    _ = @import("hal/hal_test.zig");
    _ = @import("invariants.zig");
    _ = @import("v2_source.zig");
    _ = @import("v2_tune.zig");
    _ = @import("v2_test.zig");
}
