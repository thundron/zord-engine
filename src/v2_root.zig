//! Root module for zord-engine v2 freestanding core, PAL, HAL, frontends, and codegen.
pub const ir = @import("core/ir.zig");
pub const quant_codec = @import("core/quant_codec.zig");
pub const caps = @import("core/caps.zig");
pub const pal = @import("pal/pal.zig");
pub const device = @import("hal/device.zig");

test {
    _ = ir;
    _ = quant_codec;
    _ = caps;
    _ = pal;
    _ = device;
}
