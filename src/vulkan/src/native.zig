//! In-process Zig entry points. The existing zord_vk C ABI uses the same
//! implementation, but the native executable never loads libzord_vk.
pub const runtime = @import("runtime.zig");
pub const common = @import("common.zig");

test {
    _ = runtime;
}
