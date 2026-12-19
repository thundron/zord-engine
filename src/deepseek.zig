//! DeepSeek-family checkpoint views and native reference components.
//! The Flash-1214 host graph and the older flat MLA layout are different
//! architectures. Use `forward` for the published V4.1 text graph.

pub const config = @import("deepseek_config.zig");
pub const hc = @import("deepseek_hc.zig");
pub const mla = @import("deepseek_mla.zig");
pub const engram = @import("deepseek_engram.zig");
pub const moe = @import("deepseek_moe.zig");
pub const dspark = @import("deepseek_dspark.zig");
pub const draft = @import("deepseek_draft.zig");
pub const model = @import("deepseek_model.zig");
pub const checkpoint = @import("deepseek_checkpoint.zig");
pub const forward = @import("deepseek_forward.zig");
pub const speculative = @import("deepseek_speculative.zig");
pub const math = @import("deepseek_math.zig");
/// Separately testable on Apple Silicon; deliberately excluded from the
/// portable reference test block below. Does not authorize a forward path.
pub const metal_attention = @import("deepseek_metal.zig");

test {
    _ = config;
    _ = hc;
    _ = mla;
    _ = engram;
    _ = moe;
    _ = dspark;
    _ = checkpoint;
    _ = speculative;
    _ = @import("deepseek_forward_test.zig");
    _ = @import("deepseek_model_test.zig");
    _ = @import("deepseek_draft_test.zig");
}
