//! Native DeepSeek-family detection and scalar reference components.
//!
//! The reference follows the flat MLA/HC export used by
//! `zord_engine/deepseek_runtime.py`. Published V4.1-Flash-1214 native and
//! One-DGX-Spark EXL3 checkpoints instead have an incompatible
//! `deepseek_v41[_text]` layout (shared/indexed compressed KV, YaRN, grouped
//! output, Sinkhorn mHC, different Engram, 384/top-6 sqrt-softplus router).
//! Neither layout has a complete native Metal checkpoint forward here.
//! Call `config.rejectUnsupportedForward` before existing Qwen init or I/O.

pub const config = @import("deepseek_config.zig");
pub const hc = @import("deepseek_hc.zig");
pub const mla = @import("deepseek_mla.zig");
pub const engram = @import("deepseek_engram.zig");
pub const moe = @import("deepseek_moe.zig");
pub const dspark = @import("deepseek_dspark.zig");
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
}
