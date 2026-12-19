//! Platform-neutral suites. The Apple GPU fixtures remain in tests.zig.
test {
    _ = @import("main.zig");
    _ = @import("model_family.zig");
    _ = @import("deepseek.zig");
    _ = @import("vision.zig");
    _ = @import("vision_cli.zig");
    _ = @import("quantize_cli.zig");
    _ = @import("quantize.zig");
    _ = @import("speculative.zig");
    _ = @import("hple.zig");
    _ = @import("qwen4_config.zig");
    _ = @import("safetensors.zig");
    _ = @import("tokenizer.zig");
}
