//! Platform-neutral suites. The Apple GPU fixtures remain in tests.zig.
test {
    _ = @import("main.zig");
    _ = @import("service.zig");
    _ = @import("service_cli.zig");
    _ = @import("server_test.zig");
    _ = @import("tui_monitor.zig");
    _ = @import("chat.zig");
    _ = @import("chat_prompt.zig");
    _ = @import("scheduler.zig");
    _ = @import("sampling.zig");
    _ = @import("text_stream.zig");
    _ = @import("model_family.zig");
    _ = @import("deepseek.zig");
    _ = @import("vision.zig");
    _ = @import("vision_cli.zig");
    _ = @import("quantize_cli.zig");
    _ = @import("quantize.zig");
    _ = @import("speculative.zig");
    _ = @import("hple.zig");
    _ = @import("pack_hple.zig");
    _ = @import("kld.zig");
    _ = @import("qwen4_config.zig");
    _ = @import("safetensors.zig");
    _ = @import("tokenizer.zig");
}
