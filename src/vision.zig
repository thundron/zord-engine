//! Native multimodal component contract, revision 1.
//!
//! Qwen4: CPU tower (`vision.safetensors` → FP32 language-width features),
//! packed RGB8 still images and pre-sampled same-size video frames, and text
//! 3D M-RoPE position/rotation primitives. DeepSeek-V4.1-Flash: standalone
//! CPU still-image tower, aligner and optional learned sentinels. Neither
//! features nor M-RoPE are wired into the Zig language prefill/decode, tokenizer
//! templates, KV cache, or any CLI/API image/video prompt. This module does not
//! generate responses. M-RoPE is only the Qwen4 `[11,11,10]` interleaved layout.
//!
//! Standalone safetensors only (BF16, F16, F32); no mixed or indexed vision
//! shards, DeepStack, video files, timestamp extraction, frame sampling,
//! remote/data URLs, or GPU vision acceleration. CPU activations are FP32.
//!
//! Image decoding: P3/P6 PPM, noninterlaced 8-bit PNG, and baseline Huffman
//! grayscale/three-component JPEG. No APNG, progressive JPEG, CMYK, ICC/EXIF
//! processing or bit-exact libjpeg parity. Image dimensions/allocations are
//! bounded; RGBA is converted by discarding alpha, not compositing.
const common = @import("vision_common.zig");
pub const CancelToken = common.CancelToken;
pub const Grid = common.Grid;
pub const Patches = common.Patches;
pub const Features = common.Features;
pub const image = @import("vision_image.zig");
pub const qwen4 = @import("vision_qwen4.zig");
pub const Qwen4Encoder = qwen4.Encoder;
pub const deepseek = @import("vision_deepseek.zig");
pub const DeepSeekEncoder = deepseek.Encoder;
pub const mrope = @import("vision_mrope.zig");
pub const contract_revision = 1;

test {
    _ = image;
    _ = qwen4;
    _ = deepseek;
    _ = mrope;
    _ = @import("vision_tests.zig");
}
