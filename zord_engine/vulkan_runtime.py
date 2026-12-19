"""Inference with NumPy and Zord's native Zig/Vulkan compute library.

The synthetic builders need no MLX installation. For existing checkpoints,
convert an already constructed weight container once using ``from_*_weights``;
the native runtime does not retain the source runtime or use its execution path.

When supplied a NumPy vision encoder, ``prefill_multimodal`` accepts packed
patches and media grids. Qwen4 supports images and sampled video frames with
3D mRoPE; DeepSeek supports still images and uses 1D text RoPE. The vision tower
runs on the CPU, and feature injection, prefill and decode require no MLX.

Both runtimes accept ``prefill_chunk_size`` and ``kv_bits`` (4/8 or unquantized
with ``None``/16). ``step`` returns causal logits in shape [1, tokens, vocab].
Use ``SpeculativeDecoder`` with ``PromptLookupDrafter`` for native greedy K+1
verification. Prefix caching, including split-prefill, uses ``PrefixStateCache``.
Unquantized decode can promote state to Vulkan buffers; ``state.close()``
drops the request's buffers and ``runtime.close()`` also invalidates its forks.
"""
from ._vulkan_deepseek import VulkanDeepSeekRuntime, VulkanDeepSeekState, build_synthetic_vulkan_deepseek
from ._vulkan_qwen4 import VulkanQwen4Runtime, VulkanQwen4State, build_synthetic_vulkan_qwen4
from ._vulkan_state import VulkanDecodeState

from_qwen4_weights = VulkanQwen4Runtime.from_qwen4_weights
from_deepseek_weights = VulkanDeepSeekRuntime.from_deepseek_weights

__all__ = [
    "VulkanQwen4Runtime", "VulkanDeepSeekRuntime", "VulkanDecodeState", "VulkanQwen4State", "VulkanDeepSeekState",
    "build_synthetic_vulkan_qwen4", "build_synthetic_vulkan_deepseek",
    "from_qwen4_weights", "from_deepseek_weights",
]
