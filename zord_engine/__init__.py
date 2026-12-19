"""zord-engine: hybrid MoE inference with continuous batching and native KV compression."""
from importlib import import_module as _import_module

__version__ = "1.20.0"
SERVER_VERSION = __version__

# Keep the NumPy/Vulkan entry points usable without MLX or mlx-lm installed.
_EXPORT_MODULES = {
    "exl3_quantizer": ("quantize_matrix_exl3",),
    "vulkan_backend": ("VulkanBackend", "VulkanHadamardGPTQMoE", "VulkanEXL3Linear"),
    "vulkan_runtime": (
        "VulkanQwen4Runtime", "VulkanDeepSeekRuntime", "VulkanDecodeState", "build_synthetic_vulkan_qwen4",
        "build_synthetic_vulkan_deepseek", "from_qwen4_weights", "from_deepseek_weights",
    ),
    "vulkan_loader": (
        "load_vulkan_megazord_qwen4", "load_vulkan_qwen4_exl3", "load_vulkan_deepseek_exl3",
        "inspect_vulkan_qwen4_exl3",
    ),
    "zig_io_backend": ("ZigIOBackend", "ZigSuffixAutomaton"),
    "metal_kernels": (
        "get_active_backend", "benchmark_metal_kernels", "fwht64_signed_metal",
        "fused_swiglu_metal", "fused_rmsnorm_gated_sigmoid_metal", "fused_gdn_decode_step_metal",
        "qwen4_gated_residual_metal", "lm_head_argmax_bf16_metal", "exl3_mul1_qmm_metal",
    ),
    "hayate": (
        "LLOYD_GAUSS", "HayateQuantizer", "HayatePLETable", "HayateKVCache",
        "hayate_encode_blocks", "hayate_decode_blocks", "make_hadamard_np",
    ),
    "tiered_moe": ("MoETelemetry", "ShadowPreRouter", "TieredMoEBank", "pack_expert_slab"),
    "prefix_cache": ("CachedPrefixEntry", "PrefixStateCache"),
    "kv_cache": ("StaticKVCache",),
    "hadamard_gptq_moe": (
        "ROT64_MX", "ROT64_SIGNS_MX", "make_rot64_np", "make_rot64_signs_np", "QuantizedLinear",
        "PackedBitBucket", "MixedBitrateHadamardLinear", "HadamardGPTQMoE", "fuse_linear_projections",
    ),
    "speculative": (
        "BaseDrafter", "PromptLookupDrafter", "SAMDrafter", "CascadeDrafter", "Qwen4MTPWeights", "Qwen4MTPDrafter",
        "DeepSeekDSparkHCWeights", "DeepSeekDSparkLayerWeights", "DeepSeekDSparkWeights",
        "DeepSeekDSparkDrafter", "build_synthetic_deepseek_dspark",
        "CandidateTree", "SpeculativeStats", "SpeculativeDecoder", "TreeSpeculativeDecoder",
        "build_synthetic_qwen4_mtp",
    ),
    "qwen4_runtime": (
        "BaseHybridMoERuntime", "Qwen4Config", "Qwen4LayerWeights", "Qwen4ModelWeights",
        "Qwen4DecodeState", "Qwen4Runtime", "build_synthetic_qwen4", "compute_ple_ngram_ids",
        "compute_mrope_position_ids",
        "qwen4_rmsnorm", "qwen4_rmsnorm_gated_sigmoid", "qwen4_gated_residual", "qwen4_rope_apply",
    ),
    "qwen4_vision": (
        "VisionEncoder", "Qwen4VisionConfig", "Qwen4VisionEncoder", "load_qwen4_vision_encoder",
        "preprocess_image", "preprocess_video_frames", "load_image_from_url_or_path",
        "expected_vision_tensor_shapes",
    ),
    "qwen4_loader": (
        "SafetensorsReader", "SafetensorsPLEAdapter", "load_qwen4_config", "pack_qwen4_ple_hple",
        "pack_qwen4_zmoe_slabs", "load_real_qwen4_runtime", "load_megazord_qwen4", "load_qwen4_exl3_runtime",
        "inspect_qwen4_exl3_runtime",
    ),
    "deepseek_runtime": (
        "MLAKVCache", "MLAWeights", "EngramWeights", "DeepSeekV4Config", "DeepSeekV4LayerWeights",
        "DeepSeekV4ModelWeights", "DeepSeekV4DecodeState", "DeepSeekV4Runtime", "build_synthetic_deepseek_v4",
    ),
    "deepseek_vision": (
        "DeepSeekVisionConfig", "DeepSeekVisionEncoder", "preprocess_deepseek_image",
        "expected_deepseek_vision_tensor_shapes", "load_deepseek_vision_encoder",
    ),
    "deepseek_loader": (
        "EXL3_MLX_AVAILABLE", "EXL3LinearAdapter", "EXL3MoEBank", "EXL3ShardManifest",
        "EXL3ShardReader", "inspect_exl3_directory", "load_deepseek_v4_config", "load_deepseek_exl3_runtime",
    ),
    "server": (
        "SimpleByteTokenizer", "ZordServer", "create_server", "format_chat_prompt", "load_hf_tokenizer",
        "parse_kv_hayate", "build_arg_parser", "ChatMedia", "MultimodalChatAdapter",
    ),
    "batch_scheduler": ("ContinuousBatchScheduler", "BatchRequest", "BatchQueueFull"),
    "bench": ("run_benchmark", "run_batch_benchmark", "format_benchmark_markdown", "build_bench_parser"),
}
_EXPORTS = {name: module for module, names in _EXPORT_MODULES.items() for name in names}
__all__ = ["__version__", "SERVER_VERSION", *_EXPORTS]


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
