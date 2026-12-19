"""Synchronous NumPy/MLX bridge to the zord Vulkan compute library."""
from __future__ import annotations

import atexit
import ctypes as C
import math
from contextlib import contextmanager, suppress
from numbers import Real
import operator
import os
from pathlib import Path
import sys
from threading import RLock, get_ident
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from .hadamard_gptq_moe import MixedBitrateHadamardLinear, PackedBitBucket


_ROOT = Path(__file__).resolve().parent / "vulkan"
_LOCK = RLock()
# The C ABI owns one context per loaded library, shared by Python wrappers.
_CONTEXTS: dict[Path, tuple[C.CDLL, Path, str]] = {}
_DENSE_TILE_BYTES = 64 * 1024**2  # Below Vulkan's required 128 MiB storage-buffer range.


class _DeviceInfo(C.Structure):
    _fields_ = [
        ("device_local_bytes", C.c_uint64),
        ("vendor_id", C.c_uint32),
        ("api_version", C.c_uint32),
        ("max_workgroup_size", C.c_uint32 * 3),
        ("max_workgroup_invocations", C.c_uint32),
        ("max_shared_memory_bytes", C.c_uint32),
        ("subgroup_size", C.c_uint32),
        ("device_name", C.c_char * 256),
    ]


class _ExpertConfig(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        "K", "I", "N", "gu_bits", "gu_group", "gu_scale", "gu_bias",
        "dn_bits", "dn_group", "dn_scale", "dn_bias", "flags", "modes", "rank",
    )]


class _ArgmaxShard(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in ("weights", "scales", "biases")] + [
        (name, C.c_uint32) for name in ("N", "bits", "group", "scale_mode", "bias_mode")
    ]


class _EXL3ExpertConfig(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        "K", "I", "N", "gu_rate", "up_rate", "dn_rate", "flags", "modes", "rank",
    )]


class _IndexedMoeConfig(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ("K", "I", "N", "experts", "top_k", "flags", "modes", "rank")]


def _shutdown() -> None:
    with _LOCK:
        for lib, _, _ in _CONTEXTS.values():
            lib.zord_vk_shutdown()
        _CONTEXTS.clear()


atexit.register(_shutdown)


def _bind(lib: C.CDLL) -> None:
    p, i, f = C.c_void_p, C.c_int32, C.c_float
    h, size, u = C.c_uint64, C.c_size_t, C.c_uint32
    rms_args = [i, i, i, f, u, u]
    signatures = {
        "init": ([C.c_char_p], i),
        "device_name": ([C.POINTER(C.c_char), i], i),
        "fwht64_signed": ([p, p, p, i], i),
        "fused_swiglu": ([p, p, i, i], i),
        "rmsnorm_gated_sigmoid": ([p, p, p, p, i, i, f], i),
        "qmm_affine": ([p, p, p, p, p, i, i, i, i, i], i),
        "exl3_mul1_qmm": ([p] * 6 + [i] * 4, i),
        "exl3_mul1_qmm_resident_weights": ([p] + [h] * 4 + [p] + [i] * 4, i),
        "upload_bytes": ([p, size], h),
        "alloc": ([size], h),
        "download_bytes": ([h, p, size], i),
        "free": ([h], None),
        "moe_expert_forward_resident": ([h] * 7 + [p, p] + [i] * 6, i),
        "device_caps": ([C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.POINTER(C.c_char), i], i),
        "shutdown": ([], None),
    }
    for name, (args, ret) in signatures.items():
        fn = getattr(lib, "zord_vk_" + name)
        fn.argtypes, fn.restype = args, ret
    quantize = getattr(lib, "zord_vk_exl3_quantize_tiles", None)
    if quantize is not None:
        quantize.argtypes, quantize.restype = [p, p, p, i, i], i
    gdn = getattr(lib, "zord_vk_gdn_decode_step", None)
    if gdn is not None:
        gdn.argtypes, gdn.restype = [p] * 10 + [i] * 5, i
    gdn_typed = getattr(lib, "zord_vk_gdn_decode_step_typed", None)
    if gdn_typed is not None:
        gdn_typed.argtypes, gdn_typed.restype = [p] * 10 + [i] * 5 + [C.c_uint32], i
    for name, args in {
        "device_info": [C.POINTER(_DeviceInfo), size],
        "rmsnorm": [p] * 3 + [i, i, f, i],
        "rope_mrope": [p] * 4 + [i] * 5,
        "sdpa_decode": [p] * 4 + [i] * 6 + [f],
        "gemv_bf16": [p] * 3 + [i] * 3,
        "lm_head_argmax_bf16": [p] * 3 + [u] * 3,
        "lm_head_argmax_affine": [p] * 5 + [u] * 7,
        "fused_moe_in_sram_exl3": [C.POINTER(p), p, C.POINTER(_EXL3ExpertConfig)],
        "rmsnorm_gemv_bf16": [p] * 4 + rms_args,
        "rmsnorm_qmm_affine": [p] * 6 + rms_args + [u] * 4,
        "fused_moe_in_sram": [p] * 10 + [C.POINTER(_ExpertConfig)],
        "qmm_dense_affine": [p] * 5 + [i] * 5 + [C.c_uint32] * 2,
        "hc_gated_residual": [p] * 6 + [i] * 3 + [C.c_uint32] * 4 + [f],
    }.items():
        fn = getattr(lib, "zord_vk_" + name, None)
        if fn is not None:
            fn.argtypes, fn.restype = args, i
    device_exl3 = getattr(lib, "zord_vk_exl3_mul1_qmm_device", None)
    if device_exl3 is None:
        device_exl3 = lib.zord_vk_exl3_mul1_qmm_resident  # pre-1.7 library
        lib.zord_vk_exl3_mul1_qmm_device = device_exl3
    device_exl3.argtypes, device_exl3.restype = [h] * 6 + [i] * 4, i
    if hasattr(lib, "zord_vk_create"):
        for name, (args, ret) in {
            "create": ([C.c_char_p], h),
            "destroy": ([h], i),
            "context_handle": ([], h),
            "buf_create": ([h, p, size], h),
            "buf_destroy": ([h, h], i),
            "buf_count": ([h], size),
            "gemv_bf16_resident": ([h, p, h, p] + [i] * 3, i),
            "qmm_dense_affine_resident": ([h, p, h, h, h, p] + [i] * 5, i),
            "qmm_dense_affine_resident_bf16": ([h, p, h, h, h, p] + [i] * 5, i),
            "exl3_mul1_qmm_resident": ([h, p] + [h] * 4 + [p] + [i] * 4, i),
        }.items():
            fn = getattr(lib, "zord_vk_" + name)
            fn.argtypes, fn.restype = args, ret
    for name, (args, ret) in {
        "buf_create_empty": ([h, size], h),
        "buf_write": ([h, h, p, size, size], i),
        "buf_read": ([h, h, p, size, size], i),
        "stats": ([h, C.POINTER(h), C.POINTER(h)], i),
        **{f"batch_{op}": ([h], i) for op in ("begin", "barrier", "submit", "abort")},
        "batch_gemv_bf16": ([h] * 4 + [i] * 3, i),
        "batch_lm_head_argmax_bf16": ([h] * 3 + [u, u, C.POINTER(_ArgmaxShard), u], i),
        "batch_fused_moe_in_sram_exl3": ([h, C.POINTER(h), C.POINTER(_EXL3ExpertConfig)], i),
        "batch_fused_moe_indexed_affine": ([h, C.POINTER(h), C.POINTER(_IndexedMoeConfig)], i),
        "batch_fused_moe_indexed_exl3": ([h, C.POINTER(h), C.POINTER(_IndexedMoeConfig)], i),
        "storage_buffer_limits": ([h, C.POINTER(u), C.POINTER(size)], i),
        "buf_weight_view": ([h, h, size, size], h),
        "batch_rmsnorm_gemv_bf16": ([h] * 5 + rms_args, i),
        "batch_rmsnorm_qmm_affine": ([h] * 7 + rms_args + [u] * 4, i),
        "batch_fused_moe_in_sram": ([h] * 11 + [C.POINTER(_ExpertConfig)], i),
        "batch_qmm_dense_affine": ([h] * 6 + [i] * 5, i),
        "batch_qmm_dense_affine_bf16": ([h] * 6 + [i] * 5, i),
        "batch_rmsnorm": ([h] * 4 + [i, i, f, i], i),
        "batch_rmsnorm_per_row": ([h] * 4 + [i, i, f, i], i),
        "batch_hc_gated_residual": ([h] * 9 + [i, i, i, f, i], i),
        "batch_hc_gated_residual_typed": ([h] * 9 + [i, i, i, f, i] + [i] * 3, i),
        "batch_hc_gated_residual_concat": ([h] * 8 + [i, i, f] + [i] * 3, i),
        "batch_exl3_mul1_qmm": ([h] * 7 + [i] * 4, i),
        "batch_exl3_mul1_qmm_epilogue": ([h] * 8 + [i] * 5, i),
        "batch_fused_swiglu": ([h] * 4 + [i], i),
        "batch_pointwise": ([h] * 4 + [i] * 6, i),
        "batch_gdn_decode_step": ([h] * 9 + [i] * 6, i),
        "batch_fused_rmsnorm_gated_sigmoid": ([h] * 5 + [i, i, f], i),
        "batch_rope_mrope": ([h] * 5 + [i] * 5, i),
        "batch_kv_append": ([h] * 5 + [i] * 4, i),
        "batch_sdpa_decode": ([h] * 5 + [i] * 6 + [f, i, i], i),
        "batch_sdpa_stream": ([h] * 6 + [i] * 5 + [f] + [i] * 4, i),
        "batch_silu_mul_or_add": ([h] * 5 + [i] * 6, i),
        "batch_topk_router": ([h] * 5 + [i] * 5, i),
        "batch_tensor_copy": ([h] * 3 + [i] * 6, i),
        "batch_gdn_conv": ([h] * 6 + [i] * 4, i),
        "batch_feature_mix": ([h] * 5 + [i] * 3, i),
        "batch_mla_pack": ([h] * 5 + [i] * 5, i),
        "batch_fwht64_signed": ([h] * 4 + [i], i),
    }.items():
        fn = getattr(lib, "zord_vk_" + name, None)
        if fn is not None:
            fn.argtypes, fn.restype = args, ret
    last_error = getattr(lib, "zord_vk_last_error", None)
    if last_error is not None:
        last_error.argtypes, last_error.restype = [], C.c_char_p


def _check(lib: C.CDLL, operation: str, status: int) -> None:
    if status:
        get_error = getattr(lib, "zord_vk_last_error", None)
        detail = get_error() if get_error is not None else None
        suffix = ": " + detail.decode(errors="replace") if detail else ""
        raise RuntimeError(f"Vulkan {operation} failed ({status}){suffix}")


def _entry(lib: C.CDLL, name: str):
    fn = getattr(lib, "zord_vk_" + name, None)
    if fn is None:
        raise RuntimeError(f"Vulkan {name} is unavailable in the loaded library; rebuild zord_vk")
    return fn


def _mlx_for(value):
    # Don't import MLX (or require it to be installed) for NumPy clients.
    if type(value).__module__.startswith("mlx."):
        import mlx.core as mx

        if isinstance(value, mx.array):
            return mx
    return None


def _float_input(value) -> np.ndarray:
    mx = _mlx_for(value)
    if mx is not None and value.dtype != mx.float32:
        value = value.astype(mx.float32)
    return np.require(value, dtype=np.float32, requirements=("C", "A"))


def _metadata(value, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.float16:
        arr = arr.view(np.uint16)
    if arr.dtype != np.uint16:
        raise ValueError(f"{name} must be float16 or raw uint16 FP16 words")
    return np.require(arr, requirements=("C", "A"))


def _precision(dtype) -> int:
    return {"bfloat16": 1, "float16": 2}.get(str(dtype).rsplit(".", 1)[-1], 0)


def _rounding_modes(rounding: tuple[str, str, str]) -> tuple[int, int, int]:
    if len(rounding) != 3 or any(name not in ("float32", "bfloat16", "float16") for name in rounding):
        raise ValueError("rounding must name three float32, bfloat16 or float16 precisions")
    return tuple(map(_precision, rounding))


def _half_words(value, name: str, raw_precision: str) -> tuple[np.ndarray, int]:
    """Keep the 16-bit layout intact, including MLX BF16 without NumPy BF16."""
    mx = _mlx_for(value)
    mode = _precision(getattr(value, "dtype", None))
    if mx is not None and mode:
        arr = np.asarray(value.view(mx.uint16))
    else:
        arr = np.asarray(value)
        mode = _precision(arr.dtype)
        if mode:
            # Interpret native-endian bits, not numerical uint16 conversions.
            arr = arr.astype(arr.dtype.newbyteorder("="), copy=False).view(np.uint16)
        elif arr.dtype.kind == "u" and arr.dtype.itemsize == 2:
            mode = 1 if raw_precision == "bfloat16" else 2
        else:
            raise ValueError(f"{name} must be float16, bfloat16 or raw uint16 words")
    return np.require(arr, dtype=np.uint16, requirements=("C", "A")), mode


def _affine_meta(value, name: str, raw_precision: str) -> tuple[np.ndarray, int]:
    if str(getattr(value, "dtype", None)).rsplit(".", 1)[-1] == "float32":
        return _float_input(value), 2
    words, mode = _half_words(value, name, raw_precision)
    return words, int(mode == 1)


def _packed_bf16(weights, k):
    dtype = str(getattr(weights, "dtype", None)).rsplit(".", 1)[-1]
    words = _half_words(weights, "weights", "bfloat16")[0] if dtype == "bfloat16" else np.asarray(weights)
    if words.ndim == 2 and words.shape[0]:
        if words.dtype == np.uint16 and words.shape[1] == k:
            packed = words[:, ::2].astype(np.uint32, order="C")
            packed[:, :k // 2] |= words[:, 1::2].astype(np.uint32) << 16
            return packed
        if words.dtype == np.uint32 and words.shape[1] == (k + 1) // 2:
            return np.require(words, requirements=("C", "A"))
    raise ValueError("GEMV needs BF16/uint16 [N,K] or uint32 [N,ceil(K/2)] weights")


def _packed_affine(weights, scales, biases, k, bits, group, meta_dtype):
    if meta_dtype not in ("float16", "bfloat16"):
        raise ValueError("Raw uint16 metadata must be float16 or bfloat16")
    w = np.asarray(weights)
    if (bits not in (2, 3, 4, 6, 8) or group not in (32, 64) or not k or k % group
            or w.ndim != 2 or not w.shape[0] or w.dtype != np.uint32 or w.shape[1] != k * bits // 32):
        raise ValueError("Invalid dense QMM input or packed uint32 weight shape")
    s, smode = _affine_meta(scales, "scales", meta_dtype)
    b, bmode = _affine_meta(biases, "biases", meta_dtype)
    if s.shape != (w.shape[0], k // group) or b.shape != s.shape:
        raise ValueError("Dense QMM needs one scale and bias per row/group")
    return (np.require(w, requirements=("C", "A")), s, b), (smode, bmode)


def _resident_meta_modes(dtype):
    modes = {None: 3, "float16": 0, "bfloat16": 1, "float32": 2}
    try:
        return (modes[dtype],) * 2
    except KeyError:
        raise ValueError("Affine metadata_dtype must be float16, bfloat16, float32 or None") from None


def _typed_mode(dtype):
    if dtype not in ("float32", "bfloat16", "float16"):
        raise ValueError("Rounding must be float32, bfloat16 or float16")
    return _precision(dtype)


def _expert_config(k, mid, n, gu, dn, gu_modes, dn_modes, *, rotate, weighted, accumulate, rank, rounding):
    if any(not 0 < operator.index(v) < 2**31 for v in (k, mid, n, *gu, *dn)) or not 0 <= operator.index(rank) < 2**31:
        raise ValueError("Invalid fused expert dimensions, format or router rank")
    if len(rounding) != 5:
        raise ValueError("Expert rounding must specify gate/up, SwiGLU, rotation, down and SiLU precisions")
    modes = sum(_typed_mode(dtype) << (2*i) for i, dtype in enumerate(rounding))
    flags = int(rotate) | (int(weighted) << 1) | (int(accumulate) << 2)
    return _ExpertConfig(k, mid, n, *gu, *gu_modes, *dn, *dn_modes, flags, modes, rank)


_EXPERT_FP32 = ("float32",) * 5
_EXL3_EXPERT_FP32 = ("float32",) * 4


def _exl3_expert_config(k, mid, n, gu_rate, dn_rate, up_rate, *, gu_scaled, dn_scaled,
                        up_scaled, weighted, accumulate, rank, rounding):
    k, mid, n, rank = map(operator.index, (k, mid, n, rank))
    if not 0 < mid <= 2048 or not 0 <= rank < 2**31:
        raise ValueError("EXL3 SRAM expert requires I <= 2048 and a nonnegative router rank")
    _exl3_shape(k, mid, operator.index(gu_rate) / 2)
    _exl3_shape(mid, n, operator.index(dn_rate) / 2)
    if up_rate is not None:
        _exl3_shape(k, mid, operator.index(up_rate) / 2)
    if len(rounding) != 4:
        raise ValueError("EXL3 rounding must specify gate, SwiGLU, down, and up precisions")
    modes = sum(_typed_mode(dtype) << (2*i) for i, dtype in enumerate(rounding))
    flags = (int(gu_scaled) | (int(dn_scaled) << 1) | (int(up_rate is not None) << 2) |
             (int(up_scaled) << 3) | (int(weighted) << 4) | (int(accumulate) << 5))
    return _EXL3ExpertConfig(k, mid, n, gu_rate, up_rate or 0, dn_rate, flags, modes, rank)


def _single_row(x):
    rows = _float_input(x)
    if not rows.ndim or not 0 < rows.size < 2**31 or rows.size != rows.shape[-1]:
        raise ValueError("Operation requires exactly one nonempty input row")
    return rows


def _return_like(out: np.ndarray, like):
    mx = _mlx_for(like)
    return mx.array(out) if mx is not None else out


def _handle(value: int) -> C.c_uint64:
    value = operator.index(value)
    if not 0 < value < 2**64:
        raise ValueError("Vulkan buffer handle must be a nonzero uint64")
    return C.c_uint64(value)


def _offset(value: int) -> int:
    value = operator.index(value)
    if not 0 <= value <= sys.maxsize:
        raise ValueError("Vulkan buffer offset must be a nonnegative byte count")
    return value


def _buffer_input(array) -> np.ndarray:
    if _precision(getattr(array, "dtype", None)) == 1:
        arr, _ = _half_words(array, "array", "bfloat16")
    elif isinstance(array, (bytes, bytearray, memoryview)):
        view = memoryview(array)
        arr = np.frombuffer(view if view.c_contiguous else view.tobytes(), dtype=np.uint8)
    else:
        arr = np.require(array, requirements=("C", "A"))
    if arr.dtype.hasobject:
        raise ValueError("Vulkan buffers cannot contain Python objects")
    return arr


def _nbytes(value: int) -> int:
    value = operator.index(value)
    if not 0 < value <= sys.maxsize:
        raise ValueError("Vulkan buffer size must be a positive byte count")
    return value


_EXL3_QUANT_RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
_EXL3_RATES = (*_EXL3_QUANT_RATES, 7, 8)


def _exl3_quant_rate_x2(K) -> int:
    if not isinstance(K, Real) or isinstance(K, bool) or K not in _EXL3_QUANT_RATES:
        raise ValueError(f"Unsupported EXL3 quantization bitrate {K!r}; expected {_EXL3_QUANT_RATES}")
    return int(K * 2)


def _exl3_shape(in_features, out_features, bpw) -> tuple[int, int, int]:
    k, n = operator.index(in_features), operator.index(out_features)
    if bpw not in _EXL3_RATES:
        raise ValueError(f"Unsupported EXL3 mul1 bitrate {bpw}; expected one of {_EXL3_RATES}")
    if not (0 < k < 2**31 and 0 < n < 2**31) or k % 128 or n % 128:
        raise ValueError("EXL3 In and Out must be positive multiples of 128 within int32 range")
    return k, n, int(bpw * 2)


def _exl3_vector(value, width: int, name: str) -> np.ndarray:
    mx = _mlx_for(value)
    floating = (mx.issubdtype(value.dtype, mx.floating) if mx is not None
                else np.asarray(value).dtype.kind == "f")
    vec = _float_input(value) if floating else None
    if vec is None or vec.shape != (width,):
        raise ValueError(f"{name} must be a floating point vector of length {width}")
    return vec


def _exl3_weights(trellis, suh, svh, out_scales=None):
    packed = np.asarray(trellis)
    if packed.ndim != 3 or packed.dtype not in (np.int16, np.uint16):
        raise ValueError("trellis must be int16/uint16 [In/16, Out/16, 16*bpw]")
    k, n, rate_x2 = _exl3_shape(packed.shape[0] * 16, packed.shape[1] * 16, packed.shape[2] / 16)
    return (np.require(packed, requirements=("C", "A")),
            _exl3_vector(suh, k, "suh"), _exl3_vector(svh, n, "svh"),
            None if out_scales is None else _exl3_vector(out_scales, n, "out_scales")), k, n, rate_x2


class VulkanBackend:
    """Standalone kernels and a synchronous resident MoE path.

    Results follow the input's array family. NumPy clients don't need MLX;
    MLX inputs cross the host boundary (there is no zero-copy interop).
    """

    name = "vulkan"

    def __init__(self, library_path: str | os.PathLike | None = None,
                 spv_dir: str | os.PathLike | None = None, *, enable_batch_graph: bool = True,
                 enable_full_graph: bool = True, enable_indexed_moe: bool = True):
        self.enable_batch_graph = enable_batch_graph
        self.enable_full_graph = enable_full_graph
        self.enable_indexed_moe = enable_indexed_moe
        self._library_path = library_path
        self._spv_dir = spv_dir
        self._active: tuple[C.CDLL, str] | None = None
        self.unavailable_reason: str | None = None

    def _paths(self) -> tuple[Path, Path]:
        filename = {"darwin": "libzord_vk.dylib", "win32": "zord_vk.dll"}.get(
            sys.platform, "libzord_vk.so"
        )
        configured = self._library_path or os.environ.get("ZORD_VK_LIBRARY")
        if configured:
            library = Path(configured).expanduser().resolve()
        else:
            prefix = _ROOT / "zig-out"
            candidates = (prefix / "lib" / filename, prefix / "bin" / filename)
            library = next((p for p in candidates if p.is_file()), candidates[0]).resolve()
        if not library.is_file():
            raise RuntimeError(f"Vulkan compute library not found: {library}")
        configured_spv = self._spv_dir or os.environ.get("ZORD_VK_SPV_DIR")
        if configured_spv:
            shaders = Path(configured_spv).expanduser().resolve()
        else:
            candidates_spv = (library.parent / "spv", library.parent.parent / "spv")
            shaders = next((p for p in candidates_spv if p.is_dir()), candidates_spv[0]).resolve()
        if not shaders.is_dir():
            raise RuntimeError(f"Vulkan shader directory not found: {shaders}")
        return library, shaders

    def _context(self) -> tuple[C.CDLL, str]:
        if self._active is not None:
            return self._active
        with _LOCK:
            if self._active is not None:
                return self._active
            library, shaders = self._paths()
            context = _CONTEXTS.get(library)
            if context is not None:
                lib, active_shaders, name = context
                if active_shaders != shaders:
                    raise RuntimeError(f"{library} is already initialized with {active_shaders}")
                self._active = (lib, name)
                return self._active
            try:
                lib = C.CDLL(str(library))
                _bind(lib)
            except (OSError, AttributeError) as exc:
                raise RuntimeError(f"Cannot load Vulkan compute library {library}: {exc}") from exc
            _check(lib, "init", lib.zord_vk_init(os.fsencode(shaders)))
            try:
                buf = C.create_string_buffer(256)
                _check(lib, "device_name", lib.zord_vk_device_name(buf, len(buf)))
                name = buf.value.decode(errors="replace")
            except Exception:
                lib.zord_vk_shutdown()
                raise
            _CONTEXTS[library] = (lib, shaders, name)
            self._active = (lib, name)
            return self._active

    def is_available(self) -> bool:
        """Whether the library and shaders initialize on a usable device."""
        try:
            self._context()
        except RuntimeError as exc:
            self.unavailable_reason = str(exc)
            return False
        self.unavailable_reason = None
        return True

    def device_info(self) -> dict[str, str | int | tuple[int, int, int]]:
        """Report physical-device limits; older libraries only report the device name.

        Workgroup size is (x, y, z). Device-local bytes are total heap capacity,
        not free memory or a dedicated VRAM size on unified-memory devices.
        """
        lib, name = self._context()
        info: dict[str, str | int | tuple[int, int, int]] = {"backend": self.name, "device_name": name}
        query = getattr(lib, "zord_vk_device_info", None)
        if query is None:
            return info
        raw = _DeviceInfo()
        _check(lib, "device_info", query(C.byref(raw), C.sizeof(raw)))
        version = raw.api_version
        info.update(
            device_name=raw.device_name.decode(errors="replace"),
            vendor_id=raw.vendor_id,
            api_version=f"{(version >> 22) & 0x7f}.{(version >> 12) & 0x3ff}.{version & 0xfff}",
            max_workgroup_size=tuple(raw.max_workgroup_size),
            max_workgroup_invocations=raw.max_workgroup_invocations,
            max_shared_memory_bytes=raw.max_shared_memory_bytes,
            device_local_bytes=raw.device_local_bytes,
        )
        if raw.subgroup_size:
            info["subgroup_size"] = raw.subgroup_size
        return info

    def device_caps(self) -> dict[str, bool | int | str]:
        """Report hardware availability, not whether the shaders use that feature."""
        lib, _ = self._context()
        flags, subgroup = C.c_uint32(), C.c_uint32()
        tag = C.create_string_buffer(64)
        _check(lib, "device_caps", lib.zord_vk_device_caps(
            C.byref(flags), C.byref(subgroup), tag, len(tag)
        ))
        return {
            "cooperative_matrix": bool(flags.value & 1),
            "cooperative_matrix_compute": bool(flags.value & 2),
            "full_graph_bindings": bool(flags.value & 4),
            "rms_projection": bool(flags.value & 8),
            "fused_moe_in_sram": bool(flags.value & 16),
            "fused_moe_in_sram_exl3": bool(flags.value & 32),
            "fused_moe_in_sram_exl3_split": bool(flags.value & 64),
            "fused_moe_indexed_affine": bool(flags.value & 128),
            "fused_moe_indexed_exl3": bool(flags.value & 256),
            "subgroup_size": subgroup.value,
            "runtime_tag": tag.value.decode("ascii"),
        }

    def upload_bytes(self, data) -> int:
        """Copy a buffer-protocol object into a persistent GPU buffer, verbatim."""
        view = memoryview(data)
        if not view.c_contiguous:
            view = memoryview(view.tobytes())
        arr = np.frombuffer(view.cast("B"), dtype=np.uint8)
        size = _nbytes(arr.size)
        with _LOCK:
            lib, _ = self._context()
            handle = lib.zord_vk_upload_bytes(arr.ctypes.data, size)
            _check(lib, "upload_bytes", int(handle == 0))
            return handle

    def supports_resident_projections(self) -> bool:
        lib, _ = self._context()
        return hasattr(lib, "zord_vk_create")

    def buf_create(self, array) -> int:
        """Upload a contiguous row-major copy, verbatim, into the shared context.

        Use the element layout required by the consuming kernel; this does not
        quantize, pack or cast weights. Release the returned ID with buf_destroy.
        """
        arr = _buffer_input(array)
        return self._buf_allocate("buf_create", arr.ctypes.data, _nbytes(arr.nbytes))

    def _buf_allocate(self, op, *args):
        with _LOCK:
            lib, _ = self._context()
            buf_id = _entry(lib, op)(_entry(lib, "context_handle")(), *args)
            _check(lib, op, int(buf_id == 0))
            return buf_id

    def buf_create_empty(self, nbytes: int) -> int:
        """Allocate scratch storage; do not read before writing it."""
        return self._buf_allocate("buf_create_empty", _nbytes(nbytes))

    def _context_dispatch(self, op, *args):
        with _LOCK:
            lib, _ = self._context()
            ctx = _entry(lib, "context_handle")()
            _check(lib, op, _entry(lib, op)(ctx, *args))

    def buf_write(self, buf_id: int, data, *, offset: int = 0) -> None:
        """Copy bytes into an existing buffer at the given byte offset."""
        arr = _buffer_input(data)
        self._context_dispatch("buf_write", _handle(buf_id), arr.ctypes.data,
                               _nbytes(arr.nbytes), _offset(offset))

    def buf_read(self, buf_id: int, nbytes: int, *, offset: int = 0) -> bytes:
        """Read bytes from a resident buffer after its producing batch completes."""
        out = np.empty(_nbytes(nbytes), dtype=np.uint8)
        self.buf_read_into(buf_id, out, offset=offset)
        return out.tobytes()

    def buf_read_into(self, buf_id: int, out: np.ndarray, *, offset: int = 0) -> None:
        if (not isinstance(out, np.ndarray) or out.dtype.hasobject
                or not out.flags.c_contiguous or not out.flags.writeable):
            raise ValueError("Vulkan buffer read requires a writable contiguous NumPy array")
        self._context_dispatch("buf_read", _handle(buf_id), out.ctypes.data,
                               _nbytes(out.nbytes), _offset(offset))

    def buf_destroy(self, buf_id: int) -> None:
        """Release an ID in this backend's active context."""
        self._context_dispatch("buf_destroy", _handle(buf_id))

    def stats(self) -> dict[str, int]:
        """Monotonic counters for the active context, shared by backend wrappers."""
        submits, dispatches = C.c_uint64(), C.c_uint64()
        self._context_dispatch("stats", C.byref(submits), C.byref(dispatches))
        return {"total_submits": submits.value, "total_batched_dispatches": dispatches.value}

    def supports_batch_graph(self) -> bool:
        lib, _ = self._context()
        return self.enable_batch_graph and hasattr(lib, "zord_vk_batch_pointwise")

    def supports_full_graph(self) -> bool:
        if not self.enable_full_graph or not self.supports_batch_graph():
            return False
        lib, _ = self._context()
        return all(
            hasattr(lib, "zord_vk_batch_" + op) for op in (
                "gdn_decode_step", "gdn_conv", "fused_rmsnorm_gated_sigmoid", "rope_mrope",
                "kv_append", "sdpa_decode", "sdpa_stream", "silu_mul_or_add", "topk_router", "tensor_copy",
                "rmsnorm_per_row", "feature_mix", "mla_pack", "fwht64_signed",
            )
        ) and self.device_caps()["full_graph_bindings"]

    def supports_operation_groups(self) -> tuple[bool, bool]:
        """Whether the loaded library and device can record RMS/GEMV and SRAM experts."""
        lib, _ = self._context()
        caps = self.device_caps()
        return (caps.get("rms_projection", False) and all(hasattr(lib, "zord_vk_batch_" + op) for op in
                                                          ("rmsnorm_gemv_bf16", "rmsnorm_qmm_affine")),
                caps.get("fused_moe_in_sram", False) and hasattr(lib, "zord_vk_batch_fused_moe_in_sram"))

    def supports_hc_down_inject(self) -> bool:
        """Whether the optional packed HC batch entry and shader are installed."""
        if not self.supports_batch_graph():
            return False
        lib, _ = self._context()
        return (hasattr(lib, "zord_vk_batch_hc_gated_residual_concat")
                and (self._paths()[1] / "hc_gated_residual_concat.spv").is_file())

    def supports_lm_head_argmax(self) -> bool:
        lib, _ = self._context()
        return hasattr(lib, "zord_vk_batch_lm_head_argmax_bf16")

    def supports_exl3_epilogue(self) -> bool:
        lib, _ = self._context()
        return hasattr(lib, "zord_vk_batch_exl3_mul1_qmm_epilogue")

    def supports_fused_moe_exl3(self) -> tuple[bool, bool]:
        lib, _ = self._context()
        if not hasattr(lib, "zord_vk_batch_fused_moe_in_sram_exl3"):
            return False, False
        caps = self.device_caps()
        return caps["fused_moe_in_sram_exl3"], caps["fused_moe_in_sram_exl3_split"]

    def supports_indexed_moe(self) -> tuple[bool, bool]:
        if not self.enable_indexed_moe or not self.supports_full_graph():
            return False, False
        lib, _ = self._context()
        caps = self.device_caps()
        if not all(hasattr(lib, "zord_vk_" + s) for s in ("storage_buffer_limits", "buf_weight_view")):
            return False, False
        return tuple(caps.get(op, False) and hasattr(lib, "zord_vk_batch_" + op) for op in
                     ("fused_moe_indexed_affine", "fused_moe_indexed_exl3"))

    def storage_buffer_limits(self) -> tuple[int, int]:
        size, alignment = C.c_uint32(), C.c_size_t()
        self._context_dispatch("storage_buffer_limits", C.byref(size), C.byref(alignment))
        return size.value, alignment.value

    def buf_weight_view(self, base: int, nbytes: int, *, offset: int) -> int:
        """Immutable descriptor slice; destroy it before releasing its base slab."""
        return self._buf_allocate("buf_weight_view", _handle(base), _nbytes(nbytes), _offset(offset))

    @contextmanager
    def batch(self):
        """Record Vulkan dispatches; submit once on normal exit, abort on error.

        Only use the yielded recorder within this context and from its owning
        thread. Buffer allocation, transfers and host kernels belong outside it.
        Insert ``barrier()`` at producer/consumer boundaries.
        """
        with _LOCK:
            self._context_dispatch("batch_begin")
            recorder = VulkanBatch(self)
            try:
                yield recorder
                self._context_dispatch("batch_submit")
            except BaseException:
                with suppress(RuntimeError):
                    self._context_dispatch("batch_abort")
                raise
            finally:
                recorder._active = False

    def resident_buffer_count(self) -> int:
        """Live persistent buffers in the shared context, including legacy ones."""
        lib, _ = self._context()
        return _entry(lib, "buf_count")(_entry(lib, "context_handle")())

    def alloc(self, nbytes: int) -> int:
        """Allocate uninitialized device storage; the caller owns the handle."""
        size = _nbytes(nbytes)
        with _LOCK:
            lib, _ = self._context()
            handle = lib.zord_vk_alloc(size)
            _check(lib, "alloc", int(handle == 0))
            return handle

    def download_bytes(self, handle: int, nbytes: int) -> bytes:
        handle = _handle(handle)
        size = _nbytes(nbytes)
        out = np.empty(size, dtype=np.uint8)
        self._dispatch("download_bytes", handle, out, C.c_size_t(size))
        return out.tobytes()

    def free(self, handle: int) -> None:
        with _LOCK:
            lib, _ = self._context()
            lib.zord_vk_free(_handle(handle))

    def moe_expert_forward_resident(self, x, handles, hidden_size: int, intermediate_size: int,
                                    gu_bits: int, dn_bits: int, group_size: int):
        """Run one expert on all M input rows, with all weights already on the GPU.

        Handle order: gate/up packed weights, scales, biases, down packed
        weights, scales, biases, and the shared 64-element float32 signs vector.
        """
        h, inter, gu, dn, gs = map(operator.index, (
            hidden_size, intermediate_size, gu_bits, dn_bits, group_size
        ))
        if h <= 0 or inter <= 0 or h % 64 or inter % 64:
            raise ValueError("Resident MoE requires positive hidden/intermediate multiples of 64")
        if gu not in (2, 3, 4) or dn not in (2, 3, 4) or gs not in (32, 64):
            raise ValueError("Resident MoE requires 2/3/4-bit projections and group_size 32/64")
        handles = tuple(map(_handle, handles))
        if len(handles) != 7:
            raise ValueError("Resident MoE requires seven buffer handles")
        xf = _float_input(x)
        if xf.ndim != 2 or xf.shape[1] != h:
            raise ValueError("Resident MoE input must have shape [M, hidden_size]")
        out = np.empty_like(xf)
        if xf.size:
            self._dispatch("moe_expert_forward_resident", *handles, xf, out,
                           xf.shape[0], h, inter, gu, dn, gs)
        return _return_like(out, x)

    def _dispatch(self, name: str, *args) -> None:
        native_args = []
        for arg in args:
            if isinstance(arg, np.ndarray):
                native_args.append(arg.ctypes.data_as(C.c_void_p))
            elif isinstance(arg, (int, np.integer)) and not 0 <= arg <= 2**31 - 1:
                raise ValueError("Vulkan dimension is out of the signed 32-bit ABI range")
            else:
                native_args.append(arg)
        with _LOCK:
            lib, _ = self._context()
            _check(lib, name, _entry(lib, name)(*native_args))

    def fwht64_signed(self, x, signs):
        xf, sf = _float_input(x), _float_input(signs)
        if not xf.ndim or xf.shape[-1] % 64 or sf.shape != (64,):
            raise ValueError("FWHT needs a last dimension divisible by 64 and 64 signs")
        out = np.empty(xf.shape, dtype=np.float32)
        if out.size:
            self._dispatch("fwht64_signed", xf, sf, out, xf.size // 64)
        return _return_like(out, x)

    def fused_swiglu(self, gu):
        gf = _float_input(gu)
        if not gf.ndim or gf.shape[-1] % 2:
            raise ValueError("SwiGLU needs an even last dimension")
        inter = gf.shape[-1] // 2
        out = np.empty((*gf.shape[:-1], inter), dtype=np.float32)
        if out.size:
            self._dispatch("fused_swiglu", gf, out, out.size // inter, inter)
        return _return_like(out, gu)

    def rmsnorm_gated_sigmoid(self, x, gate, w, eps: float = 1e-6):
        xf, gf, wf = _float_input(x), _float_input(gate), _float_input(w)
        if not xf.ndim or not xf.shape[-1] or gf.shape != xf.shape or wf.shape != xf.shape[-1:]:
            raise ValueError("RMSNorm needs x and gate of equal shape and one weight per column")
        eps = C.c_float(eps).value
        if not math.isfinite(eps) or eps < 0:
            raise ValueError("eps must be nonnegative and finite in float32")
        out = np.empty(xf.shape, dtype=np.float32)
        dim = xf.shape[-1]
        if out.size:
            self._dispatch("rmsnorm_gated_sigmoid", xf, gf, wf, out, xf.size // dim, dim, eps)
        return _return_like(out, x)

    def rmsnorm(self, x, w, eps: float = 1e-6, *, add_one: bool = False):
        """FP32 RMSNorm over the last dimension, with optional Qwen4 weight shift."""
        xf, wf = _float_input(x), _float_input(w)
        if not xf.ndim or not xf.shape[-1] or wf.shape != xf.shape[-1:]:
            raise ValueError("RMSNorm needs one weight per input column")
        eps = C.c_float(eps).value
        if not math.isfinite(eps) or eps < 0:
            raise ValueError("eps must be nonnegative and finite in float32")
        if add_one not in (False, True):
            raise ValueError("add_one must be 0 or 1")
        out = np.empty_like(xf)
        if out.size:
            dim = xf.shape[-1]
            self._dispatch("rmsnorm", xf, wf, out, xf.size // dim, dim, eps, int(add_one))
        return _return_like(out, x)

    def rope_mrope(self, x, frequencies, rot_dim: int, *, axis_map=None):
        """Split-half partial RoPE on [heads, seq, dim].

        `frequencies` contains radian phases [seq, rot_dim/2], or three such
        tables [3, seq, rot_dim/2] for T/H/W. In the latter case `axis_map`
        selects the axis per channel (default: cyclic T/H/W interleave).
        """
        xf, phase = _float_input(x), _float_input(frequencies)
        rot_dim = operator.index(rot_dim)
        if xf.ndim != 3 or not all(xf.shape):
            raise ValueError("RoPE expects a nonempty [heads, seq, dim] input")
        heads, seq, width = xf.shape
        if not 0 < rot_dim <= width or rot_dim % 2:
            raise ValueError("rot_dim must be positive, even, and at most dim")
        half = rot_dim // 2
        axes = None
        multi = phase.shape == (3, seq, half)
        if multi:
            axes = np.arange(half) % 3 if axis_map is None else np.asarray(axis_map)
            if axes.shape != (half,) or axes.dtype.kind not in "iu" or (axes < 0).any() or (axes > 2).any():
                raise ValueError("axis_map must select T/H/W for each rotary channel")
            axes = np.require(axes, dtype=np.uint32, requirements=("C", "A"))
        elif phase.shape != (seq, half) or axis_map is not None:
            raise ValueError("frequencies must be [seq, rot_dim/2] or [3, seq, rot_dim/2]")
        out = np.empty_like(xf)
        self._dispatch("rope_mrope", xf, phase, axes, out, heads, seq, width, rot_dim, int(multi))
        return _return_like(out, x)

    def sdpa_decode(self, q, k, v, scale: float | None = None):
        """FP32 single-token GQA/MHA; pass only the active K/V prefix.

        Q [H, D], K [Hkv, S, D], V [Hkv, S, Dv], optionally all with a
        leading batch dimension. Values must have 1–1024 columns.
        """
        qf, kf, vf = _float_input(q), _float_input(k), _float_input(v)
        if qf.ndim not in (2, 3) or kf.ndim != qf.ndim + 1 or vf.ndim != kf.ndim:
            raise ValueError("SDPA expects Q [H,D] and K/V [Hkv,S,D or Dv], optionally batched")
        heads, width = qf.shape[-2:]
        kv_heads, seq, key_width = kf.shape[-3:]
        dv = vf.shape[-1]
        if (not all(qf.shape) or not kv_heads or not seq or width != key_width or heads % kv_heads
                or qf.shape[:-2] != kf.shape[:-3] or vf.shape[:-1] != kf.shape[:-1] or not 1 <= dv <= 1024):
            raise ValueError("Invalid SDPA dimensions or query-to-KV head ratio")
        scale = C.c_float(width ** -0.5 if scale is None else scale).value
        if not math.isfinite(scale):
            raise ValueError("scale must be finite in float32")
        out = np.empty((*qf.shape[:-1], dv), dtype=np.float32)
        batch = qf.shape[0] if qf.ndim == 3 else 1
        self._dispatch("sdpa_decode", qf, kf, vf, out, batch, heads, kv_heads, seq, width, dv, scale)
        return _return_like(out, q)

    def _dense_dispatch(self, name, x, out, weights, *params):
        n, k = out.shape[-1], x.shape[-1]
        x_rows, y_rows = x.reshape(-1, k), out.reshape(-1, n)
        rows = min(len(x_rows), 65535, max(1, _DENSE_TILE_BYTES // (k * x.itemsize)))
        # Tile large vocabularies and long prefills without requiring a storage
        # buffer big enough for a whole projection matrix or activation tensor.
        cols = min(n, *[max(1, _DENSE_TILE_BYTES // a[0].nbytes) for a in weights],
                   max(1, _DENSE_TILE_BYTES // (rows * out.itemsize)))
        for i in range(0, len(x_rows), rows):
            x_tile, y_tile = x_rows[i:i + rows], y_rows[i:i + rows]
            for j in range(0, n, cols):
                dst = y_tile[:, j:j + cols]
                tile = dst if dst.flags.c_contiguous else np.empty(dst.shape, dtype=np.float32)
                self._dispatch(name, x_tile, *(a[j:j + cols] for a in weights), tile,
                               len(x_tile), dst.shape[1], k, *params)
                if tile is not dst:
                    dst[...] = tile

    def gemv_bf16(self, x, weights):
        """FP32 projection of [..., K] by BF16 [N, K], returning [..., N].

        Weights can be BF16 arrays, raw uint16 BF16 words, or already packed
        uint32 [N, ceil(K/2)] (low half first, each row padded independently).
        """
        xf = _float_input(x)
        if not xf.ndim or not xf.shape[-1]:
            raise ValueError("GEMV needs an input with a positive last dimension")
        k = xf.shape[-1]
        packed = _packed_bf16(weights, k)
        out = np.empty((*xf.shape[:-1], packed.shape[0]), dtype=np.float32)
        if out.size:
            self._dense_dispatch("gemv_bf16", xf, out, (packed,))
        return _return_like(out, x)

    def lm_head_argmax_bf16(self, x, weights, *, rounding="float32"):
        """Return a scalar int32 from one row and a packed BF16 vocabulary matrix."""
        xf = _single_row(x)
        w = _packed_bf16(weights, xf.size)
        out = np.empty((), dtype=np.int32)
        self._dispatch("lm_head_argmax_bf16", xf, w, out, xf.size, len(w), _typed_mode(rounding))
        return _return_like(out, x)

    def lm_head_argmax_affine(self, x, weights, scales, biases, *, bits, group_size=64,
                              metadata_dtype="float16", rounding="float32"):
        """Return a scalar int32 directly from one row and 4/6/8-bit affine weights."""
        xf = _single_row(x)
        if bits not in (4, 6, 8):
            raise ValueError("lm_head argmax affine bits must be 4, 6 or 8")
        packed, modes = _packed_affine(weights, scales, biases, xf.size, bits, group_size, metadata_dtype)
        out = np.empty((), dtype=np.int32)
        self._dispatch("lm_head_argmax_affine", xf, *packed, out, xf.size, len(packed[0]),
                       _typed_mode(rounding), bits, group_size, *modes)
        return _return_like(out, x)

    def _rms_projection(self, name, x, xf, norm, packed, eps, add_one, rounding, *params):
        norm = _float_input(norm)
        k, n = xf.shape[-1], packed[0].shape[0]
        if norm.shape != (k,) or not 0 < k <= 4096:
            raise ValueError("Fused RMS projection requires norm weights [K] with K in 1..4096")
        out = np.empty((*xf.shape[:-1], n), dtype=np.float32)
        mode = _typed_mode(rounding)
        if out.size:
            self._dispatch(name, xf, norm, *packed, out, xf.size // k, k, n, eps, int(add_one), mode, *params)
        return _return_like(out, x)

    def rmsnorm_gemv_bf16(self, x, norm, weights, eps=1e-6, *, add_one=False, rounding="float32"):
        """RMS-normalize [..., K] in SRAM, then project by BF16 [N, K]; output FP32."""
        xf = _float_input(x)
        if not xf.ndim:
            raise ValueError("Fused RMS projection requires a vector")
        packed = _packed_bf16(weights, xf.shape[-1])
        return self._rms_projection("rmsnorm_gemv_bf16", x, xf, norm, (packed,), eps, add_one, rounding)

    def rmsnorm_qmm_affine(self, x, norm, weights, scales, biases, eps=1e-6, *, add_one=False,
                           bits=8, group_size=64, metadata_dtype="float16", rounding="float32"):
        """RMS-normalize in SRAM, then project by packed 4/6/8-bit affine weights; output FP32."""
        xf = _float_input(x)
        bits, group_size = operator.index(bits), operator.index(group_size)
        if not xf.ndim or bits not in (4, 6, 8):
            raise ValueError("Fused RMS QMM requires a vector and 4/6/8-bit weights")
        packed, modes = _packed_affine(weights, scales, biases, xf.shape[-1], bits, group_size, metadata_dtype)
        return self._rms_projection("rmsnorm_qmm_affine", x, xf, norm, packed, eps, add_one, rounding,
                                    bits, group_size, *modes)

    def fused_moe_in_sram(self, x, gate_up, down, *, gu_bits, dn_bits, gu_group=64, dn_group=64,
                          gu_metadata="float16", dn_metadata="float16", down_signs=None,
                          router_weight=1.0, rounding=_EXPERT_FP32):
        """Run one selected affine expert and scale its contribution, without intermediate buffers.

        Each projection is a (packed uint32, scales, biases) triple. For HERO,
        pass an already-rotated x and the down transform's 64 signs. Use the
        batch variant to accumulate top-k experts into the same output in order.
        """
        xf = _float_input(x)
        if not xf.ndim or not xf.size or xf.size != xf.shape[-1]:
            raise ValueError("Fused SRAM expert requires one nonempty token")
        k = xf.shape[-1]
        gu, gm = _packed_affine(*gate_up, k, gu_bits, gu_group, gu_metadata)
        mid, rem = divmod(gu[0].shape[0], 2)
        if rem or not 0 < mid <= 2048:
            raise ValueError("Fused expert gate_up must have 2*I rows, with I in 1..2048")
        dn, dm = _packed_affine(*down, mid, dn_bits, dn_group, dn_metadata)
        n = dn[0].shape[0]
        signs = None if down_signs is None else _float_input(down_signs)
        if signs is not None and signs.shape != (64,):
            raise ValueError("HERO signs must be a vector of 64 elements")
        router = np.array([float(router_weight)], dtype=np.float32)
        config = _expert_config(k, mid, n, (gu_bits, gu_group), (dn_bits, dn_group), gm, dm,
                                rotate=signs is not None, weighted=True, accumulate=False, rank=0, rounding=rounding)
        out = np.empty((*xf.shape[:-1], n), dtype=np.float32)
        self._dispatch("fused_moe_in_sram", xf, *gu, *dn, signs, router, out, C.byref(config))
        return _return_like(out, x)

    def fused_moe_in_sram_exl3(self, x_rot, gate_up, down, *, up=None, x_up_rot=None,
                               router_weight=1.0, rounding=_EXL3_EXPERT_FP32):
        """Run one EXL3 expert from already-rotated input, with no global SwiGLU buffer.

        Each projection is ``(trellis, suh, svh[, out_scales])``. For split
        Gate/Up, pass the separate ``up`` projection and its rotated input.
        """
        x = _single_row(x_rot)
        gu, k, gu_n, gu_rate = _exl3_weights(*gate_up)
        dn, mid, n, dn_rate = _exl3_weights(*down)
        if x.size != k or gu_n != mid * (2 if up is None else 1):
            raise ValueError("EXL3 expert gate/up shape does not match input and down projection")
        router = np.array([router_weight], dtype=np.float32)
        arrays = (x, gu[0], gu[2], gu[3], *dn, router)
        up_rate, up_scaled = None, False
        if up is not None:
            u, up_k, up_n, up_rate = _exl3_weights(*up)
            xu = _single_row(x_up_rot)
            if (up_k, up_n) != (k, mid) or xu.size != k:
                raise ValueError("Separate up must match gate shape and accept one rotated row")
            arrays += (xu, u[0], u[2], u[3])
            up_scaled = u[3] is not None
        cfg = _exl3_expert_config(k, mid, n, gu_rate, dn_rate, up_rate, gu_scaled=gu[3] is not None,
                                 dn_scaled=dn[3] is not None, up_scaled=up_scaled, weighted=True,
                                 accumulate=False, rank=0, rounding=rounding)
        pointers = (C.c_void_p * 13)(*(None if a is None else a.ctypes.data for a in arrays))
        out = np.empty((*x.shape[:-1], n), dtype=np.float32)
        self._dispatch("fused_moe_in_sram_exl3", pointers, out, C.byref(cfg))
        return _return_like(out, x_rot)

    @staticmethod
    def _resident_shape(x, n):
        xf, n = _float_input(x), operator.index(n)
        if not xf.ndim or not 0 < xf.shape[-1] < 2**31 or not 0 < n < 2**31:
            raise ValueError("Resident projection requires positive K and N within int32 range")
        return xf, xf.shape[-1], n

    def _resident_projection(self, name, x, xf, k, n, ids, *params):
        out = np.empty((*xf.shape[:-1], n), dtype=np.float32)
        if out.size:
            lib, _ = self._context()
            ctx = _handle(_entry(lib, "context_handle")())
            x_rows, y_rows = xf.reshape(-1, k), out.reshape(-1, n)
            # Keep each activation tile within the guaranteed descriptor/workgroup
            # limits without re-uploading or slicing the resident weights.
            rows = min(65535, max(1, _DENSE_TILE_BYTES // (max(k, n) * xf.itemsize)))
            for i in range(0, len(x_rows), rows):
                x_tile, y_tile = x_rows[i:i + rows], y_rows[i:i + rows]
                self._dispatch(name, ctx, x_tile, *ids, y_tile, len(x_tile), k, n, *params)
        return _return_like(out, x)

    def gemv_bf16_resident(self, x, w_id, *, N):
        """FP32 projection by resident packed uint32 [N, ceil(K/2)] BF16 weights."""
        xf, k, n = self._resident_shape(x, N)
        return self._resident_projection("gemv_bf16_resident", x, xf, k, n, (_handle(w_id),))

    def qmm_dense_affine_resident(self, x, w_id, scales_id, biases_id, *, N, bits, group_size,
                                  metadata_dtype=None):
        """FP32 projection by resident MLX uint32 affine weights (2/3/4/6/8 bits).

        FP16/FP32 metadata is inferred from size; pass metadata_dtype='bfloat16'
        for raw BF16 words. Metadata shape is [N, K//group_size], unpadded.
        """
        xf, k, n = self._resident_shape(x, N)
        bits, group_size = operator.index(bits), operator.index(group_size)
        if bits not in (2, 3, 4, 6, 8) or group_size not in (32, 64) or k % group_size:
            raise ValueError("Resident affine QMM needs 2/3/4/6/8 bits and K divisible by group_size 32/64")
        if metadata_dtype not in (None, "bfloat16"):
            raise ValueError("Resident affine metadata_dtype must be None (FP16/FP32) or bfloat16")
        op = "qmm_dense_affine_resident_bf16" if metadata_dtype == "bfloat16" else "qmm_dense_affine_resident"
        return self._resident_projection(op, x, xf, k, n,
                                         tuple(map(_handle, (w_id, scales_id, biases_id))), bits, group_size)

    def qmm_dense_affine(self, x, weights, scales, biases, *, group_size: int = 64,
                         bits: int = 8, metadata_dtype: str = "float16"):
        """Project [..., K] using MLX affine weights; accumulate in FP32.

        `metadata_dtype` only describes raw uint16 inputs. Floating arrays
        carry their own FP16/BF16/FP32 dtype. MLX output follows dtype promotion;
        NumPy output is FP32, as in the native ABI.
        """
        group_size, bits = operator.index(group_size), operator.index(bits)
        if bits not in (2, 3, 4, 6, 8) or group_size not in (32, 64):
            raise ValueError("Dense affine QMM requires 2/3/4/6/8 bits and group_size 32/64")
        if metadata_dtype not in ("float16", "bfloat16"):
            raise ValueError("metadata_dtype must be float16 or bfloat16")
        xf, w = _float_input(x), np.asarray(weights)
        if (not xf.ndim or not xf.shape[-1] or xf.shape[-1] % group_size
                or w.ndim != 2 or not w.shape[0] or w.dtype != np.uint32
                or w.shape[1] != xf.shape[-1] * bits // 32):
            raise ValueError("Invalid dense QMM input or packed uint32 weight shape")
        n, k = w.shape[0], xf.shape[-1]
        s, smode = _affine_meta(scales, "scales", metadata_dtype)
        b, bmode = _affine_meta(biases, "biases", metadata_dtype)
        if s.shape != (n, k // group_size) or b.shape != s.shape:
            raise ValueError("Dense QMM needs one scale and bias per row/group")
        out = np.empty((*xf.shape[:-1], n), dtype=np.float32)
        if out.size:
            self._dense_dispatch("qmm_dense_affine", xf, out,
                                 (np.require(w, requirements=("C", "A")), s, b),
                                 group_size, bits, smode, bmode)
        mx = _mlx_for(x)
        if mx is None:
            return out
        dtypes = (mx.float16, mx.bfloat16, mx.float32)
        return mx.array(out).astype(mx.result_type(x, dtypes[smode], dtypes[bmode]))

    def hc_gated_residual(self, hyper_input, hc_norm_w, w_down, w_up, w_inject=None,
                          hc_count: int = 4, hidden_size: int | None = None, eps: float = 1e-6, *,
                          rounding: tuple[str, str, str] | None = None):
        """Single-dispatch four-stream Qwen4 HC. Preserve the original h_prev.

        With FP32 storage, specify the activation, down-dot, and injection-dot
        precision explicitly to mirror a low-precision source model.
        """
        x, norm, down, up = map(_float_input, (hyper_input, hc_norm_w, w_down, w_up))
        width = x.shape[-1] if x.ndim else 0
        hidden = width // 4 if hidden_size is None else operator.index(hidden_size)
        if hc_count != 4 or hidden <= 0 or width != 4 * hidden:
            raise ValueError("Vulkan HC requires four equally sized streams")
        rank = down.shape[0] if down.ndim else 0
        inj = None if w_inject is None else _float_input(w_inject)
        if (not 0 < rank <= 1024 or down.shape != (rank, width) or up.shape != (width, rank)
                or norm.shape not in ((hidden,), (width,)) or (inj is not None and inj.shape != (4, width))):
            raise ValueError("Invalid HC norm, projection or injection shape")
        eps = C.c_float(eps).value
        if not math.isfinite(eps) or eps < 0:
            raise ValueError("eps must be nonnegative and finite in float32")
        mx = _mlx_for(hyper_input)
        dtype = hyper_input.dtype if mx is not None else np.asarray(hyper_input).dtype

        def dot_mode(weight):
            if weight is None:
                return 0
            if mx is not None and _mlx_for(weight) is not None:
                return _precision(mx.result_type(hyper_input, weight))
            return _precision(np.result_type(x if mx is not None else dtype, np.asarray(weight)))

        modes = ((_precision(dtype), dot_mode(w_down), dot_mode(w_inject)) if rounding is None
                 else _rounding_modes(rounding))
        out = np.empty((*x.shape[:-1], hidden + (4 if inj is not None else 0)), dtype=np.float32)
        if out.size:
            self._dispatch("hc_gated_residual", x, norm, down, up, inj, out, x.size // width,
                           hidden, rank, int(norm.size == hidden), *modes, eps)
        collapsed = _return_like(np.ascontiguousarray(out[..., :hidden]), hyper_input)
        if mx is not None:
            collapsed = collapsed.astype(dtype)
        if inj is None:
            return collapsed
        return collapsed, hyper_input, _return_like(np.ascontiguousarray(out[..., hidden:]), hyper_input)

    # Metal's existing public functions use the "fused" prefix for this kernel.
    fused_rmsnorm_gated_sigmoid = rmsnorm_gated_sigmoid

    def gdn_decode_step(self, q, k, v, a, b, A_log, dt_bias, rec_state=None, *,
                        rounding: tuple[str, str, str] | None = None):
        """One fused GDN token, including normalization of raw Q/K.

        Q/K: [B,1,Hk,Dk]; V: [B,1,Hv,Dv]; A/B: [B,1,Hv]; parameters: [Hv].
        State is [B,Hv,Dv,Dk] or None. Returns fresh FP32 NumPy arrays;
        BF16/FP16 Q/K and gates preserve their input precision in the recurrence.
        FP32 storage may override rounding at Q/K, A + dt_bias, and B.
        """
        if rounding is None:
            qmode, kmode = (_precision(getattr(value, "dtype", None)) for value in (q, k))
            if qmode != kmode:
                raise ValueError("GDN q and k must have matching precision")
            mx = _mlx_for(a)
            if mx is not None and _mlx_for(dt_bias) is not None:
                amode = _precision(mx.result_type(a, dt_bias))
            elif mx is None and _mlx_for(dt_bias) is None:
                amode = _precision(np.result_type(np.asarray(a).dtype, np.asarray(dt_bias).dtype))
            else:
                ma, md = (_precision(getattr(value, "dtype", None)) for value in (a, dt_bias))
                amode = ma if ma == md else 0
            bmode = _precision(getattr(b, "dtype", None))
        else:
            qmode, amode, bmode = _rounding_modes(rounding)
        precision = qmode | (amode << 2) | (bmode << 4)
        args = tuple(_float_input(x) for x in (q, k, v, a, b, A_log, dt_bias))
        qf, kf, vf, af, bf, lf, df = args
        if qf.ndim != 4 or qf.shape[1] != 1 or kf.shape != qf.shape:
            raise ValueError("GDN q and k must have matching shape [B,1,Hk,Dk]")
        batch, _, hk, dk = qf.shape
        if vf.ndim != 4 or vf.shape[:2] != (batch, 1):
            raise ValueError("GDN v must have shape [B,1,Hv,Dv]")
        hv, dv = vf.shape[2:]
        dims = batch, hk, hv, dk, dv
        if not all(0 < d < 2**31 for d in dims) or hv % hk or dk > 1024:
            raise ValueError("GDN requires positive dimensions, Hv divisible by Hk and Dk <= 1024")
        if af.shape != (batch, 1, hv) or bf.shape != af.shape or lf.size != hv or df.size != hv:
            raise ValueError("GDN gate/parameter shapes must match the value heads")
        sf = None if rec_state is None else _float_input(rec_state)
        state_shape = (batch, hv, dv, dk)
        if sf is not None and sf.shape != state_shape:
            raise ValueError(f"GDN recurrent state must have shape {state_shape}")
        y = np.empty(vf.shape, dtype=np.float32)
        new_state = np.empty(state_shape, dtype=np.float32)
        if precision:
            self._dispatch("gdn_decode_step_typed", *args, sf, y, new_state, *dims, precision)
        else:
            self._dispatch("gdn_decode_step", *args, sf, y, new_state, *dims)
        return y, new_state

    def qmm_affine(self, x, w_q, scales, biases, group_size: int = 64, bits: int = 4):
        """Multiply by transpose of MLX affine-packed [Out, In] weights."""
        if group_size not in (32, 64) or bits not in (2, 3, 4):
            raise ValueError("QMM requires group_size 32/64 and bits 2/3/4")
        xf, packed = _float_input(x), np.asarray(w_q)
        if (not xf.ndim or not xf.shape[-1] or xf.shape[-1] % group_size
                or packed.ndim != 2 or not packed.shape[0] or packed.dtype != np.uint32
                or packed.shape[1] != xf.shape[-1] * bits // 32):
            raise ValueError("QMM needs grouped x and uint32 weights [Out, In * bits // 32]")
        n_out, n_in = packed.shape[0], xf.shape[-1]
        sf, bf = _metadata(scales, "scales"), _metadata(biases, "biases")
        if sf.shape != (n_out, n_in // group_size) or bf.shape != sf.shape:
            raise ValueError("QMM scales and biases must have shape [Out, In // group_size]")
        out = np.empty((*xf.shape[:-1], n_out), dtype=np.float32)
        if out.size:
            packed = np.require(packed, requirements=("C", "A"))
            self._dispatch("qmm_affine", xf, packed, sf, bf, out, xf.size // n_in,
                           n_out, n_in, int(group_size), int(bits))
        return _return_like(out, x)

    def exl3_quantize_tiles(self, tiles, K):
        """Quantize finite float32-like [T, 256] EXL3 mul1 targets in ring order.

        Return packed int16 [T, 16*K] and full uint16 states [T, 256]
        (before codebook lookup), both in the input's array family.
        """
        rate_x2 = _exl3_quant_rate_x2(K)
        mx = _mlx_for(tiles)
        real = (mx.issubdtype(tiles.dtype, mx.floating) or mx.issubdtype(tiles.dtype, mx.integer)
                if mx is not None else np.asarray(tiles).dtype.kind in "fiu")
        if not real:
            raise ValueError("EXL3 quantization requires real targets")
        with np.errstate(over="ignore"):
            xf = _float_input(tiles)
        if xf.ndim != 2 or xf.shape[1] != 256:
            raise ValueError("EXL3 quantizer requires tiles of shape [T, 256] in ring order")
        packed = np.empty((xf.shape[0], 8 * rate_x2), dtype=np.int16)
        states = np.empty(xf.shape, dtype=np.uint16)
        if xf.size:
            self._dispatch("exl3_quantize_tiles", xf, packed, states, xf.shape[0], rate_x2)
        return _return_like(packed, tiles), _return_like(states, tiles)

    def _exl3_host_output(self, operation, x, weights, k, n, rate_x2):
        xf = _float_input(x)
        if not xf.ndim or xf.shape[-1] != k:
            raise ValueError(f"Expected EXL3 input [..., {k}], got {xf.shape}")
        out = np.empty((*xf.shape[:-1], n), dtype=np.float32)
        if out.size:
            self._dispatch(operation, xf, *weights, out, xf.size // k, n, k, rate_x2)
        return _return_like(out, x)

    def exl3_mul1_qmm(self, x, trellis, suh, svh, out_scales=None):
        """EXL3 mul1 [..., In] -> [..., Out] in float32; optional post-svh scales."""
        weights, k, n, rate_x2 = _exl3_weights(trellis, suh, svh, out_scales)
        return self._exl3_host_output("exl3_mul1_qmm", x, weights, k, n, rate_x2)

    def exl3_mul1_qmm_resident_weights(self, x, trellis, suh, svh, *, in_features,
                                      out_features, bpw, out_scales=None):
        """Same operation with packed weights and float32 metadata already uploaded."""
        k, n, rate_x2 = _exl3_shape(in_features, out_features, bpw)
        weights = (*map(_handle, (trellis, suh, svh)),
                   C.c_uint64(0) if out_scales is None else _handle(out_scales))
        return self._exl3_host_output("exl3_mul1_qmm_resident_weights", x, weights, k, n, rate_x2)

    def exl3_mul1_qmm_resident(self, x, trellis_id, suh_id, svh_id, out_scales_id=None, *,
                              N=None, rate_x2=None, **legacy):
        """FP32 projection by resident EXL3 mul1 trellis and float32 metadata.

        Tightly packed int16/uint16 trellis shape is [K/16, N/16, 8*rate_x2].
        Upload suh [K], svh [N] and optional out_scales [N] as float32. An
        out_scales_id of zero or None selects identity. Legacy device-I/O
        calls with m/in_features/out_features/bpw still work.
        """
        if legacy:
            if N is not None or rate_x2 is not None:
                raise TypeError("Cannot mix legacy device I/O and resident-weight EXL3 arguments")
            return self.exl3_mul1_qmm_device(x, trellis_id, suh_id, svh_id, out_scales_id, **legacy)
        if N is None or rate_x2 is None:
            raise TypeError("Resident EXL3 requires N and rate_x2")
        xf, k, n = self._resident_shape(x, N)
        rate_x2 = operator.index(rate_x2)
        if rate_x2 not in (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16):
            raise ValueError(f"Unsupported EXL3 mul1 rate_x2 {rate_x2}")
        _exl3_shape(k, n, rate_x2 / 2)
        scale_id = 0 if out_scales_id is None else operator.index(out_scales_id)
        ids = (*map(_handle, (trellis_id, suh_id, svh_id)), _handle(scale_id) if scale_id else C.c_uint64(0))
        return self._resident_projection("exl3_mul1_qmm_resident", x, xf, k, n, ids, rate_x2)

    def exl3_mul1_qmm_device(self, x, trellis, suh, svh, out, *, m, in_features,
                            out_features, bpw, out_scales=None) -> None:
        """Write [M, Out] to a device handle without uploading/downloading activations."""
        k, n, rate_x2 = _exl3_shape(in_features, out_features, bpw)
        m = operator.index(m)
        if m <= 0:
            raise ValueError("EXL3 M must be positive")
        self._dispatch("exl3_mul1_qmm_device", *map(_handle, (x, trellis, suh, svh)),
                       C.c_uint64(0) if out_scales is None else _handle(out_scales),
                       _handle(out), m, n, k, rate_x2)


class VulkanBatch:
    """Buffer-only command recorder, scoped to ``VulkanBackend.batch``."""

    def __init__(self, backend: VulkanBackend):
        self._backend = backend
        self._owner = get_ident()
        self._active = True

    def _record(self, name, buffers=(), *params):
        if not self._active or self._owner != get_ident():
            raise RuntimeError("Vulkan recorder is not active on this thread")
        for p in params:
            if isinstance(p, (int, np.integer)) and not 0 <= p < 2**31:
                raise ValueError("Vulkan batch parameter exceeds the signed int32 range")
        self._backend._context_dispatch("batch_" + name,
                                        *(C.c_uint64(0) if b is None else _handle(b) for b in buffers), *params)

    def barrier(self):
        self._record("barrier")

    def gemv_bf16(self, x, w, y, B, K, N):
        self._record("gemv_bf16", (x, w, y), B, K, N)

    def lm_head_argmax_shards(self, x, y, K, *, shards, rounding="float32"):
        """Record one greedy head from ordered BF16 or affine output shards."""
        records = []
        for n, weight, scale, bias, bits, group, dtype in shards:
            n = operator.index(n)
            if not 0 < n < 2**31 or bits not in (0, 4, 6, 8):
                raise ValueError("Invalid lm_head shard width or format")
            records.append(_ArgmaxShard(_handle(weight).value, 0 if scale is None else _handle(scale).value,
                                       0 if bias is None else _handle(bias).value, n, bits, group,
                                       *_resident_meta_modes(dtype)))
        if not records:
            raise ValueError("At least one lm_head shard is required")
        array = (_ArgmaxShard * len(records))(*records)
        self._record("lm_head_argmax_bf16", (x, y), K, _typed_mode(rounding), array, len(records))

    def lm_head_argmax_bf16(self, x, w, y, K, N, *, rounding="float32"):
        self.lm_head_argmax_shards(x, y, K, shards=((N, w, None, None, 0, 0, None),), rounding=rounding)

    def lm_head_argmax_affine(self, x, w, scales, biases, y, K, N, *, bits, group_size=64,
                              metadata_dtype=None, rounding="float32"):
        self.lm_head_argmax_shards(x, y, K, shards=((N, w, scales, biases, bits, group_size, metadata_dtype),),
                                   rounding=rounding)

    def qmm_dense_affine(self, x, w, scales, biases, y, B, K, N, bits, group_size, *, metadata_dtype=None):
        if metadata_dtype not in (None, "bfloat16"):
            raise ValueError("Batch affine metadata_dtype must be None (FP16/FP32) or bfloat16")
        op = "qmm_dense_affine" if metadata_dtype is None else "qmm_dense_affine_bf16"
        self._record(op, (x, w, scales, biases, y), B, K, N, bits, group_size)

    def rmsnorm_gemv_bf16(self, x, norm, w, y, B, K, N, eps=1e-6, *, add_one=False, rounding="float32"):
        self._record("rmsnorm_gemv_bf16", (x, norm, w, y), B, K, N, eps, int(add_one), _typed_mode(rounding))

    def rmsnorm_qmm_affine(self, x, norm, w, scales, biases, y, B, K, N, eps=1e-6, *, add_one=False,
                           bits=8, group_size=64, metadata_dtype=None, rounding="float32"):
        self._record("rmsnorm_qmm_affine", (x, norm, w, scales, biases, y), B, K, N, eps, int(add_one),
                     _typed_mode(rounding), bits, group_size, *_resident_meta_modes(metadata_dtype))

    def fused_moe_in_sram(self, x, gw, gs, gb, dw, ds, db, down_signs, router, y, K, I, N, *,
                          gu_bits, dn_bits, gu_group=64, dn_group=64, gu_metadata=None, dn_metadata=None,
                          rank=0, accumulate=False, rounding=_EXPERT_FP32):
        """Record one affine expert. Barrier before accumulating into a prior expert's y."""
        config = _expert_config(K, I, N, (gu_bits, gu_group), (dn_bits, dn_group),
                                _resident_meta_modes(gu_metadata), _resident_meta_modes(dn_metadata),
                                rotate=down_signs is not None, weighted=router is not None,
                                accumulate=bool(accumulate), rank=rank, rounding=rounding)
        self._record("fused_moe_in_sram", (x, gw, gs, gb, dw, ds, db, down_signs, router, y), C.byref(config))

    def fused_moe_in_sram_exl3(self, x, gt, gh, gv, gs, dt, dh, dv, ds, router, ut, uh, uv, us, y, K, I, N, *,
                               gu_rate_x2, dn_rate_x2, up_rate_x2=None, rank=0, accumulate=False,
                               rounding=_EXL3_EXPERT_FP32):
        """Record input Had128 and an SRAM expert; separate Up handles are optional."""
        cfg = _exl3_expert_config(K, I, N, gu_rate_x2, dn_rate_x2, up_rate_x2,
                                 gu_scaled=gs is not None, dn_scaled=ds is not None, up_scaled=us is not None,
                                 weighted=router is not None, accumulate=bool(accumulate), rank=rank,
                                 rounding=rounding)
        ids = (x, gt, gh, gv, gs, dt, dh, dv, ds, router, y, ut, uh, uv, us)
        handles = (C.c_uint64 * len(ids))(*(0 if h is None else _handle(h).value for h in ids))
        self._record("fused_moe_in_sram_exl3", (), handles, C.byref(cfg))

    def _indexed_moe(self, name, x, gate, down, up, lut, ids, weights, signs, y, K, I, N, experts, top_k, modes):
        dims = tuple(operator.index(n) for n in (K, I, N, experts, top_k, modes))
        if any(not 0 <= n < 2**32 for n in dims):
            raise ValueError("Indexed MoE config exceeds uint32 range")
        K, I, N, experts, top_k, modes = dims
        flags = int(up is not None) | (int(signs is not None) << 1)
        cfg = _IndexedMoeConfig(K, I, N, experts, top_k, flags, modes, 0)
        operands = (x, gate, down, up, lut, ids, weights, y, signs)
        handles = (C.c_uint64 * len(operands))(*(0 if h is None else _handle(h).value for h in operands))
        self._record(name, (), handles, C.byref(cfg))

    def fused_moe_indexed_affine(self, x, gate, down, up, lut, ids, weights, signs, y, K, I, N, experts, top_k, *, modes=0):
        self._indexed_moe("fused_moe_indexed_affine", x, gate, down, up, lut, ids, weights, signs, y,
                          K, I, N, experts, top_k, modes)

    def fused_moe_indexed_exl3(self, x, gate, down, up, lut, ids, weights, signs, y, K, I, N, experts, top_k, *, modes=0):
        self._indexed_moe("fused_moe_indexed_exl3", x, gate, down, up, lut, ids, weights, signs, y,
                          K, I, N, experts, top_k, modes)

    def rmsnorm(self, x, w, y, rows, cols, eps=1e-6, *, add_one=False, per_row=False):
        self._record("rmsnorm_per_row" if per_row else "rmsnorm", (x, w, y), rows, cols, eps, int(add_one))

    def hc_gated_residual(self, h, norm, down, up, inject, x_out, h_prev, inj_out,
                          B, hc_count, hidden, eps=1e-6, *, rounding=None):
        buffers = (h, norm, down, up, inject, x_out, h_prev, inj_out)
        params = (B, hc_count, hidden, eps, int(inject is not None))
        if rounding is None or all(mode == "float32" for mode in rounding):
            self._record("hc_gated_residual", buffers, *params)
        else:
            self._record("hc_gated_residual_typed", buffers, *params, *_rounding_modes(rounding))

    def hc_gated_residual_concat(self, h, norm, down_inject, up, x_out, h_prev, inj_out,
                                 B, hidden, eps=1e-6, *, rounding=("float32",) * 3):
        """Record four-stream HC with FP32 down rows followed by four injection rows."""
        self._record("hc_gated_residual_concat", (h, norm, down_inject, up, x_out, h_prev, inj_out),
                     B, hidden, eps, *_rounding_modes(rounding))

    def exl3_mul1_qmm(self, x, trellis, suh, svh, scales, y, B, K, N, rate_x2):
        self._record("exl3_mul1_qmm", (x, trellis, suh, svh, scales, y), B, K, N, rate_x2)

    def exl3_mul1_qmm_epilogue(self, x, trellis, suh, svh, scales, bias, y, B, K, N, rate_x2, *,
                               rounding="float32"):
        """Record EXL3: scale, round, add rounded bias, round; FP32 buffers.

        ``scales`` and ``bias`` are optional FP32 vectors of length N, or None.
        Without a bias only the initial rounding is applied.
        """
        self._record("exl3_mul1_qmm_epilogue", (x, trellis, suh, svh, scales, bias, y),
                     B, K, N, rate_x2, _typed_mode(rounding))

    def fused_swiglu(self, gate, up, out, count):
        self._record("fused_swiglu", (gate, up, out), count)

    def pointwise(self, x, other, out, op, rows, width, *, stride=0, start=0, modes=0):
        self._record("pointwise", (x, other, out), op, rows, width, stride, start, modes)


    def gdn_decode_step(self, q, k, v, a, b, params, recurrent, out, batch, hk, hv, dk, dv,
                        *, rounding=("float32",) * 3):
        q_mode, a_mode, b_mode = _rounding_modes(rounding)
        self._record("gdn_decode_step", (q, k, v, a, b, params, recurrent, out),
                     batch, hk, hv, dk, dv, q_mode | (a_mode << 2) | (b_mode << 4))

    def fused_rmsnorm_gated_sigmoid(self, x, gate, w, out, rows, width, eps=1e-6):
        self._record("fused_rmsnorm_gated_sigmoid", (x, gate, w, out), rows, width, eps)

    def rope_mrope(self, x, phase, axes, out, heads, seq, width, rot_dim, *, offset=0):
        self._record("rope_mrope", (x, phase, axes, out), heads, seq, width, rot_dim, offset)

    def kv_append(self, key, value, keys, values, kv_heads, key_width, value_width, pos_offset):
        """Append one token to two flat [capacity, kv_heads, width] buffers."""
        self._record("kv_append", (key, value, keys, values), kv_heads, key_width, value_width, pos_offset)

    def sdpa_decode(self, q, keys, values, out, batch, heads, kv_heads, seq_len, width, value_width,
                    scale, *, token_major=True, bf16=False):
        self._record("sdpa_decode", (q, keys, values, out), batch, heads, kv_heads, seq_len, width,
                     value_width, float(scale), int(token_major), int(bf16))

    def sdpa_stream(self, q, keys, values, out, carry, heads, kv_heads, seq_len, width, value_width,
                    scale, *, bf16=False, first=False, last=False, value_pass=False):
        self._record("sdpa_stream", (q, keys, values, out, carry), heads, kv_heads, seq_len, width,
                     value_width, float(scale), int(bf16), int(first), int(last), int(value_pass))

    def silu_mul_or_add(self, a, b, c, out, op, rows, width, *, streams=1, modes=0, index=0):
        self._record("silu_mul_or_add", (a, b, c, out), op, rows, width, streams, modes, index)

    def topk_router(self, logits, bias, ids, weights, rows, experts, top_k, *, mode=0, normalize=0):
        self._record("topk_router", (logits, bias, ids, weights), rows, experts, top_k, mode, normalize)

    def tensor_copy(self, src, dst, rows, width, *, src_stride=None, dst_stride=None, src_start=0, dst_start=0):
        self._record("tensor_copy", (src, dst), rows, width, width if src_stride is None else src_stride,
                     width if dst_stride is None else dst_stride, src_start, dst_start)

    def gdn_conv(self, x, weight, previous, next_history, out, width, taps, mode, *, dilation=1):
        self._record("gdn_conv", (x, weight, previous, next_history, out), width, taps, mode, dilation)

    def feature_mix(self, k, q, v, out, rows, width, *, signed_sqrt=False):
        self._record("feature_mix", (k, q, v, out), rows, width, int(signed_sqrt))

    def fwht64_signed(self, x, signs, out, count):
        self._record("fwht64_signed", (x, signs, out), count)

    def mla_pack(self, kv, rope, keys, values, seq, heads, nope, rope_width, value_width):
        self._record("mla_pack", (kv, rope, keys, values), seq, heads, nope, rope_width, value_width)


class VulkanEXL3Linear:
    """Inference counterpart to EXL3LinearAdapter, with resident Vulkan weights.

    Preserves floating input dtype and leading dimensions for NumPy and MLX.
    Pass all rows as one [..., In] input to batch the projection in one Vulkan
    submission. Activations cross the host boundary. With resident=False,
    weights are staged once per submission rather than kept on the device.
    """

    def __init__(self, trellis, suh, svh, *, codebook="mul1", bias=None, chunk_size=512,
                 out_scales=None, backend: VulkanBackend | None = None, resident: bool = True):
        if codebook != "mul1":
            raise ValueError("VulkanEXL3Linear supports only the mul1 codebook")
        if not isinstance(chunk_size, int) or chunk_size < 128 or chunk_size % 128:
            raise ValueError("chunk_size must be a positive multiple of 128")
        arrays, self.in_features, self.out_features, rate_x2 = _exl3_weights(trellis, suh, svh, out_scales)
        self.bpw = rate_x2 / 2
        self.codebook = codebook
        self.bias = None if bias is None else _exl3_vector(bias, self.out_features, "bias")
        self._nbytes = sum(a.nbytes for a in (*arrays, self.bias) if a is not None)
        self._backend = VulkanBackend() if backend is None else backend
        self._handles: list[int] = []
        self._host_weights = None if resident else arrays
        self._has_out_scales = out_scales is not None
        self._lock = RLock()
        self._closed = False
        if resident:
            try:
                for arr in arrays:
                    if arr is not None:
                        self._handles.append(self._backend.upload_bytes(arr))
            except BaseException:
                self.close()
                raise

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._host_weights = None
            while self._handles:
                self._backend.free(self._handles.pop())

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # partially constructed object or interpreter teardown

    def __call__(self, x):
        mx = _mlx_for(x)
        dtype = x.dtype if mx is not None else np.asarray(x).dtype
        if (mx is not None and dtype not in (mx.float16, mx.bfloat16, mx.float32)
                or mx is None and dtype.kind != "f"):
            raise ValueError("EXL3 activations must be floating point (MLX: float16/bfloat16/float32)")
        with self._lock:
            if self._closed:
                raise RuntimeError("Vulkan EXL3 linear is closed")
            if self._host_weights is not None:
                y = self._backend.exl3_mul1_qmm(x, *self._host_weights)
            else:
                y = self._backend.exl3_mul1_qmm_resident_weights(
                    x, *self._handles[:3], in_features=self.in_features, out_features=self.out_features,
                    bpw=self.bpw, out_scales=self._handles[3] if self._has_out_scales else None,
                )
            result = y.astype(dtype)
        if self.bias is not None:
            bias = mx.array(self.bias).astype(dtype) if mx is not None else self.bias.astype(dtype)
            result = result + bias
        return result


class _ResidentExpert(NamedTuple):
    handles: tuple[int, ...]
    gu_bits: int
    dn_bits: int
    group_size: int


def _expert_sources(projection: MixedBitrateHadamardLinear, out_dim: int,
                    in_dim: int) -> dict[int, tuple[PackedBitBucket, int]]:
    sources = {}
    for bucket in projection.buckets:
        gs, bits = bucket.group_size, bucket.bits
        if gs not in (32, 64) or bits not in (2, 3, 4):
            raise ValueError("Resident MoE buckets require group_size 32/64 and bits 2/3/4")
        ids = np.asarray(bucket.expert_ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("Resident MoE bucket IDs must be a vector of integers")
        meta_shape = (ids.size, out_dim, in_dim // gs)
        if (bucket.w_q.shape != (ids.size, out_dim, in_dim * bits // 32)
                or bucket.scales.shape != meta_shape or bucket.biases.shape != meta_shape):
            raise ValueError("Resident MoE bucket has invalid packed weight or metadata shapes")
        for local, value in enumerate(ids):
            expert = int(value)
            if not 0 <= expert < projection.num_experts or expert in sources:
                raise ValueError("Resident MoE bucket has an out-of-range or duplicate expert ID")
            sources[expert] = bucket, local
    if len(sources) != projection.num_experts:
        raise ValueError("Resident MoE buckets must cover all experts")
    return sources


class VulkanHadamardGPTQMoE:
    """FP32 routed expert computation with persistent Vulkan weights.

    Compatible with ``HadamardGPTQMoE.forward_moe``. Only signed block-64
    FWHT projections sharing the same signs are supported. MLX routing inputs
    and expert activations cross the host boundary; the four intermediates of
    each expert's five-stage dispatch do not. No MLX weights are retained here.
    """

    def __init__(self, gate_up: MixedBitrateHadamardLinear, down: MixedBitrateHadamardLinear,
                 hidden_size: int, *, backend: VulkanBackend | None = None, _resident_views=None):
        self._lock = RLock()
        self._closed = False
        self._owned_handles: list[int] = []
        self._experts: list[_ResidentExpert] = []
        self._backend = VulkanBackend() if backend is None else backend
        self.hidden_size = operator.index(hidden_size)
        self.intermediate_size = (gate_up.buckets[0].w_q.shape[1] // 2
                                  if gate_up.buckets else 0)
        self.num_experts = gate_up.num_experts
        self._nbytes = gate_up.nbytes + down.nbytes
        h, inter = self.hidden_size, self.intermediate_size
        if h <= 0 or inter <= 0 or h % 64 or inter % 64:
            raise ValueError("Resident MoE requires positive hidden/intermediate multiples of 64")
        if self.num_experts <= 0 or self.num_experts != down.num_experts:
            raise ValueError("Resident MoE projections must have the same expert count")
        if not all(p.use_hadamard and p.use_fwht_kernel and p.signs_mx is not None
                   for p in (gate_up, down)):
            raise ValueError("Resident MoE requires signed block-64 FWHT for both projections")
        signs = _float_input(gate_up.signs_mx)
        if signs.shape != (64,) or not np.array_equal(signs, _float_input(down.signs_mx)):
            raise ValueError("Resident MoE projections must share the same 64 signs")
        gu_sources = _expert_sources(gate_up, 2 * inter, h)
        dn_sources = _expert_sources(down, h, inter)
        if any(gu_sources[e][0].group_size != dn_sources[e][0].group_size for e in gu_sources):
            raise ValueError("Resident MoE requires matching gate/up and down group sizes per expert")

        try:
            signs_handle = self._upload(signs) if _resident_views is None else _resident_views[0]
            for expert in range(self.num_experts):
                gu, gu_local = gu_sources[expert]
                dn, dn_local = dn_sources[expert]
                views = ((*self._upload_projection(gu, gu_local), *self._upload_projection(dn, dn_local))
                         if _resident_views is None else _resident_views[1][expert])
                handles = (*views, signs_handle)
                self._experts.append(_ResidentExpert(handles, gu.bits, dn.bits, gu.group_size))
        except BaseException:
            self.close()
            raise

    @property
    def nbytes(self) -> int:
        """Packed parameter size, matching the Metal layer's accounting."""
        return self._nbytes

    def _upload(self, data: np.ndarray) -> int:
        handle = self._backend.upload_bytes(data)
        self._owned_handles.append(handle)
        return handle

    def _upload_projection(self, bucket: PackedBitBucket, local: int) -> tuple[int, int, int]:
        packed = np.asarray(bucket.w_q[local])
        if packed.dtype != np.uint32:
            raise ValueError("Resident MoE bucket weights must be packed uint32")
        scales = _metadata(bucket.scales[local], "scales")
        biases = _metadata(bucket.biases[local], "biases")
        return self._upload(packed), self._upload(scales), self._upload(biases)

    def close(self) -> None:
        """Release the owned device buffers, without shutting down the shared context."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            while self._owned_handles:
                self._backend.free(self._owned_handles.pop())
            self._experts.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Interpreter teardown (or a partially constructed object).
            pass

    def forward_moe(self, h_mid, top_idx, top_w):
        with self._lock:
            if self._closed:
                raise RuntimeError("Vulkan MoE layer is closed")
            x, idx, weights = _float_input(h_mid), np.asarray(top_idx), _float_input(top_w)
            if x.ndim != 2 or x.shape[1] != self.hidden_size:
                raise ValueError("MoE input must have shape [tokens, hidden_size]")
            if (idx.ndim != 2 or idx.dtype.kind not in "iu" or idx.shape != weights.shape
                    or idx.shape[0] != x.shape[0]):
                raise ValueError("MoE routing needs integer IDs and weights of shape [tokens, top_k]")
            flat = idx.ravel()
            if not flat.size:
                return _return_like(np.zeros_like(x), h_mid)
            if flat.min() < 0 or flat.max() >= self.num_experts:
                raise ValueError("MoE routing contains an out-of-range expert ID")

            # Batch all routes for each active expert. Write back in routing
            # order so the final weighted sum is independent of dispatch order.
            order = np.argsort(flat, kind="stable")
            sorted_ids = flat[order]
            cuts = np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1
            routed = np.empty((flat.size, self.hidden_size), dtype=np.float32)
            flat_weights = weights.ravel()
            for routes in np.split(order, cuts):
                expert = self._experts[int(flat[routes[0]])]
                inputs = x[routes // idx.shape[1]]
                result = self._backend.moe_expert_forward_resident(
                    inputs, expert.handles, self.hidden_size, self.intermediate_size,
                    expert.gu_bits, expert.dn_bits, expert.group_size,
                )
                routed[routes] = result * flat_weights[routes, None]
            return _return_like(routed.reshape(*idx.shape, self.hidden_size).sum(axis=1), h_mid)
