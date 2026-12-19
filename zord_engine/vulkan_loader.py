"""Load Zord backbones and optional vision towers directly from safetensors, without MLX.

The text inspectors validate headers only; they never map or read weight data
and do not initialize Vulkan or libzord_io. MTP and draft weights are ignored.

Loaders expose read-only, file-backed views wherever the checkpoint layout
can be consumed directly. Dtype conversion, quantization and device uploads
can still copy. Keep mapped files immutable while any such view is alive;
closing a runtime releases its device, HPLE and shard resources. NumPy views
retained by callers continue to pin their backing mappings.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, fields, replace
import json
from math import isfinite, prod
import mmap
import os
from operator import index as integer_index
from pathlib import Path
import sys
from weakref import ref

import numpy as np

from . import _vulkan_deepseek as ds, _vulkan_qwen4 as qw
from ._vulkan_common import (
    AffineLinear, DenseLinear, EXL3Linear, PLETable, bf16_bits, round_precision,
)
from . import deepseek_vision, qwen4_vision
from .hayate import code_bytes_per_block
from .vulkan_backend import VulkanBackend, _exl3_shape
from .zig_io_backend import bf16_bits_to_fp32, get_zig_io_backend


__all__ = [
    "load_vulkan_megazord_qwen4", "load_vulkan_qwen4_exl3", "load_vulkan_deepseek_exl3",
    "inspect_vulkan_megazord_qwen4", "inspect_vulkan_qwen4_exl3", "inspect_vulkan_deepseek_exl3",
]

_FLOATS = ("BF16", "F16", "F32")
_PRECISION = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
_DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "U32": "<u4", "I32": "<i4", "I64": "<i8",
           "I16": "<i2", "U16": "<u2", "U8": "u1", "I8": "i1"}
# Other legal dtypes can occur in ignored vision/draft tensors.
_SIZES = {k: np.dtype(v).itemsize for k, v in _DTYPES.items()} | {
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1, "F8_E5M2FNUZ": 1, "U64": 8, "F64": 8,
}
_MUL1 = 0x83DCD12D


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _json(source, path):
    try:
        obj = json.loads(source, object_pairs_hook=_unique_object)
        if isinstance(obj, dict):
            return obj
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    raise ValueError(f"Expected a JSON object in {path}")


def _config(root, filename):
    path = root / filename
    return _json(path.read_bytes(), path)


@dataclass(frozen=True, slots=True)
class _Tensor:
    path: Path
    key: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    file_identity: tuple[int, int, int, int]

    def load(self, source):
        return source.array(self)


def _file_identity(stream):
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _read_shard(path: Path):
    """Validate the complete shard schema and byte ranges without reading its payload."""
    # Unbuffered reads matter here: even speculative read-ahead by a Python
    # BufferedReader must not pull actual tensor data in a header-only check.
    with path.open("rb", buffering=0) as f:
        prefix = f.read(8)
        identity = _file_identity(f)
        size = identity[2]
        n = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 2 <= n <= min(100_000_000, size - 8):
            raise ValueError(f"Invalid safetensors header length in {path}")
        data = f.read(n)
        if len(data) != n or not data.startswith(b"{"):
            raise ValueError(f"Invalid safetensors header in {path}")
        try:
            header = _json(data.decode("utf-8"), path)
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 safetensors header in {path}") from exc
    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"Invalid safetensors __metadata__ in {path}")
    base, tensors, intervals = 8 + n, {}, []
    for key, desc in header.items():
        dtype, shape, offsets = (desc.get(k) for k in ("dtype", "shape", "data_offsets")) if isinstance(
            desc, dict) else (None, None, None)
        if (not isinstance(dtype, str) or dtype not in _SIZES
                or not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape)
                or not isinstance(offsets, list) or len(offsets) != 2 or any(type(i) is not int for i in offsets)):
            raise ValueError(f"Invalid safetensors descriptor for {key!r} in {path}")
        lo, hi = offsets
        if not 0 <= lo <= hi <= size - base or hi - lo != prod(shape) * _SIZES[dtype]:
            raise ValueError(f"Invalid safetensors offsets for {key!r} in {path}")
        tensors[key] = _Tensor(path, key, dtype, tuple(shape), base + lo, identity)
        intervals.append((lo, hi))
    end = 0
    for lo, hi in sorted(intervals):
        if lo != end:
            raise ValueError(f"Overlapping or non-contiguous safetensors ranges in {path}")
        end = hi
    if end != size - base:
        raise ValueError(f"Unindexed bytes at the end of {path}")
    return tensors, metadata


class _Index:
    def __init__(self, tensors, metadata):
        self.tensors = tensors
        self.metadata = metadata

    @classmethod
    def shard(cls, path):
        tensors, metadata = _read_shard(path)
        return cls(tensors, {path: metadata})

    @classmethod
    def indexed(cls, root, *, prefixes=None, flat_shards=False):
        index_path = root / "model.safetensors.index.json"
        weight_map = _config(root, index_path.name).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing or empty weight_map in {index_path}")
        by_shard = {}
        for key, name in weight_map.items():
            if prefixes is not None and not key.startswith(prefixes):
                continue
            if not isinstance(name, str):
                raise ValueError(f"Invalid shard name for {key!r} in {index_path}")
            p = Path(name)
            if (p.is_absolute() or p.drive or ".." in p.parts or p.suffix != ".safetensors"
                    or (flat_shards and p.name != name)):
                raise ValueError(f"Invalid shard name {name!r} in {index_path}")
            by_shard.setdefault(root / p, set()).add(key)
        if not by_shard:
            raise FileNotFoundError(f"No indexed vision tensors in {index_path}")
        tensors, metadata = {}, {}
        for path, keys in by_shard.items():
            shard, metadata[path] = _read_shard(path)
            if prefixes is not None and keys != {key for key in shard if key.startswith(prefixes)}:
                raise ValueError(f"Indexed vision names do not match the header in {path}")
            for key in sorted(keys):
                if key not in shard:
                    raise ValueError(f"Index points {key!r} to {path}, which does not contain it")
                tensors[key] = shard[key]
        return cls(tensors, metadata)

    @classmethod
    def directory(cls, root):
        if (root / "model.safetensors.index.json").is_file():
            return cls.indexed(root)
        tensors, metadata = {}, {}
        for p in sorted(root.glob("*.safetensors")):
            if p.name == "vision.safetensors":  # standalone export, not a text shard
                continue
            shard, metadata[p] = _read_shard(p)
            for key, tensor in shard.items():
                if key in tensors:
                    raise ValueError(f"Duplicate tensor {key!r} in {tensors[key].path} and {p}")
                tensors[key] = tensor
        if not tensors:
            raise FileNotFoundError(f"No safetensors weights found in {root}")
        return cls(tensors, metadata)

    def has(self, key):
        return key in self.tensors

    def require(self, key, shape, dtypes=_FLOATS):
        if key not in self.tensors:
            raise ValueError(f"Missing checkpoint tensor {key!r}")
        t = self.tensors[key]
        if t.dtype not in dtypes or shape is not None and t.shape != shape:
            raise ValueError(f"{t.path.name}: {key} has {t.dtype} {t.shape}; expected {dtypes} {shape}")
        return t

    def check_metadata(self, key, expected, *, path=None):
        if path is None:
            path, = self.metadata
        value = self.metadata[path].get(key)
        if value is not None and value != str(expected):
            raise ValueError(f"{path.name}: inconsistent shard metadata: {key}={value!r}; expected {expected}")


@dataclass(frozen=True, slots=True)
class _Make:
    factory: object
    args: tuple

    def load(self, source):
        return self.factory(*(_materialize(v, source) for v in self.args))


def _make(factory, *args):
    return _Make(factory, args)


def _materialize(value, source):
    if isinstance(value, (_Tensor, _Make, _HPLE)):
        return value.load(source)
    if isinstance(value, tuple):
        return tuple(_materialize(v, source) for v in value)
    return value


def _advise_mapping(mapping, name):
    advice, advise = getattr(mmap, name, None), getattr(mapping, "madvise", None)
    if advice is not None and advise is not None:
        try:
            advise(advice)
        except (OSError, ValueError):
            pass  # An advisory hint is not required for a valid checkpoint.


def _disable_file_cache(stream):
    if sys.platform == "darwin":
        import fcntl

        try:
            fcntl.fcntl(stream.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)
        except OSError:
            pass


class _MappedWeights:
    """Cache a read-only mapping per shard, borrowed by the returned ndarrays."""

    def __init__(self, cleanup):
        self.maps = {}
        self._identities = {}
        self.cleanup = cleanup
        self._closed = False
        cleanup.callback(setattr, self, "_closed", True)

    def _release(self, path):
        mapping = self.maps.pop(path)
        self._identities.pop(path)
        _advise_mapping(mapping, "MADV_DONTNEED")
        try:
            mapping.close()
        except BufferError:
            # A memoryview exported by frombuffer still owns this mapping.
            # Let the last consumer release it; forcing munmap would leave
            # runtime weights, slices or a failure traceback pointing to it.
            pass

    def finish_load(self):
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        for path, mapping in self.maps.items():
            # Some arrays remain borrowed. DONTNEED may discard clean pages,
            # not the VMA; those views can fault the original bytes back in.
            _advise_mapping(mapping, "MADV_DONTNEED")
            if fadvise is not None and dontneed is not None:
                # MADV_DONTNEED drops PTEs, not necessarily file-cache pages.
                # Avoid keeping another descriptor per shard for this hint.
                try:
                    with path.open("rb", buffering=0) as stream:
                        if _file_identity(stream) == self._identities[path]:
                            fadvise(stream.fileno(), 0, 0, dontneed)
                except OSError:
                    pass
            _advise_mapping(mapping, "MADV_NORMAL")

    def array(self, ref):
        if self._closed:
            raise RuntimeError("The safetensors mapping source is closed")
        dtype = np.dtype(_DTYPES[ref.dtype])
        mapping = self.maps.get(ref.path)
        if mapping is None:
            with ref.path.open("rb", buffering=0) as stream:
                if _file_identity(stream) != ref.file_identity:
                    raise ValueError(f"Safetensors shard changed since validation: {ref.path}")
                _disable_file_cache(stream)
                mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            _advise_mapping(mapping, "MADV_SEQUENTIAL")
            self.maps[ref.path] = mapping
            self._identities[ref.path] = ref.file_identity
            self.cleanup.callback(self._release, ref.path)
        # Unlike np.ndarray(buffer=mapping), frombuffer keeps an actual
        # buffer export alive so mmap.close() can detect outstanding views.
        arr = np.frombuffer(mapping, dtype=dtype, count=prod(ref.shape), offset=ref.offset).reshape(ref.shape)
        if not dtype.isnative:
            arr = arr.astype(dtype.newbyteorder("="))
            arr.flags.writeable = False
        return arr


def _fp32(index, key, shape):
    t = index.require(key, shape)
    return _make(bf16_bits_to_fp32 if t.dtype == "BF16" else _as_f32, t)


def _as_f32(array):
    return array.astype(np.float32, copy=False)


def _dense(array):
    # Preserve the exact BF16 bits and the original mmap for even-width rows.
    if array.dtype == np.uint16 and array.shape[1] % 2 == 0 and np.little_endian:
        return DenseLinear(array.view(np.uint32), array.shape)
    return DenseLinear.from_array(array)


def _quantize_affine(array, bits, precision):
    """Group-64 MLX affine layout, quantized in bounded FP32 row blocks.

    Anchor the larger-magnitude endpoint; adjust the scale so zero can be
    encoded exactly. Package metadata in the source precision, but choose
    codes from the FP32 scale, before rounding that metadata.
    """
    out, width = array.shape
    groups = width // 64
    levels = (1 << bits) - 1
    packed = np.zeros((out, width * bits // 32), dtype=np.uint32)
    with_metadata = {"bfloat16": np.uint16, "float16": np.float16, "float32": np.float32}[precision]
    scales = np.empty((out, groups), dtype=with_metadata)
    biases = np.empty_like(scales)
    convert = bf16_bits_to_fp32 if precision == "bfloat16" else _as_f32
    store = bf16_bits if precision == "bfloat16" else lambda x: x
    # Interleave columns directly into words, without a temporary full-model
    # code matrix. Reshaping by group keeps the loop constant-sized at 64 steps.
    words_per_group = 2 * bits
    chunk = max(1, min(256, 262144 // width))
    for start in range(0, out, chunk):
        stop = start + chunk
        x = convert(array[start:stop]).reshape(-1, groups, 64)
        lo, hi = x.min(axis=-1), x.max(axis=-1)
        use_min = np.abs(lo) > np.abs(hi)
        bias = np.where(use_min, lo, hi)
        scale = np.maximum((hi - lo) / levels, np.float32(1e-7)) * np.where(
            use_min, np.float32(1), np.float32(-1))
        zero = np.rint(bias / scale)
        np.divide(bias, zero, out=scale, where=zero != 0)
        codes = np.clip(np.rint((x - bias[..., None]) / scale[..., None]), 0, levels).astype(np.uint32)
        words = packed[start:stop].reshape(-1, groups, words_per_group)
        for col in range(64):
            word, shift = divmod(col * bits, 32)
            words[..., word] |= codes[..., col] << shift
            if shift + bits > 32:
                words[..., word + 1] |= codes[..., col] >> (32 - shift)
        scales[start:stop], biases[start:stop] = store(scale), store(bias)
    # The backend metadata flag describes raw 16-bit integers. FP32 arrays
    # already identify themselves by dtype.
    return AffineLinear(packed, scales, biases, bits, 64, "bfloat16" if precision == "bfloat16" else "float16")


def _dense_plan(index, key, shape, bits=None):
    t = index.require(key, shape)
    return (_make(_quantize_affine, t, bits, _PRECISION[t.dtype]) if bits is not None and shape[1] % 64 == 0
            else _make(_dense, t)), _PRECISION[t.dtype]


def _exl3(index, prefix, shape, quantization):
    n, k = shape
    t = index.require(f"{prefix}.trellis", None, ("I16", "U16"))
    if len(t.shape) != 3 or t.shape[:2] != (k // 16, n // 16):
        raise ValueError(f"{t.key} must have shape [In/16, Out/16, 16*bpw] for {(n, k)}; got {t.shape}")
    rate = t.shape[2] / 16
    try:
        _exl3_shape(k, n, rate)
    except ValueError as exc:
        raise ValueError(f"{t.key}: {exc}") from exc
    index.check_metadata("codebook", "mul1", path=t.path)
    storage = quantization.get("tensor_storage", {}).get(prefix, {})
    if (not isinstance(storage, dict) or storage.get("quant_format", "exl3") != "exl3"
            or storage.get("bits_per_weight", rate) != rate or storage.get("mul1_multiplier", _MUL1) != _MUL1):
        raise ValueError(f"Incompatible EXL3 tensor_storage metadata for {prefix}")
    if prefix in ("head", "lm_head") and quantization.get("head_bits", rate) != rate:
        raise ValueError(f"EXL3 head_bits disagrees with {t.key}")
    u = _fp32(index, f"{prefix}.suh", (k,))
    v = _fp32(index, f"{prefix}.svh", (n,))
    optional = [_fp32(index, f"{prefix}.{suffix}", (n,)) if index.has(f"{prefix}.{suffix}") else None
                for suffix in ("out_scales", "bias")]
    marker = index.require(f"{prefix}.mul1", (), ("I32", "U32")) if index.has(f"{prefix}.mul1") else None
    weight = _make(_exl3_linear, t, u, v, optional[0], marker, prefix)
    return weight, optional[1]


def _exl3_linear(t, u, v, scales, marker, prefix):
    if marker is not None and int(marker.item()) & 0xFFFFFFFF != _MUL1:
        raise ValueError(f"Unexpected EXL3 mul1 multiplier for {prefix}")
    return EXL3Linear(t, u, v, scales)


def _exl3_config(quantization, name):
    if quantization.get("quant_method") != "exl3" or quantization.get("codebook", "mul1") != "mul1":
        raise ValueError(f"{name} requires quant_method='exl3' and the mul1 codebook")
    if not isinstance(quantization.get("tensor_storage", {}), dict):
        raise ValueError("Invalid EXL3 tensor_storage metadata")


@dataclass(frozen=True, slots=True)
class _HPLE:
    path: Path

    def load(self, source):
        return source.cleanup.enter_context(PLETable(self.path, preload_to_ram=False))


def _hple(path, dim, min_rows):
    with path.open("rb", buffering=0) as f:
        if f.read(8) != b"HPLE0001":
            raise ValueError(f"Invalid HPLE magic in {path}")
        n = int.from_bytes(f.read(4), "little")
        size = os.fstat(f.fileno()).st_size
        if not 1 <= n <= min(65536, size - 12):
            raise ValueError(f"Invalid HPLE header length in {path}")
        h = _json(f.read(n), path)
    fields = ("num_rows", "dim", "block_size", "n_blocks", "seed", "code_bytes_per_row", "scale_bytes_per_row",
              "row_bytes", "data_offset")
    if any(type(h.get(key)) is not int for key in fields):
        raise ValueError(f"Invalid HPLE integer fields in {path}")
    rows, width, block, nb, seed, codes, scales, stride, offset = (h[key] for key in fields)
    bpw = h.get("bpw")
    if (type(bpw) not in (int, float) or bpw not in (2, 2.5, 3, 4) or rows < min_rows or width != dim
            or block != 128 or nb < 1 or width != nb * block or seed < 0 or codes != nb * code_bytes_per_block(bpw, block)
            or scales != 2 * nb or stride != codes + scales or offset < n + 12 or offset % 64
            or offset + rows * stride != size):
        raise ValueError(f"Invalid HPLE layout in {path}; expected at least {min_rows} rows of width {dim} (block 128)")
    return _HPLE(path)


@dataclass(frozen=True, slots=True)
class _Vision:
    encoder: object
    config: object
    sources: dict

    def load(self, source, backend):
        weights = {}
        for key, tensor in self.sources.items():
            value = tensor.load(source)
            weights[key] = bf16_bits_to_fp32(value) if tensor.dtype == "BF16" else _as_f32(value)
        return self.encoder(self.config, weights, backend="vulkan", vulkan_backend=backend)


def _vision_plan(root, index, cfg, override, enabled, *, deepseek=False):
    if not enabled:
        return cfg, None
    vision_root = root if override is None else Path(override)
    family = deepseek_vision if deepseek else qwen4_vision
    namespaces = deepseek_vision._NAMESPACES if deepseek else (qwen4_vision._PREFIX,)
    tensors = {key: t for key, t in index.tensors.items() if key.startswith(namespaces)}
    separate = override is not None or (root / "vision.safetensors").is_file()
    if not separate and not tensors:
        return cfg, None
    encoder = family.DeepSeekVisionEncoder if deepseek else family.Qwen4VisionEncoder
    vision_cfg = (family.DeepSeekVisionConfig if deepseek else family.Qwen4VisionConfig).from_model_dir(vision_root)
    if vision_cfg.out_hidden_size != cfg.hidden_size:
        raise ValueError(f"Vision encoder output width {vision_cfg.out_hidden_size} does not match text hidden_size {cfg.hidden_size}")
    if deepseek:
        vision_json = _config(vision_root, "config.json") if (vision_root / "config.json").is_file() else {}
        image_id = vision_json.get("image_token_id", (vision_json.get("text_config") or {}).get("image_token_id"))
        image_id = cfg.image_token_id if image_id is None else int(image_id)
        if image_id is None or not 0 <= image_id < cfg.vocab_size or cfg.image_token_id not in (None, image_id):
            raise ValueError("Incompatible DeepSeek vision image token ID")
        cfg = replace(cfg, image_token_id=image_id)
    else:
        tokens = [getattr(cfg, f"{name}_token_id") for name in ("vision_start", "vision_end", "image", "video")]
        if len(set(tokens)) != 4 or any(not 0 <= token < cfg.vocab_size for token in tokens):
            raise ValueError("Invalid Qwen4 vision token IDs")
    prefix = namespaces[0]
    if separate:
        standalone = vision_root / "vision.safetensors"
        if standalone.is_file():
            tensors = _Index.shard(standalone).tensors
            if not deepseek and not any(key.startswith(prefix) for key in tensors):
                prefix = ""  # Qwen4 standalone towers may use unprefixed keys.
        elif (vision_root / "model.safetensors.index.json").is_file():
            tensors = _Index.indexed(vision_root, prefixes=namespaces, flat_shards=deepseek).tensors
        else:
            tensors = {key: t for key, t in _Index.shard(vision_root / "model.safetensors").tensors.items()
                       if key.startswith(namespaces)}
    # Embedded vision tensors already have validated offsets from the text index.
    shapes = {key: t.shape for key, t in tensors.items()}
    if deepseek:
        family._check_shapes(vision_cfg, shapes)
    else:
        vision_cfg = family._check_shapes(vision_cfg, shapes, prefix)
    for key, tensor in tensors.items():
        if tensor.dtype not in _FLOATS:
            raise ValueError(f"Unsupported vision dtype {tensor.dtype!r} for {key}")
    return cfg, _Vision(encoder, vision_cfg, tensors)


@dataclass(frozen=True, slots=True)
class _Checkpoint:
    config: object
    weights: _Make | None
    hple_paths: tuple[Path, ...] = ()
    vision: _Vision | None = None

    def load(self, runtime, kv_bits):
        if self.weights is None:
            raise RuntimeError("A subset inspection cannot be loaded as a runtime")
        # Headers were validated before mapping or allocating anything.
        if self.hple_paths and get_zig_io_backend() is None:
            raise RuntimeError("Native PLE needs libzord_io; build zord_engine/zig_io or set ZORD_IO_LIBRARY")
        with ExitStack() as cleanup:
            source = _MappedWeights(cleanup)
            weights = self.weights.load(source)
            backend = VulkanBackend()
            if not backend.is_available():
                raise RuntimeError(f"vulkan-native unavailable: {backend.unavailable_reason}")
            if not backend.supports_resident_projections():
                raise RuntimeError("Native checkpoint loading requires resident Vulkan buffers; rebuild zord_engine/vulkan")
            vision = {} if self.vision is None else {"vision_encoder": self.vision.load(source, backend)}
            rt = runtime(weights, backend=backend, kv_bits=kv_bits, **vision)
            source.finish_load()
            if isinstance(rt, ds.VulkanDeepSeekRuntime):
                # This loader's stack already owns all checkpoint HPLE tables.
                rt._resources = tuple(r for r in rt._resources if not isinstance(r, PLETable))
            # Keep the runtime's stack object (its resident operators also use
            # it), but put its existing callbacks above checkpoint resources.
            resident = rt._cleanup.pop_all()
            rt._cleanup.enter_context(cleanup.pop_all())
            rt._cleanup.callback(_drop_checkpoint_views, ref(rt))
            rt._cleanup.enter_context(resident)
            return rt


def _drop_checkpoint_views(runtime_ref):
    if (rt := runtime_ref()) is None:
        return
    rt.weights = rt.vision_encoder = None
    # Graph preparation may keep views (e.g. contiguous convolution taps)
    # beyond the lifetime of the main weights container.
    if isinstance(rt, qw.VulkanQwen4Runtime):
        rt._decode_routers, rt._decode_gdn, rt._decode_ple = {}, {}, {}
    elif isinstance(rt, ds.VulkanDeepSeekRuntime):
        rt._decode_engram = {}


def _check_bits(dense_bits, kv_bits):
    if dense_bits is not None and (type(dense_bits) is not int or dense_bits not in (4, 6, 8)):
        raise ValueError("dense_bits must be None, 4, 6 or 8")
    if kv_bits is not None and (type(kv_bits) is not int or kv_bits not in (4, 8, 16)):
        raise ValueError("kv_bits must be None, 4, 8 or 16")
    return None if kv_bits == 16 else kv_bits


def _eos(value):
    return int(value[0]) if isinstance(value, list) else int(value)


def _positive(cfg, names):
    for name in names.split():
        if not 0 < getattr(cfg, name) < 2**31:
            raise ValueError(f"{name} must be a positive int32 dimension")
    if not (0 <= cfg.eos_token_id < cfg.vocab_size and 1 <= cfg.num_experts_per_tok <= cfg.num_experts):
        raise ValueError("Invalid eos_token_id or expert top-k in config.json")
    if not all(isfinite(x) and x > 0 for x in (cfg.rope_theta, cfg.rms_norm_eps)):
        raise ValueError("RoPE theta and norm epsilon must be finite and positive")


def _qwen_config(raw, quantization):
    text = raw.get("text_config", raw)
    dims = ("vocab_size hidden_size hc_count hc_lowrank num_hidden_layers linear_num_key_heads linear_num_value_heads "
            "linear_key_head_dim linear_value_head_dim linear_conv_kernel_dim num_attention_heads num_key_value_heads "
            "head_dim num_experts num_experts_per_tok moe_intermediate_size shared_expert_intermediate_size")
    data = {key: int(text[key]) for key in dims.split()}
    rope = text.get("rope_parameters", {})
    ple_ids = text.get("ple_layer_ids", [2])
    if len(ple_ids) > 1:
        raise ValueError("Native Qwen4 supports one PLE layer")
    cfg = qw._Config(**data, model_name=str(quantization.get("model_name", "Qwen/Qwen4-35B-A3B")),
        eos_token_id=_eos(text.get("eos_token_id", raw.get("eos_token_id", 248044))),
        layer_types=tuple(text["layer_types"]), rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        partial_rotary_factor=float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25))),
        rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10000000.0))),
        mrope_interleaved=bool(rope.get("mrope_interleaved", True)),
        mrope_section=tuple(map(int, rope.get("mrope_section", (11, 11, 10)))),
        **{f.name: int(raw.get(f.name, text.get(f.name, f.default))) for f in fields(qw._Config)
           if f.name in {"vision_start_token_id", "vision_end_token_id", "image_token_id", "video_token_id"}},
        norm_topk_prob=bool(text.get("norm_topk_prob", True)), ple_layer_index=int(ple_ids[0]) - 1 if ple_ids else None,
        ngram_size=int(text.get("ngram_size", 3)), heads_per_ngram=int(text.get("heads_per_ngram", 8)),
        ngram_vocab_size_base=int(text.get("ngram_vocab_size_base", 10000000)),
        ple_row_dim=int(text.get("ple_row_dim", 128)), ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 4)),
    )
    _positive(cfg, dims)
    if len(cfg.layer_types) != cfg.num_hidden_layers or set(cfg.layer_types) - {"linear_attention", "full_attention"}:
        raise ValueError("Qwen4 layer_types must cover all configured layers with supported attention types")
    if (cfg.linear_num_value_heads % cfg.linear_num_key_heads
            or cfg.num_attention_heads % cfg.num_key_value_heads):
        raise ValueError("Qwen4 grouped value/query heads must divide evenly by key heads")
    if not 0 <= cfg.partial_rotary_factor <= 1 or (rot_dim := int(cfg.head_dim * cfg.partial_rotary_factor)) % 2:
        raise ValueError("Qwen4 partial rotary dimension must be even and within the QSA head")
    qw._mrope_axes(rot_dim // 2, cfg.mrope_section, cfg.mrope_interleaved)
    if cfg.ple_layer_index is not None:
        if not 0 <= cfg.ple_layer_index < cfg.num_hidden_layers or cfg.ngram_size < 2:
            raise ValueError("Invalid Qwen4 PLE layer index or n-gram size")
        _positive(cfg, "heads_per_ngram ple_row_dim ple_conv_kernel_size ngram_vocab_size_base")
    return cfg


def _qproj(index, stem, shape, quantization, dense_bits=None, *, packed_ok=True, packed_only=False):
    if packed_ok and (packed_only or index.has(f"{stem}.trellis")):
        value, bias = _exl3(index, stem, shape, quantization)
        return _make(qw._Projection, value, "float32", "exl3", bias)
    value, precision = _dense_plan(index, f"{stem}.weight", shape, dense_bits)
    return _make(qw._Projection, value, precision, "affine" if value.factory is _quantize_affine else "dense")


def _qhc(index, stem, cfg, inject=True):
    hidden, rank, count = cfg.hidden_size, cfg.hc_lowrank, cfg.hc_count
    width = hidden * count
    norm = _fp32(index, f"{stem}.hc_norm.weight", (width,))
    inj = f"{stem}.block_inject_weight.weight"
    down = f"{stem}.input_mix_weight_down.weight"
    return _make(qw._HC, norm, _fp32(index, down, (rank, width)),
                 _fp32(index, f"{stem}.input_mix_weight_up.weight", (width, rank)),
                 _fp32(index, inj, (count, width)) if inject else None,
                 _PRECISION[index.tensors[down].dtype], _PRECISION[index.tensors[inj].dtype] if inject else "float32")


def _qwen_hple(root, cfg, path):
    if cfg.ple_layer_index is None:
        if path is not None:
            raise ValueError("ple_hple_path supplied for Qwen4 without a PLE layer")
        return None
    if path is None:
        paths = sorted(root.glob(f"layer_{cfg.ple_layer_index}_ple_*.hple"))
        if len(paths) != 1:
            raise ValueError("Qwen4 with PLE enabled requires ple_hple_path (--hple) or a single bundled PLE table")
        path = paths[0]
    return _hple(Path(path), cfg.ple_row_dim, int(qw._prime_sizes(cfg).sum()))


def _qwen_exl3_quantization(root, metadata=None):
    try:
        quant = _config(root, "quantization_config.json")
    except FileNotFoundError:
        dense = root / "dense.safetensors"
        if metadata is None or dense not in metadata:
            _, header_metadata = _read_shard(dense)
        else:
            header_metadata = metadata[dense]
        # Unlike a completed manifest, the fallback must explicitly identify
        # both the format and the codebook. Do not treat other strings in the
        # shard metadata as typed tensor_storage or quantization settings.
        quant = {key: header_metadata[key] for key in ("quant_method", "codebook", "model_name")
                 if key in header_metadata}
        if quant.get("codebook") != "mul1":
            raise ValueError(f"{dense.name}: EXL3 fallback metadata requires codebook='mul1'")
    _exl3_config(quant, "Qwen4 EXL3")
    return quant


def _routed_subset(layers, count):
    selected = set()
    for layer in layers:
        if isinstance(layer, (bool, np.bool_)):
            raise ValueError("routed_layers must contain integer layer indices")
        try:
            layer = integer_index(layer)
        except TypeError as exc:
            raise ValueError("routed_layers must contain integer layer indices") from exc
        if not 0 <= layer < count or layer in selected:
            raise ValueError(f"routed_layers contains an out-of-range or duplicate layer index: {layer}")
        selected.add(layer)
    return selected


def _qwen_plan(root, ple_hple_path, dense_bits, *, megazord, load_vision=False, vision_model_dir=None,
               routed_layers=None):
    subset = routed_layers is not None
    raw = _config(root, "config.json")
    if megazord:
        quant = _config(root, "quantization_config.json")
        cfg = _qwen_config(raw, quant)
        hero_spec = _hero_config(cfg, quant)
        index = _Index.shard(root / "dense.safetensors")
        for key in ("schedule", "model_name"):
            if key in quant:
                index.check_metadata(key, quant[key])
    else:
        dense = root / "dense.safetensors"
        index = _Index.shard(dense) if subset else _Index.directory(root)
        quant = _qwen_exl3_quantization(root, index.metadata)
        cfg = _qwen_config(raw, quant)
        if dense in index.metadata:
            index.check_metadata("quant_method", "exl3", path=dense)
            index.check_metadata("codebook", "mul1", path=dense)
    selected = _routed_subset(routed_layers, cfg.num_hidden_layers) if subset else None
    seen = set(index.tensors) if subset else None
    cfg, vision = _vision_plan(root, index, cfg, vision_model_dir, load_vision)
    hple = None if subset and ple_hple_path is None else _qwen_hple(root, cfg, ple_hple_path)
    stem = "model.language_model"
    h, mid, sh, width = (cfg.hidden_size, cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size,
                         cfg.hidden_size * cfg.hc_count)

    def proj(name, shape, *, compress=True, packed=True):
        return _qproj(index, name, shape, quant, dense_bits if compress else None, packed_ok=packed and not megazord)

    embedding, _ = _dense_plan(index, f"{stem}.embed_tokens.weight", (cfg.vocab_size, h), dense_bits)
    final_hc = _qhc(index, f"{stem}.hyper_connection_mixer", cfg, inject=False)
    head = proj("lm_head", (cfg.vocab_size, h))
    layers = []
    for i, kind in enumerate(cfg.layer_types):
        p = f"{stem}.layers.{i}"
        if kind == "linear_attention":
            a = f"{p}.linear_attn"
            gates = cfg.linear_num_value_heads
            val = gates * cfg.linear_value_head_dim
            qkv = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + val
            dt = f"{a}.dt_bias"
            attn = _make(qw._GDN, proj(f"{a}.in_proj_qkv", (qkv, h)), proj(f"{a}.in_proj_z", (val, h)),
                         proj(f"{a}.in_proj_b", (gates, h), compress=False),
                         proj(f"{a}.in_proj_a", (gates, h), compress=False),
                         _fp32(index, f"{a}.conv1d.weight", (qkv, 1, cfg.linear_conv_kernel_dim)),
                         _fp32(index, dt, (gates,)), _fp32(index, f"{a}.A_log", (gates,)),
                         _fp32(index, f"{a}.norm.weight", (cfg.linear_value_head_dim,)),
                         proj(f"{a}.out_proj", (h, val)), _PRECISION[index.tensors[dt].dtype])
        else:
            a = f"{p}.self_attn"
            head_dim = cfg.head_dim
            q, kv = cfg.num_attention_heads * head_dim, cfg.num_key_value_heads * head_dim
            attn = _make(qw._QSA, proj(f"{a}.q_proj", (2 * q, h)), proj(f"{a}.k_proj", (kv, h)),
                         proj(f"{a}.v_proj", (kv, h)), proj(f"{a}.o_proj", (h, q)),
                         _fp32(index, f"{a}.q_norm.weight", (head_dim,)), _fp32(index, f"{a}.k_norm.weight", (head_dim,)))
        ple = None
        if i == cfg.ple_layer_index:
            a = f"{p}.ple"
            dim = (cfg.ngram_size - 1) * cfg.heads_per_ngram * cfg.ple_row_dim
            ple = _make(qw._PLE, hple,
                        index.require(f"{a}.ple_embedding.layer_multipliers", (cfg.ngram_size,), ("I64",)),
                        proj(f"{a}.key_proj", (width, dim), compress=False, packed=False),
                        proj(f"{a}.value_proj", (h, dim), compress=False, packed=False),
                        *(_fp32(index, f"{a}.norm_{n}.weight", (width,)) for n in ("key", "query", "conv")),
                        _fp32(index, f"{a}.conv1d.weight", (width, 1, cfg.ple_conv_kernel_size)))
        moe = None
        if megazord:
            moe = _hero_plan(root, cfg, quant, hero_spec, i)
        elif selected is None or i in selected:
            routed = index
            if subset:
                path = root / f"routed_L{i:02d}.safetensors"
                routed = _Index.shard(path)
                if duplicates := seen.intersection(routed.tensors):
                    raise ValueError(f"Duplicate tensor {min(duplicates)!r} in {path} and another selected shard")
                seen.update(routed.tensors)
                routed.check_metadata("layer", i)
                routed.check_metadata("quant_method", "exl3")
                routed.check_metadata("codebook", "mul1")

            def experts(name, shape):
                return tuple(_qproj(routed, f"layers.{i}.experts.{e}.{name}", shape, quant, packed_only=True)
                             for e in range(cfg.num_experts))
            moe = _make(qw._RoutedProjections, experts("gate_up", (2 * mid, h)), experts("down", (h, mid)))
        pff = f"{p}.mlp"
        layers.append(_make(qw._Layer, i, _qhc(index, f"{p}.attn_hyper_connection", cfg),
                            _qhc(index, f"{p}.mlp_hyper_connection", cfg),
                            _fp32(index, f"{pff}.gate.weight", (cfg.num_experts, h)),
                            proj(f"{pff}.shared_expert.gate_proj", (sh, h)),
                            proj(f"{pff}.shared_expert.up_proj", (sh, h)),
                            proj(f"{pff}.shared_expert.down_proj", (h, sh)),
                            proj(f"{pff}.shared_expert_gate", (1, h), compress=False), attn, ple, moe))
    weights = None if subset else _make(qw._Weights, cfg, "bfloat16", embedding, tuple(layers), final_hc, head)
    return _Checkpoint(cfg, weights, () if hple is None else (hple.path,), vision)


def _hero_config(cfg, quant):
    if quant.get("quant_method") != "hadamard_gptq_herow2_mlx":
        raise ValueError("Megazord Qwen4 requires quant_method='hadamard_gptq_herow2_mlx'")
    gs, block, seed = (quant.get(key, default) for key, default in
                       (("group_size", 64), ("hadamard_block_size", 64), ("hadamard_seed", 42)))
    if (type(gs) is not int or gs not in (32, 64) or block != 64 or type(seed) is not int or seed < 0
            or cfg.hidden_size % 64 or cfg.moe_intermediate_size % 64):
        raise ValueError("Megazord needs signed block-64 Hadamard, group_size 32/64 and width multiples of 64")
    tiers = []
    for key in ("gu_tiers", "dn_tiers"):
        t = quant.get(key)
        if (not isinstance(t, list) or not t or any(not isinstance(item, list) or len(item) != 2
                or any(type(v) is not int for v in item) or item[0] <= 0 or item[1] not in (2, 3, 4) for item in t)
                or sum(item[0] for item in t) != cfg.num_experts):
            raise ValueError(f"Invalid Megazord {key}; bucket counts must cover all configured experts")
        tiers.append(t)
    return gs, seed, *tiers


def _hero_plan(root, cfg, quant, spec, layer):
    index = _Index.shard(root / f"routed_L{layer:02d}.safetensors")
    group, seed, gu, dn = spec
    for key, value in (("layer", layer), ("rot_seed", seed), ("group_size", group),
                       ("gu_n_buckets", len(gu)), ("dn_n_buckets", len(dn))):
        index.check_metadata(key, value)
    for key in ("schedule", "gptq_in"):
        if key in quant:
            index.check_metadata(key, quant[key])

    def buckets(prefix, tiers, n, k):
        result = []
        for i, (count, bits) in enumerate(tiers):
            key = f"{prefix}.b{i}"
            index.check_metadata(f"{key}.bits", bits)
            ids = index.require(f"{key}.expert_ids", (count,), ("I32",))
            weight = index.require(f"{key}.weight", (count, n, k * bits // 32), ("U32",))
            scales, biases = (index.require(f"{key}.{suffix}", (count, n, k // group))
                              for suffix in ("scales", "biases"))
            if scales.dtype != biases.dtype:
                raise ValueError(f"Mismatched HERO scale and bias dtypes in {key}")
            result.append((ids, weight, scales, biases, bits, _PRECISION[scales.dtype]))
        return tuple(result)

    h, mid = cfg.hidden_size, cfg.moe_intermediate_size
    return _make(_CheckpointHero, layer, cfg.num_experts, group, seed, buckets("gu", gu, 2 * mid, h),
                 buckets("dn", dn, h, mid))


class _CheckpointHero(qw._TypedRoutedHero):
    """Batched HERO bank preserving the original 2/3/4-bit packing and BF16 metadata."""

    def __init__(self, layer, count, group, seed, gu, dn):
        def by_id(buckets):
            experts = {}
            for ids, w, scales, biases, bits, precision in buckets:
                for local, value in enumerate(ids):
                    e = int(value)
                    if e in experts or not 0 <= e < count:
                        raise ValueError(f"Megazord layer {layer} has duplicate or out-of-range expert ID {e}")
                    raw_precision = "bfloat16" if precision == "bfloat16" else "float16"
                    experts[e] = AffineLinear(w[local], scales[local], biases[local], bits, group, raw_precision)
            if len(experts) != count:
                raise ValueError(f"Megazord layer {layer} does not cover all expert IDs")
            return experts

        self.gu, self.dn = by_id(gu), by_id(dn)
        self.gu_cast, self.dn_cast = len(gu) > 1, len(dn) > 1
        self.signs = np.random.default_rng(seed).choice(np.array([-1, 1], dtype=np.float32), size=64)
        self.gu_signs = self.dn_signs = self.signs
        self.dtype = "bfloat16"

    @staticmethod
    def _projection_dtype(expert, activation, force_cast):
        precision = "float32" if expert.scales.dtype == np.float32 else expert.metadata_dtype
        return activation if force_cast else qw._promote(activation, precision)


def _deepseek_config(raw, quantization):
    outer = raw
    raw = raw.get("text_config", raw)
    required = ("vocab_size hidden_size num_hidden_layers num_attention_heads q_lora_rank kv_lora_rank "
                "qk_nope_head_dim qk_rope_head_dim v_head_dim")
    if "qk_nope_head_dim" not in raw and raw.get("model_type") in ("deepseek_v4", "deepseek_v4_1"):
        raise ValueError("Raw DeepSeek Flash EXL3 does not match the Zord MLA/HC runtime config")
    optional = dict(hc_count=4, hc_lowrank=256, num_experts=raw.get("n_routed_experts", 256), num_experts_per_tok=8,
                    moe_intermediate_size=512, shared_expert_intermediate_size=1024, ngram_size=3,
                    heads_per_ngram=8, ngram_vocab_size_base=10000000, engram_row_dim=128, engram_conv_kernel_size=4)
    data = {key: int(raw[key]) for key in required.split()} | {key: int(raw.get(key, v)) for key, v in optional.items()}
    image_id = outer.get("image_token_id", raw.get("image_token_id"))
    cfg = ds._SyntheticConfig(**data,
        model_name=str(quantization.get("model_name", raw.get("model_name", "thundron/DeepSeek-V4.1-Flash-1214-MixedBit-EXL3"))),
        eos_token_id=_eos(raw.get("eos_token_id", outer.get("eos_token_id", 1))), routing_func=str(raw.get("routing_func", "sigmoid")),
        norm_topk_prob=bool(raw.get("norm_topk_prob", True)), rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
        engram_layer_indices=tuple(map(int, raw.get("engram_layer_indices", ()))),
        rope_theta=float(raw.get("rope_theta", 10000.0)),
        image_token_id=int(image_id) if image_id is not None else None,
    )
    _positive(cfg, required + " hc_count hc_lowrank num_experts num_experts_per_tok moe_intermediate_size "
               "shared_expert_intermediate_size")
    if cfg.qk_rope_head_dim % 2 or cfg.routing_func not in ("sigmoid", "softmax"):
        raise ValueError("DeepSeek requires an even RoPE width and sigmoid or softmax routing")
    layers = cfg.engram_layer_indices
    if len(set(layers)) != len(layers) or any(not 0 <= i < cfg.num_hidden_layers for i in layers):
        raise ValueError("Invalid DeepSeek Engram layer indices")
    if layers:
        if cfg.ngram_size < 2:
            raise ValueError("DeepSeek Engram requires ngram_size >= 2")
        _positive(cfg, "heads_per_ngram ngram_vocab_size_base engram_row_dim engram_conv_kernel_size")
    return cfg


@dataclass(frozen=True)
class _BiasedDeepSeekProjection(ds._Projection):
    """EXL3 bias follows activation rounding, not the packed FP32 dot product."""

    bias: np.ndarray | None = None

    def __call__(self, backend, x, activation, *, promote=False):
        y = super().__call__(backend, x, activation, promote=promote)
        dtype = self.dtype(activation, promote=promote)
        return round_precision(y + round_precision(self.bias, dtype), dtype)


def _deepseek_plan(root, *, load_vision=False, vision_model_dir=None):
    quant = _config(root, "quantization_config.json")
    _exl3_config(quant, "DeepSeek EXL3")
    cfg = _deepseek_config(_config(root, "config.json"), quant)
    index = _Index.directory(root)
    cfg, vision = _vision_plan(root, index, cfg, vision_model_dir, load_vision, deepseek=True)
    h, width, rank, mid, sh = (cfg.hidden_size, cfg.hidden_size * cfg.hc_count, cfg.hc_lowrank,
                              cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size)

    def proj(stem, shape, *, packed_only=False, packed_ok=True, router=False):
        if packed_ok and (packed_only or index.has(f"{stem}.trellis")):
            weight, bias = _exl3(index, stem, shape, quant)
            if bias is not None:
                return _make(_BiasedDeepSeekProjection, weight, None, None, None, bias)
            return _make(ds._Projection, weight)
        value, precision = _dense_plan(index, f"{stem}.weight", shape)
        return _make(ds._Projection, value, "float32" if router else precision)

    def hc(stem, *, inject=True, final=False):
        down, up, inj = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight") if final else (
            "w_down", "w_up", "w_inject")
        return _make(ds._HC, _fp32(index, f"{stem}.hc_norm.weight", (width,)),
                     proj(f"{stem}.{down}", (rank, width), packed_ok=False),
                     proj(f"{stem}.{up}", (width, rank), packed_ok=False),
                     proj(f"{stem}.{inj}", (cfg.hc_count, width), packed_ok=False) if inject else None)

    if index.has("embed.weight") and not index.has("model.embed_tokens.weight"):
        raise ValueError("Raw DeepSeek Flash EXL3 (embed.weight, layers.*.attn/ffn) does not match the Zord MLA/HC runtime")
    # The existing MLA runtime indexes a NumPy embedding array directly.
    embedding = _fp32(index, "model.embed_tokens.weight", (cfg.vocab_size, h))
    final_hc = hc("model.hyper_connection_mixer", inject=False, final=True)
    head = proj("head" if index.has("head.trellis") else "lm_head", (cfg.vocab_size, h))
    layers, hple_paths = [], []
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        a, f = f"{p}.self_attn", f"{p}.mlp"
        q_width, kv_width = cfg.q_lora_rank, cfg.kv_lora_rank
        nope, rope, v, nh = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim, cfg.num_attention_heads
        mla = _make(ds._MLA, proj(f"{a}.q_a_proj", (q_width, h)), _fp32(index, f"{a}.q_a_layernorm.weight", (q_width,)),
                    proj(f"{a}.q_b_proj", (nh * (nope + rope), q_width)),
                    proj(f"{a}.kv_a_proj_with_mqa", (kv_width + rope, h)),
                    _fp32(index, f"{a}.kv_a_layernorm.weight", (kv_width,)),
                    proj(f"{a}.kv_b_proj", (nh * (nope + v), kv_width)), proj(f"{a}.o_proj", (h, nh * v)))
        experts = tuple(tuple(proj(f"{f}.experts.{e}.{name}_proj", shape, packed_only=True)
                              for name, shape in (("gate", (mid, h)), ("up", (mid, h)), ("down", (h, mid))))
                        for e in range(cfg.num_experts))
        bias_key = f"{f}.gate.e_score_correction_bias"
        bias = _fp32(index, bias_key, (cfg.num_experts,)) if index.has(bias_key) else None
        engram = None
        if i in cfg.engram_layer_indices:
            paths = sorted(root.glob(f"engram_L{i:02d}_*.hple"))
            if len(paths) > 1:
                raise ValueError(f"Multiple bundled HPLE Engram tables for DeepSeek layer {i}")
            if paths:
                hple = _hple(paths[0], cfg.engram_row_dim, int(ds._ple_heads(cfg)[0].sum()))
                hple_paths.append(hple.path)
                e = f"{p}.engram"
                dim = (cfg.ngram_size - 1) * cfg.heads_per_ngram * cfg.engram_row_dim
                engram = _make(ds._Engram, index.require(f"{e}.layer_multipliers", (cfg.ngram_size,), ("I64",)), hple,
                               proj(f"{e}.key_proj", (width, dim), packed_ok=False),
                               proj(f"{e}.value_proj", (h, dim), packed_ok=False),
                               *(_fp32(index, f"{e}.norm_{n}.weight", (width,)) for n in ("key", "query", "conv")),
                               _make(_squeeze_conv, _fp32(index, f"{e}.conv1d.weight",
                                                         (width, 1, cfg.engram_conv_kernel_size))))
        layers.append(_make(ds._Layer, i, hc(f"{p}.attn_hc"), hc(f"{p}.mlp_hc"), mla,
                            proj(f"{f}.gate", (cfg.num_experts, h), packed_ok=False, router=True), bias,
                            proj(f"{f}.shared_experts.gate_proj", (sh, h)), proj(f"{f}.shared_experts.up_proj", (sh, h)),
                            proj(f"{f}.shared_experts.down_proj", (h, sh)), _make(ds._RoutedExperts, experts), engram))
    return _Checkpoint(cfg, _make(ds._Weights, cfg, embedding, tuple(layers), final_hc, head, "bfloat16"),
                       tuple(hple_paths), vision)


def _squeeze_conv(x):
    return x[:, 0, :]


def inspect_vulkan_megazord_qwen4(megazord_dir, *, ple_hple_path=None):
    """Validate text weight and HPLE headers and return the native Qwen4 config."""
    return _qwen_plan(Path(megazord_dir), ple_hple_path, None, megazord=True).config


def inspect_vulkan_qwen4_exl3(exl3_dir, *, ple_hple_path=None, routed_layers=None):
    """Validate Qwen4 EXL3 headers and return the native Qwen4 config.

    By default all text tensors and any required HPLE header are validated.
    Pass zero-based ``routed_layers`` (e.g. ``(0,)``) for a partial Nano
    export: validate ``dense.safetensors`` across all layers and only those
    ``routed_L{NN}.safetensors`` shards. Do not look for HPLE in subset mode
    unless an explicit HPLE path is supplied.
    """
    return _qwen_plan(Path(exl3_dir), ple_hple_path, None, megazord=False, routed_layers=routed_layers).config


def inspect_vulkan_deepseek_exl3(exl3_dir):
    """Validate Zord DeepSeek EXL3 text headers and return the native config."""
    return _deepseek_plan(Path(exl3_dir)).config


def load_vulkan_megazord_qwen4(
    megazord_dir, *, ple_hple_path=None, dense_bits=None, kv_bits=None, load_vision=True, vision_model_dir=None,
) -> qw.VulkanQwen4Runtime:
    """Load Megazord HERO+w2 Qwen4 and optional NumPy image/video weights."""
    kv_bits = _check_bits(dense_bits, kv_bits)
    plan = _qwen_plan(Path(megazord_dir), ple_hple_path, dense_bits, megazord=True,
                      load_vision=load_vision, vision_model_dir=vision_model_dir)
    return plan.load(qw.VulkanQwen4Runtime, kv_bits)


def load_vulkan_qwen4_exl3(
    exl3_dir, *, ple_hple_path=None, dense_bits=None, kv_bits=None, load_vision=True, vision_model_dir=None,
) -> qw.VulkanQwen4Runtime:
    """Load Qwen4 EXL3 mul1 plus native tensors and optional NumPy vision weights."""
    kv_bits = _check_bits(dense_bits, kv_bits)
    plan = _qwen_plan(Path(exl3_dir), ple_hple_path, dense_bits, megazord=False,
                      load_vision=load_vision, vision_model_dir=vision_model_dir)
    return plan.load(qw.VulkanQwen4Runtime, kv_bits)


def load_vulkan_deepseek_exl3(
    exl3_dir, *, kv_bits=None, load_vision=True, vision_model_dir=None,
) -> ds.VulkanDeepSeekRuntime:
    """Load Zord's DeepSeek MLA/HC EXL3 checkpoint and optional NumPy still-image tower."""
    kv_bits = _check_bits(None, kv_bits)
    plan = _deepseek_plan(Path(exl3_dir), load_vision=load_vision, vision_model_dir=vision_model_dir)
    return plan.load(ds.VulkanDeepSeekRuntime, kv_bits)

