"""Native Qwen4 vision tower and processor (no Transformers dependency)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, fields, replace
from io import BytesIO
import json
import math
from pathlib import Path
import struct
from typing import TYPE_CHECKING, Any, Mapping, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

__all__ = [
    "Qwen4VisionConfig", "Qwen4VisionEncoder", "VisionEncoder",
    "expected_vision_tensor_shapes", "load_qwen4_vision_encoder",
    "preprocess_image", "preprocess_video_frames", "load_image_from_url_or_path", "compute_mrope_position_ids",
]

_PREFIX = "model.visual."
# Restrict still-image inputs to raster formats; do not invoke external delegates (e.g. EPS).
_RASTER_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF", "AVIF")


@dataclass(frozen=True)
class Qwen4VisionConfig:
    """Defaults for Qwen4-35B-A3B, including the shipped processor metadata."""

    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2048
    hidden_act: str = "gelu_pytorch_tanh"
    rope_theta: float = 10_000.0
    layer_norm_eps: float = 1e-6
    merger_postshuffle_norm: bool = False
    image_min_pixels: int = 65_536
    image_max_pixels: int = 16_777_216
    video_min_pixels: int = 4_096
    video_max_pixels: int = 25_165_824
    image_mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    image_std: tuple[float, ...] = (0.5, 0.5, 0.5)
    video_mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    video_std: tuple[float, ...] = (0.5, 0.5, 0.5)

    def __post_init__(self) -> None:
        for name in (
            "depth", "hidden_size", "intermediate_size", "num_heads", "in_channels", "patch_size",
            "temporal_patch_size", "spatial_merge_size", "num_position_embeddings", "out_hidden_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < (0 if name == "depth" else 1):
                raise ValueError(f"Invalid vision config {name}: {value!r}")
        if self.hidden_size % (4 * self.num_heads):
            raise ValueError("vision head dimension must be a multiple of 4 for axial RoPE")
        if self.position_grid_size ** 2 != self.num_position_embeddings:
            raise ValueError("vision position embedding table must form a square grid")
        if self.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(f"Unsupported vision hidden_act: {self.hidden_act!r}")
        for value in (self.rope_theta, self.layer_norm_eps):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("vision RoPE base and LayerNorm epsilon must be positive finite values")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    @property
    def position_grid_size(self) -> int:
        return math.isqrt(self.num_position_embeddings)

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> Qwen4VisionConfig:
        """Read vision config and available image/video processor JSON, never weights."""
        directory = Path(model_dir)
        path = directory / "config.json"
        options: dict[str, Any] = {}
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw = raw.get("vision_config", raw if "patch_size" in raw else {})
            if not isinstance(raw, dict):
                raise ValueError(f"Invalid vision_config in {path}")
            if raw.get("deepstack_visual_indexes"):
                raise ValueError("Qwen4 native vision does not support DeepStack")
            options = {f.name: raw[f.name] for f in fields(cls) if f.name in raw}
            rope = raw.get("rope_parameters") or {}
            if rope.get("rope_type", "axial") != "axial":
                raise ValueError("Qwen4 vision requires axial RoPE")
            if "rope_theta" in rope:
                options["rope_theta"] = rope["rope_theta"]
        cfg = cls(**options)
        processor_options: dict[str, Any] = {}
        for kind, filename in (("image", "preprocessor_config.json"), ("video", "video_preprocessor_config.json")):
            path = directory / filename
            if not path.is_file():
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            for key, expected in (
                ("patch_size", cfg.patch_size), ("temporal_patch_size", cfg.temporal_patch_size),
                ("merge_size", cfg.spatial_merge_size),
            ):
                if raw.get(key, expected) != expected:
                    raise ValueError(f"{path}: {key} disagrees with vision_config")
            size = raw.get("size", {})
            for bound, key in (("min_pixels", "shortest_edge"), ("max_pixels", "longest_edge")):
                if key in size:
                    processor_options[f"{kind}_{bound}"] = size[key]
                elif bound in raw:
                    processor_options[f"{kind}_{bound}"] = raw[bound]
            for stat in ("mean", "std"):
                if f"image_{stat}" in raw:
                    processor_options[f"{kind}_{stat}"] = tuple(raw[f"image_{stat}"])
        return replace(cfg, **processor_options)

    def expected_tensor_shapes(self, *, prefix: str = _PREFIX) -> dict[str, tuple[int, ...]]:
        return expected_vision_tensor_shapes(self, prefix=prefix)


def expected_vision_tensor_shapes(
    config: Qwen4VisionConfig | None = None, *, prefix: str = _PREFIX,
) -> dict[str, tuple[int, ...]]:
    """Expected safetensors names and shapes without opening or allocating weights.

    The default uses the original checkpoint namespace; use ``prefix=""`` for
    weights relative to the vision tower. Set ``config.merger_postshuffle_norm``
    when describing an alternate header with a widened merger norm.
    """
    c = config or Qwen4VisionConfig()
    d, f = c.hidden_size, c.intermediate_size
    merged = d * c.spatial_merge_size ** 2
    norm = merged if c.merger_postshuffle_norm else d
    shapes = {
        "patch_embed.proj.weight": (d, c.in_channels, c.temporal_patch_size, c.patch_size, c.patch_size),
        "patch_embed.proj.bias": (d,),
        "pos_embed.weight": (c.num_position_embeddings, d),
        "merger.norm.weight": (norm,), "merger.norm.bias": (norm,),
        "merger.linear_fc1.weight": (merged, merged), "merger.linear_fc1.bias": (merged,),
        "merger.linear_fc2.weight": (c.out_hidden_size, merged), "merger.linear_fc2.bias": (c.out_hidden_size,),
    }
    block = {
        "norm1.weight": (d,), "norm1.bias": (d,), "norm2.weight": (d,), "norm2.bias": (d,),
        "attn.qkv.weight": (3 * d, d), "attn.qkv.bias": (3 * d,),
        "attn.proj.weight": (d, d), "attn.proj.bias": (d,),
        "mlp.linear_fc1.weight": (f, d), "mlp.linear_fc1.bias": (f,),
        "mlp.linear_fc2.weight": (d, f), "mlp.linear_fc2.bias": (d,),
    }
    for i in range(c.depth):
        shapes.update({f"blocks.{i}.{key}": shape for key, shape in block.items()})
    return {f"{prefix}{key}": shape for key, shape in shapes.items()}


def _check_shapes(
    config: Qwen4VisionConfig, shapes: Mapping[str, tuple[int, ...]], prefix: str,
) -> Qwen4VisionConfig:
    norm = shapes.get(prefix + "merger.norm.weight")
    d = config.hidden_size
    if norm == (d,):
        config = replace(config, merger_postshuffle_norm=False)
    elif norm == (d * config.spatial_merge_size ** 2,):
        config = replace(config, merger_postshuffle_norm=True)
    expected = expected_vision_tensor_shapes(config, prefix=prefix)
    if shapes.keys() != expected.keys():
        missing = sorted(expected.keys() - shapes.keys())
        extra = sorted(shapes.keys() - expected.keys())
        raise ValueError(f"Invalid Qwen4 vision tensors: missing={missing[:10]}, unexpected={extra[:10]}")
    for key, shape in expected.items():
        if shapes[key] != shape:
            raise ValueError(f"Invalid Qwen4 vision tensor {key}: got {shapes[key]}, expected {shape}")
    return config


class _VisionConfigLike(Protocol):
    @property
    def spatial_merge_size(self) -> int: ...


@runtime_checkable
class VisionEncoder(Protocol):
    """Encode packed patches into one language-model vector per spatial merge block."""

    @property
    def config(self) -> _VisionConfigLike: ...

    def __call__(self, pixel_values: Any, grid_thw: Any) -> Any: ...


def _grid_rows(grid_thw: Any, merge: int) -> list[tuple[int, int, int]]:
    grid = np.asarray(grid_thw)
    if grid.ndim != 2 or grid.shape[1] != 3 or not len(grid) or grid.dtype.kind not in "iu":
        raise ValueError("grid_thw must be a nonempty integer array of shape [items, 3]")
    rows = [tuple(row) for row in grid.tolist()]
    if any(t < 1 or h < 1 or w < 1 or h % merge or w % merge for t, h, w in rows):
        raise ValueError("grid_thw values must be positive and H/W divisible by spatial_merge_size")
    return rows


def _mrope_grid_rows(grid_thw: Any, merge: int, name: str) -> list[tuple[int, int, int]]:
    if grid_thw is None:
        return []
    grid = np.asarray(grid_thw)
    if grid.shape in ((0,), (0, 3)):
        return []
    if grid.shape == (3,):
        grid = grid[None, :]
    try:
        return [(t, h // merge, w // merge) for t, h, w in _grid_rows(grid, merge)]
    except ValueError as exc:
        raise ValueError(f"Invalid {name}_grid_thw: {exc}") from exc


def compute_mrope_position_ids(
    input_ids: np.ndarray | list[int],
    *,
    image_grid_thw=None,
    video_grid_thw=None,
    vision_start_token_id: int,
    image_token_id: int,
    video_token_id: int,
    spatial_merge_size: int,
) -> tuple[np.ndarray, int]:
    """Return relative (T,H,W) positions and the difference from physical cache length.

    Text advances all axes together. Whole video runs and timestamp-delimited
    runs (one per temporal patch, each with a fresh text offset) are supported.
    """
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    if len({vision_start_token_id, image_token_id, video_token_id}) != 3:
        raise ValueError("vision start, image and video token IDs must be distinct")
    ids = np.asarray(input_ids).reshape(-1)
    grids = {
        image_token_id: _mrope_grid_rows(image_grid_thw, spatial_merge_size, "image"),
        video_token_id: _mrope_grid_rows(video_grid_thw, spatial_merge_size, "video"),
    }
    consumed = dict.fromkeys(grids, 0)
    pending_video_slices = 0
    positions = np.empty((3, len(ids)), dtype=np.int64)
    pads = np.flatnonzero((ids == image_token_id) | (ids == video_token_id))
    boundaries = np.flatnonzero((np.diff(pads) != 1) | (np.diff(ids[pads]) != 0)) + 1
    last = next_pos = 0
    for run in np.split(pads, boundaries) if len(pads) else ():
        start, stop = int(run[0]), int(run[-1]) + 1
        if start == 0 or ids[start - 1] != vision_start_token_id:
            raise ValueError("Visual placeholder run must follow a vision start token")
        token = int(ids[start])
        name = "image" if token == image_token_id else "video"
        index = consumed[token]
        if index >= len(grids[token]):
            raise ValueError(f"Missing {name} grid for placeholder run")
        t, h, w = grids[token][index]
        if pending_video_slices and token != video_token_id:
            raise ValueError("Image placeholder run interrupts a video grid")
        if token == video_token_id and (pending_video_slices or stop - start == h * w):
            pending_video_slices = (pending_video_slices or t) - 1
            t = 1
        if stop - start != t * h * w:
            raise ValueError(f"{name} placeholder count ({stop - start}) does not match grid ({t * h * w})")
        if token != video_token_id or not pending_video_slices:
            consumed[token] += 1

        positions[:, last:start] = np.arange(next_pos, next_pos + start - last, dtype=np.int64)
        next_pos += start - last
        # W changes fastest, matching the merger's flattened feature order.
        positions[0, start:stop] = next_pos + np.repeat(np.arange(t), h * w)
        positions[1, start:stop] = next_pos + np.tile(np.repeat(np.arange(h), w), t)
        positions[2, start:stop] = next_pos + np.tile(np.arange(w), t * h)
        next_pos += max(t, h, w)
        last = stop

    if any(consumed[token] != len(rows) for token, rows in grids.items()):
        raise ValueError("Visual grids do not match the placeholder runs in input_ids")
    positions[:, last:] = np.arange(next_pos, next_pos + len(ids) - last, dtype=np.int64)
    return positions, next_pos - last


def _spatial_coords(h: int, w: int, merge: int) -> tuple[np.ndarray, np.ndarray]:
    patch = np.arange(h * w, dtype=np.int32)
    block, inner = np.divmod(patch, merge ** 2)
    block_h, block_w = np.divmod(block, w // merge)
    inner_h, inner_w = np.divmod(inner, merge)
    return block_h * merge + inner_h, block_w * merge + inner_w


def _interpolation_taps(
    row: np.ndarray, col: np.ndarray, h: int, w: int, side: int,
) -> tuple[np.ndarray, np.ndarray]:
    def axis(p: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        src = p.astype(np.float32) * (side - 1) / max(n - 1, 1)
        low = src.astype(np.int32)
        frac = src - low.astype(np.float32)
        return np.stack((low, np.minimum(low + 1, side - 1)), axis=1), np.stack((1 - frac, frac), axis=1)

    hi, hw = axis(row, h)
    wi, ww = axis(col, w)
    return (hi[:, :, None] * side + wi[:, None, :]).reshape(-1, 4), (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)


class Qwen4VisionEncoder:
    """Qwen4 vision forward with MLX, NumPy, or Vulkan projections.

    For synthetic tests use ``Qwen4VisionEncoder(config, weights)`` with small
    dimensions (``depth=0`` is valid) and NumPy floating-point arrays matching
    ``expected_vision_tensor_shapes(config)``. ``weights`` can use the full
    ``model.visual.`` names or the same names without that prefix. Pass
    ``backend="mlx"`` for MLX arrays/execution at checkpoint precision, or
    ``backend="numpy"`` for FP32 CPU execution, or ``backend="vulkan"`` for
    FP32 NumPy activations with Zig/Vulkan projections. Inputs are merge-ordered flattened patches
    ``[N, C*T*P*P]`` and integer ``[items, 3]`` grids; output is
    ``[N // spatial_merge_size**2, out_hidden_size]`` in the same item order.
    """

    def __init__(
        self, config: Qwen4VisionConfig, weights: Mapping[str, Any], *, backend: str = "numpy", vulkan_backend=None,
    ) -> None:
        if backend not in {"numpy", "mlx", "vulkan"}:
            raise ValueError(f"Unknown vision backend {backend!r}")
        prefix = _PREFIX if any(key.startswith(_PREFIX) for key in weights) else ""
        self.config = _check_shapes(config, {key: tuple(value.shape) for key, value in weights.items()}, prefix)
        self._mx = self._vk = None
        if backend == "vulkan":
            from ._vulkan_vision import VisionProjections

            self._vk = VisionProjections(vulkan_backend)
        if backend == "mlx":
            import mlx.core as mx

            self._mx = mx
            arrays = {k[len(prefix):]: v if isinstance(v, mx.array) else mx.array(v) for k, v in weights.items()}
            self._dtype = arrays["patch_embed.proj.weight"].dtype
            if self._dtype not in (mx.bfloat16, mx.float16, mx.float32):
                raise ValueError(f"Unsupported vision weights dtype: {self._dtype}")
            self._w = {k: v if v.dtype == self._dtype else v.astype(self._dtype) for k, v in arrays.items()}
            # BF16 checkpoint bit views (and user-provided arrays) may be lazy.
            # Evaluate them on the loading thread before HTTP workers use them.
            mx.eval(self._w)
        else:
            self._dtype = np.float32
            self._w = {k[len(prefix):]: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

        dim = self.config.head_dim // 2
        self._inv_freq = 1.0 / (self.config.rope_theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))

    def _linear(self, x: Any, name: str, *, flatten_kernel: bool = False) -> Any:
        weight, bias = self._w[name + ".weight"], self._w[name + ".bias"]
        if flatten_kernel:
            weight = weight.reshape(weight.shape[0], -1)
        if self._vk is not None:
            return self._vk.linear(name, x, weight) + bias
        return self._mx.addmm(bias, x, weight.T) if self._mx is not None else x @ weight.T + bias

    def _norm(self, x: Any, name: str) -> Any:
        w, b = self._w[name + ".weight"], self._w[name + ".bias"]
        eps, mx = self.config.layer_norm_eps, self._mx
        if mx is not None:
            return mx.fast.layer_norm(x, w, b, eps)
        center = x - x.mean(axis=-1, keepdims=True)
        return center / np.sqrt((center * center).mean(axis=-1, keepdims=True) + eps) * w + b

    def _gelu(self, x: Any, *, tanh: bool) -> Any:
        mx = self._mx
        f = x.astype(mx.float32) if mx is not None else x
        if tanh:
            ops = mx if mx is not None else np
            y = f * (0.5 * (1 + ops.tanh(math.sqrt(2 / math.pi) * (f + 0.044715 * f * f * f))))
        else:
            # Qwen4 uses exact GELU in the merger, unlike the block MLPs.
            erf = mx.erf if mx is not None else np.vectorize(math.erf, otypes=[np.float32])
            y = f * (0.5 * (1 + erf(f * (2 ** -0.5))))
        return y.astype(x.dtype)

    def _positions(self, rows: list[tuple[int, int, int]]) -> tuple[Any, Any, Any]:
        mx, c = self._mx, self.config
        ops = mx if mx is not None else np
        pos, angles = [], []
        table = self._w["pos_embed.weight"]
        for t, h, w in rows:
            row, col = _spatial_coords(h, w, c.spatial_merge_size)
            idx, coeff = _interpolation_taps(row, col, h, w, c.position_grid_size)
            if mx is not None:
                idx, coeff = mx.array(idx), mx.array(coeff)
            # Interpolate in float32 even for a BF16 table. Only then repeat in time.
            p = (table[idx] * coeff[:, :, None]).sum(axis=1).astype(self._dtype)
            pos.append(ops.tile(p, (t, 1)))
            xy = np.stack((row, col), axis=1).astype(np.float32)
            half_angles = (xy[..., None] * self._inv_freq).reshape(h * w, -1)
            angles.append(np.tile(half_angles, (t, 2)))
        angles = np.concatenate(angles)[:, None, :]
        if mx is not None:
            angles = mx.array(angles)
        return ops.concatenate(pos), ops.cos(angles), ops.sin(angles)

    def _rotate(self, x: Any, cos: Any, sin: Any) -> Any:
        mx = self._mx
        ops = mx if mx is not None else np
        f = x.astype(mx.float32) if mx is not None else x
        a, b = ops.split(f, 2, axis=-1)
        return (f * cos + ops.concatenate((-b, a), axis=-1) * sin).astype(x.dtype)

    def _sdpa(self, q: Any, k: Any, v: Any) -> Any:
        mx = self._mx
        scale, dim = self.config.head_dim ** -0.5, q.shape[-1]
        # Metal SDPA's fused kernels use fixed head sizes. Zero padding leaves
        # all dot products unchanged; keep the scale of the *original* head.
        if mx is not None and mx.default_device() == mx.gpu and dim <= 128:
            padded = next(d for d in (32, 64, 96, 128) if d >= dim)
            if padded != dim:
                pad = [(0, 0)] * 3 + [(0, padded - dim)]
                q, k, v = (mx.pad(x, pad) for x in (q, k, v))
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)[..., :dim]

        ops = mx if mx is not None else np
        seq_len = q.shape[2]
        # CPU/unfused path: bound score memory without limiting any key range.
        q_step = max(1, (4 * 1024 ** 2) // (q.shape[1] * seq_len))
        frames = []
        for i in range(q.shape[0]):
            keys = k[i:i + 1]
            values = v[i:i + 1]
            chunks = []
            for start in range(0, seq_len, q_step):
                queries = q[i:i + 1, :, start:start + q_step]
                if mx is not None:
                    out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale)
                    if q_step < seq_len:
                        mx.eval(out)
                else:
                    score = (queries @ keys.swapaxes(-1, -2)) * scale
                    score -= score.max(axis=-1, keepdims=True)
                    np.exp(score, out=score)
                    score /= score.sum(axis=-1, keepdims=True)
                    out = score @ values
                chunks.append(out)
            frames.append(ops.concatenate(chunks, axis=2) if len(chunks) > 1 else chunks[0])
        return ops.concatenate(frames, axis=0) if len(frames) > 1 else frames[0]

    def _attention(self, x: Any, block: str, rows: list[tuple[int, int, int]], cos: Any, sin: Any) -> Any:
        c, ops = self.config, self._mx if self._mx is not None else np
        qkv = self._linear(x, block + ".attn.qkv").reshape(x.shape[0], 3, c.num_heads, c.head_dim)
        q, k, v = self._rotate(qkv[:, 0], cos, sin), self._rotate(qkv[:, 1], cos, sin), qkv[:, 2]
        output, start = [], 0
        for t, h, w in rows:
            end = start + t * h * w
            # T is a batch dimension, never the attention sequence dimension.
            parts = (a[start:end].reshape(t, h * w, c.num_heads, c.head_dim).transpose(0, 2, 1, 3) for a in (q, k, v))
            a = self._sdpa(*parts).transpose(0, 2, 1, 3).reshape(end - start, c.hidden_size)
            output.append(a)
            start = end
        return self._linear(ops.concatenate(output) if len(output) > 1 else output[0], block + ".attn.proj")

    def __call__(self, pixel_values: Any, grid_thw: Any) -> Any:
        c, mx = self.config, self._mx
        rows = _grid_rows(grid_thw, c.spatial_merge_size)
        shape = (sum(t * h * w for t, h, w in rows), c.patch_dim)
        x = mx.array(pixel_values).astype(self._dtype) if mx is not None else np.asarray(pixel_values, dtype=np.float32)
        if x.shape != shape:
            raise ValueError(f"pixel_values shape {x.shape} does not match grid_thw (expected {shape})")
        pos, cos, sin = self._positions(rows)
        # One non-overlapping Conv3D window per row; the checkpoint is [O,C,T,P,P].
        x = self._linear(x, "patch_embed.proj", flatten_kernel=True) + pos
        for i in range(c.depth):
            block = f"blocks.{i}"
            x = x + self._attention(self._norm(x, block + ".norm1"), block, rows, cos, sin)
            f = self._linear(self._norm(x, block + ".norm2"), block + ".mlp.linear_fc1")
            x = x + self._linear(self._gelu(f, tanh=True), block + ".mlp.linear_fc2")
            if mx is not None:
                mx.eval(x)  # Do not keep a clip's intermediate activations across layers.

        merged_dim = c.hidden_size * c.spatial_merge_size ** 2
        if c.merger_postshuffle_norm:
            x = self._norm(x.reshape(-1, merged_dim), "merger.norm")
        else:
            x = self._norm(x, "merger.norm").reshape(-1, merged_dim)
        x = self._gelu(self._linear(x, "merger.linear_fc1"), tanh=False)
        return self._linear(x, "merger.linear_fc2")


def _read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb", buffering=0) as f:
        size_bytes = f.read(8)
        if len(size_bytes) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        (size,) = struct.unpack("<Q", size_bytes)
        if not 2 <= size <= 100_000_000:
            raise ValueError(f"Invalid safetensors header size: {path}")
        data = f.read(size)
        if len(data) != size:
            raise ValueError(f"Truncated safetensors header: {path}")
        header = json.loads(data)
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header object: {path}")
    header.pop("__metadata__", None)
    return header, 8 + size


def _vision_manifest(directory: Path, config: Qwen4VisionConfig) -> tuple[Qwen4VisionConfig, dict]:
    standalone = directory / "vision.safetensors"
    if standalone.is_file():
        header, base = _read_header(standalone)
        prefix = _PREFIX if any(key.startswith(_PREFIX) for key in header) else ""
        sources = {key: (standalone, base, meta) for key, meta in header.items()}
    elif (index_path := directory / "model.safetensors.index.json").is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        prefix = _PREFIX
        by_shard: dict[str, set[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(prefix):
                if (not isinstance(shard, str) or Path(shard).is_absolute()
                        or ".." in Path(shard).parts or Path(shard).suffix != ".safetensors"):
                    raise ValueError(f"Invalid shard name for {key} in {index_path}")
                by_shard.setdefault(shard, set()).add(key)
        if not by_shard:
            raise FileNotFoundError(f"No indexed Qwen4 vision tensors in {index_path}")
        sources = {}
        for shard, keys in by_shard.items():
            path = directory / shard
            header, base = _read_header(path)
            if keys != {key for key in header if key.startswith(prefix)}:
                raise ValueError(f"Indexed Qwen4 vision names do not match the header in {path}")
            sources.update({key: (path, base, header[key]) for key in keys})
    else:
        prefix = _PREFIX
        path = directory / "model.safetensors"
        header, base = _read_header(path)
        sources = {key: (path, base, meta) for key, meta in header.items() if key.startswith(prefix)}
    shapes = {key: tuple(meta["shape"]) for key, (_, _, meta) in sources.items()}
    return _check_shapes(config, shapes, prefix), sources


def _read_vision_weights(sources: Mapping[str, tuple[Path, int, Any]], backend: str) -> dict[str, Any]:
    """Read validated vision byte ranges only, without mapping mixed shards."""
    dtypes = {"BF16": np.dtype("<u2"), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}
    files: dict[Path, list] = {}
    for key, (path, base, meta) in sources.items():
        dtype = dtypes.get(meta["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported vision dtype {meta['dtype']!r} for {key}")
        start, end = meta["data_offsets"]
        if type(start) is not int or type(end) is not int or start < 0 or end - start != dtype.itemsize * math.prod(meta["shape"]):
            raise ValueError(f"Invalid safetensors byte range for {key}")
        files.setdefault(path, []).append((base + start, base + end, key, meta, dtype))
    for path, records in files.items():
        records.sort()
        if records[-1][1] > path.stat().st_size or any(a[1] > b[0] for a, b in zip(records, records[1:])):
            raise ValueError(f"Truncated or overlapping vision tensor ranges in {path}")

    mx = None
    if backend == "mlx":
        import mlx.core as mx

    weights = {}
    for path, records in files.items():
        with path.open("rb", buffering=0) as stream:
            for start, end, key, meta, dtype in records:
                stream.seek(start)
                size = end - start
                data = stream.read(size)
                if len(data) != size:
                    raise ValueError(f"Truncated tensor {key} in {path}")
                arr = np.frombuffer(data, dtype=dtype).reshape(meta["shape"])
                bf16 = meta["dtype"] == "BF16"
                if mx is not None:
                    a = mx.array(arr)
                    weights[key] = a.view(mx.bfloat16) if bf16 else a
                else:
                    weights[key] = (arr.astype(np.uint32) << 16).view(np.float32) if bf16 else arr.astype(np.float32, copy=False)
    return weights


def load_qwen4_vision_encoder(model_dir: str | Path, *, backend: str = "mlx") -> Qwen4VisionEncoder:
    """Load only Qwen4 vision tensors, preferring a standalone export.

    Mixed shards are read by validated tensor ranges. The default MLX backend
    preserves checkpoint dtype; ``backend="numpy"`` and ``backend="vulkan"``
    decode to FP32 without MLX.
    """
    if backend not in {"mlx", "numpy", "vulkan"}:
        raise ValueError(f"Unknown vision backend {backend!r}")
    directory = Path(model_dir)
    config, sources = _vision_manifest(directory, Qwen4VisionConfig.from_model_dir(directory))
    return Qwen4VisionEncoder(config, _read_vision_weights(sources, backend), backend=backend)


def load_image_from_url_or_path(source: str | Path, *, allow_local: bool = True) -> Image.Image:
    """Decode a base64 ``data:image/...`` URI or a local path, never a remote URL.

    Public servers should pass ``allow_local=False`` and apply their own request
    size/media limits before calling. The returned RGB image does not hold a file open.
    """
    from PIL import Image

    value = str(source)
    if value[:5].lower() == "data:":
        header, sep, payload = value.partition(",")
        mime = header.lower()
        if not sep or not mime.startswith("data:image/") or not mime.endswith(";base64"):
            raise ValueError("Expected a base64 data:image/... URI")
        try:
            data = base64.b64decode(payload, validate=True)
        except ValueError as exc:
            raise ValueError("Invalid image data URI base64") from exc
        with Image.open(BytesIO(data), formats=_RASTER_FORMATS) as image:
            return image.convert("RGB")
    if not allow_local or "://" in value or value.lower().startswith(("http:", "https:", "file:", "//", "\\\\")):
        raise ValueError("Expected an image data URI or a permitted local path; remote URLs are not supported")
    path = Path(source)
    if not path.is_file():
        raise ValueError("Local media path must point to a regular file")
    with Image.open(path, formats=_RASTER_FORMATS) as image:
        return image.convert("RGB")


def _rgb(image: Any) -> Image.Image:
    from PIL import Image

    if isinstance(image, (str, Path)):
        return load_image_from_url_or_path(image)
    if not isinstance(image, Image.Image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not (
            image.ndim == 2 or (image.ndim == 3 and image.shape[-1] in (1, 3, 4))
        ):
            raise ValueError("Expected a PIL image, uint8 HW/HWC array, or local path/image data URI")
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        image = Image.fromarray(image)
    return image if image.mode == "RGB" else image.convert("RGB")


def _resize_bounds(default_min: int, default_max: int, low: int | None, high: int | None) -> tuple[int, int]:
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, np.integer))) for v in (low, high)):
        raise ValueError("resize requires integer min_pixels/max_pixels")
    high = default_max if high is None else high
    # Lowering only the cap can also lower the default target minimum.
    low = min(default_min, high) if low is None else low
    if not 1 <= low <= high:
        raise ValueError("resize requires positive integer min_pixels <= max_pixels")
    return int(low), int(high)


def _smart_resize(h: int, w: int, factor: int, low: int, high: int, *, frames: int | None) -> tuple[int, int]:
    if min(h, w) <= 0:
        raise ValueError("image dimensions must be positive")
    if frames is not None and min(h, w) < factor:
        # Qwen3VL video first scales tiny inputs to at least one merge block.
        scale = factor / min(h, w)
        h, w = int(h * scale), int(w * scale)
    if max(h, w) / min(h, w) > 200:
        raise ValueError("image/frame aspect ratio must not exceed 200:1")
    count = frames if frames is not None else 1
    rh, rw = round(h / factor) * factor, round(w / factor) * factor
    if count * rh * rw > high:
        scale = math.sqrt(count * h * w / high)
        rh, rw = math.floor(h / scale / factor) * factor, math.floor(w / scale / factor) * factor
    elif count * rh * rw < low:
        scale = math.sqrt(low / (count * h * w))
        rh, rw = math.ceil(h * scale / factor) * factor, math.ceil(w * scale / factor) * factor
    rh, rw = max(factor, rh), max(factor, rw)
    if low <= count * rh * rw <= high:
        return rh, rw

    # Rounding and the one-block minimum can cross a tight pixel bound.
    # Keep the reference resize above whenever possible; otherwise find the
    # legal block grid with the closest aspect ratio.
    unit = count * factor ** 2
    min_area, max_area = (low + unit - 1) // unit, high // unit
    ratio = max(h, w) / min(h, w)
    target_area = rh * rw // factor ** 2
    best = None
    for short in range(1, math.isqrt(max_area) + 1):
        lo, hi = max(short, (min_area + short - 1) // short), max_area // short
        if lo > hi:
            continue
        ideal = short * ratio
        for long in {min(hi, max(lo, math.floor(ideal))), min(hi, max(lo, math.ceil(ideal)))}:
            rank = (abs(math.log(long / ideal)), abs(short * long - target_area), short, long)
            if best is None or rank < best:
                best = rank
    if best is None:
        raise ValueError("Pixel bounds cannot fit an aligned patch grid")
    _, _, short, long = best
    return (short * factor, long * factor) if h <= w else (long * factor, short * factor)


def _preprocess(
    frames: list[Any], config: Qwen4VisionConfig, *, video: bool,
    min_pixels: int | None, max_pixels: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    if not frames:
        raise ValueError("video frames must be nonempty")
    if config.in_channels != 3:
        raise ValueError("Qwen4 image/video preprocessing requires three RGB input channels")
    first = _rgb(frames[0])
    w, h = first.size
    p, m, tp = config.patch_size, config.spatial_merge_size, config.temporal_patch_size
    t = (len(frames) + tp - 1) // tp
    if video:
        low, high = _resize_bounds(config.video_min_pixels, config.video_max_pixels, min_pixels, max_pixels)
        mean, std = config.video_mean, config.video_std
    else:
        low, high = _resize_bounds(config.image_min_pixels, config.image_max_pixels, min_pixels, max_pixels)
        mean, std = config.image_mean, config.image_std
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not (np.isfinite(std) & (std > 0)).all():
        raise ValueError("vision normalization requires three finite channel means and positive standard deviations")
    rh, rw = _smart_resize(h, w, p * m, low, high, frames=t * tp if video else None)
    pixels = np.empty((t * tp, rh, rw, 3), dtype=np.uint8)
    for i, source in enumerate(frames):
        frame = first if i == 0 else _rgb(source)
        if frame.size != (w, h):
            raise ValueError("all video frames must have the same size")
        pixels[i] = frame.resize((rw, rh), Image.Resampling.BICUBIC) if (rw, rh) != (w, h) else frame
    pixels[len(frames):] = pixels[len(frames) - 1]

    gh, gw = rh // p, rw // p
    # [Tg,Tp,H/m,m,P,W/m,m,P,C] -> [Tg,H/m,W/m,m,m,C,Tp,P,P]
    patches = pixels.reshape(t, tp, gh // m, m, p, gw // m, m, p, 3).transpose(0, 2, 5, 3, 6, 8, 1, 4, 7)
    patches = np.ascontiguousarray(patches, dtype=np.float32).reshape(-1, 3, tp, p, p)
    # torchvision's fused rescale and normalize in input byte units.
    patches -= (mean * 255).reshape(1, 3, 1, 1, 1)
    patches /= (std * 255).reshape(1, 3, 1, 1, 1)
    return patches.reshape(t * gh * gw, config.patch_dim), np.array([[t, gh, gw]], dtype=np.int64)


def preprocess_image(
    image: Any, *, config: Qwen4VisionConfig | None = None,
    min_pixels: int | None = None, max_pixels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 patches and int64 ``[[1,H,W]]`` for one image.

    Accepts PIL images, uint8 HW/HWC arrays, or the local/data URI sources
    supported by :func:`load_image_from_url_or_path`.
    """
    return _preprocess([image], config or Qwen4VisionConfig(), video=False,
                       min_pixels=min_pixels, max_pixels=max_pixels)


def preprocess_video_frames(
    frames: Any, *, config: Qwen4VisionConfig | None = None,
    min_pixels: int | None = None, max_pixels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Patchify already sampled frames, repeating the last frame to fill a temporal patch.

    Each frame takes the same inputs as :func:`preprocess_image`. All frames
    must share dimensions. Pixel bounds are resize targets for the whole padded
    clip. This does not decode videos, resample timestamps, or choose frames.
    """
    return _preprocess(list(frames), config or Qwen4VisionConfig(), video=True,
                       min_pixels=min_pixels, max_pixels=max_pixels)
