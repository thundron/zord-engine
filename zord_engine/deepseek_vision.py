"""Native DeepSeek-V4.1-Flash still-image tower (NumPy reference, MLX inference).

The 1214 checkpoint's reference is ``inference/vision.py`` and
``inference/image_processor.py`` at HF revision 1589ebaad349c28fa53ee02584ff0b48c1728522.
The local llama.cpp ``deepseek41v`` projector implements the same architecture.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import json
import math
from typing import Any, Mapping

import numpy as np

from .qwen4_vision import _read_header, _read_vision_weights, load_image_from_url_or_path

__all__ = [
    "DeepSeekVisionConfig", "DeepSeekVisionEncoder", "preprocess_deepseek_image",
    "expected_deepseek_vision_tensor_shapes", "load_deepseek_vision_encoder",
]

_NAMESPACES = ("vision.", "aligner.", "image_")


def _ceil_div(size: int, divisor: int) -> int:
    return (size + divisor - 1) // divisor


@dataclass(frozen=True)
class DeepSeekVisionConfig:
    """Checkpoint defaults for DeepSeek-V4.1-Flash-1214, including processor limits."""

    num_hidden_layers: int = 32
    hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 2816
    patch_size: int = 14
    rope_theta: float = 10_000.0
    downsample_ratio: int = 3
    max_image_tokens: int = 1024
    min_pixels: int = 295_936
    max_wh_ratio: float | None = None
    out_hidden_size: int = 5120
    # The reference ViT uses 1e-6, NOT text_config.rms_norm_eps (1e-20).
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        for name, minimum in (
            ("num_hidden_layers", 0), ("hidden_size", 1), ("num_attention_heads", 1),
            ("intermediate_size", 1), ("patch_size", 1), ("downsample_ratio", 1),
            ("max_image_tokens", 4), ("min_pixels", 0), ("out_hidden_size", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid DeepSeek vision {name}: {value!r}")
        if self.hidden_size % (4 * self.num_attention_heads):
            raise ValueError("DeepSeek vision head dimension must be divisible by 4 for axial RoPE")
        for name in ("rope_theta", "rms_norm_eps", "max_wh_ratio"):
            value = getattr(self, name)
            if name == "max_wh_ratio" and value is None:
                continue
            if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    or (name == "max_wh_ratio" and value < 1)):
                raise ValueError(f"Invalid DeepSeek vision {name}: {value!r}")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patch_dim(self) -> int:
        return 3 * self.patch_size ** 2

    @property
    def spatial_merge_size(self) -> int:
        return self.downsample_ratio

    @property
    def temporal_patch_size(self) -> int:
        return 1

    def output_grid_size(self, height: int, width: int) -> tuple[int, int]:
        """Return the aligner's dimensions given the raw ViT patch grid, not pixels."""
        if height < 1 or width < 1:
            raise ValueError("DeepSeek vision H/W must be positive")
        r = self.downsample_ratio
        return _ceil_div(height, r), _ceil_div(width, r)

    def image_token_count(self, height: int, width: int) -> int:
        """Count the full language-model span, including start/end and row newlines."""
        h, w = self.output_grid_size(height, width)
        return h * (w + 1) + 2

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> DeepSeekVisionConfig:
        """Read configuration only. A standalone tower may use the 1214 defaults."""
        path = Path(model_dir) / "config.json"
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid DeepSeek config in {path}")
        vision = raw.get("vision_config", raw if "patch_size" in raw else {})
        text = raw.get("text_config", raw if "patch_size" not in raw else {})
        if not isinstance(vision, dict) or not isinstance(text, dict):
            raise ValueError(f"Invalid DeepSeek vision_config/text_config in {path}")
        if vision.get("model_type", "deepseek_v41_vision") != "deepseek_v41_vision":
            raise ValueError(f"Unsupported vision model type {vision['model_type']!r} in {path}")
        kwargs = {f.name: vision[f.name] for f in fields(cls) if f.name in vision}
        if "hidden_size" in text:
            if kwargs.get("out_hidden_size", text["hidden_size"]) != text["hidden_size"]:
                raise ValueError(f"DeepSeek aligner output disagrees with text hidden size in {path}")
            kwargs["out_hidden_size"] = text["hidden_size"]
        return cls(**kwargs)

    def expected_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        return expected_deepseek_vision_tensor_shapes(self)


def expected_deepseek_vision_tensor_shapes(
    config: DeepSeekVisionConfig | None = None,
) -> dict[str, tuple[int, ...]]:
    """Describe all image weights with their original checkpoint names, without I/O.

    The 1214 index has 259 ``vision.*``, 4 ``aligner.*`` and 3 ``image_*``
    entries; the aligner weights are required even when returning patch features only.
    """
    c = config or DeepSeekVisionConfig()
    d, f, output = c.hidden_size, c.intermediate_size, c.out_hidden_size
    shapes = {
        "vision.patch_embed.proj.weight": (d, c.patch_dim),
        "vision.patch_embed.proj.bias": (d,),
        "vision.norm.weight": (d,),
        "aligner.w1.weight": (output, d * c.downsample_ratio ** 2),
        "aligner.w1.bias": (output,),
        "aligner.w2.weight": (output, output),
        "aligner.w2.bias": (output,),
        "image_start": (output,),
        "image_end": (output,),
        "image_newline": (output,),
    }
    block = {
        "norm1.weight": (d,), "norm2.weight": (d,),
        "attn.wqkv.weight": (3 * d, d), "attn.wqkv.bias": (3 * d,),
        "attn.wo.weight": (d, d), "attn.wo.bias": (d,),
        "mlp.w1.weight": (2 * f, d), "mlp.w2.weight": (d, f),
    }
    for i in range(c.num_hidden_layers):
        shapes.update({f"vision.blocks.{i}.{key}": shape for key, shape in block.items()})
    return shapes


def _check_shapes(config: DeepSeekVisionConfig, shapes: Mapping[str, tuple[int, ...]]) -> None:
    expected = expected_deepseek_vision_tensor_shapes(config)
    if shapes.keys() != expected.keys():
        missing = sorted(expected.keys() - shapes.keys())
        extra = sorted(shapes.keys() - expected.keys())
        raise ValueError(f"Invalid DeepSeek vision tensors: missing={missing[:10]}, unexpected={extra[:10]}")
    for key, shape in expected.items():
        if shapes[key] != shape:
            raise ValueError(f"Invalid DeepSeek vision tensor {key}: got {shapes[key]}, expected {shape}")


def _grid_rows(grid_thw: Any, config: DeepSeekVisionConfig) -> list[tuple[int, int]]:
    grid = np.asarray(grid_thw)
    if grid.ndim != 2 or grid.shape[1] != 3 or not len(grid) or grid.dtype.kind not in "iu":
        raise ValueError("grid_thw must be a nonempty integer array of shape [images, 3]")
    rows = []
    for t, h, w in grid.tolist():
        if t != 1:
            raise ValueError("DeepSeek-V4.1 vision supports still images only (T must be 1)")
        if config.image_token_count(h, w) > config.max_image_tokens:
            raise ValueError("DeepSeek vision grid exceeds max_image_tokens")
        rows.append((h, w))
    return rows


class DeepSeekVisionEncoder:
    """Structural ``VisionEncoder`` implementation for packed, row-major RGB patches.

    Construct with small NumPy floating-point arrays for tests, using full
    checkpoint names; ``backend='mlx'`` uses MLX, and ``backend='vulkan'`` uses
    NumPy activations with Zig/Vulkan projections. For each ``[1,H,W]``
    grid, ``__call__`` returns ``ceil(H/r)*ceil(W/r)`` language-model vectors
    in reading order. ``encode_image_blocks`` additionally inserts the learned
    start, per-row newline, and end vectors; use that method for V4.1 prefill.
    Multiple images are encoded independently and concatenated in input order.
    """

    def __init__(
        self, config: DeepSeekVisionConfig, weights: Mapping[str, Any], *, backend: str = "numpy", vulkan_backend=None,
    ) -> None:
        _check_shapes(config, {name: tuple(weight.shape) for name, weight in weights.items()})
        self.config = config
        self._mx = self._vk = None
        if backend == "vulkan":
            from ._vulkan_vision import VisionProjections

            self._vk = VisionProjections(vulkan_backend)
        if backend == "mlx":
            import mlx.core as mx

            arrays = {k: v if isinstance(v, mx.array) else mx.array(v) for k, v in weights.items()}
            allowed = (mx.float32, mx.float16, mx.bfloat16)
            if any(v.dtype not in allowed for v in arrays.values()):
                raise ValueError("DeepSeek vision requires floating-point weights (F32, F16 or BF16)")
            self._mx = mx
            self._dtype = arrays["vision.patch_embed.proj.weight"].dtype
            self._w = {k: v.astype(self._dtype) for k, v in arrays.items()}
            # Materialize BF16 bit views on the loading thread before sharing them.
            mx.eval(self._w)
        elif backend in {"numpy", "vulkan"}:
            if any(np.asarray(v).dtype.kind != "f" for v in weights.values()):
                raise ValueError("DeepSeek vision requires floating-point weights")
            self._dtype = np.float32
            self._w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        else:
            raise ValueError(f"Unknown vision backend {backend!r}")
        dim = config.head_dim // 2
        self._inv_freq = 1 / (config.rope_theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))

    def _linear(self, x: Any, name: str) -> Any:
        weight, bias = self._w[name + ".weight"], self._w.get(name + ".bias")
        if self._vk is not None:
            out = self._vk.linear(name, x, weight)
            return out if bias is None else out + bias
        if bias is None:
            return x @ weight.T
        return self._mx.addmm(bias, x, weight.T) if self._mx is not None else x @ weight.T + bias

    def _norm(self, x: Any, name: str) -> Any:
        w, eps, mx = self._w[name + ".weight"], self.config.rms_norm_eps, self._mx
        if mx is not None:
            f = x.astype(mx.float32)
            return mx.fast.rms_norm(f, w.astype(mx.float32), eps).astype(x.dtype)
        return (x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)) * w

    def _positions(self, height: int, width: int) -> tuple[Any, Any]:
        h = np.repeat(np.arange(height, dtype=np.float32), width)
        w = np.tile(np.arange(width, dtype=np.float32), height)
        angles = (np.stack((h, w), axis=1)[..., None] * self._inv_freq).reshape(height * width, 1, -1)
        cos, sin = np.cos(angles), np.sin(angles)
        if self._mx is not None:
            return self._mx.array(cos), self._mx.array(sin)
        return cos, sin

    def _rotate(self, x: Any, cos: Any, sin: Any) -> Any:
        mx = self._mx
        ops = mx if mx is not None else np
        f = x.astype(mx.float32) if mx is not None else x
        a, b = ops.split(f, 2, axis=-1)
        return ops.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1).astype(x.dtype)

    def _sdpa(self, q: Any, k: Any, v: Any) -> Any:
        mx = self._mx
        dim, n = self.config.head_dim, q.shape[2]
        scale = dim ** -0.5
        if mx is not None and mx.default_device() == mx.gpu and dim in (32, 64, 96, 128):
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

        # Bound CPU/unfused score memory, but every query attends to every key.
        ops = mx if mx is not None else np
        step = max(1, (4 * 1024 ** 2) // (q.shape[1] * n))
        parts = []
        for start in range(0, n, step):
            query = q[:, :, start:start + step]
            if mx is not None:
                result = mx.fast.scaled_dot_product_attention(query, k, v, scale=scale)
                if step < n:
                    mx.eval(result)
            else:
                scores = (query @ k.swapaxes(-1, -2)) * scale
                scores -= scores.max(axis=-1, keepdims=True)
                np.exp(scores, out=scores)
                scores /= scores.sum(axis=-1, keepdims=True)
                result = scores @ v
            parts.append(result)
        return ops.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]

    def _attention(self, x: Any, block: str, cos: Any, sin: Any) -> Any:
        c, n = self.config, x.shape[0]
        qkv = self._linear(x, block + ".attn.wqkv").reshape(n, 3, c.num_attention_heads, c.head_dim)
        q = self._rotate(qkv[:, 0], cos, sin)
        k = self._rotate(qkv[:, 1], cos, sin)
        v = qkv[:, 2]
        attended = self._sdpa(*(a.transpose(1, 0, 2)[None] for a in (q, k, v)))
        out = attended[0].transpose(1, 0, 2).reshape(n, c.hidden_size)
        return self._linear(out, block + ".attn.wo")

    def _encode_one(self, x: Any, h: int, w: int) -> Any:
        c, mx = self.config, self._mx
        ops = mx if mx is not None else np
        x = self._linear(x, "vision.patch_embed.proj")
        if c.num_hidden_layers:
            cos, sin = self._positions(h, w)
        for i in range(c.num_hidden_layers):
            block = f"vision.blocks.{i}"
            x = x + self._attention(self._norm(x, block + ".norm1"), block, cos, sin)
            f = self._linear(self._norm(x, block + ".norm2"), block + ".mlp.w1")
            gate, up = ops.split(f, 2, axis=-1)
            if mx is not None:
                g = gate.astype(mx.float32)
                act = (g * mx.sigmoid(g)).astype(gate.dtype)
            else:
                act = gate * np.exp(-np.logaddexp(0, -gate))
            x = x + self._linear(act * up, block + ".mlp.w2")
            if mx is not None:
                mx.eval(x)  # Bound lazy graphs/activation storage across layers.
        x = self._norm(x, "vision.norm")

        # F.unfold uses channel, kernel-row, kernel-column order within a merge
        # cell. Padding is on the embedded grid, not the input patches to the ViT.
        r, d = c.downsample_ratio, c.hidden_size
        oh, ow = c.output_grid_size(h, w)
        x = x.reshape(h, w, d)
        if (oh * r, ow * r) != (h, w):
            x = ops.pad(x, ((0, oh * r - h), (0, ow * r - w), (0, 0)))
        x = x.reshape(oh, r, ow, r, d).transpose(0, 2, 4, 1, 3).reshape(oh * ow, d * r ** 2)
        x = self._linear(x, "aligner.w1")
        f = x.astype(mx.float32) if mx is not None else x
        erf = mx.erf if mx is not None else np.vectorize(math.erf, otypes=[np.float32])
        activated = (f * (0.5 * (1 + erf(f * (2 ** -0.5))))).astype(x.dtype)
        return self._linear(activated, "aligner.w2")

    def _encode(self, pixel_values: Any, grid_thw: Any, *, sentinels: bool) -> Any:
        c, mx = self.config, self._mx
        ops = mx if mx is not None else np
        rows = _grid_rows(grid_thw, c)
        shape = (sum(h * w for h, w in rows), c.patch_dim)
        if mx is None:
            patches = np.asarray(pixel_values, dtype=np.float32)
        else:
            patches = (pixel_values if isinstance(pixel_values, mx.array) else mx.array(pixel_values)).astype(self._dtype)
        if patches.shape != shape:
            raise ValueError(f"pixel_values shape {patches.shape} does not match grid_thw (expected {shape})")
        offset, result = 0, []
        for h, w in rows:
            end = offset + h * w
            x = self._encode_one(patches[offset:end], h, w)
            offset = end
            if sentinels:
                oh, ow = c.output_grid_size(h, w)
                start, newline, finish = (self._w[key][None] for key in ("image_start", "image_newline", "image_end"))
                newlines = ops.broadcast_to(newline[None], (oh, 1, c.out_hidden_size))
                body = ops.concatenate((x.reshape(oh, ow, c.out_hidden_size), newlines), axis=1)
                x = ops.concatenate((start, body.reshape(-1, c.out_hidden_size), finish), axis=0)
            result.append(x)
        return ops.concatenate(result, axis=0) if len(result) > 1 else result[0]

    def __call__(self, pixel_values: Any, grid_thw: Any) -> Any:
        """Return just the merged image features (no sentinels)."""
        return self._encode(pixel_values, grid_thw, sentinels=False)

    def encode_image_blocks(self, pixel_values: Any, grid_thw: Any) -> Any:
        """Return flat per-image blocks: [START] ([IMAGE]*W [NEWLINE])*H [END]."""
        return self._encode(pixel_values, grid_thw, sentinels=True)


def _resize_plan(height: int, width: int, config: DeepSeekVisionConfig) -> tuple[int, int]:
    if min(height, width) <= 0:
        raise ValueError("Image dimensions must be positive")
    c, h, w = config, height, width
    p, cap = c.patch_size, c.max_image_tokens
    if c.max_wh_ratio is not None and w > h * c.max_wh_ratio:
        w = h * c.max_wh_ratio
    if w * h < c.min_pixels:
        scale = (c.min_pixels / (w * h)) ** 0.5
        h, w = int(h * scale), int(w * scale)
    ph, pw = math.ceil(h / p), math.ceil(w / p)
    if c.image_token_count(ph, pw) > cap:
        aspect = h / w
        mw = math.sqrt((cap - 2) / aspect + 0.25) - 0.5
        mh = mw * aspect
        r = c.downsample_ratio
        if mw < 1:
            ph, pw = ((cap - 2) // 2) * r, r
        elif mh < 1:
            ph, pw = r, (cap - 3) * r
        else:
            cell = p * r
            scale = min(math.floor(mw) * cell / w, math.floor(mh) * cell / h)
            ph, pw = max(1, math.floor(h * scale / p)), max(1, math.floor(w * scale / p))
    if c.image_token_count(ph, pw) > cap:
        raise ValueError("Could not plan a DeepSeek vision grid within max_image_tokens")
    return ph * p, pw * p


def preprocess_deepseek_image(
    image: Any, *, config: DeepSeekVisionConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack one still image as row-major [N, 3*P*P] patches and int64 [[1,H,W]].

    The grid is the unmerged patch grid. Patches are float32 storage for the
    reference's BF16-rounded RGB normalization. Accepts a PIL image, uint8
    HW/HWC array, local path, or base64 image data URI (not a remote URL).
    """
    from PIL import Image, ImageOps

    c = config or DeepSeekVisionConfig()
    if isinstance(image, (str, Path)):
        image = load_image_from_url_or_path(image)
    elif not isinstance(image, Image.Image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not (
            image.ndim == 2 or (image.ndim == 3 and image.shape[-1] in (1, 3, 4))
        ):
            raise ValueError("Expected a PIL image, uint8 HW/HWC array, or local path/image data URI")
        image = Image.fromarray(image[..., 0] if image.ndim == 3 and image.shape[-1] == 1 else image)
    image = image.convert("RGB")
    h, w = _resize_plan(image.height, image.width, c)
    if c.max_wh_ratio is not None and image.width >= c.max_wh_ratio * image.height:
        image = image.resize((w, h), Image.Resampling.BICUBIC)
    elif round(image.width * h / image.height) == 0 or round(image.height * w / image.width) == 0:
        # PIL's contain() can round an extremely thin image's fitted dimension
        # to zero. Preserve one pixel instead of passing an invalid resize.
        size = (1, h) if image.width * h < image.height else (w, 1)
        padded = Image.new("RGB", (w, h), (127, 127, 127))
        padded.paste(image.resize(size, Image.Resampling.BICUBIC),
                     (round((w - size[0]) / 2), round((h - size[1]) / 2)))
        image = padded
    else:
        image = ImageOps.pad(image, (w, h), method=Image.Resampling.BICUBIC, color=(127, 127, 127))

    rgb = np.array(image, dtype=np.float32)
    rgb /= 255
    rgb -= 0.5
    rgb /= 0.5
    # Convert float32 -> bfloat16 (nearest, ties to even), retaining a NumPy
    # float32 container. This also makes the NumPy reference input match HF.
    bits = rgb.view(np.uint32)
    bits += 0x7FFF + ((bits >> 16) & 1)
    bits &= 0xFFFF0000
    p = c.patch_size
    gh, gw = h // p, w // p
    patches = rgb.reshape(gh, p, gw, p, 3).transpose(0, 2, 4, 1, 3)
    return np.ascontiguousarray(patches).reshape(gh * gw, c.patch_dim), np.array([[1, gh, gw]], dtype=np.int64)


def _vision_manifest(directory: Path, config: DeepSeekVisionConfig) -> dict[str, tuple[Path, int, Any]]:
    """Read just the relevant shard headers and validate names and shapes."""
    index = directory / "model.safetensors.index.json"
    standalone = directory / "vision.safetensors"
    sources = {}
    if standalone.is_file():
        header, base = _read_header(standalone)
        sources = {key: (standalone, base, meta) for key, meta in header.items()}
    elif index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[Path, set[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(_NAMESPACES):
                if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
                    raise ValueError(f"Invalid shard name for {key} in {index}")
                by_shard.setdefault(directory / shard, set()).add(key)
        if not by_shard:
            raise FileNotFoundError(f"No indexed DeepSeek vision tensors in {index}")
        for path, names in by_shard.items():
            header, base = _read_header(path)
            if names != {key for key in header if key.startswith(_NAMESPACES)}:
                raise ValueError(f"Indexed DeepSeek vision names do not match the header in {path}")
            sources.update({key: (path, base, header[key]) for key in names})
    else:
        model = directory / "model.safetensors"
        if not model.is_file():
            raise FileNotFoundError(f"No DeepSeek vision safetensors or model index in {directory}")
        header, base = _read_header(model)
        sources = {key: (model, base, meta) for key, meta in header.items() if key.startswith(_NAMESPACES)}
    _check_shapes(config, {key: tuple(meta["shape"]) for key, (_, _, meta) in sources.items()})
    return sources


def load_deepseek_vision_encoder(model_dir: str | Path, *, backend: str = "mlx") -> DeepSeekVisionEncoder:
    """Load only image weights from a standalone export or the original shards.

    Prefer ``vision.safetensors``. On mixed shards seek to validated image
    tensor ranges, without mapping or loading text tensor payloads. The default
    MLX backend keeps the checkpoint's BF16 precision.
    """
    if backend not in {"mlx", "numpy", "vulkan"}:
        raise ValueError(f"Unknown vision backend {backend!r}")
    directory = Path(model_dir)
    c = DeepSeekVisionConfig.from_model_dir(directory)
    sources = _vision_manifest(directory, c)
    return DeepSeekVisionEncoder(c, _read_vision_weights(sources, backend), backend=backend)
