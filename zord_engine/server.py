"""Zero-dependency OpenAI-compatible HTTP server & production CLI for zord-engine.

Endpoints:
  - `GET  /health`               -> liveness check with package version
  - `GET  /v1/models`            -> OpenAI model list
  - `GET  /v1/metrics`           -> live telemetry (`tok/s`, RAM RSS MB, hot/LRU/prefetch/miss
                                    rates, KV compression ratio)
  - `POST /v1/chat/completions`  -> OpenAI text/image/video chat with tools and JSON mode (SSE + JSON)
                                    Media is inline raster data or a server-local file, never fetched.
                                    Only expose server-local file access to trusted clients.
  - `GET  /metrics`              -> Prometheus text exposition
  - `POST /v1/completions`       -> OpenAI legacy text completions (SSE streaming + JSON)
  - `POST /v1/messages`          -> Anthropic Messages (text, images and tools; SSE + JSON)
  - `POST /v1/responses`         -> Stateless OpenAI Responses (text; SSE + JSON)
  - `POST /v1/embeddings`        -> OpenAI text embeddings (single string or batch)

CLI Modes:
  - `--synthetic`                -> tiny 2-layer synthetic Qwen4 PoC server
  - `--synthetic-deepseek`       -> tiny 2-layer synthetic DeepSeek-V4.1 (MLA+Engram) PoC server
  - `--model-dir ... --slabs-dir ... --hple ...`
                                 -> real tiered BF16 `Qwen/Qwen4-35B-A3B` via `load_real_qwen4_runtime`
  - `--megazord-dir ... --hple ...`
                                 -> real resident Hadamard-GPTQ `HERO+w2` Megazord-Qwen4 via `load_megazord_qwen4`
  - `--qwen4-exl3-dir ... --hple ...`
                                 -> sharded Megazord-Qwen4 EXL3
  - `--deepseek-exl3-dir ...`     -> sharded DeepSeek-V4.1 EXL3
    Both synthetic modes and all three export modes accept `--backend vulkan-native`
    for MLX-free text inference.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import re
import select
import socket
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from . import SERVER_VERSION
from ._batch_decode import batching_metrics
from ._native_chat import AnthropicMessage, OpenAIResponse, anthropic_request, responses_request
from .batch_scheduler import BatchQueueFull, ContinuousBatchScheduler, MAX_BATCH_SIZE, _DEFAULT_MAX_BATCH_SIZE
from .chat_protocol import OutputSpec, chatml_history_content, finish_structured_chat, normalize_tool_history
from .prefix_cache import PrefixStateCache

if TYPE_CHECKING:
    from ._vulkan_common import NativeRuntime
    from ._vulkan_deepseek import VulkanDeepSeekRuntime
    from .deepseek_runtime import DeepSeekV4Runtime
    from .qwen4_runtime import BaseHybridMoERuntime
    from .speculative import SpeculativeDecoder


def load_qwen4_exl3_runtime(*args: Any, **kwargs: Any) -> BaseHybridMoERuntime:
    """Keep the CLI loader hook patchable without importing MLX at startup."""
    from .qwen4_loader import load_qwen4_exl3_runtime as load

    return load(*args, **kwargs)


def _is_deepseek(runtime: Any) -> bool:
    # An instance implies its defining module is already loaded. Never import
    # the legacy backend to classify a native runtime (or vice versa).
    return any(isinstance(runtime, getattr(sys.modules.get(f"{__package__}.{module}"), name, ()))
               for module, name in (("deepseek_runtime", "DeepSeekV4Runtime"),
                                    ("_vulkan_deepseek", "VulkanDeepSeekRuntime")))


class TokenizerProtocol(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: list[int]) -> str: ...


class SimpleByteTokenizer:
    """Zero-dependency byte-level tokenizer fallback for synthetic testing and offline demos."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = max(16, int(vocab_size))

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        mod = self.vocab_size - 1
        return [1 + (b % mod) for b in raw] or [1]

    def decode(self, token_ids: list[int]) -> str:
        chars = []
        for tid in token_ids:
            if tid == 0:
                continue
            b = int(tid) % 95 + 32
            chars.append(chr(b))
        return "".join(chars)


def _streaming_token_decoder(tokenizer):
    if type(tokenizer) is SimpleByteTokenizer:
        return lambda token: tokenizer.decode([token])
    core = getattr(tokenizer, "backend_tokenizer", None)
    if core is not None and not getattr(tokenizer, "clean_up_tokenization_spaces", False):
        try:
            from tokenizers.decoders import DecodeStream
        except ImportError:
            pass
        else:
            decoder = DecodeStream()
            return lambda token: decoder.step(core, int(token))
    return None  # Decode whole sequences for tokenizers without a streaming codec.


def load_hf_tokenizer(model_dir: str | Path) -> TokenizerProtocol:
    """Load HuggingFace tokenizer from `model_dir/tokenizer-compat` or `model_dir`."""
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        raise SystemExit("Real-checkpoint serving needs a tokenizer: install zord-engine[tokenizer].") from None

    p = Path(model_dir)
    tok_dir = p / "tokenizer-compat" if (p / "tokenizer-compat").exists() else p
    return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=True)


def parse_kv_hayate(spec: str | None) -> tuple[float, float] | None:
    """Parse `--kv-hayate` CLI value (`"4.0,2.0"`, `"k4v2"`, `"none"`, or `None`)."""
    if spec is None:
        return None
    s = spec.strip().lower()
    if s in ("", "none", "off", "false", "bf16"):
        return None
    if s == "k4v2":
        return (4.0, 2.0)
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Invalid --kv-hayate={spec!r}; expected 'K,V' (e.g. '4.0,2.0') or 'none'")
    return (float(parts[0]), float(parts[1]))


def format_chat_prompt(
    messages: list[dict[str, Any]],
    *,
    tokenizer: Any | None = None,
    enable_thinking: bool = False,
) -> str:
    """Format OpenAI `messages` using HF `apply_chat_template` when available, else ChatML."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(enable_thinking),
                )
            )
        except TypeError:
            # Tokenizer template does not accept `enable_thinking` kwarg
            base = str(
                tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
            return base + ("<think>\n" if enable_thinking else "")

    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = chatml_history_content(msg)
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "\n".join(parts)


@dataclass(frozen=True)
class ChatMedia:
    """Ordered raster image references or an already sampled video frame list."""

    kind: str
    sources: tuple[str, ...]
    fps: float = 24.0


class MultimodalChatAdapter(Protocol):
    """Build model-specific prompt IDs and keyword arguments to `prefill_multimodal`."""

    def __call__(
        self,
        runtime: BaseHybridMoERuntime | NativeRuntime,
        tokenizer: TokenizerProtocol,
        messages: list[dict[str, Any]],
        media: list[ChatMedia],
        enable_thinking: bool,
        /,
    ) -> tuple[list[int], dict[str, Any]]: ...


def _media_source(value: Any, *, allow_local: bool, allow_raw_base64: bool = False) -> str:
    """Allow inline raster images and optionally server-local files, never URL fetching."""
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("An image or video frame must be an image data URL or a local path")
    value = value.strip()
    if value[:5].lower() == "data:":
        mime, sep, payload = value.partition(",")
        mime = mime.lower()
        if not (mime.startswith("data:image/") and mime.endswith(";base64") and sep and payload):
            raise ValueError("Media data URLs must contain a base64-encoded image")
        return value
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value) or value.startswith(("//", "\\")):
        raise ValueError("Remote media URLs and URL schemes are not supported; use a data URL or local path")
    if allow_local:
        try:
            if Path(value).is_file():
                return value
        except (OSError, ValueError):
            pass
    if (allow_raw_base64 and len(value) >= 16 and len(value) % 4 == 0
            and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", value)):
        return "data:image/octet-stream;base64," + value
    if not allow_local:
        raise ValueError("Local media paths are disabled; use an image data URL")
    raise ValueError("Local media path must point to a regular file")


def _frame_ref(frame: Any) -> Any:
    if isinstance(frame, dict):
        return frame.get("url", frame.get("path", frame.get("base64")))
    return frame


def _parse_chat_media(part: dict[str, Any], kind: str, *, allow_local: bool) -> ChatMedia:
    ref = part.get(f"{kind}_url")
    if kind == "image":
        return ChatMedia(kind, (_media_source(_frame_ref(ref), allow_local=allow_local),))

    fps = part.get("fps", 24.0)
    if ref is None:
        ref = part.get("frames")
    if isinstance(ref, dict):
        if "frames" in ref and "url" in ref:
            raise ValueError("Provide either `video_url.frames` or `video_url.url`, not both")
        fps = ref.get("fps", fps)
        ref = ref.get("frames", ref.get("url"))
    if not isinstance(ref, list):
        ref = [ref]
    if not ref:
        raise ValueError("Video frame lists must not be empty")
    if (
        isinstance(fps, bool) or not isinstance(fps, (int, float))
        or not math.isfinite(fps) or fps <= 0 or not math.isfinite(2 * len(ref) / fps)
    ):
        raise ValueError("Video fps must be a positive finite number")
    sources = tuple(_media_source(_frame_ref(frame), allow_local=allow_local, allow_raw_base64=True)
                    for frame in ref)
    return ChatMedia(kind, sources, float(fps))


def _normalize_chat_messages(
    messages: Any, *, allow_local: bool = True,
) -> tuple[list[dict[str, Any]], list[ChatMedia]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("`messages` must be a non-empty list")
    rendered = []
    media = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object")
        role = message.get("role", "user")
        if not isinstance(role, str) or not role:
            raise ValueError("Message role must be a non-empty string")
        content = message.get("content", "")
        if isinstance(content, list):
            parts = []
            has_media = False
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Each content part must be an object")
                part_type = part.get("type")
                if part_type == "text":
                    text = part.get("text")
                    if not isinstance(text, str):
                        raise ValueError("A text content part requires a `text` string")
                    parts.append({"type": "text", "text": text})
                elif part_type in ("image_url", "video_url"):
                    if role == "tool":
                        # OpenAI tool content is text; some chat templates reorder tool results.
                        raise ValueError("Tool messages do not support image or video content")
                    kind = "image" if part_type == "image_url" else "video"
                    media.append(_parse_chat_media(part, kind, allow_local=allow_local))
                    parts.append({"type": kind})
                    has_media = True
                else:
                    raise ValueError("Unsupported content part; expected text, image_url, or video_url")
            content = parts if has_media else "".join(part["text"] for part in parts)
        elif content is not None and not isinstance(content, str):
            raise ValueError("Message content must be a string or an array of content parts")
        rendered.append({**message, "role": role, "content": content})
    return rendered, media


def _encode_fragment(tokenizer: TokenizerProtocol, text: str) -> list[int]:
    if not text:
        return []
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def _multimodal_template_ids(
    messages: list[dict[str, Any]],
    tokenizer: TokenizerProtocol,
    enable_thinking: bool,
    markers: dict[str, tuple[int, ...]],
) -> list[int]:
    template = getattr(tokenizer, "apply_chat_template", None)
    if callable(template):
        # Qwen4's Python tokenizer preserves the template/data boundary only when tokenizing
        # directly. The compatibility Jinja template also emits one wrapped pad per visual.
        add_think = False
        try:
            ids = template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking,
            )
        except TypeError:
            ids = template(messages, tokenize=True, add_generation_prompt=True)
            add_think = enable_thinking
        if isinstance(ids, Mapping):
            ids = ids.get("input_ids")
        if isinstance(ids, str):
            ids = tokenizer.encode(ids)
        token_array = np.asarray(ids)
        if token_array.ndim != 1 or token_array.dtype.kind not in "iu":
            raise ValueError("The tokenizer must return a single token sequence for multimodal chat")
        out = token_array.tolist()
        if add_think:
            out.extend(_encode_fragment(tokenizer, "<think>\n"))
        return out

    # ChatML fallback: encode text in runs, inserting the configured IDs at media boundaries.
    out = []
    text = []
    for message in messages:
        text.append(f"<|im_start|>{message['role']}\n")
        content = chatml_history_content(message)
        if isinstance(content, list):
            for part in content:
                if part["type"] == "text":
                    text.append(part["text"])
                else:
                    out.extend(_encode_fragment(tokenizer, "".join(text)))
                    text.clear()
                    out.extend(markers[part["type"]])
        else:
            text.append(str(content))
        text.append("<|im_end|>\n")
    text.append(format_chat_prompt([], enable_thinking=enable_thinking))
    out.extend(_encode_fragment(tokenizer, "".join(text)))
    return out


def _prepare_multimodal_chat(
    runtime: BaseHybridMoERuntime | NativeRuntime,
    tokenizer: TokenizerProtocol,
    messages: list[dict[str, Any]],
    media: list[ChatMedia],
    enable_thinking: bool,
) -> tuple[list[int], dict[str, np.ndarray]]:
    encoder = getattr(runtime, "vision_encoder", None)
    if not callable(encoder) or not callable(getattr(runtime, "prefill_multimodal", None)):
        raise ValueError("This model does not support multimodal chat")
    if _is_deepseek(runtime):
        return _prepare_deepseek_images(runtime, tokenizer, messages, media, enable_thinking)
    config = getattr(runtime, "config", None)
    ids = tuple(
        getattr(config, f"{name}_token_id", None) for name in ("vision_start", "vision_end", "image", "video")
    )
    if (not all(isinstance(t, (int, np.integer)) and 0 <= t < runtime.vocab_size for t in ids)
            or len(set(ids)) != 4):
        raise ValueError("This model does not have valid multimodal token IDs")
    start, end, image_pad, video_pad = map(int, ids)
    markers = {"image": (start, image_pad, end), "video": (start, video_pad, end)}
    vision_config = getattr(encoder, "config", None)
    merge = getattr(vision_config, "spatial_merge_size", None)
    temporal = getattr(vision_config, "temporal_patch_size", 2)
    if not all(isinstance(n, (int, np.integer)) and n > 0 for n in (merge, temporal)):
        raise ValueError("This model does not have a valid vision patch configuration")

    try:
        prompt_ids = _multimodal_template_ids(messages, tokenizer, enable_thinking, markers)
    except Exception as exc:
        raise ValueError("The tokenizer could not render this multimodal conversation") from exc

    # Match the order of the user-supplied media exactly. Reject stray (including injected)
    # vision IDs or a template that dropped or added a placeholder before loading pixels.
    reserved = set(ids)
    slots = []
    i = 0
    for item in media:
        while i < len(prompt_ids) and prompt_ids[i] not in reserved:
            i += 1
        if tuple(prompt_ids[i:i + 3]) != markers[item.kind]:
            raise ValueError("Chat template did not emit the expected ordered vision placeholders")
        slots.append(i + 1)
        i += 3
    if any(t in reserved for t in prompt_ids[i:]):
        raise ValueError("Unexpected vision tokens in the chat prompt")

    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Multimodal chat requires Pillow") from exc

    from .qwen4_vision import preprocess_image, preprocess_video_frames

    pixels: dict[str, list[np.ndarray]] = {"image": [], "video": []}
    grids: dict[str, list[np.ndarray]] = {"image": [], "video": []}
    expanded = []
    cursor = 0
    for slot, item in zip(slots, media):
        try:
            if item.kind == "image":
                values, grid = preprocess_image(item.sources[0], config=vision_config)
            else:
                values, grid = preprocess_video_frames(item.sources, config=vision_config)
        except (OSError, ValueError, TypeError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Invalid or unsupported {item.kind} input") from exc

        expected_t = 1 if item.kind == "image" else (len(item.sources) + temporal - 1) // temporal
        t, h, w = map(int, grid[0])
        if t != expected_t or h <= 0 or w <= 0 or h % merge or w % merge:
            raise ValueError(f"Invalid {item.kind} grid for the configured vision patch sizes")
        pad_count = (h // merge) * (w // merge)
        expanded.extend(prompt_ids[cursor:slot])
        if item.kind == "image":
            expanded.extend([image_pad] * pad_count)
        else:
            # The checkpoint processor replaces only the video pad, retaining the
            # template's outer delimiters around all timestamped temporal slices.
            for time_slice in range(t):
                first = time_slice * temporal
                last = min(first + temporal - 1, len(item.sources) - 1)
                timestamp = (first / item.fps + last / item.fps) / 2
                time_ids = _encode_fragment(tokenizer, f"<{timestamp:.1f} seconds>")
                if not time_ids or reserved.intersection(time_ids):
                    raise ValueError("The tokenizer could not encode a video timestamp")
                expanded.extend(time_ids)
                expanded.append(start)
                expanded.extend([video_pad] * pad_count)
                expanded.append(end)
        cursor = slot + 1
        pixels[item.kind].append(values)
        grids[item.kind].append(grid)
    expanded.extend(prompt_ids[cursor:])

    kwargs = {}
    for kind, pixel_key, grid_key in (
        ("image", "pixel_values", "image_grid_thw"),
        ("video", "pixel_values_videos", "video_grid_thw"),
    ):
        if len(pixels[kind]) == 1:
            kwargs[pixel_key], kwargs[grid_key] = pixels[kind][0], grids[kind][0]
        elif pixels[kind]:
            kwargs[pixel_key] = np.concatenate(pixels[kind], axis=0)
            kwargs[grid_key] = np.concatenate(grids[kind], axis=0)
    return expanded, kwargs


def _prepare_deepseek_images(
    runtime: DeepSeekV4Runtime | VulkanDeepSeekRuntime, tokenizer: TokenizerProtocol, messages: list[dict[str, Any]],
    media: list[ChatMedia], enable_thinking: bool,
) -> tuple[list[int], dict[str, np.ndarray]]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Multimodal chat requires Pillow") from exc

    from .deepseek_vision import preprocess_deepseek_image

    if any(item.kind != "image" for item in media):
        raise ValueError("DeepSeek multimodal chat only supports images")
    pad = runtime.cfg.image_token_id
    if not isinstance(pad, int) or not 0 <= pad < runtime.vocab_size:
        raise ValueError("This model does not have a valid DeepSeek image token ID")
    try:
        prompt_ids = _multimodal_template_ids(messages, tokenizer, enable_thinking, {"image": (pad,)})
    except Exception as exc:
        raise ValueError("The tokenizer could not render this multimodal conversation") from exc
    slots = [i for i, tid in enumerate(prompt_ids) if tid == pad]
    if len(slots) != len(media):
        raise ValueError("Chat template did not emit the expected DeepSeek image placeholders")

    expanded, pixels, grids = [], [], []
    cursor = 0
    config = runtime.vision_encoder.config
    for slot, item in zip(slots, media):
        try:
            values, grid = preprocess_deepseek_image(item.sources[0], config=config)
        except (OSError, ValueError, TypeError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid or unsupported image input") from exc
        t, h, w = map(int, grid[0])
        if t != 1 or h < 1 or w < 1:
            raise ValueError("Invalid DeepSeek image grid")
        expanded.extend(prompt_ids[cursor:slot])
        expanded.extend([pad] * config.image_token_count(h, w))
        cursor = slot + 1
        pixels.append(values)
        grids.append(grid)
    expanded.extend(prompt_ids[cursor:])
    return expanded, {"pixel_values": np.concatenate(pixels, axis=0),
                      "image_grid_thw": np.concatenate(grids, axis=0)}


@contextmanager
def _generate_multimodal(
    runtime: BaseHybridMoERuntime | NativeRuntime,
    prompt_ids: list[int],
    vision_inputs: dict[str, Any],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Iterator[Iterator[int]]:
    """Own a fresh multimodal state for the lifetime of generation."""
    prefill = getattr(runtime, "prefill_multimodal", None)
    if not callable(prefill):
        raise ValueError("This model does not support multimodal chat")
    state = runtime.new_state()
    try:
        logits = prefill(np.asarray(prompt_ids, dtype=np.int64), state, **vision_inputs)
        with closing(_decode_multimodal(runtime, state, logits, max_new_tokens, temperature, top_p)) as tokens:
            yield tokens
    finally:
        close = getattr(state, "close", None)
        if callable(close):
            close()


def _decode_multimodal(runtime, state, next_logits, max_new_tokens, temperature, top_p) -> Iterator[int]:
    generate = getattr(runtime, "_generate_from_logits", None)
    if callable(generate):
        # Preserve the Metal runtimes' own MLX sampling and lookahead.
        yield from generate(state, next_logits, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
    else:
        rng = np.random.default_rng(42)
        for i in range(max_new_tokens):
            if temperature <= 0.0:
                tok = int(np.argmax(next_logits))
            else:
                scores = np.asarray(next_logits, dtype=np.float64)
                order = np.argsort(-scores, kind="stable")
                probs = np.exp((scores[order] - scores[order[0]]) / temperature)
                probs /= probs.sum()
                if 0.0 < top_p < 1.0:
                    keep = np.searchsorted(np.cumsum(probs), top_p) + 1
                    order, probs = order[:keep], probs[:keep]
                    probs /= probs.sum()
                tok = int(rng.choice(order, p=probs))
            yield tok
            if tok == runtime.eos_token_id or i + 1 == max_new_tokens:
                break
            next_logits = runtime.decode_token(tok, state)


_DEFAULT_MAX_QUEUE_DEPTH = 16
_log = logging.getLogger(__name__)


class _ClientDisconnected(ConnectionError):
    pass


def _prometheus_metrics(metrics: dict[str, Any]) -> str:
    kv = metrics.get("kv_cache", {})
    spec = metrics.get("speculative", {})
    batch = metrics.get("batching", {})
    fields = (
        ("requests_total", "counter", "Requests to model POST endpoints, including errors and rejections.",
         metrics["requests_total"]),
        ("active_requests", "gauge", "Requests holding the model slot.", metrics["active_requests"]),
        ("queue_depth", "gauge", "Requests waiting for the model slot.", metrics["queue_depth"]),
        ("max_queue_depth", "gauge", "Maximum number of waiting model requests.", metrics["max_queue_depth"]),
        ("rejected_requests_total", "counter", "Requests rejected because the model queue was full.",
         metrics["rejected_requests_total"]),
        ("decode_tokens_total", "counter", "Decode positions counted by the runtime (excludes prefill).",
         metrics.get("total_decode_tokens", 0)),
        ("decode_tok_per_sec", "gauge", "Runtime average decode throughput in tokens per second.",
         metrics.get("decode_tok_per_sec", 0)),
        ("prefill_tok_per_sec", "gauge", "Runtime average prefill throughput in tokens per second.",
         metrics.get("prefill_tok_per_sec", 0)),
        ("kv_cache_bytes", "gauge", "Runtime-reported KV storage of the last measured state in bytes.",
         kv.get("compressed_bytes", 0)),
        ("speculative_acceptance_rate", "gauge", "Runtime fraction of speculative draft tokens accepted.",
         spec.get("acceptance_rate", 0)),
        ("rss_bytes", "gauge", "Peak process resident set size in bytes.",
         round(metrics.get("ram_rss_mb", 0) * 2**20)),
        ("active_batch_size", "gauge", "Active continuous decode slots.", batch.get("active_batch_size", 0)),
        ("max_batch_size_seen", "gauge", "Peak active continuous decode slots.", batch.get("max_batch_size_seen", 0)),
        ("avg_batch_size", "gauge", "Mean lanes per batch decode iteration.", batch.get("avg_batch_size", 0)),
        ("batched_decode_steps", "counter", "Completed batch decode iterations.", batch.get("batched_decode_steps", 0)),
        ("total_batched_tokens", "counter", "Decode positions processed by batch iterations.", batch.get("total_batched_tokens", 0)),
        ("aggregate_tok_per_sec", "gauge", "Batch decode positions per second of decode time.",
         batch.get("aggregate_tok_per_sec", 0)),
    )
    return "".join(
        f"# HELP zord_engine_{name} {help_text}\n# TYPE zord_engine_{name} {kind}\nzord_engine_{name} {value}\n"
        for name, kind, help_text, value in fields
    )


class ZordServer:
    """Concurrent HTTP server with iteration-level text batching and a bounded FIFO."""

    def __init__(
        self,
        runtime: BaseHybridMoERuntime | NativeRuntime,
        *,
        tokenizer: TokenizerProtocol | None = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        prefix_cache_max_entries: int = 16,
        speculative_decoder: SpeculativeDecoder | None = None,
        multimodal_adapter: MultimodalChatAdapter | None = None,
        allow_local_media: bool | None = None,
        max_queue_depth: int = _DEFAULT_MAX_QUEUE_DEPTH,
        max_batch_size: int = _DEFAULT_MAX_BATCH_SIZE,
    ):
        self.runtime = runtime
        self.tokenizer: TokenizerProtocol = tokenizer or SimpleByteTokenizer(runtime.vocab_size)
        self.host = host
        self.port = int(port)
        self.speculative_decoder = speculative_decoder
        self.multimodal_adapter = multimodal_adapter if multimodal_adapter is not None else _prepare_multimodal_chat
        self.allow_local_media = (host in ("127.0.0.1", "localhost", "::1")
                                  if allow_local_media is None else allow_local_media)
        self.prefix_cache: PrefixStateCache | None = (
            PrefixStateCache(max_entries=prefix_cache_max_entries)
            if prefix_cache_max_entries > 0
            else None
        )
        if max_queue_depth < 0:
            raise ValueError("max_queue_depth must be non-negative")
        self.max_queue_depth = int(max_queue_depth)
        self._admission = threading.Condition()
        self._waiting: deque[object] = deque()
        self._active_requests = 0
        self._requests_total = 0
        self._total_requests = 0
        self._rejected_requests_total = 0
        if not 1 <= max_batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"max_batch_size must be between 1 and {MAX_BATCH_SIZE}")
        self.scheduler = None
        if speculative_decoder is None and all(callable(getattr(runtime, method, None)) for method in
                                                ("new_state", "prefill", "decode_batch")):
            self.scheduler = ContinuousBatchScheduler(runtime, max_batch_size=max_batch_size,
                                                      max_queue_depth=max_queue_depth, prefix_cache=self.prefix_cache)
        self._runtime_metrics = self._read_runtime_metrics()
        self._started_at = time.time()
        self._started_monotonic = time.monotonic()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _acquire_model(self, check_connected: Callable[[], None]) -> bool:
        with self._admission:
            check_connected()
            if not self._active_requests and not self._waiting:
                self._active_requests = 1
                return True
            if len(self._waiting) >= self.max_queue_depth:
                self._rejected_requests_total += 1
                return False
            ticket = object()
            self._waiting.append(ticket)
            try:
                while self._active_requests or self._waiting[0] is not ticket:
                    self._admission.wait(timeout=0.1)
                    check_connected()
            except BaseException:
                self._waiting.remove(ticket)
                self._admission.notify_all()
                raise
            self._waiting.popleft()
            self._active_requests = 1
            return True

    def _read_runtime_metrics(self) -> dict[str, Any]:
        get_metrics = getattr(self.runtime, "get_metrics", None)
        return dict(get_metrics()) if get_metrics is not None else {}

    def _release_model(self) -> None:
        # Native get_metrics may take its runtime lock. Sample here, between
        # model requests, so a scrape can report queue depth even during prefill.
        metrics = None
        try:
            metrics = self._read_runtime_metrics()
        except Exception:
            _log.exception("Could not sample runtime metrics")
        finally:
            with self._admission:
                if metrics is not None:
                    self._runtime_metrics = metrics
                self._active_requests = 0
                self._admission.notify_all()

    def _get_metrics(self) -> dict[str, Any]:
        with self._admission:
            if self.scheduler is not None:
                m = self.scheduler.server_metrics()
            else:
                if not self._active_requests:
                    self._runtime_metrics = self._read_runtime_metrics()
                m = dict(self._runtime_metrics, active_requests=self._active_requests, queue_depth=len(self._waiting),
                         max_queue_depth=self.max_queue_depth, rejected_requests_total=self._rejected_requests_total)
                m.setdefault("batching", batching_metrics(self.runtime))
            m.update(version=SERVER_VERSION, total_requests=self._total_requests, requests_total=self._requests_total,
                     uptime_seconds=round(time.monotonic() - self._started_monotonic, 2))
        if self.speculative_decoder is not None:
            m["last_speculative_request"] = self.speculative_decoder.stats.to_dict()
        if self.prefix_cache is not None:
            m.update(self.prefix_cache.to_dict())
        else:
            m.update(prefix_cache_hits=0, prefix_tokens_saved=0)
        return m

    def _generate_text(
        self, prompt_ids: list[int], *, cache_split_prefix_len: int | None = None, **sampling: Any,
    ) -> Iterator[int]:
        if self.prefix_cache is not None:
            sampling["prefix_cache"] = self.prefix_cache
            if cache_split_prefix_len is not None:
                sampling["cache_split_prefix_len"] = cache_split_prefix_len
        target = self.speculative_decoder or self.runtime
        return target.generate(prompt_ids, **sampling)

    def _build_handler(self):
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle_one_request(self) -> None:
                self._request_id = f"req-{uuid.uuid4().hex}"
                self._response_started = False
                self._model_admitted = False
                self._exclusive_context = None
                try:
                    super().handle_one_request()
                except ConnectionError:
                    self.close_connection = True

            def send_response_only(self, code, message=None):
                super().send_response_only(code, message)
                self.send_header("X-Request-Id", self._request_id)
                if code >= 200:
                    self._response_started = True

            def send_response(self, code, message=None):
                super().send_response(code, message)
                self.send_header("X-Powered-By", f"zord-engine/{SERVER_VERSION}")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                self._send_body(status, "application/json", json.dumps(payload).encode("utf-8"))

            def _send_api_error(self, status: int, message: str) -> None:
                route = self.path.partition("?")[0]
                if route == "/v1/messages":
                    kind = {400: "invalid_request_error", 503: "overloaded_error"}.get(status, "api_error")
                    payload = {"type": "error", "error": {"type": kind, "message": message},
                               "request_id": self._request_id}
                elif route == "/v1/responses":
                    kind = "invalid_request_error" if status == 400 else "server_error"
                    payload = {"error": {"type": kind, "message": message, "code": None, "param": None}}
                else:
                    payload = {"error": message}
                self._send_json(status, payload)

            def _send_body(self, status: int, content_type: str, body: bytes) -> None:
                self._finish_model()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any] | None:
                try:
                    content_len = int(self.headers.get("Content-Length", "0"))
                    if content_len < 0:
                        raise ValueError("Invalid Content-Length")
                    body = self.rfile.read(content_len)
                    if len(body) != content_len:
                        raise _ClientDisconnected()
                    data = json.loads(body.decode("utf-8"))
                except (ValueError, OverflowError, RecursionError) as exc:
                    self._send_api_error(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
                    return None
                if not isinstance(data, dict):
                    self._send_api_error(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
                    return None
                return data

            def _check_connected(self) -> None:
                # While waiting or buffering there may be no response writes to
                # notice a disconnect. Peek without consuming any request data.
                try:
                    flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
                    if flags == socket.MSG_PEEK and not select.select([self.connection], [], [], 0)[0]:
                        return
                    if not self.connection.recv(1, flags):
                        raise _ClientDisconnected()
                except BlockingIOError:
                    pass

            def _count_model_request(self) -> None:
                with parent._admission:
                    parent._total_requests += 1

            def _admit_exclusive(self) -> None:
                if parent.scheduler is not None and self._exclusive_context is None:
                    claim = parent.scheduler.exclusive(check_connected=self._check_connected)
                    claim.__enter__()
                    self._exclusive_context = claim

            def _finish_model(self) -> None:
                if self._exclusive_context is not None:
                    claim, self._exclusive_context = self._exclusive_context, None
                    claim.__exit__(None, None, None)
                if self._model_admitted:
                    self._model_admitted = False
                    parent._release_model()

            @contextmanager
            def _generation(self, generate: Callable[[], Iterator[int]]) -> Iterator[Iterator[int]]:
                self._check_connected()
                tokens = generate()

                def connected_tokens() -> Iterator[int]:
                    iterator = iter(tokens)
                    while True:
                        self._check_connected()
                        try:
                            token = next(iterator)
                        except StopIteration:
                            return
                        yield token

                try:
                    yield connected_tokens()
                finally:
                    close = getattr(tokens, "close", None)
                    if close is not None:
                        close()

            @contextmanager
            def _text_generation(self, prompt_ids, *, cache_split_prefix_len=None, **sampling):
                if parent.scheduler is None:
                    self._count_model_request()
                    with self._generation(lambda: parent._generate_text(
                        prompt_ids, cache_split_prefix_len=cache_split_prefix_len, **sampling,
                    )) as tokens:
                        yield tokens
                    return
                self._check_connected()
                request = parent.scheduler.submit(prompt_ids, cache_split_prefix_len=cache_split_prefix_len, **sampling)
                self._count_model_request()
                try:
                    with closing(request.tokens(check_connected=self._check_connected)) as tokens:
                        yield tokens
                finally:
                    # Even failure writing the SSE headers (before next(tokens)) cancels.
                    request.cancel()

            def _start_sse(self) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

            def _emit_sse(self, obj: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            def _emit_native_events(self, events) -> None:
                for event in events:
                    self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode("utf-8"))
                    self.wfile.flush()

            def _finish_sse(self) -> None:
                self._finish_model()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "engine": "zord-engine",
                            "version": SERVER_VERSION,
                            "model": parent.runtime.model_name,
                        },
                    )
                    return

                if self.path == "/v1/models":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": parent.runtime.model_name,
                                    "object": "model",
                                    "created": int(parent._started_at),
                                    "owned_by": "zord-engine",
                                }
                            ],
                        },
                    )
                    return

                if self.path in ("/v1/metrics", "/metrics"):
                    m = parent._get_metrics()
                    if self.path == "/v1/metrics":
                        self._send_json(HTTPStatus.OK, m)
                    else:
                        self._send_body(HTTPStatus.OK, "text/plain; version=0.0.4; charset=utf-8",
                                        _prometheus_metrics(m).encode("utf-8"))
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})

            def _prepare_chat(self, req: dict[str, Any], *, allow_local: bool):
                sys_split_len = None
                vision_inputs = None
                messages, media = _normalize_chat_messages(req.get("messages"), allow_local=allow_local)
                output_spec = OutputSpec.from_request(req, normalize_tool_history(messages))
                deepseek = (_is_deepseek(parent.runtime) or "deepseek" in parent.runtime.model_name.lower())
                messages = output_spec.prepare_prompt(messages, deepseek=deepseek)
                max_tokens = int(req.get("max_tokens", 256 if output_spec.structured else 32))
                temperature = float(req.get("temperature", 0.0))
                top_p = float(req.get("top_p", 1.0))
                if max_tokens < 0 or not math.isfinite(temperature) or temperature < 0 or not 0 <= top_p <= 1:
                    raise ValueError("Invalid max_tokens, temperature, or top_p")

                ctk = req.get("chat_template_kwargs")
                if ctk is not None and not isinstance(ctk, dict):
                    raise ValueError("`chat_template_kwargs` must be an object")
                enable_thinking = bool(req.get("enable_thinking", (ctk or {}).get("enable_thinking", False)))
                if media:
                    self._admit_exclusive()
                    prompt_ids, vision_inputs = parent.multimodal_adapter(
                        parent.runtime, parent.tokenizer, messages, media, enable_thinking,
                    )
                else:
                    try:
                        if (output_spec.structured and callable(getattr(parent.tokenizer, "tokenize_segment", None))
                                and callable(getattr(parent.tokenizer, "apply_chat_template", None))):
                            # Preserve the boundary between control tokens and user/tool data.
                            prompt_ids = _multimodal_template_ids(messages, parent.tokenizer, enable_thinking, {})
                        else:
                            prompt_text = format_chat_prompt(
                                messages, tokenizer=parent.tokenizer, enable_thinking=enable_thinking,
                            )
                            prompt_ids = parent.tokenizer.encode(prompt_text)
                            if parent.prefix_cache is not None and len(messages) > 1 and messages[0]["role"] == "system":
                                sys_only = f"<|im_start|>system\n{messages[0]['content']}<|im_end|>"
                                if prompt_text.startswith(sys_only):
                                    sys_ids = parent.tokenizer.encode(sys_only)
                                    if len(sys_ids) < len(prompt_ids) and prompt_ids[:len(sys_ids)] == sys_ids:
                                        sys_split_len = len(sys_ids)
                    except Exception as exc:
                        raise ValueError("The tokenizer could not render this conversation") from exc

                @contextmanager
                def generate() -> Iterator[Iterator[int]]:
                    sampling = dict(max_new_tokens=max_tokens, temperature=temperature, top_p=top_p)
                    if media:
                        self._count_model_request()
                        # Vision KV states depend on the pixels, not just the prompt IDs.
                        self._check_connected()
                        with _generate_multimodal(parent.runtime, prompt_ids, vision_inputs, **sampling) as tokens:
                            with self._generation(lambda: tokens) as connected:
                                yield connected
                    else:
                        with self._text_generation(prompt_ids, cache_split_prefix_len=sys_split_len,
                                                   **sampling) as connected:
                            yield connected

                return prompt_ids, output_spec, deepseek, enable_thinking, generate

            def _handle_chat_completions(self, req: dict[str, Any]) -> None:
                try:
                    prompt_ids, output_spec, deepseek, enable_thinking, generate = self._prepare_chat(
                        req, allow_local=parent.allow_local_media,
                    )
                except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                stream = bool(req.get("stream", False))
                model_id = str(req.get("model") or parent.runtime.model_name)
                comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if stream and not output_spec.structured:
                    with generate() as tokens:
                        self._stream_chat(tokens, comp_id, created, model_id)
                    self._finish_sse()
                    return
                with generate() as tokens:
                    out_ids = list(tokens)

                stopped = bool(out_ids and out_ids[-1] == parent.runtime.eos_token_id)
                finish_reason = "stop" if stopped else "length"
                if output_spec.structured:
                    # Buffer structured generations so malformed output can fail before headers,
                    # and decode together so delimiters and Unicode can span token boundaries.
                    ids = out_ids[:-1] if stopped else out_ids
                    try:
                        message, finish_reason = finish_structured_chat(
                            parent.tokenizer.decode(ids), finish_reason, output_spec,
                            deepseek=deepseek, enable_thinking=enable_thinking,
                        )
                    except (ValueError, RecursionError):
                        self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {
                            "message": "Model output did not satisfy the requested tool or JSON format.",
                            "type": "server_error", "code": "invalid_model_output", "param": None,
                        }})
                        return
                    if stream:
                        self._stream_structured_chat(message, finish_reason, comp_id, created, model_id)
                        return
                else:
                    message = {"role": "assistant", "content": parent.tokenizer.decode(out_ids)}
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": message,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(out_ids),
                            "total_tokens": len(prompt_ids) + len(out_ids),
                        },
                    },
                )

            def _stream_structured_chat(self, message, finish_reason, comp_id, created, model_id) -> None:
                def emit(delta, finish=None):
                    self._emit_sse({
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    })

                self._start_sse()
                emit({"role": "assistant"})
                if message.get("content"):
                    emit({"content": message["content"]})
                for index, call in enumerate(message.get("tool_calls", [])):
                    emit({"tool_calls": [{"index": index, **call}]})
                emit({}, finish_reason)
                self._finish_sse()

            def _stream_chat(self, tokens: Iterator[int], comp_id: str, created: int, model_id: str) -> None:
                self._start_sse()
                self._emit_sse(
                    {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )
                last_tok = -1
                for tok in tokens:
                    last_tok = tok
                    piece = parent.tokenizer.decode([tok])
                    if piece:
                        self._emit_sse(
                            {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": piece},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                finish_reason = "stop" if last_tok == parent.runtime.eos_token_id else "length"
                self._emit_sse(
                    {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    }
                )

            def _handle_native_chat(self, req: dict[str, Any]) -> None:
                anthropic = self.path.partition("?")[0] == "/v1/messages"
                try:
                    chat_req = (anthropic_request if anthropic else responses_request)(req)
                    prompt, spec, deepseek, thinking, generate = self._prepare_chat(chat_req, allow_local=False)
                except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                    self._send_api_error(HTTPStatus.BAD_REQUEST, str(exc))
                    return
                model = chat_req["model"] or parent.runtime.model_name
                wire = AnthropicMessage(model, len(prompt)) if anthropic else OpenAIResponse(model, len(prompt), req)
                stream = chat_req["stream"]
                if stream and not spec.structured:
                    try:
                        self._stream_native_text(wire, generate, chat_req["max_tokens"])
                    except (ConnectionError, TimeoutError):
                        raise
                    except Exception:
                        if not self._response_started:
                            raise
                        _log.exception("Model stream %s failed", self._request_id)
                        self._emit_native_events((wire.error("Model request failed"),))
                    return

                with generate() as tokens:
                    ids = list(tokens)
                stopped = bool(ids and ids[-1] == parent.runtime.eos_token_id)
                finish = "stop" if stopped or len(ids) < chat_req["max_tokens"] else "length"
                text = parent.tokenizer.decode(ids[:-1] if stopped else ids)
                calls = []
                if spec.structured:
                    # Buffer structured output so invalid tool calls fail before a 200 response.
                    try:
                        answer, finish = finish_structured_chat(
                            text, finish, spec, deepseek=deepseek, enable_thinking=thinking,
                        )
                    except (ValueError, RecursionError):
                        self._send_api_error(HTTPStatus.BAD_GATEWAY,
                                             "Model output did not satisfy the requested tool format")
                        return
                    text = answer.get("content") or ""
                    calls = answer.get("tool_calls", [])
                result = wire.result(text, calls, finish, len(ids))
                if not stream:
                    self._send_json(HTTPStatus.OK, result)
                    return
                self._start_sse()
                text_block = bool(text) or not calls
                self._emit_native_events(wire.begin(text_block=text_block))
                if text:
                    self._emit_native_events((wire.delta(text),))
                self._emit_native_events(wire.end(result, text_block=text_block))

            def _stream_native_text(self, wire, generate, max_tokens: int) -> None:
                decode_token = _streaming_token_decoder(parent.tokenizer)
                ids, emitted = [], []
                stopped = False
                with generate() as tokens:
                    self._start_sse()
                    self._emit_native_events(wire.begin(text_block=True))
                    for token in tokens:
                        ids.append(token)
                        if token == parent.runtime.eos_token_id:
                            stopped = True
                            break
                        if decode_token is not None and (piece := decode_token(token)):
                            emitted.append(piece)
                            self._emit_native_events((wire.delta(piece),))
                # Flush any pending partial character, or all text for tokenizers
                # whose decoding API requires a complete sequence.
                text = parent.tokenizer.decode(ids[:-1] if stopped else ids)
                sent = "".join(emitted)
                if not text.startswith(sent):
                    raise RuntimeError("The tokenizer's incremental output did not match its full decode")
                if remainder := text[len(sent):]:
                    self._emit_native_events((wire.delta(remainder),))
                finish = "stop" if stopped or len(ids) < max_tokens else "length"
                result = wire.result(text, (), finish, len(ids))
                self._emit_native_events(wire.end(result, text_block=True))

            def _handle_completions(self, req: dict[str, Any]) -> None:
                prompt = req.get("prompt")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                if not isinstance(prompt, str) or not prompt:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "`prompt` must be a non-empty string"})
                    return

                try:
                    max_tokens = int(req.get("max_tokens", 32))
                    temperature = float(req.get("temperature", 0.0))
                    top_p = float(req.get("top_p", 1.0))
                except (TypeError, OverflowError) as exc:
                    raise ValueError("Invalid max_tokens, temperature, or top_p") from exc
                if max_tokens < 0 or not math.isfinite(temperature) or temperature < 0 or not 0 <= top_p <= 1:
                    raise ValueError("Invalid max_tokens, temperature, or top_p")
                stream = bool(req.get("stream", False))
                model_id = str(req.get("model") or parent.runtime.model_name)

                prompt_ids = parent.tokenizer.encode(prompt)
                comp_id = f"cmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                def generate():
                    return self._text_generation(prompt_ids, max_new_tokens=max_tokens,
                                                 temperature=temperature, top_p=top_p)

                if not stream:
                    with generate() as tokens:
                        out_ids = list(tokens)
                    text = parent.tokenizer.decode(out_ids)
                    finish_reason = (
                        "stop"
                        if (out_ids and out_ids[-1] == parent.runtime.eos_token_id)
                        else "length"
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "id": comp_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "text": text,
                                    "index": 0,
                                    "logprobs": None,
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": len(out_ids),
                                "total_tokens": len(prompt_ids) + len(out_ids),
                            },
                        },
                    )
                    return

                last_tok = -1
                with generate() as tokens:
                    self._start_sse()
                    for tok in tokens:
                        last_tok = tok
                        piece = parent.tokenizer.decode([tok])
                        if piece:
                            self._emit_sse({
                                "id": comp_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [{"text": piece, "index": 0, "logprobs": None, "finish_reason": None}],
                            })
                finish_reason = "stop" if last_tok == parent.runtime.eos_token_id else "length"
                self._emit_sse(
                    {
                        "id": comp_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {"text": "", "index": 0, "logprobs": None, "finish_reason": finish_reason}
                        ],
                    }
                )
                self._finish_sse()

            def _handle_embeddings(self, req: dict[str, Any]) -> None:
                texts = req.get("input")
                if isinstance(texts, str):
                    texts = [texts]
                if not isinstance(texts, list) or not texts or not all(isinstance(s, str) and s for s in texts):
                    raise ValueError("`input` must be a non-empty string or a non-empty list of non-empty strings")
                encoding = req.get("encoding_format", "float")
                if encoding not in ("float", "base64"):
                    raise ValueError("`encoding_format` must be 'float' or 'base64'")
                if req.get("dimensions") is not None:
                    raise ValueError("Custom embedding dimensions are not supported")
                embed = getattr(parent.runtime, "embed_text", None)
                if not callable(embed):
                    raise ValueError("This model does not support text embeddings")

                batch = []
                for text in texts:
                    self._check_connected()
                    token_ids = [int(token) for token in parent.tokenizer.encode(text)]
                    if not token_ids:
                        raise ValueError("Each input must tokenize to at least one token")
                    batch.append(token_ids)
                self._count_model_request()

                data = []
                for index, token_ids in enumerate(batch):
                    self._check_connected()
                    values = embed(token_ids).tolist()
                    if encoding == "base64":
                        values = base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")
                    data.append({"object": "embedding", "index": index, "embedding": values})
                self._check_connected()
                count = sum(map(len, batch))
                self._send_json(HTTPStatus.OK, {
                    "object": "list",
                    "data": data,
                    "model": str(req.get("model") or parent.runtime.model_name),
                    "usage": {"prompt_tokens": count, "total_tokens": count},
                })

            def do_POST(self) -> None:
                handle = {
                    "/v1/chat/completions": self._handle_chat_completions,
                    "/v1/messages": self._handle_native_chat,
                    "/v1/responses": self._handle_native_chat,
                    "/v1/completions": self._handle_completions,
                    "/v1/embeddings": self._handle_embeddings,
                }.get(self.path.partition("?")[0])
                if handle is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {self.path}"})
                    return
                with parent._admission:
                    parent._requests_total += 1
                req = self._read_json()
                if req is None:
                    return
                try:
                    if parent.scheduler is None:
                        self._model_admitted = parent._acquire_model(self._check_connected)
                        if not self._model_admitted:
                            raise BatchQueueFull("Model request queue is full")
                    elif self.path.partition("?")[0] == "/v1/embeddings":
                        self._admit_exclusive()
                    handle(req)
                except BatchQueueFull as exc:
                    if not self._response_started:
                        self._send_api_error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
                except (ConnectionError, TimeoutError):
                    raise
                except ValueError as exc:
                    if not self._response_started:
                        self._send_api_error(HTTPStatus.BAD_REQUEST, str(exc))
                except Exception:
                    _log.exception("Model request %s failed", self._request_id)
                    if not self._response_started:
                        self._send_api_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Model request failed")
                finally:
                    self._finish_model()

        return _Handler

    def start_background(self) -> tuple[str, int]:
        """Start HTTP server in a daemon thread and return `(host, bound_port)`."""
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        bound_host, bound_port = self._httpd.server_address[:2]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name="zord-http-server",
        )
        self._thread.start()
        return str(bound_host), int(bound_port)

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._build_handler())
        try:
            self._httpd.serve_forever()
        finally:
            self._httpd.server_close()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.scheduler is not None:
            self.scheduler.close()
            if self.prefix_cache is not None:
                self.prefix_cache.clear()


def create_server(
    runtime: BaseHybridMoERuntime | NativeRuntime,
    *,
    tokenizer: TokenizerProtocol | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    prefix_cache_max_entries: int = 16,
    speculative_decoder: SpeculativeDecoder | None = None,
    multimodal_adapter: MultimodalChatAdapter | None = None,
    allow_local_media: bool | None = None,
    max_queue_depth: int = _DEFAULT_MAX_QUEUE_DEPTH,
    max_batch_size: int = _DEFAULT_MAX_BATCH_SIZE,
) -> ZordServer:
    return ZordServer(
        runtime,
        tokenizer=tokenizer,
        host=host,
        port=port,
        prefix_cache_max_entries=prefix_cache_max_entries,
        speculative_decoder=speculative_decoder,
        multimodal_adapter=multimodal_adapter,
        allow_local_media=allow_local_media,
        max_queue_depth=max_queue_depth,
        max_batch_size=max_batch_size,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"zord-engine v{SERVER_VERSION} OpenAI-compatible HTTP server")
    _add_backend_argument(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-queue-depth", type=_nonnegative_int, default=_DEFAULT_MAX_QUEUE_DEPTH,
                        help="Max requests waiting for a model slot (default: %(default)s; 0 disables waiting)")
    parser.add_argument("--max-batch-size", type=int, choices=range(1, MAX_BATCH_SIZE + 1),
                        default=_DEFAULT_MAX_BATCH_SIZE, metavar="1..16",
                        help="Maximum continuous text decode slots (default: %(default)s)")
    parser.add_argument("--local-media", action=argparse.BooleanOptionalAction, default=None,
                        help="Allow server-local image/frame paths (default: loopback only)")

    # Synthetic PoC modes
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Launch with a tiny 2-layer synthetic Qwen4 runtime for smoke testing",
    )
    parser.add_argument(
        "--synthetic-deepseek",
        action="store_true",
        help="Launch with a tiny 2-layer synthetic DeepSeek-V4.1 (MLA+Engram) runtime",
    )

    # Real tiered BF16 Qwen4-35B-A3B mode
    parser.add_argument("--model-dir", default=None, help="Path to official Qwen4-35B-A3B directory")
    parser.add_argument("--slabs-dir", default=None, help="Directory containing layer_00..39.zmoe slabs")
    parser.add_argument("--k-hot", type=int, default=64, help="Pinned hot experts per layer")
    parser.add_argument("--cold-lru", type=int, default=16, help="Cold-expert LRU cache slots per layer")
    parser.add_argument(
        "--f-nocache",
        action="store_true",
        help="Enable macOS F_NOCACHE on .zmoe slab FDs for cold NVMe benchmarking",
    )
    parser.add_argument(
        "--adaptive-prefetch",
        action="store_true",
        help="Pause speculative prefetching automatically when warm OS page cache reads < 0.20 ms",
    )
    parser.add_argument(
        "--prerouter",
        default="l0_hc",
        choices=["l0_hc", "hybrid", "level1", "level0", "none"],
        help="Speculative pre-attention routing mode",
    )
    parser.add_argument("--prerouter-npz", default=None, help="Optional Level-1/hot-ranks .npz file")
    parser.add_argument("--k-prefetch", type=int, default=12, help="Experts prefetched before Attention")

    # Resident Hadamard-GPTQ Megazord-Qwen4 mode
    parser.add_argument(
        "--megazord-dir",
        default=None,
        help="Path to exported Hadamard-GPTQ HERO+w2 Megazord-Qwen4 directory",
    )

    parser.add_argument(
        "--qwen4-exl3-dir",
        default=None,
        help="Path to sharded EXL3 Megazord-Qwen4 directory",
    )

    # DeepSeek-V4.1 MixedBit-EXL3 mode
    parser.add_argument(
        "--deepseek-exl3-dir",
        default=None,
        help="Path to DeepSeek-V4.1-Flash-1214-MixedBit-EXL3 checkpoint directory",
    )

    parser.add_argument("--vision-model-dir", help="Optional separate vision checkpoint directory (DeepSeek EXL3 or native Vulkan exports)")

    # Shared PLE/Engram + KV + Prefix Cache flags
    parser.add_argument("--hple", default=None, help="Path to packed .hple HayateQuant PLE/Engram table")
    _add_context_arguments(parser)
    parser.add_argument(
        "--prefix-cache-size",
        type=int,
        help="Max cached prefix states (default: 16; 0 disables; vulkan-native defaults to 0)",
    )
    parser.add_argument(
        "--dense-bits",
        type=int,
        default=None,
        choices=[4, 6, 8],
        help="Quantize dense BF16 projections in Megazord or Qwen4 EXL3 exports",
    )
    _add_lm_head_argument(parser)
    _add_speculative_arguments(parser)
    return parser


def _nonnegative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return n


def _positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def _add_context_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prefill-chunk", type=_positive_int, metavar="TOKENS",
                        help="Stream prompt prefill in chunks of at most TOKENS (e.g. 512)")
    kv = parser.add_mutually_exclusive_group()
    kv.add_argument("--kv-bits", type=int, choices=(16, 8, 4),
                    help="Native KV storage: 16=uncompressed (default), 8=Q8 affine, 4=Q4 affine")
    kv.add_argument("--kv-hayate",
                    help="Opt in to legacy CPU HayateQuant KV rates 'K,V' (or 'none' to disable; MLX only)")


def _context_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[dict, dict]:
    shared = {}
    if args.prefill_chunk is not None:
        shared["prefill_chunk_size"] = args.prefill_chunk
    kv_bits = args.kv_bits
    if (kv_bits is None and args.kv_hayate is None and getattr(args, "speculative", None) == "tree"
            and not getattr(args, "speculative_strict_single_token", False)):
        # The MLX tree verifiers require uncompressed static KV. Preserve
        # explicit storage choices, which can still use the ordinary fallback.
        kv_bits = 16
    if kv_bits is not None:
        shared["kv_bits"] = kv_bits
    if args.kv_hayate is not None:
        try:
            hayate = parse_kv_hayate(args.kv_hayate)
        except ValueError as exc:
            parser.error(str(exc))
        return dict(shared, kv_hayate=hayate), dict(shared, mla_quant=hayate or (None, None))
    # Pass opt-outs explicitly: some loaders still default to CPU Hayate.
    deepseek = dict(shared, mla_quant=(None, None)) if kv_bits is None else shared
    return dict(shared, kv_hayate=None), deepseek


def _add_speculative_arguments(parser: argparse.ArgumentParser, *, bare_flag: bool = False) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--speculative", default="none", choices=["none", "prompt_lookup", "sam", "mtp", "dspark", "cascade", "tree"],
        help="Greedy drafting; cascade tries SAM before a neural head; tree verifies multiple continuations "
             "and defaults to uncompressed KV on MLX",
        **({"nargs": "?", "const": "prompt_lookup"} if bare_flag else {}),
    )
    mode.add_argument("--speculative-tree", dest="speculative", action="store_const", const="tree",
                      help="Alias for --speculative tree")
    parser.add_argument("--speculative-tokens", type=int, default=4, help="Initial draft depth")
    parser.add_argument("--adaptive-k", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speculative-strict-single-token", action="store_true",
                        help="Verify each token separately to preserve canonical numerical tie ordering")
    parser.add_argument("--cascade-min-primary-tokens", type=int, default=1)
    parser.add_argument("--dspark-weights", help="Prepared DSpark draft safetensors for a DeepSeek checkpoint")


def _add_backend_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "metal", "vulkan", "vulkan-native"),
        help=(
            "vulkan offloads supported EXL3 projections or resident Hadamard-GPTQ experts; "
            "vulkan-native runs synthetic and exported checkpoint inference without MLX"
        ),
    )


def _add_lm_head_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lm-head-bits", type=int, choices=(8, 6),
        help="Quantize the dense LM head in MLX Megazord or Qwen4 EXL3 exports; overrides --dense-bits for the head",
    )


def _validate_cli_backend(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if getattr(args, "lm_head_bits", None) is not None:
        if args.backend == "vulkan-native":
            parser.error("--lm-head-bits is not supported with --backend vulkan-native")
        if args.synthetic or args.synthetic_deepseek or not (args.megazord_dir or args.qwen4_exl3_dir):
            parser.error("--lm-head-bits requires --megazord-dir or --qwen4-exl3-dir without synthetic modes")
    if args.backend == "vulkan-native":
        if sum(map(bool, (args.synthetic, args.synthetic_deepseek, args.megazord_dir,
                          args.qwen4_exl3_dir, args.deepseek_exl3_dir))) != 1:
            parser.error("--backend vulkan-native requires exactly one of --synthetic, --synthetic-deepseek, "
                         "--megazord-dir, --qwen4-exl3-dir, or --deepseek-exl3-dir")
        for option in ("model-dir", "slabs-dir", "prerouter-npz", "kv-hayate", "dspark-weights"):
            if getattr(args, option.replace("-", "_"), None) is not None:
                parser.error(f"--{option} is not supported with --backend vulkan-native")
        vision_model_dir = getattr(args, "vision_model_dir", None)
        if vision_model_dir is not None:
            if args.synthetic or args.synthetic_deepseek:
                parser.error("--vision-model-dir requires a native exported checkpoint")
            if not Path(vision_model_dir).is_dir():
                parser.error("--vision-model-dir must point to an existing directory")
        if args.speculative not in ("none", "prompt_lookup", "sam", "cascade", "tree"):
            parser.error("--backend vulkan-native supports --speculative none, prompt_lookup, sam, cascade, or tree")
        if not (args.megazord_dir or args.qwen4_exl3_dir):
            for option in ("hple", "dense-bits"):
                if getattr(args, option.replace("-", "_")) is not None:
                    parser.error(f"--{option} with --backend vulkan-native requires --megazord-dir or --qwen4-exl3-dir")
        for option, enabled in (
            ("cascade-min-primary-tokens", args.cascade_min_primary_tokens != 1 and args.speculative != "cascade"),
            ("local-media", getattr(args, "local_media", None) is True),
            ("k-hot", getattr(args, "k_hot", 64) != 64),
            ("cold-lru", getattr(args, "cold_lru", 16) != 16),
            ("k-prefetch", getattr(args, "k_prefetch", 12) != 12),
            ("prerouter", getattr(args, "prerouter", "l0_hc") != "l0_hc"),
            ("f-nocache", getattr(args, "f_nocache", False)),
            ("adaptive-prefetch", getattr(args, "adaptive_prefetch", False)),
        ):
            if enabled:
                parser.error(f"--{option} is not supported with --backend vulkan-native")
    if args.backend == "vulkan" and getattr(args, "model_dir", None) and not (
        args.synthetic or args.synthetic_deepseek or args.megazord_dir or args.qwen4_exl3_dir or args.deepseek_exl3_dir
    ):
        parser.error("--backend vulkan is not supported for tiered BF16 Qwen4; use an EXL3, Megazord, or synthetic mode")


def _build_native_synthetic(*, deepseek: bool, kv_bits: int | None = None) -> NativeRuntime:
    from .vulkan_backend import VulkanBackend
    from .vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4

    backend = VulkanBackend()
    if not backend.is_available():
        raise SystemExit(f"vulkan-native unavailable: {backend.unavailable_reason}")
    common = {"kv_bits": kv_bits} if kv_bits is not None else {}
    if deepseek:
        return build_synthetic_vulkan_deepseek(
            seed=2468, hidden_size=128, num_layers=2, vocab_size=256, num_experts=4, top_k=2,
            backend=backend, **common,
        )
    return build_synthetic_vulkan_qwen4(
        seed=1234, use_hadamard_moe=True, num_experts=4, top_k=2, backend=backend, **common,
    )


def _build_native_cli_runtime(args: argparse.Namespace) -> tuple[NativeRuntime, str | None]:
    vision_model_dir = getattr(args, "vision_model_dir", None)
    vision = {} if vision_model_dir is None else {"vision_model_dir": vision_model_dir}
    if args.synthetic or args.synthetic_deepseek:
        rt = _build_native_synthetic(deepseek=args.synthetic_deepseek, kv_bits=args.kv_bits)
        tokenizer_dir = None
    elif args.deepseek_exl3_dir:
        from .vulkan_loader import load_vulkan_deepseek_exl3

        tokenizer_dir = args.deepseek_exl3_dir
        rt = load_vulkan_deepseek_exl3(tokenizer_dir, kv_bits=args.kv_bits, **vision)
    else:
        from .vulkan_loader import load_vulkan_megazord_qwen4, load_vulkan_qwen4_exl3

        if args.megazord_dir:
            tokenizer_dir, loader = args.megazord_dir, load_vulkan_megazord_qwen4
        else:
            tokenizer_dir, loader = args.qwen4_exl3_dir, load_vulkan_qwen4_exl3
        rt = loader(tokenizer_dir, ple_hple_path=args.hple, dense_bits=args.dense_bits, kv_bits=args.kv_bits, **vision)
    if args.prefill_chunk is not None:
        rt.prefill_chunk_size = args.prefill_chunk
    return rt, tokenizer_dir


def _make_speculative_decoder(
    rt: BaseHybridMoERuntime | NativeRuntime,
    mode: str,
    *,
    num_tokens: int = 4,
    model_dir: str | None = None,
    dense_bits: int | None = None,
    synthetic: bool = False,
    adaptive_k: bool = True,
    batched_verify: bool = True,
    min_primary_tokens: int = 1,
    dspark_weights: str | None = None,
) -> SpeculativeDecoder | None:
    if mode == "none":
        return None
    from .speculative import (
        CascadeDrafter, PromptLookupDrafter, SAMDrafter, SpeculativeDecoder, TreeDrafter, TreeSpeculativeDecoder,
    )

    if mode == "tree":
        use_tree = batched_verify and all(callable(getattr(rt, name, None)) for name in ("forward_tree", "commit_tree"))
        neural = _make_tree_neural_drafter(rt, model_dir, dense_bits, synthetic, dspark_weights) if use_tree else None
        drafter = TreeDrafter(SAMDrafter(), neural if neural is not None else PromptLookupDrafter())
    elif mode == "prompt_lookup":
        drafter = PromptLookupDrafter()
    elif mode == "sam":
        drafter = SAMDrafter()
    elif mode in ("cascade", "mtp", "dspark"):
        from ._vulkan_common import NativeRuntime

        if isinstance(rt, NativeRuntime):
            if mode != "cascade":
                raise SystemExit(f"--speculative {mode} is not supported by vulkan-native")
            # Native inference does not have MLX draft heads. On a SAM miss
            # the decoder advances the target normally, without importing MLX.
            drafter = CascadeDrafter(SAMDrafter(), None, min_primary_tokens=min_primary_tokens)
        else:
            drafter = _make_neural_drafter(rt, mode, model_dir, dense_bits, synthetic,
                                           min_primary_tokens, dspark_weights)
    else:
        raise ValueError(f"Unknown speculative mode: {mode}")
    decoder = TreeSpeculativeDecoder if mode == "tree" else SpeculativeDecoder
    return decoder(rt, drafter, num_speculative_tokens=num_tokens, adaptive_k=adaptive_k, batched_verify=batched_verify)


def _make_tree_neural_drafter(rt, model_dir, dense_bits, synthetic, dspark_weights):
    from ._vulkan_common import NativeRuntime

    if isinstance(rt, NativeRuntime) or not (synthetic or model_dir or dspark_weights):
        return None  # The native backend never imports MLX to build drafters.

    from .deepseek_runtime import DeepSeekV4Runtime
    from .qwen4_runtime import Qwen4Runtime

    if isinstance(rt, DeepSeekV4Runtime):
        if not (dspark_weights or synthetic):
            return None
    elif isinstance(rt, Qwen4Runtime):
        if not synthetic:
            if not model_dir:
                return None
            index_path = Path(model_dir) / "model.safetensors.index.json"
            if not index_path.is_file() or "mtp.pre_fc_norm_embedding.weight" not in (
                json.loads(index_path.read_text())["weight_map"]
            ):
                return None
    else:
        return None
    return _make_neural_drafter(rt, "tree", model_dir, dense_bits, synthetic, 1, dspark_weights)


def _make_neural_drafter(rt, mode, model_dir, dense_bits, synthetic, min_primary_tokens, dspark_weights):
    from .deepseek_runtime import DeepSeekV4Runtime
    from .qwen4_runtime import Qwen4Runtime
    from .speculative import (
        CascadeDrafter, DeepSeekDSparkDrafter, Qwen4MTPDrafter, SAMDrafter,
        build_synthetic_deepseek_dspark, build_synthetic_qwen4_mtp,
    )

    if isinstance(rt, DeepSeekV4Runtime):
        if dspark_weights:
            drafter = DeepSeekDSparkDrafter.from_safetensors(dspark_weights, rt)
        elif synthetic:
            drafter = build_synthetic_deepseek_dspark(rt)
        else:
            raise SystemExit(f"--speculative {mode} with a DeepSeek checkpoint requires --dspark-weights")
    elif isinstance(rt, Qwen4Runtime) and mode != "dspark":
        if synthetic:
            drafter = build_synthetic_qwen4_mtp(rt)
        elif model_dir:
            drafter = Qwen4MTPDrafter.from_safetensors(
                model_dir, rt.cfg, embed_tokens=rt.weights.embed_tokens, lm_head=rt.weights.lm_head,
                quantize_dense_bits=dense_bits,
            )
        else:
            raise SystemExit(f"--speculative {mode} requires --model-dir pointing to Qwen4 mtp.* safetensors")
    else:
        raise SystemExit(f"--speculative {mode} is not supported by {rt.model_name}")
    return CascadeDrafter(SAMDrafter(), drafter, min_primary_tokens=min_primary_tokens) if mode == "cascade" else drafter


def _serve_runtime(
    rt: BaseHybridMoERuntime | NativeRuntime, args: argparse.Namespace, *, tokenizer_dir: str | None = None
) -> None:
    try:
        native = args.backend == "vulkan-native"
        tok = load_hf_tokenizer(tokenizer_dir) if tokenizer_dir else None
        spec = _make_speculative_decoder(
            rt,
            args.speculative,
            num_tokens=args.speculative_tokens,
            model_dir=args.model_dir,
            dense_bits=args.dense_bits,
            synthetic=tokenizer_dir is None,
            adaptive_k=args.adaptive_k,
            batched_verify=not args.speculative_strict_single_token,
            min_primary_tokens=args.cascade_min_primary_tokens,
            dspark_weights=args.dspark_weights,
        )
        prefix_size = args.prefix_cache_size if args.prefix_cache_size is not None else (0 if native else 16)
        srv = create_server(
            rt,
            tokenizer=tok,
            host=args.host,
            port=args.port,
            prefix_cache_max_entries=prefix_size,
            speculative_decoder=spec,
            allow_local_media=False if native else args.local_media,
            max_queue_depth=args.max_queue_depth,
            max_batch_size=args.max_batch_size,
        )
        backend_label = {
            "auto": "",
            "metal": "; Metal",
            "vulkan": (
                "; Vulkan EXL3 projections, MLX elsewhere"
                if args.synthetic_deepseek or ((args.qwen4_exl3_dir or args.deepseek_exl3_dir)
                                                and not (args.synthetic or args.megazord_dir))
                else "; Vulkan routed experts, MLX elsewhere"
            ),
            "vulkan-native": "; Vulkan native (no MLX)",
        }[args.backend]
        print(
            f"zord-engine v{SERVER_VERSION} listening on http://{args.host}:{args.port} ({rt.model_name}{backend_label})",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.stop()
    finally:
        rt.close()


def _load_cli_runtime(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, synthetic_dir: str | None = None,
) -> tuple[BaseHybridMoERuntime | NativeRuntime, str | None]:
    """Shared serve/chat loaders. The caller owns the runtime and synthetic directory."""
    if args.backend == "vulkan-native":
        return _build_native_cli_runtime(args)

    qwen_context, deepseek_context = _context_options(parser, args)
    if args.synthetic or args.synthetic_deepseek:
        if synthetic_dir is None:
            raise ValueError("An MLX synthetic runtime needs a directory for its fixture files")
        if args.synthetic_deepseek:
            from .deepseek_runtime import build_synthetic_deepseek_v4

            return build_synthetic_deepseek_v4(synthetic_dir, backend=args.backend, **deepseek_context), None
        from .qwen4_runtime import build_synthetic_qwen4

        return build_synthetic_qwen4(
            synthetic_dir, **qwen_context, backend=args.backend, use_hadamard_moe=args.backend != "auto",
        ), None

    lm_head_bits = getattr(args, "lm_head_bits", None)  # Also called by chat, which has no flag.
    head = {} if lm_head_bits is None else {"lm_head_bits": lm_head_bits}
    if args.megazord_dir:
        from .qwen4_loader import load_megazord_qwen4

        rt = load_megazord_qwen4(
            args.megazord_dir,
            ple_hple_path=args.hple,
            fallback_model_dir=getattr(args, "model_dir", None),
            **qwen_context,
            quantize_dense_bits=args.dense_bits,
            backend=args.backend,
            **head,
        )
        tokenizer_dir = args.megazord_dir
    elif args.qwen4_exl3_dir:
        dense = {} if args.dense_bits is None else {"quantize_dense_bits": args.dense_bits}
        rt = load_qwen4_exl3_runtime(
            args.qwen4_exl3_dir, ple_hple_path=args.hple, backend=args.backend, **qwen_context, **dense, **head,
        )
        tokenizer_dir = args.qwen4_exl3_dir
    elif args.deepseek_exl3_dir:
        from .deepseek_loader import load_deepseek_exl3_runtime

        rt = load_deepseek_exl3_runtime(
            args.deepseek_exl3_dir,
            engram_hple_path=args.hple,
            backend=args.backend,
            vision_model_dir=args.vision_model_dir,
            **deepseek_context,
        )
        tokenizer_dir = args.deepseek_exl3_dir
    elif getattr(args, "model_dir", None):
        if not args.slabs_dir:
            raise SystemExit("--model-dir requires --slabs-dir pointing to packed .zmoe slabs")
        from .qwen4_loader import load_real_qwen4_runtime

        rt = load_real_qwen4_runtime(
            args.model_dir,
            args.slabs_dir,
            k_hot=args.k_hot,
            prerouter_npz=args.prerouter_npz,
            prerouter_mode=args.prerouter,
            ple_hple_path=args.hple,
            **qwen_context,
            enable_prefetch=(args.prerouter != "none"),
            k_prefetch=args.k_prefetch,
            cold_lru_capacity=args.cold_lru,
            f_nocache=args.f_nocache,
            adaptive_prefetch=args.adaptive_prefetch,
            backend=args.backend,
        )
        tokenizer_dir = args.model_dir
    else:
        raise SystemExit(
            "Specify one of: --synthetic, --synthetic-deepseek, --megazord-dir, --qwen4-exl3-dir, "
            "--deepseek-exl3-dir, or --model-dir + --slabs-dir"
        )

    return rt, tokenizer_dir


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_cli_backend(parser, args)
    if args.backend != "vulkan-native" and (args.synthetic or args.synthetic_deepseek):
        with tempfile.TemporaryDirectory(prefix="zord_srv_") as tmpdir:
            rt, tokenizer_dir = _load_cli_runtime(parser, args, synthetic_dir=tmpdir)
            _serve_runtime(rt, args, tokenizer_dir=tokenizer_dir)
    else:
        rt, tokenizer_dir = _load_cli_runtime(parser, args)
        _serve_runtime(rt, args, tokenizer_dir=tokenizer_dir)


if __name__ == "__main__":
    main()
