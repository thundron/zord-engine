"""Tiny live Vulkan vision probes; no real checkpoint payload is opened."""
from __future__ import annotations

import base64
from contextlib import closing
from dataclasses import asdict
import io
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from zord_engine.deepseek_vision import DeepSeekVisionConfig, DeepSeekVisionEncoder, preprocess_deepseek_image
from zord_engine.qwen4_vision import (
    Qwen4VisionConfig, Qwen4VisionEncoder, compute_mrope_position_ids, preprocess_image, preprocess_video_frames,
)
from zord_engine.vulkan_backend import VulkanBackend


_RS = dict(vision_start_token_id=123, vision_end_token_id=124, image_token_id=125, video_token_id=126)


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available() or not backend.supports_resident_projections():
        reason = backend.unavailable_reason or "Resident Vulkan projections not available"
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return backend


def _vision_fixture(family, hidden):
    if family == "deepseek":
        cls = DeepSeekVisionEncoder
        cfg = DeepSeekVisionConfig(num_hidden_layers=1, hidden_size=8, intermediate_size=12,
                                   num_attention_heads=1, patch_size=2, downsample_ratio=2,
                                   min_pixels=0, max_image_tokens=32, out_hidden_size=hidden)
    else:
        cls = Qwen4VisionEncoder
        cfg = Qwen4VisionConfig(depth=1, hidden_size=8, num_heads=1, intermediate_size=12,
                                patch_size=2, num_position_embeddings=16, out_hidden_size=hidden,
                                image_min_pixels=1, image_max_pixels=256, video_min_pixels=1, video_max_pixels=1024)
    rng = np.random.default_rng(42)
    weights = {}
    for key, shape in cfg.expected_tensor_shapes().items():
        w = rng.normal(0, 0.1, size=shape).astype(np.float32)
        if ".norm" in key and key.endswith(".weight"):
            w += 1
        weights[key] = w
    return cls, cfg, weights


def _image(phase=0):
    y, x, c = np.indices((8, 8, 3))
    return ((17 * y + 29 * x + 53 * c + phase) % 256).astype(np.uint8)


def _image_uri(phase=0):
    out = io.BytesIO()
    Image.fromarray(_image(phase)).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _http_without_mlx(root, family):
    from zord_engine import server
    from zord_engine._vulkan_common import get_process_rss_mb
    from zord_engine.vulkan_loader import load_vulkan_megazord_qwen4, load_vulkan_qwen4_exl3

    class Tokenizer:
        def encode(self, text):
            # Keep tiny prompts, but distinguish video timestamps from ordinary text.
            return [9 if "seconds>" in text else 10]

        def decode(self, ids):
            return "".join(f"[{i}]" for i in ids)

    if family == "deepseek":
        # Exercise the actual CLI wiring for the separate vision export.
        parser = server.build_arg_parser()
        args = parser.parse_args(["--backend", "vulkan-native", "--deepseek-exl3-dir", str(root / "text"),
                                  "--vision-model-dir", str(root / "tower"), "--prefill-chunk", "3"])
        server._validate_cli_backend(parser, args)
        rt, tokenizer_dir = server._build_native_cli_runtime(args)
        assert tokenizer_dir == str(root / "text")
        assert rt.cfg.image_token_id == _RS["image_token_id"]
    else:
        load = load_vulkan_megazord_qwen4 if family == "megazord" else load_vulkan_qwen4_exl3
        rt = load(root)
        rt.prefill_chunk_size = 3
        for name, value in _RS.items():
            assert getattr(rt.cfg, name) == value

    calls = []
    with rt:
        assert rt.vision_encoder is not None and rt.vision_encoder._mx is None
        assert rt.vision_encoder._vk.backend is rt.backend
        original = rt.prefill_multimodal

        def record(ids, state, **inputs):
            logits = original(ids, state, **inputs)
            assert logits.shape == (128,) and np.isfinite(logits).all()
            assert state.seq_len == len(ids) and state.token_history == ids.tolist()
            if family == "deepseek":
                assert np.count_nonzero(ids == rt.cfg.image_token_id) == 8  # start + 2*(2+newline) + end
            else:
                # 8x8 pixels, patch=2, merge=2 yields a 2x2 merged grid, per slice.
                expected_delta = -2 * (1 + (2 if "video_grid_thw" in inputs else 0))
                assert state.rope_delta == expected_delta
                if "video_grid_thw" in inputs:
                    np.testing.assert_array_equal(inputs["video_grid_thw"], [[2, 4, 4]])
                    assert np.count_nonzero(ids == rt.cfg.video_token_id) == 8
            calls.append(logits)
            return logits

        rt.prefill_multimodal = record
        srv = server.create_server(rt, tokenizer=Tokenizer(), port=0, allow_local_media=False)
        address = srv.start_background()

        def post(parts, *, stream=False):
            conn = HTTPConnection(*address, timeout=30)
            try:
                conn.request("POST", "/v1/chat/completions", json.dumps({
                    "messages": [{"role": "user", "content": parts}], "max_tokens": 3, "stream": stream,
                }), headers={"Content-Type": "application/json"})
                res = conn.getresponse()
                return res.status, res.getheader("Content-Type"), res.read().decode()
            finally:
                conn.close()

        image = {"type": "image_url", "image_url": {"url": _image_uri()}}
        video = {"type": "video_url", "video_url": {"frames": [_image_uri(i * 29) for i in range(3)], "fps": 4}}
        text = {"type": "text", "text": "Describe what you see."}
        requests = [[image, text]]
        if family != "deepseek":
            requests.append([image, video, text])
        try:
            for parts in requests:
                status, content_type, body = post(parts)
                assert status == 200 and content_type == "application/json", body
                result = json.loads(body)
                choice, = result["choices"]
                assert result["usage"]["completion_tokens"] == 3
                assert choice["message"]["content"].startswith(f"[{np.argmax(calls[-1])}]")
                status, content_type, body = post(parts, stream=True)
                assert status == 200 and content_type == "text/event-stream", body
                events = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
                assert events.pop() == "[DONE]"
                chunks = [json.loads(e)["choices"][0] for e in events]
                assert chunks[0]["delta"] == {"role": "assistant"}
                assert chunks[-1]["finish_reason"] == choice["finish_reason"]
                assert "".join(c["delta"].get("content", "") for c in chunks) == choice["message"]["content"]
                np.testing.assert_array_equal(calls[-2], calls[-1])
            bad_part = video if family == "deepseek" else {"type": "image_url", "image_url": {"url": "https://invalid/img.png"}}
            status, _, body = post([bad_part, text], stream=True)
            assert status == 400 and json.loads(body)["error"], body
            assert len(calls) == 2 * len(requests)
        finally:
            srv.stop()

    assert sys.modules["mlx"] is None and not any(k.startswith("mlx.") for k in sys.modules)
    assert "zord_engine.qwen4_runtime" not in sys.modules
    assert "zord_engine.deepseek_runtime" not in sys.modules
    assert 0 < get_process_rss_mb() < 250


@pytest.mark.parametrize("family", ["megazord", "qwen-exl3", "deepseek"])
def test_vision_http_json_and_sse_with_mlx_blocked(vk, tmp_path, family):
    from test_zord_v17_vulkan_resident_loaders import _bf16, _deepseek, _json, _qwen, _save

    _, cfg, weights = _vision_fixture(family, 128)
    # Exercise all supported vision formats, including exact BF16 bit decoding.
    tensors = {key: ("BF16", _bf16(value)) if i % 3 == 0 else
               ("F16", value.astype(np.float16)) if i % 3 == 1 else ("F32", value)
               for i, (key, value) in enumerate(weights.items())}
    if family == "deepseek":
        _deepseek(tmp_path / "text")
        tower = tmp_path / "tower"
        tower.mkdir()
        _json(tower / "config.json", {"vision_config": asdict(cfg), "image_token_id": _RS["image_token_id"]})
        _save(tower / "vision.safetensors", tensors)
    else:
        megazord = family == "megazord"
        _qwen(tmp_path, megazord=megazord, indexed=not megazord, ple=False)
        config_path = tmp_path / "config.json"
        _json(config_path, json.loads(config_path.read_text()) | _RS | {"vision_config": asdict(cfg)})
        if megazord:
            # A standalone Qwen tower may use relative tensor names.
            _save(tmp_path / "vision.safetensors", {k.removeprefix("model.visual."): v for k, v in tensors.items()})
        else:
            shard = "mixed-vision.safetensors"
            junk = {"mtp.ignored": ("F32", np.ones((17,), dtype=np.float32))}
            _save(tmp_path / shard, junk | tensors)
            index = tmp_path / "model.safetensors.index.json"
            data = json.loads(index.read_text())
            data["weight_map"].update(dict.fromkeys(junk | tensors, shard))
            _json(index, data)
    assert sum(p.stat().st_size for p in tmp_path.rglob("*.safetensors")) < 8 * 1024**2
    code = """
import runpy, sys
from pathlib import Path
sys.modules['mlx'] = sys.modules['mlx_lm'] = None
runpy.run_path(sys.argv[1])['_http_without_mlx'](Path(sys.argv[2]), sys.argv[3])
"""
    result = subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve()), str(tmp_path), family],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("family", ["qwen", "deepseek"])
def test_numpy_vision_reads_only_its_payload_ranges(tmp_path, monkeypatch, family):
    from test_zord_v17_vulkan_resident_loaders import _bf16, _json, _save
    from zord_engine.deepseek_vision import load_deepseek_vision_encoder
    from zord_engine.qwen4_vision import load_qwen4_vision_encoder

    cls, cfg, weights = _vision_fixture(family, 16)
    expected = {}
    tensors = {"irrelevant.text.weight": ("F32", np.zeros((128,), dtype=np.float32))}
    for i, (name, value) in enumerate(weights.items()):
        if i % 3 == 0:
            raw = _bf16(value)
            tensors[name] = "BF16", raw
            expected[name] = (raw.astype(np.uint32) << 16).view(np.float32)
        elif i % 3 == 1:
            raw = value.astype(np.float16)
            tensors[name] = "F16", raw
            expected[name] = raw.astype(np.float32)
        else:
            tensors[name] = "F32", value
            expected[name] = value
    shard = tmp_path / "mixed.safetensors"
    _save(shard, tensors)
    _json(tmp_path / "config.json", {"vision_config": asdict(cfg)})
    _json(tmp_path / "model.safetensors.index.json", {"weight_map": dict.fromkeys(tensors, shard.name)})
    with shard.open("rb", buffering=0) as f:
        start = 8 + int.from_bytes(f.read(8), "little")
    stop = start + tensors["irrelevant.text.weight"][1].nbytes
    open_path = Path.open

    class RangeGuard:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def seek(self, offset):
            assert offset >= stop
            return self.stream.seek(offset)

        def read(self, size):
            offset = self.stream.tell()
            assert size >= 0 and (offset + size <= start or offset >= stop)
            return self.stream.read(size)

    def guard(path, *args, **kwargs):
        stream = open_path(path, *args, **kwargs)
        if path == shard:
            assert kwargs.get("buffering") == 0
            return RangeGuard(stream)
        return stream

    monkeypatch.setattr(Path, "open", guard)
    deepseek = family == "deepseek"
    load = load_deepseek_vision_encoder if deepseek else load_qwen4_vision_encoder
    preprocess = preprocess_deepseek_image if deepseek else preprocess_image
    patches = preprocess(_image(), config=cfg)
    np.testing.assert_array_equal(load(tmp_path, backend="numpy")(*patches), cls(cfg, expected)(*patches))


def test_qwen_whole_video_mrope_and_chunked_decode(vk):
    from zord_engine import build_synthetic_vulkan_qwen4
    from zord_engine._vulkan_common import embedding

    cls, cfg, weights = _vision_fixture("qwen", 64)
    vision = cls(cfg, weights)
    with build_synthetic_vulkan_qwen4(backend=vk, num_experts=2, top_k=1,
                                     vision_encoder=vision, prefill_chunk_size=2) as rt:
        start, pad = rt.cfg.vision_start_token_id, rt.cfg.video_token_id
        pixels, grid = preprocess_video_frames([_image(i * 31) for i in range(3)], config=cfg)
        ids = np.asarray([9, start, *([pad] * 8)])
        pos, delta = compute_mrope_position_ids(ids, video_grid_thw=grid, vision_start_token_id=start,
            image_token_id=rt.cfg.image_token_id, video_token_id=pad, spatial_merge_size=2)
        np.testing.assert_array_equal(pos[:, 2:], np.array(np.indices((2, 2, 2))).reshape(3, -1) + 2)
        assert delta == -6
        a = rt.new_state()
        rt.prefill([5, 6], a)
        b = a.fork()
        embeds = embedding(rt.weights.embed_tokens, ids)
        embeds[ids == pad] = vision(pixels, grid)
        expect = rt.step(ids, b, position_ids=pos + 2, inputs_embeds=embeds)[0, -1]
        got = rt.prefill_multimodal(ids, a, pixel_values_videos=pixels, video_grid_thw=grid)
        assert a.seq_len == b.seq_len == 12 and a.rope_delta == b.rope_delta == delta
        assert a.token_history == b.token_history == [5, 6, *ids]
        np.testing.assert_allclose(got, expect, atol=1e-5, rtol=0)
        np.testing.assert_allclose(rt.decode_token(11, a), rt.decode_token(11, b), atol=1e-5, rtol=0)
        snapshot = a.fork()
        with pytest.raises(ValueError, match="placeholder count"):
            rt.prefill_multimodal(ids[:-1], a, pixel_values_videos=pixels, video_grid_thw=grid)
        assert a.seq_len == snapshot.seq_len and a.token_history == snapshot.token_history
        assert a.rope_delta == snapshot.rope_delta


@pytest.mark.parametrize("family", ["qwen-image", "qwen-video", "deepseek"])
def test_vision_metal_vulkan_greedy_parity(vk, tmp_path, family):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal device unavailable")
    from zord_engine.vulkan_runtime import VulkanDeepSeekRuntime, VulkanQwen4Runtime

    cls, cfg, weights = _vision_fixture(family, 64)
    native_vision = cls(cfg, weights, backend="vulkan", vulkan_backend=vk)
    with mx.stream(mx.gpu):
        metal_vision = cls(cfg, weights, backend="mlx")
        if family == "deepseek":
            from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4

            legacy = build_synthetic_deepseek_v4(tmp_path, moe_backend="dense", backend="metal", mla_quant=(None, None))
            legacy.cfg.image_token_id = 250
            convert = VulkanDeepSeekRuntime.from_deepseek_weights
            pixels, grid = preprocess_deepseek_image(_image(), config=cfg)
            media = {"pixel_values": pixels, "image_grid_thw": grid}
            count = cfg.image_token_count(*grid[0, 1:])
            ids = [3, *([250] * count), 4]
            np.testing.assert_allclose(native_vision.encode_image_blocks(pixels, grid),
                                       np.asarray(metal_vision.encode_image_blocks(pixels, grid)), atol=1e-5, rtol=0)
        else:
            from zord_engine.qwen4_runtime import build_synthetic_qwen4

            legacy = build_synthetic_qwen4(tmp_path, backend="metal", use_tiered_moe=False,
                                           use_hayate_ple=False, kv_hayate=None)
            legacy.cfg.vision_start_token_id, legacy.cfg.vision_end_token_id = 252, 253
            legacy.cfg.image_token_id, legacy.cfg.video_token_id = 250, 251
            convert = VulkanQwen4Runtime.from_qwen4_weights
            pixels, grid = preprocess_image(_image(), config=cfg)
            media = {"pixel_values": pixels, "image_grid_thw": grid}
            ids = [3, 252, *([250] * 4), 253]
            if family == "qwen-video":
                video, vgrid = preprocess_video_frames([_image(i * 37) for i in range(3)], config=cfg)
                media.update(pixel_values_videos=video, video_grid_thw=vgrid)
                ids += [5, 252, *([251] * 4), 253, 6, 252, *([251] * 4), 253]
                np.testing.assert_allclose(native_vision(video, vgrid), np.asarray(metal_vision(video, vgrid)),
                                           atol=1e-5, rtol=0)
            ids += [4]
            np.testing.assert_allclose(native_vision(pixels, grid), np.asarray(metal_vision(pixels, grid)),
                                       atol=1e-5, rtol=0)
        legacy.vision_encoder = metal_vision
        with closing(legacy), convert(legacy.weights, backend=vk, vision_encoder=native_vision,
                                      prefill_chunk_size=3) as native:
            a, b = legacy.new_state(), native.new_state()
            want, got = legacy.prefill_multimodal(ids, a, **media), native.prefill_multimodal(ids, b, **media)
            assert b.seq_len == a.seq_len == len(ids)
            if family != "deepseek":
                assert b.rope_delta == a.rope_delta < 0
                np.testing.assert_array_equal(native._axes[:6], [0, 1, 2, 0, 1, 2])
            for _ in range(3):
                np.testing.assert_allclose(got, want, atol=8e-5, rtol=0)
                token = int(np.argmax(want))
                assert int(np.argmax(got)) == token
                want, got = legacy.decode_token(token, a), native.decode_token(token, b)
