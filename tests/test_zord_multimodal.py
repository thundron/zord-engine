"""CPU-only Qwen4 multimodal tests; real checkpoint inspection stops at the headers."""

from __future__ import annotations

import base64
import io
import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "Qwen4-35B-A3B"
VISUAL_PREFIX = "model.visual."
IMAGE_PAD, VIDEO_PAD, VISION_START, VISION_END = 250, 251, 252, 253


@pytest.fixture(autouse=True)
def cpu():
    mx = pytest.importorskip("mlx.core")
    saved_device = mx.default_device()
    # In this MLX build device selection is process-wide; default streams are
    # per-thread. Keep CPU selected through the HTTP fixture's shutdown too.
    mx.set_default_device(mx.cpu)
    try:
        yield mx
    finally:
        mx.set_default_device(saved_device)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _header(path):
    # Read just the length prefix and the exact declared JSON header. Unbuffered
    # I/O prevents read-ahead into the payload, even for these tiny headers.
    with path.open("rb", buffering=0) as f:
        (size,) = struct.unpack("<Q", f.read(8))
        assert 0 < size < 2**20, f"Unexpected SafeTensors header length: {path} ({size})"
        return json.loads(f.read(size))


def test_vision_expected_shapes_match_all_checkpoint_headers():
    from zord_engine.qwen4_vision import Qwen4VisionConfig

    index = CHECKPOINT / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip("optional Qwen4 checkpoint index unavailable")
    visual_index = {name: shard for name, shard in _json(index)["weight_map"].items()
                    if name.startswith(VISUAL_PREFIX)}
    assert len(visual_index) == 333
    actual = {}
    for shard in sorted(set(visual_index.values())):
        path = CHECKPOINT / shard
        if not path.is_file():
            pytest.skip(f"optional Qwen4 checkpoint shard unavailable: {shard}")
        for name, entry in _header(path).items():
            if name.startswith(VISUAL_PREFIX):
                assert name not in actual
                assert visual_index[name] == shard
                actual[name] = tuple(entry["shape"])
    assert actual.keys() == visual_index.keys()
    config = Qwen4VisionConfig.from_model_dir(CHECKPOINT)
    assert config.expected_tensor_shapes() == actual


@pytest.mark.parametrize(
    ("hw", "minimum", "maximum", "grid"),
    [((70, 101), 1024, 16384, [1, 4, 6]),  # nearest multiple of 16 * 2
     ((32, 64), 8192, 16384, [1, 4, 8]),  # scale up, not just align
     ((64, 128), 1024, 2048, [1, 2, 4])],  # scale down, preserve 2:1
)
def test_image_smart_resize(hw, minimum, maximum, grid):
    from zord_engine.qwen4_vision import preprocess_image

    # Exercise RGB conversion as well as resize (the gray value survives both).
    image = Image.new("L", hw[::-1], 51)
    pixels, thw = preprocess_image(image, min_pixels=minimum, max_pixels=maximum)
    np.testing.assert_array_equal(thw, [grid])
    assert thw.dtype == np.int64
    assert pixels.shape == (np.prod(grid), 3 * 2 * 16**2)
    assert pixels.dtype == np.float32
    np.testing.assert_allclose(pixels, -0.6, atol=1e-7)


def test_smart_resize_honors_tight_alignable_bounds():
    from zord_engine.qwen4_vision import preprocess_image

    image = Image.new("RGB", (640, 16))
    _, grid = preprocess_image(image, min_pixels=2048, max_pixels=2048)
    np.testing.assert_array_equal(grid, [[1, 2, 4]])
    with pytest.raises(ValueError, match="aligned patch grid"):
        preprocess_image(image, min_pixels=900, max_pixels=1000)


def test_image_smart_resize_rejects_extreme_aspect_ratio():
    from zord_engine.qwen4_vision import preprocess_image

    with pytest.raises(ValueError):
        preprocess_image(Image.new("RGB", (6432, 32)), min_pixels=1, max_pixels=8192)


def _rgb(height, width, phase=0):
    y, x, c = np.indices((height, width, 3))
    return ((17 * y + 29 * x + 53 * c + phase) % 256).astype(np.uint8)


def _patch_oracle(frames, *, patch, merge):
    """Use explicit indexing, independently of reshape/permute patchification."""
    frames = list(frames)
    if len(frames) % 2:
        frames.append(frames[-1])
    h, w, channels = frames[0].shape
    rows = []
    for t in range(0, len(frames), 2):
        for block_y in range(0, h, patch * merge):
            for block_x in range(0, w, patch * merge):
                for y in range(block_y, block_y + patch * merge, patch):
                    for x in range(block_x, block_x + patch * merge, patch):
                        rows.append(np.concatenate([
                            frames[t + dt][y:y + patch, x:x + patch, channel].ravel()
                            for channel in range(channels) for dt in range(2)
                        ]))
    return np.asarray(rows, dtype=np.float32) / 127.5 - 1.0


def test_image_patch_layout_channels_temporal_duplicates_and_merge_order():
    from zord_engine.qwen4_vision import preprocess_image

    rgb = _rgb(64, 96)
    pixels, grid = preprocess_image(Image.fromarray(rgb), min_pixels=1, max_pixels=8192)
    np.testing.assert_array_equal(grid, [[1, 4, 6]])
    np.testing.assert_allclose(pixels, _patch_oracle([rgb], patch=16, merge=2), atol=2e-7)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_video_patch_layout_and_last_frame_padding(count):
    from zord_engine.qwen4_vision import preprocess_image, preprocess_video_frames

    frames = [_rgb(32, 64, phase=37 * t) for t in range(count)]
    bounds = dict(min_pixels=1, max_pixels=8192)
    pixels, grid = preprocess_video_frames([Image.fromarray(f) for f in frames], **bounds)
    np.testing.assert_array_equal(grid, [[(count + 1) // 2, 2, 4]])
    assert grid.dtype == np.int64
    assert pixels.dtype == np.float32
    np.testing.assert_allclose(pixels, _patch_oracle(frames, patch=16, merge=2), atol=2e-7)
    if count == 1:
        still, still_grid = preprocess_image(Image.fromarray(frames[0]), **bounds)
        np.testing.assert_array_equal(grid, still_grid)
        np.testing.assert_array_equal(pixels, still)


def test_video_resize_accounts_for_padded_frame_budget():
    from zord_engine.qwen4_vision import preprocess_video_frames

    frame = Image.new("RGB", (64, 64))
    # Two frames fit unscaled; three require four slots and must shrink to 32 x 32.
    bounds = dict(min_pixels=1, max_pixels=2 * 64**2)
    _, even = preprocess_video_frames([frame] * 2, **bounds)
    _, odd = preprocess_video_frames([frame] * 3, **bounds)
    np.testing.assert_array_equal(even, [[1, 4, 4]])
    np.testing.assert_array_equal(odd, [[2, 2, 2]])


def _make_vision(mx, *, out_hidden_size=64, patch_size=2):
    from zord_engine.qwen4_vision import Qwen4VisionConfig, Qwen4VisionEncoder

    config = Qwen4VisionConfig(
        depth=2, hidden_size=16, intermediate_size=24, num_heads=2,
        out_hidden_size=out_hidden_size, num_position_embeddings=16,
        in_channels=3, patch_size=patch_size, temporal_patch_size=2, spatial_merge_size=2,
    )
    rng = np.random.default_rng(9701)
    weights = {}
    for key, shape in config.expected_tensor_shapes().items():
        w = rng.normal(0.0, 0.13, shape).astype(np.float32)
        if key.endswith(("norm1.weight", "norm2.weight", "merger.norm.weight")):
            w += 1.0
        weights[key] = mx.array(w)
    return Qwen4VisionEncoder(config, weights, backend="mlx")


def _vision_inputs(config, *sizes):
    from zord_engine.qwen4_vision import preprocess_image

    return [preprocess_image(Image.fromarray(_rgb(h, w, i * 31)), config=config,
                             min_pixels=1, max_pixels=8192)
            for i, (h, w) in enumerate(sizes)]


def test_encoder_single_and_multi_image_are_independent(cpu):
    enc = _make_vision(cpu, out_hidden_size=12)
    first, second = _vision_inputs(enc.config, (8, 12), (4, 8))
    one = np.asarray(enc(*first))
    two = np.asarray(enc(*second))
    both = np.asarray(enc(np.concatenate([first[0], second[0]]),
                          np.concatenate([first[1], second[1]])))
    assert one.shape == (6, 12)
    assert two.shape == (2, 12)
    assert np.isfinite(both).all()
    assert np.max(np.ptp(one, axis=0)) > 1e-3  # spatial patches must not collapse to one value
    np.testing.assert_allclose(both, np.concatenate([one, two]), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("standalone", [False, True])
def test_vision_loader_can_serve_bf16_on_a_second_thread(cpu, tmp_path, standalone):
    from zord_engine.qwen4_loader import _maybe_load_vision
    from zord_engine.qwen4_vision import Qwen4VisionConfig

    cfg = Qwen4VisionConfig(depth=1, hidden_size=8, num_heads=2, intermediate_size=12,
                           out_hidden_size=16, patch_size=2, num_position_embeddings=4)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": asdict(cfg)}))
    rng = np.random.default_rng(42)
    weights = {k: cpu.array(rng.standard_normal(s), dtype=cpu.bfloat16)
               for k, s in cfg.expected_tensor_shapes().items()}
    filename = "vision.safetensors" if standalone else "mixed.safetensors"
    if not standalone:
        weights["lm_head.weight"] = cpu.zeros((4, 8), dtype=cpu.bfloat16)
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(weights, filename)})
        )
    cpu.save_safetensors(str(tmp_path / filename), weights)
    assert _maybe_load_vision(False, tmp_path) is None
    encoder = _maybe_load_vision(True, tmp_path)
    assert encoder is not None
    ((pixels, grid),) = _vision_inputs(cfg, (4, 4))
    with ThreadPoolExecutor(max_workers=1) as pool:
        values = pool.submit(lambda: np.asarray(encoder(pixels, grid).astype(cpu.float32))).result()
    assert values.shape == (1, 16)
    assert np.isfinite(values).all()
    assert np.ptp(values) > 0


def test_encoder_video_attention_does_not_cross_temporal_slices(cpu):
    from zord_engine.qwen4_vision import preprocess_video_frames

    enc = _make_vision(cpu, out_hidden_size=12)
    frames = [Image.fromarray(_rgb(8, 12, phase=40 * t)) for t in range(3)]
    replacement = Image.fromarray(255 - np.asarray(frames[-1]))
    kwargs = dict(config=enc.config, min_pixels=1, max_pixels=8192)
    video, grid = preprocess_video_frames(frames, **kwargs)
    changed, _ = preprocess_video_frames([*frames[:2], replacement], **kwargs)
    result = np.asarray(enc(video, grid))
    changed_result = np.asarray(enc(changed, grid))
    first_pair = np.asarray(enc(*preprocess_video_frames(frames[:2], **kwargs)))
    last_pair = np.asarray(enc(*preprocess_video_frames(frames[2:], **kwargs)))
    assert result.shape == (12, 12)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, np.concatenate([first_pair, last_pair]), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(result[:6], changed_result[:6], atol=2e-5, rtol=2e-5)
    assert np.max(np.abs(result[6:] - changed_result[6:])) > 1e-3


def test_real_text_config_loads_multimodal_ids_and_rope():
    from zord_engine.qwen4_loader import load_qwen4_config

    if not (CHECKPOINT / "config.json").is_file():
        pytest.skip("optional Qwen4 checkpoint config unavailable")
    config = load_qwen4_config(CHECKPOINT)
    assert (config.vision_start_token_id, config.vision_end_token_id,
            config.image_token_id, config.video_token_id) == (248053, 248054, 248056, 248057)
    assert config.to_dict()["rope_parameters"] == {
        "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25,
        "mrope_interleaved": True, "mrope_section": [11, 11, 10],
    }


def test_rope_same_axis_is_exact_with_offset(cpu):
    from zord_engine.qwen4_runtime import qwen4_rope_apply

    cfg = {
        "head_dim": 256, "rope_parameters": {
            "partial_rotary_factor": 0.25, "rope_theta": 10_000_000.0,
            "mrope_interleaved": True, "mrope_section": [11, 11, 10],
        },
    }
    rng = np.random.default_rng(9702)
    q = cpu.array(rng.standard_normal((1, 2, 5, 256)).astype(np.float32)).astype(cpu.bfloat16)
    k = q[:, :1] * 0.75
    offset = 123
    positions = np.tile(np.arange(offset, offset + 5, dtype=np.int64), (3, 1))
    ordinary = qwen4_rope_apply(q, k, cfg, offset=offset)
    multimodal = qwen4_rope_apply(q, k, cfg, position_ids=positions)
    for a, b in zip(ordinary, multimodal, strict=True):
        assert a.dtype == b.dtype == cpu.bfloat16
        np.testing.assert_array_equal(np.asarray(a.astype(cpu.float32)), np.asarray(b.astype(cpu.float32)))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_rope_each_axis_controls_its_interleaved_frequency_bands(cpu, axis):
    from zord_engine.qwen4_runtime import qwen4_rope_apply

    cfg = {"head_dim": 32, "rope_parameters": {"mrope_section": [3, 3, 2],
            "mrope_interleaved": True, "rope_theta": 256.0, "partial_rotary_factor": 0.5}}
    # Positions are identical on the other two axes. The partial RoPE tail is
    # deliberately nonzero and must be copied bit-for-bit for both q and k.
    q = np.random.default_rng(9703).standard_normal((1, 2, 3, 32)).astype(np.float32)
    k = -q[:, :1] * np.float32(0.75)
    positions = np.tile(np.arange(3, dtype=np.int64), (3, 1))
    positions[axis] += [1, 2, 3]
    owners = [0, 1, 2, 0, 1, 2, 0, 1]
    freq = 256.0 ** (-np.arange(8) / 8.0)
    angles = positions[owners].T * freq
    angles = np.concatenate([angles, angles], axis=-1)
    output = qwen4_rope_apply(cpu.array(q), cpu.array(k), cfg, position_ids=positions)
    ordinary = qwen4_rope_apply(cpu.array(q), cpu.array(k), cfg)
    rotated = np.tile(np.asarray(owners) == axis, 2)
    for source, dest, baseline in zip((q, k), output, ordinary, strict=True):
        a, b = np.split(source[..., :16], 2, axis=-1)
        swapped = np.concatenate([-b, a], axis=-1)
        expected = source[..., :16] * np.cos(angles) + swapped * np.sin(angles)
        dest, baseline = np.asarray(dest), np.asarray(baseline)
        np.testing.assert_allclose(dest[..., :16], expected, atol=3e-7, rtol=3e-7)
        np.testing.assert_array_equal(dest[..., 16:], source[..., 16:])
        np.testing.assert_array_equal(dest[..., :16][..., ~rotated], baseline[..., :16][..., ~rotated])
        assert np.max(np.abs(dest[..., :16][..., rotated] - baseline[..., :16][..., rotated])) > 1e-3


def _mrope(ids, **grids):
    from zord_engine.qwen4_runtime import compute_mrope_position_ids

    return compute_mrope_position_ids(
        ids, vision_start_token_id=VISION_START, image_token_id=IMAGE_PAD,
        video_token_id=VIDEO_PAD, spatial_merge_size=2, **grids,
    )


def _visual_run(token, count):
    return [VISION_START, *([token] * count), VISION_END]


def test_mrope_text_and_two_image_grids():
    pos, delta = _mrope([8, 9, 8, 7])
    np.testing.assert_array_equal(pos, np.tile(np.arange(4), (3, 1)))
    assert delta == 0

    ids = [10, *_visual_run(IMAGE_PAD, 6), 11, *_visual_run(IMAGE_PAD, 2), 12]
    pos, delta = _mrope(ids, image_grid_thw=[[1, 4, 6], [1, 2, 4]])
    expected = [
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 8, 8, 10, 11],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 8, 8, 10, 11],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ]
    np.testing.assert_array_equal(pos, expected)
    assert pos.dtype == np.int64
    assert delta == -3


def test_mrope_timestamp_separated_video_slices():
    ids = [19, *_visual_run(VIDEO_PAD, 4), 20, *_visual_run(VIDEO_PAD, 4), 21]
    pos, delta = _mrope(ids, video_grid_thw=[[2, 4, 4]])
    # Timestamp and delimiters are ordinary text positions. Each slice starts a
    # fresh T plane at that slice's base; H/W still describe its 2x2 merged grid.
    np.testing.assert_array_equal(pos, [
        [0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 7, 7, 7, 9, 10],
        [0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9, 10],
        [0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 7, 8, 9, 10],
    ])
    assert pos.dtype == np.int64
    assert delta == -4


def test_mrope_contiguous_video_run():
    ids = [19, *_visual_run(VIDEO_PAD, 8), 21]
    pos, delta = _mrope(ids, video_grid_thw=[[2, 4, 4]])
    np.testing.assert_array_equal(pos, [
        [0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5],
        [0, 1, 2, 2, 3, 3, 2, 2, 3, 3, 4, 5],
        [0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5],
    ])
    assert pos.dtype == np.int64
    assert delta == -6


@pytest.mark.parametrize(("ids", "grids"), [
    ([8, IMAGE_PAD], {"image_grid_thw": [[1, 2, 2]]}),
    (_visual_run(IMAGE_PAD, 1), {}),
    (_visual_run(IMAGE_PAD, 1), {"image_grid_thw": [[1, 3, 2]]}),
    (_visual_run(VIDEO_PAD, 4), {"video_grid_thw": [[2, 4, 4]]}),
    ([8], {"image_grid_thw": [[1, 2, 2]]}),
])
def test_mrope_rejects_malformed_media_alignment(ids, grids):
    with pytest.raises(ValueError):
        _mrope(ids, **grids)


@pytest.fixture
def runtime(cpu, tmp_path):
    from zord_engine.qwen4_runtime import build_synthetic_qwen4

    rt = build_synthetic_qwen4(tmp_path, use_tiered_moe=False, use_hayate_ple=False, kv_hayate=None)
    rt.cfg.vision_start_token_id = VISION_START
    rt.cfg.vision_end_token_id = VISION_END
    rt.cfg.image_token_id = IMAGE_PAD
    rt.cfg.video_token_id = VIDEO_PAD
    rt.vision_encoder = _make_vision(cpu, out_hidden_size=rt.cfg.hidden_size)
    try:
        yield rt
    finally:
        rt.close()


def test_qsa_axes_equal_text_at_nonzero_cache_offset(runtime):
    regular, explicit = runtime.new_state(), runtime.new_state()
    runtime.prefill([5, 6, 9], regular)
    runtime.prefill([5, 6, 9], explicit)
    ids = np.array([4, 11, 18, 19], dtype=np.int64)
    positions = np.tile(np.arange(3, 7, dtype=np.int64), (3, 1))
    ordinary = runtime.step(ids, regular)
    with_positions = runtime.step(ids, explicit, position_ids=positions)
    np.testing.assert_array_equal(np.asarray(ordinary), np.asarray(with_positions))
    assert explicit.rope_delta == regular.rope_delta == 0


def _assert_logits(logits, runtime):
    assert logits.shape == (runtime.vocab_size,)
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()
    assert np.ptp(logits) > 1e-3


@pytest.mark.parametrize(("split_video", "expected_delta"), [(True, -6), (False, -8)])
def test_hybrid_multimodal_prefill_and_decode_match_one_shot(runtime, split_video, expected_delta):
    from zord_engine.qwen4_vision import preprocess_video_frames

    config = runtime.vision_encoder.config
    ((pixels, image_grid),) = _vision_inputs(config, (8, 8))
    frames = [Image.fromarray(_rgb(8, 8, phase=t * 41)) for t in range(3)]
    video, video_grid = preprocess_video_frames(frames, config=config, min_pixels=1, max_pixels=8192)
    media = dict(pixel_values=pixels, image_grid_thw=image_grid,
                 pixel_values_videos=video, video_grid_thw=video_grid)
    video_ids = ([*_visual_run(VIDEO_PAD, 4), 13, *_visual_run(VIDEO_PAD, 4)] if split_video
                 else _visual_run(VIDEO_PAD, 8))
    image_part = [7, *_visual_run(IMAGE_PAD, 4), 11]
    ids = [*image_part, *video_ids, 17]
    prompt, next_id = [5, 6, *ids], 23

    state = runtime.new_state()
    # Nonzero starting KV length also exercises the explicit causal mask.
    runtime.prefill(prompt[:2], state)
    logits = runtime.prefill_multimodal(ids, state, **media)
    _assert_logits(logits, runtime)
    assert state.seq_len == len(prompt)
    assert state.rope_delta == expected_delta
    assert state.token_history == prompt
    assert set(state.ple_conv_states) == {1}
    assert set(state.gdn_conv_states) == {0}
    assert state.gdn_recurrent_states[0] is not None
    assert set(state.kv_caches) == {1}
    assert state.kv_caches[1].seq_len == len(prompt)

    text_logits = runtime.prefill(prompt, runtime.new_state())
    assert np.max(np.abs(text_logits - logits)) > 1e-3
    clone = state.clone()
    assert clone.rope_delta == expected_delta
    decoded = runtime.decode_token(next_id, state)
    _assert_logits(decoded, runtime)
    one_shot = runtime.new_state()
    expected = runtime.prefill_multimodal([*prompt, next_id], one_shot, **media)
    np.testing.assert_allclose(decoded, expected, atol=6e-5, rtol=6e-5)
    assert state.seq_len == state.kv_caches[1].seq_len == len(prompt) + 1
    assert state.rope_delta == expected_delta == one_shot.rope_delta
    assert state.token_history == [*prompt, next_id]
    assert clone.seq_len == clone.kv_caches[1].seq_len == len(prompt)
    second_decode = runtime.decode_token(29, state)
    expected_second = runtime.prefill_multimodal([*prompt, next_id, 29], runtime.new_state(), **media)
    np.testing.assert_allclose(second_decode, expected_second, atol=6e-5, rtol=6e-5)
    assert state.rope_delta == expected_delta

    # Split the same mixed prompt at a media boundary, so the video prefill
    # starts with an already nonzero delta from the image run.
    batched = runtime.new_state()
    runtime.prefill_multimodal([5, 6, *image_part], batched, pixel_values=pixels, image_grid_thw=image_grid)
    assert batched.rope_delta == -2
    second = runtime.prefill_multimodal([*video_ids, 17, next_id], batched,
                                       pixel_values_videos=video, video_grid_thw=video_grid)
    np.testing.assert_allclose(second, expected, atol=6e-5, rtol=6e-5)
    assert batched.rope_delta == expected_delta


@pytest.mark.parametrize("bad", ["placeholder_count", "pixel_count", "encoder_width"])
def test_invalid_prefill_preserves_live_state(runtime, cpu, bad):
    config = runtime.vision_encoder.config
    ((pixels, grid),) = _vision_inputs(config, (8, 8))
    state = runtime.new_state()
    ids = _visual_run(IMAGE_PAD, 4)
    runtime.prefill_multimodal(ids, state, pixel_values=pixels, image_grid_thw=grid)
    preserved = state.clone()
    if bad == "placeholder_count":
        ids = _visual_run(IMAGE_PAD, 3)
    elif bad == "pixel_count":
        pixels = pixels[:-1]
    else:
        runtime.vision_encoder = _make_vision(cpu, out_hidden_size=12)
    with pytest.raises(ValueError):
        runtime.prefill_multimodal(ids, state, pixel_values=pixels, image_grid_thw=grid)
    assert state.seq_len == preserved.seq_len
    assert state.rope_delta == preserved.rope_delta == -2
    assert state.token_history == preserved.token_history
    assert state.kv_caches[1].seq_len == preserved.kv_caches[1].seq_len
    assert state.last_hidden is preserved.last_hidden
    # Decode both snapshots to prove cache contents and recurrent states are intact.
    np.testing.assert_array_equal(runtime.decode_token(23, state), runtime.decode_token(23, preserved))


def _png_data_url(pixels):
    with io.BytesIO() as data:
        Image.fromarray(pixels).save(data, format="PNG")
        return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


@pytest.fixture
def chat(runtime, cpu, monkeypatch):
    from zord_engine.server import create_server

    # Use the checkpoint patch size so default preprocessing budgets don't turn
    # the tiny fixture into thousands of tokens when handling a small image.
    runtime.vision_encoder = _make_vision(cpu, out_hidden_size=runtime.cfg.hidden_size, patch_size=16)
    observed = []
    prefill = runtime.prefill_multimodal
    main_thread = threading.get_ident()

    def record(ids, state, **vision):
        assert threading.get_ident() != main_thread
        assert cpu.default_device() == cpu.cpu
        assert cpu.default_stream(cpu.cpu).device == cpu.cpu
        call = {"ids": ids.tolist(), "media": vision}
        observed.append(call)
        logits = prefill(ids, state, **vision)
        call.update(seq_len=state.seq_len, delta=state.rope_delta)
        return logits

    monkeypatch.setattr(runtime, "prefill_multimodal", record)
    server = create_server(runtime, port=0)
    host, port = server.start_background()

    def post(parts, *, stream=False):
        data = json.dumps({"messages": [{"role": "user", "content": parts}],
                           "max_tokens": 2, "stream": stream})
        conn = HTTPConnection(host, port, timeout=10)
        try:
            conn.request("POST", "/v1/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            conn.close()

    try:
        yield post, observed, server.tokenizer
    finally:
        server.stop()


def test_http_chat_base64_image(chat):
    post, observed, _ = chat
    status, content_type, body = post([
        {"type": "text", "text": "Describe: "},
        {"type": "image_url", "image_url": {"url": _png_data_url(_rgb(64, 64))}},
    ])
    assert status == 200, body
    assert content_type == "application/json"
    result = json.loads(body)
    assert result["object"] == "chat.completion"
    assert result["choices"][0]["message"]["role"] == "assistant"
    assert result["choices"][0]["message"]["content"]
    (call,) = observed
    ids, media = call["ids"], call["media"]
    assert media.keys() == {"pixel_values", "image_grid_thw"}
    [(t, h, w)] = media["image_grid_thw"]
    assert (t, h, w) == (1, 16, 16)  # 65536 default minimum => 256 x 256
    pads = (h // 2) * (w // 2)
    first = ids.index(VISION_START)
    assert ids[first:first + pads + 2] == _visual_run(IMAGE_PAD, pads)
    assert ids.count(IMAGE_PAD) == pads
    assert call["seq_len"] == len(ids) == result["usage"]["prompt_tokens"]
    assert call["delta"] == 8 - pads
    assert media["pixel_values"].shape == (t * h * w, 3 * 2 * 16**2)
    assert media["pixel_values"].dtype == np.float32
    assert result["usage"]["total_tokens"] == len(ids) + result["usage"]["completion_tokens"]


@pytest.mark.parametrize("source_kind", ["data_url", "raw_and_path"])
def test_http_chat_video_frame_list_streams_timestamped_runs(chat, tmp_path, source_kind):
    post, observed, tokenizer = chat
    frames = [_rgb(64, 64, phase=t * 23) for t in range(3)]
    sources = [_png_data_url(f) for f in frames]
    if source_kind == "raw_and_path":
        path = tmp_path / "frame.png"
        Image.fromarray(frames[1]).save(path)
        sources = [sources[0].partition(",")[2], {"path": str(path)}, sources[2]]
    status, content_type, body = post([
        {"type": "video_url", "video_url": {"frames": sources, "fps": 4}},
        {"type": "text", "text": "What changed?"},
    ], stream=True)
    assert status == 200, body
    assert content_type == "text/event-stream"
    events = [line.removeprefix("data: ") for line in body.decode().splitlines() if line.startswith("data: ")]
    assert events.pop() == "[DONE]"
    chunks = [json.loads(e)["choices"][0] for e in events]
    assert chunks[0]["delta"] == {"role": "assistant"}
    assert any(chunk["delta"].get("content") for chunk in chunks[1:-1])
    assert chunks[-1]["finish_reason"] in {"stop", "length"}
    (call,) = observed
    ids, media = call["ids"], call["media"]
    assert media.keys() == {"pixel_values_videos", "video_grid_thw"}
    np.testing.assert_array_equal(media["video_grid_thw"], [[2, 4, 4]])
    np.testing.assert_allclose(
        media["pixel_values_videos"], _patch_oracle(frames, patch=16, merge=2), atol=2e-7,
    )
    starts = [i for i in range(len(ids) - 1) if ids[i:i + 2] == [VISION_START, VIDEO_PAD]]
    assert len(starts) == 2
    for start, timestamp in zip(starts, ("<0.1 seconds>", "<0.5 seconds>"), strict=True):
        assert ids[start:start + 6] == _visual_run(VIDEO_PAD, 4)
        time_ids = tokenizer.encode(timestamp)
        assert ids[start - len(time_ids):start] == time_ids
    assert ids.count(VIDEO_PAD) == 8
    assert call["seq_len"] == len(ids)
    assert call["delta"] == -4


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,NotAnImage"}},
    {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}},
    {"type": "video_url", "video_url": {"frames": []}},
])
def test_http_chat_rejects_bad_media_without_prefill(chat, part):
    post, observed, _ = chat
    status, _, body = post([part])
    assert status == 400, body
    assert json.loads(body)["error"]
    assert observed == []


def test_http_chat_can_use_model_specific_adapter():
    from zord_engine.server import ChatMedia, create_server

    class OtherRuntime:
        model_name, vocab_size, eos_token_id = "other", 256, 0

        def new_state(self):
            return {}

        def prefill_multimodal(self, ids, state, *, custom_pixels):
            np.testing.assert_array_equal(ids, [91, 23])
            assert state == {} and custom_pixels == "prepared"
            logits = np.zeros(self.vocab_size, dtype=np.float32)
            logits[self.eos_token_id] = 1
            return logits

    runtime = OtherRuntime()
    source = _png_data_url(_rgb(4, 4))

    def adapter(rt, tokenizer, messages, media, thinking):
        assert rt is runtime and not thinking
        assert messages[0]["content"] == [{"type": "image"}]
        assert media == [ChatMedia("image", (source,))]
        return [91, 23], {"custom_pixels": "prepared"}

    server = create_server(runtime, port=0, multimodal_adapter=adapter, allow_local_media=False)
    host, port = server.start_background()
    conn = HTTPConnection(host, port, timeout=10)
    try:
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": source}}]}]
        conn.request("POST", "/v1/chat/completions", body=json.dumps({"messages": messages}))
        response = conn.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["choices"][0]["finish_reason"] == "stop"
    finally:
        conn.close()
        server.stop()
