"""Tiny v1.4 integration fixtures; no model checkpoint or heavy GPU work."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from zord_engine import VulkanBackend


def _close(a, b, limit):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert err < limit, f"max absolute error {err:.8g} >= {limit:.8g}"


@pytest.fixture
def mx():
    return pytest.importorskip("mlx.core")


def _runtime(kind, path, **kwargs):
    from zord_engine import build_synthetic_deepseek_v4, build_synthetic_qwen4

    if kind == "qwen":
        return build_synthetic_qwen4(path, use_tiered_moe=False, kv_hayate=None, **kwargs)
    return build_synthetic_deepseek_v4(path, moe_backend="dense", mla_quant=(None, None), **kwargs)


def _continue(rt, state, logits, steps):
    for _ in range(steps):
        token = int(np.argmax(logits))
        yield token, logits
        logits = rt.decode_token(token, state)


def _qwen_media(rt, mx):
    from PIL import Image
    from test_zord_multimodal import (IMAGE_PAD, VIDEO_PAD, VISION_END, VISION_START, _make_vision,
                                       _rgb, _vision_inputs, _visual_run)
    from zord_engine.qwen4_vision import preprocess_video_frames

    rt.cfg.vision_start_token_id, rt.cfg.vision_end_token_id = VISION_START, VISION_END
    rt.cfg.image_token_id, rt.cfg.video_token_id = IMAGE_PAD, VIDEO_PAD
    rt.vision_encoder = _make_vision(mx, out_hidden_size=rt.cfg.hidden_size)
    cfg = rt.vision_encoder.config
    ((pixels, image_grid),) = _vision_inputs(cfg, (8, 8))
    frames = [Image.fromarray(_rgb(8, 8, phase=i * 41)) for i in range(3)]
    video, video_grid = preprocess_video_frames(frames, config=cfg, min_pixels=1, max_pixels=8192)
    ids = [7, *_visual_run(IMAGE_PAD, 4), 11, *_visual_run(VIDEO_PAD, 8), 17]
    return ids, dict(pixel_values=pixels, image_grid_thw=image_grid,
                     pixel_values_videos=video, video_grid_thw=video_grid)


@pytest.mark.parametrize("kind,vision", [("qwen", False), ("qwen", True), ("deepseek", False)])
def test_chunked_prefill_keeps_state_and_only_projects_last_token(tmp_path, monkeypatch, mx, kind, vision):
    with mx.stream(mx.cpu):
        rt = _runtime(kind, tmp_path)
        try:
            ids, media = _qwen_media(rt, mx) if vision else (list(range(11, 30)), {})
            assert len(ids) == 19
            fn = rt.prefill_multimodal if vision else rt.prefill
            one, chunked = rt.new_state(), rt.new_state()
            # Include a live prefix to test right-aligned causal masking.
            for st in (one, chunked):
                rt.prefill([5, 6], st)
            before = fn(ids, one, **media)
            rt.prefill_chunk_size = 5
            original = rt.weights.lm_head
            head_rows = []
            steps = []

            def head(x):
                head_rows.append(x.shape[-2])
                return x @ original.T

            original_step = rt.step

            def step(chunk, state, **kw):
                steps.append(len(chunk))
                return original_step(chunk, state, **kw)

            with monkeypatch.context() as patch:
                patch.setattr(rt.weights, "lm_head", head)
                patch.setattr(rt, "step", step)
                after = fn(ids, chunked, **media)
            assert steps == [5, 5, 5, 4]
            assert head_rows == [1]
            assert one.token_history == chunked.token_history == [5, 6, *ids]
            if kind == "qwen":
                assert one.rope_delta == chunked.rope_delta
            elif kind == "deepseek":
                _close(one.dspark_features, chunked.dspark_features, 5e-4)
            for (a, x), (b, y) in zip(_continue(rt, one, before, 5), _continue(rt, chunked, after, 5)):
                assert a == b
                _close(x, y, 5e-4)
        finally:
            rt.close()


def test_chunked_deepseek_image_prefill(tmp_path, mx):
    from test_zord_v13_batched_spec_and_deepseek import IMAGE_SPAN, IMAGE_TOKEN, _attach_deepseek_vision, _media

    ids = [8, 24, *([IMAGE_TOKEN] * IMAGE_SPAN), *range(19, 26)]
    assert len(ids) == 19
    with mx.stream(mx.cpu):
        rt = _runtime("deepseek", tmp_path)
        try:
            _attach_deepseek_vision(rt)
            one = rt.new_state()
            media = _media(rt)
            before = rt.prefill_multimodal(ids, one, **media)
            rt.prefill_chunk_size = 5
            chunked = rt.new_state()
            after = rt.prefill_multimodal(ids, chunked, **media)
            for (a, x), (b, y) in zip(_continue(rt, one, before, 4), _continue(rt, chunked, after, 4)):
                assert a == b
                _close(x, y, 5e-4)
        finally:
            rt.close()


@pytest.mark.parametrize("kind", ["qwen", "deepseek"])
def test_chunked_legacy_hayate_reads_attention_tiles(tmp_path, monkeypatch, mx, kind):
    from zord_engine import build_synthetic_deepseek_v4, build_synthetic_qwen4, kv_cache

    monkeypatch.setattr(kv_cache, "PAGE_SIZE", 8)
    with mx.stream(mx.cpu):
        rt = (build_synthetic_qwen4(tmp_path, use_tiered_moe=False) if kind == "qwen" else
              build_synthetic_deepseek_v4(tmp_path, moe_backend="dense"))
        try:
            ids = list(range(19))
            one = rt.new_state()
            before = rt.prefill(ids, one)
            rt.prefill_chunk_size = 5
            chunked = rt.new_state()
            after = rt.prefill(ids, chunked)
            for (a, x), (b, y) in zip(_continue(rt, one, before, 3), _continue(rt, chunked, after, 3)):
                assert a == b
                _close(x, y, 5e-4)
        finally:
            rt.close()


@pytest.mark.parametrize("bits,min_ratio", [(8, 1.8), (4, 3.0)])
def test_native_kv_payload_and_page_rollback(mx, bits, min_ratio):
    from zord_engine.deepseek_runtime import MLAKVCache
    from zord_engine.kv_cache import PAGE_SIZE, PagedKVCache

    # 531 rows hit one complete page and an unaligned tail, which exercises
    # both the native packed matmul and the bounded partial-page fallback.
    rng = np.random.default_rng(116)
    device = mx.gpu if mx.metal.is_available() else mx.cpu
    with mx.stream(device):
        def arr(shape, dtype=mx.bfloat16):
            return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(dtype)

        n = PAGE_SIZE + 19
        k, v = arr((1, 2, n, 128)), arr((1, 2, n, 128))
        q = arr((1, 4, 7, 128), mx.float32)
        qsa = PagedKVCache(bits)
        qsa.append(k, v)
        mla = MLAKVCache(kv_bits=bits)
        mla.append(arr((1, n, 256)), arr((1, 1, n, 128)))
        for cache, columns in ((qsa, 4 * 128), (mla, 256 + 128)):
            assert cache.memory_bytes() == n * columns * bits // 8 + n * (columns // 64) * 4
            assert cache.bf16_equivalent_bytes() == 2 * n * columns
            assert cache.bf16_equivalent_bytes() / cache.memory_bytes() >= min_ratio
            old = cache.clone()
            baseline = old.get_kv(mx.float32)
            cache.truncate(PAGE_SIZE - 3)
            replacement = tuple(mx.full((*a.shape[:-2], 7, a.shape[-1]), 3, dtype=mx.bfloat16)
                                for a in baseline)
            cache.append(*replacement)
            assert cache.seq_len == PAGE_SIZE + 4
            for active, was, saved in zip(cache.get_kv(mx.float32), baseline, old.get_kv(mx.float32)):
                np.testing.assert_array_equal(was, saved)
                np.testing.assert_array_equal(active[..., :PAGE_SIZE - 3, :], was[..., :PAGE_SIZE - 3, :])
                np.testing.assert_allclose(active[..., -7:, :], 3, atol=1e-2, rtol=0)
        qsa.append(k[..., PAGE_SIZE + 4:, :], v[..., PAGE_SIZE + 4:, :])
        kd, vd = qsa.get_kv(mx.float32)
        scale = 128 ** -0.5
        expected = mx.fast.scaled_dot_product_attention(q, kd, vd, scale=scale, mask="causal")
        _close(qsa.attention(q, scale=scale), expected, 5e-5)


@pytest.mark.parametrize("bits,atol", [(8, 0.008), (4, 0.05)])
@pytest.mark.parametrize("kind", ["qwen", "deepseek"])
def test_native_kv_runtime_logits_and_batched_speculative_rejection(tmp_path, mx, bits, atol, kind):
    from test_zord_v13_batched_spec_and_deepseek import PROMPT, _ScriptedDrafter
    from zord_engine import SpeculativeDecoder

    device = mx.gpu if mx.metal.is_available() else mx.cpu
    with mx.stream(device):
        dense = _runtime(kind, tmp_path / "dense", kv_bits=16)
        quant = _runtime(kind, tmp_path / "quant", kv_bits=bits, prefill_chunk_size=5)
        try:
            dense.cfg.eos_token_id = quant.cfg.eos_token_id = -1
            exact = dense.new_state()
            reference = quant.new_state()
            before = dense.prefill(PROMPT, exact)
            after = quant.prefill(PROMPT, reference)
            _close(before, after, atol)
            assert before.argmax() == after.argmax()
            caches = reference.kv_caches if kind == "qwen" else reference.mla_caches
            metrics = quant.get_metrics()["kv_cache"]
            assert metrics["compressed_bytes"] == sum(c.memory_bytes() for c in caches.values())
            assert metrics["bf16_equivalent_bytes"] == sum(c.bf16_equivalent_bytes() for c in caches.values())
            serial = [(token, logits) for token, logits in _continue(quant, reference.clone(), after, 9)]
            trace = [token for token, _ in serial]
            drafter = _ScriptedDrafter(trace, wrong_at=2, vocab_size=quant.vocab_size)
            spec = SpeculativeDecoder(quant, drafter, num_speculative_tokens=4, adaptive_k=False)
            gen = spec.generate(PROMPT, max_new_tokens=len(trace))
            try:
                assert [next(gen) for _ in range(4)] == trace[:4]
            finally:
                gen.close()
            assert spec.stats.accepted == 2
            assert spec.stats.target_forward_calls == 1
            assert spec.stats.target_tokens_committed == 3
            assert spec.stats.target_tokens_processed == 5

            # Compare future logits, not just emitted IDs, after reusing rejected slots.
            rolled_back = reference.clone()
            with quant.speculative_checkpoint(rolled_back) as trim:
                quant.step([*trace[:3], (trace[3] + 1) % quant.vocab_size, 7], rolled_back)
                trim(3)
            assert rolled_back.token_history == [*PROMPT, *trace[:3]]
            with pytest.raises(RuntimeError, match="test abort"):
                with quant.speculative_checkpoint(rolled_back) as trim:
                    quant.step([5, 6, 7], rolled_back)
                    trim(1)
                    raise RuntimeError("test abort")
            assert rolled_back.token_history == [*PROMPT, *trace[:3]]
            for i, token in enumerate(trace[3:-1], 4):
                _close(quant.decode_token(token, rolled_back), serial[i][1], 5e-4)
        finally:
            quant.close()
            dense.close()


@pytest.fixture
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


def test_live_vulkan_rmsnorm(vk):
    rng = np.random.default_rng(74)
    x = rng.standard_normal((3, 257), dtype=np.float32)
    w = rng.standard_normal((257,), dtype=np.float32)
    for add_one in (False, True):
        ref = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-5) * (w + add_one)
        _close(vk.rmsnorm(x, w, eps=1e-5, add_one=add_one), ref, 2e-4)


def test_live_vulkan_rope_and_interleaved_mrope(vk):
    rng = np.random.default_rng(75)
    x = rng.standard_normal((3, 13, 71), dtype=np.float32)
    half = 24
    inv = (1.0 / (10000.0 ** (np.arange(half) / half))).astype(np.float32)
    pos = np.stack((np.arange(13) + 9, np.arange(13) // 2, np.arange(13)[::-1]))
    phase = pos[:, :, None].astype(np.float32) * inv
    # The smaller H/W sections leave the last rotary channels on T.
    axes = np.zeros(half, dtype=np.intp)
    axes[1:12:3], axes[2:15:3] = 1, 2
    for tables, ref_phase, kwargs in ((phase[0], phase[0], {}),
                                       (phase, phase[axes, :, np.arange(half)].T, {"axis_map": axes})):
        got = vk.rope_mrope(x, tables, half * 2, **kwargs)
        lo, hi = x[..., :half], x[..., half:2 * half]
        ref = np.concatenate((lo * np.cos(ref_phase) - hi * np.sin(ref_phase),
                              hi * np.cos(ref_phase) + lo * np.sin(ref_phase), x[..., 2 * half:]), axis=-1)
        _close(got, ref, 2e-4)
        np.testing.assert_array_equal(got[..., 2 * half:], x[..., 2 * half:])


@pytest.mark.parametrize("seq", [1, 155])
def test_live_vulkan_sdpa_decode(vk, seq):
    rng = np.random.default_rng(76)
    q = 15 * rng.standard_normal((2, 6, 65), dtype=np.float32)
    k = rng.standard_normal((2, 2, seq, 65), dtype=np.float32)
    v = rng.standard_normal((2, 2, seq, 67), dtype=np.float32)
    scale = 65 ** -0.5
    scores = np.einsum("bhd,bhsd->bhs", q.astype(np.float64), k.repeat(3, axis=1).astype(np.float64)) * scale
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    ref = np.einsum("bhs,bhsv->bhv", probs / probs.sum(axis=-1, keepdims=True), v.repeat(3, axis=1))
    _close(vk.sdpa_decode(q, k, v, scale), ref, 2e-4)
    _close(vk.sdpa_decode(q[0], k[0], v[0]), ref[0], 2e-4)


def test_new_vulkan_bridge_rejects_invalid_shapes_before_dispatch(tmp_path):
    vk = VulkanBackend(library_path=tmp_path / "absent")
    with pytest.raises(ValueError, match="one weight"):
        vk.rmsnorm(np.ones((2, 8)), np.ones(7))
    with pytest.raises(ValueError, match="rot_dim"):
        vk.rope_mrope(np.ones((2, 4, 8)), np.ones((4, 3)), 7)
    with pytest.raises(ValueError, match="axis_map"):
        vk.rope_mrope(np.ones((2, 4, 8)), np.ones((3, 4, 3)), 6, axis_map=[0, 1, 3])
    with pytest.raises(ValueError, match="head ratio"):
        vk.sdpa_decode(np.ones((3, 8)), np.ones((2, 4, 8)), np.ones((2, 4, 8)))


def test_native_cli_version_and_info():
    for flag, required in (("--version", ("1.20.0",)),
                           ("info", ("1.20.0", "Metal:", "Vulkan:", "Zig-IO:", "Qwen4", "DeepSeek"))):
        res = subprocess.run([sys.executable, "-m", "zord_engine.cli", flag], check=True,
                             capture_output=True, text=True, timeout=20)
        assert all(text in res.stdout for text in required)


def test_quantize_cli_writes_standalone_matrix_archive(tmp_path, monkeypatch):
    from zord_engine import cli, exl3_quantizer

    weights = np.eye(128, dtype=np.float32)
    source, output = tmp_path / "input.npy", tmp_path / "layer.npz"
    np.save(source, weights)

    def quantize(w, bits, *, H, seed, backend):
        np.testing.assert_array_equal(w, weights)
        assert (bits, H, seed, backend) == (2.5, None, 42, "vulkan")
        return {"trellis": np.zeros((8, 8, 40), dtype=np.int16), "sqnr_db": 12.5}

    monkeypatch.setattr(exl3_quantizer, "quantize_matrix_exl3", quantize)
    cli.main(["quantize", "--input", str(source), "--output", str(output), "--backend", "vulkan"])
    with np.load(output, allow_pickle=False) as archive:
        assert archive["trellis"].shape == (8, 8, 40)
        assert archive["sqnr_db"].item() == 12.5


@pytest.mark.parametrize("name", ["serve", "bench"])
def test_context_cli_arguments(name, mx):
    from zord_engine.bench import build_bench_parser
    from zord_engine.server import build_arg_parser

    parser = (build_arg_parser if name == "serve" else build_bench_parser)()
    valid = parser.parse_args(["--synthetic", "--prefill-chunk", "5", "--kv-bits", "4"])
    assert valid.prefill_chunk == 5 and valid.kv_bits == 4
    for bad in (["--prefill-chunk", "0"], ["--kv-bits", "3"], ["--kv-bits", "8", "--kv-hayate", "none"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad)
        assert exc.value.code == 2
