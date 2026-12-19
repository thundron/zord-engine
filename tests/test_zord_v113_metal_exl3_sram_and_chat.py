"""Tiny live v1.13 probes; no real checkpoint payloads or GPU benchmarks."""
from __future__ import annotations

from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from zord_engine import VulkanBackend


def _run(script, *args, stdin=None, required=True):
    p = subprocess.run([sys.executable, *script, *map(str, args)], input=stdin, capture_output=True,
                       text=True, timeout=90)
    if p.returncode == 77 and not required:
        pytest.skip(p.stdout.strip() or "Optional GPU backend unavailable")
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def _isolated(probe, *args, require=False):
    script = "import runpy,sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])"
    return _run(["-c", script, str(Path(__file__)), probe], *args, required=require)


def _metal():
    try:
        import mlx.core as mx
        from exl3_mlx.linear import EXL3Linear
    except (ImportError, OSError):
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        raise SystemExit(77)
    mx.set_default_device(mx.gpu)
    return mx, EXL3Linear


def _check_rss():
    from zord_engine._vulkan_common import get_process_rss_mb

    assert get_process_rss_mb() < 250


def _live_metal_experts():
    mx, upstream = _metal()
    from zord_engine.deepseek_loader import EXL3LinearAdapter, EXL3MoEBank
    from zord_engine.metal_kernels import fused_moe_in_sram_exl3_metal, fused_swiglu_metal, fused_swiglu_pair_metal

    rng = np.random.default_rng(116)

    def linear(k, n, rate, *, extras=True):
        # Independent signs include non-unit scales; pass signed and unsigned
        # int16 storage to cover both checkpoint spellings.
        t = rng.integers(0, 65536, (k // 16, n // 16, int(16 * rate)), dtype=np.uint16)
        u, v = (rng.choice([-1, 1], m).astype(np.float16) for m in (k, n))
        s = mx.array(rng.uniform(.09, .12, n).astype(np.float32)) if extras else None
        b = mx.array(rng.uniform(-.02, .02, n).astype(np.float16)) if extras else None
        return EXL3LinearAdapter(mx.array(t if extras else t.view(np.int16)), mx.array(u), mx.array(v),
                                 out_scales=s, bias=b)

    def reference(p, x):
        impl = upstream(p.trellis, p.suh, p.svh, codebook="mul1")
        y = impl(x) if p.out_scales is None else (impl(x.astype(mx.float32)) * p.out_scales).astype(x.dtype)
        return y if p.bias is None else y + p.bias.astype(x.dtype)

    x = mx.array(rng.normal(0, .08, (1, 128)).astype(np.float32))
    router = mx.array(-0.7)
    original = EXL3LinearAdapter.__call__

    def no_unfused(*args):
        pytest.fail("Eligible expert used the unfused path")

    # Verify all 9 rates, varying gate and down independently. I=384 covers
    # an odd number of Had128 blocks, and ensures early-exit/barrier correctness.
    rates = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EXL3LinearAdapter, "__call__", no_unfused)
        for rate, down_rate in zip(rates, reversed(rates)):
            gu, dn = linear(128, 768, rate), linear(384, 384, down_rate, extras=False)
            result = fused_moe_in_sram_exl3_metal(x, gu, dn, router_weight=router)
            expected = reference(dn, fused_swiglu_metal(reference(gu, x))) * router
            assert float(mx.max(mx.abs(result - expected)).item()) < 5e-4, (rate, down_rate)

        gate, up, dn = linear(128, 128, 1.5), linear(128, 128, 2.5), linear(128, 128, 3.5)
        for dtype in (mx.float16, mx.bfloat16):
            v = (x * .1).astype(dtype)
            actual = fused_moe_in_sram_exl3_metal(v, gate, dn, up=up)
            expected = reference(dn, fused_swiglu_pair_metal(reference(gate, v), reference(up, v)))
            assert actual.dtype == dtype
            assert float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item()) < 5e-4

    calls = []

    def record(p, v):
        calls.append(v.shape[0])
        return original(p, v)

    with pytest.MonkeyPatch.context() as patch:
        # Force the unbucketed bank; both shapes can now use indexed Metal.
        from zord_engine import deepseek_loader as loader
        patch.setattr(loader, "_metal_ready", lambda: False)
        patch.setattr(EXL3LinearAdapter, "__call__", record)
        for batch, mid in ((2, 128), (1, 2176)):
            gu, dn = linear(128, 2 * mid, 2), linear(mid, 128, 3)
            moe = EXL3MoEBank(1, 128, intermediate_size=mid, experts={0: (gu, dn)})
            try:
                rows = mx.broadcast_to(x, (batch, 128))
                got = moe.forward_moe(rows, mx.zeros((batch, 1), dtype=mx.int32), mx.ones((batch, 1)))
                want = reference(dn, fused_swiglu_metal(reference(gu, rows)))
                np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=5e-4)
                assert calls[-2:] == [batch, batch] and moe.requires_host_dispatch
            finally:
                moe.close()
    _check_rss()


def test_live_metal_exl3_matched_to_upstream():
    _isolated("_live_metal_experts", require=os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1")


def _greedy_pair(path, family):
    mx, _ = _metal()
    from zord_engine import deepseek_loader as loader

    if family == "qwen":
        sys.path.insert(0, str(Path(__file__).parent))
        from test_zord_v17_vulkan_resident_loaders import _qwen
        from zord_engine.qwen4_loader import load_qwen4_exl3_runtime

        _qwen(Path(path), ple=False)
        rt = load_qwen4_exl3_runtime(path, backend="metal", load_vision=False, prefill_chunk_size=2)
    else:
        from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4

        # Test five FP32 greedy steps here. The v1.12 top-eight route fixture
        # separately exercises BF16 greedy parity; BF16 ties can depend on
        # FP32 dot-product summation order near a rounding boundary.
        rt = build_synthetic_deepseek_v4(path, backend="metal", moe_backend="exl3", dtype=mx.float32,
                                        mla_quant=(None, None), prefill_chunk_size=2)
    try:
        def generate():
            with pytest.MonkeyPatch.context() as patch:
                if family == "deepseek":
                    # Disk-backed Engram is a separate, intentional host guard.
                    for layer in rt.weights.layers:
                        patch.setattr(layer, "engram", None)
                active = not rt.weights.layers[0].moe_bank.requires_host_dispatch
                assert rt._can_pipeline(rt.new_state()) == active
                return list(rt.generate([13, 15, 17], max_new_tokens=5, temperature=0))

        with pytest.MonkeyPatch.context() as patch:
            for layer in rt.weights.layers:
                patch.setattr(layer.moe_bank, "_gpu_experts", None)
            want = generate()
        calls = []
        gather = loader.exl3_mul1_gather_moe_metal

        def record(x, *a, **kw):
            calls.append(x.shape[0])
            return gather(x, *a, **kw)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(loader, "exl3_mul1_gather_moe_metal", record)
            got = generate()
            assert got == want, (got, want)
        assert len(want) >= 2 and len(calls) >= len(want) and {1, 2} <= set(calls)
    finally:
        rt.close()
    _check_rss()


@pytest.mark.parametrize("family", ["qwen", "deepseek"])
def test_live_metal_exl3_greedy_fusion_parity(tmp_path, family):
    _isolated("_greedy_pair", tmp_path, family, require=os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1")


def _check_vulkan():
    vk = VulkanBackend()
    if not vk.is_available():
        print(vk.unavailable_reason)
        raise SystemExit(77)
    return vk


def _vulkan_ring_fixture():
    vk = _check_vulkan()
    mx, upstream = _metal()
    from exl3_mlx.trellis import reconstruct
    from zord_engine import VulkanEXL3Linear, exl3_quantizer as q

    limits = vk.device_info()
    assert limits["max_workgroup_invocations"] >= 256
    tiles = np.random.default_rng(113).standard_normal((16, 256), dtype=np.float32)
    r, c = np.indices((16, 16))
    pos = 32 * (c & 7) + 8 * ((r & 7) >> 1) + (r & 1) + 2 * (r >> 3) + 4 * (c >> 3)
    for rate in (1.5, 2.0, 3.0):
        words, states = q.quantize_tiles(tiles, rate, backend=vk)
        m_words, m_states = q.quantize_tiles(tiles, rate, backend="metal")
        np.testing.assert_array_equal(states, m_states)
        np.testing.assert_array_equal(words, m_words)
        np.testing.assert_array_equal(words, q.pack_trellis(states, rate))

        mer = words.reshape(4, 4, -1)
        cells = q._mul1_table()[states[:, pos]].astype(np.float16).reshape(4, 4, 16, 16)
        cells = cells.transpose(0, 2, 1, 3).reshape(64, 64)
        decoded = np.asarray(reconstruct(mx.array(mer), dtype=mx.float16))
        np.testing.assert_array_equal(decoded.view(np.uint16), cells.view(np.uint16))
        assert float(np.mean((tiles - q._mul1_table()[states]) ** 2)) < .4

        # Linear requires whole Had128 blocks. Reuse the same 16 packed tiles in
        # the remaining quadrants (never quantize more than the 16-tile fixture).
        trellis = np.tile(mer, (2, 2, 1))
        signs = np.ones(128, dtype=np.float16)
        x = np.ones((1, 128), dtype=np.float16) / np.float16(128)
        layer = VulkanEXL3Linear(trellis, signs, signs, backend=vk)
        try:
            actual = layer(x)
            expected = np.asarray(upstream(*map(mx.array, (trellis, signs, signs)))(mx.array(x)))
            np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))
        finally:
            layer.close()
    _check_rss()


def test_live_vulkan_ring_roundtrip():
    # Deliberately not named exl3_quant*: it stays selected in the bounded suite.
    _isolated("_vulkan_ring_fixture", require=bool(os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1" or
                                                  os.environ.get("ZORD_EXL3_REQUIRE_METAL") == "1"))


def test_chat_cli_one_shot():
    pytest.importorskip("mlx.core")
    p = _run(["-m", "zord_engine.cli", "chat", "--synthetic", "--prompt", "hello", "--max-tokens", "8"])
    assert 0 < len(p.stdout.strip()) <= 8 and not p.stderr


@pytest.mark.parametrize("blocked", [False, True])
def test_chat_cli_native_one_shot(blocked):
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('mlx', 'mlx_lm'):
            raise AssertionError('MLX import on native chat path: ' + name)
if sys.argv[1] == 'True':
    sys.meta_path.insert(0, Block())
from zord_engine.cli import main
from zord_engine import VulkanBackend
vk = VulkanBackend()
if not vk.is_available():
    print(vk.unavailable_reason)
    raise SystemExit(77)
main(['chat', '--synthetic', '--backend', 'vulkan-native', '--prompt', 'hello'])
from zord_engine._vulkan_common import get_process_rss_mb
assert get_process_rss_mb() < 250
"""
    p = _run(["-c", script], blocked, required=os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1")
    assert 0 < len(p.stdout.strip()) <= 32 and not p.stderr


def test_chat_cli_pipe_stats_and_reset():
    pytest.importorskip("mlx.core")
    p = _run(["-m", "zord_engine.cli", "chat", "--synthetic-deepseek", "--max-tokens", "3",
              "--speculative", "--kv-bits", "8", "--thinking"],
             stdin="hello\n/stats\n/reset\n/stats\nhello\n/quit\nignored\n")
    a, metrics, reset, cleared, b = p.stdout.splitlines()
    assert a == b and len(a) <= 3
    assert all(field in metrics for field in ("tok/s", "TTFT:", "KV compression:", "Speculative acceptance:", "Peak RSS:"))
    assert reset == "Conversation reset." and "no generation yet" in cleared


def test_chat_media_replay_and_reset(tmp_path):
    from zord_engine.chat import ChatSession, _repl
    from zord_engine.qwen4_vision import Qwen4VisionConfig

    Image = pytest.importorskip("PIL.Image")
    for name in ("frame 1.png", "frame 2.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    (tmp_path / "ignored.txt").touch()
    media_prefills, closed, text_prompts = [], [], []

    class Runtime:
        eos_token_id = 0
        vocab_size = 256
        config = SimpleNamespace(vision_start_token_id=252, vision_end_token_id=253,
                                 image_token_id=254, video_token_id=255)

        def new_state(self):
            return SimpleNamespace(close=lambda: closed.append(True))

        def prefill_multimodal(self, ids, state, **inputs):
            media_prefills.append((ids, inputs))
            return np.array([0.0, 1.0], dtype=np.float32)

        def generate(self, ids, **sampling):
            text_prompts.append(ids)
            yield 1
            yield 0

    class Tokenizer:
        def encode(self, text):
            return list(text.encode('ascii'))

        def decode(self, ids):
            assert ids == [1]
            return "ok"

    # _prepare_multimodal_chat reads vision_encoder.config as a property.
    rt = Runtime()
    class Vision:
        config = Qwen4VisionConfig(patch_size=2, spatial_merge_size=2, image_min_pixels=64, video_min_pixels=64)

        def __call__(self):
            raise AssertionError("prefill_multimodal owns the encoder call")

    rt.vision_encoder = Vision()
    session = ChatSession(rt, Tokenizer(), max_tokens=1)
    stdin = StringIO(f'/image "{tmp_path / "frame 1.png"}"\n/video "{tmp_path}"\nlook\nagain\n/reset\nhello\n/quit\n')
    out, err = StringIO(), StringIO()
    _repl(session, stdin, out, err)
    assert out.getvalue().splitlines() == ["ok", "ok", "Conversation reset.", "ok"], err.getvalue()
    assert len(media_prefills) == len(closed) == 2 and len(text_prompts) == 1
    for ids, media in media_prefills:
        assert np.count_nonzero(ids == 254) == np.count_nonzero(ids == 255) == 4
        np.testing.assert_array_equal(media["video_grid_thw"], [[1, 4, 4]])
    assert b"look" not in bytes(text_prompts[0]) and b"hello" in bytes(text_prompts[0])
