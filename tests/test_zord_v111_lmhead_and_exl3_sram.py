"""Tiny live v1.11 GPU fixtures. No checkpoint reads or quantizer runs."""
from contextlib import ExitStack
from dataclasses import replace
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
import json
import os
import subprocess
import sys
import tomllib

import numpy as np
import pytest

from zord_engine._vulkan_common import EXL3Linear, bf16_bits, get_process_rss_mb, round_precision
from zord_engine._vulkan_graph import Graph, GraphScratch
from zord_engine.vulkan_backend import VulkanBackend, VulkanBatch, VulkanEXL3Linear, _packed_bf16


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available() or not backend.supports_lm_head_argmax():
        reason = backend.unavailable_reason or "Native argmax ABI unavailable"
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(reason)
        pytest.skip(reason)
    return backend


def _require_sram(vk, split=False):
    if not vk.supports_fused_moe_exl3()[int(split)]:
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail("EXL3 SRAM expert unavailable")
        pytest.skip("EXL3 SRAM expert unavailable")


def _resident(vk, stack, value):
    if value is None:
        return None
    handle = vk.buf_create(value)
    stack.callback(vk.buf_destroy, handle)
    return handle


def _bf16_fixture(n, k):
    rng = np.random.default_rng(n + k)
    x = rng.normal(size=k).astype(np.float32)
    w = rng.normal(size=(n, k)).astype(np.float32)
    return x, round_precision(w, "bfloat16")


@pytest.mark.parametrize("n,k", [(1, 1), (129, 65), (1003, 129), (4096, 96), (248320, 1)])
def test_live_vulkan_bf16_argmax(vk, n, k):
    x, w = _bf16_fixture(n, k)
    want = int(np.argmax(x @ w.T))
    raw = bf16_bits(w)
    got = vk.lm_head_argmax_bf16(x, raw)
    assert got.shape == () and got.dtype == np.int32 and got.item() == want
    with ExitStack() as stack:
        hx, hw = (_resident(vk, stack, a) for a in (x, _packed_bf16(raw, k)))
        hy = _resident(vk, stack, np.empty((), dtype=np.int32))
        before = vk.stats()
        with vk.batch() as rec:
            rec.lm_head_argmax_bf16(hx, hw, hy, k, n)
        assert vk.stats()["total_batched_dispatches"] - before["total_batched_dispatches"] == 2
        assert np.frombuffer(vk.buf_read(hy, 4), dtype=np.int32).item() == want


def test_live_vulkan_shards_ties_rounding_and_validation(vk, monkeypatch):
    x = np.ones(2, dtype=np.float32)
    w = np.full((1003, 2), -4, dtype=np.float32)
    w[128] = [-1, 0]
    w[1002] = [-1, 1 / 512]
    assert np.argmax(x @ w.T) == 1002
    assert vk.lm_head_argmax_bf16(x, bf16_bits(w), rounding="bfloat16").item() == 128
    w[1002] = w[128]
    assert vk.lm_head_argmax_bf16(x, bf16_bits(w)).item() == 128
    w[3, 0] = w[1002, 0] = np.nan
    assert vk.lm_head_argmax_bf16(x, bf16_bits(w)).item() == 3
    w[3, 0] = -4
    w[1002] = [8, 1]
    with ExitStack() as stack:
        hx = _resident(vk, stack, x)
        weights = [_resident(vk, stack, _packed_bf16(bf16_bits(part), 2)) for part in (w[:31], w[31:])]
        scratch = GraphScratch(vk)
        stack.callback(scratch.close)
        shards = tuple((n, h, None, None, 0, 0, None) for n, h in zip((31, 972), weights, strict=True))
        fake = SimpleNamespace(backend=vk, graph_scratch=scratch, lm_head_argmax=True)
        entries = tuple((n, ("gemv_bf16", (h,), (), {})) for n, h, *_ in shards)
        fake.graph_projection = lambda _: ("sharded", entries, (), {})
        graph = Graph(fake)
        token = graph.lm_head_argmax(graph.device(hx, 1, 2), SimpleNamespace(in_features=2, out_features=len(w)))
        allocated, downloaded = [], []
        alloc, read = vk.buf_create_empty, vk.buf_read_into
        monkeypatch.setattr(vk, "buf_create_empty", lambda n: (allocated.append(n), alloc(n))[1])
        monkeypatch.setattr(vk, "buf_read_into", lambda h, a, **kw: (downloaded.append(a.nbytes), read(h, a, **kw))[1])
        before = vk.stats()
        (out,) = graph.run(token)
        assert out.item() == 1002
        assert allocated == downloaded == [4]
        assert vk.stats()["total_batched_dispatches"] - before["total_batched_dispatches"] == 3
        with pytest.raises(RuntimeError, match="alias"), vk.batch() as rec:
            rec.lm_head_argmax_shards(hx, hx, 2, shards=shards)
        with pytest.raises(RuntimeError, match="too small"), vk.batch() as rec:
            rec.lm_head_argmax_shards(hx, scratch.slots[0][0], 3, shards=shards)


@pytest.mark.parametrize("bits,group,dtype", [(4, 32, "float16"), (6, 64, "bfloat16"), (8, 32, "float32")])
def test_live_vulkan_affine_argmax(vk, bits, group, dtype):
    n, k = 1003, 64
    rng = np.random.default_rng(bits)
    x = rng.normal(size=k).astype(np.float32)
    q = rng.integers(0, 1 << bits, (n, k), dtype=np.uint32)
    packed = np.zeros((n, k * bits // 32), dtype=np.uint32)
    for i, col in enumerate(q.T):
        word, shift = divmod(i * bits, 32)
        packed[:, word] |= col << shift
        if shift + bits > 32:
            packed[:, word + 1] |= col >> (32 - shift)
    scale, bias = (round_precision(rng.normal(size=(n, k // group)).astype(np.float32), dtype) for _ in range(2))
    dequant = q.astype(np.float32) * np.repeat(scale, group, axis=1) + np.repeat(bias, group, axis=1)
    want = int(np.argmax(x @ dequant.T))
    s, b = [bf16_bits(a) if dtype == "bfloat16" else a.astype(dtype) for a in (scale, bias)]
    kwargs = dict(bits=bits, group_size=group, metadata_dtype="bfloat16" if dtype == "bfloat16" else "float16")
    assert vk.lm_head_argmax_affine(x, packed, s, b, **kwargs).item() == want
    with ExitStack() as stack:
        handles = [_resident(vk, stack, a) for a in (x, packed, s, b, np.empty((), dtype=np.int32))]
        with vk.batch() as rec:
            rec.lm_head_argmax_affine(*handles, k, n, **(kwargs | {"metadata_dtype": dtype}))
        assert np.frombuffer(vk.buf_read(handles[-1], 4), dtype=np.int32).item() == want


def _weights(rng, n, k, rate, *, scales=True):
    signs = np.array([-1, 1], dtype=np.float32)
    return (rng.integers(0, 65536, (k // 16, n // 16, int(16 * rate)), dtype=np.uint16),
            rng.choice(signs, k), rng.choice(signs, n),
            rng.uniform(0.01, 0.06, n).astype(np.float32) if scales else None)


def _rotate(x, signs):
    out = (x * signs).reshape(-1, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        pairs = out.reshape(-1, 2, step)
        a, b = pairs[:, 0].copy(), pairs[:, 1].copy()
        pairs[:, 0], pairs[:, 1] = a + b, a - b
    return out.reshape(x.shape) * np.float32(1 / np.sqrt(128))


@pytest.mark.parametrize("rate", [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6])
def test_live_exl3_expert_matches_unfused(vk, rate):
    _require_sram(vk)
    rng = np.random.default_rng(42)
    k, mid, n = 128, 256, 384  # includes an odd number of Had128 output blocks
    gu, dn = _weights(rng, 2 * mid, k, rate), _weights(rng, n, mid, rate, scales=rate != 2)
    x = rng.normal(0, 0.2, (1, k)).astype(np.float32)
    gs = VulkanEXL3Linear(*gu[:3], out_scales=gu[3], backend=vk, resident=False)
    ds = VulkanEXL3Linear(*dn[:3], out_scales=dn[3], backend=vk, resident=False)
    with ExitStack() as stack:
        stack.callback(gs.close)
        stack.callback(ds.close)
        weight = np.float32(0.61)
        want = ds(vk.fused_swiglu(gs(x))) * weight
        got = vk.fused_moe_in_sram_exl3(_rotate(x, gu[1]), gu, dn, router_weight=weight)
    assert np.max(np.abs(got - want)) < 5e-4


@pytest.mark.parametrize("split", [False, True])
def test_live_exl3_expert_batch_zero_intermediate_buffers(vk, monkeypatch, split):
    _require_sram(vk, split)
    rng = np.random.default_rng(62)
    k, mid, n = 128, 256, 128
    x = rng.normal(0, 0.45, (1, k)).astype(np.float32)
    gu = _weights(rng, mid if split else 2 * mid, k, 1.5)
    dn = _weights(rng, n, mid, 3.0)
    up = _weights(rng, mid, k, 2.0, scales=False) if split else None
    dtype = "bfloat16"
    projection = round_precision(vk.exl3_mul1_qmm(x, *gu), dtype)
    if split:
        up_projection = round_precision(vk.exl3_mul1_qmm(x, *up), dtype)
        projection = np.concatenate((projection, up_projection), axis=-1)
    intermediate = round_precision(vk.fused_swiglu(projection), dtype)
    result = round_precision(vk.exl3_mul1_qmm(intermediate, *dn), dtype)
    terms = np.array([0.71, 0.29], dtype=np.float32)
    with ExitStack() as stack:
        hx, ht = (_resident(vk, stack, a) for a in (x, terms))
        entries = {}
        projections = []
        for p, rate in ((gu, 1.5), (dn, 3.0), (up, 2.0)):
            w = None if p is None else EXL3Linear(*p)
            projections.append(w)
            if w is not None:
                entries[id(w)] = ("exl3_mul1_qmm", tuple(_resident(vk, stack, a) for a in p), (int(rate*2),), {})
        g, d, u = projections
        scratch = GraphScratch(vk)
        stack.callback(scratch.close)
        graph = Graph(SimpleNamespace(backend=vk, graph_scratch=scratch, fused_exl3=True, fused_exl3_split=True,
                                      graph_projection=lambda w: entries[id(w)]))
        value, router = graph.device(hx, 1, k), graph.device(ht, 1, 2)
        allocations = []
        allocate = vk.buf_create_empty
        monkeypatch.setattr(vk, "buf_create_empty", lambda n: (allocations.append(n), allocate(n))[1])
        acc = None
        for rank in range(len(terms)):
            acc = graph.exl3_expert(value, g, d, (dtype,) * 4, up=u, router=router, rank=rank, acc=acc)
        before = vk.stats()
        (out,) = graph.run(acc)
        assert allocations == [n * 4]  # y only; native scratch is solely the rotated input(s)
        assert vk.stats()["total_batched_dispatches"] - before["total_batched_dispatches"] == (6 if split else 4)
        assert np.max(np.abs(out - (terms[0] * result + terms[1] * result))) < 5e-4


def _unfused_greedy(runtime, prompt, count):
    state = runtime.new_state()
    try:
        logits, tokens = runtime.prefill(prompt, state), []
        for i in range(count):
            token = int(np.argmax(logits))
            tokens.append(token)
            if token == runtime.eos_token_id or i + 1 == count:
                break
            logits = runtime.decode_token(token, state)
        return tokens
    finally:
        if hasattr(state, "close"):
            state.close()


@pytest.mark.parametrize("family", ["qwen", "deepseek"])
@pytest.mark.parametrize("indexed", [False, True])
def test_live_vulkan_exl3_models_greedy_tokens(vk, monkeypatch, family, indexed):
    _require_sram(vk, family == "deepseek")
    monkeypatch.setattr(vk, "enable_indexed_moe", indexed)
    if indexed and not vk.supports_indexed_moe()[1]:
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail("GPU-indexed EXL3 expert unavailable")
        pytest.skip("GPU-indexed EXL3 expert unavailable")
    from zord_engine.vulkan_runtime import build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4

    kwargs = dict(backend=vk, dtype="bfloat16", hidden_size=128, num_layers=1, num_experts=2, top_k=2,
                  vocab_size=263, prefill_chunk_size=2)
    if family == "qwen":
        from zord_engine._vulkan_qwen4 import _Projection, _RoutedProjections

        with build_synthetic_vulkan_qwen4(**kwargs) as base:
            cls, weights = type(base), base.weights
        rng = np.random.default_rng(39)
        gu, dn = [tuple(_Projection(EXL3Linear(*_weights(rng, n, 128, rate)), "float32", "exl3")
                        for rate in rates) for n, rates in ((256, (1.5, 2)), (128, (3, 1.5)))]
        cfg = replace(weights.config, moe_intermediate_size=128)
        w = replace(weights, config=cfg, layers=(replace(weights.layers[0], moe=_RoutedProjections(gu, dn)),))
        runtime = cls(w, backend=vk, prefill_chunk_size=2)
    else:
        runtime = build_synthetic_vulkan_deepseek(**kwargs, engram=False)
    with runtime:
        prompt, count = [13, 15, 17], 4
        with monkeypatch.context() as patch:
            patch.setattr(runtime._ops, "fused_exl3", False)
            patch.setattr(runtime._ops, "fused_exl3_split", False)
            patch.setattr(runtime, "_decode_indexed_experts", {})
            want = _unfused_greedy(runtime, prompt, count)
        ops, download = [], []
        kernel = "fused_moe_indexed_exl3" if indexed else "fused_moe_in_sram_exl3"
        argmax, expert, read = VulkanBatch.lm_head_argmax_shards, getattr(VulkanBatch, kernel), vk.buf_read_into
        monkeypatch.setattr(VulkanBatch, "lm_head_argmax_shards", lambda *a, **kw: (ops.append("head"), argmax(*a, **kw))[1])
        monkeypatch.setattr(VulkanBatch, kernel, lambda *a, **kw: (ops.append("expert"), expert(*a, **kw))[1])
        monkeypatch.setattr(vk, "buf_read_into", lambda h, a, **kw: (download.append((a.nbytes, a.dtype)), read(h, a, **kw))[1])
        assert list(runtime.generate(prompt, max_new_tokens=count, temperature=0)) == want
        assert ops.count("head") == len(want) >= 2
        assert download.count((4, np.dtype("int32"))) == len(want)
        if indexed:
            assert ops.count("expert") == len(want) - 1  # one indexed entry per decode transition
            assert all(n == 4 for n, dtype in download if dtype == np.int32)
        else:
            assert ops.count("expert") >= len(want)
        assert (kwargs["vocab_size"] * 4, np.dtype("float32")) not in download


def _metal_tests(path):
    try:
        import mlx.core as mx
    except ImportError:
        raise SystemExit(77) from None
    if not mx.metal.is_available():
        raise SystemExit(77)
    mx.set_default_device(mx.gpu)
    from zord_engine import deepseek_runtime, qwen4_runtime
    from zord_engine.metal_kernels import lm_head_argmax_bf16_metal
    from zord_engine.prefix_cache import PrefixStateCache

    for n, k in ((1, 1), (129, 65), (1003, 129), (4096, 96), (248320, 1)):
        x, w = _bf16_fixture(n, k)
        got = lm_head_argmax_bf16_metal(mx.array(x), mx.array(w).astype(mx.bfloat16))
        assert got.shape == () and got.dtype == mx.int32 and got.item() == np.argmax(x @ w.T)
    w = np.full((1003, 2), -4, dtype=np.float32)
    w[128], w[-1] = [-1, 0], [-1, 1/512]
    assert lm_head_argmax_bf16_metal(mx.ones(2), mx.array(w).astype(mx.bfloat16), round_output=True).item() == 128

    for module, build, kw in (
        (qwen4_runtime, qwen4_runtime.build_synthetic_qwen4, dict(use_tiered_moe=False, use_hayate_ple=False, kv_hayate=None)),
        (deepseek_runtime, deepseek_runtime.build_synthetic_deepseek_v4, dict(moe_backend="dense", mla_quant=(None, None))),
    ):
        rt = build(path, dtype=mx.bfloat16, backend="metal", prefill_chunk_size=2, **kw)
        try:
            prompt, count = [13, 15, 17, 19, 23], 4
            want = _unfused_greedy(rt, prompt, count)
            calls = []

            def head(x, *args, **kwargs):
                calls.append(x.shape)
                return lm_head_argmax_bf16_metal(x, *args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(module, "lm_head_argmax_bf16_metal", head)
                assert list(rt.generate(prompt, temperature=0, max_new_tokens=count)) == want
                assert len(calls) == len(want) >= 2  # includes final prefill row
                for disable_pipeline in (False, True):
                    if disable_pipeline:
                        patch.setattr(rt, "_can_pipeline", lambda state: False)
                    cache = PrefixStateCache(max_entries=1)
                    for _ in range(2):  # cache cold then exact hit; cache keeps its logits ABI
                        calls.clear()
                        assert list(rt.generate(prompt, temperature=0, max_new_tokens=count, prefix_cache=cache)) == want
                        assert len(calls) == len(want) - 1
                    cache.clear()
        finally:
            rt.close()
    assert get_process_rss_mb() < 250


def test_live_metal_argmax_and_generation(tmp_path):
    program = "import runpy, sys; runpy.run_path(sys.argv[1])['_metal_tests'](sys.argv[2])"
    process = subprocess.run([sys.executable, "-c", program, str(Path(__file__)), str(tmp_path)],
                             capture_output=True, text=True, timeout=60)
    if process.returncode == 77:
        pytest.skip("Metal unavailable")
    assert process.returncode == 0, process.stdout + process.stderr


def test_zord_engine_branding_and_chat_header(vk):
    import zord_engine
    from zord_engine.server import create_server
    from zord_engine.vulkan_runtime import build_synthetic_vulkan_qwen4

    pyproject_path = Path("pyproject.toml") if Path("pyproject.toml").is_file() else Path("zord_engine/pyproject.toml")
    package = tomllib.loads(pyproject_path.read_text())["project"]
    assert package["version"] == zord_engine.__version__ == "1.18.0"
    assert package["scripts"]["zord-engine"] == "zord_engine.cli:main"
    assert package["scripts"]["zord-chat"] == "zord_engine.cli:chat_main"
    assert subprocess.check_output([sys.executable, "-m", "zord_engine.cli", "--version"], text=True).strip() == "zord-engine 1.18.0"
    with build_synthetic_vulkan_qwen4(backend=vk, hidden_size=32, num_layers=1, num_experts=2, top_k=1) as rt:
        server = create_server(rt, port=0, prefix_cache_max_entries=0)
        host, port = server.start_background()
        try:
            for stream in (False, True):
                conn = HTTPConnection(host, port, timeout=10)
                try:
                    body = json.dumps({"messages": [{"role": "user", "content": "Hi"}],
                                       "temperature": 0, "max_tokens": 1, "stream": stream})
                    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    assert response.status == 200, response.read()
                    assert response.getheader("X-Powered-By") == "zord-engine/1.18.0"
                    data = response.read()
                    if stream:
                        assert b"data: [DONE]" in data
                    else:
                        assert json.loads(data)["object"] == "chat.completion"
                finally:
                    conn.close()
        finally:
            server.stop()
