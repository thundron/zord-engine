"""Tiny v1.12 regression/integration tests; the live export is header-only."""
from __future__ import annotations

from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest


def _call(address, method, path, body=None):
    conn = HTTPConnection(*address, timeout=10)
    try:
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={"Content-Type": "application/json"} if body is not None else {})
        res = conn.getresponse()
        headers = dict(res.getheaders())
        data = res.read()
        if headers.get("Content-Type", "").startswith("application/json"):
            data = json.loads(data)
        else:
            data = data.decode()
        assert headers["X-Powered-By"] == "zord-engine/1.18.0"
        assert headers["X-Request-Id"]
        return res.status, headers, data
    finally:
        conn.close()


def _check_embedding_server(rt):
    from zord_engine.server import SimpleByteTokenizer, create_server

    tokenizer = SimpleByteTokenizer(rt.vocab_size)
    texts = ["hello", "world!"]  # > prefill_chunk_size
    expected = []
    for text in texts:
        ids = tokenizer.encode(text)
        state = rt.new_state()
        try:
            h = rt.step(ids, state, last_only=True, return_hidden=True)[0, -1].tolist()
        finally:
            if hasattr(state, "close"):
                state.close()
        expected.append(np.asarray(h) / np.linalg.norm(h))
    server = create_server(rt, tokenizer=tokenizer, port=0)
    address = server.start_background()
    try:
        status, headers, single = _call(address, "POST", "/v1/embeddings",
                                       {"model": rt.model_name, "input": texts[0]})
        assert status == 200 and single["object"] == "list" and single["model"] == rt.model_name
        assert single["usage"] == {"prompt_tokens": len(tokenizer.encode(texts[0])),
                                   "total_tokens": len(tokenizer.encode(texts[0]))}
        status, batch_headers, batch = _call(address, "POST", "/v1/embeddings",
                                            {"model": rt.model_name, "input": texts})
        assert status == 200 and batch["object"] == "list"
        assert batch_headers["X-Request-Id"] != headers["X-Request-Id"]
        assert batch["usage"] == {"prompt_tokens": sum(len(tokenizer.encode(t)) for t in texts),
                                  "total_tokens": sum(len(tokenizer.encode(t)) for t in texts)}
        np.testing.assert_allclose(single["data"][0]["embedding"], batch["data"][0]["embedding"],
                                   rtol=0, atol=1e-6)
        for i, record in enumerate(batch["data"]):
            assert record["object"] == "embedding" and record["index"] == i
            a = np.asarray(record["embedding"])
            assert a.shape == (rt.cfg.hidden_size,)
            assert np.linalg.norm(a) == pytest.approx(1, abs=1e-6)
            np.testing.assert_allclose(a, expected[i], rtol=0, atol=1e-4)
        for invalid in ([], 1, ["ok", 2], ""):
            assert _call(address, "POST", "/v1/embeddings", {"input": invalid})[0] == 400

        status, metric_headers, text = _call(address, "GET", "/metrics")
        assert status == 200 and metric_headers["Content-Type"].startswith("text/plain; version=0.0.4")
        samples = {k: float(v) for k, v in (line.split() for line in text.splitlines() if not line.startswith("#"))}
        counters = {"requests_total", "decode_tokens_total"}
        for name in counters | {"active_requests", "decode_tok_per_sec", "prefill_tok_per_sec", "kv_cache_bytes",
                                "speculative_acceptance_rate", "rss_bytes"}:
            key = f"zord_engine_{name}"
            assert f"# TYPE {key} {'counter' if name in counters else 'gauge'}\n" in text
            assert np.isfinite(samples[key]) and samples[key] >= 0
        assert samples["zord_engine_requests_total"] >= 2 and samples["zord_engine_rss_bytes"] > 0
        assert _call(address, "GET", "/v1/metrics")[2]["version"] == "1.18.0"
    finally:
        server.stop()


def _embedding_process(path, backend):
    if backend == "metal":
        try:
            import mlx.core as mx
        except ImportError:
            raise SystemExit(77) from None
        if not mx.metal.is_available():
            raise SystemExit(77)
        mx.set_default_device(mx.gpu)
        from zord_engine import build_synthetic_deepseek_v4, build_synthetic_qwen4
        factories = (
            lambda: build_synthetic_qwen4(path, backend="metal", use_tiered_moe=False, use_hayate_ple=False,
                                         kv_hayate=None, prefill_chunk_size=2),
            lambda: build_synthetic_deepseek_v4(path, backend="metal", moe_backend="dense",
                                               mla_quant=(None, None), prefill_chunk_size=2),
        )
    else:
        sys.modules["mlx"] = sys.modules["mlx.core"] = None
        from zord_engine import VulkanBackend, build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4
        vk = VulkanBackend()
        if not vk.is_available():
            print(vk.unavailable_reason)
            raise SystemExit(77)
        factories = (
            lambda: build_synthetic_vulkan_qwen4(backend=vk, prefill_chunk_size=2),
            lambda: build_synthetic_vulkan_deepseek(backend=vk, prefill_chunk_size=2, engram=False),
        )
    for build in factories:
        rt = build()
        try:
            _check_embedding_server(rt)
            if backend == "vulkan-native" and rt._ops.full_graph:
                host, device = rt.new_state(), rt.new_state()
                try:
                    rt._prepare_speculative_state(device)
                    want = rt.step([3, 5], host, return_hidden=True)
                    got = rt.step([3, 5], device, return_hidden=True)
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-4)
                finally:
                    host.close()
                    device.close()
        finally:
            rt.close()
    if backend == "vulkan-native":
        assert sys.modules["mlx"] is None and not any(name.startswith("mlx.") and mod is not None
                                                     for name, mod in sys.modules.items())
    from zord_engine._vulkan_common import get_process_rss_mb
    assert get_process_rss_mb() < 250


def _subprocess(func, *args, require_live=False):
    program = "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])"
    proc = subprocess.run([sys.executable, "-c", program, str(Path(__file__)), func, *map(str, args)],
                          capture_output=True, text=True, timeout=90)
    if proc.returncode == 77 and not require_live:
        pytest.skip(proc.stdout.strip() or "Optional GPU backend unavailable")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("backend", ["metal", "vulkan-native"])
def test_embeddings_and_prometheus(tmp_path, backend):
    _subprocess("_embedding_process", tmp_path, backend,
                require_live=backend == "vulkan-native" and os.getenv("ZORD_VK_REQUIRE_LIVE") == "1")


def test_fifo_backpressure_and_sse_disconnect():
    from zord_engine.server import create_server

    started, release, closed = threading.Event(), threading.Event(), threading.Event()
    calls, after_disconnect = [], []

    class Runtime:
        model_name, vocab_size, eos_token_id = "tiny-queue", 256, 0

        def get_metrics(self):
            return {}

        def generate(self, prompt, **kwargs):
            calls.append(prompt)
            if len(calls) != 1:
                yield ord("b")
                return
            try:
                started.set()
                yield ord("a")
                assert release.wait(5)
                for _ in range(50):
                    after_disconnect.append(1)
                    yield ord("a")
            finally:
                closed.set()

    rt = Runtime()
    server = create_server(rt, port=0, max_queue_depth=1)
    address = server.start_background()
    first = HTTPConnection(*address, timeout=10)

    def wait_for_depth(depth):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            metrics = _call(address, "GET", "/v1/metrics")[2]
            if metrics["queue_depth"] == depth:
                return metrics
            time.sleep(0.01)
        pytest.fail(f"Queue depth never reached {depth}")

    results = []
    waiter = threading.Thread(target=lambda: results.append(_call(address, "POST", "/v1/completions",
                                                                  {"prompt": "B"})), daemon=True)
    try:
        first.request("POST", "/v1/completions", json.dumps({"prompt": "A", "stream": True, "max_tokens": 60}),
                      {"Content-Type": "application/json"})
        sse = first.getresponse()
        assert sse.status == 200 and sse.getheader("X-Request-Id")
        assert started.wait(5)
        assert sse.readline().startswith(b"data: ")
        queued = HTTPConnection(*address, timeout=10)
        try:
            queued.request("POST", "/v1/completions", json.dumps({"prompt": "cancel before admission"}))
            assert wait_for_depth(1)["active_requests"] == 1
            queued.sock.shutdown(socket.SHUT_RDWR)
        finally:
            queued.close()
        assert wait_for_depth(0)["active_requests"] == 1

        waiter.start()
        assert wait_for_depth(1)["active_requests"] == 1
        assert _call(address, "POST", "/v1/completions", {"prompt": "C"})[0] == 503
        assert len(calls) == 1
        # Shut down the socket itself: HTTPConnection may have already passed
        # ownership to the file object because SSE uses a close-delimited body.
        with socket.socket(fileno=os.dup(sse.fp.fileno())) as peer:
            peer.shutdown(socket.SHUT_RDWR)
        sse.close()
        release.set()
        assert closed.wait(5)
        assert len(after_disconnect) < 50
        waiter.join(5)
        assert [response[0] for response in results] == [200]
        assert len(calls) == 2
        m = _call(address, "GET", "/v1/metrics")[2]
        assert m["active_requests"] == m["queue_depth"] == 0
        assert m["rejected_requests_total"] == 1
    finally:
        release.set()
        first.close()
        server.stop()


def _mmap_process(path):
    import mmap
    import weakref

    sys.modules["mlx"] = sys.modules["mlx.core"] = None
    from zord_engine import vulkan_loader as loader

    path = Path(path) / "tiny.safetensors"
    data = np.arange(24, dtype="<f4").reshape(4, 6)
    header = json.dumps({"weight": {"dtype": "F32", "shape": [4, 6], "data_offsets": [0, data.nbytes]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + data.tobytes())
    ref = loader._Index.shard(path).tensors["weight"]
    fd_dir = next((p for p in (Path("/proc/self/fd"), Path("/dev/fd")) if p.is_dir()), None)
    descriptors = lambda: len(list(fd_dir.iterdir())) if fd_dir is not None else None
    before = descriptors()
    with ExitStack() as stack:
        source = loader._MappedWeights(stack)
        array = source.array(ref)
        mapping = source.maps[path]
        assert isinstance(mapping, mmap.mmap)
        assert not array.flags.writeable and not array.flags.owndata
        assert np.shares_memory(array, source.array(ref))
        np.testing.assert_array_equal(array, data)
        assert source.maps[path] is mapping
        del array
    assert mapping.closed and descriptors() == before
    with pytest.raises(RuntimeError, match="closed"):
        source.array(ref)

    # Closing the owner must not invalidate an ndarray still held by a caller.
    with ExitStack() as stack:
        source = loader._MappedWeights(stack)
        borrowed = source.array(ref)[1:]
        lifetime = weakref.ref(source.maps[path])
    np.testing.assert_array_equal(borrowed, data[1:])
    del borrowed
    assert lifetime() is None and descriptors() == before

    sys.path.insert(0, str(Path(__file__).parent))
    from test_zord_v17_vulkan_resident_loaders import _qwen

    root = path.parent / "native"
    _qwen(root, ple=False)
    backend = loader.VulkanBackend()
    if backend.is_available() and backend.supports_resident_projections():
        maps = []
        original = mmap.mmap

        def track(*args, **kwargs):
            value = original(*args, **kwargs)
            maps.append(weakref.ref(value))
            return value

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(loader.mmap, "mmap", track)
            with loader.load_vulkan_qwen4_exl3(root, load_vision=False) as rt:
                assert np.isfinite(rt.embed_text([5, 17])).all()
                assert maps
        assert all(m() is None or m().closed for m in maps)
        rt.close()  # idempotent while the Python runtime object is still live
        with pytest.raises(RuntimeError, match="closed"):
            rt.embed_text([5, 17])
    assert sys.modules["mlx"] is None


def test_read_only_safetensors_mmap_lifetime(tmp_path):
    _subprocess("_mmap_process", tmp_path)


def _header_process(path, backend):
    root = Path(path)
    if backend == "vulkan-native":
        sys.modules["mlx"] = sys.modules["mlx.core"] = None
        from zord_engine.vulkan_loader import inspect_vulkan_qwen4_exl3 as inspect
    else:
        try:
            import mlx.core
        except ImportError:
            raise SystemExit(77) from None
        from zord_engine.qwen4_loader import inspect_qwen4_exl3_runtime as inspect
    import mmap

    opened = set()
    shards = {"dense.safetensors", "routed_L00.safetensors"}
    original_open = Path.open

    class HeaderOnly:
        def __init__(self, stream):
            self.stream = stream
            self.header_length = None

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()

        def fileno(self):
            return self.stream.fileno()

        def read(self, length=-1):
            if self.header_length is None:
                assert length == 8 and self.stream.tell() == 0
                prefix = self.stream.read(length)
                self.header_length = int.from_bytes(prefix, "little")
                assert 0 < self.header_length < 2**20
                return prefix
            assert length == self.header_length and self.stream.tell() == 8
            return self.stream.read(length)

    def open_header(path, *args, **kwargs):
        if path.suffix != ".safetensors":
            return original_open(path, *args, **kwargs)
        assert path.parent == root and path.name in shards
        assert kwargs.get("buffering") == 0
        opened.add(path.name)
        return HeaderOnly(original_open(path, *args, **kwargs))

    def no_mmap(*args, **kwargs):
        raise AssertionError("Header inspection must not map checkpoint payloads")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "open", open_header)
        patch.setattr(mmap, "mmap", no_mmap)
        cfg = inspect(root, routed_layers=(0,))
    assert opened == shards
    assert (cfg.num_hidden_layers, cfg.hidden_size) == (40, 2048)
    assert (cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size) == (256, 8, 512)


@pytest.mark.parametrize("backend", ["metal", "vulkan-native"])
def test_live_nano_exl3_headers_only(backend):
    root = (Path(__file__).resolve().parents[1] / "work/qwen4_megazord/exports"
            / "Qwen4-35B-A3B-Megazord-Nano-EXL3")
    if not all((root / name).is_file() for name in ("dense.safetensors", "routed_L00.safetensors")):
        pytest.skip("Live Nano-EXL3 headers not present")
    _subprocess("_header_process", root, backend)


def _metal_moe_process(path, family):
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except ImportError:
        raise SystemExit(77) from None
    from zord_engine.deepseek_loader import EXL3_MLX_AVAILABLE
    from zord_engine.metal_kernels import fused_swiglu_metal

    if not mx.metal.is_available() or not EXL3_MLX_AVAILABLE:
        raise SystemExit(77)
    mx.set_default_device(mx.gpu)
    if family == "qwen":
        sys.path.insert(0, str(Path(__file__).parent))
        from test_zord_v17_vulkan_resident_loaders import _qwen
        from zord_engine.qwen4_loader import load_qwen4_exl3_runtime

        _qwen(Path(path), ple=False, num_experts=10, top_k=8)
        rt = load_qwen4_exl3_runtime(path, backend="metal", load_vision=False)
    else:
        from zord_engine.deepseek_runtime import build_synthetic_deepseek_v4

        rt = build_synthetic_deepseek_v4(path, backend="metal", moe_backend="exl3", dtype=mx.bfloat16,
                                        mla_quant=(None, None))
        rt.cfg.num_experts_per_tok = 8

    def reference(bank, x, ids, weights):
        rows = []
        for i, experts in enumerate(ids.tolist()):
            values = []
            for expert in experts:
                projections = bank.experts[expert]
                if bank.intermediate_size is not None:
                    gate_up, down = projections
                    hid = fused_swiglu_metal(gate_up(x[i:i + 1]))
                else:
                    gate, up, down = projections
                    hid = (nn.silu(gate(x[i:i + 1]).astype(mx.float32))
                           * up(x[i:i + 1]).astype(mx.float32)).astype(x.dtype)
                values.append(down(hid).astype(mx.float32))
            terms = mx.concatenate(values, axis=0) * weights[i, :, None].astype(mx.float32)
            if bank.intermediate_size is not None:
                rows.append(mx.sum(terms, axis=0))
            else:
                acc = mx.zeros((bank.hidden_size,), dtype=mx.float32)
                for term in terms:
                    acc = acc + term
                rows.append(acc)
        return mx.stack(rows)

    try:
        rng = np.random.default_rng(42)
        banks = [layer.moe_bank for layer in rt.weights.layers]
        bank = banks[0]
        for rows in (1, 3):
            x = mx.array(rng.normal(0, 0.02, (rows, bank.hidden_size)).astype(np.float32)).astype(mx.bfloat16)
            ids = mx.array(np.stack([rng.permutation(bank.num_experts)[:8] for _ in range(rows)]).astype(np.int32))
            weights = mx.array(rng.dirichlet(np.ones(8), size=rows).astype(np.float32))
            got = bank.forward_moe(x, ids, weights)
            want = reference(bank, x, ids, weights)
            assert np.max(np.abs(np.asarray(got) - np.asarray(want))) < 1e-4
            if rows == 1:
                packed = bank._gpu_experts
                assert packed is not None and not bank.requires_host_dispatch
                np.testing.assert_array_equal(np.asarray(bank.forward_moe(x, ids, weights)), np.asarray(got))
                assert bank._gpu_experts is packed

        prompt = [13, 15, 17]
        tokens = list(rt.generate(prompt, max_new_tokens=5, temperature=0))
        with pytest.MonkeyPatch.context() as patch:
            for bank in banks:
                patch.setattr(bank, "forward_moe", lambda x, ids, weights, b=bank: reference(b, x, ids, weights))
            assert list(rt.generate(prompt, max_new_tokens=5, temperature=0)) == tokens
        assert len(tokens) >= 2
    finally:
        rt.close()
    from zord_engine._vulkan_common import get_process_rss_mb
    assert get_process_rss_mb() < 250


@pytest.mark.parametrize("family", ["qwen", "deepseek"])
def test_metal_exl3_top8_and_greedy_parity(tmp_path, family):
    _subprocess("_metal_moe_process", tmp_path, family)
