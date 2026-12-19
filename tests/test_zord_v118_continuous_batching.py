"""Tiny v1.18 parity, iteration scheduling, and protocol integration tests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import http.client
import json
import subprocess
import sys
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest

from zord_engine.batch_scheduler import BatchQueueFull, ContinuousBatchScheduler
from zord_engine.prefix_cache import PrefixStateCache
from zord_engine.server import create_server


def _build(tmp_path, model, mode="dense"):
    from zord_engine import build_synthetic_deepseek_v4, build_synthetic_qwen4

    if model == "qwen":
        return build_synthetic_qwen4(tmp_path, use_tiered_moe=False, kv_hayate=None,
                                     use_hadamard_moe=mode == "hadamard", kv_bits=8 if mode == "hadamard" else None)
    return build_synthetic_deepseek_v4(tmp_path, moe_backend=mode, mla_quant=(None, None),
                                       kv_bits=8 if mode == "hadamard_gptq" else None)


@pytest.fixture
def build_runtime(tmp_path):
    pytest.importorskip("mlx.core")
    return lambda model: _build(tmp_path, model)


@pytest.mark.parametrize("model", ["qwen", "deepseek"])
def test_heterogeneous_batch_matches_independent_decode(build_runtime, model):
    _assert_heterogeneous_batch(build_runtime(model), model)


def _assert_heterogeneous_batch(runtime, model):
    with closing(runtime) as rt:
        states, refs, ids = [], [], []
        prompts = [list(range(7 + i, 7 + i + size)) for i, size in enumerate((3, 7, 11, 15))]
        for prompt in prompts:
            state = rt.new_state()
            ids.append(int(np.argmax(rt.prefill(prompt, state))))
            states.append(state)
            refs.append(state.clone())
        assert rt.decode_batch([], []).shape == (0, rt.vocab_size)
        with pytest.raises(ValueError, match="distinct"):
            rt.decode_batch(ids[:2], [states[0]] * 2)
        with pytest.raises(ValueError, match="vocabulary"):
            rt.decode_batch([ids[0], rt.vocab_size], states[:2])
        assert [s.seq_len for s in states] == [3, 7, 11, 15]
        used, head_widths = [], []
        head = rt.weights.lm_head

        def counted_head(x):
            head_widths.append(x.size // x.shape[-1])
            return head(x) if callable(head) else x.astype(head.dtype) @ head.T

        rt.weights.lm_head = counted_head
        for _ in range(3):
            used.append(ids)
            head_widths.clear()
            batch = rt.decode_batch(ids, states)
            assert head_widths == [4]  # One shared head call, not four decode_token calls.
            single = np.stack([rt.decode_token(token, state) for token, state in zip(ids, refs)])
            assert batch.shape == (4, rt.vocab_size) and batch.dtype == np.float32
            assert np.max(np.abs(batch - single)) < 5e-4
            ids = batch.argmax(axis=1).tolist()
            assert ids == single.argmax(axis=1).tolist()
        used.append(ids)
        rt.weights.lm_head = head
        assert rt.decode_batch_tokens(ids, states, temperatures=[0] * 4, top_ps=[1] * 4, rngs=[None] * 4) == [
            int(np.argmax(rt.decode_token(token, state))) for token, state in zip(ids, refs)
        ]
        for i, (state, ref) in enumerate(zip(states, refs)):
            assert state.seq_len == ref.seq_len == len(prompts[i]) + len(used)
            assert state.token_history == ref.token_history == prompts[i] + [step[i] for step in used]
            caches = state.kv_caches if model == "qwen" else state.mla_caches
            assert all(cache.seq_len == state.seq_len for cache in caches.values())


def test_packed_routed_batch_parity(tmp_path):
    pytest.importorskip("mlx.core")
    # The extra packed kernel variants have process-lifetime MLX/Metal code
    # caches. Isolate them so the combined suite need not retain those caches.
    script = """
import runpy, sys
import mlx.core as mx
from zord_engine._vulkan_common import get_process_rss_mb
mx.set_cache_limit(0)
tests = runpy.run_path(sys.argv[1])
for model, mode in [('qwen', 'hadamard'), ('deepseek', 'hadamard_gptq'), ('deepseek', 'exl3')]:
    tests['_assert_heterogeneous_batch'](tests['_build'](sys.argv[2], model, mode), model)
assert get_process_rss_mb() < 250
"""
    subprocess.run([sys.executable, "-c", script, str(Path(__file__)), str(tmp_path)], check=True, timeout=30)


def test_scheduler_refills_slots_while_long_request_is_running(build_runtime, monkeypatch):
    with closing(build_runtime("qwen")) as rt:
        prompts = [list(range(11 + i, 14 + i + 2 * i)) for i in range(6)]
        limits = [13, 3, 10, 7, 5, 6]
        expected = [list(rt.generate(prompt, max_new_tokens=n)) for prompt, n in zip(prompts, limits)]
        assert len(expected[0]) > len(expected[1]) >= 2
        real_prefill, real_decode = rt.prefill, rt.decode_batch_tokens
        first_prefill, release_prefill, first_decode, release_decode = (Event() for _ in range(4))
        steps = []

        def prefill(ids, state):
            if not first_prefill.is_set():
                first_prefill.set()
                assert release_prefill.wait(5)
            return real_prefill(ids, state)

        def decode(tokens, states, **sampling):
            steps.append(tuple(state.token_history[0] for state in states))
            if not first_decode.is_set():
                first_decode.set()
                assert release_decode.wait(5)
            return real_decode(tokens, states, **sampling)

        monkeypatch.setattr(rt, "prefill", prefill)
        monkeypatch.setattr(rt, "decode_batch_tokens", decode)
        cache = PrefixStateCache(max_entries=8, min_prefix_tokens=3)
        with ContinuousBatchScheduler(rt, max_batch_size=4, max_queue_depth=2, prefix_cache=cache) as scheduler:
            requests = []
            try:
                requests.append(scheduler.submit(prompts[0], max_new_tokens=limits[0]))
                assert first_prefill.wait(5)
                requests.extend(scheduler.submit(prompts[i], max_new_tokens=limits[i]) for i in (1, 2, 3))
                release_prefill.set()
                assert first_decode.wait(5)
                assert steps[0] == tuple(p[0] for p in prompts[:4])
                requests.append(scheduler.submit(prompts[4], max_new_tokens=limits[4]))
                requests[2].cancel()
                requests.append(scheduler.submit(prompts[5], max_new_tokens=limits[5]))
                with pytest.raises(BatchQueueFull):
                    scheduler.submit(prompts[0])
                release_decode.set()
                for i, request in enumerate(requests):
                    assert list(request) == ([] if i == 2 else expected[i])
                    assert request.done
                metrics = rt.get_metrics()["batching"]
                assert metrics["max_batch_size_seen"] == 4
                assert metrics["active_batch_size"] == 0
                assert metrics["batched_decode_steps"] == len(steps)
                assert metrics["total_batched_tokens"] == sum(map(len, steps))
                assert metrics["aggregate_tok_per_sec"] > 0
                assert prompts[2][0] not in {lane for step in steps[1:] for lane in step}
                for prompt in prompts[4:]:
                    assert any(prompts[0][0] in step and prompt[0] in step for step in steps)
                assert list(scheduler.submit(prompts[0], max_new_tokens=2)) == expected[0][:2]
                assert cache.hits == 1
            finally:
                release_prefill.set()
                release_decode.set()


def _get(address, path):
    with closing(http.client.HTTPConnection(*address, timeout=10)) as conn:
        conn.request("GET", path)
        res = conn.getresponse()
        assert res.status == 200
        return res.read().decode()


@pytest.mark.parametrize("routes", [
    ["/v1/chat/completions"] * 4,
    ["/v1/messages"] * 4,
    ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/responses"],
])
def test_concurrent_http_streams_share_decode_iterations(build_runtime, monkeypatch, routes):
    with closing(build_runtime("qwen")) as rt:
        release = Event()
        ready = Barrier(4, action=release.set, timeout=10)
        original = rt.prefill

        def prefill(ids, state):
            assert release.wait(10)
            return original(ids, state)

        monkeypatch.setattr(rt, "prefill", prefill)
        server = create_server(rt, port=0, prefix_cache_max_entries=0, max_batch_size=4)
        address = server.start_background()

        def stream(i):
            route = routes[i]
            payload = {"model": "synthetic", "stream": True, "max_tokens": 9,
                       "messages": [{"role": "user", "content": f"hello {i}"}]}
            if route == "/v1/responses":
                payload["max_output_tokens"] = payload.pop("max_tokens")
                payload["input"] = payload.pop("messages")[0]["content"]
            with closing(http.client.HTTPConnection(*address, timeout=15)) as conn:
                conn.request("POST", route, json.dumps(payload), {"Content-Type": "application/json"})
                res = conn.getresponse()
                assert res.status == 200
                assert res.getheader("X-Powered-By") == "zord-engine/1.18.0"
                assert res.getheader("Content-Type") == "text/event-stream"
                ready.wait()
                body = res.read().decode()
                event = {"/v1/chat/completions": "[DONE]", "/v1/messages": "message_stop",
                         "/v1/responses": "response.incomplete"}[route]
                assert event in body or (route == "/v1/responses" and "response.completed" in body)

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(stream, range(4)))
            m = json.loads(_get(address, "/v1/metrics"))
            assert m["active_requests"] == m["queue_depth"] == 0
            assert m["batching"]["max_batch_size_seen"] == 4
            assert m["batching"]["avg_batch_size"] > 1
            assert "zord_engine_active_batch_size 0" in _get(address, "/metrics")
            assert "zord_engine_max_batch_size_seen 4" in _get(address, "/metrics")
        finally:
            release.set()
            server.stop()


def test_cancel_http_during_prefill_releases_slot_and_never_decodes(monkeypatch):
    entered, release, closed = Event(), Event(), Event()

    class Runtime:
        model_name, vocab_size, eos_token_id = "blocking-tiny", 32, 0

        def new_state(self):
            return SimpleNamespace(close=closed.set)

        def prefill(self, ids, state):
            entered.set()
            assert release.wait(5)
            return np.arange(self.vocab_size, dtype=np.float32)

        def decode_batch(self, ids, states):
            raise AssertionError("a request disconnected during prefill must not decode")

    server = create_server(Runtime(), port=0, prefix_cache_max_entries=0, max_batch_size=1, max_queue_depth=0)
    submitted = []
    original_submit = server.scheduler.submit

    def submit(*args, **kwargs):
        request = original_submit(*args, **kwargs)
        submitted.append(request)
        return request

    monkeypatch.setattr(server.scheduler, "submit", submit)
    address = server.start_background()
    payload = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "stream": True, "max_tokens": 9})
    try:
        with closing(http.client.HTTPConnection(*address, timeout=5)) as conn:
            conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
            with closing(conn.getresponse()) as res:
                assert res.status == 200 and entered.wait(5)
                with closing(http.client.HTTPConnection(*address, timeout=5)) as rejected:
                    rejected.request("POST", "/v1/chat/completions", payload)
                    assert rejected.getresponse().status == 503
        assert submitted[0]._cancelled.wait(5)
        release.set()
        assert closed.wait(5)
        assert list(submitted[0]) == []
    finally:
        release.set()
        server.stop()
    metrics = server.scheduler.server_metrics()
    assert metrics["active_requests"] == metrics["queue_depth"] == 0
    assert metrics["rejected_requests_total"] == 1
    assert metrics["batching"]["batched_decode_steps"] == 0


def test_batch_benchmark_cli_smoke():
    pytest.importorskip("mlx.core")
    result = subprocess.run([sys.executable, "-m", "zord_engine.bench", "--synthetic", "--batch-size", "4",
                             "--prompt-tokens", "8", "--decode-tokens", "4", "--format", "json"],
                            capture_output=True, text=True, timeout=30, check=True)
    report = json.loads(result.stdout)
    assert report["batch_size"] == 4
    assert report["total_batched_tokens"] == 16
    assert report["aggregate_tok_per_sec"] > 0
    assert report["peak_rss_mb"] < 250
