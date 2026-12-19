"""CPU-only SAM checks and isolated, tiny Metal and MLX-free Vulkan integration."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from http.client import HTTPConnection
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import pytest

from zord_engine.prefix_cache import PrefixStateCache
from zord_engine.speculative import CascadeDrafter, SAMDrafter
from zord_engine.zig_io_backend import ZigSuffixAutomaton


def _brute(history, minimum, k):
    n = len(history)
    for size in range(n - 1, minimum - 1, -1):
        for end in range(n - 1, size - 1, -1):
            if history[end - size:end] == history[-size:]:
                return history[end:end + k]
    return []


@pytest.mark.parametrize("native", [False, True])
def test_exact_sam_matches_recency_reset_and_capacity(tmp_path, native):
    path = None if native else tmp_path / "not-installed"
    with ZigSuffixAutomaton(48, library_path=path) as sam:
        if native and not sam.is_native:
            pytest.skip("build zord_engine/zig_io for native SAM coverage")
        assert sam.is_native is native
        rng = random.Random(394)
        for seq in ([1, 2, 1, 2, 1, 3, 1], [1] * 24, [-(1 << 31), (1 << 31) - 1] * 8,
                    *(rng.choices(range(alphabet), k=36) for alphabet in range(2, 18))):
            sam.reset()
            assert sam.draft(1, 8) == []
            for i, t in enumerate(seq, 1):
                sam.extend([t])
                for minimum in (1, 2, 5):
                    for k in (1, 7):
                        assert sam.draft(minimum, k) == _brute(seq[:i], minimum, k)
            with pytest.raises(ValueError, match="capacity"):
                sam.extend([0] * 49)
            assert len(sam) == len(seq)
            with pytest.raises(ValueError, match="32-bit"):
                sam.extend([1 << 31])
            assert sam.draft(1, 7) == _brute(seq, 1, 7)
    with pytest.raises(RuntimeError, match="closed"):
        sam.draft()
    sam.close()


def test_100k_sam_extend_and_draft_latency():
    n, period = 100_000, 257
    drafter = SAMDrafter()
    try:
        if not drafter.automaton.is_native:
            pytest.skip("build zord_engine/zig_io for the native timing check")
        # Unique period symbols prove that the smallest legal earlier shift
        # is exactly `period`, and no longer repeated suffix exists.
        history = (np.arange(n, dtype=np.int32) % period).tolist()
        want = history[n - period:n - period + 8]
        assert drafter.draft(history, k=8) == want
        assert drafter.automaton.draft(n - period, 8) == want
        assert drafter.automaton.draft(n - period + 1, 8) == []
        timings = []
        for i in range(n, n + 300):
            start = perf_counter()
            history.append(i % period)
            got = drafter.draft(history, k=8)
            timings.append(perf_counter() - start)
            assert got == history[i + 1 - period:i + 9 - period]
        # Keep the threshold independent of one scheduler interruption.
        assert np.percentile(timings, 99) < 0.002
        assert np.mean(timings) < 0.002
        drafter.reset()
        assert drafter.draft(k=8) == []
        assert drafter.draft([4, 5, 6, 4, 5], k=4) == [6, 4, 5]
    finally:
        drafter.close()


def test_all_three_cli_parsers_accept_sam_and_native_cascade():
    from zord_engine import bench, chat, server

    for make in (bench.build_bench_parser, chat.build_arg_parser, server.build_arg_parser):
        p = make()
        for mode in ("sam", "cascade"):
            args = p.parse_args(["--synthetic", "--backend", "vulkan-native", "--speculative", mode])
            server._validate_cli_backend(p, args)
            assert args.speculative == mode


def _post(address, route, req):
    with closing(HTTPConnection(*address, timeout=15)) as conn:
        conn.request("POST", route, json.dumps(req), {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.getheader("X-Powered-By") == "zord-engine/1.18.0"
        data = response.read().decode()
        if response.getheader("Content-Type") == "text/event-stream":
            assert "[DONE]" not in data
            events = []
            for item in data.strip().split("\n\n"):
                name, payload = item.splitlines()
                assert name.startswith("event: ") and payload.startswith("data: ")
                event = json.loads(payload[6:])
                assert event["type"] == name[7:]
                events.append(event)
            return response.status, events
        return response.status, json.loads(data)


def _anthropic(address, req):
    status, obj = _post(address, "/v1/messages", req)
    assert status == 200, obj
    assert obj["id"].startswith("msg_") and obj["type"] == "message" and obj["role"] == "assistant"
    assert obj["usage"]["input_tokens"] > 0 and obj["usage"]["output_tokens"] > 0
    status, events = _post(address, "/v1/messages", req | {"stream": True})
    assert status == 200, events
    assert events[0]["type"] == "message_start" and events[0]["message"]["content"] == []
    assert events[-1]["type"] == "message_stop"
    assert events[-2]["delta"]["stop_reason"] == obj["stop_reason"]
    assert events[-2]["usage"]["output_tokens"] == obj["usage"]["output_tokens"]
    for i, block in enumerate(obj["content"]):
        group = [e for e in events if e.get("index") == i]
        assert group[0]["type"] == "content_block_start" and group[-1]["type"] == "content_block_stop"
        if block["type"] == "text":
            assert group[0]["content_block"] == {"type": "text", "text": ""}
            assert "".join(e["delta"]["text"] for e in group[1:-1]) == block["text"]
        else:
            start = group[0]["content_block"]
            assert start["id"].startswith("toolu_") and start["name"] == block["name"] and start["input"] == {}
            assert all(e["delta"]["type"] == "input_json_delta" for e in group[1:-1])
            assert json.loads("".join(e["delta"]["partial_json"] for e in group[1:-1])) == block["input"]
    return obj


def _responses(address, req):
    status, obj = _post(address, "/v1/responses", req)
    assert status == 200, obj
    assert obj["object"] == "response" and obj["id"].startswith("resp_")
    item, = obj["output"]
    part, = item["content"]
    assert item["role"] == "assistant" and part["type"] == "output_text"
    use = obj["usage"]
    assert use["input_tokens"] > 0 and use["output_tokens"] > 0
    assert use["total_tokens"] == use["input_tokens"] + use["output_tokens"]
    status, events = _post(address, "/v1/responses", req | {"stream": True})
    assert status == 200, events
    assert events[0]["type"] == "response.created"
    assert [ev["sequence_number"] for ev in events] == list(range(len(events)))
    assert events[-1]["type"] == "response." + obj["status"]
    assert events[-1]["response"]["usage"] == use
    item_id = events[-1]["response"]["output"][0]["id"]
    deltas = [ev for ev in events if ev["type"] == "response.output_text.delta"]
    assert all(ev["item_id"] == item_id and ev["output_index"] == ev["content_index"] == 0 for ev in deltas)
    assert "".join(ev["delta"] for ev in deltas) == part["text"]
    return obj


class _CompactTokenizer:
    def __init__(self):
        self.prompt = []
        self.fixture_text = None

    def encode(self, text):
        self.prompt.append(text)
        return [3, 5]

    def decode(self, ids):
        return self.fixture_text if self.fixture_text is not None else "".join(f"[{i}]" for i in ids)


def _check_api(runtime, *, vision=None, image_data=None):
    from zord_engine.server import create_server

    tokenizer = _CompactTokenizer()
    calls = []
    if vision is not None:
        runtime.vision_encoder = vision
        actual = runtime.prefill_multimodal

        def observe(ids, state, **inputs):
            np.testing.assert_array_equal(inputs["image_grid_thw"], [[1, 4, 4]])
            assert int(np.count_nonzero(ids == runtime.cfg.image_token_id)) == 4
            logits = actual(ids, state, **inputs)
            assert state.seq_len == len(ids) and np.isfinite(logits).all()
            calls.append(state.seq_len)
            return logits

        runtime.prefill_multimodal = observe
    srv = create_server(runtime, tokenizer=tokenizer, port=0, prefix_cache_max_entries=0)
    address = srv.start_background()
    try:
        req = dict(model="test-alias", max_tokens=3, messages=[{"role": "user", "content": "Hi"}],
                   system=[{"type": "text", "text": "Be brief"}, {"type": "text", "text": "Be clear"}],
                   temperature=0, top_p=0.9)
        obj = _anthropic(address, req)
        assert obj["model"] == "test-alias" and "Be brief\nBe clear" in tokenizer.prompt[-1]
        assert obj["stop_reason"] in ("max_tokens", "end_turn")
        for input_value in ("Hello", [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}]):
            obj = _responses(address, dict(model="test-alias", max_output_tokens=3, instructions="Be brief",
                                           input=input_value))
            assert obj["model"] == "test-alias" and "Be brief" in tokenizer.prompt[-1]
        if vision is None:
            return
        req["messages"] = [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_data}},
            {"type": "text", "text": "What is the image?"},
        ]}]
        assert _anthropic(address, req)["usage"]["input_tokens"] == calls[-1]
        assert len(calls) == 2
        req["tools"] = [{"name": "inspect", "description": "Inspect a color", "input_schema": {
            "type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"],
        }}]
        req["tool_choice"] = {"type": "tool", "name": "inspect"}
        # The model still runs on the real backend; use a controlled decode
        # fixture so this assertion does not depend on random tiny weights.
        tokenizer.fixture_text = 'Checking. <tool_call>{"name":"inspect","arguments":{"color":"blué"}}</tool_call>'
        obj = _anthropic(address, req)
        assert '"parameters":{"type":"object"' in "\n".join(tokenizer.prompt)
        assert obj["stop_reason"] == "tool_use" and obj["content"][0]["text"] == "Checking."
        tool = obj["content"][1]
        assert tool["input"] == {"color": "blué"}
        req["messages"] += [{"role": "assistant", "content": obj["content"]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool["id"],
                                                           "content": [{"type": "text", "text": "The color is blue"}]}]}]
        req["tool_choice"] = {"type": "auto"}
        tokenizer.fixture_text = "The result is blue ✓"
        obj = _anthropic(address, req)
        assert obj["content"] == [{"type": "text", "text": tokenizer.fixture_text}]
        rendered = "\n".join(tokenizer.prompt)
        assert tool["id"] in rendered and "The color is blue" in rendered
        req["messages"][-1]["content"][0]["tool_use_id"] = "toolu_wrong"
        status, error = _post(address, "/v1/messages", req)
        assert status == 400 and error["type"] == "error" and error["error"]["type"] == "invalid_request_error"
        assert len(calls) == 6
    finally:
        srv.stop()
        if vision is not None and callable(getattr(vision, "close", None)):
            vision.close()


def _check_partial(runtime, native):
    # Use the same numerical kernel schedule for the cold and warm runs,
    # including packed KV. Ensure the entire recurrent/conv rewind is real.
    runtime.prefill_chunk_size = 1
    cache = PrefixStateCache(rewind_tokens=4)
    prior = [5, 9, 7, 4, 6, 11, 12, 14]
    shared = 6
    prompt = prior[:shared] + [23, 2, 5]
    def compare(actual, expected):
        if native:
            np.testing.assert_array_equal(actual, expected)
        else:
            # MLX can fuse a prefill boundary differently when an intermediate
            # LM head is evaluated. Require exact greedy IDs, not FP32 ULPs.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
        assert int(np.argmax(actual)) == int(np.argmax(expected))

    with closing_if_supported(runtime.new_state()) as cold:
        ref = runtime.prefill(prompt, cold)
        previous, initial, hit = runtime.prefill_with_prefix_cache(prior, cache)
        assert not hit
        before = runtime.get_metrics()["total_prefill_tokens"]
        branch, logits, hit = runtime.prefill_with_prefix_cache(prompt, cache)
        with closing_if_supported(previous), closing_if_supported(branch):
            assert hit == shared and cache.tokens_saved == shared
            assert runtime.get_metrics()["total_prefill_tokens"] - before == len(prompt) - shared
            assert branch.token_history == prompt and branch.seq_len == len(prompt)
            caches = getattr(branch, "kv_caches", None) or branch.mla_caches
            assert all(kv.seq_len == len(prompt) for kv in caches.values())
            compare(logits, ref)
            for _ in range(3):
                token = int(np.argmax(ref))
                assert token == int(np.argmax(logits))
                logits, ref = runtime.decode_token(token, branch), runtime.decode_token(token, cold)
                compare(logits, ref)
            assert previous.token_history == prior
        exact, exact_logits, hit = runtime.prefill_with_prefix_cache(prior, cache)
        with closing_if_supported(exact):
            assert hit == len(prior) and exact.token_history == prior
            np.testing.assert_array_equal(exact_logits, initial)
        shorter, earlier_logits, hit = runtime.prefill_with_prefix_cache(prior[:shared], cache)
        with closing_if_supported(shorter), closing_if_supported(runtime.new_state()) as shorter_cold:
            assert hit == shared and shorter.token_history == prior[:shared]
            compare(earlier_logits, runtime.prefill(prior[:shared], shorter_cold))


def closing_if_supported(state):
    from contextlib import nullcontext

    return closing(state) if callable(getattr(state, "close", None)) else nullcontext(state)


def _check_speculative(runtime, native):
    from zord_engine.server import _make_speculative_decoder

    if native:
        old = runtime.weights
        head = old.lm_head

        def repeat(*args):
            logits = head(*args)
            logits[..., 7] = logits.max(axis=-1) + 1
            return logits

        runtime.weights = replace(old, lm_head=repeat)
        repeated, expected_token = [7] * 8, 7
    else:
        import mlx.core as mx

        old, old_eos = runtime.weights.lm_head, runtime.cfg.eos_token_id
        runtime.weights.lm_head = mx.zeros_like(old)
        runtime.cfg.eos_token_id = -1
        repeated, expected_token = [2, 3, 4] + [0] * 5, 0
    try:
        expected = list(runtime.generate(repeated, max_new_tokens=8))
        assert expected == [expected_token] * 8
        for mode in ("sam", "cascade"):
            spec = _make_speculative_decoder(runtime, mode, adaptive_k=False, synthetic=True)
            primary = spec.drafter.primary if mode == "cascade" else spec.drafter
            assert isinstance(primary, SAMDrafter)
            if mode == "cascade":
                assert isinstance(spec.drafter, CascadeDrafter)
                assert (spec.drafter.fallback is None) is native
            try:
                assert list(spec.generate(repeated, max_new_tokens=8)) == expected
                assert spec.stats.accepted > 0 and spec.stats.target_tokens_processed > spec.stats.target_forward_calls
                if mode == "cascade":
                    assert spec.stats.primary_hits > 0
                    plain = [2, 3, 4]
                    assert list(spec.generate(plain, max_new_tokens=5)) == list(runtime.generate(plain, max_new_tokens=5))
                    assert (spec.stats.fallback_calls == 0) is native
            finally:
                primary.close()
    finally:
        if native:
            runtime.weights = old
        else:
            runtime.weights.lm_head, runtime.cfg.eos_token_id = old, old_eos


def _backend_worker(path, backend):
    native = backend == "vulkan-native"
    if native:
        sys.modules["mlx"] = sys.modules["mlx_lm"] = None
        from zord_engine import VulkanBackend, build_synthetic_vulkan_deepseek, build_synthetic_vulkan_qwen4

        vk = VulkanBackend()
        if not vk.is_available():
            raise SystemExit(77)
        sizes = dict(hidden_size=16, vocab_size=32, num_experts=2, top_k=1, backend=vk, kv_bits=8)
        builds = (lambda: build_synthetic_vulkan_qwen4(**sizes),
                  lambda: build_synthetic_vulkan_deepseek(num_layers=1, moe_backend="dense", **sizes))
    else:
        try:
            import mlx.core as mx
        except ImportError:
            raise SystemExit(77) from None
        if not mx.metal.is_available():
            raise SystemExit(77)
        mx.set_default_device(mx.gpu)
        from zord_engine import build_synthetic_deepseek_v4, build_synthetic_qwen4

        builds = (lambda: build_synthetic_qwen4(path, backend="metal", use_tiered_moe=False,
                                               use_hayate_ple=False, kv_bits=8),
                  lambda: build_synthetic_deepseek_v4(path, backend="metal", moe_backend="dense", kv_bits=8))
    sys.path.insert(0, str(Path(__file__).parent))
    from test_zord_v18_vulkan_vision import _image_uri, _vision_fixture

    for i, build in enumerate(builds):
        with closing(build()) as runtime:
            _check_speculative(runtime, native)
            _check_partial(runtime, native)
            runtime.prefill_chunk_size = 4
            if i == 0:
                cls, cfg, weights = _vision_fixture("qwen", runtime.cfg.hidden_size)
                vision = cls(cfg, weights, backend="vulkan", vulkan_backend=vk) if native else cls(cfg, weights, backend="mlx")
                if not native:
                    runtime.cfg.vision_start_token_id, runtime.cfg.vision_end_token_id = 250, 251
                    runtime.cfg.image_token_id, runtime.cfg.video_token_id = 252, 253
                _check_api(runtime, vision=vision, image_data=_image_uri().partition(",")[2])
            else:
                _check_api(runtime)
    if native:
        assert not any(name.startswith("mlx.") for name in sys.modules)
        assert "zord_engine.qwen4_runtime" not in sys.modules and "zord_engine.deepseek_runtime" not in sys.modules
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    assert 0 < rss_mib < 250, rss_mib


@pytest.mark.parametrize("backend", ["metal", "vulkan-native"])
def test_tiny_end_to_end_backend(backend, tmp_path):
    code = "import runpy, sys; from pathlib import Path; runpy.run_path(sys.argv[1])['_backend_worker'](Path(sys.argv[2]), sys.argv[3])"
    p = subprocess.run([sys.executable, "-c", code, str(Path(__file__).resolve()), str(tmp_path), backend],
                       capture_output=True, text=True, timeout=100)
    if p.returncode == 77:
        pytest.skip(f"{backend} is unavailable")
    assert p.returncode == 0, p.stdout + p.stderr


def test_native_api_finishes_on_eos_with_live_deltas_and_reports_limits():
    from zord_engine.server import SimpleByteTokenizer, create_server

    class Target:
        model_name, vocab_size, eos_token_id = "fixture", 32, 0

        def generate(self, prompt, *, max_new_tokens, **_):
            yield from [4, 5, 0][:max_new_tokens]

    srv = create_server(Target(), tokenizer=SimpleByteTokenizer(32), prefix_cache_max_entries=0, port=0)
    address = srv.start_background()
    try:
        for limit, status in ((1, "incomplete"), (3, "completed")):
            obj = _responses(address, {"input": "Hi", "max_output_tokens": limit})
            assert obj["status"] == status
            assert obj["incomplete_details"] == ({"reason": "max_output_tokens"} if limit == 1 else None)
        obj = _anthropic(address, {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3})
        assert obj["stop_reason"] == "end_turn" and obj["usage"]["output_tokens"] == 3
        assert obj["content"] == [{"type": "text", "text": "$%"}]
        status, beta = _post(address, "/v1/messages?beta=true", {
            "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3,
        })
        assert status == 200 and beta["content"] == obj["content"]
        status, error = _post(address, "/v1/responses", {"input": "Hi", "stream": "false"})
        assert status == 400 and error["error"]["type"] == "invalid_request_error"
    finally:
        srv.stop()


def test_safetensors_mmap_advice_preserves_live_views(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from zord_engine import vulkan_loader as loader

    path = tmp_path / "tiny.safetensors"
    payload = np.arange(6, dtype="<f4").reshape(2, 3)
    header = json.dumps({"tensor": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, payload.nbytes]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + payload.tobytes())
    advice = []
    advise = loader._advise_mapping

    def observe(mapping, hint):
        advice.append(hint)
        advise(mapping, hint)

    monkeypatch.setattr(loader, "_advise_mapping", observe)
    with ExitStack() as stack:
        source = loader._MappedWeights(stack)
        view = source.array(loader._Index.shard(path).tensors["tensor"])
        assert advice == ["MADV_SEQUENTIAL"] and not view.flags.writeable
        source.finish_load()
        assert advice == ["MADV_SEQUENTIAL", "MADV_DONTNEED", "MADV_NORMAL"]
        np.testing.assert_array_equal(view, payload)
    assert advice[-1] == "MADV_DONTNEED"
    np.testing.assert_array_equal(view, payload)
