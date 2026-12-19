"""Tiny live Vulkan/Metal and real HTTP coverage for v1.5.0; no checkpoints."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from zord_engine import VulkanBackend


@pytest.fixture(scope="module")
def mx():
    return pytest.importorskip("mlx.core")


@pytest.fixture(scope="module")
def vk():
    backend = VulkanBackend()
    if not backend.is_available():
        if os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1":
            pytest.fail(backend.unavailable_reason)
        pytest.skip(backend.unavailable_reason)
    return backend


def _near(mx, actual, expected, limit):
    def f32(x):
        return np.asarray(x.astype(mx.float32) if isinstance(x, mx.array) else x)
    assert actual.shape == expected.shape
    error = float(np.max(np.abs(f32(actual) - f32(expected))))
    assert error < limit, f"max absolute error {error:.8g} >= {limit:.8g}"


def _rand(mx, rng, shape, dtype, scale=0.12):
    return mx.array(rng.standard_normal(shape, dtype=np.float32) * scale).astype(dtype)


@pytest.mark.parametrize("batch,k", [(1, 128), (3, 73), (2, 1)])
def test_live_gemv_bf16(mx, vk, batch, k):
    rng = np.random.default_rng(16)
    x = rng.standard_normal((batch, k), dtype=np.float32)
    w = _rand(mx, rng, (9, k), mx.bfloat16)
    bf16 = np.asarray(w.view(mx.uint16))
    packed = bf16[:, ::2].astype(np.uint32)
    packed[:, :k // 2] |= bf16[:, 1::2].astype(np.uint32) << 16
    expected = x @ np.asarray(w.astype(mx.float32)).T
    for weights in (w, bf16, packed):
        result = vk.gemv_bf16(x, weights)
        assert result.dtype == np.float32
        _near(mx, result, expected, 5e-6)


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("gs", [32, 64])
@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
def test_live_dense_affine_matches_mlx(mx, vk, bits, gs, precision):
    from zord_engine.hadamard_gptq_moe import QuantizedLinear

    dtype = getattr(mx, precision)
    rng = np.random.default_rng(273)
    k = 3 * gs  # Odd number of groups and outputs; exercises padded metadata.
    layer = QuantizedLinear.from_dense(_rand(mx, rng, (7, k), dtype), bits=bits, group_size=gs)
    for batch in (1, 5):
        x = _rand(mx, rng, (batch, k), dtype, scale=0.07)
        expected = layer.matmul(x)
        got = vk.qmm_dense_affine(x, layer.w_q, layer.scales, layer.biases, bits=bits, group_size=gs)
        assert got.dtype == expected.dtype
        _near(mx, got, expected, 5e-4 if dtype == mx.bfloat16 else 2e-5 if dtype == mx.float32 else 1e-4)
        # Also compare the raw FP32 Vulkan result to the promoted MLX path.
        xf = x.astype(mx.float32)
        got_fp32 = vk.qmm_dense_affine(xf, layer.w_q, layer.scales, layer.biases,
                                      bits=bits, group_size=gs)
        _near(mx, got_fp32, layer.matmul(xf), 2e-5)


def test_live_dense_output_and_batch_tiling(mx, vk, monkeypatch):
    from zord_engine import vulkan_backend
    from zord_engine.hadamard_gptq_moe import QuantizedLinear

    monkeypatch.setattr(vulkan_backend, "_DENSE_TILE_BYTES", 256)
    rng = np.random.default_rng(591)
    x = _rand(mx, rng, (2, 3, 32), mx.float32)
    w = _rand(mx, rng, (13, 32), mx.bfloat16)
    _near(mx, vk.gemv_bf16(x, w), x @ w.astype(mx.float32).T, 2e-5)
    q = QuantizedLinear.from_dense(w, bits=8, group_size=32)
    result = vk.qmm_dense_affine(x, q.w_q, q.scales, q.biases, bits=8, group_size=32)
    _near(mx, result, q.matmul(x), 2e-5)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_live_dense_hc_matches_mlx(mx, vk, precision):
    from zord_engine.qwen4_runtime import qwen4_gated_residual

    dtype = getattr(mx, precision)
    rng = np.random.default_rng(644)
    hidden, rank = 25, 11
    x = _rand(mx, rng, (2, 3, 4 * hidden), dtype, scale=0.3)
    down = _rand(mx, rng, (rank, 4 * hidden), dtype)
    up = _rand(mx, rng, (4 * hidden, rank), dtype)
    for norm_width, with_inject in ((hidden, True), (4 * hidden, False)):
        norm = _rand(mx, rng, (norm_width,), dtype)
        inject = _rand(mx, rng, (4, 4 * hidden), dtype) if with_inject else None
        args = (x, norm, down, up, inject, 4, hidden)
        expected = qwen4_gated_residual(*args)
        actual = vk.hc_gated_residual(*args)
        limit = 5e-4 if dtype == mx.bfloat16 else 2e-5
        if with_inject:
            assert actual[1] is x
            for got, want in zip(actual, expected):
                assert got.dtype == want.dtype
                _near(mx, got, want, limit)
        else:
            _near(mx, actual, expected, limit)


def test_dense_vulkan_runtime_dispatch_and_cli(mx, vk, tmp_path, monkeypatch):
    from zord_engine.hadamard_gptq_moe import QuantizedLinear
    from zord_engine.qwen4_runtime import build_synthetic_qwen4
    from zord_engine.server import build_arg_parser

    rt = build_synthetic_qwen4(tmp_path, use_tiered_moe=False, kv_hayate=None)
    try:
        monkeypatch.setattr(rt, "_vulkan", vk)
        x = mx.ones((1, 1, 64), dtype=mx.float32)
        for bits in (4, 6, 8):
            assert build_arg_parser().parse_args(["--dense-bits", str(bits)]).dense_bits == bits
            linear = QuantizedLinear.from_dense(mx.eye(64, dtype=mx.float32), bits=bits)
            expected = linear.matmul(x)
            with monkeypatch.context() as patch:
                def wrong_backend(*_):
                    pytest.fail("Explicit Vulkan projection fell back to MLX")
                patch.setattr(linear, "matmul", wrong_backend)
                _near(mx, rt._project(x, linear), expected, 2e-5)
    finally:
        rt.close()


@pytest.mark.parametrize("count,hidden,rank,batch,with_inject", [
    (4, 1, 1, 1, True), (4, 25, 11, 2, True), (4, 67, 9, 1, False),
    (4, 2048, 8, 1, True), (2, 13, 3, 1, True),
])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_live_metal_hc(mx, monkeypatch, count, hidden, rank, batch, with_inject, precision):
    from zord_engine import metal_kernels as kernels, qwen4_runtime as runtime

    if not kernels._metal_ready():
        pytest.skip("Metal unavailable")
    dtype = getattr(mx, precision)
    rng = np.random.default_rng(42)
    width = count * hidden
    # Slice a strided source; exercise shared norm weights and separate per-stream weights.
    x = _rand(mx, rng, (batch, 1, 2 * width), dtype, scale=0.3)[..., ::2]
    norm = _rand(mx, rng, (hidden if with_inject else width,), dtype)
    down = _rand(mx, rng, (rank, width), dtype)
    up = _rand(mx, rng, (width, rank), dtype)
    inj = _rand(mx, rng, (count, width), dtype) if with_inject else None
    args = (x, norm, down, up, inj, count, hidden)
    calls = []
    original = kernels._qwen4_hc_kernel

    def record(with_inj):
        calls.append(with_inj)
        return original(with_inj)

    monkeypatch.setattr(kernels, "_qwen4_hc_kernel", record)
    actual = runtime.qwen4_gated_residual(*args)
    expected = runtime.qwen4_gated_residual(*args, use_metal=False)
    assert calls == ([with_inject] if count == 4 else [])
    limit = 2e-4 if dtype == mx.bfloat16 else 1e-5
    if with_inject:
        assert actual[1] is x
        for got, want in zip(actual, expected):
            _near(mx, got, want, limit)
    else:
        _near(mx, actual, expected, limit)


@pytest.mark.parametrize("count,rank", [(4, 16), (4, 7), (2, 3)])
@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_live_metal_hc_greedy_tokens(mx, tmp_path, monkeypatch, count, rank, precision):
    from zord_engine import metal_kernels as kernels, qwen4_runtime as runtime

    if not kernels._metal_ready():
        pytest.skip("Metal unavailable")
    rt = runtime.build_synthetic_qwen4(
        tmp_path, dtype=getattr(mx, precision), hc_count=count, hc_lowrank=rank,
        use_hayate_ple=False, use_tiered_moe=False, kv_hayate=None,
        # This test counts Python kernel calls; a compiled layer traces them once.
        compile_decode=False,
    )
    calls = []
    original = kernels._qwen4_hc_kernel

    def record(with_inj):
        calls.append(with_inj)
        return original(with_inj)

    def decode():
        state = rt.new_state()
        logits = rt.step(np.asarray([3, 5, 7, 11]), state, last_only=True)
        tokens, outputs = [], []
        for _ in range(3):
            outputs.append(logits)
            tokens.append(int(mx.argmax(logits[0, -1]).item()))
            logits = rt.step(np.asarray(tokens[-1:]), state)
        return tokens, outputs

    try:
        monkeypatch.setattr(kernels, "_qwen4_hc_kernel", record)
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "qwen4_gated_residual_metal", runtime._qwen4_gated_residual_reference)
            expected, ref_logits = decode()
        actual, logits = decode()
        assert actual == expected
        assert calls == ([True, True, True, True, False] * 3 if count == 4 else [])
        for got, want in zip(logits, ref_logits):
            _near(mx, got, want, 2e-4 if precision == "bfloat16" else 1e-5)
    finally:
        rt.close()


_TOOLS = [{"type": "function", "function": {"name": name, "description": f"Look up {name}",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
          for name in ("weather", "clock")]
_MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Check Rome."}]


class _ByteTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(i for i in ids if i != 256).decode("utf-8", errors="replace")


class _ScriptedRuntime:
    """The HTTP server and prompt encoding are real; generation is deterministic."""

    vocab_size = 257
    eos_token_id = 256

    def __init__(self, model, text):
        self.model_name = model
        self.text = text
        self.prompts = []

    def generate(self, prompt, **_):
        self.prompts.append(bytes(prompt).decode("utf-8"))
        yield from self.text.encode("utf-8")
        yield self.eos_token_id


@pytest.fixture
def chat():
    from zord_engine.server import ZordServer

    servers = []

    def start(text, model="Qwen/Qwen4-Tiny", tokenizer=None):
        runtime = _ScriptedRuntime(model, text)
        server = ZordServer(runtime, tokenizer=tokenizer or _ByteTokenizer(), port=0, prefix_cache_max_entries=0)
        host, port = server.start_background()
        servers.append(server)
        url = f"http://{host}:{port}/v1/chat/completions"

        def post(**fields):
            body = {"messages": _MESSAGES, "max_tokens": 240, **fields}
            request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                with urlopen(request, timeout=4) as response:
                    payload = response.read().decode()
                    if response.headers.get_content_type() == "text/event-stream":
                        assert payload.endswith("data: [DONE]\n\n")
                        return 200, [json.loads(line[6:]) for line in payload.splitlines()
                                     if line.startswith("data: ") and line != "data: [DONE]"]
                    return response.status, json.loads(payload)
            except HTTPError as exc:
                return exc.code, json.loads(exc.read())

        return runtime, post

    yield start
    for server in servers:
        server.stop()


def _choice(result, stream):
    status, payload = result
    assert status == 200, payload
    if not stream:
        choice = payload["choices"][0]
        return choice["message"], choice["finish_reason"]
    assert all(c["object"] == "chat.completion.chunk" for c in payload)
    assert len({c["id"] for c in payload}) == 1
    choices = [c["choices"][0] for c in payload]
    assert all(c["index"] == 0 for c in choices)
    assert all(c["finish_reason"] is None for c in choices[:-1])
    assert choices[-1]["delta"] == {}
    assert choices[0]["delta"] == {"role": "assistant"}
    content, calls = [], []
    for c in choices[1:-1]:
        delta = c["delta"]
        if "content" in delta:
            content.append(delta["content"])
        for call in delta.get("tool_calls", []):
            assert call["index"] == len(calls)
            calls.append({k: v for k, v in call.items() if k != "index"})
    message = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        message["tool_calls"] = calls
    return message, choices[-1]["finish_reason"]


@pytest.mark.parametrize("stream", [False, True])
def test_qwen4_xml_json_calls(chat, stream):
    text = ('Checking.\n<tool_call>{"name":"weather","arguments":{"city":"Roma ☀️ </tool_call>"}}</tool_call>'
            '<tool_call>{"name":"clock","arguments":"{\\"city\\":\\"Roma\\"}"}</tool_call>')
    rt, post = chat(text)
    message, reason = _choice(post(tools=_TOOLS, stream=stream), stream)
    assert reason == "tool_calls" and message["content"] == "Checking."
    calls = message["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["weather", "clock"]
    assert [json.loads(c["function"]["arguments"])["city"] for c in calls] == ["Roma ☀️ </tool_call>", "Roma"]
    assert len({c["id"] for c in calls}) == 2
    assert all(c["type"] == "function" and c["id"].startswith("call_") for c in calls)
    prompt, _ = rt.prompts[0].split("<|im_start|>user")
    assert 'Be brief.' in prompt and 'Look up weather' in prompt and '"properties"' in prompt


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("text", [
    '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather\n'
    '```json\n{"city":"Roma"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    '<｜tool▁call▁begin｜>{"name":"weather","arguments":{"city":"Roma"}}<｜tool▁call▁end｜>',
    '<｜DSML｜ calls><｜DSML｜ invoke name="weather"><｜DSML｜ parameter name="city" string="true">Roma'
    '</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>',
    '{"tool_calls":[{"name":"weather","arguments":{"city":"Roma"}}]}',
])
def test_deepseek_tools(chat, text, stream):
    rt, post = chat(text, model="DeepSeek-V4.1-Tiny")
    message, reason = _choice(post(tools=_TOOLS, stream=stream, tool_choice="required"), stream)
    assert reason == "tool_calls" and message["content"] is None
    assert message["tool_calls"][0]["function"] == {"name": "weather", "arguments": '{"city":"Roma"}'}
    assert "<｜DSML｜ calls>" in rt.prompts[0]


@pytest.mark.parametrize("native", [False, True])
def test_tool_history_round_trip(chat, native):
    class RecordingTemplate(_ByteTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            return json.dumps(messages)

    tok = RecordingTemplate() if native else _ByteTokenizer()
    rt, post = chat('<tool_call>\n<function=weather>\n<parameter=city>\nRoma\n</parameter>\n</function>\n</tool_call>',
                    tokenizer=tok)
    named = {"type": "function", "function": {"name": "weather"}}
    assistant, reason = _choice(post(tools=_TOOLS, tool_choice=named), False)
    assert reason == "tool_calls"
    assert "Look up weather" in rt.prompts[0] and "Look up clock" not in rt.prompts[0]
    call_id = assistant["tool_calls"][0]["id"]
    rt.text = "It is sunny in Rome."
    tool = {"role": "tool", "tool_call_id": call_id, "content": '{"sunny":true}'}
    messages = [*_MESSAGES, assistant, tool]
    message, reason = _choice(post(messages=messages), False)
    assert reason == "stop" and message == {"role": "assistant", "content": rt.text}
    if native:
        assert tok.messages[-1] == tool
        assert tok.messages[-2]["tool_calls"][0]["function"]["arguments"] == {"city": "Roma"}
    else:
        assert call_id in rt.prompts[-1] and "sunny" in rt.prompts[-1] and "<|im_start|>tool" in rt.prompts[-1]
    assert post(messages=[*_MESSAGES, assistant, {**tool, "tool_call_id": "wrong"}])[0] == 400


@pytest.mark.parametrize("stream", [False, True])
def test_tool_choice_none_and_json_mode(chat, stream):
    text = '<tool_call>{"name":"weather","arguments":{}}</tool_call>\n```json\n{"status":"sunny"}\n```'
    rt, post = chat(text)
    message, reason = _choice(post(tools=_TOOLS, tool_choice="none", stream=stream,
                                   response_format={"type": "json_object"}), stream)
    assert reason == "stop" and message == {"role": "assistant", "content": '{"status":"sunny"}'}
    assert "Do not emit any tool calls" in rt.prompts[0]
    assert "Look up weather" not in rt.prompts[0] and "exactly one valid JSON object" in rt.prompts[0]


@pytest.mark.parametrize("text", ["not JSON", '{"foo":NaN}', '[1,2]', '{"x":1} trailing text', '{"x":1e999}'])
def test_invalid_json_output_fails_before_sse(chat, text):
    _, post = chat(text)
    status, payload = post(response_format={"type": "json_object"}, stream=True)
    assert status == 502 and payload["error"]["code"] == "invalid_model_output"


def test_tool_choices_validate_request_and_output(chat):
    rt, post = chat("Text instead of a call.")
    assert post(tool_choice="required")[0] == 400
    missing = {"type": "function", "function": {"name": "missing"}}
    assert post(tools=_TOOLS, tool_choice=missing)[0] == 400
    assert post(tools=_TOOLS + _TOOLS)[0] == 400
    assert rt.prompts == []
    assert post(tools=_TOOLS, tool_choice="required")[0] == 502
    rt.text = '<tool_call>{"name":"clock","arguments":{}}</tool_call>'
    assert post(tools=_TOOLS, tool_choice={"type": "function", "function": {"name": "weather"}})[0] == 502
    assert _choice(post(tools=_TOOLS, tool_choice="none"), False) == ({"role": "assistant", "content": ""}, "stop")
    rt.text = "Plain text still works."
    assert _choice(post(), False) == ({"role": "assistant", "content": rt.text}, "stop")
