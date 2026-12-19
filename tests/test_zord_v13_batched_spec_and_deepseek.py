"""Bounded v1.3 integration checks: synthetic weights, or SafeTensors headers only."""

from __future__ import annotations

import base64
import io
import json
import os
import struct
import subprocess
import sys
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

mx = pytest.importorskip("mlx.core")

from zord_engine import (
    BaseDrafter,
    SpeculativeDecoder,
    VulkanBackend,
    build_synthetic_deepseek_v4,
    build_synthetic_qwen4,
)
from zord_engine.bench import build_bench_parser, main as bench_main
from zord_engine.server import build_arg_parser, create_server
from zord_engine.vulkan_backend import VulkanEXL3Linear

PROMPT = [4, 12, 35, 67, 109, 21]
CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "DeepSeek-V4.1-Flash-1214"
VISION_NAMESPACES = ("vision.", "aligner.", "image_")
IMAGE_TOKEN = 250
# A 6x10 RGB input produces a 3x5 patch grid, padded by the aligner to 4x6.
# The 2x3 merged grid adds START, one NEWLINE per row, and END: 10 LM positions.
IMAGE_GRID = [[1, 3, 5]]
IMAGE_SPAN = 10


@pytest.fixture
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


@pytest.fixture(params=["qwen4-raw", "qwen4-packed", "deepseek-raw", "deepseek-packed"])
def runtime(request, tmp_path, cpu):
    packed = request.param.endswith("-packed")
    if request.param.startswith("qwen4"):
        rt = build_synthetic_qwen4(tmp_path, dtype=mx.float32, use_tiered_moe=False,
                                   kv_hayate=(4.0, 2.0) if packed else None)
    else:
        rt = build_synthetic_deepseek_v4(tmp_path, dtype=mx.float32, moe_backend="dense",
                                        mla_quant=(4.0, 4.0) if packed else (None, None))
    rt.cfg.eos_token_id = -1
    try:
        yield rt
    finally:
        rt.close()


def _canonical_tokens(rt, prompt, count):
    state = rt.new_state()
    logits = rt.prefill(prompt, state)
    tokens = []
    for i in range(count):
        tokens.append(int(np.argmax(logits)))
        if i + 1 < count:
            logits = rt.decode_token(tokens[-1], state)
    return tokens


class _ScriptedDrafter(BaseDrafter):
    """Use a precomputed canonical trace, without making target calls while drafting."""

    def __init__(self, trace, *, wrong_at=None, vocab_size=256):
        self.trace = trace
        self.wrong_at = wrong_at
        self.vocab_size = vocab_size
        self.proposals = []

    def reset(self):
        self.proposals.clear()

    def draft(self, history_ids, *, last_token, last_hidden, k):
        pos = len(history_ids) - len(PROMPT)
        assert last_token == self.trace[pos - 1]
        assert list(history_ids) == [*PROMPT, *self.trace[:pos]]
        proposal = self.trace[pos:pos + k]
        if self.wrong_at is not None and not self.proposals:
            assert self.wrong_at < len(proposal)
            proposal[self.wrong_at:] = [(tok + 1) % self.vocab_size for tok in proposal[self.wrong_at:]]
        self.proposals.append(proposal)
        return proposal


def _record_decode_steps(rt, monkeypatch):
    events = []
    original = rt.step

    def step(ids, state, **kwargs):
        before = state.seq_len
        logits = original(ids, state, **kwargs)
        if before >= len(PROMPT):  # exclude prefill even if it is multirow
            ids = np.asarray(ids).reshape(-1).tolist()
            events.append((ids, logits.shape, state))
        return logits

    monkeypatch.setattr(rt, "step", step)
    return events


@pytest.mark.parametrize("batched", [True, False], ids=["batched", "strict"])
def test_exact_drafter_observes_real_target_forward_count(runtime, monkeypatch, batched):
    expected = _canonical_tokens(runtime, PROMPT, 16)
    calls = _record_decode_steps(runtime, monkeypatch)
    spec = SpeculativeDecoder(runtime, _ScriptedDrafter(expected), num_speculative_tokens=4,
                              adaptive_k=False, batched_verify=batched)
    assert list(spec.generate(PROMPT, max_new_tokens=len(expected))) == expected

    row_counts = [len(ids) for ids, _, _ in calls]
    multirow = sum(rows > 1 for rows in row_counts)
    stats = spec.stats
    assert stats.acceptance_rate == 1.0
    assert [token for ids, _, _ in calls for token in ids] == expected[:-1]
    assert stats.target_tokens_committed == 15
    assert stats.target_tokens_processed == sum(row_counts) == 15
    assert stats.target_forward_calls == len(calls)
    metrics = runtime.get_metrics()["speculative"]
    assert metrics["target_forward_calls"] == len(calls)
    assert metrics["tokens_per_target_call"] == stats.tokens_per_target_call
    if batched:
        assert multirow == len(calls) == 3
        assert row_counts == [5, 5, 5]
        assert all(shape == (1, 5, runtime.vocab_size) for _, shape, _ in calls)
        assert stats.target_tokens_committed / len(calls) >= 2.5
        assert stats.tokens_per_target_call >= 2.5
    else:
        assert multirow == 0 and row_counts == [1] * 15
        assert stats.tokens_per_target_call == 1.0


def _assert_close(actual, expected, *, limit=1e-4, what):
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    assert actual.shape == expected.shape, what
    error = float(np.max(np.abs(actual - expected)))
    assert error < limit, f"{what}: max abs diff {error:.8g} >= {limit:.8g}"


def _assert_committed_state(actual, expected, history):
    assert actual.seq_len == expected.seq_len == len(history)
    assert actual.token_history == expected.token_history == history
    _assert_close(actual.last_hidden, expected.last_hidden, what="last hidden")
    if hasattr(actual, "gdn_conv_states"):
        assert actual.rope_delta == expected.rope_delta == 0
        recurrent = ("gdn_conv_states", "gdn_recurrent_states", "ple_conv_states")
        cache_name = "kv_caches"
    else:
        _assert_close(actual.dspark_features, expected.dspark_features, what="DSpark features")
        recurrent = ("engram_conv_states",)
        cache_name = "mla_caches"
    for name in recurrent:
        a, b = getattr(actual, name), getattr(expected, name)
        assert a.keys() == b.keys() and a, name
        for layer in a:
            assert a[layer].dtype == b[layer].dtype == mx.float32
            _assert_close(a[layer], b[layer], what=f"{name} layer {layer}")
    a, b = getattr(actual, cache_name), getattr(expected, cache_name)
    assert a.keys() == b.keys() and a, cache_name
    for layer in a:
        assert a[layer].seq_len == b[layer].seq_len == len(history)
        for part, (x, y) in enumerate(zip(a[layer].get_kv(dtype=mx.float32),
                                          b[layer].get_kv(dtype=mx.float32), strict=True)):
            _assert_close(x, y, what=f"{cache_name} layer {layer}, tensor {part}")


@pytest.mark.parametrize("wrong_at", [0, 2], ids=["first", "middle"])
def test_rejected_suffix_preserves_committed_state_and_future_logits(runtime, monkeypatch, wrong_at):
    expected = _canonical_tokens(runtime, PROMPT, 9)
    baseline = runtime.new_state()
    logits = runtime.prefill(PROMPT, baseline)
    committed = expected[:wrong_at + 1]  # the anchor, then the accepted prefix of the draft
    for token in committed:
        assert int(np.argmax(logits)) == token
        logits = runtime.decode_token(token, baseline)
    next_token = int(np.argmax(logits))
    assert next_token == expected[len(committed)]

    calls = _record_decode_steps(runtime, monkeypatch)
    drafter = _ScriptedDrafter(expected, wrong_at=wrong_at, vocab_size=runtime.vocab_size)
    spec = SpeculativeDecoder(runtime, drafter, num_speculative_tokens=4, adaptive_k=False)
    gen = spec.generate(PROMPT, max_new_tokens=len(expected))
    try:
        # For a first rejection this yields the replacement anchor; in the middle it yields
        # all accepted tokens and then the replacement, without consuming that replacement.
        assert [next(gen) for _ in range(len(committed) + 1)] == [*committed, next_token]
        [(ids, shape, state)] = calls
        assert ids == [committed[0], *drafter.proposals[0]]
        assert ids[len(committed)] != next_token
        assert shape == (1, 5, runtime.vocab_size)
        history = [*PROMPT, *committed]
        _assert_committed_state(state, baseline, history)
    finally:
        gen.close()
    assert spec.stats.accepted == wrong_at
    assert spec.stats.target_tokens_committed == len(committed)
    assert spec.stats.target_tokens_processed == 5
    assert spec.stats.target_forward_calls == 1

    for i in range(3):
        got = runtime.decode_token(next_token, state)
        want = runtime.decode_token(next_token, baseline)
        _assert_close(got, want, what=f"decode logits {i} after rejection at {wrong_at}")
        history.append(next_token)
        assert int(np.argmax(got)) == int(np.argmax(want))
        next_token = int(np.argmax(want))
    _assert_committed_state(state, baseline, history)


def test_checkpoint_recovers_on_exception_even_after_trim(runtime):
    canonical, actual = runtime.new_state(), runtime.new_state()
    runtime.prefill(PROMPT, canonical)
    runtime.prefill(PROMPT, actual)
    with pytest.raises(RuntimeError, match="abort verification"):
        with runtime.speculative_checkpoint(actual) as trim:
            runtime.step([3, 5, 6, 8], actual, last_only=False)
            trim(2)
            raise RuntimeError("abort verification")
    _assert_committed_state(actual, canonical, PROMPT)
    _assert_close(runtime.decode_token(42, actual), runtime.decode_token(42, canonical), what="decode after abort")


@pytest.mark.parametrize("build_parser", [build_bench_parser, build_arg_parser])
def test_strict_speculative_flag_on_both_clis(build_parser):
    parser = build_parser()
    args = ["--synthetic", "--speculative", "prompt_lookup"]
    assert not parser.parse_args(args).speculative_strict_single_token
    assert parser.parse_args([*args, "--speculative-strict-single-token"]).speculative_strict_single_token


def test_deepseek_dense_projection_fusion_matches_unfused(tmp_path, cpu):
    rt = build_synthetic_deepseek_v4(tmp_path, moe_backend="dense", mla_quant=(None, None))
    try:
        fused = rt.step(PROMPT, rt.new_state(), last_only=False)
        assert set(rt._projection_packs) == {
            (layer.layer_idx, group) for layer in rt.weights.layers for group in ("shared", "mla_a")
        }
        assert all(pack[2] is not None for pack in rt._projection_packs.values())
        rt._fuse_projections = False
        unfused = rt.step(PROMPT, rt.new_state(), last_only=False)
        _assert_close(fused, unfused, what="fused shared and MLA projections")
    finally:
        rt.close()


def _safetensors_header(path):
    # Unbuffered, exact-length reads: never mmap or read a payload byte.
    with path.open("rb", buffering=0) as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        assert 0 < size < 2**20, f"unexpected SafeTensors header size in {path}: {size}"
        header = stream.read(size)
        assert len(header) == size, f"truncated SafeTensors header in {path}"
    return json.loads(header)


def test_deepseek_vision_shapes_match_real_index_and_headers_only():
    # Header JSON is CPU-only, but Python may retain its large temporary
    # dictionaries in allocator arenas for the rest of the GPU test suite.
    script = """
import runpy, sys, pytest
try:
    runpy.run_path(sys.argv[1])['_check_deepseek_vision_headers']()
except pytest.skip.Exception as exc:
    print(exc)
    raise SystemExit(77)
"""
    result = subprocess.run([sys.executable, "-c", script, str(Path(__file__))],
                            capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, result.stdout + result.stderr


def _check_deepseek_vision_headers():
    from zord_engine.deepseek_vision import DeepSeekVisionConfig

    index_path = CHECKPOINT / "model.safetensors.index.json"
    if not index_path.is_file():
        pytest.skip("optional DeepSeek 1214 checkpoint index unavailable")
    index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    vision = {key: shard for key, shard in index.items() if key.startswith(VISION_NAMESPACES)}
    # 262 tower and marker tensors, plus four required aligner tensors.
    assert sum(not key.startswith("aligner.") for key in vision) == 262
    assert len(vision) == 266
    actual = {}
    for shard in sorted(set(vision.values())):
        path = CHECKPOINT / shard
        if not path.is_file():
            pytest.skip(f"optional DeepSeek 1214 checkpoint shard unavailable: {shard}")
        for key, entry in _safetensors_header(path).items():
            if key.startswith(VISION_NAMESPACES):
                assert key not in actual
                assert vision[key] == shard
                actual[key] = tuple(entry["shape"])
    assert actual.keys() == vision.keys()
    assert DeepSeekVisionConfig.from_model_dir(CHECKPOINT).expected_tensor_shapes() == actual


def _attach_deepseek_vision(rt):
    from zord_engine.deepseek_vision import DeepSeekVisionConfig, DeepSeekVisionEncoder

    cfg = DeepSeekVisionConfig(num_hidden_layers=1, hidden_size=16, num_attention_heads=2,
                               intermediate_size=24, patch_size=2, downsample_ratio=2,
                               max_image_tokens=32, min_pixels=0, out_hidden_size=rt.cfg.hidden_size)
    rng = np.random.default_rng(9701)
    weights = {}
    for key, shape in cfg.expected_tensor_shapes().items():
        weights[key] = rng.normal(0, .13, shape).astype(np.float32)
        if "norm" in key:
            weights[key] += 1
    rt.vision_encoder = DeepSeekVisionEncoder(cfg, weights, backend="mlx")
    rt.cfg.image_token_id = IMAGE_TOKEN
    rt.cfg.eos_token_id = -1


@pytest.fixture
def deepseek_vision(tmp_path, cpu):
    rt = build_synthetic_deepseek_v4(tmp_path, dtype=mx.float32, moe_backend="dense", mla_quant=(None, None))
    try:
        _attach_deepseek_vision(rt)
        yield rt
    finally:
        rt.close()


def _image(phase=0):
    y, x, c = np.indices((6, 10, 3))
    return Image.fromarray(((17 * y + 29 * x + 53 * c + phase) % 256).astype(np.uint8))


def _media(rt, phase=0):
    from zord_engine.deepseek_vision import preprocess_deepseek_image

    pixels, grid = preprocess_deepseek_image(_image(phase), config=rt.vision_encoder.config)
    np.testing.assert_array_equal(grid, IMAGE_GRID)
    assert pixels.shape == (15, 12) and pixels.dtype == np.float32
    return {"pixel_values": pixels, "image_grid_thw": grid}


def test_deepseek_vision_direct_prefill_replaces_embeddings_and_decodes(deepseek_vision):
    rt = deepseek_vision
    ids = [8, 24, *([IMAGE_TOKEN] * IMAGE_SPAN), 19]
    media = _media(rt)
    state = rt.new_state()
    logits = rt.prefill_multimodal(ids, state, **media)
    assert logits.shape == (rt.vocab_size,) and logits.dtype == np.float32
    assert state.seq_len == len(ids) and state.token_history == ids

    # Independently substitute the native projected image block before the text stack.
    features = rt.vision_encoder.encode_image_blocks(media["pixel_values"], media["image_grid_thw"])
    assert features.shape == (IMAGE_SPAN, rt.cfg.hidden_size)
    embeds = rt.weights.embed_tokens[mx.array(ids)]
    embeds[2:-1] = features
    reference_state = rt.new_state()
    reference = rt.step(ids, reference_state, inputs_embeds=embeds, last_only=True)[0, -1]
    _assert_close(logits, reference, what="explicit image embedding prefill")
    text_logits = rt.prefill(ids, rt.new_state())
    changed = rt.prefill_multimodal(ids, rt.new_state(), **_media(rt, phase=57))
    assert np.max(np.abs(logits - text_logits)) > 1e-4
    assert np.max(np.abs(logits - changed)) > 1e-4

    token = int(np.argmax(logits))
    decoded = rt.decode_token(token, state)
    one_shot = rt.prefill_multimodal([*ids, token], rt.new_state(), **media)
    _assert_close(decoded, one_shot, what="vision prefill plus greedy decode")
    assert int(np.argmax(decoded)) == int(np.argmax(one_shot))
    assert state.token_history == [*ids, token]


def _png_data_url(image):
    with io.BytesIO() as data:
        image.save(data, format="PNG")
        return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")


@pytest.mark.parametrize("mode", ["json-base64", "sse-base64", "json-local"])
def test_deepseek_vision_http_chat(deepseek_vision, monkeypatch, tmp_path, mode):
    rt = deepseek_vision
    prefill = rt.prefill_multimodal
    expected_media = _media(rt)
    observed = []

    def record(ids, state, **media):
        logits = prefill(ids, state, **media)
        observed.append((np.asarray(ids).tolist(), media, state.seq_len, logits))
        return logits

    monkeypatch.setattr(rt, "prefill_multimodal", record)
    if mode == "json-local":
        path = tmp_path / "tiny.png"
        _image().save(path)
        source = str(path)
    else:
        source = _png_data_url(_image())
    server = create_server(rt, port=0, allow_local_media=mode == "json-local")
    host, port = server.start_background()
    conn = HTTPConnection(host, port, timeout=10)
    try:
        payload = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe: "},
            {"type": "image_url", "image_url": {"url": source}},
        ]}], "max_tokens": 1, "stream": mode.startswith("sse")}
        conn.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                     headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        assert response.status == 200, body
        [(ids, media, seq_len, logits)] = observed
        assert ids.count(IMAGE_TOKEN) == IMAGE_SPAN and seq_len == len(ids)
        offset = ids.index(IMAGE_TOKEN)
        assert ids[offset:offset + IMAGE_SPAN] == [IMAGE_TOKEN] * IMAGE_SPAN
        for key, expected in expected_media.items():
            np.testing.assert_array_equal(media[key], expected, err_msg=key)
        token = int(np.argmax(logits))
        assert token != 0, "tiny fixture must have a decodable greedy token"
        expected_text = server.tokenizer.decode([token])
        if payload["stream"]:
            assert response.getheader("Content-Type") == "text/event-stream"
            events = [line[6:] for line in body.decode().splitlines() if line.startswith("data: ")]
            assert events.pop() == "[DONE]"
            choices = [json.loads(event)["choices"][0] for event in events]
            assert choices[0]["delta"] == {"role": "assistant"}
            assert "".join(choice["delta"].get("content", "") for choice in choices) == expected_text
            assert choices[-1]["finish_reason"] == "length"
        else:
            assert response.getheader("Content-Type") == "application/json"
            result = json.loads(body)
            assert result["object"] == "chat.completion"
            assert result["choices"][0]["message"] == {"role": "assistant", "content": expected_text}
            assert result["choices"][0]["finish_reason"] == "length"
            assert result["usage"] == {"prompt_tokens": len(ids), "completion_tokens": 1,
                                       "total_tokens": len(ids) + 1}
    finally:
        conn.close()
        server.stop()


@pytest.fixture
def live_vulkan():
    vk = VulkanBackend()
    required = os.environ.get("ZORD_VK_REQUIRE_LIVE") == "1"
    required |= bool(os.environ.get("ZORD_VK_LIBRARY") or os.environ.get("ZORD_VK_SPV_DIR"))
    if not vk.is_available():
        if required:
            pytest.fail(vk.unavailable_reason)
        pytest.skip(vk.unavailable_reason)
    return vk


def _record_dispatch(cls, name, monkeypatch, events, kind):
    original = getattr(cls, name)

    def forward(module, x, *args, **kwargs):
        result = original(module, x, *args, **kwargs)
        events.append((kind, tuple(x.shape)))
        return result

    monkeypatch.setattr(cls, name, forward)


@pytest.fixture
def vulkan_events(live_vulkan, monkeypatch):
    events = []
    _record_dispatch(VulkanEXL3Linear, "__call__", monkeypatch, events, "exl3")
    return events


@pytest.fixture
def tiny_packed_exl3(tmp_path):
    """One decoder layer with deterministic packed bits, no quantizer or external weights."""
    width, hc, rank, experts = 128, 2, 8, 2
    cfg = dict(model_name="DeepSeek-EXL3-tiny", vocab_size=width, hidden_size=width, hc_count=hc,
               hc_lowrank=rank, num_hidden_layers=1, rms_norm_eps=1e-6, num_attention_heads=2,
               q_lora_rank=width, kv_lora_rank=width, qk_nope_head_dim=64, qk_rope_head_dim=64,
               v_head_dim=64, rope_theta=10000, num_experts=experts, num_experts_per_tok=1,
               moe_intermediate_size=width, shared_expert_intermediate_size=width, norm_topk_prob=True,
               routing_func="sigmoid", engram_layer_indices=[], eos_token_id=0)
    rng = np.random.default_rng(812)

    def rand(*shape, scale=.05):
        return mx.array(rng.normal(0, scale, shape).astype(np.float32))

    def pack(prefix, bpw):
        return {
            f"{prefix}.trellis": mx.array(rng.integers(0, 65536, (8, 8, int(bpw * 16)), dtype=np.uint16)),
            f"{prefix}.suh": mx.array(rng.choice([-1., 1.], width), dtype=mx.float16),
            f"{prefix}.svh": mx.array(rng.choice([-.04, .04], width), dtype=mx.float16),
        }

    name = "model.layers.0"
    final = "model.hyper_connection_mixer"
    attn = f"{name}.self_attn"
    mlp = f"{name}.mlp"
    native = {
        "model.embed_tokens.weight": rand(width, width, scale=.1),
        f"{final}.hc_norm.weight": mx.ones(hc * width),
        f"{final}.input_mix_weight_down.weight": rand(rank, hc * width),
        f"{final}.input_mix_weight_up.weight": rand(hc * width, rank),
        f"{attn}.q_a_layernorm.weight": mx.ones(width),
        f"{attn}.kv_a_layernorm.weight": mx.ones(width),
        f"{mlp}.gate.weight": rand(experts, width),
    }
    for sublayer in ("attn_hc", "mlp_hc"):
        native.update({f"{name}.{sublayer}.{part}.weight": w for part, w in {
            "hc_norm": mx.ones(hc * width), "w_down": rand(rank, hc * width),
            "w_up": rand(hc * width, rank), "w_inject": rand(hc, hc * width),
        }.items()})
    dense = {
        f"{attn}.q_b_proj.weight": rand(2 * width, width),
        f"{attn}.kv_a_proj_with_mqa.weight": rand(width + 64, width),
        f"{attn}.kv_b_proj.weight": rand(2 * width, width),
        f"{attn}.o_proj.weight": rand(width, width),
        **pack(f"{attn}.q_a_proj", 3), **pack("head", 3),
        **{key: value for kind in ("gate", "up", "down")
           for key, value in pack(f"{mlp}.shared_experts.{kind}_proj", 2.5).items()},
    }
    # Make the shared gate/up activation transforms compatible for packed fusion.
    dense[f"{mlp}.shared_experts.up_proj.suh"] = dense[f"{mlp}.shared_experts.gate_proj.suh"]
    routed = {key: value for expert in range(experts) for kind in ("gate", "up", "down")
              for key, value in pack(f"{mlp}.experts.{expert}.{kind}_proj", 1.5 + .5 * expert).items()}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "quantization_config.json").write_text(json.dumps(
        dict(quant_method="exl3", codebook="mul1", bits=2.0, head_bits=3)))
    for file, payload in [("native", native), ("dense-00", dense), ("routed-00", routed)]:
        mx.save_safetensors(str(tmp_path / f"{file}.safetensors"), payload)
    assert sum(path.stat().st_size for path in tmp_path.glob("*.safetensors")) < 1024**2
    return tmp_path


@pytest.mark.parametrize("mode", ["synthetic", "packed-exl3"])
def test_deepseek_vulkan_matches_metal(mode, request, tmp_path, vulkan_events, monkeypatch):
    from zord_engine.deepseek_loader import EXL3LinearAdapter, load_deepseek_exl3_runtime

    if not mx.metal.is_available():
        pytest.skip("Metal unavailable")
    pytest.importorskip("exl3_mlx.linear")
    if mode == "packed-exl3":
        packed_dir = request.getfixturevalue("tiny_packed_exl3")
    metal_events = []
    _record_dispatch(EXL3LinearAdapter, "__call__", monkeypatch, metal_events, "exl3")
    with mx.stream(mx.gpu), ExitStack() as stack:
        runtimes = []
        for backend in ("metal", "vulkan"):
            if mode == "packed-exl3":
                rt = load_deepseek_exl3_runtime(packed_dir, backend=backend, load_vision=False,
                                                mla_quant=(None, None), verbose=False)
            else:
                rt = build_synthetic_deepseek_v4(tmp_path / backend, backend=backend, seed=982,
                                                 dtype=mx.float32, mla_quant=(None, None))
            stack.callback(rt.close)
            rt.cfg.eos_token_id = -1
            runtimes.append(rt)
        metal, vulkan = runtimes
        states = [rt.new_state() for rt in runtimes]
        metal_logits = metal.prefill(PROMPT, states[0])
        assert np.ptp(metal_logits) > 1e-3
        assert not vulkan_events
        vulkan_logits = vulkan.prefill(PROMPT, states[1])
        assert {kind for kind, _ in metal_events} == {kind for kind, _ in vulkan_events} == {"exl3"}
        # The compatible shared gate/up pair is physically packed together,
        # whereas incompatible (dense / EXL3) MLA inputs remain independent.
        for rt in runtimes:
            layer = rt.weights.layers[0]
            assert layer.sh_g.linear is layer.sh_u.linear
            assert layer.sh_g.linear.out_features == 2 * rt.cfg.shared_expert_intermediate_size
        for i in range(5):
            _assert_close(vulkan_logits, metal_logits, limit=5e-4, what=f"DeepSeek {mode} Vulkan logits {i}")
            token = int(np.argmax(metal_logits))
            assert int(np.argmax(vulkan_logits)) == token
            if i < 4:
                before = len(vulkan_events)
                metal_logits = metal.decode_token(token, states[0])
                assert len(vulkan_events) == before
                vulkan_logits = vulkan.decode_token(token, states[1])
                assert len(vulkan_events) > before


def test_deepseek_vulkan_speculative_uses_nine_row_exl3_kernel(tmp_path, vulkan_events):
    rt = build_synthetic_deepseek_v4(tmp_path, backend="vulkan", mla_quant=(None, None))
    try:
        rt.cfg.eos_token_id = -1
        expected = _canonical_tokens(rt, PROMPT, 10)
        vulkan_events.clear()
        spec = SpeculativeDecoder(rt, _ScriptedDrafter(expected), num_speculative_tokens=8, adaptive_k=False)
        assert list(spec.generate(PROMPT, max_new_tokens=10)) == expected
        assert spec.stats.target_forward_calls == 1 and spec.stats.tokens_per_target_call == 9.0
        assert ("exl3", (9, rt.cfg.hidden_size)) in vulkan_events
    finally:
        rt.close()


@pytest.mark.parametrize("mode", ["synthetic", "packed-exl3"])
def test_tiny_deepseek_vulkan_bench_cli(mode, request, tmp_path, vulkan_events):
    if mode == "synthetic":
        model_args = ["--synthetic-deepseek"]
    else:
        model_args = ["--deepseek-exl3-dir", str(request.getfixturevalue("tiny_packed_exl3"))]
    path = tmp_path / "bench.json"
    result = bench_main([
        *model_args, "--backend", "vulkan", "--prompt-tokens", "4", "--decode-tokens", "3",
        "--warmup", "0", "--runs", "1", "--format", "json", "--json-out", str(path),
    ])
    assert json.loads(path.read_text()) == result
    assert "deepseek" in result["backend"] and result["backend"].endswith("-vulkan")
    assert (result["prompt_tokens"], result["decode_tokens"], result["runs"]) == (4, 3, 1)
    assert result["decode_tok_per_sec"] > 0 and result["prefill_tok_per_sec"] > 0
    assert {kind for kind, _ in vulkan_events} == {"exl3"}, "a Vulkan label alone does not prove dispatch"
